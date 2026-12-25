#include "biobrain/brain.hpp"
#include "biobrain/config.hpp"
#include "biobrain/memory.hpp"
#include "biobrain/scenario.hpp"
#include "biobrain/viewer.hpp"
#include "biobrain/cuda_bridge.hpp"
#include "biobrain/human.hpp"
#include "biobrain/life.hpp"
#include "biobrain/work.hpp"
#include "biobrain/vision.hpp"
#include "biobrain/agent.hpp"
#include "biobrain/speech.hpp"
#include "biobrain/memory_store.hpp"
#include "biobrain/flesh.hpp"
#include "biobrain/create.hpp"
#include "biobrain/room.hpp"
#include "biobrain/workspace.hpp"

#include <fstream>
#include <filesystem>

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_stop{false};

void on_signal(int) { g_stop.store(true); }

void apply_viewer_command(bio::Brain& brain, const bio::ViewerCommand& c) {
    bio::Arena& a = brain.arena;
    float x = bio::clampf(c.x, 0.3f, 9.7f);
    float y = bio::clampf(c.y, 0.3f, 9.7f);
    if (c.tool == "food") {
        a.spawn_food(x, y, bio::Rgb{0.96f, 0.78f, 0.12f}, 0.36f, 1.0f, false, false, 0.0f);
    } else if (c.tool == "hazard") {
        a.spawn_hazard(x, y, 0.8f, 0.35f);
    } else if (c.tool == "wall") {
        float wx = bio::clampf(x - 0.5f, 0.1f, 9.0f);
        float wy = bio::clampf(y - 0.25f, 0.1f, 9.4f);
        float dx = a.x - (wx + 0.5f);
        float dy = a.y - (wy + 0.25f);
        if (dx * dx + dy * dy > 0.75f) a.add_wall(wx, wy, 1.0f, 0.5f, bio::Rgb{0.42f, 0.45f, 0.55f});
    } else if (c.tool == "tone") {
        a.add_tone(x, y, c.freq > 40.0f ? c.freq : 440.0f, 0.7f, 0.6);
    } else if (c.tool == "button") {
        float dx = x > 8.8f ? -0.75f : 0.75f;
        a.spawn_button(x, y, bio::Rgb{0.12f, 0.86f, 0.24f}, dx, 0.0f, 1.0f);
    } else if (c.tool == "clear") {
        a.hazards.clear();
        a.sounds.clear();
        a.dispensers.clear();
    }
}

}

namespace {

int run_human(const bio::Config& cfg) {
    bio::HumanBrain h;
    h.initialize(cfg);
    if (!cfg.quiet && h.plan.populations > 200000 && !h.use_gpu) {
        std::cout << "note: tiered kernels are running through the CPU emulator; rebuild with -DBIOBRAIN_ENABLE_CUDA=ON and pass --cuda for the GPU path\n";
    }
    if (!cfg.load_path.empty()) {
        h.load_checkpoint(cfg.load_path);
        if (!cfg.quiet) std::cout << "loaded checkpoint " << cfg.load_path << "\n";
    }
    double duration_s = cfg.duration_s > 0.0 ? cfg.duration_s : 10.0;
    const double end_ms = duration_s * 1000.0;
    const double dt_ms = 0.5;
    double next_log_ms = 5000.0;
    double next_cp_ms = cfg.checkpoint_every_s > 0.0 ? cfg.checkpoint_every_s * 1000.0 : -1.0;
    auto wall_base = std::chrono::steady_clock::now();
    double sim_base = h.time_ms;
    while (!g_stop.load()) {
        if (end_ms > 0.0 && h.time_ms + 1.0e-6 >= end_ms) break;
        h.step(float(dt_ms));
        if (cfg.realtime_factor > 0.0) {
            double target_s = (h.time_ms - sim_base) * 0.001 / cfg.realtime_factor;
            double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_base).count();
            if (target_s > elapsed_s) std::this_thread::sleep_for(std::chrono::duration<double>(target_s - elapsed_s));
        }
        if (next_cp_ms > 0.0 && h.time_ms >= next_cp_ms) {
            h.save_checkpoint(cfg.save_path.empty() ? "checkpoint.bin" : cfg.save_path);
            next_cp_ms += cfg.checkpoint_every_s * 1000.0;
        }
        if (!cfg.quiet && h.time_ms >= next_log_ms) {
            h.print_status();
            next_log_ms += 5000.0;
        }
    }
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_base).count();
    if (!cfg.save_path.empty()) h.save_checkpoint(cfg.save_path);
    if (!cfg.quiet) {
        h.print_status();
        std::cout << std::fixed << std::setprecision(4) << "tiered wall=" << wall_s << "s sim=" << h.time_ms * 0.001
                  << "s speed=" << (wall_s > 0.0 ? h.time_ms * 0.001 / wall_s : 0.0) << "x\n";
    }
    if (!cfg.report_path.empty()) {
        std::string js = h.status_json();
        if (!js.empty() && js.back() == '}') js.pop_back();
        std::ofstream o(cfg.report_path);
        if (!o) throw std::runtime_error("cannot write report: " + cfg.report_path);
        o << js << ",\"wall_s\":" << wall_s << ",\"speed_x\":" << (wall_s > 0.0 ? h.time_ms * 0.001 / wall_s : 0.0) << "}\n";
    }
    return 0;
}

}

int run_see(const bio::Config& cfg) {
    bio::EyeDataset ds;
    std::string err;
    bio::VisualSystem vs;
    bool trained = false;
    bool eye_ok = ds.load(cfg.eye_dir, err);
    if (!eye_ok && cfg.eye_dir == "data/eyes") eye_ok = ds.load("../data/eyes", err) || ds.load("../../data/eyes", err);
    if (eye_ok) {
        vs.train(ds);
        trained = true;
    } else if (!cfg.quiet) {
        std::cerr << "vision: no eye dataset (" << err << "), using untrained filters\n";
    }
    bio::Image img;
    if (!bio::load_ppm(cfg.see_image, img, err)) throw std::runtime_error("see: " + err);
    if (!trained) vs.init(img.w, 2026);
    bio::VisualParams p;
    const bio::VisualResult r = vs.see(img, nullptr, p);
    std::cout << r.json() << "\n";
    if (!cfg.report_path.empty()) {
        std::ofstream f(cfg.report_path);
        if (!f) throw std::runtime_error("cannot write vision report: " + cfg.report_path);
        f << r.json() << "\n";
    }
    return 0;
}

int run_skill(const bio::Config& cfg) {
    bio::Feed feed;
    std::string err;
    if (!feed.load(cfg.feed_dir, err)) throw std::runtime_error("feed: " + err);
    bio::PcHost pc;
    const std::string root = cfg.pc_dir.empty() ? std::string("skill_workspace") : cfg.pc_dir;
    if (!pc.init(root, err)) throw std::runtime_error("pc: " + err);
    bio::SkillEngine eng;
    eng.feed = &feed;
    eng.pc = &pc;
    eng.seed = cfg.seed ^ 0x534b494c4cull;
    eng.book.accel = bio::learn_accel(cfg.learn_ratio);
    const bio::SkillResult r = eng.do_task(cfg.skill_request, cfg.skill_kind, "");
    const std::string rj = bio::SkillEngine::skill_result_json(r);
    std::cout << rj << "\n";
    if (!cfg.quiet) std::cout << "skills: " << eng.book.json() << "\n";
    if (!cfg.report_path.empty()) {
        std::ofstream f(cfg.report_path);
        if (!f) throw std::runtime_error("cannot write skill report: " + cfg.report_path);
        f << "{\"result\":" << rj << ",\"skills\":" << eng.book.json() << "}\n";
    }
    return r.ok ? 0 : 2;
}

namespace {
bio::Image box_downscale(const bio::Image& src, int n) {
    bio::Image out = bio::make_image(n, n, 0.0f, 0.0f, 0.0f);
    for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) {
        const int x0 = x * src.w / n, x1 = std::max(x0 + 1, (x + 1) * src.w / n);
        const int y0 = y * src.h / n, y1 = std::max(y0 + 1, (y + 1) * src.h / n);
        float r = 0, g = 0, b = 0;
        int cnt = 0;
        for (int yy = y0; yy < y1 && yy < src.h; ++yy) for (int xx = x0; xx < x1 && xx < src.w; ++xx) {
            const size_t i = size_t(yy) * size_t(src.w) + size_t(xx);
            r += src.r[i]; g += src.g[i]; b += src.b[i]; ++cnt;
        }
        const float inv = cnt > 0 ? 1.0f / float(cnt) : 0.0f;
        const size_t o = size_t(y) * size_t(n) + size_t(x);
        out.r[o] = r * inv; out.g[o] = g * inv; out.b[o] = b * inv;
    }
    return out;
}

std::string trim_ws(std::string s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
    return s;
}
}

int run_computer_use(const bio::Config& cfg) {
    bio::PcHost pc;
    std::string err;
    if (!pc.init(cfg.pc_dir, err)) throw std::runtime_error("pc: " + err);
    if (!pc.desktop_supported()) throw std::runtime_error("desktop control is not supported on this machine");
    int sw = 0, sh = 0;
    pc.screen_size(sw, sh, err);
    bio::VisualSystem vs;
    vs.init(64, uint32_t(cfg.seed ^ 0x53435245454eull));
    std::vector<std::string> actions;
    {
        std::string all = cfg.computer_actions.empty() ? std::string("capture") : cfg.computer_actions;
        size_t p = 0;
        while (p <= all.size()) {
            const size_t semi = all.find(';', p);
            const std::string a = trim_ws(all.substr(p, semi == std::string::npos ? std::string::npos : semi - p));
            if (!a.empty()) actions.push_back(a);
            if (semi == std::string::npos) break;
            p = semi + 1;
        }
    }
    std::ofstream log;
    if (!cfg.report_path.empty()) {
        log.open(cfg.report_path);
        if (!log) throw std::runtime_error("cannot write computer-use log: " + cfg.report_path);
    }
    std::ostringstream json;
    json << "{\"screen\":[" << sw << "," << sh << "],\"steps\":[";
    bool first = true;
    bool ok = true;
    int captures = 0;
    bio::VisualParams vp;
    vp.dt_ms = 100.0f;
    for (const auto& act : actions) {
        const size_t colon = act.find(':');
        const std::string verb = colon == std::string::npos ? act : act.substr(0, colon);
        const std::string arg = colon == std::string::npos ? std::string() : act.substr(colon + 1);
        bool step_ok = true;
        std::string detail;
        if (verb == "move") {
            const size_t c = arg.find(',');
            const int x = c == std::string::npos ? 0 : std::atoi(arg.substr(0, c).c_str());
            const int y = c == std::string::npos ? 0 : std::atoi(arg.substr(c + 1).c_str());
            step_ok = pc.mouse_move(x, y, err);
            detail = "move " + std::to_string(x) + "," + std::to_string(y);
        } else if (verb == "click") { step_ok = pc.mouse_click(0, err); detail = "left click"; }
        else if (verb == "rclick") { step_ok = pc.mouse_click(1, err); detail = "right click"; }
        else if (verb == "dclick") { step_ok = pc.mouse_double_click(0, err); detail = "double click"; }
        else if (verb == "scroll") { step_ok = pc.scroll(std::atoi(arg.c_str()), err); detail = "scroll " + arg; }
        else if (verb == "key") { step_ok = pc.key(arg, err); detail = "key " + arg; }
        else if (verb == "type") { step_ok = pc.type_text(arg, err); detail = "type " + std::to_string(arg.size()) + " chars"; }
        else if (verb == "wait") { std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(arg.c_str()))); detail = "wait " + arg + " ms"; }
        else if (verb == "capture") { detail = "capture"; }
        else { step_ok = false; err = "unknown action: " + verb; detail = verb; }
        bio::VisualResult vr;
        bool perceived = false;
        bio::Image shot;
        if (step_ok && pc.capture_screen(shot, err)) {
            const bio::Image small = box_downscale(shot, 64);
            vr = vs.see(small, nullptr, vp);
            perceived = true;
            ++captures;
            detail += " then screen " + std::to_string(shot.w) + "x" + std::to_string(shot.h) + " perceived";
        } else if (step_ok) {
            step_ok = false;
        }
        std::ostringstream st;
        st << std::fixed << std::setprecision(4);
        st << (first ? "" : ",") << "{\"action\":\"" << detail << "\",\"ok\":" << (step_ok ? "true" : "false")
           << ",\"captures\":" << captures;
        if (perceived) st << ",\"percept\":" << vr.json();
        st << "}";
        first = false;
        json << st.str();
        if (!cfg.quiet) std::cout << st.str() << "\n";
        if (!step_ok) { ok = false; std::cerr << "computer-use step failed: " << detail << " : " << err << "\n"; break; }
    }
    json << "],\"ok\":" << (ok ? "true" : "false") << "}";
    if (log) log << json.str() << "\n";
    if (cfg.quiet) std::cout << json.str() << "\n";
    return ok ? 0 : 1;
}

int run_mind(const bio::Config& cfg) {
    bio::Feed feed;
    std::string err;
    if (!feed.load(cfg.feed_dir, err)) throw std::runtime_error("feed: " + err);
    bio::Understanding u;
    u.build(feed, cfg.seed ^ 0x554e4452ull, bio::learn_accel(cfg.learn_ratio));
    const bio::ComprehendResult r = u.ask(cfg.mind_question);
    auto esc = [](const std::string& s) {
        std::string o;
        for (char c : s) {
            if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
            else if (c == '\n') o += "\\n";
            else if (static_cast<unsigned char>(c) < 0x20) o.push_back(' ');
            else o.push_back(c);
        }
        return o;
    };
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"question\":\"" << esc(cfg.mind_question) << "\",\"understood\":" << (r.understood ? "true" : "false")
      << ",\"type\":\"" << r.question_type << "\",\"answer\":\"" << esc(r.answer) << "\",\"explanation\":\"" << esc(r.explanation)
      << "\",\"confidence\":" << r.confidence << ",\"evidence\":[";
    for (size_t i = 0; i < r.evidence.size(); ++i) { if (i) o << ","; o << "\"" << esc(r.evidence[i]) << "\""; }
    o << "],\"related\":[";
    for (size_t i = 0; i < r.related.size(); ++i) {
        if (i) o << ",";
        o << "{\"concept\":\"" << esc(r.related[i].first) << "\",\"similarity\":" << r.related[i].second << "}";
    }
    o << "],\"understanding\":" << u.json() << "}";
    std::cout << o.str() << "\n";
    if (!cfg.report_path.empty()) {
        std::ofstream f(cfg.report_path);
        if (!f) throw std::runtime_error("cannot write mind report: " + cfg.report_path);
        f << o.str() << "\n";
    }
    return r.understood ? 0 : 2;
}

namespace {
void teach_memory_facts(const bio::MemoryStore& mem, bio::Understanding& und) {
    for (const auto& f : mem.facts) {
        if (f.rel == "is_a") und.teach(bio::RelationType::IsA, f.a, f.b, f.weight, "memory");
        else if (f.rel == "causes") und.teach(bio::RelationType::Causes, f.a, f.b, f.weight, "memory");
        else if (f.rel == "part_of") und.teach(bio::RelationType::PartOf, f.a, f.b, f.weight, "memory");
        else if (f.rel == "used_for") und.teach(bio::RelationType::UsedFor, f.a, f.b, f.weight, "memory");
    }
}

int print_voice_result(const bio::Config& cfg, const bio::Utterance& u, std::string& voice_note) {
    if (!cfg.voice_path.empty()) {
        std::string verr;
        if (bio::synthesize_voice(u.reply, cfg.voice_path, u.voice, verr)) voice_note = "voice written: " + cfg.voice_path;
        else voice_note = "voice failed: " + verr;
    }
    if (cfg.speak) {
        std::string serr;
        if (!bio::speak_aloud(u.reply, u.voice, serr)) voice_note += (voice_note.empty() ? "" : "; ") + serr;
    }
    return 0;
}
}

namespace {
bool tool_request(const std::string& text, std::string& kind) {
    std::string l;
    for (char c : text) l.push_back(char(std::tolower(static_cast<unsigned char>(c))));
    while (!l.empty() && (l.front() == ' ' || l.front() == '\t')) l.erase(l.begin());
    auto starts = [&](const char* p) { return l.rfind(p, 0) == 0; };
    for (int pass = 0; pass < 3; ++pass) {
        bool stripped = false;
        for (const char* pre : {"please ", "can you ", "could you ", "would you ", "will you ", "help me ", "i need you to ", "i want you to ", "i need ", "i want "}) {
            if (starts(pre)) {
                l.erase(0, std::string(pre).size());
                while (!l.empty() && l.front() == ' ') l.erase(l.begin());
                stripped = true;
                break;
            }
        }
        if (!stripped) break;
    }
    const bool cmd = starts("write ") || starts("make ") || starts("build ") || starts("create ") || starts("code ") || starts("implement ") ||
                     starts("generate ") || starts("program ") || starts("develop ") || starts("script ") || starts("design ") ||
                     starts("draft ") || starts("plan ") || starts("simulate ") || starts("summarize ") || starts("summarise ") ||
                     starts("analyze ") || starts("analyse ");
    if (!cmd) return false;
    auto has = [&](const char* w) { return l.find(w) != std::string::npos; };
    if (has("remember")) return false;
    if (has("website") || has("web page") || has("webpage") || has("landing page") || has("html")) { kind = "web"; return true; }
    if (has("logo") || has("brand") || has("palette")) { kind = "design"; return true; }
    if (has("simulate") || has("science report") || has("physics") || has("pendulum") || has("projectile")) { kind = "science"; return true; }
    if (has("summarize") || has("summarise") || has("email") || has("essay") || has("article") || has("draft") || has("report") || has("plan")) { kind = "writing"; return true; }
    if (has("analyze data") || has("analyse data") || has("dataset")) { kind = "data"; return true; }
    if (has("python") || has("code") || has("script") || has("program") || has("function") || has("api") || has("checker") || has("monitor") ||
        has("password") || has("json") || has("todo") || has("http") || has("server") || has("csv") || has("cli") || has("app") ||
        has("fizz") || has("prime") || has("fibonacci") || has("gcd") || has("palindrome") || has("sort") || has("matrix") || has("factorial") || has("tool")) {
        kind = "code";
        return true;
    }
    return false;
}

bio::Utterance run_tool_utterance(const std::string& req, const std::string& tkind, const bio::Config& cfg,
                                  const bio::Feed& feed, bio::MemoryStore& mem, const std::string& mdir, double lacc) {
    bio::PcHost pc;
    std::string perr;
    if (!pc.init(mdir + "/workspace", perr)) throw std::runtime_error("pc: " + perr);
    bio::SkillEngine eng;
    eng.feed = &feed;
    eng.pc = &pc;
    eng.seed = cfg.seed ^ 0x534b494c4cull;
    eng.book.accel = lacc;
    const bio::SkillResult res = eng.do_task(req, tkind, "");
    bio::Utterance u;
    u.intent = "tool:" + res.kind_name;
    u.confidence = res.confidence;
    u.feeling = mem.get_profile("feeling", "calm");
    bio::AffectState base;
    base.valence = std::atof(mem.get_profile("valence", "0").c_str());
    base.arousal = std::atof(mem.get_profile("arousal", "0.3").c_str());
    u.voice = bio::voice_from_affect(base);
    std::ostringstream rp;
    rp << "Done - " << res.summary << ". Verification: " << res.verification << ".";
    if (!res.files.empty()) {
        rp << " Files: ";
        for (size_t i = 0; i < res.files.size(); ++i) { if (i) rp << ", "; rp << res.files[i]; }
        rp << ".";
    }
    if (res.kind_name == "code" && !res.body.empty()) {
        std::string code = res.body;
        if (code.size() > 3500) code = code.substr(0, 3500) + "\n... (truncated)";
        rp << "\n\n" << code;
    } else if (!res.answer.empty() && res.answer != res.summary) {
        rp << "\n\n" << res.answer;
    }
    u.reply = rp.str();
    mem.add_words(req + " " + res.summary, cfg.start_date);
    mem.add_episode("conversation", "user: " + req + " | me: [tool " + res.kind_name + "] " + res.summary, cfg.start_date, 0.0, 0.4, u.feeling, base.valence, "tool " + res.kind_name);
    return u;
}
}

int run_say(const bio::Config& cfg) {
    bio::Feed feed;
    std::string err;
    if (!feed.load(cfg.feed_dir, err)) throw std::runtime_error("feed: " + err);
    bio::Understanding und;
    const double lacc = bio::learn_accel(cfg.learn_ratio);
    und.build(feed, cfg.seed ^ 0x554e4452ull, lacc);
    bio::MemoryStore mem;
    mem.accel = lacc;
    const std::string mdir = cfg.memory_dir.empty() ? std::string("memory") : cfg.memory_dir;
    if (!mem.load(mdir, err)) throw std::runtime_error("memory: " + err);
    teach_memory_facts(mem, und);
    std::string tkind;
    bio::Utterance u;
    if (tool_request(cfg.say_text, tkind)) {
        u = run_tool_utterance(cfg.say_text, tkind, cfg, feed, mem, mdir, lacc);
    } else {
        bio::LanguageSystem lang;
        lang.init(feed, und, mem, nullptr, nullptr, cfg.seed, "");
        u = lang.respond(cfg.say_text, cfg.start_date);
    }
    std::string vnote;
    print_voice_result(cfg, u, vnote);
    if (!mem.save(mdir, err)) throw std::runtime_error("memory save: " + err);
    if (cfg.quiet) std::cout << bio::LanguageSystem::utterance_json(u) << "\n";
    else {
        std::cout << "you> " << cfg.say_text << "\nbio> " << u.reply << "\n";
        if (!vnote.empty()) std::cout << "(" << vnote << ")\n";
    }
    if (!cfg.report_path.empty()) {
        std::ofstream f(cfg.report_path);
        if (!f) throw std::runtime_error("cannot write say report: " + cfg.report_path);
        f << "{\"utterance\":" << bio::LanguageSystem::utterance_json(u) << ",\"voice\":\"" << vnote << "\",\"memory\":" << mem.json() << "}\n";
    }
    return 0;
}

int run_chat(const bio::Config& cfg) {
    bio::Feed feed;
    std::string err;
    if (!feed.load(cfg.feed_dir, err)) throw std::runtime_error("feed: " + err);
    bio::Understanding und;
    const double lacc = bio::learn_accel(cfg.learn_ratio);
    und.build(feed, cfg.seed ^ 0x554e4452ull, lacc);
    bio::MemoryStore mem;
    mem.accel = lacc;
    const std::string mdir = cfg.memory_dir.empty() ? std::string("memory") : cfg.memory_dir;
    if (!mem.load(mdir, err)) throw std::runtime_error("memory: " + err);
    teach_memory_facts(mem, und);
    bio::LanguageSystem lang;
    lang.init(feed, und, mem, nullptr, nullptr, cfg.seed, "");
    if (!cfg.quiet) std::cout << "chat with " << lang.name << " (persistent memory: " << mdir << "). Type /quit to leave.\n";
    std::string line;
    int turns = 0;
    while (true) {
        if (!cfg.quiet) { std::cout << "you> " << std::flush; }
        if (!std::getline(std::cin, line)) break;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        const std::string low = [&]() { std::string t = line; for (char& c : t) c = char(std::tolower(static_cast<unsigned char>(c))); return t; }();
        if (low == "/quit" || low == "/exit" || low == "quit" || low == "exit") break;
        if (low == "/memory") { std::cout << mem.json() << "\n"; continue; }
        if (low == "/self") {
            std::cout << mem.get_profile("self_description", "(no self profile yet; run a life with --memory DIR first)") << "\n";
            continue;
        }
        std::string tkind;
        bio::Utterance u = tool_request(line, tkind)
            ? run_tool_utterance(line, tkind, cfg, feed, mem, mdir, lacc)
            : lang.respond(line, cfg.start_date);
        std::string vnote;
        print_voice_result(cfg, u, vnote);
        if (cfg.quiet) std::cout << bio::LanguageSystem::utterance_json(u) << "\n";
        else {
            std::cout << "bio> " << u.reply << "\n";
            if (!vnote.empty()) std::cout << "(" << vnote << ")\n";
        }
        if (!mem.save(mdir, err)) std::cerr << "memory save failed: " << err << "\n";
        ++turns;
    }
    if (!mem.save(mdir, err)) throw std::runtime_error("memory save: " + err);
    if (!cfg.report_path.empty() && turns > 0) {
        std::ofstream f(cfg.report_path);
        if (f) f << "{\"turns\":" << turns << ",\"memory\":" << mem.json() << "}\n";
    }
    return 0;
}

int run_discover(const bio::Config& cfg) {
    std::string err;
    bio::DiscoveredLaw law;
    if (std::filesystem::exists(cfg.discover_target)) {
        std::ifstream f(cfg.discover_target, std::ios::binary);
        std::ostringstream ss;
        ss << f.rdbuf();
        const bio::Dataset d = bio::parse_csv(ss.str());
        if (d.rows() < 4 || d.cols.size() < 2) throw std::runtime_error("dataset needs a header row and at least 4 numeric rows");
        bio::EquationFinder ef;
        law = ef.discover(d, "", cfg.seed);
    } else {
        law = bio::lab_discover(cfg.discover_target, 10, cfg.seed, nullptr);
    }
    std::cout << law.json() << "\n";
    if (!cfg.report_path.empty()) {
        std::ofstream f(cfg.report_path);
        if (!f) throw std::runtime_error("cannot write discover report: " + cfg.report_path);
        f << law.json() << "\n";
    }
    return law.ok ? 0 : 2;
}

int run_invent(const bio::Config& cfg) {
    bio::Feed feed;
    std::string err;
    if (!feed.load(cfg.feed_dir, err)) throw std::runtime_error("feed: " + err);
    bio::Understanding und;
    und.build(feed, cfg.seed ^ 0x554e4452ull, bio::learn_accel(cfg.learn_ratio));
    bio::Inventor inv;
    inv.feed = &feed;
    inv.und = &und;
    const auto ideas = inv.invent(cfg.invent_brief, 3, cfg.seed);
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"brief\":\"" << cfg.invent_brief << "\",\"ideas\":[";
    for (size_t i = 0; i < ideas.size(); ++i) { if (i) o << ","; o << ideas[i].json(); }
    o << "]}";
    std::cout << o.str() << "\n";
    if (!cfg.report_path.empty()) {
        std::ofstream f(cfg.report_path);
        if (!f) throw std::runtime_error("cannot write invent report: " + cfg.report_path);
        f << o.str() << "\n";
    }
    return ideas.empty() ? 2 : 0;
}

int run_room(const bio::Config& cfg) {
    bio::Room room;
    room.initialize(cfg);
    const auto t0 = std::chrono::steady_clock::now();
    room.run(int(cfg.room_days));
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const std::string rp = cfg.report_path.empty() ? (room.dir + "/report.json") : cfg.report_path;
    {
        std::ofstream f(rp);
        if (!f) throw std::runtime_error("cannot write room report: " + rp);
        f << room.report_json() << "\n";
    }
    if (!cfg.quiet) {
        std::cout << std::fixed << std::setprecision(2) << "room: " << room.days.size() << " day(s) in " << wall << "s, dir " << room.dir << "\n";
        for (const auto& d : room.days) {
            std::cout << "  day " << d.day << " " << d.date << " tasks " << d.passed << "/" << d.tasks << " reward " << d.reward
                      << " | skill " << d.skill_kind << (d.skill_ok ? " ok" : " fail")
                      << " | discovery " << (d.discovery_ok ? d.discovered : std::string("none"))
                      << " | synth " << d.synth_task << (d.synth_ok ? " ok" : " fail")
                      << " | invention " << (d.invention_title.empty() ? std::string("-") : d.invention_title.substr(0, 40))
                      << " | retention " << (d.retention_ok ? "yes" : "n/a") << " | feel " << d.feeling << "\n";
            if (!d.inner_voice.empty()) std::cout << "    inner: " << d.inner_voice.substr(0, 160) << "\n";
        }
        std::cout << "  report -> " << rp << "\n";
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
        bio::Config cfg = bio::parse_config(argc, argv);
        if (cfg.memory_map_only) {
            bio::print_memory_plan(bio::compute_memory_plan(cfg));
            return 0;
        }
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        if (!cfg.quiet) {
            std::cout << "biobrain biophysical whole-brain embodied organism\n";
            bio::print_memory_plan(bio::compute_memory_plan(cfg));
            if (!cfg.see_image.empty()) {
                std::cout << "mode=see image=" << cfg.see_image << " eyes=" << cfg.eye_dir << "\n";
            } else if (cfg.life_days > 0 || cfg.life_years > 0 || !cfg.work_role.empty() || !cfg.ask.empty() || !cfg.tasks_path.empty()) {
                std::cout << "mode=" << ((cfg.life_days > 0 || cfg.life_years > 0) ? "life-2026" : "work-2026") << " neurons=" << cfg.neurons
                          << " feed=" << cfg.feed_dir << "\n";
            } else if (bio::is_tiered(cfg)) {
                std::cout << "backend=" << (cfg.require_cuda ? "CUDA" : "CPU-kernels") << " tiered neurons=" << cfg.neurons
                          << " atlas=" << cfg.atlas << " scenario=" << cfg.scenario << "\n";
            }
            if (bio::is_tiered(cfg) && cfg.require_cuda && !bio::cuda_compiled()) {
                std::cout << "tiered --cuda requested; this binary was built without CUDA. Rebuild with BIOBRAIN_ENABLE_CUDA=ON on the GPU host.\n";
                throw std::runtime_error("CUDA backend is not available in this build");
            }
            if (!bio::is_tiered(cfg) && cfg.require_cuda) {
                if (!bio::cuda_compiled()) {
                    std::cout << "CUDA backend requested; this binary was built without CUDA. Rebuild with BIOBRAIN_ENABLE_CUDA=ON on the A40 host.\n";
                    throw std::runtime_error("CUDA backend is not available in this build");
                }
                if (!bio::cuda_available()) {
                    throw std::runtime_error("CUDA backend requested but no CUDA device was found");
                }
            }
            if (!bio::is_tiered(cfg)) {
                std::cout << "backend=" << (cfg.require_cuda ? "CUDA" : "CPU") << " neurons=" << cfg.neurons << " grid=" << cfg.grid << " scenario=" << cfg.scenario << "\n";
            }
        }
        if (!cfg.see_image.empty()) return run_see(cfg);
        if (!cfg.skill_request.empty()) return run_skill(cfg);
        if (!cfg.mind_question.empty()) return run_mind(cfg);
        if (!cfg.discover_target.empty()) return run_discover(cfg);
        if (!cfg.invent_brief.empty()) return run_invent(cfg);
        if (cfg.room_days > 0) return run_room(cfg);
        if (cfg.chat) return run_chat(cfg);
        if (!cfg.say_text.empty()) return run_say(cfg);
        if (cfg.computer_use) return run_computer_use(cfg);
        if (cfg.life_days > 0 || cfg.life_years > 0) {
            bio::LifeSim life;
            life.initialize(cfg);
            std::string trace_path = cfg.report_path.empty() ? std::string("life_trace.jsonl") : cfg.report_path + ".trace.jsonl";
            std::string rp = cfg.report_path.empty() ? std::string("life_report.json") : cfg.report_path;
            auto wall0 = std::chrono::steady_clock::now();
            if (cfg.life_years > 0) {
                if (!cfg.quiet) std::cout << "life: living from birth to age " << cfg.life_years << " from " << cfg.start_date << " (focus every " << cfg.life_focus_every << " days, speed " << cfg.life_speed << " days/s, pc " << (life.use_pc ? life.pc.root() : std::string("off")) << ")\n";
                life.run_lifetime();
            } else {
                if (!cfg.quiet) std::cout << "life: living " << cfg.life_days << " day(s) from " << cfg.start_date << " with " << life.feed.items.size() << " curated real-world items\n";
                life.run(int(cfg.life_days));
            }
            double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
            life.write_report(rp, trace_path);
            if (!cfg.quiet) {
                std::cout << std::fixed << std::setprecision(3) << "life done wall=" << wall_s << "s days=" << life.days.size()
                          << " study_items=" << life.study_items_total << " remembered=" << life.remembered_total
                          << " slop_exposure=" << life.slop_exposure << " report=" << rp << " trace=" << trace_path << "\n";
                if (cfg.life_years > 0) {
                    std::cout << "  " << life.person_name << " lived " << std::setprecision(2)
                              << (double(life.death_age_days >= 0 ? life.death_age_days : life.age_days) / 365.25)
                              << " years (" << life.death_cause << "), qualification: " << life.qualification
                              << ", job: " << life.job_title << ", savings " << std::setprecision(0) << life.money
                              << " EUR, partner: " << (life.has_partner ? life.partner_name : std::string("none"))
                              << ", children: " << life.kids.size() << ", pc ops: " << life.pc.ops_done() << "\n";
                    std::cout << "  milestones: " << life.milestones.size() << ", story -> " << rp << ".story.txt\n";
                } else {
                    for (const auto& d : life.days) {
                        std::cout << "  " << d.date << " sleep=" << (d.sleep_min / 60) << "h study=" << d.study_items
                                  << " energy=" << d.energy_end << " mood=" << d.mood_end << " stress=" << d.stress_end
                                  << " fitness=" << d.fitness_end << " money=" << d.money_end
                                  << " mastery=" << d.mastery_sum << "\n";
                    }
                }
            }
            return 0;
        }
        if (!cfg.work_role.empty() || !cfg.ask.empty() || !cfg.tasks_path.empty()) {
            bio::WorkSim work;
            work.initialize(cfg);
            if (!cfg.ask.empty() && cfg.tasks_path.empty()) {
                work.run_single_ask();
                std::cout << work.ask_json() << "\n";
                if (!cfg.work_output.empty()) work.write_outputs();
                return 0;
            }
            if (!cfg.quiet) std::cout << "work: role=" << work.role << " business=" << work.biz.name << " shift=" << cfg.shift_hours << "h/day days=" << cfg.work_days << " tasks=" << work.tasks.size() << "\n";
            auto wall0 = std::chrono::steady_clock::now();
            work.run();
            double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
            std::string rp = cfg.report_path.empty() ? std::string("work_report.json") : cfg.report_path;
            {
                std::ofstream rf(rp);
                if (!rf) throw std::runtime_error("cannot write report: " + rp);
                rf << work.report_json() << "\n";
            }
            work.write_outputs();
            {
                std::ofstream tf(rp + ".trace.jsonl");
                for (const auto& l : work.trace_lines) tf << l << "\n";
            }
            if (!cfg.quiet) {
                std::cout << std::fixed << std::setprecision(3) << "work done wall=" << wall_s << "s days=" << work.days.size()
                          << " served=" << work.served_orders << " missed=" << work.missed_orders
                          << " revenue=" << work.revenue << " costs=" << work.costs << " profit=" << work.profit
                          << " wage=" << work.wage_total << " mastered=" << work.mastery_trade
                          << " learned_items=" << work.learned_items << " report=" << rp << "\n";
            }
            return 0;
        }
        if (bio::is_tiered(cfg)) return run_human(cfg);
        bio::Brain brain;
        brain.initialize(cfg);
        if (!cfg.load_path.empty()) {
            brain.load_checkpoint(cfg.load_path);
            if (!cfg.quiet) std::cout << "loaded checkpoint " << cfg.load_path << "\n";
        }
        bio::ScenarioRunner runner;
        runner.initialize(brain, cfg);
        std::unique_ptr<bio::ViewerServer> viewer;
        if (cfg.viewer) {
            viewer = std::make_unique<bio::ViewerServer>();
            std::string err;
            if (!viewer->start(cfg.port, cfg.web_root, err)) {
                throw std::runtime_error("viewer failed to start: " + err);
            }
            viewer->set_max_speed(cfg.realtime_factor <= 0.0);
            std::cout << "viewer: http://localhost:" << cfg.port << "/  (websocket /ws)\n";
        }
        double duration_s = runner.duration_for(cfg);
        if (duration_s <= 0.0 && !cfg.viewer) duration_s = 10.0;
        std::string report_path = cfg.report_path;
        if (report_path.empty() && cfg.scenario != "free") report_path = "report_" + cfg.scenario + ".json";
        const double end_ms = duration_s > 0.0 ? duration_s * 1000.0 : -1.0;
        const double dt_ms = 0.5;
        double next_periodic_cp_s = cfg.checkpoint_every_s;
        double next_log_s = 5.0;
        auto wall_base = std::chrono::steady_clock::now();
        double sim_base_ms = brain.time_ms;
        auto last_pub = std::chrono::steady_clock::now() - std::chrono::milliseconds(100);
        bool was_paused = false;
        bool was_max = cfg.realtime_factor <= 0.0;
        while (!g_stop.load()) {
            double factor = cfg.realtime_factor;
            if (viewer) {
                for (const auto& cmd : viewer->drain_commands()) apply_viewer_command(brain, cmd);
                bool paused = viewer->paused();
                bool maxspd = viewer->max_speed();
                factor = maxspd ? 0.0 : cfg.realtime_factor;
                if (paused != was_paused || maxspd != was_max) {
                    wall_base = std::chrono::steady_clock::now();
                    sim_base_ms = brain.time_ms;
                }
                was_paused = paused;
                was_max = maxspd;
                if (paused) {
                    auto now = std::chrono::steady_clock::now();
                    if (now - last_pub >= std::chrono::milliseconds(40)) {
                        viewer->publish(brain);
                        last_pub = now;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(8));
                    continue;
                }
            }
            if (end_ms > 0.0 && brain.time_ms + 1e-6 >= end_ms) break;
            brain.step(float(dt_ms));
            runner.step(brain, cfg);
            if (factor > 0.0) {
                double target_s = (brain.time_ms - sim_base_ms) * 0.001 / factor;
                auto now = std::chrono::steady_clock::now();
                double elapsed_s = std::chrono::duration<double>(now - wall_base).count();
                if (target_s > elapsed_s) {
                    std::this_thread::sleep_for(std::chrono::duration<double>(target_s - elapsed_s));
                }
            }
            if (cfg.checkpoint_every_s > 0.0 && brain.time_ms * 0.001 >= next_periodic_cp_s) {
                std::string cp = cfg.save_path.empty() ? "checkpoint.bin" : cfg.save_path;
                brain.save_checkpoint(cp);
                next_periodic_cp_s += cfg.checkpoint_every_s;
            }
            if (!cfg.quiet && brain.time_ms * 0.001 >= next_log_s) {
                brain.print_status();
                next_log_s += 5.0;
            }
            if (viewer) {
                auto now = std::chrono::steady_clock::now();
                if (now - last_pub >= std::chrono::milliseconds(33)) {
                    viewer->publish(brain);
                    last_pub = now;
                }
            }
        }
        if (viewer) viewer->stop();
        runner.write_report(report_path, brain);
        if (!cfg.save_path.empty()) brain.save_checkpoint(cfg.save_path);
        if (!cfg.quiet) {
            brain.print_status();
            std::cout << "report=" << report_path << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
