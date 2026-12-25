#include "biobrain/work.hpp"
#include "biobrain/math.hpp"
#include "biobrain/world.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace bio {

namespace {

double clamp_d(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

std::string jesc(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (static_cast<unsigned char>(c) < 0x20) o.push_back(' ');
        else o.push_back(c);
    }
    return o;
}

std::string lower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}

std::string w_json_string(const std::string& line, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return {};
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return {};
    ++p;
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    if (p >= line.size() || line[p] != '"') return {};
    ++p;
    std::string out;
    while (p < line.size()) {
        char c = line[p++];
        if (c == '"') break;
        if (c != '\\') { out.push_back(c); continue; }
        if (p >= line.size()) break;
        char e = line[p++];
        if (e == 'n') out.push_back('\n');
        else if (e == 't') out.push_back('\t');
        else if (e == 'r') out.push_back('\r');
        else if (e == 'u') {
            if (p + 4 <= line.size()) {
                unsigned cp = 0;
                for (int i = 0; i < 4; ++i) {
                    char h = line[p + size_t(i)];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= unsigned(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= unsigned(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= unsigned(h - 'A' + 10);
                }
                out.push_back(cp < 128 ? char(cp) : '?');
                p += 4;
            }
        } else out.push_back(e);
    }
    return out;
}

BusinessSpec make_biz(const std::string& key) {
    BusinessSpec b;
    b.key = key;
    if (key == "bookshop") {
        b.name = "Page & Print Bookshop";
        b.product = "book";
        b.price = 16.0; b.unit_cost = 7.0; b.rent_per_day = 60.0; b.wage_per_hour = 18.0;
        b.base_demand_per_hour = 2.4; b.capacity_per_hour = 4.0; b.weekend_factor = 1.25; b.rain_factor = 1.15;
        b.trade_terms = {"library", "literature", "poetry", "newspaper", "history", "education", "philosophy", "printing", "architecture", "wikipedia"};
    } else if (key == "tutoring") {
        b.name = "Northlight Tutoring Studio";
        b.product = "lesson";
        b.price = 32.0; b.unit_cost = 4.0; b.rent_per_day = 25.0; b.wage_per_hour = 20.0;
        b.base_demand_per_hour = 1.3; b.capacity_per_hour = 2.5; b.weekend_factor = 0.8; b.rain_factor = 1.0;
        b.trade_terms = {"calculus", "algebra", "statistics", "probability", "education", "algorithm", "information", "learning", "geometry", "physics"};
    } else if (key == "repair") {
        b.name = "Fixwell Repair Bench";
        b.product = "repair";
        b.price = 38.0; b.unit_cost = 11.0; b.rent_per_day = 35.0; b.wage_per_hour = 19.0;
        b.base_demand_per_hour = 1.5; b.capacity_per_hour = 2.2; b.weekend_factor = 0.9; b.rain_factor = 1.0;
        b.trade_terms = {"battery", "solar", "photovoltaic", "computer", "internet", "operating", "database", "compiler", "cryptography", "semiconductor"};
    } else if (key == "studio") {
        b.name = "Bright Pixel Studio";
        b.product = "project";
        b.price = 140.0; b.unit_cost = 22.0; b.rent_per_day = 35.0; b.wage_per_hour = 26.0;
        b.base_demand_per_hour = 1.2; b.capacity_per_hour = 2.4; b.weekend_factor = 0.85; b.rain_factor = 1.0;
        b.trade_terms = {"software", "algorithm", "compiler", "programming", "physics", "experiment", "design", "architecture", "internet", "cryptography", "statistics", "mathematics"};
    } else {
        b.name = "Morning Loaf Bakery";
        b.product = "loaf";
        b.price = 4.8; b.unit_cost = 1.3; b.rent_per_day = 45.0; b.wage_per_hour = 17.0;
        b.base_demand_per_hour = 9.0; b.capacity_per_hour = 12.0; b.weekend_factor = 1.15; b.rain_factor = 0.85;
        b.trade_terms = {"nutrition", "diet", "cooking", "coffee", "tea", "hygiene", "supply", "demand", "inflation", "health"};
    }
    return b;
}

}

const char* work_act_name(WorkAct a) {
    switch (a) {
        case WorkAct::Serve: return "serve";
        case WorkAct::Produce: return "produce";
        case WorkAct::Stock: return "stock";
        case WorkAct::Learn: return "learn";
        case WorkAct::Market: return "market";
        case WorkAct::Rest: return "rest";
        default: return "unknown";
    }
}

double WorkSim::mastery_of(const std::string& topic) const {
    for (size_t i = 0; i < mastery_topics.size(); ++i) if (mastery_topics[i] == topic) return mastery[i];
    return 0.0;
}

double& WorkSim::mastery_ref(const std::string& topic) {
    for (size_t i = 0; i < mastery_topics.size(); ++i) if (mastery_topics[i] == topic) return mastery[i];
    mastery_topics.push_back(topic);
    mastery.push_back(0.0);
    return mastery.back();
}

double WorkSim::avg_mastery() const {
    if (mastery.empty()) return 0.0;
    double s = 0.0;
    for (double m : mastery) s += m;
    return s / double(mastery.size());
}

void WorkSim::initialize(const Config& cfg) {
    config = cfg;
    role = cfg.work_role.empty() ? "owner" : cfg.work_role;
    biz = make_biz(cfg.business);
    std::string err;
    if (!feed.load(cfg.feed_dir, err)) throw std::runtime_error("feed: " + err);
    brain.config = cfg;
    brain.external_body = true;
    brain.initialize(cfg);
    use_pc = false;
    if (!cfg.pc_dir.empty()) {
        std::string perr;
        if (!pc.init(cfg.pc_dir, perr)) throw std::runtime_error("pc: " + perr);
        use_pc = true;
        std::string err;
        if (!pc.exists("business/ledger.csv")) pc.write_file("business/ledger.csv", "date,orders_served,orders_missed,revenue,costs,profit,wage,reputation,mastery_trade\n", err);
    }
    skills.feed = &feed;
    skills.seed = cfg.seed ^ 0x534b494c4cull;
    skills.book.accel = learn_accel(cfg.learn_ratio);
    agent.init(cfg.seed ^ 0x4147454e54ull);
    studio = biz.key == "studio";
    if (studio && !use_pc) {
        std::string perr;
        if (pc.init("studio_workspace", perr)) use_pc = true;
    }
    skills.pc = use_pc ? &pc : nullptr;
    if (use_pc) {
        std::string werr;
        if (!pc.exists("business/studio.md")) {
            std::ostringstream sm;
            sm << "# " << biz.name << "\n\nRole: " << role << "\nBusiness: " << biz.key << "\nProduct: " << biz.product
               << " at " << biz.price << " EUR\nBrief: " << cfg.brief << "\nSkills: code, science, design, web, data, writing, qa\n";
            pc.write_file("business/studio.md", sm.str(), werr);
        }
    }
    seen.assign(feed.items.size(), 0);
    for (size_t i = 0; i < feed.items.size(); ++i) mastery_ref(feed.items[i].topic) = 0.0;
    const std::string b = lower(cfg.brief);
    auto has = [&](const char* w) { return b.find(w) != std::string::npos; };
    if (has("learn") || has("study") || has("knowledge") || has("quality") || has("skill")) bias[int(WorkAct::Learn)] += 1.2;
    if (has("serve") || has("customer") || has("answer") || has("task") || has("client")) bias[int(WorkAct::Serve)] += 1.2;
    if (has("produce") || has("make") || has("bake") || has("stock") || has("inventory") || has("supply")) bias[int(WorkAct::Produce)] += 0.6;
    if (has("supply") || has("stock") || has("inventory")) bias[int(WorkAct::Stock)] += 0.8;
    if (has("market") || has("grow") || has("promote") || has("customers")) bias[int(WorkAct::Market)] += 1.0;
    if (has("rest") || has("calm") || has("sustainable") || has("health")) bias[int(WorkAct::Rest)] += 0.8;
    if (!cfg.tasks_path.empty()) load_tasks(cfg.tasks_path);
    if (!cfg.ask.empty()) {
        WorkTask t;
        t.id = "ask1";
        t.kind = "ask";
        t.question = cfg.ask;
        tasks.push_back(t);
    }
    if (role == "employee") cash = 0.0;
}

void WorkSim::load_tasks(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open tasks file: " + path);
    std::string line;
    int n = 0;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        WorkTask t;
        if (line.find('{') != std::string::npos) {
            t.id = w_json_string(line, "id");
            t.question = w_json_string(line, "question");
            if (t.question.empty()) t.question = w_json_string(line, "text");
            if (t.question.empty()) t.question = w_json_string(line, "prompt");
            t.kind = w_json_string(line, "kind");
        } else {
            t.question = line;
        }
        if (t.question.empty()) continue;
        if (t.id.empty()) t.id = "task" + std::to_string(n + 1);
        if (t.kind.empty()) t.kind = "question";
        tasks.push_back(t);
        ++n;
    }
    if (tasks.empty()) throw std::runtime_error("tasks file has no requests: " + path);
}

bool WorkSim::answer_text(const std::string& question, WorkOut& out) {
    out.question = question;
    out.answer.clear();
    out.source_title.clear();
    out.source_url.clear();
    out.confidence = 0.0;
    out.refused = false;
    if (Feed::is_brainrot(question)) {
        out.refused = true;
        out.answer = "Declined: this request is outside the curated non-brainrot information policy.";
        ++refused_slop;
        return false;
    }
    const auto terms = Feed::tokenize(question);
    if (terms.empty()) {
        out.answer = "Not enough grounded knowledge in the curated feed to answer this.";
        return false;
    }
    std::vector<float> scores;
    const auto idx = feed.retrieve(terms, 3, &scores);
    if (idx.empty() || scores.empty() || scores[0] < 1.0f) {
        out.answer = "Not enough grounded knowledge in the curated feed to answer this.";
        return false;
    }
    const FeedItem& it = feed.items[idx[0]];
    const std::string& ext = it.extract;
    std::string ans;
    size_t i = 0;
    int sent = 0;
    while (i < ext.size() && ans.size() < 230 && sent < 2) {
        const size_t dot = ext.find(". ", i);
        if (dot == std::string::npos) {
            ans += ext.substr(i, std::min<size_t>(ext.size() - i, 240));
            break;
        }
        ans += ext.substr(i, dot - i + 1);
        ans.push_back(' ');
        i = dot + 2;
        ++sent;
    }
    if (ans.size() > 300) ans.resize(300);
    while (!ans.empty() && ans.back() == ' ') ans.pop_back();
    out.answer = ans + " [" + it.title + " - " + it.url + "]";
    out.source_title = it.title;
    out.source_url = it.url;
    double conf = double(scores[0]) / (double(scores[0]) + 5.0);
    conf *= 0.75 + 0.25 * std::min(1.0, mastery_trade * 2.0);
    conf *= 0.85 + 0.15 * std::min(1.0, brain.metrics.learning_drive);
    out.confidence = clamp_d(conf, 0.0, 1.0);
    double& tm = mastery_ref(it.topic);
    tm = clamp_d(tm + 0.004 + 0.006 * brain.metrics.learning_drive, 0.0, 1.0);
    mastery_trade = clamp_d(mastery_trade + 0.004 + 0.006 * brain.metrics.learning_drive, 0.0, 1.0);
    return true;
}

void WorkSim::complete_task(size_t ti, int di, int slot_i) {
    WorkTask& t = tasks[ti];
    WorkOut o;
    o.day = di;
    o.slot = slot_i;
    o.id = t.id;
    o.kind = t.kind.empty() ? "question" : t.kind;
    const bool explicit_skill = o.kind == "code" || o.kind == "science" || o.kind == "design" || o.kind == "web" ||
                                o.kind == "data" || o.kind == "writing" || o.kind == "qa";
    bool did_skill = false;
    if (studio || explicit_skill) {
        const std::string hint = explicit_skill ? o.kind : std::string();
        SkillResult res;
        std::string serr;
        skills.pc = use_pc ? &pc : nullptr;
        if (studio) {
            agent.run_task(hint, t.question, skills, use_pc ? &pc : nullptr, res, serr);
        } else {
            res = skills.do_task(t.question, hint, "");
        }
        artifacts.push_back(res);
        o.skill = res.kind_name;
        o.files = res.files;
        o.answer = res.answer;
        o.source_title = res.source_title;
        o.source_url = res.source_url;
        o.confidence = res.confidence;
        o.refused = !res.ok && res.verification == "refused";
        if (o.refused) ++refused_slop;
        mastery_trade = clamp_d(mastery_trade + (res.ok ? 0.01 + 0.01 * brain.metrics.learning_drive : 0.001), 0.0, 1.0);
        did_skill = true;
    } else {
        answer_text(t.question, o);
    }
    (void)did_skill;
    t.done = true;
    t.refused = o.refused;
    t.answer = o.answer;
    t.source_title = o.source_title;
    t.source_url = o.source_url;
    t.confidence = o.confidence;
    t.day = di;
    t.slot = slot_i;
    outputs.push_back(o);
    if (use_pc) {
        std::string err;
        std::ostringstream md;
        md << "# " << t.id << "\n\nRequest: " << t.question << "\n\n";
        if (!o.skill.empty()) md << "Skill: " << o.skill << "\n\n";
        md << o.answer << "\n\nSource: " << o.source_title << " " << o.source_url
           << "\nConfidence: " << o.confidence << "\nRefused: " << (o.refused ? "yes" : "no") << "\n";
        if (!o.files.empty()) {
            md << "\nFiles:\n";
            for (const auto& f : o.files) md << "- " << f << "\n";
        }
        pc.write_file("business/answers/" + t.id + ".md", md.str(), err);
    }
}

void WorkSim::make_studio_question(int di, int slot_i) {
    static const char* code_q[] = {
        "write a python fizzbuzz program", "write python code for primes below 200", "write python code for fibonacci up to 25",
        "write python code for factorial 12", "write python code for gcd", "write python code for palindrome check",
        "write python code for binary search", "write python code to sort numbers", "write python code for matrix multiply",
        "write python code for word count", "write python code for temperature conversion"};
    static const char* sci_q[] = {
        "simulate projectile motion v0=25 angle 40", "simulate a pendulum length 1.2 theta 25", "science report on ohm circuit v=12 r=6",
        "science report on carbon dating after 10000", "science report on ideal gas n=1 t=300 v=24.8", "simulate logistic population r=0.3 k=1000 t=50",
        "science report on free fall height 20", "science report on snell refraction n1=1 n2=1.33 angle 30"};
    const uint64_t h = hash_u64(config.seed ^ (uint64_t(di) * 0x9E3779B97F4A7C15ull + uint64_t(slot_i) * 0xBF58476D1CE4E5B9ull + uint64_t(customer_questions) * 0x94D049BB133111EBull));
    size_t pick = feed.items.empty() ? 0 : size_t(h % feed.items.size());
    if (feed.items.empty()) pick = 0;
    const std::string title = feed.items.empty() ? std::string("Science") : feed.items[pick].title;
    auto first_words = [](const std::string& s, size_t n) {
        std::istringstream is(s);
        std::string w, o;
        size_t k = 0;
        while (is >> w && k < n) { if (k) o.push_back(' '); o += w; ++k; }
        return o;
    };
    WorkTask t;
    t.id = "customer_" + std::to_string(di) + "_" + std::to_string(slot_i);
    const int kind = int(h >> 8) % 6;
    if (kind == 0) {
        t.kind = "code";
        t.question = code_q[(h >> 16) % (sizeof(code_q) / sizeof(code_q[0]))];
    } else if (kind == 1) {
        t.kind = "science";
        t.question = sci_q[(h >> 16) % (sizeof(sci_q) / sizeof(sci_q[0]))];
    } else if (kind == 2) {
        t.kind = "web";
        t.question = "design a responsive website for " + first_words(title, 3);
    } else if (kind == 3) {
        t.kind = "design";
        t.question = "create a brand logo and design system for " + first_words(title, 2);
    } else if (kind == 4) {
        t.kind = "data";
        std::ostringstream d;
        d << "analyze data:";
        for (int k = 0; k < 8; ++k) d << (k ? ", " : " ") << (5 + int((h >> (4 * k)) & 0x7fu));
        t.question = d.str();
    } else if (kind == 5) {
        t.kind = (h >> 20) % 3 == 0 ? "writing" : "qa";
        t.question = t.kind == "writing" ? ("summarize " + title) : ("Customer question about " + title + ": what are the key facts I should know?");
    } else {
        t.kind = "qa";
        t.question = "Customer question about " + title + ": what are the key facts I should know?";
    }
    tasks.push_back(t);
    ++customer_questions;
}

void WorkSim::make_customer_question(int di, int slot_i) {
    if (studio) { make_studio_question(di, slot_i); return; }
    if (feed.items.empty()) return;
    auto terms = Feed::tokenize(biz.name + " customer " + [&]() {
        std::string s;
        for (const auto& w : biz.trade_terms) s += w + " ";
        return s;
    }());
    const auto idx = feed.retrieve(terms, 40, nullptr);
    size_t pick = 0;
    const uint64_t h = hash_u64(config.seed ^ (uint64_t(di) * 0x9E3779B97F4A7C15ull + uint64_t(slot_i) * 0xBF58476D1CE4E5B9ull + uint64_t(customer_questions) * 0x94D049BB133111EBull));
    if (!idx.empty()) pick = idx[h % idx.size()];
    else pick = h % feed.items.size();
    const FeedItem& it = feed.items[pick];
    WorkTask t;
    t.id = "customer_" + std::to_string(di) + "_" + std::to_string(slot_i);
    t.kind = "customer";
    t.question = "Customer question about " + it.title + ": what are the key facts I should know?";
    tasks.push_back(t);
    ++customer_questions;
}

WorkAct WorkSim::choose_act(double hour, double progress) {
    (void)hour;
    (void)progress;
    const MotorCommand mc = brain.decode_motor();
    const double drive = brain.metrics.learning_drive;
    const double da = brain.metrics.dopamine;
    const double fat = brain.metrics.fatigue;
    int pending_tasks = 0;
    for (const auto& t : tasks) if (!t.done) ++pending_tasks;
    double s[int(WorkAct::Count)]{};
    const double sellable = (inventory > 0.5 && pending_demand > 0)
                                ? 0.28 * double(std::min({double(pending_demand), inventory, 8.0}))
                                : 0.0;
    const double task_pull = pending_tasks > 0 ? (0.9 + 0.3 * double(std::min(pending_tasks, 3))) : 0.0;
    const double stock_gap = std::max(0.0, 18.0 - inventory);
    s[int(WorkAct::Serve)] = 0.45 + sellable + task_pull + 1.0 * bias[int(WorkAct::Serve)] + 0.4 * mc.push + 0.3 * mc.vocal_amp + 0.2 * mc.forward;
    s[int(WorkAct::Produce)] = 0.35 + 1.8 * stock_gap / 18.0 + (supplies > 4.0 ? 0.35 : -0.6) +
                               0.9 * bias[int(WorkAct::Produce)] + 0.4 * mc.forward + 0.25 * mc.turn_left;
    s[int(WorkAct::Stock)] = (supplies < 14.0 ? 1.6 : 0.08) + 0.8 * bias[int(WorkAct::Stock)] + 0.2 * mc.push;
    s[int(WorkAct::Learn)] = 0.45 + 0.9 * drive + (mastery_trade < 0.5 ? 0.5 : 0.15) + 0.9 * bias[int(WorkAct::Learn)] +
                             0.4 * mc.gaze_left + 0.25 * mc.gaze_right + 0.15 * da;
    s[int(WorkAct::Market)] = 0.22 + (reputation < 0.85 ? 0.55 : 0.2) + 0.9 * bias[int(WorkAct::Market)] + 0.3 * mc.turn_right + 0.2 * da;
    s[int(WorkAct::Rest)] = 1.7 * stress + 0.8 * fat + 0.7 * bias[int(WorkAct::Rest)] + 0.35 * mc.backward + (energy < 0.35 ? 0.9 : 0.0);
    WorkAct best = WorkAct::Serve;
    double bs = -1e9;
    for (int a = 0; a < int(WorkAct::Count); ++a) {
        const double noise = 0.32 * double(hash_u64(config.seed ^ (uint64_t(config.work_days) * 7u + uint64_t(slots_done) * 0x9E3779B97F4A7C15ull + uint64_t(a) * 0xBF58476D1CE4E5B9ull)) & 0xffffu) / 65535.0;
        if (s[a] + noise > bs) { bs = s[a] + noise; best = WorkAct(a); }
    }
    return best;
}

void WorkSim::do_slot(WorkAct act, int di, int slot_i, double hour, double progress) {
    (void)hour;
    const double slot_h = config.shift_hours / double(std::max(1, int(std::round(config.shift_hours * 6.0))));
    const double date_temp = feed.weather_for(date_add_iso(config.start_date, di)) ? feed.temp_for(date_add_iso(config.start_date, di)) : feed.climate_temp(date_add_iso(config.start_date, di));
    const float precip = feed.precip_for(date_add_iso(config.start_date, di));
    float light = 0.55f, speech = 0.08f, music = 0.05f, smell = 0.05f, move = 0.12f;
    if (config.business == "bakery") { smell = 0.6f; music = 0.06f; }
    else if (config.business == "bookshop") { smell = 0.1f; light = 0.5f; }
    else if (config.business == "tutoring") { speech = 0.3f; light = 0.55f; }
    else { move = 0.3f; }
    if (act == WorkAct::Serve) speech = std::max(speech, 0.42f);
    if (act == WorkAct::Rest) { speech = 0.02f; music = 0.2f; light = 0.35f; }
    if (precip > 50.0f) light *= 0.85f;
    (void)date_temp;
    set_external_frame(brain, light, speech, music, smell, move, float(stress * 0.1));
    set_body_vitals(brain, energy - 0.1 * stress, 0.95);
    brain.sleeping = false;
    brain.adeno = clamp_d(0.12 + 0.55 * progress, 0.05, 0.9);
    const double s0 = brain.metrics.spikes_cold + brain.metrics.spikes_warm + brain.metrics.spikes_hot;
    const uint32_t ticks = uint32_t(std::max(2.0, std::round(config.shift_neural_ms * 2.0)));
    for (uint32_t t = 0; t < ticks; ++t) brain.step(0.5f);
    neural_ms += double(ticks) * 0.5;
    (void)s0;
    const double drive = brain.metrics.learning_drive;
    WorkDay& d = days.back();
    const double day_factor = (date_weekday(date_add_iso(config.start_date, di)) == 0 || date_weekday(date_add_iso(config.start_date, di)) == 6) ? biz.weekend_factor : 1.0;
    const double rain_factor = precip > 50.0f ? biz.rain_factor : 1.0;
    const double lam = biz.base_demand_per_hour * day_factor * rain_factor * (reputation / 0.6) * (1.0 + marketing_boost) * slot_h;
    const uint64_t h = hash_u64(config.seed ^ (uint64_t(di) * 0x9E3779B97F4A7C15ull + uint64_t(slot_i) * 0xBF58476D1CE4E5B9ull + 0xABCDull));
    const double u = double(h & 0xffffu) / 65535.0;
    int arrivals = int(lam * 0.6);
    if (u < lam - double(arrivals)) ++arrivals;
    pending_demand += arrivals;
    d.orders_arrived += arrivals;

    if (act == WorkAct::Serve) {
        double cap = biz.capacity_per_hour * slot_h * (0.6 + 0.4 * mastery_trade) * (0.95 + 0.25 * drive);
        if (cap < 0.3) cap = 0.3;
        const double sellable = std::min({double(pending_demand), inventory, cap});
        sell_buf += sellable;
        int sales = int(sell_buf + 1e-9);
        if (sales > pending_demand) sales = pending_demand;
        if (sales > int(inventory)) sales = int(inventory);
        if (sales > 0) sell_buf -= double(sales);
        if (sales > 0) {
            const double q = 0.85 + 0.3 * (0.3 + 0.5 * mastery_trade + 0.2 * std::min(1.0, reputation));
            const double rev = double(sales) * biz.price * q;
            revenue += rev;
            if (role == "owner") cash += rev;
            inventory -= double(sales);
            pending_demand -= sales;
            served_orders += sales;
            d.orders_served += sales;
            reputation = clamp_d(reputation + 0.004 * double(sales), 0.1, 1.3);
            brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Dopamine), 0.06f);
        }
        bool any_pending = false;
        for (const auto& tt : tasks) if (!tt.done) any_pending = true;
        if (!any_pending) make_customer_question(di, slot_i);
        int done_here = 0;
        for (size_t k = 0; k < tasks.size() && done_here < 2; ++k) {
            if (tasks[k].done) continue;
            complete_task(k, di, slot_i);
            ++done_here;
        }
        stress = clamp_d(stress + 0.012, 0.0, 1.0);
        energy = clamp_d(energy - 0.02, 0.0, 1.0);
    } else if (act == WorkAct::Produce) {
        double made = biz.capacity_per_hour * slot_h * (0.5 + 0.6 * mastery_trade) * (0.9 + 0.2 * drive);
        made = std::min(made, supplies * 1.5);
        if (made < 0.0) made = 0.0;
        inventory += made;
        supplies -= made * 0.6;
        prod_acc += made;
        const int whole = int(prod_acc + 1e-9);
        produced += whole;
        prod_acc -= double(whole);
        brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Dopamine), 0.04f);
        stress = clamp_d(stress + 0.008, 0.0, 1.0);
        energy = clamp_d(energy - 0.03, 0.0, 1.0);
    } else if (act == WorkAct::Stock) {
        supplies += 30.0;
        const double cost = 30.0 * biz.unit_cost * 0.65;
        costs += cost;
        if (role == "owner") cash -= cost;
        energy = clamp_d(energy - 0.01, 0.0, 1.0);
    } else if (act == WorkAct::Learn) {
        if (!feed.items.empty()) {
            auto terms = Feed::tokenize([&]() {
                std::string s;
                for (const auto& w : biz.trade_terms) s += w + " ";
                return s;
            }());
            const auto idx = feed.retrieve(terms, 24, nullptr);
            size_t pick = 0;
            const uint64_t hh = hash_u64(config.seed ^ (uint64_t(learned_items + 1) * 0x9E3779B97F4A7C15ull ^ uint64_t(di) * 17u));
            if (!idx.empty()) pick = idx[hh % idx.size()];
            else pick = hh % feed.items.size();
            const FeedItem& it = feed.items[pick];
            ++seen[pick];
            ++learned_items;
            d.learned_items++;
            if (use_pc) {
                std::string err;
                const std::string rel = "business/notes/" + it.topic + "/" + it.id + ".md";
                if (!pc.exists(rel)) pc.write_file(rel, "# " + it.title + "\n\n" + it.url + "\n\nLearned day " + std::to_string(di) + "\n\n" + it.extract.substr(0, 2000) + "\n", err);
            }
            mastery_ref(it.topic) = clamp_d(mastery_of(it.topic) + 0.015 + 0.02 * drive, 0.0, 1.0);
            mastery_trade = clamp_d(mastery_trade + 0.015 + 0.02 * drive, 0.0, 1.0);
            brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Dopamine), 0.07f);
            brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Acetylcholine), 0.08f);
        }
        stress = clamp_d(stress - 0.01, 0.0, 1.0);
        energy = clamp_d(energy - 0.015, 0.0, 1.0);
    } else if (act == WorkAct::Market) {
        marketing_boost = std::min(0.6, marketing_boost + 0.18);
        const double cost = 8.0;
        costs += cost;
        if (role == "owner") cash -= cost;
        reputation = clamp_d(reputation + 0.012, 0.1, 1.3);
        energy = clamp_d(energy - 0.02, 0.0, 1.0);
        stress = clamp_d(stress + 0.01, 0.0, 1.0);
    } else if (act == WorkAct::Rest) {
        stress = clamp_d(stress - 0.2, 0.0, 1.0);
        energy = clamp_d(energy + 0.07, 0.0, 1.0);
        brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Serotonin), 0.08f);
    }
    stress = clamp_d(stress + 0.01 * (0.5 + progress), 0.0, 1.0);
    if (stress > 0.65) brain.inject_chem(uint32_t(Region::AmygdalaHypothalamus), uint32_t(Chemical::Cortisol), 0.05f);
    d.minutes[int(act)] += int(std::round(slot_h * 60.0));
    d.shift_hours = config.shift_hours;
    d.awake_continuous_h = progress * config.shift_hours;
    ++slots_done;
}

void WorkSim::shift_sleep(int di, WorkDay& d) {
    set_external_frame(brain, 0.01f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    set_body_vitals(brain, 0.9, 1.0);
    brain.sleeping = true;
    brain.adeno = 0.9;
    const int ticks = std::max(8, int(std::round(config.shift_neural_ms * 2.0 * 4.0)));
    const double cs0 = double(brain.metrics.consolidated);
    for (int t = 0; t < ticks; ++t) brain.step(0.5f);
    neural_ms += double(ticks) * 0.5;
    d.sleep_consolidation_min = 8.0 * 60.0;
    d.consolidated = double(brain.metrics.consolidated) - cs0;
    brain.sleeping = false;
    brain.adeno = 0.12;
    energy = clamp_d(energy + 0.35, 0.0, 1.0);
    stress = clamp_d(stress * 0.6, 0.0, 1.0);
    sleep_debt = clamp_d(sleep_debt - 0.5, 0.0, 8.0);
    (void)di;
}

void WorkSim::run_day(int di) {
    WorkDay d;
    d.date = date_add_iso(config.start_date, di);
    d.weekday = date_weekday(d.date);
    d.temp_c = feed.temp_for(d.date);
    d.precip = feed.precip_for(d.date);
    d.shift_hours = config.shift_hours;
    days.push_back(d);
    pending_demand = 0;
    marketing_boost *= 0.75;
    const int slots = std::max(1, int(std::round(config.shift_hours * 6.0)));
    const double rev0 = revenue, cost0 = costs, cash0 = cash, profit0 = profit;
    const double sp0 = brain.metrics.spikes_cold + brain.metrics.spikes_warm + brain.metrics.spikes_hot;
    const double ls0 = double(brain.metrics.learned_synapses);
    const double cs0 = double(brain.metrics.consolidated);
    int done_before = 0;
    for (const auto& t : tasks) if (t.done) ++done_before;
    for (int si = 0; si < slots; ++si) {
        const double progress = double(si + 1) / double(slots);
        const double hour = 9.0 + config.shift_hours * (double(si) + 0.5) / double(slots);
        WorkAct act = choose_act(hour, progress);
        do_slot(act, di, si, hour, progress);
    }
    WorkDay& cur = days.back();
    missed_orders += pending_demand;
    cur.orders_missed += pending_demand;
    pending_demand = 0;
    if (role == "owner") {
        costs += biz.rent_per_day;
        cash -= biz.rent_per_day;
        profit = revenue - costs;
        cur.profit = profit - profit0;
        cur.wage = 0.0;
    } else {
        const double perf = clamp_d(0.7 + 0.3 * mastery_trade + 0.2 * reputation - 0.2 * stress, 0.4, 1.25);
        const double w = biz.wage_per_hour * config.shift_hours * perf;
        wage_total += w;
        profit = revenue - costs;
        cur.wage = w;
        cur.profit = profit - profit0;
    }
    cur.revenue = revenue - rev0;
    cur.costs = costs - cost0;
    cur.cash_end = cash - cash0;
    cur.tasks_done = 0;
    for (const auto& t : tasks) if (t.done) ++cur.tasks_done;
    cur.tasks_done -= done_before;
    cur.learned_items = learned_items;
    cur.mastery_trade_end = mastery_trade;
    cur.stress_end = stress;
    cur.energy_end = energy;
    cur.reputation_end = reputation;
    cur.awake_continuous_h = config.shift_hours;
    shift_sleep(di, cur);
    if (use_pc) {
        std::string err;
        std::ostringstream csv;
        csv << std::fixed << std::setprecision(2) << cur.date << "," << cur.orders_served << "," << cur.orders_missed << ","
            << cur.revenue << "," << cur.costs << "," << cur.profit << "," << cur.wage << "," << cur.reputation_end << ","
            << cur.mastery_trade_end << "\n";
        pc.append_file("business/ledger.csv", csv.str(), err);
    }
    cur.brain_spikes = (brain.metrics.spikes_cold + brain.metrics.spikes_warm + brain.metrics.spikes_hot) - sp0;
    cur.learned_synapses = double(brain.metrics.learned_synapses) - ls0;
    cur.consolidated += double(brain.metrics.consolidated) - cs0;
    ++slots_done;
    std::ostringstream t;
    t << std::fixed << std::setprecision(3);
    t << "{\"day\":" << di << ",\"date\":\"" << cur.date << "\",\"weekday\":" << cur.weekday
      << ",\"shift_hours\":" << cur.shift_hours << ",\"awake_continuous_h\":" << cur.awake_continuous_h
      << ",\"orders_arrived\":" << cur.orders_arrived << ",\"orders_served\":" << cur.orders_served
      << ",\"orders_missed\":" << cur.orders_missed << ",\"revenue\":" << cur.revenue << ",\"costs\":" << cur.costs
      << ",\"profit\":" << cur.profit << ",\"wage\":" << cur.wage << ",\"cash\":" << cash
      << ",\"tasks_done\":" << cur.tasks_done << ",\"learned_items\":" << cur.learned_items
      << ",\"mastery_trade\":" << cur.mastery_trade_end << ",\"reputation\":" << cur.reputation_end
      << ",\"consolidated\":" << cur.consolidated << ",\"min\":{";
    for (int i = 0; i < int(WorkAct::Count); ++i) {
        if (i) t << ",";
        t << "\"" << work_act_name(WorkAct(i)) << "\":" << cur.minutes[i];
    }
    t << "}}";
    trace_lines.push_back(t.str());
}

void WorkSim::run() {
    for (uint32_t di = 0; di < std::max<uint32_t>(1, config.work_days); ++di) run_day(int(di));
}

void WorkSim::run_single_ask() {
    WorkDay d;
    d.date = config.start_date;
    d.weekday = date_weekday(d.date);
    d.shift_hours = 0.0;
    days.push_back(d);
    do_slot(WorkAct::Serve, 0, 0, 9.0, 0.02);
    for (size_t k = 0; k < tasks.size(); ++k) {
        if (!tasks[k].done) complete_task(k, 0, 0);
    }
}

std::string WorkSim::results_jsonl() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    for (const auto& w : outputs) {
        o << "{\"day\":" << w.day << ",\"slot\":" << w.slot << ",\"id\":\"" << jesc(w.id) << "\",\"kind\":\""
          << jesc(w.kind) << "\",\"role\":\"" << jesc(role) << "\",\"question\":\"" << jesc(w.question)
          << "\",\"answer\":\"" << jesc(w.answer) << "\",\"source_title\":\"" << jesc(w.source_title)
          << "\",\"source_url\":\"" << jesc(w.source_url) << "\",\"confidence\":" << w.confidence
          << ",\"skill\":\"" << jesc(w.skill) << "\""
          << ",\"refused\":" << (w.refused ? "true" : "false") << ",\"files\":[";
        for (size_t k = 0; k < w.files.size(); ++k) { if (k) o << ","; o << "\"" << jesc(w.files[k]) << "\""; }
        o << "]}\n";
    }
    return o.str();
}

std::string WorkSim::report_json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(6);
    int done = 0, pending = 0, refused = 0;
    for (const auto& t : tasks) {
        if (t.done) ++done;
        else ++pending;
        if (t.refused) ++refused;
    }
    o << "{\"mode\":\"work_2026\",\"version\":2,\"role\":\"" << jesc(role) << "\",\"business\":\"" << jesc(biz.key)
      << "\",\"business_name\":\"" << jesc(biz.name) << "\",\"product\":\"" << jesc(biz.product) << "\"";
    o << ",\"brief\":\"" << jesc(config.brief) << "\",\"feed\":{\"loaded\":\"" << jesc(feed.loaded_from)
      << "\",\"items\":" << feed.items.size() << ",\"rejected_slop\":" << feed.rejected_slop << "}";
    o << ",\"shift_hours\":" << config.shift_hours << ",\"days\":" << days.size();
    o << ",\"awake_continuous_h\":" << config.shift_hours * double(std::max<size_t>(1, days.size()))
      << ",\"total_slots\":" << slots_done;
    o << ",\"work\":{\"tasks_total\":" << tasks.size() << ",\"tasks_done\":" << done << ",\"tasks_pending\":" << pending
      << ",\"refused_slop\":" << refused << ",\"customer_questions\":" << customer_questions;
    o << ",\"orders_served\":" << served_orders << ",\"orders_missed\":" << missed_orders
      << ",\"produced_units\":" << produced << ",\"learned_items\":" << learned_items << "}";
    o << ",\"money\":{\"revenue\":" << revenue << ",\"costs\":" << costs << ",\"profit\":" << profit
      << ",\"cash\":" << cash << ",\"wage_total\":" << wage_total << ",\"rent_per_day\":" << biz.rent_per_day
      << ",\"role_income\":" << (role == "owner" ? profit : wage_total) << "}";
    o << ",\"business_state\":{\"inventory\":" << inventory << ",\"supplies\":" << supplies
      << ",\"reputation\":" << reputation << ",\"mastery_trade\":" << mastery_trade
      << ",\"marketing_boost\":" << marketing_boost << ",\"stress\":" << stress << ",\"energy\":" << energy
      << ",\"sleep_debt\":" << sleep_debt << "}";
    o << ",\"pc\":{\"enabled\":" << (use_pc ? "true" : "false") << ",\"root\":\"" << jesc(pc.root()) << "\",\"os\":\"" << jesc(pc.os()) << "\",\"ops\":" << pc.ops_done() << "}";
    o << ",\"info_diet\":{\"curated_only\":true,\"slop_exposure\":0,\"refused_brainrot\":" << refused_slop
      << ",\"filtered_out\":" << feed.rejected_slop << "}";
    o << ",\"brain\":{\"learn_ratio\":" << config.learn_ratio
      << ",\"learn_accel\":" << learn_accel(config.learn_ratio)
      << ",\"learn_equiv_years\":" << (neural_ms * 0.001 * config.learn_ratio / (86400.0 * 365.25))
      << ",\"neural_ms\":" << neural_ms << ",\"spikes_cold\":" << brain.metrics.spikes_cold
      << ",\"spikes_warm\":" << brain.metrics.spikes_warm << ",\"spikes_hot\":" << brain.metrics.spikes_hot
      << ",\"learned_synapses\":" << brain.metrics.learned_synapses << ",\"reinforced\":" << brain.metrics.reinforced
      << ",\"pruned\":" << brain.metrics.pruned << ",\"consolidated\":" << brain.metrics.consolidated
      << ",\"edge_updates\":" << brain.metrics.edge_updates << ",\"rewires\":" << brain.metrics.rewires
      << ",\"learning_drive\":" << brain.metrics.learning_drive << "}";
    o << ",\"skills\":" << skills.book.json();
    o << ",\"artifacts\":[";
    for (size_t i = 0; i < artifacts.size(); ++i) {
        const auto& a = artifacts[i];
        if (i) o << ",";
        o << "{\"skill\":\"" << jesc(a.kind_name) << "\",\"ok\":" << (a.ok ? "true" : "false") << ",\"title\":\"" << jesc(a.title)
          << "\",\"verification\":\"" << jesc(a.verification) << "\",\"score\":" << a.score << ",\"files\":[";
        for (size_t k = 0; k < a.files.size(); ++k) { if (k) o << ","; o << "\"" << jesc(a.files[k]) << "\""; }
        o << "]}";
    }
    o << "]";
    o << ",\"agent\":" << (agent.frames > 0 ? agent.log_json() : std::string("{}"));
    o << ",\"mastery\":{";
    for (size_t i = 0; i < mastery_topics.size(); ++i) {
        if (i) o << ",";
        o << "\"" << jesc(mastery_topics[i]) << "\":" << mastery[i];
    }
    o << "},\"days\":[";
    for (size_t i = 0; i < days.size(); ++i) {
        const WorkDay& d = days[i];
        if (i) o << ",";
        o << "{\"date\":\"" << d.date << "\",\"weekday\":" << d.weekday << ",\"temp_c\":" << d.temp_c
          << ",\"precip\":" << d.precip << ",\"shift_hours\":" << d.shift_hours
          << ",\"awake_continuous_h\":" << d.awake_continuous_h << ",\"orders_arrived\":" << d.orders_arrived
          << ",\"orders_served\":" << d.orders_served << ",\"orders_missed\":" << d.orders_missed
          << ",\"revenue\":" << d.revenue << ",\"costs\":" << d.costs << ",\"profit\":" << d.profit
          << ",\"wage\":" << d.wage << ",\"tasks_done\":" << d.tasks_done << ",\"learned_items\":" << d.learned_items
          << ",\"mastery_trade\":" << d.mastery_trade_end << ",\"reputation\":" << d.reputation_end
          << ",\"consolidated\":" << d.consolidated << ",\"brain_spikes\":" << d.brain_spikes
          << ",\"learned_synapses\":" << d.learned_synapses
          << ",\"sleep_consolidation_min\":" << d.sleep_consolidation_min << ",\"minutes\":{";
        for (int k = 0; k < int(WorkAct::Count); ++k) {
            if (k) o << ",";
            o << "\"" << work_act_name(WorkAct(k)) << "\":" << d.minutes[k];
        }
        o << "}}";
    }
    o << "]}";
    return o.str();
}

std::string WorkSim::ask_json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    if (outputs.empty()) return "{\"answer\":\"no output\",\"confidence\":0}";
    const WorkOut& w = outputs.back();
    o << "{\"question\":\"" << jesc(w.question) << "\",\"answer\":\"" << jesc(w.answer)
      << "\",\"source_title\":\"" << jesc(w.source_title) << "\",\"source_url\":\"" << jesc(w.source_url)
      << "\",\"confidence\":" << w.confidence << ",\"refused\":" << (w.refused ? "true" : "false")
      << ",\"role\":\"" << jesc(role) << "\",\"business\":\"" << jesc(biz.key) << "\"}";
    return o.str();
}

void WorkSim::write_outputs() const {
    if (!config.work_output.empty()) {
        std::ofstream f(config.work_output);
        if (!f) throw std::runtime_error("cannot write work output: " + config.work_output);
        f << results_jsonl();
    }
}

}
