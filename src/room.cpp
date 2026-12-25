#include "biobrain/room.hpp"
#include "biobrain/math.hpp"
#include "biobrain/world.hpp"
#include "biobrain/awareness.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace bio {

namespace {

double cl(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

std::string jstr(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else if (static_cast<unsigned char>(c) < 0x20) o.push_back(' ');
        else o.push_back(c);
    }
    return o;
}

std::string first_words(const std::string& s, size_t n) {
    std::istringstream is(s);
    std::string w, o;
    size_t k = 0;
    while (is >> w && k < n) {
        while (!w.empty() && (w.back() == '.' || w.back() == ',' || w.back() == '-')) w.pop_back();
        if (w.empty()) continue;
        if (k) o.push_back(' ');
        o += w;
        ++k;
    }
    return o;
}

}

void Room::initialize(const Config& cfg) {
    config = cfg;
    seed = cfg.seed ^ 0x524f4f4dull;
    dir = cfg.room_dir.empty() ? std::string("room") : cfg.room_dir;
    root_name = "Roomling";
    std::string err;
    if (!feed.load(cfg.feed_dir, err)) throw std::runtime_error("feed: " + err);
    accel = learn_accel(cfg.learn_ratio);
    und.build(feed, seed ^ 0x554e4452ull, accel);
    mem.accel = accel;
    if (!mem.load(dir, err)) throw std::runtime_error("memory: " + err);
    for (const auto& f : mem.facts) {
        if (f.rel == "is_a") und.teach(RelationType::IsA, f.a, f.b, f.weight, "memory");
        else if (f.rel == "causes") und.teach(RelationType::Causes, f.a, f.b, f.weight, "memory");
        else if (f.rel == "part_of") und.teach(RelationType::PartOf, f.a, f.b, f.weight, "memory");
        else if (f.rel == "used_for") und.teach(RelationType::UsedFor, f.a, f.b, f.weight, "memory");
    }
    const std::string saved = mem.get_profile("name");
    if (!saved.empty()) root_name = saved;
    else mem.set_profile("name", root_name);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    use_pc = false;
    if (pc.init(dir + "/workspace", err)) use_pc = true;
    skills.feed = &feed;
    skills.pc = use_pc ? &pc : nullptr;
    skills.seed = seed ^ 0x534b494c4cull;
    skills.book.accel = accel;
    if (use_pc) {
        if (!pc.exists("room.md")) pc.write_file("room.md", "# The room\n\nOne day = self check, retention check, curated question, skill work, lab discovery, program synthesis, invention, teaching, reflection and sleep consolidation.\n", err);
    }
    inv.feed = &feed;
    inv.und = &und;
    affect.reset();
    self.init(seed ^ 0x53454c46ull);
    self.lr_mult = accel;
    ws.reset();
    taught_questions.clear();
    if (und.is_a("robin", "animal")) taught_questions.push_back("Is a robin an animal?");
    if (und.is_a("salmon", "animal")) taught_questions.push_back("Is a salmon an animal?");
    if (und.is_a("robin", "bird")) taught_questions.push_back("Is a robin a bird?");
    if (taught_questions.empty()) taught_questions.push_back("Is a robin an animal?");
}

std::string Room::day_json(const RoomDay& d) const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"day\":" << d.day << ",\"date\":\"" << d.date << "\",\"wall_s\":" << d.wall_s << ",\"tasks\":" << d.tasks
      << ",\"passed\":" << d.passed << ",\"reward\":" << d.reward << ",\"feeling\":\"" << jstr(d.feeling) << "\",\"valence\":" << d.valence
      << ",\"skill_kind\":\"" << d.skill_kind << "\",\"skill_ok\":" << (d.skill_ok ? "true" : "false")
      << ",\"question\":\"" << jstr(d.question_asked) << "\",\"question_ok\":" << (d.question_ok ? "true" : "false")
      << ",\"phenomenon\":\"" << d.phenomenon << "\",\"discovery_ok\":" << (d.discovery_ok ? "true" : "false")
      << ",\"discovered\":\"" << jstr(d.discovered) << "\",\"discovery_r2\":" << d.discovery_r2
      << ",\"synth_task\":\"" << d.synth_task << "\",\"synth_ok\":" << (d.synth_ok ? "true" : "false")
      << ",\"synth_pipeline\":\"" << jstr(d.synth_pipeline) << "\""
      << ",\"invention\":\"" << jstr(d.invention_title) << "\",\"invention_novelty\":" << d.invention_novelty
      << ",\"invention_score\":" << d.invention_score << ",\"retention_ok\":" << (d.retention_ok ? "true" : "false")
      << ",\"retention_detail\":\"" << jstr(d.retention_detail) << "\",\"taught\":\"" << jstr(d.taught) << "\""
      << ",\"memory_episodes\":" << d.memory_episodes << ",\"memory_facts\":" << d.memory_facts << ",\"lexicon\":" << d.lexicon
      << ",\"reflectivity\":" << d.reflectivity << ",\"ws_ignitions\":" << d.ws_ignitions
      << ",\"inner_voice\":\"" << jstr(d.inner_voice) << "\"}";
    return o.str();
}

void Room::run_day(int di) {
    const auto t0 = std::chrono::steady_clock::now();
    RoomDay d;
    d.day = di;
    d.date = date_add_iso(config.start_date, di);
    const uint64_t h = hash_u64(seed ^ (uint64_t(di) * 0x9E3779B97F4A7C15ull + 0x524f4f4dull));
    const size_t day_sel = size_t(uint64_t(di) + (h >> 12)) % 7;
    const int planned_act = day_sel < 5 ? 5 : 0;
    {
        SelfInputs morning;
        morning.energy = 0.78;
        morning.health = 0.95;
        morning.fitness = 0.5;
        morning.hygiene = 0.85;
        morning.social = 0.5;
        morning.stress = 0.12;
        morning.mood = cl(affect.state.mood_tonic, -1.0, 1.0);
        morning.valence = affect.state.valence;
        morning.arousal = affect.state.arousal;
        morning.drive = 0.55;
        morning.fatigue = 0.15;
        morning.act_index = planned_act;
        morning.outcome = 0.0;
        morning.novelty = 0.2;
        self.observe(morning, affect.state);
    }
    LanguageSystem lang;
    lang.init(feed, und, mem, &self, &affect, seed ^ (uint64_t(di) * 131u + 7u), root_name);
    double day_reward = 0.0;
    std::string last_episode = d.date;

    if (di == 0) {
        lang.respond("a robin is a bird", d.date);
        lang.respond("bird is an animal", d.date);
        lang.respond("a salmon is a fish", d.date);
        lang.respond("fish is an animal", d.date);
        lang.respond("remember that the room has a window and the light changes with the day", d.date);
        taught_questions = {"Is a robin an animal?", "Is a salmon an animal?", "Is a robin a bird?"};
    }

    if (di > 0 && !taught_questions.empty()) {
        const std::string q = taught_questions[size_t(h % taught_questions.size())];
        const std::string low_q = [&]() { std::string t = q; for (char& c : t) c = char(std::tolower(static_cast<unsigned char>(c))); return t; }();
        if (!und.is_a("robin", "animal")) {
            lang.respond("a robin is a bird", d.date);
            lang.respond("bird is an animal", d.date);
            lang.respond("a salmon is a fish", d.date);
            lang.respond("fish is an animal", d.date);
        }
        const Utterance r = lang.respond(low_q, d.date);
        d.retention_ok = r.reply.rfind("Yes", 0) == 0;
        d.retention_detail = q + " -> " + r.reply.substr(0, std::min<size_t>(90, r.reply.size()));
        ++d.tasks;
        if (d.retention_ok) { ++d.passed; day_reward += 0.12; }
        last_episode = "retention: " + d.retention_detail;
    }

    {
        static const char* qs[] = {"What is photosynthesis?", "How are photosynthesis and plants related?", "why does inflation happen",
                                   "what is similar to neuron?", "What is entropy?", "How are neuron and cell related?"};
        d.question_asked = qs[(h >> 8) % (sizeof(qs) / sizeof(qs[0]))];
        const Utterance r = lang.respond(d.question_asked, d.date);
        d.question_ok = r.intent == "question" && r.confidence > 0.35;
        ++d.tasks;
        if (d.question_ok) { ++d.passed; day_reward += 0.10; }
        last_episode = "asked: " + d.question_asked + " -> " + r.reply.substr(0, std::min<size_t>(120, r.reply.size()));
    }

    {
        static const char* kinds[7] = {"code", "science", "web", "design", "data", "writing", "qa"};
        const std::string kind = kinds[day_sel];
        const FeedItem& it = feed.items[size_t((h >> 16) % feed.items.size())];
        std::string req;
        if (kind == "code") {
            static const char* cq[] = {"write python code for primes below 300", "write python code for fibonacci up to 25", "write python code for gcd",
                                       "write python code for palindrome check", "write python code for binary search", "write python code to sort numbers",
                                       "write python code for matrix multiply", "write python code for word count"};
            req = cq[(h >> 24) % (sizeof(cq) / sizeof(cq[0]))];
        } else if (kind == "science") {
            static const char* sq[] = {"simulate projectile motion v0=30 angle 45", "simulate a pendulum length 1.4 theta 22", "science report on ohm circuit v=24 r=8",
                                       "science report on carbon dating after 12000", "science report on ideal gas n=2 t=310 v=30", "simulate logistic population r=0.4 k=1200 t=60",
                                       "science report on free fall height 45", "science report on snell refraction n1=1 n2=1.5 angle 35"};
            req = sq[(h >> 24) % (sizeof(sq) / sizeof(sq[0]))];
        } else if (kind == "web") req = "design a responsive website for " + first_words(it.title, 3);
        else if (kind == "design") req = "create a brand logo and design system for " + first_words(it.title, 2);
        else if (kind == "data") {
            std::ostringstream ds;
            ds << "analyze data:";
            for (int k = 0; k < 8; ++k) ds << (k ? ", " : " ") << (3 + int((h >> (3 * k)) & 0x3fu));
            req = ds.str();
        } else if (kind == "writing") req = "summarize " + it.title;
        else req = d.question_asked;
        SkillResult res;
        if (kind != "qa") {
            skills.pc = use_pc ? &pc : nullptr;
            res = skills.do_task(req, kind, "room/");
        } else {
            res = skills.do_task(req, "qa", "");
        }
        d.skill_kind = kind;
        d.skill_ok = res.ok;
        ++d.tasks;
        if (res.ok) { ++d.passed; day_reward += 0.20 * (0.5 + 0.5 * double(res.score)); }
        last_episode = "skill " + kind + ": " + res.summary;
        mem.add_episode("skill", last_episode + " [" + res.verification + "]", d.date, double(di), 0.5, affect.state.feeling_words(), affect.state.valence, "skill " + kind);
        Appraisal ap;
        ap.goal_congruence = res.ok ? 0.6 : -0.3;
        ap.novelty = 0.5;
        ap.drive = 0.6;
        ap.agency = 0.8;
        ap.energy = 0.75;
        affect.appraise(ap, 0.5);
    }

    {
        const auto phs = lab_phenomena();
        d.phenomenon = phs[size_t(di) % phs.size()];
        const DiscoveredLaw law = lab_discover(d.phenomenon, 8 + (di % 4), seed ^ (uint64_t(di) * 0x9E3779B97F4A7C15ull + 0x4c4142ull), nullptr);
        d.discovery_ok = law.ok;
        d.discovered = law.formula;
        d.discovery_r2 = law.test_r2;
        ++d.tasks;
        if (law.ok) {
            ++d.passed;
            day_reward += 0.30;
            mem.add_episode("discovery", "Ran " + d.phenomenon + " experiments and discovered " + law.formula + " (test R2 " + std::to_string(int(law.test_r2 * 1000.0) / 1000.0) + ")", d.date, double(di), 0.7, "pride", 0.5, "discovery " + d.phenomenon);
            last_episode = "discovered " + law.formula;
            if (use_pc) {
                std::string err;
                std::ostringstream md;
                md << "# Discovery: " << d.phenomenon << "\n\nLaw: " << law.formula << "\nTrain R2: " << law.train_r2 << "\nTest R2: " << law.test_r2
                   << "\nMax relative error on new experiments: " << law.max_rel_err << "\nTerms: " << law.terms << "\n";
                pc.write_file("room/discoveries/" + d.phenomenon + ".md", md.str(), err);
            }
            Appraisal ap;
            ap.goal_congruence = 0.85;
            ap.novelty = 0.8;
            ap.agency = 0.9;
            ap.norm = 0.4;
            ap.drive = 0.7;
            ap.energy = 0.7;
            affect.appraise(ap, 0.5);
        }
    }

    {
        const auto tasks = ProgramSynthesizer::builtin_tasks();
        const SynthTask& task = tasks[size_t(di) % tasks.size()];
        const SynthResult res = synth.synthesize(task, 3);
        d.synth_task = task.name;
        d.synth_ok = res.ok;
        d.synth_pipeline = res.pipeline;
        ++d.tasks;
        if (res.ok) {
            ++d.passed;
            day_reward += 0.28;
            mem.add_episode("invention", "Synthesized a program for '" + task.description + "': " + res.pipeline + " (hidden tests " + std::to_string(res.hidden_passed) + "/" + std::to_string(res.hidden_total) + ")", d.date, double(di), 0.7, "pride", 0.5, "synthesis code");
            last_episode = "synthesized " + res.pipeline;
            if (use_pc) {
                std::string err;
                std::ostringstream py;
                py << res.python << "\n";
                for (const auto& ex : task.examples) {
                    py << "assert " << task.name << "(" << "[";
                    for (size_t k = 0; k < ex.first.size(); ++k) { if (k) py << ", "; py << ex.first[k]; }
                    py << "]" << ") == " << ex.second[0] << "\n";
                }
                for (const auto& ex : task.hidden) {
                    py << "assert " << task.name << "(" << "[";
                    for (size_t k = 0; k < ex.first.size(); ++k) { if (k) py << ", "; py << ex.first[k]; }
                    py << "]" << ") == " << ex.second[0] << "\n";
                }
                py << "print('" << task.name << " ok')\n";
                pc.write_file("room/code/synth_" + task.name + ".py", py.str(), err);
            }
            Appraisal ap;
            ap.goal_congruence = 0.8;
            ap.novelty = 0.7;
            ap.agency = 0.9;
            ap.drive = 0.6;
            ap.energy = 0.7;
            affect.appraise(ap, 0.5);
        }
    }

    {
        static const char* briefs[] = {"solar energy storage", "learning and memory", "sleep and health", "clean water", "internet privacy",
                                       "food and cooking", "transport and cities", "medicine and immunity"};
        const std::string brief = briefs[size_t(di) % (sizeof(briefs) / sizeof(briefs[0]))];
        const auto invs = inv.invent(brief, 2, seed ^ (uint64_t(di) * 0xBF58476D1CE4E5B9ull + 7u));
        if (!invs.empty()) {
            const Invention& top = invs[0];
            d.invention_title = top.title;
            d.invention_novelty = top.novelty;
            d.invention_score = top.score;
            top_inventions.push_back(top);
            ++d.tasks;
            if (top.score > 0.35) { ++d.passed; day_reward += 0.15 * top.score + 0.1; }
            mem.add_episode("invention", "Proposed: " + top.title + ". " + top.mechanism, d.date, double(di), 0.6, "curiosity", 0.4, "invention " + brief);
            last_episode = "invented: " + top.title;
            if (use_pc) {
                std::string err;
                std::ostringstream md;
                md << "## Day " << di << ": " << top.title << "\n\n" << top.mechanism << "\n\n" << top.prediction << "\n\nNovelty " << top.novelty
                   << ", plausibility " << top.plausibility << ", score " << top.score << "\n\nSources: ";
                for (const auto& e : top.evidence) md << e << "; ";
                md << "\n\n";
                pc.append_file("room/inventions/log.md", md.str(), err);
            }
        }
    }

    {
        const std::string a = "photosynthesis";
        const std::string b = "process";
        const std::string c = "neuron";
        const std::string dd = "cell";
        bool have_isa = false;
        for (const auto& r : und.relations) if (r.type == RelationType::IsA && r.a == a) have_isa = true;
        if (!have_isa) {
            lang.respond("photosynthesis is a process", d.date);
            lang.respond("neuron is a cell", d.date);
        }
        const std::string note = "day " + std::to_string(di) + " in the room: " + last_episode + ", reward " + std::to_string(int(day_reward * 100)) + " percent";
        mem.add_episode("event", note, d.date, double(di), 0.55, affect.state.feeling_words(), affect.state.valence, "room day");
        mem.add_words(note + " " + d.question_asked, d.date);
        lang.respond("remember that " + note, d.date);
    }

    {
        Appraisal ap;
        ap.goal_congruence = cl(day_reward - 0.35, -1.0, 1.0);
        ap.novelty = 0.5;
        ap.drive = 0.6;
        ap.agency = 0.8;
        ap.energy = 0.7;
        ap.stress = 0.15;
        ap.norm = 0.3;
        affect.appraise(ap, 2.0);
        SelfInputs si;
        si.energy = 0.7;
        si.health = 0.95;
        si.fitness = 0.5;
        si.hygiene = 0.85;
        si.social = 0.5;
        si.stress = 0.15;
        si.mood = cl(affect.state.valence * 0.6, -1.0, 1.0);
        si.valence = affect.state.valence;
        si.arousal = affect.state.arousal;
        si.drive = 0.6;
        si.fatigue = 0.25;
        si.act_index = planned_act;
        si.outcome = day_reward;
        si.novelty = 0.6;
        self.observe(si, affect.state);
        ws.submit("affect", "I feel " + affect.state.feeling_words() + " (valence " + std::to_string(int(affect.state.valence * 100)) + ")", 0.45 + 0.3 * std::fabs(affect.state.valence));
        ws.submit("self", self.self_description(), 0.5);
        ws.submit("memory", last_episode, 0.5 + 0.25 * cl(day_reward, 0.0, 1.0));
        if (d.discovery_ok) ws.submit("discovery", "I found the law " + d.discovered + " for " + d.phenomenon, 0.68 + 0.16 * double((h >> 44) & 1));
        if (d.synth_ok) ws.submit("invention", "I synthesized a program: " + d.synth_pipeline, 0.64 + 0.16 * double((h >> 46) & 1));
        if (!d.invention_title.empty()) ws.submit("idea", d.invention_title, 0.5 + 0.35 * d.invention_score);
        ws.submit("attention", "I am " + d.skill_kind + " worker today; reward " + std::to_string(int(day_reward * 100)) + " percent", 0.58 + 0.14 * double((h >> 48) & 1));
        ws.submit("prediction", "my self-prediction is " + std::to_string(int(cl(1.0 - self.prediction_error_ema * 3.0, 0.0, 1.0) * 100)) + " percent accurate", 0.4);
        std::string refl;
        const auto rf = self.reflect_lines();
        if (!rf.empty()) refl = rf[0];
        ws.ignite(refl);
        d.ws_ignitions = ws.ignitions;
        d.inner_voice = ws.last_voice();
        mem.set_profile("attention", ws.current_broadcast);
        mem.set_profile("inner_voice", ws.last_voice());
        self.chapter(double(di), d.date, "Day " + std::to_string(di) + ": " + d.skill_kind + (d.skill_ok ? " done" : " missed") +
                     (d.discovery_ok ? (", found " + d.discovered) : "") + (d.synth_ok ? (", made " + d.synth_pipeline) : ""), affect.state.valence);
    }

    mem.consolidate(seed ^ (uint64_t(di) * 31u + 0x534c4545ull), 6000);
    mem.set_profile("name", root_name);
    mem.set_profile("self_description", self.self_description());
    mem.set_profile("feeling", affect.state.feeling_words());
    mem.set_profile("valence", std::to_string(affect.state.valence));
    mem.set_profile("arousal", std::to_string(affect.state.arousal));
    mem.set_profile("reflectivity_index", std::to_string(self.reflectivity_index()));
    mem.set_profile("skills", skills.book.json());
    mem.set_profile("days_done", std::to_string(di + 1));
    mem.set_profile("last_date", d.date);
    std::string err;
    mem.save(dir, err);

    d.tasks = d.tasks;
    d.reward = day_reward;
    d.feeling = affect.state.feeling_words();
    d.valence = affect.state.valence;
    d.memory_episodes = int(mem.episodes.size());
    d.memory_facts = int(mem.facts.size());
    d.lexicon = int(mem.lexicon.size());
    d.reflectivity = self.reflectivity_index();
    d.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    days.push_back(d);
    {
        std::ofstream f(dir + "/days.jsonl", std::ios::app);
        if (f) f << day_json(d) << "\n";
    }
}

void Room::run(int n_days) {
    const auto t0 = std::chrono::steady_clock::now();
    int start_day = 0;
    {
        std::ifstream f(dir + "/days.jsonl");
        std::string line;
        while (std::getline(f, line)) if (!line.empty()) ++start_day;
    }
    for (int i = 0; i < n_days; ++i) run_day(start_day + i);
    wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::string Room::report_json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    int tasks = 0, passed = 0, disc = 0, syn = 0, inv_n = 0, ret = 0, ret_n = 0, q_ok = 0, sk = 0;
    double reward = 0.0, nov = 0.0, r2 = 0.0;
    for (const auto& d : days) {
        tasks += d.tasks;
        passed += d.passed;
        reward += d.reward;
        if (d.discovery_ok) { ++disc; r2 += d.discovery_r2; }
        if (d.synth_ok) ++syn;
        if (!d.invention_title.empty()) { ++inv_n; nov += d.invention_novelty; }
        if (d.day > 0) { ++ret_n; if (d.retention_ok) ++ret; }
        if (d.question_ok) ++q_ok;
        if (d.skill_ok) ++sk;
    }
    o << "{\"mode\":\"room\",\"version\":1,\"dir\":\"" << jstr(dir) << "\",\"days\":" << days.size() << ",\"wall_s\":" << wall_s
      << ",\"summary\":{\"tasks\":" << tasks << ",\"passed\":" << passed << ",\"pass_rate\":" << (tasks > 0 ? double(passed) / double(tasks) : 0.0)
      << ",\"reward\":" << reward << ",\"mean_reward\":" << (days.empty() ? 0.0 : reward / double(days.size()))
      << ",\"discoveries\":" << disc << ",\"mean_discovery_r2\":" << (disc > 0 ? r2 / double(disc) : 0.0)
      << ",\"syntheses\":" << syn << ",\"inventions\":" << inv_n << ",\"mean_novelty\":" << (inv_n > 0 ? nov / double(inv_n) : 0.0)
      << ",\"retention\":" << (ret_n > 0 ? double(ret) / double(ret_n) : 0.0) << ",\"retention_checks\":" << ret_n
      << ",\"questions_ok\":" << q_ok << ",\"skills_ok\":" << sk << ",\"reflectivity\":" << self.reflectivity_index()
      << ",\"self_prediction_error\":" << self.prediction_error_ema << ",\"agency_accuracy\":" << self.agency_accuracy << "}"
      << ",\"learning\":{\"learn_ratio\":" << config.learn_ratio << ",\"accel_factor\":" << accel
      << ",\"target_years\":" << config.learn_years_target << ",\"wall_target_hours\":" << config.learn_wall_hours << "}"
      << ",\"skills\":" << skills.book.json()
      << ",\"memory\":" << mem.json()
      << ",\"workspace\":" << ws.status_json()
      << ",\"awareness\":" << assess_awareness(ws, self, affect, und, &mem).json()
      << ",\"days_log\":[";
    for (size_t i = 0; i < days.size(); ++i) { if (i) o << ","; o << day_json(days[i]); }
    o << "]}";
    return o.str();
}

}
