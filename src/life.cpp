#include "biobrain/life.hpp"
#include "biobrain/math.hpp"
#include "biobrain/world.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace bio {

namespace {

constexpr double kDayStartHour = 7.0;
constexpr int kDayMinutes = 1440;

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

double u01(uint64_t x) { return double(hash_u64(x) >> 11) * (1.0 / 9007199254740992.0); }

const char* pick_name(uint64_t h) {
    static const char* names[] = {"Alex", "Sam", "Robin", "Kim", "Max", "Nora", "Lena", "Elias", "Mira", "Jonas",
                                  "Lea", "Noah", "Emil", "Clara", "Theo", "Ida", "Paul", "Anna", "Lukas", "Maja"};
    return names[h % (sizeof(names) / sizeof(names[0]))];
}

double sleep_need_h(double age) {
    if (age < 1.0) return 14.0;
    if (age < 2.0) return 12.5;
    if (age < 6.0) return 11.0;
    if (age < 13.0) return 10.0;
    if (age < 19.0) return 9.0;
    if (age < 26.0) return 8.2;
    if (age < 65.0) return 7.7;
    return 7.2;
}

double plasticity_mult(double age) {
    if (age < 2.0) return 3.0;
    if (age < 7.0) return 2.6;
    if (age < 13.0) return 2.0;
    if (age < 19.0) return 1.6;
    if (age < 26.0) return 1.3;
    if (age < 65.0) return 1.0;
    return 0.75;
}

const char* stage_for_age(double age) {
    if (age < 2.0) return "infancy";
    if (age < 6.0) return "early_childhood";
    if (age < 13.0) return "childhood";
    if (age < 19.0) return "adolescence";
    if (age < 26.0) return "young_adult";
    if (age < 65.0) return "adulthood";
    return "retirement";
}

std::string field_label(const std::string& d) {
    if (d == "science") return "Natural sciences";
    if (d == "math") return "Mathematics";
    if (d == "computing") return "Computing";
    if (d == "earth") return "Earth sciences";
    if (d == "space") return "Astronomy";
    if (d == "history") return "History";
    if (d == "geography") return "Geography";
    if (d == "civics") return "Civics and law";
    if (d == "economics") return "Economics";
    if (d == "health") return "Health sciences";
    if (d == "culture") return "Culture and arts";
    return "General studies";
}

std::string job_for(const std::string& domain, int level) {
    level = clampi(level, 0, 3);
    const std::vector<const char*>* titles = nullptr;
    static const std::vector<const char*> comp = {"Junior developer", "Software engineer", "Senior software engineer", "Principal engineer"};
    static const std::vector<const char*> sci = {"Lab assistant", "Research scientist", "Senior researcher", "Principal investigator"};
    static const std::vector<const char*> pol = {"Administrative assistant", "Policy analyst", "Manager", "Director"};
    static const std::vector<const char*> med = {"Care assistant", "Nurse", "Clinical specialist", "Head of department"};
    static const std::vector<const char*> ana = {"Technical assistant", "Analyst", "Senior analyst", "Lead scientist"};
    static const std::vector<const char*> cul = {"Assistant", "Editor and curator", "Senior curator", "Director"};
    static const std::vector<const char*> gen = {"Trainee", "Specialist", "Senior specialist", "Team lead"};
    if (domain == "computing") titles = &comp;
    else if (domain == "science") titles = &sci;
    else if (domain == "economics" || domain == "civics") titles = &pol;
    else if (domain == "health") titles = &med;
    else if (domain == "math" || domain == "earth" || domain == "space") titles = &ana;
    else if (domain == "culture" || domain == "history" || domain == "geography") titles = &cul;
    else titles = &gen;
    return (*titles)[size_t(level)];
}

double base_salary_for(const std::string& qual) {
    if (qual.find("Master") != std::string::npos || qual.find("Doctor") != std::string::npos) return 52000.0;
    if (qual.find("Bachelor") != std::string::npos) return 44000.0;
    if (qual.find("Vocational") != std::string::npos || qual.find("Certified") != std::string::npos) return 36000.0;
    return 30000.0;
}

}

const char* life_act_name(LifeAct a) {
    switch (a) {
        case LifeAct::Sleep: return "sleep";
        case LifeAct::Eat: return "eat";
        case LifeAct::Work: return "work";
        case LifeAct::Study: return "study";
        case LifeAct::Exercise: return "exercise";
        case LifeAct::Social: return "social";
        case LifeAct::Chores: return "chores";
        case LifeAct::Relax: return "relax";
        case LifeAct::Commute: return "commute";
        case LifeAct::WindDown: return "winddown";
        case LifeAct::Computer: return "computer";
        default: return "unknown";
    }
}

double LifeSim::mastery_of(const std::string& topic) const {
    for (size_t i = 0; i < mastery_topics.size(); ++i) if (mastery_topics[i] == topic) return mastery[i];
    return 0.0;
}

double& LifeSim::mastery_ref(const std::string& topic) {
    for (size_t i = 0; i < mastery_topics.size(); ++i) if (mastery_topics[i] == topic) return mastery[i];
    mastery_topics.push_back(topic);
    mastery.push_back(0.0);
    mastery_n.push_back(0);
    return mastery.back();
}

double LifeSim::mastery_sum() const {
    double s = 0.0;
    for (double m : mastery) s += m;
    return s;
}

double LifeSim::hour_of_day() const {
    double h = kDayStartHour + double(minute) / 60.0;
    while (h >= 24.0) h -= 24.0;
    return h;
}

double LifeSim::age_years() const {
    return lifetime ? double(age_days) / 365.25 : 30.0;
}

std::string LifeSim::current_date() const {
    return date_add_iso(start_iso, lifetime ? age_days : day_index);
}

void LifeSim::initialize(const Config& cfg) {
    config = cfg;
    start_iso = cfg.start_date;
    std::string err;
    if (!feed.load(cfg.feed_dir, err)) throw std::runtime_error("feed: " + err);
    filtered_out = feed.rejected_slop;
    brain.config = cfg;
    brain.external_body = true;
    brain.initialize(cfg);
    seen.assign(feed.items.size(), 0);
    for (size_t i = 0; i < feed.items.size(); ++i) mastery_ref(feed.items[i].topic) = 0.0;
    days.clear();
    trace_lines.clear();
    year_lines.clear();
    milestones.clear();
    story.clear();
    for (int i = 0; i < static_cast<int>(LifeAct::Count); ++i) { habit[size_t(i)] = 0.0; minutes_done[i] = 0.0; year_min[i] = 0.0; }
    lifetime = cfg.life_years > 0;
    life_years = int(cfg.life_years > 0 ? cfg.life_years : 85u);
    alive = true;
    death_age_days = -1;
    person_name = pick_name(hash_u64(cfg.seed ^ 0x504552534f4eull));
    use_pc = false;
    if (!cfg.pc_dir.empty()) {
        std::string perr;
        if (!pc.init(cfg.pc_dir, perr)) throw std::runtime_error("pc: " + perr);
        use_pc = true;
    }
    skills.feed = &feed;
    skills.seed = cfg.seed ^ 0x4c494645534bull;
    skills.pc = use_pc ? &pc : nullptr;
    agent.init(cfg.seed ^ 0x4c4946454147ull);
    affect.reset();
    self_model.init(cfg.seed ^ 0x53454c464d4full);
    learning_accel = learn_accel(cfg.learn_ratio);
    understanding.build(feed, cfg.seed ^ 0x554e4452ull, learning_accel);
    engine.init(cfg.seed ^ 0x4c494645454eull, parse_values(cfg.values, LifeValues{}));
    skills.book.accel = learning_accel;
    self_model.lr_mult = learning_accel;
    engine.lr_mult = learning_accel;
    flesh.init(age_years(), fitness, cfg.seed ^ 0x464c455348ull);
    memory_on = !cfg.memory_dir.empty();
    if (memory_on) {
        std::string merr;
        memory.accel = learning_accel;
        if (!memory.load(cfg.memory_dir, merr)) throw std::runtime_error("memory: " + merr);
        const std::string saved_name = memory.get_profile("name");
        if (!saved_name.empty()) person_name = saved_name;
        for (const auto& f : memory.facts) {
            if (f.rel == "is_a") understanding.teach(RelationType::IsA, f.a, f.b, f.weight, "memory");
            else if (f.rel == "causes") understanding.teach(RelationType::Causes, f.a, f.b, f.weight, "memory");
            else if (f.rel == "part_of") understanding.teach(RelationType::PartOf, f.a, f.b, f.weight, "memory");
            else if (f.rel == "used_for") understanding.teach(RelationType::UsedFor, f.a, f.b, f.weight, "memory");
        }
    }
    use_vision = false;
    if (!cfg.eye_dir.empty()) {
        std::string eerr;
        bool eye_ok = eyes.load(cfg.eye_dir, eerr);
        if (!eye_ok && cfg.eye_dir == "data/eyes") {
            eye_ok = eyes.load("../data/eyes", eerr) || eyes.load("../../data/eyes", eerr);
        }
        if (eye_ok) {
            vision.train(eyes);
            use_vision = true;
        }
    }
    neuro.init(cfg.seed ^ 0x4e4555524full);
    for (double& v : sleep_stage_min) v = 0.0;
    scenes_seen = vision_saccades = vision_blinks = vision_familiar = 0;
    vision_conf_sum = vision_nerve_spikes = 0.0;
    seen_scene_titles.clear();
    infections = fevers = 0;
    was_sick = false;
    sampled_motor.fill(0.0f);
    sampled_drive = 0.30;
    sampled_da = 0.0;
    sampled_fatigue = 0.12;
    sampled_rate = 0.0;
    if (lifetime) {
        track = "infant";
        stage = "infancy";
        note_event("Born in 2026: " + person_name + " begins life");
    }
}

void LifeSim::note_event(const std::string& text) {
    const std::string line = "age " + std::to_string(age_days) + "d (" + current_date() + "): " + text;
    story.push_back(line);
    self_model.chapter(double(age_days), current_date(), text, affect.state.valence);
    if (memory_on) memory.add_episode("event", text, current_date(), double(age_days), 0.8, emotion_name(affect.state.dominant()), affect.state.valence, "milestone");
    ++speech_utterances;
    speech_words += 1 + uint64_t(std::count(text.begin(), text.end(), ' '));
    LifeMilestone m;
    m.age_days = age_days;
    m.date = current_date();
    m.text = text;
    milestones.push_back(m);
}

void LifeSim::kill(const std::string& cause) {
    if (!alive) return;
    alive = false;
    death_age_days = age_days;
    death_cause = cause;
    note_event("Died age " + std::to_string(int(double(age_days) / 365.25)) + " (" + cause + ")");
    record_year();
}

void LifeSim::build_frame(LifeAct act) {
    const double h = hour_of_day();
    const float daylight = daylight_hours(current_date());
    const bool day = h >= (12.0 - daylight * 0.5) && h <= (12.0 + daylight * 0.5);
    float light = day ? 0.62f : 0.08f;
    float speech = 0.02f, music = 0.0f, smell = 0.03f, move = 0.05f;
    switch (act) {
        case LifeAct::Sleep: light = 0.01f; speech = 0.0f; move = 0.0f; smell = 0.0f; break;
        case LifeAct::Eat: light = 0.5f; smell = 0.55f; speech = 0.2f; break;
        case LifeAct::Work: light = 0.55f; speech = 0.3f; move = 0.12f; break;
        case LifeAct::Study: light = 0.5f; speech = 0.05f; music = 0.06f; break;
        case LifeAct::Exercise: light = std::min(0.75f, light + 0.15f); music = 0.25f; move = 0.85f; speech = 0.05f; break;
        case LifeAct::Social: light = 0.55f; speech = 0.55f; music = 0.15f; smell = 0.25f; break;
        case LifeAct::Chores: light = 0.5f; move = 0.4f; break;
        case LifeAct::Relax: light = 0.45f; music = 0.22f; speech = 0.08f; break;
        case LifeAct::Commute: light = 0.6f; move = 0.35f; speech = 0.1f; break;
        case LifeAct::WindDown: light = 0.2f; music = 0.1f; speech = 0.03f; break;
        case LifeAct::Computer: light = 0.42f; speech = 0.05f; music = 0.08f; move = 0.1f; break;
        default: break;
    }
    const float pain = float(clamp_d(1.0 - health, 0.0, 1.0) * 0.4 + stress * 0.15);
    set_external_frame(brain, light, speech, music, smell, move, pain);
    set_body_vitals(brain, energy - 0.12 * stress, health * (0.75 + 0.25 * hydration));
}

void LifeSim::update_habits(LifeAct act, double mood_before, double energy_before, double stress_before) {
    const double dm = mood - mood_before;
    const double de = energy - energy_before;
    const double ds = stress - stress_before;
    const double sat = clamp_d(0.5 + 2.0 * dm + 1.2 * de - 2.5 * ds, 0.0, 1.0);
    double& hb = habit[static_cast<size_t>(act)];
    hb += 0.22 * (sat - hb);
}

void LifeSim::study_action(LifeAct act, int minutes) {
    (void)act;
    (void)minutes;
    if (feed.items.empty()) return;
    const size_t n = feed.items.size();
    const double age = age_years();
    size_t best = size_t(-1);
    double best_w = -1.0;
    const bool review = u01(hash_u64(config.seed ^ (uint64_t(chunks) * 31u + 0x52564ull))) < 0.22 && study_items_total > 4;
    size_t probe = review ? 64 : 56;
    for (size_t k = 0; k < probe; ++k) {
        const size_t idx = size_t(hash_u64(config.seed ^ (uint64_t(day_index) * 1315423911ull + uint64_t(chunks) * 0x9E3779B97F4A7C15ull + k * 2654435761ull))) % n;
        const FeedItem& it = feed.items[idx];
        const double novelty = 1.0 / (1.0 + double(seen[idx]));
        double w;
        if (review) {
            if (seen[idx] == 0) continue;
            w = 1.0 + 0.5 * (1.0 - mastery_of(it.topic));
        } else {
            w = novelty + 0.5 * sampled_drive + 0.15 * double(hash_u64(idx + uint64_t(day_index) * 31u) & 0xffu) / 255.0;
            if (age >= 19.0 && age < 26.0 && !top_domain.empty() && it.topic == top_domain) w += 0.8;
            if (in_school_block && age < 19.0) w += 0.3;
        }
        if (w > best_w) { best_w = w; best = idx; }
    }
    if (best == size_t(-1)) return;
    const FeedItem& it = feed.items[best];
    last_study_title = it.title;
    const int cnt = ++seen[best];
    ++study_items_total;
    if (focus_today) {
        brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Dopamine), float(0.05 + 0.10 * brain.metrics.novelty));
        brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Acetylcholine), 0.08f);
    }
    double& m = mastery_ref(it.topic);
    int n_exp = 0;
    for (size_t i = 0; i < mastery_topics.size(); ++i) if (mastery_topics[i] == it.topic) n_exp = mastery_n[i]++;
    const double age_f = age < 13.0 ? 1.35 : (age < 26.0 ? 1.15 : (age >= 65.0 ? 0.72 : 1.0));
    const double gain = 0.22 * age_f * (0.7 + 0.6 * clamp_d(sampled_drive, 0.0, 1.0)) / (double(n_exp) + 40.0) * std::min(learning_accel, 25.0);
    m = clamp_d(m + (1.0 - m) * gain, 0.0, 1.0);
    skills.book.practice(skill_for_topic(it.topic + " " + it.title), 0.5 + 0.8 * clamp_d(sampled_drive, 0.0, 1.0), true);
    if (memory_on && focus_today) memory.add_words(it.title + " " + it.topic, current_date());
    if (cnt >= 2) {
        ++remembered_total;
        if (focus_today) brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Dopamine), 0.08f);
    }
    if (use_pc && focus_today) {
        std::string err;
        const std::string rel = "notes/" + it.topic + "/" + it.id + ".md";
        if (!pc.exists(rel)) {
            pc.write_file(rel, "# " + it.title + "\n\n" + it.url + "\n\nFirst studied: " + current_date() + " (age " +
                                    std::to_string(int(age)) + ")\n\n" + it.extract.substr(0, 2000) + "\n", err);
        }
    }
}

Skill LifeSim::skill_for_topic(const std::string& text) const {
    std::string t = text;
    for (char& c : t) c = char(std::tolower(static_cast<unsigned char>(c)));
    auto has = [&](const char* w) { return t.find(w) != std::string::npos; };
    if (has("computer") || has("software") || has("algorithm") || has("programming") || has("compiler") || has("cryptograph") ||
        has("operating system") || has("database") || has("internet")) return Skill::Code;
    if (has("statistic") || has("probability") || has("regression") || has("data") || has("machine learning")) return Skill::Data;
    if (has("design") || has("architecture") || has("typography") || has("painting") || has("sculpture") || has("furniture")) return Skill::Design;
    if (has("website") || has("world wide web") || has("html") || has("http")) return Skill::Web;
    if (has("physics") || has("quantum") || has("relativity") || has("chemistry") || has("biology") || has("evolution") ||
        has("genetic") || has("astronom") || has("mathematic") || has("calculus") || has("geometry") || has("particle") ||
        has("thermodynamic") || has("electromagnet") || has("photosynthesis") || has("neuron") || has("dna") || has("medicine")) return Skill::Science;
    if (has("literature") || has("writing") || has("poetry") || has("novel") || has("history") || has("language") ||
        has("linguistic") || has("philosophy") || has("newspaper") || has("printing")) return Skill::Writing;
    return Skill::QA;
}

void LifeSim::do_skill_task() {
    if (!use_pc || feed.items.empty()) return;
    static const char* code_q[] = {
        "write a python fizzbuzz program", "write python code for primes below 120", "write python code for fibonacci up to 20",
        "write python code for factorial 10", "write python code for palindrome check", "write python code for binary search",
        "write python code for gcd", "write python code to sort numbers", "write python code for word count"};
    static const char* sci_q[] = {
        "simulate projectile motion v0=20 angle 35", "simulate a pendulum length 1.0 theta 20", "science report on ohm circuit v=12 r=6",
        "science report on carbon dating after 10000", "simulate logistic population r=0.3 k=1000 t=50", "science report on free fall height 20",
        "science report on snell refraction n1=1 n2=1.33 angle 30"};
    const uint64_t h = hash_u64(config.seed ^ (uint64_t(day_index) * 0x9E3779B97F4A7C15ull + uint64_t(skill_tasks) * 0xBF58476D1CE4E5B9ull + 0x534b494c4cull));
    Skill k = Skill(int(h % 6));
    if (k == Skill::QA) k = Skill::Writing;
    const FeedItem& it = feed.items[size_t((h >> 8) % feed.items.size())];
    std::string req;
    switch (k) {
        case Skill::Code: req = code_q[(h >> 16) % (sizeof(code_q) / sizeof(code_q[0]))]; break;
        case Skill::Science: req = sci_q[(h >> 16) % (sizeof(sci_q) / sizeof(sci_q[0]))]; break;
        case Skill::Web: req = "design a responsive website for " + it.title.substr(0, std::min<size_t>(it.title.size(), 30)); break;
        case Skill::Design: req = "create a brand logo for " + it.title.substr(0, std::min<size_t>(it.title.size(), 24)); break;
        case Skill::Data: {
            std::ostringstream d;
            d << "analyze data:";
            for (int j = 0; j < 7; ++j) d << (j ? ", " : " ") << (4 + int((h >> (3 * j)) & 0x3fu));
            req = d.str();
            break;
        }
        default: req = "summarize " + it.title; break;
    }
    SkillResult res;
    std::string err;
    skills.feed = &feed;
    skills.pc = &pc;
    agent.run_task(skill_name(k), req, skills, &pc, res, err);
    artifacts.push_back(res);
    ++skill_tasks;
    if (!days.empty()) days.back().skill_tasks++;
    if (res.ok && focus_today) brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Dopamine), 0.07f);
}

void LifeSim::write_journal() {
    if (!use_pc || days.empty()) return;
    const LifeDay& d = days.back();
    std::string err;
    const std::string y = current_date().substr(0, 4);
    std::ostringstream line;
    line << std::fixed << std::setprecision(2);
    line << "- " << d.date << " (age " << int(age_years()) << ", " << stage << "): sleep " << (d.sleep_min / 60.0)
         << "h, studied " << d.study_items << " items, " << d.minutes[int(LifeAct::Study)] << " min study, "
         << d.minutes[int(LifeAct::Computer)] << " min computer, mood " << mood << ", health " << health
         << ", energy " << energy << ", money " << money << " EUR, stage " << track << "\n";
    pc.append_file("journal/" + y + ".md", line.str(), err);
    pc_ops_total = double(pc.ops_done());
    if (!shell_tried_today && focus_today) {
        std::string out;
        int code = 0;
        pc.run("echo biobrain journal " + d.date, out, code, err);
        shell_tried_today = true;
    }
}

void LifeSim::run_neuro(LifeAct act, int minutes) {
    NeuroInput in;
    const bool sleeping = act == LifeAct::Sleep;
    const double hour = hour_of_day();
    const double dl = double(daylight_hours(current_date())) / 12.0;
    const bool day = hour >= 7.0 && hour <= 21.0;
    in.clock_h = hour;
    in.light = day ? dl * ((hour < 8.0 || hour > 19.0) ? 0.5 : 1.0) : 0.05;
    in.sleeping = sleeping;
    in.sleep_pressure = float(sleep_pressure);
    in.stress = float(clamp_d(stress + 0.5 * double(neuro.il1 + neuro.il6), 0.0, 1.5));
    in.social = act == LifeAct::Social ? 0.9 : float(social * 0.5);
    in.cognitive = act == LifeAct::Study ? 0.8 : ((act == LifeAct::Work || act == LifeAct::Computer) ? 0.65 : 0.2);
    in.exercise = act == LifeAct::Exercise ? 0.9 : (act == LifeAct::Commute ? 0.3 : 0.05);
    in.hunger = float(clamp_d(1.0 - energy, 0.0, 1.0));
    in.activity = act == LifeAct::Eat ? 2 : 0;
    in.food_fiber = 0.45;
    in.pain = float(clamp_d((1.0 - health) * 0.3, 0.0, 1.0));
    const int nsub = focus_today ? std::max(1, minutes * 60 / 60) : 1;
    const double dt_sub = double(minutes) * 60.0 / double(nsub);
    const double sleep_before = (double(sleep_minutes_today) - (sleeping ? double(minutes) : 0.0)) / 60.0;
    for (int i = 0; i < nsub; ++i) {
        in.dt_s = dt_sub;
        in.hours_slept = sleeping ? sleep_before + (double(i) + 0.5) * dt_sub / 3600.0 : 0.0;
        neuro.step(in);
    }
}

const Image* LifeSim::pick_scene(LifeAct act) {
    if (!use_vision || eyes.images.empty()) return nullptr;
    std::string pref[3];
    int np = 0;
    if (act == LifeAct::Eat) { pref[0] = "food"; np = 1; }
    else if (act == LifeAct::Social) { pref[0] = "face"; pref[1] = "animal"; pref[2] = "insect"; np = 3; }
    else if (act == LifeAct::Work || act == LifeAct::Computer) { pref[0] = "screen"; pref[1] = "object"; np = 2; }
    else if (act == LifeAct::Exercise || act == LifeAct::Relax || act == LifeAct::Commute) { pref[0] = "landscape"; pref[1] = "sky"; pref[2] = "city"; np = 3; }
    else if (act == LifeAct::Chores || act == LifeAct::WindDown) { pref[0] = "object"; pref[1] = "building"; np = 2; }
    else if (act == LifeAct::Study) { pref[0] = "plant"; pref[1] = "object"; pref[2] = "building"; np = 3; }
    size_t match = size_t(-1);
    int cnt = 0;
    const uint64_t h = hash_u64(config.seed ^ (uint64_t(day_index) * 0x9E3779B97F4A7C15ull + uint64_t(chunks) * 0xBF58476D1CE4E5B9ull + uint64_t(act) * 31u));
    for (size_t i = 0; i < eyes.images.size(); ++i) {
        bool ok = false;
        for (int p = 0; p < np; ++p) if (eyes.labels[i] == pref[p]) ok = true;
        if (!ok && act == LifeAct::Study && !last_study_title.empty() && i < eyes.titles.size()) {
            std::string a = last_study_title, b = eyes.titles[i];
            for (char& c : a) c = char(std::tolower(static_cast<unsigned char>(c)));
            for (char& c : b) c = char(std::tolower(static_cast<unsigned char>(c)));
            if (b.size() >= 4 && a.find(b.substr(0, std::min<size_t>(b.size(), 6))) != std::string::npos) ok = true;
        }
        if (ok) {
            ++cnt;
            if (h % uint64_t(cnt) == 0) match = i;
        }
    }
    if (match == size_t(-1)) match = hash_u64(config.seed ^ (uint64_t(chunks) * 13u + uint64_t(age_days))) % eyes.images.size();
    return &eyes.images[match];
}

void LifeSim::see_scene(LifeAct act) {
    const Image* im = pick_scene(act);
    if (!im) return;
    VisualParams vp;
    vp.arousal = float(clamp_d(0.35 + 0.4 * sampled_drive, 0.10, 1.0));
    vp.acetylcholine = float(clamp_d(0.25 + 0.5 * sampled_da, 0.05, 1.0));
    vp.dopamine = float(clamp_d(sampled_da, 0.0, 1.0));
    vp.sleep_stage = 0;
    vp.dt_ms = 100.0f;
    const VisualResult vr = vision.see(*im, nullptr, vp);
    {
        std::vector<float> vfeats;
        vfeats.reserve(16);
        for (float oe : vr.orient_energy) vfeats.push_back(oe);
        vfeats.push_back(vr.v2_contour);
        vfeats.push_back(vr.contrast);
        vfeats.push_back(vr.saturation);
        vfeats.push_back(vr.color_dom[0]);
        vfeats.push_back(vr.color_dom[1]);
        vfeats.push_back(vr.color_dom[2]);
        vfeats.push_back(vr.motion_speed);
        vfeats.push_back(vr.confidence);
        brain.set_visual_features(vfeats, std::max(0.35f, vr.salience));
    }
    const size_t idx = size_t(im - eyes.images.data());
    const std::string title = idx < eyes.titles.size() ? eyes.titles[idx] : std::string();
    const std::string truel = idx < eyes.labels.size() ? eyes.labels[idx] : std::string();
    ++scenes_seen;
    if (vr.saccade) ++vision_saccades;
    if (vr.blink) ++vision_blinks;
    vision_conf_sum += double(vr.confidence);
    vision_nerve_spikes += double(vr.ganglion_spikes);
    if (vr.novelty < 0.25f) ++vision_familiar;
    bool known = false;
    for (const auto& t : seen_scene_titles) if (t == title) known = true;
    if (!known) seen_scene_titles.push_back(title);
    last_scene_title = title;
    last_scene_label = vr.label.empty() ? truel : vr.label;
    mood = clamp_d(mood + 0.008 * double(vr.confidence) + (known ? 0.0 : 0.01 * double(vr.novelty)), -1.0, 1.0);
}

void LifeSim::do_act(LifeAct act, int minutes) {
    if (minutes <= 0) return;
    const double h = double(minutes) / 60.0;
    const double mood0 = mood, energy0 = energy, stress0 = stress, health0 = health;
    const bool sleeping = act == LifeAct::Sleep;
    switch (act) {
        case LifeAct::Sleep:
            sleep_pressure = clamp_d(sleep_pressure - 0.00092 * minutes, 0.03, 1.0);
            energy = clamp_d(energy - 0.00002 * minutes, 0.0, 1.0);
            mood = clamp_d(mood + 0.00008 * minutes, -1.0, 1.0);
            stress = clamp_d(stress - 0.00012 * minutes, 0.0, 1.0);
            sleep_minutes_today += minutes;
            year_sleep_min += minutes;
            break;
        case LifeAct::Eat:
            energy = clamp_d(energy + 0.34, 0.0, 1.0);
            hydration = clamp_d(hydration + 0.25, 0.0, 1.0);
            kcal += 620.0;
            mood = clamp_d(mood + 0.06, -1.0, 1.0);
            stress = clamp_d(stress - 0.03, 0.0, 1.0);
            money -= 5.0;
            break;
        case LifeAct::Work: {
            energy = clamp_d(energy - 0.09 * h, 0.0, 1.0);
            stress = clamp_d(stress + 0.06 * h, 0.0, 1.0);
            mood = clamp_d(mood + 0.01 * h, -1.0, 1.0);
            social = clamp_d(social + 0.04 * h, 0.0, 1.0);
            if (lifetime && track == "career" && !retired) {
                money += (salary_annual / 260.0) * (double(minutes) / 465.0);
                work_minutes_today += minutes;
                career_perf = clamp_d(career_perf + 0.0006 * double(minutes) / 60.0 * (0.5 + sampled_drive), 0.05, 1.0);
            } else {
                money += hourly_wage * h;
                work_minutes_today += minutes;
            }
            steps_taken += int(60 * h * 0.2);
            break;
        }
        case LifeAct::Study:
            energy = clamp_d(energy - 0.04 * h, 0.0, 1.0);
            stress = clamp_d(stress - 0.01 * h, 0.0, 1.0);
            mood = clamp_d(mood + 0.03 * h, -1.0, 1.0);
            if (in_school_block) {
                school_minutes_today += minutes;
                school_perf = clamp_d(school_perf + 0.0016 * double(minutes) * (0.6 + 0.5 * sampled_drive), 0.0, 1.0);
            }
            break;
        case LifeAct::Exercise:
            flesh.muscle_kg = clamp_d(flesh.muscle_kg + 0.0015 * h, 5.0, 55.0);
            if (focus_today && u01(hash_u64(config.seed ^ (uint64_t(day_index) * 31u + uint64_t(chunks) * 7u + 0x57554e44ull))) < 0.0012 * h) {
                flesh.injure(0.2 + 0.35 * u01(hash_u64(config.seed ^ (uint64_t(day_index) * 131u + 0x494e4aull))));
                if (memory_on) memory.add_episode("event", "Got a minor wound while exercising", current_date(), double(age_days), 0.4, emotion_name(affect.state.dominant()), affect.state.valence, "flesh wound injury");
            }
            energy = clamp_d(energy - 0.10 * h, 0.0, 1.0);
            fitness = clamp_d(fitness + 0.022 * h, 0.0, 1.0);
            health = clamp_d(health + 0.001 * h, 0.0, 1.0);
            mood = clamp_d(mood + 0.12 * h, -1.0, 1.0);
            stress = clamp_d(stress - 0.09 * h, 0.0, 1.0);
            hygiene = clamp_d(hygiene - 0.06 * h, 0.0, 1.0);
            steps_taken += 5200;
            exercise_minutes_today += minutes;
            break;
        case LifeAct::Social:
            social = clamp_d(social + 0.24, 0.0, 1.0);
            mood = clamp_d(mood + 0.10, -1.0, 1.0);
            stress = clamp_d(stress - 0.07, 0.0, 1.0);
            energy = clamp_d(energy - 0.04, 0.0, 1.0);
            money -= 9.0;
            ++social_contacts;
            break;
        case LifeAct::Chores:
            hygiene = clamp_d(hygiene + 0.12, 0.0, 1.0);
            stress = clamp_d(stress - 0.02, 0.0, 1.0);
            energy = clamp_d(energy - 0.03, 0.0, 1.0);
            steps_taken += 600;
            break;
        case LifeAct::Relax:
            stress = clamp_d(stress - 0.08 * h * 2.0, 0.0, 1.0);
            mood = clamp_d(mood + 0.04, -1.0, 1.0);
            energy = clamp_d(energy - 0.02, 0.0, 1.0);
            break;
        case LifeAct::Commute:
            steps_taken += 900;
            energy = clamp_d(energy - 0.02, 0.0, 1.0);
            break;
        case LifeAct::WindDown:
            stress = clamp_d(stress - 0.06, 0.0, 1.0);
            mood = clamp_d(mood + 0.03, -1.0, 1.0);
            break;
        case LifeAct::Computer:
            energy = clamp_d(energy - 0.02 * h * 2.0, 0.0, 1.0);
            mood = clamp_d(mood + 0.02 * h * 2.0, -1.0, 1.0);
            if (use_pc && focus_today) {
                std::string err;
                const std::string y = current_date().substr(0, 4);
                std::ostringstream s;
                s << std::fixed << std::setprecision(2) << "- " << current_date() << " " << hour_of_day() << "h: typed notes and organised files on the PC (age "
                  << int(age_years()) << ", mood " << mood << ")\n";
                pc.append_file("journal/" + y + ".md", s.str(), err);
                if (age_years() >= 13.0 && skill_tasks < 40 && focus_days - last_skill_focus >= 40) {
                    last_skill_focus = focus_days;
                    do_skill_task();
                    pc_ops_total = double(pc.ops_done());
                }
            }
            break;
        default:
            break;
    }
    energy = clamp_d(energy - 0.00022 * minutes, 0.0, 1.0);
    hydration = clamp_d(hydration - 0.00028 * minutes, 0.0, 1.0);
    hygiene = clamp_d(hygiene - 0.00010 * minutes, 0.0, 1.0);
    social = clamp_d(social - 0.00042 * minutes, 0.0, 1.0);
    if (!sleeping) {
        sleep_pressure = clamp_d(sleep_pressure + 0.00046 * minutes, 0.0, 1.0);
        awake_minutes_today += minutes;
    }
    if (act == LifeAct::Study) study_action(act, minutes);

    if (focus_today) {
        build_frame(act);
        brain.sleeping = sleeping;
        brain.adeno = clamp_d(0.12 + 0.85 * sleep_pressure, 0.02, 0.95);
        brain.config.learn_ratio = config.learn_ratio * plasticity_mult(age_years());
        const uint32_t ticks = uint32_t(std::max(2.0, std::round(config.life_neural_ms * 2.0 * (sleeping ? 4.0 : 1.0))));
        for (uint32_t t = 0; t < ticks; ++t) brain.step(0.5f);
        neural_ms_total += double(ticks) * 0.5;
        const MotorCommand mc = brain.decode_motor();
        sampled_motor[0] = mc.forward;
        sampled_motor[1] = mc.backward;
        sampled_motor[2] = mc.turn_left;
        sampled_motor[3] = mc.turn_right;
        sampled_motor[4] = mc.gaze_left;
        sampled_motor[5] = mc.gaze_right;
        sampled_motor[6] = mc.push;
        sampled_motor[7] = mc.vocal_pitch;
        sampled_motor[8] = mc.vocal_res;
        sampled_motor[9] = mc.vocal_amp;
        sampled_drive = brain.metrics.learning_drive;
        sampled_da = brain.metrics.dopamine;
        sampled_fatigue = brain.metrics.fatigue;
        sampled_rate = brain.metrics.rate_hz;
        if (act == LifeAct::Eat) brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Dopamine), 0.10f);
        if (act == LifeAct::Social) brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Serotonin), 0.10f);
        if (act == LifeAct::Work) brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Dopamine), 0.06f);
        if (act == LifeAct::Study) brain.inject_chem(uint32_t(Region::Brainstem), uint32_t(Chemical::Dopamine), 0.04f);
        pc_ops_total = double(pc.ops_done());
        if (use_vision && act != LifeAct::Sleep) see_scene(act);
    }
    run_neuro(act, minutes);
    update_habits(act, mood0, energy0, stress0);
    minute += minutes;
    minutes_done[static_cast<size_t>(act)] += minutes;
    year_min[static_cast<size_t>(act)] += minutes;
    ++chunks;
    {
        const double amb = feed.weather_for(current_date()) ? feed.temp_for(current_date()) : feed.climate_temp(current_date());
        const double sick_t = clamp_d(neuro.il1 * 0.6 + neuro.il6 * 0.5 + neuro.tnf * 0.4, 0.0, 1.0);
        flesh.tick(h, energy, fitness, stress, sick_t, amb, sleeping);
        const double gc = clamp_d((mood - mood0) * 3.0 + (energy - energy0) * 1.5 - (stress - stress0) * 2.0 + (health - health0) * 6.0, -1.0, 1.0);
        Appraisal ap;
        ap.goal_congruence = gc;
        ap.novelty = act == LifeAct::Study ? clamp_d(0.25 + 0.5 * sampled_drive + 0.25 * brain.metrics.novelty, 0.0, 1.0)
                                           : (act == LifeAct::Computer ? 0.35 : 0.05);
        if (focus_today && act != LifeAct::Sleep) ap.novelty = clamp_d(ap.novelty + 0.3 * double(brain.metrics.novelty), 0.0, 1.0);
        const double sick = clamp_d(neuro.il1 * 0.6 + neuro.il6 * 0.5 + neuro.tnf * 0.4, 0.0, 1.0);
        ap.threat = clamp_d(std::max(stress * 0.55, sick) + (energy < 0.2 ? 0.3 : 0.0) + 0.4 * flesh.pain, 0.0, 1.0);
        ap.certainty = clamp_d(1.0 - 0.35 * (sleep_debt > 2.0 ? 1.0 : 0.0) - 0.3 * sampled_fatigue, 0.0, 1.0);
        ap.agency = act == LifeAct::Sleep ? 0.15 : 0.7;
        ap.norm = act == LifeAct::Exercise || act == LifeAct::Study ? 0.3 : (act == LifeAct::Chores ? 0.2 : 0.0);
        ap.social_warmth = act == LifeAct::Social ? 0.9 : ((has_partner || !kids.empty()) && (act == LifeAct::Relax || act == LifeAct::Eat) ? 0.3 : 0.0);
        ap.loss = clamp_d(std::max(0.0, -gc) * 0.5 + (health < 0.5 ? 0.2 : 0.0), 0.0, 1.0);
        ap.energy = energy;
        ap.stress = stress;
        ap.drive = clamp_d(sampled_drive, 0.0, 1.0);
        ap.fatigue = clamp_d(sampled_fatigue, 0.0, 1.0);
        ap.during_sleep = sleeping ? 1.0 : 0.0;
        const double engram_dens = clamp_d(std::log1p(double(brain.metrics.learned_synapses + brain.metrics.consolidated)) / 16.0, 0.0, 1.0);
        const double hot_act = clamp_d(std::log1p(double(brain.metrics.spikes_hot)) / 18.0, 0.0, 1.0);
        ap.neural_dopamine = clamp_d(sampled_da, 0.0, 1.0);
        ap.neural_rate_hz = std::max(0.0, sampled_rate);
        ap.engram_density = engram_dens;
        ap.hot_activity = hot_act;
        affect.appraise(ap, h);
        SelfInputs si;
        si.energy = energy; si.health = health; si.fitness = fitness; si.hygiene = hygiene; si.social = social; si.stress = stress;
        si.mood = mood; si.valence = affect.state.valence; si.arousal = affect.state.arousal; si.drive = sampled_drive; si.fatigue = sampled_fatigue;
        si.act_index = LifeEngine::policy_index(int(act));
        si.outcome = gc;
        si.novelty = ap.novelty;
        si.neural_dopamine = ap.neural_dopamine;
        si.neural_rate_hz = ap.neural_rate_hz;
        si.engram_density = engram_dens;
        si.hot_activity = hot_act;
        self_model.observe(si, affect.state);
        if (focus_today && !sleeping) {
            brain.apply_global_credit(gc);
            Region top_reg = Region::Neocortex;
            if (act == LifeAct::Study || act == LifeAct::Computer) top_reg = Region::Hippocampus;
            else if (act == LifeAct::Social) top_reg = Region::AmygdalaHypothalamus;
            else if (act == LifeAct::Exercise) top_reg = Region::Cerebellum;
            else if (act == LifeAct::Work) top_reg = Region::BasalGanglia;
            brain.apply_workspace_feedback(top_reg, float(clamp_d(0.45 + 0.4 * ap.novelty + 0.25 * std::fabs(gc), 0.2, 1.2)), 3);
        }
        if (engine.has_pending) {
            const bool wknd = date_weekday(current_date()) == 0 || date_weekday(current_date()) == 6;
            const std::vector<float> next_state = engine.make_state(energy, hydration, health, fitness, hygiene, social, stress, sleep_pressure,
                sleep_debt, mood, affect.state.valence, affect.state.arousal, sampled_drive, sampled_fatigue, age_years(), hour_of_day(),
                wknd ? 1.0 : 0.0, retired ? 1.0 : 0.0);
            engine.observe(next_state, true);
        }
    }
}

LifeAct LifeSim::choose_act(bool weekend, bool work_block, bool school_block, bool lunch, bool wind, bool bedtime) {
    (void)weekend;
    const double age = age_years();
    if (bedtime) return LifeAct::Sleep;
    if (lunch) return LifeAct::Eat;
    if (work_block) return LifeAct::Work;
    if (school_block) return LifeAct::Study;
    if (wind) return LifeAct::WindDown;
    if (sleep_pressure >= 0.95) return LifeAct::Sleep;
    struct Cand { LifeAct a; double s; };
    std::vector<Cand> c;
    const double drive = clamp_d(sampled_drive, 0.0, 1.0);
    const double da = clamp_d(sampled_da, 0.0, 1.0);
    const double fatigue = clamp_d(sampled_fatigue, 0.0, 1.0);
    const double arousal = clamp_d(sampled_rate / 2.0, 0.0, 1.5);
    const bool infant = age < 2.0;
    const bool preschool = age >= 2.0 && age < 6.0;
    const double mc_push = sampled_motor[6];
    const double mc_back = sampled_motor[1];
    const double mc_fl = sampled_motor[2];
    const double mc_fr = sampled_motor[3];
    const double mc_gl = sampled_motor[4];
    const double mc_va = sampled_motor[9];
    const double mc_vr = sampled_motor[8];
    const double kids_load = double(kids.size()) * (age < 50.0 ? 1.0 : 0.0);
    auto add = [&](LifeAct a, double need) {
        double s = need + 0.34 * habit[static_cast<size_t>(a)];
        s += 0.32 * u01(hash_u64(config.seed ^ (uint64_t(day_index) * 0x9E3779B97F4A7C15ull + uint64_t(chunks) * 0xBF58476D1CE4E5B9ull + uint64_t(a) * 0x94D049BB133111EBull)));
        c.push_back({a, s});
    };
    if (energy < 0.84) add(LifeAct::Eat, 5.0 * std::max(0.0, 0.62 - energy) + 0.25 * mc_push + (infant ? 0.8 : 0.15));
    add(LifeAct::Study, 0.50 + 1.05 * drive + 0.25 * mc_gl + 0.25 * mc_vr - 0.5 * fatigue + (infant || preschool ? 0.5 : 0.0));
    if (age >= 2.0) {
        add(LifeAct::Exercise, 0.50 + 1.7 * std::max(0.0, 0.62 - fitness) + 0.30 * (1.0 - stress) + 0.2 * mc_fl - 0.3 * fatigue + (age < 13 ? 0.2 : 0.0) - (age >= 70 ? 0.2 : 0.0));
    }
    add(LifeAct::Social, 0.30 + 2.2 * std::max(0.0, 0.58 - social) + 0.3 * mc_va + 0.25 * mc_fr + 0.12 * da + (infant ? 0.6 : 0.0) + (age >= 70 ? 0.4 : 0.0));
    if (age >= 3.0) {
        add(LifeAct::Chores, 0.20 + 2.0 * std::max(0.0, 0.80 - hygiene + 0.05 * kids_load) + 0.2 * mc_push + (age >= 26 ? 0.2 * kids_load : 0.0) - (age < 6 ? 0.8 : 0.0));
    }
    add(LifeAct::Relax, 0.30 + 1.5 * stress + 0.8 * fatigue + 0.25 * mc_back + 0.2 * (1.0 - arousal) + (age >= 65 ? 0.35 : 0.0));
    if (age >= 6.0) {
        add(LifeAct::Computer, 0.30 + 0.30 * drive + 0.2 * mc_gl + (age >= 13 ? 0.18 : 0.0) + (track == "career" && !retired ? 0.15 : 0.0));
    }
    std::vector<float> decision_state;
    if (!c.empty()) {
        decision_state = engine.make_state(energy, hydration, health, fitness, hygiene, social, stress, sleep_pressure, sleep_debt, mood,
            affect.state.valence, affect.state.arousal, sampled_drive, sampled_fatigue, age, hour_of_day(), weekend ? 1.0 : 0.0, retired ? 1.0 : 0.0);
        const std::vector<float> lg = engine.logits(decision_state);
        double mean = 0.0;
        for (float v : lg) mean += double(v);
        mean /= double(std::max<size_t>(1, lg.size()));
        for (auto& cd : c) {
            const int pi = LifeEngine::policy_index(int(cd.a));
            if (pi >= 0 && pi < int(lg.size())) cd.s += 0.9 * std::tanh(double(lg[size_t(pi)]) - mean);
        }
    }
    std::sort(c.begin(), c.end(), [](const Cand& x, const Cand& y) { return x.s > y.s; });
    const LifeAct chosen = c.empty() ? LifeAct::Relax : c.front().a;
    engine.set_pending(decision_state, LifeEngine::policy_index(int(chosen)));
    return chosen;
}

void LifeSim::birthday_events(int di, double age) {
    if (!lifetime || di == 0 || di % 365 != 0) return;
    const int a = di / 365;
    (void)age;
    if (a == 1) {
        static const char* words[] = {"mama", "dada", "ball", "no", "more", "bye"};
        note_event(std::string("First word: '") + words[hash_u64(config.seed ^ 0x574f5244ull) % 6] + "' and first steps");
    }
    if (a == 3) note_event("Started preschool");
    if (a != track_years && false) {}
    if (a == 6 && track == "infant") {
        track = "school";
        stage = "childhood";
        note_event("Started school (first grade)");
    } else if (a > 6 && a < 19 && track == "school") {
        if (a == 12) note_event("Finished primary school, started secondary school");
        if (a == 15) {
            std::string best_t = "general studies";
            double bm = -1.0;
            for (size_t i = 0; i < mastery_topics.size(); ++i) if (mastery[i] > bm) { bm = mastery[i]; best_t = mastery_topics[i]; }
            note_event("Favourite subject: " + field_label(best_t) + " (mastery " + std::to_string(int(bm * 100)) + "%)");
        }
    }
    if (a == 19 && track == "school") {
        double best_m = -1.0;
        std::string best_t = "culture";
        for (size_t i = 0; i < mastery_topics.size(); ++i) {
            const double mv = mastery[i] + 0.04 * u01(hash_u64(config.seed ^ (uint64_t(i) * 0x9E3779B97F4A7C15ull + 0x444f4dull)));
            if (mv > best_m) { best_m = mv; best_t = mastery_topics[i]; }
        }
        top_domain = best_t;
        note_event("Graduated secondary school (performance " + std::to_string(int(school_perf * 100)) + "%)");
        if (school_perf > 0.60) {
            track = "university";
            track_years = 4;
            qualification = "studying " + field_label(top_domain);
            note_event("Entered university to study " + field_label(top_domain));
        } else {
            track = "vocational";
            track_years = 2;
            qualification = "studying vocational " + field_label(top_domain);
            note_event("Started a vocational apprenticeship in " + field_label(top_domain));
        }
        stage = "young_adult";
    } else if (a > 19 && (track == "university" || track == "vocational")) {
        --track_years;
        if (track_years <= 0) {
            const bool do_master = track == "university" && !bachelor_done && school_perf > 0.72 &&
                                   u01(hash_u64(config.seed ^ 0x4d4153544552ull)) < 0.65;
            if (do_master) {
                bachelor_done = true;
                qualification = "Bachelor of " + field_label(top_domain);
                track_years = 2;
                note_event("Graduated with a " + qualification + "; started a Master's degree");
            } else {
                if (track == "university") {
                    qualification = (bachelor_done ? "Master of " : "Bachelor of ") + field_label(top_domain);
                } else {
                    qualification = "Vocational certificate in " + field_label(top_domain);
                }
                note_event("Graduated: " + qualification);
                track = "career";
                career_level = 0;
                career_years = 0;
                job_title = job_for(top_domain, 0);
                salary_annual = base_salary_for(qualification) * (0.8 + 0.5 * mastery_of(top_domain));
                last_salary = salary_annual;
                note_event("First job: " + job_title + " at " + std::to_string(int(salary_annual)) + " EUR/year");
            }
        }
    }
    if (track == "career" && !retired) {
        ++career_years;
        if (a >= 65) {
            retired = true;
            last_salary = salary_annual;
            pension_annual = 0.55 * salary_annual;
            job_title = std::string("Retired (") + job_title + ")";
            track = "retired";
            stage = "retirement";
            note_event("Retired after " + std::to_string(career_years) + " years of work; pension " + std::to_string(int(pension_annual)) + " EUR/year");
        } else {
            salary_annual *= (1.012 + 0.018 * career_perf + 0.010 * mastery_of(top_domain));
            if (salary_annual > 260000.0) salary_annual = 260000.0;
            if (career_years > 0 && career_years % 5 == 0 && career_level < 3) {
                ++career_level;
                job_title = job_for(top_domain, career_level);
                salary_annual = std::min(260000.0, salary_annual * 1.08);
                note_event("Promotion: " + job_title + " (" + std::to_string(int(salary_annual)) + " EUR/year)");
            }
        }
    }
    if (a >= 24 && !has_partner) {
        if (u01(hash_u64(config.seed ^ (uint64_t(a) * 0x9E3779B97F4A7C15ull + 0x50415254ull))) < 0.22 + 0.25 * social) {
            has_partner = true;
            partner_name = pick_name(hash_u64(config.seed ^ (uint64_t(a) * 31u + 0x504152544e4552ull)));
            note_event("Met partner " + partner_name);
        }
    }
    if (has_partner && a >= 27 && a <= 42 && kids.size() < 3) {
        if (u01(hash_u64(config.seed ^ (uint64_t(a) * 0xBF58476D1CE4E5B9ull + 0x4b4944ull))) < 0.17 + 0.10 * (1.0 - stress)) {
            const std::string kn = pick_name(hash_u64(config.seed ^ (uint64_t(a) * 17u + kids.size() * 131u + 0x4b4944e44554ull)));
            kids.push_back(kn);
            kid_birth_days.push_back(di);
            note_event("Child born: " + kn);
        }
    }
    if (!homeowner && has_partner && a >= 28 && money > 30000.0) {
        homeowner = true;
        money -= 25000.0;
        note_event("Bought a home");
    }
    if (!cond_htn && a >= 40 && health < 0.72) { cond_htn = true; note_event("Diagnosed with high blood pressure"); }
    if (!cond_back && a >= 45 && health < 0.62) { cond_back = true; note_event("Chronic back pain began"); }
    if (!cond_heart && a >= 60 && health < 0.5) { cond_heart = true; note_event("Heart condition diagnosed"); }
    if (a == 65 && !retired) {
        retired = true;
        last_salary = salary_annual;
        pension_annual = 0.55 * salary_annual;
        if (!job_title.empty()) job_title = std::string("Retired (") + job_title + ")";
        track = "retired";
        stage = "retirement";
        note_event("Retired; pension " + std::to_string(int(pension_annual)) + " EUR/year");
    }
    if (a == 70 || a == 80) note_event("Celebrated " + std::to_string(a) + "th birthday");
    stage = stage_for_age(double(di) / 365.25);
}

void LifeSim::record_year() {
    if (!lifetime) return;
    const int a = std::max(0, age_days / 365);
    std::ostringstream t;
    t << std::fixed << std::setprecision(3);
    t << "{\"age\":" << a << ",\"date\":\"" << current_date() << "\",\"stage\":\"" << stage << "\",\"track\":\"" << track
      << "\",\"sleep_h\":" << (year_sleep_min > 0.0 ? (year_sleep_min / 365.0 / 60.0) : 0.0)
      << ",\"mood\":" << mood << ",\"health\":" << health << ",\"fitness\":" << fitness << ",\"money\":" << money
      << ",\"study_items\":" << (int(study_items_total) - year_study0) << ",\"mastery_sum\":" << mastery_sum()
      << ",\"school_perf\":" << school_perf << ",\"career_perf\":" << career_perf << ",\"job\":\"" << jesc(job_title)
      << "\",\"salary\":" << salary_annual << ",\"qualification\":\"" << jesc(qualification) << "\",\"partner\":\""
      << jesc(has_partner ? partner_name : std::string()) << "\",\"children\":" << kids.size()
      << ",\"brain_learned_synapses\":" << brain.metrics.learned_synapses
      << ",\"brain_consolidated\":" << brain.metrics.consolidated
      << ",\"brain_edge_updates\":" << brain.metrics.edge_updates
      << ",\"pc_ops\":" << int(pc_ops_total);
    t << ",\"min\":{";
    for (int i = 0; i < static_cast<int>(LifeAct::Count); ++i) {
        if (i) t << ",";
        t << "\"" << life_act_name(LifeAct(i)) << "\":" << int(year_min[i]);
    }
    t << "}}";
    year_lines.push_back(t.str());
    trace_lines.push_back(t.str());
    if (memory_on) {
        std::ostringstream ys;
        ys << "Age " << a << ", " << stage << ": " << (job_title.empty() ? track : job_title) << ", health " << int(health * 100)
           << " percent, mood " << int(mood * 100) << ", " << int(study_items_total) - year_study0 << " things studied this year";
        memory.add_episode("year", ys.str(), current_date(), double(age_days), 0.5, emotion_name(affect.state.dominant()), affect.state.valence, "year summary");
        memory.add_words(ys.str(), current_date());
    }
    for (int i = 0; i < static_cast<int>(LifeAct::Count); ++i) year_min[i] = 0.0;
    year_study0 = int(study_items_total);
    year_money0 = money;
    year_sleep_min = 0.0;
}

void LifeSim::run_day(int di) {
    day_index = di;
    if (lifetime) age_days = di;
    minute = 0;
    const double age = age_years();
    const std::string date = current_date();
    const int wd = date_weekday(date);
    const bool weekend = wd == 0 || wd == 6;
    const float temp = feed.weather_for(date) ? feed.temp_for(date) : feed.climate_temp(date);
    const float precip = feed.precip_for(date);
    awake_minutes_today = 0.0;
    sleep_minutes_today = 0.0;
    work_minutes_today = 0;
    school_minutes_today = 0;
    exercise_minutes_today = 0;
    day_study0 = int(study_items_total);
    shell_tried_today = false;
    if (lifetime) {
        focus_today = config.life_focus_every > 0 ? (di % int(config.life_focus_every) == 0) : false;
        if (di == 0) focus_today = true;
        if (focus_today) ++focus_days;
        stage = stage_for_age(age);
        if (di > 0 && di % 365 == 0) {
            note_event("Turned " + std::to_string(di / 365));
            birthday_events(di, age);
        }
        if (di > 0) {
            const int mo = std::atoi(date.substr(5, 2).c_str());
            const bool winter = mo >= 11 || mo <= 2;
            const double p = 0.0022 * (winter ? 2.0 : 1.0) * (1.0 + 0.6 * stress + (sleep_debt > 2.0 ? 0.6 : 0.0));
            if (u01(hash_u64(config.seed ^ (uint64_t(age_days) * 0x9E3779B97F4A7C15ull + 0x494c4cull))) < p) {
                neuro.infect(0.35 + 0.3 * u01(hash_u64(config.seed + uint64_t(age_days) * 7u + 3)));
                ++infections;
            }
        }
    } else {
        focus_today = true;
    }
    const double m0 = brain.metrics.spikes_cold + brain.metrics.spikes_warm + brain.metrics.spikes_hot;
    const double ls0 = double(brain.metrics.learned_synapses);
    const double rf0 = double(brain.metrics.reinforced);
    const double cs0 = double(brain.metrics.consolidated);
    const double eu0 = double(brain.metrics.edge_updates);
    const double rw0 = double(brain.metrics.rewires);
    LifeDay d;
    d.date = date;
    d.stage = stage;
    d.weekday = wd;
    d.age_years = int(age);
    d.focus = focus_today;
    d.temp_c = temp;
    d.precip = precip;
    const int rem0 = int(remembered_total);
    if (sleep_pressure < 0.05 && di > 0) sleep_pressure = 0.08;
    brain.sleeping = false;
    const double sick0 = clamp_d(neuro.il1 * 0.5 + neuro.il6 * 0.4 + neuro.tnf * 0.3, 0.0, 1.0);
    const double sleep_h = sleep_need_h(age) + 0.9 * sick0;
    const int bed_min = clampi(kDayMinutes - int(sleep_h * 60.0) + 15, 8 * 60, kDayMinutes - 1);
    const bool infant = age < 2.0;
    const bool working_day = !weekend && track == "career" && !retired;
    const bool school_day = !weekend && track == "school";
    const bool uni_day = !weekend && (track == "university" || track == "vocational");
    while (minute < kDayMinutes && alive) {
        const double h = hour_of_day();
        const bool work_block = working_day && h >= 9.0 && h < 17.0 && !(minute < 0);
        const bool school_block = school_day && h >= 8.5 && h < (age < 13.0 ? 13.5 : 15.0);
        const bool uni_block = uni_day && h >= 9.0 && h < 15.0;
        const bool block = work_block || school_block || uni_block;
        const bool lunch = block && h >= 12.5 && h < 13.2;
        const bool wind = minute >= bed_min - 35 && minute < bed_min;
        const bool bedtime = minute >= bed_min;
        if (bedtime) {
            const int sl = std::max(0, kDayMinutes - minute);
            if (sl > 0) {
                in_school_block = false;
                brain.sleeping = true;
                do_act(LifeAct::Sleep, sl);
                if (memory_on) memory.consolidate(config.seed ^ (uint64_t(di) * 0x9E3779B97F4A7C15ull + 0x534c4545ull), 6000);
                d.sleep_min += sl;
                d.minutes[static_cast<size_t>(LifeAct::Sleep)] += sl;
                sleep_sessions++;
                {
                    int rem = sl, pos = 0;
                    while (rem > 0) {
                        const int cyc = pos % 90;
                        const int st = cyc < 5 ? 1 : (cyc < 30 ? 2 : (cyc < 65 ? 3 : (cyc < 80 ? 2 : 4)));
                        sleep_stage_min[st] += 1.0;
                        --rem;
                        ++pos;
                    }
                }
                last_sleep_h = double(sl) / 60.0;
                const double diff = last_sleep_h - (sleep_h - 0.45);
                sleep_debt = clamp_d(sleep_debt - (diff > 0.0 ? diff * 0.25 : diff * 0.8), 0.0, 8.0);
                minute = kDayMinutes;
            }
            break;
        }
        in_school_block = school_block || uni_block;
        in_work_block = work_block;
        LifeAct act = choose_act(weekend, work_block, school_block || uni_block, lunch, wind, false);
        if (infant && act == LifeAct::Study) act = (chunks % 2 == 0) ? LifeAct::Study : LifeAct::Relax;
        int dur = 30;
        switch (act) {
            case LifeAct::Work: dur = 55 + int(hash_u64(config.seed + uint64_t(chunks) * 13u) % 50u); dur = std::min(dur, int((17.0 - h) * 60.0)); if (dur < 10) dur = 10; break;
            case LifeAct::Eat: dur = 25; break;
            case LifeAct::Study: dur = block ? 50 : 35; break;
            case LifeAct::Exercise: dur = 40; break;
            case LifeAct::Social: dur = 60; break;
            case LifeAct::Chores: dur = 30; break;
            case LifeAct::Relax: dur = 30; break;
            case LifeAct::WindDown: dur = 30; break;
            case LifeAct::Commute: dur = 15; break;
            case LifeAct::Computer: dur = 35; break;
            default: dur = 30; break;
        }
        if (act == LifeAct::Study && block) dur = std::min(dur, std::max(5, int((school_block ? (age < 13.0 ? 13.5 : 15.0) : 15.0) * 60.0 + 420.0 - double(minute))));
        if (minute + dur > bed_min) dur = std::max(5, bed_min - minute);
        do_act(act, dur);
        d.minutes[static_cast<size_t>(act)] += dur;
    }
    in_school_block = false;
    in_work_block = false;
    if (lifetime) {
        if (retired && pension_annual > 0.0) money += pension_annual / 365.0;
        if (!kids.empty()) money -= 14.0 * double(kids.size()) * (age < 52.0 ? 1.0 : 0.0);
        const double agef = double(age_days) / 365.25;
        double yearly = 0.004 + std::max(0.0, agef - 45.0) * 0.0016 + (cond_htn ? 0.006 : 0.0) + (cond_heart ? 0.020 : 0.0) +
                        0.004 * stress + 0.01 * std::max(0.0, sleep_debt - 1.0);
        yearly -= 0.007 * std::min(1.5, double(exercise_minutes_today) / 40.0);
        yearly -= (sleep_minutes_today >= int(sleep_h * 60.0) - 25) ? 0.006 : 0.0;
        yearly -= (fitness > 0.55) ? 0.004 : 0.0;
        health = clamp_d(health - yearly / 365.0, 0.03, 1.0);
        hygiene = clamp_d(hygiene - (kids.empty() ? 0.0 : 0.02), 0.0, 1.0);
        const double sick_now = clamp_d(neuro.il1 * 0.5 + neuro.il6 * 0.4 + neuro.tnf * 0.3, 0.0, 1.0);
        if (sick_now > 0.0) {
            mood = clamp_d(mood - 0.12 * sick_now, -1.0, 1.0);
            energy = clamp_d(energy - 0.015 * sick_now, 0.0, 1.0);
        }
        if (!was_sick && sick_now > 0.22) {
            was_sick = true;
            ++fevers;
            note_event("Fell ill (fever and fatigue)");
        } else if (was_sick && neuro.pathogen <= 0.0 && sick_now < 0.08) {
            was_sick = false;
            note_event("Recovered from illness");
        }
        if (exercise_minutes_today == 0) fitness = clamp_d(fitness - 0.0016, 0.0, 1.0);
        for (int i = 0; i < static_cast<int>(LifeAct::Count); ++i) habit[size_t(i)] = clamp_d(habit[size_t(i)] * 0.99, 0.0, 1.0);
    }
    d.study_items = int(study_items_total) - day_study0;
    d.remembered_total = int(remembered_total) - rem0;
    d.sleep_min = int(sleep_minutes_today);
    d.energy_end = energy;
    d.mood_end = mood;
    d.stress_end = stress;
    d.health_end = health;
    d.fitness_end = fitness;
    d.money_end = money;
    d.sleep_debt_end = sleep_debt;
    d.mastery_sum = mastery_sum();
    d.brain_spikes = (brain.metrics.spikes_cold + brain.metrics.spikes_warm + brain.metrics.spikes_hot) - m0;
    d.learned_synapses = double(brain.metrics.learned_synapses) - ls0;
    d.reinforced = double(brain.metrics.reinforced) - rf0;
    d.consolidated = double(brain.metrics.consolidated) - cs0;
    d.edge_updates = double(brain.metrics.edge_updates) - eu0;
    d.rewires = double(brain.metrics.rewires) - rw0;
    d.learning_drive = sampled_drive;
    d.valence_end = affect.state.valence;
    d.arousal_end = affect.state.arousal;
    d.self_prediction_error = self_model.prediction_error_ema;
    d.feeling = affect.state.feeling_words();
    d.dominant_emotion = emotion_name(affect.state.dominant());
    d.core_temp_end = flesh.core_temp;
    d.comfort_end = flesh.comfort();
    d.wound_end = flesh.wound;
    days.push_back(d);
    if (memory_on && !lifetime) {
        std::ostringstream ds;
        ds << d.date << ": felt " << d.feeling << ", studied " << d.study_items << " things, slept " << (d.sleep_min / 60)
           << " hours, mood " << int(d.mood_end * 100) << " percent";
        memory.add_episode("day", ds.str(), d.date, double(age_days), 0.35, d.dominant_emotion, d.valence_end, "day summary");
        memory.add_words(ds.str(), d.date);
    }
    if (focus_today) write_journal();
    if (!lifetime) {
        std::ostringstream t;
        t << std::fixed << std::setprecision(3);
        t << "{\"day\":" << di << ",\"date\":\"" << d.date << "\",\"weekday\":" << d.weekday
          << ",\"temp_c\":" << d.temp_c << ",\"precip\":" << d.precip
          << ",\"sleep_min\":" << d.sleep_min << ",\"study_items\":" << d.study_items
          << ",\"energy\":" << d.energy_end << ",\"mood\":" << d.mood_end << ",\"stress\":" << d.stress_end
          << ",\"fitness\":" << d.fitness_end << ",\"money\":" << d.money_end
          << ",\"sleep_debt\":" << d.sleep_debt_end << ",\"mastery_sum\":" << d.mastery_sum
          << ",\"learning_drive\":" << d.learning_drive << ",\"valence\":" << d.valence_end
          << ",\"feeling\":\"" << jesc(d.feeling) << "\",\"min\":{";
        for (int i = 0; i < static_cast<int>(LifeAct::Count); ++i) {
            if (i) t << ",";
            t << "\"" << life_act_name(LifeAct(i)) << "\":" << d.minutes[i];
        }
        t << "}}";
        trace_lines.push_back(t.str());
    } else {
        if ((age_days + 1) % 365 == 0) record_year();
        const double agef = double(age_days) / 365.25;
        if (age_days + 1 >= int(life_years * 365.25) - 1) {
            kill("old age");
        } else if (agef > 70.0) {
            const double p = 0.000006 * std::exp((agef - 70.0) * 0.075) / std::max(0.35, health);
            if (u01(hash_u64(config.seed ^ (uint64_t(age_days) * 0x9E3779B97F4A7C15ull + 0xD1Eull))) < p) kill("age-related illness");
        }
    }
}

void LifeSim::run(int n_days) {
    lifetime = false;
    for (int i = 0; i < n_days; ++i) run_day(i);
    save_memory();
}

void LifeSim::run_lifetime() {
    lifetime = true;
    auto wall0 = std::chrono::steady_clock::now();
    const int max_days = int(life_years * 365.25) + 2;
    for (int di = 0; di < max_days && alive; ++di) {
        run_day(di);
        if (!alive) break;
        if (config.life_speed > 0.0) {
            const double target = double(di + 1) / config.life_speed;
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
            if (target > elapsed) std::this_thread::sleep_for(std::chrono::duration<double>(target - elapsed));
        }
    }
    if (alive) kill("old age");
    save_memory();
    wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
}

void LifeSim::save_memory() {
    if (!memory_on) return;
    memory.set_profile("name", person_name);
    memory.set_profile("self_description", self_model.self_description());
    memory.set_profile("feeling", affect.state.feeling_words());
    memory.set_profile("valence", std::to_string(affect.state.valence));
    memory.set_profile("arousal", std::to_string(affect.state.arousal));
    memory.set_profile("reflectivity_index", std::to_string(self_model.reflectivity_index()));
    memory.set_profile("self_prediction_error", std::to_string(self_model.prediction_error_ema));
    memory.set_profile("agency_accuracy", std::to_string(self_model.agency_accuracy));
    memory.set_profile("awareness_statement", "functional self-model, not proven phenomenal self-awareness");
    std::string refl;
    for (const auto& r : self_model.reflect_lines()) { if (!refl.empty()) refl += " "; refl += r; }
    memory.set_profile("reflections", refl);
    std::string gm;
    for (const auto& g : self_model.what_makes_me_feel()) { if (!gm.empty()) gm += ", "; gm += g; }
    memory.set_profile("what_makes_me_feel", gm);
    {
        std::ostringstream tr;
        tr << std::fixed << std::setprecision(2) << "curiosity " << self_model.trait_curiosity << ", sociability " << self_model.trait_sociability
           << ", steadiness " << self_model.trait_steadiness << ", openness " << self_model.trait_openness << ", conscientiousness " << self_model.trait_conscientiousness;
        memory.set_profile("traits", tr.str());
    }
    {
        std::ostringstream vv;
        vv << std::fixed << std::setprecision(2) << "curiosity=" << engine.values.curiosity << ", health=" << engine.values.health
           << ", social=" << engine.values.social << ", security=" << engine.values.security << ", calm=" << engine.values.calm
           << ", achievement=" << engine.values.achievement;
        memory.set_profile("values", vv.str());
    }
    memory.set_profile("age_years", std::to_string(age_years()));
    memory.set_profile("qualification", qualification);
    memory.set_profile("job", job_title);
    memory.set_profile("partner", has_partner ? partner_name : "");
    memory.set_profile("children", std::to_string(kids.size()));
    memory.set_profile("skills", skills.book.json());
    memory.set_profile("brain_neurons", std::to_string(config.neurons));
    memory.set_profile("brain_learned_synapses", std::to_string(brain.metrics.learned_synapses));
    memory.set_profile("brain_consolidated", std::to_string(brain.metrics.consolidated));
    memory.set_profile("brain_hot_spikes", std::to_string(brain.metrics.spikes_hot));
    memory.set_profile("brain_rate_hz", std::to_string(sampled_rate));
    memory.set_profile("brain_dopamine", std::to_string(sampled_da));
    memory.set_profile("brain_engram_density", std::to_string(self_model.last_engram_density));
    memory.set_profile("brain_trainable_params", std::to_string(brain.metrics.trainable_params));
    memory.set_profile("brain_credit_updates", std::to_string(brain.metrics.global_credit_updates));
    memory.set_profile("brain_thalamocortical_feedbacks", std::to_string(brain.metrics.thalamocortical_feedbacks));
    memory.set_profile("brain_astro_atp", std::to_string(brain.metrics.astro_atp_mean));
    memory.set_profile("brain_creb_frac", std::to_string(brain.metrics.creb_active_frac));
    memory.set_profile("brain_myelin_mean", std::to_string(brain.metrics.myelin_mean));
    memory.set_profile("brain_structural_rewires", std::to_string(brain.metrics.structural_rewires));
    memory.set_profile("brain_microglia_prunes", std::to_string(brain.metrics.microglia_prunes));
    memory.set_profile("last_date", current_date());
    std::string summary;
    for (size_t i = story.size() > 8 ? story.size() - 8 : 0; i < story.size(); ++i) { if (!summary.empty()) summary += " | "; summary += story[i]; }
    memory.set_profile("life_tail", summary);
    std::string err;
    memory.save(config.memory_dir, err);
}

std::string LifeSim::trace_json() const {
    std::ostringstream o;
    for (const auto& l : trace_lines) o << l << "\n";
    return o.str();
}

std::string LifeSim::report_json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(6);
    o << "{\"mode\":\"life_2026\",\"version\":1,\"start_date\":\"" << start_iso << "\",\"days\":" << days.size();
    o << ",\"end_date\":\"" << (days.empty() ? start_iso : days.back().date) << "\"";
    o << ",\"feed\":{\"loaded\":\"" << jesc(feed.loaded_from) << "\",\"items\":" << feed.items.size()
      << ",\"rejected_slop\":" << feed.rejected_slop << ",\"domain\":\"curated encyclopedic + weather\"}";
    o << ",\"weather\":{\"city\":\"" << jesc(feed.weather.city) << "\",\"valid\":" << (feed.weather.valid ? "true" : "false")
      << ",\"t_now\":" << feed.weather.t_now << "}";
    o << ",\"info_diet\":{\"curated_only\":true,\"slop_exposure\":" << slop_exposure << ",\"brainrot_blocked\":" << brainrot_blocked
      << ",\"filtered_out\":" << filtered_out << "}";
    o << ",\"speed\":{\"life_speed_days_per_s\":" << config.life_speed << ",\"wall_s\":" << wall_s
      << ",\"achieved_days_per_wall_s\":" << (wall_s > 0.0 ? double(days.size()) / wall_s : 0.0)
      << ",\"achieved_years_per_min\":" << (wall_s > 0.0 ? double(days.size()) / wall_s * 60.0 / 365.25 : 0.0) << "}";
    o << ",\"pc\":{\"enabled\":" << (use_pc ? "true" : "false") << ",\"root\":\"" << jesc(pc.root()) << "\",\"os\":\""
      << jesc(pc.os()) << "\",\"ops\":" << pc.ops_done() << "}";
    o << ",\"vision\":{\"enabled\":" << (use_vision ? "true" : "false") << ",\"dataset_images\":" << eyes.images.size()
      << ",\"scenes_seen\":" << scenes_seen << ",\"familiar\":" << vision_familiar << ",\"saccades\":" << vision_saccades
      << ",\"blinks\":" << vision_blinks
      << ",\"mean_confidence\":" << (scenes_seen > 0 ? vision_conf_sum / double(scenes_seen) : 0.0)
      << ",\"ganglion_spikes\":" << vision_nerve_spikes << ",\"last_scene\":\"" << jesc(last_scene_title)
      << "\",\"last_label\":\"" << jesc(last_scene_label) << "\",\"seen_titles\":[";
    for (size_t i = 0; i < seen_scene_titles.size() && i < 64; ++i) {
        if (i) o << ",";
        o << "\"" << jesc(seen_scene_titles[i]) << "\"";
    }
    o << "]}";
    o << ",\"skills\":" << skills.book.json();
    o << ",\"skill_tasks\":" << skill_tasks << ",\"artifacts\":[";
    for (size_t i = 0; i < artifacts.size(); ++i) {
        const auto& a = artifacts[i];
        if (i) o << ",";
        o << "{\"skill\":\"" << jesc(a.kind_name) << "\",\"ok\":" << (a.ok ? "true" : "false") << ",\"title\":\"" << jesc(a.title)
          << "\",\"verification\":\"" << jesc(a.verification) << "\",\"files\":[";
        for (size_t k = 0; k < a.files.size(); ++k) { if (k) o << ","; o << "\"" << jesc(a.files[k]) << "\""; }
        o << "]}";
    }
    o << "]";
    o << ",\"computer_agent\":" << (agent.frames > 0 ? agent.log_json() : std::string("{}"));
    o << ",\"neuro\":" << neuro.json();
    o;
    {
        std::string cj = NeuroSystem::census().json();
        o << ",\"neuro_census\":" << cj;
    }
    o << ",\"sleep_architecture\":{\"N1_min\":" << sleep_stage_min[1] << ",\"N2_min\":" << sleep_stage_min[2] << ",\"N3_min\":" << sleep_stage_min[3] << ",\"REM_min\":" << sleep_stage_min[4] << ",\"infections\":" << infections << ",\"fevers\":" << fevers << "}";
    o << ",\"affect\":" << affect.state.json();
    o << ",\"affect_stats\":{\"updates\":" << affect.updates << ",\"mean_valence\":" << affect.mean_valence()
      << ",\"peak_valence\":" << affect.peak_valence << ",\"trough_valence\":" << affect.trough_valence << "}";
    o << ",\"self_model\":" << self_model.json();
    o << ",\"understanding\":" << understanding.json();
    o << ",\"life_engine\":" << engine.json();
    o << ",\"flesh\":" << flesh.json();
    o << ",\"memory\":" << (memory_on ? memory.json() : std::string("{\"enabled\":false}"));
    o << ",\"speech\":{\"utterances\":" << speech_utterances << ",\"words\":" << speech_words
      << ",\"channels\":\"chat + voice\",\"voice\":\"system speech synthesizer or formant synth fallback\"}";
    o << ",\"totals\":{";
    for (int i = 0; i < static_cast<int>(LifeAct::Count); ++i) {
        if (i) o << ",";
        o << "\"" << life_act_name(LifeAct(i)) << "_min\":" << minutes_done[i];
    }
    double sleep_min_total = 0.0;
    for (const auto& dd : days) sleep_min_total += double(dd.sleep_min);
    o << ",\"study_items\":" << study_items_total << ",\"remembered\":" << remembered_total
      << ",\"sleep_min\":" << sleep_min_total
      << ",\"sleep_sessions\":" << sleep_sessions << ",\"chunks\":" << chunks
      << ",\"steps\":" << steps_taken << ",\"social_contacts\":" << social_contacts
      << ",\"neural_ms\":" << neural_ms_total << ",\"pc_ops\":" << pc.ops_done() << "}";
    o << ",\"body\":{\"energy\":" << energy << ",\"hydration\":" << hydration << ",\"health\":" << health
      << ",\"fitness\":" << fitness << ",\"hygiene\":" << hygiene << ",\"mood\":" << mood
      << ",\"stress\":" << stress << ",\"social\":" << social << ",\"sleep_pressure\":" << sleep_pressure
      << ",\"sleep_debt\":" << sleep_debt << ",\"money\":" << money << ",\"kcal\":" << kcal << "}";
    o << ",\"brain\":{\"learn_ratio\":" << config.learn_ratio
      << ",\"learn_accel\":" << learn_accel(config.learn_ratio)
      << ",\"learn_target_years\":" << config.learn_years_target
      << ",\"learn_wall_hours\":" << config.learn_wall_hours
      << ",\"learn_equiv_years\":" << (neural_ms_total * 0.001 * config.learn_ratio / (86400.0 * 365.25))
      << ",\"spikes_cold\":" << brain.metrics.spikes_cold << ",\"spikes_warm\":" << brain.metrics.spikes_warm
      << ",\"spikes_hot\":" << brain.metrics.spikes_hot
      << ",\"learned_synapses\":" << brain.metrics.learned_synapses << ",\"reinforced\":" << brain.metrics.reinforced
      << ",\"ltd_events\":" << brain.metrics.ltd_events << ",\"pruned\":" << brain.metrics.pruned
      << ",\"consolidated\":" << brain.metrics.consolidated << ",\"edge_updates\":" << brain.metrics.edge_updates
      << ",\"rewires\":" << brain.metrics.rewires << ",\"learning_drive\":" << brain.metrics.learning_drive
      << ",\"novelty\":" << brain.metrics.novelty << ",\"dopamine\":" << brain.metrics.dopamine << "}";
    o << ",\"mastery\":{";
    for (size_t i = 0; i < mastery_topics.size(); ++i) {
        if (i) o << ",";
        o << "\"" << jesc(mastery_topics[i]) << "\":" << mastery[i];
    }
    o << "},\"habits\":{";
    for (int i = 0; i < static_cast<int>(LifeAct::Count); ++i) {
        if (i) o << ",";
        o << "\"" << life_act_name(LifeAct(i)) << "\":" << habit[size_t(i)];
    }
    o << "},\"days\":[";
    for (size_t i = 0; i < days.size(); ++i) {
        const LifeDay& d = days[i];
        if (i) o << ",";
        o << "{\"date\":\"" << d.date << "\",\"sleep_min\":" << d.sleep_min << ",\"study_items\":" << d.study_items
          << ",\"energy\":" << d.energy_end << ",\"mood\":" << d.mood_end << ",\"stress\":" << d.stress_end
          << ",\"fitness\":" << d.fitness_end << ",\"money\":" << d.money_end << ",\"sleep_debt\":" << d.sleep_debt_end
          << ",\"mastery_sum\":" << d.mastery_sum << ",\"brain_spikes\":" << d.brain_spikes
          << ",\"learned_synapses\":" << d.learned_synapses << ",\"consolidated\":" << d.consolidated
          << ",\"edge_updates\":" << d.edge_updates << ",\"rewires\":" << d.rewires
          << ",\"valence\":" << d.valence_end << ",\"arousal\":" << d.arousal_end
          << ",\"feeling\":\"" << jesc(d.feeling) << "\",\"dominant_emotion\":\"" << jesc(d.dominant_emotion)
          << "\",\"self_prediction_error\":" << d.self_prediction_error
          << ",\"core_temp\":" << d.core_temp_end << ",\"comfort\":" << d.comfort_end << ",\"wound\":" << d.wound_end << "}";
    }
    o << "]";
    if (lifetime) {
        const double death_age = (death_age_days >= 0 ? double(death_age_days) : double(age_days)) / 365.25;
        o << ",\"lifespan\":{\"person\":\"" << jesc(person_name) << "\",\"birth\":\"" << start_iso << "\"";
        o << ",\"death_date\":\"" << (death_age_days >= 0 ? date_add_iso(start_iso, death_age_days) : current_date()) << "\"";
        o << ",\"death_age_years\":" << death_age << ",\"cause\":\"" << jesc(death_cause) << "\"";
        o << ",\"alive\":" << (alive ? "true" : "false") << ",\"focus_days\":" << focus_days;
        o << ",\"stage\":\"" << stage << "\",\"track\":\"" << track << "\",\"qualification\":\"" << jesc(qualification) << "\"";
        o << ",\"job_title\":\"" << jesc(job_title) << "\",\"final_salary\":" << last_salary
          << ",\"pension_annual\":" << pension_annual << ",\"savings\":" << money;
        o << ",\"homeowner\":" << (homeowner ? "true" : "false") << ",\"partner\":\"" << jesc(has_partner ? partner_name : std::string())
          << "\",\"children\":[";
        for (size_t i = 0; i < kids.size(); ++i) {
            if (i) o << ",";
            o << "\"" << jesc(kids[i]) << "\"";
        }
        o << "],\"health_end\":" << health << ",\"fitness_end\":" << fitness << ",\"mood_end\":" << mood;
        o << ",\"milestones\":[";
        for (size_t i = 0; i < milestones.size(); ++i) {
            if (i) o << ",";
            const auto& m = milestones[i];
            o << "{\"age_days\":" << m.age_days << ",\"age_years\":" << double(m.age_days) / 365.25 << ",\"date\":\"" << m.date
              << "\",\"text\":\"" << jesc(m.text) << "\"}";
        }
        o << "],\"years\":[";
        for (size_t i = 0; i < year_lines.size(); ++i) {
            if (i) o << ",";
            o << year_lines[i];
        }
        o << "],\"story\":[";
        for (size_t i = 0; i < story.size(); ++i) {
            if (i) o << ",";
            o << "\"" << jesc(story[i]) << "\"";
        }
        o << "]}";
    }
    o << "}";
    return o.str();
}

void LifeSim::write_report(const std::string& path, const std::string& trace_path) const {
    if (!path.empty()) {
        std::ofstream f(path);
        if (!f) throw std::runtime_error("cannot write life report: " + path);
        f << report_json() << "\n";
    }
    if (!trace_path.empty()) {
        std::ofstream f(trace_path);
        if (!f) throw std::runtime_error("cannot write life trace: " + trace_path);
        f << trace_json();
    }
    if (!path.empty() && !story.empty()) {
        std::ofstream f(path + ".story.txt");
        if (f) {
            f << "Life of " << person_name << ", born " << start_iso << " (lived " << int(double(death_age_days >= 0 ? death_age_days : age_days) / 365.25) << " years)\n\n";
            for (const auto& m : milestones) f << m.date << "  " << m.text << "\n";
            f << "\nSelf-model at the end: " << self_model.self_description() << "\n";
            for (const auto& l : self_model.reflect_lines()) f << "  - " << l << "\n";
            f << "Feeling at the end: " << affect.state.feeling_words() << " (valence " << affect.state.valence << ")\n";
        }
    }
}

}
