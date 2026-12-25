#include "biobrain/config.hpp"
#include "biobrain/agent.hpp"
#include "biobrain/feed.hpp"
#include "biobrain/life.hpp"
#include "biobrain/room.hpp"
#include "biobrain/tiers.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

std::string find_feed() {
    for (const char* c : {"data/feed", "../data/feed", "../../data/feed"}) {
        if (std::filesystem::exists(std::filesystem::path(c) / "curated.jsonl")) return c;
    }
    throw std::runtime_error("curated feed not found");
}

bio::Config parse_cfg(std::vector<std::string> args) {
    std::vector<char*> ptrs;
    args.insert(args.begin(), "biobrain");
    for (auto& a : args) ptrs.push_back(const_cast<char*>(a.c_str()));
    return bio::parse_config(int(ptrs.size()), ptrs.data());
}

void test_clock_config() {
    bio::Config def = parse_cfg({"--quiet"});
    require(std::fabs(def.learn_ratio - 8766.0) < 1e-9, "default ratio unchanged");
    require(bio::learn_accel(8766.0) == 1.0, "default acceleration is one");
    const std::string feed = find_feed();
    bio::Config t = parse_cfg({"--quiet", "--feed", feed, "--life", "3", "--learn-years", "1000000", "--learn-within-hours", "3"});
    const double expected = 1000000.0 * 31557600.0 / (3.0 * 3600.0);
    require(std::fabs(t.learn_ratio - expected) / expected < 1e-9, "target years and hours map to ratio");
    require(t.learn_ratio > 2.9e9 && t.learn_ratio < 2.95e9, "one million years in three hours ratio");
    require(std::fabs(t.learn_ratio * 3.0 * 3600.0 - 1000000.0 * 31557600.0) < 1.0, "ratio times wall hours equals target biological seconds");
    require(t.learn_years_target == 1000000.0 && t.learn_wall_hours == 3.0, "target fields stored");
    bio::Config mx = parse_cfg({"--quiet", "--learn-max"});
    require(mx.learn_ratio == 1.0e14, "learn-max preset");
    bio::Config big = parse_cfg({"--quiet", "--learn-ratio", "100000000000000"});
    require(big.learn_ratio == 1.0e14, "ratio accepts 1e14");
    auto throws = [](std::vector<std::string> a) {
        try { parse_cfg(a); } catch (const std::exception&) { return true; }
        return false;
    };
    require(throws({"--quiet", "--learn-ratio", "1000000000000000"}), "ratio above 1e14 rejected");
    require(throws({"--quiet", "--learn-ratio", "0.5"}), "ratio below one rejected");
    require(throws({"--quiet", "--learn-years", "1000000", "--learn-within-hours", "0"}), "zero hours rejected");
    require(throws({"--quiet", "--learn-years", "1000000", "--learn-within-hours", "0.00001"}), "impossible target rejected");
    require(throws({"--quiet", "--learn-years", "-5"}), "negative target rejected");
    bio::Config a40 = parse_cfg({"--quiet", "--gpu", "a40"});
    require(std::fabs(bio::learn_accel(a40.learn_ratio) - 1.0) < 1e-9, "a40 default has accel one");
    const double ac = bio::learn_accel(2922000000.0);
    require(ac > 5.0 && ac < 200.0, "target ratio accelerates bounded");
    require(bio::learn_accel(1.0e12) > ac && bio::learn_accel(1.0e14) >= bio::learn_accel(1.0e12) && bio::learn_accel(1.0e14) <= 200.0, "acceleration monotonic and capped");
    const bio::TierPlan tp = bio::compute_tier_plan(parse_cfg({"--gpu", "rtx6000pro", "--quiet"}));
    const double sim_seconds_needed = 1000000.0 * 31557600.0 / expected;
    const double wall_hours_1x = sim_seconds_needed / 3600.0;
    const double wall_hours_gpu = wall_hours_1x / tp.projected_realtime;
    require(std::fabs(wall_hours_1x - 3.0) < 1e-6, "one million years takes three simulated hours at target ratio");
    require(wall_hours_gpu <= 1.5001, "rtx6000pro 2x plan reaches one million learn-years in <= 1.5 wall hours");
}

void test_skill_accel() {
    bio::SkillBook a, b;
    b.accel = 10.0;
    a.practice(bio::Skill::Code, 5.0, true);
    b.practice(bio::Skill::Code, 5.0, true);
    require(std::fabs(a.xp[0] - 5.0) < 1e-9 && std::fabs(b.xp[0] - 50.0) < 1e-9, "accelerated practice multiplies xp");
    require(b.level(bio::Skill::Code) >= a.level(bio::Skill::Code), "accelerated practice levels up faster");
}

bio::Config life_cfg(const std::string& feed, double ratio) {
    bio::Config cfg;
    cfg.mode = bio::RunMode::Tiered;
    cfg.neurons = 400000;
    cfg.modules = 32;
    cfg.degree = 4;
    cfg.warm_neurons = 400;
    cfg.hot_neurons = 64;
    cfg.hot_block = 16;
    cfg.warm_set = true;
    cfg.hot_set = true;
    cfg.vram_gb = 4.0;
    cfg.seed = 53;
    cfg.quiet = true;
    cfg.feed_dir = feed;
    cfg.start_date = "2026-01-01";
    cfg.learn_every_ms = 20.0;
    cfg.life_neural_ms = 6.0;
    cfg.eye_dir = "no_such_eyes_dir";
    cfg.life_days = 4;
    cfg.learn_ratio = ratio;
    return cfg;
}

void test_fast_life(const std::string& feed) {
    bio::LifeSim slow;
    slow.initialize(life_cfg(feed, 8766.0));
    slow.run(4);
    bio::Config fc = life_cfg(feed, 1.0e9);
    bio::LifeSim fast;
    fast.initialize(fc);
    fast.run(4);
    double xp_s = 0.0, xp_f = 0.0;
    for (int i = 0; i < int(bio::Skill::Count); ++i) { xp_s += slow.skills.book.xp[i]; xp_f += fast.skills.book.xp[i]; }
    require(xp_f > xp_s * 3.0, "fast learning clock accelerates skill practice");
    require(fast.mastery_sum() > slow.mastery_sum(), "fast learning clock increases mastery faster");
    require(std::isfinite(fast.self_model.prediction_error_ema) && fast.self_model.prediction_error_ema < 0.6, "self model stays stable under fast clock");
    require(std::isfinite(double(fast.brain.metrics.learned_synapses)) && std::isfinite(double(fast.brain.metrics.reinforced)), "synaptic learning finite under fast clock");
    require(fast.brain.metrics.learned_synapses > 0, "synaptic learning active under fast clock");
    require(std::isfinite(fast.engine.reward_ema) && std::isfinite(fast.engine.value_ema), "policy engine stable under fast clock");
    const std::string rep = fast.report_json();
    require(contains(rep, "\"learn_ratio\":1e+09") || contains(rep, "\"learn_ratio\":1000000000"), "report carries fast ratio");
    require(contains(rep, "\"learn_accel\":") && contains(rep, "\"learn_equiv_years\":"), "report carries acceleration and equivalence");
    require(contains(rep, "\"classifier_accuracy\":") && contains(rep, "\"concepts\":200"), "understanding intact under fast clock");
    for (const auto& d : fast.days) require(std::isfinite(d.valence_end) && std::isfinite(d.mood_end), "day state finite");
}

void test_fast_room(const std::string& feed) {
    const std::string d1 = "fast_room_slow_tmp", d2 = "fast_room_fast_tmp";
    std::filesystem::remove_all(d1);
    std::filesystem::remove_all(d2);
    bio::Config cfg;
    cfg.mode = bio::RunMode::Tiered;
    cfg.neurons = 400000;
    cfg.modules = 32;
    cfg.degree = 4;
    cfg.warm_neurons = 400;
    cfg.hot_neurons = 64;
    cfg.hot_block = 16;
    cfg.warm_set = true;
    cfg.hot_set = true;
    cfg.vram_gb = 4.0;
    cfg.seed = 61;
    cfg.quiet = true;
    cfg.feed_dir = feed;
    cfg.start_date = "2026-01-01";
    cfg.learn_every_ms = 20.0;
    cfg.eye_dir = "no_such_eyes_dir";
    cfg.room_dir = d1;
    bio::Room slow;
    slow.initialize(cfg);
    slow.run(2);
    double xp_s = 0.0;
    for (int i = 0; i < int(bio::Skill::Count); ++i) xp_s += slow.skills.book.xp[i];
    bio::Config fc = cfg;
    fc.room_dir = d2;
    fc.learn_ratio = 1.0e12;
    bio::Room fast;
    fast.initialize(fc);
    fast.run(2);
    double xp_f = 0.0;
    for (int i = 0; i < int(bio::Skill::Count); ++i) xp_f += fast.skills.book.xp[i];
    require(fast.accel > 50.0 && slow.accel == 1.0, "room acceleration factor");
    require(xp_f > xp_s * 10.0, "fast room practices much faster");
    require(fast.mem.replays > slow.mem.replays, "consolidation replays scale with acceleration");
    require(fast.days.size() == 2 && fast.days[0].passed >= 4 && fast.days[1].retention_ok, "fast room still completes and retains tasks");
    require(fast.self.narrative.size() == 2 && std::isfinite(fast.self.prediction_error_ema), "fast room self model stable");
    const std::string rep = fast.report_json();
    require(contains(rep, "\"learning\":{\"learn_ratio\":1e+12") || contains(rep, "\"learning\":{\"learn_ratio\":1000000000000"), "room report learning block");
    require(contains(rep, "\"accel_factor\":") && contains(rep, "\"syntheses\":2"), "room report accel factor");
    std::error_code ec;
    std::filesystem::remove_all(d1, ec);
    std::filesystem::remove_all(d2, ec);
}

}

int main() {
    try {
        const std::string feed = find_feed();
        test_clock_config();
        test_skill_accel();
        test_fast_life(feed);
        test_fast_room(feed);
        std::cout << "all fast tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "fast test failure: " << e.what() << "\n";
        return 1;
    }
}
