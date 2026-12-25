#include "biobrain/awareness.hpp"
#include "biobrain/config.hpp"
#include "biobrain/feed.hpp"
#include "biobrain/memory_store.hpp"
#include "biobrain/room.hpp"
#include "biobrain/speech.hpp"
#include "biobrain/workspace.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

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

void test_probe_battery(const std::string& feed_dir) {
    bio::Feed feed;
    std::string err;
    require(feed.load(feed_dir, err), "feed loads");
    bio::Understanding und;
    und.build(feed, 2026);
    bio::AffectSystem aff;
    aff.reset();
    bio::SelfModel self;
    self.init(99);
    bio::GlobalWorkspace ws;
    ws.reset();
    for (int i = 0; i < 60; ++i) {
        const bool learn_day = (i % 4) == 0;
        const bool idea_day = (i % 3) == 0;
        ws.submit("attention", "I am doing task " + std::to_string(i % 5), 0.55);
        ws.submit("affect", "I feel curious", 0.45 + 0.1 * std::sin(double(i)));
        ws.submit("self", "I am a curious person", 0.5);
        ws.submit("memory", "day " + std::to_string(i) + " note", 0.48);
        if (learn_day) ws.submit("discovery", "I found the law T = k sqrt(L) on day " + std::to_string(i), 0.82);
        if (idea_day) ws.submit("idea", "A solar-machine hybrid idea " + std::to_string(i), 0.62);
        if ((i % 4) == 1) ws.submit("prediction", "my self-prediction is 90 percent", 0.42);
        bio::Appraisal ap;
        ap.goal_congruence = learn_day ? 0.8 : 0.3;
        ap.drive = 0.6;
        ap.novelty = 0.5;
        ap.agency = 0.8;
        ap.energy = 0.7;
        aff.appraise(ap, 1.0);
        bio::SelfInputs si;
        si.energy = 0.7 + 0.05 * std::sin(double(i));
        si.health = 0.95;
        si.social = 0.5;
        si.mood = 0.2;
        si.valence = aff.state.valence;
        si.arousal = aff.state.arousal;
        si.drive = 0.6;
        si.act_index = i % 6;
        si.outcome = learn_day ? 0.8 : 0.3;
        si.novelty = 0.5;
        self.observe(si, aff.state);
        ws.ignite("I notice my stream of thought.");
    }
    bio::MemoryStore mem;
    mem.set_profile("attention", ws.current_broadcast);
    mem.set_profile("inner_voice", ws.last_voice());
    mem.add_episode("event", "probe test", "2026-01-01", 0.0, 0.6, "curiosity", 0.3, "test");
    const bio::AwarenessReport r = bio::assess_awareness(ws, self, aff, und, &mem);
    require(r.indicators.size() >= 18, "indicator battery populated");
    for (const auto& ind : r.indicators) require(ind.value >= 0.0 && ind.value <= 1.0, "indicator values bounded");
    double ign = 0, div = 0, integ = 0, diff = 0, phi = 0, causal = 0, parity = 0, mc = 0, selfd = 0;
    for (const auto& ind : r.indicators) {
        if (ind.name == "ignition_rate") ign = ind.value;
        if (ind.name == "attention_diversity") div = ind.value;
        if (ind.name == "network_integration") integ = ind.value;
        if (ind.name == "network_differentiation") diff = ind.value;
        if (ind.name == "phi_proxy") phi = ind.value;
        if (ind.name == "causal_sensitivity") causal = ind.value;
        if (ind.name == "report_parity") parity = ind.value;
        if (ind.name == "metacognitive_calibration") mc = ind.value;
        if (ind.name == "self_model_depth") selfd = ind.value;
    }
    require(ign > 0.9, "workspace ignited nearly every cycle in the scripted probe");
    require(div > 0.4, "attention is differentiated across modules");
    require(integ > 0.02, "module activations show time-lagged integration");
    require(diff > 0.2, "joint activation patterns are differentiated");
    require(phi > 0.005, "phi proxy positive");
    require(causal > 0.1, "leave-one-out causal sensitivity measured");
    require(parity > 0.3, "inner voice reports the attended broadcast");
    require(mc > 0.3 && selfd > 0.3, "self-model indicators populated");
    require(r.functional_score > 0.1 && r.functional_score < 1.0, "functional score bounded");
    require(r.theories.size() >= 8, "theory scorecard present");
    bool iit_honest = false, absence_honest = false, verdict_honest = false;
    for (const auto& t : r.theories) {
        if (t.theory.find("Integrated Information") != std::string::npos && t.status == "proxy only") iit_honest = true;
        if (t.theory.find("Adversarial") != std::string::npos && t.status == "absent" && t.score == 0.0) absence_honest = true;
    }
    if (contains(r.verdict, "no test establishes phenomenal consciousness") && contains(r.verdict, "not claimed")) verdict_honest = true;
    require(iit_honest, "IIT marked as proxy only");
    require(absence_honest, "absent adversarial paradigms marked absent");
    require(verdict_honest, "verdict states the epistemic limit");
    const std::string js = r.json();
    require(contains(js, "\"note\":\"indicator battery") && contains(js, "\"phi_proxy\":") && contains(js, "\"theories\":[") && contains(js, "not phenomenal consciousness"), "awareness json has honest note");
    bio::GlobalWorkspace empty;
    empty.reset();
    const bio::AwarenessReport er = bio::assess_awareness(empty, self, aff, und, nullptr);
    bool finite = true;
    for (const auto& ind : er.indicators) if (!std::isfinite(ind.value)) finite = false;
    require(finite && er.phi_proxy == 0.0, "empty workspace yields finite zero-proxy report");
}

void test_attention_chat(const std::string& feed_dir) {
    bio::Feed feed;
    std::string err;
    require(feed.load(feed_dir, err), "feed loads");
    bio::Understanding und;
    und.build(feed, 2026);
    bio::MemoryStore mem;
    mem.set_profile("name", "Paul");
    mem.set_profile("attention", "I found the law period = k sqrt(L) for the pendulum");
    mem.set_profile("inner_voice", "I notice discovery: I found the law period = k sqrt(L).");
    bio::LanguageSystem lang;
    lang.init(feed, und, mem, nullptr, nullptr, 2026, "");
    const auto r = lang.respond("What are you attending to?", "2026-01-01");
    require(r.intent == "attention" && contains(r.reply, "attending to") && contains(r.reply, "pendulum"), "attention intent reports broadcast");
    require(contains(r.reply, "I notice discovery"), "attention reply includes inner voice");
    const auto r2 = lang.respond("what is on your mind?", "2026-01-01");
    require(r2.intent == "attention", "what is on your mind routes to attention");
}

void test_room_awareness(const std::string& feed_dir) {
    const std::string dir = "awareness_room_tmp";
    std::filesystem::remove_all(dir);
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
    cfg.seed = 71;
    cfg.quiet = true;
    cfg.feed_dir = feed_dir;
    cfg.start_date = "2026-01-01";
    cfg.learn_every_ms = 20.0;
    cfg.eye_dir = "no_such_eyes_dir";
    cfg.room_dir = dir;
    bio::Room room;
    room.initialize(cfg);
    room.run(4);
    require(!room.mem.get_profile("attention").empty() && !room.mem.get_profile("inner_voice").empty(), "room stores attended content and inner voice");
    const std::string rep = room.report_json();
    require(contains(rep, "\"awareness\":{\"note\":\"indicator battery") && contains(rep, "\"verdict\":\""), "room report includes awareness assessment");
    require(contains(rep, "\"phi_proxy\":") && contains(rep, "\"theories\":[") && contains(rep, "\"functional_score\":"), "awareness json fields in room report");
    require(contains(rep, "no test establishes phenomenal consciousness"), "room awareness verdict honest");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

}

int main() {
    try {
        const std::string feed_dir = find_feed();
        test_probe_battery(feed_dir);
        test_attention_chat(feed_dir);
        test_room_awareness(feed_dir);
        std::cout << "all awareness tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "awareness test failure: " << e.what() << "\n";
        return 1;
    }
}
