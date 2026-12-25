#include "biobrain/mind.hpp"
#include "biobrain/feed.hpp"
#include "biobrain/life.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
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

void test_tinynet() {
    bio::TinyNet net;
    net.init({2, 10, 1}, bio::TinyNet::Tanh, 5);
    const std::vector<std::pair<std::vector<float>, std::vector<float>>> xor_set = {
        {{0, 0}, {0}}, {{0, 1}, {1}}, {{1, 0}, {1}}, {{1, 1}, {0}}};
    for (int ep = 0; ep < 4000; ++ep) for (const auto& p : xor_set) net.train_mse(p.first, p.second, 0.03f);
    for (const auto& p : xor_set) {
        const float y = net.eval(p.first)[0];
        if (p.second[0] > 0.5f) require(y > 0.3f, "tinynet learns xor one");
        else require(y < 0.3f, "tinynet learns xor zero");
    }
    const std::string blob = net.save();
    bio::TinyNet copy;
    require(copy.load(blob), "tinynet load");
    for (const auto& p : xor_set) require(std::fabs(copy.eval(p.first)[0] - net.eval(p.first)[0]) < 1e-3f, "tinynet save/load identical");
    require(!copy.load("TINYNET 9 bad"), "tinynet rejects bad file");
    bio::TinyNet a, b;
    a.init({3, 6, 2}, bio::TinyNet::Softmax, 99);
    b.init({3, 6, 2}, bio::TinyNet::Softmax, 99);
    const std::vector<float> x = {0.3f, -0.2f, 0.8f};
    const auto pa = a.eval(x), pb = b.eval(x);
    require(std::fabs(pa[0] - pb[0]) < 1e-9f, "tinynet deterministic for seed");
    require(std::fabs(pa[0] + pa[1] - 1.0f) < 1e-4f, "softmax sums to one");
    const std::vector<std::pair<std::vector<float>, int>> cls = {
        {{0.9f, 0.1f, 0.0f}, 0}, {{0.8f, 0.2f, 0.1f}, 0}, {{0.1f, 0.9f, 0.1f}, 1}, {{0.0f, 0.8f, 0.2f}, 1}};
    for (int ep = 0; ep < 300; ++ep) for (const auto& p : cls) a.train_policy(p.first, p.second, 1.0f, 0.03f);
    for (const auto& p : cls) {
        const auto pr = a.eval(p.first);
        require((p.second == 0 ? pr[0] > pr[1] : pr[1] > pr[0]), "tinynet classifies separable clusters");
    }
    const float h = a.policy_entropy(a.eval(x));
    require(h >= 0.0f && h <= 0.70f, "policy entropy bounded");
}

void test_affect() {
    bio::AffectSystem aff;
    aff.reset();
    bio::Appraisal good;
    good.goal_congruence = 0.85;
    good.drive = 0.6;
    good.novelty = 0.7;
    good.energy = 0.85;
    good.certainty = 0.6;
    good.agency = 0.8;
    good.norm = 0.5;
    for (int i = 0; i < 12; ++i) aff.appraise(good, 0.5);
    require(aff.state.valence > 0.25, "positive appraisal yields positive valence");
    require(aff.state.emotions[int(bio::Emotion::Joy)] > 0.2, "positive appraisal yields joy");
    require(aff.state.emotions[int(bio::Emotion::Curiosity)] > 0.15, "novelty and drive yield curiosity");
    require(aff.state.emotions[int(bio::Emotion::Pride)] > 0.05, "agency and norm yield pride");
    const std::string fw = aff.state.feeling_words();
    require(fw.size() > 3 && fw.find("joy") != std::string::npos, "feeling words name emotions");
    bio::AffectSystem threat;
    threat.reset();
    bio::Appraisal danger;
    danger.goal_congruence = -0.8;
    danger.threat = 0.9;
    danger.certainty = 0.2;
    danger.energy = 0.6;
    for (int i = 0; i < 25; ++i) threat.appraise(danger, 0.5);
    require(threat.state.valence < -0.15, "threat gives negative valence");
    require(threat.state.dominant() == bio::Emotion::Fear || threat.state.dominant() == bio::Emotion::Sadness || threat.state.dominant() == bio::Emotion::Anger, "threat dominant emotion is fear/sadness/anger");
    require(threat.state.emotions[int(bio::Emotion::Fear)] > 0.35, "threat produces fear");
    require(threat.state.arousal > 0.35, "threat raises arousal");
    bio::AffectSystem warm;
    warm.reset();
    bio::Appraisal love;
    love.goal_congruence = 0.6;
    love.social_warmth = 1.0;
    love.agency = 0.6;
    for (int i = 0; i < 15; ++i) warm.appraise(love, 0.5);
    require(warm.state.emotions[int(bio::Emotion::Love)] > 0.4 && warm.state.emotions[int(bio::Emotion::Gratitude)] > 0.2, "warmth yields love and gratitude");
    bio::AffectSystem slp;
    slp.reset();
    bio::Appraisal sleep;
    sleep.goal_congruence = 0.2;
    sleep.during_sleep = 1.0;
    sleep.energy = 0.3;
    sleep.fatigue = 0.5;
    for (int i = 0; i < 15; ++i) slp.appraise(sleep, 1.0);
    require(slp.state.valence > 0.05, "sleep restores valence");
    require(slp.state.emotions[int(bio::Emotion::Fear)] < 0.1, "sleep lowers fear");
    const double v_before = slp.state.emotions[int(bio::Emotion::Contentment)];
    slp.rest(4.0);
    require(slp.state.emotions[int(bio::Emotion::Contentment)] < v_before, "rest decays emotions");
    for (int i = 0; i < int(bio::Emotion::Count); ++i) {
        require(aff.state.emotions[i] >= 0.0 && aff.state.emotions[i] <= 1.0, "emotions bounded");
    }
    const std::string js = aff.state.json();
    require(contains(js, "\"valence\":") && contains(js, "\"feeling\":") && contains(js, "\"curiosity\":"), "affect json fields");
    bio::AffectSystem base;
    base.reset();
    bio::Appraisal neutral;
    for (int i = 0; i < 10; ++i) base.appraise(neutral, 0.5);
    require(std::fabs(base.state.valence) < 0.25, "neutral appraisal stays near baseline");
}

void test_self_model() {
    bio::SelfModel sm;
    sm.init(42);
    bio::AffectSystem aff;
    aff.reset();
    bio::SelfInputs in;
    in.energy = 0.8; in.health = 0.95; in.fitness = 0.5; in.hygiene = 0.85; in.social = 0.5; in.stress = 0.15; in.mood = 0.1;
    in.drive = 0.85; in.fatigue = 0.2; in.novelty = 0.6;
    const double e0 = sm.prediction_error_ema;
    for (int i = 0; i < 300; ++i) {
        const int act = i % 6;
        in.act_index = act;
        in.energy = 0.75 + 0.12 * std::sin(double(i) * 0.1);
        in.social = act == 2 ? std::min(1.0, in.social + 0.2) : std::max(0.2, in.social - 0.01);
        in.mood = act == 0 ? 0.25 : (act == 4 ? 0.15 : -0.05);
        in.stress = act == 1 ? 0.1 : 0.25;
        bio::Appraisal ap;
        ap.goal_congruence = in.mood;
        ap.drive = in.drive;
        ap.novelty = in.novelty;
        ap.social_warmth = act == 2 ? 0.8 : 0.1;
        ap.energy = in.energy;
        aff.appraise(ap, 0.5);
        in.valence = aff.state.valence;
        in.arousal = aff.state.arousal;
        sm.observe(in, aff.state);
    }
    require(sm.observations == 300, "self model observed every step");
    require(sm.prediction_error_ema < e0 * 0.8 && sm.prediction_error_ema < 0.15, "self-prediction error falls with experience");
    require(sm.agency_accuracy > 0.55, "agency attribution learned above chance");
    require(sm.self_consistency > 0.5, "self representation is continuous");
    require(sm.brier < 0.25, "metacognitive calibration beats chance brier");
    require(sm.trait_curiosity > 0.55, "curiosity trait reflects behaviour");
    require(sm.reflectivity_index() > 0.15, "reflectivity index positive after experience");
    sm.chapter(0.0, "2026-01-01", "Born", 0.1);
    sm.chapter(365.0, "2027-01-01", "First word", 0.5);
    const std::string desc = sm.self_description();
    require(contains(desc, "I am a") && contains(desc, "Latest chapter: First word"), "self description uses traits and narrative");
    const auto rf = sm.reflect_lines();
    require(rf.size() >= 2 && contains(rf[0], "average feeling"), "reflections compare earlier and later moods");
    require(!sm.what_makes_me_feel().empty(), "self-knowledge of what feels good");
    const std::string js = sm.json();
    require(contains(js, "not phenomenal self-awareness") && contains(js, "\"self_prediction_error\":") && contains(js, "\"reflectivity_index\":"), "self model json declares honest scope");
    require(contains(js, "\"chapters\":2"), "narrative chapters recorded");
    require(!contains(js, "latest_chapters\":[,"), "narrative json has no leading comma");
}

void test_understanding(const std::string& feed_dir) {
    bio::Feed feed;
    std::string err;
    require(feed.load(feed_dir, err), "feed loads for understanding");
    bio::Understanding u;
    u.build(feed, 2026);
    require(u.concepts.size() >= 150, "concept vocabulary built from feed");
    int isa = 0;
    for (const auto& r : u.relations) if (r.type == bio::RelationType::IsA) ++isa;
    require(isa >= 20, "is-a relations extracted from the corpus");
    require(u.test_n >= 10, "held-out comprehension test set exists");
    require(u.classifier_accuracy >= u.majority_baseline - 0.02, "concept classifier at least matches majority baseline");
    const auto nn = u.nearest("photosynthesis", 4);
    require(nn.size() == 4, "nearest concepts returned");
    bool rel = false;
    for (const auto& p : nn) if (p.first == "plants" || p.first == "organisms" || p.first == "processes" || p.first == "organism" || p.first == "light") rel = true;
    require(rel, "concept neighbourhood of photosynthesis is biological");
    const auto nn2 = u.nearest("neuron", 4);
    bool cell = false;
    for (const auto& p : nn2) if (p.first == "cell" || p.first == "cells" || p.first == "types") cell = true;
    require(cell, "concept neighbourhood of neuron includes cell");
    const auto def = u.ask("What is photosynthesis?");
    require(def.understood && def.question_type == "definition" && def.confidence > 0.5, "definition understood");
    require(contains(def.answer, "Photosynthesis") && contains(def.answer, "http"), "definition answer grounded and cited");
    const auto why = u.ask("why does inflation happen");
    require(why.understood && why.question_type == "explanation" && !why.answer.empty(), "explanation query answered");
    const auto sim = u.ask("what is similar to photosynthesis");
    require(sim.understood && sim.question_type == "similarity" && !sim.related.empty(), "similarity query answered");
    const auto relq = u.ask("How are photosynthesis and plants related?");
    require(relq.understood && relq.question_type == "relation" && relq.confidence > 0.35, "relation query answered");
    const auto far = u.ask("How are photosynthesis and tax related?");
    require(far.understood && (contains(far.answer, "do not look closely related") || far.confidence < 0.6), "unrelated pair is not overclaimed");
    const auto unk = u.ask("zxqvbn qwertyuiop");
    require(!unk.understood && unk.confidence == 0.0 && contains(unk.answer, "do not understand"), "unknown input abstains");
    const auto ref = u.ask("write a viral tiktok brainrot script");
    require(!ref.understood && ref.question_type == "refused", "brainrot refused");
    u.teach(bio::RelationType::IsA, "robin", "bird");
    u.teach(bio::RelationType::IsA, "bird", "animal");
    u.teach(bio::RelationType::IsA, "animal", "organism");
    u.teach(bio::RelationType::Causes, "smoking", "cancer");
    const auto yes = u.ask("Is a robin an animal?");
    require(yes.understood && yes.question_type == "is_a" && yes.answer.rfind("Yes", 0) == 0, "one-shot taught is-a generalises transitively");
    require(contains(yes.answer, "robin -> bird -> animal") && contains(yes.explanation, "is-a"), "is-a explanation shows chain");
    const auto no = u.ask("Is a robin a fish?");
    require(no.understood && no.answer.rfind("No", 0) == 0, "negative is-a question answered");
    const auto cq = u.ask("what causes cancer?");
    require(cq.understood && contains(cq.answer, "smoking"), "taught cause retrieved");
    const auto dc = u.ask("does smoking cause cancer?");
    require(dc.understood && dc.answer.rfind("Yes", 0) == 0, "does-cause question answered");
    require(u.is_a("robin", "organism"), "transitive is-a closure");
    require(!u.is_a("animal", "robin"), "is-a is directional");
    const std::string an = u.analogy("photosynthesis", "plants", "neuron");
    require(!an.empty() && an != "photosynthesis" && an != "plants" && an != "neuron", "analogy finds a partner for known concepts");
    require(u.analogy("zxqvbn", "qwerty", "plugh").empty(), "analogy abstains on unknown concepts");
    const auto anq = u.ask("photosynthesis is to plants as neuron is to cell");
    require(anq.understood && anq.question_type == "analogy" && contains(anq.answer, "is to") && !contains(anq.answer, "cannot find"), "analogy question finds a partner");
    const auto anq2 = u.ask("zxqvbn is to qwerty as plugh is to xyzzy");
    require(!anq2.understood, "analogy question abstains on unknown concepts");
    require(u.similarity("photosynthesis", "plants") > 0.4, "similarity is high for related concepts");
    require(std::fabs(u.similarity("photosynthesis", "photosynthesis") - 1.0) < 1e-3, "self similarity is one");
    const std::string js = u.json();
    require(contains(js, "\"concepts\":") && contains(js, "\"classifier_accuracy\":") && contains(js, "\"sample_isa\":["), "understanding json");
}

void test_life_engine() {
    bio::LifeEngine eng;
    eng.init(7, bio::LifeValues{});
    const std::vector<float> s = eng.make_state(0.7, 0.8, 0.95, 0.5, 0.8, 0.5, 0.2, 0.3, 0.5, 0.1, 0.1, 0.3, 0.5, 0.2, 30.0, 14.0, 0.0, 0.0);
    require(int(s.size()) == bio::LifeEngine::kStateDim, "engine state size");
    const auto lg = eng.logits(s);
    require(lg.size() == 6, "engine has six discretionary actions");
    double sum = 0.0;
    for (int i = 0; i < 6; ++i) sum += eng.policy_prob(s, i);
    require(std::fabs(sum - 1.0) < 1e-3, "policy probabilities sum to one");
    require(eng.reward_for(s, s, 0) > eng.reward_for(s, s, 1), "curiosity value rewards study over exercise");
    const std::vector<float> s_hi = eng.make_state(0.95, 0.9, 0.95, 0.7, 0.9, 0.85, 0.05, 0.1, 0.1, 0.5, 0.5, 0.4, 0.7, 0.1, 30.0, 14.0, 0.0, 0.0);
    const double p0 = eng.policy_prob(s, 0);
    for (int i = 0; i < 240; ++i) {
        eng.set_pending(s, 0);
        eng.observe(s_hi, true);
    }
    require(eng.choices == 240, "engine counts choices");
    require(eng.reward_ema > 0.3, "reward follows utility change");
    require(eng.policy_prob(s, 0) > p0 + 0.02, "policy gradient increases probability of the rewarded action");
    require(eng.act_counts[0] == 240 && eng.reward_ema > 0.0, "engine tracks chosen acts and reward");
    bio::TinyNet saved = eng.policy;
    bio::TinyNet loaded;
    require(loaded.load(saved.save()), "policy saves and loads");
    require(std::fabs(loaded.eval(s)[0] - eng.policy.eval(s)[0]) < 1e-3f, "loaded policy matches");
    bio::LifeEngine h;
    bio::LifeValues hv;
    hv.curiosity = 0.0;
    hv.health = 1.8;
    h.init(8, hv);
    const std::vector<float> s2 = h.make_state(0.5, 0.8, 0.9, 0.4, 0.8, 0.5, 0.2, 0.3, 0.5, 0.1, 0.1, 0.3, 0.4, 0.3, 30.0, 14.0, 0.0, 0.0);
    require(h.reward_for(s2, s2, 1) > h.reward_for(s2, s2, 0), "health value steers reward toward exercise");
    const double e0 = h.policy_prob(s2, 1), st0 = h.policy_prob(s2, 0);
    for (int i = 0; i < 120; ++i) {
        h.set_pending(s2, 1);
        h.observe(s_hi, true);
    }
    require(h.policy_prob(s2, 1) > st0 + 0.01 && h.policy_prob(s2, 1) > e0 + 0.01, "health-valued policy learns exercise over study");
    const std::string js = eng.json();
    require(contains(js, "\"learned_priorities\":") && contains(js, "\"chosen_share\":") && contains(js, "\"values\":{") && contains(js, "\"act_stats\":{"), "life engine json");
    bio::LifeValues v = bio::parse_values("curiosity=0.9, health=0.4,social=1.2,unknown=5", bio::LifeValues{});
    require(std::fabs(v.curiosity - 0.9) < 1e-9 && std::fabs(v.health - 0.4) < 1e-9 && std::fabs(v.social - 1.2) < 1e-9, "values parser");
}

bio::Config mind_cfg(const std::string& feed) {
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
    cfg.seed = 17;
    cfg.quiet = true;
    cfg.feed_dir = feed;
    cfg.start_date = "2026-01-01";
    cfg.learn_every_ms = 20.0;
    cfg.life_neural_ms = 6.0;
    cfg.eye_dir = "no_such_eyes_dir";
    return cfg;
}

void test_life_mind_integration(const std::string& feed_dir) {
    bio::Config cfg = mind_cfg(feed_dir);
    cfg.life_days = 10;
    cfg.values = "curiosity=0.9,health=0.6,social=0.5,calm=0.4,achievement=0.7";
    bio::LifeSim life;
    life.initialize(cfg);
    life.run(10);
    require(life.affect.updates > 100, "affect updated during life");
    require(life.affect.mean_valence() > -0.5 && life.affect.mean_valence() < 0.8, "mean valence plausible");
    require(life.self_model.observations > 100, "self model observed during life");
    require(life.self_model.prediction_error_ema < 0.5, "self model predicts own states");
    require(life.engine.choices > 20, "life engine made choices");
    require(std::fabs(life.engine.values.curiosity - 0.9) < 1e-9, "values applied from config");
    const std::string rep = life.report_json();
    require(contains(rep, "\"affect\":{\"valence\":") && contains(rep, "\"feeling\":\""), "report has affect");
    require(contains(rep, "\"self_model\":{\"honest_note\":") && contains(rep, "\"reflectivity_index\":"), "report has self model");
    require(contains(rep, "\"understanding\":{\"note\":") && contains(rep, "\"classifier_accuracy\":"), "report has understanding");
    require(contains(rep, "\"life_engine\":{\"note\":") && contains(rep, "\"learned_priorities\":"), "report has life engine");
    for (const auto& d : life.days) {
        require(!d.feeling.empty() && !d.dominant_emotion.empty(), "daily feeling recorded");
        require(d.valence_end >= -1.0 && d.valence_end <= 1.0, "daily valence bounded");
        require(d.self_prediction_error < 1.0, "daily self prediction tracked");
    }
    require(life.trace_lines.size() == 10 && contains(life.trace_lines[0], "\"feeling\":\""), "trace carries feeling");
    bio::Config cfg2 = mind_cfg(feed_dir);
    cfg2.life_days = 3;
    bio::LifeSim a, b;
    a.initialize(cfg2);
    a.run(3);
    b.initialize(cfg2);
    b.run(3);
    require(a.report_json() == b.report_json(), "mind life is deterministic for a seed");
}

void test_lifetime_mind(const std::string& feed_dir) {
    bio::Config cfg = mind_cfg(feed_dir);
    cfg.life_years = 7;
    cfg.life_focus_every = 365;
    cfg.life_neural_ms = 5.0;
    bio::LifeSim life;
    life.initialize(cfg);
    life.run_lifetime();
    require(life.self_model.narrative.size() >= 4, "autobiographical chapters recorded over a life");
    require(contains(life.self_model.narrative.back().text, "Died"), "narrative closes with death");
    require(life.self_model.reflect_lines().size() >= 2, "reflections available over a life");
    require(life.engine.choices > 500, "life engine learned across years");
    require(life.affect.updates > 1000, "affect history accumulated over a life");
    const bio::LifeSim& c = life;
    require(c.understanding.concepts.size() >= 150 && c.understanding.train_n > 50, "understanding trained on feed during life");
    const std::string sj = c.self_model.json();
    require(contains(sj, "\"chapters\":") && !contains(sj, "latest_chapters\":[,"), "long narrative json well formed");
}

}

int main() {
    try {
        const std::string feed_dir = find_feed();
        test_tinynet();
        test_affect();
        test_self_model();
        test_understanding(feed_dir);
        test_life_engine();
        test_life_mind_integration(feed_dir);
        test_lifetime_mind(feed_dir);
        std::cout << "all mind tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "mind test failure: " << e.what() << "\n";
        return 1;
    }
}
