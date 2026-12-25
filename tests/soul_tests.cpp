#include "biobrain/config.hpp"
#include "biobrain/feed.hpp"
#include "biobrain/mind.hpp"
#include "biobrain/memory_store.hpp"
#include "biobrain/flesh.hpp"
#include "biobrain/speech.hpp"
#include "biobrain/life.hpp"
#include "biobrain/tiers.hpp"
#include "biobrain/memory.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

std::string find_feed() {
    for (const char* c : {"data/feed", "../data/feed", "../../data/feed"}) {
        if (std::filesystem::exists(std::filesystem::path(c) / "curated.jsonl")) return c;
    }
    throw std::runtime_error("curated feed not found");
}

void test_memory_store() {
    const std::string dir = "soul_mem_tmp";
    std::filesystem::remove_all(dir);
    {
        bio::MemoryStore m;
        std::string err;
        require(m.load(dir, err), "empty load ok");
        m.add_episode("event", "Born in 2026", "2026-01-01", 0.0, 0.9, "contentment", 0.1, "milestone birth");
        m.add_episode("note", "my favourite colour is teal", "2026-01-02", 1.0, 0.88, "curiosity", 0.2, "remember");
        m.add_episode("event", "Started school", "2032-09-01", 2400.0, 0.8, "pride", 0.4, "milestone school");
        m.add_episode("conversation", "user: hi | me: hello", "2026-01-03", 2.0, 0.35, "joy", 0.3, "");
        m.add_fact("robin", "is_a", "bird", 1.5, "chat");
        m.add_fact("robin", "is_a", "bird", 1.5, "chat");
        m.add_words("Robins eat worms and berries", "2026-01-02");
        m.set_profile("name", "Paul");
        require(m.facts.size() == 1, "facts deduplicated");
        const auto hits = m.recall("what is my favourite colour", 2);
        require(!hits.empty() && hits[0]->text == "my favourite colour is teal", "recall ranks the matching note first");
        const auto hits2 = m.recall("school", 3);
        require(!hits2.empty() && contains(hits2[0]->text, "school"), "recall finds event");
        const auto none = m.recall("zzzqqq", 3);
        require(none.empty(), "recall abstains on unknown terms");
        require(m.lexicon.count("robins") && m.lexicon.count("berries"), "lexicon grows from text");
        require(m.count_kind("event") == 2, "counts by kind");
        m.mark_recalled(hits[0]->id, "2026-01-04");
        require(m.episodes[1].hits == 1 && m.total_recalled == 1, "recall reinforces memory");
        m.save(dir, err);
        require(std::filesystem::exists(std::filesystem::path(dir) / "memory.txt"), "memory file written");
    }
    {
        bio::MemoryStore m;
        std::string err;
        require(m.load(dir, err), "memory loads");
        require(m.episodes.size() == 4 && m.facts.size() == 1, "episodes and facts persisted");
        require(m.get_profile("name") == "Paul", "profile persisted");
        require(m.episodes[1].text == "my favourite colour is teal" && m.episodes[1].hits == 1, "episode fields persisted");
        require(m.lexicon.count("worms"), "lexicon persisted");
        for (int i = 0; i < 80; ++i) m.add_episode("note", "filler memory number " + std::to_string(i), "2026-02-01", 10.0, 0.2 + 0.008 * i, "", 0.0, "");
        m.add_fact("robin", "is_a", "bird", 1.5, "chat");
        m.consolidate(7, 50);
        require(m.consolidations == 1 && m.episodes.size() <= 55, "consolidation prunes low-value episodes");
        require(m.pruned > 0, "pruning counted");
        bool kept_important = false;
        for (const auto& e : m.episodes) if (e.text == "my favourite colour is teal" || e.text == "Born in 2026") kept_important = true;
        require(kept_important, "important memories survive consolidation");
        require(m.replays > 0, "consolidation replays memories");
        require(contains(m.json(), "\"episodes\":") && contains(m.json(), "\"facts\":") && contains(m.json(), "\"lexicon_words\":"), "memory json");
    }
    std::filesystem::remove_all(dir);
}

bool valid_wav(const std::string& path) {
    const std::string b = slurp(path);
    if (b.size() < 2000) return false;
    if (b.substr(0, 4) != "RIFF" || b.substr(8, 4) != "WAVE") return false;
    const size_t dp = b.find("data");
    if (dp == std::string::npos || dp + 8 > b.size() || dp > 512) return false;
    const uint32_t data_size = uint32_t(static_cast<unsigned char>(b[dp + 4])) | (uint32_t(static_cast<unsigned char>(b[dp + 5])) << 8) |
                               (uint32_t(static_cast<unsigned char>(b[dp + 6])) << 16) | (uint32_t(static_cast<unsigned char>(b[dp + 7])) << 24);
    return data_size > 1000 && dp + 8 + data_size <= b.size();
}

void test_flesh() {
    bio::Flesh f;
    f.init(30.0, 0.6, 9);
    require(f.muscle_kg > 20.0 && f.blood_l > 4.0, "adult flesh initialized");
    f.tick(24.0, 0.7, 0.6, 0.2, 0.0, 18.0, false);
    require(f.core_temp > 36.5 && f.core_temp < 37.2, "core temperature regulated");
    require(f.skin_temp > 30.0 && f.skin_temp < 35.5, "skin temperature physiological");
    f.injure(0.6);
    require(f.wound == 0.6 && f.wound_phase == 1 && f.pain > 0.2, "injury starts hemostasis and pain");
    f.tick(3.0, 0.7, 0.6, 0.2, 0.0, 18.0, false);
    require(f.wound_phase == 2 && f.inflammation > 0.1, "wound enters inflammation");
    f.tick(48.0, 0.7, 0.6, 0.2, 0.0, 18.0, false);
    require(f.wound_phase == 3, "wound enters proliferation");
    const double w_before = f.wound;
    f.tick(24.0 * 10.0, 0.7, 0.6, 0.2, 0.0, 18.0, false);
    require(f.wound < w_before && f.wound_phase == 4, "wound remodels and shrinks");
    f.tick(24.0 * 60.0, 0.8, 0.6, 0.2, 0.0, 18.0, false);
    require(f.wound == 0.0 && f.healed == 1 && f.wound_phase == 0, "wound heals completely");
    bio::Flesh child;
    child.init(0.0, 0.5, 3);
    const double m0 = child.muscle_kg;
    child.tick(18.0 * 8766.0, 0.8, 0.6, 0.1, 0.0, 18.0, false);
    require(child.muscle_kg > m0 + 15.0 && child.blood_l > 4.0 && child.skin_thickness_mm > 1.9, "flesh grows from birth to adulthood");
    bio::Flesh old;
    old.init(30.0, 0.6, 3);
    const double col0 = old.dermis_collagen;
    old.tick(45.0 * 8766.0, 0.7, 0.5, 0.1, 0.0, 18.0, false);
    require(old.dermis_collagen < col0 - 0.2 && old.elasticity < 0.6 && old.tactile_sens < 0.85, "flesh ages: collagen, elasticity, touch decline");
    require(contains(f.json(), "\"core_temp_c\":") && contains(f.json(), "\"wound_phase\":\"intact\"") && contains(f.json(), "\"age_years\":"), "flesh json");
}

void test_voice(const bio::Feed& feed) {
    bio::TextGen g;
    g.build(feed);
    require(g.vocab() > 500, "text generator trained on feed");
    const std::string s1 = g.generate("photosynthesis", 12, 42);
    const std::string s2 = g.generate("photosynthesis", 12, 42);
    require(!s1.empty() && s1 == s2, "generation deterministic");
    bio::AffectState calm, excited;
    calm.valence = -0.2; calm.arousal = 0.15;
    excited.valence = 0.6; excited.arousal = 0.85;
    const auto vc = bio::voice_from_affect(calm), ve = bio::voice_from_affect(excited);
    require(ve.rate > vc.rate && ve.pitch_hz > vc.pitch_hz && ve.energy > vc.energy, "prosody follows affect");
    const std::string wav = "soul_voice_tmp.wav";
    std::string err;
    require(bio::render_formant_wav("Hello, I am learning to speak. How are you?", wav, ve, err), "formant synth renders");
    require(valid_wav(wav), "formant wav valid");
    const std::string a = slurp(wav);
    require(bio::render_formant_wav("Hello, I am learning to speak. How are you?", wav, ve, err), "formant synth rerenders");
    require(slurp(wav) == a, "formant synth deterministic");
    require(bio::synthesize_voice("Hello. I am learning to speak.", wav, ve, err), "voice synthesis succeeds (sapi or fallback)");
    require(valid_wav(wav), "synthesized wav valid");
    std::filesystem::remove(wav);
}

struct LangFixture {
    bio::Feed feed;
    bio::Understanding und;
    bio::MemoryStore mem;
    bio::LanguageSystem lang;
    std::string dir;
    bool ok = false;
    explicit LangFixture(const std::string& feed_dir, const std::string& memory_dir) : dir(memory_dir) {
        std::string err;
        std::filesystem::remove_all(dir);
        if (!feed.load(feed_dir, err)) return;
        und.build(feed, 2026);
        mem.load(dir, err);
        lang.init(feed, und, mem, nullptr, nullptr, 2026, "");
        ok = true;
    }
};

void test_language(const std::string& feed_dir) {
    LangFixture f(feed_dir, "soul_chat_tmp");
    require(f.ok, "language fixture");
    auto say = [&](const std::string& t) { return f.lang.respond(t, "2026-12-24"); };
    f.mem.set_profile("self_description", "I am a curious person. Latest chapter: Died age 29 (old age).");
    f.mem.set_profile("reflectivity_index", "0.863631");
    auto g = say("Hello");
    require(g.intent == "greeting" && contains(g.reply, "Hello") && !contains(g.reply, "Died"), "greeting omits death chapter");
    require(say("Who are you?").intent == "identity" && !contains(say("Who are you?").reply, "Died"), "identity omits death chapter");
    const auto day = say("How was your day?");
    require(day.intent == "day" && contains(day.reply, "day"), "day small talk handled");
    const auto help = say("what can you do?");
    require(help.intent == "help" && contains(help.reply, "api checker") && contains(help.reply, "remember that"), "help intent lists abilities");
    require(say("How do you feel?").intent == "feeling" && contains(say("How do you feel?").reply, "valence"), "feeling report");
    const auto honest = say("Are you self aware?");
    require(honest.intent == "honest_self" && contains(honest.reply, "cannot prove") && contains(honest.reply, "not living flesh") && contains(honest.reply, "0.86") && !contains(honest.reply, "0.863631"), "honest self-awareness answer");
    const auto alive_q = say("Are you alive");
    require(alive_q.intent == "honest_self" && contains(alive_q.reply, "biological sense") && contains(alive_q.reply, "not living flesh"), "are you alive answer");
    require(say("remember that my favourite colour is teal").intent == "remember", "remember intent");
    const auto colour = say("What is my favourite colour?");
    require(contains(colour.reply, "teal"), "memory recall answers personal fact");
    require(say("a robin is a bird").intent == "teach", "teach is-a");
    require(say("bird is an animal").intent == "teach", "teach chain");
    const auto yes = say("Is a robin an animal?");
    require(yes.intent == "question" && contains(yes.reply, "Yes") && contains(yes.reply, "robin -> bird -> animal"), "chat reasoning over taught facts");
    require(contains(say("Is a robin a fish?").reply, "No"), "chat negative is-a");
    const auto memq = say("what do you remember about my favourite colour");
    require(memq.intent == "memory" && contains(memq.reply, "teal") && !memq.memories.empty(), "memory query recalls and cites");
    require(contains(say("Is a robin a bird?").reply, "Yes"), "facts survive within session");
    const auto know = say("what have you learned?");
    require(know.intent == "knowledge" && contains(know.reply, "concepts") && contains(know.reply, "memories"), "knowledge summary");
    const auto photo = say("What is photosynthesis?");
    require(photo.intent == "question" && contains(photo.reply, "Photosynthesis") && contains(photo.reply, "http"), "grounded science answer");
    require(say("Tell me about neuron").intent == "opinion" && contains(say("Tell me about neuron").reply, "neuron"), "opinion grounded");
    require(!say("say something").reply.empty(), "musing non-empty");
    const auto unk = say("zxqvbn qwertyuiop");
    require(unk.intent == "unknown" && contains(unk.reply, "do not understand"), "unknown abstains");
    require(say("write a viral tiktok brainrot script").intent == "refused", "brainrot refused");
    require(f.mem.count_kind("conversation") >= 10, "conversation remembered");
    require(f.mem.lexicon.size() > 50, "lexicon grows in chat");
    require(f.mem.has_fact("robin", "is_a", "bird"), "taught fact stored in persistent memory");
    std::string err;
    require(f.mem.save("soul_chat_tmp", err), "chat memory saved");
    {
        bio::MemoryStore m2;
        require(m2.load("soul_chat_tmp", err) && m2.episodes.size() == f.mem.episodes.size(), "chat memory reloads");
        for (const auto& fact : m2.facts) if (fact.rel == "is_a") f.und.teach(bio::RelationType::IsA, fact.a, fact.b, fact.weight, "memory");
        bio::LanguageSystem lang2;
        lang2.init(f.feed, f.und, m2, nullptr, nullptr, 2026, "");
        const auto again = lang2.respond("Is a robin an animal?", "2026-12-25");
        require(contains(again.reply, "Yes"), "taught facts persist across sessions");
        const auto recall2 = lang2.respond("what do you remember about favourite colour", "2026-12-25");
        require(contains(recall2.reply, "teal"), "episodic memory persists across sessions");
    }
    std::filesystem::remove_all("soul_chat_tmp");
}

bio::Config parse_cfg(std::vector<std::string> args) {
    std::vector<char*> ptrs;
    args.insert(args.begin(), "biobrain");
    for (auto& a : args) ptrs.push_back(const_cast<char*>(a.c_str()));
    return bio::parse_config(int(ptrs.size()), ptrs.data());
}

void test_rtx6000_profile(const std::string& feed_dir) {
    bio::Config cfg = parse_cfg({"--gpu", "rtx6000pro", "--quiet"});
    (void)feed_dir;
    require(cfg.vram_gb == 96.0 && cfg.bw_gbs == 1792.0 && cfg.tflops == 125.0, "rtx6000pro profile applied");
    require(cfg.neurons == 100000000000ull, "100B neurons default");
    const bio::TierPlan tp = bio::compute_tier_plan(cfg);
    require(tp.structural_synapses >= 500000000000000ull, "at least 500T synapses");
    require(tp.cortex_synapses >= 400000000000000ull, "most synapses in cerebral cortex");
    require(tp.projected_realtime + 1e-9 >= 2.0, "rtx6000pro reaches 2x realtime");
    const bio::MemoryPlan plan = bio::tiered_memory_plan(cfg, tp);
    require(plan.total_bytes <= plan.budget_bytes, "rtx6000pro plan fits 96 GB");
    bool syn_note = false;
    for (const auto& n : plan.notes) if (contains(n, "synapse census") && contains(n, "PASS")) syn_note = true;
    require(syn_note, "plan note reports synapse census pass");
    bio::Config bio_atlas = parse_cfg({"--atlas", "human", "--quiet"});
    require(bio_atlas.atlas == "human" && bio_atlas.human_atlas, "biological atlas selectable");
    const bio::TierPlan tpb = bio::compute_tier_plan(bio_atlas);
    require(tpb.structural_synapses > 0 && tpb.cortex_synapses < tpb.structural_synapses, "biological atlas has cerebellar majority");
    bio::Config c2 = parse_cfg({});
    require(c2.atlas == "cortex", "default atlas is cortex");
}

bio::Config soul_cfg(const std::string& feed) {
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
    cfg.seed = 23;
    cfg.quiet = true;
    cfg.feed_dir = feed;
    cfg.start_date = "2026-01-01";
    cfg.learn_every_ms = 20.0;
    cfg.life_neural_ms = 6.0;
    cfg.eye_dir = "no_such_eyes_dir";
    return cfg;
}

void test_life_soul(const std::string& feed_dir) {
    const std::string mdir = "soul_life_mem_tmp";
    std::filesystem::remove_all(mdir);
    bio::Config cfg = soul_cfg(feed_dir);
    cfg.life_days = 12;
    cfg.memory_dir = mdir;
    bio::LifeSim life;
    life.initialize(cfg);
    life.run(12);
    require(life.memory_on && life.memory.episodes.size() >= 12, "life writes episodic memories");
    require(life.memory.consolidations >= 10, "sleep consolidates persistent memory");
    require(life.flesh.core_temp > 36.3 && life.flesh.core_temp < 37.4, "flesh simulated through life");
    require(life.flesh.skin_temp > 28.0 && life.flesh.skin_temp < 36.5, "skin temperature in physiological range");
    require(life.memory.get_profile("name") == life.person_name, "profile stores person name");
    require(!life.memory.get_profile("self_description").empty() && !life.memory.get_profile("feeling").empty(), "profile stores self and feeling");
    require(!life.memory.get_profile("values").empty() && !life.memory.get_profile("traits").empty(), "profile stores values and traits");
    const std::string rep = life.report_json();
    require(contains(rep, "\"flesh\":{\"skin_thickness_mm\":") && contains(rep, "\"memory\":{\"enabled\":true") && contains(rep, "\"speech\":{\"utterances\":"), "report has flesh, memory, speech");
    require(std::filesystem::exists(std::filesystem::path(mdir) / "memory.txt"), "life memory file on disk");
    bio::Config cfg2 = cfg;
    bio::LifeSim life2;
    life2.initialize(cfg2);
    require(life2.memory.episodes.size() >= life.memory.episodes.size(), "second life loads existing persistent memory");
    require(life2.person_name == life.person_name, "persistent identity kept across runs");
    life2.run(3);
    require(life2.memory.total_added > life.memory.total_added, "new memories accumulate across runs");
    bio::Config lc = soul_cfg(feed_dir);
    lc.life_years = 7;
    lc.life_focus_every = 365;
    lc.life_neural_ms = 5.0;
    lc.memory_dir = mdir;
    bio::LifeSim lt;
    lt.initialize(lc);
    lt.run_lifetime();
    require(lt.flesh.age_years > 6.5 && lt.flesh.blood_l > 3.0 && lt.flesh.muscle_kg > 9.0, "flesh grew through childhood");
    require(lt.memory.count_kind("event") >= 8 && lt.memory.count_kind("year") >= 6, "lifetime memories include milestones and years");
    const double prof_age = std::atof(lt.memory.get_profile("age_years").c_str());
    require(prof_age > 6.5 && prof_age < 7.5, "profile records final age");
    require(contains(lt.report_json(), "\"speech\":{\"utterances\":"), "speech counted across life");
    std::filesystem::remove_all(mdir);
}

}

int main() {
    try {
        const std::string feed_dir = find_feed();
        bio::Feed feed;
        std::string err;
        require(feed.load(feed_dir, err), "feed loads");
        test_memory_store();
        test_flesh();
        test_voice(feed);
        test_language(feed_dir);
        test_rtx6000_profile(feed_dir);
        test_life_soul(feed_dir);
        std::cout << "all soul tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "soul test failure: " << e.what() << "\n";
        return 1;
    }
}
