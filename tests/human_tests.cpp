#include "biobrain/config.hpp"
#include "biobrain/human.hpp"
#include "biobrain/memory.hpp"
#include "biobrain/tiers.hpp"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bool near(double a, double b, double rel, double abs_tol = 0.0) {
    return std::fabs(a - b) <= std::max(abs_tol, rel * std::max(std::fabs(a), std::fabs(b)));
}

bio::Config parse(std::vector<const char*> args) {
    std::vector<char*> ptrs;
    ptrs.reserve(args.size());
    for (const char* s : args) ptrs.push_back(const_cast<char*>(s));
    return bio::parse_config(int(ptrs.size()), ptrs.data());
}

bio::Config small_cfg(uint64_t seed) {
    bio::Config cfg;
    cfg.mode = bio::RunMode::Tiered;
    cfg.neurons = 2000000;
    cfg.modules = 64;
    cfg.degree = 8;
    cfg.warm_neurons = 3000;
    cfg.hot_neurons = 256;
    cfg.hot_block = 16;
    cfg.warm_set = true;
    cfg.hot_set = true;
    cfg.vram_gb = 4.0;
    cfg.seed = seed;
    cfg.quiet = true;
    cfg.duration_s = 1.0;
    return cfg;
}

void test_plan_80g() {
    bio::Config cfg = parse({"biobrain", "--human"});
    require(cfg.neurons == 100000000000ull, "human preset neuron count");
    require(cfg.vram_gb == 80.0, "human preset vram");
    require(bio::is_tiered(cfg), "human preset is tiered");
    bio::MemoryPlan plan = bio::compute_memory_plan(cfg);
    require(plan.tiered, "plan marked tiered");
    require(plan.budget_bytes == 76ull * bio::kGiB, "80 GB usable budget");
    require(plan.total_bytes <= plan.budget_bytes, "80 GB plan fits");
    require(plan.total_bytes < 16ull * bio::kGiB, "plan does not need most of VRAM");
    bio::TierPlan tp = bio::compute_tier_plan(cfg);
    require(tp.hot + tp.warm + tp.cold == tp.neurons, "tier partition exact");
    require(tp.hot == 16000000ull, "detailed tier at cap");
    require(tp.warm > 100000000ull, "spiking tier above 100M");
    require(tp.modules == 1048576u, "auto module count");
    require(tp.populations == uint64_t(tp.modules) * bio::kTypeCount, "population count");
    require(tp.projected_realtime + 1e-9 >= 2.0, "80 GB plan reaches 2x");
    require(tp.structural_synapses >= 500000000000000ull, "default plan reaches 500T synapses");
    require(tp.warm_realtime + 1e-9 >= 2.0, "warm bandwidth reaches 2x");
    require(tp.compute_realtime + 1e-9 >= 2.0, "compute reaches 2x");
    bool note = false;
    for (const auto& n : plan.notes) if (n.find("PASS") != std::string::npos && n.find("realtime") != std::string::npos) note = true;
    require(note, "plan note reports realtime pass");
}

void test_plan_a40() {
    bio::Config cfg = parse({"biobrain", "--human", "--vram-gb", "48"});
    bio::MemoryPlan plan = bio::compute_memory_plan(cfg);
    require(plan.budget_bytes == 44ull * bio::kGiB, "48 GB usable budget");
    require(plan.total_bytes <= plan.budget_bytes, "A40 plan fits");
    bio::TierPlan tp = bio::compute_tier_plan(cfg);
    require(tp.warm > 40000000ull && tp.warm < 80000000ull, "A40 warm tier sized to bandwidth");
    require(tp.projected_realtime + 1e-9 >= 2.0, "A40 plan reaches 2x");
}

void test_plan_manual() {
    bio::Config cfg;
    cfg.mode = bio::RunMode::Tiered;
    cfg.neurons = 5000000000ull;
    cfg.modules = 1024;
    cfg.vram_gb = 24.0;
    cfg.warm_neurons = 1000000;
    cfg.hot_neurons = 4096;
    cfg.warm_set = true;
    cfg.hot_set = true;
    bio::TierPlan tp = bio::compute_tier_plan(cfg);
    require(tp.hot + tp.warm + tp.cold == tp.neurons, "manual tier partition");
    require(tp.warm_cap * tp.warm_depth * bio::kWarmEvBytes > 0, "warm ring budgeted");
    bio::MemoryPlan plan = bio::tiered_memory_plan(cfg, tp);
    require(plan.total_bytes <= plan.budget_bytes, "manual plan fits");
}

void test_qif() {
    const float taus[4] = {80.0f, 100.0f, 120.0f, 100.0f};
    const float r0s[4] = {0.7f, 2.0f, 3.0f, 4.0f};
    for (int k = 0; k < 4; ++k) {
        const float delta = 0.5f;
        const float eta = bio::qif_eta(r0s[k], delta, taus[k]);
        const float r_ana = bio::qif_rate(eta, delta, taus[k], 0.0f);
        require(near(r_ana, r0s[k], 0.002), "qif steady rate matches r0");
        float v = 0.0f;
        float r = r0s[k];
        for (int i = 0; i < 5000; ++i) bio::mpr_step(v, r, 0.0f, eta, delta, taus[k], 2.0f);
        require(near(r, r0s[k], 0.02), "mpr relaxes to r0");
        for (float drive : {4.0f, 8.0f, 12.0f}) {
            float vv = 0.0f;
            float rr = r0s[k];
            for (int i = 0; i < 6000; ++i) bio::mpr_step(vv, rr, drive, eta, delta, taus[k], 2.0f);
            float ra = bio::qif_rate(eta, delta, taus[k], drive);
            require(near(rr, ra, 0.03), "mpr tracks analytic f-I");
            require(std::isfinite(vv) && std::isfinite(rr), "mpr finite");
        }
    }
}

void test_census() {
    bio::Config cfg;
    cfg.mode = bio::RunMode::Tiered;
    cfg.neurons = 100000000000ull;
    cfg.modules = 256;
    cfg.vram_gb = 4.0;
    cfg.warm_set = true;
    cfg.hot_set = true;
    cfg.quiet = true;
    cfg.human_atlas = true;
    bio::HumanBrain h;
    h.initialize(cfg);
    require(h.census.total == cfg.neurons, "census total exact");
    uint64_t rs = 0, ts = 0;
    for (uint64_t v : h.census.region) rs += v;
    for (uint64_t v : h.census.type) ts += v;
    require(rs == cfg.neurons, "region census exact");
    require(ts == cfg.neurons, "type census exact");
    require(h.census.region[0] == 70000000000ull, "cortex atlas puts 70B neurons in cerebral cortex");
    require(h.census.region[4] == 25000000000ull, "cortex atlas cerebellum count");
    require(near(double(h.census.region[0]) / double(cfg.neurons), 0.70, 0.001), "cortex is the majority region");
    require(h.census.synapses >= 500000000000000ull, "structural synapse census at least 500T");
    require(h.census.synapses == h.census.region_synapses[0] + h.census.region_synapses[1] + h.census.region_synapses[2] + h.census.region_synapses[3] + h.census.region_synapses[4] + h.census.region_synapses[5] + h.census.region_synapses[6], "region synapse census sums");
    require(h.census.region_synapses[0] > h.census.synapses / 2, "most synapses in cortex");
    require(h.census.type[0] > 0 && h.census.type[6] > 0, "pyramidal and cerebellar granule present");
    {
        bio::Config bcfg = cfg;
        bcfg.atlas = "human";
        bio::HumanBrain hb;
        hb.config = bcfg;
        hb.initialize(bcfg);
        require(hb.census.region[0] == 18950000000ull && hb.census.region[4] == 80200000000ull, "biological human atlas keeps 19/80 split");
        require(near(double(hb.census.region[4]) / double(bcfg.neurons), 0.802, 0.001), "biological cerebellum majority");
    }
    uint64_t tot = 0;
    for (uint32_t p = 0; p < h.populations; ++p) {
        require(h.c_cnt[p] == h.pop_total[p], "cold census covers all neurons");
        tot += h.pop_total[p];
    }
    require(tot == cfg.neurons, "population counts sum exact");
    require(h.reg_mod_cnt[0] + h.reg_mod_cnt[1] + h.reg_mod_cnt[2] + h.reg_mod_cnt[3] +
            h.reg_mod_cnt[4] + h.reg_mod_cnt[5] + h.reg_mod_cnt[6] == h.modules, "module partition exact");
    cfg.human_atlas = false;
    bio::HumanBrain l;
    l.initialize(cfg);
    require(l.census.region[0] == 55000000000ull, "legacy cortex fraction");
    require(l.census.region[6] > 0, "legacy brainstem present");
}

void test_small_run() {
    bio::Config cfg = small_cfg(7);
    cfg.duration_s = 1.0;
    bio::HumanBrain h;
    h.initialize(cfg);
    require(h.plan.warm == 3000 && h.plan.hot == 256, "tier sizes");
    require(h.active_hot == 256, "active hot neurons");
    uint64_t wsum = 0, hsum = 0, csum = 0;
    for (uint32_t p = 0; p < h.populations; ++p) {
        wsum += h.warm_n[p];
        hsum += h.hot_n[p];
        csum += h.c_cnt[p];
    }
    require(wsum == h.plan.warm, "warm allocation exact");
    require(hsum == h.active_hot, "hot allocation exact");
    require(csum + wsum + hsum == cfg.neurons, "tier counts sum to census");
    for (int i = 0; i < 1600; ++i) h.step(0.5f);
    require(h.time_ms == 800.0, "simulated time advanced");
    require(h.tick == 1600, "tick count");
    require(h.metrics.spikes_cold > 1000.0, "cold tier spikes");
    require(h.metrics.spikes_warm > 10.0, "warm tier spikes");
    require(h.metrics.spikes_hot > 10.0, "hot tier spikes");
    require(h.metrics.warm_events > 1000.0 && h.metrics.hot_events > 100.0, "procedural synaptic events");
    require(h.metrics.events_dropped == 0.0, "no ring overflow");
    require(h.metrics.rate_hz > 0.05 && h.metrics.rate_hz < 60.0, "mean rate physiological");
    require(h.metrics.rate_cold > 0.05 && h.metrics.rate_cold < 60.0, "cold rate bounded");
    require(h.metrics.rate_warm >= 0.0 && h.metrics.rate_warm < 200.0, "warm rate bounded");
    require(h.metrics.rate_hot >= 0.0 && h.metrics.rate_hot < 200.0, "hot rate bounded");
    require(std::isfinite(h.metrics.dopamine) && std::isfinite(h.metrics.acetylcholine), "chem finite");
    require(h.metrics.serotonin > 0.0, "serotonin baseline present");
    require(h.metrics.field_steps == 400, "mean-field step cadence");
    require(h.arena.time_s > 0.5, "arena stepped");
    for (float v : h.c_r) require(std::isfinite(v) && v >= 0.0f && v <= 500.0f, "population rate finite");
    require(h.metrics.promotions >= 1, "detailed core migrated");
}

void test_determinism() {
    bio::Config cfg = small_cfg(23);
    cfg.neurons = 400000;
    cfg.modules = 32;
    cfg.degree = 4;
    cfg.warm_neurons = 400;
    cfg.hot_neurons = 64;
    cfg.warm_set = true;
    cfg.hot_set = true;
    bio::HumanBrain a;
    bio::HumanBrain b;
    a.initialize(cfg);
    b.initialize(cfg);
    for (int i = 0; i < 160; ++i) {
        a.step(0.5f);
        b.step(0.5f);
    }
    require(a.status_json() == b.status_json(), "same seed same state");
    a.arena.spawn_food(2.0f, 2.0f, bio::Rgb{0.96f, 0.78f, 0.12f}, 0.36f, 1.0f, false, false, 0.0f);
    for (int i = 0; i < 80; ++i) a.step(0.5f);
    require(a.metrics.dopamine > 0.0, "food triggers dopamine release");
}

void test_checkpoint() {
    bio::Config cfg = small_cfg(41);
    cfg.neurons = 400000;
    cfg.modules = 32;
    cfg.degree = 4;
    cfg.warm_neurons = 400;
    cfg.hot_neurons = 64;
    cfg.warm_set = true;
    cfg.hot_set = true;
    cfg.promote_every_ms = 50.0;
    bio::HumanBrain a;
    a.initialize(cfg);
    for (int i = 0; i < 160; ++i) a.step(0.5f);
    const char* path = "/tmp/biobrain-human-ckpt.bin";
    a.save_checkpoint(path);
    bio::HumanBrain b;
    b.initialize(cfg);
    b.load_checkpoint(path);
    require(a.status_json() == b.status_json(), "checkpoint restores status");
    for (int i = 0; i < 120; ++i) {
        a.step(0.5f);
        b.step(0.5f);
    }
    require(a.status_json() == b.status_json(), "restored brain continues identically");
    std::remove(path);
    bio::Config cold_only;
    cold_only.mode = bio::RunMode::Tiered;
    cold_only.neurons = 16000;
    cold_only.modules = 16;
    cold_only.degree = 4;
    cold_only.warm_set = true;
    cold_only.hot_set = true;
    cold_only.vram_gb = 4.0;
    cold_only.quiet = true;
    cold_only.promote_every_ms = 50.0;
    bio::HumanBrain c;
    c.initialize(cold_only);
    for (int i = 0; i < 80; ++i) c.step(0.5f);
    c.save_checkpoint(path);
    bio::HumanBrain d;
    d.initialize(cold_only);
    d.load_checkpoint(path);
    for (int i = 0; i < 40; ++i) {
        c.step(0.5f);
        d.step(0.5f);
    }
    require(c.status_json() == d.status_json(), "cold-only checkpoint round trip");
    std::remove(path);
}

void test_bad_config() {
    bio::Config cfg;
    cfg.mode = bio::RunMode::Tiered;
    cfg.vram_gb = 0.0;
    bool threw = false;
    try { bio::validate_config(cfg); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "zero vram rejected");
    cfg = bio::Config{};
    cfg.mode = bio::RunMode::Tiered;
    cfg.hot_block = 100;
    threw = false;
    try { bio::validate_config(cfg); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "non power-of-two hot block rejected");
    cfg = bio::Config{};
    cfg.mode = bio::RunMode::Tiered;
    cfg.neurons = 1000000;
    cfg.warm_neurons = 900000;
    cfg.hot_neurons = 200000;
    threw = false;
    try { bio::validate_config(cfg); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "tier overflow rejected");
    cfg = bio::Config{};
    cfg.mode = bio::RunMode::Tiered;
    cfg.neurons = 50000000000000ull;
    threw = false;
    try { bio::validate_config(cfg); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "census overflow rejected");
    cfg = bio::Config{};
    cfg.mode = bio::RunMode::Tiered;
    cfg.viewer = true;
    threw = false;
    try { bio::validate_config(cfg); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "tiered viewer rejected");
}

void test_kernel_backend() {
    bio::Config cfg = small_cfg(7);
    bio::HumanBrain h;
    h.initialize(cfg);
    require(h.api == &bio::hb::cpu_api(), "tiered kernels select the cpu api by default");
    require(h.w_ring.size() == size_t(h.plan.warm_depth) * size_t(h.plan.warm_cap), "warm ring sized by plan");
    require(h.h_ring.size() == size_t(h.plan.hot_depth) * size_t(h.plan.hot_cap), "hot ring sized by plan");
    uint64_t sum = 0;
    uint64_t prev_off = 0;
    for (uint32_t r = 0; r < h.plan.warm_depth - 1; ++r) {
        sum += h.w_ring_n[r];
        require(h.w_ring_off[r] >= prev_off, "ring offsets monotonic");
        prev_off = h.w_ring_off[r];
    }
    require(sum == h.plan.warm_fanout, "warm ring delay partition sums to fanout");
    sum = 0;
    for (uint32_t r = 0; r < h.plan.hot_depth - 1; ++r) sum += h.h_ring_n[r];
    require(sum == h.plan.hot_fanout + cfg.learn_slots, "hot ring delay partition covers procedural + learned fanout");
    require(h.dh.proc_fanout == h.plan.hot_fanout && h.dh.learn_slots == cfg.learn_slots, "hot emit knows both lanes");
    require(h.dw.max_spikes == uint32_t(h.plan.warm_spike_cap), "warm spike capacity bound to dw");
    require(h.dh.cap == uint32_t(h.plan.hot_cap), "hot event capacity bound to dh");
#if !defined(BIOBRAIN_HAVE_CUDA)
    bio::Config c2 = small_cfg(7);
    c2.require_cuda = true;
    bio::validate_config(c2);
    bool threw = false;
    try {
        bio::HumanBrain h2;
        h2.initialize(c2);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "tiered cuda request fails cleanly without a CUDA build");
#endif
}

void test_learning_config() {
    bio::Config def = parse({"biobrain"});
    require(def.learn_ratio == 8766.0, "default learning: one year per hour");
    require(def.learn_slots == 8 && def.learn_every_ms == 20.0, "default engram slots and interval");
    bio::Config day = parse({"biobrain", "--learn-day"});
    require(day.learn_ratio == 365.25, "learn-day preset");
    bio::Config hour = parse({"biobrain", "--learn-hour"});
    require(hour.learn_ratio == 8766.0, "learn-hour preset");
    bio::Config bio_speed = parse({"biobrain", "--learn-ratio", "1"});
    require(bio_speed.learn_ratio == 1.0, "biological learning speed");
    bio::Config noslots = parse({"biobrain", "--learn-slots", "0"});
    require(noslots.learn_slots == 0, "engram can be disabled");
    bool threw = false;
    try { parse({"biobrain", "--learn-ratio", "0.5"}); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "sub-biological ratio rejected");
    threw = false;
    try { parse({"biobrain", "--learn-ratio", "1e15"}); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "absurd ratio rejected");
    threw = false;
    try { parse({"biobrain", "--learn-slots", "33"}); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "slot overflow rejected");
    threw = false;
    try { parse({"biobrain", "--learn-ms", "0"}); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "zero learn interval rejected");
}

void test_learning_always_on() {
    bio::Config cfg = small_cfg(11);
    bio::HumanBrain h;
    h.initialize(cfg);
    const double w0_da = h.metrics.dopamine;
    require(w0_da == 0.0, "no neuromodulator before the first field step");
    const std::vector<float> w_init = h.couple_w;
    const int ticks = 400;
    for (int i = 0; i < ticks; ++i) h.step(0.5f);
    require(h.metrics.learning_drive >= 0.25, "learning drive never drops to zero");
    require(h.metrics.dopamine > 0.001, "intrinsic tonic dopamine present without food");
    require(h.metrics.novelty >= 0.0 && h.metrics.prediction_error >= 0.0, "prediction metrics finite");
    require(h.metrics.learned_synapses > 0, "spike-timing synapses form");
    require(h.metrics.reinforced > 0, "spike-timing synapses reinforce");
    require(h.metrics.edge_updates > 0, "module coupling edges update");
    require(h.metrics.learn_equiv_s > 400.0 * 0.5 * 0.001 * 8000.0, "learning clock equivalence tracked");
    double moved = 0.0;
    for (size_t i = 0; i < h.couple_w.size(); ++i) moved += std::fabs(double(h.couple_w[i] - w_init[i]));
    require(moved > 1e-5, "coupling weights changed by plasticity");
    for (size_t i = 0; i < h.l_target.size(); ++i) {
        if (h.l_target[i] != bio::kNoIndex32) require(h.l_target[i] < h.plan.hot, "engram targets are hot neurons");
    }
}

void test_learning_ratio() {
    bio::Config slow = small_cfg(19);
    slow.neurons = 400000;
    slow.modules = 32;
    slow.degree = 4;
    slow.warm_neurons = 400;
    slow.hot_neurons = 64;
    slow.warm_set = true;
    slow.hot_set = true;
    slow.learn_ratio = 1.0;
    bio::Config fast = slow;
    fast.learn_ratio = 8766.0;
    bio::HumanBrain a;
    bio::HumanBrain b;
    a.initialize(slow);
    b.initialize(fast);
    const std::vector<float> w0 = a.couple_w;
    for (int i = 0; i < 400; ++i) {
        a.step(0.5f);
        b.step(0.5f);
    }
    double da = 0.0, db = 0.0;
    for (size_t i = 0; i < w0.size(); ++i) {
        da += std::fabs(double(a.couple_w[i] - w0[i]));
        db += std::fabs(double(b.couple_w[i] - w0[i]));
    }
    require(db > da * 5.0, "year-per-hour learning moves weights far more than biological speed");
    require(b.metrics.learned_synapses >= a.metrics.learned_synapses, "faster learning forms at least as many synapses");
    require(b.metrics.learning_drive >= 0.25 && a.metrics.learning_drive >= 0.25, "drive stays on at both speeds");
}

void test_learning_rules() {
    bio::Config cfg = small_cfg(5);
    cfg.neurons = 16000;
    cfg.modules = 8;
    cfg.degree = 4;
    cfg.warm_neurons = 0;
    cfg.warm_set = true;
    cfg.hot_neurons = 32;
    cfg.hot_block = 16;
    cfg.hot_set = true;
    bio::HumanBrain h;
    h.initialize(cfg);
    const uint32_t E = cfg.learn_slots;
    require(h.l_target.size() == size_t(h.plan.hot) * E, "engram table sized");
    for (size_t i = 0; i < h.l_target.size(); ++i) h.l_target[i] = bio::kNoIndex32;
    for (size_t i = 0; i < h.l_w.size(); ++i) { h.l_w[i] = 0.0f; h.l_tag[i] = 0.0f; }
    for (size_t i = 0; i < h.l_ctr.size(); ++i) h.l_ctr[i] = 0;
    const uint32_t pre = 5;
    const uint32_t post = 9;
    const uint32_t t0 = 10;
    for (size_t i = 0; i < h.h_hist_cnt.size(); ++i) h.h_hist_cnt[i] = 0;
    for (uint32_t b = 1; b < 8; ++b) {
        const uint32_t sl = (t0 - b) % 8;
        h.h_hist[size_t(sl) * h.plan.hot_spike_cap] = pre;
        h.h_hist_cnt[sl] = 1;
    }
    h.h_spike_list[0] = post;
    h.h_ctr[0] = 1;
    h.api->hot_learn(h.dg, 1.0f, 1.0f, 0.35f, 0.30f, 12.0f, 40.0f, t0);
    int slot = -1;
    for (uint32_t e = 0; e < E; ++e) {
        if (h.l_target[size_t(pre) * E + e] == post) slot = int(e);
    }
    require(slot >= 0, "pre-before-post pair forms a synapse");
    require(h.l_w[size_t(pre) * E + size_t(slot)] > 12.0f, "formed synapse is captured and strengthened");
    require(h.l_w[size_t(pre) * E + size_t(slot)] <= 40.0f, "weight respects biological ceiling");
    require(h.l_ctr[0] == 1, "formation counted");
    for (size_t i = 0; i < h.l_target.size(); ++i) {
        if (h.l_target[i] != bio::kNoIndex32) require(h.l_target[i] == post, "only the coincident target was bound");
    }
    const uint32_t victim = 3;
    h.l_target[size_t(post) * E + 0] = victim;
    h.l_w[size_t(post) * E + 0] = 20.0f;
    h.l_tag[size_t(post) * E + 0] = 0.0f;
    h.h_last[victim] = t0;
    h.l_ctr[1] = 0;
    h.l_ctr[2] = 0;
    h.h_spike_list[0] = post;
    h.h_ctr[0] = 1;
    h.api->hot_learn(h.dg, 1.0f, 1.0f, 0.35f, 0.30f, 12.0f, 40.0f, t0 + 1);
    require(h.l_w[size_t(post) * E + 0] < 20.0f, "post-before-pre pair depresses");
    require(h.l_ctr[2] > 0, "depression counted");
    for (size_t i = 0; i < h.l_ctr.size(); ++i) h.l_ctr[i] = 0;
    h.l_tag[size_t(pre) * E + size_t(slot)] = 0.6f;
    h.sleeping = true;
    h.api->hot_consolidate(h.dg, 1.0f, 0.0f, 1, 6.0f, 40.0f, 90.0f, 0.25f);
    require(h.l_ctr[4] > 0, "sleep consolidates tagged synapses");
    h.sleeping = false;
    const uint32_t weak = 7;
    h.l_target[size_t(pre) * E + 0] = weak;
    h.l_w[size_t(pre) * E + 0] = 1.0f;
    h.l_tag[size_t(pre) * E + 0] = 0.0f;
    h.api->hot_consolidate(h.dg, 1.0f, 0.0f, 1, 6.0f, 40.0f, 90.0f, 0.25f);
    require(h.l_target[size_t(pre) * E + 0] == bio::kNoIndex32, "sleep prunes weak synapses");
    for (uint32_t e = 0; e < E; ++e) {
        h.l_target[size_t(weak) * E + e] = 1;
        h.l_w[size_t(weak) * E + e] = 30.0f;
        h.l_tag[size_t(weak) * E + e] = 0.0f;
    }
    h.api->hot_consolidate(h.dg, 1.0f, 0.0f, 0, 6.0f, 40.0f, 90.0f, 0.25f);
    float wsum = 0.0f;
    for (uint32_t e = 0; e < E; ++e) wsum += h.l_w[size_t(weak) * E + e];
    require(wsum <= 90.0f + 1e-3f, "synaptic scaling caps total learned weight per neuron");
    for (size_t i = 0; i < h.e_ctr.size(); ++i) h.e_ctr[i] = 0;
    const std::vector<int32_t> src0 = h.couple_src;
    h.api->rewire_edges(h.de, 12345ull, 1.0f, 0.2f, 1.0e9f);
    int changed = 0;
    for (uint32_t m = 0; m < h.modules; ++m) {
        const uint32_t r = h.mod_region[m];
        const uint32_t rs = h.reg_mod_off[r];
        const uint32_t rc = h.reg_mod_cnt[r];
        for (uint32_t d = 0; d < h.plan.degree; ++d) {
            const size_t idx = size_t(m) * h.plan.degree + d;
            if (h.couple_src[idx] != src0[idx]) {
                ++changed;
                require(h.couple_src[idx] >= int32_t(rs) && h.couple_src[idx] < int32_t(rs + rc), "rewire stays in region");
                require(h.couple_src[idx] != int32_t(m), "rewire skips self");
                require(h.couple_w[idx] == 0.2f, "rewired edge resets weight");
            }
        }
    }
    require(changed > 0 && h.e_ctr[0] == uint32_t(changed), "structural rewiring counted");
    for (size_t i = 0; i < h.e_ctr.size(); ++i) h.e_ctr[i] = 0;
    const uint32_t m0 = 0;
    const size_t base = size_t(m0) * h.plan.degree;
    for (uint32_t d = 0; d < h.plan.degree; ++d) h.couple_w[base + d] *= 1.5f;
    float sum_before = 0.0f;
    for (uint32_t d = 0; d < h.plan.degree; ++d) sum_before += h.couple_w[base + d];
    h.api->scale_rows(h.de);
    float sum_after = 0.0f;
    for (uint32_t d = 0; d < h.plan.degree; ++d) sum_after += h.couple_w[base + d];
    require(std::fabs(sum_after - h.couple_row[m0]) < 1e-4f, "synaptic scaling restores row sum");
    require(sum_after < sum_before, "scaling reduces over-strong row");
}

void test_learning_sleep_cycle() {
    bio::Config cfg = small_cfg(13);
    cfg.neurons = 400000;
    cfg.modules = 32;
    cfg.degree = 4;
    cfg.warm_neurons = 400;
    cfg.hot_neurons = 64;
    cfg.warm_set = true;
    cfg.hot_set = true;
    bio::HumanBrain h;
    h.initialize(cfg);
    for (int i = 0; i < 400; ++i) h.step(0.5f);
    require(h.metrics.learned_synapses > 0, "engram exists before sleep");
    h.sleeping = true;
    h.arena.asleep_pose = true;
    for (size_t k = 0; k < h.l_tag.size(); ++k) {
        if (h.l_target[k] != bio::kNoIndex32) h.l_tag[k] = 0.5f;
    }
    const uint64_t c0 = h.metrics.consolidated;
    h.config.learn_ratio = 5.0;
    h.launch_learning();
    h.sync_tick();
    require(h.metrics.consolidated > c0, "sleeping consolidates tagged engram slots");
    h.sleeping = false;
}

void test_defaults() {
    bio::Config cfg;
    require(cfg.neurons == 100000000000ull, "default is 100B human brain");
    require(bio::is_tiered(cfg), "default is tiered");
    require(cfg.human_atlas, "default atlas is human");
    require(cfg.vram_gb == 80.0, "default device is 80 GB class");
    bio::Config def = parse({"biobrain"});
    require(def.neurons == 100000000000ull, "cli default neuron count");
    bio::MemoryPlan plan = bio::compute_memory_plan(def);
    require(plan.tiered && plan.total_bytes <= plan.budget_bytes, "default plan fits");
    bio::TierPlan tp = bio::compute_tier_plan(def);
    require(tp.hot + tp.warm + tp.cold == 100000000000ull, "default tier partition");
    require(tp.projected_realtime + 1e-9 >= 2.0, "default plan reaches 2x");
    bio::Config twice = parse({"biobrain", "--scale", "2"});
    require(twice.neurons == 200000000000ull, "scale doubles the brain");
    bio::TierPlan t2 = bio::compute_tier_plan(twice);
    require(t2.hot + t2.warm + t2.cold == 200000000000ull, "200B partition exact");
    require(t2.cold == 200000000000ull - t2.warm - t2.hot, "200B cold tier");
    bio::MemoryPlan p2 = bio::compute_memory_plan(twice);
    require(p2.total_bytes == plan.total_bytes, "population memory independent of neuron count");
    bio::Config triple = parse({"biobrain", "--scale", "2.5"});
    require(triple.neurons == 250000000000ull, "fractional scale");
    bio::Config ex = parse({"biobrain", "--mode", "explicit", "--neurons", "1000000"});
    require(!bio::is_tiered(ex), "explicit mode opt-in works");
    bio::Config small;
    small.neurons = 2000001;
    require(bio::is_tiered(small), "auto switches above 2e6");
    bool threw = false;
    try { parse({"biobrain", "--scale", "0"}); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "zero scale rejected");
    threw = false;
    try { parse({"biobrain", "--scale", "1000"}); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "out-of-range scale rejected");
    threw = false;
    try { parse({"biobrain", "--scale", "200"}); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "scale landing above 1e13 rejected");
    threw = false;
    try { parse({"biobrain", "--scale", "2", "--neurons", "10000000000000"}); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "neuron overflow after scale rejected");
}

}

int main() {
    try {
        test_plan_80g();
        test_plan_a40();
        test_plan_manual();
        test_qif();
        test_census();
        test_small_run();
        test_determinism();
        test_checkpoint();
        test_bad_config();
        test_kernel_backend();
        test_learning_config();
        test_learning_always_on();
        test_learning_ratio();
        test_learning_rules();
        test_learning_sleep_cycle();
        test_defaults();
        std::cout << "all human tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "human test failure: " << e.what() << "\n";
        return 1;
    }
}
