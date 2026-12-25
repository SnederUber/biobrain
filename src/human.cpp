#include "biobrain/human.hpp"
#include "biobrain/cuda_bridge.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>

namespace bio {

namespace {

constexpr uint64_t kSeedMod = 0x4d4f44554c455331ull;
constexpr uint64_t kSeedCpl = 0x434f55504c45ull;
constexpr uint64_t kSeedWarm = 0x5741524dull;
constexpr uint64_t kSeedHot = 0x484f5454ull;

void build_ring_tables(uint32_t depth, uint32_t fanout, uint32_t spike_cap, std::vector<uint32_t>& off, std::vector<uint16_t>& nn) {
    const uint32_t m = depth > 1 ? depth - 1 : 1;
    off.assign(m, 0);
    nn.assign(m, 0);
    uint64_t cur = 0;
    for (uint32_t r = 0; r < m; ++r) {
        const uint32_t n = fanout > r ? ((fanout - 1u - r) / m + 1u) : 0u;
        nn[r] = uint16_t(n);
        off[r] = uint32_t(cur);
        cur += uint64_t(spike_cap) * uint64_t(n);
        if (cur > 0xffffffffull) throw std::runtime_error("ring offset exceeds 32-bit capacity; lower --warm/--hot/--fanout");
    }
}

template <class T>
T* kbind(bool g, HumanGpu* gp, T* host) {
    if (!g) return host;
    return reinterpret_cast<T*>(gp->dev(host));
}

}

float qif_eta(float r0_hz, float delta, float tau_ms) {
    float rms = std::max(1.0e-6f, r0_hz * 0.001f);
    float x = kPi * tau_ms * rms;
    x = x * x;
    return x - delta * delta / (4.0f * std::max(x, 1.0e-12f));
}

float qif_rate(float eta, float delta, float tau_ms, float drive) {
    float a = eta + drive;
    float x = 0.5f * (a + std::sqrt(a * a + delta * delta));
    if (x <= 0.0f) return 0.0f;
    float r = 1000.0f * std::sqrt(x) / (kPi * tau_ms);
    return clampf(r, 0.0f, 500.0f);
}

void mpr_step(float& v, float& r, float drive, float eta, float delta, float tau_ms, float dt_ms) {
    hb::hb_mpr_step(v, r, drive, eta, delta, tau_ms, dt_ms);
}

const TypeParam& type_param(uint32_t t) {
    static const std::array<TypeParam, kTypeCount> table = []() {
        std::array<TypeParam, kTypeCount> a{};
        const float r0[kTypeCount] = {2.0f, 3.0f, 3.0f, 2.2f, 1.4f, 3.0f, 0.7f, 2.0f, 2.0f, 3.0f, 4.0f, 2.0f};
        const float tau[kTypeCount] = {100.0f, 100.0f, 80.0f, 100.0f, 110.0f, 100.0f, 120.0f, 120.0f, 100.0f, 100.0f, 80.0f, 100.0f};
        for (uint32_t i = 0; i < kTypeCount; ++i) {
            a[i].r0 = r0[i];
            a[i].delta = 0.5f;
            a[i].tau = tau[i];
            a[i].adap_b = type_excitatory(i) ? 0.8f : 0.2f;
            a[i].tau_adap = 150.0f;
            a[i].tau_syn = type_excitatory(i) ? 5.0f : 10.0f;
            a[i].eta = qif_eta(a[i].r0, a[i].delta, a[i].tau);
        }
        return a;
    }();
    return table[t < kTypeCount ? t : kTypeCount - 1];
}

HumanBrain::HumanBrain() = default;
HumanBrain::~HumanBrain() = default;

void HumanBrain::initialize(const Config& cfg) {
    config = cfg;
    validate_config(config);
    if (!is_tiered(config)) throw std::runtime_error("HumanBrain requires tiered mode");
    plan = compute_tier_plan(config);
    MemoryPlan mp = tiered_memory_plan(config, plan);
    if (mp.total_bytes > mp.budget_bytes) {
        throw std::runtime_error("tiered plan needs " + std::to_string(double(mp.total_bytes) / double(kGiB)) +
                                 " GiB, device budget is " + std::to_string(double(mp.budget_bytes) / double(kGiB)) +
                                 " GiB; raise --vram-gb or lower --warm/--hot/--modules");
    }
    Rng rng(config.seed ^ 0x4152454e41ull);
    arena.init(config.seed);
    arena.configure_default_world(rng);
    for (uint32_t t = 0; t < kTypeCount; ++t) {
        warm_elig[t] = 1000;
        hot_elig[t] = 1000;
    }
    warm_elig[uint32_t(CellClass::CerebellarGranule)] = 50;
    hot_elig[uint32_t(CellClass::CerebellarGranule)] = 0;
    hot_elig[uint32_t(CellClass::Generic)] = 500;
    hot_elig[uint32_t(CellClass::HippGranule)] = 700;
    build_census();
    build_coupling();
    const size_t edges = size_t(modules) * plan.degree;
    couple_e.assign(edges, 0.0f);
    couple_act.assign(modules, 0.0f);
    couple_row.assign(modules, 0.0f);
    for (uint32_t m = 0; m < modules; ++m) {
        float sum = 0.0f;
        for (uint32_t d = 0; d < plan.degree; ++d) sum += couple_w[size_t(m) * plan.degree + d];
        couple_row[m] = sum;
    }
    e_ctr.assign(8, 0);
    build_tiers();
    const size_t P = size_t(populations);
    const size_t M = size_t(modules);
    c_v.assign(P, 0.0f);
    c_r.assign(P, 0.0f);
    c_w.assign(P, 0.0f);
    c_s.assign(P, 0.0f);
    c_iext.assign(P, 0.0f);
    c_rlp.assign(P, 0.0f);
    c_rsrc.assign(P, 0.0f);
    w_acc.assign(P, 0);
    h_acc.assign(P, 0);
    proj_e.assign(size_t(populations), 0.0f);
    proj_i.assign(size_t(populations), 0.0f);
    mod_chem.assign(M, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    for (size_t m = 0; m < M; ++m) mod_chem[m][size_t(Chemical::Serotonin)] = 0.4f;
    mod_sal.assign(M, 0.0f);
    mod_sal_tmp.assign(M, 0.0f);
    part_buf.assign(size_t(hb::kMaxBlocks) * hb::kPartialStride, 0.0f);
    cpart_buf.assign(size_t(hb::kMaxBlocks) * hb::kPartialStride, 0.0f);
    stats_buf.assign(size_t(hb::kStats), 0.0f);
    chem_stats.assign(8, 0.0f);
    motor_out.assign(size_t(hb::kMotorCount), 0.0f);
    thal_drive.assign(size_t(reg_mod_cnt[uint32_t(Region::Thalamus)]), 0.0f);
    tp_eta.assign(kTypeCount, 0.0f);
    tp_delta.assign(kTypeCount, 0.0f);
    tp_tau.assign(kTypeCount, 0.0f);
    tp_adap.assign(kTypeCount, 0.0f);
    tp_tauadap.assign(kTypeCount, 0.0f);
    for (uint32_t t = 0; t < kTypeCount; ++t) {
        const TypeParam& tp = type_param(t);
        tp_eta[t] = tp.eta;
        tp_delta[t] = tp.delta;
        tp_tau[t] = tp.tau;
        tp_adap[t] = tp.adap_b;
        tp_tauadap[t] = tp.tau_adap;
    }
    for (size_t p = 0; p < P; ++p) {
        const TypeParam& tp = type_param(uint32_t(p % kTypeCount));
        c_r[size_t(p)] = tp.r0;
        c_v[size_t(p)] = 0.0f;
        c_rlp[size_t(p)] = tp.r0;
    }
    warm_mod_off.assign(M + 1, 0);
    for (size_t m = 0; m < M; ++m) {
        uint64_t s = 0;
        for (uint32_t t = 0; t < kTypeCount; ++t) s += warm_n[m * kTypeCount + t];
        warm_mod_off[m + 1] = warm_mod_off[m] + s;
    }
    build_warm();
    build_hot();
    if (plan.warm_cap > 0xffffffffull || plan.hot_cap > 0xffffffffull) {
        throw std::runtime_error("ring capacity exceeds 32-bit event indexing; lower --warm/--hot/--fanout");
    }
    if (config.require_cuda && !config.disable_cuda) {
        if (!cuda_compiled() || !cuda_available()) {
            throw std::runtime_error("tiered --cuda requested but this build/device has no CUDA runtime");
        }
        gpu = std::make_unique<HumanGpu>();
        std::string err;
        if (!gpu->init(*this, err)) throw std::runtime_error("tiered CUDA init failed: " + err);
        use_gpu = true;
        api = &hb::gpu_api();
    } else {
        api = &hb::cpu_api();
    }
    bind_kernels();
    metrics = HumanMetrics{};
    metrics.hunger = clampd(1.0 - double(arena.energy), 0.0, 1.0);
    next_promote_ms = config.promote_every_ms;
    arena.update_senses();
    initialized = true;
}

void HumanBrain::build_census() {
    modules = plan.modules;
    populations = plan.populations;
    const uint32_t T = kTypeCount;
    const auto rw = region_weights(config.human_atlas, config.atlas);
    std::vector<uint64_t> rweights(kRegionCount);
    for (int r = 0; r < kRegionCount; ++r) rweights[size_t(r)] = uint64_t(std::llround(rw[size_t(r)] * 1.0e9));
    std::vector<uint64_t> rc = split_total(config.neurons, rweights);
    census = HumanCensus{};
    for (int r = 0; r < kRegionCount; ++r) census.region[size_t(r)] = rc[size_t(r)];
    census.total = config.neurons;
    {
        std::array<uint64_t, kRegionCount> rn{};
        for (int r = 0; r < kRegionCount; ++r) rn[size_t(r)] = rc[size_t(r)];
        census.region_synapses = structural_synapses(rn, config.human_atlas ? config.atlas : std::string("legacy"));
        for (uint64_t v : census.region_synapses) census.synapses += v;
    }
    if (modules < uint32_t(kRegionCount)) throw std::runtime_error("module count must cover all regions");
    reg_mod_off.assign(kRegionCount + 1, 0);
    reg_mod_cnt.assign(kRegionCount, 0);
    std::vector<uint64_t> extra = split_total(uint64_t(modules - kRegionCount), rc);
    uint32_t cursor = 0;
    for (int r = 0; r < kRegionCount; ++r) {
        reg_mod_cnt[size_t(r)] = 1 + uint32_t(extra[size_t(r)]);
        reg_mod_off[size_t(r)] = cursor;
        cursor += reg_mod_cnt[size_t(r)];
    }
    reg_mod_off[kRegionCount] = cursor;
    mod_region.assign(modules, 0);
    mod_neurons.assign(modules, 0);
    pop_total.assign(size_t(populations), 0);
    for (int r = 0; r < kRegionCount; ++r) {
        const uint32_t mc = reg_mod_cnt[size_t(r)];
        std::vector<uint64_t> ones(mc, 1);
        std::vector<uint64_t> mcounts = split_total(rc[size_t(r)], ones);
        auto twa = type_weights(static_cast<Region>(r));
        std::vector<uint64_t> twv(twa.begin(), twa.end());
        for (uint32_t i = 0; i < mc; ++i) {
            uint32_t m = reg_mod_off[size_t(r)] + i;
            mod_region[m] = uint8_t(r);
            mod_neurons[m] = mcounts[i];
            std::vector<uint64_t> tc = split_total(mcounts[i], twv);
            for (uint32_t t = 0; t < T; ++t) {
                pop_total[size_t(m) * T + t] = tc[t];
                census.type[t] += tc[t];
            }
        }
    }
    uint64_t total = 0;
    for (uint64_t v : census.type) total += v;
    if (total != config.neurons) throw std::runtime_error("census type split does not sum to neuron count");
}

void HumanBrain::build_coupling() {
    static const float srcE[kTypeCount] = {1.0f, 0.0f, 1.1f, 0.95f, 0.45f, 0.0f, 0.22f, 0.0f, 0.30f, 0.85f, 0.90f, 0.60f};
    static const float srcI[kTypeCount] = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.3f, 0.0f, 0.8f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t t = 0; t < kTypeCount; ++t) {
        for (uint32_t tp = 0; tp < kTypeCount; ++tp) {
            if (type_excitatory(tp)) {
                tk[t][tp] = (type_excitatory(t) ? 430.0f : 650.0f) * srcE[tp];
            } else {
                tk[t][tp] = -(type_excitatory(t) ? 385.0f : 550.0f) * srcI[tp];
            }
        }
    }
    static const float reg_src[kRegionCount][kRegionCount] = {
        {0.86f, 0.05f, 0.02f, 0.01f, 0.01f, 0.01f, 0.04f},
        {0.45f, 0.25f, 0.01f, 0.02f, 0.02f, 0.01f, 0.24f},
        {0.62f, 0.08f, 0.22f, 0.01f, 0.01f, 0.02f, 0.04f},
        {0.40f, 0.20f, 0.01f, 0.14f, 0.02f, 0.01f, 0.22f},
        {0.04f, 0.02f, 0.00f, 0.00f, 0.80f, 0.00f, 0.14f},
        {0.35f, 0.05f, 0.08f, 0.02f, 0.00f, 0.20f, 0.30f},
        {0.22f, 0.05f, 0.00f, 0.03f, 0.10f, 0.15f, 0.45f}
    };
    static const float region_gain[kRegionCount] = {1.0f, 1.1f, 1.0f, 0.9f, 0.6f, 0.9f, 0.8f};
    const uint32_t M = modules;
    const uint32_t D = plan.degree;
    couple_src.assign(size_t(M) * D, 0);
    couple_w.assign(size_t(M) * D, 0.0f);
    Rng rng(config.seed ^ kSeedCpl);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t rt = mod_region[m];
        const uint32_t rs = reg_mod_off[rt];
        const uint32_t rc = reg_mod_cnt[rt];
        for (uint32_t d = 0; d < D; ++d) {
            uint32_t sm = rs;
            if (rng.chance(0.5f) && rc > 1) {
                int off = int(rng.below(uint32_t(std::min(rc, 9u)))) - int(std::min(rc, 9u) / 2);
                sm = uint32_t(clampi(int(m) + off, int(rs), int(rs + rc) - 1));
            } else {
                float u = rng.uniform();
                float acc = 0.0f;
                int sr = kRegionCount - 1;
                for (int r = 0; r < kRegionCount; ++r) {
                    acc += reg_src[rt][r];
                    if (u <= acc) { sr = r; break; }
                }
                sm = reg_mod_off[size_t(sr)] + rng.below(reg_mod_cnt[size_t(sr)]);
            }
            couple_src[size_t(m) * D + d] = int32_t(sm);
            couple_w[size_t(m) * D + d] = region_gain[rt] * (0.5f + rng.uniform()) / float(D);
        }
    }
}

void HumanBrain::build_tiers() {
    const uint32_t M = modules;
    const uint32_t T = kTypeCount;
    const uint64_t P = populations;
    const uint64_t B = plan.hot_block;
    warm_n.assign(size_t(P), 0);
    hot_n.assign(size_t(P), 0);
    block_pop.clear();
    block_mod.clear();
    if (plan.warm > 0) {
        std::vector<uint64_t> mw(M, 0);
        for (uint32_t m = 0; m < M; ++m) {
            uint64_t s = 0;
            for (uint32_t t = 0; t < T; ++t) s += pop_total[size_t(m) * T + t] * warm_elig[t];
            mw[m] = s;
        }
        std::vector<uint64_t> wm = split_total(plan.warm, mw);
        for (uint32_t m = 0; m < M; ++m) {
            if (wm[m] == 0) continue;
            std::vector<uint64_t> tw(T);
            for (uint32_t t = 0; t < T; ++t) tw[t] = pop_total[size_t(m) * T + t] * warm_elig[t];
            std::vector<uint64_t> tc = split_total(wm[m], tw);
            for (uint32_t t = 0; t < T; ++t) warm_n[size_t(m) * T + t] = uint32_t(tc[t]);
        }
    }
    if (plan.hot_blocks > 0) {
        std::vector<uint64_t> mw(M, 0);
        for (uint32_t m = 0; m < M; ++m) {
            uint64_t s = 0;
            for (uint32_t t = 0; t < T; ++t) {
                uint64_t pn = pop_total[size_t(m) * T + t];
                if (pn >= B) s += (pn / B) * hot_elig[t];
            }
            mw[m] = s;
        }
        std::vector<uint64_t> bm = split_total(plan.hot_blocks, mw);
        Rng rng(config.seed ^ kSeedHot);
        const uint32_t nb = uint32_t(plan.hot_blocks);
        block_pop.assign(nb, kNoIndex32);
        block_mod.assign(nb, kNoIndex32);
        uint32_t cursor = 0;
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t want = uint32_t(bm[m]);
            if (want == 0) continue;
            for (uint32_t k = 0; k < want; ++k) {
                uint64_t tw[kTypeCount]{};
                uint64_t sum = 0;
                for (uint32_t t = 0; t < T; ++t) {
                    uint32_t p = m * T + t;
                    uint64_t room = pop_total[p] > warm_n[p] ? pop_total[p] - warm_n[p] : 0;
                    uint64_t avail = hot_elig[t] > 0 ? room / B : 0;
                    if (uint64_t(hot_n[p]) / B < avail) {
                        tw[t] = pop_total[p] * hot_elig[t];
                        sum += tw[t];
                    }
                }
                if (sum == 0) break;
                uint64_t x = rng.next() % sum;
                uint32_t sel = 0;
                for (uint32_t t = 0; t < T; ++t) {
                    if (x < tw[t]) { sel = t; break; }
                    x -= tw[t];
                }
                uint32_t p = m * T + sel;
                block_pop[cursor] = p;
                block_mod[cursor] = m;
                hot_n[p] += uint32_t(B);
                ++cursor;
            }
        }
    }
    c_cnt.assign(size_t(P), 0);
    for (uint64_t p = 0; p < P; ++p) {
        uint64_t used = uint64_t(warm_n[size_t(p)]) + uint64_t(hot_n[size_t(p)]);
        if (used > pop_total[size_t(p)]) throw std::runtime_error("tier allocation exceeds population count");
        c_cnt[size_t(p)] = pop_total[size_t(p)] - used;
    }
}

void HumanBrain::rebuild_mod_hot() {
    mod_hot_off.assign(size_t(modules) + 1, 0);
    uint32_t active = 0;
    for (size_t b = 0; b < block_pop.size(); ++b) {
        if (block_pop[b] == kNoIndex32) continue;
        ++mod_hot_off[size_t(block_mod[b]) + 1];
        ++active;
    }
    std::vector<uint32_t> cur(mod_hot_off.begin(), mod_hot_off.end());
    for (size_t m = 1; m <= size_t(modules); ++m) mod_hot_off[m] += mod_hot_off[m - 1];
    mod_hot_list.assign(active, 0);
    for (size_t b = 0; b < block_pop.size(); ++b) {
        if (block_pop[b] == kNoIndex32) continue;
        mod_hot_list[cur[size_t(block_mod[b])]++] = uint32_t(b);
    }
}

void HumanBrain::build_warm() {
    const uint64_t W = plan.warm;
    const uint32_t depth = plan.warm_depth;
    w_ring_cnt.assign(size_t(depth) * size_t(depth), 0);
    w_ctr.assign(2, 0);
    w_spike_list.assign(size_t(plan.warm_spike_cap), 0);
    if (W == 0) {
        w_ring_off.assign(depth > 1 ? depth - 1 : 1, 0);
        w_ring_n.assign(depth > 1 ? depth - 1 : 1, 0);
        w_ring.assign(size_t(depth) * size_t(plan.warm_cap), hb::WarmEv{});
        return;
    }
    w_v.assign(size_t(W), -65.0f);
    w_ge.assign(size_t(W), 0.0f);
    w_gi.assign(size_t(W), 0.0f);
    w_ad.assign(size_t(W), 0.0f);
    w_pop.assign(size_t(W), 0);
    w_refr.assign(size_t(W), 0);
    Rng rng(config.seed ^ kSeedWarm);
    uint64_t cur = 0;
    for (uint32_t m = 0; m < modules; ++m) {
        for (uint32_t t = 0; t < kTypeCount; ++t) {
            uint32_t p = m * kTypeCount + t;
            uint32_t n = warm_n[p];
            for (uint32_t j = 0; j < n; ++j) {
                w_pop[size_t(cur)] = p;
                w_v[size_t(cur)] = rng.uniform(-72.0f, -62.0f);
                ++cur;
            }
        }
    }
    if (cur != W) throw std::runtime_error("warm tier assignment mismatch");
    build_ring_tables(depth, plan.warm_fanout, uint32_t(plan.warm_spike_cap), w_ring_off, w_ring_n);
    w_ring.assign(size_t(depth) * size_t(plan.warm_cap), hb::WarmEv{});
}

void HumanBrain::build_hot() {
    const uint64_t H = plan.hot;
    const uint32_t B = plan.hot_block;
    const uint32_t depth = plan.hot_depth;
    h_ring_cnt.assign(size_t(depth) * size_t(depth), 0);
    h_ctr.assign(2, 0);
    h_spike_list.assign(size_t(plan.hot_spike_cap), 0);
    l_target.clear();
    l_w.clear();
    l_tag.clear();
    h_last.clear();
    h_hist.assign(size_t(8) * size_t(plan.hot_spike_cap), 0);
    h_hist_cnt.assign(8, 0);
    l_ctr.assign(8, 0);
    if (H == 0) {
        h_ring_off.assign(depth > 1 ? depth - 1 : 1, 0);
        h_ring_n.assign(depth > 1 ? depth - 1 : 1, 0);
        h_ring.assign(size_t(depth) * size_t(plan.hot_cap), hb::HotEv{});
        mod_hot_off.assign(size_t(modules) + 1, 0);
        mod_hot_list.clear();
        active_hot = 0;
        block_pop.clear();
        block_mod.clear();
        return;
    }
    h_v.assign(size_t(H), -70.0f);
    h_w.assign(size_t(H), 0.0f);
    h_ge.assign(size_t(H), 0.0f);
    h_gn.assign(size_t(H), 0.0f);
    h_gi.assign(size_t(H), 0.0f);
    h_dep.assign(size_t(H), 1.0f);
    h_pop.assign(size_t(H), kNoIndex32);
    h_refr.assign(size_t(H), 0);
    Rng rng(config.seed ^ kSeedHot ^ 0x30544f48ull);
    uint32_t active_blocks = 0;
    for (size_t b = 0; b < block_pop.size(); ++b) {
        uint32_t p = block_pop[b];
        if (p == kNoIndex32) continue;
        ++active_blocks;
        for (uint32_t j = 0; j < B; ++j) {
            size_t i = b * size_t(B) + j;
            h_pop[i] = p;
            h_v[i] = rng.normal(-70.0f, 3.0f);
        }
    }
    active_hot = active_blocks * B;
    const uint32_t E = config.learn_slots;
    const uint64_t slots = H * uint64_t(E);
    l_target.assign(size_t(slots), kNoIndex32);
    l_w.assign(size_t(slots), 0.0f);
    l_tag.assign(size_t(slots), 0.0f);
    warm_syn_w.assign(size_t(modules) * size_t(plan.warm_fanout), 1.0f);
    hot_syn_w.assign(size_t(H) * size_t(plan.hot_fanout), 1.0f);
    mod_astro_atp.assign(size_t(modules), 1.0f);
    mod_creb.assign(size_t(modules), 0.1f);
    mod_microglia.assign(size_t(modules), 0.15f);
    couple_myelin.assign(couple_w.size(), 1.0f);
    for (uint32_t r = 0; r < kRegionCount; ++r) {
        const uint64_t hv = hash_u64(config.seed ^ 0x464150524f4aull ^ uint64_t(r) * 0x9E3779B97F4A7C15ull);
        fa_proj[r] = 0.55f + 0.90f * float((hv >> 40) & 0xFFFFFFu) / float(0xFFFFFFu);
    }
    metrics.trainable_params = uint64_t(couple_w.size()) + uint64_t(couple_myelin.size()) +
                               uint64_t(warm_syn_w.size()) + uint64_t(hot_syn_w.size()) + uint64_t(l_w.size());
    h_last.assign(size_t(H), 0);
    build_ring_tables(depth, plan.hot_fanout + E, uint32_t(plan.hot_spike_cap), h_ring_off, h_ring_n);
    h_ring.assign(size_t(depth) * size_t(plan.hot_cap), hb::HotEv{});
    rebuild_mod_hot();
}

void HumanBrain::bind_kernels() {
    const uint32_t T = kTypeCount;
    const bool g = use_gpu;
    HumanGpu* gp = gpu.get();
    auto pf = [&](const std::vector<float>& v) { return kbind(g, gp, const_cast<float*>(v.data())); };
    auto pu = [&](const std::vector<uint32_t>& v) { return kbind(g, gp, const_cast<uint32_t*>(v.data())); };
    auto pu64 = [&](const std::vector<uint64_t>& v) { return kbind(g, gp, const_cast<uint64_t*>(v.data())); };
    df.M = modules;
    df.T = T;
    df.D = plan.degree;
    df.P = populations;
    df.v = pf(c_v); df.r = pf(c_r); df.w = pf(c_w); df.s = pf(c_s); df.iext = pf(c_iext); df.rlp = pf(c_rlp);
    df.rsrc = pf(c_rsrc); df.proj_e = pf(proj_e); df.proj_i = pf(proj_i); df.mod_sal = pf(mod_sal);
    df.mod_sal_tmp = pf(mod_sal_tmp); df.motor_out = pf(motor_out);
    df.c_cnt = pu64(c_cnt); df.pop_total = pu64(pop_total); df.warm_n = pu(warm_n); df.hot_n = pu(hot_n);
    df.w_acc = pu(w_acc); df.h_acc = pu(h_acc); df.mod_neurons = pu64(mod_neurons);
    df.mod_region = kbind(g, gp, mod_region.data());
    df.reg_mod_off = pu(reg_mod_off); df.reg_mod_cnt = pu(reg_mod_cnt);
    df.couple_src = kbind(g, gp, couple_src.data()); df.couple_w = pf(couple_w);
    df.tk = kbind(g, gp, &tk[0][0]);
    df.t_eta = pf(tp_eta); df.t_delta = pf(tp_delta); df.t_tau = pf(tp_tau); df.t_adap = pf(tp_adap);
    df.t_tauadap = pf(tp_tauadap);
    dc.M = modules;
    dc.chem = kbind(g, gp, reinterpret_cast<float*>(mod_chem.data()));
    dc.reg_mod_off = df.reg_mod_off;
    dc.reg_mod_cnt = df.reg_mod_cnt;
    dc.brainstem_region = uint32_t(Region::Brainstem);
    dc.amyg_region = uint32_t(Region::AmygdalaHypothalamus);
    dw.n = plan.warm;
    dw.T = T;
    dw.fanout = plan.warm_fanout;
    dw.depth = plan.warm_depth;
    dw.max_spikes = uint32_t(plan.warm_spike_cap);
    dw.cap = uint32_t(plan.warm_cap);
    dw.D = plan.degree;
    dw.v = pf(w_v); dw.ge = pf(w_ge); dw.gi = pf(w_gi); dw.ad = pf(w_ad);
    dw.c_rlp = pf(c_rlp); dw.w_acc = pu(w_acc); dw.pop = pu(w_pop);
    dw.refr = kbind(g, gp, w_refr.data());
    dw.couple_src = df.couple_src; dw.couple_w = df.couple_w;
    dw.reg_mod_off = df.reg_mod_off; dw.reg_mod_cnt = df.reg_mod_cnt; dw.mod_region = df.mod_region;
    dw.warm_n = df.warm_n; dw.warm_mod_off = pu64(warm_mod_off);
    dw.ring = kbind(g, gp, w_ring.data()); dw.ring_cnt = pu(w_ring_cnt);
    dw.spike_list = pu(w_spike_list);
    dw.spike_count = kbind(g, gp, w_ctr.data());
    dw.overflow = dw.spike_count + 1;
    dw.ring_off = pu(w_ring_off);
    dw.ring_n = kbind(g, gp, w_ring_n.data());
    dw.partials = pf(part_buf);
    dw.syn_w = pf(warm_syn_w);
    dh.n = plan.hot;
    dh.T = T;
    dh.M = modules;
    dh.fanout = plan.hot_fanout;
    dh.proc_fanout = plan.hot_fanout;
    dh.learn_slots = config.learn_slots;
    dh.depth = plan.hot_depth;
    dh.max_spikes = uint32_t(plan.hot_spike_cap);
    dh.cap = uint32_t(plan.hot_cap);
    dh.D = plan.degree;
    dh.block = plan.hot_block;
    dh.v = pf(h_v); dh.w = pf(h_w); dh.ge = pf(h_ge); dh.gn = pf(h_gn); dh.gi = pf(h_gi); dh.dep = pf(h_dep);
    dh.c_rlp = pf(c_rlp); dh.h_acc = pu(h_acc); dh.h_pop = pu(h_pop);
    dh.refr = kbind(g, gp, h_refr.data());
    dh.block_pop = pu(block_pop); dh.block_mod = pu(block_mod);
    dh.mod_hot_off = pu(mod_hot_off); dh.mod_hot_list = pu(mod_hot_list);
    dh.couple_src = df.couple_src; dh.couple_w = df.couple_w;
    dh.reg_mod_off = df.reg_mod_off; dh.reg_mod_cnt = df.reg_mod_cnt; dh.mod_region = df.mod_region;
    dh.ring = kbind(g, gp, h_ring.data()); dh.ring_cnt = pu(h_ring_cnt);
    dh.spike_list = pu(h_spike_list);
    dh.spike_count = kbind(g, gp, h_ctr.data());
    dh.overflow = dh.spike_count + 1;
    dh.ring_off = pu(h_ring_off);
    dh.ring_n = kbind(g, gp, h_ring_n.data());
    sa.thal_drive = pf(thal_drive);
    sa.thal_off = reg_mod_off[uint32_t(Region::Thalamus)];
    sa.thal_cnt = reg_mod_cnt[uint32_t(Region::Thalamus)];
    sa.thal_type = uint32_t(CellClass::ThalamicRelay);
    sa.sensory_type = uint32_t(CellClass::SensoryRelay);
    sa.pyramidal_type = uint32_t(CellClass::Pyramidal);
    sa.neuro_type = uint32_t(CellClass::Neuromodulatory);
    sa.motor_type = uint32_t(CellClass::Motor);
    sa.amyg_region = uint32_t(Region::AmygdalaHypothalamus);
    sa.brainstem_region = uint32_t(Region::Brainstem);
    k_part = pf(part_buf);
    k_cpart = pf(cpart_buf);
    k_stats = pf(stats_buf);
    k_chem_stats = pf(chem_stats);
    k_thal = pf(thal_drive);
    k_chem = dc.chem;
    k_couple_e = pf(couple_e);
    k_couple_act = pf(couple_act);
    k_couple_row = pf(couple_row);
    k_e_ctr = pu(e_ctr);
    k_l_ctr = pu(l_ctr);
    k_l_target = pu(l_target);
    k_l_w = pf(l_w);
    k_l_tag = pf(l_tag);
    dh.l_target = k_l_target;
    dh.l_w = k_l_w;
    dh.syn_w = pf(hot_syn_w);
    dh.last_fire = kbind(g, gp, h_last.data());
    de.M = modules;
    de.T = T;
    de.D = plan.degree;
    de.w = pf(couple_w);
    de.src = kbind(g, gp, couple_src.data());
    de.e = k_couple_e;
    de.row = k_couple_row;
    de.act = k_couple_act;
    de.mod_region = df.mod_region;
    de.reg_mod_off = df.reg_mod_off;
    de.reg_mod_cnt = df.reg_mod_cnt;
    de.s = df.s;
    de.pop_total = df.pop_total;
    de.mod_neurons = df.mod_neurons;
    de.ctr = k_e_ctr;
    dg.H = plan.hot;
    dg.E = config.learn_slots;
    dg.T = T;
    dg.max_spikes = uint32_t(plan.hot_spike_cap);
    dg.hist_ticks = 8;
    dg.target = k_l_target;
    dg.w = k_l_w;
    dg.tag = k_l_tag;
    dg.h_pop = dh.h_pop;
    dg.spike_list = dh.spike_list;
    dg.spike_count = dh.spike_count;
    dg.hist = kbind(g, gp, h_hist.data());
    dg.hist_cnt = kbind(g, gp, h_hist_cnt.data());
    dg.last_fire = dh.last_fire;
    dg.ctr = k_l_ctr;
}

}
