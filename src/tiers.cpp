#include "biobrain/tiers.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace bio {

namespace {

constexpr uint64_t kMillion = 1000000ull;

}

bool type_excitatory(uint32_t t) {
    switch (static_cast<CellClass>(t)) {
        case CellClass::Interneuron:
        case CellClass::Purkinje:
        case CellClass::Msn:
            return false;
        default:
            return true;
    }
}

const char* type_name(uint32_t t) {
    static const char* names[kTypeCount] = {
        "pyramidal", "interneuron", "thalamic relay", "hipp pyramidal", "hipp granule",
        "purkinje", "cerebellar granule", "msn", "neuromodulatory", "motor",
        "sensory relay", "generic"
    };
    return t < kTypeCount ? names[t] : "unknown";
}

std::vector<double> region_weights(bool human, const std::string& atlas) {
    if (human) {
        if (atlas == "human" || atlas == "biological") {
            return {0.1895, 0.0028, 0.0004, 0.0022, 0.8020, 0.0015, 0.0016};
        }
        return {0.70, 0.012, 0.006, 0.012, 0.25, 0.008, 0.012};
    }
    return {0.55, 0.06, 0.10, 0.08, 0.12, 0.05, 0.04};
}

std::array<double, kRegionCount> synapses_per_neuron(const std::string& atlas) {
    const bool bio = atlas == "human" || atlas == "biological";
    if (bio) {
        return {7000.0, 6000.0, 9000.0, 6000.0, 350.0, 5000.0, 3000.0};
    }
    if (atlas == "legacy") {
        return {5000.0, 4000.0, 6000.0, 4000.0, 800.0, 4000.0, 2000.0};
    }
    return {7000.0, 4000.0, 6000.0, 4000.0, 300.0, 4000.0, 2000.0};
}

std::array<uint64_t, kRegionCount> structural_synapses(const std::array<uint64_t, kRegionCount>& region_neurons, const std::string& atlas) {
    const auto spn = synapses_per_neuron(atlas);
    std::array<uint64_t, kRegionCount> out{};
    __extension__ typedef unsigned __int128 u128;
    for (int r = 0; r < kRegionCount; ++r) {
        u128 v = static_cast<u128>(region_neurons[size_t(r)]) * static_cast<uint64_t>(std::llround(spn[size_t(r)]));
        if (v > ~uint64_t(0)) v = ~uint64_t(0);
        out[size_t(r)] = uint64_t(v);
    }
    return out;
}

std::array<uint64_t, kTypeCount> type_weights(Region region) {
    std::array<uint64_t, kTypeCount> w{};
    switch (region) {
        case Region::Neocortex:
            w[0] = 700000;
            w[1] = 200000;
            w[9] = 30000;
            w[10] = 40000;
            w[11] = 30000;
            break;
        case Region::Thalamus:
            w[0] = 50000;
            w[1] = 150000;
            w[2] = 800000;
            break;
        case Region::Hippocampus:
            w[1] = 100000;
            w[3] = 250000;
            w[4] = 650000;
            break;
        case Region::BasalGanglia:
            w[0] = 50000;
            w[1] = 250000;
            w[7] = 700000;
            break;
        case Region::Cerebellum:
            w[1] = 1000;
            w[5] = 2000;
            w[6] = 995000;
            w[0] = 2000;
            break;
        case Region::AmygdalaHypothalamus:
            w[0] = 750000;
            w[1] = 200000;
            w[8] = 50000;
            break;
        case Region::Brainstem:
            w[0] = 300000;
            w[1] = 150000;
            w[8] = 150000;
            w[9] = 400000;
            break;
        default:
            w[11] = kMillion;
            break;
    }
    return w;
}

uint32_t auto_modules(uint64_t neurons) {
    uint64_t want = neurons / 50000ull;
    if (want < 64ull) want = 64ull;
    if (want > (1ull << 20)) want = 1ull << 20;
    uint64_t p = 1ull;
    while ((p << 1) <= want) p <<= 1;
    return uint32_t(p);
}

double default_bw_gbs(double vram_gb) {
    if (vram_gb >= 90.0) return 1792.0;
    return vram_gb <= 48.0 ? 696.0 : 2039.0;
}

double default_tflops(double vram_gb) {
    if (vram_gb >= 90.0) return 125.0;
    return vram_gb <= 48.0 ? 37.4 : 19.5;
}

std::vector<uint64_t> split_total(uint64_t total, const std::vector<uint64_t>& weights) {
    const size_t n = weights.size();
    std::vector<uint64_t> out(n, 0);
    __extension__ typedef unsigned __int128 u128;
    u128 sumw = 0;
    for (uint64_t w : weights) sumw += w;
    if (n == 0 || sumw == 0 || total == 0) return out;
    std::vector<uint64_t> rem(n, 0);
    uint64_t assigned = 0;
    for (size_t i = 0; i < n; ++i) {
        u128 prod = static_cast<u128>(total) * weights[i];
        out[i] = uint64_t(prod / sumw);
        rem[i] = uint64_t(prod % sumw);
        assigned += out[i];
    }
    uint64_t left = total - assigned;
    if (left > 0) {
        std::vector<uint32_t> idx;
        idx.reserve(n);
        for (size_t i = 0; i < n; ++i) if (weights[i] > 0) idx.push_back(uint32_t(i));
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return rem[a] > rem[b]; });
        for (size_t k = 0; k < idx.size() && left > 0; ++k, --left) ++out[idx[k]];
    }
    return out;
}

TierPlan compute_tier_plan(const Config& cfg) {
    TierPlan tp;
    tp.tiered = true;
    tp.neurons = cfg.neurons;
    tp.modules = cfg.modules ? cfg.modules : auto_modules(cfg.neurons);
    tp.degree = cfg.degree;
    tp.types = kTypeCount;
    tp.populations = uint64_t(tp.modules) * uint64_t(tp.types);
    tp.hot_block = cfg.hot_block;
    tp.warm_depth = cfg.warm_delay;
    tp.hot_depth = cfg.hot_delay;
    tp.warm_fanout = cfg.warm_fanout;
    tp.hot_fanout = cfg.hot_fanout;
    tp.learn_slots = cfg.learn_slots;
    tp.warm_rate_hz = cfg.warm_rate_hz;
    tp.hot_rate_hz = cfg.hot_rate_hz;
    tp.mf_dt_ms = cfg.mf_dt_ms;
    tp.vram_gb = cfg.vram_gb;
    tp.usable_bytes = usable_vram_bytes(cfg);
    tp.bw_gbs = cfg.bw_gbs > 0.0 ? cfg.bw_gbs : default_bw_gbs(cfg.vram_gb);
    tp.tflops = cfg.tflops > 0.0 ? cfg.tflops : default_tflops(cfg.vram_gb);
    tp.plan_speed = cfg.plan_speed;
    {
        const auto rw = region_weights(cfg.human_atlas, cfg.atlas);
        std::vector<uint64_t> rweights(kRegionCount);
        for (int r = 0; r < kRegionCount; ++r) rweights[size_t(r)] = uint64_t(std::llround(rw[size_t(r)] * 1.0e9));
        const std::vector<uint64_t> rc = split_total(cfg.neurons, rweights);
        std::array<uint64_t, kRegionCount> rn{};
        for (int r = 0; r < kRegionCount; ++r) rn[size_t(r)] = rc[size_t(r)];
        const auto rs = structural_synapses(rn, cfg.human_atlas ? cfg.atlas : std::string("legacy"));
        tp.cortex_synapses = rs[0];
        for (uint64_t v : rs) tp.structural_synapses += v;
    }
    const uint64_t block = cfg.hot_block;
    uint64_t hot = 0;
    if (!cfg.hot_set && cfg.hot_neurons == 0) {
        double cap = 0.30 * tp.tflops * 1.0e12 / ((1000.0 / kTickMs) * kHotFlops * tp.plan_speed);
        hot = std::min<uint64_t>(kHotDefaultMax, uint64_t(std::floor(cap)));
        hot = (hot / block) * block;
    } else {
        hot = (cfg.hot_neurons / block) * block;
    }
    if (hot > cfg.neurons) hot = (cfg.neurons / block) * block;
    uint64_t warm = 0;
    if (!cfg.warm_set && cfg.warm_neurons == 0) {
        double denom = tp.plan_speed * cfg.warm_rate_hz * double(cfg.warm_fanout) * kWarmEvTraffic;
        double cap = 0.5 * tp.bw_gbs * 1.0e9 / std::max(1.0, denom);
        warm = uint64_t(std::floor(cap));
        if (warm > cfg.neurons) warm = cfg.neurons;
        if (warm > 1000) warm = (warm / 1000) * 1000;
    } else {
        warm = cfg.warm_neurons;
    }
    if (warm + hot > cfg.neurons) warm = cfg.neurons > hot ? cfg.neurons - hot : 0;
    tp.hot = hot;
    tp.warm = warm;
    tp.cold = cfg.neurons - hot - warm;
    tp.hot_blocks = block ? hot / block : 0;
    tp.warm_spike_cap = uint64_t(std::ceil(double(warm) * cfg.warm_rate_hz * 0.001));
    if (tp.warm_spike_cap < 256) tp.warm_spike_cap = 256;
    tp.warm_cap = tp.warm_spike_cap * uint64_t(cfg.warm_fanout);
    tp.hot_spike_cap = uint64_t(std::ceil(double(hot) * cfg.hot_rate_hz * 0.001));
    if (tp.hot_spike_cap < 256) tp.hot_spike_cap = 256;
    tp.hot_cap = tp.hot_spike_cap * uint64_t(cfg.hot_fanout + cfg.learn_slots);

    const uint64_t M = tp.modules;
    const uint64_t D = tp.degree;
    const uint64_t P = tp.populations;
    tp.cold_bytes = P * kPopBytes + (M * D * 8ull + kTypeCount * kTypeCount * 4ull) + M * 40ull +
                    (M * D * 4ull + M * 8ull + 64ull);
    tp.warm_bytes = tp.warm * kWarmStateBytes + uint64_t(tp.warm_depth) * tp.warm_cap * kWarmEvBytes + (M + 1ull) * 8ull;
    tp.hot_bytes = tp.hot * kHotStateBytes + uint64_t(tp.hot_depth) * tp.hot_cap * kHotEvBytes +
                   tp.hot_blocks * 12ull + (M + 1ull) * 4ull +
                   (tp.hot * uint64_t(cfg.learn_slots) * 12ull + tp.hot * 4ull + 8ull * tp.hot_spike_cap * 4ull + 64ull);
    tp.reserve_bytes = std::max<uint64_t>(512ull * 1024ull * 1024ull, tp.usable_bytes / 50ull);

    tp.warm_events_s = double(tp.warm) * cfg.warm_rate_hz * double(cfg.warm_fanout);
    tp.warm_traffic_gbs = tp.warm_events_s * kWarmEvTraffic / 1.0e9;
    double hot_flops_s = double(tp.hot) * (1000.0 / kTickMs) * kHotFlops * 1.15;
    double cold_per_step = 2.0 * (double(M) * kTypeCount * kTypeCount + double(M) * kTypeCount * D) +
                           90.0 * double(P);
    double cold_flops_s = cold_per_step * (1000.0 / cfg.mf_dt_ms);
    tp.hot_tflops = hot_flops_s / 1.0e12;
    tp.cold_tflops = cold_flops_s / 1.0e12;
    tp.warm_tflops = tp.warm_events_s * 45.0 / 1.0e12;
    tp.warm_realtime = tp.warm_traffic_gbs > 0.0 ? (0.5 * tp.bw_gbs) / tp.warm_traffic_gbs : 1.0e9;
    double compute_tf = tp.hot_tflops + tp.cold_tflops + tp.warm_tflops;
    tp.compute_realtime = compute_tf > 0.0 ? (0.5 * tp.tflops) / compute_tf : 1.0e9;
    tp.projected_realtime = std::min(tp.warm_realtime, tp.compute_realtime);
    return tp;
}

MemoryPlan tiered_memory_plan(const Config& cfg, const TierPlan& tp) {
    MemoryPlan plan;
    plan.tiered = true;
    plan.vram_gb = cfg.vram_gb;
    plan.vram_bytes = uint64_t(std::llround(cfg.vram_gb * double(kGiB)));
    plan.budget_bytes = tp.usable_bytes;
    auto add = [&](const std::string& name, const std::string& detail, uint64_t bytes) {
        plan.lines.push_back({name, detail, bytes});
        plan.total_bytes += bytes;
    };
    const uint64_t M = tp.modules;
    const uint64_t P = tp.populations;
    add("cold populations", std::to_string(P) + " pops x 68 B: " + std::to_string(tp.cold) +
        " neurons as QIF mean-field, exact integer counts per population",
        P * kPopBytes);
    add("cold coupling", std::to_string(M) + " modules x " + std::to_string(tp.degree) +
        " in-edges x 8 B + 12x12 type kernel",
        M * tp.degree * 8ull + kTypeCount * kTypeCount * 4ull);
    add("module state + chemistry", std::to_string(M) + " modules: 6 chemicals f32, salience, region, gains", M * 40ull);
    add("cold learning", std::to_string(M) + " x " + std::to_string(tp.degree) +
        " edge eligibility traces f32 + module activity + row targets", M * tp.degree * 4ull + M * 8ull + 64ull);
    add("warm spiking neurons", std::to_string(tp.warm) + " LIF neurons x 24 B, procedural connectome (0 B synapses)",
        tp.warm * kWarmStateBytes);
    add("warm event ring", std::to_string(tp.warm_depth) + " x " + std::to_string(tp.warm_cap) + " events x 8 B",
        uint64_t(tp.warm_depth) * tp.warm_cap * kWarmEvBytes);
    add("warm maps", "module warm offsets", (M + 1ull) * 8ull);
    add("hot detailed neurons", std::to_string(tp.hot) + " AdEx conductance+STP neurons x 32 B, procedural synapses",
        tp.hot * kHotStateBytes);
    add("hot event ring", std::to_string(tp.hot_depth) + " x " + std::to_string(tp.hot_cap) + " events x 12 B",
        uint64_t(tp.hot_depth) * tp.hot_cap * kHotEvBytes);
    add("hot block map", std::to_string(tp.hot_blocks) + " blocks x " + std::to_string(tp.hot_block) + " neurons",
        tp.hot_blocks * 12ull + (M + 1ull) * 4ull);
    add("hot learned engram", std::to_string(tp.hot) + " neurons x " + std::to_string(tp.learn_slots) +
        " spike-timing slots x 12 B + last-fire + spike history",
        tp.hot * uint64_t(tp.learn_slots) * 12ull + tp.hot * 4ull + 8ull * tp.hot_spike_cap * 4ull + 64ull);
    add("runtime reserve", "CUDA context, fragmentation slack, staging", tp.reserve_bytes);

    std::ostringstream s;
    s << std::fixed << std::setprecision(4);
    s << "tier census: detailed=" << tp.hot << " spiking=" << tp.warm << " mean-field=" << tp.cold
      << " total=" << tp.neurons << " (exact integer partition)";
    plan.notes.push_back(s.str());
    s.str("");
    s.clear();
    s << "device model: " << std::setprecision(1) << tp.bw_gbs << " GB/s, " << tp.tflops << " TFLOP/s FP32, plan target "
      << tp.plan_speed << "x realtime";
    plan.notes.push_back(s.str());
    s.str("");
    s.clear();
    s << "synapse census: " << std::setprecision(1) << double(tp.structural_synapses) / 1.0e12 << "T structural synapses ("
      << double(tp.cortex_synapses) / 1.0e12 << "T in cortex), stored procedurally + learned; "
      << (tp.structural_synapses >= 500000000000000ull ? ">= 500T PASS" : "< 500T");
    plan.notes.push_back(s.str());
    s.str("");
    s.clear();
    s << "warm tier: " << std::setprecision(2) << tp.warm_events_s / 1.0e9 << "e9 events/sim-s, traffic "
      << tp.warm_traffic_gbs << " GB/s -> " << tp.warm_realtime << "x";
    plan.notes.push_back(s.str());
    s.str("");
    s.clear();
    s << "compute: hot " << tp.hot_tflops << " + cold " << tp.cold_tflops << " + warm " << tp.warm_tflops
      << " TFLOP/s -> " << tp.compute_realtime << "x";
    plan.notes.push_back(s.str());
    s.str("");
    s.clear();
    s << "projected realtime factor: " << std::setprecision(2) << tp.projected_realtime << "x (target "
      << tp.plan_speed << "x) " << (tp.projected_realtime + 1e-9 >= tp.plan_speed ? "PASS" : "FAIL");
    plan.notes.push_back(s.str());
    return plan;
}

}
