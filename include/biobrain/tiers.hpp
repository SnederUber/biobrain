#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include "biobrain/config.hpp"
#include "biobrain/memory.hpp"
#include "biobrain/types.hpp"

namespace bio {

constexpr uint32_t kTypeCount = 12;
constexpr double kTickMs = 0.5;
constexpr uint64_t kWarmStateBytes = 24;
constexpr uint64_t kHotStateBytes = 32;
constexpr uint64_t kWarmEvBytes = 8;
constexpr uint64_t kHotEvBytes = 12;
constexpr uint64_t kPopBytes = 68;
constexpr double kWarmEvTraffic = 24.0;
constexpr double kHotFlops = 55.0;
constexpr uint64_t kHotDefaultMax = 16000000ull;
constexpr uint32_t kNoIndex32 = 0xffffffffu;

struct TierPlan {
    bool tiered = false;
    uint64_t neurons = 0;
    uint64_t hot = 0;
    uint64_t warm = 0;
    uint64_t cold = 0;
    uint32_t modules = 0;
    uint32_t degree = 0;
    uint32_t types = kTypeCount;
    uint64_t populations = 0;
    uint32_t hot_block = 256;
    uint64_t hot_blocks = 0;
    uint32_t warm_depth = 8;
    uint32_t hot_depth = 8;
    uint64_t warm_spike_cap = 0;
    uint64_t hot_spike_cap = 0;
    uint64_t warm_cap = 0;
    uint64_t hot_cap = 0;
    uint32_t warm_fanout = 64;
    uint32_t hot_fanout = 32;
    uint32_t learn_slots = 8;
    double warm_rate_hz = 2.0;
    double hot_rate_hz = 2.0;
    double mf_dt_ms = 2.0;
    double vram_gb = 48.0;
    uint64_t usable_bytes = 0;
    double bw_gbs = 0.0;
    double tflops = 0.0;
    double plan_speed = 2.0;
    double warm_events_s = 0.0;
    double warm_traffic_gbs = 0.0;
    double hot_tflops = 0.0;
    double cold_tflops = 0.0;
    double warm_tflops = 0.0;
    double warm_realtime = 0.0;
    double compute_realtime = 0.0;
    double projected_realtime = 0.0;
    uint64_t structural_synapses = 0;
    uint64_t cortex_synapses = 0;
    uint64_t cold_bytes = 0;
    uint64_t warm_bytes = 0;
    uint64_t hot_bytes = 0;
    uint64_t reserve_bytes = 0;
};

uint32_t auto_modules(uint64_t neurons);
double default_bw_gbs(double vram_gb);
double default_tflops(double vram_gb);
TierPlan compute_tier_plan(const Config& cfg);
MemoryPlan tiered_memory_plan(const Config& cfg, const TierPlan& tp);

std::vector<uint64_t> split_total(uint64_t total, const std::vector<uint64_t>& weights);
std::vector<double> region_weights(bool human, const std::string& atlas = "cortex");
std::array<double, kRegionCount> synapses_per_neuron(const std::string& atlas);
std::array<uint64_t, kRegionCount> structural_synapses(const std::array<uint64_t, kRegionCount>& region_neurons, const std::string& atlas);
std::array<uint64_t, kTypeCount> type_weights(Region region);
bool type_excitatory(uint32_t t);
const char* type_name(uint32_t t);

}
