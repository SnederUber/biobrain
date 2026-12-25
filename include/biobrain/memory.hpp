#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "config.hpp"

namespace bio {

struct MemoryLine {
    std::string name;
    std::string detail;
    uint64_t bytes;
};

struct MemoryPlan {
    std::vector<MemoryLine> lines;
    std::vector<std::string> notes;
    uint64_t total_bytes = 0;
    uint64_t budget_bytes = 44ull * 1024ull * 1024ull * 1024ull;
    uint64_t vram_bytes = 48ull * 1024ull * 1024ull * 1024ull;
    double vram_gb = 48.0;
    bool tiered = false;
};

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
constexpr uint64_t kEventRingTicks = 256;
constexpr uint64_t kEventsPerTick = 65536;

uint64_t neuron_capacity_for(const Config& cfg);
uint64_t synapse_capacity_for(const Config& cfg);
uint64_t astrocyte_count_for(const Config& cfg);
uint64_t microglia_count_for(const Config& cfg);
uint64_t oligodendrocyte_count_for(const Config& cfg);
MemoryPlan compute_memory_plan(const Config& cfg);
void print_memory_plan(const MemoryPlan& plan);

}
