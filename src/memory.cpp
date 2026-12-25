#include "biobrain/memory.hpp"
#include "biobrain/half.hpp"
#include "biobrain/tiers.hpp"
#include "biobrain/types.hpp"

#include <cstdio>
#include <iomanip>
#include <iostream>

namespace bio {

uint64_t neuron_capacity_for(const Config& cfg) {
    uint64_t headroom = cfg.neurons / 100;
    if (headroom < 1024) headroom = 1024;
    return uint64_t(cfg.neurons) + headroom;
}

uint64_t synapse_capacity_for(const Config& cfg) {
    if (cfg.synapse_capacity != 0) return cfg.synapse_capacity;
    return uint64_t(cfg.neurons) * 500ull;
}

uint64_t astrocyte_count_for(const Config& cfg) {
    uint64_t n = uint64_t(cfg.neurons) / 4;
    return n == 0 ? 1 : n;
}

uint64_t microglia_count_for(const Config& cfg) {
    uint64_t n = uint64_t(cfg.neurons) / 10;
    return n == 0 ? 1 : n;
}

uint64_t oligodendrocyte_count_for(const Config& cfg) {
    uint64_t n = uint64_t(cfg.neurons) / 10;
    return n == 0 ? 1 : n;
}

static uint64_t neuron_bytes(uint64_t cap) {
    uint64_t comp_floats = 15ull * 4ull * 4ull;
    uint64_t gax = 3ull * 4ull;
    uint64_t per_float = 7ull * 4ull;
    uint64_t per_u32 = 4ull * 4ull;
    uint64_t per_u8 = 7ull;
    uint64_t per_u16 = 3ull * 2ull;
    return cap * (comp_floats + gax + per_float + per_u32 + per_u8 + per_u16);
}

static uint64_t synapse_payload_bytes(uint64_t cap) {
    return cap * 32ull;
}

static uint64_t synapse_reverse_bytes(uint64_t cap, uint64_t neuron_cap) {
    return cap * 8ull + neuron_cap * 8ull + (cap / 50ull + 1024ull) * 4ull;
}

static uint64_t glia_bytes(const Config& cfg) {
    uint64_t na = astrocyte_count_for(cfg);
    uint64_t nm = microglia_count_for(cfg);
    uint64_t no = oligodendrocyte_count_for(cfg);
    uint64_t vox = uint64_t(cfg.grid) * cfg.grid * cfg.grid;
    return na * 32ull + nm * 32ull + no * 32ull + vox * 4ull + vox * 2ull + 64ull * 1024ull;
}

static uint64_t chemistry_bytes(const Config& cfg) {
    uint64_t vox = uint64_t(cfg.grid) * cfg.grid * cfg.grid;
    return vox * uint64_t(kChemCount) * 2ull * 2ull + vox * 4ull;
}

static uint64_t event_bytes(const Config& cfg) {
    uint64_t ring = kEventRingTicks * kEventsPerTick * 8ull;
    (void)cfg;
    return ring + kEventRingTicks * 16ull + uint64_t(cfg.neurons) * 16ull;
}

static uint64_t workspace_bytes(const Config& cfg) {
    bool full = cfg.neurons >= 500000 || cfg.grid >= 128;
    if (full) return 1536ull * 1024ull * 1024ull;
    return 64ull * 1024ull * 1024ull;
}

MemoryPlan compute_memory_plan(const Config& cfg) {
    if (is_tiered(cfg)) {
        TierPlan tp = compute_tier_plan(cfg);
        return tiered_memory_plan(cfg, tp);
    }
    MemoryPlan plan;
    plan.vram_gb = cfg.vram_gb;
    plan.vram_bytes = uint64_t(cfg.vram_gb * double(kGiB));
    plan.budget_bytes = usable_vram_bytes(cfg);
    uint64_t ncap = neuron_capacity_for(cfg);
    uint64_t scap = synapse_capacity_for(cfg);
    uint64_t initial = uint64_t(cfg.neurons) * cfg.initial_syn_per_neuron;
    auto add = [&](const std::string& name, const std::string& detail, uint64_t bytes) {
        plan.lines.push_back({name, detail, bytes});
        plan.total_bytes += bytes;
    };
    add("neurons", "states, HH gates/params, synapses gating, adaptive step fields", neuron_bytes(ncap));
    add("synapse payload", std::to_string(scap) + " slots x 32 B (init " + std::to_string(initial) + ")", synapse_payload_bytes(scap));
    add("glia + reverse index", "out/in chains + glia states + voxel->astro map", synapse_reverse_bytes(scap, ncap) + glia_bytes(cfg));
    add("chemistry grid", std::to_string(cfg.grid) + "^3 x 6 chemicals, fp16 double buffer", chemistry_bytes(cfg));
    add("spike queue", "event ring + per-neuron spike bookkeeping", event_bytes(cfg));
    add("CUDA workspace", "Hines scratch, structural plasticity, diffusion staging", workspace_bytes(cfg));
    plan.total_bytes = 0;
    for (auto& l : plan.lines) plan.total_bytes += l.bytes;
    return plan;
}

void print_memory_plan(const MemoryPlan& plan) {
    std::cout << "Memory plan (target <= " << std::fixed << std::setprecision(1)
              << double(plan.budget_bytes) / double(kGiB) << " GiB, device " << plan.vram_gb << " GiB, "
              << (plan.tiered ? "tiered human-scale" : "explicit") << ")\n";
    std::cout << std::left << std::setw(28) << "region" << std::right << std::setw(12) << "GiB" << "  detail\n";
    for (const auto& l : plan.lines) {
        double gib = double(l.bytes) / double(kGiB);
        std::cout << std::left << std::setw(28) << l.name
                  << std::right << std::setw(12) << std::fixed << std::setprecision(3) << gib
                  << "  " << l.detail << "\n";
    }
    std::cout << std::string(70, '-') << "\n";
    std::cout << std::left << std::setw(28) << "total"
              << std::right << std::setw(12) << std::fixed << std::setprecision(3) << (double(plan.total_bytes) / double(kGiB))
              << "  budget " << std::fixed << std::setprecision(3) << (double(plan.budget_bytes) / double(kGiB)) << " GiB, "
              << (plan.total_bytes <= plan.budget_bytes ? "PASS" : "FAIL") << "\n";
    double headroom = (double(plan.vram_bytes) - double(plan.total_bytes)) / double(kGiB);
    std::cout << std::left << std::setw(28) << "device headroom" << std::right << std::setw(12)
              << std::fixed << std::setprecision(3) << headroom << "  GiB free of " << plan.vram_gb << " GiB\n";
    for (const auto& n : plan.notes) std::cout << n << "\n";
}

}
