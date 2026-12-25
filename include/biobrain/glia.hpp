#pragma once

#include <cstdint>
#include <vector>
#include "biobrain/storage.hpp"

namespace bio {

struct AstrocyteState {
    uint32_t voxel = 0;
    uint16_t ca = 0;
    uint16_t glutamate = 0;
    uint16_t plasticity_gate = 0;
    uint16_t uptake = 0;
    uint32_t synapse_anchor = kNoIndex;
    uint32_t neuron_anchor = 0;
    uint32_t last_active_tick = 0;
    uint8_t active = 0;
    uint8_t region = 0;
    uint16_t reserved = 0;
};

struct OligodendrocyteState {
    uint32_t neuron = 0;
    uint16_t myelin = 0;
    uint16_t fire_rate = 0;
    uint32_t last_tick = 0;
    uint16_t internode_count = 0;
    uint16_t reserved = 0;
};

struct MicrogliaState {
    uint32_t neuron = 0;
    uint32_t synapse_cursor = kNoIndex;
    uint16_t cytokine = 0;
    uint16_t surveillance = 0;
    uint32_t last_prune_tick = 0;
    uint16_t prune_budget = 0;
    uint16_t reserved = 0;
};

class GliaSystem {
public:
    std::vector<AstrocyteState> astrocytes;
    std::vector<OligodendrocyteState> oligodendrocytes;
    std::vector<MicrogliaState> microglia;
    std::vector<uint32_t> voxel_astro_head;
    std::vector<uint32_t> voxel_astro_next;
    std::vector<uint32_t> astro_synapse_head;
    std::vector<uint32_t> astro_synapse_next;
    uint64_t prune_count = 0;
    uint64_t myelin_updates = 0;
    uint64_t astro_updates = 0;

    void initialize(uint32_t neuron_count, uint32_t voxel_count, uint64_t synapse_capacity);
};

}
