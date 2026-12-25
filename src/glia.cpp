#include "biobrain/glia.hpp"

namespace bio {

void GliaSystem::initialize(uint32_t neuron_count, uint32_t voxel_count, uint64_t synapse_capacity) {
    uint32_t astro_count = neuron_count / 4u;
    if (astro_count == 0) astro_count = 1;
    uint32_t oligo_count = neuron_count / 10u;
    if (oligo_count == 0) oligo_count = 1;
    uint32_t micro_count = neuron_count / 10u;
    if (micro_count == 0) micro_count = 1;
    astrocytes.assign(astro_count, {});
    oligodendrocytes.assign(oligo_count, {});
    microglia.assign(micro_count, {});
    voxel_astro_head.assign(voxel_count, kNoIndex);
    voxel_astro_next.assign(astro_count, kNoIndex);
    astro_synapse_head.assign(astro_count, kNoIndex);
    uint64_t reverse_cap = synapse_capacity / 50ull + 1024ull;
    if (reverse_cap > 0xffffffffull) reverse_cap = 0xffffffffull;
    astro_synapse_next.assign(size_t(reverse_cap), kNoIndex);
    prune_count = 0;
    myelin_updates = 0;
    astro_updates = 0;
    for (uint32_t i = 0; i < astro_count; ++i) {
        astrocytes[i].neuron_anchor = (i * 4u) % neuron_count;
        astrocytes[i].voxel = voxel_count == 0 ? 0 : (i * 2654435761u) % voxel_count;
        astrocytes[i].plasticity_gate = 32768;
        astrocytes[i].uptake = 32768;
        if (voxel_count != 0) {
            voxel_astro_next[i] = voxel_astro_head[astrocytes[i].voxel];
            voxel_astro_head[astrocytes[i].voxel] = i;
        }
    }
    for (uint32_t i = 0; i < oligo_count; ++i) {
        oligodendrocytes[i].neuron = (i * 10u) % neuron_count;
        oligodendrocytes[i].myelin = 0;
        oligodendrocytes[i].fire_rate = 0;
    }
    for (uint32_t i = 0; i < micro_count; ++i) {
        microglia[i].neuron = (i * 10u) % neuron_count;
        microglia[i].surveillance = 65535;
        microglia[i].prune_budget = 8;
    }
}

}
