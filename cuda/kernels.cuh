#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "biobrain/hh.hpp"

namespace bio::cuda {

constexpr uint32_t kRingTicks = 128;
constexpr uint32_t kEventsPerTick = 65536;
constexpr uint32_t kNoIndex32 = 0xffffffffu;
constexpr int kGroupCount = static_cast<int>(GroupId::Count);

struct DevNeurons {
    int n = 0;
    float *v = nullptr, *m = nullptr, *h = nullptr, *ngate = nullptr, *cgate = nullptr;
    float *g_ampa = nullptr, *g_nmda = nullptr, *g_gaba = nullptr, *g_gabab = nullptr;
    float *gna = nullptr, *gk = nullptr, *gca = nullptr, *gkca = nullptr, *gl = nullptr, *cm = nullptr, *gax = nullptr;
    float *i_ext = nullptr, *ca_conc = nullptr, *last_spike_ms = nullptr, *post_trace = nullptr, *rate_lp = nullptr;
    float *myelin = nullptr, *el_mem = nullptr;
    uint32_t *voxel = nullptr, *out_head = nullptr, *in_head = nullptr;
    int32_t *last_spike_tick = nullptr;
    uint8_t *group = nullptr, *flags = nullptr, *spiked = nullptr;
    uint16_t *axon_delay_ticks = nullptr, *init_delay_ticks = nullptr;
};

struct DevSynapses {
    uint64_t capacity = 0;
    uint64_t next_fresh = 0;
    uint32_t *pre = nullptr, *post = nullptr, *next_out = nullptr, *next_in = nullptr;
    uint16_t *w = nullptr, *w_nmda = nullptr, *delay = nullptr, *tag = nullptr, *trace_pre = nullptr, *trace_post = nullptr;
    uint16_t *usage = nullptr, *astro = nullptr, *birth = nullptr, *flags = nullptr, *myelin = nullptr, *reserved = nullptr;
};

struct DevChem {
    int grid = 0;
    uint32_t voxels = 0;
    uint16_t *cur = nullptr, *nxt = nullptr;
    float *accum = nullptr;
    float diff[6]{};
    float tau[6]{};
};

struct DevGlia {
    uint32_t n_astro = 0, n_oligo = 0, n_micro = 0;
    uint32_t *astro_voxel = nullptr, *astro_neuron = nullptr;
    uint16_t *astro_ca = nullptr, *astro_gate = nullptr;
    uint32_t *oligo_neuron = nullptr;
    uint16_t *oligo_myelin = nullptr;
    uint32_t *micro_neuron = nullptr;
    uint32_t *prune_count = nullptr;
};

struct DevGroups {
    int32_t *start = nullptr;
    int32_t *count = nullptr;
    float *current = nullptr;
    float *rate = nullptr;
    float *activity = nullptr;
};

struct DevRing {
    uint32_t *events = nullptr;
    uint32_t *counts = nullptr;
    uint32_t *overflow = nullptr;
    uint32_t *spikes_tick = nullptr;
};

cudaError_t upload_gate_tables(const GateTable& fine, const GateTable& coarse);

cudaError_t launch_decay_synaptic(DevNeurons d, float dt_ms, cudaStream_t stream);
cudaError_t launch_deliver_bucket(DevNeurons d, DevSynapses s, DevRing ring, uint32_t tick, cudaStream_t stream);
cudaError_t launch_apply_inputs(DevNeurons d, const float* group_current, const float* place_px, const float* place_py,
                                const float* place_mem, float px, float py, float need, int want_recall,
                                cudaStream_t stream);
cudaError_t launch_integrate(DevNeurons d, float dt_ms, int sleeping, uint32_t tick, cudaStream_t stream);
cudaError_t launch_emit_spikes(DevNeurons d, DevSynapses s, DevChem chem, DevRing ring, DevGroups groups,
                               uint32_t tick, float dose_scale, cudaStream_t stream);
cudaError_t launch_chem_diffuse(DevChem chem, float dt_ms, int clear_adenosine, cudaStream_t stream);
cudaError_t launch_chem_release_range(DevNeurons d, DevChem chem, uint32_t begin, uint32_t end, int chem_index, float amount, cudaStream_t stream);
cudaError_t launch_encode_place(DevNeurons d, float* place_px, float* place_py, float* place_mem, float fx, float fy, float lr, cudaStream_t stream);
cudaError_t launch_group_reduce(DevNeurons d, DevGroups groups, cudaStream_t stream);
cudaError_t launch_goal_estimate(DevNeurons d, DevGroups groups, const float* place_px, const float* place_py,
                                 float* spatial_state, float px, float py, int want_recall, float need, float dt_ms, cudaStream_t stream);
cudaError_t launch_chem_stats(DevNeurons d, DevChem chem, float* stats, cudaStream_t stream);
cudaError_t launch_plasticity(DevNeurons d, DevSynapses s, DevChem chem, DevGlia glia, uint32_t tick, float dt_ms, int ablate, cudaStream_t stream);
cudaError_t launch_striatal_learning(DevNeurons d, DevSynapses s, DevChem chem, uint32_t tick, float dt_ms, int ablate, cudaStream_t stream);
cudaError_t launch_glia_astro(DevNeurons d, DevChem chem, DevGlia glia, uint32_t tick, cudaStream_t stream);
cudaError_t launch_glia_oligo(DevNeurons d, DevGlia glia, uint32_t tick, cudaStream_t stream);
cudaError_t launch_microglia_prune(DevNeurons d, DevSynapses s, DevGlia glia, uint32_t tick, cudaStream_t stream);

}
