#include "human_kernels.cuh"
#include <cuda_runtime.h>

namespace bio::hb {

namespace {

cudaStream_t g_stream = nullptr;

uint32_t grid_for(uint64_t n, uint32_t per) {
    uint64_t b = (n + per - 1) / per;
    if (b < 1) b = 1;
    if (b > kMaxBlocks) b = kMaxBlocks;
    return uint32_t(b);
}

int err() {
    return int(cudaGetLastError());
}

}

void hb_gpu_set_stream(void* s) {
    g_stream = reinterpret_cast<cudaStream_t>(s);
}

int hb_gpu_clear_u32(uint32_t* p, uint32_t n) {
    k_clear_u32<<<grid_for(n, kBlockThreads), kBlockThreads, 0, g_stream>>>(p, n);
    return err();
}

int hb_gpu_clear_f32(float* p, uint32_t n) {
    k_clear_f32<<<grid_for(n, kBlockThreads), kBlockThreads, 0, g_stream>>>(p, n);
    return err();
}

int hb_gpu_field_sensory(DevField f, SensoryArgs a) {
    k_field_sensory<<<grid_for(f.P, kBlockThreads), kBlockThreads, 0, g_stream>>>(f, a);
    return err();
}

int hb_gpu_field_src(DevField f, float dt_ms, float* partials) {
    k_field_src<<<grid_for(f.P, kBlockThreads), kBlockThreads, 0, g_stream>>>(f, dt_ms, partials);
    return err();
}

int hb_gpu_field_proj(DevField f) {
    k_field_proj<<<grid_for(f.M, kBlockThreads), kBlockThreads, 0, g_stream>>>(f);
    return err();
}

int hb_gpu_field_mpr(DevField f, float dt_ms, float gain_f, float inh_f, uint32_t tick, float* partials) {
    k_field_mpr<<<grid_for(f.P, kBlockThreads), kBlockThreads, 0, g_stream>>>(f, dt_ms, gain_f, inh_f, tick, partials);
    return err();
}

int hb_gpu_field_salience(DevField f) {
    k_field_salience<<<grid_for(f.M, kBlockThreads), kBlockThreads, 0, g_stream>>>(f);
    return err();
}

int hb_gpu_stats_reduce(const float* partials, uint32_t blocks, float* out, uint32_t count, uint32_t max_slot) {
    uint32_t threads = count < 32u ? (count > 0 ? count : 1u) : 32u;
    k_stats_reduce<<<1, threads, 0, g_stream>>>(partials, blocks, out, count, max_slot);
    return err();
}

int hb_gpu_motor_decode(DevField f) {
    k_motor_decode<<<1, 10, 0, g_stream>>>(f);
    return err();
}

int hb_gpu_chem_step(DevChem c, float dt_ms, int ablate_da, int ablate_ach, float* partials) {
    k_chem_step<<<grid_for(c.M, kBlockThreads), kBlockThreads, 0, g_stream>>>(c, dt_ms, ablate_da, ablate_ach, partials);
    return err();
}

int hb_gpu_chem_release(float* chem, uint32_t m0, uint32_t mc, uint32_t chem_index, float amount) {
    if (mc == 0) return 0;
    k_chem_release<<<grid_for(mc, kBlockThreads), kBlockThreads, 0, g_stream>>>(chem, m0, mc, chem_index, amount);
    return err();
}

int hb_gpu_ring_counts(uint32_t* ring_cnt, uint32_t depth, uint32_t tick, const uint32_t* spike_count, uint32_t max_spikes) {
    const uint32_t threads = depth > 1 ? depth - 1 : 1;
    k_ring_counts<<<1, threads, 0, g_stream>>>(ring_cnt, depth, tick, spike_count, max_spikes);
    return err();
}

int hb_gpu_warm_step(DevWarm w, float dt_ms, float drive_gain, uint32_t tick) {
    k_warm_step<<<grid_for(w.n, kBlockThreads), kBlockThreads, 0, g_stream>>>(w, dt_ms, drive_gain, tick);
    return err();
}

int hb_gpu_warm_emit(DevWarm w, uint32_t tick) {
    k_warm_emit<<<grid_for(w.max_spikes, kBlockThreads), kBlockThreads, 0, g_stream>>>(w, tick);
    return err();
}

int hb_gpu_warm_deliver(DevWarm w, uint32_t tick, float syn_gain) {
    const uint64_t total = uint64_t(w.depth > 1 ? w.depth - 1 : 1) * uint64_t(w.max_spikes);
    k_warm_deliver<<<grid_for(total, kBlockThreads), kBlockThreads, 0, g_stream>>>(w, tick, syn_gain);
    return err();
}

int hb_gpu_hot_step(DevHot h, float dt_ms, float drive_gain, uint32_t tick) {
    k_hot_step<<<grid_for(h.n, kBlockThreads), kBlockThreads, 0, g_stream>>>(h, dt_ms, drive_gain, tick);
    return err();
}

int hb_gpu_hot_emit(DevHot h, uint32_t tick) {
    k_hot_emit<<<grid_for(h.max_spikes, kBlockThreads), kBlockThreads, 0, g_stream>>>(h, tick);
    return err();
}

int hb_gpu_hot_deliver(DevHot h, uint32_t tick, float syn_gain) {
    const uint64_t total = uint64_t(h.depth > 1 ? h.depth - 1 : 1) * uint64_t(h.max_spikes);
    k_hot_deliver<<<grid_for(total, kBlockThreads), kBlockThreads, 0, g_stream>>>(h, tick, syn_gain);
    return err();
}

int hb_gpu_move_block(DevHot h, DevField f, uint32_t block, uint32_t oldp, uint32_t newp, uint64_t seed) {
    k_move_block<<<1, h.block, 0, g_stream>>>(h, f, block, oldp, newp, seed);
    return err();
}

int hb_gpu_mod_act(DevEdge e) {
    k_mod_act<<<grid_for(e.M, kBlockThreads), kBlockThreads, 0, g_stream>>>(e);
    return err();
}

int hb_gpu_learn_edges(DevEdge e, float dt_ms, float da, float cap, float wlo, float whi, float elig_decay) {
    (void)dt_ms;
    k_learn_edges<<<grid_for(uint64_t(e.M) * e.D, kBlockThreads), kBlockThreads, 0, g_stream>>>(e, da, cap, wlo, whi, elig_decay);
    return err();
}

int hb_gpu_scale_rows(DevEdge e) {
    k_scale_rows<<<grid_for(e.M, kBlockThreads), kBlockThreads, 0, g_stream>>>(e);
    return err();
}

int hb_gpu_rewire_edges(DevEdge e, uint64_t seed, float prob, float w_new, float w_low) {
    k_rewire_edges<<<grid_for(e.M, kBlockThreads), kBlockThreads, 0, g_stream>>>(e, seed, prob, w_new, w_low);
    return err();
}

int hb_gpu_hot_hist(DevEngram g, uint32_t tick) {
    k_hot_hist<<<grid_for(g.max_spikes, kBlockThreads), kBlockThreads, 0, g_stream>>>(g, tick);
    return err();
}

int hb_gpu_hot_learn(DevEngram g, float da, float cap, float ltp_inc, float ltd_inc, float w_init, float w_max, uint32_t tick) {
    k_hot_learn<<<grid_for(g.max_spikes, kBlockThreads), kBlockThreads, 0, g_stream>>>(g, da, cap, ltp_inc, ltd_inc, w_init, w_max, tick);
    return err();
}

int hb_gpu_hot_consolidate(DevEngram g, float decay, float capture, int sleeping, float prune_sleep, float w_max, float w_sum_max, float prune_norm) {
    k_hot_consolidate<<<grid_for(g.H, kBlockThreads), kBlockThreads, 0, g_stream>>>(g, decay, capture, sleeping, prune_sleep, w_max, w_sum_max, prune_norm);
    return err();
}

const Api& gpu_api() {
    static const Api a = {
        &hb_gpu_clear_u32, &hb_gpu_clear_f32, &hb_gpu_field_sensory, &hb_gpu_field_src, &hb_gpu_field_proj,
        &hb_gpu_field_mpr, &hb_gpu_field_salience, &hb_gpu_stats_reduce, &hb_gpu_motor_decode, &hb_gpu_chem_step,
        &hb_gpu_chem_release, &hb_gpu_ring_counts, &hb_gpu_warm_step, &hb_gpu_warm_emit, &hb_gpu_warm_deliver,
        &hb_gpu_hot_step, &hb_gpu_hot_emit, &hb_gpu_hot_deliver, &hb_gpu_move_block,
        &hb_gpu_mod_act, &hb_gpu_learn_edges, &hb_gpu_scale_rows, &hb_gpu_rewire_edges,
        &hb_gpu_hot_hist, &hb_gpu_hot_learn, &hb_gpu_hot_consolidate
    };
    return a;
}

}
