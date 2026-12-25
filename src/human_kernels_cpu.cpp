#include "../cuda/human_kernels.cuh"

namespace bio::hb {

namespace {

uint32_t grid_for(uint64_t n, uint32_t per) {
    uint64_t b = (n + per - 1) / per;
    if (b < 1) b = 1;
    if (b > kMaxBlocks) b = kMaxBlocks;
    return uint32_t(b);
}

}

int hb_cpu_clear_u32(uint32_t* p, uint32_t n) {
    emu_launch(grid_for(n, kBlockThreads), kBlockThreads, k_clear_u32, p, n);
    return 0;
}

int hb_cpu_clear_f32(float* p, uint32_t n) {
    emu_launch(grid_for(n, kBlockThreads), kBlockThreads, k_clear_f32, p, n);
    return 0;
}

int hb_cpu_field_sensory(DevField f, SensoryArgs a) {
    emu_launch(grid_for(f.P, kBlockThreads), kBlockThreads, k_field_sensory, f, a);
    return 0;
}

int hb_cpu_field_src(DevField f, float dt_ms, float* partials) {
    emu_launch(grid_for(f.P, kBlockThreads), kBlockThreads, k_field_src, f, dt_ms, partials);
    return 0;
}

int hb_cpu_field_proj(DevField f) {
    emu_launch(grid_for(f.M, kBlockThreads), kBlockThreads, k_field_proj, f);
    return 0;
}

int hb_cpu_field_mpr(DevField f, float dt_ms, float gain_f, float inh_f, uint32_t tick, float* partials) {
    emu_launch(grid_for(f.P, kBlockThreads), kBlockThreads, k_field_mpr, f, dt_ms, gain_f, inh_f, tick, partials);
    return 0;
}

int hb_cpu_field_salience(DevField f) {
    emu_launch(grid_for(f.M, kBlockThreads), kBlockThreads, k_field_salience, f);
    return 0;
}

int hb_cpu_stats_reduce(const float* partials, uint32_t blocks, float* out, uint32_t count, uint32_t max_slot) {
    emu_launch(1, 32, k_stats_reduce, partials, blocks, out, count, max_slot);
    return 0;
}

int hb_cpu_motor_decode(DevField f) {
    emu_launch(1, 10, k_motor_decode, f);
    return 0;
}

int hb_cpu_chem_step(DevChem c, float dt_ms, int ablate_da, int ablate_ach, float* partials) {
    emu_launch(grid_for(c.M, kBlockThreads), kBlockThreads, k_chem_step, c, dt_ms, ablate_da, ablate_ach, partials);
    return 0;
}

int hb_cpu_ring_counts(uint32_t* ring_cnt, uint32_t depth, uint32_t tick, const uint32_t* spike_count, uint32_t max_spikes) {
    emu_launch(1, depth > 1 ? depth - 1 : 1, k_ring_counts, ring_cnt, depth, tick, spike_count, max_spikes);
    return 0;
}

int hb_cpu_warm_step(DevWarm w, float dt_ms, float drive_gain, uint32_t tick) {
    emu_launch(grid_for(w.n, kBlockThreads), kBlockThreads, k_warm_step, w, dt_ms, drive_gain, tick);
    return 0;
}

int hb_cpu_warm_emit(DevWarm w, uint32_t tick) {
    emu_launch(grid_for(w.max_spikes, kBlockThreads), kBlockThreads, k_warm_emit, w, tick);
    return 0;
}

int hb_cpu_warm_deliver(DevWarm w, uint32_t tick, float syn_gain) {
    const uint64_t total = uint64_t(w.depth > 1 ? w.depth - 1 : 1) * uint64_t(w.max_spikes);
    emu_launch(grid_for(total, kBlockThreads), kBlockThreads, k_warm_deliver, w, tick, syn_gain);
    return 0;
}

int hb_cpu_hot_step(DevHot h, float dt_ms, float drive_gain, uint32_t tick) {
    emu_launch(grid_for(h.n, kBlockThreads), kBlockThreads, k_hot_step, h, dt_ms, drive_gain, tick);
    return 0;
}

int hb_cpu_hot_emit(DevHot h, uint32_t tick) {
    emu_launch(grid_for(h.max_spikes, kBlockThreads), kBlockThreads, k_hot_emit, h, tick);
    return 0;
}

int hb_cpu_hot_deliver(DevHot h, uint32_t tick, float syn_gain) {
    const uint64_t total = uint64_t(h.depth > 1 ? h.depth - 1 : 1) * uint64_t(h.max_spikes);
    emu_launch(grid_for(total, kBlockThreads), kBlockThreads, k_hot_deliver, h, tick, syn_gain);
    return 0;
}

int hb_cpu_move_block(DevHot h, DevField f, uint32_t block, uint32_t oldp, uint32_t newp, uint64_t seed) {
    emu_launch(1, h.block, k_move_block, h, f, block, oldp, newp, seed);
    return 0;
}

int hb_cpu_chem_release(float* chem, uint32_t m0, uint32_t mc, uint32_t chem_index, float amount) {
    emu_launch(grid_for(mc, kBlockThreads), kBlockThreads, k_chem_release, chem, m0, mc, chem_index, amount);
    return 0;
}

int hb_cpu_mod_act(DevEdge e) {
    emu_launch(grid_for(e.M, kBlockThreads), kBlockThreads, k_mod_act, e);
    return 0;
}

int hb_cpu_learn_edges(DevEdge e, float dt_ms, float da, float cap, float wlo, float whi, float elig_decay) {
    (void)dt_ms;
    emu_launch(grid_for(uint64_t(e.M) * e.D, kBlockThreads), kBlockThreads, k_learn_edges, e, da, cap, wlo, whi, elig_decay);
    return 0;
}

int hb_cpu_scale_rows(DevEdge e) {
    emu_launch(grid_for(e.M, kBlockThreads), kBlockThreads, k_scale_rows, e);
    return 0;
}

int hb_cpu_rewire_edges(DevEdge e, uint64_t seed, float prob, float w_new, float w_low) {
    emu_launch(grid_for(e.M, kBlockThreads), kBlockThreads, k_rewire_edges, e, seed, prob, w_new, w_low);
    return 0;
}

int hb_cpu_hot_hist(DevEngram g, uint32_t tick) {
    emu_launch(grid_for(g.max_spikes, kBlockThreads), kBlockThreads, k_hot_hist, g, tick);
    return 0;
}

int hb_cpu_hot_learn(DevEngram g, float da, float cap, float ltp_inc, float ltd_inc, float w_init, float w_max, uint32_t tick) {
    emu_launch(grid_for(g.max_spikes, kBlockThreads), kBlockThreads, k_hot_learn, g, da, cap, ltp_inc, ltd_inc, w_init, w_max, tick);
    return 0;
}

int hb_cpu_hot_consolidate(DevEngram g, float decay, float capture, int sleeping, float prune_sleep, float w_max, float w_sum_max, float prune_norm) {
    emu_launch(grid_for(g.H, kBlockThreads), kBlockThreads, k_hot_consolidate, g, decay, capture, sleeping, prune_sleep, w_max, w_sum_max, prune_norm);
    return 0;
}

const Api& cpu_api() {
    static const Api a = {
        &hb_cpu_clear_u32, &hb_cpu_clear_f32, &hb_cpu_field_sensory, &hb_cpu_field_src, &hb_cpu_field_proj,
        &hb_cpu_field_mpr, &hb_cpu_field_salience, &hb_cpu_stats_reduce, &hb_cpu_motor_decode, &hb_cpu_chem_step,
        &hb_cpu_chem_release, &hb_cpu_ring_counts, &hb_cpu_warm_step, &hb_cpu_warm_emit, &hb_cpu_warm_deliver,
        &hb_cpu_hot_step, &hb_cpu_hot_emit, &hb_cpu_hot_deliver, &hb_cpu_move_block,
        &hb_cpu_mod_act, &hb_cpu_learn_edges, &hb_cpu_scale_rows, &hb_cpu_rewire_edges,
        &hb_cpu_hot_hist, &hb_cpu_hot_learn, &hb_cpu_hot_consolidate
    };
    return a;
}

}
