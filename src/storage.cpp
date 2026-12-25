#include "biobrain/storage.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bio {

void NeuronState::allocate(int capacity) {
    cap = capacity;
    n = 0;
    size_t c4n = size_t(cap) * 4u;
    size_t c3n = size_t(cap) * 3u;
    auto f4 = [&](std::vector<float>& x) { x.assign(c4n, 0.0f); };
    f4(v); f4(m); f4(h); f4(ngate); f4(cgate);
    f4(g_ampa); f4(g_nmda); f4(g_gaba); f4(g_gabab);
    f4(gna); f4(gk); f4(gca); f4(gkca); f4(gl); f4(cm);
    gax.assign(c3n, 0.0f);
    auto fn = [&](std::vector<float>& x, float val) { x.assign(size_t(cap), val); };
    fn(i_ext, 0.0f); fn(ca_conc, 0.0f); fn(last_spike_ms, -1000.0f); fn(post_trace, 0.0f);
    fn(rate_lp, 0.0f); fn(myelin, 0.0f); fn(el_mem, -65.0f);
    voxel.assign(size_t(cap), 0);
    last_spike_tick.assign(size_t(cap), -1000000);
    out_head.assign(size_t(cap), kNoIndex);
    in_head.assign(size_t(cap), kNoIndex);
    region.assign(size_t(cap), 0);
    layer.assign(size_t(cap), 0);
    cell_class.assign(size_t(cap), uint8_t(CellClass::Generic));
    group.assign(size_t(cap), 0);
    flags.assign(size_t(cap), 0);
    newborn.assign(size_t(cap), 0);
    spiked.assign(size_t(cap), 0);
    column.assign(size_t(cap), 0);
    axon_delay_ticks.assign(size_t(cap), 4);
    init_delay_ticks.assign(size_t(cap), 4);
}

void NeuronState::reset_neuron(int i) {
    size_t base = size_t(i) * 4u;
    for (int c = 0; c < 4; ++c) {
        v[base + c] = el_mem[i];
        m[base + c] = 0.05f;
        h[base + c] = 0.6f;
        ngate[base + c] = 0.32f;
        cgate[base + c] = 0.01f;
        g_ampa[base + c] = 0.0f;
        g_nmda[base + c] = 0.0f;
        g_gaba[base + c] = 0.0f;
        g_gabab[base + c] = 0.0f;
    }
    size_t gb = size_t(i) * 3u;
    for (int k = 0; k < 3; ++k) gax[gb + k] = 0.0f;
    i_ext[i] = 0.0f;
    ca_conc[i] = 0.0f;
    last_spike_ms[i] = -1000.0f;
    post_trace[i] = 0.0f;
    rate_lp[i] = 0.0f;
    last_spike_tick[i] = -1000000;
    spiked[i] = 0;
    out_head[i] = kNoIndex;
    in_head[i] = kNoIndex;
}

uint64_t NeuronState::memory_bytes() const {
    uint64_t floats4 = uint64_t(cap) * 4ull * 15ull * 4ull;
    uint64_t gax = uint64_t(cap) * 3ull * 4ull;
    uint64_t fn = uint64_t(cap) * 7ull * 4ull;
    uint64_t u32 = uint64_t(cap) * 4ull * 4ull;
    uint64_t u8 = uint64_t(cap) * 7ull;
    uint64_t u16 = uint64_t(cap) * 3ull * 2ull;
    return floats4 + gax + fn + u32 + u8 + u16;
}

void SynapsePool::allocate(uint64_t cap) {
    capacity = cap;
    next_fresh = 0;
    active_count = 0;
    total_created = 0;
    total_removed = 0;
    pre.assign(size_t(cap), 0);
    post.assign(size_t(cap), 0);
    next_out.assign(size_t(cap), kNoIndex);
    next_in.assign(size_t(cap), kNoIndex);
    w.assign(size_t(cap), 0);
    w_nmda.assign(size_t(cap), 0);
    delay.assign(size_t(cap), 0);
    tag.assign(size_t(cap), 0);
    trace_pre.assign(size_t(cap), 0);
    trace_post.assign(size_t(cap), 0);
    usage.assign(size_t(cap), 0);
    astro.assign(size_t(cap), 0);
    birth.assign(size_t(cap), 0);
    flags.assign(size_t(cap), 0);
    myelin.assign(size_t(cap), 0);
    reserved.assign(size_t(cap), 0);
    free_stack.clear();
    free_stack.reserve(size_t(cap / 50ull + 1024ull));
}

uint32_t SynapsePool::add(NeuronState& ns, uint32_t pre_id, uint32_t post_id, float w_ampa, float w_nmda_val,
                          uint16_t delay_ticks, SynKind kind, int tcomp, bool plastic, bool innate,
                          uint16_t astro_id, uint16_t birth_epoch) {
    if (pre_id >= uint32_t(ns.cap) || post_id >= uint32_t(ns.cap)) return kNoIndex;
    uint32_t slot;
    if (!free_stack.empty()) {
        slot = free_stack.back();
        free_stack.pop_back();
    } else if (next_fresh < capacity) {
        slot = uint32_t(next_fresh++);
    } else {
        return kNoIndex;
    }
    pre[slot] = pre_id;
    post[slot] = post_id;
    w[slot] = float_to_half(clampf(w_ampa, 0.0f, 0.5f));
    w_nmda[slot] = float_to_half(clampf(w_nmda_val, 0.0f, 0.5f));
    delay[slot] = delay_ticks;
    tag[slot] = 0;
    trace_pre[slot] = 0;
    trace_post[slot] = 0;
    usage[slot] = float_to_half(0.10f);
    astro[slot] = astro_id;
    birth[slot] = birth_epoch;
    flags[slot] = pack_syn_flags(true, kind, tcomp, plastic, innate, false);
    myelin[slot] = 0;
    reserved[slot] = 0;
    next_out[slot] = ns.out_head[pre_id];
    ns.out_head[pre_id] = slot;
    next_in[slot] = ns.in_head[post_id];
    ns.in_head[post_id] = slot;
    ++active_count;
    ++total_created;
    return slot;
}

bool SynapsePool::remove(NeuronState& ns, uint32_t slot, uint16_t current_epoch, bool protect_newborn) {
    if (!valid(slot) || !syn_is_active(flags[slot])) return false;
    if (protect_newborn && (flags[slot] & SF_Newborn) && uint16_t(current_epoch - birth[slot]) < 4) return false;
    uint32_t pre_id = pre[slot];
    uint32_t post_id = post[slot];
    uint32_t cur = ns.out_head[pre_id];
    uint32_t prev = kNoIndex;
    while (cur != kNoIndex) {
        if (cur == slot) {
            if (prev == kNoIndex) ns.out_head[pre_id] = next_out[cur];
            else next_out[prev] = next_out[cur];
            break;
        }
        prev = cur;
        cur = next_out[cur];
    }
    cur = ns.in_head[post_id];
    prev = kNoIndex;
    while (cur != kNoIndex) {
        if (cur == slot) {
            if (prev == kNoIndex) ns.in_head[post_id] = next_in[cur];
            else next_in[prev] = next_in[cur];
            break;
        }
        prev = cur;
        cur = next_in[cur];
    }
    flags[slot] = 0;
    next_out[slot] = kNoIndex;
    next_in[slot] = kNoIndex;
    w[slot] = 0;
    w_nmda[slot] = 0;
    tag[slot] = 0;
    trace_pre[slot] = 0;
    trace_post[slot] = 0;
    free_stack.push_back(slot);
    --active_count;
    ++total_removed;
    return true;
}

uint64_t SynapsePool::payload_bytes() const {
    return capacity * 32ull;
}

uint64_t SynapsePool::reverse_bytes(int neuron_cap) const {
    return capacity * 8ull + uint64_t(neuron_cap) * 8ull + uint64_t(free_stack.capacity()) * 4ull;
}

void ChemistryGrid::allocate(int grid) {
    g = grid;
    voxel_count = uint32_t(size_t(grid) * size_t(grid) * size_t(grid));
    params = default_chem_params();
    cur.assign(size_t(voxel_count) * kChemCount, 0);
    nxt.assign(size_t(voxel_count) * kChemCount, 0);
}

void ChemistryGrid::diffuse(float dt_ms, bool clear_mode) {
    if (g <= 0) return;
    float alpha[kChemCount];
    float decay[kChemCount];
    for (int c = 0; c < kChemCount; ++c) {
        alpha[c] = clampf(params.diff_rate[c] * (dt_ms / 20.0f), 0.0f, 0.16f);
        decay[c] = std::exp(-dt_ms / params.decay_tau_ms[c]);
        if (c == int(Chemical::Adenosine)) {
            decay[c] = clear_mode ? std::exp(-dt_ms / 2000.0f) : 1.0f;
        }
    }
    int G = g;
    for (int z = 0; z < G; ++z) {
        int zm = z > 0 ? z - 1 : z;
        int zp = z + 1 < G ? z + 1 : z;
        for (int y = 0; y < G; ++y) {
            int ym = y > 0 ? y - 1 : y;
            int yp = y + 1 < G ? y + 1 : y;
            size_t row = (size_t(z) * G + y) * G;
            size_t row_zm = (size_t(zm) * G + y) * G;
            size_t row_zp = (size_t(zp) * G + y) * G;
            size_t row_ym = (size_t(z) * G + ym) * G;
            size_t row_yp = (size_t(z) * G + yp) * G;
            for (int x = 0; x < G; ++x) {
                int xm = x > 0 ? x - 1 : x;
                int xp = x + 1 < G ? x + 1 : x;
                size_t base = (row + x) * kChemCount;
                size_t bx_m = (row + xm) * kChemCount;
                size_t bx_p = (row + xp) * kChemCount;
                size_t by_m = (row_ym + x) * kChemCount;
                size_t by_p = (row_yp + x) * kChemCount;
                size_t bz_m = (row_zm + x) * kChemCount;
                size_t bz_p = (row_zp + x) * kChemCount;
                for (int c = 0; c < kChemCount; ++c) {
                    float center = half_to_float(cur[base + c]);
                    float sum = half_to_float(cur[bx_m + c]) + half_to_float(cur[bx_p + c]) +
                                half_to_float(cur[by_m + c]) + half_to_float(cur[by_p + c]) +
                                half_to_float(cur[bz_m + c]) + half_to_float(cur[bz_p + c]);
                    float val = center + alpha[c] * (sum - 6.0f * center);
                    float clear = 0.0f;
                    if (c == int(Chemical::Adenosine) && clear_mode) clear = 1.0f;
                    (void)clear;
                    val *= decay[c];
                    nxt[base + c] = float_to_half(clampf(val, 0.0f, 60.0f));
                }
            }
        }
    }
    cur.swap(nxt);
}

float ChemistryGrid::mean(int chem) const {
    if (voxel_count == 0) return 0.0f;
    double sum = 0.0;
    size_t cnt = size_t(voxel_count);
    for (size_t v = 0; v < cnt; ++v) {
        sum += half_to_float(cur[v * kChemCount + chem]);
    }
    return float(sum / double(cnt));
}

void ChemistryGrid::clear_channel(int chem) {
    for (size_t v = 0; v < size_t(voxel_count); ++v) {
        cur[v * kChemCount + chem] = 0;
        nxt[v * kChemCount + chem] = 0;
    }
}

std::array<float, kChemCount> ChemistryGrid::sample(uint32_t voxel) const {
    std::array<float, kChemCount> out{};
    if (voxel >= voxel_count) return out;
    size_t base = size_t(voxel) * kChemCount;
    for (int c = 0; c < kChemCount; ++c) out[c] = half_to_float(cur[base + c]);
    return out;
}

}
