#include "kernels.cuh"
#include <cuda_fp16.h>
#include <cmath>

namespace bio::cuda {

__device__ GateTable g_gate_fine;
__device__ GateTable g_gate_coarse;

namespace {

__device__ inline float clampv(float x, float lo, float hi) { return fminf(hi, fmaxf(lo, x)); }

__device__ inline float mg_block_d(float v) {
    float x = -0.062f * v;
    if (x > 40.0f) x = 40.0f;
    return 1.0f / (1.0f + 1.0f / 3.57f * expf(x));
}

__device__ inline float sigmoid_d(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ inline void hines4_d(const Hines4& h, float x[4]) {
    float d0 = h.diag[0];
    float r0 = h.rhs[0];
    float bp[3];
    for (int k = 0; k < 3; ++k) {
        float g = h.gax[k];
        float b = fmaxf(h.diag[k + 1], 1e-12f);
        bp[k] = b;
        d0 -= g * g / b;
        r0 += g * h.rhs[k + 1] / b;
    }
    if (d0 < 1e-12f) d0 = 1e-12f;
    x[0] = r0 / d0;
    for (int k = 0; k < 3; ++k) x[k + 1] = (h.rhs[k + 1] + h.gax[k] * x[0]) / bp[k];
}

__device__ inline float hf(const uint16_t* p, size_t idx) {
    return __half2float(reinterpret_cast<const __half*>(p)[idx]);
}

__device__ inline void set_hf(uint16_t* p, size_t idx, float v) {
    reinterpret_cast<__half*>(p)[idx] = __float2half_rn(v);
}

__device__ inline bool is_afferent_group(uint8_t g) {
    if (g == 11 || g == 12 || g == 13 || g == 14 || g == 15 || g == 35) return true;
    if (g == 78 || g == 79 || g == 9) return true;
    if (g >= 18 && g <= 25) return true;
    return false;
}

__global__ void decay_syn_kernel(DevNeurons d, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.n) return;
    float da = expf(-dt / 4.0f);
    float dn = expf(-dt / 110.0f);
    float dga = expf(-dt / 9.0f);
    float dgb = expf(-dt / 140.0f);
    size_t b = size_t(i) * 4;
    for (int c = 0; c < 4; ++c) {
        size_t k = b + c;
        d.g_ampa[k] *= da;
        d.g_nmda[k] *= dn;
        d.g_gaba[k] *= dga;
        d.g_gabab[k] *= dgb;
    }
    d.post_trace[i] *= expf(-dt / 20.0f);
}

__global__ void deliver_kernel(DevNeurons d, DevSynapses s, DevRing ring, uint32_t bucket, uint32_t count) {
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < count; idx += stride) {
        uint32_t src = ring.events[size_t(bucket) * kEventsPerTick + idx];
        uint32_t slot = d.out_head[src];
        uint32_t guard = 0;
        while (slot != kNoIndex32 && guard++ < 100000u && slot < s.next_fresh) {
            uint16_t fl = s.flags[slot];
            if (fl & 1u) {
                uint32_t post = s.post[slot];
                uint32_t comp = (fl >> 3) & 3u;
                uint32_t kind = (fl >> 1) & 3u;
                size_t k = size_t(post) * 4 + comp;
                float w = hf(s.w, slot);
                if (kind == 0) {
                    atomicAdd(&d.g_ampa[k], w);
                    float wn = hf(s.w_nmda, slot);
                    if (wn > 0.0f) atomicAdd(&d.g_nmda[k], wn);
                } else if (kind == 1) {
                    atomicAdd(&d.g_nmda[k], w);
                } else if (kind == 2) {
                    atomicAdd(&d.g_gaba[k], w);
                } else {
                    atomicAdd(&d.g_gabab[k], w);
                }
            }
            slot = s.next_out[slot];
        }
    }
}

__global__ void apply_inputs_kernel(DevNeurons d, const float* group_current, const float* place_px, const float* place_py,
                                    const float* place_mem, float px, float py, float need, int want_recall) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.n) return;
    uint8_t g = d.group[i];
    float cur = group_current[g];
    if (g == 32 || g == 33 || g == 34) {
        float dx = px - place_px[i];
        float dy = py - place_py[i];
        float ge = expf(-(dx * dx + dy * dy) / (2.0f * 1.05f * 1.05f));
        if (g == 33) {
            if (want_recall) cur += 0.22f * ge * (0.07f / 0.21f) + 0.42f * need * place_mem[i];
            else cur += 0.22f * ge;
        } else if (g == 34) cur += 0.24f * ge;
        else cur += 0.16f * ge;
    }
    d.i_ext[i] = cur;
}

__global__ void integrate_kernel(DevNeurons d, float dt, int sleeping, uint32_t tick) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.n) return;
    float time_ms = float(tick) * 0.5f;
    if (sleeping && (uint32_t(i) % 5u != 0)) {
        size_t base = size_t(i) * 4;
        float slow = expf(-dt / 28.0f);
        float da = expf(-dt / 4.0f), dn = expf(-dt / 110.0f), dga = expf(-dt / 9.0f), dgb = expf(-dt / 140.0f);
        for (int c = 0; c < 4; ++c) {
            size_t k = base + c;
            d.v[k] += (d.el_mem[i] - d.v[k]) * (1.0f - slow);
            d.g_ampa[k] *= da; d.g_nmda[k] *= dn; d.g_gaba[k] *= dga; d.g_gabab[k] *= dgb;
        }
        d.spiked[i] = 0;
        d.rate_lp[i] *= expf(-dt / 200.0f);
        return;
    }
    size_t b4 = size_t(i) * 4;
    size_t b3 = size_t(i) * 3;
    float vs = d.v[b4 + SOMA];
    float va = d.v[b4 + AIS];
    float gsyn = fmaxf(fmaxf(d.g_ampa[b4 + SOMA], d.g_ampa[b4 + BASAL]), fmaxf(d.g_ampa[b4 + APICAL], d.g_nmda[b4 + APICAL]));
    bool active = vs > -55.0f || va > -50.0f || d.i_ext[i] > 0.02f || (time_ms - d.last_spike_ms[i] < 4.0f) || gsyn > 0.001f;
    int substeps = active ? kSubstepsFine : 1;
    float sdt = dt / float(substeps);
    float ca = d.ca_conc[i];
    bool fired = false;
    float gax0 = d.gax[b3], gax1 = d.gax[b3 + 1], gax2 = d.gax[b3 + 2];
    float gaxv[3] = {gax0, gax1, gax2};
    const GateTable* gtp = (substeps == kSubstepsFine) ? &g_gate_fine : &g_gate_coarse;
    const GateTable& gt = *gtp;
    const float gate_scale = float(kGateN - 1) / (kGateMax - kGateMin);
    for (int sub = 0; sub < substeps; ++sub) {
        float old_v[4];
        for (int c = 0; c < 4; ++c) old_v[c] = d.v[b4 + c];
        float old_ais = old_v[AIS];
        float gm[4], gh[4], gn[4], gc[4];
        for (int c = 0; c < 4; ++c) {
            size_t k = b4 + c;
            float gx = (old_v[c] - kGateMin) * gate_scale;
            if (gx < 0.0f) gx = 0.0f;
            if (gx > float(kGateN - 1)) gx = float(kGateN - 1);
            int i0 = int(gx), i1 = (i0 + 1 < kGateN) ? i0 + 1 : i0;
            float f = gx - float(i0);
            float minf = gt.minf[i0] + (gt.minf[i1] - gt.minf[i0]) * f;
            float mfac = gt.mfac[i0] + (gt.mfac[i1] - gt.mfac[i0]) * f;
            float hinf = gt.hinf[i0] + (gt.hinf[i1] - gt.hinf[i0]) * f;
            float hfac = gt.hfac[i0] + (gt.hfac[i1] - gt.hfac[i0]) * f;
            float ninf = gt.ninf[i0] + (gt.ninf[i1] - gt.ninf[i0]) * f;
            float nfac = gt.nfac[i0] + (gt.nfac[i1] - gt.nfac[i0]) * f;
            float cinf = gt.cinf[i0] + (gt.cinf[i1] - gt.cinf[i0]) * f;
            float cfac = gt.cfac[i0] + (gt.cfac[i1] - gt.cfac[i0]) * f;
            d.m[k] = clampv(d.m[k] + (minf - d.m[k]) * mfac, 0.0f, 1.0f);
            d.h[k] = clampv(d.h[k] + (hinf - d.h[k]) * hfac, 0.0f, 1.0f);
            d.ngate[k] = clampv(d.ngate[k] + (ninf - d.ngate[k]) * nfac, 0.0f, 1.0f);
            d.cgate[k] = clampv(d.cgate[k] + (cinf - d.cgate[k]) * cfac, 0.0f, 1.0f);
            gm[c] = d.m[k]; gh[c] = d.h[k]; gn[c] = d.ngate[k]; gc[c] = d.cgate[k];
        }
        Hines4 h{};
        float gca_used[4];
        for (int c = 0; c < 4; ++c) {
            size_t k = b4 + c;
            float v = old_v[c];
            float m3 = gm[c] * gm[c] * gm[c];
            float n4 = gn[c] * gn[c] * gn[c] * gn[c];
            float gna = d.gna[k] * m3 * gh[c];
            float gk = d.gk[k] * n4;
            float gca = d.gca[k] * gc[c];
            float gkca = d.gkca[k] * (ca / (ca + 2.0f));
            float gl = d.gl[k];
            float gam = d.g_ampa[k];
            float gnm = d.g_nmda[k] * mg_block_d(v);
            float gga = d.g_gaba[k];
            float ggb = d.g_gabab[k];
            float link = (c == 0) ? (gax0 + gax1 + gax2) : gaxv[c - 1];
            float cap = fmaxf(d.cm[k], 1e-6f) / sdt;
            h.diag[c] = cap + gna + gk + gca + gkca + gl + gam + gnm + gga + ggb + link;
            h.rhs[c] = cap * v + gna * ENa + gk * EK + gca * ECa + gkca * EK + gl * d.el_mem[i] +
                       gam * EAMPA + gnm * ENMDA + gga * EGABAA + ggb * EGABAB + (c == 0 ? d.i_ext[i] : 0.0f);
            gca_used[c] = gca;
        }
        h.gax[0] = gax0; h.gax[1] = gax1; h.gax[2] = gax2;
        float x[4];
        hines4_d(h, x);
        for (int c = 0; c < 4; ++c) d.v[b4 + c] = clampv(isfinite(x[c]) ? x[c] : old_v[c], -100.0f, 75.0f);
        float ica = gca_used[SOMA] * (d.v[b4 + SOMA] - ECa) + gca_used[BASAL] * (d.v[b4 + BASAL] - ECa) +
                    gca_used[APICAL] * (d.v[b4 + APICAL] - ECa);
        ca = clampv(ca + (-sdt * 0.015f * ica) - ca * (sdt / 120.0f), 0.0f, 10.0f);
        float new_ais = d.v[b4 + AIS];
        if (!fired && old_ais <= kSpikeThresholdMv && new_ais > kSpikeThresholdMv && (time_ms - d.last_spike_ms[i] >= 1.5f)) {
            fired = true;
            d.last_spike_ms[i] = time_ms;
            d.last_spike_tick[i] = int32_t(tick);
        }
    }
    d.ca_conc[i] = ca;
    d.spiked[i] = fired ? 1 : 0;
    float rate_decay = expf(-dt / 200.0f);
    d.rate_lp[i] *= rate_decay;
    if (fired) {
        d.rate_lp[i] += (1.0f - rate_decay) * (1000.0f / fmaxf(0.05f, dt));
        d.post_trace[i] = fminf(10.0f, d.post_trace[i] + 1.0f);
    }
}

__global__ void emit_spikes_kernel(DevNeurons d, DevSynapses s, DevChem chem, DevRing ring, DevGroups groups,
                                  uint32_t tick, float dose) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.n) return;
    if (!d.spiked[i]) return;
    atomicAdd(ring.spikes_tick, 1u);
    uint32_t vox = d.voxel[i];
    if (vox < chem.voxels) atomicAdd(&chem.accum[size_t(vox) * 6 + 5], 0.006f * dose);
    uint8_t g = d.group[i];
    int chem_index = -1;
    float amount = 0.0f;
    if (g == static_cast<uint8_t>(GroupId::VtaDa)) { chem_index = 0; amount = 0.05f; }
    else if (g == static_cast<uint8_t>(GroupId::BasalForebrainAch)) { chem_index = 1; amount = 0.035f; }
    else if (g == static_cast<uint8_t>(GroupId::LocusCoeruleus)) { chem_index = 2; amount = 0.035f; }
    else if (g == static_cast<uint8_t>(GroupId::Raphe)) { chem_index = 3; amount = 0.025f; }
    else if (g == static_cast<uint8_t>(GroupId::Hpa)) { chem_index = 4; amount = 0.015f; }
    if (chem_index >= 0 && vox < chem.voxels) atomicAdd(&chem.accum[size_t(vox) * 6 + chem_index], amount * dose);
    uint32_t due = tick + uint32_t(d.axon_delay_ticks[i]);
    uint32_t bucket = due % kRingTicks;
    uint32_t pos = atomicAdd(&ring.counts[bucket], 1u);
    if (pos < kEventsPerTick) ring.events[size_t(bucket) * kEventsPerTick + pos] = uint32_t(i);
    else atomicAdd(ring.overflow, 1u);
}

__global__ void chem_diffuse_kernel(DevChem chem, float dt, int clear_adenosine) {
    uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= chem.voxels) return;
    int G = chem.grid;
    uint32_t x = v % G, y = (v / G) % G, z = v / (G * G);
    uint32_t xm = x > 0 ? v - 1 : v;
    uint32_t xp = x + 1 < uint32_t(G) ? v + 1 : v;
    uint32_t ym = y > 0 ? v - G : v;
    uint32_t yp = y + 1 < uint32_t(G) ? v + G : v;
    uint32_t zm = z > 0 ? v - G * G : v;
    uint32_t zp = z + 1 < uint32_t(G) ? v + G * G : v;
    for (int c = 0; c < 6; ++c) {
        size_t k = size_t(v) * 6 + c;
        float center = hf(chem.cur, k) + chem.accum[k];
        chem.accum[k] = 0.0f;
        float sum = hf(chem.cur, size_t(xm) * 6 + c) + hf(chem.cur, size_t(xp) * 6 + c) +
                    hf(chem.cur, size_t(ym) * 6 + c) + hf(chem.cur, size_t(yp) * 6 + c) +
                    hf(chem.cur, size_t(zm) * 6 + c) + hf(chem.cur, size_t(zp) * 6 + c);
        float alpha = fminf(0.16f, chem.diff[c] * (dt / 20.0f));
        float decay = (c == 5) ? (clear_adenosine ? expf(-dt / 2000.0f) : 1.0f) : expf(-dt / chem.tau[c]);
        float val = (center + alpha * (sum - 6.0f * center)) * decay;
        set_hf(chem.nxt, k, clampv(val, 0.0f, 60.0f));
    }
}

__global__ void chem_release_kernel(DevNeurons d, DevChem chem, uint32_t begin, uint32_t end, int chem_index, float amount) {
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = begin + blockIdx.x * blockDim.x + threadIdx.x; i < end && i < uint32_t(d.n); i += stride) {
        uint32_t vox = d.voxel[i];
        if (vox < chem.voxels) atomicAdd(&chem.accum[size_t(vox) * 6 + chem_index], amount);
    }
}

__global__ void encode_place_kernel(DevNeurons d, const float* px, const float* py, float* mem, float fx, float fy, float lr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.n) return;
    uint8_t g = d.group[i];
    if (g != 32 && g != 33 && g != 34) return;
    float dx = fx - px[i], dy = fy - py[i];
    float ge = expf(-(dx * dx + dy * dy) / (2.0f * 1.05f * 1.05f));
    if (ge > 0.03f) mem[i] = clampv(mem[i] * 0.88f + lr * ge, 0.0f, 2.0f);
}

__global__ void group_reduce_kernel(DevNeurons d, DevGroups groups) {
    int g = blockIdx.x;
    if (g >= kGroupCount) return;
    __shared__ float sr[128];
    __shared__ float sa[128];
    int t = threadIdx.x;
    int start = groups.start[g], count = groups.count[g];
    float rs = 0.0f, as = 0.0f;
    for (int k = start + t; k < start + count; k += blockDim.x) {
        rs += d.rate_lp[k];
        float v = d.v[size_t(k) * 4 + SOMA];
        as += 1.0f / (1.0f + expf(-((v + 52.0f) / 11.0f)));
    }
    sr[t] = rs; sa[t] = as;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (t < s) { sr[t] += sr[t + s]; sa[t] += sa[t + s]; }
        __syncthreads();
    }
    if (t == 0) {
        float inv = count > 0 ? 1.0f / float(count) : 0.0f;
        groups.rate[g] = sr[0] * inv;
        groups.activity[g] = sa[0] * inv;
    }
}

__global__ void goal_estimate_kernel(DevNeurons d, DevGroups groups, const float* px, const float* py,
                                     float* state, float pos_x, float pos_y, int want_recall, float need, float dt) {
    __shared__ float sw[256], sx[256], sy[256];
    int t = threadIdx.x;
    int g = int(static_cast<uint8_t>(GroupId::Ca3Core));
    int start = groups.start[g], count = groups.count[g];
    float w = 0.0f, xs = 0.0f, ys = 0.0f;
    for (int k = start + t; k < start + count; k += blockDim.x) {
        float r = d.rate_lp[k];
        if (r > 0.3f) { w += r; xs += r * px[k]; ys += r * py[k]; }
    }
    sw[t] = w; sx[t] = xs; sy[t] = ys;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) { sw[t] += sw[t + s]; sx[t] += sx[t + s]; sy[t] += sy[t + s]; }
        __syncthreads();
    }
    if (t == 0) {
        if (want_recall && sw[0] > 1.0f) {
            float gx = sx[0] / sw[0], gy = sy[0] / sw[0];
            float a = 1.0f - expf(-dt / 35.0f);
            state[0] += (gx - state[0]) * a;
            state[1] += (gy - state[1]) * a;
        }
        state[2] = pos_x;
        state[3] = pos_y;
    }
}

__global__ void chem_stats_kernel(DevNeurons d, DevChem chem, float* stats) {
    float local[6] = {0, 0, 0, 0, 0, 0};
    uint32_t cnt = 0;
    uint32_t stride = gridDim.x * blockDim.x * 8u;
    for (uint32_t v = (blockIdx.x * blockDim.x + threadIdx.x) * 8u; v < chem.voxels; v += stride) {
        for (int c = 0; c < 6; ++c) local[c] += hf(chem.cur, size_t(v) * 6 + c);
        ++cnt;
    }
    for (int c = 0; c < 6; ++c) atomicAdd(&stats[c], local[c]);
    atomicAdd(&stats[6], float(cnt));
    float ad = 0.0f;
    int ac = 0;
    for (int i = int(blockIdx.x * blockDim.x + threadIdx.x) * 7; i < d.n; i += int(gridDim.x * blockDim.x * 7)) {
        uint32_t vox = d.voxel[i];
        if (vox < chem.voxels) { ad += hf(chem.cur, size_t(vox) * 6 + 5); ++ac; }
    }
    atomicAdd(&stats[7], ad);
    atomicAdd(&stats[8], float(ac));
}

__global__ void plasticity_kernel(DevNeurons d, DevSynapses s, DevChem chem, DevGlia glia, uint32_t tick,
                                  float dt, uint64_t stride, int ablate) {
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total_threads = uint64_t(gridDim.x) * blockDim.x;
    float dt_s = dt * 0.001f;
    for (uint64_t slot = uint64_t(tick) % stride + idx * stride; slot < s.next_fresh; slot += total_threads * stride) {
        uint16_t fl = s.flags[slot];
        if (!(fl & 1u) || !(fl & 32u)) continue;
        uint32_t pre = s.pre[slot], post = s.post[slot];
        float pre_rate = clampv(d.rate_lp[pre] / 50.0f, 0.0f, 1.2f);
        float post_rate = clampv(d.rate_lp[post] / 50.0f, 0.0f, 1.2f);
        uint32_t vox = d.voxel[post];
        float da = (ablate & 1) ? 0.0f : (vox < chem.voxels ? hf(chem.cur, size_t(vox) * 6 + 0) : 0.0f);
        float ach = (ablate & 2) ? 0.0f : (vox < chem.voxels ? hf(chem.cur, size_t(vox) * 6 + 1) : 0.0f);
        float gate = 1.0f;
        if (glia.n_astro > 0) {
            uint32_t aid = s.astro[slot] % glia.n_astro;
            gate = 0.5f + hf(glia.astro_gate, aid) / 65535.0f;
        }
        float lr = 0.00010f * (1.0f + clampv(da * 8.0f + ach * 5.0f, 0.0f, 8.0f));
        float cooper = pre_rate * post_rate;
        float erase = 0.10f * pre_rate * fmaxf(0.0f, 1.0f - post_rate);
        float dw = lr * dt_s * gate * (cooper - erase);
        set_hf(s.w, slot, clampv(hf(s.w, slot) + dw, 0.0f, 0.02f));
        float usage = hf(s.usage, slot);
        usage = clampv(usage * (1.0f - 0.03f * dt_s) + cooper * dt_s * 0.02f, 0.0f, 1.0f);
        set_hf(s.usage, slot, usage);
        float tp = hf(s.trace_pre, slot), tq = hf(s.trace_post, slot);
        set_hf(s.trace_pre, slot, clampv(tp * 0.99f + pre_rate * 0.01f, 0.0f, 5.0f));
        set_hf(s.trace_post, slot, clampv(tq * 0.99f + post_rate * 0.01f, 0.0f, 5.0f));
    }
}

__global__ void striatal_kernel(DevNeurons d, DevSynapses s, DevChem chem, uint32_t tick, float dt, uint64_t stride, int ablate) {
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total_threads = uint64_t(gridDim.x) * blockDim.x;
    float dt_s = dt * 0.001f;
    float tag_decay = expf(-dt_s / 1.5f);
    for (uint64_t slot = uint64_t(tick) % stride + idx * stride; slot < s.next_fresh; slot += total_threads * stride) {
        uint16_t fl = s.flags[slot];
        if (!(fl & 1u) || !(fl & 32u) || (fl & 64u)) continue;
        uint32_t post = s.post[slot];
        uint8_t pg = d.group[post];
        if (pg < 36 || pg > 51) continue;
        uint32_t pre = s.pre[slot];
        if (!is_afferent_group(d.group[pre])) continue;
        float post_rate = clampv(d.rate_lp[post] / 35.0f, 0.0f, 1.5f);
        float pre_rate = clampv(d.rate_lp[pre] / 45.0f, 0.0f, 1.5f);
        uint32_t vox = d.voxel[post];
        float da = (ablate & 1) ? 0.0f : (vox < chem.voxels ? hf(chem.cur, size_t(vox) * 6 + 0) : 0.0f);
        float da_gate = clampv(da * 14.0f, 0.0f, 1.6f);
        float tag = clampv(hf(s.tag, slot) * tag_decay + dt_s * 1.4f * pre_rate * post_rate, 0.0f, 5.0f);
        set_hf(s.tag, slot, tag);
        if (da_gate > 0.01f && tag > 0.002f) {
            float w = hf(s.w, slot);
            float dw = 0.010f * tag * da_gate * dt_s;
            float wnew = clampv(w + dw, 0.0f, 0.04f);
            set_hf(s.w, slot, wnew);
            if (wnew > 0.0005f) set_hf(s.w_nmda, slot, fminf(0.03f, wnew * 0.35f));
            float usage = clampv(hf(s.usage, slot) + dw * 20.0f, 0.0f, 1.0f);
            set_hf(s.usage, slot, usage);
        } else if (tag > 0.5f) {
            float w = hf(s.w, slot);
            if (w > 0.0002f) set_hf(s.w, slot, w * (1.0f - 0.01f * dt_s));
        }
    }
}

__global__ void astro_kernel(DevNeurons d, DevChem chem, DevGlia glia) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= glia.n_astro) return;
    uint32_t vox = glia.astro_voxel[i];
    float la = vox < chem.voxels ? hf(chem.cur, size_t(vox) * 6 + 1) : 0.0f;
    float lne = vox < chem.voxels ? hf(chem.cur, size_t(vox) * 6 + 2) : 0.0f;
    float ca = hf(glia.astro_ca, i);
    uint32_t na = glia.astro_neuron[i];
    float target = clampv((la + lne) * 0.02f + d.ca_conc[na] * 0.04f, 0.0f, 1.0f);
    ca += (target - ca) * 0.02f;
    set_hf(glia.astro_ca, i, ca);
    float gate = clampv(0.55f + ca * 0.7f, 0.3f, 1.5f) / 1.5f;
    set_hf(glia.astro_gate, i, gate);
}

__global__ void oligo_kernel(DevNeurons d, DevGlia glia) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= glia.n_oligo) return;
    uint32_t n = glia.oligo_neuron[i];
    if (n >= uint32_t(d.n)) return;
    float rate = d.rate_lp[n];
    float cur = d.myelin[n];
    float target = clampv(rate / 35.0f, 0.0f, 1.0f);
    cur += (target - cur) * 0.002f;
    d.myelin[n] = cur;
    d.axon_delay_ticks[n] = uint16_t(fmaxf(1.0f, float(d.init_delay_ticks[n]) * (1.0f - 0.88f * cur)));
    set_hf(glia.oligo_myelin, i, cur);
}

__global__ void micro_prune_kernel(DevNeurons d, DevSynapses s, DevGlia glia, uint32_t tick, uint64_t stride) {
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t slot = uint64_t(tick) % stride + idx * stride; slot < s.next_fresh; slot += total * stride) {
        uint16_t fl = s.flags[slot];
        if (!(fl & 1u) || (fl & 64u)) continue;
        float u = hf(s.usage, slot);
        if (u < 0.004f) {
            s.flags[slot] = uint16_t(fl & ~1u);
            atomicAdd(glia.prune_count, 1u);
        }
    }
}

}

cudaError_t upload_gate_tables(const GateTable& fine, const GateTable& coarse) {
    cudaError_t e = cudaMemcpyToSymbol(g_gate_fine, &fine, sizeof(GateTable));
    if (e != cudaSuccess) return e;
    return cudaMemcpyToSymbol(g_gate_coarse, &coarse, sizeof(GateTable));
}

cudaError_t launch_decay_synaptic(DevNeurons d, float dt_ms, cudaStream_t stream) {
    int blocks = (d.n + 255) / 256;
    decay_syn_kernel<<<blocks, 256, 0, stream>>>(d, dt_ms);
    return cudaGetLastError();
}

cudaError_t launch_deliver_bucket(DevNeurons d, DevSynapses s, DevRing ring, uint32_t tick, cudaStream_t stream) {
    uint32_t bucket = tick % kRingTicks;
    uint32_t count = 0;
    cudaError_t e = cudaMemcpyAsync(&count, &ring.counts[bucket], sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    if (e != cudaSuccess) return e;
    cudaStreamSynchronize(stream);
    if (count > 0) {
        uint32_t launch_count = count < kEventsPerTick ? count : kEventsPerTick;
        uint32_t blocks = (launch_count + 255) / 256;
        if (blocks > 512) blocks = 512;
        deliver_kernel<<<blocks, 256, 0, stream>>>(d, s, ring, bucket, launch_count);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    return cudaMemsetAsync(&ring.counts[bucket], 0, sizeof(uint32_t), stream);
}

cudaError_t launch_apply_inputs(DevNeurons d, const float* group_current, const float* place_px, const float* place_py,
                                const float* place_mem, float px, float py, float need, int want_recall, cudaStream_t stream) {
    int blocks = (d.n + 255) / 256;
    apply_inputs_kernel<<<blocks, 256, 0, stream>>>(d, group_current, place_px, place_py, place_mem, px, py, need, want_recall);
    return cudaGetLastError();
}

cudaError_t launch_integrate(DevNeurons d, float dt_ms, int sleeping, uint32_t tick, cudaStream_t stream) {
    int blocks = (d.n + 127) / 128;
    integrate_kernel<<<blocks, 128, 0, stream>>>(d, dt_ms, sleeping, tick);
    return cudaGetLastError();
}

cudaError_t launch_emit_spikes(DevNeurons d, DevSynapses s, DevChem chem, DevRing ring, DevGroups groups,
                               uint32_t tick, float dose_scale, cudaStream_t stream) {
    int blocks = (d.n + 255) / 256;
    emit_spikes_kernel<<<blocks, 256, 0, stream>>>(d, s, chem, ring, groups, tick, dose_scale);
    return cudaGetLastError();
}

cudaError_t launch_chem_diffuse(DevChem chem, float dt_ms, int clear_adenosine, cudaStream_t stream) {
    uint32_t blocks = (chem.voxels + 255) / 256;
    chem_diffuse_kernel<<<blocks, 256, 0, stream>>>(chem, dt_ms, clear_adenosine);
    return cudaGetLastError();
}

cudaError_t launch_chem_release_range(DevNeurons d, DevChem chem, uint32_t begin, uint32_t end, int chem_index, float amount, cudaStream_t stream) {
    if (end <= begin) return cudaSuccess;
    uint32_t n = end - begin;
    uint32_t blocks = (n + 255) / 256;
    if (blocks > 256) blocks = 256;
    chem_release_kernel<<<blocks, 256, 0, stream>>>(d, chem, begin, end, chem_index, amount);
    return cudaGetLastError();
}

cudaError_t launch_encode_place(DevNeurons d, float* place_px, float* place_py, float* place_mem, float fx, float fy, float lr, cudaStream_t stream) {
    int blocks = (d.n + 255) / 256;
    encode_place_kernel<<<blocks, 256, 0, stream>>>(d, place_px, place_py, place_mem, fx, fy, lr);
    return cudaGetLastError();
}

cudaError_t launch_group_reduce(DevNeurons d, DevGroups groups, cudaStream_t stream) {
    group_reduce_kernel<<<kGroupCount, 128, 0, stream>>>(d, groups);
    return cudaGetLastError();
}

cudaError_t launch_goal_estimate(DevNeurons d, DevGroups groups, const float* place_px, const float* place_py,
                                 float* spatial_state, float px, float py, int want_recall, float need, float dt_ms, cudaStream_t stream) {
    goal_estimate_kernel<<<1, 256, 0, stream>>>(d, groups, place_px, place_py, spatial_state, px, py, want_recall, need, dt_ms);
    return cudaGetLastError();
}

cudaError_t launch_chem_stats(DevNeurons d, DevChem chem, float* stats, cudaStream_t stream) {
    chem_stats_kernel<<<128, 256, 0, stream>>>(d, chem, stats);
    return cudaGetLastError();
}

cudaError_t launch_plasticity(DevNeurons d, DevSynapses s, DevChem chem, DevGlia glia, uint32_t tick, float dt_ms, int ablate, cudaStream_t stream) {
    uint64_t stride = s.next_fresh > 65536 ? s.next_fresh / 65536 : 1;
    plasticity_kernel<<<256, 256, 0, stream>>>(d, s, chem, glia, tick, dt_ms, stride, ablate);
    return cudaGetLastError();
}

cudaError_t launch_striatal_learning(DevNeurons d, DevSynapses s, DevChem chem, uint32_t tick, float dt_ms, int ablate, cudaStream_t stream) {
    uint64_t stride = s.next_fresh > 65536 ? s.next_fresh / 65536 : 1;
    striatal_kernel<<<256, 256, 0, stream>>>(d, s, chem, tick, dt_ms, stride, ablate);
    return cudaGetLastError();
}

cudaError_t launch_glia_astro(DevNeurons d, DevChem chem, DevGlia glia, uint32_t tick, cudaStream_t stream) {
    (void)tick;
    if (glia.n_astro == 0) return cudaSuccess;
    uint32_t blocks = (glia.n_astro + 255) / 256;
    astro_kernel<<<blocks, 256, 0, stream>>>(d, chem, glia);
    return cudaGetLastError();
}

cudaError_t launch_glia_oligo(DevNeurons d, DevGlia glia, uint32_t tick, cudaStream_t stream) {
    (void)tick;
    if (glia.n_oligo == 0) return cudaSuccess;
    uint32_t blocks = (glia.n_oligo + 255) / 256;
    oligo_kernel<<<blocks, 256, 0, stream>>>(d, glia);
    return cudaGetLastError();
}

cudaError_t launch_microglia_prune(DevNeurons d, DevSynapses s, DevGlia glia, uint32_t tick, cudaStream_t stream) {
    uint64_t stride = s.next_fresh > 65536 ? s.next_fresh / 65536 : 1;
    micro_prune_kernel<<<256, 256, 0, stream>>>(d, s, glia, tick, stride);
    return cudaGetLastError();
}

}
