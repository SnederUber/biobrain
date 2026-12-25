#pragma once

#include <cmath>
#include <cstdint>
#include <atomic>
#include "biobrain/hb.hpp"

#if defined(__CUDACC__)
#define HB_KERNEL __global__ void
#define HB_DEV __device__ __forceinline__
#else
#define HB_KERNEL static void
#define HB_DEV static inline
namespace bio::hb {
struct HBDim3 {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t z = 0;
};
inline HBDim3 threadIdx;
inline HBDim3 blockIdx;
inline HBDim3 blockDim;
inline HBDim3 gridDim;
template <class Fn, class... Args>
void emu_launch(uint32_t blocks, uint32_t threads, Fn fn, Args... args) {
    gridDim = {blocks, 1, 1};
    blockDim = {threads, 1, 1};
    for (uint32_t b = 0; b < blocks; ++b) {
        blockIdx = {b, 1, 1};
        for (uint32_t t = 0; t < threads; ++t) {
            threadIdx = {t, 1, 1};
            fn(args...);
        }
    }
}
}
#endif

namespace bio::hb {

constexpr uint64_t kH1 = 0x9E3779B97F4A7C15ull;
constexpr uint64_t kH2 = 0xBF58476D1CE4E5B9ull;
constexpr uint64_t kH3 = 0x94D049BB133111EBull;
constexpr uint64_t kH4 = 0xD6E8FEB86659FD93ull;

HB_DEV uint64_t hb_hash(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

HB_DEV float hb_h01(uint64_t x) {
    return float(hb_hash(x) >> 40) * (1.0f / 16777216.0f);
}

HB_DEV bool hb_type_exc(uint32_t t) {
    return t != 1u && t != 5u && t != 7u;
}

HB_DEV void hb_atomic_add_f32(float* p, float v) {
#if defined(__CUDA_ARCH__)
    atomicAdd(p, v);
#else
    std::atomic_ref<float>(*p).fetch_add(v, std::memory_order_relaxed);
#endif
}

HB_DEV uint32_t hb_atomic_add_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    return atomicAdd(reinterpret_cast<unsigned int*>(p), v);
#else
    return std::atomic_ref<uint32_t>(*p).fetch_add(v, std::memory_order_relaxed);
#endif
}

HB_DEV void hb_atomic_max_f32(float* p, float v) {
#if defined(__CUDA_ARCH__)
    atomicMax(reinterpret_cast<unsigned int*>(p), __float_as_uint(v));
#else
    if (v > *p) *p = v;
#endif
}

HB_DEV uint32_t hb_atomic_cas_u32(uint32_t* p, uint32_t expected, uint32_t desired) {
#if defined(__CUDA_ARCH__)
    return atomicCAS(reinterpret_cast<unsigned int*>(p), expected, desired);
#else
    if (*p == expected) {
        *p = desired;
        return expected;
    }
    return *p;
#endif
}

HB_DEV void hb_capture(float& w, float& tag, float cap, float w_max) {
    if (tag > 0.0f) w += (w_max - w) * cap * hb_clamp(tag, -1.0f, 1.0f);
    else if (tag < 0.0f) w += w * cap * hb_clamp(tag, -1.0f, 1.0f);
    tag *= (1.0f - cap);
    w = hb_clamp(w, 0.0f, w_max);
}

HB_KERNEL k_clear_u32(uint32_t* p, uint32_t n) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n; i += stride) p[i] = 0;
}

HB_KERNEL k_clear_f32(float* p, uint32_t n) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n; i += stride) p[i] = 0.0f;
}

HB_KERNEL k_field_sensory(DevField f, SensoryArgs a) {
    const uint32_t T = f.T;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < f.P; idx += stride) {
        const uint32_t m = uint32_t(idx / T);
        const uint32_t t = uint32_t(idx % T);
        const uint32_t r = f.mod_region[m];
        float val = 0.0f;
        if (r == a.brainstem_region) {
            if (t == a.motor_type || t == a.neuro_type) val = a.stem;
        } else if (r == a.amyg_region) {
            if (t == a.pyramidal_type || t == a.neuro_type) val = a.hypo;
        } else if (m >= a.thal_off && m < a.thal_off + a.thal_cnt) {
            const float d = a.thal_drive[m - a.thal_off];
            if (t == a.thal_type) val = d;
            else if (t == a.sensory_type) val = d * 0.5f;
        }
        f.iext[idx] = val;
    }
}

HB_KERNEL k_field_src(DevField f, float dt_ms, float* partials) {
    const uint32_t T = f.T;
    const float dt_s = dt_ms * 0.001f;
    float acc[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t p = tid; p < f.P; p += stride) {
        const uint32_t nw = f.warm_n[p];
        const uint32_t nh = f.hot_n[p];
        const uint64_t nc = f.c_cnt[p];
        const uint64_t pt = f.pop_total[p] > 0 ? f.pop_total[p] : 1;
        const double rw = nw ? double(f.w_acc[p]) / (double(nw) * double(dt_s)) : 0.0;
        const double rh = nh ? double(f.h_acc[p]) / (double(nh) * double(dt_s)) : 0.0;
        double rt = (double(nc) * double(f.r[p]) + double(nw) * rw + double(nh) * rh) / double(pt);
        rt = rt < 0.0 ? 0.0 : (rt > 500.0 ? 500.0 : rt);
        f.rsrc[p] = float(rt);
        const float ts = hb_type_exc(uint32_t(p % T)) ? 5.0f : 10.0f;
        f.s[p] += (float(rt) * 0.001f - f.s[p]) * (1.0f - expf(-dt_ms / ts));
        f.rlp[p] += (float(rt) - f.rlp[p]) * (dt_ms / 80.0f);
        acc[0] += float(double(nc) * double(f.r[p]));
        acc[1] += float(nc);
        acc[2] += float(double(nw) * rw);
        acc[3] += float(nw);
        acc[4] += float(double(nh) * rh);
        acc[5] += float(nh);
        acc[6] += float(double(nc) * double(f.r[p]) * double(dt_s));
        f.w_acc[p] = 0;
        f.h_acc[p] = 0;
    }
    float* row = partials + size_t(blockIdx.x) * kPartialStride;
    for (int k = 0; k < 7; ++k) {
        if (acc[k] != 0.0f) hb_atomic_add_f32(&row[k], acc[k]);
    }
}

HB_KERNEL k_field_proj(DevField f) {
    const uint32_t T = f.T;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t m = tid; m < f.M; m += stride) {
        const size_t base = size_t(m) * T;
        const float inv = f.mod_neurons[m] > 0 ? 1.0f / float(f.mod_neurons[m]) : 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            float ae = 0.0f;
            float ai = 0.0f;
            for (uint32_t tp = 0; tp < T; ++tp) {
                const float s = f.s[base + tp] * float(f.pop_total[base + tp]) * inv;
                const float wk = f.tk[size_t(t) * T + tp];
                if (hb_type_exc(tp)) ae += wk * s;
                else ai += wk * s;
            }
            f.proj_e[base + t] = ae;
            f.proj_i[base + t] = ai;
        }
    }
}

HB_KERNEL k_field_mpr(DevField f, float dt_ms, float gain_f, float inh_f, uint32_t tick, float* partials) {
    const uint32_t T = f.T;
    const uint32_t D = f.D;
    const uint64_t tick_hash = uint64_t(tick) ^ kH1;
    float acc_max = 0.0f;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t p = tid; p < f.P; p += stride) {
        const uint32_t m = uint32_t(p / T);
        const uint32_t t = uint32_t(p % T);
        const int32_t* srow = f.couple_src + size_t(m) * D;
        const float* wrow = f.couple_w + size_t(m) * D;
        float isyn = 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
            const size_t q = size_t(uint32_t(srow[d])) * T + t;
            isyn += wrow[d] * (f.proj_e[q] + inh_f * f.proj_i[q]);
        }
        const float noise = (hb_h01(hb_hash(tick_hash + p * 0x9E3779B1ull)) - 0.5f) * 2.0f;
        const float drive = gain_f * isyn + f.iext[p] + noise - f.w[p];
        float v = f.v[p];
        float r = f.r[p];
        hb_mpr_step(v, r, drive, f.t_eta[t], f.t_delta[t], f.t_tau[t], dt_ms);
        if (!(v == v) || !(r == r) || v > 1.0e30f || v < -1.0e30f || r > 1.0e30f) {
            v = 0.0f;
            r = 0.0f;
        }
        f.v[p] = v;
        f.r[p] = r;
        const float wnew = f.w[p] + (-f.w[p] + f.t_adap[t] * r) * (dt_ms / f.t_tauadap[t]);
        f.w[p] = hb_clamp(wnew, 0.0f, 60.0f);
        hb_atomic_add_f32(&f.mod_sal_tmp[m], fabsf(f.iext[p]) + fabsf(r - 2.5f));
        if (r > acc_max) acc_max = r;
    }
    size_t slot = size_t(blockIdx.x) * kPartialStride + kStatRateMax;
    if (acc_max > 0.0f) hb_atomic_max_f32(&partials[slot], acc_max);
}

HB_KERNEL k_chem_release(float* chem, uint32_t m0, uint32_t mc, uint32_t chem_index, float amount) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < mc; i += stride) {
        chem[size_t(m0 + i) * 6 + chem_index] += amount;
    }
}

HB_KERNEL k_field_salience(DevField f) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const float invT = f.T > 0 ? 1.0f / float(f.T) : 0.0f;
    for (uint32_t m = tid; m < f.M; m += stride) {
        const float val = f.mod_sal_tmp[m] * invT;
        f.mod_sal[m] = 0.85f * f.mod_sal[m] + 0.15f * val;
        f.mod_sal_tmp[m] = 0.0f;
    }
}

HB_KERNEL k_stats_reduce(const float* partials, uint32_t blocks, float* out, uint32_t count, uint32_t max_slot) {
    const uint32_t i = threadIdx.x;
    if (i >= count) return;
    if (i == max_slot) {
        float mx = 0.0f;
        for (uint32_t b = 0; b < blocks; ++b) {
            const float v = partials[size_t(b) * kPartialStride + i];
            if (v > mx) mx = v;
        }
        out[i] = mx;
    } else {
        float s = 0.0f;
        for (uint32_t b = 0; b < blocks; ++b) s += partials[size_t(b) * kPartialStride + i];
        out[i] = s;
    }
}

HB_KERNEL k_motor_decode(DevField f) {
    const uint32_t k = threadIdx.x;
    if (k >= kMotorCount) return;
    const uint32_t b0 = f.reg_mod_off[6];
    const uint32_t bc = f.reg_mod_cnt[6];
    uint32_t s0 = b0 + uint32_t((uint64_t(k) * bc) / 10u);
    uint32_t s1 = b0 + uint32_t((uint64_t(k + 1) * bc) / 10u);
    if (s1 <= s0) {
        s0 = b0 + k % bc;
        s1 = s0 + 1;
    }
    double sum = 0.0;
    double wsum = 0.0;
    for (uint32_t mm = s0; mm < s1; ++mm) {
        const size_t p = size_t(mm) * f.T + 9u;
        sum += double(f.rlp[p]) * double(f.pop_total[p]);
        wsum += double(f.pop_total[p]);
    }
    const float rate = wsum > 0.0 ? float(sum / wsum) : 0.0f;
    f.motor_out[k] = hb_clamp((rate - 3.0f) / 20.0f, 0.0f, 1.0f);
}

HB_KERNEL k_chem_step(DevChem c, float dt_ms, int ablate_da, int ablate_ach, float* partials) {
    const double taus[6] = {2600.0, 1900.0, 2100.0, 5200.0, 14000.0, 1.0e12};
    const float dec[6] = {
        float(exp(double(-dt_ms) / taus[0])), float(exp(double(-dt_ms) / taus[1])),
        float(exp(double(-dt_ms) / taus[2])), float(exp(double(-dt_ms) / taus[3])),
        float(exp(double(-dt_ms) / taus[4])), float(exp(double(-dt_ms) / taus[5]))
    };
    const uint32_t bs0 = c.reg_mod_off[c.brainstem_region];
    const uint32_t bsc = c.reg_mod_cnt[c.brainstem_region];
    const uint32_t am0 = c.reg_mod_off[c.amyg_region];
    const uint32_t amc = c.reg_mod_cnt[c.amyg_region];
    float acc[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t m = tid; m < c.M; m += stride) {
        float* row = c.chem + size_t(m) * 6;
        for (int k = 0; k < 6; ++k) row[k] *= dec[k];
        if (ablate_da) row[0] = 0.0f;
        if (ablate_ach) row[1] = 0.0f;
        if (m >= bs0 && m < bs0 + bsc) {
            acc[0] += row[0];
            acc[1] += row[1];
            acc[2] += row[2];
            acc[3] += row[3];
        }
        if (m >= am0 && m < am0 + amc) acc[4] += row[4];
    }
    float* prow = partials + size_t(blockIdx.x) * kPartialStride;
    for (int k = 0; k < 5; ++k) {
        if (acc[k] != 0.0f) hb_atomic_add_f32(&prow[k], acc[k]);
    }
}

HB_DEV uint32_t hb_pick_warm(const DevWarm& w, uint32_t tm, uint64_t r, uint32_t& j) {
    const uint32_t base = tm * w.T;
    uint64_t tot = 0;
    for (uint32_t t = 0; t < w.T; ++t) tot += w.warm_n[base + t];
    if (tot == 0) return kNoIndex;
    uint64_t x = r % tot;
    uint32_t start = uint32_t(w.warm_mod_off[tm]);
    for (uint32_t t = 0; t < w.T; ++t) {
        const uint32_t nn = w.warm_n[base + t];
        if (x < nn) {
            j = start + uint32_t(x);
            return base + t;
        }
        x -= nn;
        start += nn;
    }
    return kNoIndex;
}

HB_KERNEL k_ring_counts(uint32_t* ring_cnt, uint32_t depth, uint32_t tick, const uint32_t* spike_count, uint32_t max_spikes) {
    const uint32_t r = threadIdx.x + blockIdx.x * blockDim.x;
    if (r + 1u >= depth) return;
    uint32_t cnt = *spike_count;
    if (cnt > max_spikes) cnt = max_spikes;
    ring_cnt[((tick + 1u + r) % depth) * depth + r] = cnt;
}

HB_KERNEL k_warm_step(DevWarm w, float dt_ms, float drive_gain, uint32_t tick) {
    const float de = expf(-dt_ms / 5.0f);
    const float di = expf(-dt_ms / 10.0f);
    const float da = expf(-dt_ms / 120.0f);
    const float k = dt_ms / 20.0f;
    const uint64_t th = uint64_t(tick) * kH1;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < w.n; i += stride) {
        w.ge[i] *= de;
        w.gi[i] *= di;
        w.ad[i] *= da;
        if (w.ge[i] > 60.0f) w.ge[i] = 60.0f;
        if (w.gi[i] > 60.0f) w.gi[i] = 60.0f;
        if (w.refr[i] > 0) {
            w.refr[i] = uint8_t(w.refr[i] - 1u);
            continue;
        }
        const uint32_t p = w.pop[i];
        const float drive = drive_gain * (0.5f + 1.2f * w.c_rlp[p]);
        const float nz = (hb_h01(hb_hash(th + i * kH2)) - 0.5f) * 90.0f;
        const float v = w.v[i] + k * (-(w.v[i] + 65.0f) + w.ge[i] - w.gi[i] - w.ad[i] + drive + nz);
        if (v >= -50.0f) {
            w.v[i] = -62.0f;
            w.ad[i] += 0.12f;
            w.refr[i] = 2;
            hb_atomic_add_u32(&w.w_acc[p], 1u);
            const uint32_t s = hb_atomic_add_u32(w.spike_count, 1u);
            if (s < w.max_spikes) w.spike_list[s] = uint32_t(i);
            else hb_atomic_add_u32(w.overflow, 1u);
        } else {
            w.v[i] = hb_clamp(v, -90.0f, -49.0f);
        }
    }
}

HB_KERNEL k_warm_emit(DevWarm w, uint32_t tick) {
    uint32_t cnt = *w.spike_count;
    if (cnt > w.max_spikes) cnt = w.max_spikes;
    const uint32_t m_dim = w.depth - 1u;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t s = tid; s < cnt; s += stride) {
        const uint32_t i = w.spike_list[s];
        const uint32_t p = w.pop[i];
        const uint32_t m = p / w.T;
        const bool exc = hb_type_exc(p % w.T);
        for (uint32_t k = 0; k < w.fanout; ++k) {
            const uint64_t h = hb_hash(uint64_t(i) * kH1 + uint64_t(k) * kH2);
            uint32_t tm = m;
            if ((h & 0xFFu) < 179u) {
                const uint32_t r = w.mod_region[m];
                const uint32_t rs = w.reg_mod_off[r];
                const uint32_t rc = w.reg_mod_cnt[r];
                const uint32_t span = rc < 9u ? rc : 9u;
                const int off = int((h >> 8) % uint64_t(span)) - int(span / 2u);
                int mm = int(m) + off;
                if (mm < int(rs)) mm = int(rs);
                if (mm > int(rs + rc) - 1) mm = int(rs + rc) - 1;
                tm = uint32_t(mm);
            } else {
                const uint32_t d = uint32_t((h >> 8) % w.D);
                tm = uint32_t(w.couple_src[size_t(m) * w.D + d]);
            }
            uint32_t j = 0;
            uint32_t tp = hb_pick_warm(w, tm, h >> 20, j);
            if (tp == kNoIndex) {
                tp = hb_pick_warm(w, m, h >> 20, j);
                if (tp == kNoIndex) continue;
            }
            const float u = float((h >> 40) & 0xFFFFu) / 65535.0f;
            float mag = exc ? (3.0f + 4.0f * u) : (5.0f + 7.0f * u);
            if (w.syn_w) mag *= w.syn_w[size_t(m) * size_t(w.fanout) + k];
            if (!hb_type_exc(tp % w.T)) mag *= 1.4f;
            if (!exc) mag = -mag;
            const uint32_t r = k % m_dim;
            const uint32_t nr = w.ring_n[r];
            const uint32_t jj = k / m_dim;
            if (nr == 0 || jj >= nr) continue;
            const uint32_t bucket = (tick + 1u + r) % w.depth;
            const uint64_t slot = uint64_t(bucket) * uint64_t(w.cap) + uint64_t(w.ring_off[r]) +
                                  uint64_t(s) * uint64_t(nr) + uint64_t(jj);
            w.ring[slot] = WarmEv{j, mag};
        }
    }
}

HB_KERNEL k_warm_deliver(DevWarm w, uint32_t tick, float syn_gain) {
    const uint32_t m_dim = w.depth - 1u;
    const uint64_t total = uint64_t(m_dim) * uint64_t(w.max_spikes);
    const uint32_t bucket = tick % w.depth;
    const uint64_t base_bucket = uint64_t(bucket) * uint64_t(w.cap);
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint32_t r = uint32_t(idx % m_dim);
        const uint32_t s = uint32_t(idx / m_dim);
        const uint32_t n = w.ring_cnt[bucket * w.depth + r];
        if (s >= n) continue;
        const uint32_t nr = w.ring_n[r];
        const uint64_t base = base_bucket + uint64_t(w.ring_off[r]) + uint64_t(s) * uint64_t(nr);
        for (uint32_t j = 0; j < nr; ++j) {
            const WarmEv e = w.ring[base + j];
            if (e.w >= 0.0f) hb_atomic_add_f32(&w.ge[e.target], e.w * syn_gain);
            else hb_atomic_add_f32(&w.gi[e.target], -e.w * syn_gain);
        }
    }
}

HB_DEV uint32_t hb_pick_hot(const DevHot& h, uint32_t tm, uint64_t r, uint32_t& j) {
    const uint32_t lo = h.mod_hot_off[tm];
    const uint32_t hi = h.mod_hot_off[tm + 1];
    if (hi <= lo) return kNoIndex;
    const uint32_t b = h.mod_hot_list[lo + uint32_t(r % uint64_t(hi - lo))];
    const uint32_t p = h.block_pop[b];
    if (p == kNoIndex) return kNoIndex;
    j = b * h.block + uint32_t((r >> 32) % uint64_t(h.block));
    return p;
}

HB_KERNEL k_hot_step(DevHot h, float dt_ms, float drive_gain, uint32_t tick) {
    const float de = expf(-dt_ms / 5.0f);
    const float dn = expf(-dt_ms / 80.0f);
    const float di = expf(-dt_ms / 10.0f);
    const float rec = dt_ms / 400.0f;
    const float wd = dt_ms / 200.0f;
    const uint64_t th = uint64_t(tick) * kH1;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < h.n; i += stride) {
        const uint32_t p = h.h_pop[i];
        if (p == kNoIndex) continue;
        h.ge[i] *= de;
        h.gn[i] *= dn;
        h.gi[i] *= di;
        if (h.ge[i] > 60.0f) h.ge[i] = 60.0f;
        if (h.gn[i] > 60.0f) h.gn[i] = 60.0f;
        if (h.gi[i] > 60.0f) h.gi[i] = 60.0f;
        h.dep[i] += (1.0f - h.dep[i]) * rec;
        h.w[i] -= h.w[i] * wd;
        if (h.refr[i] > 0) {
            h.refr[i] = uint8_t(h.refr[i] - 1u);
            continue;
        }
        const float drive = drive_gain * (1.0f + 1.5f * h.c_rlp[p]);
        const float nz = (hb_h01(hb_hash(th + i * kH4)) - 0.5f) * 60.0f;
        float v = h.v[i];
        bool fired = false;
        const float cur = h.ge[i] + h.gn[i] - h.gi[i] + drive + nz - h.w[i];
        if (v > -67.0f) {
            const int sub = 5;
            const float sdt = dt_ms / float(sub);
            for (int s = 0; s < sub; ++s) {
                const float ex = 2.0f * expf(hb_clamp((v + 55.0f) / 2.0f, -20.0f, 6.0f));
                const float dv = (-(v + 70.0f) + ex + cur) / 20.0f;
                v = hb_clamp(v + sdt * dv, -90.0f, 30.0f);
                if (v >= -20.0f) {
                    fired = true;
                    break;
                }
            }
        } else {
            const float ex = 2.0f * expf(hb_clamp((v + 55.0f) / 2.0f, -20.0f, 6.0f));
            const float dv = (-(v + 70.0f) + ex + cur) / 20.0f;
            v = hb_clamp(v + dt_ms * dv, -90.0f, 30.0f);
            if (v >= -20.0f) fired = true;
        }
        if (fired) {
            h.v[i] = -58.0f;
            h.w[i] += 8.0f;
            h.dep[i] *= 0.75f;
            h.refr[i] = 2;
            h.last_fire[i] = tick;
            hb_atomic_add_u32(&h.h_acc[p], 1u);
            const uint32_t s = hb_atomic_add_u32(h.spike_count, 1u);
            if (s < h.max_spikes) h.spike_list[s] = uint32_t(i);
            else hb_atomic_add_u32(h.overflow, 1u);
        } else {
            h.v[i] = v;
        }
    }
}

HB_KERNEL k_hot_emit(DevHot h, uint32_t tick) {
    uint32_t cnt = *h.spike_count;
    if (cnt > h.max_spikes) cnt = h.max_spikes;
    const uint32_t m_dim = h.depth - 1u;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t s = tid; s < cnt; s += stride) {
        const uint32_t i = h.spike_list[s];
        const uint32_t p = h.h_pop[i];
        if (p == kNoIndex) continue;
        const uint32_t m = p / h.T;
        const bool exc = hb_type_exc(p % h.T);
        const float dep = h.dep[i];
        for (uint32_t k = 0; k < h.proc_fanout; ++k) {
            const uint64_t hh = hb_hash(uint64_t(i) * kH1 + uint64_t(k) * kH2);
            uint32_t tm = m;
            if ((hh & 0xFFu) < 191u) {
                const uint32_t r = h.mod_region[m];
                const uint32_t rs = h.reg_mod_off[r];
                const uint32_t rc = h.reg_mod_cnt[r];
                const uint32_t span = rc < 9u ? rc : 9u;
                const int off = int((hh >> 8) % uint64_t(span)) - int(span / 2u);
                int mm = int(m) + off;
                if (mm < int(rs)) mm = int(rs);
                if (mm > int(rs + rc) - 1) mm = int(rs + rc) - 1;
                tm = uint32_t(mm);
            } else {
                const uint32_t d = uint32_t((hh >> 8) % h.D);
                tm = uint32_t(h.couple_src[size_t(m) * h.D + d]);
            }
            uint32_t j = 0;
            uint32_t tp = hb_pick_hot(h, tm, hh >> 20, j);
            if (tp == kNoIndex) {
                tp = hb_pick_hot(h, m, hh >> 20, j);
                if (tp == kNoIndex) continue;
            }
            const float u = float((hh >> 40) & 0xFFFFu) / 65535.0f;
            float w = 0.0f;
            float wn = 0.0f;
            if (exc) {
                w = (16.0f + 16.0f * u) * dep;
                if (h.syn_w) w *= h.syn_w[size_t(i) * size_t(h.proc_fanout) + k];
                wn = w * 0.35f;
                if (!hb_type_exc(tp % h.T)) w *= 1.3f;
            } else {
                w = -(24.0f + 18.0f * u);
                if (h.syn_w) w *= h.syn_w[size_t(i) * size_t(h.proc_fanout) + k];
                if (!hb_type_exc(tp % h.T)) w *= 1.3f;
            }
            const uint32_t r = k % m_dim;
            const uint32_t nr = h.ring_n[r];
            const uint32_t jj = k / m_dim;
            if (nr == 0 || jj >= nr) continue;
            const uint32_t bucket = (tick + 1u + r) % h.depth;
            const uint64_t slot = uint64_t(bucket) * uint64_t(h.cap) + uint64_t(h.ring_off[r]) +
                                  uint64_t(s) * uint64_t(nr) + uint64_t(jj);
            h.ring[slot] = HotEv{j, w, wn};
        }
        const uint32_t E = h.learn_slots;
        for (uint32_t e = 0; E > 0 && e < E; ++e) {
            const size_t li = size_t(i) * E + e;
            const uint32_t lt = h.l_target[li];
            if (lt == kNoIndex) continue;
            const float lw = h.l_w[li];
            if (lw < 0.05f) continue;
            float lwn = 0.0f;
            float lwv = lw * 0.7f * dep;
            if (exc) lwn = lwv * 0.35f;
            else lwv = -lwv;
            const uint32_t r = e % m_dim;
            const uint32_t nr = h.ring_n[r];
            const uint32_t npr = h.proc_fanout > r ? ((h.proc_fanout - 1u - r) / m_dim + 1u) : 0u;
            const uint32_t q = npr + e / m_dim;
            if (q >= nr) continue;
            const uint32_t bucket = (tick + 1u + r) % h.depth;
            const uint64_t slot = uint64_t(bucket) * uint64_t(h.cap) + uint64_t(h.ring_off[r]) +
                                  uint64_t(s) * uint64_t(nr) + uint64_t(q);
            h.ring[slot] = HotEv{lt, lwv, lwn};
        }
    }
}

HB_KERNEL k_hot_deliver(DevHot h, uint32_t tick, float syn_gain) {
    const uint32_t m_dim = h.depth - 1u;
    const uint64_t total = uint64_t(m_dim) * uint64_t(h.max_spikes);
    const uint32_t bucket = tick % h.depth;
    const uint64_t base_bucket = uint64_t(bucket) * uint64_t(h.cap);
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint32_t r = uint32_t(idx % m_dim);
        const uint32_t s = uint32_t(idx / m_dim);
        const uint32_t n = h.ring_cnt[bucket * h.depth + r];
        if (s >= n) continue;
        const uint32_t nr = h.ring_n[r];
        const uint64_t base = base_bucket + uint64_t(h.ring_off[r]) + uint64_t(s) * uint64_t(nr);
        for (uint32_t j = 0; j < nr; ++j) {
            const HotEv e = h.ring[base + j];
            if (e.w >= 0.0f) {
                hb_atomic_add_f32(&h.ge[e.target], e.w * syn_gain);
                hb_atomic_add_f32(&h.gn[e.target], e.wn * syn_gain);
            } else {
                hb_atomic_add_f32(&h.gi[e.target], -e.w * syn_gain);
            }
        }
    }
}

HB_KERNEL k_mod_act(DevEdge e) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t m = tid; m < e.M; m += stride) {
        const size_t base = size_t(m) * e.T;
        const float inv = e.mod_neurons[m] > 0 ? 1.0f / float(e.mod_neurons[m]) : 0.0f;
        float a = 0.0f;
        for (uint32_t t = 0; t < e.T; ++t) {
            if (hb_type_exc(t)) a += e.s[base + t] * float(e.pop_total[base + t]) * inv;
        }
        e.act[m] = a;
    }
}

HB_KERNEL k_learn_edges(DevEdge e, float da, float cap, float wlo, float whi, float elig_decay) {
    const uint64_t total = uint64_t(e.M) * uint64_t(e.D);
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint32_t m = uint32_t(idx / e.D);
        const uint32_t sm = uint32_t(e.src[idx]);
        const float pre = e.act[sm];
        const float post = e.act[m];
        const float co = hb_clamp(pre * post * 312500.0f - 1.0f, -1.0f, 3.0f);
        float el = e.e[idx] * elig_decay + co * (1.0f - elig_decay);
        el = hb_clamp(el, -1.0f, 1.0f);
        e.e[idx] = el;
        const float w = e.w[idx];
        const float w2 = hb_clamp(w + w * el * da * cap, wlo, whi);
        e.w[idx] = w2;
        if (w2 > w + 1e-7f) hb_atomic_add_u32(&e.ctr[1], 1u);
        else if (w2 < w - 1e-7f) hb_atomic_add_u32(&e.ctr[2], 1u);
    }
}

HB_KERNEL k_scale_rows(DevEdge e) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t m = tid; m < e.M; m += stride) {
        const size_t base = size_t(m) * e.D;
        float sum = 0.0f;
        for (uint32_t d = 0; d < e.D; ++d) sum += e.w[base + d];
        if (sum <= 1e-9f) continue;
        const float sc = hb_clamp(e.row[m] / sum, 0.5f, 2.0f);
        if (fabsf(sc - 1.0f) > 1e-5f) {
            for (uint32_t d = 0; d < e.D; ++d) e.w[base + d] *= sc;
        }
    }
}

HB_KERNEL k_rewire_edges(DevEdge e, uint64_t seed, float prob, float w_new, float w_low) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t m = tid; m < e.M; m += stride) {
        const uint64_t h = hb_hash(seed ^ (uint64_t(m) * kH1 + kH2));
        if (hb_h01(h) >= prob) continue;
        const uint32_t d = uint32_t((h >> 20) % e.D);
        const size_t idx = size_t(m) * e.D + d;
        if (e.w[idx] > w_low) continue;
        const uint32_t r = e.mod_region[m];
        const uint32_t rs = e.reg_mod_off[r];
        const uint32_t rc = e.reg_mod_cnt[r];
        const uint32_t span = rc < 9u ? rc : 9u;
        const int off = int((h >> 32) % uint64_t(span)) - int(span / 2u);
        int mm = int(m) + off;
        if (mm < int(rs)) mm = int(rs);
        if (mm > int(rs + rc) - 1) mm = int(rs + rc) - 1;
        uint32_t newsm = uint32_t(mm);
        if (newsm == m || int32_t(newsm) == e.src[idx]) {
            newsm = rs + uint32_t((h >> 40) % rc);
            if (newsm == m) continue;
        }
        e.src[idx] = int32_t(newsm);
        e.w[idx] = w_new;
        e.e[idx] = 0.0f;
        hb_atomic_add_u32(&e.ctr[0], 1u);
    }
}

HB_KERNEL k_hot_hist(DevEngram g, uint32_t tick) {
    uint32_t cnt = *g.spike_count;
    if (cnt > g.max_spikes) cnt = g.max_spikes;
    const uint32_t slot = tick % g.hist_ticks;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t s = tid; s < cnt; s += stride) g.hist[size_t(slot) * g.max_spikes + s] = g.spike_list[s];
    if (tid == 0) g.hist_cnt[slot] = cnt;
}

HB_KERNEL k_hot_learn(DevEngram g, float da, float cap, float ltp_inc, float ltd_inc, float w_init, float w_max, uint32_t tick) {
    const uint32_t E = g.E;
    if (E == 0) return;
    uint32_t cnt = *g.spike_count;
    if (cnt > g.max_spikes) cnt = g.max_spikes;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t HT = g.hist_ticks > 1 ? g.hist_ticks : 2;
    const float dc = hb_clamp(cap * da, 0.0f, 1.0f);
    for (uint32_t s = tid; s < cnt; s += stride) {
        const uint32_t j = g.spike_list[s];
        const uint64_t bh = hb_hash(uint64_t(tick) * kH1 + uint64_t(j) * kH2);
        for (uint32_t p = 0; p < 4u; ++p) {
            const uint64_t hp = bh + uint64_t(p) * kH3;
            const uint32_t back = 1u + uint32_t(hp % uint64_t(HT - 1));
            if (back >= tick) continue;
            const uint32_t slot = (tick - back) % HT;
            const uint32_t c2 = g.hist_cnt[slot];
            if (c2 == 0) continue;
            const uint32_t i = g.hist[size_t(slot) * g.max_spikes + uint32_t((hp >> 24) % uint64_t(c2))];
            if (i == j) continue;
            int32_t free_e = -1;
            bool found = false;
            for (uint32_t e = 0; e < E; ++e) {
                const size_t li = size_t(i) * E + e;
                const uint32_t t = g.target[li];
                if (t == j) {
                    float w = g.w[li];
                    float tag = hb_clamp(g.tag[li] + ltp_inc, -1.0f, 1.0f);
                    hb_capture(w, tag, dc, w_max);
                    g.w[li] = w;
                    g.tag[li] = tag;
                    hb_atomic_add_u32(&g.ctr[1], 1u);
                    found = true;
                    break;
                }
                if (t == kNoIndex && free_e < 0) free_e = int32_t(e);
            }
            if (found || free_e < 0) continue;
            const size_t li = size_t(i) * E + size_t(free_e);
            if (hb_atomic_cas_u32(&g.target[li], kNoIndex, j) == kNoIndex) {
                float w = w_init;
                float tag = hb_clamp(ltp_inc, -1.0f, 1.0f);
                hb_capture(w, tag, dc, w_max);
                g.w[li] = w;
                g.tag[li] = tag;
                hb_atomic_add_u32(&g.ctr[0], 1u);
            }
        }
        for (uint32_t e = 0; e < E; ++e) {
            const size_t li = size_t(j) * E + e;
            const uint32_t t = g.target[li];
            if (t == kNoIndex) continue;
            const uint32_t lt = g.last_fire[t];
            if (lt < tick && tick - lt <= HT) {
                float w = g.w[li];
                float tag = hb_clamp(g.tag[li] - ltd_inc, -1.0f, 1.0f);
                hb_capture(w, tag, dc, w_max);
                g.w[li] = w;
                g.tag[li] = tag;
                hb_atomic_add_u32(&g.ctr[2], 1u);
            }
        }
    }
}

HB_KERNEL k_hot_consolidate(DevEngram g, float decay, float capture, int sleeping, float prune_sleep, float w_max, float w_sum_max, float prune_norm) {
    const uint32_t E = g.E;
    if (E == 0) return;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const float cap = hb_clamp(capture, 0.0f, 1.0f);
    for (uint64_t i = tid; i < g.H; i += stride) {
        float wsum = 0.0f;
        for (uint32_t e = 0; e < E; ++e) {
            const size_t li = size_t(i) * E + e;
            const uint32_t t = g.target[li];
            if (t == kNoIndex) continue;
            float w = g.w[li];
            float tag = g.tag[li] * decay;
            const float tag_pre = tag;
            if (tag > 0.0f) w += (w_max - w) * cap * hb_clamp(tag, -1.0f, 1.0f);
            else if (tag < 0.0f) w += w * cap * hb_clamp(tag, -1.0f, 1.0f);
            tag *= (1.0f - cap);
            w = hb_clamp(w, 0.0f, w_max);
            if (sleeping && tag_pre > 0.02f) {
                w += (w_max - w) * 0.5f * hb_clamp(tag_pre, 0.0f, 1.0f);
                hb_atomic_add_u32(&g.ctr[4], 1u);
            }
            tag = fabsf(tag) < 1e-4f ? 0.0f : tag;
            if (w < prune_norm || (sleeping && w < prune_sleep && tag_pre < 0.02f)) {
                if (hb_atomic_cas_u32(&g.target[li], t, kNoIndex) == t) {
                    g.w[li] = 0.0f;
                    g.tag[li] = 0.0f;
                    hb_atomic_add_u32(&g.ctr[3], 1u);
                    continue;
                }
            }
            if (sleeping) {
                w = hb_clamp(w * 1.01f + 0.02f, 0.0f, w_max);
                hb_atomic_add_u32(&g.ctr[4], 1u);
            }
            g.w[li] = w;
            g.tag[li] = tag;
            wsum += w;
        }
        if (wsum > w_sum_max && wsum > 0.0f) {
            const float sc = w_sum_max / wsum;
            for (uint32_t e = 0; e < E; ++e) {
                const size_t li = size_t(i) * E + e;
                if (g.target[li] != kNoIndex) g.w[li] *= sc;
            }
        }
    }
}

HB_KERNEL k_move_block(DevHot h, DevField f, uint32_t block, uint32_t oldp, uint32_t newp, uint64_t seed) {
    const uint32_t j = threadIdx.x;
    if (j == 0) {
        f.hot_n[oldp] -= h.block;
        f.hot_n[newp] += h.block;
        f.c_cnt[oldp] += uint64_t(h.block);
        f.c_cnt[newp] -= uint64_t(h.block);
        h.block_pop[block] = newp;
    }
    if (j >= h.block) return;
    const uint64_t i = uint64_t(block) * uint64_t(h.block) + uint64_t(j);
    h.h_pop[i] = newp;
    h.v[i] = -70.0f + (hb_h01(hb_hash(seed + i * kH1)) - 0.5f) * 6.0f;
    h.w[i] = 0.0f;
    h.ge[i] = 0.0f;
    h.gn[i] = 0.0f;
    h.gi[i] = 0.0f;
    h.dep[i] = 1.0f;
    h.refr[i] = 0;
    if (h.l_target && h.l_w && h.learn_slots > 0) {
        for (uint32_t e = 0; e < h.learn_slots; ++e) {
            const size_t li = size_t(i) * size_t(h.learn_slots) + e;
            h.l_target[li] = kNoIndex;
            h.l_w[li] = 0.0f;
        }
    }
}

}
