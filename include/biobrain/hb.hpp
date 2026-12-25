#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define HB_HD __host__ __device__
#else
#define HB_HD
#endif

namespace bio::hb {

constexpr uint32_t kStats = 8;
constexpr uint32_t kPartialStride = 8;
constexpr uint32_t kMaxBlocks = 512;
constexpr uint32_t kBlockThreads = 256;
constexpr uint32_t kChemStats = 5;
constexpr uint32_t kMotorCount = 10;
constexpr uint32_t kStatRateCold = 0;
constexpr uint32_t kStatColdN = 1;
constexpr uint32_t kStatRateWarm = 2;
constexpr uint32_t kStatWarmN = 3;
constexpr uint32_t kStatRateHot = 4;
constexpr uint32_t kStatHotN = 5;
constexpr uint32_t kStatSpikesCold = 6;
constexpr uint32_t kStatRateMax = 7;

HB_HD inline float hb_clamp(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

HB_HD inline float hb_pi() {
    return 3.14159265358979323846f;
}

HB_HD inline void hb_mpr_step(float& v, float& r, float drive, float eta, float delta, float tau_ms, float dt_ms) {
    int nsub = dt_ms > 2.0f ? int(dt_ms / 2.0f + 0.999f) : 1;
    const float h = dt_ms / float(nsub) / tau_ms;
    const float a = eta + drive;
    float x = hb_pi() * tau_ms * r * 0.001f;
    for (int s = 0; s < nsub; ++s) {
        const float k1v = v * v + a - x * x;
        const float k1x = delta + 2.0f * x * v;
        const float vm = hb_clamp(v + 0.5f * h * k1v, -60.0f, 60.0f);
        const float xm = hb_clamp(x + 0.5f * h * k1x, 0.0f, 20.0f);
        const float k2v = vm * vm + a - xm * xm;
        const float k2x = delta + 2.0f * xm * vm;
        v = hb_clamp(v + h * k2v, -60.0f, 60.0f);
        x = hb_clamp(x + h * k2x, 0.0f, 20.0f);
    }
    r = hb_clamp(1000.0f * x / (hb_pi() * tau_ms), 0.0f, 500.0f);
}

struct WarmEv {
    uint32_t target = 0;
    float w = 0.0f;
};

struct HotEv {
    uint32_t target = 0;
    float w = 0.0f;
    float wn = 0.0f;
};

struct DevField {
    uint32_t M = 0;
    uint32_t T = 0;
    uint32_t D = 0;
    uint64_t P = 0;
    float* v = nullptr;
    float* r = nullptr;
    float* w = nullptr;
    float* s = nullptr;
    float* iext = nullptr;
    float* rlp = nullptr;
    float* rsrc = nullptr;
    float* proj_e = nullptr;
    float* proj_i = nullptr;
    float* mod_sal = nullptr;
    float* mod_sal_tmp = nullptr;
    float* motor_out = nullptr;
    uint64_t* c_cnt = nullptr;
    const uint64_t* pop_total = nullptr;
    const uint32_t* warm_n = nullptr;
    uint32_t* hot_n = nullptr;
    uint32_t* w_acc = nullptr;
    uint32_t* h_acc = nullptr;
    const uint64_t* mod_neurons = nullptr;
    const uint8_t* mod_region = nullptr;
    const uint32_t* reg_mod_off = nullptr;
    const uint32_t* reg_mod_cnt = nullptr;
    const int32_t* couple_src = nullptr;
    const float* couple_w = nullptr;
    const float* tk = nullptr;
    const float* t_eta = nullptr;
    const float* t_delta = nullptr;
    const float* t_tau = nullptr;
    const float* t_adap = nullptr;
    const float* t_tauadap = nullptr;
};

struct DevChem {
    uint32_t M = 0;
    float* chem = nullptr;
    const uint32_t* reg_mod_off = nullptr;
    const uint32_t* reg_mod_cnt = nullptr;
    uint32_t brainstem_region = 6;
    uint32_t amyg_region = 5;
};

struct SensoryArgs {
    const float* thal_drive = nullptr;
    uint32_t thal_off = 0;
    uint32_t thal_cnt = 0;
    uint32_t thal_type = 2;
    uint32_t sensory_type = 10;
    uint32_t pyramidal_type = 0;
    uint32_t neuro_type = 8;
    uint32_t motor_type = 9;
    uint32_t amyg_region = 5;
    uint32_t brainstem_region = 6;
    float hypo = 0.0f;
    float stem = 0.0f;
};

struct DevWarm {
    uint64_t n = 0;
    uint32_t T = 0;
    uint32_t fanout = 0;
    uint32_t depth = 0;
    uint32_t max_spikes = 0;
    uint32_t cap = 0;
    uint32_t D = 0;
    float* v = nullptr;
    float* ge = nullptr;
    float* gi = nullptr;
    float* ad = nullptr;
    const float* c_rlp = nullptr;
    uint32_t* w_acc = nullptr;
    const uint32_t* pop = nullptr;
    uint8_t* refr = nullptr;
    const int32_t* couple_src = nullptr;
    const float* couple_w = nullptr;
    const uint32_t* reg_mod_off = nullptr;
    const uint32_t* reg_mod_cnt = nullptr;
    const uint8_t* mod_region = nullptr;
    const uint32_t* warm_n = nullptr;
    const uint64_t* warm_mod_off = nullptr;
    WarmEv* ring = nullptr;
    uint32_t* ring_cnt = nullptr;
    uint32_t* spike_list = nullptr;
    uint32_t* spike_count = nullptr;
    uint32_t* overflow = nullptr;
    const uint32_t* ring_off = nullptr;
    const uint16_t* ring_n = nullptr;
    float* partials = nullptr;
    float* syn_w = nullptr;
};

struct DevEdge {
    uint32_t M = 0;
    uint32_t T = 0;
    uint32_t D = 0;
    float* w = nullptr;
    int32_t* src = nullptr;
    float* e = nullptr;
    const float* row = nullptr;
    float* act = nullptr;
    const uint8_t* mod_region = nullptr;
    const uint32_t* reg_mod_off = nullptr;
    const uint32_t* reg_mod_cnt = nullptr;
    const float* s = nullptr;
    const uint64_t* pop_total = nullptr;
    const uint64_t* mod_neurons = nullptr;
    uint32_t* ctr = nullptr;
};

struct DevEngram {
    uint64_t H = 0;
    uint32_t E = 0;
    uint32_t T = 0;
    uint32_t max_spikes = 0;
    uint32_t hist_ticks = 8;
    uint32_t* target = nullptr;
    float* w = nullptr;
    float* tag = nullptr;
    const uint32_t* h_pop = nullptr;
    const uint32_t* spike_list = nullptr;
    const uint32_t* spike_count = nullptr;
    uint32_t* hist = nullptr;
    uint32_t* hist_cnt = nullptr;
    uint32_t* last_fire = nullptr;
    uint32_t* ctr = nullptr;
};

struct DevHot {
    uint64_t n = 0;
    uint32_t T = 0;
    uint32_t M = 0;
    uint32_t fanout = 0;
    uint32_t proc_fanout = 0;
    uint32_t learn_slots = 0;
    uint32_t depth = 0;
    uint32_t max_spikes = 0;
    uint32_t cap = 0;
    uint32_t D = 0;
    uint32_t block = 256;
    uint32_t* l_target = nullptr;
    float* l_w = nullptr;
    float* syn_w = nullptr;
    uint32_t* last_fire = nullptr;
    float* v = nullptr;
    float* w = nullptr;
    float* ge = nullptr;
    float* gn = nullptr;
    float* gi = nullptr;
    float* dep = nullptr;
    const float* c_rlp = nullptr;
    uint32_t* h_acc = nullptr;
    uint32_t* h_pop = nullptr;
    uint8_t* refr = nullptr;
    uint32_t* block_pop = nullptr;
    uint32_t* block_mod = nullptr;
    const uint32_t* mod_hot_off = nullptr;
    const uint32_t* mod_hot_list = nullptr;
    const int32_t* couple_src = nullptr;
    const float* couple_w = nullptr;
    const uint32_t* reg_mod_off = nullptr;
    const uint32_t* reg_mod_cnt = nullptr;
    const uint8_t* mod_region = nullptr;
    HotEv* ring = nullptr;
    uint32_t* ring_cnt = nullptr;
    uint32_t* spike_list = nullptr;
    uint32_t* spike_count = nullptr;
    uint32_t* overflow = nullptr;
    const uint32_t* ring_off = nullptr;
    const uint16_t* ring_n = nullptr;
};

constexpr uint32_t kNoIndex = 0xffffffffu;

int hb_cpu_clear_u32(uint32_t* p, uint32_t n);
int hb_cpu_clear_f32(float* p, uint32_t n);
int hb_cpu_field_sensory(DevField f, SensoryArgs a);
int hb_cpu_field_src(DevField f, float dt_ms, float* partials);
int hb_cpu_field_proj(DevField f);
int hb_cpu_field_mpr(DevField f, float dt_ms, float gain_f, float inh_f, uint32_t tick, float* partials);
int hb_cpu_field_salience(DevField f);
int hb_cpu_stats_reduce(const float* partials, uint32_t blocks, float* out, uint32_t count, uint32_t max_slot);
int hb_cpu_motor_decode(DevField f);
int hb_cpu_chem_step(DevChem c, float dt_ms, int ablate_da, int ablate_ach, float* partials);
int hb_cpu_ring_counts(uint32_t* ring_cnt, uint32_t depth, uint32_t tick, const uint32_t* spike_count, uint32_t max_spikes);
int hb_cpu_warm_step(DevWarm w, float dt_ms, float drive_gain, uint32_t tick);
int hb_cpu_warm_emit(DevWarm w, uint32_t tick);
int hb_cpu_warm_deliver(DevWarm w, uint32_t tick, float syn_gain);
int hb_cpu_hot_step(DevHot h, float dt_ms, float drive_gain, uint32_t tick);
int hb_cpu_hot_emit(DevHot h, uint32_t tick);
int hb_cpu_hot_deliver(DevHot h, uint32_t tick, float syn_gain);
int hb_cpu_move_block(DevHot h, DevField f, uint32_t block, uint32_t oldp, uint32_t newp, uint64_t seed);
int hb_cpu_chem_release(float* chem, uint32_t m0, uint32_t mc, uint32_t chem_index, float amount);
int hb_cpu_mod_act(DevEdge e);
int hb_cpu_learn_edges(DevEdge e, float dt_ms, float da, float cap, float wlo, float whi, float elig_decay);
int hb_cpu_scale_rows(DevEdge e);
int hb_cpu_rewire_edges(DevEdge e, uint64_t seed, float prob, float w_new, float w_low);
int hb_cpu_hot_hist(DevEngram g, uint32_t tick);
int hb_cpu_hot_learn(DevEngram g, float da, float cap, float ltp_inc, float ltd_inc, float w_init, float w_max, uint32_t tick);
int hb_cpu_hot_consolidate(DevEngram g, float decay, float capture, int sleeping, float prune_sleep, float w_max, float w_sum_max, float prune_norm);

int hb_gpu_clear_u32(uint32_t* p, uint32_t n);
int hb_gpu_clear_f32(float* p, uint32_t n);
int hb_gpu_field_sensory(DevField f, SensoryArgs a);
int hb_gpu_field_src(DevField f, float dt_ms, float* partials);
int hb_gpu_field_proj(DevField f);
int hb_gpu_field_mpr(DevField f, float dt_ms, float gain_f, float inh_f, uint32_t tick, float* partials);
int hb_gpu_field_salience(DevField f);
int hb_gpu_stats_reduce(const float* partials, uint32_t blocks, float* out, uint32_t count, uint32_t max_slot);
int hb_gpu_motor_decode(DevField f);
int hb_gpu_chem_step(DevChem c, float dt_ms, int ablate_da, int ablate_ach, float* partials);
int hb_gpu_ring_counts(uint32_t* ring_cnt, uint32_t depth, uint32_t tick, const uint32_t* spike_count, uint32_t max_spikes);
int hb_gpu_warm_step(DevWarm w, float dt_ms, float drive_gain, uint32_t tick);
int hb_gpu_warm_emit(DevWarm w, uint32_t tick);
int hb_gpu_warm_deliver(DevWarm w, uint32_t tick, float syn_gain);
int hb_gpu_hot_step(DevHot h, float dt_ms, float drive_gain, uint32_t tick);
int hb_gpu_hot_emit(DevHot h, uint32_t tick);
int hb_gpu_hot_deliver(DevHot h, uint32_t tick, float syn_gain);
int hb_gpu_move_block(DevHot h, DevField f, uint32_t block, uint32_t oldp, uint32_t newp, uint64_t seed);
int hb_gpu_chem_release(float* chem, uint32_t m0, uint32_t mc, uint32_t chem_index, float amount);
int hb_gpu_mod_act(DevEdge e);
int hb_gpu_learn_edges(DevEdge e, float dt_ms, float da, float cap, float wlo, float whi, float elig_decay);
int hb_gpu_scale_rows(DevEdge e);
int hb_gpu_rewire_edges(DevEdge e, uint64_t seed, float prob, float w_new, float w_low);
int hb_gpu_hot_hist(DevEngram g, uint32_t tick);
int hb_gpu_hot_learn(DevEngram g, float da, float cap, float ltp_inc, float ltd_inc, float w_init, float w_max, uint32_t tick);
int hb_gpu_hot_consolidate(DevEngram g, float decay, float capture, int sleeping, float prune_sleep, float w_max, float w_sum_max, float prune_norm);
void hb_gpu_set_stream(void* s);

struct Api {
    int (*clear_u32)(uint32_t*, uint32_t);
    int (*clear_f32)(float*, uint32_t);
    int (*field_sensory)(DevField, SensoryArgs);
    int (*field_src)(DevField, float, float*);
    int (*field_proj)(DevField);
    int (*field_mpr)(DevField, float, float, float, uint32_t, float*);
    int (*field_salience)(DevField);
    int (*stats_reduce)(const float*, uint32_t, float*, uint32_t, uint32_t);
    int (*motor_decode)(DevField);
    int (*chem_step)(DevChem, float, int, int, float*);
    int (*chem_release)(float*, uint32_t, uint32_t, uint32_t, float);
    int (*ring_counts)(uint32_t*, uint32_t, uint32_t, const uint32_t*, uint32_t);
    int (*warm_step)(DevWarm, float, float, uint32_t);
    int (*warm_emit)(DevWarm, uint32_t);
    int (*warm_deliver)(DevWarm, uint32_t, float);
    int (*hot_step)(DevHot, float, float, uint32_t);
    int (*hot_emit)(DevHot, uint32_t);
    int (*hot_deliver)(DevHot, uint32_t, float);
    int (*move_block)(DevHot, DevField, uint32_t, uint32_t, uint32_t, uint64_t);
    int (*mod_act)(DevEdge);
    int (*learn_edges)(DevEdge, float, float, float, float, float, float);
    int (*scale_rows)(DevEdge);
    int (*rewire_edges)(DevEdge, uint64_t, float, float, float);
    int (*hot_hist)(DevEngram, uint32_t);
    int (*hot_learn)(DevEngram, float, float, float, float, float, float, uint32_t);
    int (*hot_consolidate)(DevEngram, float, float, int, float, float, float, float);
};

const Api& cpu_api();
const Api& gpu_api();

}
