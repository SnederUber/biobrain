#pragma once

#include <array>
#include <cstdint>
#include <vector>
#include "biobrain/hh.hpp"
#include "biobrain/half.hpp"
#include "biobrain/math.hpp"

namespace bio {

constexpr uint32_t kNoIndex = 0xffffffffu;

enum NeuronFlag : uint8_t {
    NF_Excitatory = 1u << 0,
    NF_Newborn = 1u << 1,
    NF_CoreCircuit = 1u << 2,
    NF_Inhibitory = 1u << 3,
    NF_RefractoryLock = 1u << 4
};

struct NeuronState {
    int cap = 0;
    int n = 0;

    std::vector<float> v, m, h, ngate, cgate;
    std::vector<float> g_ampa, g_nmda, g_gaba, g_gabab;
    std::vector<float> gna, gk, gca, gkca, gl, cm;
    std::vector<float> gax;
    std::vector<float> i_ext, ca_conc, last_spike_ms, post_trace, rate_lp, myelin, el_mem;
    std::vector<uint32_t> voxel;
    std::vector<int32_t> last_spike_tick;
    std::vector<uint32_t> out_head, in_head;
    std::vector<uint8_t> region, layer, cell_class, group, flags, newborn, spiked;
    std::vector<uint16_t> column, axon_delay_ticks, init_delay_ticks;

    void allocate(int capacity);
    void reset_neuron(int i);
    uint64_t memory_bytes() const;

    inline size_t c4(int i, int comp) const { return size_t(i) * 4u + size_t(comp); }
    inline size_t c3(int i, int link) const { return size_t(i) * 3u + size_t(link); }
};

enum SynFlagBits : uint16_t {
    SF_Active = 1u << 0,
    SF_KindShift = 1,
    SF_KindMask = 3u << 1,
    SF_CompShift = 3,
    SF_CompMask = 3u << 3,
    SF_Plastic = 1u << 5,
    SF_Innate = 1u << 6,
    SF_Newborn = 1u << 7,
    SF_Myelinated = 1u << 8
};

inline uint16_t pack_syn_flags(bool active, SynKind kind, int tcomp, bool plastic, bool innate, bool newborn) {
    uint16_t f = 0;
    if (active) f |= SF_Active;
    f |= uint16_t((uint16_t(kind) & 3u) << SF_KindShift);
    f |= uint16_t((uint16_t(tcomp) & 3u) << SF_CompShift);
    if (plastic) f |= SF_Plastic;
    if (innate) f |= SF_Innate;
    if (newborn) f |= SF_Newborn;
    return f;
}

inline bool syn_is_active(uint16_t f) { return (f & SF_Active) != 0; }
inline SynKind syn_kind(uint16_t f) { return static_cast<SynKind>((f & SF_KindMask) >> SF_KindShift); }
inline int syn_comp(uint16_t f) { return int((f & SF_CompMask) >> SF_CompShift); }
inline bool syn_is_plastic(uint16_t f) { return (f & SF_Plastic) != 0; }
inline bool syn_is_innate(uint16_t f) { return (f & SF_Innate) != 0; }

struct SynapsePool {
    uint64_t capacity = 0;
    uint64_t next_fresh = 0;
    uint64_t active_count = 0;
    uint64_t total_created = 0;
    uint64_t total_removed = 0;

    std::vector<uint32_t> pre, post, next_out, next_in;
    std::vector<uint16_t> w, w_nmda, delay, tag, trace_pre, trace_post, usage, astro, birth, flags, myelin, reserved;
    std::vector<uint32_t> free_stack;

    void allocate(uint64_t cap);
    uint32_t add(NeuronState& ns, uint32_t pre_id, uint32_t post_id, float w_ampa, float w_nmda_val,
                 uint16_t delay_ticks, SynKind kind, int tcomp, bool plastic, bool innate,
                 uint16_t astro_id, uint16_t birth_epoch);
    bool remove(NeuronState& ns, uint32_t slot, uint16_t current_epoch, bool protect_newborn);
    inline bool valid(uint32_t slot) const { return slot < next_fresh; }
    inline bool active(uint32_t slot) const { return slot < next_fresh && syn_is_active(flags[slot]); }
    inline float weight(uint32_t slot) const { return half_to_float(w[slot]); }
    inline void set_weight(uint32_t slot, float val) { w[slot] = float_to_half(clampf(val, 0.0f, 0.5f)); }
    inline float weight_nmda(uint32_t slot) const { return half_to_float(w_nmda[slot]); }
    inline void set_weight_nmda(uint32_t slot, float val) { w_nmda[slot] = float_to_half(clampf(val, 0.0f, 0.5f)); }
    uint64_t payload_bytes() const;
    uint64_t reverse_bytes(int neuron_cap) const;
};

struct ChemParams {
    float diff_rate[kChemCount];
    float decay_tau_ms[kChemCount];
};

inline ChemParams default_chem_params() {
    ChemParams p{};
    p.diff_rate[0] = 0.155f;
    p.diff_rate[1] = 0.175f;
    p.diff_rate[2] = 0.165f;
    p.diff_rate[3] = 0.105f;
    p.diff_rate[4] = 0.070f;
    p.diff_rate[5] = 0.135f;
    p.decay_tau_ms[0] = 2600.0f;
    p.decay_tau_ms[1] = 1900.0f;
    p.decay_tau_ms[2] = 2100.0f;
    p.decay_tau_ms[3] = 5200.0f;
    p.decay_tau_ms[4] = 14000.0f;
    p.decay_tau_ms[5] = 1.0e12f;
    return p;
}

class ChemistryGrid {
public:
    int g = 0;
    uint32_t voxel_count = 0;
    std::vector<uint16_t> cur, nxt;
    ChemParams params;

    void allocate(int grid);
    inline uint32_t vidx(int x, int y, int z) const { return uint32_t((size_t(z) * g + size_t(y)) * g + size_t(x)); }
    inline float get(uint32_t voxel, int chem) const { return half_to_float(cur[size_t(voxel) * kChemCount + chem]); }
    inline void add(uint32_t voxel, int chem, float amount) {
        size_t k = size_t(voxel) * kChemCount + chem;
        float val = half_to_float(cur[k]) + amount;
        cur[k] = float_to_half(clampf(val, 0.0f, 60.0f));
    }
    void diffuse(float dt_ms, bool clear_mode = false);
    float mean(int chem) const;
    void clear_channel(int chem);
    std::array<float, kChemCount> sample(uint32_t voxel) const;
};

}
