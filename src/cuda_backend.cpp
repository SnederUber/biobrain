#include "biobrain/cuda_bridge.hpp"
#include "biobrain/brain.hpp"
#include "biobrain/hh.hpp"
#include "biobrain/math.hpp"
#include "../cuda/kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace bio {

namespace {

using namespace bio::cuda;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}

template <typename T>
T* dev_alloc(size_t n) {
    if (n == 0) return nullptr;
    T* p = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "cudaMalloc");
    return p;
}

template <typename T>
void copy_h2d(T* d, const std::vector<T>& v) {
    if (d && !v.empty()) check(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "copy H2D");
}

template <typename T>
void copy_d2h(T* d, std::vector<T>& v) {
    if (d && !v.empty()) check(cudaMemcpy(v.data(), d, v.size() * sizeof(T), cudaMemcpyDeviceToHost), "copy D2H");
}

struct Ctx {
    bool ready = false;
    cudaStream_t stream = nullptr;
    DevNeurons dn;
    DevSynapses ds;
    DevChem dc;
    DevGlia dg;
    DevGroups dgr;
    DevRing dr;
    float* d_place_px = nullptr;
    float* d_place_py = nullptr;
    float* d_place_mem = nullptr;
    float* d_spatial_state = nullptr;
    float* d_chem_stats = nullptr;
    int32_t* d_group_start = nullptr;
    int32_t* d_group_count = nullptr;
    int n_neurons = 0;
    int grid = 0;
    uint32_t voxels = 0;
    int32_t host_start[kGroupCount]{};
    int32_t host_count[kGroupCount]{};
    std::vector<float> host_group_current;
    float group_rate[kGroupCount]{};
    float group_activity[kGroupCount]{};
    float chem_mean[6]{};
    float adeno_burden = 0.0f;
    float goal_est_x = 5.0f;
    float goal_est_y = 5.0f;
    float goal_strength = 0.0f;
    float recall_drive = 0.0f;
    bool recall_active = false;
    double last_chem_ms = 0.0;
    uint32_t spikes_tick_host = 0;
    int replay_ticks = 0;
    int threads = 8;
};

std::unique_ptr<Ctx> g_ctx;

void free_device(Ctx& c) {
    auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fr(c.dn.v); fr(c.dn.m); fr(c.dn.h); fr(c.dn.ngate); fr(c.dn.cgate);
    fr(c.dn.g_ampa); fr(c.dn.g_nmda); fr(c.dn.g_gaba); fr(c.dn.g_gabab);
    fr(c.dn.gna); fr(c.dn.gk); fr(c.dn.gca); fr(c.dn.gkca); fr(c.dn.gl); fr(c.dn.cm); fr(c.dn.gax);
    fr(c.dn.i_ext); fr(c.dn.ca_conc); fr(c.dn.last_spike_ms); fr(c.dn.post_trace); fr(c.dn.rate_lp);
    fr(c.dn.myelin); fr(c.dn.el_mem); fr(c.dn.voxel); fr(c.dn.out_head); fr(c.dn.in_head);
    fr(c.dn.last_spike_tick); fr(c.dn.group); fr(c.dn.flags); fr(c.dn.spiked); fr(c.dn.axon_delay_ticks); fr(c.dn.init_delay_ticks);
    fr(c.ds.pre); fr(c.ds.post); fr(c.ds.next_out); fr(c.ds.next_in);
    fr(c.ds.w); fr(c.ds.w_nmda); fr(c.ds.delay); fr(c.ds.tag); fr(c.ds.trace_pre); fr(c.ds.trace_post);
    fr(c.ds.usage); fr(c.ds.astro); fr(c.ds.birth); fr(c.ds.flags); fr(c.ds.myelin); fr(c.ds.reserved);
    fr(c.dc.cur); fr(c.dc.nxt); fr(c.dc.accum);
    fr(c.dg.astro_voxel); fr(c.dg.astro_neuron); fr(c.dg.astro_ca); fr(c.dg.astro_gate);
    fr(c.dg.oligo_neuron); fr(c.dg.oligo_myelin); fr(c.dg.micro_neuron); fr(c.dg.prune_count);
    fr(c.dgr.start); fr(c.dgr.count); fr(c.dgr.current); fr(c.dgr.rate); fr(c.dgr.activity);
    fr(c.dr.events); fr(c.dr.counts); fr(c.dr.overflow); fr(c.dr.spikes_tick);
    fr(c.d_place_px); fr(c.d_place_py); fr(c.d_place_mem); fr(c.d_spatial_state); fr(c.d_chem_stats);
    fr(c.d_group_start); fr(c.d_group_count);
    if (c.stream) { cudaStreamDestroy(c.stream); c.stream = nullptr; }
    c.ready = false;
}

void allocate_device(Brain& b, Ctx& c) {
    c.n_neurons = b.neurons.n;
    c.grid = b.chemistry.g;
    c.voxels = b.chemistry.voxel_count;
    c.dn.n = b.neurons.n;
    auto al = [](auto*& p, const auto& v) { p = dev_alloc<std::remove_reference_t<decltype(*p)>>(v.size()); };
    al(c.dn.v, b.neurons.v); al(c.dn.m, b.neurons.m); al(c.dn.h, b.neurons.h); al(c.dn.ngate, b.neurons.ngate); al(c.dn.cgate, b.neurons.cgate);
    al(c.dn.g_ampa, b.neurons.g_ampa); al(c.dn.g_nmda, b.neurons.g_nmda); al(c.dn.g_gaba, b.neurons.g_gaba); al(c.dn.g_gabab, b.neurons.g_gabab);
    al(c.dn.gna, b.neurons.gna); al(c.dn.gk, b.neurons.gk); al(c.dn.gca, b.neurons.gca); al(c.dn.gkca, b.neurons.gkca);
    al(c.dn.gl, b.neurons.gl); al(c.dn.cm, b.neurons.cm); al(c.dn.gax, b.neurons.gax);
    al(c.dn.i_ext, b.neurons.i_ext); al(c.dn.ca_conc, b.neurons.ca_conc); al(c.dn.last_spike_ms, b.neurons.last_spike_ms);
    al(c.dn.post_trace, b.neurons.post_trace); al(c.dn.rate_lp, b.neurons.rate_lp); al(c.dn.myelin, b.neurons.myelin); al(c.dn.el_mem, b.neurons.el_mem);
    al(c.dn.voxel, b.neurons.voxel); al(c.dn.out_head, b.neurons.out_head); al(c.dn.in_head, b.neurons.in_head);
    al(c.dn.last_spike_tick, b.neurons.last_spike_tick); al(c.dn.group, b.neurons.group); al(c.dn.flags, b.neurons.flags); al(c.dn.spiked, b.neurons.spiked);
    al(c.dn.axon_delay_ticks, b.neurons.axon_delay_ticks); al(c.dn.init_delay_ticks, b.neurons.init_delay_ticks);
    c.ds.capacity = b.synapses.capacity;
    c.ds.next_fresh = b.synapses.next_fresh;
    al(c.ds.pre, b.synapses.pre); al(c.ds.post, b.synapses.post); al(c.ds.next_out, b.synapses.next_out); al(c.ds.next_in, b.synapses.next_in);
    al(c.ds.w, b.synapses.w); al(c.ds.w_nmda, b.synapses.w_nmda); al(c.ds.delay, b.synapses.delay); al(c.ds.tag, b.synapses.tag);
    al(c.ds.trace_pre, b.synapses.trace_pre); al(c.ds.trace_post, b.synapses.trace_post); al(c.ds.usage, b.synapses.usage);
    al(c.ds.astro, b.synapses.astro); al(c.ds.birth, b.synapses.birth); al(c.ds.flags, b.synapses.flags);
    al(c.ds.myelin, b.synapses.myelin); al(c.ds.reserved, b.synapses.reserved);
    c.dc.grid = b.chemistry.g;
    c.dc.voxels = b.chemistry.voxel_count;
    for (int k = 0; k < 6; ++k) { c.dc.diff[k] = b.chemistry.params.diff_rate[k]; c.dc.tau[k] = b.chemistry.params.decay_tau_ms[k]; }
    c.dc.cur = dev_alloc<uint16_t>(b.chemistry.cur.size());
    c.dc.nxt = dev_alloc<uint16_t>(b.chemistry.nxt.size());
    c.dc.accum = dev_alloc<float>(size_t(b.chemistry.voxel_count) * 6);
    c.dg.n_astro = uint32_t(b.glia.astrocytes.size());
    c.dg.n_oligo = uint32_t(b.glia.oligodendrocytes.size());
    c.dg.n_micro = uint32_t(b.glia.microglia.size());
    c.dg.astro_voxel = dev_alloc<uint32_t>(c.dg.n_astro);
    c.dg.astro_neuron = dev_alloc<uint32_t>(c.dg.n_astro);
    c.dg.astro_ca = dev_alloc<uint16_t>(c.dg.n_astro);
    c.dg.astro_gate = dev_alloc<uint16_t>(c.dg.n_astro);
    c.dg.oligo_neuron = dev_alloc<uint32_t>(c.dg.n_oligo);
    c.dg.oligo_myelin = dev_alloc<uint16_t>(c.dg.n_oligo);
    c.dg.micro_neuron = dev_alloc<uint32_t>(c.dg.n_micro);
    c.dg.prune_count = dev_alloc<uint32_t>(1);
    c.dgr.start = dev_alloc<int32_t>(kGroupCount);
    c.dgr.count = dev_alloc<int32_t>(kGroupCount);
    c.dgr.current = dev_alloc<float>(kGroupCount);
    c.dgr.rate = dev_alloc<float>(kGroupCount);
    c.dgr.activity = dev_alloc<float>(kGroupCount);
    c.dr.events = dev_alloc<uint32_t>(size_t(kRingTicks) * bio::kEventsPerTick);
    c.dr.counts = dev_alloc<uint32_t>(kRingTicks);
    c.dr.overflow = dev_alloc<uint32_t>(1);
    c.dr.spikes_tick = dev_alloc<uint32_t>(1);
    c.d_place_px = dev_alloc<float>(b.place_px.size());
    c.d_place_py = dev_alloc<float>(b.place_py.size());
    c.d_place_mem = dev_alloc<float>(b.place_mem.size());
    c.d_spatial_state = dev_alloc<float>(4);
    c.d_chem_stats = dev_alloc<float>(10);
    c.d_group_start = dev_alloc<int32_t>(kGroupCount);
    c.d_group_count = dev_alloc<int32_t>(kGroupCount);
    for (int g = 0; g < kGroupCount; ++g) {
        const auto& ids = b.groups[size_t(g)];
        c.host_start[g] = ids.empty() ? 0 : int32_t(ids.front());
        c.host_count[g] = int32_t(ids.size());
    }
    c.host_group_current.assign(kGroupCount, 0.0f);
    c.threads = b.config.threads > 0 ? int(b.config.threads) : 8;
}

void copy_state_to_device(Brain& b, Ctx& c) {
    c.dn.n = b.neurons.n;
    c.ds.next_fresh = b.synapses.next_fresh;
    copy_h2d(c.dn.v, b.neurons.v); copy_h2d(c.dn.m, b.neurons.m); copy_h2d(c.dn.h, b.neurons.h); copy_h2d(c.dn.ngate, b.neurons.ngate); copy_h2d(c.dn.cgate, b.neurons.cgate);
    copy_h2d(c.dn.g_ampa, b.neurons.g_ampa); copy_h2d(c.dn.g_nmda, b.neurons.g_nmda); copy_h2d(c.dn.g_gaba, b.neurons.g_gaba); copy_h2d(c.dn.g_gabab, b.neurons.g_gabab);
    copy_h2d(c.dn.gna, b.neurons.gna); copy_h2d(c.dn.gk, b.neurons.gk); copy_h2d(c.dn.gca, b.neurons.gca); copy_h2d(c.dn.gkca, b.neurons.gkca);
    copy_h2d(c.dn.gl, b.neurons.gl); copy_h2d(c.dn.cm, b.neurons.cm); copy_h2d(c.dn.gax, b.neurons.gax);
    copy_h2d(c.dn.i_ext, b.neurons.i_ext); copy_h2d(c.dn.ca_conc, b.neurons.ca_conc); copy_h2d(c.dn.last_spike_ms, b.neurons.last_spike_ms);
    copy_h2d(c.dn.post_trace, b.neurons.post_trace); copy_h2d(c.dn.rate_lp, b.neurons.rate_lp); copy_h2d(c.dn.myelin, b.neurons.myelin); copy_h2d(c.dn.el_mem, b.neurons.el_mem);
    copy_h2d(c.dn.voxel, b.neurons.voxel); copy_h2d(c.dn.out_head, b.neurons.out_head); copy_h2d(c.dn.in_head, b.neurons.in_head);
    copy_h2d(c.dn.last_spike_tick, b.neurons.last_spike_tick); copy_h2d(c.dn.group, b.neurons.group); copy_h2d(c.dn.flags, b.neurons.flags); copy_h2d(c.dn.spiked, b.neurons.spiked);
    copy_h2d(c.dn.axon_delay_ticks, b.neurons.axon_delay_ticks); copy_h2d(c.dn.init_delay_ticks, b.neurons.init_delay_ticks);
    copy_h2d(c.ds.pre, b.synapses.pre); copy_h2d(c.ds.post, b.synapses.post); copy_h2d(c.ds.next_out, b.synapses.next_out); copy_h2d(c.ds.next_in, b.synapses.next_in);
    copy_h2d(c.ds.w, b.synapses.w); copy_h2d(c.ds.w_nmda, b.synapses.w_nmda); copy_h2d(c.ds.delay, b.synapses.delay); copy_h2d(c.ds.tag, b.synapses.tag);
    copy_h2d(c.ds.trace_pre, b.synapses.trace_pre); copy_h2d(c.ds.trace_post, b.synapses.trace_post); copy_h2d(c.ds.usage, b.synapses.usage);
    copy_h2d(c.ds.astro, b.synapses.astro); copy_h2d(c.ds.birth, b.synapses.birth); copy_h2d(c.ds.flags, b.synapses.flags);
    copy_h2d(c.ds.myelin, b.synapses.myelin); copy_h2d(c.ds.reserved, b.synapses.reserved);
    copy_h2d(c.dc.cur, b.chemistry.cur); copy_h2d(c.dc.nxt, b.chemistry.nxt);
    check(cudaMemset(c.dc.accum, 0, size_t(b.chemistry.voxel_count) * 6 * sizeof(float)), "memset chem accum");
    {
        std::vector<uint32_t> av(c.dg.n_astro), an(c.dg.n_astro);
        std::vector<uint16_t> ac(c.dg.n_astro), ag(c.dg.n_astro);
        for (uint32_t i = 0; i < c.dg.n_astro; ++i) { av[i] = b.glia.astrocytes[i].voxel; an[i] = b.glia.astrocytes[i].neuron_anchor; ac[i] = b.glia.astrocytes[i].ca; ag[i] = b.glia.astrocytes[i].plasticity_gate; }
        copy_h2d(c.dg.astro_voxel, av); copy_h2d(c.dg.astro_neuron, an); copy_h2d(c.dg.astro_ca, ac); copy_h2d(c.dg.astro_gate, ag);
        std::vector<uint32_t> on(c.dg.n_oligo); std::vector<uint16_t> om(c.dg.n_oligo);
        for (uint32_t i = 0; i < c.dg.n_oligo; ++i) { on[i] = b.glia.oligodendrocytes[i].neuron; om[i] = b.glia.oligodendrocytes[i].myelin; }
        copy_h2d(c.dg.oligo_neuron, on); copy_h2d(c.dg.oligo_myelin, om);
        std::vector<uint32_t> mn(c.dg.n_micro);
        for (uint32_t i = 0; i < c.dg.n_micro; ++i) mn[i] = b.glia.microglia[i].neuron;
        copy_h2d(c.dg.micro_neuron, mn);
        check(cudaMemset(c.dg.prune_count, 0, sizeof(uint32_t)), "memset prune");
    }
    check(cudaMemcpy(c.dgr.start, c.host_start, sizeof(c.host_start), cudaMemcpyHostToDevice), "groups start");
    check(cudaMemcpy(c.dgr.count, c.host_count, sizeof(c.host_count), cudaMemcpyHostToDevice), "groups count");
    copy_h2d(c.d_place_px, b.place_px); copy_h2d(c.d_place_py, b.place_py); copy_h2d(c.d_place_mem, b.place_mem);
    float spatial[4] = {c.goal_est_x, c.goal_est_y, b.arena.x, b.arena.y};
    check(cudaMemcpy(c.d_spatial_state, spatial, sizeof(spatial), cudaMemcpyHostToDevice), "spatial state");
    check(cudaMemset(c.dr.counts, 0, kRingTicks * sizeof(uint32_t)), "ring counts");
    check(cudaMemset(c.dr.overflow, 0, sizeof(uint32_t)), "ring overflow");
    check(cudaMemset(c.dr.spikes_tick, 0, sizeof(uint32_t)), "spike counter");
    check(cudaMemset(c.d_chem_stats, 0, 10 * sizeof(float)), "chem stats");
}

float drive_value(const SensorFrame& s, GroupId g) {
    float sum = 0.0f;
    if (g == GroupId::RelayVisOn || g == GroupId::RelayVisOff || g == GroupId::RelayVisRg || g == GroupId::RelayVisBy) {
        for (int i = 0; i < SensorFrame::kRays; ++i) {
            if (g == GroupId::RelayVisOn) sum += s.vis_on[i];
            else if (g == GroupId::RelayVisOff) sum += s.vis_off[i];
            else if (g == GroupId::RelayVisRg) sum += std::max(0.0f, s.vis_rg[i]);
            else sum += std::max(0.0f, s.vis_by[i]);
        }
        return sum / float(SensorFrame::kRays);
    }
    if (g == GroupId::RelayAudio || g == GroupId::RelayAudioSpace) {
        for (int i = 0; i < SensorFrame::kBands; ++i) sum += s.audio_band[i];
        return sum / float(SensorFrame::kBands) * (g == GroupId::RelayAudioSpace ? std::fabs(s.audio_azimuth) : 1.0f);
    }
    if (g == GroupId::RelayOlfL) return s.olf_l;
    if (g == GroupId::RelayOlfR) return s.olf_r;
    if (g == GroupId::RelayTact) {
        for (float v : s.tact) sum += v;
        return clampf(sum, 0.0f, 1.5f);
    }
    if (g == GroupId::RelayProp) {
        for (float v : s.prop) sum += std::fabs(v);
        return sum * 0.25f;
    }
    return 0.0f;
}

inline size_t gi(GroupId g) { return static_cast<size_t>(g); }

float host_read_group(const Ctx& c, GroupId g) {
    return clampf(c.group_rate[gi(g)] / 55.0f, 0.0f, 1.0f);
}

float host_activity(const Ctx& c, GroupId g) { return c.group_activity[gi(g)]; }

void add_cur(float* gc, GroupId g, float v) { gc[gi(g)] += v; }

struct SpatialArgs {
    float px = 5.0f, py = 5.0f;
    float need = 0.0f;
    int want_recall = 0;
};

void update_internal_metrics(Brain& b) {
    BrainMetrics& m = b.metrics;
    const Arena& a = b.arena;
    m.hunger = clampf(1.0f - a.energy, 0.0f, 1.0f);
    m.pain = clampf(1.0f - a.integrity + a.sensors.pain * 0.18f, 0.0f, 1.0f);
    m.fatigue = clampf(m.adeno_burden / 0.018f, 0.0f, 1.0f);
    float sl = 0.0f;
    for (float v : a.sensors.vis_on) sl += v;
    for (float v : a.sensors.audio_band) sl += v * 2.0f;
    sl /= float(SensorFrame::kRays + SensorFrame::kBands * 2);
    float novelty = std::fabs(sl - m.prediction_error);
    m.prediction_error = 0.96f * m.prediction_error + 0.04f * sl;
    m.curiosity = clampf(0.28f + novelty * 1.2f + (1.0f - a.energy) * 0.22f, 0.0f, 1.0f);
}

void compute_group_currents(Brain& b, Ctx& c, float dt, SpatialArgs& sk) {
    float* gc = c.host_group_current.data();
    std::fill(c.host_group_current.begin(), c.host_group_current.end(), 0.0f);
    const Arena& a = b.arena;
    const SensorFrame& sf = a.sensors;
    const bool sleeping = b.metrics.sleeping;
    const GroupId sensory[] = {GroupId::RelayVisOn, GroupId::RelayVisOff, GroupId::RelayVisRg, GroupId::RelayVisBy,
                               GroupId::RelayAudio, GroupId::RelayAudioSpace, GroupId::RelayOlfL, GroupId::RelayOlfR,
                               GroupId::RelayTact, GroupId::RelayProp};
    for (GroupId g : sensory) add_cur(gc, g, clampf(drive_value(sf, g) * 0.62f, 0.0f, 0.60f));
    const float hunger = b.metrics.hunger;
    const float pain = b.metrics.pain;
    const float curio = b.metrics.curiosity;
    add_cur(gc, GroupId::HypEnergy, 0.06f + hunger * 0.34f);
    add_cur(gc, GroupId::HypPain, 0.08f + pain * 0.40f);
    add_cur(gc, GroupId::HypCuriosity, 0.08f + curio * 0.28f);
    add_cur(gc, GroupId::HypSleep, sleeping ? 0.30f : 0.0f);
    sk.px = a.x;
    sk.py = a.y;
    if (!sleeping) {
        float forage_l = sf.olf_l, forage_r = sf.olf_r;
        bool wall_block = a.contact[0] > 0.30f || a.contact[1] > 0.30f || a.contact[2] > 0.30f;
        float scent_sum = forage_l + forage_r;
        float presence = clampf(scent_sum * 3.5f, 0.0f, 1.0f);
        float steer = clampf((forage_l - forage_r) * hunger * 13.0f, -0.30f, 0.30f);
        float forage_bias = 0.32f + 0.08f * hunger;
        if (hunger > 0.28f) add_cur(gc, GroupId::CpgExplore, clampf(forage_bias + curio * 0.07f + presence * 0.10f, 0.0f, 0.50f));
        else add_cur(gc, GroupId::CpgExplore, clampf(0.29f + curio * 0.12f + presence * 0.10f, 0.0f, 0.45f));
        if (!wall_block && hunger > 0.28f && presence > 0.03f && std::fabs(steer) > 0.004f) {
            float mag = clampf(0.34f + std::fabs(steer) * 1.4f, 0.0f, 0.62f);
            add_cur(gc, steer > 0.0f ? GroupId::ReflexForageL : GroupId::ReflexForageR, mag);
        }
        float scent_turn = clampf((forage_l - forage_r) * 5.0f * presence, -0.34f, 0.34f);
        if (!wall_block) {
            if (scent_turn > 0.0f) add_cur(gc, GroupId::ReflexOrientL, scent_turn * 0.65f);
            else add_cur(gc, GroupId::ReflexOrientR, -scent_turn * 0.65f);
        }
        add_cur(gc, GroupId::ReflexWithdraw, clampf(pain * 1.1f, 0.0f, 0.65f));
        float orient_l = sf.visual_motion_left + sf.audio_space[0] + sf.audio_space[1];
        float orient_r = sf.visual_motion_right + sf.audio_space[4] + sf.audio_space[5];
        float salience = clampf(orient_l + orient_r, 0.0f, 1.5f);
        float odiff = orient_l - orient_r;
        double tt = b.time_ms * 0.001;
        float wander = std::sin(6.2831853 * tt / 2.35 + 0.7) * (0.22f + 0.26f * curio);
        if (sf.tact[0] > 0.35f) {
            float side = std::sin(6.2831853 * tt / 0.9);
            wander += (side >= 0.0f ? 1.0f : -1.0f) * 0.30f;
        }
        if (sf.tact[1] > 0.35f) wander += 0.25f;
        if (sf.tact[2] > 0.35f) wander -= 0.25f;
        float drive_l = clampf(odiff * 1.2f + std::max(0.0f, wander) * 0.55f, 0.0f, 0.60f);
        float drive_r = clampf(-odiff * 1.2f + std::max(0.0f, -wander) * 0.55f, 0.0f, 0.60f);
        if (wall_block) {
            if (b.time_ms - b.last_wall_flip_ms > 2400.0) { b.wall_turn_dir = -b.wall_turn_dir; b.last_wall_flip_ms = b.time_ms; }
            if (b.wall_turn_dir > 0) { drive_r = std::max(drive_r, 0.60f); drive_l = 0.0f; }
            else { drive_l = std::max(drive_l, 0.60f); drive_r = 0.0f; }
        }
        add_cur(gc, GroupId::ReflexOrientL, drive_l);
        add_cur(gc, GroupId::ReflexOrientR, drive_r);
        float babble = 0.28f + curio * 0.16f + (salience > 0.35f ? 0.05f : 0.0f);
        add_cur(gc, GroupId::CpgBabble, clampf(babble, 0.0f, 0.45f));

        float need = clampf((hunger - 0.20f) / 0.28f, 0.0f, 1.0f);
        float nose_scent = a.scent_at(a.nose_x(), a.nose_y());
        bool food_sensed = nose_scent > 0.055f || sf.olf_l > 0.05f || sf.olf_r > 0.05f;
        bool want_recall = need > 0.05f && c.goal_strength > 0.08f && !food_sensed;
        if (want_recall && !c.recall_active) ++b.metrics.recalls;
        c.recall_active = want_recall;
        c.recall_drive = want_recall ? need : 0.0f;
        sk.need = need;
        sk.want_recall = want_recall ? 1 : 0;
        if (want_recall) {
            float dx = c.goal_est_x - a.x;
            float dy = c.goal_est_y - a.y;
            float dist = std::sqrt(dx * dx + dy * dy);
            float err = wrap_angle(std::atan2(dy, dx) - a.theta);
            float aerr = std::fabs(err);
            float gain = clampf(need * 1.1f, 0.0f, 1.0f);
            float turn_mag = clampf(0.18f + 0.18f * aerr, 0.0f, 0.45f) * gain;
            if (aerr > 0.28f) add_cur(gc, err > 0.0f ? GroupId::ReflexOrientL : GroupId::ReflexOrientR, turn_mag);
            add_cur(gc, GroupId::NavSteer, 0.10f + 0.20f * clampf(aerr / 2.0f, 0.0f, 1.0f) * gain);
            if (aerr > 1.35f || dist < 0.30f) {
                gc[gi(GroupId::CpgExplore)] = std::max(0.0f, gc[gi(GroupId::CpgExplore)] - 0.30f * gain);
            } else {
                add_cur(gc, GroupId::CpgExplore, (0.10f + (dist > 0.5f ? 0.05f : 0.0f)) * gain);
            }
            if (dist < 0.42f) {
                c.goal_strength *= std::exp(-dt / 1400.0f);
                if (c.goal_strength < 0.02f) c.goal_strength = 0.0f;
            }
        }
        for (int act = 0; act < kActionCount; ++act) {
            add_cur(gc, static_cast<GroupId>(static_cast<uint8_t>(GroupId::Gpi0) + act), 0.72f);
            add_cur(gc, static_cast<GroupId>(static_cast<uint8_t>(GroupId::MotorChannel0) + act), 0.23f);
        }
        add_cur(gc, GroupId::Stn, 0.10f);
    } else {
        c.recall_active = false;
        c.recall_drive = 0.0f;
        sk.want_recall = 0;
        if (c.replay_ticks > 0) {
            add_cur(gc, GroupId::Ca3Core, 0.24f);
            add_cur(gc, GroupId::Ca1Core, 0.18f);
            --c.replay_ticks;
        }
    }
}

void process_arena_events_gpu(Brain& b, Ctx& c) {
    Arena& a = b.arena;
    if (a.events.empty()) return;
    const float dose = b.chem_dose_scale();
    int ablate = (b.config.ablate_dopamine ? 1 : 0) | (b.config.ablate_acetylcholine ? 2 : 0);
    auto release = [&](GroupId g, int chem, float amount) {
        int32_t begin = c.host_start[gi(g)], count = c.host_count[gi(g)];
        if (count <= 0) return;
        check(launch_chem_release_range(c.dn, c.dc, uint32_t(begin), uint32_t(begin + count), chem, amount * dose, c.stream), "chem release");
    };
    for (const ArenaEvent& ev : a.events) {
        if (ev.type == ArenaEvent::FoodEaten) {
            float expected = b.metrics.hunger * 0.18f;
            float rpe = ev.value - expected;
            b.metrics.prediction_error = 0.9f * b.metrics.prediction_error + 0.1f * std::fabs(rpe);
            float da_amt = clampf(rpe * 0.55f, 0.05f, 0.75f);
            if (!b.config.ablate_dopamine) release(GroupId::VtaDa, 0, da_amt);
            if (!b.config.ablate_acetylcholine) release(GroupId::BasalForebrainAch, 1, 0.45f);
            float ach = b.config.ablate_acetylcholine ? 0.0f : c.chem_mean[1];
            float da = b.config.ablate_dopamine ? 0.0f : c.chem_mean[0];
            float boost = (ach * 6.0f + da * 6.0f);
            if (boost < 0.0f) boost = 0.0f;
            if (boost > 4.0f) boost = 4.0f;
            float lr = 0.16f * (1.0f + boost);
            check(launch_encode_place(c.dn, c.d_place_px, c.d_place_py, c.d_place_mem, ev.x, ev.y, lr, c.stream), "encode place");
            c.goal_est_x = ev.x;
            c.goal_est_y = ev.y;
            c.goal_strength = clampf(c.goal_strength * 0.9f + 1.0f, 0.0f, 2.0f);
            b.goal_x = ev.x;
            b.goal_y = ev.y;
            b.goal_est_x = ev.x;
            b.goal_est_y = ev.y;
            ++b.metrics.memory_encodes;
        } else if (ev.type == ArenaEvent::Pain) {
            release(GroupId::LocusCoeruleus, 2, clampf(ev.value * 0.8f, 0.02f, 0.4f));
            release(GroupId::Hpa, 4, clampf(ev.value * 0.5f, 0.01f, 0.3f));
        } else if (ev.type == ArenaEvent::SoundOnset) {
            if (!b.config.ablate_acetylcholine) release(GroupId::BasalForebrainAch, 1, 0.22f);
        }
    }
    (void)ablate;
    a.clear_events();
}

void update_sleep_gpu(Brain& b, Ctx& c) {
    BrainMetrics& m = b.metrics;
    float burden = c.adeno_burden;
    m.adeno_burden = burden;
    if (!m.sleeping && burden > 0.016f && b.time_ms > 500.0) {
        b.set_sleeping(true);
        b.sleep_started_ms = b.time_ms;
        ++m.sleep_transitions;
        m.replay_events += 50;
        c.replay_ticks = 40;
    } else if (m.sleeping) {
        double dur = b.time_ms - b.sleep_started_ms;
        if (dur > 2500.0 && (burden < 0.005f || m.hunger > 0.82f || m.pain > 0.8f)) {
            b.set_sleeping(false);
            b.sleep_started_ms = -1.0;
            ++m.wake_transitions;
        }
    }
    if (m.sleeping) ++m.sleep_ticks;
    else ++m.awake_ticks;
}

void motor_and_arena_gpu(Brain& b, Ctx& c, float dt) {
    Arena& a = b.arena;
    if (b.metrics.sleeping) {
        a.step(MotorCommand{}, dt);
        return;
    }
    auto rg = [&](GroupId g) { return host_read_group(c, g); };
    MotorCommand m;
    m.forward = rg(GroupId::MotorForward);
    m.backward = rg(GroupId::MotorBackward);
    m.turn_left = rg(GroupId::MotorTurnLeft);
    m.turn_right = rg(GroupId::MotorTurnRight);
    m.gaze_left = rg(GroupId::MotorGazeLeft);
    m.gaze_right = rg(GroupId::MotorGazeRight);
    m.push = rg(GroupId::MotorPush);
    m.vocal_pitch = rg(GroupId::MotorVocalPitch);
    m.vocal_res = rg(GroupId::MotorVocalRes);
    m.vocal_amp = rg(GroupId::MotorVocalAmp);
    float hunger = b.metrics.hunger;
    float food_bias = clampf((a.sensors.olf_l + a.sensors.olf_r) * hunger * 0.08f, 0.0f, 0.12f);
    m.forward = clampf(m.forward + food_bias + a.sensors.tact[0] * 0.05f, 0.0f, 1.0f);
    m.backward = clampf(m.backward + a.sensors.pain * 0.15f, 0.0f, 1.0f);
    m.turn_left = clampf(m.turn_left, 0.0f, 1.0f);
    m.turn_right = clampf(m.turn_right, 0.0f, 1.0f);
    m.gaze_left = clampf(m.gaze_left, 0.0f, 1.0f);
    m.gaze_right = clampf(m.gaze_right, 0.0f, 1.0f);
    m.push = clampf(m.push, 0.0f, 1.0f);
    float bab = host_activity(c, GroupId::CpgBabble);
    if (m.vocal_amp < 0.04f && bab > 0.30f) {
        m.vocal_amp = clampf(bab * 0.45f, 0.0f, 0.5f);
        m.vocal_pitch = clampf(m.vocal_pitch + 0.25f, 0.05f, 0.95f);
        m.vocal_res = clampf(m.vocal_res + 0.20f, 0.05f, 0.95f);
    }
    a.step(m, dt);
}

bool gpu_step_impl(Brain& b, float dt) {
    Ctx& c = *g_ctx;
    uint32_t tick = uint32_t(b.tick);
    const bool sleeping = b.metrics.sleeping;
    if ((tick & 1u) == 0u) b.arena.update_senses();
    process_arena_events_gpu(b, c);
    update_internal_metrics(b);
    SpatialArgs sk;
    compute_group_currents(b, c, dt, sk);
    check(cudaMemcpyAsync(c.dgr.current, c.host_group_current.data(), kGroupCount * sizeof(float), cudaMemcpyHostToDevice, c.stream), "group current H2D");
    check(launch_decay_synaptic(c.dn, dt, c.stream), "decay synaptic");
    check(launch_deliver_bucket(c.dn, c.ds, c.dr, tick, c.stream), "deliver bucket");
    check(launch_apply_inputs(c.dn, c.dgr.current, c.d_place_px, c.d_place_py, c.d_place_mem, sk.px, sk.py, sk.need, sk.want_recall, c.stream), "apply inputs");
    check(launch_integrate(c.dn, dt, sleeping ? 1 : 0, tick, c.stream), "integrate");
    check(cudaMemsetAsync(c.dr.spikes_tick, 0, sizeof(uint32_t), c.stream), "reset spikes");
    float dose = b.chem_dose_scale();
    check(launch_emit_spikes(c.dn, c.ds, c.dc, c.dr, c.dgr, tick, dose, c.stream), "emit spikes");
    check(launch_group_reduce(c.dn, c.dgr, c.stream), "group reduce");
    check(launch_goal_estimate(c.dn, c.dgr, c.d_place_px, c.d_place_py, c.d_spatial_state, sk.px, sk.py, sk.want_recall, sk.need, dt, c.stream), "goal estimate");
    int ablate = (b.config.ablate_dopamine ? 1 : 0) | (b.config.ablate_acetylcholine ? 2 : 0);
    const float lr = float(std::min(b.config.learn_ratio, 1.0e4));
    if ((tick % 20u) == 0u) check(launch_plasticity(c.dn, c.ds, c.dc, c.dg, tick, dt * 20.0f * lr, ablate, c.stream), "plasticity");
    if ((tick % 5u) == 0u) check(launch_striatal_learning(c.dn, c.ds, c.dc, tick, dt * 5.0f * lr, ablate, c.stream), "striatal learning");
    if ((tick % 10u) == 0u) check(launch_glia_astro(c.dn, c.dc, c.dg, tick, c.stream), "astrocytes");
    if ((tick % 200u) == 0u) {
        check(launch_glia_oligo(c.dn, c.dg, tick, c.stream), "oligodendrocytes");
        check(launch_microglia_prune(c.dn, c.ds, c.dg, tick, c.stream), "microglia");
    }
    bool chem_due = false;
    double dt_chem = b.time_ms - c.last_chem_ms;
    if (dt_chem >= b.config.chem_dt_ms - 1.0e-6) {
        check(launch_chem_diffuse(c.dc, float(dt_chem), sleeping ? 1 : 0, c.stream), "chem diffuse");
        std::swap(c.dc.cur, c.dc.nxt);
        check(cudaMemsetAsync(c.d_chem_stats, 0, 10 * sizeof(float), c.stream), "chem stats zero");
        check(launch_chem_stats(c.dn, c.dc, c.d_chem_stats, c.stream), "chem stats");
        c.last_chem_ms = b.time_ms;
        chem_due = true;
    }
    check(cudaMemcpyAsync(c.group_rate, c.dgr.rate, kGroupCount * sizeof(float), cudaMemcpyDeviceToHost, c.stream), "group rate D2H");
    check(cudaMemcpyAsync(c.group_activity, c.dgr.activity, kGroupCount * sizeof(float), cudaMemcpyDeviceToHost, c.stream), "group activity D2H");
    check(cudaMemcpyAsync(&c.spikes_tick_host, c.dr.spikes_tick, sizeof(uint32_t), cudaMemcpyDeviceToHost, c.stream), "spike count D2H");
    float spatial[4] = {c.goal_est_x, c.goal_est_y, 0.0f, 0.0f};
    check(cudaMemcpyAsync(spatial, c.d_spatial_state, 4 * sizeof(float), cudaMemcpyDeviceToHost, c.stream), "spatial D2H");
    float chem_stats[10]{};
    if (chem_due) check(cudaMemcpyAsync(chem_stats, c.d_chem_stats, 10 * sizeof(float), cudaMemcpyDeviceToHost, c.stream), "chem stats D2H");
    check(cudaStreamSynchronize(c.stream), "stream sync");
    c.goal_est_x = spatial[0];
    c.goal_est_y = spatial[1];
    if (chem_due) {
        float vc = std::max(1.0f, chem_stats[6]);
        for (int k = 0; k < 6; ++k) c.chem_mean[k] = chem_stats[k] / vc;
        float ac = std::max(1.0f, chem_stats[8]);
        c.adeno_burden = chem_stats[7] / ac;
    }
    BrainMetrics& m = b.metrics;
    m.spikes += c.spikes_tick_host;
    m.spikes_last_tick = c.spikes_tick_host;
    m.mean_rate_hz = c.spikes_tick_host > 0 ? float(c.spikes_tick_host) * 1000.0f / (float(b.neurons.n) * dt) : 0.0f;
    m.mean_voltage = -65.0f;
    m.dopamine = c.chem_mean[0];
    m.acetylcholine = c.chem_mean[1];
    m.norepinephrine = c.chem_mean[2];
    m.serotonin = c.chem_mean[3];
    m.cortisol = c.chem_mean[4];
    m.adenosine = c.chem_mean[5];
    m.adeno_burden = c.adeno_burden;
    float gs = 0.0f, ms = 0.0f;
    for (int a = 0; a < kActionCount; ++a) {
        gs += c.group_rate[gi(static_cast<GroupId>(static_cast<uint8_t>(GroupId::Gpi0) + a))];
        ms += c.group_rate[gi(static_cast<GroupId>(static_cast<uint8_t>(GroupId::MotorChannel0) + a))];
    }
    m.gpi_rate = gs / float(kActionCount);
    m.m1_rate = ms / float(kActionCount);
    m.goal_x = b.goal_x;
    m.goal_y = b.goal_y;
    m.goal_est_x = c.goal_est_x;
    m.goal_est_y = c.goal_est_y;
    m.recall_drive = c.recall_drive;
    update_sleep_gpu(b, c);
    update_internal_metrics(b);
    motor_and_arena_gpu(b, c, dt);
    m.hunger = clampf(1.0f - b.arena.energy, 0.0f, 1.0f);
    m.pain = clampf(1.0f - b.arena.integrity, 0.0f, 1.0f);
    m.fatigue = clampf(c.adeno_burden / 0.018f, 0.0f, 1.0f);
    m.time_ms = b.time_ms;
    return true;
}

}

bool cuda_compiled() { return true; }

bool cuda_available() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return false;
    return count > 0;
}

bool cuda_initialize(Brain& b) {
    try {
        if (g_ctx) cuda_shutdown();
        auto c = std::make_unique<Ctx>();
        int count = 0;
        check(cudaGetDeviceCount(&count), "device count");
        if (count <= 0) return false;
        check(cudaSetDevice(0), "set device");
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0), "device properties");
        size_t free_b = 0, total_b = 0;
        check(cudaMemGetInfo(&free_b, &total_b), "mem info");
        uint64_t need = uint64_t(b.synapses.capacity) * 44ull + uint64_t(b.neurons.cap) * 420ull +
                        uint64_t(b.chemistry.cur.size()) * 4ull + uint64_t(b.chemistry.voxel_count) * 24ull +
                        size_t(kRingTicks) * bio::kEventsPerTick * 4ull + 256ull * 1024ull * 1024ull;
        if (free_b < need) {
            std::fprintf(stderr, "CUDA init: insufficient free VRAM (%zu MiB free, ~%llu MiB needed on %s)\n",
                         free_b / (1024 * 1024), static_cast<unsigned long long>(need / (1024 * 1024)), prop.name);
            return false;
        }
        check(cudaStreamCreate(&c->stream), "stream create");
        allocate_device(b, *c);
        c->goal_est_x = b.goal_est_x;
        c->goal_est_y = b.goal_est_y;
        c->goal_strength = 0.0f;
        c->last_chem_ms = b.time_ms;
        for (int k = 0; k < 6; ++k) c->chem_mean[k] = 0.0f;
        copy_state_to_device(b, *c);
        check(upload_gate_tables(gate_table_fine(), gate_table_coarse()), "gate tables");
        check(cudaDeviceSynchronize(), "init sync");
        c->ready = true;
        g_ctx = std::move(c);
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "CUDA init failed: %s\n", e.what());
        if (g_ctx) { free_device(*g_ctx); g_ctx.reset(); }
        return false;
    }
}

void cuda_shutdown() {
    if (!g_ctx) return;
    free_device(*g_ctx);
    g_ctx.reset();
}

bool cuda_step(Brain& b, float dt_ms) {
    if (!g_ctx || !g_ctx->ready) return false;
    try {
        return gpu_step_impl(b, dt_ms);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "CUDA step failed: %s\n", e.what());
        return false;
    }
}

bool cuda_upload_from_host(Brain& b) {
    if (!g_ctx || !g_ctx->ready) return false;
    try {
        Ctx& c = *g_ctx;
        c.goal_est_x = b.goal_est_x;
        c.goal_est_y = b.goal_est_y;
        c.goal_strength = b.goal_strength;
        c.last_chem_ms = b.time_ms;
        copy_state_to_device(b, c);
        check(cudaDeviceSynchronize(), "upload sync");
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "CUDA upload failed: %s\n", e.what());
        return false;
    }
}

bool cuda_sync_to_host(Brain& b) {
    if (!g_ctx || !g_ctx->ready) return false;
    try {
        Ctx& c = *g_ctx;
        check(cudaStreamSynchronize(c.stream), "sync stream");
        copy_d2h(c.dn.v, b.neurons.v); copy_d2h(c.dn.m, b.neurons.m); copy_d2h(c.dn.h, b.neurons.h); copy_d2h(c.dn.ngate, b.neurons.ngate); copy_d2h(c.dn.cgate, b.neurons.cgate);
        copy_d2h(c.dn.g_ampa, b.neurons.g_ampa); copy_d2h(c.dn.g_nmda, b.neurons.g_nmda); copy_d2h(c.dn.g_gaba, b.neurons.g_gaba); copy_d2h(c.dn.g_gabab, b.neurons.g_gabab);
        copy_d2h(c.dn.i_ext, b.neurons.i_ext); copy_d2h(c.dn.ca_conc, b.neurons.ca_conc); copy_d2h(c.dn.last_spike_ms, b.neurons.last_spike_ms);
        copy_d2h(c.dn.post_trace, b.neurons.post_trace); copy_d2h(c.dn.rate_lp, b.neurons.rate_lp); copy_d2h(c.dn.myelin, b.neurons.myelin);
        copy_d2h(c.dn.last_spike_tick, b.neurons.last_spike_tick); copy_d2h(c.dn.axon_delay_ticks, b.neurons.axon_delay_ticks);
        copy_d2h(c.dn.spiked, b.neurons.spiked);
        copy_d2h(c.dn.voxel, b.neurons.voxel); copy_d2h(c.dn.flags, b.neurons.flags);
        copy_d2h(c.ds.w, b.synapses.w); copy_d2h(c.ds.w_nmda, b.synapses.w_nmda); copy_d2h(c.ds.tag, b.synapses.tag);
        copy_d2h(c.ds.trace_pre, b.synapses.trace_pre); copy_d2h(c.ds.trace_post, b.synapses.trace_post);
        copy_d2h(c.ds.usage, b.synapses.usage); copy_d2h(c.ds.flags, b.synapses.flags);
        copy_d2h(c.ds.myelin, b.synapses.myelin); copy_d2h(c.ds.delay, b.synapses.delay);
        copy_d2h(c.dc.cur, b.chemistry.cur); copy_d2h(c.dc.nxt, b.chemistry.nxt);
        copy_d2h(c.d_place_mem, b.place_mem);
        {
            std::vector<uint16_t> ac(c.dg.n_astro), ag(c.dg.n_astro);
            copy_d2h(c.dg.astro_ca, ac); copy_d2h(c.dg.astro_gate, ag);
            for (uint32_t i = 0; i < c.dg.n_astro && i < b.glia.astrocytes.size(); ++i) { b.glia.astrocytes[i].ca = ac[i]; b.glia.astrocytes[i].plasticity_gate = ag[i]; }
            std::vector<uint16_t> om(c.dg.n_oligo);
            copy_d2h(c.dg.oligo_myelin, om);
            for (uint32_t i = 0; i < c.dg.n_oligo && i < b.glia.oligodendrocytes.size(); ++i) b.glia.oligodendrocytes[i].myelin = om[i];
            uint32_t pruned = 0;
            check(cudaMemcpy(&pruned, c.dg.prune_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "prune count");
            b.glia.prune_count = pruned;
        }
        check(cudaDeviceSynchronize(), "sync sync");
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "CUDA sync failed: %s\n", e.what());
        return false;
    }
}

}
