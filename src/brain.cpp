#include "biobrain/brain.hpp"
#include "biobrain/checkpoint.hpp"
#include "biobrain/math.hpp"
#include "biobrain/cuda_bridge.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace bio {

Brain::Brain() = default;

Brain::~Brain() {
    if (using_cuda) cuda_shutdown();
}

namespace {

constexpr uint32_t kCheckpointEndian = 0x01020304u;
constexpr float kVoxelScale = 1.0f;
constexpr uint32_t kSpikesPerTickMax = 1000000;
constexpr uint32_t kSpikeQueueReserve = 1u << 20;
constexpr float kRestingNoiseHz = 0.7f;
constexpr float kSynapticScale = 1.0f / 80.0f;
constexpr float kHomeostaticRateHz = 3.0f;

uint32_t group_index(GroupId g) {
    return static_cast<uint32_t>(g);
}

bool group_is_core(GroupId g) {
    return g != GroupId::None && g < GroupId::Count;
}

void add_spec(std::vector<NeuronTypeSpec>& specs, CellClass cls, Region region, uint8_t layer,
              GroupId group, bool excitatory, uint32_t count, bool core = true) {
    if (count == 0) return;
    NeuronTypeSpec spec;
    spec.cls = cls;
    spec.region = region;
    spec.layer = layer;
    spec.group = group_is_core(group) ? u8(group) : 0;
    spec.excitatory = excitatory;
    spec.core = core;
    spec.count = count;
    specs.push_back(spec);
}

uint64_t checked_bytes(uint64_t n, uint64_t b) {
    if (n != 0 && b > std::numeric_limits<uint64_t>::max() / n) throw std::runtime_error("memory plan overflow");
    return n * b;
}

float profile_conductance(const CellProfile& p, int comp, float density) {
    return density_to_us(density, p.area[comp]);
}

float voxel_distance(uint32_t a, uint32_t b, int g) {
    int ax = int(a % uint32_t(g));
    int ay = int((a / uint32_t(g)) % uint32_t(g));
    int az = int(a / uint32_t(g * g));
    int bx = int(b % uint32_t(g));
    int by = int((b / uint32_t(g)) % uint32_t(g));
    int bz = int(b / uint32_t(g * g));
    float dx = float(ax - bx), dy = float(ay - by), dz = float(az - bz);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

float inverse_distance(float d) {
    return 1.0f / (0.35f + d);
}

}

void Brain::initialize(const Config& cfg) {
    config = cfg;
    validate_config(config);
    if (config.threads == 0) {
        unsigned n = std::thread::hardware_concurrency();
        config.threads = n == 0 ? 1 : n;
    }
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    if (config.threads > 32) config.threads = 32;
    pool = std::make_unique<ThreadPool>(int(config.threads));
    uint64_t estimated = compute_memory_plan(config).total_bytes;
    if (estimated > 44ull * kGiB) throw std::runtime_error("estimated device memory exceeds 44 GiB; lower neurons, synapses, or grid");
    neurons.allocate(int(neuron_capacity_for(config)));
    synapses.allocate(synapse_capacity_for(config));
    chemistry.allocate(int(config.grid));
    glia.initialize(config.neurons, chemistry.voxel_count, synapse_capacity_for(config));
    event_buffer.reserve(size_t(config.neurons) / 4 + 4096);
    spike_events.reserve(kSpikeQueueReserve);
    active_ids.reserve(config.neurons);
    newborn_ids.reserve(4096);
    core_ids.reserve(config.neurons / 8);
    predicted_drive.assign(config.neurons, 0.0f);
    actual_drive.assign(config.neurons, 0.0f);
    short_term_neuromod.assign(config.neurons, 0.0f);
    last_rates.assign(config.neurons, 0.0f);
    in_sleep.assign(config.neurons, 0);
    Rng rng(config.seed);
    arena.init(config.seed);
    arena.configure_default_world(rng);
    initialize_layout();
    initialize_neurons();
    initialize_core_circuits();
    initialize_spatial_circuits();
    initialize_action_circuits();
    initialize_random_connectivity();
    initialize_chemistry();
    initialize_arena();
    initial_n = neurons.n;
    core_count = uint32_t(core_ids.size());
    metrics = BrainMetrics{};
    metrics.hunger = clampf(1.0f - arena.energy, 0.0f, 1.0f);
    metrics.pain = 1.0f - arena.integrity;
    metrics.curiosity = 0.5f;
    metrics.fatigue = 0.0f;
    last_chem_ms = 0.0;
    last_growth_ms = 0.0;
    initialized = true;
    if (config.require_cuda && !config.disable_cuda) {
        if (!bio::cuda_compiled() || !bio::cuda_available()) {
            throw std::runtime_error("CUDA backend requested but no usable CUDA device/runtime is available in this build");
        }
        if (!cuda_initialize(*this)) {
            throw std::runtime_error("CUDA backend failed to initialize on this device");
        }
        using_cuda = true;
        cuda_available = true;
    }
}

void Brain::initialize_layout() {
    layout = BrainLayout{};
    const double fraction[kRegionCount] = {0.55, 0.06, 0.10, 0.08, 0.12, 0.05, 0.04};
    uint32_t assigned = 0;
    std::array<double, kRegionCount> rem{};
    for (int r = 0; r < kRegionCount; ++r) {
        double exact = double(config.neurons) * fraction[r];
        uint32_t cnt = uint32_t(std::floor(exact));
        layout.counts[r] = cnt;
        rem[r] = exact - double(cnt);
        assigned += cnt;
    }
    while (assigned < config.neurons) {
        int best = 0;
        for (int r = 1; r < kRegionCount; ++r) if (rem[r] > rem[best]) best = r;
        ++layout.counts[best];
        rem[best] = -1.0;
        ++assigned;
    }
    uint32_t start = 0;
    for (int r = 0; r < kRegionCount; ++r) {
        layout.starts[r] = start;
        start += layout.counts[r];
        layout.ends[r] = start;
    }
}

struct TissueBlob {
    float cx, cy, cz;
    float rx, ry, rz;
};

static TissueBlob blob_for(uint8_t region, uint8_t group) {
    GroupId g = static_cast<GroupId>(group);
    if (g == GroupId::VtaDa) return {0.58f, 0.49f, 0.53f, 0.055f, 0.055f, 0.050f};
    if (g == GroupId::LocusCoeruleus) return {0.47f, 0.52f, 0.70f, 0.045f, 0.050f, 0.045f};
    if (g == GroupId::Raphe) return {0.45f, 0.47f, 0.68f, 0.045f, 0.050f, 0.045f};
    if (g == GroupId::BasalForebrainAch) return {0.39f, 0.41f, 0.52f, 0.050f, 0.050f, 0.050f};
    if (g == GroupId::V1Feature) return {0.30f, 0.34f, 0.36f, 0.080f, 0.080f, 0.060f};
    if (g == GroupId::A1Feature) return {0.56f, 0.30f, 0.36f, 0.080f, 0.080f, 0.060f};
    if (g == GroupId::SomatoFeature) return {0.48f, 0.56f, 0.34f, 0.080f, 0.080f, 0.060f};
    if (g == GroupId::AssocCortex || g == GroupId::Pfc || g == GroupId::PredTop || g == GroupId::PredErr)
        return {0.62f, 0.60f, 0.38f, 0.100f, 0.100f, 0.070f};
    if (g >= GroupId::MotorChannel0 && g <= GroupId::MotorChannelLast)
        return {0.44f, 0.62f, 0.38f, 0.090f, 0.080f, 0.060f};
    if (g >= GroupId::DgCore && g <= GroupId::SubiculumCore)
        return {0.34f, 0.38f, 0.55f, 0.100f, 0.090f, 0.100f};
    if (g >= GroupId::StriatumGo0 && g <= GroupId::Stn)
        return {0.61f, 0.50f, 0.50f, 0.110f, 0.110f, 0.095f};
    if (g == GroupId::CerebGranule || g == GroupId::PurkinjeCore || g == GroupId::DeepNuclei || g == GroupId::InferiorOlive)
        return {0.50f, 0.68f, 0.72f, 0.140f, 0.105f, 0.095f};
    if (g == GroupId::HypEnergy || g == GroupId::HypPain || g == GroupId::HypCuriosity || g == GroupId::HypSleep ||
        g == GroupId::Hpa || g == GroupId::AmygdalaPos || g == GroupId::AmygdalaNeg)
        return {0.42f, 0.52f, 0.58f, 0.075f, 0.080f, 0.075f};
    if (g >= GroupId::MotorForward && g <= GroupId::PredExpect)
        return {0.50f, 0.55f, 0.79f, 0.080f, 0.090f, 0.085f};
    switch (static_cast<Region>(region)) {
        case Region::Neocortex: return {0.50f, 0.50f, 0.36f, 0.360f, 0.360f, 0.200f};
        case Region::Thalamus: return {0.50f, 0.46f, 0.50f, 0.110f, 0.120f, 0.090f};
        case Region::Hippocampus: return {0.34f, 0.38f, 0.55f, 0.100f, 0.090f, 0.100f};
        case Region::BasalGanglia: return {0.61f, 0.50f, 0.50f, 0.110f, 0.110f, 0.095f};
        case Region::Cerebellum: return {0.50f, 0.68f, 0.72f, 0.140f, 0.105f, 0.095f};
        case Region::AmygdalaHypothalamus: return {0.42f, 0.52f, 0.58f, 0.075f, 0.080f, 0.075f};
        case Region::Brainstem: return {0.50f, 0.55f, 0.79f, 0.080f, 0.090f, 0.085f};
        default: return {0.5f, 0.5f, 0.5f, 0.2f, 0.2f, 0.2f};
    }
}

static uint32_t sample_voxel(const TissueBlob& b, int grid, Rng& rng) {
    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
    for (int tries = 0; tries < 16; ++tries) {
        dx = rng.uniform(-1.0f, 1.0f);
        dy = rng.uniform(-1.0f, 1.0f);
        dz = rng.uniform(-1.0f, 1.0f);
        if (dx * dx + dy * dy + dz * dz <= 1.0f) break;
    }
    float nx = clampf(b.cx + b.rx * dx, 0.0f, 1.0f);
    float ny = clampf(b.cy + b.ry * dy, 0.0f, 1.0f);
    float nz = clampf(b.cz + b.rz * dz, 0.0f, 1.0f);
    int xi = clampi(int(nx * float(grid - 1) + 0.5f), 0, grid - 1);
    int yi = clampi(int(ny * float(grid - 1) + 0.5f), 0, grid - 1);
    int zi = clampi(int(nz * float(grid - 1) + 0.5f), 0, grid - 1);
    return uint32_t((zi * grid + yi) * grid + xi);
}

void Brain::assign_neuron(uint32_t id, const NeuronTypeSpec& spec, Rng& rng) {
    if (id >= uint32_t(neurons.cap)) throw std::runtime_error("neuron allocation capacity exceeded");
    neurons.region[id] = uint8_t(spec.region);
    neurons.layer[id] = spec.layer;
    neurons.cell_class[id] = uint8_t(spec.cls);
    neurons.group[id] = spec.group;
    neurons.flags[id] = uint8_t((spec.excitatory ? NF_Excitatory : NF_Inhibitory) | (spec.core ? NF_CoreCircuit : 0));
    neurons.newborn[id] = 0;
    neurons.column[id] = uint16_t((id * 2654435761u) >> 20);
    neurons.voxel[id] = sample_voxel(blob_for(uint8_t(spec.region), spec.group), int(config.grid), rng);
    const CellProfile p = cell_profile(spec.cls);
    float hetero = clampf(1.0f + 0.16f * rng.normal(), 0.65f, 1.45f);
    neurons.el_mem[id] = p.el + rng.normal(0.0f, 1.8f);
    for (int c = 0; c < kComps; ++c) {
        size_t k = neurons.c4(int(id), c);
        float area_scale = clampf(1.0f + 0.12f * rng.normal(), 0.75f, 1.3f);
        neurons.gna[k] = profile_conductance(p, c, p.gna[c] * hetero);
        neurons.gk[k] = profile_conductance(p, c, p.gk[c] * hetero);
        neurons.gca[k] = profile_conductance(p, c, p.gca[c] * hetero);
        neurons.gkca[k] = profile_conductance(p, c, p.gkca[c] * hetero);
        neurons.gl[k] = profile_conductance(p, c, p.gl[c] * hetero);
        neurons.cm[k] = area_to_nf(p.area[c] * area_scale, p.cm_spec);
        neurons.v[k] = neurons.el_mem[id] + rng.normal(0.0f, 0.8f);
        neurons.m[k] = 0.05f;
        neurons.h[k] = 0.6f;
        neurons.ngate[k] = 0.32f;
        neurons.cgate[k] = 0.01f;
        neurons.g_ampa[k] = 0.0f;
        neurons.g_nmda[k] = 0.0f;
        neurons.g_gaba[k] = 0.0f;
        neurons.g_gabab[k] = 0.0f;
    }
    for (int k = 0; k < 3; ++k) neurons.gax[neurons.c3(int(id), k)] = p.gax[k] * hetero;
    neurons.i_ext[id] = 0.0f;
    neurons.ca_conc[id] = 0.0f;
    neurons.last_spike_ms[id] = -1000.0f;
    neurons.post_trace[id] = 0.0f;
    neurons.rate_lp[id] = 0.0f;
    neurons.myelin[id] = 0.0f;
    neurons.last_spike_tick[id] = -1000000;
    neurons.out_head[id] = kNoIndex;
    neurons.in_head[id] = kNoIndex;
    neurons.spiked[id] = 0;
    neurons.axon_delay_ticks[id] = uint16_t(rng.below(5) + 2);
    neurons.init_delay_ticks[id] = neurons.axon_delay_ticks[id];
    neurons.n = std::max(neurons.n, int(id + 1));
    if (spec.core) {
        core_ids.push_back(id);
        if (spec.group != 0 && spec.group < groups.size()) groups[spec.group].push_back(id);
    }
}

void Brain::initialize_neurons() {
    Rng rng(config.seed ^ 0x4e4555524f4eull);
    std::vector<NeuronTypeSpec> specs;
    specs.reserve(128);
    auto add = [&](CellClass c, Region r, uint8_t l, GroupId g, bool exc, uint32_t n) {
        add_spec(specs, c, r, l, g, exc, n, true);
    };
    uint32_t cortex = layout.counts[uint8_t(Region::Neocortex)];
    uint32_t thal = layout.counts[uint8_t(Region::Thalamus)];
    uint32_t hip = layout.counts[uint8_t(Region::Hippocampus)];
    uint32_t bg = layout.counts[uint8_t(Region::BasalGanglia)];
    uint32_t cereb = layout.counts[uint8_t(Region::Cerebellum)];
    uint32_t amyg = layout.counts[uint8_t(Region::AmygdalaHypothalamus)];
    uint32_t stem = layout.counts[uint8_t(Region::Brainstem)];

    uint32_t sensory_core = std::max(16u, cortex / 40u);
    uint32_t assoc_core = std::max(32u, cortex / 18u);
    uint32_t motor_core = std::max(32u, cortex / 28u);
    uint32_t pred_core = std::max(16u, cortex / 50u);
    uint32_t cortical_core = sensory_core * 3u + assoc_core + motor_core + pred_core * 2u;
    if (cortical_core > cortex * 3u / 5u) {
        float scale = float(cortex * 3u / 5u) / float(cortical_core);
        sensory_core = std::max(4u, uint32_t(sensory_core * scale));
        assoc_core = std::max(8u, uint32_t(assoc_core * scale));
        motor_core = std::max(8u, uint32_t(motor_core * scale));
        pred_core = std::max(4u, uint32_t(pred_core * scale));
    }
    add(CellClass::SensoryRelay, Region::Neocortex, 4, GroupId::V1Feature, true, sensory_core);
    add(CellClass::SensoryRelay, Region::Neocortex, 4, GroupId::A1Feature, true, sensory_core);
    add(CellClass::SensoryRelay, Region::Neocortex, 4, GroupId::SomatoFeature, true, sensory_core);
    add(CellClass::Pyramidal, Region::Neocortex, 2, GroupId::AssocCortex, true, assoc_core);
    add(CellClass::Pyramidal, Region::Neocortex, 3, GroupId::Pfc, true, std::max(8u, assoc_core / 4u));
    add(CellClass::Pyramidal, Region::Neocortex, 6, GroupId::PredTop, true, pred_core);
    add(CellClass::Interneuron, Region::Neocortex, 4, GroupId::PredErr, false, pred_core);
    for (int a = 0; a < kActionCount; ++a) {
        add(CellClass::Motor, Region::Neocortex, 5, static_cast<GroupId>(u8(GroupId::MotorChannel0) + a), true, std::max(4u, motor_core / kActionCount));
    }
    uint32_t thal_core = std::max(24u, thal / 10u);
    uint32_t relay_vis = thal_core / 4u;
    add(CellClass::ThalamicRelay, Region::Thalamus, 0, GroupId::RelayVisOn, true, relay_vis);
    add(CellClass::ThalamicRelay, Region::Thalamus, 0, GroupId::RelayVisOff, true, relay_vis);
    add(CellClass::ThalamicRelay, Region::Thalamus, 0, GroupId::RelayVisRg, true, relay_vis / 2u);
    add(CellClass::ThalamicRelay, Region::Thalamus, 0, GroupId::RelayVisBy, true, relay_vis - relay_vis / 2u);
    add(CellClass::ThalamicRelay, Region::Thalamus, 0, GroupId::RelayAudio, true, relay_vis);
    add(CellClass::ThalamicRelay, Region::Thalamus, 0, GroupId::RelayAudioSpace, true, relay_vis / 2u);
    add(CellClass::ThalamicRelay, Region::Thalamus, 0, GroupId::RelayOlfL, true, std::max(4u, relay_vis / 4u));
    add(CellClass::ThalamicRelay, Region::Thalamus, 0, GroupId::RelayOlfR, true, std::max(4u, relay_vis / 4u));
    add(CellClass::ThalamicRelay, Region::Thalamus, 0, GroupId::RelayTact, true, std::max(4u, relay_vis / 4u));
    add(CellClass::ThalamicRelay, Region::Thalamus, 0, GroupId::RelayProp, true, std::max(4u, relay_vis / 4u));
    add(CellClass::Interneuron, Region::Thalamus, 0, GroupId::None, false, std::max(8u, thal / 12u));
    uint32_t hip_core = std::max(32u, hip / 12u);
    add(CellClass::HippGranule, Region::Hippocampus, 0, GroupId::DgCore, true, hip_core / 3u);
    add(CellClass::HippPyramidal, Region::Hippocampus, 0, GroupId::Ca3Core, true, hip_core / 3u);
    add(CellClass::HippPyramidal, Region::Hippocampus, 0, GroupId::Ca1Core, true, hip_core / 3u);
    add(CellClass::HippPyramidal, Region::Hippocampus, 0, GroupId::SubiculumCore, true, std::max(4u, hip_core / 12u));
    uint32_t bg_core = std::max(32u, bg / 10u);
    for (int a = 0; a < kActionCount; ++a) {
        add(CellClass::Msn, Region::BasalGanglia, 0, static_cast<GroupId>(u8(GroupId::StriatumGo0) + a), false, std::max(3u, bg_core / (4u * kActionCount)));
        add(CellClass::Msn, Region::BasalGanglia, 0, static_cast<GroupId>(u8(GroupId::StriatumNoGo0) + a), false, std::max(3u, bg_core / (4u * kActionCount)));
        add(CellClass::Interneuron, Region::BasalGanglia, 0, static_cast<GroupId>(u8(GroupId::Gpi0) + a), false, std::max(2u, bg_core / (8u * kActionCount)));
        add(CellClass::Interneuron, Region::BasalGanglia, 0, static_cast<GroupId>(u8(GroupId::Gpe0) + a), false, std::max(2u, bg_core / (8u * kActionCount)));
    }
    add(CellClass::Pyramidal, Region::BasalGanglia, 0, GroupId::Stn, true, std::max(4u, bg_core / 8u));
    uint32_t cereb_core = std::max(32u, cereb / 10u);
    add(CellClass::CerebellarGranule, Region::Cerebellum, 0, GroupId::CerebGranule, true, cereb_core * 3u / 5u);
    add(CellClass::Purkinje, Region::Cerebellum, 0, GroupId::PurkinjeCore, false, cereb_core / 5u);
    add(CellClass::Pyramidal, Region::Cerebellum, 0, GroupId::DeepNuclei, true, cereb_core / 10u);
    add(CellClass::Pyramidal, Region::Cerebellum, 0, GroupId::InferiorOlive, true, cereb_core / 10u);
    uint32_t amyg_core = std::max(24u, amyg / 6u);
    add(CellClass::Pyramidal, Region::AmygdalaHypothalamus, 0, GroupId::HypEnergy, true, std::max(4u, amyg_core / 8u));
    add(CellClass::Pyramidal, Region::AmygdalaHypothalamus, 0, GroupId::HypPain, true, std::max(4u, amyg_core / 8u));
    add(CellClass::Pyramidal, Region::AmygdalaHypothalamus, 0, GroupId::HypCuriosity, true, std::max(4u, amyg_core / 8u));
    add(CellClass::Interneuron, Region::AmygdalaHypothalamus, 0, GroupId::HypSleep, false, std::max(4u, amyg_core / 8u));
    add(CellClass::Neuromodulatory, Region::AmygdalaHypothalamus, 0, GroupId::Hpa, true, std::max(4u, amyg_core / 10u));
    add(CellClass::Pyramidal, Region::AmygdalaHypothalamus, 0, GroupId::AmygdalaPos, true, std::max(4u, amyg_core / 8u));
    add(CellClass::Pyramidal, Region::AmygdalaHypothalamus, 0, GroupId::AmygdalaNeg, true, std::max(4u, amyg_core / 8u));
    uint32_t stem_core = std::max(24u, stem / 3u);
    add(CellClass::Neuromodulatory, Region::Brainstem, 0, GroupId::VtaDa, true, std::max(4u, stem_core / 10u));
    add(CellClass::Neuromodulatory, Region::Brainstem, 0, GroupId::LocusCoeruleus, true, std::max(4u, stem_core / 10u));
    add(CellClass::Neuromodulatory, Region::Brainstem, 0, GroupId::Raphe, true, std::max(4u, stem_core / 10u));
    add(CellClass::Neuromodulatory, Region::Brainstem, 0, GroupId::BasalForebrainAch, true, std::max(4u, stem_core / 10u));
    add(CellClass::Interneuron, Region::Brainstem, 0, GroupId::ArousalWake, false, std::max(4u, stem_core / 10u));
    add(CellClass::Motor, Region::Brainstem, 0, GroupId::MotorForward, true, std::max(4u, stem_core / 20u));
    add(CellClass::Motor, Region::Brainstem, 0, GroupId::MotorBackward, true, std::max(4u, stem_core / 20u));
    add(CellClass::Motor, Region::Brainstem, 0, GroupId::MotorTurnLeft, true, std::max(4u, stem_core / 20u));
    add(CellClass::Motor, Region::Brainstem, 0, GroupId::MotorTurnRight, true, std::max(4u, stem_core / 20u));
    add(CellClass::Motor, Region::Brainstem, 0, GroupId::MotorGazeLeft, true, std::max(2u, stem_core / 30u));
    add(CellClass::Motor, Region::Brainstem, 0, GroupId::MotorGazeRight, true, std::max(2u, stem_core / 30u));
    add(CellClass::Motor, Region::Brainstem, 0, GroupId::MotorPush, true, std::max(2u, stem_core / 30u));
    add(CellClass::Motor, Region::Brainstem, 0, GroupId::MotorVocalPitch, true, std::max(2u, stem_core / 30u));
    add(CellClass::Motor, Region::Brainstem, 0, GroupId::MotorVocalRes, true, std::max(2u, stem_core / 30u));
    add(CellClass::Motor, Region::Brainstem, 0, GroupId::MotorVocalAmp, true, std::max(2u, stem_core / 30u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::ReflexOrientL, true, std::max(2u, stem_core / 30u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::ReflexOrientR, true, std::max(2u, stem_core / 30u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::ReflexWithdraw, true, std::max(2u, stem_core / 30u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::ReflexForageL, true, std::max(2u, stem_core / 30u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::ReflexForageR, true, std::max(2u, stem_core / 30u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::CpgExplore, true, std::max(2u, stem_core / 40u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::CpgBabble, true, std::max(2u, stem_core / 40u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::NavTargetX, true, std::max(2u, stem_core / 40u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::NavTargetY, true, std::max(2u, stem_core / 40u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::NavCurrentX, true, std::max(2u, stem_core / 40u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::NavCurrentY, true, std::max(2u, stem_core / 40u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::NavSteer, true, std::max(2u, stem_core / 40u));
    add(CellClass::Pyramidal, Region::Brainstem, 0, GroupId::PredExpect, true, std::max(2u, stem_core / 40u));
    std::array<uint32_t, kRegionCount> core_r{};
    std::array<uint32_t, kRegionCount> core_e{};
    uint64_t core_exc_total = 0;
    uint64_t core_total = 0;
    for (const auto& s : specs) {
        uint8_t r = uint8_t(s.region);
        core_r[r] += s.count;
        if (s.excitatory) core_e[r] += s.count;
        core_total += s.count;
        if (s.excitatory) core_exc_total += s.count;
    }
    std::array<uint32_t, kRegionCount> region_cursor = layout.starts;
    for (const auto& spec : specs) {
        uint8_t r = uint8_t(spec.region);
        if (region_cursor[r] + spec.count > layout.ends[r]) {
            throw std::runtime_error("region core allocation exceeds its partition");
        }
        for (uint32_t j = 0; j < spec.count; ++j) assign_neuron(region_cursor[r]++, spec, rng);
    }
    std::array<uint32_t, kRegionCount> rem{};
    uint64_t rem_total = 0;
    for (int r = 0; r < kRegionCount; ++r) {
        rem[r] = layout.ends[r] - region_cursor[r];
        rem_total += rem[r];
    }
    double target_exc = double(config.neurons) * 0.8;
    uint64_t generic_exc_total = target_exc > double(core_exc_total) ? uint64_t(std::llround(target_exc - double(core_exc_total))) : 0;
    if (generic_exc_total > rem_total) generic_exc_total = rem_total;
    std::array<uint32_t, kRegionCount> generic_e{};
    double frac[kRegionCount]{};
    uint64_t distributed = 0;
    for (int r = 0; r < kRegionCount; ++r) {
        double exact = rem_total == 0 ? 0.0 : double(generic_exc_total) * double(rem[r]) / double(rem_total);
        generic_e[r] = uint32_t(std::floor(exact));
        frac[r] = exact - double(generic_e[r]);
        distributed += generic_e[r];
    }
    while (distributed < generic_exc_total) {
        int best = -1;
        for (int r = 0; r < kRegionCount; ++r) {
            if (generic_e[r] < rem[r] && (best < 0 || frac[r] > frac[best])) best = r;
        }
        if (best < 0) break;
        ++generic_e[best];
        frac[best] = -1.0;
        ++distributed;
    }
    for (int r = 0; r < kRegionCount; ++r) {
        Region rr = static_cast<Region>(r);
        uint32_t e_total = generic_e[r];
        uint32_t acc = 0;
        for (uint32_t j = 0; j < rem[r]; ++j) {
            uint32_t id = region_cursor[r]++;
            bool exc = false;
            if (e_total > 0) {
                acc += e_total;
                if (acc >= rem[r]) { acc -= rem[r]; exc = true; }
            }
            CellClass cc = CellClass::Generic;
            uint8_t layer = 0;
            switch (rr) {
                case Region::Neocortex:
                    cc = exc ? CellClass::Pyramidal : CellClass::Interneuron;
                    layer = uint8_t(2 + ((id - layout.starts[r]) % 5u));
                    break;
                case Region::Thalamus:
                    cc = exc ? CellClass::ThalamicRelay : CellClass::Interneuron;
                    break;
                case Region::Hippocampus:
                    cc = exc ? CellClass::HippPyramidal : CellClass::Interneuron;
                    break;
                case Region::BasalGanglia:
                    cc = exc ? CellClass::Msn : CellClass::Interneuron;
                    break;
                case Region::Cerebellum:
                    cc = exc ? CellClass::CerebellarGranule : CellClass::Interneuron;
                    break;
                case Region::AmygdalaHypothalamus:
                    cc = exc ? CellClass::Pyramidal : CellClass::Interneuron;
                    break;
                case Region::Brainstem:
                    cc = exc ? CellClass::Motor : CellClass::Interneuron;
                    break;
                default:
                    break;
            }
            NeuronTypeSpec spec{cc, rr, layer, 0, exc, false, 1};
            assign_neuron(id, spec, rng);
        }
    }
    neurons.n = int(config.neurons);
    for (int r = 0; r < kRegionCount; ++r) {
        if (layout.ends[r] - layout.starts[r] != layout.counts[r]) throw std::runtime_error("region layout count mismatch");
    }
    layout.core_neurons = uint32_t(core_ids.size());
}

uint32_t Brain::voxel_for_position(float x, float y, float z) const {
    int g = int(config.grid);
    int xi = clampi(int(x), 0, g - 1);
    int yi = clampi(int(y), 0, g - 1);
    int zi = clampi(int(z), 0, g - 1);
    return uint32_t((zi * g + yi) * g + xi);
}

std::vector<uint32_t> Brain::group_ids(GroupId group) const {
    if (group == GroupId::None || group >= GroupId::Count) return {};
    return groups[group_index(group)];
}

uint32_t Brain::first_group(GroupId group) const {
    if (group == GroupId::None || group >= GroupId::Count || groups[group_index(group)].empty()) return kNoIndex;
    return groups[group_index(group)].front();
}

uint32_t Brain::group_count(GroupId group) const {
    if (group == GroupId::None || group >= GroupId::Count) return 0;
    return uint32_t(groups[group_index(group)].size());
}

bool Brain::is_excitatory(uint32_t id) const {
    return id < uint32_t(neurons.n) && (neurons.flags[id] & NF_Excitatory) != 0;
}

uint32_t Brain::add_connection(uint32_t pre, uint32_t post, SynKind kind, int comp, float w, float wn,
                               uint16_t delay, bool plastic, bool innate, uint16_t astro) {
    if (pre == post || pre >= uint32_t(neurons.n) || post >= uint32_t(neurons.n)) return kNoIndex;
    if (kind == SynKind::GabaA || kind == SynKind::GabaB) {
        if (is_excitatory(pre)) return kNoIndex;
    } else if (!is_excitatory(pre)) {
        return kNoIndex;
    }
    return synapses.add(neurons, pre, post, w * kSynapticScale, wn * kSynapticScale, delay, kind, comp, plastic, innate, astro, epoch);
}

void Brain::connect_pair(uint32_t pre, uint32_t post, SynKind kind, int comp, float w, float wn,
                         uint16_t delay, bool plastic, bool innate, uint16_t astro) {
    add_connection(pre, post, kind, comp, w, wn, delay, plastic, innate, astro);
}

void Brain::connect_group(GroupId pre, GroupId post, uint32_t count, SynKind kind, int comp, float w, float wn,
                          uint16_t delay, bool plastic, bool innate, Rng& rng) {
    if (pre == GroupId::None || post == GroupId::None) return;
    auto& a = groups[group_index(pre)];
    auto& b = groups[group_index(post)];
    if (a.empty() || b.empty()) return;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t pre_id = a[rng.below(uint32_t(a.size()))];
        uint32_t post_id = b[rng.below(uint32_t(b.size()))];
        if (pre_id == post_id) continue;
        connect_pair(pre_id, post_id, kind, comp, w, wn, delay, plastic, innate, uint16_t(rng.below(uint32_t(std::max<size_t>(1, glia.astrocytes.size())))));
    }
}

void Brain::initialize_core_circuits() {
    Rng rng(config.seed ^ 0x43495243554954ull);
    auto p = [&](GroupId a, GroupId b, uint32_t fan, SynKind kind, int comp, float w, float wn, uint16_t delay, bool plastic, bool innate) {
        uint64_t possible = uint64_t(group_count(a)) * std::max(1u, group_count(b)) * 4ull;
        uint32_t n = uint32_t(std::min<uint64_t>(possible, uint64_t(fan) * std::max(group_count(a), group_count(b))));
        if (n == 0) return;
        connect_group(a, b, n, kind, comp, w, wn, delay, plastic, innate, rng);
    };
    p(GroupId::RelayVisOn, GroupId::V1Feature, 10, SynKind::Ampa, BASAL, 0.020f, 0.006f, 2, false, true);
    p(GroupId::RelayVisOff, GroupId::V1Feature, 10, SynKind::Ampa, BASAL, 0.020f, 0.006f, 2, false, true);
    p(GroupId::RelayVisRg, GroupId::V1Feature, 6, SynKind::Ampa, BASAL, 0.018f, 0.006f, 2, false, true);
    p(GroupId::RelayVisBy, GroupId::V1Feature, 6, SynKind::Ampa, BASAL, 0.018f, 0.006f, 2, false, true);
    p(GroupId::RelayAudio, GroupId::A1Feature, 12, SynKind::Ampa, BASAL, 0.020f, 0.006f, 2, false, true);
    p(GroupId::RelayAudioSpace, GroupId::A1Feature, 6, SynKind::Ampa, BASAL, 0.018f, 0.006f, 2, false, true);
    p(GroupId::RelayOlfL, GroupId::SomatoFeature, 6, SynKind::Ampa, BASAL, 0.018f, 0.006f, 2, false, true);
    p(GroupId::RelayOlfR, GroupId::SomatoFeature, 6, SynKind::Ampa, BASAL, 0.018f, 0.006f, 2, false, true);
    p(GroupId::RelayTact, GroupId::SomatoFeature, 6, SynKind::Ampa, BASAL, 0.018f, 0.006f, 2, false, true);
    p(GroupId::RelayProp, GroupId::SomatoFeature, 6, SynKind::Ampa, BASAL, 0.016f, 0.006f, 2, false, true);
    p(GroupId::V1Feature, GroupId::AssocCortex, 6, SynKind::Ampa, BASAL, 0.020f, 0.020f, 3, true, false);
    p(GroupId::A1Feature, GroupId::AssocCortex, 6, SynKind::Ampa, BASAL, 0.020f, 0.020f, 3, true, false);
    p(GroupId::SomatoFeature, GroupId::AssocCortex, 6, SynKind::Ampa, BASAL, 0.020f, 0.020f, 3, true, false);
    p(GroupId::AssocCortex, GroupId::Pfc, 5, SynKind::Ampa, BASAL, 0.020f, 0.018f, 4, true, false);
    p(GroupId::Pfc, GroupId::PredTop, 4, SynKind::Ampa, APICAL, 0.020f, 0.018f, 5, true, false);
    p(GroupId::PredTop, GroupId::PredErr, 4, SynKind::Ampa, APICAL, 0.015f, 0.012f, 5, true, false);
    p(GroupId::PredErr, GroupId::Pfc, 5, SynKind::GabaA, BASAL, 0.15f, 0.0f, 3, false, true);

    p(GroupId::V1Feature, GroupId::DgCore, 4, SynKind::Ampa, BASAL, 0.025f, 0.022f, 3, true, false);
    p(GroupId::A1Feature, GroupId::DgCore, 4, SynKind::Ampa, BASAL, 0.025f, 0.022f, 3, true, false);
    p(GroupId::SomatoFeature, GroupId::DgCore, 4, SynKind::Ampa, BASAL, 0.025f, 0.022f, 3, true, false);
    p(GroupId::DgCore, GroupId::Ca3Core, 8, SynKind::Ampa, BASAL, 0.035f, 0.028f, 3, true, false);
    p(GroupId::Ca3Core, GroupId::Ca3Core, 8, SynKind::Ampa, BASAL, 0.020f, 0.020f, 3, true, false);
    p(GroupId::Ca3Core, GroupId::Ca1Core, 8, SynKind::Ampa, APICAL, 0.030f, 0.025f, 4, true, false);
    p(GroupId::Ca1Core, GroupId::SubiculumCore, 6, SynKind::Ampa, BASAL, 0.025f, 0.020f, 4, true, false);
    p(GroupId::SubiculumCore, GroupId::Pfc, 5, SynKind::Ampa, APICAL, 0.020f, 0.020f, 6, true, false);

    for (int a = 0; a < kActionCount; ++a) {
        GroupId go = static_cast<GroupId>(u8(GroupId::StriatumGo0) + a);
        GroupId nogo = static_cast<GroupId>(u8(GroupId::StriatumNoGo0) + a);
        GroupId gpi = static_cast<GroupId>(u8(GroupId::Gpi0) + a);
        GroupId gpe = static_cast<GroupId>(u8(GroupId::Gpe0) + a);
        GroupId motor = static_cast<GroupId>(u8(GroupId::MotorChannel0) + a);
        p(GroupId::V1Feature, go, 4, SynKind::Ampa, BASAL, 0.014f, 0.010f, 4, true, false);
        p(GroupId::V1Feature, nogo, 4, SynKind::Ampa, BASAL, 0.014f, 0.010f, 4, true, false);
        p(GroupId::A1Feature, go, 3, SynKind::Ampa, BASAL, 0.014f, 0.010f, 4, true, false);
        p(GroupId::A1Feature, nogo, 3, SynKind::Ampa, BASAL, 0.014f, 0.010f, 4, true, false);
        p(GroupId::SomatoFeature, go, 4, SynKind::Ampa, BASAL, 0.014f, 0.010f, 4, true, false);
        p(GroupId::SomatoFeature, nogo, 4, SynKind::Ampa, BASAL, 0.014f, 0.010f, 4, true, false);
        p(GroupId::AssocCortex, go, 4, SynKind::Ampa, BASAL, 0.016f, 0.012f, 4, true, false);
        p(GroupId::AssocCortex, nogo, 4, SynKind::Ampa, BASAL, 0.016f, 0.012f, 4, true, false);
        p(GroupId::Pfc, go, 4, SynKind::Ampa, BASAL, 0.016f, 0.014f, 4, true, false);
        p(motor, go, 4, SynKind::Ampa, BASAL, 0.018f, 0.014f, 4, true, false);
        p(go, gpi, 24, SynKind::GabaA, BASAL, 0.42f, 0.0f, 3, false, true);
        p(nogo, gpe, 18, SynKind::GabaA, BASAL, 0.30f, 0.0f, 3, false, true);
        p(gpe, gpi, 8, SynKind::GabaA, BASAL, 0.12f, 0.0f, 3, false, true);
        p(GroupId::Stn, gpi, 6, SynKind::Ampa, BASAL, 0.045f, 0.0f, 3, false, true);
        p(gpi, motor, 22, SynKind::GabaA, BASAL, 0.60f, 0.0f, 2, false, true);
    }

    const GroupId action_pools[8] = {
        GroupId::MotorForward, GroupId::MotorBackward, GroupId::MotorTurnLeft, GroupId::MotorTurnRight,
        GroupId::MotorGazeLeft, GroupId::MotorGazeRight, GroupId::MotorPush, GroupId::MotorVocalAmp
    };
    for (int a = 0; a < kActionCount; ++a) {
        GroupId motor = static_cast<GroupId>(u8(GroupId::MotorChannel0) + a);
        GroupId go = static_cast<GroupId>(u8(GroupId::StriatumGo0) + a);
        p(motor, action_pools[a], 14, SynKind::Ampa, BASAL, 0.40f, 0.0f, 1, false, true);
        p(action_pools[a], go, 12, SynKind::Ampa, BASAL, 0.36f, 0.0f, 2, false, false);
        p(GroupId::RelayTact, go, 6, SynKind::Ampa, BASAL, 0.05f, 0.02f, 3, true, false);
        p(GroupId::V1Feature, go, 5, SynKind::Ampa, BASAL, 0.04f, 0.025f, 4, true, false);
        p(GroupId::SomatoFeature, go, 5, SynKind::Ampa, BASAL, 0.04f, 0.025f, 4, true, false);
        if (a == 7) {
            p(motor, GroupId::MotorVocalPitch, 10, SynKind::Ampa, BASAL, 0.40f, 0.0f, 1, false, true);
            p(motor, GroupId::MotorVocalRes, 10, SynKind::Ampa, BASAL, 0.40f, 0.0f, 1, false, true);
        }
    }
    p(GroupId::HypPain, GroupId::Hpa, 8, SynKind::Ampa, BASAL, 0.22f, 0.02f, 3, false, true);
    p(GroupId::HypEnergy, GroupId::Hpa, 8, SynKind::Ampa, BASAL, 0.16f, 0.02f, 3, false, true);

    p(GroupId::CerebGranule, GroupId::PurkinjeCore, 6, SynKind::Ampa, APICAL, 0.020f, 0.015f, 2, true, false);
    p(GroupId::PurkinjeCore, GroupId::DeepNuclei, 10, SynKind::GabaA, BASAL, 0.20f, 0.0f, 2, false, true);
    p(GroupId::InferiorOlive, GroupId::DeepNuclei, 8, SynKind::Ampa, BASAL, 0.18f, 0.015f, 2, true, false);
    p(GroupId::DeepNuclei, GroupId::MotorForward, 8, SynKind::Ampa, BASAL, 0.24f, 0.0f, 3, true, false);
    p(GroupId::DeepNuclei, GroupId::MotorTurnLeft, 8, SynKind::Ampa, BASAL, 0.24f, 0.0f, 3, true, false);
    p(GroupId::DeepNuclei, GroupId::MotorTurnRight, 8, SynKind::Ampa, BASAL, 0.24f, 0.0f, 3, true, false);

    p(GroupId::HypEnergy, GroupId::VtaDa, 8, SynKind::Ampa, BASAL, 0.20f, 0.02f, 3, false, true);
    p(GroupId::HypPain, GroupId::LocusCoeruleus, 8, SynKind::Ampa, BASAL, 0.20f, 0.02f, 2, false, true);
    p(GroupId::HypCuriosity, GroupId::BasalForebrainAch, 8, SynKind::Ampa, BASAL, 0.20f, 0.02f, 2, false, true);
    p(GroupId::HypSleep, GroupId::ArousalWake, 8, SynKind::GabaA, BASAL, 0.25f, 0.0f, 3, false, true);
    p(GroupId::AmygdalaPos, GroupId::VtaDa, 6, SynKind::Ampa, BASAL, 0.20f, 0.02f, 3, true, false);
    p(GroupId::AmygdalaNeg, GroupId::LocusCoeruleus, 6, SynKind::Ampa, BASAL, 0.20f, 0.02f, 3, true, false);

    p(GroupId::VtaDa, GroupId::StriatumGo0, 8, SynKind::Ampa, BASAL, 0.12f, 0.015f, 3, false, true);
    p(GroupId::BasalForebrainAch, GroupId::DgCore, 8, SynKind::Ampa, APICAL, 0.14f, 0.02f, 3, false, true);
    p(GroupId::LocusCoeruleus, GroupId::AssocCortex, 6, SynKind::Ampa, BASAL, 0.14f, 0.02f, 3, false, true);
    p(GroupId::Raphe, GroupId::Pfc, 6, SynKind::Ampa, APICAL, 0.14f, 0.02f, 3, false, true);

    p(GroupId::RelayTact, GroupId::MotorPush, 14, SynKind::Ampa, BASAL, 0.30f, 0.0f, 1, false, true);
    p(GroupId::RelayTact, GroupId::CpgExplore, 8, SynKind::Ampa, BASAL, 0.12f, 0.0f, 1, false, true);
    p(GroupId::ReflexOrientL, GroupId::MotorTurnLeft, 16, SynKind::Ampa, BASAL, 0.24f, 0.0f, 1, false, true);
    p(GroupId::ReflexOrientR, GroupId::MotorTurnRight, 16, SynKind::Ampa, BASAL, 0.24f, 0.0f, 1, false, true);
    p(GroupId::ReflexOrientL, GroupId::MotorGazeLeft, 10, SynKind::Ampa, BASAL, 0.20f, 0.0f, 1, false, true);
    p(GroupId::ReflexOrientR, GroupId::MotorGazeRight, 10, SynKind::Ampa, BASAL, 0.20f, 0.0f, 1, false, true);
    p(GroupId::ReflexWithdraw, GroupId::MotorBackward, 24, SynKind::Ampa, BASAL, 0.46f, 0.0f, 1, false, true);
    p(GroupId::ReflexForageL, GroupId::MotorTurnLeft, 24, SynKind::Ampa, BASAL, 0.42f, 0.0f, 1, false, true);
    p(GroupId::ReflexForageR, GroupId::MotorTurnRight, 24, SynKind::Ampa, BASAL, 0.42f, 0.0f, 1, false, true);
    p(GroupId::CpgExplore, GroupId::MotorForward, 24, SynKind::Ampa, BASAL, 0.44f, 0.0f, 1, false, true);
    p(GroupId::CpgBabble, GroupId::MotorVocalAmp, 14, SynKind::Ampa, BASAL, 0.40f, 0.0f, 1, false, true);
    p(GroupId::CpgBabble, GroupId::MotorVocalPitch, 10, SynKind::Ampa, BASAL, 0.34f, 0.0f, 1, false, true);
    p(GroupId::CpgBabble, GroupId::MotorVocalRes, 10, SynKind::Ampa, BASAL, 0.34f, 0.0f, 1, false, true);
}

void Brain::initialize_random_connectivity() {
    Rng rng(config.seed ^ 0x53594e41505345ull);
    uint32_t target = config.neurons * config.initial_syn_per_neuron;
    uint32_t required = uint32_t(synapses.active_count);
    if (target <= required) return;
    uint32_t add_count = target - required;
    uint32_t per_batch = 1u << 18;
    for (uint32_t i = 0; i < add_count; ++i) {
        uint32_t pre = rng.below(config.neurons);
        uint32_t post = rng.below(config.neurons);
        if (pre == post) continue;
        bool exc = is_excitatory(pre);
        SynKind kind = exc ? (rng.chance(0.78f) ? SynKind::Ampa : SynKind::Nmda) :
                             (rng.chance(0.72f) ? SynKind::GabaA : SynKind::GabaB);
        int comp = exc ? (rng.chance(0.5f) ? BASAL : APICAL) : SOMA;
        float w = exc ? rng.uniform(0.0008f, 0.0075f) : rng.uniform(0.012f, 0.050f);
        float wn = kind == SynKind::Ampa ? w * rng.uniform(0.2f, 0.8f) : 0.0f;
        uint16_t delay = uint16_t(2 + rng.below(12));
        add_connection(pre, post, kind, comp, w, wn, delay, true, false, uint16_t(rng.below(uint32_t(std::max<size_t>(1, glia.astrocytes.size())))));
        if (synapses.active_count >= synapses.capacity) break;
        if (i % per_batch == 0 && i != 0 && !config.quiet) {
            std::cout << "connectivity " << (i * 100u / std::max(1u, add_count)) << "%\n";
        }
    }
}

void Brain::initialize_chemistry() {
    const uint32_t n = uint32_t(neurons.n);
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t r = neurons.region[i];
        Chemical c = Chemical::Dopamine;
        bool release = false;
        switch (r) {
            case uint8_t(Region::Brainstem):
                if (neurons.group[i] == u8(GroupId::VtaDa)) { c = Chemical::Dopamine; release = true; }
                else if (neurons.group[i] == u8(GroupId::LocusCoeruleus)) { c = Chemical::Norepinephrine; release = true; }
                else if (neurons.group[i] == u8(GroupId::Raphe)) { c = Chemical::Serotonin; release = true; }
                else if (neurons.group[i] == u8(GroupId::BasalForebrainAch)) { c = Chemical::Acetylcholine; release = true; }
                break;
            case uint8_t(Region::AmygdalaHypothalamus):
                if (neurons.group[i] == u8(GroupId::Hpa)) { c = Chemical::Cortisol; release = true; }
                break;
            default: break;
        }
        if (release) {
            float x = float(neurons.voxel[i] % config.grid);
            float y = float((neurons.voxel[i] / config.grid) % config.grid);
            float z = float(neurons.voxel[i] / (config.grid * config.grid));
            chemistry.add(neurons.voxel[i], int(c), 1.0f);
            (void)x; (void)y; (void)z;
        }
    }
    if (config.ablate_dopamine) chemistry.clear_channel(int(Chemical::Dopamine));
    if (config.ablate_acetylcholine) chemistry.clear_channel(int(Chemical::Acetylcholine));
}

void Brain::initialize_arena() {
    arena.update_senses();
    update_sensory_drive();
}

}
