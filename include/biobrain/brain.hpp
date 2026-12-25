#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include "biobrain/arena.hpp"
#include "biobrain/config.hpp"
#include "biobrain/glia.hpp"
#include "biobrain/memory.hpp"
#include "biobrain/storage.hpp"
#include "biobrain/thread_pool.hpp"
#include <memory>

namespace bio {

struct BrainMetrics {
    double time_ms = 0.0;
    uint64_t spikes = 0;
    uint64_t spikes_last_tick = 0;
    uint64_t synapse_events = 0;
    uint64_t structural_adds = 0;
    uint64_t structural_removes = 0;
    uint64_t replay_events = 0;
    uint64_t sleep_transitions = 0;
    uint64_t wake_transitions = 0;
    uint64_t newborn_count = 0;
    uint64_t awake_ticks = 0;
    uint64_t sleep_ticks = 0;
    float mean_rate_hz = 0.0f;
    float max_rate_hz = 0.0f;
    float mean_voltage = -65.0f;
    float dopamine = 0.0f;
    float acetylcholine = 0.0f;
    float norepinephrine = 0.0f;
    float serotonin = 0.0f;
    float cortisol = 0.0f;
    float adenosine = 0.0f;
    float hunger = 0.0f;
    float pain = 0.0f;
    float curiosity = 0.0f;
    float fatigue = 0.0f;
    float prediction_error = 0.0f;
    bool sleeping = false;
    uint64_t memory_encodes = 0;
    uint64_t recalls = 0;
    float goal_x = 5.0f;
    float goal_y = 5.0f;
    float goal_est_x = 5.0f;
    float goal_est_y = 5.0f;
    float recall_drive = 0.0f;
    float adeno_burden = 0.0f;
    float gpi_rate = 0.0f;
    float m1_rate = 0.0f;
};

struct BrainLayout {
    std::array<uint32_t, kRegionCount> counts{};
    std::array<uint32_t, kRegionCount> starts{};
    std::array<uint32_t, kRegionCount> ends{};
    uint32_t core_neurons = 0;
};

struct EventItem {
    uint32_t target = 0;
    uint16_t component = 0;
    uint16_t slot = 0;
    float amp_ampa = 0.0f;
    float amp_nmda = 0.0f;
    float amp_gaba = 0.0f;
    float amp_gabab = 0.0f;
    float source_rate = 0.0f;
    uint32_t source = 0;
};

struct SpikeEvent {
    uint32_t source = 0;
    uint32_t target = 0;
    uint16_t delay = 0;
    uint32_t slot = 0;
    SynKind kind = SynKind::Ampa;
    float w = 0.0f;
};

struct NeuronTypeSpec {
    CellClass cls = CellClass::Generic;
    Region region = Region::Neocortex;
    uint8_t layer = 0;
    uint8_t group = 0;
    bool excitatory = true;
    bool core = false;
    uint32_t count = 0;
};

class Brain {
public:
    Config config;
    BrainLayout layout;
    NeuronState neurons;
    SynapsePool synapses;
    ChemistryGrid chemistry;
    Arena arena;
    BrainMetrics metrics;

    std::vector<EventItem> event_buffer;
    std::vector<SpikeEvent> spike_events;
    std::vector<uint32_t> active_ids;
    std::vector<uint32_t> newborn_ids;
    std::vector<uint32_t> core_ids;
    std::array<std::vector<uint32_t>, static_cast<size_t>(GroupId::Count)> groups;
    GliaSystem glia;
    std::vector<float> place_px, place_py, place_mem;
    float goal_x = 5.0f, goal_y = 5.0f;
    float goal_est_x = 5.0f, goal_est_y = 5.0f;
    float goal_strength = 0.0f;
    float recall_drive = 0.0f;
    bool recall_active = false;
    double last_food_ms = -1.0e6;
    double last_extinction_ms = -1.0e6;
    int wall_turn_dir = 1;
    double last_wall_flip_ms = 0.0;
    std::vector<float> predicted_drive;
    std::vector<float> actual_drive;
    std::vector<float> short_term_neuromod;
    std::vector<float> last_rates;
    std::vector<uint8_t> in_sleep;

    uint64_t tick = 0;
    double time_ms = 0.0;
    double sleep_started_ms = -1.0;
    double last_chem_ms = 0.0;
    double last_growth_ms = 0.0;
    double last_checkpoint_ms = 0.0;
    float dt_ms = 0.5f;
    float substep_accum_ms = 0.0f;
    float sleep_fade = 0.0f;
    float wake_fade = 1.0f;
    uint16_t epoch = 0;
    uint32_t next_newborn_cursor = 0;
    uint32_t core_count = 0;
    uint32_t initial_n = 0;
    bool cuda_available = false;
    bool using_cuda = false;
    bool initialized = false;
    std::unique_ptr<ThreadPool> pool;

    Brain();
    ~Brain();
    Brain(const Brain&) = delete;
    Brain& operator=(const Brain&) = delete;
    void initialize(const Config& cfg);
    void initialize_layout();
    void initialize_neurons();
    void initialize_core_circuits();
    void initialize_random_connectivity();
    void initialize_chemistry();
    void initialize_arena();
    void step(float dt);
    void step_ms(float dt);
    void update_sensory_drive();
    void update_internal_drives(float dt);
    void run_homeostatic_drive(float dt);
    void update_neuromodulators(float dt);
    void update_event_driven_synapses(float dt);
    void integrate_neurons(float dt);
    void process_spikes(float dt);
    void update_plasticity(float dt);
    void update_glia(float dt);
    void update_neurogenesis(float dt);
    void update_sleep(float dt);
    void update_motor_output(float dt);
    void run_replay(float dt);
    void run_scenario_hook(float dt);
    void initialize_spatial_circuits();
    void update_spatial_circuits(float dt);
    void encode_food_memory(float fx, float fy);
    void initialize_action_circuits();
    void update_action_circuits(float dt);
    void update_striatal_learning(float dt);
    float adenosine_burden() const;
    float chem_dose_scale() const;

    void spawn_newborn(uint32_t id);
    void assign_neuron(uint32_t id, const NeuronTypeSpec& spec, Rng& rng);
    uint32_t add_connection(uint32_t pre, uint32_t post, SynKind kind, int comp, float w, float wn,
                            uint16_t delay, bool plastic, bool innate, uint16_t astro = 0);
    void connect_group(GroupId pre, GroupId post, uint32_t count, SynKind kind, int comp, float w, float wn,
                       uint16_t delay, bool plastic, bool innate, Rng& rng);
    void connect_pair(uint32_t pre, uint32_t post, SynKind kind, int comp, float w, float wn,
                      uint16_t delay, bool plastic, bool innate, uint16_t astro = 0);
    std::vector<uint32_t> group_ids(GroupId group) const;
    uint32_t first_group(GroupId group) const;
    uint32_t group_count(GroupId group) const;
    bool is_excitatory(uint32_t id) const;
    uint32_t voxel_for_position(float x, float y, float z) const;
    void release_chemical(uint32_t neuron, Chemical chem, float amount);
    void release_at(uint32_t voxel, Chemical chem, float amount);
    float local_chem(uint32_t neuron, Chemical chem) const;
    float group_activity(GroupId group) const;
    float group_rate(GroupId group) const;
    void inject_group(GroupId group, float amount);
    float read_group(GroupId group) const;
    MotorCommand decode_motor() const;
    void emit_spikes_for(uint32_t source);
    void apply_event(const EventItem& ev);
    void schedule_synapse_events(uint32_t source);
    void apply_arena_events();
    void set_sleeping(bool value);
    bool sleeping() const;

    void save_checkpoint(const std::string& path) const;
    void load_checkpoint(const std::string& path);
    std::string status_json() const;
    void print_status() const;
};

}
