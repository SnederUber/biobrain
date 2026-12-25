#include "biobrain/brain.hpp"
#include "biobrain/checkpoint.hpp"
#include "biobrain/cuda_bridge.hpp"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace bio {

namespace {

class Writer {
public:
    std::vector<uint8_t> b;
    template <typename T>
    void put(const T& v) {
        static_assert(std::is_trivially_copyable<T>::value, "checkpoint type must be trivially copyable");
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + sizeof(T));
    }
    void put_bytes(const void* p, size_t n) {
        const uint8_t* q = reinterpret_cast<const uint8_t*>(p);
        b.insert(b.end(), q, q + n);
    }
    template <typename T>
    void put_vec(const std::vector<T>& v) {
        uint64_t n = v.size();
        put(n);
        if (n != 0) put_bytes(v.data(), v.size() * sizeof(T));
    }
    template <typename T, size_t N>
    void put_arr(const T (&a)[N]) {
        put_bytes(a, sizeof(a));
    }
};

class Reader {
public:
    const std::vector<uint8_t>& b;
    size_t pos = 0;
    explicit Reader(const std::vector<uint8_t>& buf) : b(buf) {}
    void need(size_t n) {
        if (pos + n > b.size()) throw std::runtime_error("checkpoint truncated");
    }
    template <typename T>
    T get() {
        static_assert(std::is_trivially_copyable<T>::value, "checkpoint type must be trivially copyable");
        need(sizeof(T));
        T v;
        std::memcpy(&v, b.data() + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    void get_bytes(void* p, size_t n) {
        need(n);
        std::memcpy(p, b.data() + pos, n);
        pos += n;
    }
    template <typename T>
    std::vector<T> get_vec() {
        uint64_t n = get<uint64_t>();
        if (n > (1ull << 34)) throw std::runtime_error("checkpoint vector too large");
        std::vector<T> v;
        v.resize(static_cast<size_t>(n));
        if (n != 0) get_bytes(v.data(), static_cast<size_t>(n) * sizeof(T));
        return v;
    }
    template <typename T, size_t N>
    void get_arr(T (&a)[N]) {
        get_bytes(a, sizeof(a));
    }
};

constexpr char kPayloadMagic[8] = {'B', 'I', 'O', 'S', 'T', 'A', 'T', '1'};

struct ArenaStateBlob {
    double time_s;
    uint64_t tick;
    float x, y, theta, v, omega, gaze, push_ext, wheel_left, wheel_right;
    float energy, integrity, last_pain_time;
    double last_pain_event_time;
    float pain_signal;
    bool asleep_pose;
    float vocal_f0, vocal_f1, vocal_f2, vocal_amp, vocal_phase;
    float vocal_r1, vocal_r2, vocal_b1, vocal_b2;
    float env_lp_amp, env_lp_pitch, env_lp_res;
    bool has_prev_lum;
    float sense_timer_ms;
    int next_food_id, next_hazard_id, next_button_id, next_sound_id, next_wall_id;
    float contact[4];
    float tactile_signal[4];
    double last_gaze_update;
    float prev_lum[SensorFrame::kRays];
    ArenaStats stats;
    SensorFrame sensors;
    GammatoneBand left_bands[SensorFrame::kBands];
    GammatoneBand right_bands[SensorFrame::kBands];
};

void write_arena(Writer& w, const Arena& a) {
    ArenaStateBlob s{};
    s.time_s = a.time_s; s.tick = a.tick;
    s.x = a.x; s.y = a.y; s.theta = a.theta; s.v = a.v; s.omega = a.omega; s.gaze = a.gaze; s.push_ext = a.push_ext;
    s.wheel_left = a.wheel_left; s.wheel_right = a.wheel_right; s.energy = a.energy; s.integrity = a.integrity;
    s.last_pain_time = a.last_pain_time; s.last_pain_event_time = a.last_pain_event_time; s.pain_signal = a.pain_signal;
    s.asleep_pose = a.asleep_pose;
    s.vocal_f0 = a.vocal_f0; s.vocal_f1 = a.vocal_f1; s.vocal_f2 = a.vocal_f2; s.vocal_amp = a.vocal_amp;
    s.vocal_phase = a.vocal_phase; s.vocal_r1 = a.vocal_r1; s.vocal_r2 = a.vocal_r2; s.vocal_b1 = a.vocal_b1; s.vocal_b2 = a.vocal_b2;
    s.env_lp_amp = a.env_lp_amp; s.env_lp_pitch = a.env_lp_pitch; s.env_lp_res = a.env_lp_res;
    s.has_prev_lum = a.has_prev_lum; s.sense_timer_ms = a.sense_timer_ms;
    s.next_food_id = a.next_food_id; s.next_hazard_id = a.next_hazard_id; s.next_button_id = a.next_button_id;
    s.next_sound_id = a.next_sound_id; s.next_wall_id = a.next_wall_id;
    for (int i = 0; i < 4; ++i) { s.contact[i] = a.contact[i]; s.tactile_signal[i] = a.tactile_signal[i]; }
    s.last_gaze_update = a.last_gaze_update;
    for (int i = 0; i < SensorFrame::kRays; ++i) s.prev_lum[i] = a.prev_lum[i];
    s.stats = a.stats; s.sensors = a.sensors;
    for (int i = 0; i < SensorFrame::kBands; ++i) { s.left_bands[i] = a.left_bands[i]; s.right_bands[i] = a.right_bands[i]; }
    w.put(s);
    w.put_vec(a.walls); w.put_vec(a.foods); w.put_vec(a.hazards); w.put_vec(a.buttons);
    w.put_vec(a.sounds); w.put_vec(a.dispensers); w.put_vec(a.events);
}

void read_arena(Reader& r, Arena& a) {
    ArenaStateBlob s = r.get<ArenaStateBlob>();
    a.time_s = s.time_s; a.tick = s.tick;
    a.x = s.x; a.y = s.y; a.theta = s.theta; a.v = s.v; a.omega = s.omega; a.gaze = s.gaze; a.push_ext = s.push_ext;
    a.wheel_left = s.wheel_left; a.wheel_right = s.wheel_right; a.energy = s.energy; a.integrity = s.integrity;
    a.last_pain_time = s.last_pain_time; a.last_pain_event_time = s.last_pain_event_time; a.pain_signal = s.pain_signal;
    a.asleep_pose = s.asleep_pose;
    a.vocal_f0 = s.vocal_f0; a.vocal_f1 = s.vocal_f1; a.vocal_f2 = s.vocal_f2; a.vocal_amp = s.vocal_amp;
    a.vocal_phase = s.vocal_phase; a.vocal_r1 = s.vocal_r1; a.vocal_r2 = s.vocal_r2; a.vocal_b1 = s.vocal_b1; a.vocal_b2 = s.vocal_b2;
    a.env_lp_amp = s.env_lp_amp; a.env_lp_pitch = s.env_lp_pitch; a.env_lp_res = s.env_lp_res;
    a.has_prev_lum = s.has_prev_lum; a.sense_timer_ms = s.sense_timer_ms;
    a.next_food_id = s.next_food_id; a.next_hazard_id = s.next_hazard_id; a.next_button_id = s.next_button_id;
    a.next_sound_id = s.next_sound_id; a.next_wall_id = s.next_wall_id;
    for (int i = 0; i < 4; ++i) { a.contact[i] = s.contact[i]; a.tactile_signal[i] = s.tactile_signal[i]; }
    a.last_gaze_update = s.last_gaze_update;
    for (int i = 0; i < SensorFrame::kRays; ++i) a.prev_lum[i] = s.prev_lum[i];
    a.stats = s.stats; a.sensors = s.sensors;
    for (int i = 0; i < SensorFrame::kBands; ++i) { a.left_bands[i] = s.left_bands[i]; a.right_bands[i] = s.right_bands[i]; }
    a.walls = r.get_vec<Wall>(); a.foods = r.get_vec<Food>(); a.hazards = r.get_vec<Hazard>();
    a.buttons = r.get_vec<Button>(); a.sounds = r.get_vec<SoundSource>();
    a.dispensers = r.get_vec<ScheduledDispense>(); a.events = r.get_vec<ArenaEvent>();
}

template <typename T>
void write_flat(Writer& w, const std::vector<T>& v) { w.put_vec(v); }

}

void Brain::save_checkpoint(const std::string& path) const {
    if (using_cuda) cuda_sync_to_host(const_cast<Brain&>(*this));
    Writer w;
    w.put_bytes(kPayloadMagic, sizeof(kPayloadMagic));
    uint32_t version = 3;
    w.put(version);
    uint32_t cfg_values[8] = {
        config.neurons, config.synapse_capacity, config.initial_syn_per_neuron, config.grid,
        uint32_t(config.seed & 0xffffffffu), uint32_t(config.seed >> 32),
        uint32_t(config.ablate_dopamine ? 1 : 0), uint32_t(config.ablate_acetylcholine ? 1 : 0)
    };
    w.put_arr(cfg_values);
    double cdt = config.chem_dt_ms;
    w.put(cdt);
    w.put(tick);
    w.put(time_ms);
    w.put(sleep_started_ms);
    w.put(last_chem_ms);
    w.put(last_growth_ms);
    w.put(last_checkpoint_ms);
    w.put(dt_ms);
    w.put(substep_accum_ms);
    w.put(sleep_fade);
    w.put(wake_fade);
    w.put(epoch);
    w.put(next_newborn_cursor);
    w.put(core_count);
    w.put(initial_n);
    w.put(goal_x); w.put(goal_y); w.put(goal_est_x); w.put(goal_est_y); w.put(goal_strength); w.put(recall_drive);
    uint8_t ra = recall_active ? 1 : 0; w.put(ra);
    w.put(last_food_ms); w.put(last_extinction_ms);
    int32_t wtd = wall_turn_dir; w.put(wtd);
    w.put(last_wall_flip_ms);
    w.put_vec(spike_events);
    BrainMetrics m = metrics; w.put(m);
    BrainLayout l = layout; w.put(l);

    w.put(neurons.n);
    w.put_vec(neurons.v); w.put_vec(neurons.m); w.put_vec(neurons.h); w.put_vec(neurons.ngate); w.put_vec(neurons.cgate);
    w.put_vec(neurons.g_ampa); w.put_vec(neurons.g_nmda); w.put_vec(neurons.g_gaba); w.put_vec(neurons.g_gabab);
    w.put_vec(neurons.gna); w.put_vec(neurons.gk); w.put_vec(neurons.gca); w.put_vec(neurons.gkca); w.put_vec(neurons.gl); w.put_vec(neurons.cm);
    w.put_vec(neurons.gax);
    w.put_vec(neurons.i_ext); w.put_vec(neurons.ca_conc); w.put_vec(neurons.last_spike_ms); w.put_vec(neurons.post_trace);
    w.put_vec(neurons.rate_lp); w.put_vec(neurons.myelin); w.put_vec(neurons.el_mem);
    w.put_vec(neurons.voxel); w.put_vec(neurons.last_spike_tick); w.put_vec(neurons.out_head); w.put_vec(neurons.in_head);
    w.put_vec(neurons.region); w.put_vec(neurons.layer); w.put_vec(neurons.cell_class); w.put_vec(neurons.group);
    w.put_vec(neurons.flags); w.put_vec(neurons.newborn); w.put_vec(neurons.spiked);
    w.put_vec(neurons.column); w.put_vec(neurons.axon_delay_ticks); w.put_vec(neurons.init_delay_ticks);

    w.put(synapses.capacity); w.put(synapses.next_fresh); w.put(synapses.active_count);
    w.put(synapses.total_created); w.put(synapses.total_removed);
    w.put_vec(synapses.pre); w.put_vec(synapses.post); w.put_vec(synapses.next_out); w.put_vec(synapses.next_in);
    w.put_vec(synapses.w); w.put_vec(synapses.w_nmda); w.put_vec(synapses.delay); w.put_vec(synapses.tag);
    w.put_vec(synapses.trace_pre); w.put_vec(synapses.trace_post); w.put_vec(synapses.usage); w.put_vec(synapses.astro);
    w.put_vec(synapses.birth); w.put_vec(synapses.flags); w.put_vec(synapses.myelin); w.put_vec(synapses.reserved);
    w.put_vec(synapses.free_stack);

    w.put(chemistry.g); w.put(chemistry.voxel_count); w.put(chemistry.params);
    w.put_vec(chemistry.cur); w.put_vec(chemistry.nxt);

    w.put_vec(glia.astrocytes); w.put_vec(glia.oligodendrocytes); w.put_vec(glia.microglia);
    w.put_vec(glia.voxel_astro_head); w.put_vec(glia.voxel_astro_next);
    w.put_vec(glia.astro_synapse_head); w.put_vec(glia.astro_synapse_next);
    w.put(glia.prune_count); w.put(glia.myelin_updates); w.put(glia.astro_updates);

    w.put_vec(place_px); w.put_vec(place_py); w.put_vec(place_mem);
    uint32_t ng = uint32_t(groups.size());
    w.put(ng);
    for (const auto& g : groups) w.put_vec(g);
    w.put_vec(predicted_drive); w.put_vec(actual_drive); w.put_vec(short_term_neuromod); w.put_vec(last_rates);
    w.put_vec(in_sleep); w.put_vec(newborn_ids); w.put_vec(core_ids);
    write_arena(w, arena);
    write_checkpoint_file(path, w.b);
}

void Brain::load_checkpoint(const std::string& path) {
    std::vector<uint8_t> payload = read_checkpoint_file(path);
    Reader r(payload);
    char magic[8];
    r.get_bytes(magic, 8);
    if (std::memcmp(magic, kPayloadMagic, 8) != 0) throw std::runtime_error("not a biobrain state checkpoint");
    uint32_t version = r.get<uint32_t>();
    if (version != 3) throw std::runtime_error("unsupported biobrain checkpoint version");
    uint32_t cfg_values[8];
    r.get_arr(cfg_values);
    double cdt = r.get<double>();
    Config cfg;
    cfg.neurons = cfg_values[0];
    cfg.synapse_capacity = cfg_values[1];
    cfg.initial_syn_per_neuron = cfg_values[2];
    cfg.grid = cfg_values[3];
    cfg.seed = uint64_t(cfg_values[4]) | (uint64_t(cfg_values[5]) << 32);
    cfg.ablate_dopamine = cfg_values[6] != 0;
    cfg.ablate_acetylcholine = cfg_values[7] != 0;
    cfg.chem_dt_ms = cdt;
    cfg.quiet = true;
    cfg.scenario = "free";
    validate_config(cfg);
    initialize(cfg);

    tick = r.get<uint64_t>();
    time_ms = r.get<double>();
    sleep_started_ms = r.get<double>();
    last_chem_ms = r.get<double>();
    last_growth_ms = r.get<double>();
    last_checkpoint_ms = r.get<double>();
    dt_ms = r.get<float>();
    substep_accum_ms = r.get<float>();
    sleep_fade = r.get<float>();
    wake_fade = r.get<float>();
    epoch = r.get<uint16_t>();
    next_newborn_cursor = r.get<uint32_t>();
    core_count = r.get<uint32_t>();
    initial_n = r.get<uint32_t>();
    goal_x = r.get<float>(); goal_y = r.get<float>(); goal_est_x = r.get<float>(); goal_est_y = r.get<float>();
    goal_strength = r.get<float>(); recall_drive = r.get<float>();
    uint8_t ra = r.get<uint8_t>(); recall_active = ra != 0;
    last_food_ms = r.get<double>(); last_extinction_ms = r.get<double>();
    wall_turn_dir = r.get<int32_t>();
    last_wall_flip_ms = r.get<double>();
    spike_events = r.get_vec<SpikeEvent>();
    metrics = r.get<BrainMetrics>();
    layout = r.get<BrainLayout>();

    neurons.n = r.get<int>();
    neurons.v = r.get_vec<float>(); neurons.m = r.get_vec<float>(); neurons.h = r.get_vec<float>();
    neurons.ngate = r.get_vec<float>(); neurons.cgate = r.get_vec<float>();
    neurons.g_ampa = r.get_vec<float>(); neurons.g_nmda = r.get_vec<float>(); neurons.g_gaba = r.get_vec<float>(); neurons.g_gabab = r.get_vec<float>();
    neurons.gna = r.get_vec<float>(); neurons.gk = r.get_vec<float>(); neurons.gca = r.get_vec<float>();
    neurons.gkca = r.get_vec<float>(); neurons.gl = r.get_vec<float>(); neurons.cm = r.get_vec<float>();
    neurons.gax = r.get_vec<float>();
    neurons.i_ext = r.get_vec<float>(); neurons.ca_conc = r.get_vec<float>(); neurons.last_spike_ms = r.get_vec<float>();
    neurons.post_trace = r.get_vec<float>(); neurons.rate_lp = r.get_vec<float>(); neurons.myelin = r.get_vec<float>(); neurons.el_mem = r.get_vec<float>();
    neurons.voxel = r.get_vec<uint32_t>(); neurons.last_spike_tick = r.get_vec<int32_t>();
    neurons.out_head = r.get_vec<uint32_t>(); neurons.in_head = r.get_vec<uint32_t>();
    neurons.region = r.get_vec<uint8_t>(); neurons.layer = r.get_vec<uint8_t>(); neurons.cell_class = r.get_vec<uint8_t>();
    neurons.group = r.get_vec<uint8_t>(); neurons.flags = r.get_vec<uint8_t>(); neurons.newborn = r.get_vec<uint8_t>(); neurons.spiked = r.get_vec<uint8_t>();
    neurons.column = r.get_vec<uint16_t>(); neurons.axon_delay_ticks = r.get_vec<uint16_t>(); neurons.init_delay_ticks = r.get_vec<uint16_t>();

    uint64_t cap = r.get<uint64_t>();
    if (cap != synapses.capacity) throw std::runtime_error("checkpoint synapse capacity mismatch");
    synapses.next_fresh = r.get<uint64_t>();
    synapses.active_count = r.get<uint64_t>();
    synapses.total_created = r.get<uint64_t>();
    synapses.total_removed = r.get<uint64_t>();
    synapses.pre = r.get_vec<uint32_t>(); synapses.post = r.get_vec<uint32_t>(); synapses.next_out = r.get_vec<uint32_t>(); synapses.next_in = r.get_vec<uint32_t>();
    synapses.w = r.get_vec<uint16_t>(); synapses.w_nmda = r.get_vec<uint16_t>(); synapses.delay = r.get_vec<uint16_t>(); synapses.tag = r.get_vec<uint16_t>();
    synapses.trace_pre = r.get_vec<uint16_t>(); synapses.trace_post = r.get_vec<uint16_t>(); synapses.usage = r.get_vec<uint16_t>();
    synapses.astro = r.get_vec<uint16_t>(); synapses.birth = r.get_vec<uint16_t>(); synapses.flags = r.get_vec<uint16_t>();
    synapses.myelin = r.get_vec<uint16_t>(); synapses.reserved = r.get_vec<uint16_t>(); synapses.free_stack = r.get_vec<uint32_t>();

    chemistry.g = r.get<int>(); chemistry.voxel_count = r.get<uint32_t>(); chemistry.params = r.get<ChemParams>();
    chemistry.cur = r.get_vec<uint16_t>(); chemistry.nxt = r.get_vec<uint16_t>();

    glia.astrocytes = r.get_vec<AstrocyteState>(); glia.oligodendrocytes = r.get_vec<OligodendrocyteState>(); glia.microglia = r.get_vec<MicrogliaState>();
    glia.voxel_astro_head = r.get_vec<uint32_t>(); glia.voxel_astro_next = r.get_vec<uint32_t>();
    glia.astro_synapse_head = r.get_vec<uint32_t>(); glia.astro_synapse_next = r.get_vec<uint32_t>();
    glia.prune_count = r.get<uint64_t>(); glia.myelin_updates = r.get<uint64_t>(); glia.astro_updates = r.get<uint64_t>();

    place_px = r.get_vec<float>(); place_py = r.get_vec<float>(); place_mem = r.get_vec<float>();
    uint32_t ng = r.get<uint32_t>();
    if (ng != groups.size()) throw std::runtime_error("checkpoint group count mismatch");
    for (uint32_t i = 0; i < ng; ++i) groups[i] = r.get_vec<uint32_t>();
    predicted_drive = r.get_vec<float>(); actual_drive = r.get_vec<float>(); short_term_neuromod = r.get_vec<float>();
    last_rates = r.get_vec<float>(); in_sleep = r.get_vec<uint8_t>(); newborn_ids = r.get_vec<uint32_t>(); core_ids = r.get_vec<uint32_t>();
    read_arena(r, arena);
    initialized = true;
    if (using_cuda) cuda_upload_from_host(*this);
}

std::string Brain::status_json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(3);
    o << "{";
    o << "\"sim_time_ms\":" << metrics.time_ms;
    o << ",\"sleeping\":" << (metrics.sleeping ? "true" : "false");
    o << ",\"spikes\":" << metrics.spikes;
    o << ",\"mean_rate_hz\":" << metrics.mean_rate_hz;
    o << ",\"mean_voltage\":" << metrics.mean_voltage;
    o << ",\"active_synapses\":" << synapses.active_count;
    o << ",\"synapse_events\":" << metrics.synapse_events;
    o << ",\"dopamine\":" << metrics.dopamine;
    o << ",\"acetylcholine\":" << metrics.acetylcholine;
    o << ",\"norepinephrine\":" << metrics.norepinephrine;
    o << ",\"serotonin\":" << metrics.serotonin;
    o << ",\"cortisol\":" << metrics.cortisol;
    o << ",\"adenosine\":" << metrics.adenosine;
    o << ",\"adeno_burden\":" << metrics.adeno_burden;
    o << ",\"hunger\":" << metrics.hunger;
    o << ",\"pain\":" << metrics.pain;
    o << ",\"curiosity\":" << metrics.curiosity;
    o << ",\"fatigue\":" << metrics.fatigue;
    o << ",\"prediction_error\":" << metrics.prediction_error;
    o << ",\"memory_encodes\":" << metrics.memory_encodes;
    o << ",\"recalls\":" << metrics.recalls;
    o << ",\"goal_x\":" << metrics.goal_x << ",\"goal_y\":" << metrics.goal_y;
    o << ",\"goal_est_x\":" << metrics.goal_est_x << ",\"goal_est_y\":" << metrics.goal_est_y;
    o << ",\"recall_drive\":" << metrics.recall_drive;
    o << ",\"x\":" << arena.x << ",\"y\":" << arena.y << ",\"theta\":" << arena.theta;
    o << ",\"energy\":" << arena.energy << ",\"integrity\":" << arena.integrity;
    o << ",\"food_eaten\":" << arena.stats.food_eaten;
    o << ",\"button_presses\":" << arena.stats.button_presses;
    o << ",\"food_dispensed\":" << arena.stats.food_dispensed;
    o << ",\"replay_events\":" << metrics.replay_events;
    o << ",\"newborn_count\":" << metrics.newborn_count;
    o << "}";
    return o.str();
}

void Brain::print_status() const {
    std::cout << "t=" << std::fixed << std::setprecision(2) << (time_ms * 0.001) << "s"
              << " state=" << (metrics.sleeping ? "SLEEP" : "WAKE")
              << " x=" << arena.x << " y=" << arena.y
              << " E=" << arena.energy << " I=" << arena.integrity
              << " food=" << arena.stats.food_eaten << " presses=" << arena.stats.button_presses
              << " DA=" << metrics.dopamine << " ACh=" << metrics.acetylcholine
              << " adeno=" << metrics.adeno_burden
              << " mem=" << metrics.memory_encodes << " recall=" << metrics.recalls
              << " sleepN=" << metrics.sleep_transitions << " replay=" << metrics.replay_events
              << " syn=" << synapses.active_count << "\n";
}

}
