#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "biobrain/arena.hpp"
#include "biobrain/config.hpp"
#include "biobrain/hb.hpp"
#include "biobrain/human_gpu.hpp"
#include "biobrain/tiers.hpp"

namespace bio {

struct HumanMetrics {
    double time_ms = 0.0;
    double spikes_cold = 0.0;
    double spikes_warm = 0.0;
    double spikes_hot = 0.0;
    double spikes_cold_tick = 0.0;
    double spikes_warm_tick = 0.0;
    double spikes_hot_tick = 0.0;
    double rate_hz = 0.0;
    double rate_max = 0.0;
    double rate_cold = 0.0;
    double rate_warm = 0.0;
    double rate_hot = 0.0;
    double warm_events = 0.0;
    double hot_events = 0.0;
    double events_dropped = 0.0;
    double dopamine = 0.0;
    double acetylcholine = 0.0;
    double norepinephrine = 0.0;
    double serotonin = 0.4;
    double cortisol = 0.0;
    double adenosine = 0.0;
    double hunger = 0.0;
    double pain = 0.0;
    double fatigue = 0.0;
    double curiosity = 0.0;
    bool sleeping = false;
    uint64_t promotions = 0;
    uint64_t demotions = 0;
    uint64_t food_eaten = 0;
    uint64_t field_steps = 0;
    uint64_t ticks = 0;
    double learning_drive = 0.25;
    double novelty = 0.0;
    double prediction_error = 0.0;
    double learn_equiv_s = 0.0;
    uint64_t learned_synapses = 0;
    uint64_t reinforced = 0;
    uint64_t ltd_events = 0;
    uint64_t pruned = 0;
    uint64_t consolidated = 0;
    uint64_t edge_updates = 0;
    uint64_t rewires = 0;
    uint64_t trainable_params = 0;
    uint64_t global_credit_updates = 0;
    uint64_t thalamocortical_feedbacks = 0;
    uint64_t structural_rewires = 0;
    uint64_t microglia_prunes = 0;
    double credit_td_error_ema = 0.0;
    double astro_atp_mean = 1.0;
    double creb_active_frac = 0.0;
    double myelin_mean = 1.0;
};

struct HumanCensus {
    std::array<uint64_t, kRegionCount> region{};
    std::array<uint64_t, kRegionCount> region_synapses{};
    std::array<uint64_t, kTypeCount> type{};
    uint64_t total = 0;
    uint64_t synapses = 0;
};

struct TypeParam {
    float r0 = 2.0f;
    float delta = 0.5f;
    float tau = 10.0f;
    float adap_b = 0.35f;
    float tau_adap = 150.0f;
    float tau_syn = 5.0f;
    float eta = 0.0f;
};

const TypeParam& type_param(uint32_t t);
float qif_eta(float r0_hz, float delta, float tau_ms);
float qif_rate(float eta, float delta, float tau_ms, float drive);
void mpr_step(float& v, float& r, float drive, float eta, float delta, float tau_ms, float dt_ms);

class HumanBrain {
public:
    Config config;
    TierPlan plan;
    HumanMetrics metrics;
    HumanCensus census;
    Arena arena;

    uint32_t modules = 0;
    uint64_t populations = 0;
    uint32_t active_hot = 0;

    std::vector<uint8_t> mod_region;
    std::vector<uint32_t> reg_mod_off;
    std::vector<uint32_t> reg_mod_cnt;
    std::vector<uint64_t> mod_neurons;
    std::vector<uint64_t> pop_total;
    std::vector<uint64_t> c_cnt;
    std::vector<uint32_t> warm_n;
    std::vector<uint32_t> hot_n;
    std::vector<uint64_t> warm_mod_off;
    std::vector<uint32_t> w_acc;
    std::vector<uint32_t> h_acc;
    std::vector<int32_t> couple_src;
    std::vector<float> couple_w;
    float tk[kTypeCount][kTypeCount]{};
    std::array<uint32_t, kTypeCount> warm_elig{};
    std::array<uint32_t, kTypeCount> hot_elig{};

    double inh_gain = 1.0;
    double mod_gain = 1.0;
    double adeno = 0.0;
    double warm_drive_gain = 1.0;
    double warm_syn_gain = 1.0;
    double hot_drive_gain = 1.0;
    double hot_syn_gain = 1.0;

    std::vector<float> c_v, c_r, c_w, c_s, c_iext, c_rlp, c_rsrc;
    std::vector<float> proj_e, proj_i;
    std::vector<std::array<float, kChemCount>> mod_chem;
    std::vector<float> mod_sal;
    std::vector<float> mod_sal_tmp;
    std::vector<float> couple_e;
    std::vector<float> couple_act;
    std::vector<float> couple_row;
    std::vector<uint32_t> e_ctr;
    std::vector<uint32_t> l_ctr;
    std::vector<uint32_t> l_target;
    std::vector<float> l_w;
    std::vector<float> l_tag;
    std::vector<float> warm_syn_w;
    std::vector<float> hot_syn_w;
    std::vector<float> mod_astro_atp;
    std::vector<float> mod_creb;
    std::vector<float> mod_microglia;
    std::vector<float> couple_myelin;
    std::vector<float> visual_thal_vec;
    float visual_salience = 0.0f;
    std::array<float, kRegionCount> fa_proj{};
    double credit_value_ema = 0.0;
    int ws_target_region = -1;
    float ws_feedback_gain = 0.0f;
    int ws_feedback_rounds = 0;
    std::vector<uint32_t> h_last;
    std::vector<uint32_t> h_hist;
    std::vector<uint32_t> h_hist_cnt;
    std::array<float, 10> sens_vec{};
    std::array<float, 10> pred_vec{};
    double novelty = 0.0;
    double prediction_error = 0.0;
    double learning_drive = 0.25;
    double exploration = 0.0;
    double learn_accum = 0.0;
    std::vector<float> part_buf;
    std::vector<float> cpart_buf;
    std::vector<float> stats_buf;
    std::vector<float> chem_stats;
    std::vector<float> motor_out;
    std::vector<float> thal_drive;
    std::vector<float> tp_eta, tp_delta, tp_tau, tp_adap, tp_tauadap;

    std::vector<float> w_v, w_ge, w_gi, w_ad;
    std::vector<uint32_t> w_pop;
    std::vector<uint8_t> w_refr;
    std::vector<hb::WarmEv> w_ring;
    std::vector<uint32_t> w_ring_cnt;
    std::vector<uint32_t> w_ctr;
    std::vector<uint32_t> w_spike_list;
    std::vector<uint32_t> w_ring_off;
    std::vector<uint16_t> w_ring_n;

    std::vector<float> h_v, h_w, h_ge, h_gn, h_gi, h_dep;
    std::vector<uint32_t> h_pop;
    std::vector<uint8_t> h_refr;
    std::vector<hb::HotEv> h_ring;
    std::vector<uint32_t> h_ring_cnt;
    std::vector<uint32_t> h_ctr;
    std::vector<uint32_t> h_spike_list;
    std::vector<uint32_t> h_ring_off;
    std::vector<uint16_t> h_ring_n;
    std::vector<uint32_t> block_pop;
    std::vector<uint32_t> block_mod;
    std::vector<uint32_t> mod_hot_off;
    std::vector<uint32_t> mod_hot_list;

    std::unique_ptr<HumanGpu> gpu;
    bool use_gpu = false;
    const hb::Api* api = nullptr;
    hb::DevField df;
    hb::DevChem dc;
    hb::DevWarm dw;
    hb::DevHot dh;
    hb::SensoryArgs sa;
    hb::DevEdge de;
    hb::DevEngram dg;
    float* k_couple_e = nullptr;
    float* k_couple_act = nullptr;
    float* k_couple_row = nullptr;
    float* k_l_w = nullptr;
    float* k_l_tag = nullptr;
    uint32_t* k_l_target = nullptr;
    uint32_t* k_l_ctr = nullptr;
    uint32_t* k_e_ctr = nullptr;
    float* k_part = nullptr;
    float* k_cpart = nullptr;
    float* k_stats = nullptr;
    float* k_chem_stats = nullptr;
    float* k_thal = nullptr;
    float* k_chem = nullptr;

    uint64_t tick = 0;
    double time_ms = 0.0;
    double mf_accum = 0.0;
    double next_promote_ms = 0.0;
    double sleep_start_ms = 0.0;
    bool sleeping = false;
    bool external_body = false;
    bool initialized = false;

    HumanBrain();
    ~HumanBrain();
    HumanBrain(const HumanBrain&) = delete;
    HumanBrain& operator=(const HumanBrain&) = delete;

    void initialize(const Config& cfg);
    void build_census();
    void build_coupling();
    void build_tiers();
    void build_warm();
    void build_hot();
    void rebuild_mod_hot();
    void bind_kernels();

    void step(float dt_ms);
    void launch_learning();
    void launch_field(float dt_ms);
    void finish_field(float dt_ms);
    void build_thal_drive();
    void sync_tick();
    void step_warm(float dt_ms);
    void step_hot(float dt_ms);
    void deliver_warm();
    void deliver_hot();
    void process_arena_events();
    void update_sleep(float dt_ms);
    MotorCommand decode_motor() const;
    void promote_blocks();
    void set_visual_features(const std::vector<float>& feats, float salience = 1.0f);
    void apply_workspace_feedback(Region target_region, float gain, int rounds = 3);
    void apply_global_credit(double reward);
    void inject_chem(uint32_t region, uint32_t chem, float amount);

    std::string status_json() const;
    void print_status() const;
    void save_checkpoint(const std::string& path) const;
    void load_checkpoint(const std::string& path);
};

}
