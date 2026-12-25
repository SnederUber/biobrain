#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace bio {

struct NeuroInput {
    double dt_s = 1.0;
    double clock_h = 12.0;
    double light = 0.5;
    int activity = 0;
    double sleep_pressure = 0.3;
    double stress = 0.1;
    double social = 0.5;
    double cognitive = 0.2;
    double exercise = 0.0;
    double hunger = 0.3;
    bool sleeping = false;
    double hours_slept = 0.0;
    double sound_pan = 0.0;
    double tone_hz = 0.0;
    double rotation = 0.0;
    double touch = 0.0;
    double pain = 0.0;
    double odor = 0.0;
    double taste[5]{0, 0, 0, 0, 0};
    double food_fiber = 0.3;
    double fluid = 0.0;
};

struct CellCensus {
    double neurons_total = 0.0;
    double glia_total = 0.0;
    double cortex_neurons = 16.3e9;
    double cerebellum_neurons = 69.0e9;
    double rest_neurons = 0.8e9;
    double cortex_non_neuronal = 60.8e9;
    double cerebellum_non_neuronal = 16.1e9;
    double rest_non_neuronal = 7.7e9;
    double microglia = 4.0e9;
    double oligodendrocytes = 42.0e9;
    double astrocytes = 22.0e9;
    double ependymal = 0.1e9;
    double ng2 = 6.0e9;
    double pns_glia = 10.5e9;
    double enteric_neurons = 0.5e9;
    double retinal_neurons = 2.4e6;
    double cochlear_hair_cells = 30000.0;
    double olfactory_receptors = 12.0e6;
    double spinal_neurons = 0.15e9;
    double total() const { return neurons_total + glia_total; }
    std::string json() const;
};

struct HippoPattern {
    std::vector<float> raw;
    std::vector<float> dg;
    std::vector<float> ca1;
    int replay_count = 0;
    std::string label;
};

struct NeuroReport {
    double clock_h = 0.0;
    double melatonin = 0.0;
    double cortisol = 0.0;
    double adrenaline = 0.0;
    double insulin = 0.0;
    double glucagon = 0.0;
    double leptin = 0.0;
    double ghrelin = 0.0;
    double oxytocin = 0.0;
    double vasopressin = 0.0;
    double t3 = 0.0;
    double growth_hormone = 0.0;
    double histamine = 0.0;
    double endocannabinoid = 0.0;
    double il1 = 0.0;
    double il6 = 0.0;
    double tnf = 0.0;
    double pathogen = 0.0;
    double fever = 0.0;
    double microglia = 0.0;
    double illness_behavior = 0.0;
    double heart_rate = 0.0;
    double hrv = 0.0;
    double bp_sys = 0.0;
    double bp_dia = 0.0;
    double resp_rate = 0.0;
    double glucose = 0.0;
    double lactate = 0.0;
    double atp = 0.0;
    double temp_core = 0.0;
    double hydration = 0.0;
    double gut_serotonin = 0.0;
    double scfa = 0.0;
    double microbiome = 0.0;
    double vagal = 0.0;
    double ens_activity = 0.0;
    int sleep_stage = 0;
    double sleep_cycle_min = 0.0;
    double eeg[6]{};
    double bold[7]{};
    double csf_clearance = 0.0;
    double amyloid = 0.0;
    double symp = 0.3;
    double cells_json_placeholder = 0.0;
    std::string json() const;
};

const char* neuro_sleep_stage_name(int stage);

class NeuroSystem {
public:
    uint64_t seed = 1;
    double time_s = 0.0;
    double clock_h = 12.0;
    double phase = 0.0;
    double bmal1 = 0.5, per2 = 0.5, cry1 = 0.5;

    double crh = 0.1, acth = 0.1, cortisol = 0.15, adrenaline = 0.05, noradrenaline = 0.1;
    double tsh = 0.4, t3 = 0.5, gh = 0.2, insulin = 0.2, glucagon = 0.2, leptin = 0.5, ghrelin = 0.4;
    double oxytocin = 0.2, vasopressin = 0.3, melatonin = 0.05, histamine = 0.5, endocannabinoid = 0.1;
    double glucose = 5.0, lactate = 1.0, atp = 0.9, body_fat = 0.6, hydration = 0.9, temp_core = 36.7;
    double pathogen = 0.0, il1 = 0.02, il6 = 0.02, tnf = 0.02, microglia_activation = 0.05, fever = 0.0;
    double heart_rate = 68.0, hrv = 65.0, bp_sys = 118.0, bp_dia = 74.0, resp_rate = 14.0;
    double symp = 0.3, para = 0.7, baro = 0.0, neurovascular_baseline = 1.0;
    double gut_serotonin = 0.8, scfa = 0.4, microbiome = 0.6, gut_motility = 0.5, vagal_afferent = 0.2;
    double sleep_pressure = 0.3, adeno = 0.2, glymphatic = 0.0, amyloid = 0.05;
    int sleep_stage = 0;
    double sleep_cycle_min = 0.0;
    double eeg[6]{0.2, 0.2, 0.5, 0.3, 0.2, 0.2};
    double region_activity[7]{};
    double bold[7]{};
    double csf_clearance = 0.0;

    double crh_phasic = 0.0, sam_pulse = 0.0, infection = 0.0, oxy_pulse = 0.0;
    double dorsal_horn_gate = 0.0, touch_gate = 0.0, pain_signal = 0.0;
    double reflex_amp = 0.0, withdrawal = 0.0, crossed_extensor = 0.0;
    double gait_phase = 0.0, breath_phase = 0.0, diaphragm = 0.0;
    double theta_phase = 0.0, sharp_wave = 0.0, replay_events = 0.0;
    double saccade_pulse = 0.0;

    std::vector<float> cbl_granule;     // 96 granule expansion outputs
    std::vector<float> cbl_purkinje_w;  // parallel fiber -> Purkinje weights
    std::vector<float> cbl_mossy_w;     // mossy collateral -> deep nuclei weights
    std::vector<float> cbl_proj;        // fixed random projection 96 x 8
    double cbl_output = 0.0, cbl_error = 0.0, cbl_mse = 1.0, vor_gain = 0.6, vor_target = 0.6;
    double eye_velocity = 0.0;

    std::vector<HippoPattern> hippo;
    std::vector<float> dg_proj;
    std::vector<float> ca3_w;
    std::vector<float> last_ca3_recall;
    int hippo_dg_n = 64, hippo_in_n = 128;

    std::array<double, 8> bg_q{};
    std::array<double, 8> bg_elig{};
    double bg_last_rpe = 0.0;
    int bg_last_action = 0;
    uint64_t bg_calls = 0;
    double dopamine_tonic = 0.3, dopamine_phasic = 0.0;

    double gammatone_state[24][4]{};
    double auditory_band[24]{};
    double auditory_nerve = 0.0, azimuth = 0.0, ild_db = 0.0, itd_ms = 0.0;
    double kid_phase = 0.0;
    double olfactory_glomeruli[400]{};
    double olfactory_sparsity = 0.0;
    double taste_response[5]{};
    double pleasantness = 0.5;
    double touch_map[28]{};
    double pain_map[28]{};
    double two_point_mm = 30.0;
    double canal[3]{};
    double otolith[2]{};
    double head_angle = 0.0, gaze_angle = 0.0;
    double astro_ca = 0.1, glutamate_uptake = 0.5, oligo_myelination = 0.6;
    double sensory_gating = 1.0;
    double csf_production = 1.0;

    void init(uint64_t s);
    void step(const NeuroInput& in);
    void meal(double size, double fiber);
    void infect(double severity);
    void tendon_tap(double strength);
    void pain_stimulus(double strength, double touch_brush);
    void hear(double tone_hz, double pan, double tonelevel = 1.0);
    void smell(const double feature[8]);
    void taste_input(const double t[5]);
    void touch(int segment, double intensity);
    void rotate_head(double angular_accel, double dt_s);
    double cerebellum_step(const std::vector<float>& context, double target, bool learn, double lr = 0.02);
    void train_vor(double target_gain, double lr = 0.05);
    int hippo_encode(const std::vector<float>& pattern, const std::string& label);
    std::vector<float> hippo_recall(const std::vector<float>& cue, bool* recognized = nullptr);
    void hippo_replay(double minutes);
    int basal_select();
    void basal_reward(int action, double reward, double lr = 0.15);
    void new_day(double wake_clock_h);
    NeuroReport snapshot() const;
    std::string json() const;
    static CellCensus census();
private:
    void dg_transform(const std::vector<float>& in, std::vector<float>& dg) const;
};

}
