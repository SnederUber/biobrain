#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>
#include "biobrain/rng.hpp"

namespace bio {

struct Rgb {
    float r = 0.0f, g = 0.0f, b = 0.0f;
};

struct Wall {
    float x = 0.0f, y = 0.0f, w = 1.0f, h = 1.0f;
    Rgb color{0.45f, 0.45f, 0.5f};
};

struct Food {
    int id = 0;
    float x = 0.0f, y = 0.0f;
    float radius = 0.16f;
    float energy = 0.38f;
    Rgb color{0.95f, 0.75f, 0.1f};
    float scent = 1.0f;
    bool hidden = false;
    bool cache = false;
    float reveal_radius = 0.8f;
    float spin = 0.0f;
};

struct Hazard {
    int id = 0;
    float x = 0.0f, y = 0.0f;
    float radius = 0.6f;
    Rgb color{0.95f, 0.16f, 0.08f};
    float damage_rate = 0.35f;
    float phase = 0.0f;
};

struct Button {
    int id = 0;
    float x = 0.0f, y = 0.0f;
    float radius = 0.28f;
    Rgb color{0.15f, 0.85f, 0.25f};
    float dispense_x = 0.0f, dispense_y = 0.0f;
    float delay_s = 1.5f;
    float cooldown_s = 0.0f;
    float press_count = 0.0f;
    float press_flash = 0.0f;
    float press_energy = 0.0f;
    bool armed = true;
    int dispensed_count = 0;
};

struct SoundSource {
    int id = 0;
    float x = 0.0f, y = 0.0f;
    float freq = 440.0f;
    float amp = 0.5f;
    double start_s = 0.0;
    double end_s = 0.0;
    float phase0 = 0.0f;
    int kind = 0;
};

struct ScheduledDispense {
    int button_id = 0;
    double due_s = 0.0;
    float x = 0.0f, y = 0.0f;
};

struct ArenaEvent {
    enum Type : uint8_t {
        FoodEaten = 0,
        ButtonPressed = 1,
        FoodDispensed = 2,
        Pain = 3,
        SoundOnset = 4,
        Collision = 5,
        Touch = 6
    };
    Type type = FoodEaten;
    double t = 0.0;
    float x = 0.0f, y = 0.0f;
    int id = 0;
    float value = 0.0f;
    uint32_t aux = 0;
};

struct MotorCommand {
    float forward = 0.0f;
    float backward = 0.0f;
    float turn_left = 0.0f;
    float turn_right = 0.0f;
    float gaze_left = 0.0f;
    float gaze_right = 0.0f;
    float push = 0.0f;
    float vocal_pitch = 0.0f;
    float vocal_res = 0.0f;
    float vocal_amp = 0.0f;
};

struct GammatoneBand {
    float a1 = 0.0f;
    float a2 = 0.0f;
    float gain = 1.0f;
    float y1[4]{};
    float y2[4]{};
    float env = 0.0f;
    float fcmid = 0.0f;
};

struct SensorFrame {
    static constexpr int kRays = 64;
    static constexpr int kBands = 32;
    static constexpr int kAudioSpace = 8;
    float ray_rgb[kRays][3]{};
    float ray_dist[kRays]{};
    float ray_lum[kRays]{};
    float vis_on[kRays]{};
    float vis_off[kRays]{};
    float vis_rg[kRays]{};
    float vis_by[kRays]{};
    float audio_band[kBands]{};
    float audio_band_left[kBands]{};
    float audio_band_right[kBands]{};
    float audio_space[kAudioSpace]{};
    float olf_l = 0.0f;
    float olf_r = 0.0f;
    float tact[4]{};
    float prop[4]{};
    float pain = 0.0f;
    float audio_level_l = 0.0f;
    float audio_level_r = 0.0f;
    float audio_azimuth = 0.0f;
    float visual_motion_left = 0.0f;
    float visual_motion_right = 0.0f;
    float vocal_f0 = 0.0f;
    float vocal_f1 = 0.0f;
    float vocal_f2 = 0.0f;
    float vocal_amp = 0.0f;
    double timestamp = 0.0;
};

struct ArenaStats {
    double time_s = 0.0;
    double awake_energy = 0.0;
    int food_eaten = 0;
    int button_presses = 0;
    int food_dispensed = 0;
    float distance_travelled = 0.0f;
    float pain_events = 0.0f;
    double total_pain = 0.0;
    double sleep_time_s = 0.0;
};

class Arena {
public:
    static constexpr float kWidth = 10.0f;
    static constexpr float kHeight = 10.0f;
    static constexpr float kBodyRadius = 0.22f;
    static constexpr float kAudioRate = 8000.0f;
    static constexpr int kAudioSamplesPerTick = 4;

    double time_s = 0.0;
    uint64_t tick = 0;

    float x = 1.6f, y = 1.6f, theta = 0.0f;
    float v = 0.0f, omega = 0.0f;
    float gaze = 0.0f;
    float push_ext = 0.0f;
    float wheel_left = 0.0f, wheel_right = 0.0f;
    float energy = 0.72f;
    float integrity = 1.0f;
    float last_pain_time = -100.0f;
    double last_pain_event_time = -100.0;
    float pain_signal = 0.0f;
    bool asleep_pose = false;

    std::vector<Wall> walls;
    std::vector<Food> foods;
    std::vector<Hazard> hazards;
    std::vector<Button> buttons;
    std::vector<SoundSource> sounds;
    std::vector<ScheduledDispense> dispensers;
    std::vector<ArenaEvent> events;
    ArenaStats stats;
    SensorFrame sensors;

    float vocal_f0 = 140.0f;
    float vocal_f1 = 650.0f;
    float vocal_f2 = 1200.0f;
    float vocal_amp = 0.0f;
    float vocal_phase = 0.0f;
    float vocal_r1 = 0.0f, vocal_r2 = 0.0f;
    float vocal_b1 = 0.0f, vocal_b2 = 0.0f;
    float env_lp_amp = 0.0f;
    float env_lp_pitch = 0.5f;
    float env_lp_res = 0.4f;

    GammatoneBand left_bands[SensorFrame::kBands];
    GammatoneBand right_bands[SensorFrame::kBands];
    float prev_lum[SensorFrame::kRays]{};
    bool has_prev_lum = false;
    float sense_timer_ms = 0.0f;
    int next_food_id = 1;
    int next_hazard_id = 1;
    int next_button_id = 1;
    int next_sound_id = 1;
    int next_wall_id = 1;
    float contact[4]{};
    float tactile_signal[4]{};
    double last_gaze_update = 0.0;

    void init(uint64_t seed);
    void configure_default_world(Rng& rng);
    void clear_dynamic();
    void step(const MotorCommand& cmd, float dt_ms);
    void step_audio(float dt_s, const MotorCommand& cmd);
    void update_senses();

    int spawn_food(float fx, float fy, Rgb color, float energy, float scent, bool hidden, bool cache, float reveal_radius);
    int spawn_hazard(float hx, float hy, float radius, float damage_rate);
    int spawn_button(float bx, float by, Rgb color, float food_dx, float food_dy, float delay_s);
    int add_wall(float wx, float wy, float ww, float wh, Rgb color);
    int add_tone(float sx, float sy, float freq, float amp, double duration_s);
    void add_sound_event(float sx, float sy, float freq, float amp, double duration_s, int kind = 0);
    void add_pain(float amount, float px, float py);
    bool remove_food_id(int id);
    void clear_events();
    double nose_x() const;
    double nose_y() const;
    double dir_x() const;
    double dir_y() const;
    double gazex() const;
    double gazey() const;
    double nose_left_x() const;
    double nose_left_y() const;
    double nose_right_x() const;
    double nose_right_y() const;
    double head_x() const;
    double head_y() const;
    float sound_level_at(double px, double py, double t) const;
    float scent_at(double px, double py) const;
    bool point_in_wall(double px, double py) const;
    void push_body(double dx, double dy);
    void voice_sample(float& out) const;
    float vocal_sample(float dt_s);
    void write_summary_json(const std::string& path) const;
};

}
