#include "biobrain/arena.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>

namespace bio {

namespace {

constexpr float kFs = Arena::kAudioRate;
constexpr float kFovHalf = 0.98f;
constexpr float kMaxRayDist = 6.5f;
constexpr float kTwoPiA = 6.28318530718f;

struct RayHit {
    float t = 1e9f;
    Rgb color{};
    bool hit = false;
};

bool ray_circle(float ox, float oy, float dx, float dy, float cx, float cy, float r, float& t_out) {
    float ocx = ox - cx;
    float ocy = oy - cy;
    float b = ocx * dx + ocy * dy;
    float c = ocx * ocx + ocy * ocy - r * r;
    float disc = b * b - c;
    if (disc < 0.0f) return false;
    float s = std::sqrt(disc);
    float t = -b - s;
    if (t < 0.001f) t = -b + s;
    if (t < 0.001f) return false;
    t_out = t;
    return true;
}

bool ray_aabb(float ox, float oy, float dx, float dy, const Wall& w, float& t_out) {
    float tmin = 0.001f;
    float tmax = 1e9f;
    auto slab = [&](float o, float d, float lo, float hi) -> bool {
        if (std::fabs(d) < 1e-8f) {
            return o >= lo && o <= hi;
        }
        float t1 = (lo - o) / d;
        float t2 = (hi - o) / d;
        if (t1 > t2) std::swap(t1, t2);
        tmin = std::max(tmin, t1);
        tmax = std::min(tmax, t2);
        return tmin <= tmax;
    };
    if (!slab(ox, dx, w.x, w.x + w.w)) return false;
    if (!slab(oy, dy, w.y, w.y + w.h)) return false;
    t_out = tmin;
    return tmin < tmax;
}

float sound_attenuation(float d) {
    if (d < 0.0f) d = 0.0f;
    return 1.0f / (1.0f + 0.55f * d + 0.10f * d * d);
}

float smooth_toward(float cur, float target, float rate, float dt) {
    float a = 1.0f - std::exp(-rate * dt);
    return cur + (target - cur) * a;
}

}

void Arena::init(uint64_t seed) {
    (void)seed;
    time_s = 0.0;
    tick = 0;
    clear_dynamic();
    x = 1.7f;
    y = 1.7f;
    theta = 0.35f;
    v = 0.0f;
    omega = 0.0f;
    gaze = 0.0f;
    push_ext = 0.0f;
    wheel_left = 0.0f;
    wheel_right = 0.0f;
    energy = 0.74f;
    integrity = 1.0f;
    last_pain_time = -100.0f;
    last_pain_event_time = -100.0;
    pain_signal = 0.0f;
    asleep_pose = false;
    vocal_f0 = 140.0f;
    vocal_f1 = 650.0f;
    vocal_f2 = 1200.0f;
    vocal_amp = 0.0f;
    vocal_phase = 0.0f;
    vocal_r1 = vocal_r2 = vocal_b1 = vocal_b2 = 0.0f;
    env_lp_amp = 0.0f;
    env_lp_pitch = 0.5f;
    env_lp_res = 0.4f;
    has_prev_lum = false;
    sense_timer_ms = 0.0f;
    for (int i = 0; i < 4; ++i) {
        contact[i] = 0.0f;
        tactile_signal[i] = 0.0f;
    }
    for (int b = 0; b < SensorFrame::kBands; ++b) {
        float frac = float(b) / float(SensorFrame::kBands - 1);
        float fc = 80.0f * std::pow(3500.0f / 80.0f, frac);
        for (int ear = 0; ear < 2; ++ear) {
            GammatoneBand& band = ear == 0 ? left_bands[b] : right_bands[b];
            float bw = 24.7f * (4.37f * fc / 1000.0f + 1.0f) * 1.019f;
            float r = std::exp(-kTwoPiA * bw / kFs);
            float cfo = std::cos(kTwoPiA * fc / kFs);
            band.a1 = -2.0f * r * cfo;
            band.a2 = r * r;
            band.fcmid = fc;
            for (int s = 0; s < 4; ++s) {
                band.y1[s] = 0.0f;
                band.y2[s] = 0.0f;
            }
            float cal_y1[4] = {0, 0, 0, 0};
            float cal_y2[4] = {0, 0, 0, 0};
            double sumsq = 0.0;
            int N = 4096;
            for (int n = 0; n < N; ++n) {
                float xin = std::sin(kTwoPiA * fc * float(n) / kFs);
                float y = xin;
                for (int s = 0; s < 4; ++s) {
                    float o = y - band.a1 * cal_y1[s] - band.a2 * cal_y2[s];
                    cal_y2[s] = cal_y1[s];
                    cal_y1[s] = o;
                    y = o;
                }
                if (n > N / 2) sumsq += double(y) * double(y);
            }
            double rms = std::sqrt(sumsq / double(N / 2));
            band.gain = float(1.0 / std::max(1e-9, rms));
            band.env = 0.0f;
        }
    }
    sensors = SensorFrame{};
}

void Arena::clear_dynamic() {
    walls.clear();
    foods.clear();
    hazards.clear();
    buttons.clear();
    sounds.clear();
    dispensers.clear();
    events.clear();
    stats = ArenaStats{};
    prev_lum[0] = 0.0f;
}

void Arena::configure_default_world(Rng& rng) {
    walls.clear();
    foods.clear();
    hazards.clear();
    buttons.clear();
    sounds.clear();
    dispensers.clear();
    events.clear();
    stats = ArenaStats{};
    stats.time_s = 0.0;
    add_wall(4.3f, 2.0f, 0.5f, 2.2f, Rgb{0.42f, 0.44f, 0.52f});
    add_wall(6.4f, 5.6f, 2.2f, 0.45f, Rgb{0.40f, 0.46f, 0.50f});
    add_wall(2.2f, 6.6f, 0.45f, 1.8f, Rgb{0.46f, 0.42f, 0.50f});
    spawn_food(7.8f, 1.3f, Rgb{0.96f, 0.78f, 0.12f}, 0.36f, 1.0f, false, false, 0.0f);
    spawn_food(2.0f, 8.4f, Rgb{0.96f, 0.78f, 0.12f}, 0.36f, 1.0f, false, false, 0.0f);
    spawn_food(8.3f, 8.2f, Rgb{0.96f, 0.78f, 0.12f}, 0.36f, 1.0f, false, false, 0.0f);
    spawn_food(5.6f, 3.9f, Rgb{0.96f, 0.78f, 0.12f}, 0.36f, 1.0f, false, false, 0.0f);
    spawn_hazard(6.0f, 7.4f, 0.85f, 0.35f);
    spawn_hazard(1.2f, 4.6f, 0.70f, 0.35f);
    spawn_hazard(8.8f, 4.9f, 0.75f, 0.35f);
    spawn_button(5.3f, 1.25f, Rgb{0.12f, 0.86f, 0.24f}, 0.0f, 0.85f, 1.5f);
    spawn_button(7.2f, 6.9f, Rgb{0.14f, 0.36f, 0.95f}, 0.85f, 0.0f, 1.2f);
    (void)rng;
}

double Arena::dir_x() const { return std::cos(double(theta)); }
double Arena::dir_y() const { return std::sin(double(theta)); }
double Arena::gazex() const { return std::cos(double(theta + gaze)); }
double Arena::gazey() const { return std::sin(double(theta + gaze)); }
double Arena::nose_x() const { return double(x) + dir_x() * (double(kBodyRadius) + 0.04); }
double Arena::nose_y() const { return double(y) + dir_y() * (double(kBodyRadius) + 0.04); }
double Arena::head_x() const { return double(x) + dir_x() * 0.08; }
double Arena::head_y() const { return double(y) + dir_y() * 0.08; }
double Arena::nose_left_x() const { return double(x) + dir_x() * 0.24 - dir_y() * 0.14; }
double Arena::nose_left_y() const { return double(y) + dir_y() * 0.24 + dir_x() * 0.14; }
double Arena::nose_right_x() const { return double(x) + dir_x() * 0.24 + dir_y() * 0.14; }
double Arena::nose_right_y() const { return double(y) + dir_y() * 0.24 - dir_x() * 0.14; }

bool Arena::point_in_wall(double px, double py) const {
    for (const auto& w : walls) {
        if (px >= w.x && px <= w.x + w.w && py >= w.y && py <= w.y + w.h) return true;
    }
    return px < 0.05f || py < 0.05f || px > kWidth - 0.05f || py > kHeight - 0.05f;
}

int Arena::add_wall(float wx, float wy, float ww, float wh, Rgb color) {
    Wall w;
    w.x = wx;
    w.y = wy;
    w.w = ww;
    w.h = wh;
    w.color = color;
    walls.push_back(w);
    return next_wall_id++;
}

int Arena::spawn_food(float fx, float fy, Rgb color, float food_energy, float scent, bool hidden, bool cache, float reveal_radius) {
    Food f;
    f.id = next_food_id++;
    f.x = fx;
    f.y = fy;
    f.color = color;
    f.energy = food_energy;
    f.scent = scent;
    f.hidden = hidden;
    f.cache = cache;
    f.reveal_radius = reveal_radius;
    foods.push_back(f);
    return f.id;
}

int Arena::spawn_hazard(float hx, float hy, float radius, float damage_rate) {
    Hazard h;
    h.id = next_hazard_id++;
    h.x = hx;
    h.y = hy;
    h.radius = radius;
    h.damage_rate = damage_rate;
    hazards.push_back(h);
    return h.id;
}

int Arena::spawn_button(float bx, float by, Rgb color, float food_dx, float food_dy, float delay_s) {
    Button b;
    b.id = next_button_id++;
    b.x = bx;
    b.y = by;
    b.color = color;
    b.dispense_x = bx + food_dx;
    b.dispense_y = by + food_dy;
    b.delay_s = delay_s;
    buttons.push_back(b);
    return b.id;
}

int Arena::add_tone(float sx, float sy, float freq, float amp, double duration_s) {
    SoundSource s;
    s.id = next_sound_id++;
    s.x = sx;
    s.y = sy;
    s.freq = freq;
    s.amp = amp;
    s.start_s = time_s;
    s.end_s = time_s + duration_s;
    s.kind = 0;
    sounds.push_back(s);
    ArenaEvent ev;
    ev.type = ArenaEvent::SoundOnset;
    ev.t = time_s;
    ev.x = sx;
    ev.y = sy;
    ev.id = s.id;
    ev.value = freq;
    events.push_back(ev);
    return s.id;
}

void Arena::add_sound_event(float sx, float sy, float freq, float amp, double duration_s, int kind) {
    SoundSource s;
    s.id = next_sound_id++;
    s.x = sx;
    s.y = sy;
    s.freq = freq;
    s.amp = amp;
    s.start_s = time_s;
    s.end_s = time_s + duration_s;
    s.kind = kind;
    sounds.push_back(s);
}

bool Arena::remove_food_id(int id) {
    for (size_t i = 0; i < foods.size(); ++i) {
        if (foods[i].id == id) {
            foods.erase(foods.begin() + long(i));
            return true;
        }
    }
    return false;
}

void Arena::clear_events() { events.clear(); }

void Arena::add_pain(float amount, float px, float py) {
    if (amount <= 0.0f) return;
    integrity = clampf(integrity - amount, 0.0f, 1.0f);
    pain_signal = clampf(pain_signal + amount * 6.0f, 0.0f, 4.0f);
    last_pain_time = float(time_s);
    stats.total_pain += double(amount);
    if (time_s - last_pain_event_time > 0.15) {
        last_pain_event_time = time_s;
        ArenaEvent ev;
        ev.type = ArenaEvent::Pain;
        ev.t = time_s;
        ev.x = px;
        ev.y = py;
        ev.value = amount;
        events.push_back(ev);
    }
}

void Arena::push_body(double dx, double dy) {
    x = clampf(float(double(x) + dx), kBodyRadius, kWidth - kBodyRadius);
    y = clampf(float(double(y) + dy), kBodyRadius, kHeight - kBodyRadius);
}

float Arena::scent_at(double px, double py) const {
    float s = 0.0f;
    for (const auto& f : foods) {
        if (f.hidden || f.scent <= 0.0f) continue;
        float dx = float(px) - f.x;
        float dy = float(py) - f.y;
        float d = std::sqrt(dx * dx + dy * dy);
        s += f.scent * std::exp(-d / 2.2f);
    }
    return s;
}

float Arena::sound_level_at(double px, double py, double t) const {
    float level = 0.0f;
    for (const auto& s : sounds) {
        if (t < s.start_s || t >= s.end_s) continue;
        float dx = float(px) - s.x;
        float dy = float(py) - s.y;
        float d = std::sqrt(dx * dx + dy * dy);
        level += s.amp * sound_attenuation(d);
    }
    return level;
}

void Arena::voice_sample(float& out) const {
    out = 0.0f;
}

float Arena::vocal_sample(float dt_s) {
    (void)dt_s;
    float amp = env_lp_amp;
    if (amp < 0.0005f) {
        vocal_b1 = vocal_b2 = vocal_r1 = vocal_r2 = 0.0f;
        return 0.0f;
    }
    float f0 = 95.0f + 245.0f * env_lp_pitch;
    float f1 = 360.0f + 560.0f * env_lp_res;
    float f2 = 1100.0f + 1400.0f * env_lp_res;
    vocal_f0 = f0;
    vocal_f1 = f1;
    vocal_f2 = f2;
    vocal_phase += f0 / kFs;
    if (vocal_phase >= 1.0f) vocal_phase -= 1.0f;
    float saw = 2.0f * vocal_phase - 1.0f;
    float glot = saw * (0.6f + 0.4f * std::sin(kTwoPiA * vocal_phase));
    float r1 = std::exp(-kTwoPiA * 70.0f / kFs);
    float o1 = 2.0f * r1 * std::cos(kTwoPiA * f1 / kFs);
    float y1 = glot + o1 * vocal_b1 - r1 * r1 * vocal_b2;
    vocal_b2 = vocal_b1;
    vocal_b1 = y1;
    float r2 = std::exp(-kTwoPiA * 110.0f / kFs);
    float o2 = 2.0f * r2 * std::cos(kTwoPiA * f2 / kFs);
    float y2 = glot * 0.5f + o2 * vocal_r1 - r2 * r2 * vocal_r2;
    vocal_r2 = vocal_r1;
    vocal_r1 = y2;
    float sig = (y1 * (1.0f - r1) + y2 * 0.55f * (1.0f - r2) + glot * 0.18f);
    return clampf(sig * amp * 0.85f, -1.0f, 1.0f);
}

void Arena::step_audio(float dt_s, const MotorCommand& cmd) {
    (void)cmd;
    int n_samples = kAudioSamplesPerTick;
    double sample_dt = double(dt_s) / double(n_samples);
    float f_dt = float(sample_dt);
    float env_alpha = 1.0f - std::exp(-f_dt / 0.006f);
    float px = float(x);
    float py = float(y);
    float perp_x = -float(std::sin(double(theta))) * 0.085f;
    float perp_y = float(std::cos(double(theta))) * 0.085f;
    float lx = px - perp_x, ly = py - perp_y;
    float rx = px + perp_x, ry = py + perp_y;
    float vox = 0.0f;
    for (int s = 0; s < n_samples; ++s) {
        double t = time_s - double(dt_s) + double(s + 1) * sample_dt;
        float mix_l = 0.0f;
        float mix_r = 0.0f;
        vox = vocal_sample(f_dt);
        mix_l += vox * 0.8f;
        mix_r += vox * 0.8f;
        for (const auto& src : sounds) {
            if (t < src.start_s || t >= src.end_s) continue;
            double age = t - src.start_s;
            double remain = src.end_s - t;
            float env = float(std::min(1.0, age / 0.008)) * float(std::min(1.0, remain / 0.015));
            float val = src.amp * env * std::sin(float(kTwoPiA * src.freq * age) + src.phase0);
            float dl = std::sqrt((lx - src.x) * (lx - src.x) + (ly - src.y) * (ly - src.y));
            float dr = std::sqrt((rx - src.x) * (rx - src.x) + (ry - src.y) * (ry - src.y));
            mix_l += val * sound_attenuation(dl);
            mix_r += val * sound_attenuation(dr);
        }
        for (const auto& h : hazards) {
            float pulse = 0.55f + 0.45f * std::sin(kTwoPiA * 2.4f * float(t) + float(h.id) * 1.7f);
            float env = 0.20f * pulse;
            float val_l = env * std::sin(kTwoPiA * (150.0f + 35.0f * float(h.id % 4)) * float(t));
            float dl = std::sqrt((lx - h.x) * (lx - h.x) + (ly - h.y) * (ly - h.y));
            float dr = std::sqrt((rx - h.x) * (rx - h.x) + (ry - h.y) * (ry - h.y));
            mix_l += val_l * sound_attenuation(dl) * 0.8f;
            mix_r += val_l * sound_attenuation(dr) * 0.8f;
        }
        mix_l = clampf(mix_l, -3.0f, 3.0f);
        mix_r = clampf(mix_r, -3.0f, 3.0f);
        for (int b = 0; b < SensorFrame::kBands; ++b) {
            auto run_band = [&](GammatoneBand& band, float xin) {
                float y = xin;
                for (int st = 0; st < 4; ++st) {
                    float o = y - band.a1 * band.y1[st] - band.a2 * band.y2[st];
                    band.y2[st] = band.y1[st];
                    band.y1[st] = o;
                    y = o;
                }
                float mag = std::fabs(y * band.gain);
                band.env += (mag - band.env) * env_alpha;
                if (band.env < 0.0f) band.env = 0.0f;
                if (band.env > 8.0f) band.env = 8.0f;
            };
            run_band(left_bands[b], mix_l);
            run_band(right_bands[b], mix_r);
        }
    }
}

void Arena::update_senses() {
    SensorFrame& sf = sensors;
    sf.timestamp = time_s;
    float ox = float(x);
    float oy = float(y);
    float f0 = theta + gaze;
    for (int r = 0; r < SensorFrame::kRays; ++r) {
        float frac = float(r) / float(SensorFrame::kRays - 1);
        float ang = f0 + (-kFovHalf + 2.0f * kFovHalf * frac);
        float dx = std::cos(ang);
        float dy = std::sin(ang);
        RayHit best;
        float t = 0.0f;
        for (const auto& w : walls) {
            if (ray_aabb(ox, oy, dx, dy, w, t) && t < best.t) {
                best.t = t;
                best.color = w.color;
                best.hit = true;
            }
        }
        for (const auto& btn : buttons) {
            if (ray_circle(ox, oy, dx, dy, btn.x, btn.y, btn.radius, t) && t < best.t) {
                best.t = t;
                best.color = btn.color;
                best.hit = true;
            }
        }
        for (const auto& fd : foods) {
            if (fd.hidden) continue;
            if (ray_circle(ox, oy, dx, dy, fd.x, fd.y, fd.radius, t) && t < best.t) {
                best.t = t;
                best.color = fd.color;
                best.hit = true;
            }
        }
        for (const auto& hz : hazards) {
            if (ray_circle(ox, oy, dx, dy, hz.x, hz.y, hz.radius, t) && t < best.t) {
                best.t = t;
                best.color = hz.color;
                best.hit = true;
            }
        }
        float bx = 1e9f, by = 1e9f;
        if (dx > 1e-6f) bx = (kWidth - ox) / dx;
        else if (dx < -1e-6f) bx = (0.0f - ox) / dx;
        if (dy > 1e-6f) by = (kHeight - oy) / dy;
        else if (dy < -1e-6f) by = (0.0f - oy) / dy;
        float tb = std::min(bx, by);
        if (tb > 0.0f && tb < best.t) {
            best.t = tb;
            best.color = Rgb{0.24f, 0.27f, 0.34f};
            best.hit = true;
        }
        float dist = kMaxRayDist;
        Rgb col{0.045f, 0.055f, 0.075f};
        if (best.hit && best.t < kMaxRayDist) {
            dist = best.t;
            float att = 1.0f / (1.0f + 0.10f * dist + 0.030f * dist * dist);
            col.r = best.color.r * (0.28f + 0.85f * att);
            col.g = best.color.g * (0.28f + 0.85f * att);
            col.b = best.color.b * (0.28f + 0.85f * att);
            float glow = 0.0f;
            for (const auto& fd : foods) {
                if (!fd.hidden) {
                    float ddx = fd.x - ox - dx * dist;
                    float ddy = fd.y - oy - dy * dist;
                    if (ddx * ddx + ddy * ddy < 0.25f) glow = 0.18f;
                }
            }
            col.r += glow;
            col.g += glow * 0.75f;
        }
        sf.ray_rgb[r][0] = clampf(col.r, 0.0f, 1.5f);
        sf.ray_rgb[r][1] = clampf(col.g, 0.0f, 1.5f);
        sf.ray_rgb[r][2] = clampf(col.b, 0.0f, 1.5f);
        sf.ray_dist[r] = dist;
        sf.ray_lum[r] = 0.299f * col.r + 0.587f * col.g + 0.114f * col.b;
    }
    float motion_left = 0.0f;
    float motion_right = 0.0f;
    for (int r = 0; r < SensorFrame::kRays; ++r) {
        int rm = r > 0 ? r - 1 : r;
        int rp = r + 1 < SensorFrame::kRays ? r + 1 : r;
        float nb = 0.5f * (sf.ray_lum[rm] + sf.ray_lum[rp]);
        float lum = sf.ray_lum[r];
        float cs = lum - nb;
        float motion = has_prev_lum ? (lum - prev_lum[r]) : 0.0f;
        if (r < SensorFrame::kRays / 2) motion_left += std::max(0.0f, motion);
        else motion_right += std::max(0.0f, motion);
        float on = 0.28f * lum + std::max(0.0f, cs) + 1.2f * std::max(0.0f, motion);
        float off = std::max(0.0f, -cs) + 1.2f * std::max(0.0f, -motion) + 0.08f * (1.0f - lum);
        sf.vis_on[r] = clampf(on, 0.0f, 2.0f);
        sf.vis_off[r] = clampf(off, 0.0f, 2.0f);
        float rg = (sf.ray_rgb[r][0] - sf.ray_rgb[r][1]) * 0.8f;
        float by = (sf.ray_rgb[r][2] - 0.5f * (sf.ray_rgb[r][0] + sf.ray_rgb[r][1])) * 0.75f;
        sf.vis_rg[r] = clampf(rg, -0.7f, 1.2f);
        sf.vis_by[r] = clampf(by, -0.7f, 1.2f);
        prev_lum[r] = lum;
    }
    has_prev_lum = true;
    sf.visual_motion_left = clampf(motion_left / 16.0f, 0.0f, 1.5f);
    sf.visual_motion_right = clampf(motion_right / 16.0f, 0.0f, 1.5f);

    float e_tot_l = 0.0f, e_tot_r = 0.0f, e_low_l = 0.0f, e_low_r = 0.0f;
    for (int b = 0; b < SensorFrame::kBands; ++b) {
        float el = left_bands[b].env;
        float er = right_bands[b].env;
        sf.audio_band_left[b] = el;
        sf.audio_band_right[b] = er;
        sf.audio_band[b] = std::max(el, er);
        e_tot_l += el;
        e_tot_r += er;
        if (b < 20) {
            e_low_l += el;
            e_low_r += er;
        }
    }
    sf.audio_level_l = e_tot_l / 32.0f;
    sf.audio_level_r = e_tot_r / 32.0f;
    float az = clampf((e_low_r - e_low_l) / (e_low_r + e_low_l + 0.02f), -1.0f, 1.0f);
    sf.audio_azimuth = az;
    float salience = clampf((e_low_l + e_low_r) * 0.9f, 0.0f, 1.5f);
    float wspec[4] = {1.0f, 0.85f, 0.65f, 0.45f};
    for (int j = 0; j < 4; ++j) {
        sf.audio_space[j] = std::max(0.0f, -az) * wspec[j] * salience;
        sf.audio_space[4 + j] = std::max(0.0f, az) * wspec[j] * salience;
    }

    float sl = scent_at(nose_left_x(), nose_left_y());
    float sr = scent_at(nose_right_x(), nose_right_y());
    sf.olf_l = clampf(sl, 0.0f, 1.6f);
    sf.olf_r = clampf(sr, 0.0f, 1.6f);

    for (int i = 0; i < 4; ++i) {
        sf.tact[i] = tactile_signal[i];
    }
    sf.tact[0] = std::max(sf.tact[0], contact[0]);
    sf.tact[1] = std::max(sf.tact[1], contact[1]);
    sf.tact[2] = std::max(sf.tact[2], contact[2]);
    sf.tact[3] = std::max(sf.tact[3], contact[3]);
    for (const auto& btn : buttons) {
        float dx = btn.x - float(x);
        float dy = btn.y - float(y);
        float d = std::sqrt(dx * dx + dy * dy);
        if (d < btn.radius + kBodyRadius + 0.10f) {
            sf.tact[0] = std::max(sf.tact[0], 0.8f);
        }
    }
    sf.prop[0] = clampf(v / 1.25f, -1.0f, 1.0f);
    sf.prop[1] = clampf(omega / 2.6f, -1.0f, 1.0f);
    sf.prop[2] = clampf(gaze / 1.25f, -1.0f, 1.0f);
    sf.prop[3] = clampf(push_ext, 0.0f, 1.0f);
    sf.pain = clampf(pain_signal, 0.0f, 2.0f);
    sf.vocal_f0 = vocal_f0;
    sf.vocal_f1 = vocal_f1;
    sf.vocal_f2 = vocal_f2;
    sf.vocal_amp = env_lp_amp;
}

void Arena::step(const MotorCommand& cmd_in, float dt_ms) {
    const float dt = dt_ms * 0.001f;
    MotorCommand cmd = cmd_in;
    if (asleep_pose) {
        cmd.forward = cmd.backward = cmd.turn_left = cmd.turn_right = 0.0f;
        cmd.gaze_left = cmd.gaze_right = 0.0f;
        cmd.push = 0.0f;
        cmd.vocal_amp = 0.0f;
    }
    ++tick;
    time_s += double(dt);
    stats.time_s = time_s;

    contact[0] = contact[1] = contact[2] = contact[3] = 0.0f;
    for (auto& b : buttons) {
        b.cooldown_s = std::max(0.0f, b.cooldown_s - dt);
        b.press_flash = std::max(0.0f, b.press_flash - dt * 3.0f);
    }
    for (auto& h : hazards) h.phase += dt;
    for (auto& f : foods) f.spin += dt * 2.2f;

    float fwd_cmd = clampf(cmd.forward - cmd.backward, -1.0f, 1.0f);
    float turn_cmd = clampf(cmd.turn_left - cmd.turn_right, -1.0f, 1.0f);
    float gaze_cmd = clampf(cmd.gaze_left - cmd.gaze_right, -1.0f, 1.0f);
    float v_target = fwd_cmd * 1.25f;
    float w_target = turn_cmd * 2.7f;
    v = smooth_toward(v, v_target, 5.5f, dt);
    omega = smooth_toward(omega, w_target, 8.0f, dt);
    if (std::fabs(v_target) < 1e-5f && std::fabs(v) < 1e-4f) v = 0.0f;
    theta = wrap_angle(theta + omega * dt);
    gaze += gaze_cmd * 3.0f * dt;
    if (std::fabs(gaze_cmd) < 0.01f) {
        gaze -= gaze * 0.35f * dt;
    }
    gaze = clampf(gaze, -1.25f, 1.25f);
    wheel_left = v - omega * 0.15f;
    wheel_right = v + omega * 0.15f;
    float push_target = cmd.push > 0.22f ? 1.0f : 0.0f;
    push_ext = smooth_toward(push_ext, push_target, 8.0f, dt);

    float old_x = x, old_y = y;
    float new_x = x + v * std::cos(theta) * dt;
    float new_y = y + v * std::sin(theta) * dt;
    x = new_x;
    y = new_y;
    float dx_travel = x - old_x;
    float dy_travel = y - old_y;
    stats.distance_travelled += std::sqrt(dx_travel * dx_travel + dy_travel * dy_travel);

    for (const auto& w : walls) {
        float cx = clampf(x, w.x, w.x + w.w);
        float cy = clampf(y, w.y, w.y + w.h);
        float ddx = x - cx;
        float ddy = y - cy;
        float d2 = ddx * ddx + ddy * ddy;
        if (d2 < kBodyRadius * kBodyRadius) {
            float d = std::sqrt(d2);
            float nx, ny;
            if (d > 1e-5f) {
                nx = ddx / d;
                ny = ddy / d;
                float pen = kBodyRadius - d;
                x += nx * pen;
                y += ny * pen;
            } else {
                float left = std::fabs(x - w.x);
                float right = std::fabs(w.x + w.w - x);
                float bottom = std::fabs(y - w.y);
                float top = std::fabs(w.y + w.h - y);
                float m = std::min(std::min(left, right), std::min(bottom, top));
                nx = 0.0f;
                ny = 0.0f;
                if (m == left) { nx = -1.0f; x = w.x - kBodyRadius; }
                else if (m == right) { nx = 1.0f; x = w.x + w.w + kBodyRadius; }
                else if (m == bottom) { ny = -1.0f; y = w.y - kBodyRadius; }
                else { ny = 1.0f; y = w.y + w.h + kBodyRadius; }
            }
            float into = v * (std::cos(theta) * nx + std::sin(theta) * ny);
            if (into < 0.0f) v *= 0.25f;
            float fx = nx * std::cos(theta) + ny * std::sin(theta);
            float lx = -nx * std::sin(theta) + ny * std::cos(theta);
            if (fx < -0.25f) contact[0] = 1.0f;
            if (fx > 0.25f) contact[3] = 1.0f;
            if (lx > 0.25f) contact[1] = 1.0f;
            if (lx < -0.25f) contact[2] = 1.0f;
            if (std::fabs(v) > 0.85f) {
                float dmg = 0.015f * std::fabs(v);
                add_pain(dmg, float(x), float(y));
                ArenaEvent ev;
                ev.type = ArenaEvent::Collision;
                ev.t = time_s;
                ev.x = float(x);
                ev.y = float(y);
                ev.value = std::fabs(v);
                events.push_back(ev);
            }
        }
    }
    if (x < kBodyRadius) { x = kBodyRadius; contact[1] = 1.0f; if (v < 0.0f) v *= 0.2f; }
    if (x > kWidth - kBodyRadius) { x = kWidth - kBodyRadius; contact[2] = 1.0f; if (v > 0.0f) v *= 0.2f; }
    if (y < kBodyRadius) { y = kBodyRadius; contact[3] = 1.0f; if (v < 0.0f) v *= 0.2f; }
    if (y > kHeight - kBodyRadius) { y = kHeight - kBodyRadius; contact[0] = 1.0f; if (v > 0.0f) v *= 0.2f; }
    float edge_fwd = std::cos(theta) * (x < kBodyRadius + 0.01f ? -1.0f : (x > kWidth - kBodyRadius - 0.01f ? 1.0f : 0.0f)) +
                     std::sin(theta) * (y < kBodyRadius + 0.01f ? -1.0f : (y > kHeight - kBodyRadius - 0.01f ? 1.0f : 0.0f));
    if (edge_fwd != 0.0f) {
        if (edge_fwd < -0.25f) contact[0] = 1.0f;
        else if (edge_fwd > 0.25f) contact[3] = 1.0f;
    }

    for (size_t i = 0; i < foods.size();) {
        Food& f = foods[i];
        float bdx = f.x - x;
        float bdy = f.y - y;
        float bd = std::sqrt(bdx * bdx + bdy * bdy);
        if (f.hidden && bd < f.reveal_radius) f.hidden = false;
        float mdx = f.x - float(nose_x());
        float mdy = f.y - float(nose_y());
        float md = std::sqrt(mdx * mdx + mdy * mdy);
        if (md < f.radius + 0.14f) {
            energy = clampf(energy + f.energy, 0.0f, 1.0f);
            stats.food_eaten++;
            ArenaEvent ev;
            ev.type = ArenaEvent::FoodEaten;
            ev.t = time_s;
            ev.x = f.x;
            ev.y = f.y;
            ev.id = f.id;
            ev.value = f.energy;
            ev.aux = uint32_t(f.cache ? 1 : 0);
            events.push_back(ev);
            add_sound_event(f.x, f.y, 880.0f, 0.35f, 0.14, 2);
            foods.erase(foods.begin() + long(i));
            continue;
        }
        ++i;
    }

    for (const auto& h : hazards) {
        float ddx = x - h.x;
        float ddy = y - h.y;
        float d = std::sqrt(ddx * ddx + ddy * ddy);
        if (d < h.radius + kBodyRadius * 0.6f) {
            float amt = h.damage_rate * dt;
            add_pain(amt, x, y);
            float push = (h.radius + kBodyRadius * 0.6f - d) * 0.5f;
            if (d > 1e-5f) {
                x += ddx / d * push;
                y += ddy / d * push;
            }
        }
    }
    energy = clampf(energy - 0.0038f * dt, 0.0f, 1.0f);
    if (energy <= 0.001f) {
        integrity = clampf(integrity - 0.004f * dt, 0.0f, 1.0f);
    } else if (energy > 0.45f && integrity < 1.0f) {
        integrity = clampf(integrity + 0.0012f * dt, 0.0f, 1.0f);
    }
    pain_signal *= std::exp(-dt / 1.8f);

    if (push_ext > 0.45f) {
        float tip_x = x + std::cos(theta) * (kBodyRadius + 0.30f * push_ext);
        float tip_y = y + std::sin(theta) * (kBodyRadius + 0.30f * push_ext);
        for (auto& b : buttons) {
            if (b.cooldown_s > 0.0f || !b.armed) continue;
            float ddx = tip_x - b.x;
            float ddy = tip_y - b.y;
            float d = std::sqrt(ddx * ddx + ddy * ddy);
            float face = (b.x - x) * std::cos(theta) + (b.y - y) * std::sin(theta);
            if (d < b.radius + 0.13f && face > -0.05f) {
                b.cooldown_s = 0.55f;
                b.press_flash = 1.0f;
                b.press_count += 1.0f;
                stats.button_presses++;
                ArenaEvent ev;
                ev.type = ArenaEvent::ButtonPressed;
                ev.t = time_s;
                ev.x = b.x;
                ev.y = b.y;
                ev.id = b.id;
                ev.value = b.press_count;
                events.push_back(ev);
                add_sound_event(b.x, b.y, 1220.0f, 0.30f, 0.07, 3);
                ScheduledDispense sd;
                sd.button_id = b.id;
                sd.due_s = time_s + b.delay_s;
                sd.x = b.dispense_x;
                sd.y = b.dispense_y;
                dispensers.push_back(sd);
                break;
            }
        }
    }

    for (size_t i = 0; i < dispensers.size();) {
        if (dispensers[i].due_s <= time_s) {
            ScheduledDispense sd = dispensers[i];
            Rgb col{0.96f, 0.78f, 0.12f};
            int fid = spawn_food(clampf(sd.x, 0.3f, kWidth - 0.3f), clampf(sd.y, 0.3f, kHeight - 0.3f), col, 0.38f, 1.0f, false, false, 0.0f);
            stats.food_dispensed++;
            ArenaEvent ev;
            ev.type = ArenaEvent::FoodDispensed;
            ev.t = time_s;
            ev.x = sd.x;
            ev.y = sd.y;
            ev.id = sd.button_id;
            ev.aux = uint32_t(fid);
            ev.value = 0.38f;
            events.push_back(ev);
            add_sound_event(sd.x, sd.y, 660.0f, 0.45f, 0.30, 4);
            dispensers.erase(dispensers.begin() + long(i));
            continue;
        }
        ++i;
    }

    if (time_s > 2.0) {
        for (size_t i = 0; i < sounds.size();) {
            if (sounds[i].end_s + 0.05 < time_s) sounds.erase(sounds.begin() + long(i));
            else ++i;
        }
    }

    float vocal_t = clampf(cmd.vocal_amp, 0.0f, 1.0f);
    env_lp_amp = smooth_toward(env_lp_amp, vocal_t, 18.0f, dt);
    env_lp_pitch = smooth_toward(env_lp_pitch, clampf(cmd.vocal_pitch, 0.0f, 1.0f), 12.0f, dt);
    env_lp_res = smooth_toward(env_lp_res, clampf(cmd.vocal_res, 0.0f, 1.0f), 12.0f, dt);

    float tactile_target[4] = {contact[0], contact[1], contact[2], contact[3]};
    for (int i = 0; i < 4; ++i) {
        tactile_signal[i] = smooth_toward(tactile_signal[i], tactile_target[i], 22.0f, dt);
    }
    if (contact[0] > 0.5f || contact[3] > 0.5f) {
        ArenaEvent ev;
        ev.type = ArenaEvent::Touch;
        ev.t = time_s;
        ev.x = x;
        ev.y = y;
        ev.value = contact[0] > 0.5f ? 1.0f : 0.0f;
        if (tick % 40 == 0) events.push_back(ev);
    }

    step_audio(dt, cmd);
    sense_timer_ms += dt_ms;
    if (sense_timer_ms >= 10.0f) {
        sense_timer_ms = 0.0f;
        update_senses();
    }
}

void Arena::write_summary_json(const std::string& path) const {
    std::ofstream f(path);
    if (!f) return;
    f << "{\n";
    f << "  \"time_s\": " << time_s << ",\n";
    f << "  \"x\": " << x << ", \"y\": " << y << ", \"theta\": " << theta << ",\n";
    f << "  \"energy\": " << energy << ", \"integrity\": " << integrity << ",\n";
    f << "  \"food_eaten\": " << stats.food_eaten << ",\n";
    f << "  \"button_presses\": " << stats.button_presses << ",\n";
    f << "  \"food_dispensed\": " << stats.food_dispensed << ",\n";
    f << "  \"distance_travelled\": " << stats.distance_travelled << ",\n";
    f << "  \"total_pain\": " << stats.total_pain << "\n";
    f << "}\n";
}

}
