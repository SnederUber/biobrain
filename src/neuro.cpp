#include "biobrain/neuro.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace bio {

namespace {

constexpr double kTau = 6.283185307179586;

double cl(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }
double h01(uint64_t x) { return double(hash_u64(x) >> 11) * (1.0 / 9007199254740992.0); }

double lp(double cur, double target, double dt, double tau) {
    return cur + (target - cur) * (1.0 - std::exp(-dt / tau));
}

double f2(double x) { return x * x; }

std::string jesc(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (static_cast<unsigned char>(c) < 0x20) o.push_back(' ');
        else o.push_back(c);
    }
    return o;
}

}

const char* neuro_sleep_stage_name(int s) {
    switch (s) {
        case 0: return "awake";
        case 1: return "N1";
        case 2: return "N2";
        case 3: return "N3_slow_wave";
        case 4: return "REM";
        default: return "unknown";
    }
}

void NeuroSystem::init(uint64_t s) {
    seed = s;
    time_s = 0.0;
    clock_h = 12.0;
    phase = 0.0;
    bmal1 = per2 = cry1 = 0.5;
    crh = acth = 0.1;
    cortisol = 0.15;
    adrenaline = 0.05;
    noradrenaline = 0.1;
    tsh = 0.4;
    t3 = 0.5;
    gh = 0.2;
    insulin = 0.2;
    glucagon = 0.2;
    leptin = 0.5;
    ghrelin = 0.4;
    oxytocin = 0.2;
    vasopressin = 0.3;
    melatonin = 0.05;
    histamine = 0.5;
    endocannabinoid = 0.1;
    glucose = 5.0;
    lactate = 1.0;
    atp = 0.9;
    body_fat = 0.6;
    hydration = 0.9;
    temp_core = 36.7;
    pathogen = il1 = il6 = tnf = 0.02;
    microglia_activation = 0.05;
    fever = 0.0;
    heart_rate = 68.0;
    hrv = 65.0;
    bp_sys = 118.0;
    bp_dia = 74.0;
    resp_rate = 14.0;
    symp = 0.3;
    para = 0.7;
    baro = 0.0;
    gut_serotonin = 0.8;
    scfa = 0.4;
    microbiome = 0.6;
    gut_motility = 0.5;
    vagal_afferent = 0.2;
    sleep_pressure = 0.3;
    adeno = 0.2;
    sleep_stage = 0;
    sleep_cycle_min = 0.0;
    for (double& v : eeg) v = 0.2;
    for (double& v : region_activity) v = 0.2;
    for (double& v : bold) v = 0.0;
    crh_phasic = sam_pulse = infection = oxy_pulse = 0.0;
    dorsal_horn_gate = touch_gate = pain_signal = 0.0;
    reflex_amp = withdrawal = crossed_extensor = 0.0;
    gait_phase = breath_phase = diaphragm = 0.0;
    theta_phase = sharp_wave = replay_events = 0.0;
    saccade_pulse = 0.0;
    amyloid = 0.05;
    glymphatic = csf_clearance = 0.0;

    cbl_granule.assign(96, 0.0f);
    cbl_purkinje_w.assign(96, 0.0f);
    cbl_mossy_w.assign(8, 0.0f);
    cbl_proj.assign(96 * 8, 0.0f);
    for (size_t i = 0; i < cbl_proj.size(); ++i) cbl_proj[i] = float((h01(seed + 101 + i * 31) - 0.5) * 0.6);
    cbl_output = cbl_error = 0.0;
    cbl_mse = 1.0;
    vor_gain = vor_target = 0.6;
    eye_velocity = 0.0;

    hippo.clear();
    hippo_in_n = 128;
    hippo_dg_n = 64;
    dg_proj.assign(size_t(hippo_dg_n) * size_t(hippo_in_n), 0.0f);
    for (size_t i = 0; i < dg_proj.size(); ++i) {
        const double u = h01(seed + 777 + i * 17);
        dg_proj[i] = u < 0.88 ? 0.0f : (u < 0.94 ? 1.0f : -1.0f);
    }
    ca3_w.assign(size_t(hippo_dg_n) * size_t(hippo_dg_n), 0.0f);
    last_ca3_recall.clear();

    bg_q.fill(0.0);
    bg_elig.fill(0.0);
    bg_last_rpe = 0.0;
    bg_last_action = 0;
    bg_calls = 0;
    dopamine_tonic = 0.3;
    dopamine_phasic = 0.0;

    for (auto& st : gammatone_state) for (double& v : st) v = 0.0;
    for (double& v : auditory_band) v = 0.0;
    auditory_nerve = 0.0;
    azimuth = 0.0;
    ild_db = 0.0;
    itd_ms = 0.0;
    for (double& v : olfactory_glomeruli) v = 0.0;
    olfactory_sparsity = 0.0;
    for (double& v : taste_response) v = 0.0;
    pleasantness = 0.5;
    for (double& v : touch_map) v = 0.0;
    for (double& v : pain_map) v = 0.0;
    two_point_mm = 30.0;
    for (double& v : canal) v = 0.0;
    for (double& v : otolith) v = 0.0;
    head_angle = gaze_angle = 0.0;
    astro_ca = 0.1;
    glutamate_uptake = 0.5;
    oligo_myelination = 0.6;
    sensory_gating = 1.0;
    csf_production = 1.0;
}

void NeuroSystem::new_day(double wake_clock_h) {
    clock_h = wake_clock_h;
    for (double& v : eeg) v = 0.15;
}

void NeuroSystem::meal(double size, double fiber) {
    const double sz = cl(size, 0.0, 2.0);
    glucose += sz * 2.4;
    insulin += sz * 0.9;
    body_fat = cl(body_fat + sz * 0.0015, 0.05, 1.0);
    ghrelin = cl(ghrelin - sz * 0.5, 0.02, 1.0);
    gut_motility = cl(gut_motility + sz * 0.4, 0.0, 1.0);
    microbiome = cl(microbiome + (cl(fiber, 0.0, 1.0) - 0.4) * 0.01, 0.05, 1.0);
    scfa = cl(scfa + sz * cl(fiber, 0.0, 1.0) * 0.08, 0.0, 1.0);
    gut_serotonin = cl(gut_serotonin + sz * 0.08, 0.0, 1.0);
}

void NeuroSystem::infect(double severity) {
    pathogen = cl(pathogen + cl(severity, 0.05, 1.5), 0.0, 2.0);
}

void NeuroSystem::tendon_tap(double strength) {
    reflex_amp = cl(reflex_amp + strength * 0.8, 0.0, 1.0);
}

void NeuroSystem::pain_stimulus(double strength, double touch_brush) {
    touch_gate = cl(touch_brush, 0.0, 1.0);
    const double through = cl(strength, 0.0, 1.0) * (1.0 - 0.7 * touch_gate);
    pain_signal = cl(pain_signal + through, 0.0, 1.5);
    withdrawal = cl(withdrawal + through * 0.9, 0.0, 1.0);
    crossed_extensor = cl(crossed_extensor + through * 0.6, 0.0, 1.0);
    dorsal_horn_gate = 1.0 - 0.5 * touch_gate;
}

void NeuroSystem::hear(double tone_hz, double pan, double tonelevel) {
    if (tone_hz <= 0.0) return;
    const double fmin = 80.0, fmax = 12000.0;
    const int nb = 24;
    const double step = std::pow(fmax / fmin, 1.0 / double(nb - 1));
    for (int b = 0; b < nb; ++b) {
        const double fc = fmin * std::pow(step, b);
        const double d = std::log2(tone_hz / fc);
        const double g = std::exp(-0.5 * d * d / (0.35 * 0.35));
        const double v = cl(tonelevel, 0.0, 2.0) * g;
        if (v > auditory_band[b]) auditory_band[b] = v;
    }
    auditory_nerve = 0.0;
    for (int b = 0; b < nb; ++b) auditory_nerve += auditory_band[b];
    const double p = cl(pan, -1.0, 1.0);
    ild_db = p * 8.0;
    itd_ms = p * 0.6;
    azimuth = 0.6 * cl(ild_db / 8.0, -1.0, 1.0) + 0.4 * cl(itd_ms / 0.6, -1.0, 1.0);
    kid_phase = cl((tone_hz - 100.0) / 15000.0, 0.0, 1.0);
}

void NeuroSystem::smell(const double fv[8]) {
    int active = 0;
    std::vector<std::pair<double, int>> score(400);
    for (int g = 0; g < 400; ++g) {
        double s = 0.0;
        for (int j = 0; j < 8; ++j) {
            const uint64_t h = hash_u64(seed + 4242 + uint64_t(g) * 131u + uint64_t(j) * 977u);
            const double w = double(h >> 40) / 16777216.0 - 0.5;
            s += w * fv[j];
        }
        score[size_t(g)] = {std::fabs(s), g};
        olfactory_glomeruli[g] = 0.0;
    }
    std::sort(score.begin(), score.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (int k = 0; k < 16 && k < 400; ++k) {
        const int g = score[size_t(k)].second;
        olfactory_glomeruli[g] = 1.0;
        ++active;
    }
    olfactory_sparsity = double(active) / 400.0;
}

void NeuroSystem::taste_input(const double t[5]) {
    for (int i = 0; i < 5; ++i) taste_response[i] = cl(t[i], 0.0, 1.0);
    pleasantness = cl(0.15 + taste_response[0] * 0.7 + taste_response[4] * 0.6 - taste_response[1] * 0.4 - taste_response[3] * 0.6, 0.0, 1.0);
}

void NeuroSystem::touch(int segment, double intensity) {
    if (segment < 0 || segment >= 28) return;
    touch_map[segment] = cl(intensity, 0.0, 1.0);
    pain_map[segment] = cl(pain_map[segment] * 0.8 + cl(intensity - 0.8, 0.0, 1.0) * 2.0, 0.0, 1.5);
    two_point_mm = segment / 7 < 2 ? 3.0 : (segment / 7 < 3 ? 8.0 : 25.0);
}

void NeuroSystem::rotate_head(double angular_accel, double dt_s) {
    const double dt = std::max(0.01, dt_s);
    const double tau_c = 5.0;
    for (int c = 0; c < 3; ++c) {
        const double gain = (c == 0 ? 1.0 : (c == 1 ? 0.6 : 0.25));
        canal[c] += (angular_accel * gain - canal[c] / tau_c) * dt;
        canal[c] = cl(canal[c], -2.0, 2.0);
    }
    otolith[0] = cl(otolith[0] + (angular_accel * 0.05 - otolith[0] / 2.0) * dt, -1.0, 1.0);
    head_angle += angular_accel * dt * dt * 0.5;
    eye_velocity = -vor_gain * (canal[0] * 0.8 + canal[1] * 0.2) * 10.0;
    gaze_angle += eye_velocity * dt;
}

void NeuroSystem::train_vor(double target_gain, double lr) {
    vor_gain = cl(vor_gain + cl(lr, 0.0, 1.0) * (target_gain - vor_gain), 0.0, 1.3);
}

double NeuroSystem::cerebellum_step(const std::vector<float>& context, double target, bool learn, double lr) {
    double gsum = 0.0;
    for (int i = 0; i < 96; ++i) {
        double s = 0.0;
        for (int j = 0; j < 8; ++j) {
            const double x = j < int(context.size()) ? double(context[size_t(j)]) : 0.0;
            s += double(cbl_proj[size_t(i) * 8 + size_t(j)]) * x;
        }
        cbl_granule[size_t(i)] = float(std::tanh(s));
        gsum += f2(cbl_granule[size_t(i)]);
    }
    double y = 0.0;
    for (int i = 0; i < 96; ++i) y += double(cbl_purkinje_w[size_t(i)]) * double(cbl_granule[size_t(i)]);
    double xsum = 0.0;
    for (int j = 0; j < 8; ++j) {
        const double xv = j < int(context.size()) ? double(context[size_t(j)]) : 0.0;
        y += double(cbl_mossy_w[size_t(j)]) * xv;
        xsum += xv * xv;
    }
    cbl_error = target - y;
    if (learn) {
        const double eta = cl(lr, 0.0, 1.0);
        const double den = 1.0 + gsum + xsum;
        for (int i = 0; i < 96; ++i) {
            cbl_purkinje_w[size_t(i)] = float(cl(double(cbl_purkinje_w[size_t(i)]) + eta * cbl_error * double(cbl_granule[size_t(i)]) / den, -4.0, 4.0));
        }
        for (int j = 0; j < 8; ++j) {
            const double xv = j < int(context.size()) ? double(context[size_t(j)]) : 0.0;
            cbl_mossy_w[size_t(j)] = float(cl(double(cbl_mossy_w[size_t(j)]) + eta * cbl_error * xv / den, -4.0, 4.0));
        }
    }
    cbl_output = y;
    cbl_mse = lp(cbl_mse, f2(cbl_error), 1.0, 10.0);
    return y;
}

void NeuroSystem::dg_transform(const std::vector<float>& in, std::vector<float>& dg) const {
    dg.assign(size_t(hippo_dg_n), 0.0f);
    std::vector<std::pair<double, int>> sc(static_cast<size_t>(hippo_dg_n));
    for (int j = 0; j < hippo_dg_n; ++j) {
        double s = 0.0;
        for (int i = 0; i < hippo_in_n && i < int(in.size()); ++i) {
            s += double(dg_proj[size_t(j) * size_t(hippo_in_n) + size_t(i)]) * double(in[size_t(i)]);
        }
        sc[size_t(j)] = {std::fabs(s), j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (int k = 0; k < 8 && k < hippo_dg_n; ++k) {
        const int j = sc[size_t(k)].second;
        double s = 0.0;
        for (int i = 0; i < hippo_in_n && i < int(in.size()); ++i) s += double(dg_proj[size_t(j) * size_t(hippo_in_n) + size_t(i)]) * double(in[size_t(i)]);
        dg[size_t(j)] = s >= 0.0 ? 1.0f : -1.0f;
    }
}

int NeuroSystem::hippo_encode(const std::vector<float>& pattern, const std::string& label) {
    HippoPattern hp;
    hp.raw = pattern;
    dg_transform(pattern, hp.dg);
    hp.ca1 = hp.dg;
    hp.label = label;
    double norm = 0.0;
    for (float v : hp.dg) norm += double(v) * double(v);
    if (norm > 0.0) {
        for (int i = 0; i < hippo_dg_n; ++i) {
            for (int j = 0; j < hippo_dg_n; ++j) {
                ca3_w[size_t(i) * size_t(hippo_dg_n) + size_t(j)] += double(hp.dg[size_t(i)]) * double(hp.dg[size_t(j)]) / norm;
            }
        }
    }
    hippo.push_back(std::move(hp));
    return int(hippo.size()) - 1;
}

std::vector<float> NeuroSystem::hippo_recall(const std::vector<float>& cue, bool* recognized) {
    if (recognized) *recognized = false;
    std::vector<float> dg;
    dg_transform(cue, dg);
    std::vector<float> state = dg;
    for (int it = 0; it < 6; ++it) {
        std::vector<float> nxt(size_t(hippo_dg_n), 0.0f);
        std::vector<std::pair<double, int>> sc(static_cast<size_t>(hippo_dg_n));
        for (int i = 0; i < hippo_dg_n; ++i) {
            double s = 0.0;
            for (int j = 0; j < hippo_dg_n; ++j) s += ca3_w[size_t(i) * size_t(hippo_dg_n) + size_t(j)] * double(state[size_t(j)]);
            sc[size_t(i)] = {std::fabs(s), i};
            nxt[size_t(i)] = s >= 0.0 ? 1.0f : -1.0f;
        }
        std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < hippo_dg_n; ++i) nxt[size_t(i)] = 0.0f;
        for (int k = 0; k < 8 && k < hippo_dg_n; ++k) {
            const int i = sc[size_t(k)].second;
            double s = 0.0;
            for (int j = 0; j < hippo_dg_n; ++j) s += ca3_w[size_t(i) * size_t(hippo_dg_n) + size_t(j)] * double(state[size_t(j)]);
            nxt[size_t(i)] = s >= 0.0 ? 1.0f : -1.0f;
        }
        state = nxt;
    }
    last_ca3_recall = state;
    int best = -1;
    double best_sim = -1e9;
    for (size_t p = 0; p < hippo.size(); ++p) {
        double sim = 0.0, n = 0.0;
        for (int i = 0; i < hippo_dg_n; ++i) {
            sim += double(state[size_t(i)]) * double(hippo[p].dg[size_t(i)]);
            n += double(hippo[p].dg[size_t(i)]) * double(hippo[p].dg[size_t(i)]);
        }
        const double s = n > 0.0 ? sim / n : 0.0;
        if (s > best_sim) { best_sim = s; best = int(p); }
    }
    if (best >= 0 && best_sim >= 0.75) {
        int hit = 0, tot = 0;
        const auto& raw = hippo[size_t(best)].raw;
        for (size_t i = 0; i < cue.size() && i < raw.size(); ++i) {
            if (cue[i] == 0.0f) continue;
            ++tot;
            if ((cue[i] > 0.0f) == (raw[i] > 0.0f)) ++hit;
        }
        if (tot == 0 || double(hit) / double(tot) >= 0.8) {
            if (recognized) *recognized = true;
            return raw;
        }
    }
    return state;
}

void NeuroSystem::hippo_replay(double minutes) {
    if (hippo.empty()) return;
    const double rate = 0.4;
    for (auto& hp : hippo) hp.replay_count += int(std::max(0.0, minutes) * rate);
    replay_events += std::max(0.0, minutes) * rate * double(hippo.size());
}

int NeuroSystem::basal_select() {
    double z = 0.0;
    double p[8];
    for (int a = 0; a < 8; ++a) { p[a] = std::exp(4.0 * cl(bg_q[size_t(a)], -2.0, 4.0)); z += p[a]; }
    const double u = h01(seed + 9001 + (++bg_calls) * 0x9E3779B97F4A7C15ull);
    double acc = 0.0;
    int pick = 7;
    for (int a = 0; a < 8; ++a) { acc += p[a] / z; if (u <= acc) { pick = a; break; } }
    bg_last_action = pick;
    for (double& e : bg_elig) e *= 0.9;
    bg_elig[size_t(pick)] = 1.0;
    return pick;
}

void NeuroSystem::basal_reward(int action, double reward, double lr) {
    if (action < 0 || action >= 8) return;
    const double rpe = reward - bg_q[size_t(action)];
    bg_q[size_t(action)] += cl(lr, 0.0, 1.0) * rpe * bg_elig[size_t(action)];
    bg_last_rpe = rpe;
    dopamine_phasic = cl(rpe, -1.0, 1.0);
}

void NeuroSystem::step(const NeuroInput& in) {
    const double dt = std::max(1.0e-3, in.dt_s);
    time_s += dt;
    clock_h = in.clock_h;
    const double ph = kTau * (in.clock_h - 7.0) / 24.0;
    phase = ph;
    const double dark = 0.5 * (1.0 - std::cos(kTau * (in.clock_h - 13.0) / 24.0));
    bmal1 = 0.5 + 0.45 * std::cos(ph);
    per2 = 0.5 - 0.45 * std::cos(ph - 0.9);
    cry1 = 0.5 - 0.40 * std::cos(ph - 1.1);
    melatonin = lp(melatonin, 0.04 + 0.92 * dark * (0.3 + 0.7 * (1.0 - cl(in.light, 0.0, 1.0))), dt, 300.0);

    sleep_pressure = lp(sleep_pressure, cl(in.sleep_pressure, 0.0, 1.0), dt, 30.0);
    adeno = sleep_pressure;
    if (in.sleeping) {
        sleep_cycle_min = std::fmod(std::max(0.0, in.hours_slept) * 60.0, 90.0);
        if (sleep_cycle_min < 5.0) sleep_stage = 1;
        else if (sleep_cycle_min < 30.0) sleep_stage = 2;
        else if (sleep_cycle_min < 65.0) sleep_stage = 3;
        else if (sleep_cycle_min < 80.0) sleep_stage = 2;
        else sleep_stage = 4;
    } else {
        sleep_stage = 0;
        sleep_cycle_min = 0.0;
    }
    double target_eeg[6] = {0.1, 0.15, 0.15, 0.15, 0.15, 0.1};
    if (sleep_stage == 0) {
        const double eyes_closed = (1.0 - cl(in.light, 0.0, 1.0)) * (1.0 - cl(in.cognitive, 0.0, 1.0));
        target_eeg[0] = 0.08 + 0.08 * in.exercise;
        target_eeg[1] = 0.2;
        target_eeg[2] = 0.15 + 0.65 * eyes_closed;
        target_eeg[3] = 0.1;
        target_eeg[4] = 0.2 + 0.45 * cl(in.cognitive, 0.0, 1.0) + 0.2 * cl(in.exercise, 0.0, 1.0);
        target_eeg[5] = 0.1 + 0.55 * cl(in.cognitive, 0.0, 1.0);
    } else if (sleep_stage == 1) {
        target_eeg[0] = 0.2; target_eeg[1] = 0.6; target_eeg[2] = 0.2; target_eeg[4] = 0.1; target_eeg[5] = 0.1;
    } else if (sleep_stage == 2) {
        target_eeg[0] = 0.2; target_eeg[1] = 0.3; target_eeg[3] = 0.75; target_eeg[2] = 0.15; target_eeg[4] = 0.1;
    } else if (sleep_stage == 3) {
        target_eeg[0] = 0.92; target_eeg[1] = 0.2; target_eeg[3] = 0.2; target_eeg[2] = 0.1;
    } else {
        target_eeg[0] = 0.1; target_eeg[1] = 0.85; target_eeg[2] = 0.1; target_eeg[4] = 0.45; target_eeg[5] = 0.5;
    }
    for (int i = 0; i < 6; ++i) {
        const double nz = (h01(seed + uint64_t(time_s * 10.0) + uint64_t(i) * 17u) - 0.5) * 0.04;
        eeg[i] = cl(lp(eeg[i], target_eeg[i], dt, 3.0) + nz, 0.0, 1.2);
    }
    const double glym_rate = sleep_stage == 3 ? 1.0 : (sleep_stage == 2 ? 0.4 : (sleep_stage == 4 ? 0.2 : 0.05));
    glymphatic = lp(glymphatic, glym_rate, dt, 60.0);
    csf_clearance = glymphatic;
    amyloid = cl(amyloid + (0.000002 * cl(in.cognitive, 0.0, 1.0) - 0.000012 * glym_rate) * dt, 0.0, 1.0);

    crh_phasic *= std::exp(-dt / 120.0);
    crh = lp(crh, cl(0.08 + 1.1 * in.stress + crh_phasic - 0.35 * cl(cortisol - 0.4, 0.0, 1.0) + 0.12 * std::cos(kTau * (in.clock_h - 8.0) / 24.0), 0.01, 2.0), dt, 30.0);
    acth = lp(acth, cl(0.05 + 0.9 * crh, 0.0, 2.0), dt, 60.0);
    const double cort_rhythm = 0.5 + 0.5 * std::cos(kTau * (in.clock_h - 8.0) / 24.0);
    cortisol = lp(cortisol, cl(0.10 + 0.55 * acth + 0.18 * cort_rhythm + 0.06 * in.stress, 0.01, 1.6), dt, 900.0);

    sam_pulse *= std::exp(-dt / 30.0);
    const double symp_t = cl(0.15 + 0.55 * in.stress + 0.3 * cl(in.exercise, 0.0, 1.0) + 0.5 * sam_pulse + (sleep_stage == 0 ? 0.08 : -0.05), 0.03, 1.0);
    symp = lp(symp, symp_t, dt, 5.0);
    para = 1.0 - symp;
    adrenaline = lp(adrenaline, cl(0.03 + 0.35 * sam_pulse + 0.25 * in.exercise + 0.25 * in.stress + 0.1 * symp, 0.0, 1.5), dt, 25.0);
    noradrenaline = lp(noradrenaline, cl(0.08 + 0.55 * symp + 0.2 * in.stress, 0.0, 1.5), dt, 20.0);

    tsh = lp(tsh, cl(0.4 + 0.2 * cl(0.3 - in.exercise, 0.0, 0.3) - 0.15 * in.stress, 0.1, 1.0), dt, 3600.0);
    t3 = lp(t3, cl(0.45 + 0.25 * tsh + 0.2 * cl(in.exercise, 0.0, 1.0) - 0.2 * in.hunger, 0.1, 1.2), dt, 1800.0);
    gh = lp(gh, cl(0.1 + (sleep_stage == 3 ? 0.75 : 0.0) + 0.3 * cl(in.exercise, 0.0, 1.0), 0.0, 1.2), dt, 900.0);

    const double meal_ins = cl(glucose - 4.6, 0.0, 8.0);
    insulin = lp(insulin, cl(0.08 + 0.55 * meal_ins + 0.1 * (in.activity == 2 ? 0.8 : 0.0), 0.02, 2.5), dt, 600.0);
    const double uptake = 0.00045 * insulin * (glucose / 5.0);
    const double prod = 0.00014 + 0.0006 * cl(4.6 - glucose, 0.0, 2.0) + 0.00025 * cl(glucagon - 0.35, 0.0, 1.0);
    glucose = cl(glucose + (prod - uptake - 0.0018 * cl(in.exercise, 0.0, 1.0) - 0.0004 * cl(in.cognitive, 0.0, 1.0)) * dt, 2.5, 22.0);
    glucagon = lp(glucagon, cl(0.65 - 0.35 * (glucose - 5.0) + 0.15 * cl(4.2 - glucose, 0.0, 2.0), 0.03, 1.0), dt, 400.0);
    ghrelin = lp(ghrelin, cl(0.15 + 0.7 * in.hunger - 0.35 * cl(insulin - 0.4, 0.0, 1.0) + 0.25 * cl(4.8 - glucose, 0.0, 2.0), 0.02, 1.2), dt, 500.0);
    leptin = cl(0.15 + 0.75 * body_fat + 0.1 * insulin, 0.02, 1.2);
    body_fat = cl(body_fat + (0.0000008 * (cl(glucose - 5.0, 0.0, 8.0)) - 0.0000015 * cl(in.exercise, 0.0, 1.0)) * dt, 0.05, 1.0);

    oxy_pulse *= std::exp(-dt / 180.0);
    oxytocin = lp(oxytocin, cl(0.1 + 0.55 * in.social + 0.7 * oxy_pulse, 0.01, 1.2), dt, 400.0);
    hydration = cl(hydration - 0.0000035 * dt + in.fluid, 0.0, 1.0);
    vasopressin = lp(vasopressin, cl(0.15 + 0.9 * (1.0 - hydration), 0.02, 1.2), dt, 300.0);
    histamine = lp(histamine, sleep_stage == 4 ? 0.2 : (sleep_stage ? 0.15 : 0.55 + 0.3 * cl(in.cognitive, 0.0, 1.0)), dt, 120.0);
    endocannabinoid = lp(endocannabinoid, cl(0.05 + 0.5 * cl(in.exercise, 0.0, 1.0) + 0.15 * (sleep_stage == 0 && in.stress < 0.2 ? 1.0 : 0.0), 0.0, 1.0), dt, 600.0);

    if (pathogen > 1e-4) {
        const double clearance = 0.55 + 0.35 * (sleep_stage == 3 ? 1.0 : 0.0) + 0.15 * cl(t3, 0.0, 1.0);
        pathogen = cl(pathogen + (0.05 * pathogen - 0.095 * clearance * pathogen) * dt, 0.0, 2.0);
        if (pathogen < 1e-3) pathogen = 0.0;
    }
    il1 = lp(il1, cl(0.02 + 1.6 * pathogen + 0.10 * in.stress, 0.0, 2.0), dt, 1500.0);
    il6 = lp(il6, cl(0.02 + 1.4 * pathogen + 0.12 * in.stress, 0.0, 2.0), dt, 2100.0);
    tnf = lp(tnf, cl(0.02 + 1.1 * pathogen + 0.08 * in.stress, 0.0, 2.0), dt, 1300.0);
    microglia_activation = lp(microglia_activation, cl(0.05 + 2.5 * cl(il1 + il6 + tnf, 0.0, 1.0) + 0.15 * in.stress, 0.0, 1.0), dt, 1200.0);
    fever = lp(fever, cl(2.2 * il1 + 0.8 * il6, 0.0, 2.0), dt, 300.0);
    const double sick = cl(il1 * 0.5 + il6 * 0.4 + tnf * 0.3, 0.0, 1.0);

    baro = lp(baro, cl((bp_sys - 118.0) / 40.0, -1.5, 1.5), dt, 3.0);
    const double hr_t = cl(62.0 + 34.0 * symp + 7.0 * cl(in.exercise, 0.0, 1.0) + 6.0 * fever + 3.0 * sick - 8.0 * baro - 4.0 * cl(glucose - 7.5, 0.0, 5.0) + 3.0 * cl(4.0 - glucose, 0.0, 2.0), 42.0, 170.0);
    heart_rate = lp(heart_rate, hr_t, dt, 4.0);
    hrv = cl(95.0 * (1.0 - 0.65 * symp) + 10.0 * std::sin(phase * 3.0), 8.0, 120.0);
    bp_sys = lp(bp_sys, cl(110.0 + 30.0 * symp + 6.0 * baro + 4.0 * fever, 85.0, 180.0), dt, 3.0);
    bp_dia = lp(bp_dia, cl(68.0 + 16.0 * symp, 50.0, 110.0), dt, 3.0);
    resp_rate = lp(resp_rate, cl(12.0 + 7.0 * symp + 7.0 * cl(in.exercise, 0.0, 1.0) + 3.0 * fever + 2.0 * cl(in.cognitive, 0.0, 1.0), 9.0, 40.0), dt, 4.0);
    breath_phase = std::fmod(breath_phase + dt * resp_rate / 60.0, 1.0);
    diaphragm = 0.5 + 0.5 * std::sin(kTau * breath_phase);
    const double temp_t = 36.6 + 0.42 * std::cos(kTau * (in.clock_h - 16.0) / 24.0) + fever + 0.25 * cl(in.exercise, 0.0, 1.0);
    temp_core = lp(temp_core, cl(temp_t, 35.8, 40.5), dt, 300.0);
    atp = cl(0.92 - 0.12 * cl(in.cognitive, 0.0, 1.0) - 0.25 * cl(in.exercise, 0.0, 1.0) + 0.15 * cl(sleep_stage == 3 ? 1.0 : 0.0, 0.0, 1.0) + 0.1 * cl(glucose - 4.0, 0.0, 3.0) / 3.0, 0.2, 1.0);
    lactate = lp(lactate, cl(1.0 + 6.0 * cl(in.exercise, 0.0, 1.0) + 1.5 * cl(in.cognitive - 0.7, 0.0, 0.5), 0.4, 15.0), dt, 90.0);

    gut_motility = lp(gut_motility, cl(0.65 + 0.3 * para - 0.35 * symp, 0.05, 1.0), dt, 60.0);
    microbiome = lp(microbiome, cl(0.55 + 0.25 * cl(in.food_fiber, 0.0, 1.0) - 0.3 * in.stress - 0.15 * sick, 0.05, 1.0), dt, 86400.0);
    scfa = lp(scfa, cl(0.2 + 0.7 * microbiome * cl(in.food_fiber, 0.0, 1.0), 0.02, 1.0), dt, 1800.0);
    gut_serotonin = lp(gut_serotonin, cl(0.45 + 0.35 * scfa + (in.activity == 2 ? 0.15 : 0.0) - 0.15 * symp, 0.05, 1.0), dt, 600.0);
    vagal_afferent = lp(vagal_afferent, cl(0.15 + 0.45 * scfa + 0.25 * gut_serotonin * (1.0 - 0.5 * symp) - 0.1 * sick, 0.0, 1.0), dt, 120.0);
    csf_production = 0.35;

    sensory_gating = sleep_stage == 0 ? cl(0.7 + 0.3 * cl(in.light + in.cognitive, 0.0, 1.0), 0.4, 1.0) : (sleep_stage == 4 ? 0.6 : 0.1);
    region_activity[0] = cl(in.light, 0.0, 1.0) * (sleep_stage == 0 ? 0.8 : 0.1);
    region_activity[1] = 0.1 + 0.3 * cl(in.sound_pan != 0.0 ? 1.0 : 0.0, 0.0, 1.0);
    region_activity[2] = cl(0.1 + 0.8 * in.exercise, 0.0, 1.0);
    region_activity[3] = cl(0.15 + 0.6 * cl(in.cognitive, 0.0, 1.0) + 0.3 * in.stress, 0.0, 1.0);
    region_activity[4] = cl(0.1 + 0.75 * cl(in.cognitive, 0.0, 1.0), 0.0, 1.0);
    region_activity[5] = cl(0.15 + 0.5 * in.social, 0.0, 1.0);
    region_activity[6] = cl(0.2 + 0.4 * symp + 0.3 * fever, 0.0, 1.0);
    for (int r = 0; r < 7; ++r) bold[r] = lp(bold[r], region_activity[r] * (sleep_stage >= 1 && sleep_stage <= 3 ? 0.6 : 1.0), dt, 5.0);

    if (sleep_stage == 3) {
        theta_phase += dt * 2.0;
        sharp_wave = lp(sharp_wave, 0.8, dt, 2.0);
    } else if (sleep_stage == 4) {
        theta_phase += dt * kTau * 6.0;
        sharp_wave = lp(sharp_wave, 0.0, dt, 2.0);
    } else {
        theta_phase += dt * kTau * 8.0;
        sharp_wave = lp(sharp_wave, 0.0, dt, 5.0);
    }
    for (double& v : auditory_band) v *= std::exp(-dt / 3.0);
    auditory_nerve *= std::exp(-dt / 3.0);
    for (double& v : touch_map) v *= std::exp(-dt / 4.0);
    for (double& v : pain_map) v *= std::exp(-dt / 6.0);
    reflex_amp *= std::exp(-dt / 0.4);
    withdrawal *= std::exp(-dt / 0.5);
    crossed_extensor *= std::exp(-dt / 0.5);
    pain_signal = lp(pain_signal, cl(in.pain + 0.05 * sick, 0.0, 1.5), dt, 1.0);
    gait_phase = std::fmod(gait_phase + dt * (0.5 + 1.2 * cl(in.exercise, 0.0, 1.0)), 1.0);
    astro_ca = lp(astro_ca, cl(0.1 + 0.6 * cl(in.cognitive, 0.0, 1.0) + 0.2 * fever + 0.2 * in.stress, 0.05, 1.0), dt, 90.0);
    glutamate_uptake = lp(glutamate_uptake, cl(0.9 - 0.25 * in.stress - 0.2 * sick, 0.2, 1.0), dt, 300.0);
    oligo_myelination = lp(oligo_myelination, cl(0.5 + 0.4 * (1.0 - in.stress) + 0.1 * cl(in.exercise, 0.0, 1.0), 0.2, 1.0), dt, 86400.0);
    dopamine_phasic *= std::exp(-dt / 1.2);
    dopamine_tonic = lp(dopamine_tonic, cl(0.25 + 0.35 * (1.0 - sick) + 0.1 * std::sin(phase), 0.05, 0.8), dt, 60.0);
    (void)infection;
    (void)vor_target;
}

NeuroReport NeuroSystem::snapshot() const {
    NeuroReport r;
    r.clock_h = clock_h;
    r.melatonin = melatonin;
    r.cortisol = cortisol;
    r.adrenaline = adrenaline;
    r.insulin = insulin;
    r.glucagon = glucagon;
    r.leptin = leptin;
    r.ghrelin = ghrelin;
    r.oxytocin = oxytocin;
    r.vasopressin = vasopressin;
    r.t3 = t3;
    r.growth_hormone = gh;
    r.histamine = histamine;
    r.endocannabinoid = endocannabinoid;
    r.il1 = il1;
    r.il6 = il6;
    r.tnf = tnf;
    r.pathogen = pathogen;
    r.fever = fever;
    r.microglia = microglia_activation;
    r.illness_behavior = cl(il1 + il6 + tnf, 0.0, 1.0);
    r.heart_rate = heart_rate;
    r.hrv = hrv;
    r.bp_sys = bp_sys;
    r.bp_dia = bp_dia;
    r.resp_rate = resp_rate;
    r.glucose = glucose;
    r.lactate = lactate;
    r.atp = atp;
    r.temp_core = temp_core;
    r.hydration = hydration;
    r.gut_serotonin = gut_serotonin;
    r.scfa = scfa;
    r.microbiome = microbiome;
    r.vagal = vagal_afferent;
    r.ens_activity = gut_motility;
    r.sleep_stage = sleep_stage;
    r.sleep_cycle_min = sleep_cycle_min;
    for (int i = 0; i < 6; ++i) r.eeg[i] = eeg[i];
    for (int i = 0; i < 7; ++i) r.bold[i] = bold[i];
    r.csf_clearance = csf_clearance;
    r.amyloid = amyloid;
    r.symp = symp;
    return r;
}

std::string NeuroReport::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"clock_h\":" << clock_h << ",\"sleep_stage\":\"" << neuro_sleep_stage_name(sleep_stage) << "\",\"sleep_cycle_min\":" << sleep_cycle_min
      << ",\"melatonin\":" << melatonin << ",\"cortisol\":" << cortisol << ",\"adrenaline\":" << adrenaline
      << ",\"insulin\":" << insulin << ",\"glucagon\":" << glucagon << ",\"leptin\":" << leptin << ",\"ghrelin\":" << ghrelin
      << ",\"oxytocin\":" << oxytocin << ",\"vasopressin\":" << vasopressin << ",\"t3\":" << t3 << ",\"growth_hormone\":" << growth_hormone
      << ",\"histamine\":" << histamine << ",\"endocannabinoid\":" << endocannabinoid
      << ",\"immune\":{\"pathogen\":" << pathogen << ",\"il1\":" << il1 << ",\"il6\":" << il6 << ",\"tnf\":" << tnf
      << ",\"fever\":" << fever << ",\"microglia\":" << microglia << ",\"sickness\":" << illness_behavior << "}"
      << ",\"autonomic\":{\"heart_rate\":" << heart_rate << ",\"hrv_ms\":" << hrv << ",\"bp_sys\":" << bp_sys << ",\"bp_dia\":" << bp_dia
      << ",\"resp_rate\":" << resp_rate << ",\"symp\":" << symp << "}"
      << ",\"metabolic\":{\"glucose\":" << glucose << ",\"lactate\":" << lactate << ",\"atp\":" << atp << ",\"temp_core\":" << temp_core
      << ",\"hydration\":" << hydration << "}"
      << ",\"gut\":{\"serotonin\":" << gut_serotonin << ",\"scfa\":" << scfa << ",\"microbiome\":" << microbiome
      << ",\"vagal\":" << vagal << ",\"ens\":" << ens_activity << "}"
      << ",\"eeg\":[" << eeg[0] << "," << eeg[1] << "," << eeg[2] << "," << eeg[3] << "," << eeg[4] << "," << eeg[5] << "]"
      << ",\"eeg_names\":[\"delta\",\"theta\",\"alpha\",\"sigma\",\"beta\",\"gamma\"]"
      << ",\"bold\":[" << bold[0] << "," << bold[1] << "," << bold[2] << "," << bold[3] << "," << bold[4] << "," << bold[5] << "," << bold[6] << "]"
      << ",\"glymphatic\":" << csf_clearance << ",\"amyloid\":" << amyloid << "}";
    return o.str();
}

std::string NeuroSystem::json() const {
    return snapshot().json();
}

CellCensus NeuroSystem::census() {
    CellCensus c;
    c.neurons_total = c.cortex_neurons + c.cerebellum_neurons + c.rest_neurons;
    c.glia_total = c.cortex_non_neuronal + c.cerebellum_non_neuronal + c.rest_non_neuronal;
    return c;
}

std::string CellCensus::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(0);
    o << "{\"brain_cells_total\":" << total() << ",\"neurons_total\":" << neurons_total
      << ",\"glia_total\":" << glia_total
      << ",\"neurons\":{\"cerebral_cortex\":" << cortex_neurons << ",\"cerebellum\":" << cerebellum_neurons
      << ",\"rest_of_cns\":" << rest_neurons << "}"
      << ",\"glia\":{\"cortex_non_neuronal\":" << cortex_non_neuronal << ",\"cerebellum_non_neuronal\":" << cerebellum_non_neuronal
      << ",\"rest_non_neuronal\":" << rest_non_neuronal << ",\"microglia\":" << microglia
      << ",\"oligodendrocytes\":" << oligodendrocytes << ",\"astrocytes\":" << astrocytes
      << ",\"ependymal\":" << ependymal << ",\"ng2\":" << ng2 << ",\"pns_glia\":" << pns_glia << "}"
      << ",\"peripheral_estimates\":{\"enteric_neurons\":" << enteric_neurons << ",\"retinal_neurons\":" << retinal_neurons
      << ",\"cochlear_hair_cells\":" << cochlear_hair_cells << ",\"olfactory_receptors\":" << olfactory_receptors
      << ",\"spinal_neurons\":" << spinal_neurons << "}"
      << ",\"sources\":\"Azevedo et al. 2009 human cell census; glia subtype split approximate\"}";
    return o.str();
}

}
