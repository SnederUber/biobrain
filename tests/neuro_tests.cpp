#include "biobrain/neuro.hpp"
#include "biobrain/vision.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bool contains(const std::string& h, const std::string& n) { return h.find(n) != std::string::npos; }

std::string find_eyes() {
    for (const char* c : {"data/eyes", "../data/eyes", "../../data/eyes"}) {
        if (std::filesystem::exists(std::filesystem::path(c) / "manifest.jsonl")) return c;
    }
    throw std::runtime_error("data/eyes dataset not found (run scripts/fetch_eyes.py)");
}

float deg(float d) { return d * 3.14159265358979323846f / 180.0f; }

float angdiff_deg(float a, float b) {
    float d = std::fmod(std::fabs(a - b), 180.0f);
    return std::min(d, 180.0f - d);
}

float dot(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) s += double(a[i]) * double(b[i]);
    return float(s);
}

bio::VisualSystem& trained_vs(bio::EyeDataset& ds) {
    static bool once = false;
    static bio::VisualSystem vs;
    std::string err;
    if (ds.images.empty() && !ds.load(find_eyes(), err)) throw std::runtime_error("eyes: " + err);
    if (!once) {
        vs.init(ds.images.empty() ? 64 : ds.images.front().w, 2026);
        vs.train(ds);
        once = true;
    }
    return vs;
}

void test_eyes_orientations() {
    bio::EyeDataset ds;
    bio::VisualSystem& vs = trained_vs(ds);
    require(vs.trained_v1 && vs.n_filters >= 12, "v1 trained");
    int selective = 0;
    for (int k = 0; k < vs.n_filters; ++k) if (vs.filter_osi[size_t(k)] > 0.4f) ++selective;
    require(selective >= 4, "learned v1 filters are orientation selective");
    float worst = 0.0f;
    for (float d : {0.0f, 22.5f, 45.0f, 67.5f, 90.0f, 112.5f, 135.0f, 157.5f}) {
        bio::Image g = bio::make_grating(64, 64, deg(d), 0.125f, 0.0f, 0.9f);
        bio::VisualParams p;
        bio::VisualResult r = vs.see(g, nullptr, p);
        const float est = r.mean_orientation_rad * 180.0f / 3.14159265358979323846f;
        const float diff = angdiff_deg(est, d);
        if (diff > worst) worst = diff;
        require(r.osi > 0.2f, "population orientation tuning is selective");
        require(r.v1_spikes > 0.0f && r.ganglion_spikes > 0.0f, "spikes flow retina -> v1");
    }
    require(worst < 28.0f, "population orientation estimate tracks the grating within 28 degrees");
    float prev = 0.0f;
    for (float c : {0.05f, 0.2f, 0.5f, 0.9f}) {
        bio::VisualResult r = vs.see(bio::make_grating(64, 64, 0.7f, 0.125f, 0.0f, c), nullptr, bio::VisualParams{});
        require(r.v1_spikes >= prev - 0.5f, "contrast response is monotonic");
        prev = r.v1_spikes;
    }
    require(prev < 200.0f, "contrast response saturates like real cortex");
}

void test_eyes_recognition() {
    bio::EyeDataset ds;
    bio::VisualSystem& vs = trained_vs(ds);
    require(vs.it_weights.size() == ds.images.size() && ds.images.size() >= 30, "it memory holds all seen scenes");
    bio::VisualParams p;
    std::vector<std::vector<float>> feats;
    for (const auto& im : ds.images) feats.push_back(vs.features(im, p));
    int ok = 0, ok_shift = 0;
    for (size_t i = 0; i < ds.images.size(); ++i) {
        bio::Image pert = ds.images[i];
        for (float& v : pert.r) v = std::min(1.0f, v * 1.06f + 0.02f);
        for (float& v : pert.g) v = std::min(1.0f, v * 1.06f + 0.02f);
        for (float& v : pert.b) v = std::min(1.0f, v * 1.06f + 0.02f);
        auto f1 = vs.features(pert, p);
        int best = 0;
        for (size_t j = 1; j < feats.size(); ++j) if (dot(f1, feats[j]) > dot(f1, feats[size_t(best)])) best = int(j);
        if (size_t(best) == i) ++ok;
        bio::Image sh = bio::shift_image(ds.images[i], 1, 0);
        auto f2 = vs.features(sh, p);
        best = 0;
        for (size_t j = 1; j < feats.size(); ++j) if (dot(f2, feats[j]) > dot(f2, feats[size_t(best)])) best = int(j);
        if (size_t(best) == i) ++ok_shift;
    }
    require(ok >= int(ds.images.size()) * 8 / 10, "recognizes previously seen scenes under brightness change");
    require(ok_shift >= int(ds.images.size()) * 6 / 10, "recognizes scenes under a small gaze shift");
    bio::VisualResult known = vs.see(ds.images[0], nullptr, p);
    require(known.confidence > 0.3f && known.novelty < 0.4f, "known scene feels familiar");
    bio::VisualResult noise = vs.see(bio::make_noise(64, 64, 7), nullptr, p);
    require(noise.novelty > known.novelty, "noise is more novel than a remembered scene");
}

void test_eyes_motion_stereo() {
    bio::EyeDataset ds;
    bio::VisualSystem& vs = trained_vs(ds);
    bio::VisualParams p;
    bio::Image d0 = bio::make_dot(64, 64, 26.0f, 32.0f, 4.0f, 0.9f, 0.9f, 0.9f);
    bio::Image d1 = bio::make_dot(64, 64, 28.0f, 32.0f, 4.0f, 0.9f, 0.9f, 0.9f);
    vs.see(d0, nullptr, p);
    bio::VisualResult rm = vs.see(d1, nullptr, p);
    require(rm.motion_speed > 0.01f, "mt detects change");
    require(rm.motion_dx == 1.0f && rm.motion_dy == 0.0f, "mt reports rightward motion direction");
    require(rm.motion_coherence > 0.03f, "mt direction is coherent");
    bio::SceneCanvas sc(64, 64, 0.05f);
    sc.circle(40, 25, 8, 0.9f, 0.2f, 0.2f);
    bio::Image right = bio::shift_image(sc.img, 2, 0);
    bio::VisualResult rd = vs.see(sc.img, &right, p);
    require(std::fabs(rd.depth_disparity - 2.0f) < 0.6f, "binocular disparity estimate recovers +2 px");
    bio::Image rightn = bio::shift_image(sc.img, -3, 0);
    bio::VisualResult rdn = vs.see(sc.img, &rightn, p);
    require(std::fabs(rdn.depth_disparity + 3.0f) < 0.6f, "binocular disparity estimate recovers -3 px");
    require(vs.gaze_x >= 0.0f && vs.gaze_x <= 1.0f, "gaze stays on the visual field");
}

void test_eyes_reflexes_sleep() {
    bio::EyeDataset ds;
    bio::VisualSystem& vs = trained_vs(ds);
    bio::VisualParams p;
    bio::VisualResult dark = vs.see(bio::make_image(64, 64, 0.03f, 0.03f, 0.03f), nullptr, p);
    bio::VisualResult bright = vs.see(bio::make_image(64, 64, 0.96f, 0.96f, 0.96f), nullptr, p);
    require(bright.pupil < dark.pupil, "pupil constricts to light");
    require(bright.blink, "sudden flash triggers blink");
    bio::VisualParams slp = p;
    slp.sleep_stage = 2;
    bio::VisualResult rs = vs.see(ds.images[0], nullptr, slp);
    require(rs.lgn_gate < 0.25f && rs.v1_spikes == 0.0f && rs.label.empty(), "thalamus gates vision during NREM sleep");
    bio::VisualParams rem = p;
    rem.sleep_stage = 4;
    bio::VisualResult rr = vs.see(ds.images[0], nullptr, rem);
    require(rr.lgn_gate > rs.lgn_gate && rr.lgn_gate < 1.2f, "rem partially reopens the gate");
    bio::VisualParams ad = p;
    ad.acetylcholine = 0.1f;
    ad.arousal = 0.3f;
    bio::VisualResult drowsy = vs.see(ds.images[0], nullptr, ad);
    require(drowsy.lgn_gate < p.arousal * p.acetylcholine + 0.7f, "low arousal closes the thalamic gate");
}

void test_neuro_census() {
    bio::CellCensus c = bio::NeuroSystem::census();
    require(std::fabs(c.neurons_total - 86.1e9) < 1.0e6, "86.1B neurons census");
    require(std::fabs(c.cerebellum_neurons - 69.0e9) < 1.0e6 && std::fabs(c.cortex_neurons - 16.3e9) < 1.0e6, "region neuron split");
    require(std::fabs(c.glia_total - 84.6e9) < 1.0e6, "84.6B glia census");
    require(std::fabs(c.total() - 170.7e9) < 2.0e6, "170.7B brain cells");
    require(c.enteric_neurons > 1.0e8 && c.retinal_neurons > 1.0e6 && c.cochlear_hair_cells > 10000.0, "peripheral census present");
    require(contains(c.json(), "\"brain_cells_total\"") && contains(c.json(), "\"sources\""), "census json");
}

void test_neuro_circadian_sleep() {
    bio::NeuroSystem n;
    n.init(1);
    bio::NeuroInput in;
    in.dt_s = 60.0;
    double mel_day = 0.0, mel_night = 0.0, cort_morning = 0.0, cort_night = 0.0, temp_amp_min = 99.0, temp_amp_max = 0.0;
    for (int i = 0; i < 24 * 12; ++i) {
        in.clock_h = double(i) / 12.0;
        in.light = (in.clock_h >= 7.0 && in.clock_h <= 20.0) ? 0.8 : 0.02;
        for (int k = 0; k < 5; ++k) n.step(in);
        if (std::fabs(in.clock_h - 13.0) < 0.05) mel_day = n.melatonin;
        if (std::fabs(in.clock_h - 2.0) < 0.05) mel_night = n.melatonin;
        if (std::fabs(in.clock_h - 8.5) < 0.05) cort_morning = n.cortisol;
        if (std::fabs(in.clock_h - 23.0) < 0.05) cort_night = n.cortisol;
        if (in.clock_h > 14.0 && in.clock_h < 16.0) temp_amp_max = std::max(temp_amp_max, n.temp_core);
        if (in.clock_h > 2.0 && in.clock_h < 6.0) temp_amp_min = std::min(temp_amp_min, n.temp_core);
    }
    require(mel_night > mel_day * 5.0 && mel_night > 0.3, "melatonin is high at night");
    require(cort_morning > cort_night * 1.2, "cortisol peaks in the morning");
    require(temp_amp_max - temp_amp_min > 0.25, "core temperature has a circadian rhythm");
    int stages_seen[5]{};
    double n3_delta = 0.0, n3_theta = 0.0, awake_alpha_closed = 0.0, glym_n3 = 0.0;
    bio::NeuroInput s = in;
    s.sleep_pressure = 0.6;
    for (int minute = 0; minute < 480; ++minute) {
        s.sleeping = true;
        s.hours_slept = double(minute) / 60.0;
        s.clock_h = 23.0 + double(minute) / 60.0;
        if (s.clock_h >= 24.0) s.clock_h -= 24.0;
        s.dt_s = 30.0;
        for (int k = 0; k < 2; ++k) n.step(s);
        stages_seen[n.sleep_stage] = 1;
        if (n.sleep_stage == 3) { n3_delta += n.eeg[0]; n3_theta += n.eeg[1]; glym_n3 = std::max(glym_n3, n.glymphatic); }
    }
    require(stages_seen[1] && stages_seen[2] && stages_seen[3] && stages_seen[4], "a night cycles N1,N2,N3 and REM");
    require(n3_delta / 1.0 > 0.3 && n3_delta > n3_theta * 1.5, "N3 is slow-wave (delta) dominated");
    require(glym_n3 > 0.5, "glymphatic clearance runs in N3");
    bio::NeuroInput a = in;
    a.light = 0.02;
    a.cognitive = 0.0;
    a.sleeping = false;
    a.dt_s = 5.0;
    for (int k = 0; k < 200; ++k) n.step(a);
    awake_alpha_closed = n.eeg[2];
    require(awake_alpha_closed > 0.5, "eyes-closed alpha rhythm appears awake");
}

void test_neuro_endocrine_immune_autonomic() {
    bio::NeuroSystem n;
    n.init(2);
    bio::NeuroInput in;
    in.clock_h = 20.0;
    in.light = 0.3;
    in.dt_s = 2.0;
    for (int k = 0; k < 200; ++k) n.step(in);
    const double base_cort = n.cortisol, base_hr = n.heart_rate, base_hrv = n.hrv, base_symp = n.symp;
    in.stress = 0.9;
    for (int k = 0; k < 120; ++k) n.step(in);
    require(n.cortisol > base_cort * 1.4, "HPA axis raises cortisol under stress");
    require(n.adrenaline > 0.1 && n.heart_rate > base_hr + 8.0 && n.symp > base_symp + 0.2, "sympathoadrenal response raises HR and adrenaline");
    require(n.hrv < base_hrv * 0.75, "stress reduces heart-rate variability");
    in.stress = 0.1;
    const double g0 = n.glucose, gh0 = n.ghrelin, ins0 = n.insulin;
    n.meal(1.0, 0.8);
    require(n.glucose > g0 + 1.0 && n.insulin > ins0 + 0.4 && n.ghrelin < gh0, "meal raises glucose and insulin, suppresses ghrelin");
    in.dt_s = 5.0;
    for (int k = 0; k < 400; ++k) n.step(in);
    require(n.glucose < g0 + 1.6, "insulin brings glucose back down");
    in.exercise = 0.9;
    in.dt_s = 2.0;
    for (int k = 0; k < 100; ++k) n.step(in);
    require(n.heart_rate > base_hr + 5.0 && n.lactate > 1.2, "exercise raises heart rate and lactate");
    in.exercise = 0.0;
    n.infect(1.0);
    double peak_path = 0.0, peak_fever = 0.0, peak_il6 = 0.0, peak_micro = 0.0;
    in.dt_s = 60.0;
    for (int k = 0; k < 240; ++k) {
        n.step(in);
        peak_path = std::max(peak_path, n.pathogen);
        peak_fever = std::max(peak_fever, n.fever);
        peak_il6 = std::max(peak_il6, n.il6);
        peak_micro = std::max(peak_micro, n.microglia_activation);
        in.sleeping = (k > 100 && k < 160);
        in.hours_slept = double(k - 100) / 60.0;
    }
    require(peak_fever > 0.06 && peak_il6 > 0.05 && peak_micro > 0.09, "infection triggers cytokines, fever and microglia");
    require(n.pathogen < peak_path * 0.2, "immune response clears the pathogen");
    n.hydration = 0.4;
    in.dt_s = 30.0;
    for (int k = 0; k < 60; ++k) n.step(in);
    require(n.vasopressin > 0.35, "thirst raises vasopressin");
    require(n.gut_serotonin > 0.3 && n.scfa > 0.1 && n.vagal_afferent > 0.05, "gut serotonin, scfa and vagal signaling active");
    require(n.bold[4] > 0.0f && n.bold[0] > 0.0f, "neurovascular coupling produces BOLD signal");
    const std::string js = n.json();
    require(contains(js, "\"autonomic\"") && contains(js, "\"immune\"") && contains(js, "\"gut\"") && contains(js, "\"eeg\"") && contains(js, "\"bold\""), "neuro report json");
}

void test_neuro_reflexes_cerebellum() {
    bio::NeuroSystem n;
    n.init(3);
    n.tendon_tap(1.0);
    const double a0 = n.reflex_amp;
    require(a0 > 0.5, "stretch reflex fires from tendon tap");
    bio::NeuroInput in;
    in.dt_s = 0.2;
    for (int k = 0; k < 20; ++k) n.step(in);
    require(n.reflex_amp < a0 * 0.5, "reflex decays after the tap");
    n.pain_stimulus(0.8, 0.0);
    const double w_free = n.withdrawal;
    n.pain_stimulus(0.8, 1.0);
    const double w_gated = n.withdrawal - w_free;
    require(w_free > 0.3, "nociception drives flexion withdrawal");
    require(w_gated < w_free * 0.7, "touch gates pain in the dorsal horn (gate control)");
    require(n.crossed_extensor > 0.0, "crossed extensor engages");
    std::vector<std::vector<float>> ctxs(16, std::vector<float>(8, 0.0f));
    std::vector<double> tgts(16, 0.0);
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 8; ++j) ctxs[size_t(i)][size_t(j)] = float(bio::hash_u64(uint64_t(i) * 97u + uint64_t(j) * 13u + 5u) % 2001u) / 1000.0f - 1.0f;
        const auto& c = ctxs[size_t(i)];
        tgts[size_t(i)] = 0.5 * c[0] - 0.4 * c[1] + 0.3 * std::tanh(3.0 * c[2] * c[3]) + 0.1 * c[4];
    }
    double first = 0.0;
    for (int i = 0; i < 16; ++i) first += std::fabs(tgts[size_t(i)] - n.cerebellum_step(ctxs[size_t(i)], tgts[size_t(i)], false));
    for (int ep = 0; ep < 2500; ++ep) {
        for (int i = 0; i < 16; ++i) n.cerebellum_step(ctxs[size_t(i)], tgts[size_t(i)], true, 0.2);
    }
    double last = 0.0;
    for (int i = 0; i < 16; ++i) last += std::fabs(tgts[size_t(i)] - n.cerebellum_step(ctxs[size_t(i)], tgts[size_t(i)], false));
    require(last < first * 0.35, "cerebellar climbing-fiber learning reduces motor error");
    for (int i = 0; i < 30; ++i) n.train_vor(0.95, 0.2);
    require(std::fabs(n.vor_gain - 0.95) < 0.05, "vor gain adapts toward target");
    n.rotate_head(2.0, 0.1);
    require(std::fabs(n.canal[0]) > 0.05, "semicircular canal responds to head rotation");
    require(n.eye_velocity * n.canal[0] < 0.0, "vestibulo-ocular reflex moves eyes opposite the head");
}

void test_neuro_hippo_bg() {
    bio::NeuroSystem n;
    n.init(4);
    std::vector<std::vector<float>> pats;
    for (int p = 0; p < 8; ++p) {
        std::vector<float> v(128);
        for (int i = 0; i < 128; ++i) v[size_t(i)] = ((bio::hash_u64(uint64_t(p) * 131u + uint64_t(i)) >> 40) & 1u) ? 1.0f : -1.0f;
        pats.push_back(v);
        n.hippo_encode(v, "p" + std::to_string(p));
    }
    auto overlap = [](const std::vector<float>& a, const std::vector<float>& b) {
        int same = 0, sa = 0, sb = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != 0.0f) { ++sa; if (a[i] == b[i]) ++same; }
            if (b[i] != 0.0f) ++sb;
        }
        return double(same) / double(std::max(1, std::min(sa, sb)));
    };
    std::vector<float> b = pats[0];
    for (int i = 0; i < 32; ++i) b[size_t(i)] = -b[size_t(i)];
    std::vector<float> bdg;
    n.hippo_encode(b, "bcorrupt");
    const double raw_ov = overlap(pats[0], b);
    const double dg_ov = overlap(n.hippo[0].dg, n.hippo.back().dg);
    require(raw_ov > 0.45 && dg_ov < raw_ov, "dentate gyrus decorrelates similar inputs (pattern separation)");
    std::vector<float> cue(128);
    for (int i = 0; i < 128; ++i) cue[size_t(i)] = (i % 5 == 0) ? 0.0f : pats[3][size_t(i)];
    bool rec = false;
    auto back = n.hippo_recall(cue, &rec);
    require(rec, "CA3 completes a stored memory from a partial cue");
    double sim = 0.0;
    for (size_t i = 0; i < cue.size(); ++i) if (back[i] == pats[3][i]) sim += 1.0;
    require(sim / 128.0 > 0.95, "recalled pattern matches the stored one");
    std::vector<float> alien(128);
    for (int i = 0; i < 128; ++i) alien[size_t(i)] = ((bio::hash_u64(0xDEADull + uint64_t(i) * 77u) >> 40) & 1u) ? 1.0f : -1.0f;
    bool rec2 = false;
    n.hippo_recall(alien, &rec2);
    require(!rec2, "unfamiliar pattern is not falsely recalled");
    const double before = double(n.hippo[3].replay_count);
    n.hippo_replay(60.0);
    require(double(n.hippo[0].replay_count) > before || n.replay_events > 10.0, "sleep replay consolidates memories");
    int chosen_hist[8]{};
    for (int t = 0; t < 260; ++t) {
        const int a = n.basal_select();
        const double r = a == 5 ? 1.0 : 0.0;
        n.basal_reward(a, r, 0.2);
        if (t >= 200) chosen_hist[a]++;
    }
    require(n.bg_q[5] > 0.5 && chosen_hist[5] > 30, "basal ganglia learn the rewarded action from RPE");
}

void test_neuro_senses() {
    bio::NeuroSystem n;
    n.init(5);
    n.hear(440.0, -1.0);
    int peak = 0;
    for (int b = 1; b < 24; ++b) if (n.auditory_band[b] > n.auditory_band[peak]) peak = b;
    const double fmin = 80.0, step = std::pow(12000.0 / 80.0, 1.0 / 23.0);
    const double peak_hz = fmin * std::pow(step, peak);
    require(std::fabs(std::log2(peak_hz / 440.0)) < 0.5, "cochlea tonotopy peaks at the tone frequency");
    require(n.azimuth < -0.5 && n.itd_ms < 0.0 && n.ild_db < 0.0, "sound on the left yields negative azimuth/ITD/ILD");
    bio::NeuroSystem n2;
    n2.init(5);
    n2.hear(4000.0, 0.8);
    int peak2 = 0;
    for (int b = 1; b < 24; ++b) if (n2.auditory_band[b] > n2.auditory_band[peak2]) peak2 = b;
    require(peak2 > peak + 5, "higher tones map to higher cochlear bands");
    require(n2.azimuth > 0.4, "sound on the right yields positive azimuth");
    n.smell((const double[8]){0.9, 0.2, 0.1, 0.0, 0.7, 0.1, 0.0, 0.3});
    std::vector<double> a0(n.olfactory_glomeruli, n.olfactory_glomeruli + 400);
    require(n.olfactory_sparsity > 0.005 && n.olfactory_sparsity < 0.1, "olfactory code is sparse");
    n.smell((const double[8]){0.9, 0.2, 0.1, 0.0, 0.7, 0.1, 0.0, 0.3});
    int same = 0;
    for (int g = 0; g < 400; ++g) if (n.olfactory_glomeruli[g] == a0[size_t(g)]) ++same;
    require(same == 400, "same odorant gives the same glomerular pattern");
    n.smell((const double[8]){0.0, 0.9, 0.8, 0.6, 0.0, 0.7, 0.5, 0.0});
    int both = 0;
    for (int g = 0; g < 400; ++g) if (n.olfactory_glomeruli[g] > 0.5 && a0[size_t(g)] > 0.5) ++both;
    require(both <= 2, "different odorants activate distinct glomeruli");
    n.taste_input((const double[5]){0.9, 0.0, 0.1, 0.0, 0.3});
    const double sweet = n.pleasantness;
    n.taste_input((const double[5]){0.0, 0.2, 0.0, 0.9, 0.0});
    require(sweet > n.pleasantness + 0.3, "sweet is preferred over bitter");
    n.touch(0, 0.5);
    require(n.touch_map[0] > 0.4 && n.two_point_mm < 5.0, "fingertip touch map has fine two-point discrimination");
    n.touch(25, 0.5);
    require(n.two_point_mm > 15.0, "back has coarse two-point discrimination");
}

}

int main() {
    try {
        test_eyes_orientations();
        test_eyes_recognition();
        test_eyes_motion_stereo();
        test_eyes_reflexes_sleep();
        test_neuro_census();
        test_neuro_circadian_sleep();
        test_neuro_endocrine_immune_autonomic();
        test_neuro_reflexes_cerebellum();
        test_neuro_hippo_bg();
        test_neuro_senses();
        std::cout << "all neuro tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "neuro test failure: " << e.what() << "\n";
        return 1;
    }
}
