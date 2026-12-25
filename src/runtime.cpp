#include "biobrain/brain.hpp"
#include "biobrain/cuda_bridge.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace bio {

namespace {

constexpr size_t kSpikeQueueReserve = 1u << 20;
constexpr uint32_t kSpikesPerTickMax = 1000000;

size_t group_index(GroupId g) {
    return static_cast<size_t>(g);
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

float sigmoid_drive(float x) {
    return clampf(x / (0.8f + std::fabs(x)), 0.0f, 0.98f);
}

float group_drive_current(float drive) {
    return clampf(drive * 0.62f, 0.0f, 0.60f);
}


}

void Brain::update_sensory_drive() {
    const GroupId sensory[] = {
        GroupId::RelayVisOn, GroupId::RelayVisOff, GroupId::RelayVisRg, GroupId::RelayVisBy,
        GroupId::RelayAudio, GroupId::RelayAudioSpace, GroupId::RelayOlfL, GroupId::RelayOlfR,
        GroupId::RelayTact, GroupId::RelayProp
    };
    for (GroupId g : sensory) {
        auto& ids = groups[group_index(g)];
        if (ids.empty()) continue;
        float input = drive_value(arena.sensors, g);
        float cur = group_drive_current(input);
        size_t count = ids.size();
        for (size_t i = 0; i < count; ++i) {
            uint32_t id = ids[i];
            float tuning = 0.82f + 0.18f * std::sin(float(i + id % 7u) * 0.618f);
            neurons.i_ext[id] = cur * tuning;
        }
    }
}

float Brain::group_activity(GroupId group) const {
    if (group == GroupId::None || group >= GroupId::Count) return 0.0f;
    const auto& ids = groups[group_index(group)];
    if (ids.empty()) return 0.0f;
    double sum = 0.0;
    for (uint32_t id : ids) {
        float soma = neurons.v[neurons.c4(int(id), SOMA)];
        sum += sigmoid_drive((soma + 52.0f) / 11.0f);
    }
    return float(sum / double(ids.size()));
}

float Brain::group_rate(GroupId group) const {
    if (group == GroupId::None || group >= GroupId::Count) return 0.0f;
    const auto& ids = groups[group_index(group)];
    if (ids.empty()) return 0.0f;
    double sum = 0.0;
    for (uint32_t id : ids) sum += neurons.rate_lp[id];
    return float(sum / double(ids.size()));
}

float Brain::read_group(GroupId group) const {
    if (group == GroupId::None || group >= GroupId::Count) return 0.0f;
    const auto& ids = groups[group_index(group)];
    if (ids.empty()) return 0.0f;
    double sum = 0.0;
    for (uint32_t id : ids) sum += neurons.rate_lp[id];
    return clampf(float(sum / double(ids.size())) / 55.0f, 0.0f, 1.0f);
}

void Brain::inject_group(GroupId group, float amount) {
    if (group == GroupId::None || group >= GroupId::Count) return;
    auto& ids = groups[group_index(group)];
    for (uint32_t id : ids) neurons.i_ext[id] += amount;
}

void Brain::update_internal_drives(float dt) {
    (void)dt;
    metrics.hunger = clampf(1.0f - arena.energy, 0.0f, 1.0f);
    metrics.pain = clampf(1.0f - arena.integrity + arena.sensors.pain * 0.18f, 0.0f, 1.0f);
    metrics.fatigue = clampf(metrics.adenosine / 30.0f, 0.0f, 1.0f);
    float sensory_level = 0.0f;
    for (float v : arena.sensors.vis_on) sensory_level += v;
    for (float v : arena.sensors.audio_band) sensory_level += v * 2.0f;
    sensory_level /= float(SensorFrame::kRays + SensorFrame::kBands * 2);
    float novelty = std::fabs(sensory_level - metrics.prediction_error);
    metrics.prediction_error = 0.96f * metrics.prediction_error + 0.04f * sensory_level;
    metrics.curiosity = clampf(0.28f + novelty * 1.2f + (1.0f - arena.energy) * 0.22f, 0.0f, 1.0f);
    inject_group(GroupId::HypEnergy, 0.06f + metrics.hunger * 0.34f);
    inject_group(GroupId::HypPain, 0.08f + metrics.pain * 0.40f);
    inject_group(GroupId::HypCuriosity, 0.08f + metrics.curiosity * 0.28f);
    inject_group(GroupId::HypSleep, sleeping() ? 0.30f : 0.0f);
}

void Brain::run_homeostatic_drive(float dt) {
    (void)dt;
    if (sleeping()) {
        return;
    }
    float hunger = metrics.hunger;
    float forage_l = arena.sensors.olf_l;
    float forage_r = arena.sensors.olf_r;
    float forage_bias = 0.32f + 0.08f * hunger;
    bool wall_block = arena.contact[0] > 0.30f || arena.contact[1] > 0.30f || arena.contact[2] > 0.30f;
    float scent_sum = forage_l + forage_r;
    float presence = clampf(scent_sum * 3.5f, 0.0f, 1.0f);
    float steer = clampf((forage_l - forage_r) * hunger * 13.0f, -0.30f, 0.30f);
    if (hunger > 0.28f) {
        inject_group(GroupId::CpgExplore, clampf(forage_bias + metrics.curiosity * 0.07f + presence * 0.10f, 0.0f, 0.50f));
    } else {
        inject_group(GroupId::CpgExplore, clampf(0.29f + metrics.curiosity * 0.12f + presence * 0.10f, 0.0f, 0.45f));
    }
    if (!wall_block && hunger > 0.28f && presence > 0.03f && std::fabs(steer) > 0.004f) {
        float mag = clampf(0.34f + std::fabs(steer) * 1.4f, 0.0f, 0.62f);
        if (steer > 0.0f) inject_group(GroupId::ReflexForageL, mag);
        else inject_group(GroupId::ReflexForageR, mag);
    }
    float scent_turn = clampf((forage_l - forage_r) * 5.0f * presence, -0.34f, 0.34f);
    if (!wall_block) {
        if (scent_turn > 0.0f) inject_group(GroupId::ReflexOrientL, scent_turn * 0.65f);
        else inject_group(GroupId::ReflexOrientR, -scent_turn * 0.65f);
    }
    float pain = std::max(metrics.pain, arena.sensors.pain * 0.6f);
    inject_group(GroupId::ReflexWithdraw, clampf(pain * 1.1f, 0.0f, 0.65f));
    float orient_l = arena.sensors.visual_motion_left + arena.sensors.audio_space[0] + arena.sensors.audio_space[1];
    float orient_r = arena.sensors.visual_motion_right + arena.sensors.audio_space[4] + arena.sensors.audio_space[5];
    float salience = clampf(orient_l + orient_r, 0.0f, 1.5f);
    float odiff = orient_l - orient_r;
    double tt = time_ms * 0.001;
    float wander = std::sin(6.2831853 * tt / 2.35 + 0.7) * (0.22f + 0.26f * metrics.curiosity);
    if (arena.sensors.tact[0] > 0.35f) {
        float side = std::sin(6.2831853 * tt / 0.9);
        wander += (side >= 0.0f ? 1.0f : -1.0f) * 0.30f;
    }
    if (arena.sensors.tact[1] > 0.35f) wander += 0.25f;
    if (arena.sensors.tact[2] > 0.35f) wander -= 0.25f;
    float drive_l = clampf(odiff * 1.2f + std::max(0.0f, wander) * 0.55f, 0.0f, 0.60f);
    float drive_r = clampf(-odiff * 1.2f + std::max(0.0f, -wander) * 0.55f, 0.0f, 0.60f);
    if (wall_block) {
        if (time_ms - last_wall_flip_ms > 2400.0) {
            wall_turn_dir = -wall_turn_dir;
            last_wall_flip_ms = time_ms;
        }
        if (wall_turn_dir > 0) { drive_r = std::max(drive_r, 0.60f); drive_l = 0.0f; }
        else { drive_l = std::max(drive_l, 0.60f); drive_r = 0.0f; }
    }
    inject_group(GroupId::ReflexOrientL, drive_l);
    inject_group(GroupId::ReflexOrientR, drive_r);
    float babble = 0.28f + metrics.curiosity * 0.16f + (salience > 0.35f ? 0.05f : 0.0f);
    inject_group(GroupId::CpgBabble, clampf(babble, 0.0f, 0.45f));
    (void)salience;
}

void Brain::update_neuromodulators(float dt) {
    if (time_ms - last_chem_ms >= config.chem_dt_ms) {
        bool clearing = sleeping();
        chemistry.diffuse(float(time_ms - last_chem_ms), clearing);
        last_chem_ms = time_ms;
    }
    if (config.ablate_dopamine) chemistry.clear_channel(int(Chemical::Dopamine));
    if (config.ablate_acetylcholine) chemistry.clear_channel(int(Chemical::Acetylcholine));
    metrics.dopamine = chemistry.mean(int(Chemical::Dopamine));
    metrics.acetylcholine = chemistry.mean(int(Chemical::Acetylcholine));
    metrics.norepinephrine = chemistry.mean(int(Chemical::Norepinephrine));
    metrics.serotonin = chemistry.mean(int(Chemical::Serotonin));
    metrics.cortisol = chemistry.mean(int(Chemical::Cortisol));
    metrics.adenosine = chemistry.mean(int(Chemical::Adenosine));
    (void)dt;
}

float Brain::chem_dose_scale() const {
    double actual = double(neurons.n) / double(std::max<uint32_t>(1, chemistry.voxel_count));
    double ref = 1000000.0 / 16777216.0;
    return clampf(float(ref / std::max(1e-9, actual)), 0.01f, 1.0f);
}

void Brain::release_at(uint32_t voxel, Chemical chem, float amount) {
    if (voxel < chemistry.voxel_count) chemistry.add(voxel, int(chem), amount * chem_dose_scale());
}

void Brain::release_chemical(uint32_t neuron, Chemical chem, float amount) {
    if (neuron < uint32_t(neurons.n)) release_at(neurons.voxel[neuron], chem, amount);
}

float Brain::local_chem(uint32_t neuron, Chemical chem) const {
    if (neuron >= uint32_t(neurons.n)) return 0.0f;
    return chemistry.get(neurons.voxel[neuron], int(chem));
}

void Brain::update_event_driven_synapses(float dt) {
    float exp_a = std::exp(-dt / kSynAmpaDecayMs);
    float exp_n = std::exp(-dt / kSynNmdaDecayMs);
    float exp_ga = std::exp(-dt / kSynGabaADecayMs);
    float exp_gb = std::exp(-dt / kSynGabaBDecayMs);
    for (int i = 0; i < neurons.n; ++i) {
        size_t base = size_t(i) * 4u;
        for (int c = 0; c < 4; ++c) {
            size_t k = base + c;
            neurons.g_ampa[k] *= exp_a;
            neurons.g_nmda[k] *= exp_n;
            neurons.g_gaba[k] *= exp_ga;
            neurons.g_gabab[k] *= exp_gb;
        }
        neurons.post_trace[i] *= std::exp(-dt / 20.0f);
    (void)0;
    }
    if (spike_events.empty()) return;
    std::vector<SpikeEvent> ready;
    ready.reserve(std::min<size_t>(spike_events.size(), 1u << 18));
    for (size_t i = 0; i < spike_events.size();) {
        if (spike_events[i].delay == 0) {
            ready.push_back(spike_events[i]);
            spike_events[i] = spike_events.back();
            spike_events.pop_back();
        } else {
            --spike_events[i].delay;
            ++i;
        }
    }
    for (const auto& e : ready) {
        if (e.target >= uint32_t(neurons.n) || e.slot >= synapses.next_fresh || !synapses.active(e.slot)) continue;
        size_t k = neurons.c4(int(e.target), syn_comp(synapses.flags[e.slot]));
        switch (e.kind) {
            case SynKind::Ampa: neurons.g_ampa[k] += e.w; break;
            case SynKind::Nmda: neurons.g_nmda[k] += e.w; break;
            case SynKind::GabaA: neurons.g_gaba[k] += e.w; break;
            case SynKind::GabaB: neurons.g_gabab[k] += e.w; break;
        }
        ++metrics.synapse_events;
    }
}

void Brain::apply_event(const EventItem& ev) {
    if (ev.target >= uint32_t(neurons.n) || ev.component >= 4) return;
    size_t k = neurons.c4(int(ev.target), int(ev.component));
    neurons.g_ampa[k] += ev.amp_ampa;
    neurons.g_nmda[k] += ev.amp_nmda;
    neurons.g_gaba[k] += ev.amp_gaba;
    neurons.g_gabab[k] += ev.amp_gabab;
}

void Brain::schedule_synapse_events(uint32_t source) {
    if (source >= uint32_t(neurons.n)) return;
    uint32_t slot = neurons.out_head[source];
    uint32_t limit = 0;
    while (slot != kNoIndex && limit++ < 100000) {
        if (slot >= synapses.next_fresh) break;
        if (synapses.active(slot)) {
            SpikeEvent e;
            e.source = source;
            e.target = synapses.post[slot];
            e.delay = synapses.delay[slot];
            e.slot = slot;
            e.kind = syn_kind(synapses.flags[slot]);
            e.w = synapses.weight(slot);
            if (e.kind == SynKind::Ampa && synapses.weight_nmda(slot) > 0.0f) {
                SpikeEvent n = e;
                n.kind = SynKind::Nmda;
                n.w = synapses.weight_nmda(slot);
                if (spike_events.size() < kSpikeQueueReserve) spike_events.push_back(n);
            }
            if (spike_events.size() < kSpikeQueueReserve) spike_events.push_back(e);
        }
        slot = synapses.next_out[slot];
    }
}

void Brain::emit_spikes_for(uint32_t source) {
    schedule_synapse_events(source);
}

void Brain::integrate_neurons(float dt) {
    if (!(dt > 0.0f)) return;
    const float rate_decay = std::exp(-dt / 200.0f);
    const float rate_inc = (1.0f - std::exp(-dt / 200.0f)) * (1000.0f / std::max(0.05f, dt));
    const float sleep_slow = std::exp(-dt / 28.0f);
    const float syn_a_decay = std::exp(-dt / kSynAmpaDecayMs);
    const float syn_n_decay = std::exp(-dt / kSynNmdaDecayMs);
    const float syn_ga_decay = std::exp(-dt / kSynGabaADecayMs);
    const float syn_gb_decay = std::exp(-dt / kSynGabaBDecayMs);
    const bool sleeping_now = sleeping();
    int T = pool ? pool->size() : 1;
    int max_t = std::max(1, neurons.n / 256);
    if (T > max_t) T = max_t;
    if (T < 1) T = 1;
    std::vector<std::vector<uint32_t>> fired_by;
    fired_by.resize(static_cast<size_t>(T));
    std::vector<double> vsum_by;
    vsum_by.assign(static_cast<size_t>(T), 0.0);
    std::vector<float> vmax_by;
    vmax_by.assign(static_cast<size_t>(T), -120.0f);
    auto work = [&](int tid) {
        int begin = int((int64_t(neurons.n) * tid) / T);
        int end = int((int64_t(neurons.n) * (tid + 1)) / T);
        double vsum = 0.0;
        float vmaxl = -120.0f;
        auto& fired = fired_by[size_t(tid)];
        for (int i = begin; i < end; ++i) {
            if (sleeping_now && (uint32_t(i) % 5u != 0)) {
                size_t base = size_t(i) * 4u;
                for (int c = 0; c < 4; ++c) {
                    size_t k = base + c;
                    neurons.v[k] += (neurons.el_mem[i] - neurons.v[k]) * (1.0f - sleep_slow);
                    neurons.g_ampa[k] *= syn_a_decay;
                    neurons.g_nmda[k] *= syn_n_decay;
                    neurons.g_gaba[k] *= syn_ga_decay;
                    neurons.g_gabab[k] *= syn_gb_decay;
                }
                neurons.spiked[i] = 0;
                neurons.rate_lp[i] *= rate_decay;
                continue;
            }
            size_t b4 = size_t(i) * 4u;
            size_t b3 = size_t(i) * 3u;
            float vs = neurons.v[b4 + SOMA];
            float va = neurons.v[b4 + AIS];
            float gsyn_max = std::max(std::max(neurons.g_ampa[b4 + SOMA], neurons.g_ampa[b4 + BASAL]),
                                      std::max(neurons.g_ampa[b4 + APICAL], neurons.g_nmda[b4 + APICAL]));
            bool active = vs > -55.0f || va > -50.0f || neurons.i_ext[i] > 0.02f ||
                          (float(time_ms) - neurons.last_spike_ms[i] < 4.0f) || gsyn_max > 0.001f;
            int substeps = active ? kSubstepsFine : 1;
            float sdt = dt / float(substeps);
            float ca = neurons.ca_conc[i];
            bool fired_this_tick = false;
            float gax0 = neurons.gax[b3 + 0];
            float gax1 = neurons.gax[b3 + 1];
            float gax2 = neurons.gax[b3 + 2];
            float gaxv[3] = {gax0, gax1, gax2};
            const GateTable& gt = gate_table_for(substeps == kSubstepsFine);
            const float gate_scale = float(kGateN - 1) / (kGateMax - kGateMin);
            for (int sub = 0; sub < substeps; ++sub) {
                float old_v[4];
                for (int c = 0; c < 4; ++c) old_v[c] = neurons.v[b4 + c];
                float old_ais = old_v[AIS];
                float gate_m[4], gate_h[4], gate_n[4], gate_c[4];
                for (int c = 0; c < 4; ++c) {
                    size_t k = b4 + c;
                    float vv = old_v[c];
                    float gx = (vv - kGateMin) * gate_scale;
                    if (gx < 0.0f) gx = 0.0f;
                    if (gx > float(kGateN - 1)) gx = float(kGateN - 1);
                    int gi0 = int(gx);
                    int gi1 = gi0 + 1 < kGateN ? gi0 + 1 : gi0;
                    float gf = gx - float(gi0);
                    float minf = gt.minf[gi0] + (gt.minf[gi1] - gt.minf[gi0]) * gf;
                    float mfac = gt.mfac[gi0] + (gt.mfac[gi1] - gt.mfac[gi0]) * gf;
                    float hinf = gt.hinf[gi0] + (gt.hinf[gi1] - gt.hinf[gi0]) * gf;
                    float hfac = gt.hfac[gi0] + (gt.hfac[gi1] - gt.hfac[gi0]) * gf;
                    float ninf = gt.ninf[gi0] + (gt.ninf[gi1] - gt.ninf[gi0]) * gf;
                    float nfac = gt.nfac[gi0] + (gt.nfac[gi1] - gt.nfac[gi0]) * gf;
                    float cinf = gt.cinf[gi0] + (gt.cinf[gi1] - gt.cinf[gi0]) * gf;
                    float cfac = gt.cfac[gi0] + (gt.cfac[gi1] - gt.cfac[gi0]) * gf;
                    float mm = neurons.m[k] + (minf - neurons.m[k]) * mfac;
                    float hh = neurons.h[k] + (hinf - neurons.h[k]) * hfac;
                    float nn = neurons.ngate[k] + (ninf - neurons.ngate[k]) * nfac;
                    neurons.m[k] = clampf(mm, 0.0f, 1.0f);
                    neurons.h[k] = clampf(hh, 0.0f, 1.0f);
                    neurons.ngate[k] = clampf(nn, 0.0f, 1.0f);
                    gate_m[c] = neurons.m[k];
                    gate_h[c] = neurons.h[k];
                    gate_n[c] = neurons.ngate[k];
                    float cg = neurons.cgate[k] + (cinf - neurons.cgate[k]) * cfac;
                    neurons.cgate[k] = clampf(cg, 0.0f, 1.0f);
                    gate_c[c] = neurons.cgate[k];
                }
                Hines4 h{};
                float gca_used[4]{};
                for (int c = 0; c < 4; ++c) {
                    size_t k = b4 + c;
                    float v = old_v[c];
                    float m3 = gate_m[c] * gate_m[c] * gate_m[c];
                    float n4 = gate_n[c] * gate_n[c] * gate_n[c] * gate_n[c];
                    float g_na_c = neurons.gna[k] * m3 * gate_h[c];
                    float g_k_c = neurons.gk[k] * n4;
                    float g_ca_c = neurons.gca[k] * gate_c[c];
                    float g_kca_c = neurons.gkca[k] * (ca / (ca + 2.0f));
                    float g_l = neurons.gl[k];
                    float g_am = neurons.g_ampa[k];
                    float g_nm = neurons.g_nmda[k] * mg_block(v);
                    float g_ga = neurons.g_gaba[k];
                    float g_gb = neurons.g_gabab[k];
                    float g_syn = g_am + g_nm + g_ga + g_gb;
                    float link_sum = c == 0 ? (gax0 + gax1 + gax2) : gaxv[c - 1];
                    float cm = std::max(1e-6f, neurons.cm[k]);
                    float cap = cm / sdt;
                    h.diag[c] = cap + g_na_c + g_k_c + g_ca_c + g_kca_c + g_l + g_syn + link_sum;
                    h.rhs[c] = cap * v + g_na_c * ENa + g_k_c * EK + g_ca_c * ECa + g_kca_c * EK + g_l * neurons.el_mem[i] +
                               g_am * EAMPA + g_nm * ENMDA + g_ga * EGABAA + g_gb * EGABAB + (c == 0 ? neurons.i_ext[i] : 0.0f);
                    gca_used[c] = g_ca_c;
                }
                h.gax[0] = gax0;
                h.gax[1] = gax1;
                h.gax[2] = gax2;
                float x[4]{};
                hines_solve4(h, x);
                for (int c = 0; c < 4; ++c) neurons.v[b4 + c] = clampf(std::isfinite(x[c]) ? x[c] : old_v[c], -100.0f, 75.0f);
                float ica_net = gca_used[SOMA] * (neurons.v[b4 + SOMA] - ECa) + gca_used[BASAL] * (neurons.v[b4 + BASAL] - ECa) +
                                gca_used[APICAL] * (neurons.v[b4 + APICAL] - ECa);
                ca += (-sdt * 0.015f * ica_net) - ca * (sdt / 120.0f);
                ca = clampf(ca, 0.0f, 10.0f);
                float new_ais = neurons.v[b4 + AIS];
                if (!fired_this_tick && old_ais <= kSpikeThresholdMv && new_ais > kSpikeThresholdMv &&
                    (float(time_ms) - neurons.last_spike_ms[i] >= 1.5f)) {
                    fired_this_tick = true;
                    neurons.last_spike_ms[i] = float(time_ms);
                    neurons.last_spike_tick[i] = int32_t(tick);
                }
            }
            neurons.ca_conc[i] = ca;
            neurons.spiked[i] = fired_this_tick ? 1 : 0;
            neurons.rate_lp[i] *= rate_decay;
            if (fired_this_tick) {
                fired.push_back(uint32_t(i));
                neurons.post_trace[i] = clampf(neurons.post_trace[i] + 1.0f, 0.0f, 10.0f);
                neurons.rate_lp[i] += rate_inc;
            }
            float new_soma = neurons.v[b4 + SOMA];
            vsum += double(new_soma);
            if (new_soma > vmaxl) vmaxl = new_soma;
        }
        vsum_by[size_t(tid)] = vsum;
        vmax_by[size_t(tid)] = vmaxl;
    };
    if (T <= 1) work(0);
    else pool->parallel_for(T, work);
    active_ids.clear();
    double voltage_sum = 0.0;
    float vmax = -120.0f;
    uint64_t spikes_now = 0;
    for (int t = 0; t < T; ++t) {
        voltage_sum += vsum_by[size_t(t)];
        if (vmax_by[size_t(t)] > vmax) vmax = vmax_by[size_t(t)];
        for (uint32_t id : fired_by[size_t(t)]) {
            ++spikes_now;
            ++metrics.spikes;
            active_ids.push_back(id);
            emit_spikes_for(id);
            uint8_t g = neurons.group[id];
            if (g == u8(GroupId::VtaDa)) release_chemical(id, Chemical::Dopamine, 0.05f);
            if (g == u8(GroupId::BasalForebrainAch)) release_chemical(id, Chemical::Acetylcholine, 0.035f);
            if (g == u8(GroupId::LocusCoeruleus)) release_chemical(id, Chemical::Norepinephrine, 0.035f);
            if (g == u8(GroupId::Raphe)) release_chemical(id, Chemical::Serotonin, 0.025f);
            if (g == u8(GroupId::Hpa)) release_chemical(id, Chemical::Cortisol, 0.015f);
        }
    }
    metrics.spikes_last_tick = spikes_now;
    metrics.mean_voltage = neurons.n > 0 ? float(voltage_sum / double(neurons.n)) : -65.0f;
    metrics.max_rate_hz = vmax;
    metrics.mean_rate_hz = neurons.n > 0 ? float(spikes_now) * 1000.0f / (float(neurons.n) * std::max(0.05f, dt)) : 0.0f;
}

void Brain::process_spikes(float dt) {
    (void)dt;
    if (metrics.spikes_last_tick > 0) {
        for (uint32_t id : active_ids) {
            if (neurons.spiked[id]) {
                uint32_t voxel = neurons.voxel[id];
                release_at(voxel, Chemical::Adenosine, 0.0060f);
            }
        }
    }
}

void Brain::update_plasticity(float dt) {
    float dt_s = dt * 0.001f * float(std::min(config.learn_ratio, 1.0e4));
    if (dt_s <= 0.0f) return;
    uint64_t slots = synapses.next_fresh;
    if (slots == 0) return;
    uint64_t stride = slots > 120000 ? (slots / 120000) : 1;
    for (uint64_t s = uint64_t(tick) % stride; s < slots; s += stride) {
        uint32_t slot = uint32_t(s);
        if (!synapses.active(slot) || !syn_is_plastic(synapses.flags[slot])) continue;
        uint32_t pre = synapses.pre[slot];
        uint32_t post = synapses.post[slot];
        float pre_rate = clampf(neurons.rate_lp[pre] / 50.0f, 0.0f, 1.2f);
        float post_rate = clampf(neurons.rate_lp[post] / 50.0f, 0.0f, 1.2f);
        float da_l = local_chem(post, Chemical::Dopamine);
        float ach_l = local_chem(post, Chemical::Acetylcholine);
        if (config.ablate_dopamine) da_l = 0.0f;
        if (config.ablate_acetylcholine) ach_l = 0.0f;
        float gate = 1.0f;
        uint16_t astro_id = synapses.astro[slot];
        if (astro_id < glia.astrocytes.size()) gate = 0.5f + float(glia.astrocytes[astro_id].plasticity_gate) / 65535.0f;
        float lr = 0.00010f * (1.0f + clampf(da_l * 8.0f + ach_l * 5.0f, 0.0f, 8.0f));
        float cooper = pre_rate * post_rate;
        float erase = 0.10f * pre_rate * std::max(0.0f, 1.0f - post_rate);
        float dw = lr * dt_s * gate * (cooper - erase);
        float w = synapses.weight(slot);
        synapses.set_weight(slot, clampf(w + dw, 0.0f, 0.02f));
        float usage = half_to_float(synapses.usage[slot]);
        usage = clampf(usage * (1.0f - 0.03f * dt_s) + cooper * dt_s * 0.02f, 0.0f, 1.0f);
        synapses.usage[slot] = float_to_half(usage);
        float tp = half_to_float(synapses.trace_pre[slot]);
        float tq = half_to_float(synapses.trace_post[slot]);
        synapses.trace_pre[slot] = float_to_half(clampf(tp * 0.99f + pre_rate * 0.01f, 0.0f, 5.0f));
        synapses.trace_post[slot] = float_to_half(clampf(tq * 0.99f + post_rate * 0.01f, 0.0f, 5.0f));
    }
}

void Brain::update_glia(float dt) {
    (void)dt;
    ++glia.astro_updates;
    uint32_t astro_count = uint32_t(glia.astrocytes.size());
    if (astro_count > 0) {
        uint32_t step = std::max(1u, astro_count / 4096u);
        for (uint32_t i = uint32_t(tick % step); i < astro_count; i += step) {
            auto& a = glia.astrocytes[i];
            float local_a = chemistry.get(a.voxel, int(Chemical::Acetylcholine));
            float local_ne = chemistry.get(a.voxel, int(Chemical::Norepinephrine));
            float ca = half_to_float(a.ca);
            float target = clampf((local_a + local_ne) * 0.02f + neurons.ca_conc[a.neuron_anchor] * 0.04f, 0.0f, 1.0f);
            ca += (target - ca) * 0.02f;
            a.ca = float_to_half(ca);
            float gate = clampf(0.55f + ca * 0.7f, 0.3f, 1.5f);
            a.plasticity_gate = uint16_t(clampf(gate / 1.5f, 0.0f, 1.0f) * 65535.0f);
            if (a.synapse_anchor < synapses.next_fresh && synapses.active(a.synapse_anchor)) {
                float w = synapses.weight(a.synapse_anchor);
                synapses.set_weight(a.synapse_anchor, w * (1.0f - 0.0001f * ca));
            }
        }
    }
    uint32_t oligo_count = uint32_t(glia.oligodendrocytes.size());
    if (oligo_count > 0 && tick % 20 == 0) {
        uint32_t step = std::max(1u, oligo_count / 4096u);
        for (uint32_t i = uint32_t(tick % step); i < oligo_count; i += step) {
            auto& o = glia.oligodendrocytes[i];
            float rate = neurons.rate_lp[o.neuron];
            float current = neurons.myelin[o.neuron];
            float target = clampf(rate / 35.0f, 0.0f, 1.0f);
            current += (target - current) * 0.002f;
            neurons.myelin[o.neuron] = current;
            uint16_t d = uint16_t(std::max(1.0f, float(neurons.init_delay_ticks[o.neuron]) * (1.0f - 0.88f * current)));
            neurons.axon_delay_ticks[o.neuron] = d;
            o.myelin = float_to_half(current);
            o.fire_rate = float_to_half(rate / 80.0f);
            ++glia.myelin_updates;
        }
    }
    uint32_t micro_count = uint32_t(glia.microglia.size());
    if (micro_count > 0 && tick % 80 == 0) {
        uint32_t budget = std::min(4096u, micro_count);
        uint32_t step = std::max(1u, micro_count / budget);
        for (uint32_t i = uint32_t(tick % step); i < micro_count; i += step) {
            auto& m = glia.microglia[i];
            uint32_t id = m.neuron;
            uint32_t s = neurons.in_head[id];
            uint32_t examined = 0;
            while (s != kNoIndex && examined++ < 12) {
                uint32_t next = synapses.next_in[s];
                if (synapses.active(s) && !syn_is_innate(synapses.flags[s])) {
                    float u = half_to_float(synapses.usage[s]);
                    if (u < 0.004f && synapses.remove(neurons, s, epoch, true)) {
                        ++glia.prune_count;
                        ++metrics.structural_removes;
                    }
                }
                s = next;
            }
            m.synapse_cursor = s;
            ++m.last_prune_tick;
        }
    }
}

void Brain::update_neurogenesis(float dt) {
    (void)dt;
    if (sleeping() || time_ms - last_growth_ms < 1000.0) return;
    last_growth_ms = time_ms;
    if (neurons.n >= neurons.cap || synapses.active_count >= synapses.capacity) return;
    uint32_t id = uint32_t(neurons.n++);
    NeuronTypeSpec spec{CellClass::HippGranule, Region::Hippocampus, 0, u8(GroupId::DgCore), true, true, 1};
    Rng rng(config.seed ^ uint64_t(id) ^ tick);
    assign_neuron(id, spec, rng);
    neurons.flags[id] |= NF_Newborn;
    neurons.newborn[id] = 1;
    newborn_ids.push_back(id);
    ++metrics.newborn_count;
    for (int k = 0; k < 2; ++k) {
        uint32_t target = groups[group_index(GroupId::Ca3Core)].empty() ? kNoIndex : groups[group_index(GroupId::Ca3Core)][rng.below(uint32_t(groups[group_index(GroupId::Ca3Core)].size()))];
        if (target != kNoIndex) add_connection(id, target, SynKind::Ampa, BASAL, 0.005f + 0.015f * rng.uniform(), 0.01f, 3, true, false);
    }
    ++metrics.structural_adds;
}

void Brain::update_sleep(float dt) {
    (void)dt;
    float burden = adenosine_burden();
    metrics.adeno_burden = burden;
    if (!sleeping() && burden > 0.016f && time_ms > 500.0) {
        set_sleeping(true);
        sleep_started_ms = time_ms;
        ++metrics.sleep_transitions;
        run_replay(float(config.chem_dt_ms));
    } else if (sleeping()) {
        double dur = time_ms - sleep_started_ms;
        if (dur > 2500.0 && (burden < 0.005f || metrics.hunger > 0.82f || metrics.pain > 0.8f)) {
            set_sleeping(false);
            sleep_started_ms = -1.0;
            ++metrics.wake_transitions;
        }
    }
    if (sleeping()) ++metrics.sleep_ticks;
    else ++metrics.awake_ticks;
    metrics.fatigue = clampf(burden / 0.14f, 0.0f, 1.0f);
}

void Brain::set_sleeping(bool value) {
    if (metrics.sleeping == value) return;
    metrics.sleeping = value;
    arena.asleep_pose = value;
    if (value) {
        sleep_fade = 1.0f;
        wake_fade = 0.0f;
    } else {
        sleep_fade = 0.0f;
        wake_fade = 1.0f;
    }
}

bool Brain::sleeping() const { return metrics.sleeping; }

void Brain::run_replay(float dt) {
    (void)dt;
    if (newborn_ids.empty()) return;
    for (uint32_t id : newborn_ids) {
        if (id >= uint32_t(neurons.n)) continue;
        uint32_t s = neurons.out_head[id];
        uint32_t cnt = 0;
        while (s != kNoIndex && cnt++ < 8) {
            if (synapses.active(s)) {
                uint32_t t = synapses.post[s];
                size_t k = neurons.c4(int(t), BASAL);
                neurons.g_ampa[k] += synapses.weight(s) * 0.1f;
                ++metrics.replay_events;
            }
            s = synapses.next_out[s];
        }
    }
}

MotorCommand Brain::decode_motor() const {
    MotorCommand m;
    m.forward = read_group(GroupId::MotorForward);
    m.backward = read_group(GroupId::MotorBackward);
    m.turn_left = read_group(GroupId::MotorTurnLeft);
    m.turn_right = read_group(GroupId::MotorTurnRight);
    m.gaze_left = read_group(GroupId::MotorGazeLeft);
    m.gaze_right = read_group(GroupId::MotorGazeRight);
    m.push = read_group(GroupId::MotorPush);
    m.vocal_pitch = read_group(GroupId::MotorVocalPitch);
    m.vocal_res = read_group(GroupId::MotorVocalRes);
    m.vocal_amp = read_group(GroupId::MotorVocalAmp);
    return m;
}

void Brain::update_motor_output(float dt) {
    (void)dt;
    if (sleeping()) {
        arena.step({}, dt_ms);
        return;
    }
    MotorCommand m = decode_motor();
    float forage_l = arena.sensors.olf_l;
    float forage_r = arena.sensors.olf_r;
    float hunger = metrics.hunger;
    float food_bias = clampf((forage_l + forage_r) * hunger * 0.08f, 0.0f, 0.12f);
    m.forward = clampf(m.forward + food_bias + arena.sensors.tact[0] * 0.05f, 0.0f, 1.0f);
    m.backward = clampf(m.backward + arena.sensors.pain * 0.15f, 0.0f, 1.0f);
    m.turn_left = clampf(m.turn_left, 0.0f, 1.0f);
    m.turn_right = clampf(m.turn_right, 0.0f, 1.0f);
    m.gaze_left = clampf(m.gaze_left, 0.0f, 1.0f);
    m.gaze_right = clampf(m.gaze_right, 0.0f, 1.0f);
    m.push = clampf(m.push, 0.0f, 1.0f);
    if (m.vocal_amp < 0.04f && group_activity(GroupId::CpgBabble) > 0.30f) {
        m.vocal_amp = clampf(group_activity(GroupId::CpgBabble) * 0.45f, 0.0f, 0.5f);
        m.vocal_pitch = clampf(m.vocal_pitch + 0.25f, 0.05f, 0.95f);
        m.vocal_res = clampf(m.vocal_res + 0.20f, 0.05f, 0.95f);
    }
    arena.step(m, dt_ms);
}

void Brain::apply_arena_events() {
    for (const ArenaEvent& ev : arena.events) {
        if (ev.type == ArenaEvent::FoodEaten) {
            float expected = metrics.hunger * 0.18f;
            float rpe = ev.value - expected;
            metrics.prediction_error = 0.9f * metrics.prediction_error + 0.1f * std::fabs(rpe);
            float da_amt = clampf(rpe * 0.55f, 0.05f, 0.75f);
            if (!config.ablate_dopamine) {
                for (uint32_t id : groups[group_index(GroupId::VtaDa)]) release_at(neurons.voxel[id], Chemical::Dopamine, da_amt);
            }
            if (!config.ablate_acetylcholine) {
                for (uint32_t id : groups[group_index(GroupId::BasalForebrainAch)]) release_at(neurons.voxel[id], Chemical::Acetylcholine, 0.45f);
            }
            inject_group(GroupId::AmygdalaPos, 0.30f);
            encode_food_memory(ev.x, ev.y);
        } else if (ev.type == ArenaEvent::Pain) {
            for (uint32_t id : groups[group_index(GroupId::LocusCoeruleus)]) release_at(neurons.voxel[id], Chemical::Norepinephrine, clampf(ev.value * 0.8f, 0.02f, 0.4f));
            for (uint32_t id : groups[group_index(GroupId::Hpa)]) release_at(neurons.voxel[id], Chemical::Cortisol, clampf(ev.value * 0.5f, 0.01f, 0.3f));
            inject_group(GroupId::AmygdalaNeg, clampf(ev.value * 0.6f, 0.0f, 0.4f));
        } else if (ev.type == ArenaEvent::SoundOnset) {
            if (!config.ablate_acetylcholine) {
                for (uint32_t id : groups[group_index(GroupId::BasalForebrainAch)]) release_at(neurons.voxel[id], Chemical::Acetylcholine, 0.22f);
            }
        } else if (ev.type == ArenaEvent::ButtonPressed) {
            inject_group(GroupId::PredExpect, 0.25f);
        } else if (ev.type == ArenaEvent::FoodDispensed) {
            inject_group(GroupId::PredExpect, 0.18f);
        }
    }
    arena.clear_events();
}

void Brain::step(float dt) { step_ms(dt); }

void Brain::step_ms(float dt) {
    if (!initialized) throw std::runtime_error("brain is not initialized");
    if (!(dt > 0.0f && dt <= 10.0f)) throw std::runtime_error("step interval must be in (0, 10] ms");
    dt_ms = dt;
    ++tick;
    time_ms += double(dt);
    if (using_cuda) {
        if (!cuda_step(*this, dt)) throw std::runtime_error("CUDA step failed");
        return;
    }
    if ((tick & 1u) == 0u) arena.update_senses();
    std::fill(neurons.i_ext.begin(), neurons.i_ext.end(), 0.0f);
    update_sensory_drive();
    update_internal_drives(dt);
    run_homeostatic_drive(dt);
    update_spatial_circuits(dt);
    update_action_circuits(dt);
    update_event_driven_synapses(dt);
    integrate_neurons(dt);
    process_spikes(dt);
    apply_arena_events();
    update_neuromodulators(dt);
    if ((tick % 20u) == 0u) update_plasticity(dt * 20.0f);
    if ((tick % 5u) == 0u) update_striatal_learning(dt * 5.0f);
    update_glia(dt);
    update_sleep(dt);
    update_neurogenesis(dt);
    update_motor_output(dt);
    if (tick % 100 == 0) ++epoch;
    metrics.time_ms = time_ms;
    metrics.hunger = clampf(1.0f - arena.energy, 0.0f, 1.0f);
    metrics.pain = clampf(1.0f - arena.integrity, 0.0f, 1.0f);
    metrics.adeno_burden = adenosine_burden();
    metrics.fatigue = clampf(metrics.adeno_burden / 0.018f, 0.0f, 1.0f);
}

void Brain::run_scenario_hook(float dt) { (void)dt; }

}
