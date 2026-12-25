#include "biobrain/human.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bio {

namespace {

float sensory_drive(const SensorFrame& s, int ch) {
    float sum = 0.0f;
    switch (ch) {
        case 0:
            for (float v : s.vis_on) sum += v;
            return sum / float(SensorFrame::kRays);
        case 1:
            for (float v : s.vis_off) sum += v;
            return sum / float(SensorFrame::kRays);
        case 2:
            for (float v : s.vis_rg) sum += std::max(0.0f, v);
            return sum / float(SensorFrame::kRays);
        case 3:
            for (float v : s.vis_by) sum += std::max(0.0f, v);
            return sum / float(SensorFrame::kRays);
        case 4:
            for (float v : s.audio_band) sum += v;
            return sum / float(SensorFrame::kBands);
        case 5:
            for (float v : s.audio_band) sum += v;
            return sum / float(SensorFrame::kBands) * std::fabs(s.audio_azimuth);
        case 6:
            return s.olf_l;
        case 7:
            return s.olf_r;
        case 8:
            for (float v : s.tact) sum += v;
            return clampf(sum, 0.0f, 1.5f);
        case 9:
            for (float v : s.prop) sum += std::fabs(v);
            return sum * 0.25f;
        default:
            return 0.0f;
    }
}

uint32_t field_blocks(uint64_t n) {
    uint64_t b = (n + hb::kBlockThreads - 1) / hb::kBlockThreads;
    if (b < 1) b = 1;
    if (b > hb::kMaxBlocks) b = hb::kMaxBlocks;
    return uint32_t(b);
}

}

void HumanBrain::step(float dt_ms) {
    if (!initialized) throw std::runtime_error("human brain is not initialized");
    if (!(dt_ms > 0.0f && dt_ms <= 10.0f)) throw std::runtime_error("step interval must be in (0, 10] ms");
    ++tick;
    time_ms += double(dt_ms);
    metrics.ticks = tick;
    metrics.spikes_cold_tick = 0.0;
    metrics.spikes_warm_tick = 0.0;
    metrics.spikes_hot_tick = 0.0;
    if (!external_body && (tick & 1u) == 0u) arena.update_senses();
    deliver_warm();
    deliver_hot();
    step_warm(dt_ms);
    step_hot(dt_ms);
    learn_accum += double(dt_ms);
    if (learn_accum + 1.0e-9 >= config.learn_every_ms) {
        learn_accum -= config.learn_every_ms;
        if (learn_accum < 0.0) learn_accum = 0.0;
        launch_learning();
    }
    mf_accum += double(dt_ms);
    bool due = mf_accum + 1.0e-9 >= config.mf_dt_ms;
    float dtf = 0.0f;
    if (due) {
        dtf = float(mf_accum);
        mf_accum = 0.0;
        launch_field(dtf);
    }
    if (time_ms + 1.0e-9 >= next_promote_ms) {
        promote_blocks();
        next_promote_ms += config.promote_every_ms;
        if (next_promote_ms <= time_ms) next_promote_ms = time_ms + config.promote_every_ms;
    }
    sync_tick();
    if (due) finish_field(dtf);
    MotorCommand mc = decode_motor();
    if (sleeping) {
        mc = MotorCommand{};
    } else {
        float hunger = float(metrics.hunger);
        float food_bias = clampf((arena.sensors.olf_l + arena.sensors.olf_r) * hunger * 0.08f, 0.0f, 0.12f);
        mc.forward = clampf(mc.forward + food_bias + arena.sensors.tact[0] * 0.05f, 0.0f, 1.0f);
        mc.backward = clampf(mc.backward + arena.sensors.pain * 0.15f, 0.0f, 1.0f);
    }
    if (!external_body) arena.step(mc, dt_ms);
    metrics.time_ms = time_ms;
    metrics.food_eaten = uint64_t(arena.stats.food_eaten);
    metrics.hunger = clampd(1.0 - double(arena.energy), 0.0, 1.0);
    metrics.pain = clampd(1.0 - double(arena.integrity), 0.0, 1.0);
    metrics.sleeping = sleeping;
}

void HumanBrain::build_thal_drive() {
    const uint32_t tr = uint32_t(Region::Thalamus);
    const uint32_t tc = reg_mod_cnt[tr];
    if (tc == 0) return;
    if (thal_drive.size() != tc) thal_drive.assign(tc, 0.0f);
    else std::fill(thal_drive.begin(), thal_drive.end(), 0.0f);
    const SensorFrame& sf = arena.sensors;
    const float sleep_scale = sleeping ? 0.3f : 1.0f;
    for (int ch = 0; ch < 10; ++ch) {
        const float raw = sensory_drive(sf, ch);
        sens_vec[size_t(ch)] = clampf(raw, 0.0f, 1.5f);
        float drive = clampf(raw * 0.62f, 0.0f, 0.60f);
        float amp = drive * 26.0f * sleep_scale;
        if (amp <= 0.0f) continue;
        uint32_t s0 = uint32_t((uint64_t(ch) * tc) / 10u);
        uint32_t s1 = uint32_t((uint64_t(ch + 1) * tc) / 10u);
        if (s1 <= s0) {
            s0 = uint32_t(ch) % tc;
            s1 = s0 + 1;
        }
        for (uint32_t i = s0; i < s1; ++i) thal_drive[i] += amp;
    }
    if (!visual_thal_vec.empty() && visual_salience > 0.0f) {
        const size_t vn = visual_thal_vec.size();
        const uint32_t v_end = std::max<uint32_t>(1u, tc / 3u);
        for (uint32_t i = 0; i < v_end; ++i) {
            const float fv = clampf(visual_thal_vec[size_t(i) % vn], 0.0f, 1.5f);
            thal_drive[i] += fv * 14.0f * visual_salience * sleep_scale;
        }
        visual_salience *= 0.92f;
    }
    if (ws_feedback_rounds > 0 && ws_target_region >= 0 && ws_target_region < int(kRegionCount)) {
        const float boost = clampf(ws_feedback_gain, 0.0f, 1.5f) * sleep_scale;
        const uint32_t slice0 = uint32_t((uint64_t(ws_target_region) * tc) / uint64_t(kRegionCount));
        const uint32_t slice1 = std::max(slice0 + 1u, uint32_t((uint64_t(ws_target_region + 1) * tc) / uint64_t(kRegionCount)));
        for (uint32_t i = slice0; i < std::min(slice1, tc); ++i) thal_drive[i] += 10.0f * boost;
        const uint32_t r0 = reg_mod_off[size_t(ws_target_region)];
        const uint32_t rc = reg_mod_cnt[size_t(ws_target_region)];
        const uint32_t step = std::max<uint32_t>(1u, rc / 256u);
        for (uint32_t m = r0; m < r0 + rc; m += step) mod_sal[m] = std::min(5.0f, mod_sal[m] + 0.35f * boost);
        if (use_gpu) gpu->upload_one(mod_sal.data());
        ws_feedback_gain *= 0.72f;
        --ws_feedback_rounds;
        ++metrics.thalamocortical_feedbacks;
    }
    sa.hypo = float(1.5 + 8.0 * metrics.curiosity + 6.0 * metrics.hunger + 6.0 * metrics.pain + 4.0 * exploration);
    sa.stem = float(1.2 + 4.0 * metrics.hunger + 3.0 * metrics.pain + 8.0 * exploration);
    if (use_gpu) gpu->upload_one(thal_drive.data());
}

void HumanBrain::set_visual_features(const std::vector<float>& feats, float salience) {
    visual_thal_vec = feats;
    visual_salience = clampf(salience, 0.0f, 2.0f);
}

void HumanBrain::apply_workspace_feedback(Region target_region, float gain, int rounds) {
    ws_target_region = int(target_region);
    ws_feedback_gain = clampf(gain, 0.0f, 1.5f);
    ws_feedback_rounds = std::max(1, std::min(6, rounds));
}

void HumanBrain::apply_global_credit(double reward) {
    const double r = clampd(reward, -1.0, 1.0);
    const double td = r - credit_value_ema;
    credit_value_ema = 0.92 * credit_value_ema + 0.08 * r;
    metrics.credit_td_error_ema = 0.90 * metrics.credit_td_error_ema + 0.10 * std::fabs(td);
    const float lr_w = 0.015f;
    const float lr_h = 0.025f;
    const uint32_t M = modules;
    const uint32_t wf = plan.warm_fanout;
    const uint32_t D = plan.degree;
    double atp_sum = 0.0, creb_hi = 0.0, my_sum = 0.0;
    uint32_t sampled = 0;
    const uint32_t m_step = std::max<uint32_t>(1u, M / 2048u);
    for (uint32_t m = uint32_t(tick % m_step); m < M; m += m_step) {
        const float sal = m < mod_sal.size() ? clampf(mod_sal[m], 0.05f, 2.5f) : 0.25f;
        const float fa = fa_proj[mod_region[m] % kRegionCount];
        // All 6 neuromodulators reshape local cellular & synaptic dynamics
        const auto& ch = mod_chem[m];
        const float da = clampf(ch[uint32_t(Chemical::Dopamine)], 0.0f, 1.0f);
        const float ach = clampf(ch[uint32_t(Chemical::Acetylcholine)], 0.0f, 1.0f);
        const float ne = clampf(ch[uint32_t(Chemical::Norepinephrine)], 0.0f, 1.0f);
        const float sht = clampf(ch[uint32_t(Chemical::Serotonin)], 0.0f, 1.0f);
        const float cort = clampf(ch[uint32_t(Chemical::Cortisol)], 0.0f, 1.0f);
        const float adeno_m = clampf(ch[uint32_t(Chemical::Adenosine)], 0.0f, 1.0f);

        // Astrocyte ATP energy, intracellular Ca2+/CREB gene cascade, microglial pruning pressure
        float& atp = mod_astro_atp[m];
        float& creb = mod_creb[m];
        float& mg = mod_microglia[m];
        const float metabolic_use = 0.025f * sal * (1.0f + 0.4f * ne);
        const float metabolic_rec = sleeping ? 0.06f : (0.02f * (1.0f - 0.5f * adeno_m));
        atp = clampf(atp - metabolic_use + metabolic_rec, 0.15f, 1.0f);
        creb = clampf(creb * 0.94f + 0.08f * sal * (0.4f + 0.4f * ach + 0.4f * da) * (1.0f - 0.4f * cort), 0.0f, 1.0f);
        mg = clampf(mg * 0.95f + 0.05f * (0.25f + 0.55f * cort + (sleeping ? 0.35f : 0.0f)) * (1.0f - 0.35f * sht), 0.05f, 1.0f);

        atp_sum += double(atp);
        if (creb > 0.35f) creb_hi += 1.0;
        ++sampled;

        // Multi-neuromodulator plasticity gate (DA + ACh + NE, damped by adenosine & low ATP)
        const float mod_gate = atp * (0.5f + 0.6f * da + 0.4f * ach + 0.3f * ne) * (1.0f - 0.35f * adeno_m);
        if (!warm_syn_w.empty() && wf > 0 && std::fabs(td) >= 1e-4) {
            const float dw = lr_w * float(td) * fa * sal * mod_gate;
            for (uint32_t k = 0; k < wf; ++k) {
                float& w = warm_syn_w[size_t(m) * wf + k];
                w = clampf(w + dw, 0.25f, 2.5f);
            }
        }
        // Activity-dependent myelination + microglial pruning & CREB-gated dendritic spine rewiring
        if (!couple_myelin.empty() && !couple_w.empty() && D > 0) {
            for (uint32_t d = 0; d < D; ++d) {
                const size_t idx = size_t(m) * D + d;
                float& my = couple_myelin[idx];
                float& cw = couple_w[idx];
                const float active_drive = sal * std::fabs(cw);
                my = clampf(my + (active_drive > 0.22f ? 0.012f * creb : -0.004f * mg), 0.25f, 2.0f);
                my_sum += double(my);
                if (std::fabs(td) >= 1e-4) {
                    const float eff_lr = 0.004f * mod_gate * (0.7f + 0.3f * my);
                    cw = clampf(cw + eff_lr * float(td) * fa, -2.5f, 2.5f);
                }
                const float prune_thresh = 0.06f * (1.0f + 0.5f * mg - 0.3f * sht);
                if (std::fabs(cw) < prune_thresh && mg > 0.35f) {
                    ++metrics.microglia_prunes;
                    if (creb > 0.35f) {
                        const uint32_t r_id = mod_region[m];
                        const uint32_t r0 = reg_mod_off[r_id];
                        const uint32_t rc = std::max<uint32_t>(1u, reg_mod_cnt[r_id]);
                        const uint32_t new_src = r0 + uint32_t(hash_u64(tick ^ uint64_t(idx) * 0x9E3779B97F4A7C15ull) % rc);
                        couple_src[idx] = int32_t(new_src);
                        cw = (cw >= 0.0f ? 0.22f : -0.22f);
                        my = 0.5f;
                        ++metrics.structural_rewires;
                    }
                }
            }
        }
    }
    if (sampled > 0) {
        metrics.astro_atp_mean = atp_sum / double(sampled);
        metrics.creb_active_frac = creb_hi / double(sampled);
        if (D > 0) metrics.myelin_mean = my_sum / double(sampled * D);
    }
    const uint32_t hf = plan.hot_fanout;
    if (!hot_syn_w.empty() && hf > 0 && active_hot > 0 && std::fabs(td) >= 1e-4) {
        const uint32_t h_step = std::max<uint32_t>(1u, active_hot / 4096u);
        for (uint32_t i = uint32_t(tick % h_step); i < active_hot; i += h_step) {
            const uint32_t p = h_pop[i];
            if (p == kNoIndex32) continue;
            const uint32_t m = p / kTypeCount;
            const float fa = fa_proj[mod_region[m] % kRegionCount];
            const float atp = m < mod_astro_atp.size() ? mod_astro_atp[m] : 1.0f;
            const float creb = m < mod_creb.size() ? mod_creb[m] : 0.2f;
            const float elig = h_dep[i] * atp * (0.6f + 0.8f * creb);
            const float dw = lr_h * float(td) * fa * elig;
            for (uint32_t k = 0; k < hf; ++k) {
                float& w = hot_syn_w[size_t(i) * hf + k];
                w = clampf(w + dw, 0.25f, 2.5f);
            }
        }
    }
    if (use_gpu) {
        if (!warm_syn_w.empty()) gpu->upload_one(warm_syn_w.data());
        if (!hot_syn_w.empty()) gpu->upload_one(hot_syn_w.data());
    }
    ++metrics.global_credit_updates;
}

void HumanBrain::process_arena_events() {
    if (arena.events.empty()) return;
    const uint8_t br = uint8_t(Region::Brainstem);
    auto release = [&](uint8_t region, uint32_t chem, float amount) {
        const uint32_t r0 = reg_mod_off[region];
        const uint32_t rc = reg_mod_cnt[region];
        if (rc) api->chem_release(k_chem, r0, rc, chem, amount);
    };
    for (const ArenaEvent& ev : arena.events) {
        if (ev.type == ArenaEvent::FoodEaten) {
            float expected = float(metrics.hunger) * 0.18f;
            float rpe = ev.value - expected;
            float da_amt = clampf(rpe * 0.55f, 0.05f, 0.75f);
            if (!config.ablate_dopamine) release(br, uint32_t(Chemical::Dopamine), da_amt);
            if (!config.ablate_acetylcholine) release(br, uint32_t(Chemical::Acetylcholine), 0.45f);
            ++metrics.food_eaten;
        } else if (ev.type == ArenaEvent::Pain) {
            release(br, uint32_t(Chemical::Norepinephrine), clampf(ev.value * 0.8f, 0.02f, 0.4f));
            release(uint8_t(Region::AmygdalaHypothalamus), uint32_t(Chemical::Cortisol), clampf(ev.value * 0.5f, 0.01f, 0.3f));
        } else if (ev.type == ArenaEvent::SoundOnset) {
            if (!config.ablate_acetylcholine) release(br, uint32_t(Chemical::Acetylcholine), 0.22f);
        }
    }
    arena.clear_events();
}

void HumanBrain::sync_tick() {
    if (use_gpu) {
        gpu->fetch_sync();
        const int e = gpu->take_error();
        if (e != 0) throw std::runtime_error("tiered CUDA fetch error " + std::to_string(e));
    }
    const uint32_t ws = w_ctr[0];
    const uint32_t hs = h_ctr[0];
    metrics.spikes_warm_tick = double(ws);
    metrics.spikes_hot_tick = double(hs);
    metrics.spikes_warm += double(ws);
    metrics.spikes_hot += double(hs);
    const uint64_t wc = std::min<uint64_t>(ws, plan.warm_spike_cap);
    const uint64_t hc = std::min<uint64_t>(hs, plan.hot_spike_cap);
    metrics.warm_events += double(wc) * double(plan.warm_fanout);
    metrics.hot_events += double(hc) * double(plan.hot_fanout);
    metrics.events_dropped += double(w_ctr[1]) + double(h_ctr[1]);
    if (!l_ctr.empty()) {
        metrics.learned_synapses += l_ctr[0];
        metrics.reinforced += l_ctr[1];
        metrics.ltd_events += l_ctr[2];
        metrics.pruned += l_ctr[3];
        metrics.consolidated += l_ctr[4];
        api->clear_u32(k_l_ctr, 8);
    }
    if (!e_ctr.empty()) {
        metrics.rewires += e_ctr[0];
        metrics.edge_updates += uint64_t(e_ctr[1]) + uint64_t(e_ctr[2]);
        api->clear_u32(k_e_ctr, 8);
    }
}

void HumanBrain::launch_learning() {
    if (modules == 0) return;
    const double ratio = config.learn_ratio;
    const double dtl = config.learn_every_ms;
    const float da = clampf(float((0.15 + metrics.dopamine + 0.5 * metrics.acetylcholine + 0.4 * metrics.learning_drive) *
                                  (1.0 - 0.3 * std::min(metrics.cortisol, 1.0))), 0.1f, 2.5f);
    const float wref = 1.0f / float(plan.degree);
    auto decay = [&](double tau_ms) { return float(std::exp(-dtl * ratio / tau_ms)); };
    auto capture = [&](double rate) { return 1.0f - float(std::exp(-rate * ratio * dtl / 1000.0)); };
    api->mod_act(de);
    api->learn_edges(de, float(dtl), da, capture(2.0), 0.12f * wref, 2.4f * wref, decay(500.0));
    api->scale_rows(de);
    const float prob = 1.0e-5f * float(1.0 + std::log2(1.0 + ratio));
    api->rewire_edges(de, tick, prob, 0.8f * wref, 0.18f * wref);
    api->hot_consolidate(dg, decay(4000.0), capture(1.0), sleeping ? 1 : 0, 6.0f, 40.0f, 90.0f, 0.25f);
}

void HumanBrain::launch_field(float dt_ms) {
    ++metrics.field_steps;
    process_arena_events();
    build_thal_drive();
    const uint32_t blocks_p = field_blocks(populations);
    const uint32_t blocks_m = field_blocks(modules);
    const float gain_f = float(mod_gain) * (sleeping ? 0.6f : 1.0f);
    const float inh_f = float(inh_gain);
    api->field_sensory(df, sa);
    api->clear_f32(k_part, hb::kMaxBlocks * hb::kPartialStride);
    api->field_src(df, dt_ms, k_part);
    api->field_proj(df);
    api->field_mpr(df, dt_ms, gain_f, inh_f, uint32_t(tick), k_part);
    api->field_salience(df);
    api->clear_f32(k_cpart, hb::kMaxBlocks * hb::kPartialStride);
    api->chem_step(dc, dt_ms, config.ablate_dopamine ? 1 : 0, config.ablate_acetylcholine ? 1 : 0, k_cpart);
    api->motor_decode(df);
    api->stats_reduce(k_part, blocks_p, k_stats, hb::kStats, hb::kStatRateMax);
    api->stats_reduce(k_cpart, blocks_m, k_chem_stats, hb::kChemStats, hb::kNoIndex);
}

void HumanBrain::finish_field(float dt_ms) {
    const double dt_s = double(dt_ms) * 0.001;
    const double rate_c_sum = double(stats_buf[hb::kStatRateCold]);
    const double cold_n_total = double(stats_buf[hb::kStatColdN]);
    const double rate_w_sum = double(stats_buf[hb::kStatRateWarm]);
    const double warm_n_total = double(stats_buf[hb::kStatWarmN]);
    const double rate_h_sum = double(stats_buf[hb::kStatRateHot]);
    const double hot_n_total = double(stats_buf[hb::kStatHotN]);
    const double spikes_c = double(stats_buf[hb::kStatSpikesCold]);
    const double rate_max = double(stats_buf[hb::kStatRateMax]);
    float pe = 0.0f;
    for (int ch = 0; ch < 10; ++ch) {
        pe += std::fabs(sens_vec[size_t(ch)] - pred_vec[size_t(ch)]);
    }
    pe /= 10.0f;
    for (int ch = 0; ch < 10; ++ch) {
        pred_vec[size_t(ch)] += 0.1f * (sens_vec[size_t(ch)] - pred_vec[size_t(ch)]);
    }
    novelty = 0.9 * novelty + 0.1 * double(pe);
    prediction_error = double(pe);
    metrics.prediction_error = prediction_error;
    metrics.novelty = novelty;
    metrics.curiosity = clampf(0.28f + 0.8f * float(novelty) + 0.3f * float(metrics.hunger), 0.0f, 1.0f);
    exploration = clampd(0.25 - 1.5 * novelty, 0.0, 0.25);
    learning_drive = clampd(0.30 + 0.70 * metrics.curiosity + 0.35 * novelty, 0.25, 1.0);
    metrics.learning_drive = learning_drive;
    metrics.learn_equiv_s = time_ms * 0.001 * config.learn_ratio;
    if (!config.ablate_dopamine) {
        const uint32_t bsr = uint32_t(Region::Brainstem);
        if (reg_mod_cnt[bsr] > 0) {
            api->chem_release(k_chem, reg_mod_off[bsr], reg_mod_cnt[bsr], uint32_t(Chemical::Dopamine),
                              float(0.03 * learning_drive * dt_s));
        }
    }
    const double N = double(std::max<uint64_t>(1, config.neurons));
    const double mean_r = (rate_c_sum + rate_w_sum + rate_h_sum) / N;
    metrics.rate_hz = mean_r;
    metrics.rate_max = rate_max;
    metrics.rate_cold = cold_n_total > 0.0 ? rate_c_sum / cold_n_total : 0.0;
    metrics.rate_warm = warm_n_total > 0.0 ? rate_w_sum / warm_n_total : 0.0;
    metrics.rate_hot = hot_n_total > 0.0 ? rate_h_sum / hot_n_total : 0.0;
    metrics.spikes_cold += spikes_c;
    metrics.spikes_cold_tick += spikes_c;
    const double k = clampd((mean_r - 3.0) / 3.0, -3.0, 3.0);
    inh_gain = clampd(inh_gain * std::exp(k * dt_s * 1.5), 0.1, 10.0);
    if (warm_n_total > 0.0) {
        const double kw = clampd((metrics.rate_warm - 3.0) / 3.0, -3.0, 3.0);
        warm_drive_gain = clampd(warm_drive_gain * std::exp(-kw * dt_s * 2.5), 0.05, 3.0);
        warm_syn_gain = clampd(warm_syn_gain * std::exp(-kw * dt_s * 0.8), 0.05, 3.0);
    }
    if (hot_n_total > 0.0) {
        const double kh = clampd((metrics.rate_hot - 3.0) / 3.0, -3.0, 3.0);
        hot_drive_gain = clampd(hot_drive_gain * std::exp(-kh * dt_s * 2.5), 0.05, 3.0);
        hot_syn_gain = clampd(hot_syn_gain * std::exp(-kh * dt_s * 0.8), 0.05, 3.0);
    }
    const uint32_t bsc = std::max(1u, reg_mod_cnt[uint32_t(Region::Brainstem)]);
    const uint32_t amc = std::max(1u, reg_mod_cnt[uint32_t(Region::AmygdalaHypothalamus)]);
    metrics.dopamine = double(chem_stats[0]) / double(bsc);
    metrics.acetylcholine = double(chem_stats[1]) / double(bsc);
    metrics.norepinephrine = double(chem_stats[2]) / double(bsc);
    metrics.serotonin = double(chem_stats[3]) / double(bsc);
    metrics.cortisol = double(chem_stats[4]) / double(amc);
    metrics.adenosine = adeno;
    const double g = 1.0 + 0.35 * std::min(metrics.dopamine, 2.0) + 0.15 * std::min(metrics.acetylcholine, 2.0) -
                     0.25 * std::min(metrics.cortisol, 2.0);
    mod_gain = clampd(g, 0.5, 1.8);
    update_sleep(dt_ms);
    metrics.time_ms = time_ms;
}

void HumanBrain::inject_chem(uint32_t region, uint32_t chem, float amount) {
    if (region >= uint32_t(kRegionCount) || chem >= uint32_t(kChemCount)) return;
    const uint32_t r0 = reg_mod_off[region];
    const uint32_t rc = reg_mod_cnt[region];
    if (rc && amount != 0.0f) api->chem_release(k_chem, r0, rc, chem, amount);
}

void HumanBrain::update_sleep(float dt_ms) {
    double dt_s = double(dt_ms) * 0.001;
    if (external_body) {
        metrics.adenosine = adeno;
        metrics.fatigue = clampd(adeno / 0.8, 0.0, 1.0);
        metrics.sleeping = sleeping;
        return;
    }
    if (!sleeping) {
        adeno = clampd(adeno + metrics.rate_hz * dt_s * 4.0e-3, 0.0, 2.0);
        if (adeno > 0.8 && time_ms > 2000.0) {
            sleeping = true;
            sleep_start_ms = time_ms;
            arena.asleep_pose = true;
        }
    } else {
        adeno *= std::exp(-dt_s / 0.8);
        if (time_ms - sleep_start_ms > 500.0 && adeno < 0.2) {
            sleeping = false;
            arena.asleep_pose = false;
        }
    }
    metrics.adenosine = adeno;
    metrics.fatigue = clampd(adeno / 0.8, 0.0, 1.0);
    metrics.sleeping = sleeping;
}

MotorCommand HumanBrain::decode_motor() const {
    MotorCommand m;
    if (motor_out.size() < hb::kMotorCount) return m;
    m.forward = motor_out[0];
    m.backward = motor_out[1];
    m.turn_left = motor_out[2];
    m.turn_right = motor_out[3];
    m.gaze_left = motor_out[4];
    m.gaze_right = motor_out[5];
    m.push = motor_out[6];
    m.vocal_pitch = motor_out[7];
    m.vocal_res = motor_out[8];
    m.vocal_amp = motor_out[9];
    return m;
}

void HumanBrain::promote_blocks() {
    if (plan.hot_blocks < 4 || active_hot == 0) return;
    if (use_gpu) {
        gpu->fetch_one(mod_sal.data());
        const int e = gpu->take_error();
        if (e != 0) throw std::runtime_error("tiered CUDA salience fetch error " + std::to_string(e));
    }
    const uint32_t M = modules;
    const uint32_t T = kTypeCount;
    const uint32_t B = plan.hot_block;
    const uint32_t moves = std::min<uint32_t>(16u, std::max<uint32_t>(1u, uint32_t(plan.hot_blocks / 16u)));
    const uint32_t pinned_blocks = (plan.hot_blocks >= 16u) ? uint32_t(plan.hot_blocks / 4u) : 0u;
    for (uint32_t mv = 0; mv < moves; ++mv) {
        int64_t best = -1, src = -1;
        double best_score = -1.0e30, src_score = 1.0e30;
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t nb = mod_hot_off[m + 1] - mod_hot_off[m];
            const double s = double(mod_sal[m]);
            const double gs = s / (1.0 + double(nb));
            if (gs > best_score) { best_score = gs; best = m; }
            if (nb > 0) {
                const uint32_t cand_b = mod_hot_list[mod_hot_off[size_t(m) + 1] - 1];
                const bool is_hipp_last = (mod_region[m] == uint8_t(Region::Hippocampus) && nb <= 1);
                if (cand_b < pinned_blocks || is_hipp_last) continue;
                double engram_guard = 1.0;
                if (!use_gpu && config.learn_slots > 0 && !l_target.empty()) {
                    const size_t base = size_t(cand_b) * size_t(B) * size_t(config.learn_slots);
                    const size_t end = std::min(l_target.size(), base + size_t(B) * size_t(config.learn_slots));
                    uint32_t active_slots = 0;
                    for (size_t li = base; li < end; li += std::max<size_t>(1, config.learn_slots)) {
                        if (l_target[li] != kNoIndex32 && l_w[li] > 0.05f) ++active_slots;
                    }
                    if (active_slots > 0) engram_guard = 1.0 + 0.5 * double(active_slots);
                }
                const double ls = s * (1.0 + 0.05 * double(nb - 1)) * engram_guard;
                if (ls < src_score) { src_score = ls; src = m; }
            }
        }
        if (best < 0 || src < 0 || best == src) break;
        if (!(mod_sal[size_t(best)] > mod_sal[size_t(src)] * 1.15f + 0.05f)) break;
        const uint32_t b = mod_hot_list[mod_hot_off[size_t(src) + 1] - 1];
        const uint32_t oldp = block_pop[b];
        if (oldp == kNoIndex32) break;
        uint64_t tw[kTypeCount]{};
        uint64_t sum = 0;
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t p = uint32_t(best) * T + t;
            if (c_cnt[p] >= uint64_t(B) && hot_elig[t] > 0) {
                tw[t] = pop_total[p] * hot_elig[t];
                sum += tw[t];
            }
        }
        if (sum == 0) break;
        uint64_t x = hash_u64(tick + uint64_t(mv) * 1315423911ull + uint64_t(b) * 2654435761ull) % sum;
        uint32_t tsel = kNoIndex32;
        for (uint32_t t = 0; t < T; ++t) {
            if (x < tw[t]) { tsel = t; break; }
            x -= tw[t];
        }
        if (tsel == kNoIndex32) break;
        const uint32_t newp = uint32_t(best) * T + tsel;
        if (newp == oldp || c_cnt[newp] < uint64_t(B)) break;
        const uint64_t seed = hash_u64(tick + uint64_t(mv) * 1315423911ull + uint64_t(b) * 2654435761ull);
        api->move_block(dh, df, b, oldp, newp, seed);
        if (use_gpu) {
            hot_n[oldp] -= B;
            hot_n[newp] += B;
            c_cnt[oldp] += uint64_t(B);
            c_cnt[newp] -= uint64_t(B);
            block_pop[b] = newp;
            for (uint32_t j = 0; j < B; ++j) {
                const size_t i = size_t(b) * B + j;
                h_pop[i] = newp;
                const float u = float(hash_u64(seed + uint64_t(i) * 0x9E3779B97F4A7C15ull) >> 40) * (1.0f / 16777216.0f);
                h_v[i] = -70.0f + (u - 0.5f) * 6.0f;
                h_w[i] = 0.0f;
                h_ge[i] = 0.0f;
                h_gn[i] = 0.0f;
                h_gi[i] = 0.0f;
                h_dep[i] = 1.0f;
                h_refr[i] = 0;
                if (config.learn_slots > 0 && !l_target.empty()) {
                    for (uint32_t e = 0; e < config.learn_slots; ++e) {
                        const size_t li = i * size_t(config.learn_slots) + e;
                        l_target[li] = kNoIndex32;
                        l_w[li] = 0.0f;
                    }
                }
            }
        }
        block_mod[b] = uint32_t(best);
        rebuild_mod_hot();
        if (use_gpu) {
            gpu->upload_one(mod_hot_off.data());
            gpu->upload_one(mod_hot_list.data());
        }
        ++metrics.promotions;
        ++metrics.demotions;
    }
}

}
