#include "biobrain/human.hpp"
#include "biobrain/checkpoint.hpp"

#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace bio {

namespace {

constexpr uint32_t kHumanMagic = 0x42494f48u;
constexpr uint32_t kHumanVersion = 1u;

struct Writer {
    std::vector<uint8_t> buf;
    template <class T>
    void put(const T& v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    template <class T>
    void vec(const std::vector<T>& v) {
        uint64_t n = uint64_t(v.size());
        put(n);
        if (n) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
            buf.insert(buf.end(), p, p + size_t(n) * sizeof(T));
        }
    }
    void bytes(const void* d, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(d);
        buf.insert(buf.end(), p, p + n);
    }
};

struct Reader {
    const std::vector<uint8_t>& buf;
    size_t pos = 0;
    explicit Reader(const std::vector<uint8_t>& b) : buf(b) {}
    void need(size_t n) const {
        if (pos + n > buf.size()) throw std::runtime_error("human checkpoint truncated");
    }
    template <class T>
    void get(T& v) {
        need(sizeof(T));
        std::memcpy(&v, buf.data() + pos, sizeof(T));
        pos += sizeof(T);
    }
    template <class T>
    void vec(std::vector<T>& v, size_t expect) {
        uint64_t n = 0;
        get(n);
        if (n != uint64_t(expect)) throw std::runtime_error("human checkpoint array size mismatch");
        need(size_t(n) * sizeof(T));
        v.resize(size_t(n));
        if (n) std::memcpy(v.data(), buf.data() + pos, size_t(n) * sizeof(T));
        pos += size_t(n) * sizeof(T);
    }
    void bytes(void* d, size_t n) {
        need(n);
        std::memcpy(d, buf.data() + pos, n);
        pos += n;
    }
};

void write_arena(Writer& w, const Arena& a) {
    w.put(a.time_s);
    w.put(a.tick);
    w.put(a.x);
    w.put(a.y);
    w.put(a.theta);
    w.put(a.v);
    w.put(a.omega);
    w.put(a.gaze);
    w.put(a.push_ext);
    w.put(a.wheel_left);
    w.put(a.wheel_right);
    w.put(a.energy);
    w.put(a.integrity);
    w.put(a.last_pain_time);
    w.put(a.last_pain_event_time);
    w.put(a.pain_signal);
    w.put(a.asleep_pose);
    w.vec(a.walls);
    w.vec(a.foods);
    w.vec(a.hazards);
    w.vec(a.buttons);
    w.vec(a.sounds);
    w.vec(a.dispensers);
    w.vec(a.events);
    w.put(a.stats);
    w.put(a.sensors);
    w.put(a.vocal_f0);
    w.put(a.vocal_f1);
    w.put(a.vocal_f2);
    w.put(a.vocal_amp);
    w.put(a.vocal_phase);
    w.put(a.vocal_r1);
    w.put(a.vocal_r2);
    w.put(a.vocal_b1);
    w.put(a.vocal_b2);
    w.put(a.env_lp_amp);
    w.put(a.env_lp_pitch);
    w.put(a.env_lp_res);
    w.bytes(a.left_bands, sizeof(a.left_bands));
    w.bytes(a.right_bands, sizeof(a.right_bands));
    w.bytes(a.prev_lum, sizeof(a.prev_lum));
    w.put(a.has_prev_lum);
    w.put(a.sense_timer_ms);
    w.put(a.next_food_id);
    w.put(a.next_hazard_id);
    w.put(a.next_button_id);
    w.put(a.next_sound_id);
    w.put(a.next_wall_id);
    w.bytes(a.contact, sizeof(a.contact));
    w.bytes(a.tactile_signal, sizeof(a.tactile_signal));
    w.put(a.last_gaze_update);
}

void read_arena(Reader& r, Arena& a) {
    r.get(a.time_s);
    r.get(a.tick);
    r.get(a.x);
    r.get(a.y);
    r.get(a.theta);
    r.get(a.v);
    r.get(a.omega);
    r.get(a.gaze);
    r.get(a.push_ext);
    r.get(a.wheel_left);
    r.get(a.wheel_right);
    r.get(a.energy);
    r.get(a.integrity);
    r.get(a.last_pain_time);
    r.get(a.last_pain_event_time);
    r.get(a.pain_signal);
    r.get(a.asleep_pose);
    struct Sizes {
        size_t walls, foods, hazards, buttons, sounds, dispensers, events;
    } sz{};
    {
        uint64_t n = 0;
        r.get(n); a.walls.resize(size_t(n)); r.need(size_t(n) * sizeof(Wall)); r.bytes(a.walls.data(), size_t(n) * sizeof(Wall)); sz.walls = size_t(n);
        r.get(n); a.foods.resize(size_t(n)); r.need(size_t(n) * sizeof(Food)); r.bytes(a.foods.data(), size_t(n) * sizeof(Food)); sz.foods = size_t(n);
        r.get(n); a.hazards.resize(size_t(n)); r.need(size_t(n) * sizeof(Hazard)); r.bytes(a.hazards.data(), size_t(n) * sizeof(Hazard)); sz.hazards = size_t(n);
        r.get(n); a.buttons.resize(size_t(n)); r.need(size_t(n) * sizeof(Button)); r.bytes(a.buttons.data(), size_t(n) * sizeof(Button)); sz.buttons = size_t(n);
        r.get(n); a.sounds.resize(size_t(n)); r.need(size_t(n) * sizeof(SoundSource)); r.bytes(a.sounds.data(), size_t(n) * sizeof(SoundSource)); sz.sounds = size_t(n);
        r.get(n); a.dispensers.resize(size_t(n)); r.need(size_t(n) * sizeof(ScheduledDispense)); r.bytes(a.dispensers.data(), size_t(n) * sizeof(ScheduledDispense)); sz.dispensers = size_t(n);
        r.get(n); a.events.resize(size_t(n)); r.need(size_t(n) * sizeof(ArenaEvent)); r.bytes(a.events.data(), size_t(n) * sizeof(ArenaEvent)); sz.events = size_t(n);
    }
    (void)sz;
    r.get(a.stats);
    r.get(a.sensors);
    r.get(a.vocal_f0);
    r.get(a.vocal_f1);
    r.get(a.vocal_f2);
    r.get(a.vocal_amp);
    r.get(a.vocal_phase);
    r.get(a.vocal_r1);
    r.get(a.vocal_r2);
    r.get(a.vocal_b1);
    r.get(a.vocal_b2);
    r.get(a.env_lp_amp);
    r.get(a.env_lp_pitch);
    r.get(a.env_lp_res);
    r.bytes(a.left_bands, sizeof(a.left_bands));
    r.bytes(a.right_bands, sizeof(a.right_bands));
    r.bytes(a.prev_lum, sizeof(a.prev_lum));
    r.get(a.has_prev_lum);
    r.get(a.sense_timer_ms);
    r.get(a.next_food_id);
    r.get(a.next_hazard_id);
    r.get(a.next_button_id);
    r.get(a.next_sound_id);
    r.get(a.next_wall_id);
    r.bytes(a.contact, sizeof(a.contact));
    r.bytes(a.tactile_signal, sizeof(a.tactile_signal));
    r.get(a.last_gaze_update);
}

}

std::string HumanBrain::status_json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(6);
    o << "{\"mode\":\"tiered\""
      << ",\"neurons\":" << config.neurons
      << ",\"modules\":" << modules
      << ",\"populations\":" << populations
      << ",\"hot\":" << plan.hot
      << ",\"active_hot\":" << active_hot
      << ",\"warm\":" << plan.warm
      << ",\"cold\":" << plan.cold
      << ",\"tick\":" << tick
      << ",\"time_ms\":" << time_ms
      << ",\"rate_hz\":" << metrics.rate_hz
      << ",\"rate_cold\":" << metrics.rate_cold
      << ",\"rate_warm\":" << metrics.rate_warm
      << ",\"rate_hot\":" << metrics.rate_hot
      << ",\"rate_max\":" << metrics.rate_max
      << ",\"spikes_cold\":" << metrics.spikes_cold
      << ",\"spikes_warm\":" << metrics.spikes_warm
      << ",\"spikes_hot\":" << metrics.spikes_hot
      << ",\"warm_events\":" << metrics.warm_events
      << ",\"hot_events\":" << metrics.hot_events
      << ",\"events_dropped\":" << metrics.events_dropped
      << ",\"dopamine\":" << metrics.dopamine
      << ",\"acetylcholine\":" << metrics.acetylcholine
      << ",\"norepinephrine\":" << metrics.norepinephrine
      << ",\"serotonin\":" << metrics.serotonin
      << ",\"cortisol\":" << metrics.cortisol
      << ",\"adenosine\":" << metrics.adenosine
      << ",\"hunger\":" << metrics.hunger
      << ",\"pain\":" << metrics.pain
      << ",\"fatigue\":" << metrics.fatigue
      << ",\"sleeping\":" << (sleeping ? 1 : 0)
      << ",\"learn_ratio\":" << config.learn_ratio
      << ",\"learn_equiv_s\":" << metrics.learn_equiv_s
      << ",\"learn_equiv_days\":" << (metrics.learn_equiv_s / 86400.0)
      << ",\"learn_equiv_years\":" << (metrics.learn_equiv_s / 86400.0 / 365.25)
      << ",\"learning_drive\":" << metrics.learning_drive
      << ",\"novelty\":" << metrics.novelty
      << ",\"prediction_error\":" << metrics.prediction_error
      << ",\"learned_synapses\":" << metrics.learned_synapses
      << ",\"reinforced\":" << metrics.reinforced
      << ",\"ltd_events\":" << metrics.ltd_events
      << ",\"pruned\":" << metrics.pruned
      << ",\"consolidated\":" << metrics.consolidated
      << ",\"edge_updates\":" << metrics.edge_updates
      << ",\"rewires\":" << metrics.rewires
      << ",\"promotions\":" << metrics.promotions
      << ",\"demotions\":" << metrics.demotions
      << ",\"food_eaten\":" << metrics.food_eaten
      << ",\"field_steps\":" << metrics.field_steps
      << ",\"arena_time_s\":" << arena.time_s
      << ",\"x\":" << arena.x
      << ",\"y\":" << arena.y
      << "}";
    return o.str();
}

void HumanBrain::print_status() const {
    std::cout << std::fixed << std::setprecision(3)
              << "tiered tick=" << tick << " t=" << (time_ms * 0.001) << "s rate=" << metrics.rate_hz
              << "Hz cold=" << metrics.rate_cold << " warm=" << metrics.rate_warm << " hot=" << metrics.rate_hot
              << " spikes(c/w/h)=" << std::setprecision(0) << metrics.spikes_cold << "/" << metrics.spikes_warm
              << "/" << metrics.spikes_hot << std::setprecision(3)
              << " da=" << metrics.dopamine << " ach=" << metrics.acetylcholine << " sleep=" << (sleeping ? 1 : 0)
              << " promote=" << metrics.promotions << " pos=(" << arena.x << "," << arena.y << ")\n";
}

void HumanBrain::save_checkpoint(const std::string& path) const {
    if (gpu && gpu->ready) gpu->fetch_all();
    Writer w;
    w.put(kHumanMagic);
    w.put(kHumanVersion);
    w.put(tick);
    w.put(time_ms);
    w.put(mf_accum);
    w.put(next_promote_ms);
    w.put(sleep_start_ms);
    w.put(sleeping);
    w.put(inh_gain);
    w.put(mod_gain);
    w.put(adeno);
    w.put(warm_drive_gain);
    w.put(warm_syn_gain);
    w.put(hot_drive_gain);
    w.put(hot_syn_gain);
    w.put(active_hot);
    w.bytes(&metrics, sizeof(metrics));
    w.vec(c_v);
    w.vec(c_r);
    w.vec(c_w);
    w.vec(c_s);
    w.vec(c_iext);
    w.vec(c_rlp);
    w.vec(c_rsrc);
    w.vec(c_cnt);
    w.vec(warm_n);
    w.vec(hot_n);
    w.vec(w_acc);
    w.vec(h_acc);
    w.vec(proj_e);
    w.vec(proj_i);
    w.vec(w_v);
    w.vec(w_ge);
    w.vec(w_gi);
    w.vec(w_ad);
    w.vec(w_pop);
    w.vec(w_refr);
    w.vec(w_ring);
    w.vec(w_ring_cnt);
    w.vec(h_v);
    w.vec(h_w);
    w.vec(h_ge);
    w.vec(h_gn);
    w.vec(h_gi);
    w.vec(h_dep);
    w.vec(h_refr);
    w.vec(block_pop);
    w.vec(block_mod);
    w.vec(h_ring);
    w.vec(h_ring_cnt);
    w.vec(motor_out);
    w.vec(mod_sal);
    w.vec(couple_w);
    w.vec(couple_src);
    w.vec(couple_e);
    w.vec(l_target);
    w.vec(l_w);
    w.vec(l_tag);
    w.vec(h_last);
    w.vec(h_hist);
    w.vec(h_hist_cnt);
    w.put(novelty);
    w.put(prediction_error);
    w.put(learning_drive);
    w.put(exploration);
    w.put(learn_accum);
    w.bytes(sens_vec.data(), sizeof(float) * sens_vec.size());
    w.bytes(pred_vec.data(), sizeof(float) * pred_vec.size());
    for (const auto& c : mod_chem) w.bytes(c.data(), sizeof(float) * kChemCount);
    write_arena(w, arena);
    write_checkpoint_file(path, w.buf);
}

void HumanBrain::load_checkpoint(const std::string& path) {
    if (!initialized) throw std::runtime_error("human brain must be initialized before loading a checkpoint");
    std::vector<uint8_t> data = read_checkpoint_file(path);
    Reader r(data);
    uint32_t magic = 0, version = 0;
    r.get(magic);
    r.get(version);
    if (magic != kHumanMagic || version != kHumanVersion) throw std::runtime_error("not a human tiered checkpoint");
    r.get(tick);
    r.get(time_ms);
    r.get(mf_accum);
    r.get(next_promote_ms);
    r.get(sleep_start_ms);
    r.get(sleeping);
    r.get(inh_gain);
    r.get(mod_gain);
    r.get(adeno);
    r.get(warm_drive_gain);
    r.get(warm_syn_gain);
    r.get(hot_drive_gain);
    r.get(hot_syn_gain);
    uint32_t ah = 0;
    r.get(ah);
    if (ah != active_hot) throw std::runtime_error("human checkpoint tier mismatch");
    r.bytes(&metrics, sizeof(metrics));
    const size_t P = size_t(populations);
    const size_t W = size_t(plan.warm);
    const size_t H = size_t(plan.hot);
    const size_t M = size_t(modules);
    const size_t NB = size_t(plan.hot_blocks);
    r.vec(c_v, P); r.vec(c_r, P); r.vec(c_w, P); r.vec(c_s, P); r.vec(c_iext, P); r.vec(c_rlp, P); r.vec(c_rsrc, P);
    r.vec(c_cnt, P); r.vec(warm_n, P); r.vec(hot_n, P); r.vec(w_acc, P); r.vec(h_acc, P); r.vec(proj_e, P); r.vec(proj_i, P);
    r.vec(w_v, W); r.vec(w_ge, W); r.vec(w_gi, W); r.vec(w_ad, W); r.vec(w_pop, W); r.vec(w_refr, W);
    r.vec(w_ring, size_t(plan.warm_depth) * size_t(plan.warm_cap));
    r.vec(w_ring_cnt, size_t(plan.warm_depth) * size_t(plan.warm_depth));
    r.vec(h_v, H); r.vec(h_w, H); r.vec(h_ge, H); r.vec(h_gn, H); r.vec(h_gi, H); r.vec(h_dep, H); r.vec(h_refr, H);
    r.vec(block_pop, NB); r.vec(block_mod, NB);
    r.vec(h_ring, size_t(plan.hot_depth) * size_t(plan.hot_cap));
    r.vec(h_ring_cnt, size_t(plan.hot_depth) * size_t(plan.hot_depth));
    r.vec(motor_out, size_t(hb::kMotorCount));
    r.vec(mod_sal, M);
    const size_t ED = size_t(plan.modules) * size_t(plan.degree);
    r.vec(couple_w, ED);
    r.vec(couple_src, ED);
    r.vec(couple_e, ED);
    r.vec(l_target, size_t(H) * size_t(plan.learn_slots));
    r.vec(l_w, size_t(H) * size_t(plan.learn_slots));
    r.vec(l_tag, size_t(H) * size_t(plan.learn_slots));
    r.vec(h_last, H);
    r.vec(h_hist, size_t(8) * size_t(plan.hot_spike_cap));
    r.vec(h_hist_cnt, size_t(8));
    r.get(novelty);
    r.get(prediction_error);
    r.get(learning_drive);
    r.get(exploration);
    r.get(learn_accum);
    r.bytes(sens_vec.data(), sizeof(float) * sens_vec.size());
    r.bytes(pred_vec.data(), sizeof(float) * pred_vec.size());
    mod_chem.assign(M, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    for (size_t m = 0; m < M; ++m) r.bytes(mod_chem[m].data(), sizeof(float) * kChemCount);
    read_arena(r, arena);
    for (size_t b = 0; b < block_pop.size(); ++b) {
        uint32_t p = block_pop[b];
        if (p == kNoIndex32) continue;
        for (uint32_t j = 0; j < plan.hot_block; ++j) h_pop[b * size_t(plan.hot_block) + j] = p;
    }
    rebuild_mod_hot();
    metrics.sleeping = sleeping;
    metrics.time_ms = time_ms;
    if (gpu && gpu->ready) gpu->upload_all();
}

}
