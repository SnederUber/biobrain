#include "biobrain/human.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>

namespace bio {

void HumanBrain::deliver_warm() {
    const uint32_t depth = plan.warm_depth;
    if (plan.warm == 0 || depth == 0) return;
    api->warm_deliver(dw, uint32_t(tick), float(warm_syn_gain));
    const uint32_t bucket = uint32_t(tick % depth);
    api->clear_u32(dw.ring_cnt + size_t(bucket) * depth, depth);
}

void HumanBrain::deliver_hot() {
    const uint32_t depth = plan.hot_depth;
    if (active_hot == 0 || depth == 0) return;
    api->hot_deliver(dh, uint32_t(tick), float(hot_syn_gain));
    const uint32_t bucket = uint32_t(tick % depth);
    api->clear_u32(dh.ring_cnt + size_t(bucket) * depth, depth);
}

void HumanBrain::step_warm(float dt_ms) {
    if (plan.warm == 0) return;
    api->clear_u32(dw.spike_count, 2);
    api->warm_step(dw, dt_ms, float(warm_drive_gain), uint32_t(tick));
    api->warm_emit(dw, uint32_t(tick));
    api->ring_counts(dw.ring_cnt, plan.warm_depth, uint32_t(tick), dw.spike_count, uint32_t(plan.warm_spike_cap));
}

void HumanBrain::step_hot(float dt_ms) {
    if (active_hot == 0) return;
    api->clear_u32(dh.spike_count, 2);
    api->hot_step(dh, dt_ms, float(hot_drive_gain), uint32_t(tick));
    api->hot_emit(dh, uint32_t(tick));
    api->ring_counts(dh.ring_cnt, plan.hot_depth, uint32_t(tick), dh.spike_count, uint32_t(plan.hot_spike_cap));
    api->hot_hist(dg, uint32_t(tick));
    const float da = clampf(float(0.15 + metrics.dopamine + 0.5 * metrics.acetylcholine + 0.4 * metrics.learning_drive), 0.1f, 2.5f);
    const float cap = 1.0f - float(std::exp(-2.5 * config.learn_ratio * double(dt_ms) / 1000.0));
    api->hot_learn(dg, da, cap, 0.35f, 0.30f, 12.0f, 40.0f, uint32_t(tick));
}

}
