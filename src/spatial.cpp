#include "biobrain/brain.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>

namespace bio {

namespace {

constexpr float kPlaceSigma = 1.05f;
constexpr float kPlaceSigma2 = kPlaceSigma * kPlaceSigma;

size_t gidx(GroupId g) { return static_cast<size_t>(g); }

float field_component(int index, int axis, int count) {
    int cols = 7;
    if (count > 49) cols = 9;
    int rows = (count + cols - 1) / cols;
    if (rows < 1) rows = 1;
    int col = index % cols;
    int row = (index / cols) % rows;
    float u = cols <= 1 ? 0.5f : float(col) / float(cols - 1);
    float v = rows <= 1 ? 0.5f : float(row) / float(rows - 1);
    float lo = 1.1f, hi = 8.9f;
    if (axis == 0) return lo + (hi - lo) * u;
    return lo + (hi - lo) * v;
}

}

void Brain::initialize_spatial_circuits() {
    place_px.assign(size_t(neurons.cap), 0.0f);
    place_py.assign(size_t(neurons.cap), 0.0f);
    place_mem.assign(size_t(neurons.cap), 0.0f);
    for (GroupId g : {GroupId::DgCore, GroupId::Ca3Core, GroupId::Ca1Core, GroupId::SubiculumCore}) {
        auto& ids = groups[gidx(g)];
        uint32_t count = uint32_t(ids.size());
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t id = ids[k];
            float px = field_component(int(k), 0, int(count));
            float py = field_component(int(k), 1, int(count));
            if (g == GroupId::DgCore) {
                px = clampf(px + 0.18f * std::sin(float(k) * 1.7f), 0.5f, 9.5f);
                py = clampf(py + 0.18f * std::cos(float(k) * 2.3f), 0.5f, 9.5f);
            }
            place_px[id] = px;
            place_py[id] = py;
        }
    }
    goal_x = 5.0f;
    goal_y = 5.0f;
    goal_est_x = 5.0f;
    goal_est_y = 5.0f;
    goal_strength = 0.0f;
    recall_drive = 0.0f;
    recall_active = false;
    metrics.goal_x = goal_x;
    metrics.goal_y = goal_y;
}

void Brain::encode_food_memory(float fx, float fy) {
    auto& ca3 = groups[gidx(GroupId::Ca3Core)];
    if (ca3.empty()) return;
    float ach = 0.0f, da = 0.0f;
    int samples = 0;
    for (size_t k = 0; k < ca3.size(); k += std::max<size_t>(1, ca3.size() / 8)) {
        ach += local_chem(ca3[k], Chemical::Acetylcholine);
        da += local_chem(ca3[k], Chemical::Dopamine);
        ++samples;
    }
    if (samples > 0) { ach /= float(samples); da /= float(samples); }
    if (config.ablate_acetylcholine) ach = 0.0f;
    if (config.ablate_dopamine) da = 0.0f;
    float boost = clampf(ach * 6.0f + da * 6.0f, 0.0f, 4.0f);
    float lr = 0.16f * (1.0f + boost);
    float total = 0.0f;
    for (GroupId g : {GroupId::Ca3Core, GroupId::Ca1Core, GroupId::DgCore}) {
        auto& ids = groups[gidx(g)];
        for (uint32_t id : ids) {
            float dx = fx - place_px[id];
            float dy = fy - place_py[id];
            float ge = std::exp(-(dx * dx + dy * dy) / (2.0f * kPlaceSigma2));
            if (ge > 0.03f) {
                place_mem[id] = clampf(place_mem[id] * 0.88f + lr * ge, 0.0f, 2.0f);
            }
        }
    }
    for (uint32_t id : ca3) total += place_mem[id];
    goal_x = fx;
    goal_y = fy;
    goal_est_x = fx;
    goal_est_y = fy;
    goal_strength = total;
    last_food_ms = time_ms;
    ++metrics.memory_encodes;
    metrics.goal_x = goal_x;
    metrics.goal_y = goal_y;
    metrics.goal_est_x = fx;
    metrics.goal_est_y = fy;
}

void Brain::update_spatial_circuits(float dt) {
    if (place_px.empty()) return;
    auto& ca3 = groups[gidx(GroupId::Ca3Core)];
    auto& ca1 = groups[gidx(GroupId::Ca1Core)];
    auto& dg = groups[gidx(GroupId::DgCore)];
    if (ca3.empty() || ca1.empty()) return;
    float px = arena.x;
    float py = arena.y;
    float need = clampf((metrics.hunger - 0.20f) / 0.28f, 0.0f, 1.0f);
    float scent = arena.scent_at(arena.nose_x(), arena.nose_y());
    bool food_sensed = scent > 0.055f || arena.sensors.olf_l > 0.05f || arena.sensors.olf_r > 0.05f;
    bool want_recall = need > 0.05f && goal_strength > 0.08f && !food_sensed && !sleeping();
    bool was_recall = recall_active;
    recall_active = want_recall;
    recall_drive = want_recall ? need : 0.0f;
    if (want_recall && !was_recall) ++metrics.recalls;
    if (sleeping()) {
        metrics.recall_drive = 0.0f;
        return;
    }
    float cg = want_recall ? 0.07f : 0.21f;
    for (uint32_t id : ca3) {
        float dx = px - place_px[id];
        float dy = py - place_py[id];
        float ge = std::exp(-(dx * dx + dy * dy) / (2.0f * kPlaceSigma2));
        float cur = 0.22f * ge * cg / 0.21f;
        if (want_recall) cur += 0.42f * need * place_mem[id];
        neurons.i_ext[id] += cur;
    }
    for (uint32_t id : dg) {
        float dx = px - place_px[id];
        float dy = py - place_py[id];
        float ge = std::exp(-(dx * dx + dy * dy) / (2.0f * kPlaceSigma2));
        neurons.i_ext[id] += 0.16f * ge;
    }
    for (uint32_t id : ca1) {
        float dx = px - place_px[id];
        float dy = py - place_py[id];
        float ge = std::exp(-(dx * dx + dy * dy) / (2.0f * kPlaceSigma2));
        neurons.i_ext[id] += 0.24f * ge;
    }

    float sum_w = 0.0f, sum_x = 0.0f, sum_y = 0.0f;
    for (uint32_t id : ca3) {
        float r = neurons.rate_lp[id];
        if (r > 0.3f) {
            sum_w += r;
            sum_x += r * place_px[id];
            sum_y += r * place_py[id];
        }
    }
    float gx = goal_est_x, gy = goal_est_y;
    if (want_recall && sum_w > 1.0f) {
        gx = sum_x / sum_w;
        gy = sum_y / sum_w;
        float alpha = 1.0f - std::exp(-dt / 35.0f);
        goal_est_x += (gx - goal_est_x) * alpha;
        goal_est_y += (gy - goal_est_y) * alpha;
    } else if (!want_recall) {
        goal_est_x = goal_x;
        goal_est_y = goal_y;
    }

    auto inject = [&](GroupId g, float amount) {
        if (amount <= 0.0f) return;
        for (uint32_t id : groups[gidx(g)]) neurons.i_ext[id] += amount;
    };
    inject(GroupId::NavTargetX, 0.12f * (goal_est_x / 10.0f) * recall_drive);
    inject(GroupId::NavTargetY, 0.12f * (goal_est_y / 10.0f) * recall_drive);
    inject(GroupId::NavCurrentX, 0.12f * (px / 10.0f));
    inject(GroupId::NavCurrentY, 0.12f * (py / 10.0f));

    if (want_recall) {
        float dx = goal_est_x - px;
        float dy = goal_est_y - py;
        float dist = std::sqrt(dx * dx + dy * dy);
        float desired = std::atan2(dy, dx);
        float err = wrap_angle(desired - arena.theta);
        float gain = clampf(need * 1.1f, 0.0f, 1.0f);
        float aerr = std::fabs(err);
        float turn_mag = clampf(0.18f + 0.18f * aerr, 0.0f, 0.45f) * gain;
        if (aerr > 0.28f) {
            if (err > 0.0f) inject(GroupId::ReflexOrientL, turn_mag);
            else inject(GroupId::ReflexOrientR, turn_mag);
        }
        inject(GroupId::NavSteer, 0.10f + 0.20f * clampf(aerr / 2.0f, 0.0f, 1.0f) * gain);
        if (aerr > 1.35f || dist < 0.30f) {
            for (uint32_t id : groups[gidx(GroupId::CpgExplore)]) {
                neurons.i_ext[id] -= 0.30f * gain;
                if (neurons.i_ext[id] < 0.0f) neurons.i_ext[id] = 0.0f;
            }
        } else {
            inject(GroupId::CpgExplore, (0.10f + (dist > 0.5f ? 0.05f : 0.0f)) * gain);
        }
        if (dist < 0.42f) {
            goal_strength *= std::exp(-dt / 1400.0f);
            if (goal_strength < 0.02f) {
                goal_strength = 0.0f;
                last_extinction_ms = time_ms;
            }
        }
    }
    metrics.goal_x = goal_x;
    metrics.goal_y = goal_y;
    metrics.goal_est_x = goal_est_x;
    metrics.goal_est_y = goal_est_y;
    metrics.recall_drive = recall_drive;
}

float Brain::adenosine_burden() const {
    if (neurons.n <= 0) return 0.0f;
    double sum = 0.0;
    uint32_t count = 0;
    uint32_t step = 7;
    for (int i = 0; i < neurons.n; i += int(step)) {
        sum += chemistry.get(neurons.voxel[i], int(Chemical::Adenosine));
        ++count;
    }
    return count == 0 ? 0.0f : float(sum / double(count));
}

}
