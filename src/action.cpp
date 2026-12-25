#include "biobrain/brain.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>

namespace bio {

namespace {

size_t gidx(GroupId g) { return static_cast<size_t>(g); }

bool is_striatal_afferent(uint8_t group) {
    GroupId g = static_cast<GroupId>(group);
    if (g == GroupId::V1Feature || g == GroupId::A1Feature || g == GroupId::SomatoFeature ||
        g == GroupId::AssocCortex || g == GroupId::Pfc || g == GroupId::SubiculumCore ||
        g == GroupId::AmygdalaPos || g == GroupId::AmygdalaNeg) return true;
    if (g >= GroupId::MotorChannel0 && g <= GroupId::MotorChannelLast) return true;
    return false;
}

}

void Brain::initialize_action_circuits() {
    metrics.gpi_rate = 0.0f;
    metrics.m1_rate = 0.0f;
}

void Brain::update_action_circuits(float dt) {
    (void)dt;
    if (sleeping()) return;
    float gpi_tonic = 0.72f;
    float m1_plan = 0.23f;
    float gpi_sum = 0.0f;
    float m1_sum = 0.0f;
    for (int a = 0; a < kActionCount; ++a) {
        GroupId gpi = static_cast<GroupId>(u8(GroupId::Gpi0) + a);
        GroupId motor = static_cast<GroupId>(u8(GroupId::MotorChannel0) + a);
        inject_group(gpi, gpi_tonic);
        inject_group(motor, m1_plan);
        gpi_sum += group_rate(gpi);
        m1_sum += group_rate(motor);
    }
    metrics.gpi_rate = gpi_sum / float(kActionCount);
    metrics.m1_rate = m1_sum / float(kActionCount);
    inject_group(GroupId::Stn, 0.10f);
    
}

void Brain::update_striatal_learning(float dt) {
    float dt_s = dt * 0.001f * float(std::min(config.learn_ratio, 1.0e4));
    if (dt_s <= 0.0f) return;
    const float tag_decay = std::exp(-dt_s / 1.5f);
    const float tag_rate = 1.4f;
    const float learn_rate = 0.010f;
    for (int a = 0; a < kActionCount; ++a) {
        GroupId targets[2] = {
            static_cast<GroupId>(u8(GroupId::StriatumGo0) + a),
            static_cast<GroupId>(u8(GroupId::StriatumNoGo0) + a)
        };
        for (GroupId tg : targets) {
            for (uint32_t post : groups[gidx(tg)]) {
                float post_rate = clampf(neurons.rate_lp[post] / 35.0f, 0.0f, 1.5f);
                float da_local = local_chem(post, Chemical::Dopamine);
                if (config.ablate_dopamine) da_local = 0.0f;
                float da_gate = clampf(da_local * 14.0f, 0.0f, 1.6f);
                uint32_t slot = neurons.in_head[post];
                uint32_t guard = 0;
                while (slot != kNoIndex && guard++ < 20000) {
                    uint32_t next = synapses.next_in[slot];
                    if (!synapses.active(slot) || !syn_is_plastic(synapses.flags[slot])) { slot = next; continue; }
                    uint32_t pre = synapses.pre[slot];
                    if (!is_striatal_afferent(neurons.group[pre])) { slot = next; continue; }
                    if (syn_is_innate(synapses.flags[slot])) { slot = next; continue; }
                    float pre_rate = clampf(neurons.rate_lp[pre] / 45.0f, 0.0f, 1.5f);
                    float tag = half_to_float(synapses.tag[slot]);
                    tag = tag * tag_decay + dt_s * tag_rate * pre_rate * post_rate;
                    tag = clampf(tag, 0.0f, 5.0f);
                    synapses.tag[slot] = float_to_half(tag);
                    if (da_gate > 0.01f && tag > 0.002f) {
                        float w = synapses.weight(slot);
                        float dw = learn_rate * tag * da_gate * dt_s;
                        float wnew = clampf(w + dw, 0.0f, 0.04f);
                        synapses.set_weight(slot, wnew);
                        if (wnew > 0.0005f) synapses.set_weight_nmda(slot, std::min(0.03f, wnew * 0.35f));
                        float usage = half_to_float(synapses.usage[slot]);
                        usage = clampf(usage + dw * 20.0f, 0.0f, 1.0f);
                        synapses.usage[slot] = float_to_half(usage);
                    } else if (tag > 0.5f) {
                        float w = synapses.weight(slot);
                        if (w > 0.0002f) synapses.set_weight(slot, w * (1.0f - 0.01f * dt_s));
                    }
                    slot = next;
                }
            }
        }
    }
}

}
