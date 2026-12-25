#include "biobrain/scenario.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace bio {

namespace {

void reset_arena_for_scenario(Arena& a, float sx, float sy, float theta) {
    a.walls.clear();
    a.foods.clear();
    a.hazards.clear();
    a.buttons.clear();
    a.sounds.clear();
    a.dispensers.clear();
    a.events.clear();
    a.stats = ArenaStats{};
    a.stats.time_s = a.time_s;
    a.x = sx;
    a.y = sy;
    a.theta = theta;
    a.v = 0.0f;
    a.omega = 0.0f;
    a.gaze = 0.0f;
    a.push_ext = 0.0f;
    a.pain_signal = 0.0f;
    a.integrity = 1.0f;
    a.asleep_pose = false;
}

std::string join_doubles(const std::vector<double>& v, int precision = 4) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(precision);
    o << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) o << ", ";
        o << v[i];
    }
    o << "]";
    return o.str();
}

}

void ScenarioRunner::initialize(Brain& brain, const Config& cfg) {
    name = cfg.scenario;
    stage = 0;
    default_duration_s = 0.0;
    phase = 0;
    hidden_spawned = hidden_eaten = 0;
    hidden_pending = false;
    hidden_spawn_time = -1.0;
    first_eat_time = second_eat_time = first_away_time = -1.0;
    hidden_latencies.clear();
    recall_distance_start.clear();
    press_times_s.clear();
    eat_times_s.clear();
    dispense_times_s.clear();
    first_press_time_s = last_press_time_s = -1.0;
    last_food_eaten = brain.arena.stats.food_eaten;
    last_presses = brain.arena.stats.button_presses;
    last_dispensed = brain.arena.stats.food_dispensed;
    last_dispense_times = 0;
    Arena& a = brain.arena;
    if (name == "stage1") {
        stage = 1;
        default_duration_s = 42.0;
        a.x = 1.7f;
        a.y = 1.7f;
        a.theta = 0.35f;
        a.energy = 0.66f;
        a.spawn_food(8.6f, 2.4f, Rgb{0.96f, 0.78f, 0.12f}, 0.36f, 1.0f, false, false, 0.0f);
        a.spawn_food(1.8f, 8.2f, Rgb{0.96f, 0.78f, 0.12f}, 0.36f, 1.0f, false, false, 0.0f);
    } else if (name == "stage2") {
        stage = 2;
        default_duration_s = 30.0;
        reset_arena_for_scenario(a, 1.8f, 1.8f, 0.55f);
        a.energy = 0.26f;
        a.add_wall(6.2f, 1.0f, 0.4f, 2.4f, Rgb{0.42f, 0.44f, 0.52f});
        a.add_wall(1.2f, 4.4f, 2.2f, 0.4f, Rgb{0.40f, 0.46f, 0.50f});
        cache_food_id = a.spawn_food(cache_x, cache_y, Rgb{0.96f, 0.78f, 0.12f}, 0.34f, 1.25f, false, true, 0.0f);
        distractor_food_id = a.spawn_food(distractor_x, distractor_y, Rgb{0.96f, 0.78f, 0.12f}, 0.30f, 0.45f, false, false, 0.0f);
        phase = 0;
    } else if (name == "stage3") {
        stage = 3;
        default_duration_s = 55.0;
        reset_arena_for_scenario(a, 2.2f, 5.0f, 0.0f);
        a.energy = 0.62f;
        a.spawn_button(button_x, button_y, Rgb{0.12f, 0.86f, 0.24f}, 0.75f, 0.0f, 1.0f);
        stage3_start_time = a.time_s;
    } else {
        default_duration_s = 0.0;
    }
    initialized = true;
}

double ScenarioRunner::duration_for(const Config& cfg) const {
    if (cfg.duration_s > 0.0) return cfg.duration_s;
    return default_duration_s;
}

void ScenarioRunner::step(Brain& brain, const Config& cfg) {
    (void)cfg;
    if (!initialized) return;
    Arena& a = brain.arena;
    double t = a.time_s;
    int eaten = a.stats.food_eaten;
    int presses = a.stats.button_presses;
    int dispensed = a.stats.food_dispensed;
    if (eaten > last_food_eaten) {
        for (int k = last_food_eaten; k < eaten; ++k) eat_times_s.push_back(t);
        last_food_eaten = eaten;
        if (stage == 2) {
            if (phase == 0) {
                first_eat_time = t;
                phase = 1;
            } else if (hidden_pending) {
                hidden_pending = false;
                second_eat_time = t;
                hidden_eaten++;
                hidden_latencies.push_back(t - hidden_spawn_time);
                phase = 3;
            }
        }
    }
    if (stage == 2) {
        float dx = a.x - cache_x;
        float dy = a.y - cache_y;
        float dist_cache = std::sqrt(dx * dx + dy * dy);
        if (phase == 1) {
            if (dist_cache > 2.1f || (t - first_eat_time) > 5.0) {
                first_away_time = t;
                if (distractor_food_id > 0) a.remove_food_id(distractor_food_id);
                distractor_food_id = -1;
                a.spawn_food(cache_x, cache_y, Rgb{0.96f, 0.78f, 0.12f}, 0.36f, 1.0f, true, true, 0.78f);
                hidden_spawned++;
                hidden_pending = true;
                hidden_spawn_time = t;
                recall_distance_start.push_back(dist_cache);
                phase = 2;
            }
        }
    }
    if (presses > last_presses) {
        for (int k = last_presses; k < presses; ++k) press_times_s.push_back(t);
        if (first_press_time_s < 0.0) first_press_time_s = t;
        last_press_time_s = t;
        last_presses = presses;
    }
    if (dispensed > last_dispensed) {
        for (int k = last_dispensed; k < dispensed; ++k) dispense_times_s.push_back(t);
        last_dispensed = dispensed;
    }
}

std::string ScenarioRunner::report_json(const Brain& brain) const {
    const BrainMetrics& m = brain.metrics;
    const Arena& a = brain.arena;
    std::ostringstream o;
    o << std::fixed << std::setprecision(5);
    o << "{\n";
    o << "  \"scenario\": \"" << name << "\",\n";
    o << "  \"sim_time_s\": " << (brain.time_ms * 0.001) << ",\n";
    o << "  \"neurons\": " << brain.neurons.n << ",\n";
    o << "  \"active_synapses\": " << brain.synapses.active_count << ",\n";
    o << "  \"memory_encodes\": " << m.memory_encodes << ",\n";
    o << "  \"recalls\": " << m.recalls << ",\n";
    o << "  \"goal_x\": " << m.goal_x << ", \"goal_y\": " << m.goal_y << ",\n";
    o << "  \"goal_est_x\": " << m.goal_est_x << ", \"goal_est_y\": " << m.goal_est_y << ",\n";
    o << "  \"recall_drive\": " << m.recall_drive << ",\n";
    o << "  \"sleep_transitions\": " << m.sleep_transitions << ",\n";
    o << "  \"wake_transitions\": " << m.wake_transitions << ",\n";
    o << "  \"sleep_ticks\": " << m.sleep_ticks << ", \"awake_ticks\": " << m.awake_ticks << ",\n";
    o << "  \"replay_events\": " << m.replay_events << ",\n";
    o << "  \"structural_adds\": " << m.structural_adds << ", \"structural_removes\": " << m.structural_removes << ",\n";
    o << "  \"newborn_count\": " << m.newborn_count << ",\n";
    o << "  \"dopamine\": " << m.dopamine << ", \"acetylcholine\": " << m.acetylcholine << ",\n";
    o << "  \"norepinephrine\": " << m.norepinephrine << ", \"serotonin\": " << m.serotonin << ",\n";
    o << "  \"cortisol\": " << m.cortisol << ", \"adenosine\": " << m.adenosine << ",\n";
    o << "  \"adeno_burden\": " << m.adeno_burden << ",\n";
    o << "  \"hunger\": " << m.hunger << ", \"pain\": " << m.pain << ", \"curiosity\": " << m.curiosity << ",\n";
    o << "  \"fatigue\": " << m.fatigue << ", \"prediction_error\": " << m.prediction_error << ",\n";
    o << "  \"gpi_rate\": " << m.gpi_rate << ", \"m1_rate\": " << m.m1_rate << ",\n";
    o << "  \"body_x\": " << a.x << ", \"body_y\": " << a.y << ", \"heading\": " << a.theta << ",\n";
    o << "  \"energy\": " << a.energy << ", \"integrity\": " << a.integrity << ",\n";
    o << "  \"food_eaten\": " << a.stats.food_eaten << ",\n";
    o << "  \"button_presses\": " << a.stats.button_presses << ",\n";
    o << "  \"food_dispensed\": " << a.stats.food_dispensed << ",\n";
    o << "  \"distance_travelled\": " << a.stats.distance_travelled << ",\n";
    o << "  \"total_pain\": " << a.stats.total_pain << ",\n";
    o << "  \"first_eat_time\": " << first_eat_time << ",\n";
    o << "  \"second_eat_time\": " << second_eat_time << ",\n";
    o << "  \"hidden_spawned\": " << hidden_spawned << ", \"hidden_eaten\": " << hidden_eaten << ",\n";
    o << "  \"hidden_latencies\": " << join_doubles(hidden_latencies) << ",\n";
    o << "  \"recall_distance_start\": " << join_doubles(recall_distance_start) << ",\n";
    o << "  \"press_times_s\": " << join_doubles(press_times_s, 3) << ",\n";
    o << "  \"eat_times_s\": " << join_doubles(eat_times_s, 3) << ",\n";
    o << "  \"first_press_time_s\": " << first_press_time_s << ",\n";
    o << "  \"last_press_time_s\": " << last_press_time_s << "\n";
    o << "}\n";
    return o.str();
}

void ScenarioRunner::write_report(const std::string& path, const Brain& brain) const {
    if (path.empty()) return;
    std::ofstream out(path);
    if (!out) return;
    out << report_json(brain);
}

}
