#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include "biobrain/brain.hpp"
#include "biobrain/config.hpp"

namespace bio {

class ScenarioRunner {
public:
    std::string name = "free";
    int stage = 0;
    double default_duration_s = 0.0;

    float cache_x = 4.8f;
    float cache_y = 3.4f;
    float distractor_x = 8.4f;
    float distractor_y = 8.6f;
    int cache_food_id = -1;
    int distractor_food_id = -1;
    int phase = 0;
    int hidden_spawned = 0;
    int hidden_eaten = 0;
    bool hidden_pending = false;
    double hidden_spawn_time = -1.0;
    double first_eat_time = -1.0;
    double second_eat_time = -1.0;
    double first_away_time = -1.0;
    std::vector<double> hidden_latencies;
    std::vector<double> recall_distance_start;

    float button_x = 4.8f;
    float button_y = 5.0f;
    double stage3_start_time = -1.0;
    std::vector<double> press_times_s;
    std::vector<double> eat_times_s;
    std::vector<double> dispense_times_s;
    double first_press_time_s = -1.0;
    double last_press_time_s = -1.0;

    int last_food_eaten = 0;
    int last_presses = 0;
    int last_dispensed = 0;
    int last_dispense_times = 0;
    bool initialized = false;

    void initialize(Brain& brain, const Config& cfg);
    void step(Brain& brain, const Config& cfg);
    double duration_for(const Config& cfg) const;
    std::string report_json(const Brain& brain) const;
    void write_report(const std::string& path, const Brain& brain) const;
};

}
