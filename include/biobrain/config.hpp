#pragma once

#include <cmath>
#include <cstdint>
#include <string>

namespace bio {

enum class RunMode : uint8_t {
    Auto = 0,
    Explicit = 1,
    Tiered = 2
};

struct Config {
    uint64_t neurons = 100000000000ull;
    uint32_t synapse_capacity = 0;
    uint32_t initial_syn_per_neuron = 350;
    uint32_t grid = 256;
    uint64_t seed = 1337;
    bool viewer = false;
    bool require_cuda = false;
    bool disable_cuda = false;
    bool print_memory = true;
    bool quiet = false;
    bool memory_map_only = false;
    bool ablate_dopamine = false;
    bool ablate_acetylcholine = false;
    uint16_t port = 8080;
    double duration_s = 0.0;
    double realtime_factor = 1.0;
    double chem_dt_ms = 20.0;
    double checkpoint_every_s = 0.0;
    uint32_t threads = 0;
    std::string scenario = "free";
    std::string load_path;
    std::string save_path;
    std::string report_path;
    std::string web_root = "web";
    double viewer_fps = 30.0;

    RunMode mode = RunMode::Auto;
    double vram_gb = 80.0;
    double scale = 1.0;
    double plan_speed = 2.0;
    double bw_gbs = 0.0;
    double tflops = 0.0;
    uint64_t hot_neurons = 0;
    uint64_t warm_neurons = 0;
    bool hot_set = false;
    bool warm_set = false;
    uint32_t modules = 0;
    uint32_t degree = 16;
    uint32_t warm_fanout = 64;
    uint32_t hot_fanout = 32;
    uint32_t hot_block = 256;
    uint32_t warm_delay = 8;
    uint32_t hot_delay = 8;
    double warm_rate_hz = 2.0;
    double hot_rate_hz = 2.0;
    double mf_dt_ms = 2.0;
    double promote_every_ms = 100.0;
    bool human_atlas = true;
    std::string atlas = "cortex";
    std::string gpu;
    double learn_ratio = 8766.0;
    double learn_years_target = 0.0;
    double learn_wall_hours = 3.0;
    uint32_t learn_slots = 8;
    double learn_every_ms = 20.0;
    uint32_t life_days = 0;
    std::string feed_dir = "data/feed";
    std::string start_date = "2026-01-01";
    double life_neural_ms = 100.0;
    std::string work_role;
    std::string business = "bakery";
    double shift_hours = 9.0;
    std::string tasks_path;
    std::string work_output;
    std::string ask;
    std::string brief;
    double shift_neural_ms = 100.0;
    uint32_t work_days = 1;
    uint32_t life_years = 0;
    double life_speed = 0.0;
    uint32_t life_focus_every = 30;
    std::string pc_dir;
    bool pc_desktop = false;
    std::string eye_dir = "data/eyes";
    std::string see_image;
    std::string skill_request;
    std::string skill_kind;
    bool computer_use = false;
    std::string computer_actions;
    std::string values;
    std::string mind_question;
    std::string memory_dir;
    std::string say_text;
    bool chat = false;
    std::string voice_path;
    bool speak = false;
    uint32_t room_days = 0;
    std::string room_dir = "room";
    std::string invent_brief;
    std::string discover_target;
};

Config parse_config(int argc, char** argv);
std::string usage_text();
void validate_config(Config& cfg);
inline double learn_accel(double ratio) {
    if (ratio <= 8766.0) return 1.0;
    return std::min(200.0, std::pow(ratio / 8766.0, 0.25));
}
bool is_tiered(const Config& cfg);
uint64_t usable_vram_bytes(const Config& cfg);

}
