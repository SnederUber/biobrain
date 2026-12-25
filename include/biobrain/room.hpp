#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "biobrain/agent.hpp"
#include "biobrain/config.hpp"
#include "biobrain/create.hpp"
#include "biobrain/mind.hpp"
#include "biobrain/memory_store.hpp"
#include "biobrain/speech.hpp"
#include "biobrain/workspace.hpp"

namespace bio {

struct RoomDay {
    int day = 0;
    std::string date;
    double wall_s = 0.0;
    int tasks = 0, passed = 0;
    double reward = 0.0;
    std::string feeling;
    double valence = 0.0;
    std::string skill_kind;
    bool skill_ok = false;
    std::string question_asked;
    bool question_ok = false;
    std::string phenomenon;
    bool discovery_ok = false;
    std::string discovered;
    double discovery_r2 = 0.0;
    std::string synth_task;
    bool synth_ok = false;
    std::string synth_pipeline;
    std::string invention_title;
    double invention_novelty = 0.0, invention_score = 0.0;
    bool retention_ok = false;
    std::string retention_detail;
    std::string taught;
    int memory_episodes = 0, memory_facts = 0, lexicon = 0;
    double reflectivity = 0.0;
    uint64_t ws_ignitions = 0;
    std::string inner_voice;
};

class Room {
public:
    Config config;
    Feed feed;
    Understanding und;
    MemoryStore mem;
    PcHost pc;
    SkillEngine skills;
    ProgramSynthesizer synth;
    EquationFinder eq;
    Inventor inv;
    AffectSystem affect;
    SelfModel self;
    GlobalWorkspace ws;
    std::string dir;
    std::string root_name;
    bool use_pc = false;
    uint64_t seed = 1;
    double accel = 1.0;
    double wall_s = 0.0;
    std::vector<RoomDay> days;
    std::vector<std::string> taught_questions;
    std::vector<std::string> taught_notes;
    std::vector<Invention> top_inventions;

    void initialize(const Config& cfg);
    void run_day(int di);
    void run(int n_days);
    std::string day_json(const RoomDay& d) const;
    std::string report_json() const;
};

}
