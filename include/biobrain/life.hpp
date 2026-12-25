#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include "biobrain/feed.hpp"
#include "biobrain/human.hpp"
#include "biobrain/neuro.hpp"
#include "biobrain/pc.hpp"
#include "biobrain/vision.hpp"
#include "biobrain/agent.hpp"
#include "biobrain/mind.hpp"
#include "biobrain/memory_store.hpp"
#include "biobrain/flesh.hpp"
#include "biobrain/speech.hpp"

namespace bio {

enum class LifeAct : uint8_t {
    Sleep = 0,
    Eat,
    Work,
    Study,
    Exercise,
    Social,
    Chores,
    Relax,
    Commute,
    WindDown,
    Computer,
    Count
};

const char* life_act_name(LifeAct a);

struct LifeDay {
    std::string date;
    std::string stage;
    int weekday = 0;
    int age_years = 0;
    bool focus = false;
    float temp_c = 16.0f;
    float precip = 0.0f;
    int sleep_min = 0;
    int minutes[static_cast<int>(LifeAct::Count)]{};
    int study_items = 0;
    int remembered_total = 0;
    double energy_end = 0.0;
    double mood_end = 0.0;
    double stress_end = 0.0;
    double health_end = 0.0;
    double fitness_end = 0.0;
    double money_end = 0.0;
    double sleep_debt_end = 0.0;
    double mastery_sum = 0.0;
    double brain_spikes = 0.0;
    double learned_synapses = 0.0;
    double reinforced = 0.0;
    double consolidated = 0.0;
    double edge_updates = 0.0;
    double rewires = 0.0;
    double learning_drive = 0.0;
    int skill_tasks = 0;
    double valence_end = 0.0;
    double arousal_end = 0.0;
    double self_prediction_error = 0.0;
    std::string feeling;
    std::string dominant_emotion;
    double core_temp_end = 0.0;
    double comfort_end = 0.0;
    double wound_end = 0.0;
};

struct LifeMilestone {
    int age_days = 0;
    std::string date;
    std::string text;
};

class LifeSim {
public:
    Config config;
    Feed feed;
    HumanBrain brain;
    PcHost pc;
    bool use_pc = false;
    VisualSystem vision;
    EyeDataset eyes;
    bool use_vision = false;
    NeuroSystem neuro;
    SkillEngine skills;
    ComputerAgent agent;
    AffectSystem affect;
    SelfModel self_model;
    Understanding understanding;
    LifeEngine engine;
    MemoryStore memory;
    Flesh flesh;
    bool memory_on = false;
    double learning_accel = 1.0;
    uint64_t speech_utterances = 0;
    uint64_t speech_words = 0;
    std::vector<SkillResult> artifacts;
    int skill_tasks = 0;
    int last_skill_focus = -1000;
    int scenes_seen = 0, vision_saccades = 0, vision_blinks = 0, vision_familiar = 0;
    double vision_conf_sum = 0.0, vision_nerve_spikes = 0.0;
    std::string last_scene_title, last_scene_label, last_study_title;
    std::vector<std::string> seen_scene_titles;
    double sleep_stage_min[5]{};
    int infections = 0, fevers = 0;
    bool was_sick = false;
    std::string start_iso;
    std::vector<LifeDay> days;
    std::vector<std::string> trace_lines;
    std::vector<std::string> year_lines;
    std::vector<LifeMilestone> milestones;
    std::vector<std::string> story;

    bool lifetime = false;
    int life_years = 85;
    int age_days = 0;
    bool alive = true;
    int death_age_days = -1;
    std::string death_cause;
    std::string person_name;
    int focus_days = 0;
    bool focus_today = true;
    double wall_s = 0.0;
    double pc_ops_total = 0.0;

    int day_index = 0;
    int minute = 0;
    double energy = 0.74;
    double hydration = 0.8;
    double health = 0.98;
    double fitness = 0.45;
    double hygiene = 0.85;
    double mood = 0.05;
    double stress = 0.12;
    double social = 0.55;
    double sleep_pressure = 0.18;
    double sleep_debt = 0.0;
    double money = 1500.0;
    double kcal = 1500.0;
    int steps_taken = 0;
    int social_contacts = 0;
    int sleep_sessions = 0;
    int chunks = 0;
    std::array<double, static_cast<int>(LifeAct::Count)> habit{};
    double minutes_done[static_cast<int>(LifeAct::Count)]{};
    double year_min[static_cast<int>(LifeAct::Count)]{};
    int year_study0 = 0;
    double year_money0 = 0.0;
    double year_sleep_min = 0.0;

    std::vector<std::string> mastery_topics;
    std::vector<double> mastery;
    std::vector<int> mastery_n;
    std::vector<int> seen;
    uint64_t study_items_total = 0;
    uint64_t remembered_total = 0;
    uint64_t slop_exposure = 0;
    uint64_t filtered_out = 0;
    uint64_t brainrot_blocked = 0;
    double neural_ms_total = 0.0;
    double awake_minutes_today = 0.0;
    double sleep_minutes_today = 0.0;
    double last_sleep_h = 0.0;
    double hourly_wage = 18.0;

    std::string stage = "adult";
    std::string track = "adult";
    int track_years = 0;
    int career_level = 0;
    int career_years = 0;
    double school_perf = 0.55;
    double career_perf = 0.5;
    std::string qualification;
    std::string top_domain;
    std::string job_title;
    double salary_annual = 0.0;
    double last_salary = 0.0;
    double pension_annual = 0.0;
    bool retired = false;
    bool has_partner = false;
    std::string partner_name;
    std::vector<std::string> kids;
    std::vector<int> kid_birth_days;
    bool homeowner = false;
    bool bachelor_done = false;
    bool cond_htn = false, cond_back = false, cond_heart = false;
    int work_minutes_today = 0;
    int school_minutes_today = 0;
    int exercise_minutes_today = 0;
    int day_study0 = 0;
    bool in_school_block = false;
    bool in_work_block = false;
    bool shell_tried_today = false;

    std::array<float, 10> sampled_motor{};
    double sampled_drive = 0.30;
    double sampled_da = 0.0;
    double sampled_fatigue = 0.12;
    double sampled_rate = 0.0;

    void initialize(const Config& cfg);
    void run(int n_days);
    void run_lifetime();
    void run_day(int di);
    LifeAct choose_act(bool weekend, bool work_block, bool school_block, bool lunch, bool wind, bool bedtime);
    void do_act(LifeAct act, int minutes);
    void study_action(LifeAct act, int minutes);
    Skill skill_for_topic(const std::string& text) const;
    void do_skill_task();
    void build_frame(LifeAct act);
    void update_habits(LifeAct act, double mood_before, double energy_before, double stress_before);
    void note_event(const std::string& text);
    void birthday_events(int di, double age);
    void record_year();
    void kill(const std::string& cause);
    void write_journal();
    void run_neuro(LifeAct act, int minutes);
    void see_scene(LifeAct act);
    const Image* pick_scene(LifeAct act);
    double age_years() const;
    double mastery_of(const std::string& topic) const;
    double& mastery_ref(const std::string& topic);
    double mastery_sum() const;
    double hour_of_day() const;
    std::string current_date() const;
    std::string report_json() const;
    std::string trace_json() const;
    void write_report(const std::string& path, const std::string& trace_path) const;
    void save_memory();
};

}
