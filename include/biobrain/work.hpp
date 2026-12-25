#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "biobrain/feed.hpp"
#include "biobrain/human.hpp"
#include "biobrain/pc.hpp"
#include "biobrain/agent.hpp"

namespace bio {

enum class WorkAct : uint8_t { Serve = 0, Produce, Stock, Learn, Market, Rest, Count };

const char* work_act_name(WorkAct a);

struct BusinessSpec {
    std::string key;
    std::string name;
    std::string product;
    double price = 5.0;
    double unit_cost = 1.5;
    double rent_per_day = 40.0;
    double wage_per_hour = 18.0;
    double base_demand_per_hour = 4.0;
    double capacity_per_hour = 8.0;
    double weekend_factor = 1.05;
    double rain_factor = 0.9;
    std::vector<std::string> trade_terms;
};

struct WorkTask {
    std::string id;
    std::string question;
    std::string kind;
    bool done = false;
    bool refused = false;
    std::string answer;
    std::string source_title;
    std::string source_url;
    double confidence = 0.0;
    int day = 0;
    int slot = 0;
};

struct WorkOut {
    int day = 0;
    int slot = 0;
    std::string id;
    std::string kind;
    std::string question;
    std::string answer;
    std::string source_title;
    std::string source_url;
    double confidence = 0.0;
    bool refused = false;
    std::string skill;
    std::vector<std::string> files;
};

struct WorkDay {
    std::string date;
    int weekday = 0;
    float temp_c = 16.0f;
    float precip = 0.0f;
    double shift_hours = 0.0;
    double awake_continuous_h = 0.0;
    int orders_arrived = 0;
    int orders_served = 0;
    int orders_missed = 0;
    double revenue = 0.0;
    double costs = 0.0;
    double wage = 0.0;
    double profit = 0.0;
    double cash_end = 0.0;
    int tasks_done = 0;
    int learned_items = 0;
    double mastery_trade_end = 0.0;
    double reputation_end = 0.0;
    double brain_spikes = 0.0;
    double learned_synapses = 0.0;
    double consolidated = 0.0;
    double stress_end = 0.0;
    double energy_end = 0.0;
    int minutes[static_cast<int>(WorkAct::Count)]{};
    double sleep_consolidation_min = 0.0;
};

class WorkSim {
public:
    Config config;
    Feed feed;
    HumanBrain brain;
    PcHost pc;
    bool use_pc = false;
    BusinessSpec biz;
    std::string role;
    SkillEngine skills;
    ComputerAgent agent;
    bool studio = false;
    std::vector<SkillResult> artifacts;
    std::vector<WorkTask> tasks;
    std::vector<WorkOut> outputs;
    std::vector<WorkDay> days;
    std::vector<std::string> trace_lines;

    double cash = 500.0, revenue = 0.0, costs = 0.0, profit = 0.0, wage_total = 0.0;
    double inventory = 24.0, supplies = 50.0, reputation = 0.6, mastery_trade = 0.15, quality = 0.5;
    double marketing_boost = 0.0, stress = 0.08, energy = 0.85, sleep_debt = 0.3;
    int pending_demand = 0;
    double sell_buf = 0.0;
    double prod_acc = 0.0;
    int served_orders = 0, missed_orders = 0, produced = 0, learned_items = 0, refused_slop = 0;
    int customer_questions = 0;
    uint64_t slots_done = 0;
    double neural_ms = 0.0;
    double bias[static_cast<int>(WorkAct::Count)]{};
    std::vector<int> seen;
    std::vector<std::string> mastery_topics;
    std::vector<double> mastery;

    void initialize(const Config& cfg);
    void load_tasks(const std::string& path);
    void run();
    void run_day(int di);
    void run_single_ask();
    WorkAct choose_act(double hour, double progress);
    void make_studio_question(int di, int slot_i);
    void do_slot(WorkAct act, int di, int slot_i, double hour, double progress);
    bool answer_text(const std::string& question, WorkOut& out);
    void complete_task(size_t ti, int di, int slot_i);
    void make_customer_question(int di, int slot_i);
    void shift_sleep(int di, WorkDay& d);
    double mastery_of(const std::string& topic) const;
    double& mastery_ref(const std::string& topic);
    double avg_mastery() const;
    std::string results_jsonl() const;
    std::string report_json() const;
    std::string ask_json() const;
    void write_outputs() const;
};

}
