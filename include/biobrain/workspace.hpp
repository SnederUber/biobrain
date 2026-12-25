#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bio {

struct WsItem {
    std::string module;
    std::string content;
    double salience = 0.0;
};

struct WsIgnition {
    uint64_t cycle = 0;
    std::string module;
    std::string broadcast;
    std::string voice;
    double salience = 0.0;
    std::vector<std::string> coalition;
};

class GlobalWorkspace {
public:
    std::vector<WsItem> inbox;
    std::vector<WsIgnition> history;
    std::vector<std::vector<WsItem>> trace;
    std::string current_broadcast;
    std::string attention_target;
    std::string current_voice;
    double attention = 0.0;
    double threshold = 0.35;
    uint64_t cycles = 0, ignitions = 0;
    uint64_t thalamocortical_feedbacks = 0;
    int recurrent_rounds = 3;

    void reset();
    void submit(const std::string& module, const std::string& content, double salience);
    bool ignite(const std::string& self_reflection = "");
    void record_thalamocortical_feedback() { ++thalamocortical_feedbacks; }
    std::string last_voice() const { return current_voice; }
    std::string status_json() const;
};

}
