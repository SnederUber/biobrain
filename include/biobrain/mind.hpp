#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "biobrain/feed.hpp"
#include "biobrain/tinynet.hpp"

namespace bio {

enum class Emotion : uint8_t { Joy = 0, Sadness, Fear, Anger, Surprise, Curiosity, Contentment, Love, Shame, Pride, Gratitude, Fatigue, Count };
const char* emotion_name(Emotion e);

struct Appraisal {
    double goal_congruence = 0.0;
    double novelty = 0.0;
    double threat = 0.0;
    double certainty = 0.5;
    double agency = 0.0;
    double norm = 0.0;
    double social_warmth = 0.0;
    double loss = 0.0;
    double energy = 0.7;
    double stress = 0.15;
    double drive = 0.3;
    double fatigue = 0.2;
    double during_sleep = 0.0;
    double neural_dopamine = 0.0;
    double neural_rate_hz = 0.0;
    double engram_density = 0.0;
    double hot_activity = 0.0;
};

struct AffectState {
    double valence = 0.0;
    double arousal = 0.3;
    double dominance = 0.5;
    double emotions[static_cast<int>(Emotion::Count)]{};
    double mood_tonic = 0.0;
    double mood_phasic = 0.0;
    double intensity() const;
    Emotion dominant() const;
    std::string feeling_words() const;
    std::string json() const;
};

class AffectSystem {
public:
    AffectState state;
    uint64_t updates = 0;
    double peak_valence = 0.0, trough_valence = 0.0;
    double sum_valence = 0.0;
    void reset();
    const AffectState& appraise(const Appraisal& a, double dt_hours);
    void rest(double dt_hours);
    double mean_valence() const { return updates > 0 ? sum_valence / double(updates) : 0.0; }
};

struct SelfInputs {
    double energy = 0.7, health = 0.9, fitness = 0.4, hygiene = 0.8, social = 0.5, stress = 0.15, mood = 0.0;
    double valence = 0.0, arousal = 0.3, drive = 0.3, fatigue = 0.2;
    int act_index = -1;
    double outcome = 0.0;
    double novelty = 0.0;
    double neural_dopamine = 0.0;
    double neural_rate_hz = 0.0;
    double engram_density = 0.0;
    double hot_activity = 0.0;
};

class SelfModel {
public:
    static constexpr int kDim = 24;
    static constexpr int kActs = 6;
    std::vector<float> self_vec;
    std::vector<float> prev_self_vec;
    std::vector<float> prev_act;
    TinyNet forward_model;
    TinyNet interpreter;
    double prediction_error = 0.0;
    double prediction_error_ema = 1.0;
    double agency_accuracy = 0.5;
    double self_consistency = 1.0;
    double brier = 0.25;
    double confidence_sum = 0.0;
    double valence_sum = 0.0;
    double abs_change_sum = 0.0;
    std::vector<std::array<double, 2>> metacog_samples;
    std::vector<double> valence_track;
    std::vector<std::array<double, 2>> need_hist;
    double lr_mult = 1.0;
    double trait_curiosity = 0.5, trait_sociability = 0.5, trait_activity = 0.5, trait_steadiness = 0.5, trait_openness = 0.5, trait_conscientiousness = 0.5;
    double last_neural_dopamine = 0.0, last_neural_rate_hz = 0.0, last_engram_density = 0.0, last_hot_activity = 0.0;
    double act_valence_sum[static_cast<int>(SelfModel::kActs)]{};
    int act_valence_n[static_cast<int>(SelfModel::kActs)]{};
    struct Chapter {
        double age_days = 0.0;
        std::string date;
        std::string text;
        double valence = 0.0;
    };
    std::vector<Chapter> narrative;
    int observations = 0;
    int reflections = 0;
    bool has_prev = false;
    uint64_t seed = 1;

    void init(uint64_t seed);
    void observe(const SelfInputs& in, const AffectState& aff);
    void chapter(double age_days, const std::string& date, const std::string& text, double valence);
    std::string self_description() const;
    std::vector<std::string> reflect_lines() const;
    std::vector<std::string> what_makes_me_feel() const;
    double reflectivity_index() const;
    std::string json() const;
};

enum class RelationType : uint8_t { IsA = 0, PartOf, Causes, UsedFor, Count };
const char* relation_name(RelationType t);

struct Relation {
    RelationType type = RelationType::IsA;
    std::string a, b;
    double weight = 1.0;
    std::string source;
};

struct Concept {
    std::string name;
    std::vector<float> vec;
    int count = 0;
};

struct ComprehendResult {
    bool understood = false;
    std::string question_type = "unknown";
    std::string answer;
    std::string explanation;
    double confidence = 0.0;
    std::vector<std::string> evidence;
    std::vector<std::pair<std::string, float>> related;
};

class Understanding {
public:
    const Feed* feed = nullptr;
    std::map<std::string, Concept> concepts;
    std::vector<Relation> relations;
    static constexpr int kDim = 24;
    TinyNet classifier;
    std::vector<std::string> labels;
    double classifier_accuracy = 0.0;
    double majority_baseline = 0.0;
    int train_n = 0, test_n = 0;
    uint64_t seed = 2026;
    std::string llm_note;
    double llm_accel = 1.0;

    void build(const Feed& feed, uint64_t seed, double accel = 1.0);
    void teach(RelationType type, const std::string& a, const std::string& b, double weight = 1.0, const std::string& source = "taught");
    bool is_a(const std::string& a, const std::string& b, int depth = 0) const;
    std::vector<std::string> is_a_chain(const std::string& a, const std::string& b) const;
    std::vector<std::pair<std::string, double>> causes_of(const std::string& b) const;
    std::vector<float> text_vec(const std::string& text) const;
    double similarity(const std::string& a, const std::string& b) const;
    std::vector<std::pair<std::string, float>> nearest(const std::string& term, size_t k) const;
    std::vector<std::pair<std::string, float>> nearest_vec(const std::vector<float>& v, size_t k, const std::string& exclude = "") const;
    std::string analogy(const std::string& x, const std::string& y, const std::string& z) const;
    ComprehendResult ask(const std::string& question) const;
    void train_classifier(const Feed& feed, double train_frac = 0.8, double accel = 1.0);
    std::string json() const;
};

struct LifeValues {
    double curiosity = 0.70;
    double health = 0.65;
    double social = 0.60;
    double security = 0.50;
    double calm = 0.50;
    double achievement = 0.60;
};

LifeValues parse_values(const std::string& text, const LifeValues& base);

class LifeEngine {
public:
    static constexpr int kActs = 6;
    static constexpr int kStateDim = 24;
    TinyNet policy;
    TinyNet critic;
    LifeValues values;
    double lr_mult = 1.0;
    uint64_t seed = 1;
    int choices = 0;
    int train_calls = 0;
    double reward_ema = 0.0;
    double value_ema = 0.0;
    double entropy_ema = 0.0;
    double advantage_ema = 0.0;
    int act_counts[static_cast<int>(LifeEngine::kActs)]{};
    double act_reward_sum[static_cast<int>(LifeEngine::kActs)]{};
    double act_prob_sum[static_cast<int>(LifeEngine::kActs)]{};
    double prob_samples = 0.0;
    std::vector<float> pending_state;
    std::vector<float> state_mean;
    int state_n = 0;
    double prob_ema[static_cast<int>(LifeEngine::kActs)]{};
    int pending_act = -1;
    bool has_pending = false;
    float pending_value = 0.0f;

    void init(uint64_t seed, const LifeValues& v);
    static int policy_index(int life_act);
    std::vector<float> make_state(double energy, double hydration, double health, double fitness, double hygiene, double social,
                                  double stress, double sleep_pressure, double sleep_debt, double mood, double valence, double arousal,
                                  double drive, double fatigue, double age_years, double hour, double weekend, double retired) const;
    double utility(const std::vector<float>& s) const;
    double reward_for(const std::vector<float>& prev, const std::vector<float>& next, int pidx) const;
    double policy_prob(const std::vector<float>& state, int pidx) const;
    std::vector<float> logits(const std::vector<float>& state) const;
    void set_pending(const std::vector<float>& state, int pidx);
    void observe(const std::vector<float>& next_state, bool had_pending);
    std::string act_name(int pidx) const;
    std::string priorities_json() const;
    std::string json() const;
};

}
