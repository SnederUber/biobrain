#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include "biobrain/feed.hpp"
#include "biobrain/mind.hpp"

namespace bio {

struct Dataset {
    std::vector<std::string> names;
    std::vector<std::vector<double>> cols;
    size_t rows() const { return cols.empty() ? 0 : cols[0].size(); }
};

Dataset parse_csv(const std::string& text);

struct DiscoveredLaw {
    bool ok = false;
    std::string target;
    std::string formula;
    double train_r2 = 0.0;
    double test_r2 = 0.0;
    double max_rel_err = 0.0;
    double intercept = 0.0;
    int terms = 0;
    int n_train = 0, n_test = 0;
    std::vector<int> kinds;
    std::vector<int> col_a;
    std::vector<int> col_b;
    std::vector<double> coef;
    std::vector<std::string> feature_names;
    double eval(const std::vector<double>& x) const;
    std::string json() const;
};

class EquationFinder {
public:
    DiscoveredLaw discover(const Dataset& data, const std::string& target_name = "", uint64_t seed = 1) const;
};

struct LabLog {
    std::vector<std::vector<double>> inputs;
    std::vector<double> outputs;
};

DiscoveredLaw lab_discover(const std::string& phenomenon, int n_experiments, uint64_t seed, LabLog* log = nullptr);
std::vector<std::string> lab_phenomena();

struct SynthTask {
    std::string name;
    std::string description;
    std::vector<std::pair<std::vector<int>, std::vector<int>>> examples;
    std::vector<std::pair<std::vector<int>, std::vector<int>>> hidden;
};

struct SynthResult {
    bool ok = false;
    std::string task;
    std::string pipeline;
    std::string python;
    int visible_passed = 0, visible_total = 0;
    int hidden_passed = 0, hidden_total = 0;
    int candidates = 0;
    std::string json() const;
};

class ProgramSynthesizer {
public:
    SynthResult synthesize(const SynthTask& task, int max_depth = 3) const;
    static std::vector<SynthTask> builtin_tasks();
};

struct Invention {
    std::string title;
    std::string brief;
    std::string mechanism;
    std::string prediction;
    std::vector<std::string> parts;
    std::vector<std::string> evidence;
    double novelty = 0.0;
    double plausibility = 0.0;
    double score = 0.0;
    std::string json() const;
};

class Inventor {
public:
    const Feed* feed = nullptr;
    Understanding* und = nullptr;
    std::vector<Invention> invent(const std::string& brief, int n, uint64_t seed) const;
};

}
