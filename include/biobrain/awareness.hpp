#pragma once

#include <string>
#include <vector>
#include "biobrain/memory_store.hpp"
#include "biobrain/mind.hpp"
#include "biobrain/workspace.hpp"

namespace bio {

struct Indicator {
    std::string name;
    double value = 0.0;
    std::string detail;
};

struct TheoryRow {
    std::string theory;
    std::string status;
    double score = 0.0;
    std::string note;
};

struct AwarenessReport {
    std::vector<Indicator> indicators;
    std::vector<TheoryRow> theories;
    double functional_score = 0.0;
    double network_integration = 0.0;
    double network_differentiation = 0.0;
    double phi_proxy = 0.0;
    std::string verdict;
    std::string json() const;
};

AwarenessReport assess_awareness(const GlobalWorkspace& ws, const SelfModel& self, const AffectSystem& affect,
                                 const Understanding& und, const MemoryStore* mem);

}
