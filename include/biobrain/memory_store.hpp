#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace bio {

struct Episode {
    std::string id;
    std::string date;
    double age_days = 0.0;
    std::string kind = "event";
    std::string text;
    std::string emotion;
    double valence = 0.0;
    double importance = 0.5;
    std::string tags;
    int hits = 0;
    std::string last_recalled;
};

struct SemanticFact {
    std::string a;
    std::string rel;
    std::string b;
    double weight = 1.0;
    std::string source;
};

struct LexWord {
    std::string word;
    int count = 0;
    std::string first_date;
};

class MemoryStore {
public:
    std::vector<Episode> episodes;
    std::vector<SemanticFact> facts;
    std::map<std::string, LexWord> lexicon;
    std::map<std::string, std::string> profile;
    double accel = 1.0;
    uint64_t next_id = 1;
    uint64_t total_added = 0, total_recalled = 0, consolidations = 0, pruned = 0, replays = 0;
    std::string loaded_from;

    bool load(const std::string& dir, std::string& err);
    bool save(const std::string& dir, std::string& err) const;
    std::string add_episode(const std::string& kind, const std::string& text, const std::string& date, double age_days,
                            double importance, const std::string& emotion = "", double valence = 0.0, const std::string& tags = "");
    void add_fact(const std::string& a, const std::string& rel, const std::string& b, double weight = 1.0, const std::string& source = "");
    bool has_fact(const std::string& a, const std::string& rel, const std::string& b) const;
    void add_words(const std::string& text, const std::string& date);
    void set_profile(const std::string& key, const std::string& value);
    std::string get_profile(const std::string& key, const std::string& def = "") const;
    void consolidate(uint64_t seed, size_t max_episodes = 6000);
    std::vector<const Episode*> recall(const std::string& query, size_t k, const std::string& today = "") const;
    void mark_recalled(const std::string& id, const std::string& date);
    size_t count_kind(const std::string& kind) const;
    std::vector<std::string> recent_digest(size_t n) const;
    std::string json() const;
    static std::vector<std::string> tokens(const std::string& s);
};

}
