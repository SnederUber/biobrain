#include "biobrain/memory_store.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

namespace bio {

namespace {

std::string esc_field(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '\\') o += "\\\\";
        else if (c == '\t') o += "\\t";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else o.push_back(c);
    }
    return o;
}

std::string unesc_field(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '\\' || i + 1 >= s.size()) { o.push_back(s[i]); continue; }
        const char n = s[++i];
        if (n == 't') o.push_back('\t');
        else if (n == 'n') o.push_back('\n');
        else if (n == 'r') o.push_back('\r');
        else o.push_back(n);
    }
    return o;
}

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    for (size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '\\' && i + 1 < line.size()) { cur.push_back(line[i]); cur.push_back(line[++i]); }
        else if (line[i] == '\t') { out.push_back(unesc_field(cur)); cur.clear(); }
        else cur.push_back(line[i]);
    }
    out.push_back(unesc_field(cur));
    return out;
}

std::string jstr(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else if (static_cast<unsigned char>(c) < 0x20) o.push_back(' ');
        else o.push_back(c);
    }
    return o;
}

bool is_stop(const std::string& w) {
    static const std::set<std::string> sw = {"the", "and", "for", "are", "but", "not", "you", "all", "can", "her", "was", "one", "our", "out",
                                             "his", "has", "had", "how", "who", "what", "why", "when", "where", "this", "that", "with", "from",
                                             "they", "them", "their", "there", "have", "will", "would", "could", "should", "about", "into",
                                             "your", "yours", "its", "it's", "did", "does", "done", "was", "were", "been", "being", "than",
                                             "then", "also", "very", "just", "like", "tell", "know", "remember", "recall", "please", "you"};
    return sw.count(w) != 0;
}

}

std::vector<std::string> MemoryStore::tokens(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) cur.push_back(char(std::tolower(static_cast<unsigned char>(c))));
        else if (!cur.empty()) { if (cur.size() >= 3 && !is_stop(cur)) out.push_back(cur); cur.clear(); }
    }
    if (cur.size() >= 3 && !is_stop(cur)) out.push_back(cur);
    return out;
}

bool MemoryStore::load(const std::string& dir, std::string& err) {
    err.clear();
    if (dir.empty()) return true;
    const std::filesystem::path p = std::filesystem::path(dir) / "memory.txt";
    if (!std::filesystem::exists(p)) return true;
    std::ifstream f(p, std::ios::binary);
    if (!f) { err = "cannot read memory file: " + p.string(); return false; }
    loaded_from = p.string();
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const auto fld = split_tabs(line);
        if (fld.empty()) continue;
        if (fld[0] == "EP" && fld.size() >= 11) {
            Episode e;
            e.id = fld[1];
            e.date = fld[2];
            e.age_days = std::atof(fld[3].c_str());
            e.kind = fld[4];
            e.emotion = fld[5];
            e.valence = std::atof(fld[6].c_str());
            e.importance = std::atof(fld[7].c_str());
            e.tags = fld[8];
            e.hits = std::atoi(fld[9].c_str());
            e.last_recalled = fld[10];
            e.text = fld.size() > 11 ? fld[11] : std::string();
            for (size_t k = 12; k < fld.size(); ++k) e.text += "\t" + fld[k];
            episodes.push_back(std::move(e));
        } else if (fld[0] == "SEM" && fld.size() >= 6) {
            SemanticFact s;
            s.rel = fld[1];
            s.a = fld[2];
            s.b = fld[3];
            s.weight = std::atof(fld[4].c_str());
            s.source = fld[5];
            facts.push_back(std::move(s));
        } else if (fld[0] == "LEX" && fld.size() >= 4) {
            LexWord l;
            l.word = fld[1];
            l.count = std::atoi(fld[2].c_str());
            l.first_date = fld[3];
            lexicon[l.word] = std::move(l);
        } else if (fld[0] == "PROF" && fld.size() >= 3) {
            profile[fld[1]] = fld[2];
        } else if (fld[0] == "META" && fld.size() >= 3) {
            if (fld[1] == "next_id") next_id = uint64_t(std::strtoull(fld[2].c_str(), nullptr, 10));
            else if (fld[1] == "total_added") total_added = uint64_t(std::strtoull(fld[2].c_str(), nullptr, 10));
            else if (fld[1] == "total_recalled") total_recalled = uint64_t(std::strtoull(fld[2].c_str(), nullptr, 10));
            else if (fld[1] == "consolidations") consolidations = uint64_t(std::strtoull(fld[2].c_str(), nullptr, 10));
            else if (fld[1] == "pruned") pruned = uint64_t(std::strtoull(fld[2].c_str(), nullptr, 10));
            else if (fld[1] == "replays") replays = uint64_t(std::strtoull(fld[2].c_str(), nullptr, 10));
        }
    }
    for (const auto& e : episodes) {
        const uint64_t idn = uint64_t(std::strtoull(e.id.c_str(), nullptr, 10));
        if (idn >= next_id) next_id = idn + 1;
    }
    return true;
}

bool MemoryStore::save(const std::string& dir, std::string& err) const {
    err.clear();
    if (dir.empty()) return true;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::filesystem::path p = std::filesystem::path(dir) / "memory.txt";
    std::ofstream f(p, std::ios::binary);
    if (!f) { err = "cannot write memory file: " + p.string(); return false; }
    f << "META\tnext_id\t" << next_id << "\n";
    f << "META\ttotal_added\t" << total_added << "\n";
    f << "META\ttotal_recalled\t" << total_recalled << "\n";
    f << "META\tconsolidations\t" << consolidations << "\n";
    f << "META\tpruned\t" << pruned << "\n";
    f << "META\treplays\t" << replays << "\n";
    for (const auto& kv : profile) f << "PROF\t" << esc_field(kv.first) << "\t" << esc_field(kv.second) << "\n";
    for (const auto& kv : lexicon) f << "LEX\t" << esc_field(kv.second.word) << "\t" << kv.second.count << "\t" << esc_field(kv.second.first_date) << "\n";
    for (const auto& s : facts) {
        f << "SEM\t" << esc_field(s.rel) << "\t" << esc_field(s.a) << "\t" << esc_field(s.b) << "\t" << s.weight << "\t"
          << esc_field(s.source) << "\n";
    }
    for (const auto& e : episodes) {
        std::string text = e.text;
        for (char& c : text) if (c == '\t') c = ' ';
        f << "EP\t" << esc_field(e.id) << "\t" << esc_field(e.date) << "\t" << e.age_days << "\t" << esc_field(e.kind) << "\t"
          << esc_field(e.emotion) << "\t" << e.valence << "\t" << e.importance << "\t" << esc_field(e.tags) << "\t" << e.hits << "\t"
          << esc_field(e.last_recalled) << "\t" << esc_field(text) << "\n";
    }
    return true;
}

std::string MemoryStore::add_episode(const std::string& kind, const std::string& text, const std::string& date, double age_days,
                                     double importance, const std::string& emotion, double valence, const std::string& tags) {
    Episode e;
    e.id = std::to_string(next_id++);
    e.kind = kind;
    e.text = text;
    e.date = date;
    e.age_days = age_days;
    e.importance = std::max(0.0, std::min(1.0, importance));
    e.emotion = emotion;
    e.valence = valence;
    e.tags = tags;
    episodes.push_back(e);
    ++total_added;
    return e.id;
}

void MemoryStore::add_fact(const std::string& a, const std::string& rel, const std::string& b, double weight, const std::string& source) {
    for (auto& f : facts) {
        if (f.a == a && f.rel == rel && f.b == b) {
            f.weight = std::min(5.0, std::max(f.weight, weight) + 0.25);
            return;
        }
    }
    facts.push_back({a, rel, b, weight, source});
}

bool MemoryStore::has_fact(const std::string& a, const std::string& rel, const std::string& b) const {
    for (const auto& f : facts) if (f.a == a && f.rel == rel && f.b == b) return true;
    return false;
}

void MemoryStore::add_words(const std::string& text, const std::string& date) {
    for (const auto& w : tokens(text)) {
        auto& l = lexicon[w];
        if (l.count == 0) { l.word = w; l.first_date = date; }
        ++l.count;
    }
    if (lexicon.size() > 20000) {
        std::vector<std::pair<int, std::string>> ord;
        for (const auto& kv : lexicon) ord.emplace_back(kv.second.count, kv.first);
        std::sort(ord.begin(), ord.end());
        for (size_t i = 0; i < ord.size() / 5; ++i) lexicon.erase(ord[i].second);
    }
}

void MemoryStore::set_profile(const std::string& key, const std::string& value) { profile[key] = value; }

std::string MemoryStore::get_profile(const std::string& key, const std::string& def) const {
    auto it = profile.find(key);
    return it == profile.end() ? def : it->second;
}

void MemoryStore::consolidate(uint64_t seed, size_t max_episodes) {
    ++consolidations;
    std::map<std::pair<std::string, std::string>, SemanticFact> merged;
    for (const auto& f : facts) {
        const auto key = std::make_pair(f.rel + "|" + f.a, f.b);
        auto it = merged.find(key);
        if (it == merged.end()) merged[key] = f;
        else it->second.weight = std::min(5.0, it->second.weight + f.weight * 0.5);
    }
    facts.clear();
    for (auto& kv : merged) facts.push_back(kv.second);
    if (episodes.size() > max_episodes) {
        std::vector<std::pair<double, size_t>> scored;
        for (size_t i = 0; i < episodes.size(); ++i) {
            const auto& e = episodes[i];
            const double s = e.importance * 2.0 + 0.35 * std::log1p(double(e.hits)) +
                             0.5 * double(hash_u64(seed ^ (uint64_t(i) * 0x9E3779B97F4A7C15ull + 0x5245504cull)) & 0xffffu) / 65535.0 +
                             (e.kind == "event" || e.kind == "chapter" ? 0.8 : 0.0);
            scored.emplace_back(s, i);
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        const size_t drop = episodes.size() - max_episodes + max_episodes / 10;
        std::set<size_t> gone;
        for (size_t i = 0; i < drop && i < scored.size(); ++i) gone.insert(scored[i].second);
        std::vector<Episode> keep;
        keep.reserve(episodes.size() - gone.size());
        for (size_t i = 0; i < episodes.size(); ++i) if (!gone.count(i)) keep.push_back(episodes[i]);
        pruned += gone.size();
        episodes = std::move(keep);
    }
    if (!episodes.empty()) {
        const size_t replay_n = std::min<size_t>(episodes.size(), size_t(std::min(64.0, 8.0 * std::max(1.0, accel))));
        for (size_t i = 0; i < replay_n; ++i) {
            const uint64_t h = hash_u64(seed ^ (uint64_t(i) * 0xBF58476D1CE4E5B9ull + uint64_t(consolidations) * 0x94D049BB133111EBull));
            Episode& e = episodes[size_t(h % episodes.size())];
            e.importance = std::min(1.0, e.importance + 0.01);
            ++replays;
        }
    }
    for (auto& kv : lexicon) if (kv.second.count > 1) kv.second.count = int(double(kv.second.count) * 0.995) + 1;
}

std::vector<const Episode*> MemoryStore::recall(const std::string& query, size_t k, const std::string& today) const {
    const auto qt = tokens(query);
    (void)today;
    std::vector<std::pair<double, size_t>> scored;
    for (size_t i = 0; i < episodes.size(); ++i) {
        const Episode& e = episodes[i];
        std::string hay = e.text + " " + e.tags + " " + e.kind + " " + e.emotion;
        for (char& c : hay) c = char(std::tolower(static_cast<unsigned char>(c)));
        double overlap = 0.0;
        for (const auto& t : qt) {
            if (hay.find(t) != std::string::npos) overlap += 1.0 + 0.25 * double(std::min<size_t>(3, t.size() / 4));
        }
        const double hit_bonus = qt.empty() ? 0.0 : overlap * 1.6;
        const double score = hit_bonus + 0.6 * e.importance + 0.08 * std::log1p(double(e.hits)) + 0.25 * (1.0 - e.importance) * 0.0;
        if (!qt.empty() && overlap <= 0.0) continue;
        scored.emplace_back(score, i);
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second > b.second); });
    std::vector<const Episode*> out;
    for (size_t i = 0; i < scored.size() && out.size() < k; ++i) out.push_back(&episodes[scored[i].second]);
    return out;
}

void MemoryStore::mark_recalled(const std::string& id, const std::string& date) {
    for (auto& e : episodes) {
        if (e.id == id) { ++e.hits; e.last_recalled = date; ++total_recalled; return; }
    }
}

size_t MemoryStore::count_kind(const std::string& kind) const {
    size_t n = 0;
    for (const auto& e : episodes) if (e.kind == kind) ++n;
    return n;
}

std::vector<std::string> MemoryStore::recent_digest(size_t n) const {
    std::vector<std::string> out;
    for (size_t i = episodes.size(); i > 0 && out.size() < n; --i) {
        const Episode& e = episodes[i - 1];
        out.push_back(e.date + ": " + e.text);
    }
    return out;
}

std::string MemoryStore::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(3);
    int ev = 0, conv = 0, note = 0, chap = 0;
    for (const auto& e : episodes) {
        if (e.kind == "event") ++ev;
        else if (e.kind == "conversation") ++conv;
        else if (e.kind == "note") ++note;
        else if (e.kind == "chapter") ++chap;
    }
    o << "{\"enabled\":true,\"file\":\"" << jstr(loaded_from) << "\",\"episodes\":" << episodes.size()
      << ",\"events\":" << ev << ",\"conversations\":" << conv << ",\"notes\":" << note << ",\"chapters\":" << chap
      << ",\"facts\":" << facts.size() << ",\"lexicon_words\":" << lexicon.size() << ",\"profile_keys\":" << profile.size()
      << ",\"total_added\":" << total_added << ",\"total_recalled\":" << total_recalled
      << ",\"consolidations\":" << consolidations << ",\"pruned\":" << pruned << ",\"replays\":" << replays << "}";
    return o.str();
}

}
