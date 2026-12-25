#include "biobrain/feed.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>

namespace bio {

namespace {

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

std::string lower(const std::string& s) {
    std::string o = s;
    for (char& c : o) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return o;
}

std::string json_string(const std::string& line, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return {};
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return {};
    ++p;
    while (p < line.size() && is_space(line[p])) ++p;
    if (p >= line.size() || line[p] != '"') return {};
    ++p;
    std::string out;
    while (p < line.size()) {
        char c = line[p++];
        if (c == '"') break;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (p >= line.size()) break;
        const char e = line[p++];
        switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (p + 4 > line.size()) break;
                unsigned cp = 0;
                for (int i = 0; i < 4; ++i) {
                    const char h = line[p++];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= unsigned(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= unsigned(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= unsigned(h - 'A' + 10);
                }
                if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= line.size() && line[p] == '\\' && line[p + 1] == 'u') {
                    p += 2;
                    unsigned lo = 0;
                    for (int i = 0; i < 4; ++i) {
                        const char h = line[p++];
                        lo <<= 4;
                        if (h >= '0' && h <= '9') lo |= unsigned(h - '0');
                        else if (h >= 'a' && h <= 'f') lo |= unsigned(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') lo |= unsigned(h - 'A' + 10);
                    }
                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                }
                if (cp < 0x80u) out.push_back(char(cp));
                else if (cp < 0x800u) {
                    out.push_back(char(0xC0u | (cp >> 6)));
                    out.push_back(char(0x80u | (cp & 0x3Fu)));
                } else if (cp < 0x10000u) {
                    out.push_back(char(0xE0u | (cp >> 12)));
                    out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
                    out.push_back(char(0x80u | (cp & 0x3Fu)));
                } else {
                    out.push_back(char(0xF0u | (cp >> 18)));
                    out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
                    out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
                    out.push_back(char(0x80u | (cp & 0x3Fu)));
                }
                break;
            }
            default: out.push_back(e); break;
        }
    }
    return out;
}

double json_number(const std::string& s, const std::string& key, double def) {
    const std::string pat = "\"" + key + "\"";
    size_t p = s.find(pat);
    if (p == std::string::npos) return def;
    p = s.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < s.size() && is_space(s[p])) ++p;
    char* end = nullptr;
    const double v = std::strtod(s.c_str() + p, &end);
    if (end == s.c_str() + p) return def;
    return v;
}

std::string brace_object(const std::string& s, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    size_t p = s.find(pat);
    if (p == std::string::npos) return {};
    p = s.find('{', p + pat.size());
    if (p == std::string::npos) return {};
    int depth = 0;
    for (size_t i = p; i < s.size(); ++i) {
        if (s[i] == '{') ++depth;
        else if (s[i] == '}') {
            --depth;
            if (depth == 0) return s.substr(p, i - p + 1);
        }
    }
    return {};
}

std::vector<std::string> json_string_array(const std::string& s, const std::string& key) {
    std::vector<std::string> out;
    const std::string pat = "\"" + key + "\"";
    size_t p = s.find(pat);
    if (p == std::string::npos) return out;
    p = s.find('[', p + pat.size());
    if (p == std::string::npos) return out;
    const size_t end = s.find(']', p);
    if (end == std::string::npos) return out;
    size_t i = p;
    while (i < end) {
        const size_t q0 = s.find('"', i);
        if (q0 == std::string::npos || q0 >= end) break;
        const size_t q1 = s.find('"', q0 + 1);
        if (q1 == std::string::npos || q1 > end) break;
        out.push_back(s.substr(q0 + 1, q1 - q0 - 1));
        i = q1 + 1;
    }
    return out;
}

std::vector<double> json_number_array(const std::string& s, const std::string& key) {
    std::vector<double> out;
    const std::string pat = "\"" + key + "\"";
    size_t p = s.find(pat);
    if (p == std::string::npos) return out;
    p = s.find('[', p + pat.size());
    if (p == std::string::npos) return out;
    size_t end = s.find(']', p);
    if (end == std::string::npos) return out;
    std::string body = s.substr(p + 1, end - p - 1);
    for (char& c : body) {
        if (c == ',') c = ' ';
        if (c == 'n' || c == 'u' || c == 'l') c = ' ';
    }
    std::istringstream is(body);
    double v = 0.0;
    while (is >> v) out.push_back(v);
    return out;
}

const std::set<std::string>& stopwords() {
    static const std::set<std::string> s = {
        "that", "this", "with", "from", "have", "were", "been", "which", "their", "there", "where",
        "would", "could", "should", "about", "into", "over", "under", "between", "after", "before",
        "during", "through", "while", "because", "other", "another", "these", "those", "such", "than",
        "then", "also", "only", "more", "most", "some", "many", "much", "very", "just", "like", "made",
        "make", "used", "uses", "using", "first", "second", "time", "year", "years", "often", "known",
        "called", "world", "within", "without", "against", "among", "around", "well", "when", "what",
        "which", "will", "each", "both", "they", "them", "your", "yourself", "does", "being", "same",
        "part", "parts", "form", "forms", "based", "include", "includes", "including", "however",
        "although", "since", "until", "upon", "onto", "toward", "towards", "every", "either", "neither"
    };
    return s;
}

int count_occ(const std::string& hay, const std::string& needle, int cap) {
    int n = 0;
    size_t p = 0;
    while (n < cap) {
        p = hay.find(needle, p);
        if (p == std::string::npos) break;
        ++n;
        p += needle.size();
    }
    return n;
}

}

bool Feed::is_brainrot(const std::string& text) {
    const std::string t = lower(text);
    static const char* bad[] = {
        "tiktok", "shorts/", "/shorts", "youtube.com/shorts", "instagram", "snapchat", "twitch.tv",
        "threads.net", "x.com/", "twitter.com", "reddit.com", "brainrot", "brain rot", "skibidi",
        "clickbait", "you won't believe", "you wont believe", "gone wrong", "#shorts", "onlyfans",
        "prank", "gossip", "nsfw", "doomscroll", "reels", "virality", "engagement bait", "meme",
        "influencer", "drama alert", "reaction video", "unboxing"
    };
    for (const char* b : bad) {
        if (t.find(b) != std::string::npos) return true;
    }
    int letters = 0, upper = 0, bangs = 0;
    for (char c : text) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
            ++letters;
            if (c >= 'A' && c <= 'Z') ++upper;
        }
        if (c == '!') ++bangs;
    }
    if (letters >= 12 && upper * 10 > letters * 6) return true;
    if (bangs >= 3) return true;
    return false;
}

std::vector<std::string> Feed::tokenize(const std::string& text) {
    std::vector<std::string> out;
    const std::string t = lower(text);
    std::string cur;
    auto flush = [&]() {
        if (cur.size() >= 4 && cur.size() <= 24) {
            bool digits = true;
            for (char c : cur) if (c < '0' || c > '9') { digits = false; break; }
            if (!digits && stopwords().count(cur) == 0) out.push_back(cur);
        }
        cur.clear();
    };
    for (char c : t) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) cur.push_back(c);
        else flush();
    }
    flush();
    return out;
}

void Feed::build_idf() {
    idf.clear();
    std::map<std::string, int> df;
    for (const auto& it : items) {
        std::set<std::string> seen;
        for (const auto& t : it.terms) {
            if (seen.insert(t).second) ++df[t];
        }
    }
    const double n = double(items.size()) + 1.0;
    for (const auto& kv : df) idf[kv.first] = std::log(n / (double(kv.second) + 1.0)) + 1.0;
}

bool Feed::load_file(const std::string& path, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open curated feed: " + path;
        return false;
    }
    loaded_from = path;
    rejected_slop = 0;
    std::string line;
    std::set<std::string> ids;
    while (std::getline(f, line)) {
        if (line.size() < 8) continue;
        FeedItem it;
        it.id = json_string(line, "id");
        it.title = json_string(line, "title");
        it.domain = json_string(line, "domain");
        it.url = json_string(line, "url");
        it.topic = json_string(line, "topic");
        it.extract = json_string(line, "extract");
        it.fetched = json_string(line, "fetched");
        it.words = int(json_number(line, "words", 0));
        it.reading_s = int(json_number(line, "reading_s", 0));
        if (it.id.empty() || it.title.empty() || it.extract.size() < 40) continue;
        if (is_brainrot(it.url + " " + it.title + " " + it.domain)) {
            ++rejected_slop;
            continue;
        }
        if (!ids.insert(it.id).second) continue;
        if (it.reading_s <= 0) it.reading_s = std::max(5, int(it.words / 3.3));
        it.terms = tokenize(it.title + " " + it.title + " " + it.topic + " " + it.extract);
        items.push_back(std::move(it));
    }
    if (items.empty()) {
        err = "curated feed has no usable items: " + path;
        return false;
    }
    build_idf();
    return true;
}

bool Feed::load_weather_json(const std::string& text) {
    Weather w;
    w.city = json_string(text, "city");
    if (w.city.empty()) w.city = "home";
    const std::string cur = brace_object(text, "current");
    if (!cur.empty()) {
        w.t_now = float(json_number(cur, "temperature_2m", 15.0));
        w.humidity = float(json_number(cur, "relative_humidity_2m", 55.0));
        w.code = int(json_number(cur, "weather_code", 0.0));
    }
    const std::string daily = brace_object(text, "daily");
    if (!daily.empty()) {
        auto dates = json_string_array(daily, "time");
        auto tmax = json_number_array(daily, "temperature_2m_max");
        auto tmin = json_number_array(daily, "temperature_2m_min");
        auto pr = json_number_array(daily, "precipitation_probability_max");
        for (size_t i = 0; i < dates.size(); ++i) {
            WeatherDay d;
            d.date = dates[i];
            if (i < tmax.size() && tmax[i] == tmax[i]) d.tmax = float(tmax[i]);
            if (i < tmin.size() && tmin[i] == tmin[i]) d.tmin = float(tmin[i]);
            if (i < pr.size() && pr[i] == pr[i]) d.precip = float(pr[i]);
            w.days.push_back(d);
        }
    }
    w.valid = true;
    weather = w;
    return true;
}

bool Feed::load_weather(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    return load_weather_json(ss.str());
}

bool Feed::load(const std::string& dir, std::string& err) {
    std::string base = dir;
    while (!base.empty() && (base.back() == '/' || base.back() == '\\')) base.pop_back();
    if (!load_file(base + "/curated.jsonl", err)) return false;
    load_weather(base + "/weather.json");
    return true;
}

const WeatherDay* Feed::weather_for(const std::string& iso_date) const {
    for (const auto& d : weather.days) if (d.date == iso_date) return &d;
    return nullptr;
}

float Feed::climate_temp(const std::string& iso_date) const {
    int y = 2026, m = 1, d = 1;
    if (iso_date.size() >= 10) {
        y = std::atoi(iso_date.substr(0, 4).c_str());
        m = std::atoi(iso_date.substr(5, 2).c_str());
        d = std::atoi(iso_date.substr(8, 2).c_str());
    }
    (void)y;
    static const int mdays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int doy = d;
    for (int i = 0; i < 12 && i < m - 1; ++i) doy += mdays[i];
    const double ph = 2.0 * 3.141592653589793 * (double(doy) - 200.0) / 365.0;
    return float(10.5 + 12.5 * std::cos(ph));
}

float Feed::temp_for(const std::string& iso_date) const {
    if (const WeatherDay* w = weather_for(iso_date)) return 0.5f * (w->tmax + w->tmin);
    return climate_temp(iso_date);
}

float Feed::precip_for(const std::string& iso_date) const {
    if (const WeatherDay* w = weather_for(iso_date)) return w->precip;
    return 0.0f;
}

std::vector<size_t> Feed::retrieve(const std::vector<std::string>& q, size_t k, std::vector<float>* scores) const {
    std::vector<std::pair<float, size_t>> scored;
    std::set<std::string> seen;
    const double fallback_idf = std::log(double(items.size()) + 1.0) + 1.0;
    for (const auto& t : q) {
        if (!seen.insert(t).second) continue;
    }
    for (size_t i = 0; i < items.size(); ++i) {
        const FeedItem& it = items[i];
        const std::string title_l = lower(it.title);
        const std::string topic_l = lower(it.topic);
        const std::string ext_l = lower(it.extract);
        double sc = 0.0;
        for (const auto& t : seen) {
            auto idf_it = idf.find(t);
            const double w = idf_it != idf.end() ? idf_it->second : 0.6 * fallback_idf;
            double hit = 0.0;
            hit += 3.0 * count_occ(title_l, t, 1);
            hit += 1.5 * count_occ(topic_l, t, 1);
            hit += 1.0 * count_occ(ext_l, t, 3);
            if (hit <= 0.0 && t.size() >= 6) {
                const std::string stem = t.substr(0, t.size() - 1);
                hit += 0.5 * count_occ(ext_l, stem, 2);
            }
            sc += w * hit;
        }
        if (sc > 0.01) scored.emplace_back(float(sc), i);
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    if (scored.size() > k) scored.resize(k);
    std::vector<size_t> out;
    if (scores) scores->clear();
    for (const auto& p : scored) {
        out.push_back(p.second);
        if (scores) scores->push_back(p.first);
    }
    return out;
}

}
