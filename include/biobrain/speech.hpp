#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "biobrain/feed.hpp"
#include "biobrain/memory_store.hpp"
#include "biobrain/mind.hpp"

namespace bio {

struct VoiceParams {
    double rate = 1.0;
    double pitch_hz = 120.0;
    double energy = 0.6;
    double contour = 0.0;
    double pause_ms = 140.0;
};

VoiceParams voice_from_affect(const AffectState& a);

struct Utterance {
    std::string reply;
    std::string intent;
    double confidence = 0.0;
    std::string feeling;
    VoiceParams voice;
    std::vector<std::string> memories;
    std::string notes;
};

class TextGen {
public:
    std::map<std::string, std::map<std::string, int>> next;
    std::vector<std::string> starters;
    void build(const Feed& feed);
    std::string generate(const std::string& seed_words, int max_words, uint64_t rng) const;
    size_t vocab() const { return next.size(); }
};

bool write_wav(const std::string& path, const std::vector<int16_t>& pcm, int sample_rate, std::string& err);
bool render_formant_wav(const std::string& text, const std::string& wav_path, const VoiceParams& vp, std::string& err);
bool synthesize_voice(const std::string& text, const std::string& wav_path, const VoiceParams& vp, std::string& err);
bool speak_aloud(const std::string& text, const VoiceParams& vp, std::string& err);

class LanguageSystem {
public:
    Feed* feed = nullptr;
    Understanding* und = nullptr;
    MemoryStore* memory = nullptr;
    SelfModel* self = nullptr;
    AffectSystem* affect = nullptr;
    TextGen gen;
    uint64_t seed = 2026;
    std::string name = "Bio";
    std::string last_voice_method;

    void init(const Feed& f, Understanding& u, MemoryStore& m, SelfModel* s, AffectSystem* a, uint64_t sseed, const std::string& person);
    Utterance respond(const std::string& text, const std::string& date);
    std::string live_feeling() const;
    static std::string utterance_json(const Utterance& u);
};

}
