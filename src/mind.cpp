#include "biobrain/mind.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <set>
#include <sstream>

namespace bio {

namespace {

std::string mlo(std::string s) { for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c))); return s; }
bool m_is_alpha(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool m_is_alnum(char c) { return m_is_alpha(c) || (c >= '0' && c <= '9'); }

std::string m_clean(const std::string& s) {
    std::string o;
    bool sp = false;
    for (char c : s) {
        if (m_is_alnum(c) || c == '-') { o.push_back(char(std::tolower(static_cast<unsigned char>(c)))); sp = false; }
        else if (!sp && !o.empty()) { o.push_back(' '); sp = true; }
    }
    while (!o.empty() && o.back() == ' ') o.pop_back();
    return o;
}

std::vector<std::string> m_words(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (m_is_alnum(c)) cur.push_back(char(std::tolower(static_cast<unsigned char>(c))));
        else if (!cur.empty()) { out.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

bool m_stop(const std::string& w) {
    static const std::set<std::string> sw = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "by", "with", "from", "and", "or", "but",
                                             "is", "are", "was", "were", "be", "been", "being", "that", "which", "who", "whom", "whose", "this",
                                             "these", "those", "it", "its", "as", "into", "than", "then", "so", "such", "can", "could", "may",
                                             "might", "will", "would", "has", "have", "had", "do", "does", "did", "not", "no", "also", "more",
                                             "most", "very", "used", "using", "use", "when", "where", "while", "about", "over", "under", "between"};
    return sw.count(w) != 0;
}

std::string m_singular(std::string w) {
    if (w.size() > 3 && w.back() == 's' && w[w.size() - 2] != 's' && w[w.size() - 2] != 'u' && w[w.size() - 2] != 'i') w.pop_back();
    return w;
}

std::string m_phrase(const std::vector<std::string>& w, size_t a, size_t b) {
    std::string o;
    for (size_t i = a; i < b && i < w.size(); ++i) {
        std::string t = m_singular(w[i]);
        if (m_stop(t)) break;
        if (!o.empty()) o.push_back(' ');
        o += t;
        if (o.size() > 40) break;
    }
    return o;
}

double clamp_d(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

float m_dot(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

std::vector<float> m_norm(std::vector<float> v) {
    float s = 0.0f;
    for (float x : v) s += x * x;
    if (s > 1e-12f) { const float inv = 1.0f / std::sqrt(s); for (float& x : v) x *= inv; }
    return v;
}

std::string jstr(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (static_cast<unsigned char>(c) < 0x20) o.push_back(' ');
        else o.push_back(c);
    }
    return o;
}

std::string domain_of(const std::string& topic) {
    static const std::pair<const char*, const char*> map[] = {
        {"phys", "science"}, {"quantum", "science"}, {"relativity", "science"}, {"particle", "science"}, {"energy", "science"}, {"chem", "science"},
        {"astro", "science"}, {"universe", "science"}, {"solar", "science"}, {"moon", "science"}, {"mars", "science"}, {"telescope", "science"},
        {"gene", "life"}, {"cell", "life"}, {"bio", "life"}, {"immune", "life"}, {"vaccine", "life"}, {"dna", "life"}, {"brain", "life"},
        {"neuron", "life"}, {"synapse", "life"}, {"sleep", "life"}, {"health", "life"}, {"nutrition", "life"}, {"exercise", "life"},
        {"mental", "life"}, {"medicine", "life"}, {"disease", "life"}, {"circadian", "life"}, {"photosynthesis", "life"}, {"mitochondria", "life"},
        {"comput", "computing"}, {"internet", "computing"}, {"software", "computing"}, {"algorithm", "computing"}, {"cryptograph", "computing"},
        {"database", "computing"}, {"compiler", "computing"}, {"machine", "computing"}, {"artificial", "computing"}, {"data", "computing"},
        {"network", "computing"}, {"operating", "computing"}, {"web", "computing"},
        {"econom", "society"}, {"inflation", "society"}, {"bank", "society"}, {"tax", "society"}, {"trade", "society"}, {"market", "society"},
        {"democracy", "society"}, {"constitution", "society"}, {"human", "society"}, {"rights", "society"}, {"election", "society"},
        {"public", "society"}, {"education", "society"}, {"gdp", "society"}, {"supply", "society"}, {"stock", "society"}, {"govern", "society"},
        {"politics", "society"}, {"law", "society"}, {"industrial", "society"}, {"cold war", "society"},
        {"history", "culture"}, {"roman", "culture"}, {"renaissance", "culture"}, {"empire", "culture"}, {"silk", "culture"}, {"printing", "culture"},
        {"revolution", "culture"}, {"music", "culture"}, {"poetry", "culture"}, {"philosophy", "culture"}, {"ethic", "culture"}, {"religion", "culture"},
        {"linguist", "culture"}, {"language", "culture"}, {"literature", "culture"}, {"art", "culture"}, {"architecture", "culture"},
        {"photography", "culture"}, {"museum", "culture"}, {"library", "culture"}, {"newspaper", "culture"}, {"chess", "culture"}, {"sport", "culture"},
        {"football", "culture"}, {"guitar", "culture"}, {"cooking", "culture"}, {"game", "culture"}, {"wikipedia", "culture"},
        {"earth", "earth"}, {"water", "earth"}, {"climate", "earth"}, {"ocean", "earth"}, {"atmosphere", "earth"}, {"soil", "earth"},
        {"biodiversity", "earth"}, {"rainforest", "earth"}, {"alps", "earth"}, {"nile", "earth"}, {"sahara", "earth"}, {"river", "earth"},
        {"mountain", "earth"}, {"geograph", "earth"}, {"tectonic", "earth"}, {"earthquake", "earth"}, {"renewable", "earth"}, {"solar", "earth"},
        {"math", "math"}, {"number", "math"}, {"algebra", "math"}, {"probability", "math"}, {"statistics", "math"}, {"calculus", "math"},
        {"graph", "math"}, {"geometry", "math"}, {"logic", "math"}, {"information", "math"}, {"theory", "math"},
        {"coffee", "everyday"}, {"tea", "everyday"}, {"hygiene", "everyday"}, {"bicycle", "everyday"}, {"city", "everyday"}, {"transport", "everyday"}};
    const std::string t = mlo(topic);
    for (const auto& kv : map) if (t.find(kv.first) != std::string::npos) return kv.second;
    return "everyday";
}

}

const char* emotion_name(Emotion e) {
    switch (e) {
        case Emotion::Joy: return "joy";
        case Emotion::Sadness: return "sadness";
        case Emotion::Fear: return "fear";
        case Emotion::Anger: return "anger";
        case Emotion::Surprise: return "surprise";
        case Emotion::Curiosity: return "curiosity";
        case Emotion::Contentment: return "contentment";
        case Emotion::Love: return "love";
        case Emotion::Shame: return "shame";
        case Emotion::Pride: return "pride";
        case Emotion::Gratitude: return "gratitude";
        case Emotion::Fatigue: return "fatigue";
        default: return "none";
    }
}

const char* relation_name(RelationType t) {
    switch (t) {
        case RelationType::IsA: return "is_a";
        case RelationType::PartOf: return "part_of";
        case RelationType::Causes: return "causes";
        case RelationType::UsedFor: return "used_for";
        default: return "unknown";
    }
}

double AffectState::intensity() const {
    double s = 0.0;
    for (int i = 0; i < int(Emotion::Count); ++i) s += emotions[i] * emotions[i];
    return std::sqrt(s);
}

Emotion AffectState::dominant() const {
    int best = 0;
    for (int i = 1; i < int(Emotion::Count); ++i) if (emotions[i] > emotions[best]) best = i;
    return Emotion(best);
}

std::string AffectState::feeling_words() const {
    std::vector<std::pair<double, int>> ord;
    for (int i = 0; i < int(Emotion::Count); ++i) ord.emplace_back(emotions[i], i);
    std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::string o;
    int n = 0;
    for (const auto& p : ord) {
        if (p.first < 0.10 || n >= 2 || p.second == int(Emotion::Fatigue)) continue;
        if (!o.empty()) o += ", ";
        if (p.first < 0.2) o += "a little ";
        o += emotion_name(Emotion(p.second));
        ++n;
    }
    if (emotions[int(Emotion::Fatigue)] > 0.35) {
        if (!o.empty()) o += ", ";
        o += (emotions[int(Emotion::Fatigue)] > 0.6 ? "tired" : "slightly tired");
    }
    if (o.empty()) o = valence >= 0.0 ? "calm" : "uneasy";
    return o;
}

std::string AffectState::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"valence\":" << valence << ",\"arousal\":" << arousal << ",\"dominance\":" << dominance
      << ",\"mood_tonic\":" << mood_tonic << ",\"mood_phasic\":" << mood_phasic << ",\"dominant\":\"" << emotion_name(dominant())
      << "\",\"feeling\":\"" << jstr(feeling_words()) << "\",\"emotions\":{";
    for (int i = 0; i < int(Emotion::Count); ++i) {
        if (i) o << ",";
        o << "\"" << emotion_name(Emotion(i)) << "\":" << emotions[i];
    }
    o << "}}";
    return o.str();
}

void AffectSystem::reset() {
    state = AffectState{};
    state.arousal = 0.3;
    state.dominance = 0.5;
    updates = 0;
    peak_valence = trough_valence = sum_valence = 0.0;
}

void AffectSystem::rest(double dt_hours) {
    const double k = std::min(0.5, 0.08 * dt_hours);
    for (int i = 0; i < int(Emotion::Count); ++i) state.emotions[i] *= (1.0 - k);
    state.arousal += (0.25 - state.arousal) * k;
    state.valence += (state.mood_tonic * 0.5 - state.valence) * k;
}

const AffectState& AffectSystem::appraise(const Appraisal& a, double dt_hours) {
    const double gc = clamp_d(a.goal_congruence, -1.0, 1.0);
    const double nov = clamp_d(a.novelty, 0.0, 1.0);
    const double thr = clamp_d(a.threat, 0.0, 1.0);
    const double cert = clamp_d(a.certainty, 0.0, 1.0);
    const double ag = clamp_d(a.agency, 0.0, 1.0);
    const double nrm = clamp_d(a.norm, -1.0, 1.0);
    const double warm = clamp_d(a.social_warmth, 0.0, 1.0);
    const double loss = clamp_d(a.loss, 0.0, 1.0);
    const double en = clamp_d(a.energy, 0.0, 1.0);
    const double st = clamp_d(a.stress, 0.0, 1.0);
    const double dr = clamp_d(a.drive, 0.0, 1.0);
    const double fat = clamp_d(a.fatigue, 0.0, 1.0);
    const double slp = clamp_d(a.during_sleep, 0.0, 1.0);
    const double nda = clamp_d(a.neural_dopamine, 0.0, 1.0);
    const double neng = clamp_d(a.engram_density, 0.0, 1.0);
    const double nhot = clamp_d(a.hot_activity, 0.0, 1.0);
    double raw[int(Emotion::Count)]{};
    const double pos = std::max(0.0, gc), neg = std::max(0.0, -gc);
    raw[int(Emotion::Joy)] = (pos * (0.55 + 0.45 * en) + 0.14 * nda) * (1.0 - 0.6 * thr) * (1.0 - 0.7 * slp);
    raw[int(Emotion::Sadness)] = (neg * (0.7 + 0.3 * loss) + loss * 0.7 + 0.15 * fat) * (1.0 - 0.4 * slp);
    raw[int(Emotion::Fear)] = thr * (0.65 + 0.35 * (1.0 - cert)) * (1.0 - 0.6 * slp);
    raw[int(Emotion::Anger)] = (neg * thr * 0.9 + std::max(0.0, st - 0.6) * 0.5 * (0.4 + 0.6 * ag)) * (1.0 - 0.8 * slp);
    raw[int(Emotion::Surprise)] = nov * (1.0 - cert) * (1.0 - 0.5 * slp);
    raw[int(Emotion::Curiosity)] = (0.40 * nov + 0.45 * dr * (1.0 - fat) + 0.15 * (0.5 * nda + 0.5 * nhot)) * (1.0 - 0.7 * thr) * (1.0 - slp);
    raw[int(Emotion::Contentment)] = (1.0 - thr) * (0.32 + 0.38 * pos + 0.22 * (1.0 - st) + 0.08 * neng) * (1.0 - 0.4 * fat) + 0.35 * slp;
    raw[int(Emotion::Love)] = warm * (0.75 + 0.25 * (1.0 - st));
    raw[int(Emotion::Shame)] = std::max(0.0, -nrm) * (0.4 + 0.6 * ag);
    raw[int(Emotion::Pride)] = std::max(0.0, nrm) * ag * (0.3 + 0.7 * pos);
    raw[int(Emotion::Gratitude)] = warm * (0.3 + 0.7 * pos);
    raw[int(Emotion::Fatigue)] = (fat * 0.8 + std::max(0.0, 0.25 - en) * 0.5) * (1.0 - 0.5 * slp);
    const double k = std::min(0.95, 0.35 + 0.12 * std::max(0.0, dt_hours));
    for (int i = 0; i < int(Emotion::Count); ++i) state.emotions[i] = (1.0 - k) * state.emotions[i] + k * clamp_d(raw[i], 0.0, 1.0);
    const double v_raw = 0.55 * state.emotions[int(Emotion::Joy)] + 0.35 * state.emotions[int(Emotion::Contentment)] +
                         0.30 * state.emotions[int(Emotion::Curiosity)] + 0.35 * state.emotions[int(Emotion::Love)] +
                         0.25 * state.emotions[int(Emotion::Pride)] + 0.25 * state.emotions[int(Emotion::Gratitude)] +
                         0.15 * state.emotions[int(Emotion::Surprise)] - 0.45 * state.emotions[int(Emotion::Sadness)] -
                         0.40 * state.emotions[int(Emotion::Fear)] - 0.25 * state.emotions[int(Emotion::Anger)] -
                         0.20 * state.emotions[int(Emotion::Shame)] - 0.15 * state.emotions[int(Emotion::Fatigue)];
    state.valence = clamp_d(0.55 * state.valence + 0.45 * v_raw, -1.0, 1.0);
    state.arousal = clamp_d(0.6 * state.arousal + 0.4 * (0.22 + 0.3 * dr + 0.25 * st + 0.3 * nov + 0.25 * thr + 0.2 * pos - 0.25 * fat - 0.2 * slp), 0.0, 1.0);
    state.dominance = clamp_d(0.55 * state.dominance + 0.45 * (0.45 + 0.3 * ag + 0.25 * pos - 0.35 * thr - 0.15 * fat), 0.0, 1.0);
    state.mood_tonic = clamp_d(0.97 * state.mood_tonic + 0.03 * state.valence, -1.0, 1.0);
    state.mood_phasic = state.valence - state.mood_tonic;
    ++updates;
    sum_valence += state.valence;
    if (state.valence > peak_valence) peak_valence = state.valence;
    if (state.valence < trough_valence) trough_valence = state.valence;
    return state;
}

void SelfModel::init(uint64_t s) {
    seed = s;
    self_vec.assign(kDim, 0.0f);
    prev_self_vec.clear();
    prev_act.clear();
    forward_model.init({kDim + kActs, 24, kDim}, TinyNet::Tanh, s ^ 0x53454c46ull, 0.15f);
    interpreter.init({kDim, 16, int(Emotion::Count)}, TinyNet::Tanh, s ^ 0x494e5452ull, 0.15f);
    prediction_error = 0.0;
    prediction_error_ema = 1.0;
    agency_accuracy = 0.5;
    self_consistency = 1.0;
    brier = 0.25;
    confidence_sum = 0.0;
    valence_sum = 0.0;
    abs_change_sum = 0.0;
    metacog_samples.clear();
    valence_track.clear();
    need_hist.clear();
    trait_curiosity = trait_sociability = trait_activity = trait_steadiness = trait_openness = trait_conscientiousness = 0.5;
    for (int i = 0; i < kActs; ++i) { act_valence_sum[i] = 0.0; act_valence_n[i] = 0; }
    narrative.clear();
    observations = 0;
    reflections = 0;
    has_prev = false;
}

void SelfModel::observe(const SelfInputs& in, const AffectState& aff) {
    std::vector<float> cur(kDim, 0.0f);
    cur[0] = float(clamp_d(in.energy, 0.0, 1.0));
    cur[1] = float(clamp_d(in.health, 0.0, 1.0));
    cur[2] = float(clamp_d(in.fitness, 0.0, 1.0));
    cur[3] = float(clamp_d(in.hygiene, 0.0, 1.0));
    cur[4] = float(clamp_d(in.social, 0.0, 1.0));
    cur[5] = float(clamp_d(in.stress, 0.0, 1.0));
    cur[6] = float(clamp_d(in.mood, -1.0, 1.0));
    cur[7] = float(clamp_d(in.valence, -1.0, 1.0));
    cur[8] = float(clamp_d(in.arousal, 0.0, 1.0));
    cur[9] = float(clamp_d(in.drive, 0.0, 1.0));
    cur[10] = float(clamp_d(in.fatigue, 0.0, 1.0));
    cur[11] = float(clamp_d(aff.emotions[int(Emotion::Joy)], 0.0, 1.0));
    cur[12] = float(clamp_d(aff.emotions[int(Emotion::Curiosity)], 0.0, 1.0));
    cur[13] = float(clamp_d(aff.emotions[int(Emotion::Fear)], 0.0, 1.0));
    cur[14] = float(clamp_d(aff.emotions[int(Emotion::Sadness)], 0.0, 1.0));
    cur[15] = float(clamp_d(aff.emotions[int(Emotion::Contentment)], 0.0, 1.0));
    cur[16] = float(clamp_d(aff.emotions[int(Emotion::Love)], 0.0, 1.0));
    cur[17] = float(clamp_d(aff.emotions[int(Emotion::Anger)], 0.0, 1.0));
    cur[18] = float(clamp_d(aff.emotions[int(Emotion::Pride)], 0.0, 1.0));
    cur[19] = float(clamp_d(aff.emotions[int(Emotion::Gratitude)], 0.0, 1.0));
    cur[20] = float(clamp_d(in.neural_dopamine, 0.0, 1.0));
    cur[21] = float(clamp_d(in.neural_rate_hz / 40.0, 0.0, 1.0));
    cur[22] = float(clamp_d(in.engram_density, 0.0, 1.0));
    cur[23] = float(clamp_d(in.hot_activity, 0.0, 1.0));
    last_neural_dopamine = clamp_d(in.neural_dopamine, 0.0, 1.0);
    last_neural_rate_hz = std::max(0.0, in.neural_rate_hz);
    last_engram_density = clamp_d(in.engram_density, 0.0, 1.0);
    last_hot_activity = clamp_d(in.hot_activity, 0.0, 1.0);

    if ((observations & 1) == 0) {
        std::vector<float> emo_target(int(Emotion::Count));
        for (int i = 0; i < int(Emotion::Count); ++i) emo_target[size_t(i)] = float(clamp_d(aff.emotions[i], 0.0, 1.0));
        interpreter.train_mse(cur, emo_target, 0.012f * float(std::min(lr_mult, 2.0)));
    }

    if (has_prev) {
        std::vector<float> act(kActs, 0.0f);
        if (in.act_index >= 0 && in.act_index < kActs) act[size_t(in.act_index)] = 1.0f;
        std::vector<float> xin = prev_self_vec;
        xin.insert(xin.end(), act.begin(), act.end());
        std::vector<float> pred = forward_model.eval(xin);
        float mse = 0.0f;
        for (int i = 0; i < kDim; ++i) { const float d = pred[size_t(i)] - cur[size_t(i)]; mse += d * d; }
        mse /= float(kDim);
        prediction_error = double(mse);
        prediction_error_ema = 0.94 * prediction_error_ema + 0.06 * double(mse);
        if (in.act_index >= 0 && in.act_index < kActs && (observations & 7) == 0) {
            std::vector<float> alt_act(kActs, 0.0f);
            alt_act[size_t((in.act_index + 1) % kActs)] = 1.0f;
            std::vector<float> alt_x = prev_self_vec;
            alt_x.insert(alt_x.end(), alt_act.begin(), alt_act.end());
            const std::vector<float> alt_pred = forward_model.eval(alt_x);
            float amse = 0.0f;
            for (int i = 0; i < kDim; ++i) { const float d = alt_pred[size_t(i)] - cur[size_t(i)]; amse += d * d; }
            amse /= float(kDim);
            const double attributed = double(mse) < double(amse) ? 1.0 : 0.0;
            agency_accuracy = 0.98 * agency_accuracy + 0.02 * attributed;
        }
        if ((observations & 1) == 0) forward_model.train_mse(xin, cur, 0.01f * float(std::min(lr_mult, 1.5)));
        self_consistency = 0.99 * self_consistency + 0.01 * double(clamp_d(m_dot(prev_self_vec, cur), -1.0, 1.0));
        abs_change_sum += double(clamp_d(m_dot(prev_self_vec, cur), -1.0, 1.0));
    }
    const double conf = clamp_d(1.0 - prediction_error_ema * 0.5, 0.05, 0.98);
    const double outcome = prediction_error < std::max(0.01, prediction_error_ema * 1.5) ? 1.0 : 0.0;
    metacog_samples.push_back({conf, outcome});
    if (metacog_samples.size() > 4000) metacog_samples.erase(metacog_samples.begin());
    double br = 0.0;
    for (const auto& s : metacog_samples) br += (s[0] - s[1]) * (s[0] - s[1]);
    brier = metacog_samples.empty() ? 0.25 : br / double(metacog_samples.size());
    confidence_sum += conf;

    const double kt = 0.01;
    trait_curiosity += kt * (clamp_d(0.22 + 0.65 * in.drive + 0.45 * in.novelty + 0.15 * last_neural_dopamine + 0.12 * last_engram_density, 0.0, 1.0) - trait_curiosity);
    trait_sociability += kt * (clamp_d(0.4 + 1.2 * in.social * (aff.emotions[int(Emotion::Love)] > 0.1 ? 0.3 : 0.0) + 0.4 * aff.emotions[int(Emotion::Love)], 0.0, 1.0) - trait_sociability);
    trait_activity += kt * (clamp_d(0.3 + 0.8 * (1.0 - in.fatigue) + 0.4 * aff.arousal, 0.0, 1.0) - trait_activity);
    trait_steadiness += kt * (clamp_d(1.0 - std::fabs(in.mood) * 0.5 - std::fabs(aff.mood_phasic) * 1.5, 0.0, 1.0) - trait_steadiness);
    trait_openness += kt * (clamp_d(0.3 + 0.7 * in.novelty + 0.3 * aff.emotions[int(Emotion::Surprise)], 0.0, 1.0) - trait_openness);
    trait_conscientiousness += kt * (clamp_d(0.35 + 0.5 * (1.0 - in.stress) + 0.3 * (in.act_index == 0 ? 1.0 : 0.0), 0.0, 1.0) - trait_conscientiousness);
    if (in.act_index >= 0 && in.act_index < kActs) {
        act_valence_sum[in.act_index] += aff.valence;
        ++act_valence_n[in.act_index];
    }
    prev_self_vec = cur;
    self_vec = cur;
    valence_sum += aff.valence;
    valence_track.push_back(aff.valence);
    if (valence_track.size() > 2000) valence_track.erase(valence_track.begin());
    need_hist.push_back({in.energy, in.social});
    if (need_hist.size() > 2000) need_hist.erase(need_hist.begin());
    has_prev = true;
    ++observations;
}

void SelfModel::chapter(double age_days, const std::string& date, const std::string& text, double valence) {
    Chapter c;
    c.age_days = age_days;
    c.date = date;
    c.text = text;
    c.valence = valence;
    narrative.push_back(c);
    if (narrative.size() > 400) narrative.erase(narrative.begin());
}

std::string SelfModel::self_description() const {
    auto trait_word = [](double v, const char* hi, const char* mid, const char* lo) { return std::string(v > 0.6 ? hi : (v > 0.42 ? mid : lo)); };
    std::ostringstream o;
    o << "I am a " << trait_word(trait_curiosity, "curious", "moderately curious", "settled") << ", "
      << trait_word(trait_sociability, "sociable", "selectively social", "private") << ", "
      << trait_word(trait_steadiness, "steady", "mostly steady", "changeable") << " person who has "
      << trait_word(trait_openness, "open", "selectively open", "routine-loving") << " habits and is "
      << trait_word(trait_conscientiousness, "conscientious", "fairly organised", "easygoing") << ".";
    for (auto it = narrative.rbegin(); it != narrative.rend(); ++it) {
        if (it->text.rfind("Died", 0) != 0) {
            o << " Latest chapter: " << it->text << ".";
            break;
        }
    }
    return o.str();
}

std::vector<std::string> SelfModel::reflect_lines() const {
    std::vector<std::string> out;
    if (valence_track.size() >= 20) {
        const size_t h = valence_track.size() / 2;
        double a = 0.0, b = 0.0;
        for (size_t i = 0; i < h; ++i) a += valence_track[i];
        for (size_t i = h; i < valence_track.size(); ++i) b += valence_track[i];
        a /= double(h);
        b /= double(valence_track.size() - h);
        std::ostringstream o;
        o << std::fixed << std::setprecision(2);
        o << "Comparing my earlier and later moods, my average feeling went from " << a << " to " << b
          << (b > a + 0.02 ? " - I have been feeling better." : (b < a - 0.02 ? " - I have been feeling lower." : " - I have stayed fairly level."));
        out.push_back(o.str());
    }
    if (observations >= 40 && metacog_samples.size() >= 30) {
        std::ostringstream o;
        o << std::fixed << std::setprecision(2);
        o << "I can predict about " << (100.0 * clamp_d(1.0 - brier * 4.0, 0.0, 1.0)) << "% of how my own states turn out, and I attribute "
          << (100.0 * agency_accuracy) << "% of my state changes to my own actions.";
        out.push_back(o.str());
    }
    const auto good = what_makes_me_feel();
    if (!good.empty()) out.push_back("What makes me feel good: " + good.front() + ".");
    return out;
}

std::vector<std::string> SelfModel::what_makes_me_feel() const {
    static const char* names[kActs] = {"studying", "exercise", "socialising", "chores", "relaxing", "computer work"};
    std::vector<std::pair<double, int>> ord;
    for (int i = 0; i < kActs; ++i) if (act_valence_n[i] >= 3) ord.emplace_back(act_valence_sum[i] / double(act_valence_n[i]), i);
    std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<std::string> out;
    for (const auto& p : ord) {
        std::ostringstream o;
        o << std::fixed << std::setprecision(3) << names[p.second] << " (" << p.first << ")";
        out.push_back(o.str());
    }
    return out;
}

double SelfModel::reflectivity_index() const {
    if (observations < 10) return 0.0;
    const double pred_skill = clamp_d(1.0 - prediction_error_ema * 3.0, 0.0, 1.0);
    const double meta = clamp_d(1.0 - brier * 4.0, 0.0, 1.0);
    const double narr = clamp_d(double(narrative.size()) / 30.0, 0.0, 1.0);
    const double stab = clamp_d((self_consistency + 1.0) * 0.5, 0.0, 1.0);
    return 0.3 * pred_skill + 0.3 * meta + 0.2 * narr + 0.2 * stab;
}

std::string SelfModel::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"honest_note\":\"functional self-model (interoception, self-prediction, agency, narrative); not phenomenal self-awareness\","
      << "\"observations\":" << observations << ",\"self_prediction_error\":" << prediction_error_ema
      << ",\"agency_accuracy\":" << agency_accuracy << ",\"self_consistency\":" << self_consistency
      << ",\"metacog_brier\":" << brier << ",\"reflectivity_index\":" << reflectivity_index()
      << ",\"traits\":{\"curiosity\":" << trait_curiosity << ",\"sociability\":" << trait_sociability
      << ",\"activity\":" << trait_activity << ",\"steadiness\":" << trait_steadiness << ",\"openness\":" << trait_openness
      << ",\"conscientiousness\":" << trait_conscientiousness << "},\"self_description\":\"" << jstr(self_description())
      << "\",\"reflections\":[";
    const auto rf = reflect_lines();
    for (size_t i = 0; i < rf.size(); ++i) { if (i) o << ","; o << "\"" << jstr(rf[i]) << "\""; }
    o << "],\"what_makes_me_feel\":[";
    const auto gm = what_makes_me_feel();
    for (size_t i = 0; i < gm.size(); ++i) { if (i) o << ","; o << "\"" << jstr(gm[i]) << "\""; }
    o << "],\"chapters\":" << narrative.size() << ",\"latest_chapters\":[";
    bool first_ch = true;
    for (size_t i = narrative.size() > 6 ? narrative.size() - 6 : 0; i < narrative.size(); ++i) {
        if (!first_ch) o << ",";
        first_ch = false;
        o << "{\"date\":\"" << jstr(narrative[i].date) << "\",\"text\":\"" << jstr(narrative[i].text) << "\"}";
    }
    o << "]}";
    return o.str();
}

namespace {

std::string u_norm(const std::string& s) {
    std::vector<std::string> w = m_words(s);
    std::string o;
    for (const auto& t : w) {
        if (m_stop(t)) continue;
        const std::string st = m_singular(t);
        if (!o.empty()) o.push_back(' ');
        o += st;
    }
    return o;
}

std::string u_subject(const std::vector<std::string>& w, size_t at) {
    std::vector<std::string> out;
    size_t i = at;
    while (i > 0 && out.size() < 3) {
        const std::string& t = w[i - 1];
        if (t.size() < 3 || m_stop(t)) break;
        out.push_back(t);
        --i;
    }
    std::reverse(out.begin(), out.end());
    return m_phrase(out, 0, out.size());
}

std::string u_object(const std::vector<std::string>& w, size_t from) {
    size_t j = from;
    while (j < w.size() && (w[j] == "a" || w[j] == "an" || w[j] == "the")) ++j;
    return m_phrase(w, j, std::min(w.size(), j + 3));
}

bool u_eq(const std::string& a, const std::string& b) { return u_norm(a) == u_norm(b); }

const Concept* find_concept(const std::map<std::string, Concept>& cs, const std::string& s) {
    const std::string c = m_clean(s);
    auto it = cs.find(c);
    if (it != cs.end()) return &it->second;
    const std::string n = u_norm(s);
    it = cs.find(n);
    if (it != cs.end()) return &it->second;
    it = cs.find(m_singular(n));
    if (it != cs.end()) return &it->second;
    return nullptr;
}

}

void Understanding::build(const Feed& f, uint64_t s, double accel) {
    feed = &f;
    seed = s;
    llm_accel = accel;
    llm_note = "concept vectors from distributional co-occurrence + relation graph + TinyNet classifier on the curated feed; no language model";
    concepts.clear();
    relations.clear();
    labels.clear();
    classifier_accuracy = majority_baseline = 0.0;
    train_n = test_n = 0;
    std::map<std::string, int> freq;
    for (const auto& it : f.items) for (const auto& t : it.terms) ++freq[t];
    std::vector<std::pair<int, std::string>> ranked;
    for (const auto& kv : freq) if (kv.second >= 3) ranked.emplace_back(-kv.second, kv.first);
    std::sort(ranked.begin(), ranked.end());
    const size_t V = std::min<size_t>(ranked.size(), 200);
    std::vector<std::string> vocab;
    std::map<std::string, int> vid;
    for (size_t i = 0; i < V; ++i) { vocab.push_back(ranked[i].second); vid[ranked[i].second] = int(i); }
    if (V < 4) return;
    std::map<uint64_t, double> co;
    std::vector<double> deg(V, 0.0);
    for (const auto& it : f.items) {
        std::vector<int> ids;
        std::set<int> seen;
        for (const auto& t : it.terms) {
            auto vi = vid.find(t);
            if (vi == vid.end() || ids.size() >= 60) continue;
            if (seen.insert(vi->second).second) ids.push_back(vi->second);
        }
        for (size_t a = 0; a < ids.size(); ++a) for (size_t b = a + 1; b < ids.size(); ++b) {
            const int x = std::min(ids[a], ids[b]), y = std::max(ids[a], ids[b]);
            co[uint64_t(x) * uint64_t(V) + uint64_t(y)] += 1.0;
            deg[size_t(x)] += 1.0;
            deg[size_t(y)] += 1.0;
        }
    }
    double total = 0.0;
    for (const auto& kv : co) total += kv.second;
    std::vector<std::vector<float>> R(V, std::vector<float>(kDim, 0.0f));
    for (size_t j = 0; j < V; ++j) for (int d = 0; d < kDim; ++d) {
        R[j][size_t(d)] = float(double(hash_u64(s ^ (uint64_t(j) * 0x9E3779B97F4A7C15ull + uint64_t(d) * 0xBF58476D1CE4E5B9ull + 7u)) & 0xffffu) / 32767.5 - 1.0);
    }
    std::vector<std::vector<float>> vecs(V, std::vector<float>(kDim, 0.0f));
    for (const auto& kv : co) {
        const int x = int(kv.first / uint64_t(V)), y = int(kv.first % uint64_t(V));
        if (deg[size_t(x)] <= 0.0 || deg[size_t(y)] <= 0.0) continue;
        const double pmi = std::log((kv.second * total) / (deg[size_t(x)] * deg[size_t(y)] - kv.second * 0.0 + 1e-9));
        const double w = clamp_d(pmi, 0.0, 6.0);
        if (w <= 0.0) continue;
        for (int d = 0; d < kDim; ++d) {
            vecs[size_t(x)][size_t(d)] += float(w * double(R[size_t(y)][size_t(d)]));
            vecs[size_t(y)][size_t(d)] += float(w * double(R[size_t(x)][size_t(d)]));
        }
    }
    for (size_t i = 0; i < V; ++i) {
        Concept c;
        c.name = vocab[i];
        c.vec = m_norm(vecs[i]);
        c.count = freq[vocab[i]];
        concepts[c.name] = std::move(c);
    }
    static const char* isa_m[] = {"is a", "is an", "are a", "are an", "was a", "were a"};
    static const char* part_m[] = {"is part of", "are part of", "is a part of", "are a part of", "is a component of", "is made of"};
    static const char* type_m[] = {"is a type of", "is a kind of", "are a type of", "are a kind of"};
    static const char* cause_m[] = {"causes", "cause", "caused", "leads to", "lead to", "results in", "result in", "produces", "produce", "triggers", "trigger"};
    static const char* used_m[] = {"is used for", "is used to", "is used by", "are used for", "are used to", "used for", "used to"};
    std::map<std::string, size_t> rmap;
    auto add_rel = [&](RelationType tp, const std::string& a, const std::string& b, const std::string& src) {
        const std::string na = u_norm(a), nb = u_norm(b);
        if (na.empty() || nb.empty() || na == nb || na.size() > 40 || nb.size() > 40) return;
        const std::string key = std::string(relation_name(tp)) + "|" + na + "|" + nb;
        auto it = rmap.find(key);
        if (it != rmap.end()) { relations[it->second].weight = std::min(3.0, relations[it->second].weight + 0.5); return; }
        if (relations.size() >= 3000) return;
        Relation r;
        r.type = tp;
        r.a = na;
        r.b = nb;
        r.weight = 1.0;
        r.source = src;
        rmap[key] = relations.size();
        relations.push_back(std::move(r));
    };
    for (const auto& it : f.items) {
        const std::string& ex = it.extract;
        size_t p = 0;
        while (p < ex.size()) {
            size_t dot = ex.find(". ", p);
            if (dot == std::string::npos) dot = ex.size();
            const std::string sent = ex.substr(p, dot - p);
            p = dot + 2;
            const auto w = m_words(sent);
            if (w.size() < 4 || w.size() > 80) continue;
            for (size_t i = 1; i + 2 < w.size(); ++i) {
                const std::string tri = w[i] + " " + w[i + 1] + (i + 2 < w.size() ? " " + w[i + 2] : std::string());
                const std::string bi = w[i] + " " + w[i + 1];
                auto try_m = [&](const char* const* list, size_t n, size_t look, RelationType tp) {
                    for (size_t k = 0; k < n; ++k) {
                        const auto mw = m_words(list[k]);
                        if (mw.size() > look) continue;
                        bool ok = true;
                        for (size_t q = 0; q < mw.size(); ++q) if (w[i + q] != mw[q]) { ok = false; break; }
                        if (!ok) continue;
                        const std::string subj = u_subject(w, i);
                        const std::string obj = u_object(w, i + mw.size());
                        add_rel(tp, subj, obj, it.title);
                        return true;
                    }
                    return false;
                };
                if (try_m(type_m, sizeof(type_m) / sizeof(type_m[0]), 4, RelationType::IsA)) continue;
                if (try_m(part_m, sizeof(part_m) / sizeof(part_m[0]), 4, RelationType::PartOf)) continue;
                if (try_m(isa_m, sizeof(isa_m) / sizeof(isa_m[0]), 2, RelationType::IsA)) continue;
                if (try_m(cause_m, sizeof(cause_m) / sizeof(cause_m[0]), 2, RelationType::Causes)) continue;
                if (try_m(used_m, sizeof(used_m) / sizeof(used_m[0]), 3, RelationType::UsedFor)) continue;
                (void)tri;
                (void)bi;
            }
        }
    }
    train_classifier(f, 0.8, accel);
}

void Understanding::teach(RelationType type, const std::string& a, const std::string& b, double weight, const std::string& source) {
    const std::string na = u_norm(a), nb = u_norm(b);
    if (na.empty() || nb.empty()) return;
    for (auto& r : relations) {
        if (r.type == type && r.a == na && r.b == nb) { r.weight = std::max(r.weight, weight); return; }
    }
    Relation r;
    r.type = type;
    r.a = na;
    r.b = nb;
    r.weight = weight;
    r.source = source;
    relations.push_back(std::move(r));
}

bool Understanding::is_a(const std::string& a, const std::string& b, int depth) const {
    const std::string na = u_norm(a), nb = u_norm(b);
    if (na.empty() || nb.empty() || depth > 6) return false;
    if (na == nb) return true;
    for (const auto& r : relations) {
        if (r.type != RelationType::IsA || r.a != na) continue;
        if (r.b == nb) return true;
        if (depth < 6 && is_a(r.b, nb, depth + 1)) return true;
    }
    return false;
}

std::vector<std::string> Understanding::is_a_chain(const std::string& a, const std::string& b) const {
    const std::string na = u_norm(a), nb = u_norm(b);
    std::map<std::string, std::string> parent;
    std::vector<std::string> q{na};
    std::set<std::string> seen{na};
    size_t qi = 0;
    while (qi < q.size()) {
        const std::string cur = q[qi++];
        if (cur == nb) {
            std::vector<std::string> path;
            for (std::string c = nb;; c = parent[c]) { path.push_back(c); if (c == na) break; if (parent.find(c) == parent.end()) return {}; }
            std::reverse(path.begin(), path.end());
            return path;
        }
        for (const auto& r : relations) {
            if (r.type != RelationType::IsA || r.a != cur) continue;
            if (seen.insert(r.b).second) { parent[r.b] = cur; q.push_back(r.b); }
        }
    }
    return {};
}

std::vector<std::pair<std::string, double>> Understanding::causes_of(const std::string& b) const {
    const std::string nb = u_norm(b);
    std::vector<std::pair<std::string, double>> out;
    for (const auto& r : relations) if (r.type == RelationType::Causes && r.b == nb) out.emplace_back(r.a, r.weight);
    std::sort(out.begin(), out.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
    return out;
}

std::vector<float> Understanding::text_vec(const std::string& text) const {
    std::vector<float> acc(kDim, 0.0f);
    int hits = 0;
    for (const auto& w : m_words(text)) {
        if (w.size() < 3 || m_stop(w)) continue;
        const Concept* c = find_concept(concepts, w);
        if (!c) continue;
        for (int d = 0; d < kDim; ++d) acc[size_t(d)] += c->vec[size_t(d)];
        ++hits;
    }
    (void)hits;
    return m_norm(acc);
}

double Understanding::similarity(const std::string& a, const std::string& b) const {
    const Concept* fa = find_concept(concepts, a);
    const Concept* fb = find_concept(concepts, b);
    std::vector<float> va = fa ? fa->vec : text_vec(a);
    std::vector<float> vb = fb ? fb->vec : text_vec(b);
    return double(m_dot(va, vb));
}

std::vector<std::pair<std::string, float>> Understanding::nearest_vec(const std::vector<float>& v, size_t k, const std::string& exclude) const {
    std::vector<std::pair<std::string, float>> out;
    float nrm = 0.0f;
    for (float x : v) nrm += x * x;
    if (nrm < 1e-9f) return out;
    for (const auto& kv : concepts) {
        if (kv.first == exclude) continue;
        out.emplace_back(kv.first, m_dot(v, kv.second.vec));
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.second > b.second || (a.second == b.second && a.first < b.first); });
    if (out.size() > k) out.resize(k);
    return out;
}

std::vector<std::pair<std::string, float>> Understanding::nearest(const std::string& term, size_t k) const {
    const Concept* c = find_concept(concepts, term);
    if (c) return nearest_vec(c->vec, k, c->name);
    return nearest_vec(text_vec(term), k);
}

std::string Understanding::analogy(const std::string& x, const std::string& y, const std::string& z) const {
    const Concept* fx = find_concept(concepts, x);
    const Concept* fy = find_concept(concepts, y);
    const Concept* fz = find_concept(concepts, z);
    if (!fx || !fy || !fz) return "";
    std::vector<float> v(kDim, 0.0f);
    for (int d = 0; d < kDim; ++d) v[size_t(d)] = fy->vec[size_t(d)] - fx->vec[size_t(d)] + fz->vec[size_t(d)];
    auto r = nearest_vec(m_norm(v), 8);
    for (const auto& p : r) if (p.first != fx->name && p.first != fy->name && p.first != fz->name) return p.first;
    return "";
}

void Understanding::train_classifier(const Feed& f, double train_frac, double accel) {
    labels.clear();
    std::map<std::string, int> lcount;
    for (const auto& it : f.items) ++lcount[domain_of(it.topic)];
    for (const auto& kv : lcount) labels.push_back(kv.first);
    if (labels.size() < 2 || f.items.size() < 10) return;
    std::sort(labels.begin(), labels.end());
    std::vector<std::vector<float>> xs;
    std::vector<int> ys;
    for (const auto& it : f.items) {
        std::vector<float> v(kDim, 0.0f);
        int hits = 0;
        for (const auto& t : it.terms) {
            auto ci = concepts.find(t);
            if (ci == concepts.end()) continue;
            for (int d = 0; d < kDim; ++d) v[size_t(d)] += ci->second.vec[size_t(d)];
            ++hits;
        }
        if (hits == 0) continue;
        xs.push_back(m_norm(v));
        ys.push_back(int(std::lower_bound(labels.begin(), labels.end(), domain_of(it.topic)) - labels.begin()));
    }
    train_n = int(xs.size());
    test_n = 0;
    if (xs.size() < 10) return;
    std::vector<size_t> order(xs.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return hash_u64(seed ^ (uint64_t(a) * 0x9E3779B97F4A7C15ull)) < hash_u64(seed ^ (uint64_t(b) * 0x9E3779B97F4A7C15ull));
    });
    const size_t ntr = size_t(double(order.size()) * train_frac);
    classifier.init({kDim, 24, int(labels.size())}, TinyNet::Softmax, seed ^ 0x434c4153ull, 0.2f);
    const int epochs = std::max(260, std::min(4000, int(260.0 * std::max(1.0, std::min(accel, 12.0)))));
    for (int ep = 0; ep < epochs; ++ep) {
        for (size_t k = 0; k < ntr; ++k) {
            const size_t i = order[k];
            classifier.train_policy(xs[i], ys[i], 1.0f, 0.02f);
        }
    }
    int correct = 0, total = 0;
    std::vector<int> cls_count(labels.size(), 0);
    for (size_t k = 0; k < ntr; ++k) ++cls_count[size_t(ys[order[k]])];
    int maj = 0;
    for (int c : cls_count) maj = std::max(maj, c);
    majority_baseline = ntr > 0 ? double(maj) / double(ntr) : 0.0;
    for (size_t k = ntr; k < order.size(); ++k) {
        const size_t i = order[k];
        const auto p = classifier.eval(xs[i]);
        int best = 0;
        for (int j = 1; j < int(p.size()); ++j) if (p[size_t(j)] > p[size_t(best)]) best = j;
        if (best == ys[i]) ++correct;
        ++total;
    }
    test_n = total;
    classifier_accuracy = total > 0 ? double(correct) / double(total) : 0.0;
}

ComprehendResult Understanding::ask(const std::string& question) const {
    ComprehendResult r;
    const std::string ql = mlo(question);
    if (Feed::is_brainrot(question)) {
        r.understood = false;
        r.question_type = "refused";
        r.answer = "Declined: this request is outside the curated non-brainrot information policy.";
        return r;
    }
    const std::string qc = m_clean(question);
    if (qc.empty()) { r.answer = "I do not understand this yet."; return r; }
    auto find_known = [&](const std::string& s) -> bool {
        for (const auto& w : m_words(s)) if (concepts.count(m_singular(w)) || concepts.count(w)) return true;
        const std::string ns = u_norm(s);
        if (ns.empty()) return false;
        for (const auto& r : relations) if (r.a == ns || r.b == ns) return true;
        return false;
    };
    if (qc.find(" is to ") != std::string::npos && qc.find(" as ") != std::string::npos) {
        r.question_type = "analogy";
        const size_t aspos = qc.find(" as ");
        const std::string left = qc.substr(0, aspos);
        const std::string right = qc.substr(aspos + 4);
        const size_t p1 = left.find(" is to ");
        const size_t r2 = right.find(" is to ");
        const std::string x = p1 == std::string::npos ? left : left.substr(0, p1);
        const std::string y = p1 == std::string::npos ? std::string() : left.substr(p1 + 7);
        const std::string z = r2 == std::string::npos ? right : right.substr(0, r2);
        const std::string want = r2 == std::string::npos ? std::string() : right.substr(r2 + 7);
        if (!want.empty() && !z.empty() && find_concept(concepts, z) && find_concept(concepts, y) && find_concept(concepts, x)) {
            if (is_a(y, want) || is_a(z, want)) {
                r.understood = true;
                r.answer = "Yes: " + u_norm(y) + " is a kind of " + u_norm(want) + ", matching the relation of " + u_norm(x) + " to " + u_norm(y) + ".";
                r.confidence = 0.7;
                return r;
            }
        }
        const std::string w = analogy(x, y, z);
        if (!w.empty()) {
            r.understood = true;
            r.answer = u_norm(x) + " is to " + u_norm(y) + " as " + u_norm(z) + " is to " + w + ".";
            r.explanation = "found by analogy on distributional concept vectors";
            r.confidence = 0.45;
            return r;
        }
        r.answer = "I cannot find an analogy partner for those concepts.";
        return r;
    }
    if ((qc.rfind("is ", 0) == 0 || qc.rfind("are ", 0) == 0 || qc.rfind("does ", 0) == 0) &&
        (qc.find(" a ") != std::string::npos || qc.find(" an ") != std::string::npos || qc.find(" cause ") != std::string::npos)) {
        std::string body = qc.substr(qc.find(' ') + 1);
        if (body.rfind("a ", 0) == 0 || body.rfind("an ", 0) == 0 || body.rfind("the ", 0) == 0) body = body.substr(body.find(' ') + 1);
        if (qc.rfind("does ", 0) == 0 && qc.find(" cause ") != std::string::npos) {
            r.question_type = "causes";
            const size_t c = body.find(" cause ");
            const std::string x = body.substr(0, c), y = body.substr(c + 7);
            bool yes = false;
            for (const auto& rel : relations) if (rel.type == RelationType::Causes && u_eq(rel.a, x) && u_eq(rel.b, y)) yes = true;
            if (yes || find_known(x)) {
                r.understood = true;
                r.answer = yes ? ("Yes. " + u_norm(x) + " causes " + u_norm(y) + ".") : ("No evidence that " + u_norm(x) + " causes " + u_norm(y) + ".");
                r.confidence = yes ? 0.7 : 0.35;
                if (yes) r.explanation = "direct causal edge in the learned relation graph";
            } else {
                r.answer = "I do not understand this yet.";
            }
            return r;
        }
        const size_t ap = body.find(" a ");
        const size_t an = body.find(" an ");
        size_t sep = ap, sep_len = 3;
        if (an != std::string::npos && (ap == std::string::npos || an < ap)) { sep = an; sep_len = 4; }
        if (sep == std::string::npos) { r.answer = "I do not understand this yet."; return r; }
        const std::string x = body.substr(0, sep), y = body.substr(sep + sep_len);
        r.question_type = "is_a";
        if (x.empty() || y.empty() || !find_known(x)) { r.answer = "I do not know " + u_norm(x) + ", so I cannot say."; return r; }
        r.understood = true;
        const auto chain = is_a_chain(x, y);
        const bool yes = !chain.empty();
        if (yes) {
            std::string s = u_norm(x);
            for (size_t i = 1; i < chain.size(); ++i) s += " -> " + chain[i];
            r.answer = "Yes. " + u_norm(x) + " is a kind of " + u_norm(y) + " (" + s + ").";
            r.explanation = "inheritance through the is-a graph";
            r.evidence.push_back(s);
            r.confidence = clamp_d(0.55 + 0.1 * double(chain.size()), 0.0, 0.9);
        } else {
            r.answer = "No. I know about " + u_norm(x) + ", but nothing says it is a kind of " + u_norm(y) + ".";
            r.confidence = 0.35;
        }
        return r;
    }
    if (qc.rfind("what causes ", 0) == 0 || qc.rfind("why ", 0) == 0) {
        r.question_type = "explanation";
        std::string subj;
        if (qc.rfind("what causes ", 0) == 0) subj = qc.substr(12);
        else {
            std::string b = qc.substr(4);
            if (b.rfind("does ", 0) == 0 || b.rfind("do ", 0) == 0) b = b.substr(b.find(' ') + 1);
            for (const char* tail : {" happen", " occur", " exist", " work", " matter"}) {
                const size_t p = b.find(tail);
                if (p != std::string::npos) { b = b.substr(0, p); break; }
            }
            subj = b;
        }
        const auto cr = causes_of(subj);
        if (!cr.empty()) {
            r.understood = true;
            r.answer = u_norm(subj) + " is caused by " + cr[0].first + ".";
            std::ostringstream o;
            o << "learned causal edges: ";
            int n = 0;
            for (const auto& c : cr) { if (n++) o << ", "; o << c.first << " -> " << u_norm(subj); }
            r.explanation = o.str();
            r.confidence = clamp_d(0.45 + 0.1 * cr[0].second, 0.0, 0.85);
            return r;
        }
        if (feed) {
            std::vector<float> sc;
            const auto idx = feed->retrieve(Feed::tokenize(qc), 4, &sc);
            for (size_t ii : idx) {
                const std::string& ex = feed->items[ii].extract;
                size_t p = 0;
                while (p < ex.size()) {
                    size_t dot = ex.find(". ", p);
                    if (dot == std::string::npos) dot = ex.size();
                    const std::string sent = ex.substr(p, dot - p);
                    p = dot + 2;
                    const std::string sl = mlo(sent);
                    if (sl.find("because") != std::string::npos || sl.find("cause") != std::string::npos || sl.find("due to") != std::string::npos ||
                        sl.find("leads to") != std::string::npos || sl.find("results in") != std::string::npos || sl.find("so that") != std::string::npos) {
                        r.understood = true;
                        r.answer = sent + " [" + feed->items[ii].title + " - " + feed->items[ii].url + "]";
                        r.explanation = "sentence-level causal marker in the curated corpus";
                        r.evidence.push_back(feed->items[ii].title);
                        r.confidence = 0.5;
                        return r;
                    }
                }
            }
            if (!idx.empty() && !sc.empty() && sc[0] > 1.0f) {
                const auto& it = feed->items[idx[0]];
                r.understood = true;
                r.answer = it.extract.substr(0, std::min<size_t>(200, it.extract.size())) + " [" + it.title + " - " + it.url + "]";
                r.explanation = "grounded extract from the closest curated article; no explicit causal sentence found";
                r.confidence = 0.3;
                return r;
            }
        }
        r.answer = "I do not understand this yet.";
        return r;
    }
    if ((qc.rfind("what is ", 0) == 0 || qc.rfind("what are ", 0) == 0 || qc.rfind("define ", 0) == 0 || qc.rfind("who is ", 0) == 0) &&
        qc.find(" like ") == std::string::npos && qc.find(" for ") == std::string::npos && qc.find(" similar to ") == std::string::npos) {
        r.question_type = "definition";
        std::string x = qc;
        for (const char* pre : {"what is ", "what are ", "define ", "who is "}) {
            if (x.rfind(pre, 0) == 0) { x = x.substr(std::string(pre).size()); break; }
        }
        const std::string nx = u_norm(x);
        bool any = false;
        std::string ans;
        for (const auto& rel : relations) if (rel.type == RelationType::IsA && rel.a == nx) { ans = nx + " is a kind of " + rel.b + ". "; any = true; break; }
        if (feed) {
            std::vector<float> sc;
            auto terms = Feed::tokenize(x);
            const auto idx = feed->retrieve(terms, 3, &sc);
            if (!idx.empty() && !sc.empty() && sc[0] > 0.5f) {
                const auto& it = feed->items[idx[0]];
                const size_t dot = it.extract.find(". ");
                std::string sent = dot == std::string::npos ? it.extract : it.extract.substr(0, dot + 1);
                if (sent.size() > 260) sent.resize(260);
                ans += sent + " [" + it.title + " - " + it.url + "]";
                r.evidence.push_back(it.title);
                r.confidence = clamp_d(double(sc[0]) / (double(sc[0]) + 4.0), 0.0, 0.95);
                any = true;
            }
        }
        if (!any) {
            const auto nb = nearest(x, 4);
            if (!nb.empty() && nb[0].second > 0.25f) {
                std::ostringstream o;
                o << "I do not have a definition of '" << nx << "', but it sits near ";
                for (size_t i = 0; i < nb.size(); ++i) { if (i) o << ", "; o << nb[i].first; }
                r.related = nb;
                r.answer = o.str();
                r.confidence = 0.2;
                return r;
            }
            r.answer = "I do not understand this yet.";
            return r;
        }
        r.understood = true;
        r.answer = ans;
        for (const auto& rel : relations) {
            if (rel.a == nx) r.explanation = std::string("relation: ") + nx + " " + relation_name(rel.type) + " " + rel.b + " (from " + rel.source + ")";
            if (!r.explanation.empty()) break;
        }
        return r;
    }
    if ((qc.find("how are ") == 0 || qc.find("what do ") == 0) && qc.find(" and ") != std::string::npos) {
        r.question_type = "relation";
        std::string b = qc;
        if (b.rfind("how are ", 0) == 0) b = b.substr(8);
        else if (b.rfind("what do ", 0) == 0) b = b.substr(8);
        for (const char* cut : {" related", " connected", " have in common", " share"}) {
            const size_t p = b.find(cut);
            if (p != std::string::npos) b = b.substr(0, p);
        }
        const size_t a = b.find(" and ");
        const std::string x = b.substr(0, a), y = b.substr(a + 5);
        const double sim = similarity(x, y);
        const auto nx = nearest(x, 6), ny = nearest(y, 6);
        if (!find_known(x) && !find_known(y)) { r.answer = "I do not understand this yet."; return r; }
        r.understood = true;
        std::ostringstream o;
        o << std::fixed << std::setprecision(2) << u_norm(x) << " and " << u_norm(y) << " are related (concept similarity " << sim << ")";
        std::string shared;
        for (const auto& p : nx) for (const auto& q : ny) if (p.first == q.first && shared.size() < 3) { if (!shared.empty()) shared += ", "; shared += p.first; }
        if (!shared.empty()) o << "; both connect to " << shared;
        o << ".";
        if (is_a(x, y)) o << " " << u_norm(x) << " is a kind of " << u_norm(y) << ".";
        if (sim < 0.06 && shared.empty() && !is_a(x, y)) {
            r.answer = u_norm(x) + " and " + u_norm(y) + " do not look closely related to me (similarity near 0).";
            r.confidence = 0.25;
            return r;
        }
        r.answer = o.str();
        r.explanation = "cosine similarity of distributional concept vectors plus is-a check";
        r.confidence = clamp_d(0.35 + 0.5 * std::max(0.0, sim), 0.0, 0.85);
        r.related = nx;
        return r;
    }
    if ((qc.find("similar to ") != std::string::npos || qc.find(" like ") != std::string::npos) && qc.rfind("what", 0) == 0) {
        r.question_type = "similarity";
        std::string x = qc;
        for (const char* cut : {"what is similar to ", "what is like ", "what are similar to "}) {
            if (x.rfind(cut, 0) == 0) { x = x.substr(std::string(cut).size()); break; }
        }
        const auto nb = nearest(x, 4);
        if (nb.empty() || nb[0].second < 0.15f) { r.answer = "I do not understand this yet."; return r; }
        r.understood = true;
        std::ostringstream o;
        o << "'" << u_norm(x) << "' is closest to ";
        for (size_t i = 0; i < nb.size(); ++i) { if (i) o << ", "; o << nb[i].first << " ("; o << std::fixed << std::setprecision(2) << nb[i].second << ")"; }
        o << ".";
        r.answer = o.str();
        r.explanation = "nearest neighbours in distributional concept space";
        r.confidence = clamp_d(0.4 + 0.5 * double(nb[0].second), 0.0, 0.9);
        r.related = nb;
        return r;
    }
    r.question_type = "factual";
    if (feed) {
        std::vector<float> sc;
        auto terms = Feed::tokenize(question);
        const auto idx = feed->retrieve(terms, 3, &sc);
        if (!idx.empty() && !sc.empty() && sc[0] > 1.0f) {
            const auto& it = feed->items[idx[0]];
            const size_t dot = it.extract.find(". ");
            std::string sent = dot == std::string::npos ? it.extract : it.extract.substr(0, dot + 1);
            if (sent.size() > 260) sent.resize(260);
            r.understood = true;
            r.answer = sent + " [" + it.title + " - " + it.url + "]";
            r.explanation = "grounded retrieval over the curated corpus";
            r.evidence.push_back(it.title);
            r.confidence = clamp_d(double(sc[0]) / (double(sc[0]) + 5.0), 0.0, 0.9);
            for (const auto& t : terms) {
                auto ci = concepts.find(t);
                if (ci != concepts.end()) { r.related = nearest_vec(ci->second.vec, 4, t); break; }
            }
            return r;
        }
    }
    r.answer = "I do not understand this yet.";
    r.confidence = 0.0;
    return r;
}

std::string Understanding::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    int n_isa = 0, n_causes = 0, n_part = 0, n_used = 0;
    for (const auto& r : relations) {
        if (r.type == RelationType::IsA) ++n_isa;
        else if (r.type == RelationType::Causes) ++n_causes;
        else if (r.type == RelationType::PartOf) ++n_part;
        else ++n_used;
    }
    o << "{\"note\":\"" << jstr(llm_note) << "\",\"concepts\":" << concepts.size() << ",\"relations\":" << relations.size()
      << ",\"isa_edges\":" << n_isa << ",\"causes_edges\":" << n_causes << ",\"part_of_edges\":" << n_part << ",\"used_for_edges\":" << n_used
      << ",\"classifier_accuracy\":" << classifier_accuracy << ",\"majority_baseline\":" << majority_baseline
      << ",\"train_items\":" << train_n << ",\"test_items\":" << test_n << ",\"labels\":[";
    for (size_t i = 0; i < labels.size(); ++i) { if (i) o << ","; o << "\"" << jstr(labels[i]) << "\""; }
    o << "],\"sample_isa\":[";
    int shown = 0;
    for (const auto& r : relations) {
        if (r.type != RelationType::IsA || shown >= 6) continue;
        if (shown) o << ",";
        o << "\"" << jstr(r.a + " -> " + r.b) << "\"";
        ++shown;
    }
    o << "],\"sample_causes\":[";
    shown = 0;
    for (const auto& r : relations) {
        if (r.type != RelationType::Causes || shown >= 6) continue;
        if (shown) o << ",";
        o << "\"" << jstr(r.a + " -> " + r.b) << "\"";
        ++shown;
    }
    o << "]}";
    return o.str();
}

LifeValues parse_values(const std::string& text, const LifeValues& base) {
    LifeValues v = base;
    size_t p = 0;
    while (p < text.size()) {
        size_t c = text.find(',', p);
        if (c == std::string::npos) c = text.size();
        const std::string part = text.substr(p, c - p);
        p = c + 1;
        const size_t eq = part.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = m_clean(part.substr(0, eq));
        const double val = clamp_d(std::atof(part.substr(eq + 1).c_str()), 0.0, 2.0);
        if (k == "curiosity" || k == "learning") v.curiosity = val;
        else if (k == "health" || k == "fitness") v.health = val;
        else if (k == "social" || k == "friends" || k == "family") v.social = val;
        else if (k == "security" || k == "money") v.security = val;
        else if (k == "calm" || k == "peace") v.calm = val;
        else if (k == "achievement" || k == "career" || k == "work") v.achievement = val;
    }
    return v;
}

void LifeEngine::init(uint64_t s, const LifeValues& v) {
    seed = s;
    values = v;
    policy.init({kStateDim, 24, kActs}, TinyNet::Softmax, s ^ 0x504f4c49ull, 0.12f);
    critic.init({kStateDim, 16, 1}, TinyNet::Linear, s ^ 0x43524954ull, 0.12f);
    choices = 0;
    train_calls = 0;
    reward_ema = value_ema = entropy_ema = advantage_ema = 0.0;
    for (int i = 0; i < kActs; ++i) { act_counts[i] = 0; act_reward_sum[i] = 0.0; act_prob_sum[i] = 0.0; }
    prob_samples = 0.0;
    pending_state.clear();
    state_mean.clear();
    state_n = 0;
    for (int i = 0; i < kActs; ++i) prob_ema[i] = 1.0 / double(kActs);
    pending_act = -1;
    has_pending = false;
    pending_value = 0.0f;
}

int LifeEngine::policy_index(int life_act) {
    switch (life_act) {
        case 3: return 0;
        case 4: return 1;
        case 5: return 2;
        case 6: return 3;
        case 7: return 4;
        case 10: return 5;
        default: return -1;
    }
}

std::string LifeEngine::act_name(int pidx) const {
    static const char* names[kActs] = {"study", "exercise", "social", "chores", "relax", "computer"};
    return pidx >= 0 && pidx < kActs ? names[pidx] : "other";
}

std::vector<float> LifeEngine::make_state(double energy, double hydration, double health, double fitness, double hygiene, double social,
                                          double stress, double sleep_pressure, double sleep_debt, double mood, double valence, double arousal,
                                          double drive, double fatigue, double age_years, double hour, double weekend, double retired) const {
    std::vector<float> s(kStateDim, 0.0f);
    s[0] = float(clamp_d(energy, 0.0, 1.0));
    s[1] = float(clamp_d(hydration, 0.0, 1.0));
    s[2] = float(clamp_d(health, 0.0, 1.0));
    s[3] = float(clamp_d(fitness, 0.0, 1.0));
    s[4] = float(clamp_d(hygiene, 0.0, 1.0));
    s[5] = float(clamp_d(social, 0.0, 1.0));
    s[6] = float(clamp_d(stress, 0.0, 1.0));
    s[7] = float(clamp_d(sleep_pressure, 0.0, 1.0));
    s[8] = float(clamp_d(sleep_debt / 4.0, 0.0, 1.0));
    s[9] = float(clamp_d(mood, -1.0, 1.0));
    s[10] = float(clamp_d(valence, -1.0, 1.0));
    s[11] = float(clamp_d(arousal, 0.0, 1.0));
    s[12] = float(clamp_d(drive, 0.0, 1.0));
    s[13] = float(clamp_d(fatigue, 0.0, 1.0));
    s[14] = float(clamp_d(age_years / 85.0, 0.0, 1.0));
    s[15] = float(clamp_d(hour / 24.0, 0.0, 1.0));
    s[16] = float(clamp_d(weekend, 0.0, 1.0));
    s[17] = float(clamp_d(retired, 0.0, 1.0));
    s[18] = float(clamp_d(values.curiosity, 0.0, 2.0) * 0.5);
    s[19] = float(clamp_d(values.health, 0.0, 2.0) * 0.5);
    s[20] = float(clamp_d(values.social, 0.0, 2.0) * 0.5);
    s[21] = float(clamp_d(values.security, 0.0, 2.0) * 0.5);
    s[22] = float(clamp_d(values.calm, 0.0, 2.0) * 0.5);
    s[23] = float(clamp_d(values.achievement, 0.0, 2.0) * 0.5);
    return s;
}

double LifeEngine::utility(const std::vector<float>& s) const {
    const double en = s[0], hy = s[1], he = s[2], fi = s[3], hg = s[4], so = s[5], st = s[6], sp = s[7], sd = s[8], mo = s[9], va = s[10], ar = s[11], dr = s[12];
    return values.health * (0.25 * he + 0.2 * fi + 0.15 * en + 0.1 * hg + 0.1 * hy) +
           values.social * (0.8 * so + 0.2 * std::max(0.0, mo)) +
           values.calm * (0.5 * (1.0 - st) + 0.2 * (1.0 - std::fabs(ar - 0.4)) + 0.15 * va) +
           values.security * (0.3 * en + 0.3 * (1.0 - sd) + 0.2 * (1.0 - st) + 0.2 * hy) +
           values.curiosity * (0.35 * dr + 0.2 * (1.0 - std::max(0.0, sp - 0.8) * 5.0) + 0.15 * (1.0 - st)) +
           values.achievement * (0.2 * he + 0.15 * hg + 0.1 * (1.0 - sp));
}

double LifeEngine::reward_for(const std::vector<float>& prev, const std::vector<float>& next, int pidx) const {
    double r = 2.2 * (utility(next) - utility(prev));
    if (pidx == 0) r += 0.25 * values.curiosity;
    else if (pidx == 1) r += 0.15 * values.health;
    else if (pidx == 2) r += 0.15 * values.social;
    else if (pidx == 3) r += 0.10 * values.security;
    else if (pidx == 4) r += 0.10 * values.calm;
    else if (pidx == 5) r += 0.12 * values.curiosity + 0.08 * values.achievement;
    if (next[0] < 0.15f) r -= 0.5;
    if (next[6] > 0.85f) r -= 0.4;
    if (next[8] > 0.95f) r -= 0.3;
    return clamp_d(r, -3.0, 3.0);
}

double LifeEngine::policy_prob(const std::vector<float>& state, int pidx) const {
    const auto p = policy.eval(state);
    return pidx >= 0 && pidx < int(p.size()) ? double(p[size_t(pidx)]) : 0.0;
}

std::vector<float> LifeEngine::logits(const std::vector<float>& state) const { return policy.eval(state); }

void LifeEngine::set_pending(const std::vector<float>& state, int pidx) {
    pending_state = state;
    if (!state.empty()) {
        if (state_mean.size() != state.size()) state_mean.assign(state.size(), 0.0f);
        ++state_n;
        const float k = 1.0f / float(state_n);
        for (size_t i = 0; i < state.size(); ++i) state_mean[i] += k * (state[i] - state_mean[i]);
        const auto pr = policy.eval(state);
        const double ke = 0.0015;
        for (int i = 0; i < kActs && i < int(pr.size()); ++i) prob_ema[i] = (1.0 - ke) * prob_ema[i] + ke * double(pr[size_t(i)]);
    }
    pending_act = pidx;
    pending_value = critic.eval(state).empty() ? 0.0f : critic.eval(state)[0];
    has_pending = pidx >= 0;
}

void LifeEngine::observe(const std::vector<float>& next_state, bool had_pending) {
    if (!has_pending || !had_pending || pending_act < 0) { has_pending = false; return; }
    const double r = reward_for(pending_state, next_state, pending_act);
    const float v_next = critic.eval(next_state).empty() ? 0.0f : critic.eval(next_state)[0];
    const float target = float(r + 0.9 * double(v_next));
    const double adv = double(target) - double(pending_value);
    const auto probs = policy.eval(pending_state);
    const double ent = double(policy.policy_entropy(probs));
    if ((train_calls++ & 1) == 0) {
        const float lm = float(std::max(0.1, std::min(lr_mult, 1.5)));
        policy.train_policy(pending_state, pending_act, float(adv), 0.004f * lm, 0.012f);
        critic.train_value(pending_state, target, 0.015f * float(std::min(lr_mult, 1.2)));
    }
    ++choices;
    act_counts[pending_act]++;
    act_reward_sum[pending_act] += r;
    for (int i = 0; i < kActs; ++i) act_prob_sum[i] += double(probs[size_t(i)]);
    prob_samples += 1.0;
    const double k = 0.02;
    reward_ema = (1.0 - k) * reward_ema + k * r;
    value_ema = (1.0 - k) * value_ema + k * double(target);
    entropy_ema = (1.0 - k) * entropy_ema + k * ent;
    advantage_ema = (1.0 - k) * advantage_ema + k * adv;
    has_pending = false;
    pending_act = -1;
}

std::string LifeEngine::priorities_json() const {
    std::vector<double> pr(prob_ema, prob_ema + kActs);
    double tot = 0.0;
    for (double v : pr) tot += v;
    if (tot > 0.0) for (double& v : pr) v /= tot;
    std::ostringstream o;
    o << std::fixed << std::setprecision(4) << "{";
    for (int i = 0; i < kActs; ++i) {
        if (i) o << ",";
        o << "\"" << act_name(i) << "\":" << pr[size_t(i)];
    }
    o << "}";
    return o.str();
}

std::string LifeEngine::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"note\":\"policy-gradient TinyNet choosing discretionary life activities from self-state and values; instincts still bias the choice\","
      << "\"choices\":" << choices << ",\"reward_ema\":" << reward_ema << ",\"value_ema\":" << value_ema
      << ",\"entropy_ema\":" << entropy_ema << ",\"advantage_ema\":" << advantage_ema
      << ",\"values\":{\"curiosity\":" << values.curiosity << ",\"health\":" << values.health << ",\"social\":" << values.social
      << ",\"security\":" << values.security << ",\"calm\":" << values.calm << ",\"achievement\":" << values.achievement << "}"
      << ",\"learned_priorities\":" << priorities_json() << ",\"chosen_share\":{";
    for (int i = 0; i < kActs; ++i) {
        if (i) o << ",";
        o << "\"" << act_name(i) << "\":" << (choices > 0 ? double(act_counts[i]) / double(choices) : 0.0);
    }
    o << "},\"act_stats\":{";
    for (int i = 0; i < kActs; ++i) {
        if (i) o << ",";
        o << "\"" << act_name(i) << "\":{\"chosen\":" << act_counts[i] << ",\"mean_reward\":"
          << (act_counts[i] > 0 ? act_reward_sum[i] / double(act_counts[i]) : 0.0) << "}";
    }
    o << "}}";
    return o.str();
}

}
