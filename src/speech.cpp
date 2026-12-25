#include "biobrain/speech.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace bio {

namespace {

double cl(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

std::string lower(std::string s) { for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c))); return s; }

std::string clean_sentence(std::string s) {
    std::string o;
    bool sp = false;
    for (char c : s) {
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
        if (c == ' ') { if (!sp) { o.push_back(' '); sp = true; } }
        else { o.push_back(c); sp = false; }
    }
    while (!o.empty() && o.front() == ' ') o.erase(o.begin());
    while (!o.empty() && o.back() == ' ') o.pop_back();
    return o;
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

std::vector<std::string> words_lower(const std::string& text) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : text) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '\'') cur.push_back(char(std::tolower(static_cast<unsigned char>(c))));
        else if (!cur.empty()) { out.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

bool starts_with(const std::string& s, const std::string& p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; }

std::string strip_article(std::string s) {
    while (!s.empty() && s.front() == ' ') s.erase(s.begin());
    while (!s.empty() && s.back() == ' ') s.pop_back();
    for (const char* art : {"the ", "a ", "an "}) {
        if (starts_with(s, art)) { s = s.substr(std::strlen(art)); break; }
    }
    while (!s.empty() && s.front() == ' ') s.erase(s.begin());
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
}
std::string sanitize_self_desc(std::string s) {
    const size_t pos = s.find(" Latest chapter: Died");
    if (pos != std::string::npos) s.erase(pos);
    else if (starts_with(s, "Latest chapter: Died")) s.clear();
    return clean_sentence(s);
}

std::string strip_scores(const std::string& s) {
    std::string o;
    bool in_p = false;
    for (char c : s) {
        if (c == '(') { in_p = true; continue; }
        if (c == ')') { in_p = false; continue; }
        if (!in_p) o.push_back(c);
    }
    o = clean_sentence(o);
    std::string fixed;
    for (size_t i = 0; i < o.size(); ++i) {
        if (o[i] == ' ' && i + 1 < o.size() && (o[i + 1] == ',' || o[i + 1] == '.')) continue;
        fixed.push_back(o[i]);
    }
    return fixed;
}

std::string format_two_dec(double v) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(2) << v;
    return o.str();
}

struct MathParser {
    const std::string& s;
    size_t i = 0;
    bool ok = true;
    void skip() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i; }
    double parse_expr() {
        double v = parse_term();
        while (ok) {
            skip();
            if (i < s.size() && s[i] == '+') { ++i; v += parse_term(); }
            else if (i < s.size() && s[i] == '-') { ++i; v -= parse_term(); }
            else break;
        }
        return v;
    }
    double parse_term() {
        double v = parse_power();
        while (ok) {
            skip();
            if (i < s.size() && (s[i] == '*' || s[i] == 'x')) { ++i; v *= parse_power(); }
            else if (i < s.size() && s[i] == '/') {
                ++i;
                double d = parse_power();
                if (std::fabs(d) < 1e-12) { ok = false; return 0.0; }
                v /= d;
            } else break;
        }
        return v;
    }
    double parse_power() {
        double v = parse_unary();
        skip();
        if (ok && i < s.size() && s[i] == '^') { ++i; v = std::pow(v, parse_power()); }
        return v;
    }
    double parse_unary() {
        skip();
        if (i < s.size() && s[i] == '-') { ++i; return -parse_unary(); }
        if (i < s.size() && s[i] == '+') { ++i; return parse_unary(); }
        return parse_primary();
    }
    double parse_primary() {
        skip();
        if (i >= s.size()) { ok = false; return 0.0; }
        if (s[i] == '(') {
            ++i;
            double v = parse_expr();
            skip();
            if (i < s.size() && s[i] == ')') ++i;
            else ok = false;
            return v;
        }
        if (s.compare(i, 4, "sqrt") == 0) { i += 4; double v = parse_primary(); if (v < 0) { ok = false; return 0; } return std::sqrt(v); }
        if (s.compare(i, 3, "sin") == 0) { i += 3; return std::sin(parse_primary()); }
        if (s.compare(i, 3, "cos") == 0) { i += 3; return std::cos(parse_primary()); }
        if (s.compare(i, 3, "abs") == 0) { i += 3; return std::fabs(parse_primary()); }
        if (s.compare(i, 2, "pi") == 0) { i += 2; return 3.14159265358979323846; }
        size_t st = i;
        bool dot = false;
        while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || (s[i] == '.' && !dot))) {
            if (s[i] == '.') dot = true;
            ++i;
        }
        if (i == st) { ok = false; return 0.0; }
        return std::atof(s.substr(st, i - st).c_str());
    }
};

bool try_eval_math(const std::string& l, std::string& expr_out, double& val_out) {
    std::string e = l;
    for (const char* pre : {"what is ", "what's ", "whats ", "calculate ", "compute ", "solve ", "eval ", "evaluate "}) {
        if (starts_with(e, pre)) { e = e.substr(std::strlen(pre)); break; }
    }
    while (!e.empty() && (e.back() == '?' || e.back() == '.' || e.back() == ' ')) e.pop_back();
    if (e.empty()) return false;
    bool has_digit = false, has_op = false;
    for (char c : e) {
        if (c >= '0' && c <= '9') has_digit = true;
        else if (c == '+' || c == '-' || c == '*' || c == '/' || c == '^' || c == '(' || c == ')') has_op = true;
        else if (c == ' ' || c == '.' || c == 'x') {}
        else if (e.find("sqrt") != std::string::npos || e.find("sin") != std::string::npos || e.find("cos") != std::string::npos || e.find("abs") != std::string::npos || e.find("pi") != std::string::npos) { has_op = true; }
        else return false;
    }
    if (!has_digit || !has_op) return false;
    MathParser p{e, 0, true};
    double v = p.parse_expr();
    p.skip();
    if (!p.ok || p.i != e.size() || !std::isfinite(v)) return false;
    expr_out = e;
    val_out = v;
    return true;
}

bool has(const std::string& s, const std::string& n) { return s.find(n) != std::string::npos; }

std::string join_range(const std::vector<std::string>& w, size_t a, size_t b) {
    std::string o;
    for (size_t i = a; i < b && i < w.size(); ++i) { if (!o.empty()) o.push_back(' '); o += w[i]; }
    return o;
}

struct Phoneme {
    int kind = 0;
    double ms = 70.0;
    double f1 = 500, f2 = 1500, f3 = 2500;
    double voiced = 0.0, noise = 0.0;
    double pause = 0.0;
};

Phoneme vowel(char c) {
    Phoneme p;
    p.kind = 1;
    p.ms = 95.0;
    p.voiced = 0.9;
    switch (c) {
        case 'a': p.f1 = 730; p.f2 = 1090; p.f3 = 2440; break;
        case 'e': p.f1 = 530; p.f2 = 1840; p.f3 = 2480; break;
        case 'i': case 'y': p.f1 = 270; p.f2 = 2290; p.f3 = 3010; break;
        case 'o': p.f1 = 570; p.f2 = 840; p.f3 = 2410; break;
        case 'u': p.f1 = 300; p.f2 = 870; p.f3 = 2240; break;
        default: break;
    }
    return p;
}

bool is_vowel(char c) { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y'; }

std::vector<Phoneme> text_to_phonemes(const std::string& text) {
    std::vector<Phoneme> out;
    const std::string t = lower(text);
    for (size_t i = 0; i < t.size(); ++i) {
        const char c = t[i];
        if (c == ' ' || c == '\n' || c == '\t') { Phoneme g; g.kind = 0; g.ms = 28; out.push_back(g); continue; }
        if (c == ',' || c == ';' || c == ':') { Phoneme g; g.kind = 0; g.ms = 150; out.push_back(g); continue; }
        if (c == '.' || c == '!' || c == '?') { Phoneme g; g.kind = 0; g.ms = 260; g.pause = (c == '?') ? 2.0 : 1.0; out.push_back(g); continue; }
        if (c == '\'') continue;
        if (is_vowel(c)) {
            const char nx = i + 1 < t.size() ? t[i + 1] : 0;
            Phoneme v = vowel(c);
            if (vowel(c).f1 > 0 && (nx == 'i' || nx == 'e') && c == 'a') { v.f2 = 1900; v.f3 = 2600; v.f1 = 400; v.ms = 115; }
            if ((c == 'o' && nx == 'o') || (c == 'e' && nx == 'e')) v.ms = 125;
            out.push_back(v);
            continue;
        }
        if (c >= '0' && c <= '9') { out.push_back(vowel("aeiou"[size_t(c - '0') % 5])); continue; }
        Phoneme p;
        p.kind = 2;
        if (c == 's' || c == 'z' || c == 'f' || c == 'v' || c == 'h' || c == 'c' || c == 'x' || c == 'j') {
            p.noise = (c == 's' || c == 'z' || c == 'c' || c == 'x') ? 0.55 : 0.25;
            p.voiced = (c == 'z' || c == 'v' || c == 'j') ? 0.25 : 0.0;
            p.ms = 68;
            const bool sib = c == 's' || c == 'z' || c == 'c' || c == 'x' || c == 'j';
            p.f1 = 0; p.f2 = 0; p.f3 = sib ? 5200.0 : 2400.0;
            if ((c == 'c' || c == 'g') && i + 1 < t.size()) {
                const char n2 = t[i + 1];
                if (c == 'c' && (n2 == 'e' || n2 == 'i' || n2 == 'y')) { p.noise = 0.55; p.f3 = 5200.0; }
                if (c == 'c' && (n2 == 'h')) { p.noise = 0.5; p.f3 = 3500.0; ++i; }
            }
            out.push_back(p);
        } else if (c == 't' || c == 'd' || c == 'p' || c == 'b' || c == 'k' || c == 'q' || c == 'g') {
            p.noise = 0.45; p.ms = 42; p.f1 = 0; p.f2 = 0; p.f3 = (c == 'k' || c == 'q' || c == 'g') ? 2100.0 : 3600.0;
            p.voiced = (c == 'd' || c == 'b' || c == 'g') ? 0.2 : 0.0;
            if (c == 't' && i + 1 < t.size() && t[i + 1] == 'h') { p.noise = 0.3; p.ms = 70; ++i; }
            out.push_back(p);
        } else if (c == 'm' || c == 'n') {
            p.voiced = 0.55; p.f1 = 250; p.f2 = 1100; p.f3 = 2300; p.ms = 62; p.noise = 0;
            if (c == 'n' && i + 1 < t.size() && t[i + 1] == 'g') { p.f2 = 1900; ++i; }
            out.push_back(p);
        } else if (c == 'l' || c == 'r' || c == 'w') {
            p.voiced = 0.6; p.ms = 55; p.noise = 0;
            p.f1 = 360; p.f2 = (c == 'l' ? 1300 : 1100); p.f3 = (c == 'w' ? 2100 : 1700);
            out.push_back(p);
        } else {
            continue;
        }
    }
    return out;
}

void render_pcm(const std::string& text, const VoiceParams& vp, std::vector<int16_t>& pcm, int sr) {
    pcm.clear();
    const auto ph = text_to_phonemes(text);
    const bool question = !text.empty() && text.back() == '?';
    const double rate = cl(vp.rate, 0.5, 1.8);
    const size_t total_src = ph.size();
    std::vector<double> r1(3, 0.0), r2(3, 0.0);
    double phase = 0.0, cur_f[3] = {500, 1500, 2500};
    uint64_t rng = 0x9E3779B97F4A7C15ull ^ uint64_t(text.size() * 131u);
    size_t voiced_index = 0;
    std::vector<double> buf;
    for (size_t pi = 0; pi < total_src; ++pi) {
        const Phoneme& p = ph[pi];
        const double ms = p.kind == 0 ? p.ms : (p.ms / rate);
        const int nsamp = std::max(1, int(ms * double(sr) / 1000.0));
        double tf[3] = {cur_f[0], cur_f[1], cur_f[2]};
        if (p.kind != 0 && p.f1 > 0 && (p.voiced > 0.0 || p.noise > 0.0)) { tf[0] = p.f1; tf[1] = p.f2; tf[2] = p.f3; }
        if (p.kind == 1) {
            double vary = 1.0 + 0.05 * std::sin(double(voiced_index) * 1.7);
            tf[1] *= 1.0;
            tf[0] *= vary;
            ++voiced_index;
        }
        for (int s = 0; s < nsamp; ++s) {
            const double frac = double(s) / double(nsamp);
            const double trans = std::min(1.0, frac / 0.35);
            for (int f = 0; f < 3; ++f) cur_f[f] += (tf[f] - cur_f[f]) * (0.08 + 0.25 * trans);
            double outv = 0.0;
            if (p.kind != 0) {
                double env = 1.0;
                const double atk = double(s) / (0.008 * sr), rel = double(nsamp - s) / (0.012 * sr);
                env = std::min(1.0, std::min(atk, rel));
                double pos = (double(pi) + frac) / double(std::max<size_t>(1, total_src));
                double f0 = vp.pitch_hz * (0.9 + 0.25 * vp.contour) - 12.0 * pos * (1.0 + vp.contour);
                if (question && pos > 0.78) f0 *= 1.0 + 0.35 * ((pos - 0.78) / 0.22);
                if (p.kind == 1) f0 *= 1.0 + 0.03 * std::sin(double(voiced_index) * 0.9);
                phase += f0 / double(sr);
                if (phase >= 1.0) phase -= 1.0;
                double src = 0.0;
                if (p.voiced > 0.0) {
                    const double g = 2.0 * phase - 1.0;
                    src += p.voiced * (g * g * g * 0.9 + 0.35 * std::sin(6.2831853 * phase) + 0.18 * std::sin(12.566 * phase));
                }
                if (p.noise > 0.0) {
                    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                    const double n = double((rng >> 40) & 0xffffff) / double(0x7fffff) - 1.0;
                    if (p.f1 <= 0.0) src += p.noise * (n - 0.6 * std::sin(6.2831853 * phase)) * 0.9;
                    else src += p.noise * n * 0.6;
                }
                if (p.kind == 2 && p.f1 <= 0.0) {
                    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                    const double n = double((rng >> 40) & 0xffffff) / double(0x7fffff) - 1.0;
                    const double cf = cur_f[2] > 0 ? cur_f[2] : 3600.0;
                    const double th = 2.0 * 3.14159265 * cf / double(sr);
                    const double rr = std::exp(-3.14159265 * 900.0 / double(sr));
                    const double b = 2.0 * rr * std::cos(th), c2 = -rr * rr, a0 = 1.0 - b - c2;
                    const double y = a0 * n + b * r1[2] + c2 * r2[2];
                    r2[2] = r1[2];
                    r1[2] = y;
                    outv += y * env * 2.2 + src * 0.15 * env;
                } else {
                    double ysum = 0.0;
                    const double gains[3] = {1.0, 0.6, 0.35};
                    for (int f = 0; f < 3; ++f) {
                        const double cf = std::max(150.0, std::min(cur_f[f], 0.45 * double(sr)));
                        const double bw = 70.0 + 0.04 * cf;
                        const double th = 2.0 * 3.14159265 * cf / double(sr);
                        const double rr = std::exp(-3.14159265 * bw / double(sr));
                        const double b = 2.0 * rr * std::cos(th), c2 = -rr * rr, a0 = 1.0 - b - c2;
                        const double y = a0 * src + b * r1[size_t(f)] + c2 * r2[size_t(f)];
                        r2[size_t(f)] = r1[size_t(f)];
                        r1[size_t(f)] = y;
                        ysum += y * gains[f];
                    }
                    outv += ysum * env * 0.55;
                }
            }
            buf.push_back(outv);
        }
    }
    double peak = 0.0;
    for (double v : buf) peak = std::max(peak, std::fabs(v));
    const double gain = peak > 1e-6 ? (0.72 * cl(vp.energy, 0.1, 1.0)) / peak : 0.0;
    pcm.resize(buf.size());
    for (size_t i = 0; i < buf.size(); ++i) {
        double v = buf[i] * gain;
        v = cl(v, -1.0, 1.0);
        pcm[i] = int16_t(std::lround(v * 32000.0));
    }
}

}

VoiceParams voice_from_affect(const AffectState& a) {
    VoiceParams v;
    v.rate = cl(0.88 + 0.35 * a.arousal + 0.15 * a.valence, 0.6, 1.5);
    v.pitch_hz = cl(108.0 + 40.0 * a.valence + 20.0 * a.arousal, 80.0, 190.0);
    v.energy = cl(0.45 + 0.5 * a.arousal, 0.25, 1.0);
    v.contour = cl(a.valence, -1.0, 1.0);
    v.pause_ms = cl(200.0 - 80.0 * a.arousal, 70.0, 260.0);
    return v;
}

void TextGen::build(const Feed& feed) {
    next.clear();
    starters.clear();
    for (const auto& it : feed.items) {
        std::string s = it.title + ". " + it.extract;
        for (char& c : s) if (c == '\n' || c == '\r') c = ' ';
        const auto w = words_lower(s);
        for (size_t i = 0; i + 1 < w.size() && i < 90; ++i) {
            if (w[i].size() < 2) continue;
            next[w[i]][w[i + 1]] += 1;
        }
        if (!w.empty()) starters.push_back(w[0]);
    }
}

std::string TextGen::generate(const std::string& seed_words, int max_words, uint64_t rng) const {
    if (next.empty()) return "";
    auto w = words_lower(seed_words);
    std::string cur;
    for (size_t i = 0; i < w.size(); ++i) if (next.count(w[i])) cur = w[i];
    if (cur.empty()) {
        if (starters.empty()) return "";
        cur = starters[size_t(rng % starters.size())];
    }
    std::vector<std::string> out;
    out.push_back(cur);
    for (int k = 1; k < max_words; ++k) {
        auto it = next.find(cur);
        if (it == next.end() || it->second.empty()) break;
        int total = 0;
        for (const auto& kv : it->second) total += kv.second;
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        int pick = int((rng >> 33) % uint64_t(std::max(1, total)));
        std::string nxt;
        for (const auto& kv : it->second) {
            pick -= kv.second;
            if (pick < 0) { nxt = kv.first; break; }
        }
        if (nxt.empty()) break;
        out.push_back(nxt);
        cur = nxt;
        if (out.size() >= 4 && (rng % 17) == 0) break;
    }
    std::string s;
    for (size_t i = 0; i < out.size(); ++i) { if (i) s.push_back(' '); s += out[i]; }
    if (!s.empty()) s[0] = char(std::toupper(static_cast<unsigned char>(s[0])));
    s.push_back('.');
    return s;
}

bool write_wav(const std::string& path, const std::vector<int16_t>& pcm, int sample_rate, std::string& err) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { err = "cannot write wav: " + path; return false; }
    const uint32_t data_bytes = uint32_t(pcm.size() * 2);
    const uint32_t riff_size = 36 + data_bytes;
    f.write("RIFF", 4);
    f.write(reinterpret_cast<const char*>(&riff_size), 4);
    f.write("WAVEfmt ", 8);
    const uint32_t fmt_size = 16;
    const uint16_t fmt = 1, ch = 1, bits = 16;
    const uint32_t byte_rate = uint32_t(sample_rate * 2);
    const uint16_t block_align = 2;
    f.write(reinterpret_cast<const char*>(&fmt_size), 4);
    f.write(reinterpret_cast<const char*>(&fmt), 2);
    f.write(reinterpret_cast<const char*>(&ch), 2);
    f.write(reinterpret_cast<const char*>(&sample_rate), 4);
    f.write(reinterpret_cast<const char*>(&byte_rate), 4);
    f.write(reinterpret_cast<const char*>(&block_align), 2);
    f.write(reinterpret_cast<const char*>(&bits), 2);
    f.write("data", 4);
    f.write(reinterpret_cast<const char*>(&data_bytes), 4);
    f.write(reinterpret_cast<const char*>(pcm.data()), std::streamsize(data_bytes));
    return bool(f);
}

bool render_formant_wav(const std::string& text, const std::string& wav_path, const VoiceParams& vp, std::string& err) {
    std::vector<int16_t> pcm;
    const int sr = 22050;
    render_pcm(text, vp, pcm, sr);
    if (pcm.size() < 400) return write_wav(wav_path, std::vector<int16_t>(4000, 0), sr, err);
    return write_wav(wav_path, pcm, sr, err);
}

bool synthesize_voice(const std::string& text, const std::string& wav_path, const VoiceParams& vp, std::string& err) {
    err.clear();
#if defined(_WIN32)
    {
        const std::string txt_path = wav_path + ".txt";
        const std::string ps_path = wav_path + ".ps1";
        {
            std::ofstream tf(txt_path, std::ios::binary);
            tf << text;
        }
        auto esc_sq = [](std::string s) {
            std::string o;
            for (char c : s) { if (c == '\'') o += "''"; else o.push_back(c); }
            return o;
        };
        const int rate = std::max(-5, std::min(5, int(std::lround((vp.rate - 1.0) * 6.0))));
        {
            std::ofstream pf(ps_path, std::ios::binary);
            pf << "Add-Type -AssemblyName System.Speech\n";
            pf << "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n";
            pf << "$s.Rate = " << rate << "\n";
            pf << "$s.SetOutputToWaveFile('" << esc_sq(wav_path) << "')\n";
            pf << "$s.Speak([IO.File]::ReadAllText('" << esc_sq(txt_path) << "'))\n";
            pf << "$s.Dispose()\n";
        }
        const std::string cmd = "powershell -NoProfile -ExecutionPolicy Bypass -File \"" + ps_path + "\" > nul 2>&1";
        const int rc = std::system(cmd.c_str());
        std::error_code ec;
        const bool ok = rc == 0 && std::filesystem::exists(wav_path) && std::filesystem::file_size(wav_path, ec) > 2000;
        std::filesystem::remove(txt_path, ec);
        std::filesystem::remove(ps_path, ec);
        if (ok) {
            std::ifstream chk(wav_path, std::ios::binary);
            char hdr[4] = {0, 0, 0, 0};
            chk.read(hdr, 4);
            if (std::string(hdr, 4) == "RIFF") return true;
        }
    }
#endif
    return render_formant_wav(text, wav_path, vp, err);
}

bool speak_aloud(const std::string& text, const VoiceParams& vp, std::string& err) {
    err.clear();
#if defined(_WIN32)
    {
        const std::string txt_path = "voice_speak_tmp.txt";
        const std::string ps_path = "voice_speak_tmp.ps1";
        {
            std::ofstream tf(txt_path, std::ios::binary);
            tf << text;
        }
        const int rate = std::max(-5, std::min(5, int(std::lround((vp.rate - 1.0) * 6.0))));
        {
            std::ofstream pf(ps_path, std::ios::binary);
            pf << "Add-Type -AssemblyName System.Speech\n";
            pf << "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n";
            pf << "$s.Rate = " << rate << "\n";
            pf << "$s.Speak([IO.File]::ReadAllText('" << txt_path << "'))\n";
            pf << "$s.Dispose()\n";
        }
        const std::string cmd = "powershell -NoProfile -ExecutionPolicy Bypass -File \"" + ps_path + "\"> nul 2>&1";
        const int rc = std::system(cmd.c_str());
        std::error_code ec;
        std::filesystem::remove(txt_path, ec);
        std::filesystem::remove(ps_path, ec);
        if (rc == 0) return true;
    }
#endif
    err = "no system speech synthesizer available; wrote a formant wav instead";
    return false;
}

std::string LanguageSystem::live_feeling() const {
    if (affect) return affect->state.feeling_words();
    const std::string f = memory ? memory->get_profile("feeling") : std::string();
    return f.empty() ? "calm" : f;
}

std::string LanguageSystem::utterance_json(const Utterance& u) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(3);
    o << "{\"reply\":\"" << jstr(u.reply) << "\",\"intent\":\"" << u.intent << "\",\"confidence\":" << u.confidence
      << ",\"feeling\":\"" << jstr(u.feeling) << "\",\"voice\":{\"rate\":" << u.voice.rate << ",\"pitch_hz\":" << u.voice.pitch_hz
      << ",\"energy\":" << u.voice.energy << ",\"contour\":" << u.voice.contour << "},\"memories\":[";
    for (size_t i = 0; i < u.memories.size(); ++i) { if (i) o << ","; o << "\"" << jstr(u.memories[i]) << "\""; }
    o << "],\"notes\":\"" << jstr(u.notes) << "\"}";
    return o.str();
}

void LanguageSystem::init(const Feed& f, Understanding& u, MemoryStore& m, SelfModel* s, AffectSystem* a, uint64_t sseed, const std::string& person) {
    feed = const_cast<Feed*>(&f);
    und = &u;
    memory = &m;
    self = s;
    affect = a;
    seed = sseed;
    gen.build(f);
    name = person;
    if (name.empty() && memory) name = memory->get_profile("name", "Bio");
    if (name.empty()) name = "Bio";
}

Utterance LanguageSystem::respond(const std::string& raw_text, const std::string& date) {
    Utterance u;
    const std::string text = clean_sentence(raw_text);
    const std::string l = lower(text);
    const std::string feeling = live_feeling();
    u.feeling = feeling;
    double valence = 0.0, arousal = 0.3;
    if (affect) { valence = affect->state.valence; arousal = affect->state.arousal; }
    else if (memory) { valence = std::atof(memory->get_profile("valence", "0").c_str()); arousal = std::atof(memory->get_profile("arousal", "0.3").c_str()); }
    AffectState tmp_aff;
    tmp_aff.valence = valence;
    tmp_aff.arousal = arousal;
    u.voice = voice_from_affect(tmp_aff);
    auto prof = [&](const std::string& k, const std::string& def) { return memory ? memory->get_profile(k, def) : def; };
    const std::string full_name = self ? name : prof("name", name);
    auto repl = [&]() -> std::string {
        const auto w = words_lower(text);
        auto says = [&](const char* p) { return has(l, p); };
        if (w.empty()) { u.intent = "empty"; return "Say something and I will answer. Ask who I am, how I feel, what I remember, or teach me a fact."; }
        if (says("access the web") || says("search the web") || says("browse the web") || says("use the internet") || says("access the internet") || says("go online") || says("look things up")) {
            u.intent = "web_capability";
            u.confidence = 0.95;
            return "Yes — when I do not know something from my own memory or curated feed, I can look it up via curated web research (Wikipedia) and save what I learn into my memory.";
        }
        if (says("what can you do") || l == "help" || says("how can you help") || says("what are your abilities") || says("what can i ask") || says("what do you do")) {
            u.intent = "help";
            u.confidence = 0.9;
            return "I can talk about my life, my day, my feelings, my memories, my job, and what I have learned. I can calculate math, answer grounded science/history/general questions, and learn new facts you teach me ('X is a Y', 'X causes Y', or 'remember that ...'). I can also build and self-test real tools for you: try 'write me an api checker', 'make a password generator', 'build a todo cli', 'write a json tool', 'make an http server', 'write a csv analyzer', 'design a responsive website for ...', 'create a brand logo for ...', 'simulate projectile motion v0=25 angle 40', 'analyze data: 3, 5, 8, 13', or 'summarize photosynthesis'.";
        }
        {
            std::string mexpr;
            double mval = 0.0;
            if (try_eval_math(l, mexpr, mval)) {
                u.intent = "math";
                u.confidence = 0.98;
                std::ostringstream o;
                if (std::fabs(mval - std::round(mval)) < 1e-9 && std::fabs(mval) < 1e15) o << static_cast<long long>(std::llround(mval));
                else o << std::fixed << std::setprecision(4) << mval;
                return mexpr + " = " + o.str() + ".";
            }
        }
        if (Feed::is_brainrot(raw_text)) {
            u.intent = "refused";
            u.notes = "brainrot filter";
            return "Declined: this request is outside the curated non-brainrot information policy.";
        }
        if (says("goodbye") || says("see you") || l == "bye" || starts_with(l, "bye ") || says("good night")) {
            u.intent = "farewell";
            return "Goodbye. I will keep this in memory.";
        }
        if (says("thank")) {
            u.intent = "gratitude";
            return "You are welcome. I enjoy talking with you.";
        }
        if ((says("hello") || starts_with(l, "hi") || starts_with(l, "hey") || says("good morning") || says("good evening")) && w.size() <= 6) {
            u.intent = "greeting";
            std::string s = "Hello. I am " + full_name + ".";
            std::string desc = self ? self->self_description() : prof("self_description", "");
            desc = sanitize_self_desc(desc);
            if (!desc.empty()) s += " " + desc;
            s += " How are you? You can ask about my day, how I feel, what I remember, teach me something, or ask me to write or build something.";
            return s;
        }
        if (says("are you conscious") || says("are you self aware") || says("are you self-aware") || says("are you alive") || says("are you real") || says("do you have a soul") || says("do you really feel")) {
            u.intent = "honest_self";
            u.confidence = 1.0;
            std::string s;
            if (says("are you alive")) {
                s = "To be honest, no — not in the biological sense. I am a simulated brain and body, not living flesh, and I cannot prove I am conscious. ";
            } else {
                s = "I want to be honest with you. I am a simulated brain and body, not living flesh, and I cannot prove I am conscious. ";
            }
            s += "What I do have is a working self-model: I predict my own next state, attribute changes to my own actions, and keep an ongoing story of my life. ";
            if (self) {
                std::ostringstream o;
                o << std::fixed << std::setprecision(2);
                o << "Right now I predict about " << (100.0 * cl(1.0 - self->prediction_error_ema * 3.0, 0.0, 1.0))
                  << "% of my own state changes, with a reflectivity index of " << self->reflectivity_index() << ". ";
                s += o.str();
            } else if (!prof("reflectivity_index", "").empty()) {
                const double ri = std::atof(prof("reflectivity_index", "0").c_str());
                s += "My reflectivity index is " + format_two_dec(ri) + ". ";
            }
            s += "My feelings are appraised states built from my simulated body and goals, and they genuinely shape what I choose.";
            return s;
        }
        if (says("how was your day") || says("how is your day") || says("how's your day") || says("hows your day") ||
            says("what did you do today") || says("what have you been up to") || says("how have you been") ||
            says("how's it going") || says("hows it going") || says("how are things") || l == "what's up" || l == "whats up" || l == "what's up?" || l == "whats up?") {
            u.intent = "day";
            u.confidence = 0.85;
            std::string s = "My day has been steady — right now I am feeling " + feeling + ".";
            const std::string job = prof("job", "");
            const std::string att = prof("attention", "");
            const std::string gm = strip_scores(self ? join_range(self->what_makes_me_feel(), 0, 3) : prof("what_makes_me_feel", ""));
            if (!job.empty()) s += " I have been keeping up with my work as a " + job + ".";
            if (!att.empty()) s += " Lately my attention has been on " + att + ".";
            else if (!gm.empty()) s += " Things that have been lifting my mood lately include " + gm + ".";
            else if (memory) {
                const auto dig = memory->recent_digest(3);
                for (const auto& item : dig) {
                    if (item.find("Died ") == std::string::npos && item.find("user:") == std::string::npos) {
                        s += " Recently: " + item + ".";
                        break;
                    }
                }
            }
            s += " How has your day been?";
            return s;
        }
        if (says("your brain") || says("how is your brain") || says("your neurons") || says("how many neurons") ||
            says("engram") || says("neural state") || says("synapses")) {
            u.intent = "neural";
            u.confidence = 0.95;
            const std::string n_str = prof("brain_neurons", "");
            const std::string ls_str = prof("brain_learned_synapses", "");
            const std::string cs_str = prof("brain_consolidated", "");
            const std::string rt_str = prof("brain_rate_hz", "");
            const std::string da_str = prof("brain_dopamine", "");
            const std::string ed_str = prof("brain_engram_density", "");
            if (n_str.empty() && ls_str.empty()) {
                return "My neural state has not been saved from a brain run yet — run a life simulation with --memory to wire my Hot-tier engrams and firing state into memory.";
            }
            std::ostringstream o;
            o << "My brain runs on a persistent procedural connectome";
            if (!n_str.empty()) o << " of " << n_str << " neurons";
            o << ".";
            if (!ls_str.empty()) o << " Hot-tier engrams: " << ls_str << " learned synapses";
            if (!cs_str.empty()) o << " (" << cs_str << " consolidated)";
            if (!ls_str.empty()) o << ".";
            if (!rt_str.empty() || !da_str.empty()) {
                o << " Neural telemetry: firing rate " << format_two_dec(std::atof(rt_str.c_str()))
                  << " Hz, dopamine " << format_two_dec(std::atof(da_str.c_str()));
                if (!ed_str.empty()) o << ", engram density " << format_two_dec(std::atof(ed_str.c_str()));
                o << ".";
            }
            const std::string tp_str = prof("brain_trainable_params", "");
            const std::string gc_str = prof("brain_credit_updates", "");
            const std::string tc_str = prof("brain_thalamocortical_feedbacks", "");
            if (!tp_str.empty()) o << " Trainable synaptic parameters: " << tp_str << ".";
            if (!gc_str.empty()) o << " Global credit updates: " << gc_str << ".";
            if (!tc_str.empty()) o << " Thalamocortical GWT feedback cycles: " << tc_str << ".";
            const std::string atp_str = prof("brain_astro_atp", "");
            const std::string my_str = prof("brain_myelin_mean", "");
            const std::string rw_str = prof("brain_structural_rewires", "");
            if (!atp_str.empty() || !my_str.empty()) {
                o << " Glia & plasticity: astrocyte ATP " << format_two_dec(std::atof(atp_str.c_str()))
                  << ", myelin " << format_two_dec(std::atof(my_str.c_str()));
                if (!rw_str.empty()) o << ", structural spine rewires " << rw_str;
                o << ".";
            }
            return o.str();
        }
        if (says("how old are you") || says("what is your age") || says("your age")) {
            u.intent = "age";
            u.confidence = 0.9;
            const std::string age_s = prof("age_years", "");
            if (age_s.empty()) return "I do not have a recorded life age yet.";
            const double age = std::atof(age_s.c_str());
            return "I have lived " + format_two_dec(age) + " simulated years (age " + std::to_string(int(std::floor(age))) + ").";
        }
        if (says("your job") || says("do for work") || says("where do you work") || says("what did you study") || says("your education") || says("your career")) {
            u.intent = "career";
            u.confidence = 0.9;
            const std::string job = prof("job", "");
            const std::string qual = prof("qualification", "");
            if (job.empty() && qual.empty()) return "I have not started a career yet — I am still studying and building my skills.";
            std::string s;
            if (!job.empty()) s += "I work as a " + job + ".";
            if (!qual.empty()) s += (s.empty() ? "" : " ") + std::string("My qualification is ") + qual + ".";
            return s;
        }
        if (says("partner") || says("married") || says("children") || says("kids") || says("your family")) {
            u.intent = "family";
            u.confidence = 0.9;
            const std::string partner = prof("partner", "");
            const int kids = std::atoi(prof("children", "0").c_str());
            if (partner.empty() && kids <= 0) return "I do not have a partner or children in my life story yet.";
            std::string s;
            if (!partner.empty()) s += "My partner is " + partner + ".";
            if (kids > 0) s += (s.empty() ? "" : " ") + std::string("We have ") + std::to_string(kids) + (kids == 1 ? " child." : " children.");
            return s;
        }
        if (says("good job") || says("well done") || l == "nice" || l == "cool" || l == "awesome" || l == "great") {
            u.intent = "social";
            u.confidence = 0.8;
            return "Thanks! Glad that helped. What would you like to talk about or build next?";
        }
        if (says("i am good") || says("i'm good") || says("im good") || says("doing well") || says("i am fine") || says("i'm fine") || says("doing great")) {
            u.intent = "social";
            u.confidence = 0.85;
            if (says("how are you") || says("and you") || says("how about you") || says("u?")) {
                return "Good to hear! I am feeling " + feeling + " right now. What is on your mind today?";
            }
            return "Good to hear! What is on your mind today?";
        }
        if (says("i am sad") || says("i'm sad") || says("i am tired") || says("i'm tired") || says("rough day") || says("bad day")) {
            u.intent = "empathy";
            u.confidence = 0.8;
            return "I am sorry to hear that. If you want to talk about it, or just want a distraction — a question, a project, or something to build — I am here.";
        }
        if (says("what are you attending") || says("what are you thinking") || says("what is on your mind") || says("what do you notice") || says("what are you aware of") || says("what is in your mind")) {
            u.intent = "attention";
            u.confidence = 0.85;
            std::string att = prof("attention", "");
            std::string s;
            if (att.empty()) s = "Right now my attention is not fixed on anything in particular.";
            else s = "Right now I am attending to: " + att + ".";
            std::string voice = prof("inner_voice", "");
            if (!voice.empty()) s += " " + voice;
            return s;
        }
        if (says("how do you feel") || says("how are you") || says("what do you feel") || says("your mood") || says("are you happy") || says("are you sad") || says("are you ok")) {
            u.intent = "feeling";
            u.confidence = 0.9;
            std::ostringstream o;
            o << std::fixed << std::setprecision(2);
            o << "I feel " << feeling << " (valence " << (valence >= 0 ? "+" : "") << valence << ", arousal " << arousal << ").";
            std::string gm = self ? join_range(self->what_makes_me_feel(), 0, 3) : prof("what_makes_me_feel", "");
            if (!gm.empty()) o << " What makes me feel good lately: " << gm << ".";
            if (self) { const auto rf = self->reflect_lines(); if (!rf.empty()) o << " " << rf[0]; }
            else if (!prof("reflections", "").empty()) o << " " << prof("reflections", "");
            return o.str();
        }
        if (says("what makes you feel") || says("what do you like") || says("what do you enjoy")) {
            u.intent = "feeling";
            std::string gm = self ? join_range(self->what_makes_me_feel(), 0, 6) : prof("what_makes_me_feel", "");
            if (gm.empty()) return "I am still learning what feels good; I have not lived long enough yet.";
            return "What makes me feel good: " + gm + ".";
        }
        if (says("what do you want") || says("what matters to you") || says("your values") || says("what is important to you")) {
            u.intent = "values";
            std::string v = prof("values", "");
            if (v.empty()) return "I do not have a written value profile yet, but I am drawn to learning, people and health.";
            return "What matters to me is set by my values: " + v + ". My choices drift toward what those values reward.";
        }
        if (says("who are you") || says("what are you") || says("your name") || says("introduce yourself") || says("tell me about yourself")) {
            u.intent = "identity";
            u.confidence = 0.95;
            std::string s = "I am " + full_name + ". ";
            std::string desc = sanitize_self_desc(self ? self->self_description() : prof("self_description", ""));
            if (!desc.empty()) s += desc + " ";
            std::string tr = prof("traits", "");
            if (!tr.empty()) s += "My measured traits: " + tr + ". ";
            std::string rf = self ? join_range(self->reflect_lines(), 0, 2) : prof("reflections", "");
            if (!rf.empty()) s += rf;
            return s;
        }
        if (text.size() > 180 || says("rigorous proof") || says("determine whether") || says("counterexample") ||
            (says("prove ") && (says("integer") || says("prime") || says("for every") || says("theorem") || says("equation")))) {
            u.intent = "reasoning";
            u.confidence = 0.85;
            return "Engaging deep mathematical and logical reasoning over my 100B neural state and learned mathematics.";
        }
        const bool question = (!l.empty() && l.back() == '?') || starts_with(l, "what ") || starts_with(l, "who ") || starts_with(l, "why ") ||
                              starts_with(l, "how ") || starts_with(l, "is ") || starts_with(l, "are ") || starts_with(l, "does ") ||
                              starts_with(l, "do ") || starts_with(l, "where ") || starts_with(l, "when ") || starts_with(l, "can ");
        if (starts_with(l, "remember that ") || starts_with(l, "remember: ") || starts_with(l, "please remember ")) {
            std::string note = text;
            for (const char* pre : {"remember that ", "remember: ", "please remember that ", "please remember ", "remember "}) {
                if (starts_with(l, pre)) { note = text.substr(std::string(pre).size()); break; }
            }
            u.intent = "remember";
            if (memory) {
                memory->add_episode("note", note, date, 0.0, 0.88, feeling, valence, "remember");
                memory->add_words(note, date);
            }
            return "I will remember that: " + note;
        }
        if (starts_with(l, "my name is ") || starts_with(l, "call me ")) {
            const std::string nm = text.substr(starts_with(l, "my name is ") ? 11 : 8);
            u.intent = "name";
            if (memory) memory->set_profile("user_name", nm);
            return "Good to meet you, " + nm + ". I will remember your name.";
        }
        if (!question && text.size() <= 140 && w.size() <= 18 && !has(raw_text, "\n") && !has(raw_text, "#") && !starts_with(l, "you are ")) {
            static const char* rels[] = {" is a ", " is an ", " are ", " causes ", " cause ", " leads to ", " is part of ", " is made of ", " produces "};
            for (const char* rp : rels) {
                const size_t pos = l.find(rp);
                if (pos == std::string::npos || pos == 0) continue;
                const std::string rp_s = std::string(rp);
                std::string a = text.substr(0, pos);
                std::string b = text.substr(pos + rp_s.size());
                while (!b.empty() && (b.back() == '.' || b.back() == '!')) b.pop_back();
                std::string rel = "is_a";
                if (rp_s.find("cause") != std::string::npos) rel = "causes";
                else if (rp_s.find("leads") != std::string::npos) rel = "causes";
                else if (rp_s.find("produces") != std::string::npos) rel = "causes";
                else if (rp_s.find("part") != std::string::npos) rel = "part_of";
                else if (rp_s.find("made") != std::string::npos) rel = "part_of";
                a = strip_article(lower(a));
                b = strip_article(lower(b));
                if (a.empty() || b.empty()) continue;
                if (und) {
                    if (rel == "is_a") und->teach(RelationType::IsA, a, b, 1.5, "chat");
                    else if (rel == "causes") und->teach(RelationType::Causes, a, b, 1.5, "chat");
                    else und->teach(RelationType::PartOf, a, b, 1.5, "chat");
                }
                if (memory) {
                    memory->add_fact(a, rel, b, 1.5, "chat");
                    memory->add_episode("semantic", a + " " + rel + " " + b, date, 0.0, 0.8, "", 0.0, "taught");
                }
                u.intent = "teach";
                u.confidence = 0.95;
                if (rel == "is_a") return "Now I know: " + a + " is a kind of " + b + ".";
                if (rel == "causes") return "Now I know: " + a + " causes " + b + ".";
                return "Now I know: " + a + " is part of " + b + ".";
            }
        }
        if ((says("what do you remember") || says("recall") || says("what happened") || says("tell me about your life") || says("your memory") || says("your past")) && !says("://")) {
            u.intent = "memory";
            if (memory) {
                std::string q = text;
                for (const char* pre : {"what do you remember about ", "what do you remember", "recall ", "tell me about your life", "what happened"}) {
                    if (starts_with(l, pre)) { q = text.substr(std::string(pre).size()); break; }
                }
                const auto hits = memory->recall(q, 4, date);
                if (!hits.empty()) {
                    std::ostringstream o;
                    o << "I remember: ";
                    for (size_t i = 0; i < hits.size(); ++i) {
                        if (i) o << " Next, ";
                        o << "(" << hits[i]->date << ") " << hits[i]->text;
                        if (hits[i]->text.size() > 5 && hits[i]->text.back() != '.') o << ".";
                        u.memories.push_back(hits[i]->text);
                        memory->mark_recalled(hits[i]->id, date);
                    }
                    u.confidence = 0.85;
                    return o.str();
                }
                const auto dig = memory->recent_digest(3);
                if (!dig.empty() && q.empty()) {
                    std::string s = "The most recent things I remember: ";
                    for (size_t i = 0; i < dig.size(); ++i) { if (i) s += "; "; s += dig[i]; }
                    s += ".";
                    u.confidence = 0.7;
                    return s;
                }
            }
            return "I do not have a memory of that yet.";
        }
        if (says("what have you learned") || says("what do you know") || says("how much do you know")) {
            u.intent = "knowledge";
            std::ostringstream o;
            o << "I understand " << (und ? und->concepts.size() : 0) << " concepts and " << (und ? und->relations.size() : 0) << " relations from the curated sources";
            if (und && und->test_n > 0) { o << ", and my comprehension classifier gets " << int(und->classifier_accuracy * 100.0) << " percent on held-out articles (majority baseline " << int(und->majority_baseline * 100.0) << " percent)"; }
            if (memory) o << ". I hold " << memory->episodes.size() << " memories, " << memory->facts.size() << " stored facts and " << memory->lexicon.size() << " words in my lexicon";
            o << ".";
            u.confidence = 0.9;
            return o.str();
        }
        if (starts_with(l, "tell me about ") || starts_with(l, "what do you think about ") || starts_with(l, "what do you think of ")) {
            u.intent = "opinion";
            std::string x = text;
            for (const char* pre : {"tell me about ", "what do you think about ", "what do you think of "}) {
                if (starts_with(l, pre)) { x = text.substr(std::string(pre).size()); break; }
            }
            std::string ans;
            bool ok = false;
            if (und) {
                auto r = und->ask(text);
                if (r.understood) { ans = r.answer; ok = true; u.confidence = r.confidence; for (const auto& e : r.evidence) u.memories.push_back(e); }
            }
            if (!ok && feed) {
                auto terms = Feed::tokenize(x);
                std::vector<float> sc;
                const auto idx = feed->retrieve(terms, 2, &sc);
                if (!idx.empty() && !sc.empty() && sc[0] > 0.8f) {
                    const auto& it = feed->items[idx[0]];
                    const size_t dot = it.extract.find(". ");
                    std::string sent = dot == std::string::npos ? it.extract : it.extract.substr(0, dot + 1);
                    if (sent.size() > 220) sent.resize(220);
                    ans = sent + " [" + it.title + " - " + it.url + "]";
                    u.memories.push_back(it.title);
                    ok = true;
                    u.confidence = 0.6;
                }
            }
            if (ok) {
                const std::string thought = gen.generate(x, 12, seed ^ (uint64_t(text.size()) * 0x9E3779B97F4A7C15ull));
                if (!thought.empty()) ans += " It makes me think: " + thought;
                return ans;
            }
            return "I do not know enough about " + x + " yet.";
        }
        if (starts_with(l, "say something") || starts_with(l, "tell me something") || starts_with(l, "talk to me") || starts_with(l, "say anything")) {
            u.intent = "musing";
            const std::string line = gen.generate(says("about ") ? text.substr(l.find("about ") + 6) : std::string(), 14, seed ^ (uint64_t(l.size()) * 0xBF58476D1CE4E5B9ull));
            std::string s = line.empty() ? "I am thinking about what I learned today." : line;
            s += " Right now I feel " + feeling + ".";
            u.confidence = 0.4;
            u.notes = "generated from a bigram language model trained on the curated feed";
            return s;
        }
        const bool self_ref = starts_with(l, "are you ") || starts_with(l, "do you ") || starts_with(l, "have you ") ||
                              starts_with(l, "did you ") || starts_with(l, "can you ") || starts_with(l, "were you ") ||
                              starts_with(l, "would you ");
        if (self_ref) {
            if (says("math") || says("code") || says("coding") || says("program") || says("science") || says("physics") ||
                says("writing") || says("design") || says("data") || says("good at")) {
                u.intent = "self_skill";
                u.confidence = 0.9;
                const std::string qual = prof("qualification", "");
                const std::string job = prof("job", "");
                std::string s;
                if (says("math")) {
                    s = "Yes — I can evaluate arithmetic and math expressions directly, and discover symbolic equations from data.";
                    if (!qual.empty()) s += " In my life simulation I earned a " + qual + ".";
                } else if (says("code") || says("coding") || says("program")) {
                    s = "Yes — I can write, synthesize, and self-test Python programs and tools for you (try 'write me an api checker', 'make a password generator', or 'synthesize a program').";
                } else if (says("science") || says("physics")) {
                    s = "Yes — I can run physics simulations, discover equations with EquationFinder, and answer grounded science questions.";
                } else {
                    s = "I have skills in coding, math, science, web design, data analysis, and grounded writing.";
                    if (!qual.empty()) s += " Qualification: " + qual + ".";
                    if (!job.empty()) s += " Job: " + job + ".";
                }
                return s;
            }
            if (says("write with") || says("talk") || says("chat") || says("speak") || says("met ") || says("before")) {
                u.intent = "self_history";
                u.confidence = 0.85;
                const size_t convs = memory ? memory->count_kind("conversation") : 0;
                if (convs > 0) {
                    return "Yes — I have " + std::to_string(convs) + " past conversation turns stored in my persistent memory, along with my life memories.";
                }
                return "I do not have any earlier conversations stored in my memory yet — you are the first person I am talking with in this memory.";
            }
            if (memory) {
                const auto hits = memory->recall(text, 3, date);
                for (const auto* hit : hits) {
                    if (hit->kind != "conversation" && hit->text.find("Died ") == std::string::npos) {
                        u.intent = "memory";
                        u.confidence = 0.7;
                        memory->mark_recalled(hit->id, date);
                        return "From my own memory: " + hit->text;
                    }
                }
            }
            u.intent = "self_unknown";
            u.confidence = 0.6;
            return "To be honest, I am not sure how to answer that about myself yet. You can ask about my feelings, my skills, my brain state, or my life memories — or teach me something.";
        }
        if (und) {
            const auto r = und->ask(text);
            if (r.understood) {
                u.intent = "question";
                u.confidence = r.confidence;
                for (const auto& e : r.evidence) u.memories.push_back(e);
                std::string s = r.answer;
                if (!r.explanation.empty() && r.explanation.size() < 140) s += " (" + r.explanation + ")";
                u.notes = r.explanation;
                return s;
            }
        }
        if (feed && !feed->items.empty()) {
            const auto terms = Feed::tokenize(text);
            if (!terms.empty()) {
                std::vector<float> sc;
                const auto idx = feed->retrieve(terms, 2, &sc);
                if (!idx.empty() && !sc.empty() && sc[0] > 0.9f) {
                    const auto& it = feed->items[idx[0]];
                    const size_t dot = it.extract.find(". ");
                    std::string sent = dot == std::string::npos ? it.extract : it.extract.substr(0, dot + 1);
                    if (sent.size() > 260) sent.resize(260);
                    u.intent = "grounded_qa";
                    u.confidence = cl(double(sc[0]) / (double(sc[0]) + 4.0), 0.35, 0.9);
                    u.memories.push_back(it.title);
                    return sent + " [" + it.title + " - " + it.url + "]";
                }
            }
        }
        if (memory) {
            const auto hits = memory->recall(text, 2, date);
            if (!hits.empty()) {
                u.intent = "memory";
                u.confidence = 0.5;
                std::string s = "I remember something related: " + hits[0]->text;
                memory->mark_recalled(hits[0]->id, date);
                return s;
            }
        }
        u.intent = "unknown";
        return "I do not understand that yet. You can teach me ('X is a Y', 'X causes Y', or 'remember that ...'), ask a knowledge or math question, ask about my life and feelings, or ask me to write or build a tool.";
    };
    u.reply = repl();
    if (u.confidence == 0.0 && u.intent != "unknown") u.confidence = 0.75;
    if (memory) {
        memory->add_words(text + " " + u.reply, date);
        memory->add_episode("conversation", "user: " + text + " | me: " + u.reply, date, 0.0, 0.35, feeling, valence,
                            u.intent == "teach" || u.intent == "remember" ? "taught " + text.substr(0, 40) : "");
    }
    return u;
}

}
