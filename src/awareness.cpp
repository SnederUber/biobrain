#include "biobrain/awareness.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>

namespace bio {

namespace {

double cl(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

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

std::string lo(std::string s) { for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c))); return s; }

std::vector<std::string> toks(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) cur.push_back(char(std::tolower(static_cast<unsigned char>(c))));
        else if (!cur.empty()) { if (cur.size() >= 3) out.push_back(cur); cur.clear(); }
    }
    if (cur.size() >= 3) out.push_back(cur);
    return out;
}

double entropy_norm(const std::vector<double>& counts) {
    double tot = 0.0;
    int k = 0;
    for (double c : counts) { tot += c; if (c > 0.0) ++k; }
    if (tot <= 0.0 || k <= 1) return 0.0;
    double h = 0.0;
    for (double c : counts) if (c > 0.0) { const double p = c / tot; h -= p * std::log(p); }
    return h / std::log(double(counts.size()));
}

double mutual_info_bits(const std::vector<int>& a, const std::vector<int>& b) {
    const size_t n = std::min(a.size(), b.size());
    if (n < 4) return 0.0;
    std::map<std::pair<int, int>, double> joint;
    std::map<int, double> pa, pb;
    for (size_t i = 0; i < n; ++i) { joint[{a[i], b[i]}] += 1.0; pa[a[i]] += 1.0; pb[b[i]] += 1.0; }
    double mi = 0.0;
    for (const auto& kv : joint) {
        const double pj = kv.second / double(n);
        const double px = pa[kv.first.first] / double(n);
        const double py = pb[kv.first.second] / double(n);
        if (pj > 0.0 && px > 0.0 && py > 0.0) mi += pj * std::log2(pj / (px * py));
    }
    return std::max(0.0, mi);
}

}

std::string AwarenessReport::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"note\":\"indicator battery for functional correlates of consciousness theories; these measure function only and are not phenomenal consciousness; none of these measurements can establish phenomenal consciousness\","
      << "\"verdict\":\"" << jstr(verdict) << "\",\"functional_score\":" << functional_score
      << ",\"network_integration\":" << network_integration << ",\"network_differentiation\":" << network_differentiation
      << ",\"phi_proxy\":" << phi_proxy << ",\"indicators\":{";
    for (size_t i = 0; i < indicators.size(); ++i) {
        if (i) o << ",";
        o << "\"" << jstr(indicators[i].name) << "\":" << indicators[i].value;
    }
    o << "},\"indicator_details\":{";
    for (size_t i = 0; i < indicators.size(); ++i) {
        if (i) o << ",";
        o << "\"" << jstr(indicators[i].name) << "\":\"" << jstr(indicators[i].detail) << "\"";
    }
    o << "},\"theories\":[";
    for (size_t i = 0; i < theories.size(); ++i) {
        if (i) o << ",";
        o << "{\"theory\":\"" << jstr(theories[i].theory) << "\",\"status\":\"" << jstr(theories[i].status)
          << "\",\"score\":" << theories[i].score << ",\"note\":\"" << jstr(theories[i].note) << "\"}";
    }
    o << "]}";
    return o.str();
}

AwarenessReport assess_awareness(const GlobalWorkspace& ws, const SelfModel& self, const AffectSystem& affect,
                                 const Understanding& und, const MemoryStore* mem) {
    AwarenessReport r;
    const double cycles = double(std::max<uint64_t>(1, ws.cycles));
    const double ign_rate = double(ws.ignitions) / cycles;

    double coal = 0.0, voice_len = 0.0;
    std::map<std::string, double> winners;
    for (const auto& h : ws.history) {
        coal += double(h.coalition.size());
        voice_len += double(h.voice.size());
        winners[h.module] += 1.0;
    }
    const double hist_n = double(std::max<size_t>(1, ws.history.size()));
    const double coal_mean = coal / hist_n;
    std::vector<double> wc;
    for (const auto& kv : winners) wc.push_back(kv.second);
    const double diversity = entropy_norm(wc);
    double stability = 0.0;
    for (size_t i = 1; i < ws.history.size(); ++i) if (ws.history[i].module == ws.history[i - 1].module) stability += 1.0;
    stability = ws.history.size() > 1 ? stability / double(ws.history.size() - 1) : 0.0;

    double pivotal = 0.0, redundant = 0.0, margin_sum = 0.0;
    int margin_n = 0, causal_changes = 0, causal_total = 0;
    std::set<std::string> causal_modules;
    auto coalition_of = [&](const std::vector<WsItem>& contents, const std::string& skip) {
        std::vector<std::string> out;
        if (contents.empty()) return out;
        double top = -1.0;
        for (const auto& it : contents) if (it.module != skip && it.salience > top) top = it.salience;
        if (top < ws.threshold) return out;
        for (const auto& it : contents) {
            if (it.module == skip) continue;
            if (it.salience < std::max(ws.threshold, top - 0.45)) continue;
            out.push_back(it.module);
            if (out.size() >= 5) break;
        }
        return out;
    };
    for (const auto& contents : ws.trace) {
        if (contents.size() < 2) continue;
        const double top = contents[0].salience, second = contents[1].salience;
        if (top >= ws.threshold) {
            const double margin = top - second;
            margin_sum += margin;
            ++margin_n;
            if (margin < 0.05) ++pivotal;
            if (second >= top - 0.12) ++redundant;
            const auto base = coalition_of(contents, "");
            std::set<std::string> mods;
            for (const auto& it : contents) mods.insert(it.module);
            for (const auto& m : mods) {
                ++causal_total;
                if (coalition_of(contents, m) != base) {
                    ++causal_changes;
                    causal_modules.insert(m);
                }
            }
        }
    }
    const double pivotal_frac = margin_n > 0 ? pivotal / double(margin_n) : 0.0;
    const double redundancy = margin_n > 0 ? redundant / double(margin_n) : 0.0;
    const double causal_sensitivity = causal_total > 0 ? double(causal_changes) / double(causal_total) : 0.0;

    const size_t n = ws.trace.size();
    double integration = 0.0, differentiation = 0.0, phi = 0.0;
    if (n >= 8) {
        std::set<std::string> modset;
        for (const auto& t : ws.trace) for (const auto& it : t) modset.insert(it.module);
        std::vector<std::string> mods(modset.begin(), modset.end());
        const size_t M = mods.size();
        if (M >= 2) {
            std::vector<std::vector<int>> act(M, std::vector<int>(n, 0));
            std::vector<std::vector<float>> sal(M, std::vector<float>(n, 0.0f));
            for (size_t t = 0; t < n; ++t) {
                for (const auto& it : ws.trace[t]) {
                    const auto mi = std::find(mods.begin(), mods.end(), it.module);
                    if (mi != mods.end()) sal[size_t(mi - mods.begin())][t] = float(it.salience);
                }
            }
            for (size_t m = 0; m < M; ++m) {
                double mean = 0.0;
                int cnt = 0;
                for (size_t t = 0; t < n; ++t) if (sal[m][t] > 0.0f) { mean += double(sal[m][t]); ++cnt; }
                mean /= double(std::max(1, cnt));
                for (size_t t = 0; t < n; ++t) act[m][t] = (sal[m][t] > 0.0f && double(sal[m][t]) >= mean) ? 1 : 0;
            }
            std::vector<double> rates;
            for (size_t m = 0; m < M; ++m) {
                int c = 0;
                for (int v : act[m]) c += v;
                rates.push_back(double(c) / double(n));
            }
            double mi_sum = 0.0, max_mi = 0.0;
            for (size_t a = 0; a < M; ++a) for (size_t b = a + 1; b < M; ++b) {
                const double mi = mutual_info_bits(act[a], act[b]);
                const double ha = -(rates[a] > 0 ? rates[a] * std::log2(rates[a]) : 0.0) - (rates[a] < 1 ? (1 - rates[a]) * std::log2(std::max(1e-9, 1 - rates[a])) : 0.0);
                const double hb = -(rates[b] > 0 ? rates[b] * std::log2(rates[b]) : 0.0) - (rates[b] < 1 ? (1 - rates[b]) * std::log2(std::max(1e-9, 1 - rates[b])) : 0.0);
                mi_sum += mi;
                max_mi += std::min(ha, hb);
            }
            integration = max_mi > 1e-9 ? cl(mi_sum / max_mi, 0.0, 1.0) : 0.0;
            std::map<std::vector<int>, int> patterns;
            for (size_t t = 0; t < n; ++t) {
                std::vector<int> pat(M);
                for (size_t m = 0; m < M; ++m) pat[m] = act[m][t];
                patterns[pat] += 1;
            }
            double hpx = 0.0;
            for (const auto& kv : patterns) { const double p = double(kv.second) / double(n); hpx -= p * std::log(p); }
            differentiation = cl(hpx / std::log(double(std::min<size_t>(n, size_t(1) << std::min<size_t>(M, 8)))), 0.0, 1.0);
            phi = integration * differentiation;
        }
    }

    const double mc_cal = cl(1.0 - self.brier * 4.0, 0.0, 1.0);
    const double pred_skill = cl(1.0 - self.prediction_error_ema * 3.0, 0.0, 1.0);
    const double agency = cl(self.agency_accuracy, 0.0, 1.0);
    const double continuity = cl((self.self_consistency + 1.0) * 0.5, 0.0, 1.0);
    const double narrative = cl(double(self.narrative.size()) / 20.0, 0.0, 1.0);
    double report_parity = 0.0;
    double memory_retention = 0.0;
    if (mem) {
        const std::string att = mem->get_profile("attention");
        const std::string voice = mem->get_profile("inner_voice");
        if (!att.empty() && !voice.empty()) {
            std::string core = att;
            const size_t br = core.find("[with");
            if (br != std::string::npos) core = core.substr(0, br);
            const auto ta = toks(core), tv = toks(voice);
            int hit = 0;
            for (const auto& w : ta) if (std::find(tv.begin(), tv.end(), w) != tv.end()) ++hit;
            report_parity = ta.empty() ? 0.0 : double(hit) / double(ta.size());
        }
        memory_retention = mem->episodes.empty() ? 0.0 : cl(1.0 - double(mem->pruned) / double(std::max<uint64_t>(1, mem->total_added + mem->pruned)), 0.0, 1.0);
    }
    const double self_depth = 0.25 * (mc_cal + pred_skill + continuity + narrative);
    const double affect_range = cl((affect.peak_valence - affect.trough_valence), 0.0, 1.0);

    auto add = [&](const std::string& name, double value, const std::string& detail) {
        Indicator i;
        i.name = name;
        i.value = cl(value, 0.0, 1.0);
        i.detail = detail;
        r.indicators.push_back(i);
    };
    add("ignition_rate", ign_rate, "fraction of workspace cycles that reached ignition threshold");
    add("coalition_size", cl((coal_mean - 1.0) / 4.0, 0.0, 1.0), "mean bound modules per broadcast (1..5 normalized); raw " + std::to_string(coal_mean));
    add("attention_diversity", diversity, "normalized entropy of winning modules across ignitions");
    add("stream_stability", stability, "share of consecutive ignitions with the same winning module");
    add("winner_margin_pivotal", pivotal_frac, "share of cycles where runner-up was within 0.05 salience (competition sensitivity)");
    add("coalition_redundancy", redundancy, "share of cycles where runner-up was bound into the coalition (redundant access)");
    add("causal_sensitivity", causal_sensitivity, "share of leave-one-module-out perturbations that change the winning content; " + std::to_string(causal_modules.size()) + " modules were causally relevant at least once");
    add("network_integration", integration, "normalized pairwise mutual information between module activations (above each module's own mean salience) across cycles");
    add("network_differentiation", differentiation, "entropy of joint above-mean module activation patterns across cycles");
    add("phi_proxy", phi, "integration x differentiation over " + std::to_string(n) + " workspace cycles; a coarse proxy, not IIT's cause-effect structure");
    add("metacognitive_calibration", mc_cal, "1 - 4 x Brier score of self-prediction confidence");
    add("self_prediction", pred_skill, "accuracy of the online forward model of own next state");
    add("agency_attribution", agency, "efference-copy agency accuracy (chance 0.5)");
    add("self_continuity", continuity, "mean cosine similarity between successive self vectors, rescaled");
    add("autobiographical_depth", narrative, "narrative chapters / 20");
    add("self_model_depth", self_depth, "mean of metacognition, self-prediction, continuity and narrative");
    add("report_parity", report_parity, "token overlap between inner voice and the attended broadcast report");
    add("affect_range", affect_range, "peak minus trough valence experienced");
    add("memory_retention", memory_retention, "share of memories kept after consolidation pruning");
    add("understanding_diversity", cl(double(und.concepts.size()) / 200.0, 0.0, 1.0) * cl(double(und.relations.size()) / 80.0, 0.0, 1.0), std::to_string(und.concepts.size()) + " concepts, " + std::to_string(und.relations.size()) + " relations");

    r.network_integration = integration;
    r.network_differentiation = differentiation;
    r.phi_proxy = phi;

    auto theory = [&](const std::string& name, const std::string& status, double score, const std::string& note) {
        TheoryRow t;
        t.theory = name;
        t.status = status;
        t.score = cl(score, 0.0, 1.0);
        t.note = note;
        r.theories.push_back(t);
    };
    const bool has_tc = ws.thalamocortical_feedbacks > 0;
    theory("Global Workspace Theory", "implemented (functional)", 0.75 * cl(0.5 * ign_rate + 0.3 * diversity + 0.2 * stability, 0.0, 1.0) + (has_tc ? 0.18 : 0.1),
           has_tc ? "salience competition, ignition threshold, coalition broadcast, inner voice, top-down thalamocortical feedback"
                  : "salience competition, ignition threshold, coalition broadcast, inner voice; thalamocortical feedback ready");
    theory("Higher-Order / metacognition", "partial", 0.5 * mc_cal + 0.3 * pred_skill + 0.2 * narrative,
           "self-interpreter net, Brier calibration, reflections; no higher-order theory of the workspace itself");
    theory("Attention Schema Theory", "partial", 0.4 * cl(ws.attention, 0.0, 1.0) + 0.4 * report_parity + 0.2 * diversity,
           "attention_target + self-reported attention; schema is a label, not a learned model of attention");
    theory("Predictive processing", "partial", 0.5 * pred_skill + 0.3 * mc_cal + 0.2 * affect_range,
           "online forward model of own state and sensory prediction error; no deep hierarchical generative model");
    theory("Recurrent processing", ws.recurrent_rounds > 1 ? "implemented (functional)" : "partial",
           0.4 * cl(coal_mean / 4.0, 0.0, 1.0) + 0.3 * stability + 0.3 * cl(voice_len / hist_n / 200.0, 0.0, 1.0),
           ws.recurrent_rounds > 1 ? "multi-round recurrent coalition elaboration with top-down feedback"
                                   : "one-shot coalition rebound; no multi-round recurrent elaboration");
    theory("Integrated Information (IIT)", "proxy only", phi,
           "integration x differentiation across module activations; not the cause-effect structure of the full substrate");
    theory("Embodied / enactive", "partial", 0.5 * affect_range + 0.3 * (affect.updates > 0 ? 1.0 : 0.0) + 0.2 * self_depth,
           "flesh, homeostasis, affect and actions in a body; body is a lumped model");
    theory("Reportability / global availability", "implemented (functional)", 0.6 * report_parity + 0.4 * cl(voice_len / hist_n / 160.0, 0.0, 1.0),
           "workspace content can be reported by chat and inner voice");
    theory("Adversarial / no-report paradigms", "absent", 0.0, "no clinical, lesion or adversarial self-report tests");
    double sum = 0.0;
    for (const auto& t : r.theories) sum += t.score;
    r.functional_score = r.theories.empty() ? 0.0 : sum / double(r.theories.size());
    r.verdict = "functional indicators measured across theories (score " + std::to_string(int(r.functional_score * 1000.0) / 10.0) + " percent); no test establishes phenomenal consciousness; status: unproven and not claimed";
    return r;
}

}
