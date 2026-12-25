#include "biobrain/workspace.hpp"

#include <algorithm>
#include <iomanip>
#include <sstream>

namespace bio {

namespace {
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
}

void GlobalWorkspace::reset() {
    inbox.clear();
    history.clear();
    trace.clear();
    current_broadcast.clear();
    attention_target.clear();
    current_voice.clear();
    attention = 0.0;
    cycles = ignitions = thalamocortical_feedbacks = 0;
}

void GlobalWorkspace::submit(const std::string& module, const std::string& content, double salience) {
    if (content.empty()) return;
    WsItem it;
    it.module = module;
    it.content = content;
    it.salience = std::max(0.0, std::min(1.0, salience));
    inbox.push_back(std::move(it));
}

bool GlobalWorkspace::ignite(const std::string& self_reflection) {
    ++cycles;
    if (inbox.empty()) return false;
    std::stable_sort(inbox.begin(), inbox.end(), [](const WsItem& a, const WsItem& b) { return a.salience > b.salience; });
    trace.push_back(inbox);
    if (trace.size() > 300) trace.erase(trace.begin());
    const WsItem win = inbox.front();
    if (win.salience < threshold) {
        inbox.clear();
        return false;
    }
    const int rounds = std::max(1, recurrent_rounds);
    for (int r = 1; r < rounds; ++r) {
        for (size_t i = 1; i < inbox.size(); ++i) {
            if (inbox[i].module != win.module && inbox[i].salience >= threshold * 0.85) {
                inbox[i].salience = std::min(1.0, inbox[i].salience + 0.04 * win.salience);
            }
        }
        std::stable_sort(inbox.begin() + 1, inbox.end(), [](const WsItem& a, const WsItem& b) { return a.salience > b.salience; });
    }
    WsIgnition ig;
    ig.cycle = cycles;
    ig.module = win.module;
    ig.salience = win.salience;
    ig.broadcast = win.content;
    ig.coalition.push_back(win.module);
    std::string extra;
    for (size_t i = 1; i < inbox.size() && ig.coalition.size() < 5; ++i) {
        if (inbox[i].salience < std::max(threshold, win.salience - 0.45)) continue;
        if (inbox[i].module == win.module) continue;
        ig.coalition.push_back(inbox[i].module);
        if (!extra.empty()) extra += "; ";
        extra += inbox[i].module + ": " + inbox[i].content;
    }
    if (!extra.empty()) ig.broadcast += "  [with " + extra + "]";
    ig.voice = "I notice " + win.module + ": " + win.content;
    if (!self_reflection.empty()) ig.voice += " " + self_reflection;
    current_broadcast = ig.broadcast;
    current_voice = ig.voice;
    attention = win.salience;
    attention_target = win.module;
    history.push_back(ig);
    if (history.size() > 300) history.erase(history.begin());
    ++ignitions;
    inbox.clear();
    return true;
}

std::string GlobalWorkspace::status_json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"note\":\"functional global-workspace model (GWT-like ignition, multi-round coalition broadcast, thalamocortical feedback, attention schema, metacognitive monitor); not phenomenal consciousness\","
      << "\"cycles\":" << cycles << ",\"ignitions\":" << ignitions << ",\"recurrent_rounds\":" << recurrent_rounds
      << ",\"thalamocortical_feedbacks\":" << thalamocortical_feedbacks << ",\"threshold\":" << threshold
      << ",\"attention\":" << attention << ",\"attention_target\":\"" << jstr(attention_target)
      << "\",\"current_broadcast\":\"" << jstr(current_broadcast) << "\",\"last_voice\":\"" << jstr(current_voice)
      << "\",\"history\":" << history.size() << ",\"recent\":[";
    const size_t start = history.size() > 5 ? history.size() - 5 : 0;
    for (size_t i = start; i < history.size(); ++i) {
        if (i > start) o << ",";
        o << "{\"cycle\":" << history[i].cycle << ",\"module\":\"" << jstr(history[i].module) << "\",\"salience\":" << history[i].salience
          << ",\"broadcast\":\"" << jstr(history[i].broadcast) << "\"}";
    }
    o << "]}";
    return o.str();
}

}
