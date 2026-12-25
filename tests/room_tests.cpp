#include "biobrain/config.hpp"
#include "biobrain/create.hpp"
#include "biobrain/feed.hpp"
#include "biobrain/memory_store.hpp"
#include "biobrain/room.hpp"
#include "biobrain/workspace.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

std::string find_feed() {
    for (const char* c : {"data/feed", "../data/feed", "../../data/feed"}) {
        if (std::filesystem::exists(std::filesystem::path(c) / "curated.jsonl")) return c;
    }
    throw std::runtime_error("curated feed not found");
}

std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void test_equation_finder() {
    bio::Dataset d;
    d.names = {"x1", "x2", "y"};
    d.cols.assign(3, {});
    for (int i = 1; i <= 12; ++i) {
        const double a = double((i * 7) % 11) + 0.5, b = double((i * 5) % 9) + 1.0;
        d.cols[0].push_back(a);
        d.cols[1].push_back(b);
        d.cols[2].push_back(3.0 * a + 2.0 * b);
    }
    bio::EquationFinder ef;
    const bio::DiscoveredLaw law = ef.discover(d, "y", 3);
    require(law.ok, "two-term linear law found");
    require(contains(law.formula, "3 * x1") && contains(law.formula, "2 * x2"), "coefficients recovered");
    require(law.test_r2 > 0.999, "test r2 near one");
    const double pred = law.eval({4.0, 5.0});
    require(std::fabs(pred - 22.0) < 1e-3, "discovered law evaluates correctly");
    bio::Dataset sq;
    sq.names = {"t", "s"};
    sq.cols.assign(2, {});
    for (int i = 1; i <= 12; ++i) { const double t = 0.3 * i; sq.cols[0].push_back(t); sq.cols[1].push_back(4.905 * t * t); }
    const bio::DiscoveredLaw law2 = ef.discover(sq, "s", 5);
    require(law2.ok && contains(law2.formula, "t^2"), "square law found from noisy-free data");
    require(std::fabs(law2.eval({3.0}) - 4.905 * 9.0) / (4.905 * 9.0) < 0.01, "square law predicts");
    bio::Dataset tiny;
    tiny.names = {"a"};
    tiny.cols.assign(1, {1.0, 2.0});
    require(!ef.discover(tiny, "", 1).ok, "too-small dataset abstains");
}

void test_lab_discovery() {
    for (const auto& ph : bio::lab_phenomena()) {
        bool any = false;
        for (uint64_t s = 1; s <= 3 && !any; ++s) {
            bio::LabLog log;
            const bio::DiscoveredLaw law = bio::lab_discover(ph, 8, s, &log);
            if (law.ok) {
                any = true;
                require(law.test_r2 > 0.98, "lab law high r2");
                require(law.max_rel_err < 0.03, "lab law predicts new experiments");
                require(log.inputs.size() >= 8 && log.outputs.size() == log.inputs.size(), "experiments logged");
                require(law.terms >= 1 && law.terms <= 2, "parsimonious law");
            }
        }
        require(any, "lab phenomenon discoverable");
    }
    const bio::DiscoveredLaw pen = bio::lab_discover("pendulum", 10, 7, nullptr);
    require(pen.ok && contains(pen.formula, "sqrt") && contains(pen.formula, "length"), "pendulum period law form");
    const bio::DiscoveredLaw res = bio::lab_discover("resistor", 10, 7, nullptr);
    require(res.ok && std::fabs(res.coef[0] - 47.0) < 1.5, "unknown resistance measured ~47 ohm");
    const bio::DiscoveredLaw bad = bio::lab_discover("telepathy", 8, 1, nullptr);
    require(!bad.ok && contains(bad.formula, "unknown phenomenon"), "unknown phenomenon abstains");
}

void test_synthesizer() {
    bio::ProgramSynthesizer ps;
    const auto tasks = bio::ProgramSynthesizer::builtin_tasks();
    require(tasks.size() >= 12, "builtin synthesis tasks");
    int solved = 0;
    for (const auto& t : tasks) {
        const bio::SynthResult r = ps.synthesize(t, 3);
        if (!r.ok) continue;
        ++solved;
        require(r.hidden_passed == r.hidden_total && r.hidden_total >= 2, "synthesized program passes hidden tests");
        require(r.visible_passed == r.visible_total, "synthesized program passes visible tests");
        require(contains(r.python, "def " + t.name + "(xs):") && contains(r.python, "return"), "python code emitted");
        require(!r.pipeline.empty(), "pipeline recorded");
    }
    require(solved == int(tasks.size()), "search solves every builtin program synthesis task");
    bio::SynthTask custom;
    custom.name = "sum_squares";
    custom.description = "sum of squares";
    custom.examples = {{{1, 2}, {5}}, {{3, 0}, {9}}};
    custom.hidden = {{{4, 5}, {41}}, {{-2, 1}, {5}}};
    const bio::SynthResult r = ps.synthesize(custom, 3);
    require(r.ok && contains(r.pipeline, "square") && contains(r.pipeline, "sum"), "finds square then sum");
    require(contains(r.json(), "\"ok\":true") && contains(r.json(), "\"hidden_passed\":2"), "synth json");
    bio::SynthTask impossible;
    impossible.name = "impossible";
    impossible.description = "returns a value that no op sequence produces";
    impossible.examples = {{{1, 2}, {77777}}};
    impossible.hidden = {{{3}, {77777}}};
    require(!ps.synthesize(impossible, 2).ok, "unsolvable task reports failure");
}

void test_inventor(const std::string& feed_dir) {
    bio::Feed feed;
    std::string err;
    require(feed.load(feed_dir, err), "feed loads");
    bio::Understanding und;
    und.build(feed, 2026);
    bio::Inventor inv;
    inv.feed = &feed;
    inv.und = &und;
    const auto a = inv.invent("solar energy storage", 3, 11);
    const auto b = inv.invent("solar energy storage", 3, 11);
    require(a.size() == 3, "three inventions proposed");
    require(a[0].title == b[0].title && a[0].mechanism == b[0].mechanism, "invention deterministic for seed");
    for (const auto& i : a) {
        require(i.novelty >= 0.0 && i.novelty <= 1.0 && i.plausibility > 0.0 && i.score > 0.0, "scores bounded");
        require(i.parts.size() == 3 && i.evidence.size() >= 2, "parts and grounded evidence present");
        require(contains(i.prediction, "Testable prediction"), "falsifiable prediction stated");
        require(i.mechanism.find("From what is known") != std::string::npos, "mechanism cites knowledge");
    }
    require(a[0].score >= a[1].score && a[1].score >= a[2].score, "ranked by score");
    require(contains(a[0].json(), "\"title\":") && contains(a[0].json(), "\"novelty\":"), "invention json");
    const auto none = inv.invent("", 3, 11);
    require(none.empty() || none.size() <= 3, "empty brief handled");
}

void test_workspace() {
    bio::GlobalWorkspace ws;
    ws.reset();
    ws.submit("affect", "I feel calm", 0.4);
    ws.submit("discovery", "I found the law T = k sqrt(L)", 0.8);
    ws.submit("self", "I am curious", 0.5);
    require(ws.ignite("I notice I am learning."), "ignition above threshold");
    require(ws.ignitions == 1 && ws.cycles == 1, "ignition counted");
    require(ws.attention_target == "discovery" && contains(ws.current_broadcast, "T = k sqrt(L)"), "winner broadcast");
    require(contains(ws.current_broadcast, "affect") && contains(ws.current_broadcast, "self"), "coalition includes bound contents");
    require(contains(ws.current_voice, "I notice") && contains(ws.current_voice, "I notice I am learning."), "inner voice includes self-reflection");
    require(ws.inbox.empty(), "inbox cleared after ignition");
    ws.submit("noise", "faint signal", 0.1);
    require(!ws.ignite(), "below-threshold content does not ignite");
    require(ws.ignitions == 1 && ws.cycles == 2, "failed ignition counted as cycle only");
    for (int i = 0; i < 340; ++i) { ws.submit("attention", "cycle " + std::to_string(i), 0.6); ws.ignite(); }
    require(ws.history.size() <= 300, "history bounded");
    const std::string js = ws.status_json();
    require(contains(js, "not phenomenal consciousness") && contains(js, "\"ignitions\":") && contains(js, "\"last_voice\":"), "workspace json states honest scope");
}

bio::Config room_cfg(const std::string& feed) {
    bio::Config cfg;
    cfg.mode = bio::RunMode::Tiered;
    cfg.neurons = 400000;
    cfg.modules = 32;
    cfg.degree = 4;
    cfg.warm_neurons = 400;
    cfg.hot_neurons = 64;
    cfg.hot_block = 16;
    cfg.warm_set = true;
    cfg.hot_set = true;
    cfg.vram_gb = 4.0;
    cfg.seed = 31;
    cfg.quiet = true;
    cfg.feed_dir = feed;
    cfg.start_date = "2026-01-01";
    cfg.learn_every_ms = 20.0;
    cfg.eye_dir = "no_such_eyes_dir";
    return cfg;
}

void test_room(const std::string& feed_dir) {
    const std::string dir = "room_test_tmp";
    std::filesystem::remove_all(dir);
    bio::Config cfg = room_cfg(feed_dir);
    cfg.room_dir = dir;
    bio::Room room;
    room.initialize(cfg);
    room.run(6);
    require(room.days.size() == 6, "six room days");
    int passed = 0, tasks = 0, disc = 0, syn = 0, ret_ok = 0, ret_n = 0;
    for (const auto& d : room.days) {
        tasks += d.tasks;
        passed += d.passed;
        if (d.discovery_ok) ++disc;
        if (d.synth_ok) ++syn;
        if (d.day > 0) { ++ret_n; if (d.retention_ok) ++ret_ok; }
        require(!d.inner_voice.empty() && d.ws_ignitions >= 1, "workspace ignited each day");
        require(!d.feeling.empty(), "feeling recorded");
        require(d.memory_episodes > 0 && d.lexicon > 0, "memory grows");
    }
    require(tasks >= 30 && double(passed) / double(tasks) > 0.9, "high task pass rate in the room");
    require(disc == 6, "a law discovered every day");
    require(syn == 6, "a program synthesized every day");
    require(ret_n == 5 && ret_ok == 5, "taught facts retained across days");
    require(room.self.reflectivity_index() > 0.0 && room.self.narrative.size() >= 6, "self-model develops with chapters");
    require(room.mem.consolidations >= 6, "nightly consolidation");
    require(std::filesystem::exists(std::filesystem::path(dir) / "memory.txt"), "persistent memory saved");
    require(std::filesystem::exists(std::filesystem::path(dir) / "days.jsonl"), "day log saved");
    require(std::filesystem::exists(std::filesystem::path(dir) / "workspace" / "room" / "inventions" / "log.md"), "invention log written");
    require(std::filesystem::exists(std::filesystem::path(dir) / "workspace" / "room" / "discoveries" / "pendulum.md"), "discovery report written");
    require(std::filesystem::exists(std::filesystem::path(dir) / "workspace" / "room" / "code" / "synth_sum_doubled.py"), "synthesized python written");
    const std::string rep = room.report_json();
    require(contains(rep, "\"mode\":\"room\"") && contains(rep, "\"pass_rate\":") && contains(rep, "\"discoveries\":6") && contains(rep, "\"syntheses\":6"), "room report");
    require(contains(rep, "\"workspace\":{\"note\":\"functional global-workspace") && contains(rep, "\"skills\":{\"code\":"), "room report has workspace and skills");
    const double xp1 = room.skills.book.xp[int(bio::Skill::Code)];
    bio::Room room2;
    room2.initialize(cfg);
    room2.run(2);
    require(room2.days.size() == 2 && room2.days[0].day == 6, "room resumes day numbering from checkpoint");
    require(room2.mem.episodes.size() > room.mem.episodes.size(), "memories accumulate across sessions");
    require(room2.mem.get_profile("name") == "Roomling", "room identity persisted");
    (void)xp1;
    int lines = 0;
    {
        std::ifstream f(dir + "/days.jsonl");
        std::string line;
        while (std::getline(f, line)) if (!line.empty()) ++lines;
    }
    require(lines == 8, "day log appended across sessions");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

void test_room_config() {
    const char* argv[] = {"biobrain", "--room", "3", "--room-dir", "rr", "--discover", "pendulum", "--invent", "water", "--quiet"};
    std::vector<std::string> args(argv, argv + 9);
    std::vector<char*> ptrs;
    for (auto& a : args) ptrs.push_back(const_cast<char*>(a.c_str()));
    const bio::Config cfg = bio::parse_config(int(ptrs.size()), ptrs.data());
    require(cfg.room_days == 3 && cfg.room_dir == "rr", "room flags parsed");
    require(cfg.discover_target == "pendulum" && cfg.invent_brief == "water", "discover and invent flags parsed");
}

}

int main() {
    try {
        const std::string feed_dir = find_feed();
        test_equation_finder();
        test_lab_discovery();
        test_synthesizer();
        test_inventor(feed_dir);
        test_workspace();
        test_room(feed_dir);
        test_room_config();
        std::cout << "all room tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "room test failure: " << e.what() << "\n";
        return 1;
    }
}
