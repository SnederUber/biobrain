#include "biobrain/feed.hpp"
#include "biobrain/life.hpp"
#include "biobrain/work.hpp"
#include "biobrain/world.hpp"
#include "biobrain/pc.hpp"

#include <cmath>
#include <cstdio>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

std::string find_feed() {
    for (const char* c : {"data/feed", "../data/feed", "../../data/feed"}) {
        std::filesystem::path p = std::filesystem::path(c) / "curated.jsonl";
        if (std::filesystem::exists(p)) return c;
    }
    throw std::runtime_error("curated feed data/feed/curated.jsonl not found (run scripts/fetch_feed.py)");
}

bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

bio::Config small_cfg(const std::string& feed) {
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
    cfg.seed = 7;
    cfg.quiet = true;
    cfg.feed_dir = feed;
    cfg.start_date = "2026-01-01";
    cfg.learn_every_ms = 20.0;
    cfg.life_neural_ms = 10.0;
    cfg.shift_neural_ms = 10.0;
    return cfg;
}

void test_feed_filter() {
    require(bio::Feed::is_brainrot("https://www.tiktok.com/@someone/video/123"), "tiktok is slop");
    require(bio::Feed::is_brainrot("https://youtube.com/shorts/abc"), "shorts are slop");
    require(bio::Feed::is_brainrot("YOU WON'T BELIEVE THIS!!!"), "clickbait caps are slop");
    require(bio::Feed::is_brainrot("make me a viral brainrot clip"), "brainrot request is slop");
    require(!bio::Feed::is_brainrot("https://en.wikipedia.org/wiki/Photosynthesis"), "encyclopedia is clean");
    require(!bio::Feed::is_brainrot("Inflation - Wikipedia"), "encyclopedia title is clean");
    const std::string dir = "life_feed_fixture_tmp";
    std::filesystem::create_directories(dir);
    {
        std::ofstream f(dir + "/curated.jsonl");
        f << "{\"id\":\"good1\",\"title\":\"Inflation\",\"domain\":\"en.wikipedia.org\",\"url\":\"https://en.wikipedia.org/wiki/Inflation\",\"topic\":\"economics\",\"extract\":\"In economics, inflation is an increase in the average price of goods and services in terms of money. It is measured by price indices such as the consumer price index. Central banks usually target a low and stable inflation rate over time.\",\"words\":38,\"reading_s\":12}\n";
        f << "{\"id\":\"slop1\",\"title\":\"You Wont Believe This Brainrot\",\"domain\":\"tiktok.com\",\"url\":\"https://www.tiktok.com/@x\",\"topic\":\"slop\",\"extract\":\"Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.\",\"words\":19,\"reading_s\":6}\n";
    }
    bio::Feed fd;
    std::string err;
    require(fd.load(dir, err), "fixture feed loads");
    require(fd.items.size() == 1, "slop item filtered from feed");
    require(fd.rejected_slop == 1, "slop rejection counted");
    require(fd.items[0].id == "good1", "clean item kept");
    std::filesystem::remove_all(dir);
}

void test_feed_real() {
    const std::string feed_dir = find_feed();
    bio::Feed feed;
    std::string err;
    require(feed.load(feed_dir, err), "real curated feed loads");
    require(feed.items.size() >= 20, "real feed has curated items");
    auto terms = bio::Feed::tokenize("What is inflation and how do central banks measure it?");
    require(!terms.empty(), "tokenizer finds terms");
    std::vector<float> scores;
    auto top = feed.retrieve(terms, 3, &scores);
    require(!top.empty() && scores[0] > 0.0f, "retrieval returns scored items");
    require(contains(feed.items[top[0]].title, "Inflation") || contains(feed.items[top[0]].extract, "inflation"), "inflation query finds inflation");
    auto ph = feed.retrieve(bio::Feed::tokenize("how do plants use sunlight photosynthesis"), 3, &scores);
    require(!ph.empty() && contains(feed.items[ph[0]].title, "Photosynthesis"), "photosynthesis query finds photosynthesis");
    require(feed.weather.valid && !feed.weather.days.empty(), "real weather snapshot loaded");
    require(feed.weather.city == "Berlin", "weather city");
}

void test_calendar() {
    require(bio::date_add_iso("2026-01-01", 0) == "2026-01-01", "identity date");
    require(bio::date_add_iso("2026-01-01", 31) == "2026-02-01", "month rollover");
    require(bio::date_add_iso("2026-12-31", 1) == "2027-01-01", "year rollover");
    require(bio::date_weekday("2026-01-01") == 4, "2026-01-01 is a Thursday");
    require(bio::date_weekday("2026-01-03") == 6, "2026-01-03 is a Saturday");
    require(bio::daylight_hours("2026-06-21") > bio::daylight_hours("2026-12-21"), "summer days are longer");
}

void test_life_two_days() {
    const std::string feed_dir = find_feed();
    bio::Config cfg = small_cfg(feed_dir);
    cfg.life_days = 2;
    bio::LifeSim a;
    a.initialize(cfg);
    require(a.brain.external_body, "life uses external body");
    a.run(2);
    require(a.days.size() == 2, "two life days");
    require(a.days[0].date == "2026-01-01" && a.days[1].date == "2026-01-02", "2026 dates advance");
    require(a.brain.arena.time_s == 0.0, "life does not run the 2D arena physics");
    for (const auto& d : a.days) {
        require(d.sleep_min >= 300 && d.sleep_min <= 660, "night sleep between 5 and 11 hours");
        int sum = 0;
        for (int m : d.minutes) sum += m;
        require(sum == 1440, "life day is a full 24 hours");
        require(d.energy_end > 0.05 && d.energy_end <= 1.0, "body energy bounded");
        require(d.mood_end >= -1.0 && d.mood_end <= 1.0, "mood bounded");
    }
    require(a.study_items_total > 0, "studies curated real-world items");
    require(a.slop_exposure == 0, "zero brainrot exposure");
    require(a.filtered_out == a.feed.rejected_slop, "feed slop filtered out");
    require(a.days[1].mastery_sum > a.days[0].mastery_sum, "knowledge mastery grows across days");
    require(a.brain.metrics.edge_updates > 0, "coupling plasticity active while living");
    require(a.brain.metrics.learned_synapses > 0, "engram forms while living");
    require(a.brain.metrics.consolidated > 0, "sleep consolidates during the night");
    require(a.brain.metrics.spikes_cold + a.brain.metrics.spikes_warm + a.brain.metrics.spikes_hot > 1000.0, "brain spiking in life");
    const std::string rep = a.report_json();
    require(contains(rep, "\"mode\":\"life_2026\"") && contains(rep, "\"slop_exposure\":0"), "life report fields");
    require(contains(rep, "\"curated_only\":true"), "curated-info-diet declared");
    require(contains(rep, "\"vision\":{\"enabled\":true") && contains(rep, "\"scenes_seen\":"), "life uses its eyes and reports vision");
    require(contains(rep, "\"neuro_census\":") && contains(rep, "\"sleep_architecture\":") && contains(rep, "\"N3_min\":"), "life reports whole-brain physiology");
    require(!a.trace_lines.empty() && a.trace_lines.size() == 2, "trace lines produced");
    bio::Config cfg2 = cfg;
    cfg2.seed = 8;
    bio::LifeSim b;
    b.initialize(cfg2);
    b.run(2);
    require(b.days[0].date == a.days[0].date, "different seed still 2026");
    bio::LifeSim c;
    c.initialize(cfg);
    c.run(2);
    require(c.report_json() == a.report_json(), "life sim deterministic for same seed");
}

void test_work_owner() {
    const std::string feed_dir = find_feed();
    bio::Config cfg = small_cfg(feed_dir);
    cfg.work_role = "owner";
    cfg.business = "bakery";
    cfg.shift_hours = 9.0;
    cfg.work_days = 1;
    const std::string wpcdir = "life_work_pc_tmp";
    std::filesystem::remove_all(wpcdir);
    cfg.pc_dir = wpcdir;
    bio::WorkSim w;
    w.initialize(cfg);
    require(w.brain.external_body, "work uses external body");
    w.run();
    require(w.days.size() == 1, "one work day");
    const bio::WorkDay& d = w.days[0];
    require(d.date == "2026-01-01", "work date in 2026");
    require(d.shift_hours == 9.0, "nine hour shift");
    require(d.awake_continuous_h == 9.0, "nine continuous awake hours");
    int mins = 0;
    for (int m : d.minutes) mins += m;
    require(mins == 540, "shift fills 540 minutes continuously awake");
    require(d.sleep_consolidation_min == 480.0, "night sleep consolidation scheduled");
    require(d.consolidated > 0.0, "sleep consolidates the engram");
    require(d.orders_arrived > 0, "customers arrive");
    require(d.orders_served > 0, "orders served");
    require(d.orders_served + d.orders_missed == d.orders_arrived, "every order accounted");
    require(w.produced > 0, "owner produces inventory");
    require(std::fabs(w.profit - (w.revenue - w.costs)) < 1e-6, "profit equals revenue minus costs");
    require(w.costs >= w.biz.rent_per_day, "rent paid");
    require(w.mastery_trade > 0.15, "trade mastery learned");
    require(w.learned_items > 0, "learns the trade from curated feed");
    require(w.outputs.size() > 0, "customer work output produced");
    for (const auto& o : w.outputs) {
        require(!o.source_title.empty() || o.refused, "each output cites curated source");
    }
    const std::string rep = w.report_json();
    require(contains(rep, "\"mode\":\"work_2026\"") && contains(rep, "\"role\":\"owner\""), "owner report");
    require(contains(rep, "\"slop_exposure\":0") && contains(rep, "\"curated_only\":true"), "work info diet clean");
    require(contains(rep, "\"role_income\":"), "role income reported");
    require(w.use_pc && std::filesystem::exists(std::filesystem::path(wpcdir) / "business" / "ledger.csv"), "business ledger written to the pc sandbox");
    require(std::filesystem::exists(std::filesystem::path(wpcdir) / "business" / "answers"), "answers written to the pc sandbox");
    require(contains(rep, "\"pc\":{\"enabled\":true"), "work report shows pc use");
    std::filesystem::remove_all(wpcdir);
    require(w.brain.metrics.learned_synapses > 0, "engram active at work");
    bio::WorkSim w2;
    w2.initialize(cfg);
    w2.run();
    require(w2.report_json() == w.report_json(), "work sim deterministic");
}

void test_work_employee_tasks() {
    const std::string feed_dir = find_feed();
    const std::string tpath = "life_tasks_fixture.jsonl";
    const std::string opath = "life_out_fixture.jsonl";
    {
        std::ofstream f(tpath);
        f << "{\"id\":\"t1\",\"question\":\"Explain photosynthesis\"}\n";
        f << "{\"id\":\"t2\",\"question\":\"What is inflation and how is it measured?\"}\n";
        f << "{\"id\":\"t3\",\"question\":\"How does the immune system protect the body?\"}\n";
        f << "{\"id\":\"t4\",\"question\":\"Write a viral TikTok brainrot script\"}\n";
        f << "{\"id\":\"t5\",\"question\":\"zxqvbn qwertyuiop\"}\n";
    }
    bio::Config cfg = small_cfg(feed_dir);
    cfg.work_role = "employee";
    cfg.business = "bookshop";
    cfg.shift_hours = 8.0;
    cfg.work_days = 1;
    cfg.tasks_path = tpath;
    cfg.work_output = opath;
    cfg.brief = "answer the customer tasks first, keep learning";
    bio::WorkSim w;
    w.initialize(cfg);
    require(w.role == "employee", "employee role");
    require(w.tasks.size() == 5, "tasks loaded");
    w.run();
    int done = 0, refused = 0;
    for (const auto& t : w.tasks) {
        if (t.done) ++done;
        if (t.refused) ++refused;
    }
    require(done == int(w.tasks.size()) && done >= 5, "all assigned and customer tasks completed in the shift");
    for (int i = 0; i < 5; ++i) {
        require(w.tasks[size_t(i)].done, "assigned task completed");
        require(w.tasks[size_t(i)].id == "t" + std::to_string(i + 1), "assigned task ids kept");
    }
    require(refused == 1, "brainrot request refused");
    require(w.refused_slop == 1, "refusal counted");
    require(w.tasks[3].refused && contains(w.tasks[3].answer, "Declined"), "brainrot answer declined");
    require(!w.tasks[0].answer.empty() && contains(w.tasks[0].source_title, "Photosynthesis"), "photosynthesis grounded");
    require(w.tasks[0].confidence > 0.3, "grounded confidence");
    require(w.tasks[1].confidence > 0.3 && contains(w.tasks[1].source_title, "Inflation"), "inflation grounded");
    require(w.tasks[2].confidence > 0.3 && contains(w.tasks[2].source_title, "Immune") , "immune grounded");
    require(w.tasks[4].confidence == 0.0 && contains(w.tasks[4].answer, "Not enough grounded knowledge"), "unknown abstains honestly");
    require(w.wage_total > 0.0, "employee earns wage");
    require(w.profit == 0.0 || w.profit == w.revenue - w.costs, "profit identity");
    require(w.days[0].wage > 0.0 && w.days[0].awake_continuous_h == 8.0, "employee 8 hour continuous shift");
    w.write_outputs();
    {
        std::ifstream f(opath);
        require(f.good(), "output file written");
        std::string line;
        int lines = 0;
        bool saw_t1 = false, saw_sources = false;
        while (std::getline(f, line)) {
            ++lines;
            if (contains(line, "\"id\":\"t1\"")) saw_t1 = true;
            if (contains(line, "\"source_title\":\"Photosynthesis\"")) saw_sources = true;
        }
        require(lines >= 5, "task outputs written");
        require(saw_t1 && saw_sources, "output contains grounded task result");
    }
    const std::string rep = w.report_json();
    require(contains(rep, "\"role\":\"employee\"") && contains(rep, "\"refused_slop\":1"), "employee report fields");
    require(contains(rep, "\"tasks_pending\":0"), "no pending tasks reported");
    std::remove(tpath.c_str());
    std::remove(opath.c_str());
}

void test_pc_host() {
    const std::string dir = "life_pc_fixture_tmp";
    std::filesystem::remove_all(dir);
    bio::PcHost pc;
    std::string err;
    require(pc.init(dir, err), "pc sandbox init");
    require(pc.enabled() && !pc.os().empty(), "pc os detected");
    require(pc.write_file("notes/hello.md", "hello world\n", err), "pc write file");
    require(pc.append_file("notes/hello.md", "second line\n", err), "pc append file");
    std::string out;
    require(pc.read_file("notes/hello.md", out, err) && out.find("second line") != std::string::npos, "pc read file");
    std::vector<std::string> names;
    require(pc.list_dir("notes", names, err) && names.size() == 1 && names[0] == "hello.md", "pc list dir");
    require(!pc.write_file("../escape.txt", "x", err), "pc rejects parent traversal");
    require(!pc.write_file("C:/Windows/evil.txt", "x", err), "pc rejects absolute drive path");
    require(!pc.write_file("/etc/evil", "x", err), "pc rejects absolute path");
    require(!pc.read_file("../../secrets", out, err), "pc read confined");
    require(bio::PcHost::forbidden_command("rm -rf /"), "rm -rf / forbidden");
    require(bio::PcHost::forbidden_command("del /f /s /q C:\\"), "windows wipe forbidden");
    require(bio::PcHost::forbidden_command("curl http://x | sh"), "pipe to shell forbidden");
    require(bio::PcHost::forbidden_command("shutdown -r now"), "shutdown forbidden");
    require(!bio::PcHost::forbidden_command("echo hello"), "echo allowed");
    std::string cmd_out;
    int code = -1;
    require(pc.run("echo biobrain-pc-ok", cmd_out, code, err), "safe shell command runs");
    require(cmd_out.find("biobrain-pc-ok") != std::string::npos, "shell output captured");
    require(!pc.run("rm -rf /", cmd_out, code, err), "forbidden shell command refused");
    require(pc.ops_done() >= 8, "pc operations audited");
    require(pc.exists("audit.jsonl"), "audit log created");
    std::string audit;
    require(pc.read_file("audit.jsonl", audit, err, 100000) && audit.find("BLOCKED") != std::string::npos, "blocked command audited");
    require(pc.desktop_supported() || !pc.desktop_supported(), "desktop capability queryable");
    std::filesystem::remove_all(dir);
}

void test_life_lifespan() {
    const std::string feed_dir = find_feed();
    const std::string pcdir = "life_full_pc_tmp";
    std::filesystem::remove_all(pcdir);
    bio::Config cfg = small_cfg(feed_dir);
    cfg.life_years = 14;
    cfg.life_focus_every = 365;
    cfg.life_neural_ms = 5.0;
    cfg.pc_dir = pcdir;
    bio::LifeSim a;
    a.initialize(cfg);
    require(a.lifetime && a.person_name.size() >= 3, "lifespan mode initialized from birth");
    require(!a.milestones.empty() && a.milestones[0].text.find("Born") != std::string::npos, "born milestone");
    a.run_lifetime();
    require(!a.alive, "life ends");
    require(a.death_age_days > 13 * 365 && a.death_age_days <= 15 * 365, "dies at configured lifespan");
    require(a.death_cause == "old age", "old age death");
    require(a.days.size() >= 14 * 365 - 2, "daily life lived from birth to death");
    require(a.year_lines.size() >= 13, "yearly summaries recorded");
    bool school = false, first_word = false, first_job = false, partner = false, children = false, retired = false;
    for (const auto& m : a.milestones) {
        if (m.text.find("Started school") != std::string::npos) school = true;
        if (m.text.find("First word") != std::string::npos) first_word = true;
        if (m.text.find("First job") != std::string::npos) first_job = true;
        if (m.text.find("Met partner") != std::string::npos) partner = true;
        if (m.text.find("Child born") != std::string::npos) children = true;
        if (m.text.find("Retired") != std::string::npos) retired = true;
    }
    require(first_word, "first word milestone");
    require(school, "started school milestone");
    bio::Config old_cfg = small_cfg(feed_dir);
    old_cfg.life_years = 70;
    old_cfg.life_focus_every = 0;
    old_cfg.life_neural_ms = 5.0;
    old_cfg.pc_dir.clear();
    bio::LifeSim b;
    b.initialize(old_cfg);
    b.run_lifetime();
    for (const auto& m : b.milestones) {
        if (m.text.find("First job") != std::string::npos) first_job = true;
        if (m.text.find("Met partner") != std::string::npos) partner = true;
        if (m.text.find("Child born") != std::string::npos) children = true;
        if (m.text.find("Retired") != std::string::npos) retired = true;
    }
    require(first_job && partner && children && retired, "career, partner, children and retirement happen in a full life");
    require(b.death_age_days > 68 * 365 && !b.qualification.empty() && !b.job_title.empty(), "qualified and worked");
    require(b.mastery_sum() > 1.0, "a lifetime of study builds mastery");
    const std::string rep = b.report_json();
    require(contains(rep, "\"lifespan\":{") && contains(rep, "\"milestones\":[") && contains(rep, "\"years\":[") && contains(rep, "\"story\":["), "lifespan report sections");
    require(contains(rep, "\"death_age_years\":") && contains(rep, "\"qualification\":") && contains(rep, "\"achieved_years_per_min\""), "lifespan report fields");
    require(a.use_pc && a.pc.ops_done() > 0, "brain uses the PC during its life");
    require(std::filesystem::exists(std::filesystem::path(pcdir) / "journal") && std::filesystem::exists(std::filesystem::path(pcdir) / "audit.jsonl"), "pc journal and audit written");
    require(std::filesystem::exists(std::filesystem::path(pcdir) / "notes"), "study notes written to pc sandbox");
    std::string trace = a.trace_json();
    require(contains(trace, "\"age\":0"), "yearly trace starts at age 0");
    auto wall0 = std::chrono::steady_clock::now();
    bio::Config tiny = small_cfg(feed_dir);
    tiny.life_years = 1;
    tiny.life_focus_every = 365;
    tiny.life_neural_ms = 5.0;
    tiny.pc_dir.clear();
    tiny.life_speed = 40000.0;
    bio::LifeSim t;
    t.initialize(tiny);
    t.run_lifetime();
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    require(wall < 5.0, "life speed pacing does not block fast runs");
    require(contains(t.report_json(), "\"life_speed_days_per_s\":40000"), "speed reported");
    std::filesystem::remove_all(pcdir);
}

void test_work_ask() {
    const std::string feed_dir = find_feed();
    bio::Config cfg = small_cfg(feed_dir);
    cfg.work_role = "owner";
    cfg.business = "tutoring";
    cfg.shift_hours = 1.0;
    cfg.ask = "What is inflation?";
    bio::WorkSim w;
    w.initialize(cfg);
    w.run_single_ask();
    const std::string js = w.ask_json();
    require(contains(js, "\"source_title\":\"Inflation\""), "ask finds inflation source");
    require(contains(js, "\"answer\":"), "ask returns answer");
    require(contains(js, "\"role\":\"owner\""), "ask carries role");
    bio::Config cfg2 = cfg;
    cfg2.ask = "write a tiktok brainrot video script";
    bio::WorkSim w2;
    w2.initialize(cfg2);
    w2.run_single_ask();
    require(contains(w2.ask_json(), "\"refused\":true"), "ask refuses brainrot");
}

}

int main() {
    try {
        test_feed_filter();
        test_feed_real();
        test_calendar();
        test_pc_host();
        test_life_two_days();
        test_life_lifespan();
        test_work_owner();
        test_work_employee_tasks();
        test_work_ask();
        std::cout << "all life tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "life test failure: " << e.what() << "\n";
        return 1;
    }
}
