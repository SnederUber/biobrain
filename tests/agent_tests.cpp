#include "biobrain/agent.hpp"
#include "biobrain/feed.hpp"
#include "biobrain/life.hpp"
#include "biobrain/work.hpp"

#include <cmath>
#include <cstdio>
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
        if (std::filesystem::exists(std::filesystem::path(c) / "curated.jsonl")) return c;
    }
    throw std::runtime_error("curated feed data/feed/curated.jsonl not found");
}

bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

std::string slurp(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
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
    cfg.seed = 11;
    cfg.quiet = true;
    cfg.feed_dir = feed;
    cfg.start_date = "2026-01-01";
    cfg.learn_every_ms = 20.0;
    cfg.life_neural_ms = 10.0;
    cfg.shift_neural_ms = 10.0;
    return cfg;
}

void test_routing() {
    require(bio::SkillEngine::route("write a python fizzbuzz program", "") == bio::Skill::Code, "route code");
    require(bio::SkillEngine::route("simulate projectile motion v0=25 angle 40", "") == bio::Skill::Science, "route science");
    require(bio::SkillEngine::route("create a brand logo for North Bakery", "") == bio::Skill::Design, "route design");
    require(bio::SkillEngine::route("design a responsive website for mountain coffee", "") == bio::Skill::Web, "route web");
    require(bio::SkillEngine::route("analyze data: 3, 4, 5, 9", "") == bio::Skill::Data, "route data");
    require(bio::SkillEngine::route("summarize photosynthesis", "") == bio::Skill::Writing, "route writing");
    require(bio::SkillEngine::route("what is inflation", "") == bio::Skill::QA, "route qa");
    require(bio::SkillEngine::route("write a python fizzbuzz program", "web") == bio::Skill::Web, "hint overrides route");
    require(bio::skill_from_name("coding") == bio::Skill::Code && std::string(bio::skill_name(bio::Skill::Science)) == "science", "skill names");
}

void test_skill_book() {
    bio::SkillBook b;
    const double xp = b.practice(bio::Skill::Code, 10.0, true);
    require(xp == 10.0 && b.xp[0] == 10.0, "practice adds xp");
    b.practice(bio::Skill::Code, 10.0, false);
    require(std::fabs(b.xp[0] - 14.0) < 1e-9, "failed practice adds reduced xp");
    require(b.proficiency(bio::Skill::Code) > 0.0 && b.proficiency(bio::Skill::Code) < 1.0, "proficiency bounded");
    const std::string j = b.json();
    require(contains(j, "\"code\":{\"xp\":14.000") && contains(j, "\"science\":"), "skill book json");
    for (int i = 0; i < 200; ++i) b.practice(bio::Skill::Code, 10.0, true);
    require(b.level(bio::Skill::Code) > 3, "levels grow with practice");
    require(b.quality_mult(bio::Skill::Code) > 1.1, "skill quality improves results");
}

void test_code_skills(const std::string& feed_dir, bio::Feed& feed) {
    const std::string root = "agent_pc_tmp";
    std::filesystem::remove_all(root);
    bio::PcHost pc;
    std::string err;
    require(pc.init(root, err), "pc init");
    bio::SkillEngine eng;
    eng.feed = &feed;
    eng.pc = &pc;
    const bio::SkillResult r1 = eng.do_task("write python code for primes below 200", "", "");
    require(r1.ok && r1.kind_name == "code", "primes task ok");
    require(contains(r1.verification, "python self-tests passed"), "primes self-tests run");
    require(contains(slurp(std::filesystem::path(root) / "code" / "prime_sieve.py"), "def primes_below"), "primes file written");
    require(contains(r1.answer, "files:"), "answer lists files");
    const bio::SkillResult r2 = eng.do_task("write a python fizzbuzz program", "", "");
    require(r2.ok && contains(slurp(std::filesystem::path(root) / "code" / "fizzbuzz.py"), "FizzBuzz"), "fizzbuzz file");
    const bio::SkillResult r3 = eng.do_task("write python code for gcd", "", "");
    require(r3.ok && contains(r3.answer, "gcd(48, 18): 6"), "gcd runs and prints");
    const bio::SkillResult r4 = eng.do_task("write python code for palindrome check", "", "");
    require(r4.ok, "palindrome ok");
    const bio::SkillResult r5 = eng.do_task("write python code for fibonacci up to 20", "", "");
    require(r5.ok && contains(r5.answer, "4181"), "fibonacci output");
    require(eng.book.xp[int(bio::Skill::Code)] > 30.0, "code xp accumulated");
    std::filesystem::remove_all(root);
}

void test_api_checker_skill(bio::Feed& feed) {
    require(bio::SkillEngine::route("Write me an api checker", "") == bio::Skill::Code, "route api checker to code");
    const std::string root = "agent_api_tmp";
    std::filesystem::remove_all(root);
    bio::PcHost pc;
    std::string err;
    require(pc.init(root, err), "pc init api");
    bio::SkillEngine eng;
    eng.feed = &feed;
    eng.pc = &pc;
    const bio::SkillResult r = eng.do_task("Write me an api checker", "", "");
    require(r.ok && r.kind_name == "code", "api checker task ok");
    require(contains(r.verification, "python self-tests passed"), "api checker selftest runs");
    require(contains(r.summary, "api_checker"), "api checker named");
    const std::string py = slurp(std::filesystem::path(root) / "code" / "api_checker.py");
    require(contains(py, "def check_all") && contains(py, "def selftest") && contains(py, "--expect-json") && contains(py, "--max-latency-ms"), "api checker source is a real tool");
    require(contains(slurp(std::filesystem::path(root) / "code" / "api_checker.md"), "--selftest"), "api checker notes show selftest command");
    std::filesystem::remove_all(root);
}

void test_science_skills(const std::string& feed_dir, bio::Feed& feed) {
    const std::string root = "agent_sci_tmp";
    std::filesystem::remove_all(root);
    bio::PcHost pc;
    std::string err;
    require(pc.init(root, err), "pc init sci");
    bio::SkillEngine eng;
    eng.feed = &feed;
    eng.pc = &pc;
    const char* reqs[] = {"simulate projectile motion v0=25 angle 40", "simulate a pendulum length 1.0 theta 20",
                          "science report on ohm circuit v=12 r=6", "science report on carbon dating after 10000",
                          "science report on ideal gas n=1 t=300 v=24.8", "simulate logistic population r=0.3 k=1000 t=50",
                          "science report on free fall height 20", "science report on snell refraction n1=1 n2=1.33 angle 30"};
    for (const char* q : reqs) {
        const bio::SkillResult r = eng.do_task(q, "science", "");
        require(r.ok && r.kind_name == "science", "science task ok");
        require(contains(r.verification, "residual"), "science verification reports residual");
        require(!r.files.empty() && std::filesystem::exists(std::filesystem::path(root) / r.files[0]), "science report file exists");
        require(contains(r.body, "## Reference"), "science report has reference section");
        require(contains(r.body, "No directly matching curated source") || !r.source_title.empty(), "science reference is either a real matched source or an explicit no-match");
        require(contains(r.body, "## Verification"), "science report has verification section");
    }
    const bio::SkillResult proj = eng.do_task("simulate projectile motion v0=25 angle 40", "science", "");
    require(contains(proj.body, "range: 6") || contains(proj.body, "range: 3") || contains(proj.body, "range: 60"), "projectile range plausible");
    require(eng.book.xp[int(bio::Skill::Science)] > 50.0, "science xp accumulated");
    std::filesystem::remove_all(root);
}

void test_web_skill(const std::string& feed_dir, bio::Feed& feed) {
    const std::string root = "agent_web_tmp";
    std::filesystem::remove_all(root);
    bio::PcHost pc;
    std::string err;
    require(pc.init(root, err), "pc init web");
    bio::SkillEngine eng;
    eng.feed = &feed;
    eng.pc = &pc;
    const bio::SkillResult r = eng.do_task("design a responsive website for mountain coffee roasters", "", "");
    require(r.ok && r.kind_name == "web", "web task ok");
    require(r.files.size() >= 4, "web task writes html css preview readme");
    const std::string html = slurp(std::filesystem::path(root) / "web" / "mountain_coffee_roasters" / "index.html");
    const std::string css = slurp(std::filesystem::path(root) / "web" / "mountain_coffee_roasters" / "styles.css");
    require(contains(html, "<!DOCTYPE html>") && contains(html, "name=\"viewport\"") && contains(html, "mountain coffee roasters"), "html structure and theme");
    require(contains(css, ":root") && contains(css, "--primary") && contains(css, "@media"), "css tokens and responsive rule");
    require(contains(r.verification, "WCAG"), "web verification includes contrast");
    bio::Image prev;
    require(bio::load_ppm((std::filesystem::path(root) / r.preview_rel).string(), prev, err), "preview ppm loads");
    require(prev.w == 480 && prev.h == 320, "preview dimensions");
    int distinct = 0;
    float last = -1.0f;
    for (size_t i = 0; i < prev.r.size(); i += 997) {
        const float v = prev.r[i] * 3.0f + prev.g[i] * 5.0f + prev.b[i] * 7.0f;
        if (std::fabs(v - last) > 0.05f) { ++distinct; last = v; }
    }
    require(distinct > 5, "preview has rendered content");
    std::filesystem::remove_all(root);
}

void test_design_data_writing_qa(const std::string& feed_dir, bio::Feed& feed) {
    const std::string root = "agent_misc_tmp";
    std::filesystem::remove_all(root);
    bio::PcHost pc;
    std::string err;
    require(pc.init(root, err), "pc init misc");
    bio::SkillEngine eng;
    eng.feed = &feed;
    eng.pc = &pc;
    const bio::SkillResult d = eng.do_task("create a brand logo and design system for Solstice Bakery", "", "");
    require(d.ok && d.kind_name == "design", "design ok");
    require(contains(slurp(std::filesystem::path(root) / "design" / "solstice_bakery_logo.svg"), "</svg>"), "logo svg written");
    require(contains(d.body, "Contrast") && contains(d.body, "Palette"), "design report sections");
    const bio::SkillResult da = eng.do_task("analyze data: 12, 15, 14, 10, 18, 22, 19, 21", "", "");
    require(da.ok && da.kind_name == "data", "data ok");
    require(contains(da.summary, "mean 16.3"), "data mean computed");
    const bio::SkillResult w = eng.do_task("summarize photosynthesis", "", "");
    require(w.ok && w.kind_name == "writing" && !w.source_title.empty(), "writing ok with citation");
    require(contains(w.body, "http"), "writing cites url");
    const bio::SkillResult qa = eng.do_task("What is inflation?", "", "");
    require(qa.ok && qa.kind_name == "qa" && contains(qa.source_title, "Inflation"), "qa grounded");
    const bio::SkillResult bad = eng.do_task("write a viral tiktok brainrot script", "", "");
    require(!bad.ok && bad.verification == "refused", "brainrot refused");
    const bio::SkillResult unk = eng.do_task("zxqvbn qwertyuiop", "", "");
    require(!unk.ok && contains(unk.answer, "Not enough grounded knowledge"), "unknown abstains");
    const std::string js = bio::SkillEngine::skill_result_json(qa);
    require(contains(js, "\"ok\":true") && contains(js, "\"skill\":\"qa\"") && contains(js, "\"files\":["), "skill result json");
    std::filesystem::remove_all(root);
}

void test_virtual_desktop() {
    bio::VirtualDesktop d;
    d.reset();
    const int a = d.open("editor", "a.py");
    const int b = d.open("terminal", "term");
    require(d.focused() && d.focused()->id == b, "new window focused");
    d.click(100, 60);
    require(d.focused() && d.focused()->id == a, "click focuses underlying window");
    d.focus(b);
    d.type_text("python a.py");
    d.key("enter");
    d.type_text("output line");
    d.key("ctrl+c");
    require(d.clipboard == "output line", "ctrl+c copies focused line");
    d.key("enter");
    require(d.wins[1].lines.size() >= 3 && d.wins[1].lines[0] == "python a.py" && d.wins[1].lines[1] == "output line", "typing goes to focused window");
    const bio::Image im = d.render(64, 64);
    float mn = 1e9f, mx = -1e9f;
    for (size_t i = 0; i < im.r.size(); ++i) { mn = std::min(mn, im.r[i]); mx = std::max(mx, im.r[i]); }
    require(im.w == 64 && im.h == 64 && mx - mn > 0.3f, "render draws ui");
    d.close(a);
    require(d.wins.size() == 1, "close removes window");
}

void test_computer_agent(const std::string& feed_dir, bio::Feed& feed) {
    const std::string root = "agent_gui_tmp";
    std::filesystem::remove_all(root);
    bio::PcHost pc;
    std::string err;
    require(pc.init(root, err), "pc init gui");
    bio::SkillEngine eng;
    eng.feed = &feed;
    eng.pc = &pc;
    bio::ComputerAgent ag;
    ag.init(99);
    const char* kinds[] = {"code", "web", "science", "design", "data", "writing"};
    const char* reqs[] = {"write python code for primes below 100", "design a responsive website for alpine bakery",
                          "simulate a pendulum length 1.0 theta 20", "create a brand logo for alpine bakery",
                          "analyze data: 3, 7, 9, 12, 15, 18", "summarize photosynthesis"};
    for (int i = 0; i < 6; ++i) {
        bio::SkillResult res;
        std::string gerr;
        const bool ok = ag.run_task(kinds[i], reqs[i], eng, &pc, res, gerr);
        require(ok && res.ok, "agent completes gui task");
        require(res.kind_name == kinds[i], "agent keeps skill kind");
    }
    require(ag.frames > 20, "agent looked at screen every step");
    require(ag.changes > 10, "screen changes detected by eyes");
    require(ag.log.size() >= 18, "agent logged humanlike steps");
    bool typed_editor = false;
    int editors = 0;
    for (const auto& w : ag.desk.wins) {
        if (w.kind == "editor") {
            ++editors;
            if (w.lines.size() > 3) typed_editor = true;
        }
    }
    require(editors >= 6 && typed_editor, "agent typed artifacts into editor windows via keyboard");
    require(ag.desk.actions > 30, "desktop actions executed");
    const std::string lj = ag.log_json();
    require(contains(lj, "\"steps\":[") && contains(lj, "\"visual_changes\":") && contains(lj, "type via keyboard"), "agent log json");
    require(std::filesystem::exists(std::filesystem::path(root) / "code" / "prime_sieve.py"), "typed code saved");
    require(std::filesystem::exists(std::filesystem::path(root) / "web" / "alpine_bakery" / "styles.css"), "typed styles saved");
    std::filesystem::remove_all(root);
}

void test_work_studio() {
    const std::string feed_dir = find_feed();
    const std::string pcdir = "agent_studio_tmp";
    std::filesystem::remove_all(pcdir);
    bio::Config cfg = small_cfg(feed_dir);
    cfg.work_role = "owner";
    cfg.business = "studio";
    cfg.shift_hours = 3.0;
    cfg.work_days = 1;
    cfg.pc_dir = pcdir;
    bio::WorkSim w;
    w.initialize(cfg);
    require(w.studio && w.biz.name == "Bright Pixel Studio" && w.biz.product == "project", "studio business initialized");
    w.run();
    require(w.days.size() == 1, "studio day ran");
    const bio::WorkDay& d = w.days[0];
    require(d.orders_served + d.orders_missed == d.orders_arrived, "studio orders accounted");
    require(std::fabs(w.profit - (w.revenue - w.costs)) < 1e-6, "studio profit identity");
    require(!w.outputs.empty(), "studio completes skill work");
    require(!w.artifacts.empty(), "studio produced skill artifacts");
    int ok_count = 0, with_skill = 0;
    for (const auto& a : w.artifacts) if (a.ok) ++ok_count;
    for (const auto& o : w.outputs) if (!o.skill.empty()) ++with_skill;
    require(ok_count >= 1, "studio artifacts verified ok");
    require(with_skill >= 1, "studio outputs carry skill kind");
    require(w.agent.frames > 0 && w.agent.desk.actions > 0, "studio works through the virtual desktop with eyes");
    double xp = 0.0;
    for (int i = 0; i < int(bio::Skill::Count); ++i) xp += w.skills.book.xp[i];
    require(xp > 0.0, "studio practiced skills");
    const std::string rep = w.report_json();
    require(contains(rep, "\"business\":\"studio\"") && contains(rep, "\"skills\":{\"code\":") && contains(rep, "\"artifacts\":["), "studio report has skills and artifacts");
    require(contains(rep, "\"agent\":{\"frames\":") && contains(rep, "\"steps\":["), "studio report has agent log");
    require(std::filesystem::exists(std::filesystem::path(pcdir) / "business" / "answers"), "studio answers saved");
    require(std::filesystem::exists(std::filesystem::path(pcdir) / "business" / "studio.md"), "studio brief saved");
    bool artifact_on_disk = false;
    for (const auto& a : w.artifacts) for (const auto& f : a.files) if (std::filesystem::exists(std::filesystem::path(pcdir) / f)) artifact_on_disk = true;
    require(artifact_on_disk, "studio artifacts stored on disk");
    std::filesystem::remove_all(pcdir);
}

void test_work_studio_tasks() {
    const std::string feed_dir = find_feed();
    const std::string tpath = "agent_tasks_fixture.jsonl";
    const std::string opath = "agent_out_fixture.jsonl";
    {
        std::ofstream f(tpath);
        f << "{\"id\":\"s1\",\"kind\":\"code\",\"question\":\"write python code for gcd\"}\n";
        f << "{\"id\":\"s2\",\"kind\":\"web\",\"question\":\"design a responsive website for cedar yoga studio\"}\n";
        f << "{\"id\":\"s3\",\"kind\":\"science\",\"question\":\"science report on free fall height 45\"}\n";
        f << "{\"id\":\"s4\",\"kind\":\"design\",\"question\":\"create a brand logo for cedar yoga studio\"}\n";
        f << "{\"id\":\"s5\",\"question\":\"write python code for fizzbuzz\"}\n";
    }
    bio::Config cfg = small_cfg(feed_dir);
    cfg.work_role = "employee";
    cfg.business = "studio";
    cfg.shift_hours = 4.0;
    cfg.work_days = 1;
    cfg.tasks_path = tpath;
    cfg.work_output = opath;
    cfg.brief = "serve the clients first, answer every request";
    const std::string pcdir = "agent_studio_tasks_tmp";
    std::filesystem::remove_all(pcdir);
    cfg.pc_dir = pcdir;
    bio::WorkSim w;
    w.initialize(cfg);
    w.run();
    w.write_outputs();
    int done = 0;
    for (const auto& t : w.tasks) if (t.done) ++done;
    require(done == int(w.tasks.size()), "all studio tasks completed");
    require(w.tasks[0].done && contains(w.tasks[0].answer, "gcd(48, 18): 6"), "code task executed in terminal");
    require(w.tasks[1].done && contains(w.tasks[1].answer, "responsive website"), "web task done");
    require(w.tasks[2].done && contains(w.tasks[2].answer, "free_fall"), "science task done");
    require(w.tasks[3].done && contains(w.tasks[3].answer, "brand system"), "design task done");
    require(w.tasks[4].done && contains(w.tasks[4].answer, "fizzbuzz"), "untagged task routed to code");
    require(w.wage_total > 0.0, "employee studio wage");
    const std::string out = slurp(opath);
    require(contains(out, "\"skill\":\"code\"") && contains(out, "\"skill\":\"web\"") && contains(out, "\"skill\":\"science\""), "outputs jsonl carry skills");
    require(contains(out, "\"files\":[\"code/gcd.py\""), "outputs jsonl carry files");
    require(std::filesystem::exists(std::filesystem::path(pcdir) / "web" / "cedar_yoga_studio" / "index.html"), "web files on disk");
    std::filesystem::remove_all(pcdir);
    std::filesystem::remove(tpath);
    std::filesystem::remove(opath);
}

void test_life_skills() {
    const std::string feed_dir = find_feed();
    const std::string pcdir = "agent_life_pc_tmp";
    std::filesystem::remove_all(pcdir);
    bio::Config cfg = small_cfg(feed_dir);
    cfg.life_days = 6;
    cfg.pc_dir = pcdir;
    cfg.life_focus_every = 1;
    bio::LifeSim life;
    life.initialize(cfg);
    life.run(6);
    double xp = 0.0;
    for (int i = 0; i < int(bio::Skill::Count); ++i) xp += life.skills.book.xp[i];
    require(xp > 0.0, "life studying practices skills");
    const std::string rep = life.report_json();
    require(contains(rep, "\"skills\":{\"code\":") && contains(rep, "\"skill_tasks\":") && contains(rep, "\"computer_agent\":"), "life report has skills and agent");
    std::filesystem::remove_all(pcdir);
}

void test_real_screen_capture() {
    bio::PcHost pc;
    if (!pc.desktop_supported()) return;
    const std::string root = "agent_screen_tmp";
    std::filesystem::remove_all(root);
    std::string err;
    if (!pc.init(root, err)) return;
    bio::Image shot;
    if (pc.capture_screen(shot, err)) {
        require(shot.w > 0 && shot.h > 0 && shot.r.size() == size_t(shot.w) * size_t(shot.h), "real screen captured into eyes input");
        int sw = 0, sh = 0;
        require(pc.screen_size(sw, sh, err) && sw >= shot.w && sh >= shot.h, "screen size matches capture");
        bio::VisualSystem vs;
        vs.init(64, 7);
        bio::Image small = bio::make_image(64, 64, 0.0f, 0.0f, 0.0f);
        for (int y = 0; y < 64; ++y) for (int x = 0; x < 64; ++x) {
            const size_t sx = size_t(x) * size_t(shot.w) / 64u, sy = size_t(y) * size_t(shot.h) / 64u;
            const size_t si = sy * size_t(shot.w) + sx, di = size_t(y) * 64u + size_t(x);
            small.r[di] = shot.r[si]; small.g[di] = shot.g[si]; small.b[di] = shot.b[si];
        }
        const bio::VisualResult vr = vs.see(small, nullptr, bio::VisualParams{});
        require(vr.ganglion_spikes > 0, "eyes fire on the real screen");
    }
    std::filesystem::remove_all(root);
}

}

int main() {
    try {
        const std::string feed_dir = find_feed();
        bio::Feed feed;
        std::string err;
        require(feed.load(feed_dir, err) && feed.items.size() > 20, "feed loads");
        test_routing();
        test_skill_book();
        test_code_skills(feed_dir, feed);
        test_api_checker_skill(feed);
        test_science_skills(feed_dir, feed);
        test_web_skill(feed_dir, feed);
        test_design_data_writing_qa(feed_dir, feed);
        test_virtual_desktop();
        test_computer_agent(feed_dir, feed);
        test_work_studio();
        test_work_studio_tasks();
        test_life_skills();
        test_real_screen_capture();
        std::cout << "all agent tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "agent test failure: " << e.what() << "\n";
        return 1;
    }
}
