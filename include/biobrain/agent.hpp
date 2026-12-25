#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include "biobrain/feed.hpp"
#include "biobrain/pc.hpp"
#include "biobrain/vision.hpp"

namespace bio {

enum class Skill : uint8_t { Code = 0, Science, Design, Web, Data, Writing, QA, Business, Count };

const char* skill_name(Skill s);
Skill skill_from_name(const std::string& n);

struct SkillBook {
    double xp[static_cast<int>(Skill::Count)]{};
    double accel = 1.0;
    double practice(Skill s, double amount, bool ok);
    int level(Skill s) const;
    double proficiency(Skill s) const;
    double quality_mult(Skill s) const { return 0.7 + 0.5 * proficiency(s); }
    std::string json() const;
};

struct SkillResult {
    bool ok = false;
    Skill skill = Skill::QA;
    std::string title;
    std::string summary;
    std::string answer;
    std::string body;
    std::string aux_body;
    std::string aux_file;
    std::string source_title;
    std::string source_url;
    double confidence = 0.0;
    double score = 0.0;
    std::string verification;
    std::vector<std::string> files;
    std::string preview_rel;
    std::string kind_name;
};

struct VWindow {
    int id = 0;
    std::string kind;
    std::string title;
    int x = 0, y = 0, w = 90, h = 55;
    std::vector<std::string> lines;
    bool focused = false;
};

class VirtualDesktop {
public:
    int width = 960, height = 600;
    std::vector<VWindow> wins;
    int next_id = 1;
    float cursor_x = 480, cursor_y = 300;
    std::string clipboard;
    uint64_t actions = 0;
    void reset();
    int open(const std::string& kind, const std::string& title);
    void focus(int id);
    void close(int id);
    VWindow* focused();
    void type_text(const std::string& text);
    void key(const std::string& combo);
    void move(int x, int y);
    void click(int x, int y, int button = 1);
    void scroll(int dy);
    void set_lines(int id, const std::vector<std::string>& lines);
    void append_line(int id, const std::string& line);
    Image render(int out_w = 64, int out_h = 64) const;
};

struct DeskStep {
    std::string percept;
    std::string action;
    std::string result;
    float salience = 0.0f;
    bool changed = false;
};

class SkillEngine;

class ComputerAgent {
public:
    VirtualDesktop desk;
    VisualSystem eyes;
    std::vector<DeskStep> log;
    int frames = 0;
    int changes = 0;
    int saccades = 0;
    float last_salience = 0.0f;
    std::vector<float> prev_feat;
    void init(uint64_t seed);
    VisualResult look();
    bool open_app(const std::string& kind, const std::string& title, int& win_id);
    bool write_in_app(int win_id, const std::string& text, const std::string& save_rel, PcHost* pc, std::string& err);
    bool run_in_terminal(int term_id, const std::string& cmd, PcHost* pc, std::string& out_text, std::string& err);
    bool run_task(const std::string& kind, const std::string& request, SkillEngine& skills, PcHost* pc, SkillResult& res, std::string& err);
    std::string log_json() const;
};

class SkillEngine {
public:
    const Feed* feed = nullptr;
    PcHost* pc = nullptr;
    SkillBook book;
    uint64_t seed = 2026;
    SkillResult do_task(const std::string& request, const std::string& kind_hint, const std::string& pc_prefix = "");
    static Skill route(const std::string& request, const std::string& hint);
    static std::string skill_result_json(const SkillResult& r);
private:
    SkillResult code_task(const std::string& req, const std::string& prefix);
    SkillResult science_task(const std::string& req, const std::string& prefix);
    SkillResult web_task(const std::string& req, const std::string& prefix);
    SkillResult design_task(const std::string& req, const std::string& prefix);
    SkillResult data_task(const std::string& req, const std::string& prefix);
    SkillResult writing_task(const std::string& req, const std::string& prefix);
    SkillResult qa_task(const std::string& req);
    bool write_artifact(const std::string& rel, const std::string& content, std::vector<std::string>& files, std::string& err);
    bool run_python(const std::string& rel, std::string& out, int& code, std::string& err, const std::string& args = "");
};

}
