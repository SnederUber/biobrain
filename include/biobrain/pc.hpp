#pragma once

#include <cstddef>
#include <string>
#include <vector>
#include "biobrain/vision.hpp"

namespace bio {

class PcHost {
public:
    bool init(const std::string& root, std::string& err);
    bool enabled() const { return on_; }
    const std::string& root() const { return root_str_; }
    const std::string& os() const { return os_; }

    bool write_file(const std::string& rel, const std::string& content, std::string& err);
    bool append_file(const std::string& rel, const std::string& text, std::string& err);
    bool read_file(const std::string& rel, std::string& out, std::string& err, size_t max_bytes = 65536);
    bool list_dir(const std::string& rel, std::vector<std::string>& names, std::string& err);
    bool exists(const std::string& rel) const;
    bool run(const std::string& cmd, std::string& out, int& code, std::string& err);
    bool desktop_supported() const;
    bool type_text(const std::string& text, std::string& err);
    bool mouse_move(int x, int y, std::string& err);
    bool mouse_click(int button, std::string& err);
    bool mouse_double_click(int button, std::string& err);
    bool scroll(int amount, std::string& err);
    bool key(const std::string& combo, std::string& err);
    bool screen_size(int& w, int& h, std::string& err);
    bool capture_screen(Image& out, std::string& err);

    static bool safe_rel_path(const std::string& rel);
    static bool forbidden_command(const std::string& cmd);
    size_t ops_done() const { return ops_; }

private:
    bool resolve(const std::string& rel, std::string& full, std::string& err) const;
    void audit(const std::string& op, const std::string& arg, bool ok);
    std::string root_str_;
    std::string root_abs_;
    std::string os_;
    bool on_ = false;
    size_t ops_ = 0;
};

}
