#include "biobrain/pc.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#include <direct.h>
#define BIO_POPEN _popen
#define BIO_PCLOSE _pclose
#else
#include <unistd.h>
#define BIO_POPEN popen
#define BIO_PCLOSE pclose
#endif

namespace bio {

namespace {

std::string lower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}

std::string now_iso() {
    std::time_t t = std::time(nullptr);
    std::tm tmv{};
#if defined(_WIN32)
    localtime_s(&tmv, &t);
#else
    localtime_r(&t, &tmv);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tmv);
    return std::string(buf);
}

std::string json_esc(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (static_cast<unsigned char>(c) < 0x20) o.push_back(' ');
        else o.push_back(c);
    }
    return o;
}

}

bool PcHost::safe_rel_path(const std::string& rel) {
    if (rel.size() > 240) return false;
    if (rel.empty()) return true;
    if (rel[0] == '/' || rel[0] == '\\' || rel[0] == '~') return false;
    if (rel[0] == '.' && (rel.size() == 1 || rel[1] == '.')) return false;
    if (rel.find(':') != std::string::npos) return false;
    if (rel.find('\0') != std::string::npos) return false;
    std::string comp;
    for (size_t i = 0; i <= rel.size(); ++i) {
        const char c = i < rel.size() ? rel[i] : '/';
        if (c == '/' || c == '\\') {
            if (comp == "..") return false;
            comp.clear();
        } else {
            comp.push_back(c);
        }
    }
    return true;
}

bool PcHost::forbidden_command(const std::string& cmd) {
    const std::string c = lower(cmd);
    static const char* bad[] = {
        "rm -rf", "rm -fr", "rm -r /", "rm -rf /", "del /f", "del /s", "del /q", "rd /s", "rmdir /s",
        "format ", "mkfs", "fdisk", "diskpart", "shutdown", "reboot", "poweroff", "halt", "init 0",
        "reg delete", "reg add", "bcdedit", "dd if=", "> /dev/", "/dev/sd", "/dev/nvme", "sudo ", "su ",
        "passwd", "chmod 777 /", "chown ", "taskkill", "kill -9", "killall", "pkill", "curl ", "wget ",
        "powershell", "pwsh", "bitsadmin", "certutil", "invoke-expression", "iex(", "| sh", "| bash",
        "|sh", "|bash", "base64 -d", "nc ", "netcat", "ncat", "telnet", "ssh ", "scp ", "ftp ",
        "c:\\windows", "system32", "%windir%", "\\\\.\\", "windows\\system32", "net user", "net localgroup",
        "schtasks", "at ", "crontab", "setx ", "takeown", "icacls", "attrib +s", "vssadmin", "wmic ",
        "cd ..", "../", "..\\", "cd /", "cd ~", "start ", "explorer", "mshta", "rundll32", "regsvr32"
    };
    for (const char* b : bad) {
        if (c.find(b) != std::string::npos) return true;
    }
    return false;
}

bool PcHost::init(const std::string& root, std::string& err) {
    on_ = false;
    ops_ = 0;
    if (root.empty()) {
        err = "empty pc sandbox path";
        return false;
    }
    std::error_code ec;
    std::filesystem::path p(root);
    if (p.is_relative()) p = std::filesystem::absolute(p, ec);
    if (ec) {
        err = "cannot resolve pc sandbox path: " + ec.message();
        return false;
    }
    std::filesystem::create_directories(p, ec);
    if (ec) {
        err = "cannot create pc sandbox: " + ec.message();
        return false;
    }
    root_abs_ = p.lexically_normal().string();
    root_str_ = p.lexically_normal().string();
    if (!root_str_.empty() && root_str_.back() != '/' && root_str_.back() != '\\') root_str_.push_back('/');
#if defined(_WIN32)
    os_ = "windows";
#elif defined(__linux__)
    os_ = "linux";
#elif defined(__APPLE__)
    os_ = "darwin";
#else
    os_ = "posix";
#endif
    on_ = true;
    audit("init", root_abs_, true);
    return true;
}

bool PcHost::resolve(const std::string& rel, std::string& full, std::string& err) const {
    if (!on_) { err = "pc host is not enabled"; return false; }
    if (!safe_rel_path(rel)) { err = "unsafe pc path: " + rel; return false; }
    std::filesystem::path base(root_abs_);
    std::filesystem::path p = rel.empty() ? base : (base / std::filesystem::path(rel)).lexically_normal();
    const std::string bs = base.lexically_normal().string();
    const std::string ps = p.string();
    if (ps != bs && ps.rfind(bs, 0) != 0) {
        err = "pc path escapes the sandbox: " + rel;
        return false;
    }
    full = ps;
    return true;
}

void PcHost::audit(const std::string& op, const std::string& arg, bool ok) {
    if (root_abs_.empty()) return;
    ++ops_;
    std::ofstream f(root_abs_ + "/audit.jsonl", std::ios::app);
    if (!f) return;
    f << "{\"seq\":" << ops_ << ",\"t\":\"" << now_iso() << "\",\"os\":\"" << os_ << "\",\"op\":\"" << json_esc(op)
      << "\",\"arg\":\"" << json_esc(arg) << "\",\"ok\":" << (ok ? "true" : "false") << "}\n";
}

bool PcHost::write_file(const std::string& rel, const std::string& content, std::string& err) {
    std::string full;
    if (!resolve(rel, full, err)) { audit("write_file", rel, false); return false; }
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(full).parent_path(), ec);
    std::ofstream f(full, std::ios::binary | std::ios::trunc);
    if (!f) { err = "cannot write: " + rel; audit("write_file", rel, false); return false; }
    f << content;
    audit("write_file", rel + " (" + std::to_string(content.size()) + "B)", true);
    return true;
}

bool PcHost::append_file(const std::string& rel, const std::string& text, std::string& err) {
    std::string full;
    if (!resolve(rel, full, err)) { audit("append_file", rel, false); return false; }
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(full).parent_path(), ec);
    std::ofstream f(full, std::ios::binary | std::ios::app);
    if (!f) { err = "cannot append: " + rel; audit("append_file", rel, false); return false; }
    f << text;
    audit("append_file", rel, true);
    return true;
}

bool PcHost::read_file(const std::string& rel, std::string& out, std::string& err, size_t max_bytes) {
    std::string full;
    out.clear();
    if (!resolve(rel, full, err)) { audit("read_file", rel, false); return false; }
    std::ifstream f(full, std::ios::binary);
    if (!f) { err = "cannot read: " + rel; audit("read_file", rel, false); return false; }
    out.resize(max_bytes);
    f.read(&out[0], std::streamsize(max_bytes));
    out.resize(size_t(f.gcount()));
    audit("read_file", rel, true);
    return true;
}

bool PcHost::list_dir(const std::string& rel, std::vector<std::string>& names, std::string& err) {
    names.clear();
    std::string full;
    if (!resolve(rel, full, err)) { audit("list_dir", rel, false); return false; }
    std::error_code ec;
    if (!std::filesystem::exists(full, ec)) { err = "no such directory: " + rel; audit("list_dir", rel, false); return false; }
    for (const auto& e : std::filesystem::directory_iterator(full, ec)) {
        names.push_back(e.path().filename().string());
        if (names.size() > 500) break;
    }
    std::sort(names.begin(), names.end());
    audit("list_dir", rel, true);
    return true;
}

bool PcHost::exists(const std::string& rel) const {
    std::string full, err;
    if (!resolve(rel, full, err)) return false;
    std::error_code ec;
    return std::filesystem::exists(full, ec);
}

bool PcHost::run(const std::string& cmd, std::string& out, int& code, std::string& err) {
    out.clear();
    code = -1;
    if (!on_) { err = "pc host is not enabled"; return false; }
    if (cmd.empty() || cmd.size() > 600) { err = "invalid pc command"; audit("run", cmd, false); return false; }
    if (forbidden_command(cmd)) {
        err = "command blocked by pc safety policy";
        audit("run", "BLOCKED: " + cmd, false);
        return false;
    }
    audit("run", cmd, true);
    std::string full;
    if (!resolve("", full, err)) return false;
#if defined(_WIN32)
    const std::string line = "cd /d \"" + full + "\" && " + cmd + " 2>&1";
#else
    const std::string line = "cd '" + full + "' && " + cmd + " 2>&1";
#endif
    std::FILE* p = BIO_POPEN(line.c_str(), "r");
    if (!p) { err = "cannot start shell"; return false; }
    char buf[512];
    while (std::fgets(buf, sizeof(buf), p)) {
        if (out.size() < 16384) out += buf;
    }
    const int rc = BIO_PCLOSE(p);
    code = rc;
    return true;
}

bool PcHost::desktop_supported() const {
#if defined(_WIN32)
    return true;
#elif defined(__linux__)
    return std::getenv("DISPLAY") != nullptr || std::getenv("WAYLAND_DISPLAY") != nullptr;
#else
    return false;
#endif
}

bool PcHost::type_text(const std::string& text, std::string& err) {
    if (!on_) { err = "pc host is not enabled"; return false; }
    if (text.size() > 4000) { err = "text too long for desktop typing"; return false; }
#if defined(_WIN32)
    for (char ch : text) {
        SHORT vk = VkKeyScanA(ch);
        if (vk == -1) continue;
        const BYTE key = BYTE(vk & 0xff);
        const BYTE shift = (vk & 0x100) ? 1 : 0;
        if (shift) keybd_event(VK_SHIFT, 0, 0, 0);
        keybd_event(key, 0, 0, 0);
        keybd_event(key, 0, KEYEVENTF_KEYUP, 0);
        if (shift) keybd_event(VK_SHIFT, 0, KEYEVENTF_KEYUP, 0);
    }
    audit("type_text", text.substr(0, 60), true);
    return true;
#else
    if (!desktop_supported()) { err = "no desktop session (DISPLAY unset)"; audit("type_text", text.substr(0, 60), false); return false; }
    std::string esc;
    for (char c : text) {
        if (c == '\'') esc += "'\\''";
        else esc.push_back(c);
    }
    std::string out;
    int code = 0;
    const bool ok = run("xdotool type --delay 12 '" + esc + "'", out, code, err);
    audit("desktop_type", text.substr(0, 60), ok);
    return ok;
#endif
}

bool PcHost::mouse_move(int x, int y, std::string& err) {
    if (!on_) { err = "pc host is not enabled"; return false; }
#if defined(_WIN32)
    SetCursorPos(x, y);
    audit("mouse_move", std::to_string(x) + "," + std::to_string(y), true);
    return true;
#else
    if (!desktop_supported()) { err = "no desktop session"; return false; }
    std::string out;
    int code = 0;
    const bool ok = run("xdotool mousemove " + std::to_string(x) + " " + std::to_string(y), out, code, err);
    audit("mouse_move", std::to_string(x) + "," + std::to_string(y), ok);
    return ok;
#endif
}

bool PcHost::mouse_double_click(int button, std::string& err) {
    if (!mouse_click(button, err)) return false;
#if defined(_WIN32)
    Sleep(60);
#else
    std::string o; int c = 0; run("sleep 0.06", o, c, err);
#endif
    return mouse_click(button, err);
}

bool PcHost::scroll(int amount, std::string& err) {
    if (!on_) { err = "pc host is not enabled"; return false; }
#if defined(_WIN32)
    mouse_event(MOUSEEVENTF_WHEEL, 0, 0, DWORD(amount * 120), 0);
    audit("scroll", std::to_string(amount), true);
    return true;
#else
    if (!desktop_supported()) { err = "no desktop session"; return false; }
    std::string out; int code = 0;
    const int btn = amount > 0 ? 4 : 5;
    const int n = std::abs(amount);
    std::string cmd = "for i in $(seq 1 " + std::to_string(n) + "); do xdotool click " + std::to_string(btn) + "; done";
    const bool ok = run(cmd, out, code, err);
    audit("scroll", std::to_string(amount), ok);
    return ok;
#endif
}

bool PcHost::key(const std::string& combo, std::string& err) {
    if (!on_) { err = "pc host is not enabled"; return false; }
    const std::string c = lower(combo);
    audit("key", combo, true);
#if defined(_WIN32)
    struct K { const char* n; WORD vk; };
    static const K table[] = {{"enter", VK_RETURN}, {"tab", VK_TAB}, {"esc", VK_ESCAPE}, {"backspace", VK_BACK},
                              {"delete", VK_DELETE}, {"up", VK_UP}, {"down", VK_DOWN}, {"left", VK_LEFT}, {"right", VK_RIGHT},
                              {"home", VK_HOME}, {"end", VK_END}, {"space", VK_SPACE}, {"f5", VK_F5}, {"ctrl", VK_CONTROL},
                              {"shift", VK_SHIFT}, {"alt", VK_MENU}};
    std::vector<WORD> mods;
    std::vector<WORD> keys;
    std::string cur;
    auto flush = [&](const std::string& tok) {
        if (tok.empty()) return;
        if (tok == "ctrl") { mods.push_back(VK_CONTROL); return; }
        if (tok == "shift") { mods.push_back(VK_SHIFT); return; }
        if (tok == "alt") { mods.push_back(VK_MENU); return; }
        for (const auto& k : table) if (tok == k.n) { keys.push_back(k.vk); return; }
        if (tok.size() == 1) {
            const SHORT vk = VkKeyScanA(tok[0]);
            if (vk != -1) { keys.push_back(WORD(vk & 0xff)); return; }
        }
    };
    for (char ch : c) {
        if (ch == '+') { flush(cur); cur.clear(); }
        else cur.push_back(ch);
    }
    flush(cur);
    if (keys.empty()) { err = "unknown key: " + combo; return false; }
    for (WORD m : mods) keybd_event(BYTE(m), 0, 0, 0);
    for (WORD k : keys) { keybd_event(BYTE(k), 0, 0, 0); keybd_event(BYTE(k), 0, KEYEVENTF_KEYUP, 0); }
    for (auto it = mods.rbegin(); it != mods.rend(); ++it) keybd_event(BYTE(*it), 0, KEYEVENTF_KEYUP, 0);
    return true;
#else
    if (!desktop_supported()) { err = "no desktop session"; return false; }
    std::string xkey = combo;
    for (char& ch : xkey) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    if (xkey == "enter" || xkey == "return") xkey = "Return";
    else if (xkey == "esc") xkey = "Escape";
    else if (xkey == "tab") xkey = "Tab";
    std::string out; int code = 0;
    return run("xdotool key --clearmodifiers '" + xkey + "'", out, code, err);
#endif
}

bool PcHost::screen_size(int& w, int& h, std::string& err) {
    w = 0;
    h = 0;
#if defined(_WIN32)
    w = GetSystemMetrics(SM_CXSCREEN);
    h = GetSystemMetrics(SM_CYSCREEN);
    if (w <= 0 || h <= 0) { err = "no active display"; return false; }
    return true;
#else
    std::string out;
    int code = 0;
    if (!run("xdotool getdisplaygeometry", out, code, err)) {
        if (!run("xdpyinfo | grep dimensions", out, code, err)) return false;
    }
    std::istringstream is(out);
    std::string tok;
    while (is >> tok) {
        const size_t x = tok.find('x');
        if (x != std::string::npos) {
            const int a = std::atoi(tok.substr(0, x).c_str());
            const int b = std::atoi(tok.substr(x + 1).c_str());
            if (a > 0 && b > 0) { w = a; h = b; return true; }
        }
    }
    err = "cannot determine screen size";
    return false;
#endif
}

bool PcHost::capture_screen(Image& out, std::string& err) {
    if (!on_) { err = "pc host is not enabled"; return false; }
#if defined(_WIN32)
    int w = 0, h = 0;
    if (!screen_size(w, h, err)) return false;
    HDC sdc = GetDC(nullptr);
    if (!sdc) { err = "GetDC failed"; return false; }
    HDC mdc = CreateCompatibleDC(sdc);
    HBITMAP bmp = CreateCompatibleBitmap(sdc, w, h);
    HGDIOBJ old = SelectObject(mdc, bmp);
    BitBlt(mdc, 0, 0, w, h, sdc, 0, 0, SRCCOPY | CAPTUREBLT);
    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth = w;
    bi.bmiHeader.biHeight = -h;
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    std::vector<unsigned char> buf(size_t(w) * size_t(h) * 4);
    GetDIBits(mdc, bmp, 0, UINT(h), buf.data(), &bi, DIB_RGB_COLORS);
    SelectObject(mdc, old);
    DeleteObject(bmp);
    DeleteDC(mdc);
    ReleaseDC(nullptr, sdc);
    out = make_image(w, h);
    for (size_t i = 0; i < size_t(w) * size_t(h); ++i) {
        out.b[i] = float(buf[i * 4]) / 255.0f;
        out.g[i] = float(buf[i * 4 + 1]) / 255.0f;
        out.r[i] = float(buf[i * 4 + 2]) / 255.0f;
    }
    audit("capture_screen", std::to_string(w) + "x" + std::to_string(h), true);
    return true;
#else
    const char* disp = std::getenv("DISPLAY");
    if (!disp) { err = "no DISPLAY"; return false; }
    const std::string tmp = "/tmp/biobrain_screen.ppm";
    std::string out_s; int code = 0;
    std::string cmd = "import -display " + std::string(disp) + " -window root " + tmp + " 2>/dev/null || ffmpeg -loglevel quiet -f x11grab -i " +
                      std::string(disp) + " -frames:v 1 -y " + tmp;
    if (!run(cmd, out_s, code, err)) return false;
    if (!load_ppm(tmp, out, err)) return false;
    audit("capture_screen", std::to_string(out.w) + "x" + std::to_string(out.h), true);
    return true;
#endif
}

bool PcHost::mouse_click(int button, std::string& err) {
    if (!on_) { err = "pc host is not enabled"; return false; }
    const int b = button == 2 ? 3 : (button == 3 ? 2 : 1);
#if defined(_WIN32)
    const DWORD down = b == 1 ? MOUSEEVENTF_LEFTDOWN : (b == 2 ? MOUSEEVENTF_RIGHTDOWN : MOUSEEVENTF_MIDDLEDOWN);
    const DWORD up = b == 1 ? MOUSEEVENTF_LEFTUP : (b == 2 ? MOUSEEVENTF_RIGHTUP : MOUSEEVENTF_MIDDLEUP);
    mouse_event(down, 0, 0, 0, 0);
    mouse_event(up, 0, 0, 0, 0);
    audit("mouse_click", std::to_string(b), true);
    return true;
#else
    if (!desktop_supported()) { err = "no desktop session"; return false; }
    std::string out;
    int code = 0;
    const bool ok = run("xdotool click " + std::to_string(b), out, code, err);
    audit("mouse_click", std::to_string(b), ok);
    return ok;
#endif
}

}
