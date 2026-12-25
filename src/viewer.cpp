#include "biobrain/viewer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using bio_sock_t = SOCKET;
static constexpr bio_sock_t kInvalidSock = INVALID_SOCKET;
static void bio_close_sock(bio_sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <csignal>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using bio_sock_t = int;
static constexpr bio_sock_t kInvalidSock = -1;
static void bio_close_sock(bio_sock_t s) { close(s); }
#endif

namespace bio {

namespace {

struct Sha1 {
    uint32_t h[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
    std::vector<uint8_t> data;

    static uint32_t rol(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

    void update(const uint8_t* p, size_t n) { data.insert(data.end(), p, p + n); }

    std::array<uint8_t, 20> finish() {
        uint64_t bitlen = uint64_t(data.size()) * 8ull;
        data.push_back(0x80);
        while (data.size() % 64 != 56) data.push_back(0);
        for (int i = 7; i >= 0; --i) data.push_back(uint8_t((bitlen >> (i * 8)) & 0xff));
        for (size_t off = 0; off < data.size(); off += 64) {
            uint32_t w[80];
            for (int i = 0; i < 16; ++i) {
                w[i] = (uint32_t(data[off + i * 4]) << 24) | (uint32_t(data[off + i * 4 + 1]) << 16) |
                       (uint32_t(data[off + i * 4 + 2]) << 8) | uint32_t(data[off + i * 4 + 3]);
            }
            for (int i = 16; i < 80; ++i) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
            uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
            for (int i = 0; i < 80; ++i) {
                uint32_t f, k;
                if (i < 20) { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
                else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1u; }
                else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
                else { f = b ^ c ^ d; k = 0xCA62C1D6u; }
                uint32_t tmp = rol(a, 5) + f + e + k + w[i];
                e = d; d = c; c = rol(b, 30); b = a; a = tmp;
            }
            h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
        }
        std::array<uint8_t, 20> out{};
        for (int i = 0; i < 5; ++i) {
            out[i * 4] = uint8_t(h[i] >> 24);
            out[i * 4 + 1] = uint8_t(h[i] >> 16);
            out[i * 4 + 2] = uint8_t(h[i] >> 8);
            out[i * 4 + 3] = uint8_t(h[i]);
        }
        return out;
    }
};

std::string base64_encode(const uint8_t* p, size_t n) {
    static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((n + 2) / 3 * 4);
    size_t i = 0;
    while (i + 2 < n) {
        uint32_t v = (uint32_t(p[i]) << 16) | (uint32_t(p[i + 1]) << 8) | uint32_t(p[i + 2]);
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(tbl[(v >> 6) & 63]);
        out.push_back(tbl[v & 63]);
        i += 3;
    }
    if (i + 1 == n) {
        uint32_t v = uint32_t(p[i]) << 16;
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back('=');
        out.push_back('=');
    } else if (i + 2 == n) {
        uint32_t v = (uint32_t(p[i]) << 16) | (uint32_t(p[i + 1]) << 8);
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(tbl[(v >> 6) & 63]);
        out.push_back('=');
    }
    return out;
}

bool send_all(bio_sock_t s, const uint8_t* data, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        int r = ::send(s, reinterpret_cast<const char*>(data + sent), int(n - sent), 0);
        if (r <= 0) return false;
        sent += size_t(r);
    }
    return true;
}

bool recv_exact(bio_sock_t s, uint8_t* data, size_t n) {
    size_t got = 0;
    while (got < n) {
        int r = ::recv(s, reinterpret_cast<char*>(data + got), int(n - got), 0);
        if (r <= 0) return false;
        got += size_t(r);
    }
    return true;
}

std::vector<uint8_t> ws_frame(uint8_t opcode, const std::string& payload) {
    std::vector<uint8_t> f;
    f.push_back(uint8_t(0x80 | (opcode & 0x0f)));
    size_t n = payload.size();
    if (n < 126) {
        f.push_back(uint8_t(n));
    } else if (n < 65536) {
        f.push_back(126);
        f.push_back(uint8_t((n >> 8) & 0xff));
        f.push_back(uint8_t(n & 0xff));
    } else {
        f.push_back(127);
        for (int i = 7; i >= 0; --i) f.push_back(uint8_t((uint64_t(n) >> (i * 8)) & 0xff));
    }
    f.insert(f.end(), payload.begin(), payload.end());
    return f;
}

std::string lower_copy(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

size_t find_key(const std::string& s, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat);
    if (pos == std::string::npos) return std::string::npos;
    pos = s.find(':', pos + pat.size());
    if (pos == std::string::npos) return std::string::npos;
    ++pos;
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    return pos;
}

std::string json_string(const std::string& s, const std::string& key, const std::string& def = "") {
    size_t pos = find_key(s, key);
    if (pos == std::string::npos || pos >= s.size() || s[pos] != '"') return def;
    ++pos;
    std::string out;
    while (pos < s.size() && s[pos] != '"') {
        if (s[pos] == '\\' && pos + 1 < s.size()) ++pos;
        out.push_back(s[pos++]);
    }
    return out;
}

double json_number(const std::string& s, const std::string& key, double def = 0.0) {
    size_t pos = find_key(s, key);
    if (pos == std::string::npos) return def;
    char* end = nullptr;
    const char* start = s.c_str() + pos;
    double v = std::strtod(start, &end);
    if (end == start) return def;
    return v;
}

bool json_bool(const std::string& s, const std::string& key, bool def = false) {
    size_t pos = find_key(s, key);
    if (pos == std::string::npos) return def;
    if (s.compare(pos, 4, "true") == 0) return true;
    if (s.compare(pos, 5, "false") == 0) return false;
    return def;
}

std::string read_file(const std::string& path, bool& ok) {
    std::ifstream in(path, std::ios::binary);
    ok = static_cast<bool>(in);
    if (!ok) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string content_type_for(const std::string& path) {
    auto ends = [&](const char* ext) {
        size_t n = std::strlen(ext);
        return path.size() >= n && lower_copy(path.substr(path.size() - n)) == ext;
    };
    if (ends(".html")) return "text/html; charset=utf-8";
    if (ends(".js")) return "application/javascript";
    if (ends(".css")) return "text/css";
    if (ends(".json")) return "application/json";
    if (ends(".svg")) return "image/svg+xml";
    if (ends(".png")) return "image/png";
    return "application/octet-stream";
}

std::string http_response(int code, const std::string& ctype, const std::string& body) {
    std::ostringstream o;
    o << "HTTP/1.1 " << code << (code == 200 ? " OK" : (code == 404 ? " Not Found" : " Error")) << "\r\n";
    o << "Content-Type: " << ctype << "\r\n";
    o << "Content-Length: " << body.size() << "\r\n";
    o << "Cache-Control: no-store\r\n";
    o << "Connection: close\r\n\r\n";
    o << body;
    return o.str();
}

struct Client {
    bio_sock_t sock = kInvalidSock;
    std::mutex tx;
    std::atomic<bool> alive{true};
    std::thread rx;
};

}

struct ViewerServer::Impl {
    std::atomic<bool> running{false};
    bio_sock_t listen_sock = kInvalidSock;
    std::thread accept_thread;
    std::thread broadcast_thread;
    std::mutex clients_mx;
    std::vector<std::shared_ptr<Client>> clients;
    std::mutex snap_mx;
    std::string snapshot = "{}";
    uint64_t snapshot_seq = 0;
    std::atomic<bool> paused_flag{false};
    std::atomic<bool> max_speed_flag{false};
    std::mutex cmd_mx;
    std::vector<ViewerCommand> commands;
    std::string web_root = "web";
    std::vector<std::array<float, 7>> lfp_hist;
    bool wsa_started = false;

    void push_command(const std::string& text) {
        ViewerCommand c;
        c.cmd = json_string(text, "cmd");
        if (c.cmd == "tool") {
            c.tool = json_string(text, "tool");
            c.x = float(json_number(text, "x", 0.0));
            c.y = float(json_number(text, "y", 0.0));
            c.freq = float(json_number(text, "freq", 440.0));
            if (c.tool.empty()) return;
            std::lock_guard<std::mutex> lk(cmd_mx);
            commands.push_back(c);
        } else if (c.cmd == "pause") {
            paused_flag.store(json_bool(text, "value", false));
        } else if (c.cmd == "maxspeed") {
            max_speed_flag.store(json_bool(text, "value", false));
        }
    }

    void close_client(const std::shared_ptr<Client>& c) {
        if (!c->alive.exchange(false)) return;
        if (c->sock != kInvalidSock) {
            ::shutdown(c->sock, 2);
            bio_close_sock(c->sock);
            c->sock = kInvalidSock;
        }
    }

    void rx_loop(std::shared_ptr<Client> c) {
        std::vector<uint8_t> payload;
        while (running.load() && c->alive.load()) {
            uint8_t hdr[2];
            if (!recv_exact(c->sock, hdr, 2)) break;
            uint8_t opcode = hdr[0] & 0x0f;
            bool masked = (hdr[1] & 0x80) != 0;
            uint64_t len = hdr[1] & 0x7f;
            if (len == 126) {
                uint8_t e[2];
                if (!recv_exact(c->sock, e, 2)) break;
                len = (uint64_t(e[0]) << 8) | e[1];
            } else if (len == 127) {
                uint8_t e[8];
                if (!recv_exact(c->sock, e, 8)) break;
                len = 0;
                for (int i = 0; i < 8; ++i) len = (len << 8) | e[i];
            }
            if (len > 131072) break;
            uint8_t mask[4] = {0, 0, 0, 0};
            if (masked && !recv_exact(c->sock, mask, 4)) break;
            payload.resize(size_t(len));
            if (len && !recv_exact(c->sock, payload.data(), size_t(len))) break;
            if (masked) {
                for (size_t i = 0; i < payload.size(); ++i) payload[i] ^= mask[i & 3];
            }
            if (opcode == 0x8) break;
            if (opcode == 0x9) {
                auto pong = ws_frame(0xA, std::string(payload.begin(), payload.end()));
                std::lock_guard<std::mutex> lk(c->tx);
                send_all(c->sock, pong.data(), pong.size());
                continue;
            }
            if (opcode == 0x1) {
                push_command(std::string(payload.begin(), payload.end()));
            }
        }
        close_client(c);
    }

    bool handle_http(bio_sock_t sock) {
        std::string req;
        char buf[4096];
        while (req.find("\r\n\r\n") == std::string::npos && req.size() < 32768) {
            int r = ::recv(sock, buf, sizeof(buf), 0);
            if (r <= 0) return false;
            req.append(buf, size_t(r));
        }
        size_t line_end = req.find("\r\n");
        std::string line = req.substr(0, line_end);
        std::istringstream ls(line);
        std::string method, path;
        ls >> method >> path;
        size_t q = path.find('?');
        if (q != std::string::npos) path = path.substr(0, q);
        std::string lreq = lower_copy(req);
        bool is_ws = lreq.find("upgrade: websocket") != std::string::npos && path == "/ws";
        if (is_ws) {
            std::string key;
            std::istringstream header_stream(req);
            std::string hline;
            while (std::getline(header_stream, hline)) {
                if (!hline.empty() && hline.back() == '\r') hline.pop_back();
                std::string low = lower_copy(hline);
                if (low.rfind("sec-websocket-key:", 0) == 0) {
                    key = hline.substr(hline.find(':') + 1);
                    while (!key.empty() && (key.front() == ' ' || key.front() == '\t')) key.erase(key.begin());
                    while (!key.empty() && (key.back() == ' ' || key.back() == '\t' || key.back() == '\r')) key.pop_back();
                }
            }
            if (key.empty()) {
                std::string resp = http_response(400, "text/plain", "missing websocket key");
                send_all(sock, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
                return false;
            }
            Sha1 sha;
            std::string concat = key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
            sha.update(reinterpret_cast<const uint8_t*>(concat.data()), concat.size());
            auto digest = sha.finish();
            std::string accept = base64_encode(digest.data(), digest.size());
            std::ostringstream resp;
            resp << "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " << accept << "\r\n\r\n";
            std::string rs = resp.str();
            if (!send_all(sock, reinterpret_cast<const uint8_t*>(rs.data()), rs.size())) return false;
            auto client = std::make_shared<Client>();
            client->sock = sock;
            {
                std::lock_guard<std::mutex> lk(clients_mx);
                clients.push_back(client);
            }
            client->rx = std::thread([this, client]() { rx_loop(client); });
            return true;
        }
        std::string rel = path == "/" ? "/index.html" : path;
        if (rel.find("..") != std::string::npos) rel = "/index.html";
        bool ok = false;
        std::string body = read_file(web_root + rel, ok);
        std::string resp_body = body;
        int code = 200;
        std::string ctype = content_type_for(rel);
        if (!ok) {
            code = 404;
            ctype = "text/plain";
            resp_body = "biobrain viewer asset not found: " + rel + "\nrun from the repository root or pass --web-root";
        }
        std::string resp = http_response(code, ctype, resp_body);
        send_all(sock, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
        return false;
    }

    void accept_loop() {
        while (running.load()) {
            sockaddr_in addr{};
            socklen_t alen = sizeof(addr);
            bio_sock_t cs = ::accept(listen_sock, reinterpret_cast<sockaddr*>(&addr), &alen);
            if (cs == kInvalidSock) {
                if (!running.load()) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
#ifdef _WIN32
            DWORD timeout_ms = 2500;
            setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
#else
            timeval tv{};
            tv.tv_sec = 2;
            tv.tv_usec = 500000;
            setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
            handle_http(cs);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

    void broadcast_loop() {
        uint64_t last_seq = 0;
        while (running.load()) {
            std::string snap;
            uint64_t seq = 0;
            {
                std::lock_guard<std::mutex> lk(snap_mx);
                snap = snapshot;
                seq = snapshot_seq;
            }
            if (seq != last_seq) {
                last_seq = seq;
                auto frame = ws_frame(0x1, snap);
                std::vector<std::shared_ptr<Client>> copy;
                {
                    std::lock_guard<std::mutex> lk(clients_mx);
                    copy = clients;
                }
                for (auto& c : copy) {
                    if (!c->alive.load()) continue;
                    std::lock_guard<std::mutex> lk(c->tx);
                    if (!send_all(c->sock, frame.data(), frame.size())) close_client(c);
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(12));
        }
    }

    void compute_lfp(const Brain& b) {
        double sum[7] = {0};
        int cnt[7] = {0};
        int step = std::max(1, b.neurons.n / 8192);
        for (int i = 0; i < b.neurons.n; i += step) {
            int r = int(b.neurons.region[i]) % 7;
            sum[r] += double(b.neurons.rate_lp[i]);
            ++cnt[r];
        }
        std::array<float, 7> row{};
        for (int r = 0; r < 7; ++r) row[r] = cnt[r] > 0 ? float(sum[r] / double(cnt[r])) : 0.0f;
        lfp_hist.push_back(row);
        if (lfp_hist.size() > 120) lfp_hist.erase(lfp_hist.begin());
    }
};

ViewerServer::ViewerServer() : impl_(std::make_unique<Impl>()) {}

ViewerServer::~ViewerServer() { stop(); }

void ViewerServer::set_max_speed(bool value) { impl_->max_speed_flag.store(value); }

bool ViewerServer::start(uint16_t port, const std::string& web_root, std::string& error) {
    if (impl_->running.load()) return true;
    impl_->web_root = web_root.empty() ? "web" : web_root;
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        error = "WSAStartup failed";
        return false;
    }
    impl_->wsa_started = true;
#endif
    bio_sock_t s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == kInvalidSock) {
        error = "socket() failed";
        return false;
    }
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(port);
    if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        error = "bind() failed on port " + std::to_string(port);
        bio_close_sock(s);
        return false;
    }
    if (::listen(s, 8) != 0) {
        error = "listen() failed";
        bio_close_sock(s);
        return false;
    }
    impl_->listen_sock = s;
    impl_->running.store(true);
    impl_->accept_thread = std::thread([this]() { impl_->accept_loop(); });
    impl_->broadcast_thread = std::thread([this]() { impl_->broadcast_loop(); });
    return true;
}

void ViewerServer::stop() {
    if (!impl_) return;
    if (impl_->running.exchange(false)) {
        if (impl_->listen_sock != kInvalidSock) {
            bio_close_sock(impl_->listen_sock);
            impl_->listen_sock = kInvalidSock;
        }
        std::vector<std::shared_ptr<Client>> copy;
        {
            std::lock_guard<std::mutex> lk(impl_->clients_mx);
            copy = impl_->clients;
        }
        for (auto& c : copy) impl_->close_client(c);
        if (impl_->accept_thread.joinable()) impl_->accept_thread.join();
        if (impl_->broadcast_thread.joinable()) impl_->broadcast_thread.join();
        for (auto& c : copy) if (c->rx.joinable()) c->rx.join();
    }
#ifdef _WIN32
    if (impl_->wsa_started) {
        WSACleanup();
        impl_->wsa_started = false;
    }
#endif
}

std::vector<ViewerCommand> ViewerServer::drain_commands() {
    std::vector<ViewerCommand> out;
    std::lock_guard<std::mutex> lk(impl_->cmd_mx);
    out.swap(impl_->commands);
    return out;
}

bool ViewerServer::paused() const { return impl_->paused_flag.load(); }
bool ViewerServer::max_speed() const { return impl_->max_speed_flag.load(); }
int ViewerServer::client_count() const {
    std::lock_guard<std::mutex> lk(impl_->clients_mx);
    int n = 0;
    for (auto& c : impl_->clients) if (c->alive.load()) ++n;
    return n;
}

void ViewerServer::publish(const Brain& b) {
    Impl& im = *impl_;
    im.compute_lfp(b);
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    const Arena& a = b.arena;
    const BrainMetrics& m = b.metrics;
    o << "{\"t\":" << (b.time_ms * 0.001)
      << ",\"paused\":" << (im.paused_flag.load() ? "true" : "false")
      << ",\"max_speed\":" << (im.max_speed_flag.load() ? "true" : "false")
      << ",\"sleeping\":" << (m.sleeping ? "true" : "false")
      << ",\"backend\":\"" << (b.using_cuda ? "CUDA" : "CPU") << "\"";
    o << ",\"org\":{\"x\":" << a.x << ",\"y\":" << a.y << ",\"theta\":" << a.theta << ",\"gaze\":" << a.gaze
      << ",\"v\":" << a.v << ",\"omega\":" << a.omega << ",\"push_ext\":" << a.push_ext
      << ",\"energy\":" << a.energy << ",\"integrity\":" << a.integrity << "}";
    o << ",\"stats\":{\"neurons\":" << b.neurons.n
      << ",\"synapses\":" << b.synapses.total_created
      << ",\"active_synapses\":" << b.synapses.active_count
      << ",\"spikes\":" << m.spikes
      << ",\"mean_rate\":" << m.mean_rate_hz
      << ",\"food_eaten\":" << a.stats.food_eaten
      << ",\"button_presses\":" << a.stats.button_presses
      << ",\"food_dispensed\":" << a.stats.food_dispensed
      << ",\"distance\":" << a.stats.distance_travelled
      << ",\"memory_encodes\":" << m.memory_encodes
      << ",\"recalls\":" << m.recalls
      << ",\"replay\":" << m.replay_events
      << ",\"newborn\":" << m.newborn_count
      << ",\"sleep_transitions\":" << m.sleep_transitions
      << ",\"wake_transitions\":" << m.wake_transitions << "}";
    o << ",\"drives\":{\"hunger\":" << m.hunger << ",\"pain\":" << m.pain << ",\"curiosity\":" << m.curiosity
      << ",\"fatigue\":" << m.fatigue << ",\"adeno_burden\":" << m.adeno_burden << "}";
    o << ",\"chem\":{\"da\":" << m.dopamine << ",\"ach\":" << m.acetylcholine << ",\"ne\":" << m.norepinephrine
      << ",\"serotonin\":" << m.serotonin << ",\"cortisol\":" << m.cortisol << ",\"adenosine\":" << m.adenosine << "}";
    o << ",\"arena\":{\"walls\":[";
    for (size_t i = 0; i < a.walls.size(); ++i) {
        const auto& w = a.walls[i];
        if (i) o << ",";
        o << "{\"x\":" << w.x << ",\"y\":" << w.y << ",\"w\":" << w.w << ",\"h\":" << w.h
          << ",\"r\":" << w.color.r << ",\"g\":" << w.color.g << ",\"b\":" << w.color.b << "}";
    }
    o << "],\"foods\":[";
    for (size_t i = 0; i < a.foods.size(); ++i) {
        const auto& f = a.foods[i];
        if (i) o << ",";
        o << "{\"x\":" << f.x << ",\"y\":" << f.y << ",\"radius\":" << f.radius
          << ",\"r\":" << f.color.r << ",\"g\":" << f.color.g << ",\"b\":" << f.color.b
          << ",\"hidden\":" << (f.hidden ? "true" : "false") << "}";
    }
    o << "],\"hazards\":[";
    for (size_t i = 0; i < a.hazards.size(); ++i) {
        const auto& h = a.hazards[i];
        if (i) o << ",";
        o << "{\"x\":" << h.x << ",\"y\":" << h.y << ",\"radius\":" << h.radius
          << ",\"r\":" << h.color.r << ",\"g\":" << h.color.g << ",\"b\":" << h.color.b << "}";
    }
    o << "],\"buttons\":[";
    for (size_t i = 0; i < a.buttons.size(); ++i) {
        const auto& bt = a.buttons[i];
        if (i) o << ",";
        o << "{\"x\":" << bt.x << ",\"y\":" << bt.y << ",\"radius\":" << bt.radius
          << ",\"r\":" << bt.color.r << ",\"g\":" << bt.color.g << ",\"b\":" << bt.color.b
          << ",\"presses\":" << int(bt.press_count) << "}";
    }
    o << "]}";
    o << ",\"retina\":[";
    for (int r = 0; r < SensorFrame::kRays; ++r) {
        if (r) o << ",";
        o << "[" << a.sensors.ray_rgb[r][0] << "," << a.sensors.ray_rgb[r][1] << "," << a.sensors.ray_rgb[r][2]
          << "," << a.sensors.ray_dist[r] << "]";
    }
    o << "]";
    o << ",\"lfp\":{\"names\":[\"Ctx\",\"Thal\",\"Hipp\",\"BG\",\"Cereb\",\"Hyp\",\"Stem\"],\"data\":[";
    for (int r = 0; r < 7; ++r) {
        if (r) o << ",";
        o << "[";
        for (size_t k = 0; k < im.lfp_hist.size(); ++k) {
            if (k) o << ",";
            o << im.lfp_hist[k][size_t(r)];
        }
        o << "]";
    }
    o << "]}";
    const int hm_n = 32;
    int G = b.chemistry.g;
    int zc = G / 2;
    auto write_heat = [&](const char* key, int chem, float gain) {
        o << ",\"" << key << "\":[";
        for (int iy = 0; iy < hm_n; ++iy) {
            int gy = clampi(int((iy + 0.5f) / float(hm_n) * float(G)), 0, G - 1);
            for (int ix = 0; ix < hm_n; ++ix) {
                int gx = clampi(int((ix + 0.5f) / float(hm_n) * float(G)), 0, G - 1);
                uint32_t v = uint32_t((zc * G + gy) * G + gx);
                float val = b.chemistry.get(v, chem);
                float norm = clampf(1.0f - std::exp(-val * gain), 0.0f, 1.0f);
                if (ix + iy > 0) o << ",";
                o << norm;
            }
        }
        o << "]";
    };
    o << ",\"heatmaps\":{\"grid\":" << hm_n << ",\"slice_z\":" << zc;
    write_heat("da", int(Chemical::Dopamine), 8.0f);
    write_heat("adenosine", int(Chemical::Adenosine), 18.0f);
    write_heat("ach", int(Chemical::Acetylcholine), 10.0f);
    o << "}";
    o << "}";
    std::lock_guard<std::mutex> lk(im.snap_mx);
    im.snapshot = o.str();
    ++im.snapshot_seq;
}

}
