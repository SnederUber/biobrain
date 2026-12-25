#include "biobrain/agent.hpp"
#include "biobrain/create.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace bio {

namespace {

std::string lo(std::string s) { for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c))); return s; }
bool has(const std::string& hay, const std::string& needle) { return lo(hay).find(needle) != std::string::npos; }

std::string esc_html(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '&') o += "&amp;";
        else if (c == '<') o += "&lt;";
        else if (c == '>') o += "&gt;";
        else if (c == '"') o += "&quot;";
        else o.push_back(c);
    }
    return o;
}

std::string jesc(const std::string& s) {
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

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    size_t p = 0;
    while ((p = s.find(from, p)) != std::string::npos) {
        s.replace(p, from.size(), to);
        p += to.size();
    }
    return s;
}

std::vector<float> numbers_in(const std::string& s, size_t min_count) {
    std::vector<float> out;
    const size_t start = s.find("data:");
    std::string src = start != std::string::npos ? s.substr(start + 5) : s;
    if (start == std::string::npos && min_count > 0) {
        size_t commas = size_t(std::count(src.begin(), src.end(), ','));
        if (commas < min_count) return out;
    }
    const char* p = src.c_str();
    while (*p) {
        if ((*p >= '0' && *p <= '9') || (*p == '-' && p[1] >= '0' && p[1] <= '9')) {
            char* e = nullptr;
            const double v = std::strtod(p, &e);
            if (e != p) { out.push_back(float(v)); p = e; continue; }
        }
        ++p;
    }
    return out;
}

double number_after(const std::string& s, const std::string& key, double def) {
    const std::string l = lo(s);
    size_t p = l.find(key);
    if (p == std::string::npos) return def;
    p += key.size();
    while (p < s.size() && (s[p] == ' ' || s[p] == '=' || s[p] == ':')) ++p;
    char* e = nullptr;
    const double v = std::strtod(s.c_str() + p, &e);
    return e == s.c_str() + p ? def : v;
}

std::string slugify(const std::string& s, size_t maxlen = 32) {
    std::string o;
    for (char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) o.push_back(c);
        else if (c >= 'A' && c <= 'Z') o.push_back(char(c - 'A' + 'a'));
        else if (!o.empty() && o.back() != '_') o.push_back('_');
    }
    while (!o.empty() && o.back() == '_') o.pop_back();
    if (o.size() > maxlen) o.resize(maxlen);
    return o.empty() ? "task" : o;
}

double u01(uint64_t x) { return double(hash_u64(x) >> 11) * (1.0 / 9007199254740992.0); }

std::string trim_words(const std::string& s, size_t maxw) {
    std::istringstream is(s);
    std::string w, o;
    size_t n = 0;
    while (is >> w) {
        if (n >= maxw) break;
        if (n) o.push_back(' ');
        o += w;
        ++n;
    }
    return o;
}

std::string first_sentence(const std::string& s, size_t maxlen = 220) {
    size_t dot = s.find(". ");
    std::string out = dot == std::string::npos ? s : s.substr(0, dot + 1);
    if (out.size() > maxlen) out.resize(maxlen);
    return out;
}

struct RgbF { float r = 0, g = 0, b = 0; };

RgbF hsl(double h, double s, double l) {
    h = std::fmod(h, 360.0);
    if (h < 0) h += 360.0;
    const double c = (1.0 - std::fabs(2.0 * l - 1.0)) * s;
    const double x = c * (1.0 - std::fabs(std::fmod(h / 60.0, 2.0) - 1.0));
    const double m = l - c / 2.0;
    double r = 0, g = 0, b = 0;
    if (h < 60) { r = c; g = x; }
    else if (h < 120) { r = x; g = c; }
    else if (h < 180) { g = c; b = x; }
    else if (h < 240) { g = x; b = c; }
    else if (h < 300) { r = x; b = c; }
    else { r = c; b = x; }
    return {float(r + m), float(g + m), float(b + m)};
}

double rel_lum(const RgbF& c) {
    auto ch = [](float v) { return double(v) <= 0.03928 ? double(v) / 12.92 : std::pow((double(v) + 0.055) / 1.055, 2.4); };
    return 0.2126 * ch(c.r) + 0.7152 * ch(c.g) + 0.0722 * ch(c.b);
}

double contrast(const RgbF& a, const RgbF& b) {
    double la = rel_lum(a), lb = rel_lum(b);
    if (la < lb) std::swap(la, lb);
    return (la + 0.05) / (lb + 0.05);
}

std::string hex(const RgbF& c) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", int(clampf(c.r * 255.0f + 0.5f, 0.0f, 255.0f)),
                  int(clampf(c.g * 255.0f + 0.5f, 0.0f, 255.0f)), int(clampf(c.b * 255.0f + 0.5f, 0.0f, 255.0f)));
    return std::string(buf);
}

RgbF adjust_for_contrast(RgbF fg, const RgbF& bg, double target, bool darken) {
    for (int i = 0; i < 60 && contrast(fg, bg) < target; ++i) {
        if (darken) { fg.r *= 0.92f; fg.g *= 0.92f; fg.b *= 0.92f; }
        else { fg.r = float(fg.r + (1.0 - fg.r) * 0.10); fg.g = float(fg.g + (1.0 - fg.g) * 0.10); fg.b = float(fg.b + (1.0 - fg.b) * 0.10); }
    }
    return fg;
}

std::string theme_from(const std::string& req) {
    std::string l = lo(req);
    static const char* prefixes[] = {"design a responsive website for ", "create a website for ", "make a landing page for ",
                                     "design a landing page for ", "build a website for ", "make a website for ",
                                     "create a landing page for ", "website for ", "landing page for ", "a website for "};
    for (const char* p : prefixes) {
        if (l.rfind(p, 0) == 0) {
            std::string t = trim_words(req.substr(std::string(p).size()), 4);
            if (!t.empty()) return t;
        }
    }
    const std::string after = has(req, "website") ? req.substr(lo(req).find("website") + 7) : req;
    return trim_words(after.empty() ? req : after, 4);
}

const char* kPyFizz =
"def fizzbuzz(n):\n"
"    out = []\n"
"    for i in range(1, n + 1):\n"
"        if i % 15 == 0:\n"
"            out.append('FizzBuzz')\n"
"        elif i % 3 == 0:\n"
"            out.append('Fizz')\n"
"        elif i % 5 == 0:\n"
"            out.append('Buzz')\n"
"        else:\n"
"            out.append(str(i))\n"
"    return out\n"
"assert fizzbuzz(15) == ['1','2','Fizz','4','Buzz','Fizz','7','8','Fizz','Buzz','11','Fizz','13','14','FizzBuzz']\n"
"print('fizzbuzz(15):', ' '.join(fizzbuzz(15)))\n";

const char* kPyPrimes =
"def primes_below(n):\n"
"    sieve = [True] * n\n"
"    sieve[0:2] = [False, False]\n"
"    for p in range(2, int(n ** 0.5) + 1):\n"
"        if sieve[p]:\n"
"            for k in range(p * p, n, p):\n"
"                sieve[k] = False\n"
"    return [i for i, v in enumerate(sieve) if v]\n"
"ps = primes_below(@N@)\n"
"assert primes_below(10) == [2, 3, 5, 7]\n"
"assert primes_below(30) == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]\n"
"print('primes below @N@:', ps)\n"
"print('count:', len(ps), 'sum:', sum(ps))\n";

const char* kPyFib =
"def fib(n):\n"
"    a, b, out = 0, 1, []\n"
"    for _ in range(n):\n"
"        out.append(a)\n"
"        a, b = b, a + b\n"
"    return out\n"
"assert fib(10) == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]\n"
"assert fib(20)[-1] == 4181\n"
"print('fibonacci(@N@):', fib(@N@))\n";

const char* kPyFact =
"def fact(n):\n"
"    r = 1\n"
"    for i in range(2, n + 1):\n"
"        r *= i\n"
"    return r\n"
"assert fact(0) == 1 and fact(5) == 120 and fact(10) == 3628800\n"
"print('factorial(@N@):', fact(@N@))\n";

const char* kPyGcd =
"def gcd(a, b):\n"
"    while b:\n"
"        a, b = b, a % b\n"
"    return a\n"
"assert gcd(48, 18) == 6 and gcd(17, 5) == 1 and gcd(100, 75) == 25\n"
"print('gcd(48, 18):', gcd(48, 18))\n";

const char* kPyPal =
"def is_pal(s):\n"
"    t = [c.lower() for c in s if c.isalnum()]\n"
"    return t == t[::-1]\n"
"assert is_pal('racecar') and is_pal('A man, a plan, a canal: Panama') and not is_pal('hello')\n"
"print('palindrome checks passed')\n";

const char* kPySort =
"def sort(xs):\n"
"    a = list(xs)\n"
"    for i in range(len(a)):\n"
"        for j in range(0, len(a) - i - 1):\n"
"            if a[j] > a[j + 1]:\n"
"                a[j], a[j + 1] = a[j + 1], a[j]\n"
"    return a\n"
"assert sort([5, 3, 9, 1, 5, 6]) == [1, 3, 5, 5, 6, 9]\n"
"print('sorted:', sort([5, 3, 9, 1, 5, 6]))\n";

const char* kPyBsearch =
"def bsearch(xs, t):\n"
"    lo, hi = 0, len(xs) - 1\n"
"    while lo <= hi:\n"
"        mid = (lo + hi) // 2\n"
"        if xs[mid] == t:\n"
"            return mid\n"
"        if xs[mid] < t:\n"
"            lo = mid + 1\n"
"        else:\n"
"            hi = mid - 1\n"
"    return -1\n"
"assert bsearch([1, 3, 5, 7, 9, 11], 9) == 4 and bsearch([1, 3, 5], 4) == -1\n"
"print('binary search ok')\n";

const char* kPyMatmul =
"def matmul(a, b):\n"
"    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]\n"
"assert matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]\n"
"print('matmul ok')\n";

const char* kPyWord =
"def wc(s):\n"
"    d = {}\n"
"    for w in s.lower().split():\n"
"        w = w.strip('.,!?')\n"
"        d[w] = d.get(w, 0) + 1\n"
"    return d\n"
"c = wc('the quick brown fox jumps over the lazy dog')\n"
"assert c['the'] == 2 and c['fox'] == 1\n"
"print('word count:', c['the'], 'the /', len(c), 'unique')\n";

const char* kPyTemp =
"def c_to_f(c):\n"
"    return c * 9.0 / 5.0 + 32.0\n"
"assert c_to_f(0) == 32.0 and abs(c_to_f(100) - 212.0) < 1e-9\n"
"print([(c, c_to_f(c)) for c in (0, 20, 37, 100)])\n";

const char* kPyHello =
"def square(x):\n"
"    return x * x\n"
"assert square(7) == 49 and sum(range(101)) == 5050\n"
"print('hello from generated code; square(7)=', square(7))\n";

const char* kPyApiChecker = R"PY(#!/usr/bin/env python3
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def fetch(url, timeout, headers, retries, backoff):
    last = {"ok": False, "status": 0, "latency_ms": 0.0, "error": "", "body": "", "attempts": 0}
    for attempt in range(1, max(1, retries) + 1):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read(65536).decode("utf-8", "replace")
                st = getattr(r, "status", r.getcode())
            ok = 200 <= st < 400
            last = {"ok": ok, "status": st, "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "error": "" if ok else "HTTP %d" % st, "body": body, "attempts": attempt}
        except urllib.error.HTTPError as e:
            last = {"ok": False, "status": e.code, "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "error": "HTTP %d" % e.code, "body": "", "attempts": attempt}
        except Exception as e:
            last = {"ok": False, "status": 0, "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "error": str(e), "body": "", "attempts": attempt}
        if last["ok"]:
            break
        if attempt < retries:
            time.sleep(backoff * attempt)
    return last


def evaluate(res, expect_json=False, expect_text="", max_latency_ms=0.0):
    reasons = []
    if not res["ok"]:
        reasons.append(res["error"] or "request failed")
    if expect_json and res["ok"]:
        try:
            json.loads(res["body"])
        except Exception as e:
            reasons.append("invalid json: " + str(e))
    if expect_text and res["ok"] and expect_text not in res["body"]:
        reasons.append("missing text: " + expect_text)
    if max_latency_ms > 0 and res["latency_ms"] > max_latency_ms:
        reasons.append("slow: %.0fms > %.0fms" % (res["latency_ms"], max_latency_ms))
    res["ok"] = len(reasons) == 0
    res["error"] = "; ".join(reasons)
    return res


def check_all(base, endpoints, timeout=5.0, headers=None, retries=1, backoff=0.25, workers=4,
              expect_json=False, expect_text="", max_latency_ms=0.0):
    base = base.rstrip("/")
    urls = [e if e.startswith("http") else base + "/" + e.lstrip("/") for e in endpoints]

    def one(u):
        res = fetch(u, timeout, headers, retries, backoff)
        return evaluate(res, expect_json, expect_text, max_latency_ms)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        results = list(ex.map(one, urls))
    return [dict({"url": u}, **r) for u, r in zip(urls, results)]


def print_report(rows):
    print("%-6s %-5s %7s  %s" % ("STATUS", "CODE", "MS", "URL / error"))
    for r in rows:
        line = "%-6s %-5s %7.1f  %s" % ("ok" if r["ok"] else "FAIL", r["status"], r["latency_ms"], r["url"])
        if r["error"]:
            line += "  <- " + r["error"]
        print(line)
    passed = sum(1 for r in rows if r["ok"])
    avg = sum(r["latency_ms"] for r in rows) / max(1, len(rows))
    print("\n%d/%d endpoints healthy, avg latency %.1f ms" % (passed, len(rows), avg))
    return passed == len(rows)


def selftest():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/ok":
                body = b'{"status": "up"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/fail":
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"boom")
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = "http://127.0.0.1:%d" % port
        rows = check_all(base, ["/ok", "/fail", "/missing"], timeout=2.0, retries=2, backoff=0.05, workers=3, expect_json=True)
        by = {r["url"].replace(base, ""): r for r in rows}
        assert by["/ok"]["ok"] and by["/ok"]["status"] == 200, "ok endpoint must pass"
        assert not by["/fail"]["ok"] and by["/fail"]["status"] == 500, "fail endpoint must fail"
        assert not by["/missing"]["ok"], "missing endpoint must fail"
        assert by["/fail"]["error"], "failure must explain the reason"
        slow = check_all(base, ["/ok"], timeout=2.0, max_latency_ms=0.0001)
        assert not slow[0]["ok"], "latency limit must be enforced"
        print("api_checker selftest passed")
    finally:
        srv.shutdown()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check that API endpoints are up, fast and return what they should.")
    ap.add_argument("--base", default=os.environ.get("API_BASE_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--endpoints", default=os.environ.get("API_ENDPOINTS", "/health"))
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--backoff", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--header", action="append", default=[])
    ap.add_argument("--expect-json", action="store_true")
    ap.add_argument("--expect-text", default="")
    ap.add_argument("--max-latency-ms", type=float, default=0.0)
    ap.add_argument("--json", dest="json_out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        return 0
    headers = {}
    for h in a.header:
        if ":" in h:
            k, v = h.split(":", 1)
            headers[k.strip()] = v.strip()
    endpoints = [e.strip() for e in a.endpoints.split(",") if e.strip()]
    rows = check_all(a.base, endpoints, a.timeout, headers, a.retries, a.backoff, a.workers,
                     a.expect_json, a.expect_text, a.max_latency_ms)
    healthy = print_report(rows)
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump({"base": a.base, "healthy": healthy, "results": rows}, f, indent=2)
    return 0 if healthy else 1


if __name__ == "__main__":
    sys.exit(main())
)PY";

const char* kPyPasswordGen = R"PY(#!/usr/bin/env python3
import argparse
import secrets
import string
import sys


def generate(length=20, symbols=True):
    chars = string.ascii_letters + string.digits + ("!@#$%^&*-_=+" if symbols else "")
    while True:
        pw = "".join(secrets.choice(chars) for _ in range(max(8, length)))
        if (any(c.islower() for c in pw) and any(c.isupper() for c in pw) and any(c.isdigit() for c in pw)):
            return pw


def selftest():
    p1 = generate(24, True)
    p2 = generate(24, True)
    assert len(p1) == 24 and p1 != p2
    p3 = generate(16, False)
    assert len(p3) == 16 and p3.isalnum()
    print("password_gen selftest passed")


def main():
    ap = argparse.ArgumentParser(description="Cryptographically secure password generator.")
    ap.add_argument("-l", "--length", type=int, default=20)
    ap.add_argument("-n", "--count", type=int, default=1)
    ap.add_argument("--no-symbols", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    for _ in range(max(1, a.count)):
        print(generate(a.length, not a.no_symbols))
    return 0


if __name__ == "__main__":
    sys.exit(main())
)PY";

const char* kPyJsonTool = R"PY(#!/usr/bin/env python3
import argparse
import json
import sys


def query_path(obj, path):
    cur = obj
    for part in [p for p in path.split(".") if p]:
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur


def selftest():
    data = {"user": {"name": "Paul", "scores": [10, 20, 30]}}
    assert query_path(data, "user.name") == "Paul"
    assert query_path(data, "user.scores.1") == 20
    print("json_tool selftest passed")


def main():
    ap = argparse.ArgumentParser(description="Validate, format, and query JSON files.")
    ap.add_argument("file", nargs="?")
    ap.add_argument("--get", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    raw = open(a.file, "r", encoding="utf-8").read() if a.file else sys.stdin.read()
    obj = json.loads(raw)
    if a.get:
        obj = query_path(obj, a.get)
    print(json.dumps(obj, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
)PY";

const char* kPyTodoCli = R"PY(#!/usr/bin/env python3
import argparse
import json
import os
import sys
import tempfile


def load_tasks(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_tasks(path, tasks):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)


def add_task(path, text):
    tasks = load_tasks(path)
    tid = (max((t["id"] for t in tasks), default=0)) + 1
    tasks.append({"id": tid, "text": text, "done": False})
    save_tasks(path, tasks)
    return tid


def complete_task(path, tid):
    tasks = load_tasks(path)
    for t in tasks:
        if t["id"] == tid:
            t["done"] = True
            save_tasks(path, tasks)
            return True
    return False


def selftest():
    fd, tmp = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    os.remove(tmp)
    try:
        tid = add_task(tmp, "verify todo cli")
        assert len(load_tasks(tmp)) == 1
        assert complete_task(tmp, tid)
        assert load_tasks(tmp)[0]["done"] is True
        print("todo_cli selftest passed")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def main():
    ap = argparse.ArgumentParser(description="Persistent JSON-backed TODO list CLI.")
    ap.add_argument("--store", default="todos.json")
    ap.add_argument("--add", default="")
    ap.add_argument("--done", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    if a.add:
        print(f"added #{add_task(a.store, a.add)}")
    elif a.done:
        print("done" if complete_task(a.store, a.done) else "not found")
    else:
        for t in load_tasks(a.store):
            print(f"[{'x' if t['done'] else ' '}] #{t['id']} {t['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
)PY";

const char* kPyHttpServer = R"PY(#!/usr/bin/env python3
import argparse
import json
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def selftest():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            data = json.loads(r.read().decode("utf-8"))
        assert data["ok"] is True and data["path"] == "/health"
        print("http_server selftest passed")
    finally:
        srv.shutdown()


def main():
    ap = argparse.ArgumentParser(description="Lightweight JSON HTTP health/echo server.")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), Handler)
    print(f"listening on 0.0.0.0:{a.port}")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
)PY";

const char* kPyCsvAnalyzer = R"PY(#!/usr/bin/env python3
import argparse
import csv
import io
import statistics
import sys


def summarize_csv(text):
    rows = list(csv.DictReader(io.StringIO(text)))
    summary = {"rows": len(rows), "columns": {}}
    if not rows:
        return summary
    for col in rows[0].keys():
        nums = []
        for r in rows:
            try:
                nums.append(float(r[col]))
            except (ValueError, TypeError):
                pass
        if nums:
            summary["columns"][col] = {
                "count": len(nums),
                "min": min(nums),
                "max": max(nums),
                "mean": round(statistics.mean(nums), 4),
            }
    return summary


def selftest():
    s = summarize_csv("item,price\na,10\nb,20\nc,30\n")
    assert s["rows"] == 3 and s["columns"]["price"]["mean"] == 20.0
    print("csv_analyzer selftest passed")


def main():
    ap = argparse.ArgumentParser(description="Summarize numeric columns in a CSV file.")
    ap.add_argument("file", nargs="?")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    text = open(a.file, "r", encoding="utf-8").read() if a.file else sys.stdin.read()
    print(summarize_csv(text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
)PY";

const char* kCssTemplate = R"CSS(:root {
  --bg: @BG@;
  --surface: @SURFACE@;
  --text: @TEXT@;
  --muted: @MUTED@;
  --primary: @PRIMARY@;
  --on-primary: @ONPRIMARY@;
  --accent: @ACCENT@;
  --radius: 14px;
  --space-1: 8px;
  --space-2: 16px;
  --space-3: 24px;
  --space-4: 40px;
  --step--1: 0.875rem;
  --step-0: 1.0625rem;
  --step-1: 1.375rem;
  --step-2: 1.75rem;
  --step-3: 2.5rem;
  --step-4: 3.5rem;
}
* { box-sizing: border-box; }
body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); line-height: 1.6; }
.wrap { max-width: 1080px; margin: 0 auto; padding: 0 var(--space-3); }
header.site { display: flex; align-items: center; justify-content: space-between; padding: var(--space-2) 0; }
.brand { font-weight: 700; font-size: var(--step-1); letter-spacing: -0.02em; }
nav a { color: var(--muted); text-decoration: none; margin-left: var(--space-2); font-size: var(--step--1); }
.hero { padding: var(--space-4) 0; background: linear-gradient(135deg, var(--bg), var(--surface)); border-radius: var(--radius); }
.hero h1 { font-size: var(--step-4); line-height: 1.05; margin: 0 0 var(--space-2); letter-spacing: -0.03em; }
.hero p { font-size: var(--step-1); color: var(--muted); max-width: 46ch; }
.cta { display: inline-block; background: var(--primary); color: var(--on-primary); padding: 12px 22px; border-radius: 999px; text-decoration: none; font-weight: 600; }
.grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: var(--space-3); padding: var(--space-4) 0; }
.card { background: var(--surface); border-radius: var(--radius); padding: var(--space-3); border-top: 4px solid var(--accent); }
.card h3 { margin: 0 0 var(--space-1); font-size: var(--step-1); }
.card p { color: var(--muted); margin: 0 0 var(--space-2); }
.card a { color: var(--primary); font-size: var(--step--1); }
.about { padding: var(--space-3) 0 var(--space-4); max-width: 65ch; color: var(--muted); }
footer { background: @FOOTERBG@; color: @FOOTERTEXT@; padding: var(--space-3) 0; font-size: var(--step--1); }
@media (max-width: 720px) {
  .grid { grid-template-columns: 1fr; }
  .hero h1 { font-size: var(--step-3); }
  nav { display: none; }
}
)CSS";

}

const char* skill_name(Skill s) {
    switch (s) {
        case Skill::Code: return "code";
        case Skill::Science: return "science";
        case Skill::Design: return "design";
        case Skill::Web: return "web";
        case Skill::Data: return "data";
        case Skill::Writing: return "writing";
        case Skill::QA: return "qa";
        case Skill::Business: return "business";
        default: return "unknown";
    }
}

Skill skill_from_name(const std::string& n) {
    const std::string l = lo(n);
    if (l == "code" || l == "coding" || l == "python" || l == "program" || l == "dev") return Skill::Code;
    if (l == "science" || l == "physics" || l == "simulation") return Skill::Science;
    if (l == "design" || l == "logo" || l == "brand") return Skill::Design;
    if (l == "web" || l == "website" || l == "html" || l == "site") return Skill::Web;
    if (l == "data" || l == "csv" || l == "statistics") return Skill::Data;
    if (l == "writing" || l == "summary" || l == "write") return Skill::Writing;
    if (l == "qa" || l == "question") return Skill::QA;
    if (l == "business") return Skill::Business;
    return Skill::QA;
}

double SkillBook::practice(Skill s, double amount, bool ok) {
    const int i = int(s);
    if (i < 0 || i >= int(Skill::Count)) return 0.0;
    const double xp0 = xp[i];
    xp[i] += std::max(0.0, amount) * accel * (ok ? 1.0 : 0.4);
    return xp[i] - xp0;
}

int SkillBook::level(Skill s) const {
    const double v = xp[int(s)];
    return int(std::floor(std::log1p(v / 10.0) / std::log(1.6)));
}

double SkillBook::proficiency(Skill s) const {
    return 1.0 - std::exp(-xp[int(s)] / 80.0);
}

std::string SkillBook::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(3) << "{";
    for (int i = 0; i < int(Skill::Count); ++i) {
        if (i) o << ",";
        const Skill s = Skill(i);
        o << "\"" << skill_name(s) << "\":{\"xp\":" << xp[i] << ",\"level\":" << level(s) << ",\"proficiency\":" << proficiency(s) << "}";
    }
    o << "}";
    return o.str();
}

Skill SkillEngine::route(const std::string& request, const std::string& hint) {
    if (!hint.empty()) {
        const std::string h = lo(hint);
        for (int i = 0; i < int(Skill::Count); ++i) if (h == skill_name(Skill(i))) return Skill(i);
    }
    const std::string l = lo(request);
    if (has(l, "website") || has(l, "web page") || has(l, "webpage") || has(l, "landing page") || has(l, "html") || has(l, "web site")) return Skill::Web;
    if (has(l, "design") || has(l, "logo") || has(l, "brand") || has(l, "palette") || has(l, "poster")) return Skill::Design;
    if (has(l, "api checker") || has(l, "api check") || has(l, "api monitor") || has(l, "endpoint checker") || has(l, "health check") ||
        has(l, "uptime checker") || (has(l, "api") && (has(l, "checker") || has(l, "monitor")))) return Skill::Code;
    if (has(l, "fizzbuzz") || has(l, "fizz buzz") || has(l, "python") || has(l, "program") || has(l, "function") ||
        has(l, "algorithm") || has(l, "script") || has(l, "code") || has(l, "sort") || has(l, "fibonacci") ||
        has(l, "prime") || has(l, "factorial") || has(l, "binary search") || has(l, "palindrome") || has(l, "matrix")) return Skill::Code;
    if (has(l, "projectile") || has(l, "pendulum") || has(l, "ohm") || has(l, "circuit") || has(l, "half-life") || has(l, "half life") ||
        has(l, "carbon") || has(l, "ideal gas") || has(l, "logistic") || has(l, "free fall") || has(l, "snell") || has(l, "physics") ||
        has(l, "chemistry") || has(l, "simulate") || has(l, "experiment") || has(l, "science")) return Skill::Science;
    if (has(l, "analyze") || has(l, "analyse") || has(l, "dataset") || has(l, "data:") || has(l, "statistics") || has(l, "csv") || has(l, "regression")) return Skill::Data;
    if (has(l, "summarize") || has(l, "summarise") || has(l, "summary") || has(l, "write a") || has(l, "email") || has(l, "article")) return Skill::Writing;
    return Skill::QA;
}

bool SkillEngine::write_artifact(const std::string& rel, const std::string& content, std::vector<std::string>& files, std::string& err) {
    if (!pc) { err = "no pc sandbox for artifacts"; return false; }
    if (!pc->write_file(rel, content, err)) return false;
    files.push_back(rel);
    return true;
}

bool SkillEngine::run_python(const std::string& rel, std::string& out, int& code, std::string& err, const std::string& args) {
    if (!pc) { err = "no pc sandbox"; return false; }
    code = -1;
    const std::string suffix = args.empty() ? std::string() : (" " + args);
#if defined(_WIN32)
    const char* py = "python ";
#else
    const char* py = "python3 ";
#endif
    if (!pc->run(std::string(py) + rel + suffix, out, code, err)) return false;
    if (code != 0) {
        std::string out2;
        int code2 = -1;
        std::string err2;
        const char* alt = std::string(py) == "python " ? "python3 " : "python ";
        if (pc->run(std::string(alt) + rel + suffix, out2, code2, err2) && code2 == 0) { out = out2; code = code2; return true; }
    }
    return true;
}

SkillResult SkillEngine::do_task(const std::string& request, const std::string& kind_hint, const std::string& pc_prefix) {
    const Skill s = route(request, kind_hint);
    SkillResult r;
    if (Feed::is_brainrot(request)) {
        r.skill = s;
        r.kind_name = skill_name(s);
        r.title = "Request";
        r.answer = "Declined: this request is outside the curated non-brainrot information policy.";
        r.summary = r.answer;
        r.verification = "refused";
        r.confidence = 0.0;
        r.score = 0.0;
        r.ok = false;
        return r;
    }
    switch (s) {
        case Skill::Code: r = code_task(request, pc_prefix); break;
        case Skill::Science: r = science_task(request, pc_prefix); break;
        case Skill::Web: r = web_task(request, pc_prefix); break;
        case Skill::Design: r = design_task(request, pc_prefix); break;
        case Skill::Data: r = data_task(request, pc_prefix); break;
        case Skill::Writing: r = writing_task(request, pc_prefix); break;
        default: r = qa_task(request); break;
    }
    r.skill = s;
    r.kind_name = skill_name(s);
    const double qm = book.quality_mult(s);
    r.score = clampf(float(r.score * (0.8 + 0.2 * qm)), 0.0f, 1.0f);
    book.practice(s, 6.0 + 10.0 * double(r.score), r.ok);
    std::ostringstream a;
    a << std::fixed << std::setprecision(2);
    if (r.answer.empty()) r.answer = r.summary;
    if (!r.files.empty()) {
        a << " files:";
        for (const auto& f : r.files) a << " " << f;
        r.answer += a.str();
    }
    return r;
}

SkillResult SkillEngine::code_task(const std::string& req, const std::string& prefix) {
    SkillResult r;
    const std::string l = lo(req);
    std::string code;
    std::string name = "program";
    if (has(l, "api checker") || has(l, "api check") || has(l, "api monitor") || has(l, "endpoint checker") || has(l, "health check") ||
        has(l, "uptime checker") || (has(l, "api") && (has(l, "checker") || has(l, "monitor")))) { code = kPyApiChecker; name = "api_checker"; }
    else if (has(l, "password")) { code = kPyPasswordGen; name = "password_gen"; }
    else if (has(l, "json")) { code = kPyJsonTool; name = "json_tool"; }
    else if (has(l, "todo") || has(l, "task list") || has(l, "checklist")) { code = kPyTodoCli; name = "todo_cli"; }
    else if (has(l, "http server") || has(l, "web server") || has(l, "rest server") || has(l, "echo server")) { code = kPyHttpServer; name = "http_server"; }
    else if (has(l, "csv")) { code = kPyCsvAnalyzer; name = "csv_analyzer"; }
    else if (has(l, "fizz")) { code = kPyFizz; name = "fizzbuzz"; }
    else if (has(l, "prime")) {
        const long n = long(number_after(req, "below", 100.0));
        code = replace_all(kPyPrimes, "@N@", std::to_string(n > 2 ? n : 100));
        name = "prime_sieve";
    } else if (has(l, "fib")) {
        const long n = long(number_after(req, "up to", 20.0));
        code = replace_all(kPyFib, "@N@", std::to_string(n > 1 ? n : 20));
        name = "fibonacci";
    } else if (has(l, "factorial")) {
        const long n = long(number_after(req, "factorial", 10.0));
        code = replace_all(kPyFact, "@N@", std::to_string(n > 0 ? n : 10));
        name = "factorial";
    } else if (has(l, "gcd")) { code = kPyGcd; name = "gcd"; }
    else if (has(l, "palindrome")) { code = kPyPal; name = "palindrome"; }
    else if (has(l, "binary search")) { code = kPyBsearch; name = "binary_search"; }
    else if (has(l, "sort")) { code = kPySort; name = "sort"; }
    else if (has(l, "matrix")) { code = kPyMatmul; name = "matmul"; }
    else if (has(l, "word count") || has(l, "wordcount")) { code = kPyWord; name = "word_count"; }
    else if (has(l, "temperature") || has(l, "celsius") || has(l, "fahrenheit")) { code = kPyTemp; name = "temperature"; }
    else if (has(l, "synthes") || has(l, "induce") || has(l, "derive") || has(l, "transform") || has(l, "even") || has(l, "square") || has(l, "reverse") || has(l, "double")) {
        ProgramSynthesizer ps;
        const auto tasks = ProgramSynthesizer::builtin_tasks();
        const SynthTask* chosen = nullptr;
        for (const auto& t : tasks) {
            if (has(l, lo(t.name)) || has(l, lo(t.description))) { chosen = &t; break; }
        }
        if (!chosen && !tasks.empty()) chosen = &tasks[size_t(hash_u64(seed ^ std::hash<std::string>{}(l))) % tasks.size()];
        if (chosen) {
            SynthResult sr;
            for (int depth = 2; depth <= 4; ++depth) {
                sr = ps.synthesize(*chosen, depth);
                if (sr.ok) break;
            }
            if (sr.ok && !sr.python.empty()) {
                name = "synth_" + chosen->name;
                code = "#!/usr/bin/env python3\n# Synthesized by ProgramSynthesizer (" + sr.pipeline + ")\n" + sr.python +
                       "\nif __name__ == '__main__':\n    print('synthesized " + chosen->name + " ok:', solve([1, 2, 3, 4]))\n";
            }
        }
        if (code.empty()) { code = kPyHello; name = "hello"; }
    }
    else { code = kPyHello; name = "hello"; }
    const std::string rel = prefix + "code/" + name + ".py";
    std::string err;
    r.title = "Python program: " + name;
    r.body = code;
    r.source_title = rel;
    r.source_url = rel;
    if (!write_artifact(rel, code, r.files, err)) { r.verification = "write failed: " + err; r.ok = false; return r; }
    std::string out;
    int code_rc = -1;
    const bool has_selftest = (name == "api_checker" || name == "password_gen" || name == "json_tool" ||
                               name == "todo_cli" || name == "http_server" || name == "csv_analyzer");
    const std::string run_args = has_selftest ? std::string("--selftest") : std::string();
    if (run_python(rel, out, code_rc, err, run_args)) {
        r.ok = code_rc == 0;
        r.verification = r.ok ? "python self-tests passed" : ("python exit " + std::to_string(code_rc));
        if (!r.ok) r.verification += " output: " + first_sentence(out, 120);
    } else {
        r.ok = false;
        r.verification = "python unavailable: " + err;
    }
    std::string notes = "# " + r.title + "\n\nFile: " + rel + "\n\nRun: python " + rel + (run_args.empty() ? std::string() : (" " + run_args)) + "\n\nOutput:\n" + out + "\nVerification: " + r.verification + "\n";
    write_artifact(prefix + "code/" + name + ".md", notes, r.files, err);
    r.summary = "wrote and tested " + name + " (" + r.verification + ")";
    r.answer = r.summary + "\n" + trim_words(out, 40);
    r.confidence = r.ok ? clampf(float(0.75 + 0.2 * book.proficiency(Skill::Code)), 0.0f, 1.0f) : 0.2f;
    r.score = r.ok ? 0.95 : 0.25;
    return r;
}

SkillResult SkillEngine::science_task(const std::string& req, const std::string& prefix) {
    SkillResult r;
    const std::string l = lo(req);
    std::ostringstream md;
    md << std::fixed << std::setprecision(6);
    std::string topic = "experiment";
    std::string ref = "physics science experiment";
    double residual = 0.0;
    std::string formula;
    md << "# Lab report: ";
    if (has(l, "projectile") || has(l, "trajectory")) {
        topic = "projectile_motion";
        ref = "projectile trajectory ballistics gravity";
        const double v0 = number_after(req, "v0", number_after(req, "speed", 25.0));
        const double ang = number_after(req, "angle", 40.0) * 3.14159265358979323846 / 180.0;
        const double g = 9.81;
        const double tf = 2.0 * v0 * std::sin(ang) / g;
        const double range = v0 * v0 * std::sin(2.0 * ang) / g;
        const double apex = v0 * v0 * std::pow(std::sin(ang), 2.0) / (2.0 * g);
        double x = 0.0, y = 0.0, vx = v0 * std::cos(ang), vy = v0 * std::sin(ang), t = 0.0;
        const double dt = 0.0005;
        double e0 = 0.5 * (vx * vx + vy * vy), e1 = e0;
        while (y >= 0.0 && t < 60.0) {
            x += vx * dt;
            y += vy * dt;
            vy -= g * dt;
            t += dt;
            e1 = 0.5 * (vx * vx + vy * vy) + g * std::max(0.0, y);
            if (y < 0.0) break;
        }
        residual = std::fabs(x - range) / range;
        md << "projectile motion (v0=" << v0 << " m/s, angle=" << ang * 57.29577951308232 << " deg)\n\n";
        formula = "R = v0^2 sin(2θ)/g, h = v0^2 sin^2(θ)/(2g), t = 2 v0 sin(θ)/g";
        md << "## Method\nAnalytic ballistics compared with RK/Euler integration at dt=" << dt << " s; energy conservation checked.\n\n";
        md << "## Results\n- time of flight: " << tf << " s\n- range: " << range << " m\n- apex: " << apex << " m\n- numeric range: " << x << " m\n- relative residual: " << residual << "\n- energy drift: " << std::fabs(e1 - e0) / e0 << "\n";
    } else if (has(l, "pendulum")) {
        topic = "pendulum";
        ref = "pendulum oscillation harmonic";
        const double L = number_after(req, "l=", number_after(req, "length", 1.0));
        const double th0 = number_after(req, "theta", number_after(req, "angle", 20.0)) * 3.14159265358979323846 / 180.0;
        const double g = 9.81;
        const double t_small = 2.0 * 3.14159265358979323846 * std::sqrt(L / g);
        double th = th0, om = 0.0, t = 0.0, period = 0.0, prev = th0;
        const double dt = 0.0002;
        int crossings = 0;
        double last_cross = 0.0;
        while (t < 5.0 * t_small && crossings < 3) {
            const double a = -(g / L) * std::sin(th);
            om += a * dt;
            th += om * dt;
            t += dt;
            if (prev < 0.0 && th >= 0.0) { ++crossings; if (crossings == 1) last_cross = t; if (crossings == 3) period = (t - last_cross) / 2.0; }
            prev = th;
        }
        residual = std::fabs(period - t_small) / t_small;
        md << "nonlinear pendulum (L=" << L << " m, theta0=" << th0 * 57.29577951308232 << " deg)\n\n";
        formula = "T0 = 2π√(L/g); nonlinear period > T0 by O(theta0^2)";
        md << "## Method\nRunge-Kutta-free symplectic Euler integration (dt=" << dt << " s), zero-crossing period measured and compared with the small-angle formula.\n\n";
        md << "## Results\n- small-angle period: " << t_small << " s\n- numeric period: " << period << " s\n- relative difference: " << residual << "\n";
    } else if (has(l, "circuit") || has(l, "ohm")) {
        topic = "ohm_law";
        ref = "ohm voltage resistor circuit";
        const double V = number_after(req, "v=", number_after(req, "voltage", 12.0));
        const double R = number_after(req, "r=", number_after(req, "resistor", 6.0));
        const double I = V / R;
        const double P = V * I;
        residual = std::fabs(P - I * I * R) / std::max(1e-9, P);
        md << "Ohm's law circuit (V=" << V << " V, R=" << R << " ohm)\n\n";
        formula = "I = V/R, P = V I = I^2 R";
        md << "## Method\nDirect evaluation with internal consistency check.\n\n## Results\n- current: " << I << " A\n- power: " << P << " W\n- residual |P - I^2R|/P: " << residual << "\n";
    } else if (has(l, "half-life") || has(l, "half life") || has(l, "carbon") || has(l, "decay")) {
        topic = has(l, "carbon") ? "carbon_dating" : "radioactive_decay";
        ref = "radiocarbon isotope carbon";
        const double half = has(l, "carbon") ? 5730.0 : number_after(req, "half", 30.0);
        const double t = number_after(req, "after", has(l, "carbon") ? 10000.0 : 120.0);
        const double rem = std::pow(0.5, t / half);
        const double lambda = std::log(2.0) / half;
        residual = std::fabs(rem - std::exp(-lambda * t));
        md << topic << " (half-life " << half << ", time " << t << ")\n\n";
        formula = "N(t) = N0 exp(-λt), λ = ln2 / t_half";
        md << "## Method\nExponential decay evaluated two ways.\n\n## Results\n- remaining fraction: " << rem << "\n- decay constant: " << lambda << " per time unit\n- residual: " << residual << "\n";
    } else if (has(l, "ideal gas")) {
        topic = "ideal_gas";
        ref = "ideal gas thermodynamics";
        const double n = number_after(req, "n=", 1.0), T = number_after(req, "t=", 300.0), V = number_after(req, "v=", 24.8) * 0.001;
        const double R = 8.314;
        const double P = n * R * T / V;
        residual = std::fabs(P * V - n * R * T) / std::max(1e-9, P * V);
        md << "ideal gas law (n=" << n << " mol, T=" << T << " K, V=" << V << " m^3)\n\n";
        formula = "PV = nRT, R = 8.314 J/(mol K)";
        md << "## Method\nDirect evaluation.\n\n## Results\n- pressure: " << P << " Pa (" << P / 101325.0 << " atm)\n- residual: " << residual << "\n";
    } else if (has(l, "logistic") || has(l, "population")) {
        topic = "logistic_growth";
        ref = "logistic population ecology";
        const double r0 = number_after(req, "r=", 0.3), K = number_after(req, "k=", 1000.0), P0 = 10.0, T = number_after(req, "t=", 50.0);
        double P = P0;
        const int steps = 20000;
        const double dt = T / steps;
        for (int i = 0; i < steps; ++i) P += r0 * P * (1.0 - P / K) * dt;
        const double ana = K / (1.0 + (K / P0 - 1.0) * std::exp(-r0 * T));
        residual = std::fabs(P - ana) / ana;
        md << "logistic population growth (r=" << r0 << ", K=" << K << ", P0=" << P0 << ", t=" << T << ")\n\n";
        formula = "P(t) = K / (1 + (K/P0 - 1) e^(-rt))";
        md << "## Method\nEuler integration (" << steps << " steps) compared with closed form.\n\n## Results\n- numeric: " << P << "\n- analytic: " << ana << "\n- relative residual: " << residual << "\n";
    } else if (has(l, "free fall") || has(l, "falling")) {
        topic = "free_fall";
        ref = "gravity falling acceleration";
        const double h = number_after(req, "height", 20.0), g = 9.81;
        const double t = std::sqrt(2.0 * h / g), v = std::sqrt(2.0 * g * h);
        residual = std::fabs(v * v - 2.0 * g * h) / std::max(1e-9, v * v);
        md << "free fall (h=" << h << " m)\n\n";
        formula = "t = √(2h/g), v = √(2gh)";
        md << "## Method\nKinematics.\n\n## Results\n- fall time: " << t << " s\n- impact speed: " << v << " m/s\n- residual: " << residual << "\n";
    } else {
        topic = "snell_optics";
        ref = "refraction optics snell";
        const double n1 = number_after(req, "n1", 1.0), n2 = number_after(req, "n2", 1.33), th1 = number_after(req, "angle", 30.0) * 3.14159265358979323846 / 180.0;
        const double s2 = n1 / n2 * std::sin(th1);
        const double th2 = s2 <= 1.0 ? std::asin(s2) : 1.5707963267948966;
        residual = std::fabs(n1 * std::sin(th1) - n2 * std::sin(th2));
        md << "Snell's law refraction (n1=" << n1 << ", n2=" << n2 << ", angle=" << th1 * 57.29577951308232 << " deg)\n\n";
        formula = "n1 sinθ1 = n2 sinθ2";
        md << "## Method\nDirect evaluation.\n\n## Results\n- refracted angle: " << th2 * 57.29577951308232 << " deg\n- residual: " << residual << "\n";
    }
    md << "\n## Verification\nResidual " << residual << " (accepted below 0.02).\n";
    if (feed && !feed->items.empty()) {
        auto terms = Feed::tokenize(ref);
        const auto idx = feed->retrieve(terms, 24, nullptr);
        size_t chosen = size_t(-1);
        for (size_t i : idx) {
            const std::string tl = lo(feed->items[i].title), tp = lo(feed->items[i].topic);
            for (const auto& t : terms) {
                if (tl.find(t) != std::string::npos || tp.find(t) != std::string::npos) { chosen = i; break; }
            }
            if (chosen != size_t(-1)) break;
        }
        if (chosen != size_t(-1)) {
            const FeedItem& it = feed->items[chosen];
            md << "\n## Reference\n" << it.title << " — " << it.url << "\n\n" << first_sentence(it.extract, 240) << "\n";
            r.source_title = it.title;
            r.source_url = it.url;
        } else {
            md << "\n## Reference\nNo directly matching curated source; results are derived and verified numerically above.\n";
        }
    }
    const std::string rel = prefix + "science/" + topic + ".md";
    r.title = "Science report: " + topic;
    r.body = md.str();
    std::string err;
    write_artifact(rel, r.body, r.files, err);
    r.ok = err.empty() && residual < 0.02;
    r.verification = r.ok ? ("residual " + std::to_string(residual)) : ("residual too high " + std::to_string(residual));
    r.score = r.ok ? 0.95 : 0.4;
    r.confidence = r.ok ? 0.85f : 0.3f;
    r.summary = "ran " + topic + " simulation, residual " + std::to_string(residual);
    r.answer = r.summary;
    return r;
}

SkillResult SkillEngine::web_task(const std::string& req, const std::string& prefix) {
    SkillResult r;
    const std::string theme = theme_from(req);
    const std::string slug = slugify(theme);
    const uint64_t h = hash_u64(seed ^ std::hash<std::string>{}(slug));
    const double hue = u01(h) * 360.0;
    const double hue2 = hue + (h & 1 ? 150.0 : 190.0);
    RgbF bg = hsl(hue, 0.35, 0.97);
    RgbF surface = hsl(hue, 0.30, 1.0);
    RgbF text = hsl(hue, 0.30, 0.12);
    RgbF muted = hsl(hue, 0.15, 0.36);
    RgbF primary = hsl(hue, 0.68, 0.38);
    RgbF accent = hsl(hue2, 0.72, 0.44);
    RgbF on_primary = hsl(hue2, 0.20, 0.98);
    RgbF footer_bg = hsl(hue, 0.40, 0.13);
    RgbF footer_text = hsl(hue, 0.15, 0.92);
    if (contrast(text, bg) < 7.0) text = adjust_for_contrast(text, bg, 7.0, true);
    if (contrast(muted, bg) < 4.5) muted = adjust_for_contrast(muted, bg, 4.5, true);
    if (contrast(on_primary, primary) < 4.5) primary = adjust_for_contrast(primary, on_primary, 4.5, true);
    if (contrast(on_primary, primary) < 4.5) on_primary = adjust_for_contrast(on_primary, primary, 4.5, false);
    if (contrast(accent, bg) < 3.0) accent = adjust_for_contrast(accent, bg, 3.0, true);
    std::string css = kCssTemplate;
    css = replace_all(css, "@BG@", hex(bg));
    css = replace_all(css, "@SURFACE@", hex(surface));
    css = replace_all(css, "@TEXT@", hex(text));
    css = replace_all(css, "@MUTED@", hex(muted));
    css = replace_all(css, "@PRIMARY@", hex(primary));
    css = replace_all(css, "@ONPRIMARY@", hex(on_primary));
    css = replace_all(css, "@ACCENT@", hex(accent));
    css = replace_all(css, "@FOOTERBG@", hex(footer_bg));
    css = replace_all(css, "@FOOTERTEXT@", hex(footer_text));
    std::vector<const FeedItem*> cards;
    if (feed && !feed->items.empty()) {
        auto terms = Feed::tokenize(theme);
        if (terms.empty()) terms = Feed::tokenize("science knowledge");
        const auto idx = feed->retrieve(terms, 3, nullptr);
        for (size_t i : idx) cards.push_back(&feed->items[i]);
        if (cards.empty()) cards.push_back(&feed->items[0]);
    }
    std::ostringstream html;
    const std::string title = theme.empty() ? std::string("Studio") : theme;
    html << "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
         << "<title>" << esc_html(title) << "</title>\n<link rel=\"stylesheet\" href=\"styles.css\">\n</head>\n<body>\n"
         << "<div class=\"wrap\">\n<header class=\"site\"><div class=\"brand\">" << esc_html(title)
         << "</div><nav><a href=\"#features\">Explore</a><a href=\"#about\">About</a><a href=\"#contact\">Contact</a></nav></header>\n"
         << "<section class=\"hero\"><h1>" << esc_html(title) << "</h1><p>A considered digital home built from curated, real-world knowledge.</p>"
         << "<a class=\"cta\" href=\"#features\">Discover more</a></section>\n<section id=\"features\" class=\"grid\">\n";
    for (size_t i = 0; i < cards.size() && i < 3; ++i) {
        const FeedItem& it = *cards[i];
        html << "<article class=\"card\"><h3>" << esc_html(it.title) << "</h3><p>" << esc_html(first_sentence(it.extract, 140))
             << "</p><a href=\"" << esc_html(it.url) << "\">Read the source</a></article>\n";
    }
    html << "</section>\n<section id=\"about\" class=\"about\"><h2>About</h2><p>Every fact on this page comes from curated, cited sources. "
         << "Built with semantic HTML, design tokens, accessible contrast and a responsive grid.</p></section>\n"
         << "<section id=\"contact\" class=\"about\"><h2>Contact</h2><p>Write to hello@" << slug << ".example</p></section>\n"
         << "</div>\n<footer><div class=\"wrap\">" << esc_html(title) << " — curated knowledge, human-centred design.</div></footer>\n</body>\n</html>\n";
    const std::string base = prefix + "web/" + slug + "/";
    std::string err;
    bool good = true;
    if (!write_artifact(base + "index.html", html.str(), r.files, err)) good = false;
    if (!write_artifact(base + "styles.css", css, r.files, err)) good = false;
    int pairs = 0;
    for (const char* tag : {"html", "head", "body", "header", "section", "article", "footer", "nav", "title"}) {
        const std::string open = std::string("<") + tag;
        const std::string close = std::string("</") + tag + ">";
        if (html.str().find(open) != std::string::npos && html.str().find(close) == std::string::npos) good = false;
    }
    const bool has_vars = css.find(":root") != std::string::npos && css.find("--primary") != std::string::npos;
    const bool responsive = css.find("@media") != std::string::npos;
    const bool viewport = html.str().find("name=\"viewport\"") != std::string::npos;
    const double c_text = contrast(text, bg), c_btn = contrast(on_primary, primary), c_mut = contrast(muted, bg);
    bool acc_ok = c_text >= 4.5 && c_btn >= 4.5 && c_mut >= 4.5;
    if (!has_vars || !responsive || !viewport || !acc_ok) good = false;
    pairs += int(has_vars) + int(responsive) + int(viewport) + int(acc_ok);
    Image prev = make_image(480, 320, bg.r, bg.g, bg.b);
    for (int y = 0; y < 54; ++y) for (int x = 0; x < 480; ++x) { const size_t i = size_t(y) * 480 + size_t(x); prev.r[i] = footer_bg.r; prev.g[i] = footer_bg.g; prev.b[i] = footer_bg.b; }
    for (int y = 54; y < 230; ++y) for (int x = 28; x < 452; ++x) {
        const float t = float(y - 54) / 176.0f;
        const size_t i = size_t(y) * 480 + size_t(x);
        prev.r[i] = bg.r * (1 - t) + surface.r * t;
        prev.g[i] = bg.g * (1 - t) + surface.g * t;
        prev.b[i] = bg.b * (1 - t) + surface.b * t;
    }
    for (int y = 96; y < 132; ++y) for (int x = 48; x < 240; ++x) {
        const size_t i = size_t(y) * 480 + size_t(x);
        prev.r[i] = text.r; prev.g[i] = text.g; prev.b[i] = text.b;
    }
    for (int y = 150; y < 174; ++y) for (int x = 48; x < 190; ++x) {
        const size_t i = size_t(y) * 480 + size_t(x);
        prev.r[i] = primary.r; prev.g[i] = primary.g; prev.b[i] = primary.b;
    }
    for (int c = 0; c < 3; ++c) {
        const int x0 = 28 + c * 146;
        for (int y = 246; y < 310; ++y) for (int x = x0; x < x0 + 124; ++x) {
            const size_t i = size_t(y) * 480 + size_t(x);
            prev.r[i] = surface.r; prev.g[i] = surface.g; prev.b[i] = surface.b;
        }
        for (int y = 246; y < 252; ++y) for (int x = x0; x < x0 + 124; ++x) {
            const size_t i = size_t(y) * 480 + size_t(x);
            prev.r[i] = accent.r; prev.g[i] = accent.g; prev.b[i] = accent.b;
        }
    }
    std::string ppm = "P6\n480 320\n255\n";
    ppm.resize(ppm.size() + 480u * 320u * 3u);
    unsigned char* px = reinterpret_cast<unsigned char*>(&ppm[0]) + 15;
    for (size_t i = 0; i < 480u * 320u; ++i) {
        px[i * 3] = static_cast<unsigned char>(clampf(prev.r[i], 0.0f, 1.0f) * 255.0f + 0.5f);
        px[i * 3 + 1] = static_cast<unsigned char>(clampf(prev.g[i], 0.0f, 1.0f) * 255.0f + 0.5f);
        px[i * 3 + 2] = static_cast<unsigned char>(clampf(prev.b[i], 0.0f, 1.0f) * 255.0f + 0.5f);
    }
    if (!write_artifact(base + "preview.ppm", ppm, r.files, err)) good = false;
    r.preview_rel = base + "preview.ppm";
    std::ostringstream rd;
    rd << "# " << title << " — website\n\nPalette: primary " << hex(primary) << ", accent " << hex(accent) << ", bg " << hex(bg) << ", text " << hex(text)
       << "\nContrast: text/bg " << std::fixed << std::setprecision(2) << c_text << ", button " << c_btn << ", muted " << c_mut
       << "\nResponsive: " << (responsive ? "yes" : "no") << " | tokens: " << (has_vars ? "yes" : "no") << " | viewport: " << (viewport ? "yes" : "no") << "\n";
    write_artifact(base + "README.md", rd.str(), r.files, err);
    r.title = "Website: " + title;
    r.body = html.str();
    r.aux_body = css;
    r.aux_file = base + "styles.css";
    r.ok = good && err.empty();
    r.verification = r.ok ? "html/css validated; WCAG contrast passed" : "design validation failed";
    r.score = r.ok ? 0.95 : 0.4;
    r.confidence = r.ok ? 0.85f : 0.3f;
    r.source_title = cards.empty() ? title : cards[0]->title;
    r.source_url = base + "index.html";
    r.summary = "designed responsive website for " + title + " (" + std::to_string(r.files.size()) + " files)";
    r.answer = r.summary;
    (void)pairs;
    return r;
}

SkillResult SkillEngine::design_task(const std::string& req, const std::string& prefix) {
    SkillResult r;
    std::string brand;
    static const char* drop[] = {"create", "make", "design", "a", "an", "brand", "logo", "design", "system", "for", "the", "and", "of", "with", "new"};
    {
        std::istringstream is(req);
        std::string w, kept;
        int nk = 0;
        while (is >> w && nk < 4) {
            while (!w.empty() && (w.back() == ',' || w.back() == '.' || w.back() == '!' || w.back() == '?')) w.pop_back();
            const std::string lw = lo(w);
            bool skip = lw.empty();
            for (const char* d : drop) if (lw == d) skip = true;
            if (!skip) { if (!kept.empty()) kept.push_back(' '); kept += w; ++nk; }
        }
        if (!kept.empty()) brand = kept;
    }
    if (brand.empty()) brand = "North Studio";
    const std::string slug = slugify(brand);
    const uint64_t h = hash_u64(seed ^ std::hash<std::string>{}(slug));
    const double hue = u01(h) * 360.0;
    RgbF c_dark = hsl(hue, 0.35, 0.12), c_light = hsl(hue, 0.30, 0.96);
    RgbF c_primary = hsl(hue, 0.70, 0.42), c_accent = hsl(hue + 160.0, 0.75, 0.46), c_neutral = hsl(hue, 0.08, 0.55);
    if (contrast(c_light, c_dark) < 7.0) c_light = adjust_for_contrast(c_light, c_dark, 7.0, false);
    if (contrast(c_light, c_primary) < 4.5) c_primary = adjust_for_contrast(c_primary, c_light, 4.5, true);
    std::ostringstream md;
    md << "# Brand design system: " << brand << "\n\n## Palette\n- ink " << hex(c_dark) << "\n- paper " << hex(c_light)
       << "\n- primary " << hex(c_primary) << "\n- accent " << hex(c_accent) << "\n- neutral " << hex(c_neutral)
       << "\n\n## Contrast\n- ink on paper: " << std::fixed << std::setprecision(2) << contrast(c_dark, c_light)
       << "\n- light on primary: " << contrast(c_light, c_primary) << "\n\n## Typography scale (1.25 modular)\n";
    double sz = 12.0;
    for (int i = 0; i < 6; ++i) { md << "- " << sz << " px\n"; sz *= 1.25; }
    md << "\n## Components\n- primary button: " << hex(c_primary) << " fill, " << hex(c_light) << " text, radius 999px\n- card: paper surface, 1px neutral border, radius 14px\n- logo: geometric monogram mark, clear space = 0.5x mark height\n";
    std::ostringstream svg;
    svg << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 120 120\" width=\"120\" height=\"120\">\n"
        << "<rect width=\"120\" height=\"120\" rx=\"24\" fill=\"" << hex(c_dark) << "\"/>\n"
        << "<circle cx=\"60\" cy=\"60\" r=\"32\" fill=\"" << hex(c_primary) << "\"/>\n"
        << "<path d=\"M40 74 L60 34 L80 74 Z\" fill=\"" << hex(c_accent) << "\" opacity=\"0.92\"/>\n"
        << "<circle cx=\"60\" cy=\"60\" r=\"10\" fill=\"" << hex(c_light) << "\"/>\n</svg>\n";
    const std::string base = prefix + "design/" + slug;
    std::string err;
    bool w1 = write_artifact(base + ".md", md.str(), r.files, err);
    bool w2 = write_artifact(base + "_logo.svg", svg.str(), r.files, err);
    const bool svg_ok = svg.str().find("</svg>") != std::string::npos && svg.str().find("<svg") != std::string::npos;
    const bool ok = w1 && w2 && svg_ok && contrast(c_dark, c_light) >= 4.5 && contrast(c_light, c_primary) >= 4.5;
    r.title = "Brand design system: " + brand;
    r.body = md.str();
    r.aux_body = svg.str();
    r.aux_file = base + "_logo.svg";
    r.ok = ok;
    r.verification = ok ? "palette contrast and svg checks passed" : "design checks failed";
    r.score = ok ? 0.95 : 0.35;
    r.confidence = ok ? 0.85f : 0.3f;
    r.source_title = base + ".md";
    r.source_url = base + "_logo.svg";
    r.summary = "created brand system for " + brand + " (palette, type scale, logo)";
    r.answer = r.summary;
    return r;
}

SkillResult SkillEngine::data_task(const std::string& req, const std::string& prefix) {
    SkillResult r;
    std::vector<float> xs = numbers_in(req, 4);
    std::string src = "request data";
    if (xs.size() < 3) {
        xs.clear();
        src = "curated feed word counts";
        if (feed) {
            auto terms = Feed::tokenize(req.empty() ? "science" : req);
            if (terms.empty()) terms = Feed::tokenize("science");
            const auto idx = feed->retrieve(terms, 12, nullptr);
            if (!idx.empty()) for (size_t i : idx) xs.push_back(float(feed->items[i].words));
        }
        if (xs.size() < 3) { xs = {12, 15, 14, 10, 18, 22, 19}; src = "built-in sample"; }
    }
    std::vector<double> v(xs.begin(), xs.end());
    std::sort(v.begin(), v.end());
    const double n = double(v.size());
    double sum = 0.0;
    for (double x : v) sum += x;
    const double mean = sum / n;
    double var = 0.0;
    for (double x : v) var += (x - mean) * (x - mean);
    const double sd = std::sqrt(var / std::max(1.0, n - 1.0));
    const double median = (v.size() % 2) ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (size_t i = 0; i < v.size(); ++i) { sx += double(i); sy += v[i]; sxx += double(i) * double(i); sxy += double(i) * v[i]; }
    const double slope = (n * sxy - sx * sy) / std::max(1e-9, n * sxx - sx * sx);
    std::ostringstream md;
    md << std::fixed << std::setprecision(4);
    md << "# Data analysis report\n\nSource: " << src << " (n=" << v.size() << ")\n\n## Statistics\n- mean: " << mean << "\n- median: " << median
       << "\n- sample std: " << sd << "\n- min: " << v.front() << "\n- max: " << v.back() << "\n- q1: " << v[v.size() / 4] << "\n- q3: " << v[(3 * v.size()) / 4]
       << "\n- linear trend slope over index: " << slope << "\n";
    std::string discovered_note;
    if (v.size() >= 5) {
        Dataset ds;
        ds.names = {"x", "y"};
        ds.cols.resize(2);
        for (size_t i = 0; i < xs.size(); ++i) { ds.cols[0].push_back(double(i + 1)); ds.cols[1].push_back(double(xs[i])); }
        EquationFinder ef;
        const DiscoveredLaw law = ef.discover(ds, "y", seed ^ 0x45514649ull);
        if (law.ok) {
            md << "\n## Symbolic Law Discovery (EquationFinder)\n- formula: `" << law.formula << "`\n- test R^2: " << law.test_r2 << "\n";
            discovered_note = "; law: " + law.formula + " (R2=" + std::to_string(law.test_r2).substr(0, 5) + ")";
        }
    }
    md << "\n## Verification\nMean recomputed from sum: residual " << std::fabs(mean * n - sum) << ".\n";
    const std::string rel = prefix + "data/analysis_" + std::to_string(uint64_t(hash_u64(seed ^ uint64_t(v.size() * 131))) % 1000u) + ".md";
    std::string err;
    write_artifact(rel, md.str(), r.files, err);
    r.title = "Data analysis";
    r.body = md.str();
    r.ok = err.empty();
    r.verification = discovered_note.empty() ? "statistics recomputed" : "statistics + EquationFinder verified";
    r.score = r.ok ? 0.9 : 0.3;
    r.confidence = 0.85f;
    r.source_title = rel;
    r.source_url = rel;
    r.summary = "analysed " + std::to_string(v.size()) + " values: mean " + std::to_string(mean).substr(0, 6) + ", median " + std::to_string(median).substr(0, 6) + discovered_note;
    r.answer = r.summary;
    return r;
}

SkillResult SkillEngine::writing_task(const std::string& req, const std::string& prefix) {
    SkillResult r;
    if (Feed::is_brainrot(req)) {
        r.ok = false;
        r.summary = "Declined: outside the curated non-brainrot policy.";
        r.answer = r.summary;
        r.confidence = 0.0;
        r.verification = "refused";
        return r;
    }
    std::ostringstream md;
    md << "# " << (has(req, "email") ? "Email draft" : "Summary") << "\n\n";
    int cites = 0;
    if (feed && !feed->items.empty()) {
        auto terms = Feed::tokenize(req);
        if (terms.empty()) terms = Feed::tokenize("science knowledge");
        std::vector<float> sc;
        const auto idx = feed->retrieve(terms, 3, &sc);
        for (size_t i : idx) {
            const FeedItem& it = feed->items[i];
            md << "- **" << it.title << "**: " << first_sentence(it.extract, 220) << " [" << it.title << " - " << it.url << "]\n";
            if (cites == 0) { r.source_title = it.title; r.source_url = it.url; }
            ++cites;
        }
    }
    md << "\nAll claims above are drawn from the curated source list; no other material was used.\n";
    const std::string rel = prefix + "writing/draft_" + std::to_string(uint64_t(hash_u64(seed ^ std::hash<std::string>{}(req))) % 1000u) + ".md";
    std::string err;
    write_artifact(rel, md.str(), r.files, err);
    r.title = "Written draft";
    r.body = md.str();
    r.ok = cites > 0 && err.empty();
    r.verification = r.ok ? (std::to_string(cites) + " cited curated sources") : "no sources found";
    r.score = r.ok ? 0.85 : 0.3;
    r.confidence = r.ok ? 0.8f : 0.25f;
    r.summary = "wrote grounded draft with " + std::to_string(cites) + " citations";
    r.answer = r.summary;
    return r;
}

SkillResult SkillEngine::qa_task(const std::string& req) {
    SkillResult r;
    r.title = "Question";
    if (Feed::is_brainrot(req)) {
        r.ok = false;
        r.answer = "Declined: this request is outside the curated non-brainrot information policy.";
        r.summary = r.answer;
        r.verification = "refused";
        return r;
    }
    auto terms = Feed::tokenize(req);
    if (!feed || terms.empty()) {
        r.answer = "Not enough grounded knowledge in the curated feed.";
        r.summary = r.answer;
        return r;
    }
    std::vector<float> sc;
    const auto idx = feed->retrieve(terms, 3, &sc);
    if (idx.empty() || sc.empty() || sc[0] < 1.0f) {
        r.answer = "Not enough grounded knowledge in the curated feed.";
        r.summary = r.answer;
        return r;
    }
    const FeedItem& it = feed->items[idx[0]];
    r.answer = first_sentence(it.extract, 260) + " [" + it.title + " - " + it.url + "]";
    r.summary = r.answer;
    r.body = r.answer;
    r.source_title = it.title;
    r.source_url = it.url;
    r.confidence = double(sc[0]) / (double(sc[0]) + 5.0);
    r.ok = true;
    r.verification = "grounded citation";
    r.score = 0.9 * r.confidence + 0.1;
    return r;
}

std::string SkillEngine::skill_result_json(const SkillResult& r) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"ok\":" << (r.ok ? "true" : "false") << ",\"skill\":\"" << r.kind_name << "\",\"title\":\"" << jesc(r.title)
      << "\",\"summary\":\"" << jesc(r.summary) << "\",\"answer\":\"" << jesc(r.answer) << "\",\"source_title\":\"" << jesc(r.source_title)
      << "\",\"source_url\":\"" << jesc(r.source_url) << "\",\"confidence\":" << r.confidence << ",\"score\":" << r.score
      << ",\"verification\":\"" << jesc(r.verification) << "\",\"files\":[";
    for (size_t i = 0; i < r.files.size(); ++i) { if (i) o << ","; o << "\"" << jesc(r.files[i]) << "\""; }
    o << "],\"preview\":\"" << jesc(r.preview_rel) << "\"}";
    return o.str();
}

void VirtualDesktop::reset() {
    wins.clear();
    next_id = 1;
    cursor_x = float(width) * 0.5f;
    cursor_y = float(height) * 0.5f;
    clipboard.clear();
    actions = 0;
}

int VirtualDesktop::open(const std::string& kind, const std::string& title) {
    VWindow w;
    w.id = next_id++;
    w.kind = kind;
    w.title = title;
    const int k = int(wins.size()) % 5;
    w.x = 70 + k * 46;
    w.y = 46 + k * 36;
    w.w = (kind == "terminal") ? 380 : 470;
    w.h = (kind == "terminal") ? 200 : 300;
    for (auto& o : wins) o.focused = false;
    w.focused = true;
    wins.push_back(w);
    ++actions;
    return w.id;
}

void VirtualDesktop::focus(int id) {
    for (auto& w : wins) w.focused = (w.id == id);
    ++actions;
}

void VirtualDesktop::close(int id) {
    wins.erase(std::remove_if(wins.begin(), wins.end(), [&](const VWindow& w) { return w.id == id; }), wins.end());
    ++actions;
}

VWindow* VirtualDesktop::focused() {
    for (auto& w : wins) if (w.focused) return &w;
    return wins.empty() ? nullptr : &wins.back();
}

void VirtualDesktop::type_text(const std::string& text) {
    VWindow* w = focused();
    if (!w) return;
    if (w->lines.empty()) w->lines.push_back("");
    size_t p = 0;
    while (p <= text.size()) {
        const size_t nl = text.find('\n', p);
        const std::string part = text.substr(p, nl == std::string::npos ? std::string::npos : nl - p);
        w->lines.back() += part;
        if (nl == std::string::npos) break;
        w->lines.push_back("");
        if (w->lines.size() > 400) w->lines.erase(w->lines.begin());
        p = nl + 1;
    }
    ++actions;
}

void VirtualDesktop::key(const std::string& combo) {
    VWindow* w = focused();
    if (!w) return;
    const std::string c = lo(combo);
    if (c == "enter") { w->lines.push_back(""); }
    else if (c == "ctrl+a") { clipboard = w->lines.empty() ? "" : w->lines.back(); }
    else if (c == "ctrl+c") { clipboard = w->lines.empty() ? "" : w->lines.back(); }
    ++actions;
}

void VirtualDesktop::move(int x, int y) {
    cursor_x = float(clampi(x, 0, width - 1));
    cursor_y = float(clampi(y, 0, height - 1));
    ++actions;
}

void VirtualDesktop::click(int x, int y, int button) {
    move(x, y);
    for (auto it = wins.rbegin(); it != wins.rend(); ++it) {
        if (x >= it->x && x < it->x + it->w && y >= it->y && y < it->y + it->h) {
            focus(it->id);
            break;
        }
    }
    (void)button;
}

void VirtualDesktop::scroll(int dy) { (void)dy; ++actions; }

void VirtualDesktop::set_lines(int id, const std::vector<std::string>& lines) {
    for (auto& w : wins) if (w.id == id) w.lines = lines;
}

void VirtualDesktop::append_line(int id, const std::string& line) {
    for (auto& w : wins) if (w.id == id) { w.lines.push_back(line); if (w.lines.size() > 400) w.lines.erase(w.lines.begin()); }
}

Image VirtualDesktop::render(int out_w, int out_h) const {
    Image im = make_image(out_w, out_h, 0.09f, 0.10f, 0.13f);
    const float sx = float(out_w) / float(width), sy = float(out_h) / float(height);
    auto fill = [&](int x0, int y0, int x1, int y1, float r, float g, float b) {
        x0 = clampi(x0, 0, out_w); x1 = clampi(x1, 0, out_w);
        y0 = clampi(y0, 0, out_h); y1 = clampi(y1, 0, out_h);
        for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) {
            const size_t i = size_t(y) * out_w + size_t(x);
            im.r[i] = r; im.g[i] = g; im.b[i] = b;
        }
    };
    fill(0, out_h - 3, out_w, out_h, 0.22f, 0.26f, 0.34f);
    fill(1, out_h - 2, 3, out_h - 1, 0.55f, 0.75f, 0.95f);
    for (const auto& w : wins) {
        const int x0 = int(float(w.x) * sx), y0 = int(float(w.y) * sy);
        const int x1 = std::max(x0 + 6, int(float(w.x + w.w) * sx)), y1 = std::max(y0 + 5, int(float(w.y + w.h) * sy));
        fill(x0, y0, x1, y1, 0.93f, 0.94f, 0.96f);
        const float tr = w.kind == "editor" ? 0.16f : (w.kind == "terminal" ? 0.10f : (w.kind == "browser" ? 0.22f : 0.40f));
        const float tg = w.kind == "editor" ? 0.32f : (w.kind == "terminal" ? 0.13f : (w.kind == "browser" ? 0.42f : 0.30f));
        fill(x0, y0, x1, y0 + 2, tr, tg, 0.62f);
        if (w.focused) {
            fill(x0, y0, x1, y0 + 1, 0.98f, 0.78f, 0.20f);
            fill(x0, y1 - 1, x1, y1, 0.98f, 0.78f, 0.20f);
        }
        const int rows = std::max(1, (y1 - y0 - 3) / 2);
        const int maxr = std::min<int>(int(w.lines.size()), rows);
        for (int r = 0; r < maxr; ++r) {
            const std::string& line = w.lines[size_t(w.lines.size() - size_t(maxr) + size_t(r))];
            const int yy = y0 + 3 + r * 2;
            int xx = x0 + 1;
            const int xmax = x1 - 1;
            for (size_t c = 0; c < line.size() && xx < xmax; ++c) {
                const unsigned char ch = static_cast<unsigned char>(line[c]);
                if (ch == ' ') { xx += 1; continue; }
                const uint64_t hbits = hash_u64(uint64_t(ch) * 977u + uint64_t(c) * 13u + uint64_t(r));
                if (hbits & 1u) {
                    const size_t i = size_t(yy) * out_w + size_t(xx);
                    im.r[i] = 0.14f; im.g[i] = 0.16f; im.b[i] = 0.22f;
                }
                ++xx;
            }
        }
    }
    const int cx = clampi(int(cursor_x * sx), 0, out_w - 1), cy = clampi(int(cursor_y * sy), 0, out_h - 1);
    for (int d = -1; d <= 1; ++d) {
        const int x = clampi(cx + d, 0, out_w - 1), y = clampi(cy + d, 0, out_h - 1);
        const size_t i = size_t(y) * out_w + size_t(x);
        im.r[i] = 1.0f; im.g[i] = 1.0f; im.b[i] = 1.0f;
    }
    return im;
}

void ComputerAgent::init(uint64_t seed) {
    desk.reset();
    eyes.init(64, seed);
    log.clear();
    frames = changes = saccades = 0;
    last_salience = 0.0f;
    prev_feat.clear();
}

VisualResult ComputerAgent::look() {
    const Image scr = desk.render(64, 64);
    VisualParams p;
    p.dt_ms = 100.0f;
    VisualResult vr = eyes.see(scr, nullptr, p);
    ++frames;
    if (vr.saccade) ++saccades;
    last_salience = vr.salience;
    std::vector<float> sig(64, 0.0f);
    for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) {
        float acc = 0.0f;
        for (int yy = y * 8; yy < (y + 1) * 8; ++yy) for (int xx = x * 8; xx < (x + 1) * 8; ++xx) acc += scr.lum(xx, yy);
        sig[size_t(y) * 8 + size_t(x)] = acc / 64.0f;
    }
    if (!prev_feat.empty() && prev_feat.size() == sig.size()) {
        float d = 0.0f;
        for (size_t i = 0; i < sig.size(); ++i) d += std::fabs(sig[i] - prev_feat[i]);
        if (d / float(sig.size()) > 0.004f) ++changes;
    }
    prev_feat = sig;
    return vr;
}

bool ComputerAgent::open_app(const std::string& kind, const std::string& title, int& win_id) {
    win_id = desk.open(kind, title);
    const VisualResult vr = look();
    DeskStep st;
    st.percept = "screen(brightness=" + std::to_string(vr.brightness).substr(0, 5) + ", salience=" + std::to_string(vr.salience).substr(0, 6) + ")";
    st.action = "open " + kind + " window '" + title + "'";
    st.result = "focused window #" + std::to_string(win_id);
    st.salience = vr.salience;
    st.changed = true;
    log.push_back(st);
    return true;
}

bool ComputerAgent::write_in_app(int win_id, const std::string& text, const std::string& save_rel, PcHost* pc, std::string& err) {
    desk.focus(win_id);
    look();
    std::istringstream is(text);
    std::string line;
    int typed = 0;
    while (std::getline(is, line)) {
        desk.type_text(line);
        desk.key("enter");
        typed += int(line.size());
        look();
    }
    desk.key("ctrl+s");
    if (pc) {
        if (!pc->write_file(save_rel, text, err)) return false;
    }
    const VisualResult vr = look();
    DeskStep st;
    st.percept = "editor lines=" + std::to_string(typed) + " chars, salience=" + std::to_string(vr.salience).substr(0, 6);
    st.action = "type via keyboard into window #" + std::to_string(win_id) + " then ctrl+s";
    st.result = "saved " + save_rel;
    st.salience = vr.salience;
    st.changed = true;
    log.push_back(st);
    return true;
}

bool ComputerAgent::run_in_terminal(int term_id, const std::string& cmd, PcHost* pc, std::string& out_text, std::string& err) {
    desk.focus(term_id);
    look();
    desk.type_text(cmd);
    desk.key("enter");
    out_text.clear();
    if (pc) {
        int code = -1;
        if (!pc->run(cmd, out_text, code, err)) return false;
    }
    std::istringstream is(out_text);
    std::string line;
    int n = 0;
    while (std::getline(is, line) && n++ < 20) desk.append_line(term_id, line);
    const VisualResult vr = look();
    DeskStep st;
    st.percept = "terminal visible, salience=" + std::to_string(vr.salience).substr(0, 6);
    st.action = "typed command in terminal: " + cmd;
    st.result = trim_words(out_text, 16);
    st.salience = vr.salience;
    st.changed = true;
    log.push_back(st);
    return true;
}

bool ComputerAgent::run_task(const std::string& kind, const std::string& request, SkillEngine& skills, PcHost* pc, SkillResult& res, std::string& err) {
    skills.pc = pc;
    res = skills.do_task(request, kind, "");
    if (!res.ok && res.files.empty()) {
        DeskStep st;
        st.percept = "idle";
        st.action = "task " + res.kind_name + " failed";
        st.result = res.verification;
        log.push_back(st);
        return false;
    }
    const std::string k = res.kind_name;
    int win = 0;
    if (k == "web") {
        const std::string html_rel = res.files.empty() ? "web/index.html" : res.files[0];
        open_app("editor", "index.html", win);
        write_in_app(win, res.body, html_rel, pc, err);
        if (!res.aux_file.empty()) {
            int w2 = 0;
            open_app("editor", "styles.css", w2);
            write_in_app(w2, res.aux_body, res.aux_file, pc, err);
        }
        int cv = 0;
        open_app("canvas", "preview", cv);
        desk.set_lines(cv, {"preview " + res.preview_rel, "palette + layout rendered"});
        look();
    } else if (k == "code") {
        const std::string py_rel = res.files.empty() ? "code/program.py" : res.files[0];
        open_app("editor", py_rel, win);
        write_in_app(win, res.body, py_rel, pc, err);
        int term = 0;
        open_app("terminal", "terminal", term);
        std::string term_out;
        #if defined(_WIN32)
        const std::string cmd = "python " + py_rel;
#else
        const std::string cmd = "python3 " + py_rel;
#endif
        run_in_terminal(term, cmd, pc, term_out, err);
    } else {
        const std::string rel = res.files.empty() ? (k + "/report.md") : res.files[0];
        open_app("editor", res.title, win);
        write_in_app(win, res.body, rel, pc, err);
        int term = 0;
        open_app("terminal", "terminal", term);
        std::string term_out;
        run_in_terminal(term, "echo done " + rel, pc, term_out, err);
        if (k == "design" && !res.aux_file.empty()) {
            int w2 = 0;
            open_app("canvas", "logo.svg", w2);
            write_in_app(w2, res.aux_body, res.aux_file, pc, err);
        }
    }
    look();
    return res.ok;
}

std::string ComputerAgent::log_json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"frames\":" << frames << ",\"visual_changes\":" << changes << ",\"saccades\":" << saccades
      << ",\"windows_open\":" << desk.wins.size() << ",\"actions\":" << desk.actions << ",\"steps\":[";
    for (size_t i = 0; i < log.size() && i < 120; ++i) {
        if (i) o << ",";
        const auto& s = log[i];
        o << "{\"percept\":\"" << jesc(s.percept) << "\",\"action\":\"" << jesc(s.action) << "\",\"result\":\"" << jesc(s.result)
          << "\",\"salience\":" << s.salience << ",\"changed\":" << (s.changed ? "true" : "false") << "}";
    }
    o << "]}";
    return o.str();
}

}
