#include "biobrain/vision.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace bio {

namespace {

constexpr float kPiF = 3.14159265358979323846f;
constexpr int kOrientBins = 8;

float clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
float clampf2(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

std::vector<float> gauss1d(float sigma) {
    const int r = std::max(1, int(std::ceil(sigma * 3.0f)));
    std::vector<float> k(size_t(2 * r + 1));
    float s = 0.0f;
    for (int i = -r; i <= r; ++i) {
        const float v = std::exp(-0.5f * float(i * i) / (sigma * sigma));
        k[size_t(i + r)] = v;
        s += v;
    }
    for (float& v : k) v /= s;
    return k;
}

void blur_sep(const std::vector<float>& in, std::vector<float>& out, int w, int h, float sigma) {
    const std::vector<float> k = gauss1d(sigma);
    const int r = int(k.size() / 2);
    std::vector<float> tmp(size_t(w) * size_t(h), 0.0f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int i = -r; i <= r; ++i) {
                const int xx = clampi(x + i, 0, w - 1);
                acc += k[size_t(i + r)] * in[size_t(y) * w + xx];
            }
            tmp[size_t(y) * w + x] = acc;
        }
    }
    out.assign(size_t(w) * size_t(h), 0.0f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int i = -r; i <= r; ++i) {
                const int yy = clampi(y + i, 0, h - 1);
                acc += k[size_t(i + r)] * tmp[size_t(yy) * w + x];
            }
            out[size_t(y) * w + x] = acc;
        }
    }
}

std::string json_string(const std::string& line, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return {};
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return {};
    ++p;
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    if (p >= line.size() || line[p] != '"') return {};
    ++p;
    std::string out;
    while (p < line.size()) {
        const char c = line[p++];
        if (c == '"') break;
        if (c != '\\') { out.push_back(c); continue; }
        if (p >= line.size()) break;
        const char e = line[p++];
        if (e == 'n') out.push_back('\n');
        else if (e == 't') out.push_back('\t');
        else if (e == 'u') {
            if (p + 4 <= line.size()) {
                unsigned cp = 0;
                for (int i = 0; i < 4; ++i) {
                    const char h = line[p + size_t(i)];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= unsigned(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= unsigned(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= unsigned(h - 'A' + 10);
                }
                out.push_back(cp < 128 ? char(cp) : '?');
                p += 4;
            }
        } else out.push_back(e);
    }
    return out;
}

std::string jesc(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n' || c == '\r' || c == '\t') o.push_back(' ');
        else if (static_cast<unsigned char>(c) < 0x20) o.push_back(' ');
        else o.push_back(c);
    }
    return o;
}

void kernel_stats(const float* k, int n, float& orient, float& osi) {
    float jxx = 0.0f, jyy = 0.0f, jxy = 0.0f;
    for (int y = 1; y < n - 1; ++y) {
        for (int x = 1; x < n - 1; ++x) {
            const float gx = (k[size_t(y) * n + x + 1] - k[size_t(y) * n + x - 1]) * 0.5f;
            const float gy = (k[size_t(y + 1) * n + x] - k[size_t(y - 1) * n + x]) * 0.5f;
            jxx += gx * gx;
            jyy += gy * gy;
            jxy += gx * gy;
        }
    }
    orient = 0.5f * std::atan2(2.0f * jxy, jxx - jyy);
    const float tr = jxx + jyy;
    const float det = std::sqrt(std::max(0.0f, (jxx - jyy) * (jxx - jyy) + 4.0f * jxy * jxy));
    osi = tr > 1e-9f ? det / tr : 0.0f;
}

float norm_angle_pi(float a) {
    while (a < 0.0f) a += kPiF;
    while (a >= kPiF) a -= kPiF;
    return a;
}

}

float Image::lum(int x, int y) const {
    const size_t i = size_t(y) * size_t(w) + size_t(x);
    return 0.30f * r[i] + 0.59f * g[i] + 0.11f * b[i];
}

float Image::sat(int x, int y) const {
    const size_t i = size_t(y) * size_t(w) + size_t(x);
    const float mx = std::max(r[i], std::max(g[i], b[i]));
    const float mn = std::min(r[i], std::min(g[i], b[i]));
    return mx > 1e-5f ? (mx - mn) / mx : 0.0f;
}

Image make_image(int w, int h, float rr, float gg, float bb) {
    Image im;
    im.w = w;
    im.h = h;
    im.r.assign(size_t(w) * size_t(h), rr);
    im.g.assign(size_t(w) * size_t(h), gg);
    im.b.assign(size_t(w) * size_t(h), bb);
    return im;
}

bool load_ppm(const std::string& path, Image& img, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open ppm: " + path; return false; }
    std::string magic;
    f >> magic;
    if (magic != "P6") { err = "not a P6 ppm: " + path; return false; }
    int w = 0, h = 0, maxv = 0;
    f >> w >> h >> maxv;
    if (w <= 0 || h <= 0 || maxv != 255 || w > 2048 || h > 2048) { err = "bad ppm header: " + path; return false; }
    f.get();
    std::vector<unsigned char> buf(size_t(w) * size_t(h) * 3);
    f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size()));
    if (size_t(f.gcount()) != buf.size()) { err = "truncated ppm: " + path; return false; }
    img = make_image(w, h);
    for (size_t i = 0; i < size_t(w) * size_t(h); ++i) {
        img.r[i] = float(buf[i * 3]) / 255.0f;
        img.g[i] = float(buf[i * 3 + 1]) / 255.0f;
        img.b[i] = float(buf[i * 3 + 2]) / 255.0f;
    }
    return true;
}

bool save_ppm(const std::string& path, const Image& img, std::string& err) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { err = "cannot write ppm: " + path; return false; }
    f << "P6\n" << img.w << " " << img.h << "\n255\n";
    std::vector<unsigned char> buf(size_t(img.w) * size_t(img.h) * 3);
    for (size_t i = 0; i < size_t(img.w) * size_t(img.h); ++i) {
        buf[i * 3] = static_cast<unsigned char>(clamp01(img.r[i]) * 255.0f + 0.5f);
        buf[i * 3 + 1] = static_cast<unsigned char>(clamp01(img.g[i]) * 255.0f + 0.5f);
        buf[i * 3 + 2] = static_cast<unsigned char>(clamp01(img.b[i]) * 255.0f + 0.5f);
    }
    f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    return true;
}

Image make_grating(int w, int h, float orient_rad, float sf, float phase, float contrast) {
    Image im = make_image(w, h);
    const float cx = 0.5f * float(w), cy = 0.5f * float(h);
    const float co = std::cos(orient_rad), si = std::sin(orient_rad);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float u = (float(x) - cx) * co + (float(y) - cy) * si;
            const float v = 0.5f + 0.5f * contrast * std::cos(2.0f * kPiF * sf * u + phase);
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            im.r[i] = v;
            im.g[i] = v;
            im.b[i] = v;
        }
    }
    return im;
}

Image make_edge(int w, int h, float orient_rad, float contrast) {
    Image im = make_image(w, h);
    const float cx = 0.5f * float(w), cy = 0.5f * float(h);
    const float co = std::cos(orient_rad), si = std::sin(orient_rad);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float u = (float(x) - cx) * co + (float(y) - cy) * si;
            const float v = 0.5f + 0.5f * contrast * std::tanh(u / 2.5f);
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            im.r[i] = v;
            im.g[i] = v;
            im.b[i] = v;
        }
    }
    return im;
}

Image make_dot(int w, int h, float cx, float cy, float radius, float rr, float gg, float bb) {
    Image im = make_image(w, h, 0.08f * rr + 0.02f, 0.08f * gg + 0.02f, 0.08f * bb + 0.02f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float dx = float(x) - cx, dy = float(y) - cy;
            const float v = std::exp(-0.5f * (dx * dx + dy * dy) / (radius * radius));
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            im.r[i] = clamp01(0.05f + rr * v);
            im.g[i] = clamp01(0.05f + gg * v);
            im.b[i] = clamp01(0.05f + bb * v);
        }
    }
    return im;
}

Image make_noise(int w, int h, uint64_t seed) {
    Image im = make_image(w, h);
    for (size_t i = 0; i < size_t(w) * size_t(h); ++i) {
        const float v = float(hash_u64(seed + i * 0x9E3779B97F4A7C15ull) >> 40) / 16777216.0f;
        im.r[i] = v;
        im.g[i] = v;
        im.b[i] = v;
    }
    return im;
}

Image shift_image(const Image& src, int dx, int dy) {
    Image out = make_image(src.w, src.h, 0.5f, 0.5f, 0.5f);
    for (int y = 0; y < src.h; ++y) {
        for (int x = 0; x < src.w; ++x) {
            const int sx = clampi(x - dx, 0, src.w - 1);
            const int sy = clampi(y - dy, 0, src.h - 1);
            const size_t si = size_t(sy) * size_t(src.w) + size_t(sx);
            const size_t di = size_t(y) * size_t(src.w) + size_t(x);
            out.r[di] = src.r[si];
            out.g[di] = src.g[si];
            out.b[di] = src.b[si];
        }
    }
    return out;
}

Image resize_image(const Image& src, int w, int h) {
    if (src.w == w && src.h == h) return src;
    Image out = make_image(w, h);
    for (int y = 0; y < h; ++y) {
        const float fy = (float(y) + 0.5f) * float(src.h) / float(h) - 0.5f;
        const int y0 = clampi(int(std::floor(fy)), 0, src.h - 1);
        const int y1 = clampi(y0 + 1, 0, src.h - 1);
        const float ty = clamp01(fy - float(y0));
        for (int x = 0; x < w; ++x) {
            const float fx = (float(x) + 0.5f) * float(src.w) / float(w) - 0.5f;
            const int x0 = clampi(int(std::floor(fx)), 0, src.w - 1);
            const int x1 = clampi(x0 + 1, 0, src.w - 1);
            const float tx = clamp01(fx - float(x0));
            const size_t i00 = size_t(y0) * size_t(src.w) + size_t(x0);
            const size_t i01 = size_t(y0) * size_t(src.w) + size_t(x1);
            const size_t i10 = size_t(y1) * size_t(src.w) + size_t(x0);
            const size_t i11 = size_t(y1) * size_t(src.w) + size_t(x1);
            const size_t di = size_t(y) * size_t(w) + size_t(x);
            auto bil = [&](const std::vector<float>& c) {
                return (c[i00] * (1 - tx) + c[i01] * tx) * (1 - ty) + (c[i10] * (1 - tx) + c[i11] * tx) * ty;
            };
            out.r[di] = bil(src.r);
            out.g[di] = bil(src.g);
            out.b[di] = bil(src.b);
        }
    }
    return out;
}

SceneCanvas::SceneCanvas(int w, int h, float bg) : img(make_image(w, h, bg, bg, bg * 1.05f)) {}

void SceneCanvas::rect(int x0, int y0, int x1, int y1, float rr, float gg, float bb) {
    for (int y = std::max(0, y0); y < std::min(img.h, y1); ++y) {
        for (int x = std::max(0, x0); x < std::min(img.w, x1); ++x) {
            const size_t i = size_t(y) * size_t(img.w) + size_t(x);
            img.r[i] = rr;
            img.g[i] = gg;
            img.b[i] = bb;
        }
    }
}

void SceneCanvas::circle(int cx, int cy, int rad, float rr, float gg, float bb) {
    for (int y = std::max(0, cy - rad); y <= std::min(img.h - 1, cy + rad); ++y) {
        for (int x = std::max(0, cx - rad); x <= std::min(img.w - 1, cx + rad); ++x) {
            const int dx = x - cx, dy = y - cy;
            if (dx * dx + dy * dy <= rad * rad) {
                const size_t i = size_t(y) * size_t(img.w) + size_t(x);
                img.r[i] = rr;
                img.g[i] = gg;
                img.b[i] = bb;
            }
        }
    }
}

void SceneCanvas::line(int x0, int y0, int x1, int y1, float rr, float gg, float bb, int thick) {
    const int dx = x1 - x0, dy = y1 - y0;
    const int steps = std::max(std::abs(dx), std::abs(dy));
    for (int s = 0; s <= steps; ++s) {
        const float t = steps > 0 ? float(s) / float(steps) : 0.0f;
        const int cx = int(float(x0) + float(dx) * t);
        const int cy = int(float(y0) + float(dy) * t);
        for (int ty = -thick; ty <= thick; ++ty) {
            for (int tx = -thick; tx <= thick; ++tx) {
                const int x = cx + tx, y = cy + ty;
                if (x >= 0 && y >= 0 && x < img.w && y < img.h) {
                    const size_t i = size_t(y) * size_t(img.w) + size_t(x);
                    img.r[i] = rr;
                    img.g[i] = gg;
                    img.b[i] = bb;
                }
            }
        }
    }
}

void SceneCanvas::band(int y0, int y1, float rr, float gg, float bb) {
    rect(0, y0, img.w, y1, rr, gg, bb);
}

bool EyeDataset::load(const std::string& dir, std::string& err) {
    images.clear();
    labels.clear();
    titles.clear();
    files.clear();
    std::string base = dir;
    while (!base.empty() && (base.back() == '/' || base.back() == '\\')) base.pop_back();
    std::ifstream f(base + "/manifest.jsonl");
    if (!f) { err = "cannot open manifest: " + base + "/manifest.jsonl"; return false; }
    std::string line;
    while (std::getline(f, line)) {
        if (line.size() < 8) continue;
        const std::string file = json_string(line, "file");
        const std::string label = json_string(line, "label");
        const std::string title = json_string(line, "title");
        if (file.empty() || label.empty()) continue;
        Image im;
        std::string perr;
        if (!load_ppm(base + "/" + file, im, perr)) { err = perr; return false; }
        images.push_back(std::move(im));
        labels.push_back(label);
        titles.push_back(title);
        files.push_back(file);
    }
    if (images.empty()) { err = "no images in manifest: " + base; return false; }
    return true;
}

std::string VisualResult::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"brightness\":" << brightness << ",\"contrast\":" << contrast << ",\"saturation\":" << saturation
      << ",\"pupil\":" << pupil << ",\"blink\":" << (blink ? "true" : "false")
      << ",\"ganglion_spikes\":" << ganglion_spikes << ",\"iprgc\":" << iprgc << ",\"lgn_gate\":" << lgn_gate
      << ",\"lgn_spikes\":" << lgn_spikes << ",\"v1_spikes\":" << v1_spikes << ",\"orient_energy\":[";
    for (int i = 0; i < 8; ++i) { if (i) o << ","; o << orient_energy[size_t(i)]; }
    o << "],\"pref_orientation\":" << pref_orientation << ",\"osi\":" << osi
      << ",\"mean_orientation_rad\":" << mean_orientation_rad
      << ",\"motion_dx\":" << motion_dx << ",\"motion_dy\":" << motion_dy << ",\"motion_speed\":" << motion_speed
      << ",\"motion_coherence\":" << motion_coherence << ",\"depth_disparity\":" << depth_disparity
      << ",\"color_dom\":[" << color_dom[0] << "," << color_dom[1] << "," << color_dom[2] << "]"
      << ",\"label\":\"" << jesc(label) << "\",\"confidence\":" << confidence << ",\"novelty\":" << novelty
      << ",\"top\":[";
    for (size_t i = 0; i < top.size(); ++i) {
        if (i) o << ",";
        o << "{\"label\":\"" << jesc(top[i].first) << "\",\"p\":" << top[i].second << "}";
    }
    o << "],\"saccade_x\":" << saccade_x << ",\"saccade_y\":" << saccade_y << ",\"saccade\":" << (saccade ? "true" : "false")
      << ",\"salience\":" << salience << ",\"v2_contour\":" << v2_contour << "}";
    return o.str();
}

VisualSystem::VisualSystem() = default;

void VisualSystem::init(int image_size, uint64_t seed) {
    size = image_size;
    grid = std::max(8, size / 4);
    kernel = 9;
    n_filters = 20;
    v1_rf.assign(size_t(n_filters) * size_t(kernel) * size_t(kernel), 0.0f);
    for (size_t i = 0; i < v1_rf.size(); ++i) {
        const float u = float(hash_u64(seed + i * 0x9E3779B97F4A7C15ull) >> 40) / 16777216.0f;
        v1_rf[i] = (u - 0.5f) * 0.4f;
    }
    filter_orient.assign(size_t(n_filters), 0.0f);
    filter_osi.assign(size_t(n_filters), 0.0f);
    for (int k = 0; k < n_filters; ++k) {
        kernel_stats(&v1_rf[size_t(k) * size_t(kernel) * size_t(kernel)], kernel, filter_orient[size_t(k)], filter_osi[size_t(k)]);
    }
    trained_v1 = false;
    trained_it = false;
    it_labels.clear();
    it_weights.clear();
    gaze_x = 0.5f;
    gaze_y = 0.5f;
    has_prev = false;
    prev_v1.clear();
    prev_lgn.clear();
}

void VisualSystem::train_v1(const std::vector<Image>& images, int patches_per_image, int epochs, uint64_t seed) {
    const int k = kernel, kk = k * k, nf = n_filters;
    for (int kf = 0; kf < nf; ++kf) {
        float* w = &v1_rf[size_t(kf) * size_t(kk)];
        float n = 0.0f;
        for (int i = 0; i < kk; ++i) n += w[i] * w[i];
        n = std::sqrt(std::max(n, 1e-9f));
        for (int i = 0; i < kk; ++i) w[i] /= n;
    }
    struct Patch { std::vector<float> x; };
    std::vector<std::vector<float>> patches;
    uint64_t rs = seed ^ 0x51A7C4ull;
    for (const Image& im0 : images) {
        const Image im = resize_image(im0, size, size);
        std::vector<float> lum(size_t(size) * size_t(size));
        for (int y = 0; y < size; ++y) for (int x = 0; x < size; ++x) lum[size_t(y) * size_t(size) + size_t(x)] = im.lum(x, y);
        std::vector<float> low;
        blur_sep(lum, low, size, size, 6.0f);
        for (int p = 0; p < patches_per_image; ++p) {
            rs = hash_u64(rs + uint64_t(p) * 0x9E3779B97F4A7C15ull + 1);
            const int cx = k / 2 + int((rs >> 16) % uint64_t(size - k));
            const int cy = k / 2 + int((rs >> 32) % uint64_t(size - k));
            std::vector<float> x(static_cast<size_t>(kk), 0.0f);
            float mean = 0.0f;
            for (int y = 0; y < k; ++y) {
                for (int xx = 0; xx < k; ++xx) {
                    const size_t idx = size_t(cy - k / 2 + y) * size_t(size) + size_t(cx - k / 2 + xx);
                    x[size_t(y) * k + xx] = lum[idx] - 0.85f * low[idx];
                    mean += x[size_t(y) * k + xx];
                }
            }
            mean /= float(kk);
            float var = 0.0f;
            for (float& v : x) { v -= mean; var += v * v; }
            const float sd = std::sqrt(var / float(kk));
            if (sd < 0.004f) continue;
            for (float& v : x) v /= sd;
            float nrm = 0.0f;
            for (float v : x) nrm += v * v;
            nrm = std::sqrt(std::max(nrm, 1e-9f));
            for (float& v : x) v /= nrm;
            patches.push_back(std::move(x));
        }
    }
    if (patches.empty()) return;
    std::vector<float> y(static_cast<size_t>(nf), 0.0f);
    std::vector<float> tmp(static_cast<size_t>(kk), 0.0f);
    std::vector<float> latest(static_cast<size_t>(kk), 0.0f);
    for (int ep = 0; ep < epochs; ++ep) {
        for (const auto& x : patches) {
            for (int a = 0; a < nf; ++a) {
                float s = 0.0f;
                const float* w = &v1_rf[size_t(a) * size_t(kk)];
                for (int i = 0; i < kk; ++i) s += w[i] * x[size_t(i)];
                y[size_t(a)] = s;
            }
            std::fill(latest.begin(), latest.end(), 0.0f);
            for (int a = 0; a < nf; ++a) {
                float ya = y[size_t(a)];
                if (std::fabs(ya) < 1e-6f) continue;
                for (int i = 0; i < kk; ++i) latest[size_t(i)] += ya * v1_rf[size_t(a) * size_t(kk) + size_t(i)];
                float* w = &v1_rf[size_t(a) * size_t(kk)];
                const float eta = 0.03f;
                for (int i = 0; i < kk; ++i) w[i] += eta * ya * (x[size_t(i)] - latest[size_t(i)]);
            }
            for (int a = 0; a < nf; ++a) {
                float* w = &v1_rf[size_t(a) * size_t(kk)];
                float n = 0.0f;
                for (int i = 0; i < kk; ++i) n += w[i] * w[i];
                n = std::sqrt(std::max(n, 1e-9f));
                if (n > 1e-6f) for (int i = 0; i < kk; ++i) w[i] /= n;
            }
        }
    }
    for (int a = 0; a < nf; ++a) {
        kernel_stats(&v1_rf[size_t(a) * size_t(kk)], k, filter_orient[size_t(a)], filter_osi[size_t(a)]);
        filter_orient[size_t(a)] = norm_angle_pi(filter_orient[size_t(a)]);
    }
    trained_v1 = true;
    (void)tmp;
}

std::vector<float> VisualSystem::retina(const Image& img0, const VisualParams& p, VisualResult& out) const {
    (void)p;
    const Image img = resize_image(img0, size, size);
    const size_t n = size_t(size) * size_t(size);
    std::vector<float> lum(n), cone_l(n), cone_m(n), cone_s(n);
    float mean_l = 0.0f, mean_sat = 0.0f, var = 0.0f;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const size_t i = size_t(y) * size_t(size) + size_t(x);
            const float rr = img.cr(x, y), gg = img.cg(x, y), bb = img.cb(x, y);
            lum[i] = 0.30f * rr + 0.59f * gg + 0.11f * bb;
            cone_l[i] = 0.60f * rr + 0.30f * gg + 0.10f * bb;
            cone_m[i] = 0.30f * rr + 0.55f * gg + 0.15f * bb;
            cone_s[i] = 0.10f * rr + 0.20f * gg + 0.70f * bb;
            mean_l += lum[i];
            mean_sat += img.sat(x, y);
        }
    }
    mean_l /= float(n);
    mean_sat /= float(n);
    for (size_t i = 0; i < n; ++i) var += (lum[i] - mean_l) * (lum[i] - mean_l);
    out.brightness = mean_l;
    out.contrast = std::sqrt(var / float(n));
    out.saturation = mean_sat;
    out.pupil = clampf2(1.10f - 0.62f * mean_l + 0.35f * p.arousal, 0.22f, 1.0f);
    std::vector<float> adapt;
    blur_sep(lum, adapt, size, size, 5.0f);
    std::vector<float> resp(n);
    for (size_t i = 0; i < n; ++i) {
        const float gain = clampf2(0.30f / (0.10f + 0.90f * adapt[i]), 0.35f, 4.0f);
        const float x = clamp01(lum[i]) * gain;
        resp[i] = x / (1.0f + x);
    }
    std::vector<float> horiz;
    blur_sep(resp, horiz, size, size, 3.0f);
    std::vector<float> on(n), off(n);
    for (size_t i = 0; i < n; ++i) {
        on[i] = std::max(0.0f, resp[i] - 0.85f * horiz[i]);
        off[i] = std::max(0.0f, 0.85f * horiz[i] - resp[i]);
    }
    std::vector<float> on_c, on_s, off_c, off_s;
    blur_sep(on, on_c, size, size, 0.7f);
    blur_sep(on, on_s, size, size, 2.6f);
    blur_sep(off, off_c, size, size, 0.7f);
    blur_sep(off, off_s, size, size, 2.6f);
    std::vector<float> center(n), surround(n), contrast_img(n);
    float spikes = 0.0f;
    const float step_s = std::max(1.0f, p.dt_ms) * 0.001f;
    for (size_t i = 0; i < n; ++i) {
        center[i] = on_c[i] + off_c[i];
        surround[i] = 0.5f * (on_s[i] + off_s[i]);
        const float dog = center[i] - 0.9f * surround[i];
        contrast_img[i] = dog;
        const float rate = std::max(0.0f, on_c[i] - on_s[i]) + std::max(0.0f, off_c[i] - off_s[i]);
        spikes += rate * step_s * 900.0f;
    }
    const float mc = std::max(mean_l, 1e-6f);
    out.color_dom[0] = 0.0f;
    out.color_dom[1] = 0.0f;
    out.color_dom[2] = 0.0f;
    float lr = 0.0f, lm = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        lr += cone_l[i] - cone_m[i];
        lm += cone_s[i] - 0.5f * (cone_l[i] + cone_m[i]);
    }
    out.color_dom[0] = clamp01(0.5f + 0.5f * (lr / n) / mc);
    out.color_dom[1] = clamp01(0.5f - 0.5f * (lm / n) / mc);
    out.color_dom[2] = clamp01(mean_l);
    out.ganglion_spikes = spikes;
    out.iprgc = mean_l;
    return contrast_img;
}

std::vector<float> VisualSystem::lgn(const std::vector<float>& ret, const VisualParams& p, VisualResult& out) const {
    float gate;
    if (p.sleep_stage >= 1 && p.sleep_stage <= 3) gate = 0.05f + 0.10f * (1.0f - float(p.sleep_stage) / 4.0f);
    else if (p.sleep_stage == 4) gate = 0.65f;
    else gate = clampf2(0.18f + 0.95f * p.arousal * (0.45f + 0.55f * p.acetylcholine), 0.08f, 1.30f);
    out.lgn_gate = gate;
    std::vector<float> g(ret.size());
    float s = 0.0f;
    for (size_t i = 0; i < ret.size(); ++i) {
        g[i] = ret[i] * gate;
        s += std::fabs(g[i]);
    }
    out.lgn_spikes = s * std::max(1.0f, p.dt_ms) * 0.001f * 700.0f;
    return g;
}

void VisualSystem::v1_encode(const std::vector<float>& lgn_img, const VisualParams& p, VisualResult& out, std::vector<float>* energy_map) const {
    const int G = grid, k = kernel, nf = n_filters;
    const int stride = std::max(1, size / G);
    std::vector<float> em(size_t(nf) * size_t(G) * size_t(G), 0.0f);
    float total = 0.0f;
    double c2 = 0.0, s2 = 0.0;
    for (int kf = 0; kf < nf; ++kf) {
        const float* w = &v1_rf[size_t(kf) * size_t(k) * size_t(k)];
        const float phi = filter_orient[size_t(kf)];
        for (int gy = 0; gy < G; ++gy) {
            for (int gx = 0; gx < G; ++gx) {
                const int cx = gx * stride + stride / 2;
                const int cy = gy * stride + stride / 2;
                float s = 0.0f;
                for (int y = 0; y < k; ++y) {
                    const int yy = clampi(cy - k / 2 + y, 0, size - 1);
                    for (int x = 0; x < k; ++x) {
                        const int xx = clampi(cx - k / 2 + x, 0, size - 1);
                        s += w[size_t(y) * k + x] * lgn_img[size_t(yy) * size_t(size) + size_t(xx)];
                    }
                }
                const float e = s * s;
                em[(size_t(kf) * G + size_t(gy)) * G + size_t(gx)] = e;
                total += e;
                c2 += double(e) * std::cos(2.0 * double(phi));
                s2 += double(e) * std::sin(2.0 * double(phi));
            }
        }
    }
    out.v1_spikes = std::sqrt(total / float(std::max(1, G * G))) * std::max(1.0f, p.dt_ms) * 0.001f * 3200.0f;
    out.orient_energy.fill(0.0f);
    for (int kf = 0; kf < nf; ++kf) {
        float sum = 0.0f;
        for (int i = 0; i < G * G; ++i) sum += em[(size_t(kf) * G + size_t(i))];
        const float phi = norm_angle_pi(filter_orient[size_t(kf)]);
        int bin = int(std::floor(phi / kPiF * float(kOrientBins) + 0.5f)) % kOrientBins;
        if (bin < 0) bin += kOrientBins;
        out.orient_energy[size_t(bin)] += sum;
    }
    float esum = 0.0f, emax = 0.0f;
    int best = 0;
    for (int i = 0; i < kOrientBins; ++i) {
        esum += out.orient_energy[size_t(i)];
        if (out.orient_energy[size_t(i)] > emax) { emax = out.orient_energy[size_t(i)]; best = i; }
    }
    out.pref_orientation = best;
    out.osi = esum > 1e-9f ? clamp01((emax - esum / float(kOrientBins)) / (emax + 1e-9f)) : 0.0f;
    out.mean_orientation_rad = norm_angle_pi(float(0.5 * std::atan2(s2, c2)));
    if (energy_map) *energy_map = std::move(em);
}

void VisualSystem::streams(const std::vector<float>& lgn_img, const std::vector<float>& v1_energy, const VisualParams& p, VisualResult& out) {
    const int G = grid, nf = n_filters;
    const size_t per = size_t(G) * size_t(G);
    float contour_acc = 0.0f;
    const int cg = std::max(2, G / 4);
    for (int cy = 0; cy < cg; ++cy) {
        for (int cx = 0; cx < cg; ++cx) {
            double c2 = 0.0, s2 = 0.0, tot = 0.0;
            const int y0 = cy * G / cg, y1 = (cy + 1) * G / cg;
            const int x0 = cx * G / cg, x1 = (cx + 1) * G / cg;
            for (int kf = 0; kf < nf; ++kf) {
                float s = 0.0f;
                for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) s += v1_energy[size_t(kf) * per + size_t(y) * G + x];
                const double phi = double(filter_orient[size_t(kf)]);
                c2 += double(s) * std::cos(2.0 * phi);
                s2 += double(s) * std::sin(2.0 * phi);
                tot += double(s);
            }
            if (tot > 1e-6) contour_acc += float(std::sqrt(c2 * c2 + s2 * s2) / tot);
        }
    }
    out.v2_contour = cg > 0 ? contour_acc / float(cg * cg) : 0.0f;
    out.motion_dx = 0.0f;
    out.motion_dy = 0.0f;
    out.motion_speed = 0.0f;
    out.motion_coherence = 0.0f;
    if (!v1_energy.empty() && prev_v1.size() == v1_energy.size() && p.sleep_stage == 0) {
        static const int dirs[8][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
        float best = -1.0f, sum = 0.0f, second = -1.0f;
        int bd = 0;
        const int span = 2;
        for (int d = 0; d < 8; ++d) {
            double corr = 0.0, na = 0.0, nb = 0.0;
            for (int kf = 0; kf < nf; ++kf) {
                for (int y = 0; y < G; ++y) {
                    for (int x = 0; x < G; ++x) {
                        const int sx = x + dirs[d][0] * span, sy = y + dirs[d][1] * span;
                        if (sx < 0 || sy < 0 || sx >= G || sy >= G) continue;
                        const float a = v1_energy[size_t(kf) * per + size_t(y) * G + x];
                        const float b = prev_v1[size_t(kf) * per + size_t(sy) * G + sx];
                        corr += double(a) * double(b);
                        na += double(a) * double(a);
                        nb += double(b) * double(b);
                    }
                }
            }
            const float sc = na > 1e-9 && nb > 1e-9 ? float(corr / std::sqrt(na * nb)) : 0.0f;
            sum += sc;
            if (sc > best) { second = best; best = sc; bd = d; } else if (sc > second) second = sc;
        }
        float diff = 0.0f, prevsum = 0.0f;
        for (size_t i = 0; i < v1_energy.size(); ++i) { diff += std::fabs(v1_energy[i] - prev_v1[i]); prevsum += prev_v1[i]; }
        out.motion_speed = prevsum > 1e-9f ? clamp01(diff / prevsum) : 0.0f;
        out.motion_coherence = clamp01(best - 0.5f * (second + (sum - best - second) / 6.0f));
        if (best > 0.25f && out.motion_speed > 0.03f) {
            out.motion_dx = -float(dirs[bd][0]);
            out.motion_dy = -float(dirs[bd][1]);
        }
    }
    if (p.sleep_stage == 0 && !v1_energy.empty()) {
        prev_v1 = v1_energy;
    }
    float sal = 0.0f;
    float sx = 0.0f, sy = 0.0f;
    double wsum = 0.0;
    for (int y = 0; y < G; ++y) {
        for (int x = 0; x < G; ++x) {
            float e = 0.0f;
            for (int kf = 0; kf < nf; ++kf) e += v1_energy[size_t(kf) * per + size_t(y) * G + x];
            const float w = e + 0.05f;
            wsum += double(w);
            sx += float(w * x);
            sy += float(w * y);
        }
    }
    sal = float(wsum / double(std::max(1, G * G)));
    out.salience = sal;
    float tx = wsum > 0.0 ? float(sx / wsum) / float(G - 1) : 0.5f;
    float ty = wsum > 0.0 ? float(sy / wsum) / float(G - 1) : 0.5f;
    const float dist = std::hypot(tx - gaze_x, ty - gaze_y);
    out.saccade = dist > 0.10f && sal > 1e-4f;
    if (out.saccade) { gaze_x = tx; gaze_y = ty; }
    out.saccade_x = gaze_x;
    out.saccade_y = gaze_y;
    (void)lgn_img;
}

std::vector<float> VisualSystem::features(const Image& img, const VisualParams& p) const {
    const int G = grid, nf = n_filters;
    const size_t per = size_t(G) * size_t(G);
    VisualResult tmp;
    std::vector<float> r = retina(img, p, tmp);
    std::vector<float> g = lgn(r, p, tmp);
    std::vector<float> em;
    v1_encode(g, p, tmp, &em);
    std::vector<float> feat;
    feat.reserve(128 + 64 + 48);
    const int C = 4;
    const float e_norm = 0.02f;
    for (int cy = 0; cy < C; ++cy) {
        for (int cx = 0; cx < C; ++cx) {
            const int y0 = cy * G / C, y1 = (cy + 1) * G / C;
            const int x0 = cx * G / C, x1 = (cx + 1) * G / C;
            float bin[kOrientBins]{};
            for (int kf = 0; kf < nf; ++kf) {
                int b = int(std::floor(norm_angle_pi(filter_orient[size_t(kf)]) / kPiF * float(kOrientBins) + 0.5f)) % kOrientBins;
                if (b < 0) b += kOrientBins;
                for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) bin[b] += em[size_t(kf) * per + size_t(y) * G + x];
            }
            for (int b = 0; b < kOrientBins; ++b) {
                feat.push_back(std::log1p(std::sqrt(std::max(0.0f, bin[b])) * 60.0f));
            }
        }
    }
    const Image im = resize_image(img, size, size);
    for (int by = 0; by < 8; ++by) {
        for (int bx = 0; bx < 8; ++bx) {
            float acc = 0.0f;
            int cnt = 0;
            for (int y = by * size / 8; y < (by + 1) * size / 8; ++y) {
                for (int x = bx * size / 8; x < (bx + 1) * size / 8; ++x) {
                    acc += std::fabs(g[size_t(y) * size_t(size) + size_t(x)]);
                    ++cnt;
                }
            }
            const float cx = float(bx * size / 8 + (bx + 1) * size / 8) * 0.5f;
            const float cy = float(by * size / 8 + (by + 1) * size / 8) * 0.5f;
            const float lum = im.lum(clampi(int(cx), 0, size - 1), clampi(int(cy), 0, size - 1));
            feat.push_back(std::log1p(acc * 10.0f) + 2.0f * lum);
        }
    }
    for (int by = 0; by < 8; ++by) {
        for (int bx = 0; bx < 8; ++bx) {
            float rr = 0.0f, gg = 0.0f, bb = 0.0f;
            int cnt = 0;
            for (int y = by * size / 8; y < (by + 1) * size / 8; ++y) {
                for (int x = bx * size / 8; x < (bx + 1) * size / 8; ++x) {
                    rr += im.cr(x, y); gg += im.cg(x, y); bb += im.cb(x, y);
                    ++cnt;
                }
            }
            feat.push_back(rr / float(cnt));
            feat.push_back(gg / float(cnt));
            feat.push_back(bb / float(cnt));
        }
    }
    auto norm_block = [&](size_t lo, size_t hi, float gain) {
        float mean = 0.0f;
        for (size_t i = lo; i < hi; ++i) mean += feat[i];
        mean /= float(hi - lo);
        float var = 0.0f;
        for (size_t i = lo; i < hi; ++i) var += (feat[i] - mean) * (feat[i] - mean);
        const float sd = std::sqrt(var / float(hi - lo)) + 1e-5f;
        for (size_t i = lo; i < hi; ++i) feat[i] = (feat[i] - mean) / sd * gain;
    };
    norm_block(0, 128, 0.50f);
    norm_block(128, 192, 0.40f);
    norm_block(192, 384, 0.45f);
    float nrm = 0.0f;
    for (float v : feat) nrm += v * v;
    nrm = std::sqrt(std::max(nrm, 1e-9f));
    for (float& v : feat) v /= nrm;
    (void)e_norm;
    return feat;
}

void VisualSystem::train_objects(const std::vector<Image>& images, const std::vector<std::string>& labels) {
    it_labels.clear();
    it_ex_labels.clear();
    it_weights.clear();
    VisualParams p;
    for (size_t i = 0; i < images.size() && i < labels.size(); ++i) {
        const std::vector<float> f = features(images[i], p);
        bool seen = false;
        for (const auto& l : it_labels) if (l == labels[i]) seen = true;
        if (!seen) it_labels.push_back(labels[i]);
        std::vector<float> w = f;
        float n = 0.0f;
        for (float v : w) n += v * v;
        n = std::sqrt(std::max(n, 1e-9f));
        for (float& v : w) v /= n;
        it_weights.push_back(std::move(w));
        it_ex_labels.push_back(labels[i]);
    }
    trained_it = true;
}

void VisualSystem::infer_objects(const std::vector<float>& feat, VisualResult& out) const {
    out.label.clear();
    out.confidence = 0.0f;
    out.novelty = 1.0f;
    out.top.clear();
    if (!trained_it || it_weights.empty() || feat.empty()) return;
    std::vector<float> best(it_labels.size(), -1.0f);
    std::vector<float> bsum(it_labels.size(), -10.0f);
    for (size_t k = 0; k < it_weights.size(); ++k) {
        float s = 0.0f;
        for (size_t j = 0; j < feat.size() && j < it_weights[k].size(); ++j) s += feat[j] * it_weights[k][j];
        size_t li = 0;
        for (size_t t = 0; t < it_labels.size(); ++t) if (it_labels[t] == it_ex_labels[k]) { li = t; break; }
        if (s > best[li]) best[li] = s;
        bsum[li] = std::max(bsum[li], std::log1p(std::exp(0.0f)) * 0.0f + s);
    }
    size_t top_i = 0;
    float maxs = -1e9f;
    for (size_t t = 0; t < it_labels.size(); ++t) if (best[t] > maxs) { maxs = best[t]; top_i = t; }
    float z = 0.0f;
    std::vector<float> probs(it_labels.size(), 0.0f);
    for (size_t t = 0; t < it_labels.size(); ++t) {
        probs[t] = std::exp(9.0f * (best[t] - maxs));
        z += probs[t];
    }
    for (float& p : probs) p /= z;
    out.label = it_labels[top_i];
    out.confidence = probs[top_i];
    out.novelty = clamp01(1.0f - maxs);
    std::vector<size_t> ord(it_labels.size());
    for (size_t t = 0; t < ord.size(); ++t) ord[t] = t;
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return probs[a] > probs[b]; });
    const size_t nt = std::min<size_t>(ord.size(), 3);
    for (size_t i = 0; i < nt; ++i) out.top.emplace_back(it_labels[ord[i]], probs[ord[i]]);
    (void)bsum;
}

void VisualSystem::train(const EyeDataset& ds) {
    init(ds.images.empty() ? 64 : ds.images.front().w, 2026);
    train_v1(ds.images, 48, 6, 0xB10E5ull);
    train_objects(ds.images, ds.labels);
}

VisualResult VisualSystem::see(const Image& left, const Image* right, const VisualParams& p) {
    if (v1_rf.empty()) init(left.w, 2026);
    VisualResult out;
    std::vector<float> rl = retina(left, p, out);
    std::vector<float> g = lgn(rl, p, out);
    std::vector<float> em;
    if (out.lgn_gate > 0.12f) {
        v1_encode(g, p, out, &em);
        streams(g, em, p, out);
        const std::vector<float> feat = features(left, p);
        infer_objects(feat, out);
    } else {
        out.v1_spikes = 0.0f;
        out.orient_energy.fill(0.0f);
        out.osi = 0.0f;
        out.mean_orientation_rad = 0.0f;
        out.v2_contour = 0.0f;
        prev_v1.clear();
    }
    out.depth_disparity = 0.0f;
    if (right && out.lgn_gate > 0.12f) {
        const Image rr = resize_image(*right, size, size);
        const Image ll = resize_image(left, size, size);
        std::vector<float> lumL(size_t(size) * size_t(size)), lumR(size_t(size) * size_t(size));
        float mR = 0.0f;
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                lumR[size_t(y) * size_t(size) + size_t(x)] = rr.lum(x, y);
                mR += rr.lum(x, y);
            }
        }
        (void)mR;
        VisualResult tmpR;
        VisualParams pr = p;
        std::vector<float> rrg = retina(rr, pr, tmpR);
        float best = -1e9f;
        int bestd = 0;
        for (int d = -4; d <= 4; ++d) {
            double corr = 0.0, na = 0.0, nb = 0.0;
            for (int y = 0; y < size; ++y) {
                for (int x = 0; x < size; ++x) {
                    const int sx = x + d;
                    if (sx < 0 || sx >= size) continue;
                    const float a = g[size_t(y) * size_t(size) + size_t(x)];
                    const float b = rrg[size_t(y) * size_t(size) + size_t(sx)];
                    corr += double(a) * double(b);
                    na += double(a) * double(a);
                    nb += double(b) * double(b);
                }
            }
            const float sc = na > 1e-12 && nb > 1e-12 ? float(corr / std::sqrt(na * nb)) : 0.0f;
            if (sc > best) { best = sc; bestd = d; }
        }
        out.depth_disparity = float(bestd);
        (void)ll;
        (void)lumL;
    }
    out.blink = has_prev && std::fabs(out.brightness - prev_brightness) > 0.35f;
    prev_brightness = out.brightness;
    has_prev = true;
    return out;
}

}
