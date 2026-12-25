#include "biobrain/tinynet.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace bio {

namespace {
float frand(uint64_t& s) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return float(double((s >> 33) & 0x7fffffff) / double(0x7fffffff)) * 2.0f - 1.0f;
}
}

void TinyNet::init(const std::vector<int>& layer_dims, int output_kind, uint64_t seed, float init_scale) {
    dims = layer_dims;
    out_kind = output_kind;
    layers.clear();
    acts.clear();
    step_count = 0;
    uint64_t s = seed | 1ull;
    for (size_t i = 0; i + 1 < dims.size(); ++i) {
        Layer L;
        L.n_in = dims[i];
        L.n_out = dims[i + 1];
        const float sc = init_scale > 0.0f ? init_scale : std::sqrt(6.0f / float(L.n_in + L.n_out));
        L.W.resize(size_t(L.n_in) * size_t(L.n_out));
        for (float& w : L.W) w = frand(s) * sc;
        L.b.assign(size_t(L.n_out), 0.0f);
        L.gW.assign(L.W.size(), 0.0f);
        L.gb.assign(L.b.size(), 0.0f);
        L.mW.assign(L.W.size(), 0.0f);
        L.vW.assign(L.W.size(), 0.0f);
        L.mb.assign(L.b.size(), 0.0f);
        L.vb.assign(L.b.size(), 0.0f);
        layers.push_back(std::move(L));
    }
    acts.assign(layers.size() + 1, {});
    acts[0].assign(size_t(dims[0]), 0.0f);
}

float TinyNet::activate(const std::vector<float>& z, std::vector<float>& a, int l) const {
    if (l + 1 == int(layers.size()) && out_kind == Softmax) {
        softmax(z, a);
        return 0.0f;
    }
    a.resize(z.size());
    if (l + 1 == int(layers.size()) && out_kind == Linear) {
        a = z;
        return 0.0f;
    }
    for (size_t i = 0; i < z.size(); ++i) a[i] = std::tanh(z[i]);
    return 0.0f;
}

void TinyNet::softmax(const std::vector<float>& z, std::vector<float>& a) const {
    a.resize(z.size());
    if (z.empty()) return;
    float mx = z[0];
    for (float v : z) mx = std::max(mx, v);
    float sum = 0.0f;
    for (size_t i = 0; i < z.size(); ++i) { a[i] = std::exp(z[i] - mx); sum += a[i]; }
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (float& v : a) v *= inv;
}

const std::vector<float>& TinyNet::forward(const std::vector<float>& x) {
    if (acts.size() != layers.size() + 1) acts.assign(layers.size() + 1, {});
    acts[0] = x;
    for (size_t l = 0; l < layers.size(); ++l) {
        const Layer& L = layers[l];
        const std::vector<float>& in = acts[l];
        std::vector<float> z(size_t(L.n_out), 0.0f);
        for (int o = 0; o < L.n_out; ++o) {
            float acc = L.b[size_t(o)];
            const float* w = &L.W[size_t(o) * size_t(L.n_in)];
            for (int i = 0; i < L.n_in; ++i) acc += w[i] * in[size_t(i)];
            z[size_t(o)] = acc;
        }
        activate(z, acts[l + 1], int(l));
    }
    return acts.back();
}

std::vector<float> TinyNet::eval(const std::vector<float>& x) const {
    std::vector<float> cur = x;
    for (size_t l = 0; l < layers.size(); ++l) {
        const Layer& L = layers[l];
        std::vector<float> z(size_t(L.n_out), 0.0f);
        for (int o = 0; o < L.n_out; ++o) {
            float acc = L.b[size_t(o)];
            const float* w = &L.W[size_t(o) * size_t(L.n_in)];
            for (int i = 0; i < L.n_in; ++i) acc += w[i] * cur[size_t(i)];
            z[size_t(o)] = acc;
        }
        std::vector<float> a;
        activate(z, a, int(l));
        cur = std::move(a);
    }
    return cur;
}

void TinyNet::backward_from_out_grad(const std::vector<float>& dz_out, float lr) {
    std::vector<float> dz = dz_out;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    ++step_count;
    const float bc1 = 1.0f - std::pow(b1, float(step_count));
    const float bc2 = 1.0f - std::pow(b2, float(step_count));
    for (int l = int(layers.size()) - 1; l >= 0; --l) {
        Layer& L = layers[size_t(l)];
        const std::vector<float>& in = acts[size_t(l)];
        std::vector<float> din(size_t(L.n_in), 0.0f);
        for (int o = 0; o < L.n_out; ++o) {
            const float g = dz[size_t(o)];
            float* gw = &L.gW[size_t(o) * size_t(L.n_in)];
            const float* w = &L.W[size_t(o) * size_t(L.n_in)];
            for (int i = 0; i < L.n_in; ++i) gw[i] = g * in[size_t(i)];
            L.gb[size_t(o)] = g;
            for (int i = 0; i < L.n_in; ++i) din[size_t(i)] += w[i] * g;
        }
        for (size_t k = 0; k < L.W.size(); ++k) {
            const float g = L.gW[k];
            L.mW[k] = b1 * L.mW[k] + (1.0f - b1) * g;
            L.vW[k] = b2 * L.vW[k] + (1.0f - b2) * g * g;
            L.W[k] -= lr * (L.mW[k] / bc1) / (std::sqrt(L.vW[k] / bc2) + eps);
        }
        for (size_t k = 0; k < L.b.size(); ++k) {
            const float g = L.gb[k];
            L.mb[k] = b1 * L.mb[k] + (1.0f - b1) * g;
            L.vb[k] = b2 * L.vb[k] + (1.0f - b2) * g * g;
            L.b[k] -= lr * (L.mb[k] / bc1) / (std::sqrt(L.vb[k] / bc2) + eps);
        }
        if (l == 0) break;
        const std::vector<float>& a_prev = acts[size_t(l)];
        std::vector<float> dz_prev(size_t(L.n_in), 0.0f);
        for (int i = 0; i < L.n_in; ++i) {
            const bool last_prev = (l - 1) + 1 == int(layers.size());
            const bool linear_prev = last_prev && out_kind == Linear;
            const float d = linear_prev ? 1.0f : (1.0f - a_prev[size_t(i)] * a_prev[size_t(i)]);
            dz_prev[size_t(i)] = din[size_t(i)] * d;
        }
        dz = std::move(dz_prev);
    }
}

float TinyNet::train_mse(const std::vector<float>& x, const std::vector<float>& target, float lr) {
    const std::vector<float>& a = forward(x);
    std::vector<float> dz(a.size(), 0.0f);
    float loss = 0.0f;
    const size_t n = std::min(a.size(), target.size());
    for (size_t i = 0; i < n; ++i) {
        const float d = a[i] - target[i];
        loss += d * d;
        float g = 2.0f * d / float(n);
        if (out_kind == Tanh) g *= (1.0f - a[i] * a[i]);
        dz[i] = g;
    }
    backward_from_out_grad(dz, lr);
    return loss / float(std::max<size_t>(1, n));
}

float TinyNet::train_value(const std::vector<float>& x, float target, float lr) {
    const std::vector<float>& a = forward(x);
    if (a.empty()) return 0.0f;
    const float d = a[0] - target;
    std::vector<float> dz(a.size(), 0.0f);
    dz[0] = 2.0f * d;
    backward_from_out_grad(dz, lr);
    return d * d;
}

float TinyNet::train_policy(const std::vector<float>& x, int action, float advantage, float lr, float ent_coef) {
    const std::vector<float>& p = forward(x);
    if (action < 0 || action >= int(p.size())) return 0.0f;
    std::vector<float> dz(p.size(), 0.0f);
    float logp = 0.0f;
    for (size_t i = 0; i < p.size(); ++i) {
        const float onehot = int(i) == action ? 1.0f : 0.0f;
        float g = advantage * (p[i] - onehot);
        if (ent_coef > 0.0f) {
            const float H = policy_entropy(p);
            const float logpi = std::log(std::max(1e-8f, p[i]));
            g += ent_coef * p[i] * (logpi + H);
        }
        dz[i] = g;
    }
    logp = std::log(std::max(1e-8f, p[size_t(action)]));
    backward_from_out_grad(dz, lr);
    return logp;
}

float TinyNet::policy_entropy(const std::vector<float>& probs) const {
    float h = 0.0f;
    for (float p : probs) if (p > 1e-8f) h -= p * std::log(p);
    return h;
}

float TinyNet::param_norm() const {
    double s = 0.0;
    for (const auto& L : layers) for (float w : L.W) s += double(w) * double(w);
    return float(std::sqrt(s));
}

int TinyNet::n_params() const {
    int n = 0;
    for (const auto& L : layers) n += L.n_in * L.n_out + L.n_out;
    return n;
}

std::string TinyNet::save() const {
    std::ostringstream o;
    o << "TINYNET 1 " << out_kind << " " << dims.size();
    for (int d : dims) o << " " << d;
    o << "\n";
    char buf[64];
    for (const auto& L : layers) {
        for (float w : L.W) { std::snprintf(buf, sizeof(buf), "%.8g ", double(w)); o << buf; }
        o << "\n";
        for (float b : L.b) { std::snprintf(buf, sizeof(buf), "%.8g ", double(b)); o << buf; }
        o << "\n";
    }
    return o.str();
}

bool TinyNet::load(const std::string& text) {
    std::istringstream is(text);
    std::string tag;
    int ver = 0, kind = 0, nl = 0;
    if (!(is >> tag >> ver >> kind >> nl) || tag != "TINYNET" || ver != 1 || nl < 2 || nl > 16) return false;
    std::vector<int> d(static_cast<size_t>(nl));
    for (int& v : d) { if (!(is >> v) || v <= 0 || v > 4096) return false; }
    TinyNet fresh;
    fresh.init(d, kind, 1, 0.01f);
    for (auto& L : fresh.layers) {
        for (float& w : L.W) { std::string t; if (!(is >> t)) return false; w = std::strtof(t.c_str(), nullptr); }
        for (float& b : L.b) { std::string t; if (!(is >> t)) return false; b = std::strtof(t.c_str(), nullptr); }
    }
    *this = std::move(fresh);
    return true;
}

}
