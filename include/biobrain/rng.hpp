#pragma once

#include <cmath>
#include <cstdint>

namespace bio {

struct Rng {
    uint64_t s[4];

    explicit Rng(uint64_t seed = 1) {
        uint64_t x = seed + 0x9e3779b97f4a7c15ull;
        for (int i = 0; i < 4; ++i) {
            x += 0x9e3779b97f4a7c15ull;
            uint64_t z = x;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            s[i] = z ^ (z >> 31);
        }
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next() {
        uint64_t result = rotl(s[1] * 5, 7) * 9;
        uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline uint32_t u32() { return uint32_t(next() >> 32); }
    inline uint32_t below(uint32_t n) { return n == 0 ? 0 : uint32_t(next() % n); }
    inline float uniform() { return float((next() >> 40) & 0xffffffu) / float(1u << 24); }
    inline float uniform(float a, float b) { return a + (b - a) * uniform(); }
    inline bool chance(float p) { return uniform() < p; }

    inline float normal() {
        float u1 = uniform();
        float u2 = uniform();
        if (u1 < 1e-7f) u1 = 1e-7f;
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }

    inline float normal(float mu, float sigma) { return mu + sigma * normal(); }
    inline int poisson(float lambda) {
        if (lambda <= 0.0f) return 0;
        if (lambda > 30.0f) {
            return int(lambda + std::sqrt(lambda) * normal() + 0.5f);
        }
        float l = std::exp(-lambda);
        float p = 1.0f;
        int k = 0;
        do {
            ++k;
            p *= uniform();
        } while (p > l);
        return k - 1;
    }
};

}
