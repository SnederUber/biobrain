#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

namespace bio {

inline float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03ffu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

inline uint16_t float_to_half(float f) {
    uint32_t bits = std::bit_cast<uint32_t>(f);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = int32_t((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x007fffffu;
    if (((bits >> 23) & 0xffu) == 0xffu) {
        if (mant != 0) {
            uint16_t payload = uint16_t(mant >> 13);
            return uint16_t(sign | 0x7c00u | payload | (payload == 0 ? 1u : 0u));
        }
        return uint16_t(sign | 0x7c00u);
    }
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half_mant & 1u))) {
            ++half_mant;
        }
        return uint16_t(sign | half_mant);
    }
    if (exp >= 31) {
        return uint16_t(sign | 0x7c00u);
    }
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        ++half_mant;
        if (half_mant == 0x0400u) {
            half_mant = 0;
            ++exp;
            if (exp >= 31) return uint16_t(sign | 0x7c00u);
        }
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | half_mant);
}

struct Half {
    uint16_t bits = 0;
    Half() = default;
    explicit Half(float v) : bits(float_to_half(v)) {}
    explicit Half(uint16_t b) : bits(b) {}
    float value() const { return half_to_float(bits); }
    operator float() const { return half_to_float(bits); }
    Half& operator=(float v) {
        bits = float_to_half(v);
        return *this;
    }
};

}
