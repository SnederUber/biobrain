#pragma once

#include <cstdint>
#include <cmath>
#include "types.hpp"

#if defined(__CUDACC__)
#define BIO_HD __host__ __device__
#else
#define BIO_HD
#endif

namespace bio {

constexpr float ENa = 50.0f;
constexpr float EK = -90.0f;
constexpr float ECa = 120.0f;
constexpr float EAMPA = 0.0f;
constexpr float ENMDA = 0.0f;
constexpr float EGABAA = -80.0f;
constexpr float EGABAB = -95.0f;
constexpr float kDtFine = 0.05f;
constexpr float kDtCoarse = 0.5f;
constexpr int kSubstepsFine = 10;
constexpr float kSpikeThresholdMv = -20.0f;
constexpr float kSynAmpaDecayMs = 4.0f;
constexpr float kSynNmdaDecayMs = 110.0f;
constexpr float kSynGabaADecayMs = 9.0f;
constexpr float kSynGabaBDecayMs = 140.0f;
constexpr float kNmdaMgMm = 1.0f;

constexpr int kRateN = 1024;
constexpr float kRateMin = -120.0f;
constexpr float kRateMax = 104.0f;

struct RateTable {
    float am[kRateN];
    float bm[kRateN];
    float ah[kRateN];
    float bh[kRateN];
    float an[kRateN];
    float bn[kRateN];
};

inline void raw_rates(float v, float& am, float& bm, float& ah, float& bh, float& an, float& bn) {
    float xm = v + 40.0f;
    am = (std::fabs(xm) < 1e-4f) ? 1.0f : 0.1f * xm / (1.0f - std::exp(-xm / 10.0f));
    bm = 4.0f * std::exp(-(v + 65.0f) / 18.0f);
    ah = 0.07f * std::exp(-(v + 65.0f) / 20.0f);
    bh = 1.0f / (1.0f + std::exp(-(v + 35.0f) / 10.0f));
    float xn = v + 55.0f;
    an = (std::fabs(xn) < 1e-4f) ? 0.1f : 0.01f * xn / (1.0f - std::exp(-xn / 10.0f));
    bn = 0.125f * std::exp(-(v + 65.0f) / 80.0f);
}

inline void build_rate_table(RateTable& tbl) {
    for (int i = 0; i < kRateN; ++i) {
        float v = kRateMin + (kRateMax - kRateMin) * (float(i) / float(kRateN - 1));
        raw_rates(v, tbl.am[i], tbl.bm[i], tbl.ah[i], tbl.bh[i], tbl.an[i], tbl.bn[i]);
    }
}

BIO_HD inline void sample_rate_table(const RateTable& tbl, float v, float& am, float& bm, float& ah, float& bh, float& an, float& bn) {
    float x = (v - kRateMin) * (float(kRateN - 1) / (kRateMax - kRateMin));
    if (x < 0.0f) x = 0.0f;
    if (x > float(kRateN - 1)) x = float(kRateN - 1);
    int i0 = int(x);
    int i1 = i0 + 1 < kRateN ? i0 + 1 : i0;
    float f = x - float(i0);
    am = tbl.am[i0] + (tbl.am[i1] - tbl.am[i0]) * f;
    bm = tbl.bm[i0] + (tbl.bm[i1] - tbl.bm[i0]) * f;
    ah = tbl.ah[i0] + (tbl.ah[i1] - tbl.ah[i0]) * f;
    bh = tbl.bh[i0] + (tbl.bh[i1] - tbl.bh[i0]) * f;
    an = tbl.an[i0] + (tbl.an[i1] - tbl.an[i0]) * f;
    bn = tbl.bn[i0] + (tbl.bn[i1] - tbl.bn[i0]) * f;
}

constexpr int kGateN = 1024;
constexpr float kGateMin = -120.0f;
constexpr float kGateMax = 70.0f;

struct GateTable {
    float minf[kGateN];
    float mfac[kGateN];
    float hinf[kGateN];
    float hfac[kGateN];
    float ninf[kGateN];
    float nfac[kGateN];
    float cinf[kGateN];
    float cfac[kGateN];
};

inline void build_gate_table(GateTable& t, float dt) {
    for (int i = 0; i < kGateN; ++i) {
        float v = kGateMin + (kGateMax - kGateMin) * (float(i) / float(kGateN - 1));
        float am, bm, ah, bh, an, bn;
        raw_rates(v, am, bm, ah, bh, an, bn);
        float tm = 1.0f / (am + bm);
        float th = 1.0f / (ah + bh);
        float tn = 1.0f / (an + bn);
        t.minf[i] = am * tm;
        t.mfac[i] = 1.0f - std::exp(-dt / tm);
        t.hinf[i] = ah * th;
        t.hfac[i] = 1.0f - std::exp(-dt / th);
        t.ninf[i] = an * tn;
        t.nfac[i] = 1.0f - std::exp(-dt / tn);
        t.cinf[i] = 1.0f / (1.0f + std::exp(-(v + 15.0f) / 7.0f));
        t.cfac[i] = 1.0f - std::exp(-dt / 8.0f);
    }
}

inline const GateTable& gate_table_fine() {
    static const GateTable t = []() { GateTable x{}; build_gate_table(x, kDtFine); return x; }();
    return t;
}

inline const GateTable& gate_table_coarse() {
    static const GateTable t = []() { GateTable x{}; build_gate_table(x, kDtCoarse); return x; }();
    return t;
}

inline const GateTable& gate_table_for(bool fine_step) {
    return fine_step ? gate_table_fine() : gate_table_coarse();
}

BIO_HD inline float mg_block(float v) {
    float x = -0.062f * v;
    if (x > 40.0f) x = 40.0f;
    float d = 1.0f + kNmdaMgMm / 3.57f * expf(x);
    return 1.0f / d;
}

BIO_HD inline float nmda_scale() {
    return 4.5f;
}

BIO_HD inline float rate_to_gain(float r) {
    if (r < 0.0f) r = 0.0f;
    if (r > 260.0f) r = 260.0f;
    return r / 260.0f;
}

struct CellProfile {
    float area[kComps];
    float gna[kComps];
    float gk[kComps];
    float gca[kComps];
    float gkca[kComps];
    float gl[kComps];
    float gax[3];
    float cm_spec;
    float el;
};

inline CellProfile base_profile() {
    CellProfile p{};
    p.area[SOMA] = 600.0f;
    p.area[AIS] = 45.0f;
    p.area[BASAL] = 385.0f;
    p.area[APICAL] = 490.0f;
    p.gna[SOMA] = 120.0f;
    p.gna[AIS] = 500.0f;
    p.gna[BASAL] = 40.0f;
    p.gna[APICAL] = 45.0f;
    p.gk[SOMA] = 13.5f;
    p.gk[AIS] = 49.5f;
    p.gk[BASAL] = 6.75f;
    p.gk[APICAL] = 8.1f;
    p.gca[SOMA] = 2.0f;
    p.gca[AIS] = 0.0f;
    p.gca[BASAL] = 4.0f;
    p.gca[APICAL] = 5.0f;
    p.gkca[SOMA] = 2.0f;
    p.gkca[AIS] = 0.0f;
    p.gkca[BASAL] = 6.0f;
    p.gkca[APICAL] = 6.0f;
    p.gl[SOMA] = 0.3f;
    p.gl[AIS] = 0.5f;
    p.gl[BASAL] = 0.3f;
    p.gl[APICAL] = 0.3f;
    p.gax[0] = 0.06f;
    p.gax[1] = 0.025f;
    p.gax[2] = 0.018f;
    p.cm_spec = 1.0f;
    p.el = -65.0f;
    return p;
}

inline CellProfile cell_profile(CellClass cc) {
    CellProfile p = base_profile();
    switch (cc) {
        case CellClass::Pyramidal:
            break;
        case CellClass::Generic:
            break;
        case CellClass::Neuromodulatory:
            p.el = -64.0f;
            break;
        case CellClass::Interneuron:
            p.area[SOMA] = 420.0f;
            p.area[BASAL] = 600.0f;
            p.area[APICAL] = 500.0f;
            p.gna[SOMA] = 200.0f;
            p.gk[SOMA] = 40.0f;
            p.gna[AIS] = 640.0f;
            p.gk[AIS] = 130.0f;
            p.gna[BASAL] = 70.0f;
            p.gk[BASAL] = 26.0f;
            p.gna[APICAL] = 70.0f;
            p.gk[APICAL] = 26.0f;
            p.gca[BASAL] = 1.5f;
            p.gca[APICAL] = 1.5f;
            p.gkca[BASAL] = 2.0f;
            p.gkca[APICAL] = 2.0f;
            p.gax[0] = 0.05f;
            p.gax[1] = 0.012f;
            p.gax[2] = 0.012f;
            p.el = -64.0f;
            break;
        case CellClass::ThalamicRelay:
        case CellClass::SensoryRelay:
            p.gna[SOMA] = 150.0f;
            p.gk[SOMA] = 30.8f;
            p.gca[SOMA] = 5.0f;
            p.gkca[SOMA] = 2.0f;
            p.gna[AIS] = 563.0f;
            p.gk[AIS] = 64.1f;
            p.gna[BASAL] = 55.0f;
            p.gk[BASAL] = 13.0f;
            p.gca[BASAL] = 4.0f;
            p.gna[APICAL] = 55.0f;
            p.gk[APICAL] = 13.0f;
            p.gca[APICAL] = 4.0f;
            p.gkca[BASAL] = 3.0f;
            p.gkca[APICAL] = 3.0f;
            p.el = -68.0f;
            break;
        case CellClass::HippPyramidal:
            p.area[BASAL] = 550.0f;
            p.area[APICAL] = 650.0f;
            p.gk[SOMA] = 13.5f;
            p.gk[AIS] = 49.5f;
            p.gk[BASAL] = 7.0f;
            p.gk[APICAL] = 8.0f;
            p.gca[SOMA] = 3.0f;
            p.gca[BASAL] = 4.0f;
            p.gca[APICAL] = 5.0f;
            p.gkca[SOMA] = 1.0f;
            p.gkca[BASAL] = 2.5f;
            p.gkca[APICAL] = 2.5f;
            p.el = -64.0f;
            break;
        case CellClass::HippGranule:
            p.area[SOMA] = 260.0f;
            p.area[BASAL] = 420.0f;
            p.area[APICAL] = 520.0f;
            p.gna[SOMA] = 130.0f;
            p.gk[SOMA] = 12.0f;
            p.gna[AIS] = 520.0f;
            p.gk[AIS] = 55.0f;
            p.gk[BASAL] = 6.0f;
            p.gk[APICAL] = 6.0f;
            p.gca[BASAL] = 1.0f;
            p.gca[APICAL] = 1.0f;
            p.gkca[BASAL] = 1.0f;
            p.gkca[APICAL] = 1.0f;
            p.gax[0] = 0.035f;
            p.gax[1] = 0.010f;
            p.gax[2] = 0.010f;
            p.el = -68.0f;
            break;
        case CellClass::Purkinje:
            p.area[SOMA] = 900.0f;
            p.area[BASAL] = 600.0f;
            p.area[APICAL] = 700.0f;
            p.gk[SOMA] = 13.5f;
            p.gk[AIS] = 49.5f;
            p.gk[BASAL] = 8.0f;
            p.gk[APICAL] = 8.0f;
            p.gca[SOMA] = 4.0f;
            p.gca[BASAL] = 5.0f;
            p.gca[APICAL] = 5.0f;
            p.gkca[SOMA] = 2.0f;
            p.gkca[BASAL] = 3.0f;
            p.gkca[APICAL] = 3.0f;
            p.gax[0] = 0.06f;
            p.gax[1] = 0.03f;
            p.gax[2] = 0.025f;
            p.el = -63.0f;
            break;
        case CellClass::CerebellarGranule:
            p.area[SOMA] = 160.0f;
            p.area[AIS] = 25.0f;
            p.area[BASAL] = 90.0f;
            p.area[APICAL] = 80.0f;
            p.gna[SOMA] = 90.0f;
            p.gk[SOMA] = 20.0f;
            p.gna[AIS] = 460.0f;
            p.gk[AIS] = 100.0f;
            p.gk[BASAL] = 12.0f;
            p.gk[APICAL] = 12.0f;
            p.gca[BASAL] = 1.5f;
            p.gca[APICAL] = 1.5f;
            p.gkca[BASAL] = 2.0f;
            p.gkca[APICAL] = 2.0f;
            p.gax[0] = 0.02f;
            p.gax[1] = 0.004f;
            p.gax[2] = 0.004f;
            p.el = -67.0f;
            break;
        case CellClass::Msn:
            p.gna[SOMA] = 105.0f;
            p.gk[SOMA] = 10.8f;
            p.gca[SOMA] = 2.0f;
            p.gkca[SOMA] = 2.0f;
            p.gna[AIS] = 480.0f;
            p.gk[AIS] = 45.0f;
            p.gk[BASAL] = 5.4f;
            p.gk[APICAL] = 5.4f;
            p.gca[BASAL] = 2.5f;
            p.gca[APICAL] = 2.5f;
            p.gkca[BASAL] = 4.0f;
            p.gkca[APICAL] = 4.0f;
            p.el = -70.0f;
            break;
        case CellClass::Motor:
            p.area[SOMA] = 1000.0f;
            p.area[BASAL] = 600.0f;
            p.area[APICAL] = 650.0f;
            p.gna[SOMA] = 135.0f;
            p.gk[SOMA] = 12.6f;
            p.gna[AIS] = 520.0f;
            p.gk[AIS] = 42.75f;
            p.gk[BASAL] = 5.4f;
            p.gk[APICAL] = 5.4f;
            p.gax[0] = 0.08f;
            p.gax[1] = 0.03f;
            p.gax[2] = 0.025f;
            p.el = -64.0f;
            break;
        default:
            break;
    }
    return p;
}

inline float density_to_us(float density_ms_cm2, float area_um2) {
    return density_ms_cm2 * 1.0e-5f * area_um2;
}

inline float area_to_nf(float area_um2, float spec) {
    return area_um2 * 1.0e-5f * spec;
}

struct Hines4 {
    float diag[4];
    float rhs[4];
    float gax[3];
};

BIO_HD inline void hines_solve4(const Hines4& h, float x[4]) {
    float d0 = h.diag[0];
    float r0 = h.rhs[0];
    float bp[3];
    for (int k = 0; k < 3; ++k) {
        float g = h.gax[k];
        float b = h.diag[k + 1];
        if (b < 1e-12f) b = 1e-12f;
        bp[k] = b;
        d0 -= g * g / b;
        r0 += g * h.rhs[k + 1] / b;
    }
    if (d0 < 1e-12f) d0 = 1e-12f;
    x[0] = r0 / d0;
    for (int k = 0; k < 3; ++k) {
        x[k + 1] = (h.rhs[k + 1] + h.gax[k] * x[0]) / bp[k];
    }
}

}
