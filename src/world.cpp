#include "biobrain/world.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace bio {

namespace {

long days_from_civil(int y, int m, int d) {
    y -= m <= 2;
    const long era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = unsigned(y - era * 400);
    const unsigned doy = unsigned((153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1);
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + long(doe) - 719468;
}

void civil_from_days(long z, int& y, int& m, int& d) {
    z += 719468;
    const long era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = unsigned(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    y = int(yoe) + int(era) * 400;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    d = int(doy - (153 * mp + 2) / 5 + 1);
    m = int(mp + (mp < 10 ? 3 : -9));
    y += m <= 2;
}

void parse_iso(const std::string& iso, int& y, int& m, int& d) {
    y = 2026;
    m = 1;
    d = 1;
    if (iso.size() >= 10) {
        y = std::atoi(iso.substr(0, 4).c_str());
        m = std::atoi(iso.substr(5, 2).c_str());
        d = std::atoi(iso.substr(8, 2).c_str());
        if (m < 1) m = 1;
        if (m > 12) m = 12;
        if (d < 1) d = 1;
        if (d > 31) d = 31;
    }
}

}

std::string date_add_iso(const std::string& start_iso, int days) {
    int y = 0, m = 0, d = 0;
    parse_iso(start_iso, y, m, d);
    long z = days_from_civil(y, m, d) + days;
    civil_from_days(z, y, m, d);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", y, m, d);
    return std::string(buf);
}

int date_weekday(const std::string& iso) {
    int y = 0, m = 0, d = 0;
    parse_iso(iso, y, m, d);
    const long z = days_from_civil(y, m, d);
    int w = int((z + 4) % 7);
    if (w < 0) w += 7;
    return w;
}

int iso_days_between(const std::string& a, const std::string& b) {
    int ya, ma, da, yb, mb, db;
    parse_iso(a, ya, ma, da);
    parse_iso(b, yb, mb, db);
    return int(days_from_civil(yb, mb, db) - days_from_civil(ya, ma, da));
}

float daylight_hours(const std::string& iso) {
    int y = 0, m = 0, d = 0;
    parse_iso(iso, y, m, d);
    static const int mdays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int doy = d;
    for (int i = 0; i < 12 && i < m - 1; ++i) doy += mdays[i];
    const double ph = 2.0 * 3.141592653589793 * (double(doy) - 172.0) / 365.25;
    return float(12.0 + 4.2 * std::cos(ph));
}

void set_external_frame(HumanBrain& h, float light, float speech, float music, float food_smell, float movement, float pain) {
    SensorFrame& s = h.arena.sensors;
    s = SensorFrame{};
    const float l = clampf(light, 0.0f, 1.0f);
    for (int i = 0; i < SensorFrame::kRays; ++i) {
        const float ang = 6.2831853f * float(i) / float(SensorFrame::kRays);
        const float grad = 0.75f + 0.25f * std::cos(ang);
        s.ray_lum[i] = l * grad;
        s.ray_dist[i] = 0.4f + 0.2f * std::sin(3.0f * ang);
        s.ray_rgb[i][0] = l * (0.55f + 0.25f * std::cos(ang));
        s.ray_rgb[i][1] = l * 0.6f;
        s.ray_rgb[i][2] = l * (0.5f + 0.2f * std::sin(ang * 2.0f));
        s.vis_on[i] = l * 0.5f;
        s.vis_off[i] = l * 0.15f;
        s.vis_rg[i] = l * 0.2f;
        s.vis_by[i] = l * 0.15f;
    }
    const float sp = clampf(speech, 0.0f, 1.0f);
    const float mu = clampf(music, 0.0f, 1.0f);
    for (int b = 0; b < SensorFrame::kBands; ++b) {
        const float shape = std::exp(-0.5f * std::pow((float(b) - 14.0f) / 7.0f, 2.0f));
        s.audio_band[b] = clampf(sp * shape * 0.6f + mu * shape * 0.35f, 0.0f, 1.2f);
        s.audio_band_left[b] = s.audio_band[b] * 0.9f;
        s.audio_band_right[b] = s.audio_band[b] * 0.9f;
    }
    s.audio_level_l = sp * 0.4f;
    s.audio_level_r = sp * 0.4f;
    s.olf_l = clampf(food_smell, 0.0f, 1.0f);
    s.olf_r = clampf(food_smell, 0.0f, 1.0f);
    const float mv = clampf(movement, 0.0f, 1.0f);
    for (int i = 0; i < 4; ++i) {
        s.tact[i] = 0.05f + 0.15f * mv;
        s.prop[i] = (i % 2 == 0 ? 1.0f : -1.0f) * mv * 0.25f;
    }
    s.pain = clampf(pain, 0.0f, 1.0f);
}

void set_body_vitals(HumanBrain& h, double energy, double health) {
    h.arena.energy = clampf(float(0.15 + 0.85 * clampd(energy, 0.0, 1.0)), 0.02f, 1.0f);
    h.arena.integrity = clampf(float(clampd(health, 0.0, 1.0)), 0.05f, 1.0f);
}

}
