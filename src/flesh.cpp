#include "biobrain/flesh.hpp"
#include "biobrain/math.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace bio {

namespace {
double cl(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }
}

void Flesh::init(double age_years, double fitness, uint64_t seed) {
    this->age_years = cl(age_years, 0.0, 110.0);
    const double age = this->age_years;
    const double adult = cl(age / 20.0, 0.12, 1.0);
    const double old = std::max(0.0, age - 35.0) / 60.0;
    muscle_kg = (24.0 + 6.0 * cl(fitness, 0.0, 1.0)) * adult * (1.0 - 0.25 * old);
    fat_kg = (14.0 + 3.0 * (double(hash_u64(seed ^ 0x464154ull) & 0xffu) / 255.0)) * adult * (1.0 + 0.15 * old);
    bone_kg = 11.0 * adult;
    blood_l = 4.9 * std::max(0.35, adult);
    skin_thickness_mm = 2.2 * (0.55 + 0.45 * adult) * (1.0 - 0.30 * old);
    dermis_collagen = cl(0.9 - 0.4 * old, 0.25, 0.95);
    elasticity = cl(0.75 + 0.2 * fitness - 0.45 * old, 0.15, 0.95);
    skin_hydration = 0.65 - 0.08 * old;
    barrier = cl(0.92 - 0.18 * old, 0.4, 0.98);
    core_temp = 36.8;
    skin_temp = 33.5;
    perfusion = 0.8;
    spo2 = 0.98;
    glucose_mmol = 5.0;
    glycogen = 0.7;
    atp = 0.9;
    lactate = 1.0;
    wound = 0.0;
    wound_phase = 0;
    wound_time_h = 0.0;
    inflammation = 0.0;
    pain = 0.0;
    itch = 0.0;
    tactile_sens = cl(1.0 - 0.35 * old, 0.3, 1.0);
    injuries = healed = 0;
    seconds_alive = 0.0;
}

void Flesh::injure(double severity) {
    wound = std::max(wound, cl(severity, 0.05, 1.0));
    wound_phase = 1;
    wound_time_h = 0.0;
    ++injuries;
    pain = std::max(pain, 0.5 * wound);
}

std::string Flesh::phase_name() const {
    switch (wound_phase) {
        case 1: return "hemostasis";
        case 2: return "inflammation";
        case 3: return "proliferation";
        case 4: return "remodeling";
        default: return "intact";
    }
}

void Flesh::tick(double hours, double energy, double fitness, double stress, double illness, double ambient, bool sleeping) {
    if (hours <= 0.0) return;
    seconds_alive += hours * 3600.0;
    ambient_c = ambient;
    const double en = cl(energy, 0.0, 1.0), st = cl(stress, 0.0, 1.0), ill = cl(illness, 0.0, 1.0);
    const double activity = sleeping ? 0.0 : (0.35 + 0.5 * st + 0.3 * cl(1.0 - en, 0.0, 1.0));
    const double target_core = 36.8 - 0.25 * (sleeping ? 1.0 : 0.0) + 1.6 * ill + 0.3 * st;
    core_temp += (target_core - core_temp) * cl(0.25 * hours, 0.0, 0.9);
    const double target_skin = cl(33.0 + 0.10 * (ambient - 18.0) + 0.8 * (core_temp - 36.8) + 0.8 * (perfusion - 0.8), 20.0, 36.8);
    skin_temp += (target_skin - skin_temp) * cl(0.45 * hours, 0.0, 0.9);
    const double target_perf = sleeping ? 0.62 : cl(0.75 + 0.35 * activity + 0.15 * st - 0.10 * ill, 0.4, 1.25);
    perfusion += (target_perf - perfusion) * cl(0.5 * hours, 0.0, 0.95);
    spo2 += (cl(0.985 - 0.05 * ill - 0.02 * std::max(0.0, 0.25 - en) - 0.01 * (skin_temp < 32.0 ? 1.0 : 0.0), 0.85, 0.995) - spo2) * cl(0.3 * hours, 0.0, 0.8);
    const double uptake = sleeping ? 0.05 : 0.22 + 0.55 * activity;
    glucose_mmol = cl(glucose_mmol - 0.55 * uptake * hours + 0.7 * (sleeping ? 0.35 : 0.0) * hours + 0.25 * std::max(0.0, en - 0.75) * hours + 0.05 * st * hours, 2.8, 11.0);
    if (sleeping) glycogen = cl(glycogen + 0.06 * hours, 0.0, 1.0);
    else glycogen = cl(glycogen - 0.05 * uptake * hours, 0.0, 1.0);
    atp = cl(0.45 + 0.55 * en - 0.15 * cl(glucose_mmol < 3.6 ? 1.0 : 0.0, 0.0, 1.0) * 0.5 + 0.1 * sleeping * hours, 0.05, 1.0);
    if (activity > 0.7) lactate = cl(lactate + 0.4 * (activity - 0.6) * hours, 0.6, 12.0);
    else lactate = cl(lactate - 0.35 * hours, 0.6, 12.0);
    skin_hydration = cl(skin_hydration + (sleeping ? 0.005 : -0.004) * hours, 0.15, 0.9);
    if (wound > 0.001) {
        wound_time_h += hours;
        if (wound_phase == 1 && wound_time_h > 2.0) wound_phase = 2;
        if (wound_phase == 2 && wound_time_h > 48.0) wound_phase = 3;
        if (wound_phase == 3 && wound_time_h > 24.0 * 12.0) wound_phase = 4;
        const double heal_rate = (wound_phase == 3 ? 0.05 : (wound_phase == 4 ? 0.035 : (wound_phase == 2 ? 0.012 : 0.004))) * (0.6 + 0.4 * en) * (0.8 + 0.3 * fitness);
        wound = std::max(0.0, wound - heal_rate * hours / 24.0 * 0.55);
        inflammation = wound_phase == 2 ? cl(0.25 + 0.5 * wound * (1.0 + 0.4 * std::sin(wound_time_h * 0.2)), 0.0, 1.0)
                                        : (wound_phase == 3 ? 0.18 * wound : 0.05 * wound);
        pain = cl(wound * (wound_phase == 1 ? 0.9 : (wound_phase == 2 ? 0.55 : 0.2)), 0.0, 1.0);
        itch = cl(wound * (wound_phase == 3 ? 0.35 : (wound_phase == 4 ? 0.5 : 0.05)), 0.0, 1.0);
        if (wound <= 0.001) {
            wound = 0.0;
            wound_phase = 0;
            inflammation = 0.0;
            pain = 0.0;
            itch = 0.0;
            ++healed;
        }
    } else {
        inflammation *= std::exp(-0.05 * hours);
        pain *= std::exp(-0.2 * hours);
        itch *= std::exp(-0.2 * hours);
    }
    if (!sleeping && activity > 0.9) muscle_kg = cl(muscle_kg + 0.00005 * hours, 0.5, 55.0);
    else if (sleeping || en < 0.3) muscle_kg = cl(muscle_kg - 0.000004 * hours, 0.5, 55.0);
    fat_kg = cl(fat_kg + (en > 0.8 ? 0.006 : -0.004) * hours * 0.05, 3.0, 70.0);
    barrier = cl(barrier + ((sleeping ? 0.01 : -0.005) * hours), 0.15, 0.99);
    const double end_age = age_years + hours / 8766.0;
    if (age_years < 18.0) {
        const double gh = std::min(hours, (18.0 - age_years) * 8766.0);
        muscle_kg = cl(muscle_kg + 0.00014 * gh, 1.0, 55.0);
        fat_kg = cl(fat_kg + 0.00007 * gh, 0.8, 70.0);
        bone_kg = cl(bone_kg + 0.00006 * gh, 0.5, 15.0);
        blood_l = cl(blood_l + 0.000025 * gh, 0.3, 5.2);
        skin_thickness_mm = cl(skin_thickness_mm + 0.0000057 * gh, 0.6, 2.4);
        dermis_collagen = cl(dermis_collagen + 0.0000006 * gh, 0.0, 0.95);
        elasticity = cl(elasticity + 0.0000006 * gh, 0.0, 0.95);
        tactile_sens = cl(tactile_sens + 0.0000004 * gh, 0.0, 1.0);
    }
    if (end_age > 35.0) {
        const double oh = std::min(hours, (end_age - std::max(age_years, 35.0)) * 8766.0);
        dermis_collagen = cl(dermis_collagen - 0.0000009 * oh, 0.25, 0.95);
        elasticity = cl(elasticity - 0.0000010 * oh, 0.15, 0.95);
        skin_thickness_mm = cl(skin_thickness_mm - 0.0000018 * oh, 0.8, 2.6);
        tactile_sens = cl(tactile_sens - 0.0000009 * oh, 0.3, 1.0);
    }
    age_years = end_age;
}

double Flesh::comfort() const {
    return cl(1.0 - 0.9 * pain - 0.4 * itch - 0.4 * std::fabs(core_temp - 36.8) - 0.3 * std::max(0.0, 0.3 - hydration_proxy()) - 0.2 * std::max(0.0, inflammation - 0.2), 0.0, 1.0);
}

std::string Flesh::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"skin_thickness_mm\":" << skin_thickness_mm << ",\"dermis_collagen\":" << dermis_collagen
      << ",\"skin_hydration\":" << skin_hydration << ",\"barrier\":" << barrier << ",\"elasticity\":" << elasticity
      << ",\"muscle_kg\":" << muscle_kg << ",\"fat_kg\":" << fat_kg << ",\"bone_kg\":" << bone_kg << ",\"blood_l\":" << blood_l
      << ",\"core_temp_c\":" << core_temp << ",\"skin_temp_c\":" << skin_temp << ",\"perfusion\":" << perfusion
      << ",\"spo2\":" << spo2 << ",\"glucose_mmol\":" << glucose_mmol << ",\"glycogen\":" << glycogen << ",\"atp\":" << atp
      << ",\"lactate\":" << lactate << ",\"wound\":" << wound << ",\"wound_phase\":\"" << phase_name()
      << "\",\"inflammation\":" << inflammation << ",\"pain\":" << pain << ",\"itch\":" << itch
      << ",\"tactile_sens\":" << tactile_sens << ",\"comfort\":" << comfort() << ",\"ambient_c\":" << ambient_c
      << ",\"injuries\":" << injuries << ",\"healed\":" << healed << ",\"hours_alive\":" << seconds_alive / 3600.0
      << ",\"age_years\":" << age_years << "}";
    return o.str();
}

}
