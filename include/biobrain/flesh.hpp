#pragma once

#include <cstdint>
#include <string>

namespace bio {

class Flesh {
public:
    double skin_thickness_mm = 2.0;
    double dermis_collagen = 0.85;
    double skin_hydration = 0.65;
    double barrier = 0.9;
    double elasticity = 0.7;
    double muscle_kg = 24.0;
    double fat_kg = 14.0;
    double bone_kg = 10.0;
    double blood_l = 4.8;
    double core_temp = 36.8;
    double skin_temp = 33.5;
    double perfusion = 0.8;
    double spo2 = 0.98;
    double glucose_mmol = 5.0;
    double glycogen = 0.7;
    double atp = 0.9;
    double lactate = 1.0;
    double wound = 0.0;
    int wound_phase = 0;
    double wound_time_h = 0.0;
    double inflammation = 0.0;
    double pain = 0.0;
    double itch = 0.0;
    double tactile_sens = 1.0;
    double ambient_c = 18.0;
    double age_years = 30.0;
    uint64_t injuries = 0, healed = 0;
    double seconds_alive = 0.0;

    void init(double age_years, double fitness, uint64_t seed);
    void injure(double severity);
    void tick(double hours, double energy, double fitness, double stress, double illness, double ambient, bool sleeping);
    double hydration_proxy() const { return skin_hydration; }
    double comfort() const;
    std::string phase_name() const;
    std::string json() const;
};

}
