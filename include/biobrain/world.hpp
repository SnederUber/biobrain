#pragma once

#include <string>
#include "biobrain/human.hpp"

namespace bio {

std::string date_add_iso(const std::string& start_iso, int days);
int date_weekday(const std::string& iso);
int iso_days_between(const std::string& a, const std::string& b);
float daylight_hours(const std::string& iso);

void set_external_frame(HumanBrain& h, float light, float speech, float music, float food_smell, float movement, float pain);
void set_body_vitals(HumanBrain& h, double energy, double health);

}
