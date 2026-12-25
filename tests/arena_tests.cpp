#include "biobrain/arena.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void test_food_restores_energy() {
    bio::Arena a;
    a.init(9);
    a.x = 2.0f;
    a.y = 2.0f;
    a.theta = 0.0f;
    a.energy = 0.2f;
    a.spawn_food(2.42f, 2.0f, {1.0f, 0.7f, 0.1f}, 0.3f, 1.0f, false, false, 0.0f);
    a.step({}, 10.0f);
    require(a.energy > 0.49f, "food restores energy");
    require(a.stats.food_eaten == 1, "food eaten counter increments");
}

void test_hazard_reduces_integrity() {
    bio::Arena a;
    a.init(3);
    a.x = 5.0f;
    a.y = 5.0f;
    a.energy = 0.9f;
    a.spawn_hazard(5.0f, 5.0f, 0.8f, 0.5f);
    a.step({}, 100.0f);
    require(a.integrity < 1.0f, "hazard causes damage");
    require(a.sensors.pain >= 0.0f, "pain signal remains nonnegative");
}

void test_button_dispenses_delayed_food() {
    bio::Arena a;
    a.init(4);
    a.x = 2.0f;
    a.y = 2.0f;
    a.theta = 0.0f;
    a.spawn_button(2.3f, 2.0f, {0.2f, 0.8f, 0.3f}, 0.0f, 0.8f, 0.03f);
    bio::MotorCommand cmd;
    cmd.push = 1.0f;
    for (int i = 0; i < 12; ++i) a.step(cmd, 10.0f);
    require(a.stats.button_presses == 1, "pusher activates button");
    require(a.stats.food_dispensed >= 1, "button dispenses food after delay");
    bool found = false;
    for (const auto& f : a.foods) if (std::fabs(f.y - 2.8f) < 0.01f) found = true;
    require(found, "dispensed food placed at configured offset");
}

void test_collision_does_not_enter_wall() {
    bio::Arena a;
    a.init(5);
    a.x = 3.0f;
    a.y = 3.0f;
    a.theta = 0.0f;
    a.add_wall(3.35f, 2.5f, 0.3f, 1.0f, {0.4f, 0.4f, 0.4f});
    bio::MotorCommand cmd;
    cmd.forward = 1.0f;
    for (int i = 0; i < 100; ++i) a.step(cmd, 10.0f);
    require(a.x <= 3.35f - bio::Arena::kBodyRadius + 0.002f, "body remains outside wall");
}

void test_sound_input_reaches_cochlea() {
    bio::Arena a;
    a.init(6);
    a.x = 2.0f;
    a.y = 2.0f;
    a.add_tone(2.0f, 2.0f, 440.0f, 0.8f, 0.5);
    for (int i = 0; i < 50; ++i) a.step({}, 10.0f);
    float energy = 0.0f;
    for (float e : a.sensors.audio_band) energy += e;
    require(energy > 0.1f, "tone activates auditory bands");
}

void test_visual_array_shape_and_range() {
    bio::Arena a;
    a.init(7);
    a.spawn_food(3.0f, 1.7f, {1.0f, 0.2f, 0.1f}, 0.3f, 1.0f, false, false, 0.0f);
    a.update_senses();
    bool nonzero = false;
    for (int i = 0; i < bio::SensorFrame::kRays; ++i) {
        for (int c = 0; c < 3; ++c) {
            require(a.sensors.ray_rgb[i][c] >= 0.0f, "retina channels nonnegative");
            if (a.sensors.ray_rgb[i][c] > 0.1f) nonzero = true;
        }
    }
    require(nonzero, "retina receives arena image");
}

}

int main() {
    try {
        test_food_restores_energy();
        test_hazard_reduces_integrity();
        test_button_dispenses_delayed_food();
        test_collision_does_not_enter_wall();
        test_sound_input_reaches_cochlea();
        test_visual_array_shape_and_range();
        std::cout << "all arena tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "arena test failure: " << e.what() << "\n";
        return 1;
    }
}
