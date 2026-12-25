#include "biobrain/config.hpp"
#include "biobrain/half.hpp"
#include "biobrain/hh.hpp"
#include "biobrain/memory.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void test_half_roundtrip() {
    const float values[] = {0.0f, 1.0f, -2.0f, 0.0001f, 15.75f};
    for (float v : values) {
        float out = bio::half_to_float(bio::float_to_half(v));
        require(std::fabs(out - v) <= std::max(0.001f, std::fabs(v) * 0.001f), "half roundtrip");
    }
}

void test_hines_solution() {
    bio::Hines4 h{};
    h.diag[0] = 4.0f; h.diag[1] = 3.0f; h.diag[2] = 5.0f; h.diag[3] = 2.0f;
    h.rhs[0] = 1.0f; h.rhs[1] = 2.0f; h.rhs[2] = -1.0f; h.rhs[3] = 3.0f;
    h.gax[0] = 0.7f; h.gax[1] = 0.2f; h.gax[2] = 0.15f;
    float x[4]{};
    bio::hines_solve4(h, x);
    for (int c = 0; c < 4; ++c) {
        float lhs = h.diag[c] * x[c] - h.gax[c == 0 ? 0 : c - 1] * (c == 0 ? 0.0f : x[0]);
        if (c == 0) {
            lhs = h.diag[0] * x[0] - h.gax[0] * x[1] - h.gax[1] * x[2] - h.gax[2] * x[3];
            require(std::fabs(lhs - h.rhs[0]) < 1e-4f, "Hines soma residual");
        }
    }
    require(std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]) && std::isfinite(x[3]), "Hines finite");
    for (int k = 1; k < 4; ++k) {
        float lhs = h.diag[k] * x[k] - h.gax[k - 1] * x[0];
        require(std::fabs(lhs - h.rhs[k]) < 1e-4f, "Hines dendrite residual");
    }
}

void test_memory_plan() {
    bio::Config cfg;
    cfg.neurons = 1000000;
    cfg.synapse_capacity = 500000000;
    auto plan = bio::compute_memory_plan(cfg);
    require(plan.total_bytes <= plan.budget_bytes, "A40 memory plan exceeds 44 GiB");
}

void test_config_rejects_bad_grid() {
    bio::Config cfg;
    cfg.grid = 8;
    bool threw = false;
    try { bio::validate_config(cfg); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "invalid grid must be rejected");
}

}

int main() {
    try {
        test_half_roundtrip();
        test_hines_solution();
        test_memory_plan();
        test_config_rejects_bad_grid();
        std::cout << "all core tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test failure: " << e.what() << "\n";
        return 1;
    }
}
