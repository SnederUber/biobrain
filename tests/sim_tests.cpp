#include "biobrain/brain.hpp"
#include "biobrain/checkpoint.hpp"

#include <cstdio>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bio::Config small_config(uint64_t seed) {
    bio::Config cfg;
    cfg.neurons = 16000;
    cfg.grid = 16;
    cfg.initial_syn_per_neuron = 2;
    cfg.synapse_capacity = 200000;
    cfg.seed = seed;
    cfg.quiet = true;
    cfg.threads = 2;
    cfg.scenario = "free";
    return cfg;
}

void test_deterministic_stepping() {
    bio::Config a = small_config(42);
    bio::Config b = small_config(42);
    bio::Brain ba;
    bio::Brain bb;
    ba.initialize(a);
    bb.initialize(b);
    for (int i = 0; i < 40; ++i) { ba.step(0.5f); bb.step(0.5f); }
    require(ba.status_json() == bb.status_json(), "same seed produces identical state");
}

void test_brain_checkpoint_roundtrip() {
    bio::Config cfg = small_config(77);
    bio::Brain b;
    b.initialize(cfg);
    b.arena.spawn_food(3.0f, 3.0f, bio::Rgb{0.96f, 0.78f, 0.12f}, 0.3f, 1.0f, false, false, 0.0f);
    for (int i = 0; i < 60; ++i) b.step(0.5f);
    std::string before = b.status_json();
    const char* path = "/tmp/biobrain-brain-checkpoint.bin";
    b.save_checkpoint(path);
    bio::Brain loaded;
    loaded.load_checkpoint(path);
    std::string after = loaded.status_json();
    require(before == after, "checkpoint restores brain status");
    for (int i = 0; i < 20; ++i) { b.step(0.5f); loaded.step(0.5f); }
    require(b.status_json() == loaded.status_json(), "restored brain steps identically");
    std::remove(path);
}

void test_synaptic_pool_prune_and_reuse() {
    bio::Config cfg = small_config(5);
    bio::Brain b;
    b.initialize(cfg);
    uint64_t before = b.synapses.active_count;
    uint32_t pre = 100, post = 200;
    uint32_t slot = b.synapses.add(b.neurons, pre, post, 0.001f, 0.0f, 1, bio::SynKind::Ampa, 2, false, false, 0, 0);
    require(slot != bio::kNoIndex, "synapse allocated");
    require(b.synapses.active_count == before + 1, "active count increments");
    bool removed = b.synapses.remove(b.neurons, slot, 0, false);
    require(removed, "synapse removed");
    require(b.synapses.active_count == before, "active count decrements");
    uint32_t reused = b.synapses.add(b.neurons, pre, post, 0.001f, 0.0f, 1, bio::SynKind::Ampa, 2, false, false, 0, 0);
    require(reused == slot, "freed slot recycled");
}

}

int main() {
    try {
        test_deterministic_stepping();
        test_brain_checkpoint_roundtrip();
        test_synaptic_pool_prune_and_reuse();
        std::cout << "all sim tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "sim test failure: " << e.what() << "\n";
        return 1;
    }
}
