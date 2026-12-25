#include "biobrain/brain.hpp"
#include "biobrain/checkpoint.hpp"

#include <cstdio>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void test_region_partition_counts() {
    bio::Config cfg;
    cfg.neurons = 16000;
    cfg.initial_syn_per_neuron = 0;
    cfg.synapse_capacity = 1;
    cfg.grid = 16;
    bio::Brain b;
    b.initialize(cfg);
    uint64_t total = 0;
    for (auto n : b.layout.counts) total += n;
    require(total == cfg.neurons, "region partitions sum to configured neurons");
    require(b.layout.counts[0] > b.layout.counts[1], "cortex partition largest");
    require(b.layout.counts[6] > 0, "brainstem partition present");
}

void test_neuron_state_initialization() {
    bio::Config cfg;
    cfg.neurons = 16000;
    cfg.initial_syn_per_neuron = 0;
    cfg.synapse_capacity = 1;
    cfg.grid = 16;
    bio::Brain b;
    b.initialize(cfg);
    for (int c = 0; c < 4; ++c) {
        auto k = b.neurons.c4(0, c);
        require(b.neurons.v[k] < -50.0f && b.neurons.v[k] > -80.0f, "initial voltage is resting");
    }
    uint32_t exc = 0;
    for (int i = 0; i < b.neurons.n; ++i) if (b.neurons.flags[i] & bio::NF_Excitatory) ++exc;
    require(exc > 0 && exc < uint32_t(b.neurons.n), "Dale excitatory and inhibitory classes exist");
    long long diff = static_cast<long long>(exc) * 5 - static_cast<long long>(b.neurons.n) * 4;
    long long tol = static_cast<long long>(b.neurons.n) / 20;
    require(diff > -tol && diff < tol, "Dale law holds near 80/20 globally");
}

void test_checkpoint_corruption_rejected() {
    const char* path = "/tmp/biobrain-checkpoint-corrupt.bin";
    std::vector<uint8_t> payload{1, 2, 3, 4};
    bio::write_checkpoint_file(path, payload);
    {
        FILE* f = std::fopen(path, "r+b");
        if (!f) throw std::runtime_error("open checkpoint for corruption");
        std::fseek(f, long(sizeof(bio::CheckpointHeader)), SEEK_SET);
        int v = std::fgetc(f);
        std::fseek(f, long(sizeof(bio::CheckpointHeader)), SEEK_SET);
        std::fputc(v ^ 1, f);
        std::fclose(f);
    }
    bool threw = false;
    try { (void)bio::read_checkpoint_file(path); } catch (const std::runtime_error&) { threw = true; }
    std::remove(path);
    require(threw, "corrupted checkpoint rejected");
}

}

int main() {
    try {
        test_region_partition_counts();
        test_neuron_state_initialization();
        test_checkpoint_corruption_rejected();
        std::cout << "all brain tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "brain test failure: " << e.what() << "\n";
        return 1;
    }
}
