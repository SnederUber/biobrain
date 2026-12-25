#include "biobrain/checkpoint.hpp"

#include <cstdio>
#include <iostream>
#include <stdexcept>

int main() {
    try {
        std::vector<uint8_t> in{0, 1, 2, 55, 144, 255};
        const char* path = "/tmp/biobrain-checkpoint.bin";
        bio::write_checkpoint_file(path, in);
        auto out = bio::read_checkpoint_file(path);
        if (in != out) throw std::runtime_error("checkpoint round trip");
        std::remove(path);
        const char* empty_path = "/tmp/biobrain-checkpoint-empty.bin";
        bio::write_checkpoint_file(empty_path, {});
        if (!bio::read_checkpoint_file(empty_path).empty()) throw std::runtime_error("empty checkpoint round trip");
        std::remove(empty_path);
        std::cout << "all checkpoint tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "checkpoint test failure: " << e.what() << "\n";
        return 1;
    }
}
