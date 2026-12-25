#include "biobrain/checkpoint.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace bio {

uint64_t checkpoint_checksum(const uint8_t* data, size_t size) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < size; ++i) {
        h ^= data[i];
        h *= 1099511628211ull;
    }
    return h;
}

void write_checkpoint_file(const std::string& path, const std::vector<uint8_t>& payload) {
    CheckpointHeader h{};
    std::memcpy(h.magic, "BIOBRAIN", 8);
    h.version = 2;
    h.endian = 0x01020304u;
    h.payload_bytes = payload.size();
    h.checksum = checkpoint_checksum(payload.data(), payload.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open checkpoint for writing: " + path);
    out.write(reinterpret_cast<const char*>(&h), sizeof(h));
    if (!payload.empty()) out.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
    if (!out) throw std::runtime_error("failed to write checkpoint: " + path);
}

std::vector<uint8_t> read_checkpoint_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open checkpoint for reading: " + path);
    CheckpointHeader h{};
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!in || std::memcmp(h.magic, "BIOBRAIN", 8) != 0 || h.version != 2 || h.endian != 0x01020304u) {
        throw std::runtime_error("invalid checkpoint header: " + path);
    }
    if (h.payload_bytes > (1ull << 42)) throw std::runtime_error("checkpoint payload is too large");
    std::vector<uint8_t> payload(static_cast<size_t>(h.payload_bytes), uint8_t{});
    if (!payload.empty()) in.read(reinterpret_cast<char*>(payload.data()), std::streamsize(payload.size()));
    if (!in || checkpoint_checksum(payload.data(), payload.size()) != h.checksum) {
        throw std::runtime_error("checkpoint checksum mismatch: " + path);
    }
    return payload;
}

}
