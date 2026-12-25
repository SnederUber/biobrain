#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bio {

struct CheckpointHeader {
    char magic[8];
    uint32_t version;
    uint32_t endian;
    uint64_t payload_bytes;
    uint64_t checksum;
};

uint64_t checkpoint_checksum(const uint8_t* data, size_t size);
void write_checkpoint_file(const std::string& path, const std::vector<uint8_t>& payload);
std::vector<uint8_t> read_checkpoint_file(const std::string& path);

}
