#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bio {

class HumanBrain;

class HumanGpu {
public:
    struct Mirror {
        void* host = nullptr;
        void* dev = nullptr;
        size_t bytes = 0;
        bool down = false;
    };

    std::vector<Mirror> mirrors;
    void* stream = nullptr;
    int last_err = 0;
    bool ready = false;

    HumanGpu();
    ~HumanGpu();
    HumanGpu(const HumanGpu&) = delete;
    HumanGpu& operator=(const HumanGpu&) = delete;

    bool init(HumanBrain& h, std::string& err);
    void shutdown();
    void add(const void* host, size_t bytes, bool down);
    void upload_all();
    void fetch_all();
    void fetch_sync();
    bool fetch_one(const void* host_ptr);
    bool upload_one(const void* host_ptr);
    void* dev(const void* host_ptr) const;
    void clear_error();
    int take_error();

private:
    void pick_error();
};

}
