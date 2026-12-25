#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "biobrain/brain.hpp"

namespace bio {

struct ViewerCommand {
    std::string cmd;
    std::string tool;
    float x = 0.0f;
    float y = 0.0f;
    float freq = 440.0f;
    bool value = false;
};

class ViewerServer {
public:
    ViewerServer();
    ~ViewerServer();
    ViewerServer(const ViewerServer&) = delete;
    ViewerServer& operator=(const ViewerServer&) = delete;

    bool start(uint16_t port, const std::string& web_root, std::string& error);
    void stop();
    void publish(const Brain& brain);
    std::vector<ViewerCommand> drain_commands();
    bool paused() const;
    bool max_speed() const;
    int client_count() const;
    void set_max_speed(bool value);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
