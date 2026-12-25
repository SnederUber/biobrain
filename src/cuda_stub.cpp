#include "biobrain/cuda_bridge.hpp"

namespace bio {

class Brain;

bool cuda_compiled() { return false; }
bool cuda_available() { return false; }
bool cuda_initialize(Brain&) { return false; }
bool cuda_step(Brain&, float) { return false; }
void cuda_shutdown() {}
bool cuda_sync_to_host(Brain&) { return false; }
bool cuda_upload_from_host(Brain&) { return false; }

}
