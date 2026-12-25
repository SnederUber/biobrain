#pragma once

#include <cstdint>

namespace bio {

class Brain;

bool cuda_compiled();
bool cuda_available();
bool cuda_initialize(Brain& brain);
bool cuda_step(Brain& brain, float dt_ms);
void cuda_shutdown();
bool cuda_sync_to_host(Brain& brain);
bool cuda_upload_from_host(Brain& brain);

}
