#include "biobrain/human_gpu.hpp"
#include "biobrain/human.hpp"

#include <cstring>

#if defined(BIOBRAIN_HAVE_CUDA)
#include <cuda_runtime.h>
#include "biobrain/hb.hpp"
#endif

namespace bio {

#if defined(BIOBRAIN_HAVE_CUDA)

namespace {

void hb_copy_h2d(void* d, const void* h, size_t bytes, cudaStream_t st) {
    if (bytes) cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, st);
}

void hb_copy_d2h(void* h, const void* d, size_t bytes, cudaStream_t st) {
    if (bytes) cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, st);
}

}

HumanGpu::HumanGpu() = default;

HumanGpu::~HumanGpu() {
    shutdown();
}

void HumanGpu::shutdown() {
    if (!mirrors.empty()) {
        for (auto& m : mirrors) {
            if (m.dev) cudaFree(m.dev);
            m.dev = nullptr;
        }
        mirrors.clear();
    }
    if (stream) {
        cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream));
        cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream));
        stream = nullptr;
    }
    ready = false;
}

void HumanGpu::add(const void* host, size_t bytes, bool down) {
    if (!host || bytes == 0) return;
    Mirror m;
    m.host = const_cast<void*>(host);
    m.bytes = bytes;
    m.down = down;
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        last_err = int(cudaGetLastError());
        return;
    }
    m.dev = p;
    hb_copy_h2d(m.dev, m.host, m.bytes, reinterpret_cast<cudaStream_t>(stream));
    mirrors.push_back(m);
}

bool HumanGpu::init(HumanBrain& h, std::string& err) {
    shutdown();
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        err = "no CUDA device";
        return false;
    }
    cudaSetDevice(0);
    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess) {
        err = "cudaStreamCreate failed";
        return false;
    }
    stream = reinterpret_cast<void*>(st);
    hb::hb_gpu_set_stream(stream);
    last_err = 0;
    auto reg = [&](const void* p, size_t bytes, bool down) { if (p && bytes) add(p, bytes, down); };
    auto vf = [&](const std::vector<float>& v, bool down = false) { reg(v.data(), v.size() * sizeof(float), down); };
    auto vu32 = [&](const std::vector<uint32_t>& v, bool down = false) { reg(v.data(), v.size() * sizeof(uint32_t), down); };
    auto vu64 = [&](const std::vector<uint64_t>& v) { reg(v.data(), v.size() * sizeof(uint64_t), false); };
    vf(h.c_v); vf(h.c_r); vf(h.c_w); vf(h.c_s); vf(h.c_iext); vf(h.c_rlp); vf(h.c_rsrc);
    vf(h.proj_e); vf(h.proj_i); vf(h.mod_sal); vf(h.mod_sal_tmp); vf(h.motor_out, true);
    vu64(h.c_cnt); vu64(h.pop_total); vu32(h.warm_n); vu32(h.hot_n); vu32(h.w_acc); vu32(h.h_acc);
    vu64(h.mod_neurons);
    vu64(h.warm_mod_off);
    reg(h.mod_region.data(), h.mod_region.size(), false);
    vu32(h.reg_mod_off); vu32(h.reg_mod_cnt);
    reg(h.couple_src.data(), h.couple_src.size() * sizeof(int32_t), false);
    vf(h.couple_w);
    reg(&h.tk[0][0], sizeof(h.tk), false);
    vf(h.tp_eta); vf(h.tp_delta); vf(h.tp_tau); vf(h.tp_adap); vf(h.tp_tauadap);
    reg(h.mod_chem.data(), h.mod_chem.size() * sizeof(h.mod_chem[0]), false);
    vf(h.part_buf); vf(h.cpart_buf); vf(h.stats_buf, true); vf(h.chem_stats, true); vf(h.thal_drive);
    vf(h.w_v); vf(h.w_ge); vf(h.w_gi); vf(h.w_ad); vu32(h.w_pop);
    reg(h.w_refr.data(), h.w_refr.size(), false);
    reg(h.w_ring.data(), h.w_ring.size() * sizeof(hb::WarmEv), false);
    vu32(h.w_ring_cnt); vu32(h.w_ctr, true); vu32(h.w_spike_list); vu32(h.w_ring_off);
    reg(h.w_ring_n.data(), h.w_ring_n.size() * sizeof(uint16_t), false);
    vf(h.h_v); vf(h.h_w); vf(h.h_ge); vf(h.h_gn); vf(h.h_gi); vf(h.h_dep); vu32(h.h_pop);
    reg(h.h_refr.data(), h.h_refr.size(), false);
    reg(h.h_ring.data(), h.h_ring.size() * sizeof(hb::HotEv), false);
    vu32(h.h_ring_cnt); vu32(h.h_ctr, true); vu32(h.h_spike_list); vu32(h.h_ring_off);
    reg(h.h_ring_n.data(), h.h_ring_n.size() * sizeof(uint16_t), false);
    vu32(h.block_pop); vu32(h.block_mod); vu32(h.mod_hot_off); vu32(h.mod_hot_list);
    vf(h.couple_e); vf(h.couple_act); vf(h.couple_row); vu32(h.e_ctr, true);
    vu32(h.l_target); vf(h.l_w); vf(h.l_tag); vu32(h.h_last);
    vf(h.warm_syn_w); vf(h.hot_syn_w);
    vu32(h.h_hist); vu32(h.h_hist_cnt); vu32(h.l_ctr, true);
    cudaError_t e = cudaStreamSynchronize(st);
    if (e != cudaSuccess || last_err != 0) {
        err = std::string("CUDA alloc/upload failed: ") + cudaGetErrorString(e != cudaSuccess ? e : cudaErrorUnknown);
        shutdown();
        return false;
    }
    ready = true;
    return true;
}

void HumanGpu::upload_all() {
    if (!ready) return;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    for (auto& m : mirrors) hb_copy_h2d(m.dev, m.host, m.bytes, st);
    cudaStreamSynchronize(st);
    pick_error();
}

void HumanGpu::fetch_all() {
    if (!ready) return;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    for (auto& m : mirrors) hb_copy_d2h(m.host, m.dev, m.bytes, st);
    cudaStreamSynchronize(st);
    pick_error();
}

void HumanGpu::fetch_sync() {
    if (!ready) return;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    for (auto& m : mirrors) {
        if (m.down) hb_copy_d2h(m.host, m.dev, m.bytes, st);
    }
    cudaStreamSynchronize(st);
    pick_error();
}

bool HumanGpu::fetch_one(const void* host_ptr) {
    if (!ready || !host_ptr) return false;
    for (auto& m : mirrors) {
        if (m.host == host_ptr) {
            cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
            hb_copy_d2h(m.host, m.dev, m.bytes, st);
            cudaStreamSynchronize(st);
            pick_error();
            return true;
        }
    }
    return false;
}

bool HumanGpu::upload_one(const void* host_ptr) {
    if (!ready || !host_ptr) return false;
    for (auto& m : mirrors) {
        if (m.host == host_ptr) {
            cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
            hb_copy_h2d(m.dev, m.host, m.bytes, st);
            return true;
        }
    }
    return false;
}

void* HumanGpu::dev(const void* host_ptr) const {
    if (!host_ptr) return nullptr;
    for (const auto& m : mirrors) {
        if (m.host == host_ptr) return m.dev;
    }
    return nullptr;
}

void HumanGpu::pick_error() {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) last_err = int(e);
}

void HumanGpu::clear_error() {
    last_err = 0;
}

int HumanGpu::take_error() {
    int e = last_err;
    last_err = 0;
    return e;
}

#else

HumanGpu::HumanGpu() = default;
HumanGpu::~HumanGpu() = default;
void HumanGpu::shutdown() { ready = false; }
void HumanGpu::add(const void*, size_t, bool) {}
bool HumanGpu::init(HumanBrain&, std::string& err) {
    err = "this binary was built without CUDA";
    return false;
}
void HumanGpu::upload_all() {}
void HumanGpu::fetch_all() {}
void HumanGpu::fetch_sync() {}
bool HumanGpu::fetch_one(const void*) { return false; }
bool HumanGpu::upload_one(const void*) { return false; }
void* HumanGpu::dev(const void*) const { return nullptr; }
void HumanGpu::pick_error() {}
void HumanGpu::clear_error() {}
int HumanGpu::take_error() { return 0; }

#endif

#if !defined(BIOBRAIN_HAVE_CUDA)
namespace hb {
const Api& gpu_api() {
    return cpu_api();
}
}
#endif

}
