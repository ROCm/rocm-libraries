// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Shared helpers for kernel tests over row-wise data: host dtype conversion,
// a compiled-kernel wrapper over the jitkc C API, and launch/timing helpers.
#pragma once
#include "jitkc/jitkc.h"
#include <hip/hip_runtime_api.h>

#include "core/portable_math.h" // f16 <-> f32 without _Float16 (MSVC has none); src/core, part of jitkc::test_support
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace rw
{

#define RW_HIP(x)                                                                              \
    do                                                                                         \
    {                                                                                          \
        hipError_t e_ = (x);                                                                   \
        if(e_ != hipSuccess)                                                                   \
        {                                                                                      \
            std::fprintf(                                                                      \
                stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                      \
        }                                                                                      \
    } while(0)

inline size_t elemSize(const std::string& dt)
{
    return dt == "f32" ? 4 : 2;
}

// Rounds a float to the dtype and back (what the GPU sees after a store/load).
inline float roundTo(const std::string& dt, float v)
{
    if(dt == "f16")
        return jitkc::halfBitsToFloat(jitkc::floatToHalfBits(v));
    if(dt == "bf16")
    {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        if((u & 0x7fffffffu) > 0x7f800000u)
            u = 0x7fc00000u; // NaN
        else
            u += 0x7fffu + ((u >> 16) & 1u); // round to nearest even
        u &= 0xffff0000u;
        float r;
        std::memcpy(&r, &u, 4);
        return r;
    }
    return v;
}

// Packs floats (already representable) into dtype bytes.
inline std::vector<uint8_t> pack(const std::string& dt, const std::vector<float>& v)
{
    std::vector<uint8_t> out(v.size() * elemSize(dt));
    for(size_t i = 0; i < v.size(); ++i)
    {
        if(dt == "f32")
            std::memcpy(&out[i * 4], &v[i], 4);
        else if(dt == "f16")
        {
            uint16_t h = jitkc::floatToHalfBits(v[i]);
            std::memcpy(&out[i * 2], &h, 2);
        }
        else
        {
            uint32_t u;
            float f = roundTo("bf16", v[i]);
            std::memcpy(&u, &f, 4);
            uint16_t h = (uint16_t)(u >> 16);
            std::memcpy(&out[i * 2], &h, 2);
        }
    }
    return out;
}

inline std::vector<float> unpack(const std::string& dt, const std::vector<uint8_t>& b)
{
    size_t n = b.size() / elemSize(dt);
    std::vector<float> out(n);
    for(size_t i = 0; i < n; ++i)
    {
        if(dt == "f32")
            std::memcpy(&out[i], &b[i * 4], 4);
        else if(dt == "f16")
        {
            uint16_t h;
            std::memcpy(&h, &b[i * 2], 2);
            out[i] = jitkc::halfBitsToFloat(h);
        }
        else
        {
            uint16_t h;
            std::memcpy(&h, &b[i * 2], 2);
            uint32_t u = (uint32_t)h << 16;
            std::memcpy(&out[i], &u, 4);
        }
    }
    return out;
}

// Deterministic uniform random in [lo, hi), rounded to the dtype.
struct Rng
{
    uint64_t s;
    explicit Rng(uint64_t seed)
        : s(seed * 6364136223846793005ull + 1442695040888963407ull)
    {
    }
    float next(float lo, float hi)
    {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return lo + (hi - lo) * (float)((s >> 40) * (1.0 / 16777216.0));
    }
};

inline std::vector<float>
    randomVec(const std::string& dt, size_t n, float lo, float hi, uint64_t seed)
{
    Rng r(seed);
    std::vector<float> v(n);
    for(auto& x : v)
        x = roundTo(dt, r.next(lo, hi));
    return v;
}

// One compiled kernel variant: owns the artifact and the HIP module.
struct Compiled
{
    jitkc_artifact* art = nullptr;
    hipModule_t mod = nullptr;
    hipFunction_t fn = nullptr;
    std::string err;

    bool build(jitkc_context* ctx,
               jitkc_kernel* k,
               const std::string& knobsJson,
               const char* target,
               const char* fusionJson = nullptr)
    {
        jitkc_knobs* kn = nullptr;
        jitkc_diag* d = nullptr;
        jitkc_knobs_create(k, &kn);
        if(jitkc_knobs_set_json(kn, knobsJson.c_str(), &d) != JITKC_OK)
        {
            err = jitkc_diag_message(d);
            jitkc_knobs_destroy(kn);
            return false;
        }
        jitkc_compile_options opt{};
        opt.struct_size = sizeof(opt);
        opt.fusion_json = fusionJson;
        jitkc_status s = jitkc_compile(ctx, k, kn, target, &opt, &art, &d);
        jitkc_knobs_destroy(kn);
        if(s != JITKC_OK)
        {
            err = d ? jitkc_diag_message(d) : jitkc_status_string(s);
            return false;
        }
        const void* co;
        size_t sz;
        jitkc_artifact_code_object(art, &co, &sz);
        RW_HIP(hipModuleLoadData(&mod, co));
        RW_HIP(hipModuleGetFunction(&fn, mod, jitkc_artifact_symbol(art)));
        return true;
    }

    // Checks facts and applicability; returns the diagnostic or "" when the args are accepted.
    std::string check(const jitkc_args* a) const
    {
        jitkc_diag* d = nullptr;
        if(jitkc_artifact_check_args(art, a, &d) == JITKC_OK)
            return "";
        std::string m = d ? jitkc_diag_message(d) : "rejected";
        return m.empty() ? "rejected" : m;
    }

    // Launches `iters` times on the null stream; returns false on a pack/launch-dims error.
    bool launch(const jitkc_args* a, int iters = 1)
    {
        size_t ks = 0;
        jitkc_diag* d = nullptr;
        if(jitkc_artifact_pack_kernargs(art, a, nullptr, 0, &ks, &d) != JITKC_OK)
            return false;
        std::vector<uint8_t> kb(ks);
        jitkc_artifact_pack_kernargs(art, a, kb.data(), ks, &ks, nullptr);
        uint32_t g[3], b[3], lds;
        if(jitkc_artifact_launch_dims(art, a, g, b, &lds, &d) != JITKC_OK)
        {
            err = d ? jitkc_diag_message(d) : "launch dims";
            return false;
        }
        void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                       kb.data(),
                       HIP_LAUNCH_PARAM_BUFFER_SIZE,
                       &ks,
                       HIP_LAUNCH_PARAM_END};
        for(int i = 0; i < iters; ++i)
            RW_HIP(hipModuleLaunchKernel(
                fn, g[0], g[1], g[2], b[0], b[1], b[2], lds, nullptr, nullptr, cfg));
        return true;
    }

    // Mean ms per launch over `iters` back-to-back launches after `warmup` launches (hipEvent).
    float time(const jitkc_args* a, int warmup, int iters)
    {
        launch(a, warmup);
        hipEvent_t e0, e1;
        RW_HIP(hipEventCreate(&e0));
        RW_HIP(hipEventCreate(&e1));
        RW_HIP(hipEventRecord(e0, nullptr));
        launch(a, iters);
        RW_HIP(hipEventRecord(e1, nullptr));
        RW_HIP(hipEventSynchronize(e1));
        float ms = 0;
        RW_HIP(hipEventElapsedTime(&ms, e0, e1));
        hipEventDestroy(e0);
        hipEventDestroy(e1);
        return ms / iters;
    }

    ~Compiled()
    {
        if(mod)
            hipModuleUnload(mod);
        if(art)
            jitkc_artifact_destroy(art);
    }
};

struct DevBuf
{
    void* p = nullptr;
    size_t bytes = 0;
    explicit DevBuf(size_t b)
        : bytes(b)
    {
        RW_HIP(hipMalloc(&p, b ? b : 16));
    }
    void upload(const std::vector<uint8_t>& h)
    {
        RW_HIP(hipMemcpy(p, h.data(), h.size(), hipMemcpyHostToDevice));
    }
    std::vector<uint8_t> download() const
    {
        std::vector<uint8_t> h(bytes);
        RW_HIP(hipMemcpy(h.data(), p, bytes, hipMemcpyDeviceToHost));
        return h;
    }
    void fill(uint8_t v)
    {
        RW_HIP(hipMemset(p, v, bytes));
    }
    ~DevBuf()
    {
        hipFree(p);
    }
};

// Max of |got - ref| / max(1, |ref|); NaN in got (e.g. an unwritten 0xff element) counts as infinite.
inline double maxRelErr(const std::vector<float>& got, const std::vector<double>& ref)
{
    double m = 0;
    for(size_t i = 0; i < ref.size(); ++i)
    {
        double e = std::fabs((double)got[i] - ref[i]) / std::fmax(1.0, std::fabs(ref[i]));
        if(!(e == e))
            return INFINITY;
        m = std::fmax(m, e);
    }
    return m;
}

} // namespace rw
