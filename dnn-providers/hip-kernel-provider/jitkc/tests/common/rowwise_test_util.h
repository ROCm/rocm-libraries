// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Shared helpers for kernel tests over row-wise data: host dtype conversion,
// a compiled-kernel wrapper over the jitkc C API, and launch/timing helpers.
#pragma once
#include "jitkc/jitkc.h"
#include <hip/hip_runtime_api.h>

#include "core/portable_math.h" // f16 <-> f32 without _Float16 (MSVC has none); src/core, part of jitkc::test_support
#include <array>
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
        const hipError_t e_ = (x);                                                             \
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
    {
        return jitkc::halfBitsToFloat(jitkc::floatToHalfBits(v));
    }
    if(dt == "bf16")
    {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        if((u & 0x7fffffffu) > 0x7f800000u)
        {
            u = 0x7fc00000u; // NaN
        }
        else
        {
            u += 0x7fffu + ((u >> 16) & 1u); // round to nearest even
        }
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
        {
            std::memcpy(&out[i * 4], &v[i], 4);
        }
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
            auto h = (uint16_t)(u >> 16);
            std::memcpy(&out[i * 2], &h, 2);
        }
    }
    return out;
}

inline std::vector<float> unpack(const std::string& dt, const std::vector<uint8_t>& b)
{
    const size_t n = b.size() / elemSize(dt);
    std::vector<float> out(n);
    for(size_t i = 0; i < n; ++i)
    {
        if(dt == "f32")
        {
            std::memcpy(&out[i], &b[i * 4], 4);
        }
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
        return lo + (hi - lo) * (float)(static_cast<double>(s >> 40) * (1.0 / 16777216.0));
    }
};

inline std::vector<float>
    randomVec(const std::string& dt, size_t n, float lo, float hi, uint64_t seed)
{
    Rng r(seed);
    std::vector<float> v(n);
    for(auto& x : v)
    {
        x = roundTo(dt, r.next(lo, hi));
    }
    return v;
}

// One compiled kernel variant: owns the artifact and the HIP module.
struct Compiled
{
    jitkcArtifact_t* art = nullptr;
    hipModule_t mod = nullptr;
    hipFunction_t fn = nullptr;
    std::string err;

    bool build(jitkcContext_t* ctx,
               jitkcKernel_t* k,
               const std::string& knobsJson,
               const char* target,
               const char* fusionJson = nullptr)
    {
        jitkcKnobs_t* kn = nullptr;
        jitkcDiag_t* d = nullptr;
        jitkcKnobsCreate(k, &kn);
        if(jitkcKnobsSetJson(kn, knobsJson.c_str(), &d) != JITKC_STATUS_SUCCESS)
        {
            err = jitkcDiagMessage(d);
            jitkcKnobsDestroy(kn);
            return false;
        }
        jitkcCompileOptions_t opt{};
        opt.structSize = sizeof(opt);
        opt.fusionJson = fusionJson;
        const jitkcStatus_t s = jitkcCompile(ctx, k, kn, target, &opt, &art, &d);
        jitkcKnobsDestroy(kn);
        if(s != JITKC_STATUS_SUCCESS)
        {
            err = (d != nullptr) ? jitkcDiagMessage(d) : jitkcStatusString(s);
            return false;
        }
        const void* co;
        size_t sz;
        jitkcArtifactCodeObject(art, &co, &sz);
        RW_HIP(hipModuleLoadData(&mod, co));
        RW_HIP(hipModuleGetFunction(&fn, mod, jitkcArtifactSymbol(art)));
        return true;
    }

    // Checks facts and applicability; returns the diagnostic or "" when the args are accepted.
    std::string check(const jitkcArgs_t* a) const
    {
        jitkcDiag_t* d = nullptr;
        if(jitkcArtifactCheckArgs(art, a, &d) == JITKC_STATUS_SUCCESS)
        {
            return "";
        }
        const std::string m = (d != nullptr) ? jitkcDiagMessage(d) : "rejected";
        return m.empty() ? "rejected" : m;
    }

    // Launches `iters` times on the null stream; returns false on a pack/launch-dims error.
    bool launch(const jitkcArgs_t* a, int iters = 1)
    {
        size_t ks = 0;
        jitkcDiag_t* d = nullptr;
        if(jitkcArtifactPackKernargs(art, a, nullptr, 0, &ks, &d) != JITKC_STATUS_SUCCESS)
        {
            return false;
        }
        std::vector<uint8_t> kb(ks);
        jitkcArtifactPackKernargs(art, a, kb.data(), ks, &ks, nullptr);
        std::array<uint32_t, 3> g{};
        std::array<uint32_t, 3> b{};
        uint32_t lds;
        if(jitkcArtifactLaunchDims(art, a, g.data(), b.data(), &lds, &d) != JITKC_STATUS_SUCCESS)
        {
            err = (d != nullptr) ? jitkcDiagMessage(d) : "launch dims";
            return false;
        }
        std::array<void*, 5> cfg = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                                    kb.data(),
                                    HIP_LAUNCH_PARAM_BUFFER_SIZE,
                                    &ks,
                                    HIP_LAUNCH_PARAM_END};
        for(int i = 0; i < iters; ++i)
        {
            RW_HIP(hipModuleLaunchKernel(
                fn, g[0], g[1], g[2], b[0], b[1], b[2], lds, nullptr, nullptr, cfg.data()));
        }
        return true;
    }

    // Mean ms per launch over `iters` back-to-back launches after `warmup` launches (hipEvent).
    float time(const jitkcArgs_t* a, int warmup, int iters)
    {
        launch(a, warmup);
        hipEvent_t e0;
        hipEvent_t e1;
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
        return ms / static_cast<float>(iters);
    }

    ~Compiled()
    {
        if(mod != nullptr)
        {
            hipModuleUnload(mod);
        }
        if(art != nullptr)
        {
            jitkcArtifactDestroy(art);
        }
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
    void upload(const std::vector<uint8_t>& h) const
    {
        RW_HIP(hipMemcpy(p, h.data(), h.size(), hipMemcpyHostToDevice));
    }
    std::vector<uint8_t> download() const
    {
        std::vector<uint8_t> h(bytes);
        RW_HIP(hipMemcpy(h.data(), p, bytes, hipMemcpyDeviceToHost));
        return h;
    }
    void fill(uint8_t v) const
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
        const double e = std::fabs((double)got[i] - ref[i]) / std::fmax(1.0, std::fabs(ref[i]));
        if(!(e == e))
        {
            return INFINITY;
        }
        m = std::fmax(m, e);
    }
    return m;
}

} // namespace rw
