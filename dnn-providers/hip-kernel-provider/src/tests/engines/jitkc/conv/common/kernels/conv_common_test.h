// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Shared pieces of the conv_common kernel tests (test_conv_copy_strided, test_conv_transpose,
// test_conv_split_reduce, test_conv_tf32_split): compile one knob vector through the C API, bind named
// arguments, launch and wait, raw device buffers that may pass 2^31 elements, and the bandwidth timer the
// tests' JITKC_BENCH=1 mode uses.
#pragma once

#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace conv_common_test
{

/// Named kernel arguments: pointers, integers and floats.
struct Args
{
    std::vector<std::pair<std::string, const void*>> ptrs;
    std::vector<std::pair<std::string, int64_t>> ints;
    std::vector<std::pair<std::string, double>> floats;

    Args& ptr(const std::string& n, const void* p)
    {
        ptrs.emplace_back(n, p);
        return *this;
    }
    Args& i(const std::string& n, int64_t v)
    {
        ints.emplace_back(n, v);
        return *this;
    }
    Args& f(const std::string& n, double v)
    {
        floats.emplace_back(n, v);
        return *this;
    }
};

/// One compiled knob vector (and fusion request).
struct Kernel
{
    jitkcArtifact_t* art = nullptr;
    std::string what;

    Kernel(jitkcContext_t* ctx,
           jitkcKernel_t* kern,
           const std::string& knobsJson,
           const std::string& target,
           const char* fusionJson = nullptr)
        : what(knobsJson)
    {
        jitkcKnobs_t* kn = nullptr;
        jitkcKnobsCreate(kern, &kn);
        jitkcDiag_t* d = nullptr;
        if(jitkcKnobsSetJson(kn, knobsJson.c_str(), &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "knobs %s: %s\n", knobsJson.c_str(), jitkcDiagMessage(d));
            jitkcKnobsDestroy(kn);
            return;
        }
        jitkcCompileOptions_t opts{};
        opts.structSize = sizeof(opts);
        opts.fusionJson = fusionJson;
        if(jitkcCompile(ctx, kern, kn, target.c_str(), &opts, &art, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "compile %s: %s\n", knobsJson.c_str(), jitkcDiagMessage(d));
            art = nullptr;
        }
        jitkcKnobsDestroy(kn);
    }
    ~Kernel()
    {
        if(art != nullptr)
        {
            jitkcArtifactDestroy(art);
        }
    }
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    static jitkcArgs_t* bind(const Args& a)
    {
        jitkcArgs_t* args = nullptr;
        jitkcArgsCreate(&args);
        for(const auto& [n, p] : a.ptrs)
        {
            jitkcArgsSetPtr(args, n.c_str(), p);
        }
        for(const auto& [n, v] : a.ints)
        {
            jitkcArgsSetInt(args, n.c_str(), v);
        }
        for(const auto& [n, v] : a.floats)
        {
            jitkcArgsSetFloat(args, n.c_str(), v);
        }
        return args;
    }

    /// "" when the facts and applicability accept the arguments, else the diagnostic.
    std::string check(const Args& a) const
    {
        jitkcArgs_t* args = bind(a);
        jitkcDiag_t* d = nullptr;
        std::string out;
        if(jitkcArtifactCheckArgs(art, args, &d) != JITKC_STATUS_SUCCESS)
        {
            out = jitkcDiagMessage(d);
        }
        jitkcArgsDestroy(args);
        return out;
    }

    /// Checks, launches on the null stream `times` times and waits.
    bool run(const Args& a, int times = 1) const
    {
        jitkcArgs_t* args = bind(a);
        jitkcDiag_t* d = nullptr;
        bool ok = jitkcArtifactCheckArgs(art, args, &d) == JITKC_STATUS_SUCCESS;
        if(!ok)
        {
            std::fprintf(stderr, "check: %s\n", jitkcDiagMessage(d));
        }
        for(int t = 0; ok && t < times; ++t)
        {
            if(jitkcLaunch(art, args, nullptr, &d) != JITKC_STATUS_SUCCESS)
            {
                std::fprintf(stderr, "launch: %s\n", jitkcDiagMessage(d));
                ok = false;
            }
        }
        jitkcArgsDestroy(args);
        HIP_OK(hipDeviceSynchronize());
        return ok;
    }

    /// Median milliseconds a launch over `reps` rounds of `iters` launches each (hipEvent), after a warm-up.
    double time(const Args& a, int iters = 20, int reps = 5) const
    {
        jitkcArgs_t* args = bind(a);
        jitkcDiag_t* d = nullptr;
        for(int w = 0; w < 3; ++w)
        {
            jitkcLaunch(art, args, nullptr, &d);
        }
        HIP_OK(hipDeviceSynchronize());
        hipEvent_t e0;
        hipEvent_t e1;
        HIP_OK(hipEventCreate(&e0));
        HIP_OK(hipEventCreate(&e1));
        std::vector<double> ms;
        for(int r = 0; r < reps; ++r)
        {
            HIP_OK(hipEventRecord(e0, nullptr));
            for(int k = 0; k < iters; ++k)
            {
                jitkcLaunch(art, args, nullptr, &d);
            }
            HIP_OK(hipEventRecord(e1, nullptr));
            HIP_OK(hipEventSynchronize(e1));
            float t = 0;
            HIP_OK(hipEventElapsedTime(&t, e0, e1));
            ms.push_back(static_cast<double>(t) / iters);
        }
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
        jitkcArgsDestroy(args);
        std::ranges::sort(ms);
        return ms[ms.size() / 2];
    }
};

/// The shared kernel's descriptor: <root>/common/kernels/<name>/<name>.jitkcd.json.
inline std::string descriptorPath(const std::string& root, const std::string& name)
{
    return root + "/common/kernels/" + name + "/" + name + ".jitkcd.json";
}

inline jitkcKernel_t* loadKernel(jitkcContext_t* ctx, const std::string& desc)
{
    jitkcKernel_t* k = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &k, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
        return nullptr;
    }
    return k;
}

/// A raw device buffer of `bytes` (may pass 2^31 elements); no host mirror.
struct DevMem
{
    void* p = nullptr;
    size_t bytes = 0;
    explicit DevMem(size_t b)
        : bytes(b)
    {
        HIP_OK(hipMalloc(&p, std::max<size_t>(b, 1)));
    }
    ~DevMem()
    {
        (void)hipFree(p);
    }
    DevMem(const DevMem&) = delete;
    DevMem& operator=(const DevMem&) = delete;
    uint8_t* at(size_t byteOffset) const
    {
        return static_cast<uint8_t*>(p) + byteOffset;
    }
    void up(size_t byteOffset, const void* src, size_t n) const
    {
        HIP_OK(hipMemcpy(at(byteOffset), src, n, hipMemcpyHostToDevice));
    }
    void down(size_t byteOffset, void* dst, size_t n) const
    {
        HIP_OK(hipMemcpy(dst, at(byteOffset), n, hipMemcpyDeviceToHost));
    }
};

/// Whether the device has `bytes` free (plus 1 GiB of headroom).
inline bool deviceHas(size_t bytes)
{
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
    return freeBytes >= bytes + (size_t{1} << 30);
}

inline size_t elemBytes(const std::string& dt)
{
    return dt == "f32" ? 4 : 2;
}

/// Deterministic random bits of an element type: finite values in [-1, 1) rounded to the type.
inline void randomFill(std::vector<uint8_t>& host, const std::string& dt, uint32_t seed)
{
    uint32_t s = seed * 2654435761u + 12345u;
    const size_t eb = elemBytes(dt);
    for(size_t i = 0; i + eb <= host.size(); i += eb)
    {
        s = s * 1664525u + 1013904223u;
        const float v = static_cast<float>(s >> 8) / static_cast<float>(1u << 23) - 1.0f;
        if(eb == 4)
        {
            std::memcpy(&host[i], &v, 4);
        }
        else
        {
            const uint16_t b = jitkc_test::toBits(v, dt);
            std::memcpy(&host[i], &b, 2);
        }
    }
}

/// The device's peak memory bandwidth, GB/s, from JITKC_PEAK_GBS (the product's specification, e.g. 6000 for a
/// gfx942 MI325X); 0 when unset. hipDeviceProp_t's memory clock and bus width do not give it on every part (they
/// gave 3072 GB/s on an MI325X), so the tests do not derive it.
inline double peakGBs()
{
    const char* p = std::getenv("JITKC_PEAK_GBS");
    return p != nullptr ? std::atof(p) : 0.0;
}

/// Device-to-device hipMemcpy bandwidth over `bytes` (read + write counted), GB/s: the copy ceiling to compare
/// against.
inline double memcpyGBs(size_t bytes)
{
    const DevMem a(bytes);
    const DevMem b(bytes);
    HIP_OK(hipMemset(a.p, 1, bytes));
    for(int w = 0; w < 3; ++w)
    {
        HIP_OK(hipMemcpy(b.p, a.p, bytes, hipMemcpyDeviceToDevice));
    }
    HIP_OK(hipDeviceSynchronize());
    hipEvent_t e0;
    hipEvent_t e1;
    HIP_OK(hipEventCreate(&e0));
    HIP_OK(hipEventCreate(&e1));
    std::vector<double> ms;
    for(int r = 0; r < 5; ++r)
    {
        HIP_OK(hipEventRecord(e0, nullptr));
        for(int k = 0; k < 10; ++k)
        {
            HIP_OK(hipMemcpyAsync(b.p, a.p, bytes, hipMemcpyDeviceToDevice, nullptr));
        }
        HIP_OK(hipEventRecord(e1, nullptr));
        HIP_OK(hipEventSynchronize(e1));
        float t = 0;
        HIP_OK(hipEventElapsedTime(&t, e0, e1));
        ms.push_back(static_cast<double>(t) / 10);
    }
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    std::ranges::sort(ms);
    return 2.0 * static_cast<double>(bytes) / (ms[ms.size() / 2] * 1e-3) / 1e9;
}

inline bool benchMode()
{
    const char* b = std::getenv("JITKC_BENCH");
    return b != nullptr && std::string(b) == "1";
}

/// One bandwidth line: bytes moved (read + written) over the median launch time.
inline void reportBandwidth(const char* what, double bytes, double ms, double peak, double memcpy)
{
    const double gbs = bytes / (ms * 1e-3) / 1e9;
    std::printf("BENCH %-60s %9.4f ms %8.1f GB/s  %5.1f%% of D2D memcpy %.0f",
                what,
                ms,
                gbs,
                100.0 * gbs / memcpy,
                memcpy);
    if(peak > 0)
    {
        std::printf("  %5.1f%% of peak %.0f", 100.0 * gbs / peak, peak);
    }
    std::printf("\n");
}

} // namespace conv_common_test
