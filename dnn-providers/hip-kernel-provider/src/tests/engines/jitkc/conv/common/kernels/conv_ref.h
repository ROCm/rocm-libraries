// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Shared pieces of the conv kernel tests: the host side (problem shape, fusion requests, CPU reference
// and its budget: conv_ref_host.h) and a C-API compile+launch helper.
#pragma once

#include "common/test_util.h"
#include "conv_ref_host.h"
#include "jitkc/jitkc.h"

#include <array>
#include <chrono>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace jitkc_test
{

/// Compiles `kern` with `setKnobs` + fusion, launches once on (x, w, y, scale, bias) with the
/// int params, and returns the compile time in ms (negative on failure, diag printed).
struct ConvRun
{
    jitkcArtifact_t* art = nullptr;
    hipModule_t mod = nullptr;
    hipFunction_t fn = nullptr;
    std::vector<uint8_t> kargs;
    std::array<uint32_t, 3> grid{};
    std::array<uint32_t, 3> block{};
    uint32_t lds = 0;
    double compileMs = 0;
    ~ConvRun()
    {
        if(mod != nullptr)
        {
            (void)hipModuleUnload(mod);
        }
        if(art != nullptr)
        {
            jitkcArtifactDestroy(art);
        }
    }
    bool build(jitkcContext_t* ctx,
               jitkcKernel_t* kern,
               const std::function<void(jitkcKnobs_t*)>& setKnobs,
               const char* fusion,
               const std::string& target,
               const std::vector<std::pair<const char*, void*>>& ptrs,
               const std::vector<std::pair<const char*, int>>& ints,
               const std::vector<std::pair<const char*, double>>& floats = {})
    {
        jitkcDiag_t* d = nullptr;
        jitkcKnobs_t* kn;
        jitkcKnobsCreate(kern, &kn);
        setKnobs(kn);
        const jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                                         .emit = 0,
                                         .fusionJson = fusion,
                                         .flags = 0};
        const auto t0 = std::chrono::steady_clock::now();
        const jitkcStatus_t st = jitkcCompile(ctx, kern, kn, target.c_str(), &opts, &art, &d);
        compileMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count();
        jitkcKnobsDestroy(kn);
        if(st != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "compile: %s\n", jitkcDiagMessage(d));
            return false;
        }
        jitkcArgs_t* a;
        jitkcArgsCreate(&a);
        for(auto& [n, p] : ptrs)
        {
            jitkcArgsSetPtr(a, n, p);
        }
        for(auto& [n, v] : ints)
        {
            jitkcArgsSetInt(a, n, v);
        }
        for(auto& [n, v] : floats)
        {
            jitkcArgsSetFloat(a, n, v);
        }
        if(jitkcArtifactCheckArgs(art, a, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "check: %s\n", jitkcDiagMessage(d));
            jitkcArgsDestroy(a);
            return false;
        }
        size_t ks;
        jitkcArtifactPackKernargs(art, a, nullptr, 0, &ks, nullptr);
        kargs.resize(ks);
        jitkcArtifactPackKernargs(art, a, kargs.data(), ks, &ks, nullptr);
        jitkcArtifactLaunchDims(art, a, grid.data(), block.data(), &lds, nullptr);
        jitkcArgsDestroy(a);
        const void* co;
        size_t cosz;
        jitkcArtifactCodeObject(art, &co, &cosz);
        HIP_OK(hipModuleLoadData(&mod, co));
        HIP_OK(hipModuleGetFunction(&fn, mod, jitkcArtifactSymbol(art)));
        return true;
    }
    void launch(hipStream_t s = nullptr)
    {
        size_t ks = kargs.size();
        std::array<void*, 5> cfg = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                                    kargs.data(),
                                    HIP_LAUNCH_PARAM_BUFFER_SIZE,
                                    &ks,
                                    HIP_LAUNCH_PARAM_END};
        HIP_OK(hipModuleLaunchKernel(fn,
                                     grid[0],
                                     grid[1],
                                     grid[2],
                                     block[0],
                                     block[1],
                                     block[2],
                                     lds,
                                     s,
                                     nullptr,
                                     cfg.data()));
    }
};

} // namespace jitkc_test
