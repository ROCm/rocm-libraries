// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "jitkc/jitkc.h"
#include <cstdio>
#include <hip/hip_runtime_api.h>
#include <string>
#include <vector>
int main()
{
    jitkcContext_t* ctx;
    jitkcContextCreate(nullptr, &ctx);
    jitkcKernel_t* k;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, "lds_probe.jitkcd.json", &k, &d))
    {
        printf("%s\n", jitkcDiagMessage(d));
        return 1;
    }
    void* out;
    hipMalloc(&out, 160 * 256 * 4);
    int cases[][2] = {{1, 1},
                      {1, 2},
                      {1, 4},
                      {1, 8},
                      {1, 16},
                      {1, 32},
                      {1, 33},
                      {1, 64},
                      {2, 2},
                      {2, 4},
                      {2, 8},
                      {2, 16},
                      {2, 32},
                      {4, 4},
                      {4, 8},
                      {4, 16},
                      {4, 32},
                      {4, 64}};
    for(auto& c : cases)
    {
        int w = c[0], s = c[1];
        jitkcKnobs_t* kn;
        jitkcKnobsCreate(k, &kn);
        jitkcKnobsSetInt(kn, "width", w, nullptr);
        jitkcKnobsSetInt(kn, "stride", s, nullptr);
        jitkcArtifact_t* art;
        if(jitkcCompile(ctx, k, kn, "gfx1151", nullptr, &art, &d))
        {
            printf("%s\n", jitkcDiagMessage(d));
            return 1;
        }
        const void* co;
        size_t sz;
        jitkcArtifactCodeObject(art, &co, &sz);
        hipModule_t mod;
        hipFunction_t fn;
        hipModuleLoadData(&mod, co);
        hipModuleGetFunction(&fn, mod, jitkcArtifactSymbol(art));
        jitkcArgs_t* a;
        jitkcArgsCreate(&a);
        jitkcArgsSetPtr(a, "out", out);
        jitkcArgsSetInt(a, "z", 0);
        size_t ks;
        jitkcArtifactPackKernargs(art, a, nullptr, 0, &ks, nullptr);
        std::vector<uint8_t> kb(ks);
        jitkcArtifactPackKernargs(art, a, kb.data(), ks, &ks, nullptr);
        void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                       kb.data(),
                       HIP_LAUNCH_PARAM_BUFFER_SIZE,
                       &ks,
                       HIP_LAUNCH_PARAM_END};
        for(int i = 0; i < 3; ++i)
            hipModuleLaunchKernel(fn, 160, 1, 1, 256, 1, 1, 0, nullptr, nullptr, cfg);
        hipEvent_t e0, e1;
        hipEventCreate(&e0);
        hipEventCreate(&e1);
        hipEventRecord(e0, nullptr);
        for(int i = 0; i < 20; ++i)
            hipModuleLaunchKernel(fn, 160, 1, 1, 256, 1, 1, 0, nullptr, nullptr, cfg);
        hipEventRecord(e1, nullptr);
        hipEventSynchronize(e1);
        float ms;
        hipEventElapsedTime(&ms, e0, e1);
        printf("width %d dwords  stride %2d dwords  %8.1f us/launch\n", w, s, ms * 1000 / 20);
        hipModuleUnload(mod);
        jitkcArtifactDestroy(art);
        jitkcKnobsDestroy(kn);
        jitkcArgsDestroy(a);
    }
}
