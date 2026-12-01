// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "jitkc/jitkc.h"
#include <cstdio>
#include <hip/hip_runtime_api.h>
#include <vector>
int main()
{
    jitkc_context* ctx;
    jitkc_context_create(nullptr, &ctx);
    jitkc_kernel* k;
    jitkc_diag* d = nullptr;
    jitkc_kernel_load_file(ctx, "stream_probe.jitkcd.json", &k, &d);
    jitkc_knobs* kn;
    jitkc_knobs_create(k, &kn);
    jitkc_artifact* art;
    if(jitkc_compile(ctx, k, kn, "gfx1151", nullptr, &art, &d))
    {
        printf("%s\n", jitkc_diag_message(d));
        return 1;
    }
    const void* co;
    size_t sz;
    jitkc_artifact_code_object(art, &co, &sz);
    hipModule_t mod;
    hipFunction_t fn;
    hipModuleLoadData(&mod, co);
    hipModuleGetFunction(&fn, mod, jitkc_artifact_symbol(art));
    for(size_t mb : {16, 512})
    {
        size_t bytes = mb << 20;
        void *x, *y;
        hipMalloc(&x, bytes);
        hipMalloc(&y, bytes);
        hipMemset(x, 1, bytes);
        jitkc_args* a;
        jitkc_args_create(&a);
        jitkc_args_set_ptr(a, "x", x);
        jitkc_args_set_ptr(a, "y", y);
        jitkc_args_set_int(a, "n4", bytes / 16);
        size_t ks;
        jitkc_artifact_pack_kernargs(art, a, nullptr, 0, &ks, nullptr);
        std::vector<uint8_t> kb(ks);
        jitkc_artifact_pack_kernargs(art, a, kb.data(), ks, &ks, nullptr);
        uint32_t g[3], b[3], l;
        jitkc_artifact_launch_dims(art, a, g, b, &l, nullptr);
        void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                       kb.data(),
                       HIP_LAUNCH_PARAM_BUFFER_SIZE,
                       &ks,
                       HIP_LAUNCH_PARAM_END};
        for(int i = 0; i < 3; ++i)
            hipModuleLaunchKernel(fn, g[0], 1, 1, b[0], 1, 1, 0, nullptr, nullptr, cfg);
        hipEvent_t e0, e1;
        hipEventCreate(&e0);
        hipEventCreate(&e1);
        int it = 20;
        hipEventRecord(e0, nullptr);
        for(int i = 0; i < it; ++i)
            hipModuleLaunchKernel(fn, g[0], 1, 1, b[0], 1, 1, 0, nullptr, nullptr, cfg);
        hipEventRecord(e1, nullptr);
        hipEventSynchronize(e1);
        float ms;
        hipEventElapsedTime(&ms, e0, e1);
        printf("copy %4zu MB: %.3f ms/launch, %.1f GB/s (read+write)\n",
               mb,
               ms / it,
               2.0 * bytes / (ms / it * 1e-3) / 1e9);
        hipFree(x);
        hipFree(y);
    }
}
