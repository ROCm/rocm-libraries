// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// WMMA fragment-layout probe for gfx11 wave32 (see wmma_probe.jitkc). Prints the decoded layout.
#include "jitkc/jitkc.h"
#include <cstdio>
#include <cstring>
#include <hip/hip_runtime_api.h>
#include <vector>
static uint16_t h(float f)
{
    _Float16 x = (_Float16)f;
    uint16_t b;
    memcpy(&b, &x, 2);
    return b;
}
static float hf(uint16_t b)
{
    _Float16 x;
    memcpy(&x, &b, 2);
    return (float)x;
}
int main()
{
    jitkc_context* ctx;
    jitkc_context_create(nullptr, &ctx);
    jitkc_kernel* k;
    jitkc_diag* d = nullptr;
    if(jitkc_kernel_load_file(ctx, "wmma_probe.jitkcd.json", &k, &d))
    {
        printf("%s\n", jitkc_diag_message(d));
        return 1;
    }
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
    void *A, *B, *D, *H;
    hipMalloc(&A, 1024);
    hipMalloc(&B, 1024);
    hipMalloc(&D, 1024);
    hipMalloc(&H, 1024);
    for(int upperZero = 0; upperZero < 2; ++upperZero)
    {
        std::vector<uint16_t> a(512), b(512);
        for(int l = 0; l < 32; ++l)
            for(int e = 0; e < 16; ++e)
            {
                bool z = upperZero && l >= 16;
                a[l * 16 + e]
                    = h(z               ? 0.f
                        : (e == l % 16) ? 1.f
                                        : 0.f); // hypothesis: A lane l = row l%16, element e = k
                b[l * 16 + e]
                    = h(z ? 0.f
                          : float(e * 16
                                  + l % 16)); // hypothesis: B lane l = column l%16, element e = k
            }
        hipMemcpy(A, a.data(), 1024, hipMemcpyHostToDevice);
        hipMemcpy(B, b.data(), 1024, hipMemcpyHostToDevice);
        jitkc_args* ar;
        jitkc_args_create(&ar);
        jitkc_args_set_ptr(ar, "a", A);
        jitkc_args_set_ptr(ar, "b", B);
        jitkc_args_set_ptr(ar, "d", D);
        jitkc_args_set_ptr(ar, "h", H);
        size_t ks;
        jitkc_artifact_pack_kernargs(art, ar, nullptr, 0, &ks, nullptr);
        std::vector<uint8_t> kb(ks);
        jitkc_artifact_pack_kernargs(art, ar, kb.data(), ks, &ks, nullptr);
        void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                       kb.data(),
                       HIP_LAUNCH_PARAM_BUFFER_SIZE,
                       &ks,
                       HIP_LAUNCH_PARAM_END};
        hipModuleLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, nullptr, cfg);
        hipDeviceSynchronize();
        std::vector<float> dv(256);
        std::vector<uint16_t> hv(512);
        hipMemcpy(dv.data(), D, 1024, hipMemcpyDeviceToHost);
        hipMemcpy(hv.data(), H, 1024, hipMemcpyDeviceToHost);
        int ok = 0, bad = 0;
        for(int l = 0; l < 32; ++l)
            for(int r = 0; r < 8; ++r)
            {
                int v = (int)dv[l * 8 + r];
                if(v / 16 == 2 * r + l / 16 && v % 16 == l % 16)
                    ++ok;
                else
                    ++bad;
            }
        printf("upper lanes %s: f32 acc: %d/256 elements match C[2r + l/16][l%%16]\n",
               upperZero ? "zeroed" : "replicated",
               ok);
        if(!upperZero)
        {
            int hok = 0, hodd0 = 0;
            for(int l = 0; l < 32; ++l)
                for(int e = 0; e < 16; ++e)
                {
                    float v = hf(hv[l * 16 + e]);
                    if(e % 2 == 0)
                    {
                        int r = e / 2;
                        int x = (int)v;
                        if(x / 16 == 2 * r + l / 16 && x % 16 == l % 16)
                            ++hok;
                    }
                    else if(v == 0.f)
                        ++hodd0;
                }
            printf("f16 acc (opsel=0): %d/256 even elements 2r match C[2r + l/16][l%%16]; %d/256 "
                   "odd elements are 0\n",
                   hok,
                   hodd0);
        }
        else
        {
            int rowsHalf = 0;
            for(int l = 0; l < 32; ++l)
                for(int r = 0; r < 8; ++r)
                    if(dv[l * 8 + r] == 0.f)
                        ++rowsHalf;
            int zl = 0, zu = 0;
            for(int l = 0; l < 32; ++l)
                for(int r = 0; r < 8; ++r)
                    if(dv[l * 8 + r] == 0.f)
                    {
                        if(l < 16)
                            ++zl;
                        else
                            ++zu;
                    }
            printf("  zero results: %d/256 (lanes 0-15: %d, lanes 16-31: %d)\n", rowsHalf, zl, zu);
        }
        jitkc_args_destroy(ar);
    }
    return 0;
}
