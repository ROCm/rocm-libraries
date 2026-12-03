// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * tests/instances/test_gemm_dispatch_no_skinny_tables.cpp -- the C++ GEMM
 * dispatcher built as a configure without `dvc pull` builds it
 * (ROCKE_GD_NO_SKINNY_TABLES, an empty gemm_dispatch_skinny_tables.inc): its
 * gemm_skinny candidates refuse, so no skinny body is picked from the
 * table-free fallback plan. InstanceTests.cmake compiles the dispatcher's
 * sources into this binary with the macro and the empty table, whatever the
 * build's own DVC data.
 */
#include <cstdio>
#include <string>

#include "rocke/gemm_dispatch.h"

namespace gd = rocke::gemm_dispatch;

int main()
{
    int failures = 0;
    gd::Context ctx;
    /* skinny-region requests (the skinny and selected-skinny candidates pick them with the
     * tables) and the RRR one that only the skinny fallback would take */
    const struct
    {
        int64_t M, N, K;
        const char* layout;
    } cases[] = {{1, 4096, 4096, "RCR"},
                 {16, 4096, 4096, "RCR"},
                 {64, 1024, 1024, "RCR"},
                 {1, 4096, 4096, "RRR"},
                 {128, 128, 128, "RRR"}};
    for(const char* dtype : {"fp16", "bf16", "half"})
        for(const auto& c : cases)
        {
            gd::Request r;
            r.M = c.M;
            r.N = c.N;
            r.K = c.K;
            r.dtype = dtype;
            r.layout = c.layout;
            gd::Pick p;
            std::string why;
            if(gd::dispatch_gemm(r, ctx, &p, &why) && p.spec.skinny)
            {
                std::fprintf(stderr,
                             "FAIL %s %s %lldx%lldx%lld: picked skinny %s without the tables\n",
                             dtype,
                             c.layout,
                             (long long)c.M,
                             (long long)c.N,
                             (long long)c.K,
                             p.candidate.c_str());
                ++failures;
            }
        }
    /* the universal bodies are unaffected */
    gd::Request big;
    big.M = big.N = big.K = 4096;
    gd::Pick p;
    std::string why;
    if(!gd::dispatch_gemm(big, ctx, &p, &why) || p.spec.skinny)
    {
        std::fprintf(stderr, "FAIL 4096^3: %s\n", why.c_str());
        ++failures;
    }
    if(failures)
        return 1;
    std::printf("OK\n");
    return 0;
}
