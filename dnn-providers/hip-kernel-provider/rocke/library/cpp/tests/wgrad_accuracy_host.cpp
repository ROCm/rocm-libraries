// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * library/cpp/tests/wgrad_accuracy_host.cpp -- C parity for the implicit-GEMM
 * wgrad accumulation floor (rocke_wgrad_accuracy_min_split_k and its spec
 * form) of instance_conv_implicit_gemm_wgrad.h.
 *
 * The floor decides which split-K degrees a host may launch a wgrad binary at,
 * which never reaches the emitted IR, so the byte-identity gate cannot see a
 * C/Python divergence in it. Every expected value below was produced by the
 * Python implementation (kernels.common.conv_implicit_gemm_wgrad:
 * wgrad_accuracy_min_split_k, applied to _wg_K and ConvDataSpec.mma_a of the
 * same problems); regenerate them from there if the Python reference changes.
 */
#include <cstdio>

#include "rocke/instance_conv_implicit_gemm_wgrad.h"

namespace
{

int g_failures = 0;

#define CHECK(cond)                                                           \
    do                                                                        \
    {                                                                         \
        if(!(cond))                                                           \
        {                                                                     \
            fprintf(stderr, "FAIL: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
            ++g_failures;                                                     \
        }                                                                     \
    } while(0)

void check_raw()
{
    static const struct
    {
        long long wg_K;
        const char* arch;
        const char* compute;
        int expected;
    } k_cases[] = {
        {1LL << 20, "gfx950", "tf32", 1}, /* at the limit */
        {(1LL << 20) + 1, "gfx950", "tf32", 2}, /* one past it */
        {2129920, "gfx950", "tf32", 3}, /* past twice the limit */
        {4194304, "gfx950", "tf32", 4}, /* N2 D/H/W128 */
        {8192000, "gfx950", "tf32", 8}, /* N2 D/H/W160 */
        {8192000, NULL, "tf32", 8}, /* NULL arch is gfx950 */
        {8192000, "gfx950", "fp32", 1}, /* fp32 math: no limit */
        {8192000, "gfx950", "bf16", 1},
        {8192000, "gfx942", "tf32", 1}, /* native TF32: no limit */
        {8192000, "gfx950", NULL, 1},
        {1, "gfx950", "tf32", 1},
    };
    for(const auto& e : k_cases)
        CHECK(rocke_wgrad_accuracy_min_split_k(e.wg_K, e.arch, e.compute) == e.expected);
}

void check_spec()
{
    rocke_implicit_gemm_conv_wgrad_spec_t s = rocke_implicit_gemm_conv_wgrad_spec_default();
    /* ConvProblem(N=2, Di=Hi=Wi=160, C=1, K=32, 3x3x3, pad 1): wg_K = 8192000. */
    s.problem
        = rocke_conv_problem_make_3d(2, 160, 160, 160, 1, 32, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    s.dtype_a = "fp32";
    s.dtype_b = "fp32";
    s.dtype_d = "fp32";
    CHECK(rocke_wgrad_conv_spec_wg_K(&s) == 8192000);
    CHECK(rocke_wgrad_conv_spec_accuracy_min_split_k(&s, "gfx950") == 1); /* fp32 math */
    s.mma_dtype = "tf32";
    CHECK(rocke_wgrad_conv_spec_accuracy_min_split_k(&s, "gfx950") == 8);
    CHECK(rocke_wgrad_conv_spec_accuracy_min_split_k(&s, NULL) == 8);
    CHECK(rocke_wgrad_conv_spec_accuracy_min_split_k(&s, "gfx942") == 1);
    /* ConvProblem(N=1, Di=Hi=Wi=96, C=32, K=3, 1x1): wg_K = 884736, under it. */
    s.problem
        = rocke_conv_problem_make_3d(1, 96, 96, 96, 32, 3, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1);
    CHECK(rocke_wgrad_conv_spec_accuracy_min_split_k(&s, "gfx950") == 1);
    CHECK(rocke_wgrad_conv_spec_accuracy_min_split_k(NULL, "gfx950") == 1);
}

} // namespace

int main()
{
    check_raw();
    check_spec();
    if(g_failures)
    {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("wgrad_accuracy_host: all checks passed\n");
    return 0;
}
