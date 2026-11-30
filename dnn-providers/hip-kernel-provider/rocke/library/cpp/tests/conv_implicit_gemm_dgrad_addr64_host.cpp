// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only regression test for the C++ mirror of DgradConvSpec.addr64's
 * host-side pieces (rocke/instance_conv_implicit_gemm_dgrad.h):
 *
 *  - rocke_dgrad_conv_is_valid_spec refuses addr64 (the kernel-body IR
 *    builder, rocke_build_implicit_gemm_conv_dgrad, has no addr64 code path
 *    yet -- see DgradConvSpec.addr64's "KNOWN GAP" docstring).
 *  - rocke_pack_sub_gemm_buffer(addr64=true) still packs the 23-word record
 *    layout correctly (gemm_m's low/high i32 words), independent of that
 *    gate, mirroring Python's SubGemmParams.pack_i32(addr64=True).
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "rocke/instance_conv_implicit_gemm_dgrad.h"

#define ERR_CAP 1024

static int g_failures = 0;

#define CHECK(cond, ...)                                         \
    do                                                           \
    {                                                            \
        if(!(cond))                                              \
        {                                                        \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            ++g_failures;                                        \
        }                                                        \
    } while(0)

static rocke_dgrad_conv_spec_t base_spec(void)
{
    rocke_dgrad_conv_spec_t s = rocke_dgrad_conv_spec_default();
    s.problem.N = 4;
    s.problem.Hi = 16;
    s.problem.Wi = 16;
    s.problem.C = 64;
    s.problem.K = 64;
    s.problem.Y = 3;
    s.problem.X = 3;
    s.problem.pH = 1;
    s.problem.pW = 1;
    s.problem.sH = 1;
    s.problem.sW = 1;
    s.problem.dH = 1;
    s.problem.dW = 1;
    s.problem.groups = 1;
    return s;
}

static void test_addr64_rejected_by_validator(void)
{
    rocke_dgrad_conv_spec_t s = base_spec();
    s.addr64 = true;
    char reason[ERR_CAP];
    reason[0] = '\0';
    CHECK(!rocke_dgrad_conv_is_valid_spec(&s, "gfx950", reason, sizeof reason),
          "addr64 spec accepted");
    CHECK(strstr(reason, "addr64") != NULL, "reason does not mention addr64: '%s'", reason);
    CHECK(strstr(reason, "not yet implemented") != NULL,
          "reason does not say not-yet-implemented: '%s'",
          reason);
}

static void test_addr64_default_off_still_validates(void)
{
    rocke_dgrad_conv_spec_t s = base_spec();
    char reason[ERR_CAP];
    reason[0] = '\0';
    CHECK(rocke_dgrad_conv_is_valid_spec(&s, "gfx950", reason, sizeof reason),
          "plain spec refused: %s",
          reason);
}

static void test_pack_sub_gemm_buffer_addr64_hi_lo_split(void)
{
    /* One record, gemm_m >= 2**32 -- the rest of the fields are irrelevant
     * to the hi/lo split, so leave them at innocuous positive values. */
    rocke_sub_gemm_params_t sg;
    memset(&sg, 0, sizeof(sg));
    sg.gemm_m = (int64_t)4587520000LL; /* 70000 * 256 * 256, > 2**32 */
    sg.gemm_n = 64;
    sg.gemm_k = 64;
    sg.y_dot_slice = 1;
    sg.x_dot_slice = 1;
    sg.h_tilde_slice = 1;
    sg.w_tilde_slice = 1;

    int buf[64];
    int total = rocke_pack_sub_gemm_buffer(&sg, 1, 64, 64, true, buf, 64);
    int expected_total = ROCKE_DGRAD_SUB_GEMM_RECORD_FIELDS_ADDR64 + ROCKE_DGRAD_SUB_GEMM_MAGIC_FIELDS;
    CHECK(total == expected_total, "total %d != expected %d", total, expected_total);

    uint32_t lo = (uint32_t)buf[3];
    uint32_t hi = (uint32_t)buf[22];
    uint64_t recombined = ((uint64_t)hi << 32) | (uint64_t)lo;
    CHECK(recombined == (uint64_t)sg.gemm_m,
          "recombined gemm_m %llu != %llu",
          (unsigned long long)recombined,
          (unsigned long long)sg.gemm_m);
}

static void test_pack_sub_gemm_buffer_non_addr64_unchanged(void)
{
    /* Not addr64: the 22-word record layout (byte-for-byte as before the
     * addr64 parameter was added) -- a small gemm_m round-trips exactly. */
    rocke_sub_gemm_params_t sg;
    memset(&sg, 0, sizeof(sg));
    sg.gemm_m = 256;
    sg.gemm_n = 64;
    sg.gemm_k = 64;
    sg.y_dot_slice = 1;
    sg.x_dot_slice = 1;
    sg.h_tilde_slice = 16;
    sg.w_tilde_slice = 16;

    int buf[64];
    int total = rocke_pack_sub_gemm_buffer(&sg, 1, 64, 64, false, buf, 64);
    int expected_total = ROCKE_DGRAD_SUB_GEMM_RECORD_FIELDS + ROCKE_DGRAD_SUB_GEMM_MAGIC_FIELDS;
    CHECK(total == expected_total, "total %d != expected %d", total, expected_total);
    CHECK(buf[3] == 256, "gemm_m field %d != 256", buf[3]);
}

int main(void)
{
    test_addr64_rejected_by_validator();
    test_addr64_default_off_still_validates();
    test_pack_sub_gemm_buffer_addr64_hi_lo_split();
    test_pack_sub_gemm_buffer_non_addr64_unchanged();
    if(g_failures != 0)
    {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("conv_implicit_gemm_dgrad_addr64_host: OK\n");
    return 0;
}
