// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only regression test for the C++ validator of the gfx950 small-C MFMA
 * dgrad (rocke/instance_conv_dgrad_smallc_mfma.h).
 *
 * The cross-engine describe test (library/tests/test_dgrad_smallc_mfma.py)
 * needs the rocke_library_engine extension, which CI does not build. So the
 * shared gates of rocke_dgrad_smallc_mfma_is_valid_spec are pinned here to the
 * texts of Python's dgrad_smallc_mfma_reason: the extents of every problem
 * dimension (rocke_direct_problem_dims_reason) and the LDS-DMA MFMA arch gate
 * (rocke_direct_lds_dma_mfma_caps_reason).
 */
#include <stdio.h>
#include <string.h>

#include "rocke/instance_conv_dgrad_smallc_mfma.h"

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

/* The small-C dgrad of the Python test's _problem(): fp16, N 2, 32 x 40,
 * C 4, K 128, 3x3, PAD 1. */
static rocke_dgrad_smallc_mfma_spec_t base_spec(void)
{
    rocke_dgrad_smallc_mfma_spec_t s = rocke_dgrad_smallc_mfma_spec_default();
    s.problem.N = 2;
    s.problem.H = 32;
    s.problem.W = 40;
    s.problem.groups = 1;
    s.problem.cpg = 4;
    s.problem.kpg = 128;
    s.problem.KH = 3;
    s.problem.KW = 3;
    s.problem.PAD = 1;
    s.problem.dtype = "fp16";
    return s;
}

static void expect_refused(const char* what,
                           const rocke_dgrad_smallc_mfma_spec_t* s,
                           const char* arch,
                           const char* expected)
{
    char reason[ERR_CAP];
    reason[0] = '\0';
    CHECK(!rocke_dgrad_smallc_mfma_is_valid_spec(s, arch, reason, sizeof reason),
          "%s accepted",
          what);
    CHECK(strcmp(reason, expected) == 0, "%s reason: got '%s', want '%s'", what, reason, expected);
}

int main(void)
{
    char reason[ERR_CAP];
    rocke_dgrad_smallc_mfma_spec_t s = base_spec();
    CHECK(rocke_dgrad_smallc_mfma_is_valid_spec(&s, "gfx950", reason, sizeof reason),
          "base refused: %s",
          reason);
    s.problem.dtype = "bf16";
    CHECK(rocke_dgrad_smallc_mfma_is_valid_spec(&s, "gfx950", reason, sizeof reason),
          "bf16 base refused: %s",
          reason);

    /* Every extent at least 1. */
    s = base_spec();
    s.problem.N = 0;
    expect_refused("N 0", &s, "gfx950", "N must be >= 1 (got 0)");
    s = base_spec();
    s.problem.H = 0;
    expect_refused("H 0", &s, "gfx950", "H must be >= 1 (got 0)");
    s = base_spec();
    s.problem.W = -3;
    expect_refused("W -3", &s, "gfx950", "W must be >= 1 (got -3)");

    /* The arch gate: wave64, the 16-byte LDS DMA, mfma_f32_16x16x32. */
    s = base_spec();
    expect_refused("gfx1250", &s, "gfx1250", "dgrad_smallc_mfma is a wave64 MFMA kernel");
    s.wave_size = 32;
    expect_refused("wave_size 32", &s, "gfx950", "dgrad_smallc_mfma is a wave64 MFMA kernel");
    s = base_spec();
    CHECK(!rocke_dgrad_smallc_mfma_is_valid_spec(&s, "gfx942", reason, sizeof reason),
          "gfx942 accepted");
    CHECK(strstr(reason, "gfx942") != NULL, "gfx942 reason lacks the arch: '%s'", reason);

    if(g_failures != 0)
    {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("conv_dgrad_smallc_mfma_host: OK\n");
    return 0;
}
