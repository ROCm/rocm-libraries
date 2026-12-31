// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only regression test for the C++ validator of the gfx950 ping-pong
 * direct dgrad (rocke/instance_conv_direct_dgrad_pp_mfma.h).
 *
 * The byte-identity gate compares only the kernels both engines build, and
 * the cross-engine describe test (library/tests/test_direct_dgrad_pp_mfma.py)
 * needs the rocke_library_engine extension, which CI does not build. So the
 * refusals of rocke_dgrad_pp_mfma_is_valid_spec are pinned here to the texts of
 * Python's dgrad_pp_mfma_reason: the wave64 gate and the ds_read_b64_tr_b16 capability gate, the dtype, the
 * extents, groups (a grouped problem takes block_k 64 only), stride,
 * dilation on either axis, the square odd filter of
 * at least 3x3, the "same" padding on both axes, the channel granules, the
 * block_k set, the LDS budget and the i32 limits of the buffer descriptors
 * and the byte-count kernargs.
 *
 * It also pins the shared gates of the gfx950 small-C MFMA dgrad's validator
 * (rocke_dgrad_smallc_mfma_is_valid_spec, library/tests/test_dgrad_smallc_mfma.py):
 * every extent at least 1 and the LDS-DMA MFMA arch gate.
 */
#include <stdio.h>
#include <string.h>

#include "rocke/instance_conv_dgrad_smallc_mfma.h"
#include "rocke/instance_conv_direct_dgrad_pp_mfma.h"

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

/* The forward pass of a "same"-padded 3x3 stride-1 bf16 dgrad with C = 136
 * and K = 96 (dgrad_pp_mfma_problem of the Python test's _dgrad()). */
static rocke_dgrad_pp_mfma_spec_t base_spec(void)
{
    rocke_dgrad_pp_mfma_spec_t s = rocke_dgrad_pp_mfma_spec_default();
    s.problem.N = 2;
    s.problem.H = 37;
    s.problem.W = 41;
    s.problem.groups = 1;
    s.problem.cpg = 96;
    s.problem.kpg = 136;
    s.problem.KH = 3;
    s.problem.KW = 3;
    s.problem.PAD = 1;
    s.problem.dtype = "bf16";
    return s;
}

static void expect_ok(const char* what, const rocke_dgrad_pp_mfma_spec_t* s)
{
    char reason[ERR_CAP];
    CHECK(rocke_dgrad_pp_mfma_is_valid_spec(s, "gfx950", reason, sizeof reason),
          "%s refused: %s",
          what,
          reason);
}

static void expect_refused(const char* what,
                           const rocke_dgrad_pp_mfma_spec_t* s,
                           const char* arch,
                           const char* expected)
{
    char reason[ERR_CAP];
    reason[0] = '\0';
    CHECK(!rocke_dgrad_pp_mfma_is_valid_spec(s, arch, reason, sizeof reason), "%s accepted", what);
    CHECK(strcmp(reason, expected) == 0, "%s reason: got '%s', want '%s'", what, reason, expected);
}

static void test_accepted(void)
{
    rocke_dgrad_pp_mfma_spec_t s = base_spec();
    expect_ok("base", &s);
    s.block_k = 256;
    expect_ok("block_k 256", &s);
    s = base_spec();
    s.problem.pad_w = 1;
    expect_ok("explicit same pad_w", &s);
    s = base_spec();
    s.problem.KH = s.problem.KW = 5;
    s.problem.PAD = 2;
    expect_ok("5x5 block_k 128", &s);
    s = base_spec();
    s.problem.groups = 4;
    s.problem.cpg = 56;
    s.problem.kpg = 56;
    s.block_k = 64;
    expect_ok("grouped block_k 64", &s);
}

static void test_arch_and_dtype_refusals(void)
{
    const char* wave64 = "dgrad_pp_mfma is a wave64 MFMA kernel";
    rocke_dgrad_pp_mfma_spec_t s = base_spec();
    expect_refused("gfx1250", &s, "gfx1250", wave64);
    expect_refused(
        "gfx942", &s, "gfx942", "dgrad_pp_mfma needs ds_read_b64_tr_b16 (absent on gfx942)");
    expect_refused(
        "gfx90a", &s, "gfx90a", "dgrad_pp_mfma needs ds_read_b64_tr_b16 (absent on gfx90a)");
    s.wave_size = 32;
    expect_refused("wave_size 32", &s, "gfx950", wave64);
    s = base_spec();
    s.problem.dtype = "fp32";
    expect_refused("fp32", &s, "gfx950", "fp16/bf16 only");
}

static void test_problem_reaches_the_pp_gate(void)
{
    /* The shared problem refusals live in conv_direct_pp_mfma_host.cpp; here
     * only that this family's validator reaches them. */
    rocke_dgrad_pp_mfma_spec_t s = base_spec();
    /* A grouped problem takes the grouped family: block_k 64 only. */
    s.problem.groups = 2;
    expect_refused("groups 2", &s, "gfx950", "grouped: block_k must be 64 (128-byte weight rows)");
    s = base_spec();
    s.problem.cpg = 12;
    expect_refused("cpg 12", &s, "gfx950", "C 12 must be a multiple of 8 (16-byte granules)");
}

static void test_knob_refusals(void)
{
    rocke_dgrad_pp_mfma_spec_t s = base_spec();
    s.block_k = 64;
    expect_refused("block_k 64",
                   &s,
                   "gfx950",
                   "block_k must be 128 or 256 (256-byte weight rows for the swizzle)");
    s = base_spec();
    s.problem.KH = s.problem.KW = 5;
    s.problem.PAD = 2;
    s.block_k = 256;
    expect_refused("5x5 block_k 256", &s, "gfx950", "LDS 167936 B > 163840");
}

/* The small-C dgrad of the Python test's _problem(): fp16, N 2, 32 x 40, C 4,
 * K 128, 3x3, PAD 1. */
static rocke_dgrad_smallc_mfma_spec_t smallc_spec(void)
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

static void expect_smallc_refused(const char* what,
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

static void test_smallc_shared_gates(void)
{
    const char* wave64 = "dgrad_smallc_mfma is a wave64 MFMA kernel";
    char reason[ERR_CAP];
    rocke_dgrad_smallc_mfma_spec_t s = smallc_spec();
    CHECK(rocke_dgrad_smallc_mfma_is_valid_spec(&s, "gfx950", reason, sizeof reason),
          "small-C base refused: %s",
          reason);
    s.problem.dtype = "bf16";
    CHECK(rocke_dgrad_smallc_mfma_is_valid_spec(&s, "gfx950", reason, sizeof reason),
          "small-C bf16 base refused: %s",
          reason);
    s = smallc_spec();
    s.problem.N = 0;
    expect_smallc_refused("small-C N 0", &s, "gfx950", "N must be >= 1 (got 0)");
    s = smallc_spec();
    s.problem.H = 0;
    expect_smallc_refused("small-C H 0", &s, "gfx950", "H must be >= 1 (got 0)");
    s = smallc_spec();
    s.problem.W = -3;
    expect_smallc_refused("small-C W -3", &s, "gfx950", "W must be >= 1 (got -3)");
    s = smallc_spec();
    expect_smallc_refused("small-C gfx1250", &s, "gfx1250", wave64);
    s.wave_size = 32;
    expect_smallc_refused("small-C wave_size 32", &s, "gfx950", wave64);
    s = smallc_spec();
    CHECK(!rocke_dgrad_smallc_mfma_is_valid_spec(&s, "gfx942", reason, sizeof reason),
          "small-C gfx942 accepted");
    CHECK(strstr(reason, "gfx942") != NULL, "small-C gfx942 reason lacks the arch: '%s'", reason);
}

int main(void)
{
    test_accepted();
    test_arch_and_dtype_refusals();
    test_problem_reaches_the_pp_gate();
    test_knob_refusals();
    test_smallc_shared_gates();
    if(g_failures != 0)
    {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("conv_direct_dgrad_pp_mfma_host: OK\n");
    return 0;
}
