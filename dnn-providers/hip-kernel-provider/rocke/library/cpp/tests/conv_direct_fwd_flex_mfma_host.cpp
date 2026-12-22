// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only regression test for the C++ validator of the gfx950 flattened-
 * pixel implicit-GEMM MFMA direct forward (rocke/instance_conv_direct_fwd_flex_mfma.h).
 *
 * The byte-identity gate compares only the kernels both engines build, and
 * the cross-engine describe test (library/tests/test_direct_fwd_flex_mfma.py)
 * needs the rocke_library_engine extension, which CI does not build. So the
 * refusals of rocke_fwd_flex_mfma_is_valid_spec are pinned here to the texts
 * of Python's fwd_flex_mfma_reason: the wave64 gate and the 16-byte LDS DMA
 * capability gate, the dtype, the extents, groups, stride-and-dilation, the
 * channel granules, the bk and split_c knobs, the tap-count limit, the i32
 * limits of the buffer descriptors, the workspace slab and the workspace size,
 * and the rules of the WIP knobs (bx, cs, wt, ds / h1 / zf / zl, xcd, kmaj,
 * sw, grp, xt8, flat, c_tail, k_tail).
 *
 * It also pins the refusals of the tiled dgrad filter transpose builder (cpg
 * off a multiple of 8, static channels, fp32) to Python's texts: the builder
 * is what keeps the race-free tile contract.
 */
#include <stdio.h>
#include <string.h>

#include "rocke/instance_conv_direct_fwd_flex_mfma.h"
#include "rocke/instance_conv_direct_grouped.h"

#include "rocke/abi.h"

#define ERR_CAP 1024

/* ABI 37 grew the spec by onchw, rb, cold_pf, spx, hcw and pf at its end:
 * a layout change must bump ROCKE_ABI_VERSION. */
static_assert(sizeof(rocke_fwd_flex_mfma_spec_t) == 136 && ROCKE_ABI_VERSION >= 37,
              "rocke_fwd_flex_mfma_spec_t layout changed: bump ROCKE_ABI_VERSION");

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

/* A stride-2 3x3 bf16 forward with C=192 and K=136 (the Python test's
 * _problem()). C=192 is a multiple of 64; K=136 is a multiple of 8. */
static rocke_fwd_flex_mfma_spec_t base_spec(void)
{
    rocke_fwd_flex_mfma_spec_t s = rocke_fwd_flex_mfma_spec_default();
    s.problem.N = 2;
    s.problem.H = 37;
    s.problem.W = 41;
    s.problem.groups = 1;
    s.problem.cpg = 192;
    s.problem.kpg = 136;
    s.problem.KH = 3;
    s.problem.KW = 3;
    s.problem.PAD = 1;
    s.problem.stride = 2;
    s.problem.dil_h = 1;
    s.problem.dil_w = 1;
    s.problem.dtype = "bf16";
    return s;
}

static void expect_ok(const char* what, const rocke_fwd_flex_mfma_spec_t* s)
{
    char reason[ERR_CAP];
    CHECK(rocke_fwd_flex_mfma_is_valid_spec(s, "gfx950", reason, sizeof reason),
          "%s refused: %s",
          what,
          reason);
}

static void expect_refused(const char* what,
                           const rocke_fwd_flex_mfma_spec_t* s,
                           const char* arch,
                           const char* expected)
{
    char reason[ERR_CAP];
    reason[0] = '\0';
    CHECK(!rocke_fwd_flex_mfma_is_valid_spec(s, arch, reason, sizeof reason), "%s accepted", what);
    CHECK(strcmp(reason, expected) == 0, "%s reason: got '%s', want '%s'", what, reason, expected);
}

static void test_accepted(void)
{
    rocke_fwd_flex_mfma_spec_t s = base_spec();
    expect_ok("base (bk=256 split_c=1)", &s);
    s.bk = 128;
    expect_ok("bk 128", &s);
    s = base_spec();
    s.split_c = 2;
    expect_ok("split_c 2 (C=192, C/64=3)", &s);
    s = base_spec();
    s.split_c = 3;
    expect_ok("split_c 3 (C=192, C/64=3)", &s);
    // per-axis padding: flex allows PAD_W != PAD (unlike pp)
    s = base_spec();
    s.problem.pad_w = 0;
    expect_ok("pad_w 0 with PAD 1 (per-axis ok)", &s);
    // 1x1 stride-2 layer
    s = base_spec();
    s.problem.KH = 1;
    s.problem.KW = 1;
    s.problem.PAD = 0;
    expect_ok("1x1 s2", &s);
    // 1x7 with column padding (stride 1, dilation 1)
    s = base_spec();
    s.problem.KH = 1;
    s.problem.KW = 7;
    s.problem.PAD = 0;
    s.problem.pad_w = 3;
    s.problem.stride = 1;
    expect_ok("1x7 pad_w=3 s1", &s);
    s = base_spec();
    s.bk = 64;
    expect_ok("bk 64", &s);
    s.bk = 192;
    expect_ok("bk 192", &s);
}

/* One accepted spec per WIP knob. */
static void test_knobs_accepted(void)
{
    rocke_fwd_flex_mfma_spec_t s = base_spec();
    s.bx = 128;
    s.bk = 128;
    expect_ok("bx 128", &s);
    s = base_spec();
    s.cs = 2;
    s.bx = 128;
    expect_ok("cs 2", &s);
    s = base_spec();
    s.cs = 4;
    s.bx = 128;
    s.bk = 128;
    expect_ok("cs 4", &s);
    s = base_spec();
    s.wt = true;
    expect_ok("wt", &s);
    s = base_spec();
    s.xcd = true;
    s.kmaj = true;
    expect_ok("xcd kmaj", &s);
    s = base_spec();
    s.xcd = 2;
    s.sw = true;
    expect_ok("xcd 2 sw", &s);
    s.xcd = 3;
    expect_ok("xcd 3 sw", &s);
    s = base_spec();
    s.sw = true;
    expect_ok("sw", &s);
    s = base_spec();
    s.grp = true;
    s.bk = 64;
    s.problem.groups = 2;
    s.problem.cpg = 64;
    s.problem.kpg = 72;
    expect_ok("grp", &s);
    s = base_spec();
    s.xt8 = true;
    expect_ok("xt8", &s);
    s = base_spec();
    s.flat = true;
    s.problem.cpg = 48;
    expect_ok("flat C 48", &s);
    s = base_spec();
    s.c_tail = true;
    s.problem.cpg = 200;
    expect_ok("c_tail C 200", &s);
    s = base_spec();
    s.k_tail = true;
    s.problem.kpg = 36;
    expect_ok("k_tail K 36", &s);
    s = base_spec();
    s.ds = true;
    s.wt = true;
    s.bk = 128;
    s.problem.cpg = 128;
    s.problem.kpg = 128;
    expect_ok("ds", &s);
    s.zf = true;
    s.problem.KH = 1;
    s.problem.KW = 1;
    s.problem.PAD = 0;
    expect_ok("ds zf (1x1 s2)", &s);
    s.zl = 8;
    s.bx = 128;
    expect_ok("ds zf zl", &s);
    s.xcd = 1;
    expect_refused("zl with xcd", &s, "gfx950", "zl: zf with cs 1, no xcd / k_tail");
    s.xcd = 0;
    s.zl = -1;
    expect_refused("zl -1", &s, "gfx950", "zl: zf with cs 1, no xcd / k_tail");
    s.zf = false;
    expect_refused("zl without zf", &s, "gfx950", "zl: needs zf");
    s.zl = 8;
    expect_refused("zl 8 without zf", &s, "gfx950", "zl: needs zf");
    /* The rules after the ds branch see the forward over dY with ds off: they
     * must test was_ds. flat and k_tail would validate on a ds spec (the
     * forward problem's C / K fit them) and k_tail / flat say "no ds". */
    s = base_spec();
    s.ds = true;
    s.bk = 128;
    s.problem.cpg = 128;
    s.problem.kpg = 200;
    s.flat = true;
    expect_refused("ds flat", &s, "gfx950", "flat: no c_tail, wt, ds or cs");
    s = base_spec();
    s.ds = true;
    s.bk = 128;
    s.problem.cpg = 36;
    s.problem.kpg = 128;
    s.k_tail = true;
    expect_refused("ds k_tail", &s, "gfx950", "k_tail: no cs, wt or ds");
    /* kmaj only reorders the items: a ds spec takes it (GPU-checked). */
    s = base_spec();
    s.ds = true;
    s.wt = true;
    s.bk = 128;
    s.problem.cpg = 128;
    s.problem.kpg = 128;
    s.xcd = 1;
    s.kmaj = true;
    expect_ok("ds xcd kmaj", &s);
}

static void test_arch_and_dtype_refusals(void)
{
    const char* wave64 = "fwd_flex_mfma is a wave64 MFMA kernel";
    rocke_fwd_flex_mfma_spec_t s = base_spec();
    expect_refused("gfx1250", &s, "gfx1250", wave64);
    expect_refused(
        "gfx942", &s, "gfx942", "fwd_flex_mfma needs the 16-byte LDS DMA (absent on gfx942)");
    expect_refused(
        "gfx90a", &s, "gfx90a", "fwd_flex_mfma needs the 16-byte LDS DMA (absent on gfx90a)");
    s.wave_size = 32;
    expect_refused("wave_size 32", &s, "gfx950", wave64);
    s = base_spec();
    s.problem.dtype = "fp32";
    expect_refused("fp32", &s, "gfx950", "fp16/bf16 only");
}

static void test_problem_refusals(void)
{
    struct
    {
        const char* what;
        void (*edit)(rocke_direct_conv_problem_t*);
        const char* expected;
    } cases[] = {
        {"N 0", [](rocke_direct_conv_problem_t* p) { p->N = 0; }, "N must be >= 1 (got 0)"},
        {"cpg 0", [](rocke_direct_conv_problem_t* p) { p->cpg = 0; }, "cpg must be >= 1 (got 0)"},
        {"kpg 0", [](rocke_direct_conv_problem_t* p) { p->kpg = 0; }, "kpg must be >= 1 (got 0)"},
        {"groups 2", [](rocke_direct_conv_problem_t* p) { p->groups = 2; }, "groups must be 1"},
        {"stride 0",
         [](rocke_direct_conv_problem_t* p) { p->stride = 0; },
         "stride and dilation must be >= 1 (got s0 d1x1)"},
        {"dil_h 0",
         [](rocke_direct_conv_problem_t* p) { p->dil_h = 0; },
         "stride and dilation must be >= 1 (got s2 d0x1)"},
        {"dil_w 0",
         [](rocke_direct_conv_problem_t* p) { p->dil_w = 0; },
         "stride and dilation must be >= 1 (got s2 d1x0)"},
        {"cpg 12",
         [](rocke_direct_conv_problem_t* p) { p->cpg = 12; },
         "C 12 must be a multiple of 64"},
        {"kpg 10",
         [](rocke_direct_conv_problem_t* p) { p->kpg = 10; },
         "K 10 must be a multiple of 8 (16-byte output writes)"},
        {"pad_w -3",
         [](rocke_direct_conv_problem_t* p) { p->pad_w = -3; },
         "pad_w must be -1 (PAD) or a column padding of at least 0 (got -3)"},
        {"input image",
         [](rocke_direct_conv_problem_t* p) {
             p->H = 1024;
             p->W = 2048;
             p->cpg = 768;
             p->kpg = 768;
         },
         "input exceeds 2147483647 B, the i32 buffer range"},
        {"output image",
         [](rocke_direct_conv_problem_t* p) {
             p->H = 16;
             p->W = 16;
             p->cpg = 64;
             p->kpg = 1 << 27;
         },
         "output exceeds 2147483647 B, the i32 buffer range"},
        {"weights",
         [](rocke_direct_conv_problem_t* p) {
             p->H = 1;
             p->W = 1;
             p->cpg = 1 << 14;
             p->kpg = 1 << 14;
         },
         "weights exceeds 2147483647 B, the i32 buffer range"},
        {"tap count (offset table LDS at bk 256)",
         [](rocke_direct_conv_problem_t* p) {
             p->KH = 6;
             p->KW = 6;
             p->PAD = 0;
             p->stride = 1;
         },
         "LDS 172032 B > 163840"},
    };
    for(const auto& c : cases)
    {
        rocke_fwd_flex_mfma_spec_t s = base_spec();
        c.edit(&s.problem);
        expect_refused(c.what, &s, "gfx950", c.expected);
    }
}

static void test_knob_refusals(void)
{
    rocke_fwd_flex_mfma_spec_t s = base_spec();
    s.bk = 96;
    expect_refused("bk 96", &s, "gfx950", "bk must be 64, 128, 192 or 256");
    s = base_spec();
    s.bk = 64;
    s.problem.KH = 6;
    s.problem.KW = 6;
    s.problem.PAD = 0;
    s.problem.stride = 1;
    expect_refused("tap count", &s, "gfx950", "more than 32 taps (the DMA offset table's LDS)");
    // split_c out of range: C=192, C/64=3, so split_c=4 is too large
    s = base_spec();
    s.split_c = 4;
    expect_refused("split_c 4 with C=192", &s, "gfx950", "split_c 4 must be in [1, C / 64]");
    // split_c=0 is also invalid
    s = base_spec();
    s.split_c = 0;
    expect_refused("split_c 0", &s, "gfx950", "split_c 0 must be in [1, C / 64]");
    // four 1 GiB slabs: each within the buffer range, 4 GiB in all
    s = base_spec();
    s.problem.N = 32;
    s.problem.H = s.problem.W = 255;
    s.problem.cpg = 256;
    s.problem.kpg = 512;
    s.problem.stride = 2;
    s.split_c = 4;
    expect_refused("workspace 4 GiB",
                   &s,
                   "gfx950",
                   "workspace exceeds 2147483647 B, the i32 byte-count kernarg");
}

/* The refusals of the WIP knobs, one per rule. */
static void test_wip_knob_refusals(void)
{
    struct
    {
        const char* what;
        void (*edit)(rocke_fwd_flex_mfma_spec_t*);
        const char* expected;
    } cases[] = {
        {"bk 192 bx 128",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->bk = 192;
             s->bx = 128;
         },
         "bk 192 needs bx 256"},
        {"bx 96",
         [](rocke_fwd_flex_mfma_spec_t* s) { s->bx = 96; },
         "bx must be 256, 192, or 128 with bk 128 / 256"},
        {"bx 128 bk 64",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->bx = 128;
             s->bk = 64;
         },
         "bx must be 256, 192, or 128 with bk 128 / 256"},
        {"cs 3", [](rocke_fwd_flex_mfma_spec_t* s) { s->cs = 3; }, "cs must be 1, 2 or 4"},
        {"cs 2 bk 128",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->cs = 2;
             s->bx = 128;
             s->bk = 128;
         },
         "cs 2: bx 128 and bk 256 only, no c_tail, ds or flat"},
        {"cs 2 2x2",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->cs = 2;
             s->bx = 128;
             s->problem.KH = 2;
             s->problem.KW = 2;
         },
         "cs 2: the tap count must be a multiple of 3 (a tap's stage is fixed)"},
        {"cs 2 C 200",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->cs = 2;
             s->bx = 128;
             s->problem.cpg = 200;
         },
         "cs 2: C must be a multiple of 64"},
        {"cs 4 bk 256",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->cs = 4;
             s->bx = 128;
         },
         "cs 4: bx 128 and bk 128 only, no c_tail"},
        {"cs 4 split_c 2",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->cs = 4;
             s->bx = 128;
             s->bk = 128;
             s->split_c = 2;
         },
         "cs 4: C must be a multiple of 64 and >= 256 (two chunks per piece)"},
        {"wt bk 64",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->wt = true;
             s->bk = 64;
         },
         "wt: bk 128 / 192 / 256 only, no c_tail with cs 4"},
        {"kmaj without xcd",
         [](rocke_fwd_flex_mfma_spec_t* s) { s->kmaj = true; },
         "kmaj: needs xcd, no grp"},
        {"sw 1x1",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->sw = true;
             s->problem.KH = 1;
             s->problem.KW = 1;
             s->problem.PAD = 0;
         },
         "sw: cs 1 only, no ds or flat, at least 3 taps"},
        {"grp dense",
         [](rocke_fwd_flex_mfma_spec_t* s) { s->grp = true; },
         "grp: grouped problems only"},
        {"grp split_c",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->grp = true;
             s->split_c = 2;
             s->problem.groups = 2;
             s->problem.cpg = 64;
             s->problem.kpg = 72;
         },
         "grp: cs 1 and split_c 1, no ds, flat, k_tail or xt8"},
        {"xt8 bk 64",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->xt8 = true;
             s->bk = 64;
         },
         "xt8: bx 256 / 192, bk 128 / 256, cs 1 only"},
        {"flat wt",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->flat = true;
             s->wt = true;
         },
         "flat: no c_tail, wt, ds or cs"},
        {"flat C 192",
         [](rocke_fwd_flex_mfma_spec_t* s) { s->flat = true; },
         "flat: C 192 must be a multiple of 8 and not of 64"},
        {"c_tail C 192",
         [](rocke_fwd_flex_mfma_spec_t* s) { s->c_tail = true; },
         "c_tail: C 192 must be a multiple of 8 and not of 64"},
        {"k_tail K 136",
         [](rocke_fwd_flex_mfma_spec_t* s) { s->k_tail = true; },
         "k_tail: K 136 must not be a multiple of 8"},
        {"k_tail wt",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->k_tail = true;
             s->wt = true;
             s->problem.kpg = 36;
         },
         "k_tail: no cs, wt or ds"},
        {"zf without ds", [](rocke_fwd_flex_mfma_spec_t* s) { s->zf = true; }, "zf: needs ds"},
        {"ds stride 1",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->ds = true;
             s->wt = true;
             s->problem.stride = 1;
         },
         "ds: a dense strided dgrad without dilation"},
        {"ds h1 on 37 rows",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->ds = true;
             s->wt = true;
             s->h1 = true;
             s->bk = 128;
             s->problem.cpg = 128;
             s->problem.kpg = 128;
         },
         "h1: one dX row, a 1 x S filter and no row padding"},
        {"ds zf split_c",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->ds = true;
             s->wt = true;
             s->zf = true;
             s->split_c = 2;
             s->bk = 128;
             s->problem.cpg = 128;
             s->problem.kpg = 128;
             s->problem.KH = 1;
             s->problem.KW = 1;
             s->problem.PAD = 0;
         },
         "zf: split_c 1 and wt only, no h1"},
        {"ds zf 3x3",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->ds = true;
             s->wt = true;
             s->zf = true;
             s->bk = 128;
             s->problem.cpg = 128;
             s->problem.kpg = 128;
         },
         "zf: one output phase with taps, the others none"},
        {"ds 1x1 without zf",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->ds = true;
             s->wt = true;
             s->bk = 128;
             s->problem.cpg = 128;
             s->problem.kpg = 128;
             s->problem.KH = 1;
             s->problem.KW = 1;
             s->problem.PAD = 0;
         },
         "ds: an output phase without taps"},
        /* zf keeps the dX pixel index in the low 26 bits: exactly 2^26
         * pixels are refused by the zf gate, one fewer passes it (and the dX
         * i32 buffer range refuses it next). */
        {"ds zf 2^26 pixels",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->ds = true;
             s->wt = true;
             s->zf = true;
             s->bk = 128;
             s->problem.N = 1;
             s->problem.H = 8192;
             s->problem.W = 8192;
             s->problem.cpg = 128;
             s->problem.kpg = 128;
             s->problem.KH = 1;
             s->problem.KW = 1;
             s->problem.PAD = 0;
         },
         "zf: dX pixels exceed 2^26"},
        {"ds zf 2^26 - 1 pixels",
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->ds = true;
             s->wt = true;
             s->zf = true;
             s->bk = 128;
             s->problem.N = 1;
             s->problem.H = 8192;
             s->problem.W = 8191;
             s->problem.cpg = 128;
             s->problem.kpg = 128;
             s->problem.KH = 1;
             s->problem.KW = 1;
             s->problem.PAD = 0;
         },
         "dX exceeds 2147483647 B, the i32 buffer range"},
    };
    for(const auto& c : cases)
    {
        rocke_fwd_flex_mfma_spec_t s = base_spec();
        c.edit(&s);
        expect_refused(c.what, &s, "gfx950", c.expected);
    }
}

/* The xcd values and the dgrad phases of the cs 4 kernel. */
static void test_xcd_and_cs4_ds_refusals(void)
{
    rocke_fwd_flex_mfma_spec_t s = base_spec();
    s.xcd = 4;
    expect_refused(
        "xcd 4", &s, "gfx950", "xcd: off, on, 2 (contiguous XCD runs) or 3 (no rotation)");
    s.xcd = 2;
    expect_refused("xcd 2 without sw", &s, "gfx950", "xcd 2 / 3: sw, cs 1, no ds / zl");
    s.xcd = 3;
    expect_refused("xcd 3 without sw", &s, "gfx950", "xcd 2 / 3: sw, cs 1, no ds / zl");
    s = base_spec();
    s.problem.cpg = 128;
    s.problem.kpg = 128;
    s.bx = 128;
    s.bk = 128;
    s.cs = 4;
    s.ds = true;
    s.wt = true;
    expect_refused("cs 4 ds", &s, "gfx950", "ds: no cs 4 (its kernel has no dgrad phases)");
}

/* The knobs a ds (dgrad) spec may not combine with: each rule tests was_ds, the
 * forward over dY with ds off, so a ds spec that validates otherwise must hit
 * it. grp is not reachable here: ds needs groups 1 and grp needs a grouped
 * problem, so the grouped refusal is pinned by flat in the table above. */
static rocke_fwd_flex_mfma_spec_t ds_base_spec(void)
{
    rocke_fwd_flex_mfma_spec_t s = base_spec();
    s.ds = true;
    s.wt = true;
    s.bk = 128;
    s.problem.cpg = 128;
    s.problem.kpg = 128;
    return s;
}

static void test_ds_exclusions(void)
{
    rocke_fwd_flex_mfma_spec_t s = ds_base_spec();
    expect_ok("ds base", &s);
    s.sw = true;
    expect_refused("ds sw", &s, "gfx950", "sw: cs 1 only, no ds or flat, at least 3 taps");
    for(int xcd = 2; xcd <= 3; ++xcd)
    {
        s = ds_base_spec();
        s.sw = true;
        s.xcd = xcd;
        expect_refused(xcd == 2 ? "ds sw xcd 2" : "ds sw xcd 3",
                       &s,
                       "gfx950",
                       "xcd 2 / 3: sw, cs 1, no ds / zl");
    }
    s = ds_base_spec();
    s.onchw = true;
    expect_refused("ds onchw", &s, "gfx950", "onchw: cs 1 / 2 and split_c 1, no ds, grp or k_tail");
}

/* The rules of rb, cold_pf, hcw, pf and bx 192, each on the spec that reaches
 * it first (Python test_direct_fwd_flex_knobs.py _STAGE_KNOB_REFUSALS). The
 * ds rows pin the was_ds half of a rule. cold_pf is checked before the ds
 * LDS sum that reads it. */
static void test_stage_knob_refusals(void)
{
    static const char* const kPf = "pf: 1 to 6, no ds; cs 1: no flat, grp, zl or spx";
    static const char* const kBx192 = "bx 192: cs 1 and bk 128 / 256 only, no ds, grp or zl";
    struct
    {
        const char* what;
        bool strided; /* the ds problem: C 256, K 128, stride 2 */
        void (*edit)(rocke_fwd_flex_mfma_spec_t*);
        const char* expected;
    } cases[] = {
        {"rb 4", false, [](rocke_fwd_flex_mfma_spec_t* s) { s->rb = 4; }, "rb: 0..3"},
        {"rb -1", false, [](rocke_fwd_flex_mfma_spec_t* s) { s->rb = -1; }, "rb: 0..3"},
        {"rb 2 cs 2",
         false,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->rb = 2;
             s->cs = 2;
             s->bx = 128;
         },
         "rb 2: cs 1 only"},
        {"cold_pf 3",
         false,
         [](rocke_fwd_flex_mfma_spec_t* s) { s->cold_pf = 3; },
         "cold_pf: 0, 1 or 2"},
        {"cold_pf -1",
         false,
         [](rocke_fwd_flex_mfma_spec_t* s) { s->cold_pf = -1; },
         "cold_pf: 0, 1 or 2"},
        /* INT_MAX: 2 + cold_pf in the ds LDS sum would overflow */
        {"cold_pf INT_MAX ds",
         true,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->ds = true;
             s->wt = true;
             s->cold_pf = 2147483647;
         },
         "cold_pf: 0, 1 or 2"},
        {"cold_pf 2 sw",
         false,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->cold_pf = 2;
             s->sw = true;
             s->bk = 128;
         },
         "cold_pf 2: ds only"},
        {"cold_pf 2 bk 256",
         false,
         [](rocke_fwd_flex_mfma_spec_t* s) { s->cold_pf = 2; },
         "cold_pf 2: ds only"},
        {"cold_pf 1 ds without wt",
         true,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->ds = true;
             s->cold_pf = 1;
             s->bx = 128;
             s->bk = 128;
         },
         "cold_pf with ds: wt, cs 1, no zf / h1"},
        {"cold_pf 1 without sw",
         false,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->cold_pf = 1;
             s->bk = 128;
         },
         "cold_pf: sw with bk 128 only, no grp"},
        {"cold_pf 1 sw bk 256",
         false,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->cold_pf = 1;
             s->sw = true;
             s->bx = 128;
         },
         "cold_pf: sw with bk 128 only, no grp"},
        {"hcw cs 1", false, [](rocke_fwd_flex_mfma_spec_t* s) { s->hcw = true; }, "hcw: cs 2 only"},
        {"hcw cs 4",
         false,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->hcw = true;
             s->cs = 4;
             s->bx = 128;
             s->bk = 128;
             s->problem.cpg = 256;
         },
         "hcw: cs 2 only"},
        {"pf 7", false, [](rocke_fwd_flex_mfma_spec_t* s) { s->pf = 7; }, kPf},
        {"pf -1", false, [](rocke_fwd_flex_mfma_spec_t* s) { s->pf = -1; }, kPf},
        {"pf 7 ds",
         true,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->ds = true;
             s->wt = true;
             s->pf = 7;
         },
         kPf},
        {"pf 1 ds",
         true,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->ds = true;
             s->wt = true;
             s->pf = 1;
         },
         kPf},
        {"pf 1 flat",
         false,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->pf = 1;
             s->flat = true;
             s->bk = 128;
             s->problem.cpg = 200;
         },
         kPf},
        {"pf 1 spx",
         false,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->pf = 1;
             s->split_c = 2;
             s->spx = true;
             s->problem.cpg = 256;
         },
         kPf},
        {"bx 192 cs 2",
         false,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->bx = 192;
             s->cs = 2;
         },
         kBx192},
        {"bx 192 bk 64",
         false,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->bx = 192;
             s->bk = 64;
         },
         kBx192},
        {"bx 192 ds",
         true,
         [](rocke_fwd_flex_mfma_spec_t* s) {
             s->ds = true;
             s->wt = true;
             s->bx = 192;
             s->bk = 128;
         },
         kBx192},
    };
    for(const auto& c : cases)
    {
        rocke_fwd_flex_mfma_spec_t s = base_spec();
        /* the Python test's _problem(): N 2, 19 x 21, C 128, K 136, 3x3 pad 1 */
        s.problem.H = 19;
        s.problem.W = 21;
        s.problem.cpg = 128;
        s.problem.stride = 1;
        if(c.strided)
        {
            s.problem.cpg = 256;
            s.problem.kpg = 128;
            s.problem.stride = 2;
        }
        c.edit(&s);
        expect_refused(c.what, &s, "gfx950", c.expected);
    }
}

/* A tiled dgrad filter transpose spec over a 3x3 problem with the given
 * channels and dtype. */
static rocke_direct_transpose_weights_dgrad_spec_t
    tiled_transpose_spec(int cpg, int kpg, const char* dtype, bool runtime_channels)
{
    rocke_direct_transpose_weights_dgrad_spec_t s;
    memset(&s, 0, sizeof s);
    s.problem = rocke_direct_conv_problem_default();
    s.problem.N = 2;
    s.problem.H = 19;
    s.problem.W = 21;
    s.problem.groups = 1;
    s.problem.cpg = cpg;
    s.problem.kpg = kpg;
    s.problem.KH = 3;
    s.problem.KW = 3;
    s.problem.PAD = 1;
    s.problem.stride = 1;
    s.problem.dil_h = 1;
    s.problem.dil_w = 1;
    s.problem.dtype = dtype;
    s.runtime_channels = runtime_channels;
    s.tiled = true;
    return s;
}

static void expect_transpose_refused(const char* what,
                                     const rocke_direct_transpose_weights_dgrad_spec_t* s,
                                     const char* expected)
{
    rocke_ir_builder_t b = {};
    rocke_kernel_def_t* k;
    if(rocke_ir_builder_init(&b, "tiled_transpose_refusal") != ROCKE_OK)
    {
        CHECK(false, "%s: builder init failed", what);
        return;
    }
    k = rocke_build_direct_transpose_weights_dgrad_new(&b, s, "gfx950");
    CHECK(k == NULL, "%s: the build was not refused", what);
    const char* err = rocke_ir_builder_error(&b);
    CHECK(err != NULL && strstr(err, expected) != NULL,
          "%s: reason \"%s\" lacks \"%s\"",
          what,
          err ? err : "(none)",
          expected);
    rocke_ir_builder_free(&b);
}

static void test_tiled_transpose_refusals(void)
{
    rocke_direct_transpose_weights_dgrad_spec_t s = tiled_transpose_spec(204, 72, "fp16", true);
    expect_transpose_refused(
        "cpg 204", &s, "tiled dgrad filter transpose needs cpg and kpg to be multiples of 8");
    s = tiled_transpose_spec(64, 72, "fp16", false);
    expect_transpose_refused(
        "static channels", &s, "tiled dgrad filter transpose needs runtime channels and fp16/bf16");
    s = tiled_transpose_spec(64, 72, "fp32", true);
    expect_transpose_refused(
        "fp32", &s, "tiled dgrad filter transpose needs runtime channels and fp16/bf16");
}

/* items() counts the K tiles of each group (Python's FwdFlexMfmaSpec.items,
 * test_direct_fwd_flex_mfma.test_grouped_items): groups * ceil(kpg / bk), not
 * ceil(total_k / bk). The two agree at groups == 1, the only grouping this
 * engine builds (it refuses groups != 1; the grouped grp WIP is Python's). */
static void test_items_count_k_tiles_per_group(void)
{
    rocke_fwd_flex_mfma_spec_t s = base_spec();
    s.problem.stride = 1;
    s.problem.H = 19;
    s.problem.W = 21; /* NX = 2 * 19 * 21 = 798: 4 pixel tiles of 256 */
    s.problem.groups = 3;
    s.problem.cpg = 64;
    s.problem.kpg = 200;
    s.bk = 128;
    CHECK(rocke_fwd_flex_mfma_items(&s) == 4LL * 3 * 2,
          "grouped items: got %lld, want 24",
          rocke_fwd_flex_mfma_items(&s));
    expect_refused("groups 3", &s, "gfx950", "groups must be 1");
    s.problem.groups = 1;
    s.problem.kpg = 600;
    CHECK(rocke_fwd_flex_mfma_items(&s) == 4LL * 5,
          "dense items: got %lld, want 20",
          rocke_fwd_flex_mfma_items(&s));
}

int main(void)
{
    test_accepted();
    test_knobs_accepted();
    test_wip_knob_refusals();
    test_items_count_k_tiles_per_group();
    test_arch_and_dtype_refusals();
    test_problem_refusals();
    test_knob_refusals();
    test_xcd_and_cs4_ds_refusals();
    test_ds_exclusions();
    test_stage_knob_refusals();
    test_tiled_transpose_refusals();
    if(g_failures != 0)
    {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("conv_direct_fwd_flex_mfma_host: OK\n");
    return 0;
}
