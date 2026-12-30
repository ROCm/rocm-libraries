// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only regression test for the C++ depthwise dgrad entries
 * (rocke/instance_conv_direct_grouped_dw_dgrad.h and the dgrad mode of
 * rocke_direct_depthwise_tiled_spec_t).
 *
 * The byte-identity gate compares only the kernels both engines build, so it
 * does not see:
 *   - the failure path of rocke_direct_depthwise_dgrad_stream_lower_to_llvm
 *     when the kernel name does not fit its buffer: the builder is never
 *     initialised, and the cleanup must still be well defined;
 *   - pad_w values below -1, which are no column padding and must be refused
 *     rather than read as PAD;
 *   - the kernel name of a tiled dgrad spec whose column padding differs from
 *     its row padding, which must differ from the same spec at another column
 *     padding (and stay unchanged when both paddings are equal);
 *   - a tiled dgrad spec with more than one channel per lane, which the
 *     rotated-filter mode does not implement and must refuse;
 *   - a per-axis padding given to the WMMA convolutions that offset
 *     columns by PAD, which must refuse it; the direct and small-K WMMA
 *     forwards offset columns by PAD_W and must take it (pad_w below -1
 *     is refused everywhere);
 *   - the knob sets of the direct and tap-outer WMMA forwards whose kernel
 *     would read wrong data or wait too little, which their validators must
 *     refuse with Python's reason (and the neighbouring sets they must keep):
 *     a grouped KxK strided view, a polyphase view whose column padding is
 *     below S / 2, a zero ck (refused, not divided by), a padded polyphase
 *     view whose chunk is wider than one wave zeroes, and a tap-outer TDM
 *     split over more than 2 stages;
 *   - the shared host arithmetic the forward WMMA validators and grids read:
 *     rocke_floor_div / rocke_ceil_div (Python's // and ceil_div, for any
 *     sign) and DirectConvProblem.Ho / Wo, which a too-small input must give
 *     as Python does (floor, not truncation);
 *   - the forward WMMA validator tail's refusal of an unknown scheduler, which
 *     must carry normalize_scheduler_strategy's text, choices included (and
 *     so must the dgrad WMMA and Winograd GEMM validators), the name quoted
 *     as Python's repr (rocke_py_str_repr, the engine's one port);
 *   - the direct wgrad validators' refusal of a dilated problem, which must
 *     carry conv_direct_grouped.dilation_reason's text;
 *   - the tiled direct wgrad host geometry (channel tiles, segments, splits)
 *     the grid is sized with, which no kernel IR carries, against Python's
 *     counts, auto launch (rows_per_seg 0) included, and its refusal of a
 *     rows_per_seg that is not a multiple of the row unroll;
 *   - a zero or negative extent (N, H, W, groups, cpg, kpg, KH, KW) given to
 *     the dw fwd and forward WMMA validators, which must refuse it first with
 *     conv_direct_grouped.problem_dims_reason's text.
 *   - rocke_build_direct_dw_fwd_wmma called with a NULL arch on an
 *     initialised builder, which must default to gfx1250 (as the _new and
 *     lower entries do) and build the same IR as an explicit "gfx1250";
 *   - the spatial depthwise validator's refusal of a negative block_h and
 *     of a row tile whose grid z (N * ceil(Ho / block_h)) passes 65535;
 *   - the specs the Toeplitz form of the windowed depthwise dgrad refuses
 *     (parity configs 68..72 of conv_direct_dgrad_ext_emit): the CI goldens
 *     run the Python engine only, so the C++ reasons are checked here.
 */
#include <ctype.h>
#include <initializer_list>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/abi.h"
#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/instance_conv_dgrad_patch_wmma.h"
#include "rocke/instance_conv_dgrad_smallc_wmma.h"
#include "rocke/instance_conv_direct_dgrad_wmma.h"
#include "rocke/instance_conv_direct_dw_fwd_wmma.h"
#include "rocke/instance_conv_direct_dw_wgrad.h"
#include "rocke/instance_conv_direct_dw_wgrad_mfma.h"
#include "rocke/instance_conv_direct_dw_wgrad_wmma.h"
#include "rocke/instance_conv_direct_fwd_gstream_wmma.h"
#include "rocke/instance_conv_direct_fwd_tapouter_wmma.h"
#include "rocke/instance_conv_direct_fwd_wmma.h"
#include "rocke/instance_conv_direct_grouped.h"
#include "rocke/instance_conv_direct_grouped_dw_dgrad.h"
#include "rocke/instance_conv_direct_grouped_wgrad_mfma.h"
#include "rocke/instance_conv_direct_grouped_wgrad_wmma.h"
#include "rocke/instance_conv_direct_nchw_common_internal.hpp"
#include "rocke/instance_conv_direct_nchw_fwd.h"
#include "rocke/instance_conv_direct_wgrad_gather.h"
#include "rocke/instance_conv_direct_wgrad_tiled.h"
#include "rocke/instance_conv_direct_wgrad_wmma.h"
#include "rocke/instance_conv_fwd_small_wmma.h"
#include "rocke/instance_conv_implicit_gemm_dgrad.h"
#include "rocke/instance_conv_winograd_gemm_wmma.h"
#include "rocke/lower_llvm.h"

/* Layout canaries, as in test_mma_catalog_lookup.cpp: growing
 * rocke_direct_fwd_wmma_spec_t, rocke_direct_dgrad_wmma_spec_t or
 * rocke_dw_wgrad_fold_spec_t fails the build here until ROCKE_ABI_VERSION in
 * rocke/abi.h moves with it. 64-bit only. */
#if INTPTR_MAX == INT64_MAX
static_assert(sizeof(rocke_direct_fwd_wmma_spec_t) == 152 && ROCKE_ABI_VERSION >= 8,
              "rocke_direct_fwd_wmma_spec_t changed size: bump ROCKE_ABI_VERSION in "
              "rocke/abi.h, then update this pin");
static_assert(sizeof(rocke_dw_wgrad_fold_spec_t) == 40 && ROCKE_ABI_VERSION >= 29,
              "rocke_dw_wgrad_fold_spec_t changed size: bump ROCKE_ABI_VERSION in "
              "rocke/abi.h, then update this pin");
static_assert(sizeof(rocke_direct_dgrad_wmma_spec_t) == 144 && ROCKE_ABI_VERSION >= 28,
              "rocke_direct_dgrad_wmma_spec_t changed size: bump ROCKE_ABI_VERSION in "
              "rocke/abi.h, then update this pin");
#endif

#define ERR_CAP 1024
#define NAME_CAP 512

/* Layout canary for the public native-NCHW fwd spec: a caller allocates
 * rocke_direct_nchw_fwd_spec_t from its own header, so growing it must move
 * ROCKE_ABI_VERSION too (32 added the smallk/swizzle/skew/persist knobs, 34
 * the w_tail / c_tail / c_mask / grouped / row_bands knobs). Editing
 * the struct fails the build here; the fix is to bump ROCKE_ABI_VERSION in
 * platform/cpp/include/rocke/abi.h and BINARY_ABI in
 * platform/python/rocke/core/native_engine.py, then update this pin.
 * 64-bit only. */
#if INTPTR_MAX == INT64_MAX
static_assert(sizeof(rocke_direct_nchw_fwd_spec_t) == 184 && ROCKE_ABI_VERSION >= 34,
              "rocke_direct_nchw_fwd_spec_t changed size: bump ROCKE_ABI_VERSION in "
              "rocke/abi.h, then update this pin");
#endif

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

static rocke_direct_conv_problem_t dw_problem(int KH, int KW, int PAD, int pad_w)
{
    rocke_direct_conv_problem_t p = rocke_direct_conv_problem_default();
    p.N = 2;
    p.H = 16;
    p.W = 16;
    p.groups = 64;
    p.cpg = 1;
    p.kpg = 1;
    p.KH = KH;
    p.KW = KW;
    p.PAD = PAD;
    p.pad_w = pad_w;
    return p;
}

static rocke_direct_depthwise_tiled_spec_t tiled_dgrad(rocke_direct_conv_problem_t p)
{
    rocke_direct_depthwise_tiled_spec_t s = rocke_direct_depthwise_tiled_spec_default();
    s.problem = p;
    s.block_w = 8;
    s.block_h = 2;
    s.wave_size = 32;
    s.dgrad = true;
    return s;
}

static rocke_direct_depthwise_dgrad_stream_spec_t stream(rocke_direct_conv_problem_t p)
{
    rocke_direct_depthwise_dgrad_stream_spec_t s
        = rocke_direct_depthwise_dgrad_stream_spec_default();
    s.problem = p;
    s.wave_size = 32;
    return s;
}

/* A name past the 256-byte buffer fails before rocke_ir_builder_init: the
 * entry must return an error, not read or free an uninitialised builder. */
static void test_stream_lower_name_overflow(void)
{
    char long_name[400];
    char err[ERR_CAP];
    char* ll = NULL;
    rocke_direct_depthwise_dgrad_stream_spec_t s = stream(dw_problem(3, 3, 1, -1));
    rocke_status_t st;

    memset(long_name, 'x', sizeof(long_name) - 1);
    long_name[sizeof(long_name) - 1] = '\0';
    s.name = long_name;
    err[0] = '\0';
    st = rocke_direct_depthwise_dgrad_stream_lower_to_llvm(
        &s, "gfx1250", ROCKE_LLVM_FLAVOR_LLVM20, &ll, err, sizeof(err));
    CHECK(st != ROCKE_OK, "an overflowing kernel name must fail the lowering");
    CHECK(ll == NULL, "no IR on failure");
    CHECK(err[0] != '\0', "the failure carries a reason");
    free(ll);

    /* The same spec with its default name still lowers. */
    s = stream(dw_problem(3, 3, 1, -1));
    st = rocke_direct_depthwise_dgrad_stream_lower_to_llvm(
        &s, "gfx1250", ROCKE_LLVM_FLAVOR_LLVM20, &ll, err, sizeof(err));
    CHECK(st == ROCKE_OK && ll != NULL, "default-name lowering failed: %s", err);
    free(ll);
}

static void test_pad_w_below_minus_one_refused(void)
{
    char reason[ERR_CAP];
    rocke_direct_depthwise_tiled_spec_t t = tiled_dgrad(dw_problem(5, 5, 1, -2));
    rocke_direct_depthwise_dgrad_stream_spec_t s = stream(dw_problem(3, 3, 1, -3));

    CHECK(rocke_direct_depthwise_tiled_validate(&t, reason, sizeof(reason)) != ROCKE_OK,
          "tiled dgrad accepted pad_w=-2");
    CHECK(strstr(reason, "pad_w") != NULL, "reason names pad_w: %s", reason);
    t.dgrad = false;
    CHECK(rocke_direct_depthwise_tiled_validate(&t, reason, sizeof(reason)) != ROCKE_OK,
          "forward tiled accepted pad_w=-2");
    CHECK(rocke_direct_depthwise_dgrad_stream_validate(&s, reason, sizeof(reason)) != ROCKE_OK,
          "stream validate accepted pad_w=-3");
    CHECK(!rocke_direct_depthwise_dgrad_stream_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "stream is_valid accepted pad_w=-3");

    /* -1 (PAD) and an explicit value equal to PAD stay valid. */
    t = tiled_dgrad(dw_problem(5, 5, 1, -1));
    CHECK(rocke_direct_depthwise_tiled_validate(&t, reason, sizeof(reason)) == ROCKE_OK,
          "tiled dgrad refused pad_w=-1: %s",
          reason);
    s = stream(dw_problem(3, 3, 1, 1));
    CHECK(rocke_direct_depthwise_dgrad_stream_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "stream refused pad_w=PAD: %s",
          reason);
}

/* pad_w = -1 is the "same as PAD" sentinel the Python DirectConvProblem sends
 * for every square-padded problem (all of gfx950's): the C++ consumers read the
 * column padding through rocke_direct_conv_problem_pad_w and must see PAD. */
static void test_pad_w_sentinel_reads_as_pad(void)
{
    rocke_direct_conv_problem_t p = dw_problem(3, 3, 2, -1);

    CHECK(rocke_direct_conv_problem_pad_w(&p) == 2, "pad_w=-1 did not read as PAD");
    p.pad_w = 2;
    CHECK(rocke_direct_conv_problem_pad_w(&p) == 2, "pad_w equal to PAD changed");
    p.pad_w = 0;
    CHECK(rocke_direct_conv_problem_pad_w(&p) == 0, "an explicit pad_w=0 read as PAD");
    p.pad_w = 1;
    CHECK(rocke_direct_conv_problem_pad_w(&p) == 1, "an explicit pad_w was not honoured");
}

/* The row-streaming kernel offsets columns by PAD: it takes one padding. */
static void test_stream_refuses_per_axis_padding(void)
{
    char reason[ERR_CAP];
    rocke_direct_depthwise_dgrad_stream_spec_t s = stream(dw_problem(5, 5, 2, 1));
    CHECK(rocke_direct_depthwise_dgrad_stream_validate(&s, reason, sizeof(reason)) != ROCKE_OK,
          "stream validate accepted PAD=2 x PAD_W=1");
    CHECK(!rocke_direct_depthwise_dgrad_stream_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "stream is_valid accepted PAD=2 x PAD_W=1");
}

static void test_tiled_dgrad_name_carries_per_axis_padding(void)
{
    char n0[NAME_CAP], n1[NAME_CAP], nsym[NAME_CAP], ndef[NAME_CAP];
    rocke_direct_depthwise_tiled_spec_t a = tiled_dgrad(dw_problem(5, 5, 2, 0));
    rocke_direct_depthwise_tiled_spec_t b = tiled_dgrad(dw_problem(5, 5, 2, 1));
    rocke_direct_depthwise_tiled_spec_t sym = tiled_dgrad(dw_problem(5, 5, 2, 2));
    rocke_direct_depthwise_tiled_spec_t def = tiled_dgrad(dw_problem(5, 5, 2, -1));

    CHECK(rocke_direct_depthwise_tiled_kernel_name(&a, n0, sizeof(n0)) == ROCKE_OK, "name a");
    CHECK(rocke_direct_depthwise_tiled_kernel_name(&b, n1, sizeof(n1)) == ROCKE_OK, "name b");
    CHECK(rocke_direct_depthwise_tiled_kernel_name(&sym, nsym, sizeof(nsym)) == ROCKE_OK,
          "name sym");
    CHECK(rocke_direct_depthwise_tiled_kernel_name(&def, ndef, sizeof(ndef)) == ROCKE_OK,
          "name def");
    CHECK(strcmp(n0, n1) != 0, "pad_w 0 and 1 share the name %s", n0);
    CHECK(strstr(n0, "_f5x5_p2x0_") != NULL, "missing padding tag: %s", n0);
    CHECK(strcmp(nsym, ndef) == 0, "equal paddings must keep one name (%s vs %s)", nsym, ndef);
    CHECK(strstr(ndef, "_p2x") == NULL, "equal paddings gained a tag: %s", ndef);
}

/* The rotated-filter dgrad mode packs one channel per lane; cpl > 1 is the
 * forward mode's packed kernel only. */
static void test_tiled_dgrad_refuses_cpl(void)
{
    char reason[ERR_CAP];
    rocke_direct_depthwise_tiled_spec_t t = tiled_dgrad(dw_problem(5, 5, 2, -1));
    t.cpl = 2;
    CHECK(rocke_direct_depthwise_tiled_validate(&t, reason, sizeof(reason)) != ROCKE_OK,
          "tiled dgrad accepted cpl=2");
    CHECK(strstr(reason, "cpl=2") != NULL, "reason names cpl: %s", reason);
    t.dgrad = false;
    CHECK(rocke_direct_depthwise_tiled_validate(&t, reason, sizeof(reason)) == ROCKE_OK,
          "forward tiled refused cpl=2: %s",
          reason);
}

static rocke_direct_conv_problem_t dense_problem(int H, int W, int C, int K)
{
    rocke_direct_conv_problem_t p = rocke_direct_conv_problem_default();
    p.N = 2;
    p.H = H;
    p.W = W;
    p.groups = 1;
    p.cpg = C;
    p.kpg = K;
    p.dtype = "bf16";
    return p;
}

template <typename Spec, typename Valid>
static void check_wmma_padding(const char* kernel, Spec spec, Valid is_valid)
{
    char reason[ERR_CAP];
    char expected[ERR_CAP];
    const int pad = spec.problem.PAD;
    spec.problem.pad_w = -1;
    CHECK(is_valid(&spec, "gfx1250", reason, sizeof(reason)),
          "%s refused pad_w=-1: %s",
          kernel,
          reason);
    spec.problem.pad_w = pad;
    CHECK(is_valid(&spec, "gfx1250", reason, sizeof(reason)),
          "%s refused pad_w=PAD: %s",
          kernel,
          reason);
    spec.problem.pad_w = 1 - pad;
    CHECK(!is_valid(&spec, "gfx1250", reason, sizeof(reason)),
          "%s accepted pad_w=%d",
          kernel,
          1 - pad);
    snprintf(expected, sizeof(expected), "one padding for both axes (got PAD=%dx%d)", pad, 1 - pad);
    CHECK(strcmp(reason, expected) == 0, "%s reason: %s", kernel, reason);
    spec.problem.pad_w = -2;
    CHECK(!is_valid(&spec, "gfx1250", reason, sizeof(reason)), "%s accepted pad_w=-2", kernel);
    CHECK(strstr(reason, "pad_w") != NULL, "%s reason names pad_w: %s", kernel, reason);
}

/* The direct and small-K WMMA forwards and the stride-1 WMMA dgrad offset
 * columns by PAD_W: they take a column padding that differs from PAD, and
 * still refuse pad_w below -1. */
template <typename Spec, typename Valid>
static void check_wmma_per_axis_padding(const char* kernel, Spec spec, Valid is_valid)
{
    char reason[ERR_CAP];
    const int pad = spec.problem.PAD;
    for(int pad_w : {-1, pad, 1 - pad})
    {
        spec.problem.pad_w = pad_w;
        CHECK(is_valid(&spec, "gfx1250", reason, sizeof(reason)),
              "%s refused pad_w=%d: %s",
              kernel,
              pad_w,
              reason);
    }
    spec.problem.pad_w = -2;
    CHECK(!is_valid(&spec, "gfx1250", reason, sizeof(reason)), "%s accepted pad_w=-2", kernel);
    CHECK(strstr(reason, "pad_w") != NULL, "%s reason names pad_w: %s", kernel, reason);
}

/* rocke_dw_wgrad_fold_is_valid_spec refuses with is_valid_dw_wgrad_fold_spec's
 * texts (test_direct_grouped_wgrad_wmma.py _FOLD_REJECTED), and the builder
 * fails with them. */
static void test_fold_block_shape_refused(void)
{
    struct
    {
        int cols, slices, unroll;
        const char* want;
    } cases[] = {
        {0, 16, 4, "cols 0 < 1"},
        {-32, 16, 4, "cols -32 < 1"},
        {64, 0, 4, "slices 0 < 1"},
        {64, 16, 0, "unroll 0 < 1"},
        {64, 32, 4, "slices * cols = 2048 threads > 1024"},
    };
    char reason[ERR_CAP];
    for(const auto& c : cases)
    {
        rocke_dw_wgrad_fold_spec_t f = rocke_dw_wgrad_fold_spec_default();
        f.taps = 9;
        f.cols = c.cols;
        f.slices = c.slices;
        f.unroll = c.unroll;
        CHECK(!rocke_dw_wgrad_fold_is_valid_spec(&f, reason, sizeof(reason)),
              "fold accepted cols=%d slices=%d unroll=%d",
              c.cols,
              c.slices,
              c.unroll);
        CHECK(strcmp(reason, c.want) == 0, "fold reason: %s (want %s)", reason, c.want);
        char want[ERR_CAP];
        snprintf(want, sizeof(want), "invalid DwWgradFoldSpec: %s", c.want);
        rocke_ir_builder_t b;
        rocke_kernel_def_t* k = rocke_build_dw_wgrad_fold_new(&b, &f, "gfx950");
        const char* err = rocke_ir_builder_error(&b);
        CHECK(k == NULL, "fold built cols=%d slices=%d unroll=%d", c.cols, c.slices, c.unroll);
        CHECK(err != NULL && strcmp(err, want) == 0, "fold build error: %s", err ? err : "(none)");
        rocke_ir_builder_free(&b);
    }
    rocke_dw_wgrad_fold_spec_t f = rocke_dw_wgrad_fold_spec_default();
    f.taps = 9;
    f.cols = 32;
    f.slices = 32;
    f.unroll = 8;
    CHECK(rocke_dw_wgrad_fold_is_valid_spec(&f, reason, sizeof(reason)),
          "fold refused 32 x 32 x 8: %s",
          reason);
}

static void test_wmma_kernels_refuse_per_axis_padding(void)
{
    rocke_direct_fwd_wmma_spec_t fwd = rocke_direct_fwd_wmma_spec_default();
    fwd.problem = dense_problem(13, 21, 64, 96);
    check_wmma_per_axis_padding("direct_fwd_wmma", fwd, rocke_direct_fwd_wmma_is_valid_spec);
    rocke_direct_dgrad_wmma_spec_t dgrad = rocke_direct_dgrad_wmma_spec_default();
    dgrad.problem = dense_problem(13, 21, 64, 96);
    check_wmma_per_axis_padding("direct_dgrad_wmma", dgrad, rocke_direct_dgrad_wmma_is_valid_spec);
    rocke_fwd_smallc_wmma_spec_t smallc = rocke_fwd_smallc_wmma_spec_default();
    smallc.problem = dense_problem(32, 48, 3, 64);
    check_wmma_padding("fwd_smallc_wmma", smallc, rocke_fwd_smallc_wmma_is_valid_spec);
    rocke_fwd_smallk_wmma_spec_t smallk = rocke_fwd_smallk_wmma_spec_default();
    smallk.problem = dense_problem(32, 48, 64, 4);
    check_wmma_per_axis_padding("fwd_smallk_wmma", smallk, rocke_fwd_smallk_wmma_is_valid_spec);
    rocke_direct_wgrad_wmma_spec_t wgrad = rocke_direct_wgrad_wmma_spec_default();
    wgrad.problem = dense_problem(13, 40, 64, 96);
    check_wmma_padding("direct_wgrad_wmma", wgrad, rocke_direct_wgrad_wmma_is_valid_spec);
    rocke_grouped_wgrad_wmma_spec_t gwgrad = rocke_grouped_wgrad_wmma_spec_default();
    gwgrad.problem = dense_problem(19, 45, 4, 4);
    gwgrad.problem.groups = 16;
    check_wmma_padding("grouped_wgrad_wmma", gwgrad, rocke_grouped_wgrad_wmma_is_valid_spec);
}

/* `spec` must be refused with exactly `want` (Python's reason), or accepted
 * when `want` is NULL. */
static void
    expect_fwd_wmma(const char* what, const rocke_direct_fwd_wmma_spec_t* spec, const char* want)
{
    char reason[ERR_CAP];
    reason[0] = '\0';
    const bool ok = rocke_direct_fwd_wmma_is_valid_spec(spec, "gfx1250", reason, sizeof(reason));
    if(want == NULL)
        CHECK(ok, "direct_fwd_wmma refused %s: %s", what, reason);
    else
    {
        CHECK(!ok, "direct_fwd_wmma accepted %s", what);
        CHECK(strcmp(reason, want) == 0, "direct_fwd_wmma %s reason: %s", what, reason);
    }
}

/* A 1-D poly_view spec on one row (tile_w == block_p), as Python's _PV1. */
static rocke_direct_fwd_wmma_spec_t
    poly_view_spec(int W, int C, int K, int KW, int stride, int pad_w)
{
    rocke_direct_fwd_wmma_spec_t s = rocke_direct_fwd_wmma_spec_default();
    s.problem = dense_problem(1, W, C, K);
    s.problem.KH = 1;
    s.problem.KW = KW;
    s.problem.PAD = 0;
    s.problem.pad_w = pad_w;
    s.problem.stride = stride;
    s.poly_view = true;
    s.waves_k = 1;
    s.waves_p = 4;
    s.tiles_k = 1;
    s.tiles_p = 2;
    s.tile_w = 128;
    s.stages = 2;
    return s;
}

/* A leading-pad chunk's first view pixel is zeroed by one wave, 8 channels a
 * lane: with column padding, ck above 256 is refused. */
static void test_fwd_wmma_padded_poly_view_chunk(void)
{
    rocke_direct_fwd_wmma_spec_t s = poly_view_spec(600, 288, 64, 4, 2, 1);
    s.ck = 288;
    expect_fwd_wmma("ck 288, pad_w 1",
                    &s,
                    "a padded poly_view zeroes at most 256 channels of a chunk (ck 288)");
    s = poly_view_spec(600, 512, 64, 4, 2, 1);
    s.ck = 512;
    expect_fwd_wmma("ck 512, pad_w 1",
                    &s,
                    "a padded poly_view zeroes at most 256 channels of a chunk (ck 512)");
    s = poly_view_spec(600, 288, 64, 4, 2, 0);
    s.ck = 288;
    expect_fwd_wmma("ck 288, pad_w 0", &s, NULL);
    s = poly_view_spec(600, 256, 64, 4, 2, 1);
    s.ck = 256;
    expect_fwd_wmma("ck 256, pad_w 1", &s, NULL);
}

/* A KxK strided_view patch run is KW * cpg contiguous channels only when one
 * group holds a pixel's channels; a 1x1 one still serves grouped convs. */
static void test_fwd_wmma_strided_view_refusals(void)
{
    rocke_direct_fwd_wmma_spec_t s = rocke_direct_fwd_wmma_spec_default();
    s.strided_view = true;
    s.problem = dense_problem(13, 21, 64, 64);
    s.problem.groups = 2;
    s.problem.KH = 2;
    s.problem.KW = 2;
    s.problem.PAD = 0;
    s.problem.stride = 2;
    expect_fwd_wmma("a grouped 2x2 strided_view", &s, "a KxK strided_view serves ungrouped convs");
    s.problem.groups = 1;
    expect_fwd_wmma("a dense 2x2 strided_view", &s, NULL);
    s.problem.groups = 2;
    s.problem.KH = 1;
    s.problem.KW = 1;
    expect_fwd_wmma("a grouped 1x1 strided_view", &s, NULL);
    s.problem = dense_problem(13, 21, 64, 96);
    s.problem.KH = 2;
    s.problem.KW = 2;
    s.problem.PAD = 0;
    s.problem.stride = 2;
    s.ck = 0;
    expect_fwd_wmma("a strided_view with ck 0", &s, "ck 0 must be a positive multiple of 32");
}

/* Below S / 2 the view's last pixel is all input, not a trailing zero; a zero
 * ck is refused, not divided by. */
static void test_fwd_wmma_poly_view_refusals(void)
{
    rocke_direct_fwd_wmma_spec_t s = poly_view_spec(512, 64, 96, 8, 4, 1);
    expect_fwd_wmma(
        "poly_view S 4, pad_w 1", &s, "poly_view needs column padding 0 or at least S / 2");
    s = poly_view_spec(512, 64, 96, 8, 4, 2);
    expect_fwd_wmma("poly_view S 4, pad_w 2", &s, NULL);
    s = poly_view_spec(600, 64, 96, 4, 2, 1);
    s.ck = 0;
    expect_fwd_wmma(
        "poly_view with ck 0", &s, "a chunk must lie in one input pixel (cpg 64, ck 0)");
}

/* A slab in the top padding issues no transfer, so a partial tensorcnt wait
 * can pass early: tdm_split > 1 needs 2 stages. */
static void test_fwd_tapouter_tdm_split_stages(void)
{
    char reason[ERR_CAP];
    rocke_fwd_tapouter_wmma_spec_t s = rocke_fwd_tapouter_wmma_spec_default();
    s.problem = dense_problem(29, 37, 64, 96);
    s.problem.PAD = 12;
    s.problem.dil_h = 12;
    s.problem.dil_w = 12;
    s.tdm_split = 2;
    for(int stages : {3, 4})
    {
        s.stages = stages;
        CHECK(!rocke_fwd_tapouter_wmma_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
              "tap-outer accepted tdm_split 2 with %d stages",
              stages);
        CHECK(strcmp(reason, "tdm_split 2 needs 2 stages (a skipped slab breaks the wait)") == 0,
              "tap-outer reason: %s",
              reason);
    }
    s.stages = 2;
    CHECK(rocke_fwd_tapouter_wmma_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "tap-outer refused tdm_split 2 with 2 stages: %s",
          reason);
}

static rocke_direct_conv_problem_t stem_problem(int KH, int stride, int PAD)
{
    rocke_direct_conv_problem_t p = dense_problem(32, 48, 3, 64);
    p.KH = KH;
    p.KW = KH;
    p.stride = stride;
    p.PAD = PAD;
    return p;
}

static void test_stem_wmma_kernels_refuse_per_axis_padding(void)
{
    rocke_dgrad_patch_wmma_spec_t patch = rocke_dgrad_patch_wmma_spec_default();
    patch.problem = stem_problem(4, 4, 0);
    patch.waves_c = 3;
    patch.waves_p = 1;
    patch.tiles_c = 1;
    patch.r_blk = 4;
    check_wmma_padding("dgrad_patch_wmma", patch, rocke_dgrad_patch_wmma_is_valid_spec);
    rocke_dgrad_smallc_wmma_spec_t smallc = rocke_dgrad_smallc_wmma_spec_default();
    smallc.problem = stem_problem(3, 1, 1);
    smallc.tiles_p = 6;
    smallc.out_h = 16;
    smallc.out_w = 16;
    check_wmma_padding("dgrad_smallc_wmma", smallc, rocke_dgrad_smallc_wmma_is_valid_spec);
}

/* The Toeplitz windowed depthwise dgrad on the wave32 WMMA (gfx1250), in the
 * shape of conv_direct_dgrad_ext_emit config 62 (7x7, 8 waves, 28-row tile). */
static rocke_direct_depthwise_dgrad_win_spec_t win_wmma(int KH, int PAD, const char* dtype)
{
    rocke_direct_depthwise_dgrad_win_spec_t s = rocke_direct_depthwise_dgrad_win_spec_default();
    s.problem = rocke_direct_conv_problem_default();
    s.problem.N = 2;
    s.problem.H = 14;
    s.problem.W = 14;
    s.problem.groups = 64;
    s.problem.cpg = 1;
    s.problem.kpg = 1;
    s.problem.KH = KH;
    s.problem.KW = KH;
    s.problem.PAD = PAD;
    s.problem.dtype = dtype;
    s.block_waves = 8;
    s.block_h = 14;
    s.mfma = true;
    s.w_fold = 2;
    s.prefetch_rows = 2;
    s.wave_size = 32;
    return s;
}

static void check_win_refused(const char* what,
                              const rocke_direct_depthwise_dgrad_win_spec_t* s,
                              const char* arch,
                              const char* expected)
{
    char reason[ERR_CAP];
    reason[0] = '\0';
    CHECK(!rocke_direct_depthwise_dgrad_win_is_valid_spec(s, arch, reason, sizeof(reason)),
          "%s accepted on %s",
          what,
          arch);
    CHECK(strstr(reason, expected) != NULL, "%s reason: %s", what, reason);
}

/* rocke_build_direct_dw_fwd_wmma(b, spec, NULL) on an initialised builder
 * defaults the arch to gfx1250 and lowers to the same IR as "gfx1250". */
static char* dw_fwd_build_ll(const rocke_direct_dw_fwd_wmma_spec_t* s, const char* arch)
{
    rocke_ir_builder_t b = {};
    char name[256];
    char err[ERR_CAP];
    char* ll = NULL;
    rocke_kernel_def_t* k;

    if(rocke_direct_dw_fwd_wmma_kernel_name(s, name, sizeof name) != ROCKE_OK
       || rocke_ir_builder_init(&b, name) != ROCKE_OK)
    {
        CHECK(false, "dw fwd builder init failed");
        return NULL;
    }
    k = rocke_build_direct_dw_fwd_wmma(&b, s, arch);
    CHECK(k != NULL,
          "dw fwd build with arch %s failed: %s",
          arch != NULL ? arch : "NULL",
          rocke_ir_builder_error(&b));
    if(k != NULL)
    {
        err[0] = '\0';
        CHECK(rocke_lower_kernel_to_llvm_ex(
                  k, ROCKE_LLVM_FLAVOR_LLVM20, "gfx1250", &ll, err, sizeof(err))
                  == ROCKE_OK,
              "dw fwd lowering failed: %s",
              err);
    }
    rocke_ir_builder_free(&b);
    return ll;
}

static void test_dw_fwd_build_null_arch(void)
{
    rocke_direct_dw_fwd_wmma_spec_t s = rocke_direct_dw_fwd_wmma_spec_default();
    char reason[ERR_CAP];
    char* ll_null;
    char* ll_1250;

    s.problem = dw_problem(3, 3, 1, -1);
    CHECK(rocke_direct_dw_fwd_wmma_is_valid_spec(&s, NULL, reason, sizeof(reason)),
          "dw fwd spec refused: %s",
          reason);
    ll_null = dw_fwd_build_ll(&s, NULL);
    ll_1250 = dw_fwd_build_ll(&s, "gfx1250");
    CHECK(ll_null != NULL && ll_1250 != NULL && strcmp(ll_null, ll_1250) == 0,
          "dw fwd NULL arch must build the gfx1250 kernel");
    free(ll_null);
    free(ll_1250);
}

/* grid Z = ceil(N / w_fold) * ceil(Ho / block_h): exactly 65535 is admitted,
 * 65536 is refused (test_direct_dw_fwd_wmma.py test_grid_z_boundary). */
static void test_dw_fwd_grid_z_boundary(void)
{
    rocke_direct_dw_fwd_wmma_spec_t s = rocke_direct_dw_fwd_wmma_spec_default();
    char reason[ERR_CAP];

    s.problem = dw_problem(3, 3, 1, -1);
    s.problem.N = 1;
    s.problem.W = 1;
    s.problem.groups = 8;
    s.block_h = 1;
    s.w_fold = 1;
    s.problem.H = 65535;
    CHECK(rocke_direct_dw_fwd_wmma_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "grid Z 65535 refused: %s",
          reason);
    s.problem.H = 65536;
    CHECK(!rocke_direct_dw_fwd_wmma_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "grid Z 65536 accepted");
    CHECK(strstr(reason, "grid Z") != NULL, "reason names grid Z: %s", reason);

    /* Each factor counts: ceil(6 / 2) * ceil(43690 / 2) = 65535, and one more output row
     * gives 3 * 21846 = 65538. */
    s.problem.N = 6;
    s.w_fold = 2;
    s.block_h = 2;
    s.problem.H = 43690;
    CHECK(rocke_direct_dw_fwd_wmma_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "grid Z 3 * 21845 refused: %s",
          reason);
    s.problem.H = 43691;
    CHECK(!rocke_direct_dw_fwd_wmma_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "grid Z 3 * 21846 accepted");
}

/* The validator @p is_valid admits @p at_cap and refuses @p over_cap with a
 * reason naming the grid axis @p axis (Python: test_direct_depthwise_col_validate.py
 * test_scalar_depthwise_refuses_a_grid_z_past_the_cap, test_fwd_small_wmma.py
 * test_smallc_grid_y_cap). */
template <typename Spec, typename Valid>
static void check_grid_cap(const char* kernel,
                           const char* arch,
                           const char* axis,
                           const Spec& at_cap,
                           const Spec& over_cap,
                           Valid is_valid)
{
    char reason[ERR_CAP];
    CHECK(is_valid(&at_cap, arch, reason, sizeof(reason)),
          "%s refused grid %s 65535: %s",
          kernel,
          axis,
          reason);
    CHECK(!is_valid(&over_cap, arch, reason, sizeof(reason)),
          "%s accepted grid %s 65536",
          kernel,
          axis);
    /* Compare case-blind: validators spell the axis "grid Z" or "grid z". */
    char needle[32];
    char lower[ERR_CAP];
    size_t i = 0;
    snprintf(needle, sizeof(needle), "grid %c", tolower((unsigned char)axis[0]));
    for(; reason[i] != '\0' && i + 1 < sizeof(lower); ++i)
        lower[i] = (char)tolower((unsigned char)reason[i]);
    lower[i] = '\0';
    CHECK(strstr(lower, needle) != NULL, "%s reason names %s: %s", kernel, needle, reason);
}

/* Grid Z of the scalar depthwise forward kernels: N (row-streaming, spatial) or
 * N * ceil(Ho / block_h) (tiled, col); and grid Y = ceil(K / block_k) of small-C WMMA. */
static void test_scalar_dw_and_smallc_grid_caps(void)
{
    rocke_direct_conv_problem_t p = dw_problem(3, 3, 1, -1);
    p.N = 1;
    p.H = 4;
    p.W = 4;
    p.groups = 16;

    {
        rocke_direct_depthwise_spec_t at = rocke_direct_depthwise_spec_default();
        at.problem = p;
        at.problem.N = 65535;
        rocke_direct_depthwise_spec_t over = at;
        over.problem.N = 65536;
        check_grid_cap(
            "direct_depthwise", "gfx950", "Z", at, over, rocke_direct_depthwise_is_valid_spec);
    }
    {
        rocke_direct_depthwise_spatial_spec_t at = rocke_direct_depthwise_spatial_spec_default();
        at.problem = p;
        at.problem.N = 65535;
        rocke_direct_depthwise_spatial_spec_t over = at;
        over.problem.N = 65536;
        check_grid_cap("direct_depthwise_spatial",
                       "gfx950",
                       "Z",
                       at,
                       over,
                       rocke_direct_depthwise_spatial_is_valid_spec);
    }
    {
        /* Ho = H; block_h 4: ceil(4 * 65535 / 4) = 65535, one row more 65536. */
        rocke_direct_depthwise_tiled_spec_t at = rocke_direct_depthwise_tiled_spec_default();
        at.problem = p;
        at.problem.H = 4 * 65535;
        at.block_h = 4;
        rocke_direct_depthwise_tiled_spec_t over = at;
        over.problem.H = 4 * 65535 + 1;
        check_grid_cap("direct_depthwise_tiled",
                       "gfx950",
                       "Z",
                       at,
                       over,
                       rocke_direct_depthwise_tiled_is_valid_spec);
    }
    {
        /* Both factors count: N 3, ceil(Ho / 16) 21845 -> 65535. */
        rocke_direct_depthwise_col_spec_t at = rocke_direct_depthwise_col_spec_default();
        at.problem = p;
        at.problem.N = 3;
        at.problem.H = 16 * 21845;
        at.problem.W = 8;
        at.block_h = 16;
        rocke_direct_depthwise_col_spec_t over = at;
        over.problem.H = 16 * 21845 + 1;
        check_grid_cap("direct_depthwise_col",
                       "gfx950",
                       "Z",
                       at,
                       over,
                       rocke_direct_depthwise_col_is_valid_spec);
    }
    {
        /* block_k 16: K 16 * 65535 is grid Y 65535; 8 more channels give 65536. */
        rocke_fwd_smallc_wmma_spec_t at = rocke_fwd_smallc_wmma_spec_default();
        at.problem = dense_problem(4, 4, 3, 16 * 65535);
        at.problem.N = 1;
        at.waves_k = 1;
        at.tiles_k = 1;
        rocke_fwd_smallc_wmma_spec_t over = at;
        over.problem.kpg = 16 * 65535 + 8;
        check_grid_cap(
            "fwd_smallc_wmma", "gfx1250", "Y", at, over, rocke_fwd_smallc_wmma_is_valid_spec);
    }
}

/* Grid Z of the depthwise dgrad kernels: N (scalar, streaming) or
 * n_tiles * ceil(H / block_h) (windowed), and the gfx950 forward
 * direct_depthwise_win, the windowed MFMA form on the transposed problem (Python:
 * test_direct_depthwise_col_validate.py test_scalar_depthwise_refuses_a_grid_z_past_the_cap). */
static void test_dw_dgrad_grid_z_caps(void)
{
    rocke_direct_conv_problem_t p = dw_problem(3, 3, 1, -1);
    p.N = 1;
    p.H = 4;
    p.W = 4;
    p.groups = 16;

    {
        rocke_direct_depthwise_dgrad_spec_t at = rocke_direct_depthwise_dgrad_spec_default();
        at.problem = p;
        at.problem.N = 65535;
        rocke_direct_depthwise_dgrad_spec_t over = at;
        over.problem.N = 65536;
        check_grid_cap("direct_depthwise_dgrad",
                       "gfx950",
                       "Z",
                       at,
                       over,
                       rocke_direct_depthwise_dgrad_is_valid_spec);
    }
    {
        rocke_direct_depthwise_dgrad_stream_spec_t at
            = rocke_direct_depthwise_dgrad_stream_spec_default();
        at.problem = p;
        at.problem.N = 65535;
        rocke_direct_depthwise_dgrad_stream_spec_t over = at;
        over.problem.N = 65536;
        check_grid_cap("direct_depthwise_dgrad_stream",
                       "gfx950",
                       "Z",
                       at,
                       over,
                       rocke_direct_depthwise_dgrad_stream_is_valid_spec);
    }
    {
        /* VALU form: N 3, ceil(H / 8) 21845 -> 65535. */
        rocke_direct_depthwise_dgrad_win_spec_t at
            = rocke_direct_depthwise_dgrad_win_spec_default();
        at.problem = p;
        at.problem.N = 3;
        at.problem.H = 8 * 21845;
        rocke_direct_depthwise_dgrad_win_spec_t over = at;
        over.problem.H = 8 * 21845 + 1;
        check_grid_cap("direct_depthwise_dgrad_win",
                       "gfx950",
                       "Z",
                       at,
                       over,
                       rocke_direct_depthwise_dgrad_win_is_valid_spec);
    }
    {
        /* gfx950 forward direct_depthwise_win, w_fold 2: ceil(N / 2) * ceil(H / 4)
         * with H = 4 -> N / 2. A 3x3 PAD 1 stride-1 problem is its own transpose. */
        rocke_direct_depthwise_dgrad_win_spec_t at
            = rocke_direct_depthwise_dgrad_win_spec_default();
        at.problem = p;
        at.problem.N = 2 * 65535;
        at.mfma = true;
        at.fwd = true;
        at.w_fold = 2;
        at.block_h = 4;
        rocke_direct_depthwise_dgrad_win_spec_t over = at;
        over.problem.N = (2 * 65535) + 1;
        check_grid_cap("direct_depthwise_win",
                       "gfx950",
                       "Z",
                       at,
                       over,
                       rocke_direct_depthwise_dgrad_win_is_valid_spec);
    }
}

/* The dense lds_swz form's LDS DMAs (dma: 16-byte buffer_load ... lds; wdma:
 * also ds_read_b64_tr_b16) are gfx950 instructions: the wave64 MFMA arch gate
 * refuses them on every other target. */
static void test_toeplitz_dma_is_gfx950_only(void)
{
    char reason[ERR_CAP];
    rocke_direct_depthwise_dgrad_win_spec_t s = rocke_direct_depthwise_dgrad_win_spec_default();
    s.problem = rocke_direct_conv_problem_default();
    s.problem.N = 2;
    s.problem.H = 14;
    s.problem.W = 14;
    s.problem.groups = 4;
    s.problem.cpg = 32;
    s.problem.kpg = 32;
    s.block_waves = 4;
    s.block_h = 14;
    s.mfma = true;
    s.prefetch_rows = 2;
    s.fwd = true;
    s.dense = true;
    s.lds_swz = true;
    s.dma = true;
    for(int wdma = 1; wdma >= 0; --wdma)
    {
        s.wdma = wdma != 0;
        CHECK(rocke_direct_depthwise_dgrad_win_is_valid_spec(&s, "gfx950", reason, sizeof(reason)),
              "the dma form refused on gfx950: %s",
              reason);
        check_win_refused(
            "dma on gfx942", &s, "gfx942", "mfma needs one of ('gfx950',) (got gfx942)");
        check_win_refused(
            "dma on gfx1250", &s, "gfx1250", "mfma needs one of ('gfx950',) (got gfx1250)");
    }
}

static void test_toeplitz_wmma_refusals(void)
{
    char reason[ERR_CAP];
    rocke_direct_depthwise_dgrad_win_spec_t s = win_wmma(7, 3, "bf16");
    CHECK(rocke_direct_depthwise_dgrad_win_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "the wave32 Toeplitz form refused on gfx1250: %s",
          reason);

    /* 68: a 9x9 filter's wave32 fragments exceed the VGPR cap. */
    s = win_wmma(9, 4, "bf16");
    s.block_waves = 2;
    s.w_fold = 4;
    s.prefetch_rows = 1;
    s.block_h = 5;
    check_win_refused("9x9 at wave32", &s, "gfx1250", "VGPRs (> 224)");
    /* 69: the wave32 form on the wave64 MFMA target. */
    s = win_wmma(7, 3, "bf16");
    check_win_refused(
        "wave32 on gfx950", &s, "gfx950", "wave32 mfma needs one of ('gfx1250',) (got gfx950)");
    /* 70: the wave64 MFMA form on gfx1250, with the wave32 hint. */
    s.wave_size = 64;
    check_win_refused("wave64 on gfx1250",
                      &s,
                      "gfx1250",
                      "mfma needs one of ('gfx950',) (got gfx1250); set wave_size=32");
    /* No wave32 hint on a target without the WMMA form. */
    CHECK(!rocke_direct_depthwise_dgrad_win_is_valid_spec(&s, "gfx942", reason, sizeof(reason)),
          "wave64 accepted on gfx942");
    CHECK(strcmp(reason, "mfma needs one of ('gfx950',) (got gfx942)") == 0,
          "gfx942 reason: %s",
          reason);
    /* 71 / 72: fwd at stride 1 is the wave32 depthwise forward; stride 2 is a
     * wave64 mode. */
    s = win_wmma(3, 1, "fp16");
    s.fwd = true;
    CHECK(rocke_direct_depthwise_dgrad_win_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "the wave32 depthwise forward refused on gfx1250: %s",
          reason);
    s.problem.dtype = "bf16";
    s.out_stride = 2;
    check_win_refused(
        "fwd s2 at wave32", &s, "gfx1250", "fwd at wave_size=32 needs out_stride=1 (got 2)");
    /* The same forward spec at wave64 stays valid on gfx950. */
    s.wave_size = 64;
    CHECK(rocke_direct_depthwise_dgrad_win_is_valid_spec(&s, "gfx950", reason, sizeof(reason)),
          "the wave64 forward form refused on gfx950: %s",
          reason);
    /* The grouped forward form stays a wave64 mode. */
    s = win_wmma(3, 1, "fp16");
    s.fwd = true;
    s.problem.groups = 10;
    s.problem.cpg = 8;
    s.problem.kpg = 8;
    s.block_h = 8;
    check_win_refused("grouped fwd at wave32",
                      &s,
                      "gfx1250",
                      "the grouped fwd form needs the wave64 MFMA (got wave_size=32)");
}

/* The validator tail (rocke_wmma_fwd_limits_ok) refuses an unknown scheduler
 * with Python's ValueError text, word for word. */
static void test_fwd_wmma_scheduler_reason(void)
{
    rocke_direct_fwd_wmma_spec_t s = rocke_direct_fwd_wmma_spec_default();
    s.problem = dense_problem(13, 21, 64, 96);
    s.sched = "bogus";
    expect_fwd_wmma("sched bogus",
                    &s,
                    "unsupported scheduler_strategy 'bogus'; expected one of: iterative-ilp, "
                    "iterative-maxocc, iterative-minreg, max-ilp, max-memory-clause, or None");
    s.sched = "iterative-ilp";
    expect_fwd_wmma("sched iterative-ilp", &s, NULL);

    /* Small C / small K write the same text (they had a shorter one). */
    const char* want = "unsupported scheduler_strategy 'bogus'; expected one of: iterative-ilp, "
                       "iterative-maxocc, iterative-minreg, max-ilp, max-memory-clause, or None";
    char reason[ERR_CAP];
    rocke_fwd_smallc_wmma_spec_t smallc = rocke_fwd_smallc_wmma_spec_default();
    smallc.problem = dense_problem(32, 48, 3, 64);
    smallc.sched = "bogus";
    CHECK(!rocke_fwd_smallc_wmma_is_valid_spec(&smallc, "gfx1250", reason, sizeof(reason))
              && strcmp(reason, want) == 0,
          "fwd_smallc_wmma sched bogus: %s",
          reason);
    rocke_fwd_smallk_wmma_spec_t smallk = rocke_fwd_smallk_wmma_spec_default();
    smallk.problem = dense_problem(32, 48, 64, 4);
    smallk.sched = "bogus";
    CHECK(!rocke_fwd_smallk_wmma_is_valid_spec(&smallk, "gfx1250", reason, sizeof(reason))
              && strcmp(reason, want) == 0,
          "fwd_smallk_wmma sched bogus: %s",
          reason);

    /* rocke_scheduler_strategy_is_valid reads ROCKE_SCHEDULER_STRATEGY_CHOICES:
     * every listed name, and no prefix, suffix or empty name. */
    const char* good[]
        = {"iterative-ilp", "iterative-maxocc", "iterative-minreg", "max-ilp", "max-memory-clause"};
    for(const char* g : good)
        CHECK(rocke_scheduler_strategy_is_valid(g), "strategy %s refused", g);
    const char* bad[] = {"", "max", "max-ilp,", "iterative-ilp, iterative-maxocc", "max-memory"};
    for(const char* x : bad)
        CHECK(!rocke_scheduler_strategy_is_valid(x), "strategy '%s' accepted", x);
    CHECK(rocke_scheduler_strategy_is_valid(NULL), "NULL strategy refused");
}

/* rocke_py_str_repr is Python's repr() of a str (or of None): the quote
 * choice, the escapes, the snprintf-style length and truncation. The
 * scheduler refusal quotes the name with it, as Python's {value!r}, and the
 * IR printer its region labels and list attrs. */
static void test_py_str_repr(void)
{
    const char* cases[][2] = {
        {"bogus", "'bogus'"},
        {"it's", "\"it's\""},
        {"a\\b", "'a\\\\b'"},
        {"x'\"y", "'x\\'\"y'"},
        {"say \"hi\"", "'say \"hi\"'"},
        {"t\tn\nr\r", "'t\\tn\\nr\\r'"},
        {"\x01\x1f\x7f", "'\\x01\\x1f\\x7f'"},
        {"caf\xc3\xa9", "'caf\xc3\xa9'"},
        {"", "''"},
        {NULL, "None"},
    };
    char out[64];
    for(const auto& c : cases)
    {
        const size_t n = rocke_py_str_repr(c[0], out, sizeof out);
        CHECK(strcmp(out, c[1]) == 0 && n == strlen(c[1]),
              "repr(%s) = %s",
              c[0] != NULL ? c[0] : "None",
              out);
    }
    CHECK(rocke_py_str_repr("abcdef", out, 4) == 8 && strcmp(out, "'ab") == 0,
          "truncated repr: %s",
          out);
    CHECK(rocke_py_str_repr("abc", NULL, 0) == 5, "repr length without a buffer");
    CHECK(rocke_py_str_repr(NULL, out, 3) == 4 && strcmp(out, "No") == 0,
          "truncated repr(None): %s",
          out);
    char reason[ERR_CAP];
    CHECK(rocke_scheduler_strategy_reason("it's", reason, sizeof reason)
              && strcmp(reason,
                        "unsupported scheduler_strategy \"it's\"; expected one of: iterative-ilp, "
                        "iterative-maxocc, iterative-minreg, max-ilp, max-memory-clause, or None")
                     == 0,
          "sched it's: %s",
          reason);
    char small[8];
    CHECK(rocke_scheduler_strategy_reason("bogus", small, sizeof small)
              && strcmp(small, "unsuppo") == 0,
          "truncated sched reason: %s",
          small);
    char mid[34];
    CHECK(rocke_scheduler_strategy_reason("bogus", mid, sizeof mid)
              && strcmp(mid, "unsupported scheduler_strategy 'b") == 0,
          "sched reason cut inside the name: %s",
          mid);
    const char* prefix = "unsupported scheduler_strategy 'a\\\\b'; expected";
    CHECK(rocke_scheduler_strategy_reason("a\\b", reason, sizeof reason)
              && strncmp(reason, prefix, strlen(prefix)) == 0,
          "sched a\\b: %s",
          reason);
}

/* `spec` is accepted without a scheduler and refused, with Python's
 * ValueError text, with the unknown "bogus" one. */
template <typename Spec, typename Valid>
static void check_scheduler_reason(const char* kernel, Spec spec, Valid is_valid)
{
    char reason[ERR_CAP];
    spec.sched = NULL;
    reason[0] = '\0';
    CHECK(is_valid(&spec, "gfx1250", reason, sizeof(reason)), "%s refused: %s", kernel, reason);
    spec.sched = "bogus";
    reason[0] = '\0';
    CHECK(!is_valid(&spec, "gfx1250", reason, sizeof(reason)), "%s accepted sched bogus", kernel);
    CHECK(strcmp(reason,
                 "unsupported scheduler_strategy 'bogus'; expected one of: iterative-ilp, "
                 "iterative-maxocc, iterative-minreg, max-ilp, max-memory-clause, or None")
              == 0,
          "%s sched bogus: %s",
          kernel,
          reason);
}

/* The dgrad WMMA validator's ping-pong, per-axis padding and packed-kpg
 * refusals, with the text Python's dgrad_wmma_reason gives (a substring). */
static void test_dgrad_wmma_new_refusals(void)
{
    char reason[ERR_CAP];
    rocke_direct_dgrad_wmma_spec_t s = rocke_direct_dgrad_wmma_spec_default();
    s.problem = dense_problem(13, 21, 64, 96);
    s.problem.KH = 1;
    s.problem.KW = 3;
    s.problem.PAD = 0;
    s.problem.pad_w = 3;
    reason[0] = '\0';
    CHECK(!rocke_direct_dgrad_wmma_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "direct_dgrad_wmma accepted a pad_w wider than the filter");
    CHECK(strstr(reason, "outside") != NULL, "pad_w reason: %s", reason);

    s = rocke_direct_dgrad_wmma_spec_default();
    s.problem = dense_problem(13, 21, 128, 32);
    s.problem.groups = 16;
    s.problem.cpg = 8;
    s.problem.kpg = 2;
    s.pack_groups = 2;
    reason[0] = '\0';
    CHECK(!rocke_direct_dgrad_wmma_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "direct_dgrad_wmma accepted a packed kpg of 4");
    CHECK(strstr(reason, "multiples of 8") != NULL, "packed kpg reason: %s", reason);

    /* An unpacked kpg that is not a multiple of 8 stays refused too. */
    s = rocke_direct_dgrad_wmma_spec_default();
    s.problem = dense_problem(13, 21, 64, 36);
    reason[0] = '\0';
    CHECK(!rocke_direct_dgrad_wmma_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "direct_dgrad_wmma accepted an unpacked kpg of 36");
    CHECK(strstr(reason, "multiples of 8") != NULL, "unpacked kpg reason: %s", reason);

    s = rocke_direct_dgrad_wmma_spec_default();
    s.problem = dense_problem(13, 21, 64, 96);
    s.pingpong = true;
    s.waves_c = 1;
    s.waves_p = 5;
    s.tiles_c = 1;
    s.tiles_p = 1;
    reason[0] = '\0';
    CHECK(!rocke_direct_dgrad_wmma_is_valid_spec(&s, "gfx1250", reason, sizeof(reason)),
          "direct_dgrad_wmma accepted an odd ping-pong wave count");
    CHECK(strstr(reason, "even wave count") != NULL, "ping-pong reason: %s", reason);
}

/* The dgrad WMMA and Winograd GEMM validators write the full text too (they
 * wrote only its first clause). */
static void test_dgrad_wmma_scheduler_reason(void)
{
    rocke_direct_dgrad_wmma_spec_t dg = rocke_direct_dgrad_wmma_spec_default();
    check_scheduler_reason("direct_dgrad_wmma", dg, rocke_direct_dgrad_wmma_is_valid_spec);
    rocke_dgrad_patch_wmma_spec_t patch = rocke_dgrad_patch_wmma_spec_default();
    patch.problem = stem_problem(4, 4, 0);
    patch.waves_c = 3;
    patch.waves_p = 1;
    patch.tiles_c = 1;
    patch.r_blk = 4;
    check_scheduler_reason("dgrad_patch_wmma", patch, rocke_dgrad_patch_wmma_is_valid_spec);
    rocke_dgrad_smallc_wmma_spec_t smallc = rocke_dgrad_smallc_wmma_spec_default();
    smallc.problem = stem_problem(3, 1, 1);
    smallc.tiles_p = 6;
    smallc.out_h = 16;
    smallc.out_w = 16;
    check_scheduler_reason("dgrad_smallc_wmma", smallc, rocke_dgrad_smallc_wmma_is_valid_spec);
    check_scheduler_reason("winograd_gemm_wmma",
                           rocke_winograd_gemm_wmma_spec_default(),
                           rocke_winograd_gemm_wmma_is_valid_spec);
}

/* Python: a // b, ceil_div(a, b) = -(-a // b) and align_up(a, b) =
 * ceil_div(a, b) * b, for every sign. */
static void test_ceil_floor_div(void)
{
    const long long up[][3] = {/* n, mult, align_up(n, mult) */
                               {7, 4, 8},
                               {8, 4, 8},
                               {0, 4, 0},
                               {-7, 4, -4},
                               {13, 16, 16}};
    for(const auto& u : up)
        CHECK(rocke_align_up(u[0], u[1]) == u[2],
              "rocke_align_up(%lld, %lld) = %lld, want %lld",
              u[0],
              u[1],
              rocke_align_up(u[0], u[1]),
              u[2]);
    const long long cases[][4] = {/* a, b, a // b, ceil_div(a, b) */
                                  {7, 2, 3, 4},
                                  {8, 2, 4, 4},
                                  {0, 3, 0, 0},
                                  {-7, 2, -4, -3},
                                  {-8, 2, -4, -4},
                                  {7, -2, -4, -3},
                                  {-7, -2, 3, 4},
                                  {1, 32, 0, 1},
                                  {4294967296LL, 3, 1431655765LL, 1431655766LL}};
    for(const auto& c : cases)
    {
        CHECK(rocke_floor_div(c[0], c[1]) == c[2],
              "rocke_floor_div(%lld, %lld) = %lld, want %lld",
              c[0],
              c[1],
              rocke_floor_div(c[0], c[1]),
              c[2]);
        CHECK(rocke_ceil_div(c[0], c[1]) == c[3],
              "rocke_ceil_div(%lld, %lld) = %lld, want %lld",
              c[0],
              c[1],
              rocke_ceil_div(c[0], c[1]),
              c[3]);
    }
}

/* DirectConvProblem.Ho / Wo: strided, dilated, column padding PAD_W, and
 * Python's floor division when the input is smaller than the filter. */
static void test_problem_output_extents(void)
{
    rocke_direct_conv_problem_t p = dense_problem(35, 35, 64, 64);
    p.KH = 3;
    p.KW = 3;
    p.PAD = 0;
    p.stride = 2;
    CHECK(rocke_direct_conv_problem_Ho(&p) == 17 && rocke_direct_conv_problem_Wo(&p) == 17,
          "3x3 s2 valid on 35x35: %lldx%lld",
          rocke_direct_conv_problem_Ho(&p),
          rocke_direct_conv_problem_Wo(&p));
    p = dense_problem(1, 100, 64, 64);
    p.KH = 1;
    p.KW = 7;
    p.PAD = 0;
    p.pad_w = 9;
    p.dil_w = 3;
    /* Wo = (100 + 18 - 18 - 1) // 1 + 1 = 100 */
    CHECK(rocke_direct_conv_problem_Ho(&p) == 1 && rocke_direct_conv_problem_Wo(&p) == 100,
          "1x7 d3 pw9 on 1x100: %lldx%lld",
          rocke_direct_conv_problem_Ho(&p),
          rocke_direct_conv_problem_Wo(&p));
    p = dense_problem(2, 2, 64, 64);
    p.KH = 5;
    p.KW = 5;
    p.PAD = 0;
    p.stride = 2;
    /* (2 - 4 - 1) // 2 + 1 = -1 in Python; truncation would give 0. */
    CHECK(rocke_direct_conv_problem_Ho(&p) == -1 && rocke_direct_conv_problem_Wo(&p) == -1,
          "5x5 s2 on 2x2: %lldx%lld",
          rocke_direct_conv_problem_Ho(&p),
          rocke_direct_conv_problem_Wo(&p));
    CHECK(rocke_direct_conv_problem_total_c(&p) == 64
              && rocke_direct_conv_problem_total_k(&p) == 64,
          "total_c / total_k");
}

/* total_c / total_k are 64-bit like Python's ints: groups * cpg = 2^31 does
 * not wrap, and the forward validators refuse its tensors with Python's
 * reason (an int product wrapped negative and let these specs pass). */
static void test_total_channels_past_i32(void)
{
    rocke_direct_conv_problem_t p = dense_problem(8, 8, 16, 16);
    p.N = 1;
    p.groups = 1 << 27;
    CHECK(rocke_direct_conv_problem_total_c(&p) == 2147483648LL
              && rocke_direct_conv_problem_total_k(&p) == 2147483648LL,
          "total_c / total_k of 2^27 groups x 16: %lld / %lld",
          rocke_direct_conv_problem_total_c(&p),
          rocke_direct_conv_problem_total_k(&p));
    char reason[ERR_CAP];

    rocke_fwd_gstream_wmma_spec_t gs = rocke_fwd_gstream_wmma_spec_default();
    gs.problem = p;
    reason[0] = '\0';
    CHECK(!rocke_fwd_gstream_wmma_is_valid_spec(&gs, "gfx1250", reason, sizeof(reason)),
          "direct_fwd_gstream_wmma accepted 2^31 channels");
    CHECK(strcmp(reason, "tensors of 618475290624 B exceed the i32 byte offsets") == 0,
          "direct_fwd_gstream_wmma 2^31 channels reason: %s",
          reason);

    rocke_direct_fwd_wmma_spec_t fw = rocke_direct_fwd_wmma_spec_default();
    fw.problem = dense_problem(8, 8, 64, 64);
    fw.problem.N = 1;
    fw.problem.groups = 1 << 25;
    expect_fwd_wmma("2^31 channels", &fw, "tensors of 2473901162496 B exceed the i32 byte offsets");

    rocke_fwd_tapouter_wmma_spec_t to = rocke_fwd_tapouter_wmma_spec_default();
    to.problem = dense_problem(33, 33, 64, 64);
    to.problem.N = 1;
    to.problem.groups = 1 << 25;
    to.problem.PAD = 2;
    to.problem.dil_h = 2;
    to.problem.dil_w = 2;
    reason[0] = '\0';
    CHECK(!rocke_fwd_tapouter_wmma_is_valid_spec(&to, "gfx1250", reason, sizeof(reason)),
          "direct_fwd_tapouter_wmma accepted 2^31 channels");
    CHECK(strcmp(reason, "tensors of 4677219385344 B exceed the i32 byte offsets") == 0,
          "direct_fwd_tapouter_wmma 2^31 channels reason: %s",
          reason);
}

/* Every direct wgrad validator refuses a dilated problem with Python's
 * dilation_reason text (test_direct_wgrad_specs.py pins the Python side to
 * the same literal). */
template <typename Spec, typename Valid>
static void check_wgrad_dilation(const char* kernel, Spec spec, Valid is_valid)
{
    char reason[ERR_CAP];
    spec.problem.dil_h = 2;
    reason[0] = '\0';
    CHECK(!is_valid(&spec, "gfx950", reason, sizeof(reason)), "%s accepted dilation 2x1", kernel);
    CHECK(strcmp(reason, "this direct conv kernel has no dilation (got 2x1)") == 0,
          "%s dilation reason: %s",
          kernel,
          reason);
}

static void test_wgrad_dilation_reason(void)
{
    check_wgrad_dilation("wgrad_tiled",
                         rocke_direct_wgrad_tiled_spec_default(),
                         rocke_direct_wgrad_tiled_is_valid_spec);
    check_wgrad_dilation("wgrad_gather",
                         rocke_direct_wgrad_gather_spec_default(),
                         rocke_direct_wgrad_gather_is_valid_spec);
    check_wgrad_dilation(
        "dw_wgrad_cols", rocke_dw_wgrad_cols_spec_default(), rocke_dw_wgrad_cols_is_valid_spec);
    check_wgrad_dilation(
        "dw_wgrad_lds", rocke_dw_wgrad_lds_spec_default(), rocke_dw_wgrad_lds_is_valid_spec);
    check_wgrad_dilation(
        "dw_wgrad_mfma", rocke_dw_wgrad_mfma_spec_default(), rocke_dw_wgrad_mfma_is_valid_spec);
    check_wgrad_dilation("grouped_wgrad_mfma",
                         rocke_grouped_wgrad_mfma_spec_default(),
                         rocke_grouped_wgrad_mfma_is_valid_spec);
    check_wgrad_dilation("grouped_wgrad_wmma",
                         rocke_grouped_wgrad_wmma_spec_default(),
                         rocke_grouped_wgrad_wmma_is_valid_spec);
}

/* The tiled wgrad host geometry the launcher sizes the grid with: auto launch
 * (rows_per_seg 0) takes one segment per strip and
 * min(ceil(segments / q_groups), max(1, floor(target_blocks / tiles))) splits;
 * an explicit rows_per_seg keeps the ceil. The values are Python's
 * (test_direct_wgrad_specs.py pins the same counts). */
struct TiledGeom
{
    int N, H, W, cpg, kpg;
    int wave_k16, wave_c16, waves_k, prefetch, row_unroll, unfold_n, q_groups;
    int rows_per_seg, target_blocks;
    int tiles, segments, splits;
};

static void test_wgrad_tiled_geometry(void)
{
    const TiledGeom cases[] = {
        {1, 30, 32, 64, 64, 2, 1, 2, 3, 4, 1, 1, 0, 512, 2, 1, 1},
        {4, 15, 40, 64, 64, 2, 2, 2, 2, 0, 4, 1, 0, 3, 1, 5, 3},
        {16, 64, 64, 256, 512, 2, 1, 2, 2, 0, 1, 1, 0, 512, 64, 32, 8},
        {8, 7, 7, 64, 64, 1, 2, 2, 2, 0, 1, 2, 0, 512, 2, 8, 4},
        /* 8 channel tiles, 16 segments: the budget decides. floor(12 / 8)
         * is 1 split (ceil would give 2), floor(1 / 8) is clamped to 1. */
        {8, 7, 40, 128, 128, 2, 1, 2, 2, 0, 1, 1, 0, 12, 8, 16, 1},
        {8, 7, 40, 128, 128, 2, 1, 2, 2, 0, 1, 1, 0, 1, 8, 16, 1},
        /* Explicit rows_per_seg: ceil(12 / 8) = 2 splits. */
        {8, 7, 40, 128, 128, 2, 1, 2, 2, 0, 1, 1, 30, 12, 8, 16, 2},
    };
    for(const TiledGeom& g : cases)
    {
        rocke_direct_wgrad_tiled_spec_t s = rocke_direct_wgrad_tiled_spec_default();
        s.problem = dense_problem(g.H, g.W, g.cpg, g.kpg);
        s.problem.N = g.N;
        s.wave_k16 = g.wave_k16;
        s.wave_c16 = g.wave_c16;
        s.waves_k = g.waves_k;
        s.prefetch = g.prefetch;
        s.row_unroll = g.row_unroll;
        s.unfold_n = g.unfold_n;
        s.q_groups = g.q_groups;
        s.pingpong = g.q_groups > 1;
        s.rows_per_seg = g.rows_per_seg;
        s.target_blocks = g.target_blocks;
        char reason[ERR_CAP];
        reason[0] = '\0';
        CHECK(rocke_direct_wgrad_tiled_is_valid_spec(&s, "gfx950", reason, sizeof(reason)),
              "wgrad_tiled N=%d tb=%d refused: %s",
              g.N,
              g.target_blocks,
              reason);
        int tiles = rocke_direct_wgrad_tiled_n_channel_tiles(&s);
        int segs = rocke_direct_wgrad_tiled_n_segments(&s);
        int splits = rocke_direct_wgrad_tiled_n_splits(&s);
        CHECK(tiles == g.tiles && segs == g.segments && splits == g.splits,
              "wgrad_tiled N=%d rps=%d tb=%d: tiles/segments/splits %d/%d/%d, want %d/%d/%d",
              g.N,
              g.rows_per_seg,
              g.target_blocks,
              tiles,
              segs,
              splits,
              g.tiles,
              g.segments,
              g.splits);
    }
    /* A rows_per_seg that is not a multiple of the unroll (3) would skip each
     * segment's last row: refused with Python's text. */
    rocke_direct_wgrad_tiled_spec_t s = rocke_direct_wgrad_tiled_spec_default();
    s.problem = dense_problem(16, 32, 64, 64);
    s.rows_per_seg = 31;
    char reason[ERR_CAP];
    reason[0] = '\0';
    CHECK(!rocke_direct_wgrad_tiled_is_valid_spec(&s, "gfx950", reason, sizeof(reason)),
          "wgrad_tiled accepted rows_per_seg=31");
    CHECK(strcmp(reason, "rows_per_seg must be 0 or a positive multiple of 3") == 0,
          "wgrad_tiled rows_per_seg=31 reason: %s",
          reason);
}

/* pp_sched needs the ping-pong; pk16 sums its splits in fp16, so at most 64
 * of them (Python's texts). */
/* The tiled wgrad's buffer descriptors take i32 byte counts: without l64 one
 * spans the whole dY / X, with l64 one spans a segment's unfold_n images
 * (test_direct_wgrad_tiled_gather.py pins the Python side to the same text). */
static void test_wgrad_tiled_i32_ranges(void)
{
    char reason[ERR_CAP];
    rocke_direct_wgrad_tiled_spec_t s = rocke_direct_wgrad_tiled_spec_default();
    /* 2048 * 56 * 56 * 256 * 2 B = 3.29 GB of X; one image is 1.6 MB. */
    s.problem = dense_problem(56, 56, 256, 256);
    s.problem.N = 2048;
    reason[0] = '\0';
    CHECK(!rocke_direct_wgrad_tiled_is_valid_spec(&s, "gfx950", reason, sizeof(reason)),
          "wgrad_tiled accepted a 3.29 GB X without l64");
    CHECK(strcmp(reason, "dY / X exceed the i32 buffer range (l64 rebases per segment)") == 0,
          "wgrad_tiled whole-tensor i32 reason: %s",
          reason);

    /* One 4096 x 4096 x 64 image is 2 GiB: past a segment's range even with l64. */
    s.problem = dense_problem(4096, 4096, 64, 64);
    s.problem.N = 2;
    s.l64 = true;
    reason[0] = '\0';
    CHECK(!rocke_direct_wgrad_tiled_is_valid_spec(&s, "gfx950", reason, sizeof(reason)),
          "wgrad_tiled l64 accepted a 2 GiB image");
    CHECK(strcmp(reason, "l64: a segment's images exceed the i32 buffer range") == 0,
          "wgrad_tiled l64 i32 reason: %s",
          reason);
}

static void test_wgrad_tiled_pp_sched_and_pk16_cap(void)
{
    char reason[ERR_CAP];
    rocke_direct_wgrad_tiled_spec_t s = rocke_direct_wgrad_tiled_spec_default();
    s.problem = dense_problem(16, 32, 64, 64);
    s.rows_per_seg = 12;
    s.pp_sched = true;
    reason[0] = '\0';
    CHECK(!rocke_direct_wgrad_tiled_is_valid_spec(&s, "gfx950", reason, sizeof(reason)),
          "wgrad_tiled accepted pp_sched without the ping-pong");
    CHECK(strcmp(reason, "pp_sched needs the ping-pong") == 0,
          "wgrad_tiled pp_sched reason: %s",
          reason);
    s.pingpong = true;
    reason[0] = '\0';
    CHECK(rocke_direct_wgrad_tiled_is_valid_spec(&s, "gfx950", reason, sizeof(reason)),
          "wgrad_tiled pp_sched with the ping-pong refused: %s",
          reason);

    const int heights[2] = {96, 99};
    const int want_splits[2] = {64, 66};
    for(int i = 0; i < 2; ++i)
    {
        rocke_direct_wgrad_tiled_spec_t k = rocke_direct_wgrad_tiled_spec_default();
        k.problem = dense_problem(heights[i], 32, 64, 64);
        k.problem.KH = 3;
        k.problem.KW = 3;
        k.problem.PAD = 1;
        k.problem.dtype = "fp16";
        k.pk16 = true;
        k.rows_per_seg = 3;
        int splits = rocke_direct_wgrad_tiled_n_splits(&k);
        CHECK(splits == want_splits[i], "wgrad_tiled pk16 H=%d: %d splits", heights[i], splits);
        reason[0] = '\0';
        bool ok = rocke_direct_wgrad_tiled_is_valid_spec(&k, "gfx950", reason, sizeof(reason));
        if(splits <= 64)
        {
            CHECK(ok, "wgrad_tiled pk16 at %d splits refused: %s", splits, reason);
        }
        else
        {
            CHECK(!ok, "wgrad_tiled pk16 accepted %d splits", splits);
            CHECK(strcmp(reason, "pk16 sums its splits in fp16: at most 64") == 0,
                  "wgrad_tiled pk16 reason: %s",
                  reason);
        }
    }
}

/* The later tiled wgrad knobs' host-side geometry, pinned to the Python
 * DirectWgradTiledSpec values (n_splits with cw, lds_bytes with lds_acc /
 * ndyw) and cell_walk_splits on a few shapes. */
static void test_wgrad_tiled_later_knob_geometry()
{
    auto wp = [](int H, int W) {
        rocke_direct_conv_problem_t p = dense_problem(H, W, 64, 64);
        p.KH = 3;
        p.KW = 3;
        p.PAD = 1;
        return p;
    };
    struct Case
    {
        const char* what;
        rocke_direct_wgrad_tiled_spec_t s;
        int splits;
        long lds;
    };
    std::vector<Case> cases;
    {
        rocke_direct_wgrad_tiled_spec_t s = rocke_direct_wgrad_tiled_spec_default();
        s.problem = wp(16, 32);
        s.slab = true;
        s.cw = true;
        s.rows_per_seg = 3;
        s.target_blocks = 64;
        cases.push_back({"cw rps3 tb64", s, 12, 49152});
        s.problem = wp(13, 32);
        s.rows_per_seg = 0;
        s.row_tail = true;
        s.target_blocks = 256;
        cases.push_back({"cw auto", s, 2, 49152});
    }
    {
        rocke_direct_wgrad_tiled_spec_t s = rocke_direct_wgrad_tiled_spec_default();
        s.problem = wp(16, 32);
        s.acc2 = true;
        s.slab = true;
        s.cw = true;
        s.target_blocks = 32;
        s.rows_per_seg = 6;
        s.unfold_n = 2;
        cases.push_back({"cw un2", s, 6, 49152});
    }
    {
        rocke_direct_wgrad_tiled_spec_t s = rocke_direct_wgrad_tiled_spec_default();
        s.problem = wp(16, 32);
        s.lds_acc = true;
        s.q_groups = 4;
        s.waves_k = 2;
        s.waves_c = 1;
        s.wave_k16 = 1;
        cases.push_back({"lds_acc qg4", s, 1, 110592});
    }
    {
        rocke_direct_wgrad_tiled_spec_t s = rocke_direct_wgrad_tiled_spec_default();
        s.problem = wp(8, 8);
        s.ndy = true;
        s.ndyw = 8;
        s.rows_per_seg = 0;
        s.unfold_n = 4;
        cases.push_back({"ndyw", s, 1, 106496});
        s.q_groups = 2;
        s.pingpong = true;
        s.waves_k = 2;
        s.wave_k16 = 1;
        s.prefetch = 3;
        cases.push_back({"ndyw qg2", s, 1, 122880});
    }
    for(const Case& c : cases)
    {
        char reason[ERR_CAP];
        reason[0] = '\0';
        CHECK(rocke_direct_wgrad_tiled_is_valid_spec(&c.s, "gfx950", reason, sizeof(reason)),
              "wgrad_tiled %s refused: %s",
              c.what,
              reason);
        int splits = rocke_direct_wgrad_tiled_n_splits(&c.s);
        CHECK(splits == c.splits, "wgrad_tiled %s: %d splits (want %d)", c.what, splits, c.splits);
        long lds = rocke_direct_wgrad_tiled_lds_bytes(&c.s);
        CHECK(lds == c.lds, "wgrad_tiled %s: LDS %ld (want %ld)", c.what, lds, c.lds);
    }
    struct Cw
    {
        int tiles, seg_iters;
        long dw_elems;
        int slots, want;
    };
    const Cw cws[4] = {{8, 100, 1L << 20, 256, 15},
                       {3, 7, 1L << 24, 64, 2},
                       {1, 40, 1L << 26, 256, 1},
                       {17, 33, 4096, 64, 11}};
    for(const Cw& w : cws)
    {
        int got
            = rocke_direct_wgrad_tiled_cell_walk_splits(w.tiles, w.seg_iters, w.dw_elems, w.slots);
        CHECK(got == w.want,
              "cell_walk_splits(%d, %d, %ld, %d) = %d (want %d)",
              w.tiles,
              w.seg_iters,
              w.dw_elems,
              w.slots,
              got,
              w.want);
    }
}

/* Every validator whose builder keeps a channel total in an int refuses
 * groups * cpg or groups * kpg past INT32_MAX first, with Python's
 * channel_totals_reason text (test_conv_direct_grouped_backend_parity.py pins
 * the Python validators to the same literal). */
template <typename Spec, typename Valid>
static void check_channel_totals(const char* kernel, Spec spec, int groups, int ch, Valid is_valid)
{
    char reason[ERR_CAP];
    spec.problem.N = 1;
    spec.problem.H = 8;
    spec.problem.W = 8;
    spec.problem.groups = groups;
    spec.problem.cpg = ch;
    spec.problem.kpg = ch;
    reason[0] = '\0';
    CHECK(!is_valid(&spec, "gfx950", reason, sizeof(reason)), "%s accepted 2^31 channels", kernel);
    CHECK(strcmp(reason, "groups * cpg = 2147483648 and groups * kpg = 2147483648 must fit in i32")
              == 0,
          "%s 2^31 channels reason: %s",
          kernel,
          reason);
}

static void test_channel_totals_refused(void)
{
    check_channel_totals("16c",
                         rocke_direct_conv_16c_spec_default(),
                         1 << 27,
                         16,
                         rocke_direct_conv_16c_is_valid_spec);
    check_channel_totals(
        "4c", rocke_direct_conv_4c_spec_default(), 1 << 29, 4, rocke_direct_conv_4c_is_valid_spec);
    check_channel_totals(
        "8c", rocke_direct_conv_8c_spec_default(), 1 << 28, 8, rocke_direct_conv_8c_is_valid_spec);
    check_channel_totals("32c",
                         rocke_direct_conv_32c_spec_default(),
                         1 << 26,
                         32,
                         rocke_direct_conv_32c_is_valid_spec);
    check_channel_totals(
        "generic", rocke_direct_conv_spec_default(), 1 << 27, 16, rocke_direct_conv_is_valid_spec);
    check_channel_totals("wgrad",
                         rocke_direct_conv_wgrad_spec_default(),
                         1 << 27,
                         16,
                         rocke_direct_conv_wgrad_is_valid_spec);
    check_channel_totals("dgrad",
                         rocke_direct_conv_dgrad_spec_default(),
                         1 << 27,
                         16,
                         rocke_direct_conv_dgrad_is_valid_spec);
    /* The guard runs first, so the depthwise validators see the totals
     * before their cpg = kpg = 1 rule (a C int cannot hold 2^31 groups). */
    check_channel_totals("depthwise",
                         rocke_direct_depthwise_spec_default(),
                         1 << 30,
                         2,
                         rocke_direct_depthwise_is_valid_spec);
    check_channel_totals("depthwise_col",
                         rocke_direct_depthwise_col_spec_default(),
                         1 << 30,
                         2,
                         rocke_direct_depthwise_col_is_valid_spec);
    check_channel_totals("depthwise_spatial",
                         rocke_direct_depthwise_spatial_spec_default(),
                         1 << 30,
                         2,
                         rocke_direct_depthwise_spatial_is_valid_spec);
    check_channel_totals("grouped_wgrad_mfma",
                         rocke_grouped_wgrad_mfma_spec_default(),
                         1 << 28,
                         8,
                         rocke_grouped_wgrad_mfma_is_valid_spec);
    check_channel_totals("grouped_wgrad_wmma",
                         rocke_grouped_wgrad_wmma_spec_default(),
                         1 << 28,
                         8,
                         rocke_grouped_wgrad_wmma_is_valid_spec);
}

/* A zero or negative extent is refused first, with Python's
 * problem_dims_reason text: groups = 0 passed every later rule of the dw fwd
 * validator (groups = -16 its divisibility too) and gave an empty grid. */
template <typename Spec, typename Valid>
static void check_problem_dims(const char* kernel, Spec spec, Valid is_valid)
{
    static const char* const names[] = {"N", "H", "W", "groups", "cpg", "kpg", "KH", "KW"};
    for(int i = 0; i < 8; ++i)
    {
        for(const int value : {0, -1, -16})
        {
            Spec s = spec;
            int* const fields[] = {&s.problem.N,
                                   &s.problem.H,
                                   &s.problem.W,
                                   &s.problem.groups,
                                   &s.problem.cpg,
                                   &s.problem.kpg,
                                   &s.problem.KH,
                                   &s.problem.KW};
            *fields[i] = value;
            char reason[ERR_CAP];
            char expected[ERR_CAP];
            snprintf(expected, sizeof(expected), "%s must be >= 1 (got %d)", names[i], value);
            reason[0] = '\0';
            CHECK(!is_valid(&s, "gfx1250", reason, sizeof(reason)),
                  "%s accepted %s = %d",
                  kernel,
                  names[i],
                  value);
            CHECK(strcmp(reason, expected) == 0,
                  "%s %s = %d reason: %s",
                  kernel,
                  names[i],
                  value,
                  reason);
        }
    }
}

/* The spatial depthwise validator refuses a negative block_h and a row tile
 * whose grid z, N * ceil(Ho / block_h), passes 65535, with Python's reasons
 * (test_conv_direct_grouped_backend_parity.py's TestDepthwiseSpatialRowTile). */
static void test_spatial_row_tile_refused(void)
{
    rocke_direct_depthwise_spatial_spec_t base = rocke_direct_depthwise_spatial_spec_default();
    base.problem.H = 64;
    base.problem.W = 64;
    base.problem.groups = 8;
    base.problem.cpg = 1;
    base.problem.kpg = 1;
    base.problem.KH = 3;
    base.problem.KW = 3;
    base.problem.PAD = 1;
    base.problem.stride = 1;
    const struct
    {
        int N, block_h;
        const char* reason; /* NULL: accepted */
    } cases[] = {
        {2, -1, "block_h must be >= 0 (got -1)"},
        {4096, 1, "grid Z 262144 exceeds the hardware cap of 65535"},
        {4096, 4, "grid Z 65536 exceeds the hardware cap of 65535"},
        {65536, 0, "grid Z 65536 exceeds the hardware cap of 65535"},
        {4096, 8, NULL},
        {65535, 0, NULL},
        {1023, 64, NULL},
    };
    for(const auto& c : cases)
    {
        rocke_direct_depthwise_spatial_spec_t s = base;
        s.problem.N = c.N;
        s.block_h = c.block_h;
        char reason[ERR_CAP];
        reason[0] = '\0';
        const bool ok
            = rocke_direct_depthwise_spatial_is_valid_spec(&s, "gfx950", reason, sizeof(reason));
        CHECK(ok == (c.reason == NULL),
              "spatial N=%d block_h=%d: ok=%d (%s)",
              c.N,
              c.block_h,
              (int)ok,
              reason);
        if(c.reason != NULL)
            CHECK(strcmp(reason, c.reason) == 0,
                  "spatial N=%d block_h=%d reason: %s",
                  c.N,
                  c.block_h,
                  reason);
    }
}

static void test_problem_dims_refused(void)
{
    rocke_direct_dw_fwd_wmma_spec_t dw = rocke_direct_dw_fwd_wmma_spec_default();
    dw.problem = dense_problem(20, 37, 1, 1);
    dw.problem.groups = 64;
    check_problem_dims("direct_dw_fwd_wmma", dw, rocke_direct_dw_fwd_wmma_is_valid_spec);

    rocke_direct_fwd_wmma_spec_t fw = rocke_direct_fwd_wmma_spec_default();
    fw.problem = dense_problem(13, 21, 64, 96);
    check_problem_dims("direct_fwd_wmma", fw, rocke_direct_fwd_wmma_is_valid_spec);

    rocke_fwd_gstream_wmma_spec_t gs = rocke_fwd_gstream_wmma_spec_default();
    gs.problem = dense_problem(28, 28, 16, 16);
    gs.problem.groups = 8;
    check_problem_dims("direct_fwd_gstream_wmma", gs, rocke_fwd_gstream_wmma_is_valid_spec);

    rocke_fwd_tapouter_wmma_spec_t to = rocke_fwd_tapouter_wmma_spec_default();
    to.problem = dense_problem(29, 37, 64, 96);
    check_problem_dims("direct_fwd_tapouter_wmma", to, rocke_fwd_tapouter_wmma_is_valid_spec);

    rocke_fwd_smallc_wmma_spec_t sc = rocke_fwd_smallc_wmma_spec_default();
    sc.problem = dense_problem(32, 48, 3, 64);
    check_problem_dims("fwd_smallc_wmma", sc, rocke_fwd_smallc_wmma_is_valid_spec);

    rocke_fwd_smallk_wmma_spec_t sk = rocke_fwd_smallk_wmma_spec_default();
    sk.problem = dense_problem(32, 48, 64, 4);
    check_problem_dims("fwd_smallk_wmma", sk, rocke_fwd_smallk_wmma_is_valid_spec);
}

/* The spatial depthwise dgrad and row-tile refusals: a non-square filter, a
 * column padding of its own (is_valid_spec only), a negative block_h or
 * row_tile, and both row tilings at once. */
static void test_spatial_refusals(void)
{
    char reason[ERR_CAP];
    rocke_direct_depthwise_spatial_spec_t sp = rocke_direct_depthwise_spatial_spec_default();
    sp.wave_size = 32;
    sp.dgrad = 1;
    sp.problem = dw_problem(3, 3, 1, -1);
    sp.problem.groups = 16;
    CHECK(rocke_direct_depthwise_spatial_is_valid_spec(&sp, "gfx1250", reason, sizeof(reason)),
          "square spatial dgrad refused: %s",
          reason);

    sp.problem = dw_problem(3, 5, 1, -1);
    sp.problem.groups = 16;
    CHECK(!rocke_direct_depthwise_spatial_is_valid_spec(&sp, "gfx1250", reason, sizeof(reason)),
          "is_valid accepted a 3x5 spatial dgrad");
    CHECK(strstr(reason, "square filter") != NULL, "reason names the filter: %s", reason);
    CHECK(rocke_direct_depthwise_spatial_validate(&sp, reason, sizeof(reason)) != ROCKE_OK,
          "validate accepted a 3x5 spatial dgrad");
    CHECK(strstr(reason, "square filter") != NULL, "reason names the filter: %s", reason);

    sp.problem = dw_problem(3, 3, 1, 0);
    sp.problem.groups = 16;
    CHECK(!rocke_direct_depthwise_spatial_is_valid_spec(&sp, "gfx1250", reason, sizeof(reason)),
          "is_valid accepted pad_w != PAD");
    CHECK(strstr(reason, "one padding for both axes") != NULL,
          "reason names the padding: %s",
          reason);

    sp.problem = dw_problem(3, 3, 1, -1);
    sp.problem.groups = 16;
    sp.block_h = -1;
    CHECK(!rocke_direct_depthwise_spatial_is_valid_spec(&sp, "gfx1250", reason, sizeof(reason)),
          "is_valid accepted block_h=-1");
    CHECK(strstr(reason, "block_h must be >= 0") != NULL, "reason names block_h: %s", reason);
    CHECK(rocke_direct_depthwise_spatial_validate(&sp, reason, sizeof(reason)) != ROCKE_OK,
          "validate accepted block_h=-1");
    CHECK(strstr(reason, "block_h must be >= 0") != NULL, "reason names block_h: %s", reason);

    sp.block_h = 0;
    sp.row_tile = -1;
    CHECK(!rocke_direct_depthwise_spatial_is_valid_spec(&sp, "gfx1250", reason, sizeof(reason)),
          "is_valid accepted row_tile=-1");
    CHECK(strstr(reason, "row_tile must be >= 0") != NULL, "reason names row_tile: %s", reason);
    CHECK(rocke_direct_depthwise_spatial_validate(&sp, reason, sizeof(reason)) != ROCKE_OK,
          "validate accepted row_tile=-1");
    CHECK(strstr(reason, "row_tile must be >= 0") != NULL, "reason names row_tile: %s", reason);

    /* block_h (grid z) and row_tile (grid y) are exclusive, with Python's text. */
    sp.dgrad = 0;
    sp.block_h = 4;
    sp.row_tile = 4;
    CHECK(!rocke_direct_depthwise_spatial_is_valid_spec(&sp, "gfx1250", reason, sizeof(reason)),
          "is_valid accepted block_h with row_tile");
    CHECK(strcmp(reason, ROCKE_DCONV_DW_SPATIAL_BH_RT_REASON) == 0, "exclusive reason: %s", reason);
    CHECK(rocke_direct_depthwise_spatial_validate(&sp, reason, sizeof(reason)) != ROCKE_OK,
          "validate accepted block_h with row_tile");
    CHECK(strcmp(reason, ROCKE_DCONV_DW_SPATIAL_BH_RT_REASON) == 0, "exclusive reason: %s", reason);
}

/* The packed depthwise forward refuses a negative block_h with its own
 * reason, the C++ twin of the Python block_h < 0 test. */
static void test_packed_block_h_refusal(void)
{
    char reason[ERR_CAP];
    rocke_direct_depthwise_spec_t d = rocke_direct_depthwise_spec_default();
    d.problem = dw_problem(3, 3, 1, -1);
    d.cpl = 2;
    d.block_h = -1;
    CHECK(!rocke_direct_depthwise_is_valid_spec(&d, "gfx950", reason, sizeof(reason)),
          "is_valid accepted packed block_h=-1");
    CHECK(strstr(reason, "block_h -1 needs cpl > 1") != NULL, "reason names block_h: %s", reason);
}

/* One bad native-NCHW forward spec per refusal, main and small-K path alike
 * (mirrors test_refusal_table in library/tests/test_conv_direct_nchw_fwd.py): the
 * shared problem / knob checks run before the small-K ones, and a spec past the
 * masked-access offset is refused on both paths. */
static rocke_direct_nchw_fwd_spec_t nchw_fwd_main_spec(void)
{
    rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
    rocke_direct_conv_problem_t p = rocke_direct_conv_problem_default();
    p.N = 1;
    p.H = 32;
    p.W = 32;
    p.groups = 1;
    p.cpg = 128;
    p.kpg = 64;
    s.problem = p;
    return s;
}

static rocke_direct_nchw_fwd_spec_t nchw_fwd_smallk_spec(void)
{
    rocke_direct_nchw_fwd_spec_t s = nchw_fwd_main_spec();
    s.problem.cpg = 64;
    s.problem.kpg = 3;
    s.atom = "16x16x32";
    s.tile_i = 4;
    s.tile_j = 64;
    s.tile_k = 16;
    s.ck = 32;
    s.waves_m = 1;
    s.waves_n = 4;
    s.lds_pad = 0;
    s.smallk = true;
    return s;
}

struct NchwFwdRefusal
{
    const char* label;
    bool smallk;
    void (*mutate)(rocke_direct_nchw_fwd_spec_t*);
    const char* piece;
};

static void test_nchw_fwd_refusals(void)
{
    static const NchwFwdRefusal cases[] = {
        {"main fp32",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->problem.dtype = "fp32"; },
         "unsupported dtype"},
        {"main groups",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->problem.groups = 2; },
         "groups==1"},
        {"main dilation",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->problem.dil_h = 2;
             s->problem.dil_w = 2;
             s->problem.stride = 2;
         },
         "dilated filter takes stride 1"},
        {"main stride 3",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->problem.stride = 3; },
         "stride 3"},
        {"main tile_i 0",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->tile_i = 0; },
         "tile_i must be a positive"},
        {"main num_xcds 0",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->num_xcds = 0; },
         "num_xcds must be a positive"},
        {"main num_xcds -8",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->chiplet_swizzle = true;
             s->num_xcds = -8;
         },
         "num_xcds must be a positive"},
        {"main chunk 0",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->chiplet_swizzle = true;
             s->chiplet_chunk = 0;
         },
         "chiplet_chunk must be a positive"},
        {"main lds_wpad",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->lds_wpad = -1; },
         "lds_wpad"},
        {"main waves_per_eu",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->waves_per_eu = -1; },
         "waves_per_eu"},
        {"main swizzle_wgm 0",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->swizzle_wgm = 0; },
         "swizzle_wgm"},
        {"main commit_skew",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->commit_skew = -1; },
         "commit_skew"},
        {"main load_spread",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->load_spread = -1; },
         "load_spread"},
        {"main persist",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->persist = -1; },
         "persist >= 0"},
        {"main num_cus 0",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->persist = 1;
             s->num_cus = 0;
         },
         "num_cus"},
        {"main num_cus % xcds",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->persist = 1;
             s->num_cus = 100;
         },
         "num_cus"},
        {"main oversize",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->problem.N = 4096;
             s->problem.H = 512;
             s->problem.W = 512;
         },
         "masked-access offset"},
        {"main threads overflow",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->waves_n = 1 << 26;
             s->tile_i = 1 << 30;
         },
         "too many threads"},
        {"main col_split s1",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->col_split = true; },
         "col_split needs"},
        {"main C % ck",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->problem.cpg = 48; },
         "not divisible by ck"},
        {"main W % 8",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->problem.W = 12; },
         "multiple of 8"},
        {"main persist_ep",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->persist_ep = 1; },
         "persist_ep"},
        {"main persist split",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->persist = 1;
             s->split_c = 2;
         },
         "split_c 1 only"},
        {"main split_c 3",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->split_c = 3; },
         "split_c must be"},
        {"main split_c 8",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->split_c = 8; },
         "not divisible by split_c"},
        {"main split_c workspace",
         false,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->problem.N = 64;
             s->problem.H = 192;
             s->problem.W = 192;
             s->split_c = 4;
         },
         "split_c workspace must fit"},
        {"sk fp32",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->problem.dtype = "fp32"; },
         "unsupported dtype"},
        {"sk groups",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->problem.groups = 2; },
         "groups==1"},
        {"sk dilation",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->problem.dil_h = 2;
             s->problem.dil_w = 2;
         },
         "dilation"},
        {"sk tile_i 0",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->tile_i = 0; },
         "tile_i must be a positive"},
        {"sk num_xcds 0",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->num_xcds = 0; },
         "num_xcds must be a positive"},
        {"sk chunk 0",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->chiplet_chunk = 0; },
         "chiplet_chunk must be a positive"},
        {"sk lds_wpad",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->lds_wpad = -1; },
         "lds_wpad"},
        {"sk waves_per_eu",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->waves_per_eu = -1; },
         "waves_per_eu"},
        {"sk swizzle_wgm 0",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->swizzle_wgm = 0; },
         "swizzle_wgm"},
        {"sk persist -1",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->persist = -1; },
         "persist >= 0"},
        {"sk oversize",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->problem.N = 4096;
             s->problem.H = 512;
             s->problem.W = 512;
         },
         "masked-access offset"},
        {"sk stride 2",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->problem.stride = 2; },
         "smallk: stride 1"},
        {"sk K 9",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->problem.kpg = 9; },
         "smallk: K 9 > 8"},
        {"sk atom",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->atom = "32x32x16"; },
         "smallk: atom"},
        {"sk waves_m",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->waves_m = 2; },
         "smallk: atom"},
        {"sk tile_k",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->tile_k = 32; },
         "smallk: atom"},
        {"sk waves_n",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->waves_n = 3; },
         "smallk: waves_n"},
        {"sk tile_j",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->tile_j = 24; },
         "smallk: tile_j % 16"},
        {"sk ck", true, [](rocke_direct_nchw_fwd_spec_t* s) { s->ck = 16; }, "smallk: ck % 32"},
        {"sk C % ck",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->problem.cpg = 48; },
         "smallk: C 48 not divisible"},
        {"sk W % 8",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->problem.W = 12; },
         "smallk: W 12"},
        {"sk Wo odd",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->problem.KH = 4;
             s->problem.KW = 4;
         },
         "smallk: Wo % 2"},
        {"sk split_c",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->split_c = 2; },
         "smallk: no split_c"},
        {"sk col_split",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->col_split = true; },
         "smallk: no split_c"},
        {"sk whole_halo",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->whole_halo = true; },
         "smallk: no split_c"},
        {"sk skew",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->commit_skew = 2; },
         "smallk: no commit_skew"},
        {"sk persist",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->persist = 1; },
         "smallk: no persist"},
        {"sk accumulators",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->tile_i = 11;
             s->waves_n = 2;
         },
         "smallk: 264 accumulator registers"},
        {"sk persist_ep",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) {
             s->persist = 1;
             s->persist_ep = 1;
         },
         "smallk: no persist/persist_ep"},
        {"sk lds_pad",
         true,
         [](rocke_direct_nchw_fwd_spec_t* s) { s->lds_pad = 8; },
         "smallk: keep lds_pad"},
    };
    char why[ERR_CAP];
    why[0] = '\0';
    rocke_direct_nchw_fwd_spec_t ok_main = nchw_fwd_main_spec();
    CHECK(rocke_direct_nchw_fwd_is_valid_spec(&ok_main, "gfx950", why, sizeof why),
          "main base spec refused: %s",
          why);
    rocke_direct_nchw_fwd_spec_t ok_sk = nchw_fwd_smallk_spec();
    why[0] = '\0';
    CHECK(rocke_direct_nchw_fwd_is_valid_spec(&ok_sk, "gfx950", why, sizeof why),
          "smallk base spec refused: %s",
          why);
    for(const NchwFwdRefusal& c : cases)
    {
        rocke_direct_nchw_fwd_spec_t s = c.smallk ? nchw_fwd_smallk_spec() : nchw_fwd_main_spec();
        c.mutate(&s);
        why[0] = '\0';
        CHECK(!rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
              "%s accepted",
              c.label);
        CHECK(strstr(why, c.piece) != NULL, "%s: reason '%s' lacks '%s'", c.label, why, c.piece);
    }
}

/* num_xcds / num_cus change the emitted code only where they are read, so only
 * then do they join the kernel name (mirrors test_label_pieces). */
/* The LDS fit is compared in 64 bits: rocke_arch_fits_lds takes a long, which
 * is 32 bits on LLP64 hosts, so a size whose low 32 bits are small would
 * pass there. */
static void test_nchw_lds_fits_is_64_bit(void)
{
    const rocke_arch_target_t* t = rocke_arch_target_from_gfx("gfx950");
    CHECK(t != NULL, "gfx950 target");
    if(t == NULL)
    {
        return;
    }
    CHECK(rocke_dnchw::lds_fits(t, 1024), "small size fits");
    CHECK(rocke_dnchw::lds_fits(t, t->lds_capacity_bytes), "capacity fits");
    CHECK(!rocke_dnchw::lds_fits(t, (long long)t->lds_capacity_bytes + 1), "capacity + 1");
    CHECK(!rocke_dnchw::lds_fits(t, 1460288933856LL), "low 32 bits 53216 must not fit");
    CHECK(!rocke_dnchw::lds_fits(t, (1LL << 32) + 1024), "2^32 + 1024 must not fit");
    CHECK(!rocke_dnchw::lds_fits(t, -1), "negative size");
}

static void test_nchw_fwd_name_pieces(void)
{
    char name[NAME_CAP];
    rocke_direct_nchw_fwd_spec_t s = nchw_fwd_main_spec();
    CHECK(rocke_direct_nchw_fwd_kernel_name(&s, name, sizeof name) == ROCKE_OK, "name");
    CHECK(strstr(name, "_nx") == NULL && strstr(name, "_nc256") == NULL,
          "default name carries nx / nc: %s",
          name);
    s.num_xcds = 4;
    rocke_direct_nchw_fwd_kernel_name(&s, name, sizeof name);
    CHECK(strstr(name, "_nx") == NULL, "num_xcds named without a swizzle: %s", name);
    s.chiplet_swizzle = true;
    rocke_direct_nchw_fwd_kernel_name(&s, name, sizeof name);
    CHECK(strstr(name, "_nx4") != NULL, "num_xcds 4 not named: %s", name);
    s = nchw_fwd_main_spec();
    s.num_cus = 64;
    rocke_direct_nchw_fwd_kernel_name(&s, name, sizeof name);
    CHECK(strstr(name, "_nc64") == NULL, "num_cus named without persist: %s", name);
    s.persist = 1;
    rocke_direct_nchw_fwd_kernel_name(&s, name, sizeof name);
    CHECK(strstr(name, "_nc64") != NULL, "num_cus 64 not named: %s", name);
}

/* The WMMA wgrad validators' empty-problem refusals (every zero extent, an
 * output with no rows or columns) and the depthwise one's i32 tensor bound,
 * with the texts of the Python validators (test_direct_*wgrad_wmma.py). */
template <typename Spec, typename Valid>
static void check_empty_output(const char* kernel, Spec spec, Valid is_valid)
{
    char reason[ERR_CAP];
    Spec rows = spec;
    rows.problem.H = 2;
    rows.problem.PAD = 0;
    reason[0] = '\0';
    CHECK(!is_valid(&rows, "gfx1250", reason, sizeof(reason)), "%s accepted Ho = 0", kernel);
    CHECK(strncmp(reason, "empty output 0x", 15) == 0, "%s Ho = 0 reason: %s", kernel, reason);
    Spec cols = spec;
    cols.problem.W = 2;
    cols.problem.PAD = 0;
    reason[0] = '\0';
    CHECK(!is_valid(&cols, "gfx1250", reason, sizeof(reason)), "%s accepted Wo = 0", kernel);
    CHECK(strstr(reason, "empty output ") == reason && strstr(reason, "x0") != NULL,
          "%s Wo = 0 reason: %s",
          kernel,
          reason);
}

static void test_wmma_wgrad_empty_problems(void)
{
    rocke_direct_wgrad_wmma_spec_t wgrad = rocke_direct_wgrad_wmma_spec_default();
    wgrad.problem = dense_problem(13, 40, 64, 96);
    check_problem_dims("direct_wgrad_wmma", wgrad, rocke_direct_wgrad_wmma_is_valid_spec);
    check_empty_output("direct_wgrad_wmma", wgrad, rocke_direct_wgrad_wmma_is_valid_spec);

    rocke_grouped_wgrad_wmma_spec_t gwgrad = rocke_grouped_wgrad_wmma_spec_default();
    gwgrad.problem = dense_problem(19, 45, 4, 4);
    gwgrad.problem.groups = 16;
    check_problem_dims("grouped_wgrad_wmma", gwgrad, rocke_grouped_wgrad_wmma_is_valid_spec);
    check_empty_output("grouped_wgrad_wmma", gwgrad, rocke_grouped_wgrad_wmma_is_valid_spec);

    rocke_direct_dw_wgrad_wmma_spec_t dw = rocke_direct_dw_wgrad_wmma_spec_default();
    dw.problem = dw_problem(3, 3, 1, -1);
    dw.problem.dtype = "bf16";
    check_problem_dims("direct_dw_wgrad_wmma", dw, rocke_direct_dw_wgrad_wmma_is_valid_spec);

    /* 4 x 512 x 512 x 1024 bf16 is 2 GiB: the masked-lane offset INT32_MAX
     * would be inside the buffer, so it is refused (3 images are kept). */
    char reason[ERR_CAP];
    dw.problem = dw_problem(7, 7, 0, -1);
    dw.problem.dtype = "bf16";
    dw.problem.N = 4;
    dw.problem.H = 512;
    dw.problem.W = 512;
    dw.problem.groups = 1024;
    reason[0] = '\0';
    CHECK(!rocke_direct_dw_wgrad_wmma_is_valid_spec(&dw, "gfx1250", reason, sizeof(reason)),
          "direct_dw_wgrad_wmma accepted a 2 GiB input");
    CHECK(strcmp(reason, "tensors of 2147483648 B exceed the i32 byte offsets") == 0,
          "direct_dw_wgrad_wmma 2 GiB input reason: %s",
          reason);
    dw.problem.N = 3;
    dw.problem.PAD = 3;
    reason[0] = '\0';
    CHECK(rocke_direct_dw_wgrad_wmma_is_valid_spec(&dw, "gfx1250", reason, sizeof(reason)),
          "direct_dw_wgrad_wmma refused a 1.5 GiB input: %s",
          reason);
}

/* The WMMA wgrad validators' remaining refusals with the Python validators'
 * texts and inputs (test_direct_wgrad_wmma.py, test_direct_grouped_wgrad_wmma.py,
 * test_direct_dw_wgrad_wmma.py): a negative PAD, the wave counts, the fp32
 * dW / partial-slot / replicated-scratch buffers past 32 bits. */
template <typename Spec, typename Valid>
static void
    expect_wgrad_reason(const char* what, const Spec& spec, Valid is_valid, const char* want)
{
    char reason[ERR_CAP];
    reason[0] = '\0';
    CHECK(!is_valid(&spec, "gfx1250", reason, sizeof(reason)), "%s accepted", what);
    CHECK(strstr(reason, want) == reason, "%s reason: %s (want %s)", what, reason, want);
}

static void test_wmma_wgrad_remaining_refusals(void)
{
    rocke_direct_wgrad_wmma_spec_t d = rocke_direct_wgrad_wmma_spec_default();
    d.problem = dense_problem(12, 40, 64, 96);
    d.problem.PAD = -1;
    d.tdm = 1;
    expect_wgrad_reason(
        "dense PAD -1", d, rocke_direct_wgrad_wmma_is_valid_spec, "PAD >= 0 (got -1)");
    d.problem = dense_problem(13, 40, 64, 96);
    d.tdm = rocke_direct_wgrad_wmma_spec_default().tdm;
    d.waves_k = -1;
    d.waves_c = -2;
    expect_wgrad_reason("dense waves -1 x -2",
                        d,
                        rocke_direct_wgrad_wmma_is_valid_spec,
                        "waves_k and waves_c >= 1");
    d.waves_k = 0;
    d.waves_c = 4;
    expect_wgrad_reason(
        "dense waves_k 0", d, rocke_direct_wgrad_wmma_is_valid_spec, "waves_k and waves_c >= 1");
    d.waves_k = 4;
    d.waves_c = 0;
    expect_wgrad_reason(
        "dense waves_c 0", d, rocke_direct_wgrad_wmma_is_valid_spec, "waves_k and waves_c >= 1");
    /* Both rules hit: the dW-size rule comes first, as in Python. */
    d.problem = dense_problem(13, 40, 8192, 8192);
    d.waves_k = 0;
    d.waves_c = 2;
    expect_wgrad_reason("dense fp32 dW past 32 bits",
                        d,
                        rocke_direct_wgrad_wmma_is_valid_spec,
                        "fp32 dW of 2415919104 B exceeds the 32-bit");

    rocke_grouped_wgrad_wmma_spec_t g = rocke_grouped_wgrad_wmma_spec_default();
    g.problem = dense_problem(19, 45, 4, 4);
    g.problem.groups = 16;
    g.problem.PAD = -1;
    expect_wgrad_reason(
        "grouped PAD -1", g, rocke_grouped_wgrad_wmma_is_valid_spec, "PAD >= 0 (got -1)");
    g.problem = dense_problem(32, 32, 8, 8);
    g.problem.N = 64;
    g.problem.groups = 2048;
    g.rows_per_chunk = 1;
    g.target_blocks = 1048576;
    expect_wgrad_reason("grouped partial slots",
                        g,
                        rocke_grouped_wgrad_wmma_is_valid_spec,
                        "fp32 partial slots of 9663676416 B exceeds the 32-bit buffer size");

    rocke_direct_dw_wgrad_wmma_spec_t dw = rocke_direct_dw_wgrad_wmma_spec_default();
    dw.problem = dw_problem(7, 7, 0, -1);
    dw.problem.dtype = "bf16";
    dw.problem.N = 1;
    dw.problem.H = 7;
    dw.problem.W = 7;
    dw.problem.groups = 342400;
    expect_wgrad_reason("depthwise replicated scratch",
                        dw,
                        rocke_direct_dw_wgrad_wmma_is_valid_spec,
                        "fp32 replicated scratch of 4295065600 B exceeds the 32-bit buffer size");
}

static void test_reg_knobs_spatial_and_stream(void)
{
    char reason[ERR_CAP];
    char name[256];

    /* DirectDepthwiseSpatialSpec dot2: name tag, 16-bit and gfx950 gates. */
    rocke_direct_depthwise_spatial_spec_t sp = rocke_direct_depthwise_spatial_spec_default();
    sp.problem = dw_problem(3, 3, 1, -1);
    sp.problem.groups = 3;
    sp.problem.dtype = "bf16";
    sp.dot2 = true;
    CHECK(rocke_direct_depthwise_spatial_kernel_name(&sp, name, sizeof(name)) == ROCKE_OK,
          "spatial dot2 kernel_name failed");
    CHECK(strstr(name, "_dot2") != NULL, "spatial dot2 name missing _dot2: %s", name);
    CHECK(rocke_direct_depthwise_spatial_validate(&sp, reason, sizeof(reason)) == ROCKE_OK,
          "spatial dot2 validate failed: %s",
          reason);
    CHECK(rocke_direct_depthwise_spatial_is_valid_spec(&sp, "gfx950", reason, sizeof(reason)),
          "spatial dot2 refused on gfx950: %s",
          reason);
    CHECK(!rocke_direct_depthwise_spatial_is_valid_spec(&sp, "gfx942", reason, sizeof(reason)),
          "spatial dot2 accepted on gfx942");
    sp.problem.dtype = "fp32";
    CHECK(rocke_direct_depthwise_spatial_validate(&sp, reason, sizeof(reason)) != ROCKE_OK,
          "spatial dot2 validate accepted fp32");
    CHECK(!rocke_direct_depthwise_spatial_is_valid_spec(&sp, "gfx950", reason, sizeof(reason)),
          "spatial dot2 is_valid accepted fp32");

    /* DirectDepthwiseDgradStreamSpec prune_zero_slots + waves_per_eu. */
    rocke_direct_depthwise_dgrad_stream_spec_t ds
        = rocke_direct_depthwise_dgrad_stream_spec_default();
    ds.problem = dw_problem(5, 5, 2, -1);
    ds.problem.stride = 2;
    ds.problem.groups = 192;
    ds.problem.dtype = "bf16";
    ds.block_w = 16;
    ds.prune_zero_slots = true;
    ds.has_waves_per_eu = true;
    ds.waves_per_eu = 3;
    CHECK(rocke_direct_depthwise_dgrad_stream_kernel_name(&ds, name, sizeof(name)) == ROCKE_OK,
          "stream pzs+we3 kernel_name failed");
    CHECK(strstr(name, "_pzs_we3") != NULL, "stream name missing _pzs_we3: %s", name);
    CHECK(rocke_direct_depthwise_dgrad_stream_is_valid_spec(&ds, "gfx950", reason, sizeof(reason)),
          "stream pzs+we3 refused on gfx950: %s",
          reason);
    ds.cpl = 2;
    CHECK(rocke_direct_depthwise_dgrad_stream_validate(&ds, reason, sizeof(reason)) != ROCKE_OK,
          "stream validate accepted prune_zero_slots with cpl=2");
    CHECK(!rocke_direct_depthwise_dgrad_stream_is_valid_spec(&ds, "gfx950", reason, sizeof(reason)),
          "stream is_valid accepted prune_zero_slots with cpl=2");
    ds.prune_zero_slots = false;
    CHECK(rocke_direct_depthwise_dgrad_stream_is_valid_spec(&ds, "gfx950", reason, sizeof(reason)),
          "stream refused cpl=2 with waves_per_eu=3: %s",
          reason);
    ds.waves_per_eu = 0;
    CHECK(rocke_direct_depthwise_dgrad_stream_validate(&ds, reason, sizeof(reason)) != ROCKE_OK,
          "stream validate accepted waves_per_eu=0");
    CHECK(!rocke_direct_depthwise_dgrad_stream_is_valid_spec(&ds, "gfx950", reason, sizeof(reason)),
          "stream is_valid accepted waves_per_eu=0");
    CHECK(strstr(reason, "1..8") != NULL, "waves_per_eu=0 reason missing 1..8: %s", reason);
    ds.waves_per_eu = -1;
    CHECK(rocke_direct_depthwise_dgrad_stream_validate(&ds, reason, sizeof(reason)) != ROCKE_OK,
          "stream validate accepted waves_per_eu=-1");
    CHECK(!rocke_direct_depthwise_dgrad_stream_is_valid_spec(&ds, "gfx950", reason, sizeof(reason)),
          "stream is_valid accepted waves_per_eu=-1");
    ds.waves_per_eu = 9;
    CHECK(rocke_direct_depthwise_dgrad_stream_validate(&ds, reason, sizeof(reason)) != ROCKE_OK,
          "stream validate accepted waves_per_eu=9");
    CHECK(
        strstr(reason, "1..8") != NULL, "waves_per_eu=9 validate reason missing 1..8: %s", reason);
    CHECK(!rocke_direct_depthwise_dgrad_stream_is_valid_spec(&ds, "gfx950", reason, sizeof(reason)),
          "stream is_valid accepted waves_per_eu=9");
    CHECK(
        strstr(reason, "1..8") != NULL, "waves_per_eu=9 is_valid reason missing 1..8: %s", reason);
    ds.waves_per_eu = 8;
    CHECK(rocke_direct_depthwise_dgrad_stream_validate(&ds, reason, sizeof(reason)) == ROCKE_OK,
          "stream validate refused waves_per_eu=8: %s",
          reason);
    CHECK(rocke_direct_depthwise_dgrad_stream_is_valid_spec(&ds, "gfx950", reason, sizeof(reason)),
          "stream is_valid refused waves_per_eu=8: %s",
          reason);

    /* DgradConvSpec async_dma + stage_ab_sequential rejected by C++ validator. */
    rocke_dgrad_conv_spec_t dg = rocke_dgrad_conv_spec_default();
    dg.problem = rocke_conv_problem_make(2, 16, 16, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
    dg.tile_m = 64;
    dg.tile_n = 64;
    dg.tile_k = 64;
    dg.warp_m = 2;
    dg.warp_n = 2;
    dg.warp_tile_m = 32;
    dg.warp_tile_n = 32;
    dg.warp_tile_k = 16;
    dg.pipeline = "mem";
    dg.epilogue = "default";
    dg.async_dma = true;
    dg.stage_ab_sequential = true;
    reason[0] = '\0';
    CHECK(!rocke_dgrad_conv_is_valid_spec(&dg, "gfx950", reason, sizeof(reason)),
          "dgrad is_valid accepted async_dma + stage_ab_sequential");
    CHECK(strcmp(reason, "stage_ab_sequential is not supported with async_dma") == 0,
          "dgrad async_dma + stage_ab_sequential wrong reason: %s",
          reason);
    dg.stage_ab_sequential = false;
    reason[0] = '\0';
    CHECK(!rocke_dgrad_conv_is_valid_spec(&dg, "gfx950", reason, sizeof(reason)),
          "dgrad is_valid accepted async_dma alone");
    CHECK(strstr(reason, "dgrad does not implement async_dma") != NULL,
          "dgrad async_dma-only wrong reason: %s",
          reason);
}

/* DirectDepthwiseSpatialSpec.block_h is bounded to 0..1024 (the row tile's
 * walk is a build-time i32), and the launch's grid z, N * ceil(Ho / block_h),
 * to 65535 -- in is_valid_spec and validate() alike, with Python's text
 * (test_conv_direct_grouped_backend_parity.TestDepthwiseSpatialBlockH). */
static void test_depthwise_spatial_block_h_bounds(void)
{
    char reason[ERR_CAP];
    rocke_direct_depthwise_spatial_spec_t base = rocke_direct_depthwise_spatial_spec_default();
    base.problem.N = 2;
    base.problem.H = 37; /* Ho = 37: block_h 16 leaves a partial last row tile */
    base.problem.W = 16;
    base.problem.groups = 8;
    base.problem.cpg = 1;
    base.problem.kpg = 1;
    base.problem.KH = 3;
    base.problem.KW = 3;
    base.problem.PAD = 1;
    base.problem.stride = 1;

    const struct
    {
        int N;
        int block_h;
        const char* want; /* NULL: valid */
    } cases[] = {
        {2, 16, NULL},
        {2, 1024, NULL},
        {2, -1, "block_h must be >= 0 (got -1)"},
        {2, 1025, "block_h must be <= 1024 (got 1025)"},
        {4096, 2, "grid Z 77824 exceeds the hardware cap of 65535"},
        {65536, 0, "grid Z 65536 exceeds the hardware cap of 65535"},
    };
    for(const auto& c : cases)
    {
        rocke_direct_depthwise_spatial_spec_t spec = base;
        spec.problem.N = c.N;
        spec.block_h = c.block_h;
        reason[0] = '\0';
        const bool ok
            = rocke_direct_depthwise_spatial_is_valid_spec(&spec, "gfx942", reason, sizeof(reason));
        if(c.want == NULL)
        {
            CHECK(ok, "spatial N=%d block_h=%d refused: %s", c.N, c.block_h, reason);
            continue;
        }
        CHECK(!ok, "spatial N=%d block_h=%d accepted", c.N, c.block_h);
        CHECK(strcmp(reason, c.want) == 0,
              "spatial N=%d block_h=%d reason: %s",
              c.N,
              c.block_h,
              reason);
        if(c.block_h < 0 || c.block_h > 1024)
        {
            reason[0] = '\0';
            CHECK(rocke_direct_depthwise_spatial_validate(&spec, reason, sizeof(reason))
                      == ROCKE_ERR_VALUE,
                  "spatial validate() accepted block_h=%d",
                  c.block_h);
            CHECK(strcmp(reason, c.want) == 0,
                  "spatial validate() block_h=%d reason: %s",
                  c.block_h,
                  reason);
        }
    }
}

int main(void)
{
    test_wmma_wgrad_remaining_refusals();
    test_wmma_wgrad_empty_problems();
    test_problem_dims_refused();
    test_channel_totals_refused();
    test_spatial_row_tile_refused();
    test_wgrad_dilation_reason();
    test_wgrad_tiled_geometry();
    test_wgrad_tiled_pp_sched_and_pk16_cap();
    test_wgrad_tiled_i32_ranges();
    test_total_channels_past_i32();
    test_ceil_floor_div();
    test_problem_output_extents();
    test_fwd_wmma_scheduler_reason();
    test_dgrad_wmma_scheduler_reason();
    test_dgrad_wmma_new_refusals();
    test_py_str_repr();
    test_stream_lower_name_overflow();
    test_pad_w_below_minus_one_refused();
    test_pad_w_sentinel_reads_as_pad();
    test_stream_refuses_per_axis_padding();
    test_tiled_dgrad_name_carries_per_axis_padding();
    test_tiled_dgrad_refuses_cpl();
    test_wmma_kernels_refuse_per_axis_padding();
    test_fold_block_shape_refused();
    test_stem_wmma_kernels_refuse_per_axis_padding();
    test_toeplitz_wmma_refusals();
    test_toeplitz_dma_is_gfx950_only();
    test_dw_fwd_build_null_arch();
    test_dw_fwd_grid_z_boundary();
    test_scalar_dw_and_smallc_grid_caps();
    test_dw_dgrad_grid_z_caps();
    test_fwd_wmma_strided_view_refusals();
    test_fwd_wmma_poly_view_refusals();
    test_fwd_wmma_padded_poly_view_chunk();
    test_fwd_tapouter_tdm_split_stages();
    test_spatial_refusals();
    test_packed_block_h_refusal();
    test_nchw_fwd_refusals();
    test_nchw_fwd_name_pieces();
    test_nchw_lds_fits_is_64_bit();
    test_reg_knobs_spatial_and_stream();
    test_depthwise_spatial_block_h_bounds();
    test_wgrad_tiled_later_knob_geometry();
    if(g_failures != 0)
    {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("conv_direct_dw_dgrad_host: OK\n");
    return 0;
}
