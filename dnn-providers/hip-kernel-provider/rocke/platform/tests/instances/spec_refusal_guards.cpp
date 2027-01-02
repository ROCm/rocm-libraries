// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only check of spec refusals in the C++ engine, with their reason
 * strings, so they are under CI without the pybind rocke_engine:
 *
 *  - pooling refuses bf16: its output store goes through store_tile, which has
 *    a buffer store for f16 only;
 *  - multi-D GEMM refuses a D dtype other than the C dtype: the epilogue
 *    combines each D with the C tile in C's element type;
 *  - MatMulNBits refuses its optimized body off gfx1201, whose WMMA layout
 *    that body is written for;
 *  - the range check of a left or right band bound where -1 means unbounded
 *    refuses one below -1 or at or past I32_FAR (2**30), alone and as the
 *    right side of the unified band check;
 *  - the FMHA common spec refuses a sliding window at or past I32_FAR in every
 *    mask mode: its masks only compare a distance with the window, so there the
 *    cap keeps the window rule of the other attention specs (the scalar
 *    unified problem's band rules are in attention_unified_problem_test.cpp);
 *  - the dense backward spec, and the dQ spec through it, refuse a negative
 *    window, a window at or past I32_FAR and a window bound outside
 *    [-1, I32_FAR): a window counts keys, and the backward band adds every
 *    bound to a row or key position in i32.
 *
 * Each reason is the one the Python is_valid_spec or __post_init__ gives for
 * the same spec (tests/instances/test_pooling_numeric.py,
 * test_gemm_multi_d_numeric.py, test_matmul_nbits_numeric.py,
 * tests/instances/test_attention_band_ir.py and the library's
 * test_attention_tiled_cpp_entry_guards.py and test_attention_dense_bwd.py
 * check those). The byte-identity gate compares what both engines build and
 * flags a config one engine builds and the other refuses, but it compares the
 * refusal text of these specs only where an emitter pair pins it (its
 * _EXPECTED_REJECTIONS; it compares every refusal's text only for the
 * families in its REFUSAL_COMPARED_FAMILIES, and none of these specs' families
 * is one), and it cannot see a spec no emitter config reaches: this program
 * covers both.
 */
#include <stdio.h>
#include <string.h>

#include <initializer_list>

#include "rocke/arena.h"
#include "rocke/helper_rocke.helpers.attention_band.h"
#include "rocke/helper_rocke.instances.common._fmha_common.h"
#include "rocke/helper_rocke.instances.common.attention_mask_type.h"
#include "rocke/helper_rocke.instances.common.gemm_multi_d.h"
#include "rocke/instance_attention_dense_bwd_dq.h"
#include "rocke/instance_attention_dense_bwd_spec.h"
#include "rocke/instance_matmul_nbits.h"
#include "rocke/instance_pooling.h"

namespace
{

int g_failures = 0;

void expect(const char* label, bool ok, const char* reason, bool want_ok, const char* want_reason)
{
    if(ok != want_ok || strcmp(reason, want_reason) != 0)
    {
        fprintf(stderr,
                "FAIL %s: got (%s, \"%s\"), want (%s, \"%s\")\n",
                label,
                ok ? "true" : "false",
                reason,
                want_ok ? "true" : "false",
                want_reason);
        ++g_failures;
    }
}

rocke_pooling2d_spec_t pooling_spec(const char* dtype)
{
    rocke_pooling2d_spec_t spec = rocke_pooling2d_spec_default();
    spec.problem.N = 1;
    spec.problem.H = 4;
    spec.problem.W = 4;
    spec.problem.C = 4;
    spec.problem.Y = 2;
    spec.problem.X = 2;
    spec.problem.sH = 2;
    spec.problem.sW = 2;
    spec.block_size = 64;
    spec.dtype = dtype;
    return spec;
}

rocke_gemm_multi_d_spec_t multi_d_spec(const char* c_dtype, const char* d_dtype)
{
    rocke_gemm_multi_d_spec_t spec = rocke_gemm_multi_d_spec_default();
    spec.base.trait.epilogue = "cshuffle";
    spec.base.data.dtype_a = c_dtype;
    spec.base.data.dtype_b = c_dtype;
    spec.base.data.dtype_c = c_dtype;
    spec.d_operands[0].param_name = "D0";
    spec.d_operands[0].op_is_mul = false;
    spec.num_d_operands = 1;
    spec.d_dtype = d_dtype;
    return spec;
}

/* A window at or past I32_FAR and the reason the Python band-bound check
 * (rocke.helpers.attention_band) gives for it. */
struct far_window
{
    int window;
    const char* reason;
};

const far_window FAR_WINDOWS[]
    = {{ROCKE_ATTENTION_I32_FAR,
        "sliding_window must be < 1073741824 (2**30): a larger bound is past every key and "
        "would overflow the i32 band arithmetic; use 0 for no window, got 1073741824"},
       {2147483647,
        "sliding_window must be < 1073741824 (2**30): a larger bound is past every key and "
        "would overflow the i32 band arithmetic; use 0 for no window, got 2147483647"}};

const int LARGEST_KEPT_WINDOW = ROCKE_ATTENTION_I32_FAR - 1;

/* A left or right band bound where -1 means unbounded, and the reason the
 * Python is_left_or_right_bound_in_range gives for it ("" when in range). */
struct left_or_right_bound
{
    int value;
    const char* reason;
};

/* The reason for a right bound of -2, below -1 and so not a bound. */
const char* const RIGHT_BOUND_MINUS_TWO_REASON
    = "right_bound must be >= -1 (-1 = unbounded), got -2";

const left_or_right_bound RIGHT_BOUNDS[]
    = {{-1, ""},
       {0, ""},
       {ROCKE_ATTENTION_I32_FAR - 1, ""},
       {-2, RIGHT_BOUND_MINUS_TWO_REASON},
       {-100, "right_bound must be >= -1 (-1 = unbounded), got -100"},
       {ROCKE_ATTENTION_I32_FAR,
        "right_bound must be < 1073741824 (2**30): a larger bound is past every key and "
        "would overflow the i32 band arithmetic; use -1 for unbounded, got 1073741824"},
       {2147483647,
        "right_bound must be < 1073741824 (2**30): a larger bound is past every key and "
        "would overflow the i32 band arithmetic; use -1 for unbounded, got 2147483647"}};

/* rocke_is_left_or_right_bound_in_range and, over it, the right side of
 * rocke_is_unified_band_in_range, with Python's reasons; the unified check
 * reports the right bound before the window, as Python does. */
void check_left_or_right_bound_range()
{
    char reason[512];
    char label[96];
    for(const left_or_right_bound& bound : RIGHT_BOUNDS)
    {
        const bool want_ok = bound.reason[0] == '\0';
        reason[0] = '\0';
        bool ok = rocke_is_left_or_right_bound_in_range(
            "right_bound", bound.value, reason, sizeof reason);
        snprintf(label, sizeof label, "left or right bound %d", bound.value);
        expect(label, ok, reason, want_ok, bound.reason);

        reason[0] = '\0';
        ok = rocke_is_unified_band_in_range(0, bound.value, reason, sizeof reason);
        snprintf(label, sizeof label, "unified band right_bound %d", bound.value);
        expect(label, ok, reason, want_ok, bound.reason);
    }
    /* The window is checked only once the right bound passes. */
    reason[0] = '\0';
    bool ok = rocke_is_unified_band_in_range(FAR_WINDOWS[0].window, -2, reason, sizeof reason);
    expect(
        "unified band, both bounds out of range", ok, reason, false, RIGHT_BOUND_MINUS_TWO_REASON);
    reason[0] = '\0';
    ok = rocke_is_unified_band_in_range(FAR_WINDOWS[0].window, -1, reason, sizeof reason);
    expect("unified band, far window", ok, reason, false, FAR_WINDOWS[0].reason);
}

void check_fmha_common_window_cap()
{
    rocke_arena_t arena;
    if(rocke_arena_init(&arena, 4096) != 0)
    {
        fprintf(stderr, "FAIL FMHA common window cap: arena init\n");
        ++g_failures;
        return;
    }
    /* Every FMHA mask mode, from the enum's first enumerator to the last one
     * rocke_fmha_mask_mode_name() names (it names none past the last, and a
     * new mode must join it): the window cap holds in each, not only in the
     * sliding-window mode, whose mask reads the window. */
    for(int mode = ROCKE_FMHA_MASK_NONE;
        rocke_fmha_mask_mode_name(static_cast<rocke_fmha_mask_mode_t>(mode)) != NULL;
        ++mode)
    {
        const rocke_fmha_mask_mode_t mask_mode = static_cast<rocke_fmha_mask_mode_t>(mode);
        const char* mode_name = rocke_fmha_mask_mode_name(mask_mode);
        rocke_fmha_common_spec_t common
            = rocke_fmha_common_spec_default(rocke_fmha_shape_default(64, 8, 2));
        common.mask_mode = mask_mode;
        char label[96];
        const char* why = NULL;
        for(int kept_window : {1, LARGEST_KEPT_WINDOW})
        {
            snprintf(label, sizeof label, "FMHA common %s window %d", mode_name, kept_window);
            common.sliding_window = kept_window;
            why = NULL;
            const bool kept = rocke_fmha_validate_common_spec(&arena, &common, &why);
            expect(label, kept, why != NULL ? why : "", true, "ok");
        }
        for(const far_window& far : FAR_WINDOWS)
        {
            snprintf(label, sizeof label, "FMHA common %s window %d", mode_name, far.window);
            common.sliding_window = far.window;
            why = NULL;
            const bool ok = rocke_fmha_validate_common_spec(&arena, &common, &why);
            expect(label, ok, why != NULL ? why : "", false, far.reason);
        }
    }
    rocke_arena_destroy(&arena);
}

/* A band field of the dense backward spec set to `value`, and the reason
 * Python's AttentionDenseBwdSpec gives for it ("" when the spec is valid). */
struct dense_bwd_band_field
{
    const char* field;
    int value;
    const char* reason;
};

const dense_bwd_band_field DENSE_BWD_BAND_FIELDS[]
    = {{"sliding_window", -1, "sliding_window=-1 must be an int >= 0"},
       {"sliding_window", LARGEST_KEPT_WINDOW, ""},
       {"sliding_window", FAR_WINDOWS[0].window, FAR_WINDOWS[0].reason},
       {"sliding_window", FAR_WINDOWS[1].window, FAR_WINDOWS[1].reason},
       {"window_left", ROCKE_ATTENTION_I32_FAR - 1, ""},
       {"window_left", -2, "window_left must be >= -1 (-1 = unbounded), got -2"},
       {"window_left",
        ROCKE_ATTENTION_I32_FAR,
        "window_left must be < 1073741824 (2**30): a larger bound is past every key and "
        "would overflow the i32 band arithmetic; use -1 for unbounded, got 1073741824"},
       {"window_left",
        2147483647,
        "window_left must be < 1073741824 (2**30): a larger bound is past every key and "
        "would overflow the i32 band arithmetic; use -1 for unbounded, got 2147483647"},
       {"window_right", ROCKE_ATTENTION_I32_FAR - 1, ""},
       {"window_right", -2, "window_right must be >= -1 (-1 = unbounded), got -2"},
       {"window_right",
        ROCKE_ATTENTION_I32_FAR,
        "window_right must be < 1073741824 (2**30): a larger bound is past every key and "
        "would overflow the i32 band arithmetic; use -1 for unbounded, got 1073741824"},
       {"window_right",
        2147483647,
        "window_right must be < 1073741824 (2**30): a larger bound is past every key and "
        "would overflow the i32 band arithmetic; use -1 for unbounded, got 2147483647"}};

/* The problem fields both dense backward specs require, and `band` set: a
 * window needs causal=True, an explicit bound causal=False. */
template <class DenseBwdSpec>
void set_dense_bwd_problem_and_band(DenseBwdSpec& spec, const dense_bwd_band_field& band)
{
    spec.seqlen_q = 256;
    spec.seqlen_kv = 256;
    spec.num_query_heads = 8;
    spec.num_kv_heads = 2;
    spec.head_size = 128;
    spec.causal = strcmp(band.field, "sliding_window") == 0;
    if(spec.causal)
        spec.sliding_window = band.value;
    else if(strcmp(band.field, "window_left") == 0)
        spec.window_left = band.value;
    else
        spec.window_right = band.value;
}

/* A refusal of the dense backward specs is a value error: the status a
 * caller reads as "this spec cannot be built" rather than a failure. */
void expect_value_error_status(const char* label, rocke_status_t st)
{
    if(st != ROCKE_ERR_VALUE)
    {
        fprintf(stderr, "FAIL %s: status %d, expected ROCKE_ERR_VALUE\n", label, (int)st);
        ++g_failures;
    }
}

/* The dense backward spec, and the dQ spec through the dense spec of its
 * problem, refuse a negative window, a window at or past I32_FAR and a window
 * bound outside [-1, I32_FAR) with Python's reasons and a value error, and
 * take the largest of each. */
void check_dense_bwd_band_range()
{
    char label[96];
    for(const dense_bwd_band_field& band : DENSE_BWD_BAND_FIELDS)
    {
        const bool want_ok = band.reason[0] == '\0';

        rocke_attn_bwd_dense_spec_t dense = rocke_attn_bwd_dense_spec_default("gfx950");
        set_dense_bwd_problem_and_band(dense, band);
        rocke_attn_bwd_err_t err{};
        rocke_status_t st = rocke_attn_bwd_dense_spec_init(&dense, &err);
        snprintf(label, sizeof label, "dense backward %s %d", band.field, band.value);
        expect(label, st == ROCKE_OK, st == ROCKE_OK ? "" : err.msg, want_ok, band.reason);
        if(!want_ok)
            expect_value_error_status(label, st);

        rocke_attn_bwd_dense_dq_spec_t dq = rocke_attn_bwd_dense_dq_spec_default();
        set_dense_bwd_problem_and_band(dq, band);
        err = rocke_attn_bwd_err_t{};
        st = rocke_attn_bwd_dense_dq_spec_init(&dq, &err);
        snprintf(label, sizeof label, "dense backward dQ %s %d", band.field, band.value);
        expect(label, st == ROCKE_OK, st == ROCKE_OK ? "" : err.msg, want_ok, band.reason);
        if(!want_ok)
            expect_value_error_status(label, st);
    }
}

} // namespace

int main()
{
    char reason[256];

    rocke_pooling2d_spec_t f16 = pooling_spec("f16");
    bool ok = rocke_pooling2d_is_valid_spec(&f16, "gfx942", reason, sizeof(reason));
    expect("pooling f16", ok, reason, true, "ok");

    rocke_pooling2d_spec_t bf16 = pooling_spec("bf16");
    ok = rocke_pooling2d_is_valid_spec(&bf16, "gfx942", reason, sizeof(reason));
    expect("pooling bf16",
           ok,
           reason,
           false,
           "bf16 output is not supported (the store is f16 only); use f16");

    rocke_gemm_multi_d_spec_t mixed = multi_d_spec("fp16", "bf16");
    ok = rocke_gemm_multi_d_is_valid_spec(&mixed, "gfx942", reason, sizeof(reason));
    expect("multi-D fp16 C, bf16 D",
           ok,
           reason,
           false,
           "d_dtype 'bf16' must be the C dtype 'fp16': each D combines with C in C's type");

    rocke_gemm_multi_d_spec_t reversed = multi_d_spec("bf16", "fp16");
    ok = rocke_gemm_multi_d_is_valid_spec(&reversed, "gfx942", reason, sizeof(reason));
    expect("multi-D bf16 C, fp16 D",
           ok,
           reason,
           false,
           "d_dtype 'fp16' must be the C dtype 'bf16': each D combines with C in C's type");

    // An alias of the C dtype is the same type, so the dtype rule passes it on
    // to the remaining checks.
    rocke_gemm_multi_d_spec_t alias = multi_d_spec("fp16", "f16");
    ok = rocke_gemm_multi_d_is_valid_spec(&alias, "gfx942", reason, sizeof(reason));
    if(strstr(reason, "must be the C dtype") != NULL)
    {
        fprintf(stderr, "FAIL multi-D alias: refused as a dtype mismatch: %s\n", reason);
        ++g_failures;
    }

    rocke_matmul_nbits_spec_t nbits = rocke_matmul_nbits_spec_default();
    nbits.N = 4096;
    nbits.K = 4096;
    nbits.tile = (rocke_gemm_tile_spec_t){.tile_m = 64,
                                          .tile_n = 128,
                                          .tile_k = 32,
                                          .warp_m = 2,
                                          .warp_n = 2,
                                          .warp_k = 1,
                                          .warp_tile_m = 16,
                                          .warp_tile_n = 16,
                                          .warp_tile_k = 16};
    nbits.group_size = 32;
    nbits.scale_dtype = "fp16";
    nbits.family = "large_n";
    nbits.optimized = true;
    rocke_matmul_nbits_spec_finalize(&nbits);
    ok = rocke_matmul_nbits_is_valid_spec(&nbits, "gfx1201", reason, sizeof(reason));
    expect("MatMulNBits optimized on gfx1201", ok, reason, true, "ok");
    ok = rocke_matmul_nbits_is_valid_spec(&nbits, "gfx1151", reason, sizeof(reason));
    expect("MatMulNBits optimized on gfx1151",
           ok,
           reason,
           false,
           "optimized=True is built for gfx1201 only; got gfx1151");

    check_left_or_right_bound_range();
    check_fmha_common_window_cap();
    check_dense_bwd_band_range();

    if(g_failures != 0)
    {
        fprintf(stderr, "%d case(s) failed\n", g_failures);
        return 1;
    }
    printf("spec refusal guards: all cases passed\n");
    return 0;
}
