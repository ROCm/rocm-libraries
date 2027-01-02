// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only test that the C tiled-attention entries refuse what the Python
 * builders refuse, with the Python reason text, instead of crashing:
 *
 *   - a zero or non-dividing head pair, on the gfx942/gfx950 2D and 3D lowers
 *     (the kernel names carry the GQA ratio, and the shared 2D scaffold divides
 *     by num_kv_heads) and the gfx950 fastKV register-P lower, whose spec
 *     refuses every head pair but 64/8 first, as Python's spec does;
 *   - fastKV register-P on gfx942, on its lower and its support predicate (the
 *     body is gfx950-only);
 *   - the gfx950 2D spec pairing use_staggered_iter_wait with
 *     use_early_v_schedule (the two schedules overlap);
 *   - the gfx950 2D spec laying out the KQ LDS pad while Q is staged in the
 *     single K slot (Q is written and read unpadded there);
 *   - the gfx950 2D spec setting use_fp8_mfma_qk over a bf16 KV cache, with the
 *     KQ pad otherwise laid out (the fp8 refusal comes first, as in Python);
 *   - the gfx942 3D spec with use_i64_kv_addr (its loaders have no i64 path, so a
 *     spec built that way would address a cache past 2 GiB with 32 bits);
 *   - the gfx942 3D band: in-range right bounds build, and an out-of-range one
 *     or one combined with ALiBi is refused with Python's check_right_bound text;
 *   - the gfx942 4-warp GQA spec with a right bound (16 or unbounded), on its lower
 *     and its support predicate, with Python's _4warp_right_bound_refusal text;
 *   - the gfx942 2D spec with use_i64_kv_addr where a wave's part of a K/V copy
 *     crosses a page (the pre-loop refusal), or where a conflict-free V store
 *     load call spans pages (the cfvst loader's refusal, inside the KV loop);
 *   - a sliding window at or past I32_FAR (2**30), on the gfx942 and gfx950 2D
 *     and 3D lowers and the gfx950 fastKV register-P lower (the window literal
 *     and d - sliding_window are i32), while the largest window below it still
 *     lowers on the 2D and 3D entries;
 *   - a right_bound at or past I32_FAR on the gfx950 2D and 3D lowers (q +
 *     right_bound is i32), while the largest bound below it still lowers.
 *
 * The expected texts are the Python ones: kernels.common._fmha_common
 * check_head_counts, the gfx950 spec's fast paged-KV rule, the fastKV module's
 * _NOT_GFX950 and rocke.helpers.attention_band.is_band_bound_below_i32_far. The
 * pytest twin, test_attention_tiled_cpp_entry_guards.py, compares the two
 * engines directly where the rocke_engine binding is built.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/instance_gfx942_attention_4warp_gqa.h"
#include "rocke/instance_gfx942_attention_tiled_2d.h"
#include "rocke/instance_gfx942_attention_tiled_3d.h"
#include "rocke/instance_gfx950_attention_tiled_2d.h"
#include "rocke/instance_gfx950_attention_tiled_2d_fastkv_regp.h"
#include "rocke/instance_gfx950_attention_tiled_3d.h"
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

/* A named LLVM flavor, so the lowers that must succeed need no COMGR: the
 * pre-commit hosts that run this program have no ROCm installed. */
static const rocke_llvm_flavor_t LOWERING_FLAVOR = ROCKE_LLVM_FLAVOR_LLVM20;

static const char* const NOT_POSITIVE = "num_query_heads / num_kv_heads must be > 0 (got 32, 0)";
static const char* const NOT_DIVIDING
    = "num_query_heads (32) must be divisible by num_kv_heads (6) for GQA / MQA";
static const char* const NOT_GFX950
    = "fastKV register-P is a gfx950 kernel; gfx942 is not supported";
static const char* const FAST_PAGED_KV_SHAPE
    = "use_fast_paged_kv_desc is restricted to bf16 h64kv8 HD=64 BS=32 T=64 num_warps=4";
static const char* const STAGGERED_EARLY_V
    = "use_staggered_iter_wait does not support use_early_v_schedule";
static const char* const GFX942_3D_I64
    = "gfx942 tiled 3D kernel does not support use_i64_kv_addr (paged KV cache > 2 GiB) yet";
static const char* const GFX942_2D_I64_WAVE_PAGE
    = "i64 K/V copies need a wave's part of a copy in one page";
static const char* const GFX942_2D_I64_CFVST_PAGE
    = "i64 K/V cfvst needs each V load call within one page";
static const char* const FP8_QK_NEEDS_FP8_KV
    = "use_fp8_mfma_qk requires kv_storage_dtype='fp8e4m3'";
static const char* const KQ_PAD_STAGED_Q
    = "KQ LDS pad failed - use_q_reread=False, use_q_direct_reg=False, expected one of them "
      "True (transposed 32x32 path) or use_kq_lds_pad=False (Q staged in the padded single K "
      "slot is read unpadded)";
static const char* const SCALAR_REDUCE_NOT_GFX950
    = "use_scalar_reduce is only supported on gfx950 (got arch='gfx942')";

typedef struct head_pair
{
    int num_query_heads;
    int num_kv_heads;
    const char* reason;
} head_pair_t;

static const head_pair_t BAD_PAIRS[] = {{32, 0, NOT_POSITIVE}, {32, 6, NOT_DIVIDING}};

/* A band bound (a sliding window or a right bound) and the Python reason its
 * refusal carries. */
typedef struct band_bound_refusal
{
    int value;
    const char* reason;
} band_bound_refusal_t;

static const band_bound_refusal_t FAR_WINDOWS[]
    = {{1 << 30,
        "sliding_window must be < 1073741824 (2**30): a larger bound is past every key and "
        "would overflow the i32 band arithmetic; use 0 for no window, got 1073741824"},
       {2147483647,
        "sliding_window must be < 1073741824 (2**30): a larger bound is past every key and "
        "would overflow the i32 band arithmetic; use 0 for no window, got 2147483647"}};

static const band_bound_refusal_t FAR_RIGHT_BOUNDS[]
    = {{1 << 30,
        "right_bound must be < 1073741824 (2**30): a larger bound is past every key and "
        "would overflow the i32 band arithmetic; use -1 for unbounded, got 1073741824"},
       {2147483647,
        "right_bound must be < 1073741824 (2**30): a larger bound is past every key and "
        "would overflow the i32 band arithmetic; use -1 for unbounded, got 2147483647"}};

/* Fails unless the call was refused (non-OK, no output) with `reason` in its
 * diagnostic. Frees any output it was handed. */
static int expect_refused(
    const char* what, rocke_status_t st, char* ll, const char* err, const char* reason)
{
    const bool refused = st != ROCKE_OK && ll == NULL;
    const bool says_why = strstr(err, reason) != NULL;
    free(ll);
    if(refused && says_why)
    {
        printf("%-40s refused: %s\n", what, err);
        return 0;
    }
    fprintf(stderr,
            "%-40s expected a refusal with \"%s\", got status=%d ll=%s err=\"%s\"\n",
            what,
            reason,
            (int)st,
            ll != NULL ? "<set>" : "NULL",
            err);
    return 1;
}

static rocke_attention_tiled_2d_spec_t spec_2d(int num_query_heads, int num_kv_heads)
{
    rocke_attention_tiled_2d_spec_t s = rocke_attention_tiled_2d_spec_default();
    s.head_size = 128;
    s.block_size = 16;
    s.num_query_heads = num_query_heads;
    s.num_kv_heads = num_kv_heads;
    s.dtype = "bf16";
    s.use_sinks = false;
    s.sliding_window = 0;
    s.has_softcap = false;
    return s;
}

/* make_fastkv_register_p_spec over the experiment's bf16 d64_b32 shape. */
static rocke_attention_tiled_2d_spec_t spec_fastkv(int num_query_heads, int num_kv_heads)
{
    rocke_attention_tiled_2d_spec_t s = spec_2d(num_query_heads, num_kv_heads);
    s.head_size = 64;
    s.block_size = 32;
    s.num_warps = 4;
    s.has_waves_per_eu = true;
    s.waves_per_eu = 2;
    s.has_tile_size = true;
    s.tile_size = 2 * s.block_size;
    s.block_m_per_warp = 32;
    s.use_fast_paged_kv_desc = true;
    s.use_mfma_32x32 = true;
    s.use_transposed_qk_32x32 = true;
    return s;
}

static rocke_unified_attention_3d_tiled_spec_t spec_3d(int num_query_heads, int num_kv_heads)
{
    rocke_unified_attention_3d_tiled_spec_t s = rocke_unified_attention_3d_tiled_spec_default();
    s.head_size = 128;
    s.block_size = 16;
    s.num_query_heads = num_query_heads;
    s.num_kv_heads = num_kv_heads;
    s.dtype = "bf16";
    s.use_sinks = false;
    s.sliding_window = 0;
    s.has_softcap = false;
    s.num_segments = 16;
    return s;
}

static int check_head_counts(void)
{
    int failures = 0;
    for(size_t i = 0; i < sizeof(BAD_PAIRS) / sizeof(BAD_PAIRS[0]); ++i)
    {
        const head_pair_t* p = &BAD_PAIRS[i];
        char what[64];
        char err[512];
        char* ll;
        rocke_status_t st;

        const rocke_attention_tiled_2d_spec_t s2 = spec_2d(p->num_query_heads, p->num_kv_heads);
        const rocke_unified_attention_3d_tiled_spec_t s3
            = spec_3d(p->num_query_heads, p->num_kv_heads);
        const rocke_attention_tiled_2d_spec_t sf = spec_fastkv(p->num_query_heads, p->num_kv_heads);

        ll = NULL;
        err[0] = '\0';
        st = rocke_gfx942_attention_tiled_2d_lower_to_llvm(
            &s2, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx942 2D %d/%d", p->num_query_heads, p->num_kv_heads);
        failures += expect_refused(what, st, ll, err, p->reason);

        ll = NULL;
        err[0] = '\0';
        st = rocke_gfx950_attention_tiled_2d_lower_to_llvm(
            &s2, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx950 2D %d/%d", p->num_query_heads, p->num_kv_heads);
        failures += expect_refused(what, st, ll, err, p->reason);

        ll = NULL;
        err[0] = '\0';
        st = rocke_build_unified_attention_3d_tiled_gfx942_lower_to_llvm(
            &s3, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx942 3D %d/%d", p->num_query_heads, p->num_kv_heads);
        failures += expect_refused(what, st, ll, err, p->reason);

        ll = NULL;
        err[0] = '\0';
        st = rocke_build_unified_attention_3d_tiled_gfx950_lower_to_llvm(
            &s3, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx950 3D %d/%d", p->num_query_heads, p->num_kv_heads);
        failures += expect_refused(what, st, ll, err, p->reason);

        ll = NULL;
        err[0] = '\0';
        st = rocke_gfx950_attention_tiled_2d_fastkv_regp_lower_to_llvm(
            &sf, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(
            what, sizeof(what), "gfx950 fastKV regp %d/%d", p->num_query_heads, p->num_kv_heads);
        failures += expect_refused(what, st, ll, err, FAST_PAGED_KV_SHAPE);
    }
    return failures;
}

static int check_fastkv_arch(void)
{
    int failures = 0;
    char err[512];
    char* ll = NULL;
    const rocke_attention_tiled_2d_spec_t s = spec_fastkv(64, 8);

    err[0] = '\0';
    const rocke_status_t st = rocke_gfx950_attention_tiled_2d_fastkv_regp_lower_to_llvm(
        &s, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_refused("gfx950 fastKV regp lower on gfx942", st, ll, err, NOT_GFX950);

    /* supports_fastkv_register_p_2d(arch="gfx942") over a shape it otherwise admits. */
    rocke_gfx950_supports_fastkv_register_p_2d_args_t a;
    memset(&a, 0, sizeof(a));
    a.head_size = 64;
    a.block_size = 32;
    a.dtype = "bf16";
    a.num_queries_per_kv = 8;
    a.num_query_heads = 64;
    a.num_kv_heads = 8;
    a.arch = "gfx942";
    err[0] = '\0';
    const bool ok = rocke_gfx950_supports_fastkv_register_p_2d(&a, err, sizeof(err));
    failures += expect_refused("gfx950 fastKV regp predicate on gfx942",
                               ok ? ROCKE_OK : ROCKE_ERR_VALUE,
                               NULL,
                               err,
                               NOT_GFX950);
    return failures;
}

/* The pytest twin's spec: bf16 transposed-32x32 with the V double buffer. */
static int check_gfx950_staggered_early_v(void)
{
    char err[512];
    char* ll = NULL;
    rocke_attention_tiled_2d_spec_t s = spec_2d(32, 32);
    s.head_size = 64;
    s.block_size = 32;
    s.use_mfma_32x32 = true;
    s.use_transposed_qk_32x32 = true;
    s.block_m_per_warp = 32;
    s.has_tile_size = true;
    s.tile_size = 64;
    s.use_v_double_buffer = true;
    s.use_staggered_iter_wait = true;
    s.use_early_v_schedule = true;

    err[0] = '\0';
    const rocke_status_t st = rocke_gfx950_attention_tiled_2d_lower_to_llvm(
        &s, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
    return expect_refused("gfx950 2D staggered wait + early-V", st, ll, err, STAGGERED_EARLY_V);
}

static int check_gfx950_kq_pad_staged_q(void)
{
    char err[512];
    char* ll = NULL;
    rocke_attention_tiled_2d_spec_t s = spec_2d(32, 32);
    s.head_size = 64;
    s.block_size = 32;
    s.use_mfma_32x32 = true;
    s.use_transposed_qk_32x32 = true;
    s.num_warps = 2;
    s.block_m_per_warp = 32;
    s.has_tile_size = true;
    s.tile_size = 64;
    s.use_k_single_buffer = true;
    s.use_kq_lds_pad = true;
    s.kq_lds_pad_halves = 8;

    err[0] = '\0';
    const rocke_status_t st = rocke_gfx950_attention_tiled_2d_lower_to_llvm(
        &s, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
    return expect_refused("gfx950 2D KQ pad + staged Q", st, ll, err, KQ_PAD_STAGED_Q);
}

static int check_gfx950_fp8_qk_without_fp8_kv(void)
{
    char err[512];
    char* ll = NULL;
    rocke_attention_tiled_2d_spec_t s = spec_2d(32, 32);
    s.head_size = 64;
    s.block_size = 32;
    s.use_mfma_32x32 = true;
    s.use_transposed_qk_32x32 = true;
    s.num_warps = 2;
    s.block_m_per_warp = 32;
    s.has_tile_size = true;
    s.tile_size = 64;
    s.use_k_single_buffer = true;
    s.use_kq_lds_pad = true;
    s.kq_lds_pad_halves = 8;
    s.use_fp8_mfma_qk = true;

    err[0] = '\0';
    const rocke_status_t st = rocke_gfx950_attention_tiled_2d_lower_to_llvm(
        &s, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
    return expect_refused("gfx950 2D fp8 QK over bf16 KV", st, ll, err, FP8_QK_NEEDS_FP8_KV);
}

static int check_gfx942_3d_i64_kv_addr(void)
{
    char err[512];
    char* ll = NULL;
    rocke_unified_attention_3d_tiled_spec_t s = spec_3d(32, 8);
    s.use_i64_kv_addr = true;

    err[0] = '\0';
    const rocke_status_t st = rocke_build_unified_attention_3d_tiled_gfx942_lower_to_llvm(
        &s, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
    return expect_refused("gfx942 3D use_i64_kv_addr", st, ll, err, GFX942_3D_I64);
}

/* The gfx942 3D band: every in-range right bound builds (bottom-right and
 * top-left, with and without a window); an out-of-range one, or one combined
 * with ALiBi, is refused with Python's check_right_bound message. */
static int check_gfx942_3d_right_bound(void)
{
    static const struct
    {
        bool causal_top_left;
        int right_bound;
        int sliding_window;
    } builds[] = {{false, 5, 0}, {true, -1, 0}, {false, -1, 64}, {true, 3, 64}};
    int failures = 0;
    for(size_t i = 0; i < sizeof(builds) / sizeof(builds[0]); ++i)
    {
        char err[512];
        char* ll = NULL;
        rocke_unified_attention_3d_tiled_spec_t s = spec_3d(32, 8);
        s.causal_top_left = builds[i].causal_top_left;
        s.right_bound = builds[i].right_bound;
        s.sliding_window = builds[i].sliding_window;
        err[0] = '\0';
        const rocke_status_t st = rocke_build_unified_attention_3d_tiled_gfx942_lower_to_llvm(
            &s, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
        if(st != ROCKE_OK || ll == NULL)
        {
            fprintf(stderr,
                    "gfx942 3D right_bound=%d top_left=%d sw=%d did not build: %s\n",
                    builds[i].right_bound,
                    (int)builds[i].causal_top_left,
                    builds[i].sliding_window,
                    err);
            ++failures;
        }
        free(ll);
    }

    static const struct
    {
        int right_bound;
        bool use_alibi;
        const char* reason;
    } refusals[] = {
        {-2, false, "right_bound must be >= -1 (-1 = unbounded), got -2"},
        {5, true, "right_bound != 0 is incompatible with use_alibi / use_qq_bias"},
    };
    for(size_t i = 0; i < sizeof(refusals) / sizeof(refusals[0]); ++i)
    {
        char err[512];
        char what[64];
        char* ll = NULL;
        rocke_unified_attention_3d_tiled_spec_t s = spec_3d(32, 8);
        s.right_bound = refusals[i].right_bound;
        s.use_alibi = refusals[i].use_alibi;
        err[0] = '\0';
        const rocke_status_t st = rocke_build_unified_attention_3d_tiled_gfx942_lower_to_llvm(
            &s, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx942 3D right_bound=%d", refusals[i].right_bound);
        failures += expect_refused(what, st, ll, err, refusals[i].reason);
    }
    return failures;
}

/* The gfx942 4-warp GQA bodies are causal on the right: a lookahead or an
 * unbounded right side is refused by the builder and by its supports predicate,
 * with Python's _4warp_right_bound_refusal text, instead of building the causal
 * body under an _rb name. */
static int check_gfx942_4warp_right_bound(void)
{
    static const int bounds[] = {16, -1};
    int failures = 0;
    for(size_t i = 0; i < sizeof(bounds) / sizeof(bounds[0]); ++i)
    {
        char want[160];
        char what[64];
        char err[512];
        char* ll = NULL;
        rocke_attention_tiled_2d_spec_t s = spec_2d(16, 2);
        s.head_size = 256;
        s.num_warps = 1;
        s.block_m_per_warp = 32;
        s.has_waves_per_eu = true;
        s.waves_per_eu = 2;
        s.has_tile_size = true;
        s.tile_size = 32;
        s.right_bound = bounds[i];
        snprintf(want,
                 sizeof(want),
                 "NOT_YET_IMPLEMENTED: the gfx942 4-warp GQA body is causal-only: "
                 "right_bound != 0 (got %d) is not supported (AICK-4754)",
                 bounds[i]);
        err[0] = '\0';
        const rocke_status_t st = rocke_gfx942_attention_4warp_gqa_lower_to_llvm(
            &s, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx942 4-warp right_bound=%d", bounds[i]);
        failures += expect_refused(what, st, ll, err, want);

        char reason[512] = "";
        if(rocke_gfx942_attention_4warp_gqa_supports_spec(&s, "gfx942", reason, sizeof(reason))
           || strcmp(reason, want) != 0)
        {
            fprintf(
                stderr, "%s supports_spec: not refused with %s (reason: %s)\n", what, want, reason);
            ++failures;
        }
        else
        {
            printf("%-40s supports refused\n", what);
        }
    }
    return failures;
}

/* The two gfx942 2D i64 page refusals, with the specs the pytest twin uses. */
static int check_gfx942_2d_i64_pages(void)
{
    int failures = 0;
    char err[512];
    char* ll = NULL;

    /* D96 rows in 2-token pages: a wave's 128-half copy part crosses a page. */
    rocke_attention_tiled_2d_spec_t s = spec_2d(32, 8);
    s.head_size = 96;
    s.block_size = 2;
    s.num_warps = 1;
    s.has_tile_size = true;
    s.tile_size = 16;
    s.use_i64_kv_addr = true;
    err[0] = '\0';
    rocke_status_t st = rocke_gfx942_attention_tiled_2d_lower_to_llvm(
        &s, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_refused(
        "gfx942 2D i64 wave part across pages", st, ll, err, GFX942_2D_I64_WAVE_PAGE);

    /* 8-token pages: the pre-loop accepts the spec and the cfvst loader
     * refuses its 16-token load calls. */
    s = spec_2d(32, 8);
    s.head_size = 64;
    s.block_size = 8;
    s.num_warps = 4;
    s.block_m_per_warp = 32;
    s.has_tile_size = true;
    s.tile_size = 64;
    s.use_mfma_32x32x8 = true;
    s.use_transposed_qk_32x32 = true;
    s.use_conflict_free_v_store = true;
    s.use_i64_kv_addr = true;
    ll = NULL;
    err[0] = '\0';
    st = rocke_gfx942_attention_tiled_2d_lower_to_llvm(
        &s, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_refused(
        "gfx942 2D i64 cfvst call across pages", st, ll, err, GFX942_2D_I64_CFVST_PAGE);
    return failures;
}

/* Fails unless the call lowered (OK, output set). Frees the output. */
static int expect_lowered(const char* what, rocke_status_t st, char* ll, const char* err)
{
    const bool lowered = st == ROCKE_OK && ll != NULL;
    free(ll);
    if(lowered)
    {
        printf("%-40s lowered\n", what);
        return 0;
    }
    fprintf(stderr, "%-40s expected to lower, got status=%d err=\"%s\"\n", what, (int)st, err);
    return 1;
}

static int check_window_cap(void)
{
    int failures = 0;
    char what[64];
    char err[512];
    char* ll;
    rocke_status_t st;
    for(size_t i = 0; i < sizeof(FAR_WINDOWS) / sizeof(FAR_WINDOWS[0]); ++i)
    {
        const band_bound_refusal_t* w = &FAR_WINDOWS[i];
        rocke_attention_tiled_2d_spec_t s2 = spec_2d(32, 8);
        rocke_unified_attention_3d_tiled_spec_t s3 = spec_3d(32, 8);
        rocke_attention_tiled_2d_spec_t sf = spec_fastkv(64, 8);
        s2.sliding_window = w->value;
        s3.sliding_window = w->value;
        sf.sliding_window = w->value;

        ll = NULL;
        err[0] = '\0';
        st = rocke_gfx942_attention_tiled_2d_lower_to_llvm(
            &s2, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx942 2D window %d", w->value);
        failures += expect_refused(what, st, ll, err, w->reason);

        ll = NULL;
        err[0] = '\0';
        st = rocke_build_unified_attention_3d_tiled_gfx942_lower_to_llvm(
            &s3, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx942 3D window %d", w->value);
        failures += expect_refused(what, st, ll, err, w->reason);

        ll = NULL;
        err[0] = '\0';
        st = rocke_gfx950_attention_tiled_2d_lower_to_llvm(
            &s2, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx950 2D window %d", w->value);
        failures += expect_refused(what, st, ll, err, w->reason);

        ll = NULL;
        err[0] = '\0';
        st = rocke_build_unified_attention_3d_tiled_gfx950_lower_to_llvm(
            &s3, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx950 3D window %d", w->value);
        failures += expect_refused(what, st, ll, err, w->reason);

        ll = NULL;
        err[0] = '\0';
        st = rocke_gfx950_attention_tiled_2d_fastkv_regp_lower_to_llvm(
            &sf, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx950 fastKV regp window %d", w->value);
        failures += expect_refused(what, st, ll, err, w->reason);
    }

    /* The largest window below the cap is a window like any other. */
    rocke_attention_tiled_2d_spec_t s2 = spec_2d(32, 8);
    rocke_unified_attention_3d_tiled_spec_t s3 = spec_3d(32, 8);
    s2.sliding_window = (1 << 30) - 1;
    s3.sliding_window = (1 << 30) - 1;
    ll = NULL;
    err[0] = '\0';
    st = rocke_gfx942_attention_tiled_2d_lower_to_llvm(
        &s2, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_lowered("gfx942 2D window 2**30 - 1", st, ll, err);
    ll = NULL;
    err[0] = '\0';
    st = rocke_build_unified_attention_3d_tiled_gfx942_lower_to_llvm(
        &s3, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_lowered("gfx942 3D window 2**30 - 1", st, ll, err);
    ll = NULL;
    err[0] = '\0';
    st = rocke_gfx950_attention_tiled_2d_lower_to_llvm(
        &s2, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_lowered("gfx950 2D window 2**30 - 1", st, ll, err);
    ll = NULL;
    err[0] = '\0';
    st = rocke_build_unified_attention_3d_tiled_gfx950_lower_to_llvm(
        &s3, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_lowered("gfx950 3D window 2**30 - 1", st, ll, err);
    return failures;
}

static int check_right_bound_cap(void)
{
    int failures = 0;
    char what[64];
    char err[512];
    char* ll;
    rocke_status_t st;
    for(size_t i = 0; i < sizeof(FAR_RIGHT_BOUNDS) / sizeof(FAR_RIGHT_BOUNDS[0]); ++i)
    {
        const band_bound_refusal_t* r = &FAR_RIGHT_BOUNDS[i];
        rocke_attention_tiled_2d_spec_t s2 = spec_2d(32, 8);
        rocke_unified_attention_3d_tiled_spec_t s3 = spec_3d(32, 8);
        s2.right_bound = r->value;
        s3.right_bound = r->value;

        ll = NULL;
        err[0] = '\0';
        st = rocke_gfx950_attention_tiled_2d_lower_to_llvm(
            &s2, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx950 2D right_bound %d", r->value);
        failures += expect_refused(what, st, ll, err, r->reason);

        ll = NULL;
        err[0] = '\0';
        st = rocke_build_unified_attention_3d_tiled_gfx950_lower_to_llvm(
            &s3, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx950 3D right_bound %d", r->value);
        failures += expect_refused(what, st, ll, err, r->reason);

        ll = NULL;
        err[0] = '\0';
        st = rocke_gfx942_attention_tiled_2d_lower_to_llvm(
            &s2, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx942 2D right_bound %d", r->value);
        failures += expect_refused(what, st, ll, err, r->reason);

        ll = NULL;
        err[0] = '\0';
        st = rocke_build_unified_attention_3d_tiled_gfx942_lower_to_llvm(
            &s3, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
        snprintf(what, sizeof(what), "gfx942 3D right_bound %d", r->value);
        failures += expect_refused(what, st, ll, err, r->reason);
    }

    /* The largest bound below the cap is a right bound like any other. */
    rocke_attention_tiled_2d_spec_t s2 = spec_2d(32, 8);
    rocke_unified_attention_3d_tiled_spec_t s3 = spec_3d(32, 8);
    s2.right_bound = (1 << 30) - 1;
    s3.right_bound = (1 << 30) - 1;
    ll = NULL;
    err[0] = '\0';
    st = rocke_gfx950_attention_tiled_2d_lower_to_llvm(
        &s2, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_lowered("gfx950 2D right_bound 2**30 - 1", st, ll, err);
    ll = NULL;
    err[0] = '\0';
    st = rocke_build_unified_attention_3d_tiled_gfx950_lower_to_llvm(
        &s3, "gfx950", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_lowered("gfx950 3D right_bound 2**30 - 1", st, ll, err);
    ll = NULL;
    err[0] = '\0';
    st = rocke_gfx942_attention_tiled_2d_lower_to_llvm(
        &s2, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_lowered("gfx942 2D right_bound 2**30 - 1", st, ll, err);
    ll = NULL;
    err[0] = '\0';
    st = rocke_build_unified_attention_3d_tiled_gfx942_lower_to_llvm(
        &s3, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_lowered("gfx942 3D right_bound 2**30 - 1", st, ll, err);
    return failures;
}

static rocke_unified_attention_reduce_tiled_spec_t spec_3d_reduce_scalar(void)
{
    rocke_unified_attention_reduce_tiled_spec_t s
        = rocke_unified_attention_reduce_tiled_spec_default();
    s.head_size = 128;
    s.num_query_heads = 32;
    s.num_kv_heads = 8;
    s.dtype = "bf16";
    s.num_segments = 16;
    s.use_scalar_reduce = true;
    return s;
}

static int check_scalar_reduce_arch(void)
{
    int failures = 0;
    char err[512];
    char* ll = NULL;
    const rocke_unified_attention_reduce_tiled_spec_t s = spec_3d_reduce_scalar();

    err[0] = '\0';
    rocke_status_t st = rocke_build_unified_attention_reduce_tiled_gfx950_lower_to_llvm(
        &s, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_refused(
        "gfx950 3D reduce lower on gfx942", st, ll, err, SCALAR_REDUCE_NOT_GFX950);

    {
        rocke_ir_builder_t b;
        rocke_ir_builder_init(&b, "attention_tiled_3d_reduce");
        rocke_kernel_def_t* k = rocke_build_unified_attention_reduce_tiled_gfx950(&b, &s, "gfx942");
        failures += expect_refused("gfx950 3D reduce build on gfx942",
                                   k == NULL ? rocke_ir_builder_status(&b) : ROCKE_OK,
                                   NULL,
                                   rocke_ir_builder_error(&b),
                                   SCALAR_REDUCE_NOT_GFX950);
        rocke_ir_builder_free(&b);
    }

    err[0] = '\0';
    st = rocke_build_unified_attention_reduce_tiled_gfx942_lower_to_llvm(
        &s, "gfx942", LOWERING_FLAVOR, &ll, err, sizeof(err));
    failures += expect_refused(
        "gfx942 3D reduce lower on gfx942", st, ll, err, SCALAR_REDUCE_NOT_GFX950);

    {
        rocke_ir_builder_t b;
        rocke_ir_builder_init(&b, "attention_tiled_3d_reduce");
        rocke_kernel_def_t* k = rocke_build_unified_attention_reduce_tiled_gfx942(&b, &s, "gfx942");
        failures += expect_refused("gfx942 3D reduce build on gfx942",
                                   k == NULL ? rocke_ir_builder_status(&b) : ROCKE_OK,
                                   NULL,
                                   rocke_ir_builder_error(&b),
                                   SCALAR_REDUCE_NOT_GFX950);
        rocke_ir_builder_free(&b);
    }

    return failures;
}

int main(void)
{
    const int failures = check_head_counts() + check_fastkv_arch()
                         + check_gfx950_staggered_early_v() + check_gfx950_kq_pad_staged_q()
                         + check_gfx950_fp8_qk_without_fp8_kv() + check_gfx942_3d_i64_kv_addr()
                         + check_gfx942_3d_right_bound() + check_gfx942_4warp_right_bound()
                         + check_gfx942_2d_i64_pages() + check_scalar_reduce_arch()
                         + check_window_cap() + check_right_bound_cap();
    if(failures != 0)
    {
        fprintf(stderr, "%d TILED ATTENTION ENTRY GUARD CHECK(S) FAILED\n", failures);
        return 1;
    }
    printf("ALL TILED ATTENTION ENTRY GUARDS REFUSED WITH THE PYTHON REASON\n");
    return 0;
}
