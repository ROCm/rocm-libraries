// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only spec-validation test for the gfx942 tiled attention builders. C
 * mirror of the gfx942 attention_tiled_2d / attention_tiled_3d __post_init__
 * guards and supports_tiled_2d, so the two engines agree on which specs they
 * ACCEPT (the byte-identity gate only compares the IR of specs both engines
 * already accept, so an acceptance divergence is invisible to it).
 *
 * Pinned here:
 *   1. the 2D spec validator runs on the build path (a pre-existing guard
 *      rejects through lower_to_llvm), while known-good specs still build;
 *   2. the register_pv, tile_size, fast_paged_kv_desc and mask_limit guards
 *      reject with ROCKE_ERR_VALUE;
 *   3. supports_tiled_2d rejects num_warps / block_m_per_warp outside the
 *      MFMA distribution's range;
 *   4. the 3D segment builder rejects num_segments < 1 (ROCKE_ERR_VALUE) and
 *      paged use_i64_kv_addr (ROCKE_ERR_NOTIMPL);
 *   5. the 2D validator's gfx950-only-knob and fp8 K/V rejects carry Python's
 *      exact text, the knob list untruncated and in Python's order;
 *   6. one message per band shape, HBM-direct + use_i64_kv_addr rejected,
 *      and use_k_hbm_direct refused (ROCKE_ERR_NOTIMPL) while V from HBM builds;
 *   7. a block_size of zero or below is rejected before anything divides by it;
 *   8. V from HBM with the fast paged-KV descriptor is refused with Python's
 *      text instead of reaching a descriptor the fast path never builds;
 *   9. the boundary-tile select refuses a keep callback that leaves a slot empty
 *      (ROCKE_ERR_VALUE) and builds with a full one.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/error.hpp"
#include "rocke/helper_rocke.instances.common.attention_tiled_2d_boundary_tile.h"
#include "rocke/instance_gfx942_attention_tiled_2d.h"
#include "rocke/instance_gfx942_attention_tiled_3d.h"
#include "rocke/lower_llvm.h"

static int g_failures = 0;

static void fail(const char* what, const char* detail)
{
    fprintf(stderr, "FAIL %s: %s\n", what, (detail != NULL) ? detail : "<none>");
    ++g_failures;
}

static void expect_contains(const char* what, const char* haystack, const char* needle)
{
    if(haystack == NULL || strstr(haystack, needle) == NULL)
    {
        char detail[1024];
        snprintf(detail,
                 sizeof(detail),
                 "expected substring \"%s\" in \"%s\"",
                 needle,
                 (haystack != NULL) ? haystack : "");
        fail(what, detail);
        return;
    }
    printf("ok   %s (contains \"%s\")\n", what, needle);
}

/* ----------------------------------------------------------------------- 2D */

static rocke_attention_tiled_2d_spec_t
    spec_2d(int head_size, int block_size, int num_query_heads, int num_kv_heads, const char* dtype)
{
    rocke_attention_tiled_2d_spec_t s = rocke_attention_tiled_2d_spec_default();
    s.head_size = head_size;
    s.block_size = block_size;
    s.num_query_heads = num_query_heads;
    s.num_kv_heads = num_kv_heads;
    s.dtype = dtype;
    s.use_sinks = false;
    s.sliding_window = 0;
    s.has_softcap = false;
    return s;
}

/* The x8 transposed path (S^T = K @ Q^T on the 32x32x8 atom). */
static rocke_attention_tiled_2d_spec_t spec_2d_x8_transposed(void)
{
    rocke_attention_tiled_2d_spec_t s = spec_2d(64, 32, 32, 32, "fp16");
    s.block_m_per_warp = 32;
    s.has_tile_size = true;
    s.tile_size = 64;
    s.use_mfma_32x32x8 = true;
    s.use_transposed_qk_32x32 = true;
    return s;
}

static void expect_2d_builds(const char* what, const rocke_attention_tiled_2d_spec_t* spec)
{
    char err[ROCKE_ERR_MSG_CAP];
    char* ll = NULL;
    rocke_status_t st;

    err[0] = '\0';
    st = rocke_gfx942_attention_tiled_2d_lower_to_llvm(
        spec, "gfx942", ROCKE_LLVM_FLAVOR_LLVM20, &ll, err, sizeof(err));
    if(st != ROCKE_OK || ll == NULL || ll[0] == '\0')
    {
        fail(what, err);
    }
    else
    {
        printf("ok   %s (builds)\n", what);
    }
    free(ll);
}

static void expect_2d_rejects(const char* what,
                              const rocke_attention_tiled_2d_spec_t* spec,
                              rocke_status_t want,
                              const char* needle)
{
    char err[ROCKE_ERR_MSG_CAP];
    char* ll = NULL;
    rocke_status_t st;

    err[0] = '\0';
    st = rocke_gfx942_attention_tiled_2d_lower_to_llvm(
        spec, "gfx942", ROCKE_LLVM_FLAVOR_LLVM20, &ll, err, sizeof(err));
    free(ll);
    if(st == ROCKE_OK)
    {
        fail(what, "expected rejection, spec was accepted");
        return;
    }
    if(st != want)
    {
        char detail[ROCKE_ERR_MSG_CAP + 64];
        snprintf(detail, sizeof(detail), "status %d, expected %d (%s)", (int)st, (int)want, err);
        fail(what, detail);
        return;
    }
    expect_contains(what, err, needle);
}

static void test_2d_spec_guards(void)
{
    rocke_attention_tiled_2d_spec_t spec;

    /* 1. Known-good specs still build once the validator is on the path. */
    spec = spec_2d_x8_transposed();
    expect_2d_builds("2d/x8_transposed_builds", &spec);

    spec = spec_2d(64, 32, 32, 32, "bf16");
    spec.use_register_pv = true;
    expect_2d_builds("2d/register_pv_builds", &spec);

    /* 2. A guard that predates the build-path wiring: it only rejects if the
     * validator actually runs. */
    spec = spec_2d(64, 32, 32, 32, "fp16");
    spec.use_conflict_free_v = true;
    expect_2d_rejects("2d/validator_on_build_path",
                      &spec,
                      ROCKE_ERR_VALUE,
                      "use_conflict_free_v requires the transposed-x8 path");

    /* 3. register_pv v1 is bf16-only. */
    spec = spec_2d(64, 32, 32, 32, "fp16");
    spec.use_register_pv = true;
    expect_2d_rejects("2d/register_pv_dtype", &spec, ROCKE_ERR_VALUE, "dtype='bf16'");

    /* 4. A tile that is not a whole number of KV blocks. */
    spec = spec_2d(64, 32, 32, 32, "fp16");
    spec.has_tile_size = true;
    spec.tile_size = 48;
    expect_2d_rejects(
        "2d/tile_size_multiple", &spec, ROCKE_ERR_VALUE, "positive multiple of block_size");

    /* 5. The fast paged-KV descriptor is shape-restricted. */
    spec = spec_2d(64, 32, 32, 32, "bf16");
    spec.use_fast_paged_kv_desc = true;
    expect_2d_rejects(
        "2d/fast_paged_kv_desc_shape", &spec, ROCKE_ERR_VALUE, "use_fast_paged_kv_desc");

    /* 6. mask_limit on the full R4_s1mask path but with a sliding window: a
     * precondition failure (VALUE), not the unported-codegen reject. */
    spec = spec_2d_x8_transposed();
    spec.use_transposed_scalar_state = true;
    spec.use_transposed_mask_once = true;
    spec.use_transposed_mask_limit = true;
    spec.sliding_window = 64;
    expect_2d_rejects(
        "2d/mask_limit_sliding_window", &spec, ROCKE_ERR_VALUE, "do not support a sliding window");

    /* 7. K and V read straight from HBM both build. */
    spec = spec_2d_x8_transposed();
    spec.use_k_hbm_direct = true;
    expect_2d_builds("2d/k_hbm_direct_builds", &spec);

    spec = spec_2d_x8_transposed();
    spec.use_v_hbm_direct = true;
    expect_2d_builds("2d/v_hbm_direct_builds", &spec);
}

/* Runs the validator directly, outside the builder's ROCKE_ERR_MSG_CAP error
 * latch, so a long message is seen whole. */
static void expect_2d_validate_message(const char* what,
                                       const rocke_attention_tiled_2d_spec_t* spec,
                                       const char* want)
{
    rocke_ir_builder_t b;

    if(rocke_ir_builder_init(&b, "spec_guards") != ROCKE_OK)
    {
        fail(what, "builder init failed");
        return;
    }
    try
    {
        rocke_attention_tiled_2d_spec_validate(&b, spec);
        fail(what, "expected rejection, spec was accepted");
    }
    catch(const ckc::Error& e)
    {
        if(e.code() != ROCKE_ERR_VALUE || strcmp(e.what(), want) != 0)
        {
            char detail[1024];
            snprintf(detail,
                     sizeof(detail),
                     "status %d, message \"%s\", expected \"%s\"",
                     (int)e.code(),
                     e.what(),
                     want);
            fail(what, detail);
        }
        else
        {
            printf("ok   %s (exact message)\n", what);
        }
    }
    rocke_ir_builder_free(&b);
}

static void test_2d_reject_messages(void)
{
    rocke_attention_tiled_2d_spec_t spec;

    /* Every gfx950-only knob: past ROCKE_ERR_MSG_CAP, listed in Python's
     * order whatever order the flags are set in. */
    spec = spec_2d(64, 32, 32, 32, "bf16");
    spec.use_fp8_mfma_pv = true;
    spec.use_fp8_mfma_qk = true;
    spec.use_grouped_kv2_softmax = true;
    spec.use_mfma32_skip_legacy_qreg = true;
    spec.use_transposed_half_local_pv = true;
    spec.use_mfma_32x32 = true;
    expect_2d_validate_message(
        "2d/gfx950_only_knobs_message",
        &spec,
        "gfx942 tiled-2D attention supports only the narrow 16x16x16 default path and the K=8 "
        "32x32x8 wide path; these are not available on gfx942: use_mfma_32x32, "
        "use_transposed_half_local_pv, use_mfma32_skip_legacy_qreg, use_grouped_kv2_softmax, "
        "use_fp8_mfma_qk, use_fp8_mfma_pv");

    spec = spec_2d(64, 32, 32, 32, "bf16");
    spec.kv_storage_dtype = "fp8e4m3";
    expect_2d_validate_message("2d/fp8_kv_message",
                               &spec,
                               "gfx942 tiled-2D attention does not support the fp8 K/V cache "
                               "(its PV path uses ds_read_tr_b8, a gfx950-only transpose read)");

    /* Each band shape gets exactly one message. */
    spec = spec_2d(64, 32, 32, 32, "bf16");
    spec.causal_top_left = true;
    spec.right_bound = -1;
    expect_2d_validate_message(
        "2d/band_top_left_unbounded",
        &spec,
        "gfx942 tiled attention does not implement top-left/unbounded masks");
    spec.right_bound = 0;
    expect_2d_validate_message("2d/band_top_left_causal",
                               &spec,
                               "gfx942 tiled attention does not implement top-left/causal masks");
    spec.causal_top_left = false;
    spec.right_bound = 5;
    expect_2d_validate_message(
        "2d/band_bottom_right_bounded",
        &spec,
        "gfx942 tiled attention does not implement bottom-right/right_bound=5 masks");

    /* The HBM-direct readers have no 64-bit K/V offset path. */
    spec = spec_2d_x8_transposed();
    spec.use_v_hbm_direct = true;
    spec.use_i64_kv_addr = true;
    expect_2d_validate_message(
        "2d/v_hbm_direct_i64",
        &spec,
        "gfx942 tiled 2D spec failed - use_i64_kv_addr=True with "
        "use_v_hbm_direct=True, expected use_v_hbm_direct=False: the direct V read is an i32 "
        "offset "
        "into one V cache buffer resource, which cannot reach pages past 2 GiB");
    spec.use_v_hbm_direct = false;
    spec.use_k_hbm_direct = true;
    expect_2d_validate_message(
        "2d/k_hbm_direct_i64",
        &spec,
        "gfx942 tiled 2D spec failed - use_i64_kv_addr=True with "
        "use_k_hbm_direct=True, expected use_k_hbm_direct=False: the direct K read is an i32 "
        "offset "
        "into one K cache buffer resource, which cannot reach pages past 2 GiB");

    spec = spec_2d(64, 0, 32, 32, "bf16");
    expect_2d_validate_message("2d/block_size_zero", &spec, "block_size must be positive, got 0");
    spec.block_size = -16;
    expect_2d_validate_message(
        "2d/block_size_negative", &spec, "block_size must be positive, got -16");

    /* V from HBM addresses the cache through the paged-KV descriptor, which
     * the fast descriptor path does not build. */
    spec = spec_2d(64, 32, 64, 8, "bf16");
    spec.has_tile_size = true;
    spec.tile_size = 64;
    spec.num_warps = 4;
    spec.use_fast_paged_kv_desc = true;
    spec.use_v_hbm_direct = true;
    expect_2d_validate_message(
        "2d/fast_paged_kv_desc_v_hbm_direct",
        &spec,
        "gfx942 tiled 2D spec failed - use_fast_paged_kv_desc=True with use_k_hbm_direct=False, "
        "use_v_hbm_direct=True, expected both False: the direct K and V reads address the cache "
        "through the paged-KV descriptor, which the fast descriptor path does not build");
}

/* ----------------------------------------------------------------- supports */

static rocke_gfx942_attention_tiled_2d_supports_args_t supports_args(void)
{
    rocke_gfx942_attention_tiled_2d_supports_args_t a
        = rocke_gfx942_attention_tiled_2d_supports_args_default();
    a.head_size = 64;
    a.block_size = 32;
    a.dtype = "bf16";
    a.num_queries_per_kv = 1;
    a.arch = "gfx942";
    return a;
}

static void expect_supports(const char* what,
                            const rocke_gfx942_attention_tiled_2d_supports_args_t* a,
                            bool want,
                            const char* needle)
{
    char reason[512];
    bool ok;

    reason[0] = '\0';
    ok = rocke_gfx942_attention_tiled_2d_supports(a, reason, sizeof(reason));
    if(ok != want)
    {
        char detail[600];
        snprintf(
            detail, sizeof(detail), "supports=%d, expected %d (%s)", (int)ok, (int)want, reason);
        fail(what, detail);
        return;
    }
    expect_contains(what, reason, needle);
}

static void test_supports_guards(void)
{
    rocke_gfx942_attention_tiled_2d_supports_args_t a;

    a = supports_args();
    expect_supports("supports/default", &a, true, "supported");

    a = supports_args();
    a.num_warps = 3;
    expect_supports("supports/num_warps", &a, false, "num_warps in {1,2,4,8}");

    a = supports_args();
    a.block_m_per_warp = 8;
    expect_supports("supports/block_m_per_warp", &a, false, "block_m_per_warp in {16,32}");
}

/* ----------------------------------------------------------------------- 3D */

static rocke_unified_attention_3d_tiled_spec_t spec_3d(void)
{
    rocke_unified_attention_3d_tiled_spec_t s = rocke_unified_attention_3d_tiled_spec_default();
    s.head_size = 64;
    s.block_size = 16;
    s.num_query_heads = 8;
    s.num_kv_heads = 8;
    s.dtype = "fp16";
    s.num_segments = 8;
    s.use_sinks = false;
    s.sliding_window = 0;
    s.has_softcap = false;
    return s;
}

static rocke_status_t
    lower_3d(const rocke_unified_attention_3d_tiled_spec_t* spec, char* err, size_t err_cap)
{
    char* ll = NULL;
    rocke_status_t st;

    err[0] = '\0';
    st = rocke_build_unified_attention_3d_tiled_gfx942_lower_to_llvm(
        spec, "gfx942", ROCKE_LLVM_FLAVOR_LLVM20, &ll, err, err_cap);
    if(st == ROCKE_OK && (ll == NULL || ll[0] == '\0'))
    {
        st = ROCKE_ERR_VALUE;
        snprintf(err, err_cap, "empty .ll");
    }
    free(ll);
    return st;
}

static void expect_3d_rejects(const char* what,
                              const rocke_unified_attention_3d_tiled_spec_t* spec,
                              rocke_status_t want,
                              const char* needle)
{
    char err[ROCKE_ERR_MSG_CAP];
    rocke_status_t st = lower_3d(spec, err, sizeof(err));

    if(st == ROCKE_OK)
    {
        fail(what, "expected rejection, spec was accepted");
        return;
    }
    if(st != want)
    {
        char detail[ROCKE_ERR_MSG_CAP + 64];
        snprintf(detail, sizeof(detail), "status %d, expected %d (%s)", (int)st, (int)want, err);
        fail(what, detail);
        return;
    }
    expect_contains(what, err, needle);
}

static void test_3d_spec_guards(void)
{
    rocke_unified_attention_3d_tiled_spec_t spec;
    char err[ROCKE_ERR_MSG_CAP];

    spec = spec_3d();
    if(lower_3d(&spec, err, sizeof(err)) != ROCKE_OK)
    {
        fail("3d/default_builds", err);
    }
    else
    {
        printf("ok   3d/default_builds (builds)\n");
    }

    spec = spec_3d();
    spec.num_segments = 0;
    expect_3d_rejects("3d/num_segments", &spec, ROCKE_ERR_VALUE, "num_segments must be >= 1");

    /* The segment loaders never read the flag, so the paged >2 GiB case would
     * otherwise build with 32-bit KV addressing. */
    spec = spec_3d();
    spec.use_i64_kv_addr = true;
    expect_3d_rejects("3d/i64_kv_addr", &spec, ROCKE_ERR_NOTIMPL, "use_i64_kv_addr");
}

/* --------------------------------------------------- boundary-tile keep mask */

/* A keep callback that fills the first `filled` slots with `mask` and leaves the
 * rest NULL. */
struct keep_slots
{
    rocke_value_t* mask;
    int filled;
};

static void fill_keep_slots(void* user, rocke_value_t** keep)
{
    const struct keep_slots* slots = (const struct keep_slots*)user;
    for(int i = 0; i < slots->filled; ++i)
        keep[i] = slots->mask;
}

/* The select refuses a keep callback that leaves a slot empty (Python's
 * zip(strict=True) refuses a short list), instead of selecting on NULL. */
static void test_boundary_tile_select_keep_slots(void)
{
    for(int filled = 1; filled <= 2; ++filled)
    {
        const char* what = filled == 2 ? "boundary_tile_select/full_keep_slots"
                                       : "boundary_tile_select/short_keep_slots";
        rocke_ir_builder_t b;
        if(rocke_ir_builder_init(&b, "boundary_tile_select_keep") != ROCKE_OK)
        {
            fail(what, "rocke_ir_builder_init");
            continue;
        }
        rocke_value_t* zero = rocke_b_const_i32(&b, 0);
        rocke_value_t* one = rocke_b_const_i32(&b, 1);
        rocke_value_t* scores[2] = {rocke_b_const_f32(&b, 1.0), rocke_b_const_f32(&b, 2.0)};
        rocke_value_t* neg_inf = rocke_b_const_f32(&b, -1.0e30);
        struct keep_slots slots = {rocke_b_cmp_lt(&b, zero, one), filled};
        rocke_value_t* out[2] = {NULL, NULL};

        rocke_attention_tiled_2d_boundary_tile_select(
            &b, rocke_b_cmp_lt(&b, zero, one), scores, 2, fill_keep_slots, &slots, neg_inf, out);
        if(filled == 2)
        {
            if(!rocke_ir_builder_ok(&b))
                fail(what, b.err);
            else if(out[0] == NULL || out[1] == NULL)
                fail(what, "no result values after the branch");
            else
                printf("ok   %s (builds)\n", what);
        }
        else if(b.status != ROCKE_ERR_VALUE)
        {
            fail(what, "a short keep callback was not refused with ROCKE_ERR_VALUE");
        }
        else
        {
            expect_contains(what, b.err, "keep mask 1 of 2 was not produced");
        }
        rocke_ir_builder_free(&b);
    }
}

int main(void)
{
    test_boundary_tile_select_keep_slots();
    test_2d_spec_guards();
    test_2d_reject_messages();
    test_supports_guards();
    test_3d_spec_guards();

    if(g_failures != 0)
    {
        fprintf(stderr, "%d GFX942 ATTENTION SPEC-GUARD CHECK(S) FAILED\n", g_failures);
        return 1;
    }
    printf("ALL GFX942 ATTENTION SPEC GUARDS HELD\n");
    return 0;
}
