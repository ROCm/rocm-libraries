// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_gfx950_attention_tiled_2d_gfx950_attention_tiled_2d_public_entry_glue.c
 * -- PUBLIC ENTRY / GLUE bucket of the chunked C99 port of the gfx950 / CDNA4
 * (gfx950) WIDE-ATOM tiled-2D unified-attention kernel builder
 * (rocke/instances/gfx950/attention_tiled_2d.py).
 *
 * SCOPE (this translation unit):
 *   - the two module-level 32x32 C-distribution helpers
 *       rocke_gfx950_attention_tiled_2d_mfma_32x32_c_row / _col  (Python 79-133).
 *     The C distribution is dtype-independent and byte-identical to the gfx942
 *     sibling's rocke__mfma_32x32_c_row/_col (same _C32_DIST.calculate_x wiring),
 *     so these forward to that already-ported, byte-faithful implementation.
 *   - the admission gate (supports_tiled_2d, Python lines 588-703)
 *       rocke_gfx950_attention_tiled_2d_supports_args_default
 *       rocke_gfx950_attention_tiled_2d_supports
 *   - the body-context prologue
 *       rocke_g950_build_ctx_init_local  (Python build body lines 711-1151):
 *       require_tiled_attention_arch(arch) gate -> dtype fp16/bf16 gate ->
 *       WIDE-atom geometry select (Py813-814) -> the whole ALL-CAPS config
 *       derivation -> kernel attrs + param decls -> grid ids + wave
 *       decomposition -> binary-search seq_idx + cu_q bounds + Q-block geometry
 *       + early-return -> LDS layout decisions + every smem_alloc handle -> PV
 *       TransposeLdsReader bind (Py1128) -> the SSA constants block.
 *   - the build driver
 *       rocke_gfx950_build_unified_attention_2d_tiled
 *     which zero-inits the shared ctx, calls rocke_g950_build_ctx_init_local,
 *     then drives the phase functions in the exact Python execution order:
 *         emit_q_load -> emit_loop_bounds_and_inits -> emit_preloop ->
 *         emit_q_gather -> emit_preloop_prefetch -> emit_licm_hoist ->
 *         emit_kv_step -> drive_kv_loop -> emit_epilogue (returns b->kernel).
 *   - the _new init-from-spec convenience wrapper
 *       rocke_gfx950_build_unified_attention_2d_tiled_new
 *   - the build->lower convenience
 *       rocke_gfx950_attention_tiled_2d_lower_to_llvm
 *
 * Every IR node is arena-owned (b->arena). Error model mirrors the rest of the
 * C port: build/lower route errors through the sticky-error IRBuilder; the
 * supports gate returns a bool + reason string.
 */
#include "rocke/helper_rocke.helpers.attention_arch_caps.h"
#include "rocke/instance_gfx950_attention_tiled_2d.h"
#include "rocke/instance_gfx950_attention_tiled_2d_internal.h"

#include "rocke/arena.h" /* rocke_arena_strdup */
#include "rocke/error_boundary.hpp" /* ckc::guard_builder boundary shim */
#include "rocke/helper_helper_rocke.helpers.attention.h" /* binary_search_seq_idx */
#include "rocke/helper_helper_rocke.instances.gfx942.attention_tiled_2d.h" /* rocke__mfma_32x32_c_* */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, ROCKE_SPEC_FAIL */
#include "rocke/helper_rocke.instances.common._attention_alibi.h"
#include "rocke/helper_rocke.instances.common._fmha_common.h" /* rocke_attention_check_head_counts */
#include "rocke/helper_rocke.instances.common.attention_arch.h" /* rocke_require_tiled_attention_arch */
#include "rocke/helper_rocke.instances.common.attention_mask_type.h" /* rocke_is_unified_band_below_i32_far */
#include "rocke/helper_rocke.instances.common.attention_tiled_2d_rules.h" /* shared tiled-2D spec rules */

#include <math.h>
#include <stdio.h>
#include <string.h>

/* ===================================================================== *
 *  Local helpers
 * ===================================================================== */

static bool rocke_g950_streq(const char* a, const char* c)
{
    if(a == c)
        return true;
    if(!a || !c)
        return false;
    return strcmp(a, c) == 0;
}

/* Write a static diagnostic into err (capacity err_cap) when non-NULL. */
static void rocke_g950_set_err(char* err, size_t err_cap, const char* m)
{
    size_t n;
    if(err == NULL || err_cap == 0 || m == NULL)
        return;
    n = strlen(m);
    if(n >= err_cap)
        n = err_cap - 1;
    memcpy(err, m, n);
    err[n] = '\0';
}

/* Write a reason string into the supports `reason` buffer (cap reason_cap),
 * NUL-terminated. NULL reason is a no-op. Mirrors returning the structured
 * Python reason string. */
static void rocke_g950_reason(char* reason, size_t reason_cap, const char* m)
{
    rocke_g950_set_err(reason, reason_cap, m);
}

/* Raise the failure as a ckc::Error (mirroring the Python `raise`); the public
 * entry boundary (ckc::guard_builder in the build entry) catches it and records
 * status + message on the builder, so the extern "C" ABI is unchanged.
 * [[noreturn]] keeps the existing `...; return false/NULL;` call sites valid --
 * the trailing return is simply never reached. */
[[noreturn]] static void rocke_g950_fail(rocke_ir_builder_t* b, rocke_status_t st, const char* msg)
{
    (void)b;
    ckc::raise_status(st, msg ? msg : "");
}

/* ===================================================================== *
 *  Module-level 32x32 C-distribution helpers (Python lines 79-133).
 *
 *  The C-warp distribution of the f16 32x32x16 atom is dtype-independent and
 *  identical across gfx942/gfx950; the gfx942 sibling already ports it
 *  byte-faithfully (same div/mod consts, same _C32_DIST.calculate_x ys/ps
 *  wiring, same trailing N-tile add). Forward to it.
 * ===================================================================== */
rocke_value_t* rocke_gfx950_attention_tiled_2d_mfma_32x32_c_row(rocke_ir_builder_t* b,
                                                                rocke_value_t* lane,
                                                                int elem_idx)
{
    return rocke__mfma_32x32_c_row(b, lane, elem_idx);
}

rocke_value_t* rocke_gfx950_attention_tiled_2d_mfma_32x32_c_col(rocke_ir_builder_t* b,
                                                                rocke_value_t* lane,
                                                                int n_tile32)
{
    return rocke__mfma_32x32_c_col(b, lane, n_tile32);
}

/* ===================================================================== *
 *  supports_tiled_2d(..., arch="gfx950")   (Python lines 588-703)
 * ===================================================================== */

rocke_gfx950_attention_tiled_2d_supports_args_t
    rocke_gfx950_attention_tiled_2d_supports_args_default(void)
{
    rocke_gfx950_attention_tiled_2d_supports_args_t a;
    memset(&a, 0, sizeof(a));
    a.num_warps = 1;
    a.block_m_per_warp = 16;
    /* head_size/block_size/dtype/num_queries_per_kv set by the caller; every
     * other field defaults to 0/false/NULL == the Python keyword default
     * (q_dtype=None, kv_storage_dtype=None, tile_size=None, ...). */
    return a;
}

bool rocke_gfx950_attention_tiled_2d_supports(
    const rocke_gfx950_attention_tiled_2d_supports_args_t* args, char* reason, size_t reason_cap)
{
    const char* arch;
    char buf[320];

    if(args == NULL)
    {
        rocke_g950_reason(reason, reason_cap, "null args");
        return false;
    }
    arch = args->arch ? args->arch : "gfx950";

    /* arch_ok, arch_reason = validate_tiled_attention_arch(arch) (Py622). */
    if(!rocke_validate_tiled_attention_arch(arch, reason, reason_cap))
        return false;

    /* dtype gate (Py625). */
    if(!(args->dtype != NULL
         && (strcmp(args->dtype, "fp16") == 0 || strcmp(args->dtype, "bf16") == 0)))
    {
        snprintf(buf,
                 sizeof(buf),
                 "tiled 2D kernel currently supports fp16/bf16 (got %s%s%s)",
                 args->dtype ? "'" : "",
                 args->dtype ? args->dtype : "None",
                 args->dtype ? "'" : "");
        rocke_g950_reason(reason, reason_cap, buf);
        return false;
    }
    /* head_size in {64,128,192,256} (Py627). */
    if(!(args->head_size == 64 || args->head_size == 128 || args->head_size == 192
         || args->head_size == 256))
    {
        snprintf(buf,
                 sizeof(buf),
                 "tiled 2D kernel only supports head_size in {64,128,192,256} (got %d)",
                 args->head_size);
        rocke_g950_reason(reason, reason_cap, buf);
        return false;
    }
    /* head_size % 32 == 0 (Py632). */
    if(args->head_size % 32 != 0)
    {
        snprintf(buf,
                 sizeof(buf),
                 "tiled 2D kernel requires head_size divisible by 32 (got %d)",
                 args->head_size);
        rocke_g950_reason(reason, reason_cap, buf);
        return false;
    }
    /* block_size in {16,32,64} (Py637). */
    if(!(args->block_size == 16 || args->block_size == 32 || args->block_size == 64))
    {
        snprintf(buf,
                 sizeof(buf),
                 "tiled 2D kernel only supports block_size in {16,32,64} (got %d)",
                 args->block_size);
        rocke_g950_reason(reason, reason_cap, buf);
        return false;
    }
    /* 1 <= num_queries_per_kv <= 16 (Py642). */
    if(args->num_queries_per_kv > 16 || args->num_queries_per_kv < 1)
    {
        snprintf(buf,
                 sizeof(buf),
                 "tiled 2D kernel needs 1<=num_queries_per_kv<=16 (got %d)",
                 args->num_queries_per_kv);
        rocke_g950_reason(reason, reason_cap, buf);
        return false;
    }
    /* fp8 K/V cache pairing (Py657-666). */
    if(args->kv_storage_dtype != NULL && strcmp(args->kv_storage_dtype, "fp8e4m3") != 0)
    {
        snprintf(buf,
                 sizeof(buf),
                 "tiled 2D kernel: unsupported kv_storage_dtype '%s'",
                 args->kv_storage_dtype);
        rocke_g950_reason(reason, reason_cap, buf);
        return false;
    }
    if(args->use_fp8 && args->kv_storage_dtype == NULL)
    {
        rocke_g950_reason(reason,
                          reason_cap,
                          "tiled 2D kernel: use_fp8=True requires kv_storage_dtype='fp8e4m3'");
        return false;
    }
    /* q_dtype check (Py667). */
    if(args->q_dtype != NULL && strcmp(args->q_dtype, "fp16") != 0
       && strcmp(args->q_dtype, "bf16") != 0)
    {
        snprintf(buf, sizeof(buf), "tiled 2D kernel: unsupported q_dtype '%s'", args->q_dtype);
        rocke_g950_reason(reason, reason_cap, buf);
        return false;
    }
    /* tile_size constraints (Py669-702). */
    if(args->has_tile_size)
    {
        int threads;
        int per_wave_tokens;
        if(args->tile_size <= 0 || args->tile_size % args->block_size != 0)
        {
            snprintf(buf,
                     sizeof(buf),
                     "tiled 2D kernel: tile_size=%d must be a positive multiple of "
                     "block_size=%d",
                     args->tile_size,
                     args->block_size);
            rocke_g950_reason(reason, reason_cap, buf);
            return false;
        }
        threads = args->num_warps * 64;
        if(args->tile_size * args->head_size < threads * 8)
        {
            snprintf(buf,
                     sizeof(buf),
                     "tiled 2D kernel: tile_size*head_size=%d too small for num_warps=%d "
                     "(need >= %d)",
                     args->tile_size * args->head_size,
                     args->num_warps,
                     threads * 8);
            rocke_g950_reason(reason, reason_cap, buf);
            return false;
        }
        per_wave_tokens = (64 * 8) / args->head_size;
        if(per_wave_tokens > args->block_size)
        {
            snprintf(buf,
                     sizeof(buf),
                     "tiled 2D kernel: per-wave tokens %d exceeds block_size=%d; would "
                     "need lane-divergent block lookup",
                     per_wave_tokens,
                     args->block_size);
            rocke_g950_reason(reason, reason_cap, buf);
            return false;
        }
    }

    /* The trailing use_mfma_32x32x8 / use_transposed_qk_32x32 / use_k_single_buffer
     * / use_conflict_free_v_store / use_k_sliced_ring args are accepted for
     * signature parity but do NOT key gfx950 admission (Py609-616). */
    rocke_g950_reason(reason, reason_cap, "supported");
    return true;
}

bool rocke_gfx950_attention_tiled_2d_spec_check_no_kv_hbm_direct(
    rocke_ir_builder_t* b, const rocke_attention_tiled_2d_spec_t* spec)
{
    return rocke_attention_tiled_2d_spec_check_no_kv_hbm_direct(
        b,
        spec,
        "gfx950 tiled 2D spec failed -",
        "the direct K and V reads are gfx942 tiled 2D knobs; the gfx950 spec does "
        "not carry them");
}

/* The additive-bias refusals of the spec, one per knob (Python:
 * _BIAS_REFUSAL / _BIAS_SCORE_PATHS in kernels/gfx950/attention_tiled_2d.py). */
#define ROCKE_G950_BIAS_REFUSAL "gfx950 tiled 2D additive bias failed"
#define ROCKE_G950_BIAS_SCORE_PATHS \
    "the bias is added on the 16x16 and plain transposed 32x32 score paths only"

/* ---- The gfx950 spec __post_init__ rules, one function per group, each in
 * Python's order (kernels/gfx950/attention_tiled_2d.py). Each returns true when
 * the spec passes, otherwise false with the Python ValueError text in `reason`
 * (rocke_spec_set_reason rules). rocke_gfx950_attention_tiled_2d_validate_spec
 * runs them in turn. */

/* lse_layout, the KQ LDS pad width, the band, and the warp geometry. The C
 * struct's lse_head_major bool cannot hold a layout outside
 * UNIFIED_LSE_LAYOUTS, so only the emit_lse pairing is checked. */
static bool g950_layout_band_and_warp_rules(const rocke_attention_tiled_2d_spec_t* spec,
                                            char* reason,
                                            size_t reason_cap)
{
    if(spec->lse_head_major && !spec->emit_lse)
        ROCKE_SPEC_FAIL(reason, reason_cap, "lse_layout='head_major' requires emit_lse");
    if(spec->kq_lds_pad_halves < 0)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "KQ LDS pad width failed - kq_lds_pad_halves=%d, expected >= 0 "
                        "(0 lays out no pad)",
                        spec->kq_lds_pad_halves);
    if(spec->right_bound < -1)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "right_bound must be >= -1 (-1 = unbounded), got %d",
                        spec->right_bound);
    /* Both band bounds stay below I32_FAR so every i32 band term fits. */
    if(!rocke_is_unified_band_below_i32_far(
           spec->sliding_window, spec->right_bound, reason, reason_cap))
        return false;
    {
        char msg[ROCKE_ERR_MSG_CAP];
        const char* why
            = rocke_attn_alibi_check_mode(spec->alibi_mode,
                                          spec->use_alibi,
                                          spec->has_softcap,
                                          spec->use_qq_bias || spec->use_additive_bias,
                                          "QQ or additive",
                                          spec->use_mfma_32x32 && !spec->use_transposed_qk_32x32,
                                          spec->use_transposed_mask_limit,
                                          msg,
                                          sizeof(msg));
        if(why != NULL)
            ROCKE_SPEC_FAIL(reason, reason_cap, "%s", why);
    }
    if(spec->right_bound != 0 && (spec->use_alibi || spec->use_qq_bias))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "right_bound != 0 is incompatible with use_alibi / use_qq_bias "
                        "(their offsets are defined on the causal diagonal)");
    {
        const char* why = rocke_attn_alibi_mask_reason(
            spec->use_alibi, spec->use_sinks, spec->emit_lse, spec->causal_top_left);
        if(why != NULL)
            ROCKE_SPEC_FAIL(reason, reason_cap, "%s", why);
    }
    if(spec->num_warps != 1 && spec->num_warps != 2 && spec->num_warps != 4 && spec->num_warps != 8)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "num_warps must be 1, 2, 4, or 8 (got %d). Other counts would need "
                        "new MFMA distribution logic. num_warps=8 (BLOCK_M=128, THREADS=512) "
                        "matches the BLOCK_M the production Triton 2D kernel uses for high-q "
                        "prefill shapes; both are well within gfx950's 1024-thread CTA cap.",
                        spec->num_warps);
    if(spec->block_m_per_warp != 16 && spec->block_m_per_warp != 32)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "block_m_per_warp must be 16 or 32 (got %d).",
                        spec->block_m_per_warp);
    if(spec->block_m_per_warp == 32 && spec->num_warps == 8)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "block_m_per_warp=32 requires num_warps in {1,2,4} (got %d); the "
                        "8-warp variant would exceed the 1024-thread CTA cap with 32 rows "
                        "per warp.",
                        spec->num_warps);
    return true;
}

/* The 32x32x16 atom geometry, use_transposed_qk_32x32 requiring that atom, the
 * shared transposed sub-knob, skip-legacy-qreg and transposed-softmax VALU rules
 * (helper_rocke.instances.common.attention_tiled_2d_rules.h), the additive-bias
 * score paths, and the grouped-KV2 / early-V rules. */
static bool g950_atom_softmax_and_bias_rules(const rocke_attention_tiled_2d_spec_t* spec,
                                             char* reason,
                                             size_t reason_cap)
{
    if(spec->use_mfma_32x32)
    {
        if(spec->block_m_per_warp != 32)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "use_mfma_32x32 requires one 32-row MFMA atom per warp - "
                            "block_m_per_warp=%d, expected 32",
                            spec->block_m_per_warp);
        const int tile_size = rocke_attention_tiled_2d_spec_tile_size_eff(spec);
        if(tile_size % 32 != 0)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "use_mfma_32x32 requires whole 32-row tiles - tile_size=%d "
                            "(block_size when unset), expected a multiple of 32",
                            tile_size);
        if(spec->head_size % 16 != 0)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "use_mfma_32x32 requires whole 16-element head steps - "
                            "head_size=%d, expected a multiple of 16",
                            spec->head_size);
    }
    if(spec->use_transposed_qk_32x32 && !spec->use_mfma_32x32)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "use_transposed_qk_32x32 requires the 32x32 MFMA atom - "
                        "use_mfma_32x32=False, expected True");
    if(!rocke_attention_tiled_2d_validate_transposed_sub_knobs(spec, reason, reason_cap)
       || !rocke_attention_tiled_2d_validate_skip_legacy_qreg(spec, reason, reason_cap)
       || !rocke_attention_tiled_2d_validate_transposed_softmax_valu_opts(spec, reason, reason_cap))
        return false;
    /* The additive bias is emitted only on the 16x16 and plain transposed 32x32
     * score paths (Python: score_path_adds_bias in
     * kernels/gfx950/attention_tiled_2d.py). */
    if(spec->use_additive_bias)
    {
        const char* const knobs[] = {"use_transposed_mask_limit",
                                     "use_transposed_invariant_hoist",
                                     "use_transposed_mask_once"};
        const bool on[] = {spec->use_transposed_mask_limit,
                           spec->use_transposed_invariant_hoist,
                           spec->use_transposed_mask_once};
        for(size_t i = 0; i < sizeof(knobs) / sizeof(knobs[0]); ++i)
            if(on[i])
                ROCKE_SPEC_FAIL(reason,
                                reason_cap,
                                "%s - %s=True, expected False (%s)",
                                ROCKE_G950_BIAS_REFUSAL,
                                knobs[i],
                                ROCKE_G950_BIAS_SCORE_PATHS);
        if(spec->use_mfma_32x32 && !spec->use_transposed_qk_32x32)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "%s - use_transposed_qk_32x32=False with use_mfma_32x32=True, "
                            "expected True (%s)",
                            ROCKE_G950_BIAS_REFUSAL,
                            ROCKE_G950_BIAS_SCORE_PATHS);
    }
    if(!rocke_attention_tiled_2d_validate_grouped_kv2_and_early_v(spec, reason, reason_cap))
        return false;
    if(spec->use_grouped_kv2_softmax && spec->use_additive_bias)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "%s - use_grouped_kv2_softmax=True, expected False (the grouped-KV2 "
                        "softmax does not add the bias)",
                        ROCKE_G950_BIAS_REFUSAL);
    return true;
}

/* V double-buffer, the staggered iter-start wait, Q re-read, direct-to-register
 * Q and the causal mask phase split. */
static bool g950_v_buffer_and_q_rules(const rocke_attention_tiled_2d_spec_t* spec,
                                      char* reason,
                                      size_t reason_cap)
{
    if(spec->use_v_double_buffer)
    {
        if(spec->use_grouped_kv2_softmax)
            ROCKE_SPEC_FAIL(reason, reason_cap, "use_v_double_buffer does not support grouped_kv2");
        if(spec->kv_storage_dtype != NULL)
            ROCKE_SPEC_FAIL(reason, reason_cap, "use_v_double_buffer v1 does not support FP8 KV");
    }
    if(spec->use_staggered_iter_wait)
    {
        if(!spec->use_v_double_buffer)
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "use_staggered_iter_wait requires use_v_double_buffer");
        if(spec->use_grouped_kv2_softmax)
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "use_staggered_iter_wait does not support grouped_kv2");
        if(spec->kv_storage_dtype != NULL)
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "use_staggered_iter_wait v1 does not support FP8 KV");
        if(spec->use_early_v_schedule)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "use_staggered_iter_wait does not support use_early_v_schedule");
    }
    if(spec->use_q_reread)
    {
        if(!(spec->use_mfma_32x32 && spec->use_transposed_qk_32x32))
            ROCKE_SPEC_FAIL(reason, reason_cap, "use_q_reread requires the transposed-32x32 path");
        if(spec->kv_storage_dtype != NULL)
            ROCKE_SPEC_FAIL(reason, reason_cap, "use_q_reread v1 does not support FP8 KV");
    }
    if(spec->use_q_direct_reg)
    {
        if(!(spec->use_mfma_32x32 && spec->use_transposed_qk_32x32))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "use_q_direct_reg requires the transposed-32x32 path "
                            "(use_mfma_32x32 + use_transposed_qk_32x32)");
        if(spec->use_q_reread)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "use_q_direct_reg is mutually exclusive with use_q_reread "
                            "(direct-reg never stages Q in LDS; re-read needs a Q_lds)");
        if(spec->kv_storage_dtype != NULL)
            ROCKE_SPEC_FAIL(reason, reason_cap, "use_q_direct_reg v1 does not support FP8 KV");
        if(spec->use_fp8_mfma_qk)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "use_q_direct_reg v1 does not support native-fp8 QK "
                            "(Q stays in the working dtype)");
    }
    if(spec->use_mask_phase_split)
    {
        if(!(spec->use_mfma_32x32 && spec->use_transposed_qk_32x32
             && spec->use_transposed_mask_limit))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "use_mask_phase_split requires the transposed-32x32 "
                            "mask_limit combo path");
        if(spec->sliding_window > 0)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "use_mask_phase_split requires no sliding window "
                            "(the peel assumes a monotone causal bound)");
    }
    return true;
}

/* The depth-3 K ring. A depth other than 2 or 3 is the caller's: Python raises
 * NotImplementedError for it, not ValueError. */
static bool g950_ring_depth_3_rules(const rocke_attention_tiled_2d_spec_t* spec,
                                    char* reason,
                                    size_t reason_cap)
{
    if(spec->kv_ring_depth != 3)
        return true;
    if(spec->kv_storage_dtype != NULL)
        ROCKE_SPEC_FAIL(reason, reason_cap, "kv_ring_depth=3 does not support FP8 KV");
    if(spec->use_grouped_kv2_softmax)
        ROCKE_SPEC_FAIL(reason, reason_cap, "kv_ring_depth=3 does not support grouped_kv2");
    if(spec->use_v_double_buffer)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "kv_ring_depth=3 requires V single-buffer (keeps LDS <= 32 KB "
                        "for 2 WG/CU); V prefetch is the depth-2 use_v_double_buffer path");
    if(spec->use_early_v_schedule)
        ROCKE_SPEC_FAIL(reason, reason_cap, "kv_ring_depth=3 does not support early_v_schedule");
    if(spec->use_staggered_iter_wait)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "kv_ring_depth=3 has its own staggered wait; "
                        "do not combine with use_staggered_iter_wait");
    if(!(spec->use_mfma_32x32 && spec->use_transposed_qk_32x32))
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "kv_ring_depth=3 requires the transposed-32x32 combo path");
    return true;
}

/* K single-buffer: V double-buffer, ring depth, grouped-KV2, fp8 K/V, early-V,
 * staggered wait, block_m > tile_size without use_q_direct_reg, the KQ LDS pad. */
static bool g950_k_single_buffer_rules(const rocke_attention_tiled_2d_spec_t* spec,
                                       char* reason,
                                       size_t reason_cap)
{
    /* K single-buffer is wired only on the standard V-single-buffer schedule: it
     * collapses K_lds to one slot and re-issues K[i+1] after the PV-wait barrier. */
    if(!spec->use_k_single_buffer)
        return true;
    if(spec->use_v_double_buffer)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "use_k_single_buffer requires V single-buffer (it shares the post-PV "
                        "K re-issue point; V double-buffer uses a different K/V prefetch "
                        "schedule)");
    if(spec->kv_ring_depth != 2)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "use_k_single_buffer is incompatible with kv_ring_depth!=2 (the ring "
                        "owns >2 K slots)");
    if(spec->use_grouped_kv2_softmax)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "use_k_single_buffer does not support grouped_kv2 (needs 2 K tiles "
                        "resident for the dual-tile QK)");
    if(spec->kv_storage_dtype != NULL)
        ROCKE_SPEC_FAIL(reason, reason_cap, "use_k_single_buffer v1 does not support FP8 KV");
    if(spec->use_early_v_schedule)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "use_k_single_buffer does not support early_v_schedule");
    if(spec->use_staggered_iter_wait)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "use_k_single_buffer does not support staggered_iter_wait");
    /* Q aliases the lone K slot, so it must fit there, unless use_q_direct_reg
     * gathers Q to VGPRs instead. */
    const int block_m = rocke_attention_tiled_2d_spec_block_m(spec);
    const int tile_size = rocke_attention_tiled_2d_spec_tile_size_eff(spec);
    if(block_m > tile_size && !spec->use_q_direct_reg)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "use_k_single_buffer requires block_m <= tile_size (Q must fit in the "
                        "single K slot; got block_m=%d, tile_size=%d). Set use_q_direct_reg to "
                        "lift this (Q is then gathered to VGPRs, never to the K slot).",
                        block_m,
                        tile_size);
    if(const char* kq_pad_msg = rocke_attention_tiled_2d_spec_kq_pad_refusal(spec))
        ROCKE_SPEC_FAIL(reason, reason_cap, "%s", kq_pad_msg);
    return true;
}

/* The fast paged-KV descriptor, AGPR alloc-zero, the fp8 K/V storage and fp8
 * MFMA knobs, and register-P. */
static bool g950_storage_and_register_pv_rules(const rocke_attention_tiled_2d_spec_t* spec,
                                               char* reason,
                                               size_t reason_cap)
{
    if(spec->use_fast_paged_kv_desc
       && !(rocke_g950_streq(spec->dtype, "bf16") && spec->kv_storage_dtype == NULL
            && spec->head_size == 64 && spec->block_size == 32
            && rocke_attention_tiled_2d_spec_tile_size_eff(spec) == 64
            && spec->num_query_heads == 64 && spec->num_kv_heads == 8 && spec->num_warps == 4))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "use_fast_paged_kv_desc is restricted to bf16 h64kv8 HD=64 BS=32 T=64 "
                        "num_warps=4");
    if(spec->use_agpr_alloc_zero
       && !(spec->use_mfma_32x32 && spec->use_transposed_qk_32x32
            && spec->use_transposed_scalar_state && spec->use_transposed_mask_once
            && spec->use_transposed_half_local_pv))
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "use_agpr_alloc_zero currently targets the R4_s1mask_hlpv path");
    if(spec->kv_storage_dtype != NULL && !rocke_g950_streq(spec->kv_storage_dtype, "fp8e4m3"))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "kv_storage_dtype must be None or 'fp8e4m3' (got '%s')",
                        spec->kv_storage_dtype);
    if(spec->use_fp8_mfma_qk && !rocke_g950_streq(spec->kv_storage_dtype, "fp8e4m3"))
        ROCKE_SPEC_FAIL(reason, reason_cap, "use_fp8_mfma_qk requires kv_storage_dtype='fp8e4m3'");
    if(spec->use_fp8_mfma_pv && !rocke_g950_streq(spec->kv_storage_dtype, "fp8e4m3"))
        ROCKE_SPEC_FAIL(reason, reason_cap, "use_fp8_mfma_pv requires kv_storage_dtype='fp8e4m3'");
    if(spec->use_register_pv)
    {
        if(spec->use_mfma_32x32)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "use_register_pv currently targets the existing 16x16x32 path; "
                            "the 32x32 path has a separate register-P migration");
        if(!rocke_g950_streq(spec->dtype, "bf16"))
            ROCKE_SPEC_FAIL(reason, reason_cap, "use_register_pv v1 is restricted to dtype='bf16'");
        if(spec->kv_storage_dtype != NULL)
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "use_register_pv v1 does not support fp8 K/V cache");
        if(spec->use_sinks || spec->sliding_window > 0 || spec->has_softcap)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "use_register_pv v1 requires no sinks, no sliding window, and no "
                            "softcap");
        if(spec->use_qq_bias || spec->use_additive_bias)
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "use_register_pv v1 does not support QQ bias or additive bias");
    }
    return true;
}

/* tile_size, the last rule. */
static bool g950_tile_size_rule(const rocke_attention_tiled_2d_spec_t* spec,
                                char* reason,
                                size_t reason_cap)
{
    if(spec->has_tile_size && (spec->tile_size <= 0 || spec->tile_size % spec->block_size != 0))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "tile_size must be a positive multiple of block_size (got tile_size=%d, "
                        "block_size=%d)",
                        spec->tile_size,
                        spec->block_size);
    return true;
}

rocke_status_t rocke_gfx950_attention_tiled_2d_validate_spec(
    const rocke_attention_tiled_2d_spec_t* spec, char* reason, size_t reason_cap)
{
    if(!g950_layout_band_and_warp_rules(spec, reason, reason_cap)
       || !g950_atom_softmax_and_bias_rules(spec, reason, reason_cap)
       || !g950_v_buffer_and_q_rules(spec, reason, reason_cap))
        return ROCKE_ERR_VALUE;
    if(spec->kv_ring_depth != 2 && spec->kv_ring_depth != 3)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "kv_ring_depth must be 2 or 3 (got %d)", spec->kv_ring_depth);
        return ROCKE_ERR_NOTIMPL;
    }
    if(!g950_ring_depth_3_rules(spec, reason, reason_cap)
       || !g950_k_single_buffer_rules(spec, reason, reason_cap)
       || !g950_storage_and_register_pv_rules(spec, reason, reason_cap)
       || !g950_tile_size_rule(spec, reason, reason_cap))
        return ROCKE_ERR_VALUE;
    return ROCKE_OK;
}

/* Python resolved_alibi_mode of the gfx950 spec: the ALiBi mode name the body
 * emits, NULL with ALiBi off. */
static const char*
    rocke_gfx950_attn2d_resolved_alibi_mode(const rocke_attention_tiled_2d_spec_t* spec)
{
    if(!spec->use_alibi)
        return NULL;
    if(spec->alibi_mode != NULL && strcmp(spec->alibi_mode, "auto") != 0)
        return spec->alibi_mode;
    if(spec->use_transposed_mask_limit)
        return spec->head_size == 192 || spec->head_size == 256
                       || (spec->head_size == 128 && !spec->use_k_single_buffer)
                   ? "pre_qk"
                   : "post_qk";
    if(spec->use_grouped_kv2_softmax || spec->use_register_pv)
        return "post_qk";
    return "post_score";
}

/* The ctx code of the resolved mode. Runs after validation, so a set mode is a
 * known one. */
static int rocke_gfx950_attn2d_resolve_alibi_mode(const rocke_attention_tiled_2d_spec_t* spec)
{
    const char* mode = rocke_gfx950_attn2d_resolved_alibi_mode(spec);
    if(mode == NULL)
        return ROCKE_GFX950_ATTN2D_ALIBI_NONE;
    if(strcmp(mode, "pre_qk") == 0)
        return ROCKE_GFX950_ATTN2D_ALIBI_PRE_QK;
    if(strcmp(mode, "post_qk") == 0)
        return ROCKE_GFX950_ATTN2D_ALIBI_POST_QK;
    if(strcmp(mode, "post_score") == 0)
        return ROCKE_GFX950_ATTN2D_ALIBI_POST_SCORE;
    return ROCKE_GFX950_ATTN2D_ALIBI_PRE_QK_INVARIANT;
}

/* ===================================================================== *
 *  rocke_g950_build_ctx_init_local -- the prologue (Python 711-1151)
 *
 *  File-local: only this driver calls it. It uses the file-local rocke_g950_*
 *  helpers and the gfx950-specific "leave ctx->target / ctx->qk_atom NULL"
 *  derivation that the phase functions this driver calls expect.
 * ===================================================================== */
static bool rocke_gfx950_attn2d_build_ctx_init(rocke_gfx950_attn2d_build_ctx_t* ctx,
                                               rocke_ir_builder_t* b,
                                               const rocke_attention_tiled_2d_spec_t* spec,
                                               const char* arch)
{
    if(ctx == NULL || b == NULL || spec == NULL)
        return false;
    memset(ctx, 0, sizeof(*ctx));

    if(arch == NULL)
        arch = "gfx950"; /* Python default */

    ctx->b = b;
    ctx->spec = spec;
    ctx->arch = arch;

    /* The shared spec struct carries the gfx942 direct K/V read knobs, which
     * the gfx950 Python spec cannot be constructed with; refuse them before
     * anything is built. */
    if(!rocke_gfx950_attention_tiled_2d_spec_check_no_kv_hbm_direct(b, spec))
        return false;

    /* The spec's __post_init__ rules, which Python runs when the spec is
     * constructed, before any build gate. */
    {
        char reason[ROCKE_ERR_MSG_CAP];
        const rocke_status_t st
            = rocke_gfx950_attention_tiled_2d_validate_spec(spec, reason, sizeof(reason));
        if(st != ROCKE_OK)
            rocke_g950_fail(b, st, reason);
    }

    /* ---- require_tiled_attention_arch(arch) (Py748) ---- */
    if(!rocke_require_tiled_attention_arch(b, arch))
        return false;

    /* ---- dtype gate (Py750) ---- */
    if(!(rocke_g950_streq(spec->dtype, "fp16") || rocke_g950_streq(spec->dtype, "bf16")))
    {
        rocke_g950_fail(b, ROCKE_ERR_NOTIMPL, "tiled 2D kernel supports fp16/bf16");
    }
    const rocke_type_t* dtype = rocke_attention_tiled_2d_spec_dtype_ir(spec);
    ctx->dtype = dtype;

    if(spec->use_softmax_mfma_interleave && spec->use_sched_barrier)
    {
        /* The builder's own ValueError, not a spec __post_init__ rule: Python's
         * build_unified_attention_2d_tiled raises it while it reads the
         * scheduling levers. The two levers steer the post-RA scheduler in
         * opposite directions, so enabling both is refused before the ctx copy. */
        rocke_g950_fail(b,
                        ROCKE_ERR_VALUE,
                        "use_softmax_mfma_interleave and use_sched_barrier are mutually "
                        "exclusive (they steer the post-RA scheduler in opposite directions)");
    }
    /* gfx950 does NOT pre-resolve a catalog atom or ArchTarget in the prologue
     * (the kv_body calls mfma_32x32x16_for_dtype / mfma_16x16x32_for_dtype
     * directly). Leave ctx->target / ctx->qk_atom NULL, matching Python. */

    /* ---- ALL-CAPS geometry constants (Py754-767) ---- */
    const int HD = spec->head_size;
    const int T = rocke_attention_tiled_2d_spec_tile_size_eff(spec);
    const int BS = spec->block_size;
    const int N_BLOCKS_PER_TILE = rocke_attention_tiled_2d_spec_n_blocks_per_tile(spec);
    const int BLOCK_M = rocke_attention_tiled_2d_spec_block_m(spec);
    const int BLOCK_Q = rocke_attention_tiled_2d_spec_block_q(spec);
    const int NQK = rocke_attention_tiled_2d_spec_num_queries_per_kv(spec);
    const int NUM_KV = spec->num_kv_heads;
    const int SLIDING_WINDOW = spec->sliding_window;

    ctx->HD = HD;
    ctx->T = T;
    ctx->BS = BS;
    ctx->N_BLOCKS_PER_TILE = N_BLOCKS_PER_TILE;
    ctx->BLOCK_M = BLOCK_M;
    ctx->BLOCK_Q = BLOCK_Q;
    ctx->VALID_ROWS = BLOCK_Q * NQK;
    ctx->NQK = NQK;
    ctx->NUM_KV = NUM_KV;
    ctx->SLIDING_WINDOW = SLIDING_WINDOW;
    ctx->USE_SOFTCAP = spec->has_softcap;
    ctx->USE_SINKS = spec->use_sinks;
    ctx->USE_ALIBI = spec->use_alibi;
    ctx->USE_QQ_BIAS = spec->use_qq_bias;
    ctx->USE_ADDITIVE_BIAS = spec->use_additive_bias;
    ctx->ALIBI_MODE = rocke_gfx950_attn2d_resolve_alibi_mode(spec);
    ctx->ALIBI_INVARIANT = ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_PRE_QK_INVARIANT;
    ctx->ALIBI_PRE_QK = ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_PRE_QK || ctx->ALIBI_INVARIANT;

    /* transposed-softmax + experimental predicate aliases (Py768-777). */
    ctx->TRANSPOSED_SCALAR_STATE = spec->use_transposed_scalar_state;
    ctx->TRANSPOSED_INVARIANT_HOIST = spec->use_transposed_invariant_hoist;
    ctx->TRANSPOSED_MASK_ONCE = spec->use_transposed_mask_once;
    ctx->TRANSPOSED_HALF_LOCAL_PV = spec->use_transposed_half_local_pv;
    ctx->SKIP_LEGACY_QREG = spec->use_mfma32_skip_legacy_qreg;
    ctx->TRANSPOSED_MASK_LIMIT = spec->use_transposed_mask_limit;
    ctx->GROUPED_KV2 = spec->use_grouped_kv2_softmax;
    ctx->FAST_PAGED_KV_DESC = spec->use_fast_paged_kv_desc;
    ctx->I64_KV_ADDR = spec->use_i64_kv_addr;
    ctx->EARLY_V_SCHEDULE = spec->use_early_v_schedule;
    ctx->AGPR_ALLOC_ZERO = spec->use_agpr_alloc_zero;
    ctx->K_SINGLE_BUFFER = spec->use_k_single_buffer; /* K single-buffer */
    ctx->V_DOUBLE_BUF = spec->use_v_double_buffer;
    ctx->STAGGER_ITER_WAIT = spec->use_staggered_iter_wait;
    ctx->RING3 = spec->kv_ring_depth == 3;
    ctx->Q_REREAD = spec->use_q_reread;
    ctx->USE_SCHED_BARRIER = spec->use_sched_barrier;
    ctx->SCHED_BARRIER_MASK = spec->sched_barrier_mask;
    ctx->USE_SOFTMAX_INTERLEAVE = spec->use_softmax_mfma_interleave;
    ctx->SOFTMAX_INTERLEAVE_MODE = spec->softmax_interleave_mode;
    ctx->SOFTMAX_INTERLEAVE_GROUPS = spec->softmax_interleave_groups;

    /* ---- fp8 K/V cache predicates (Py783-797) ---- */
    const bool KV_FP8 = rocke_g950_streq(spec->kv_storage_dtype, "fp8e4m3");
    const bool FP8_MFMA_QK = KV_FP8 && spec->use_fp8_mfma_qk;
    const bool FP8_MFMA_PV = KV_FP8 && spec->use_fp8_mfma_pv;
    /* FP8_NATIVE_QK is the documented dead path (always False, Py793). */
    const bool FP8_NATIVE_QK = false;
    ctx->KV_FP8 = KV_FP8;
    ctx->FP8_MFMA_QK = FP8_MFMA_QK;
    ctx->FP8_MFMA_PV = FP8_MFMA_PV;
    ctx->REGISTER_PV = spec->use_register_pv;
    ctx->TRANSPOSED_QK_32X32 = spec->use_transposed_qk_32x32;

    const int KV_BYTES = KV_FP8 ? 1 : 2;
    ctx->KV_BYTES = KV_BYTES;
    ctx->kv_io_dtype = KV_FP8 ? rocke_fp8e4m3() : dtype;
    /* kv_cache_aux = cache_policy_from_name(spec.kv_cache_policy). The gfx950
     * kernel uses the spec's kv_cache_policy for the cache hint. */
    rocke_cache_policy_t kv_cache_bits;
    if(!rocke_cache_policy_from_name(spec->kv_cache_policy, &kv_cache_bits))
        rocke_g950_fail(
            b, ROCKE_ERR_VALUE, "kv_cache_policy must be one of {all, global, stream, nt}");
    ctx->kv_cache_aux = (int)kv_cache_bits;

    /* ---- 32x32 umbrella + QK/PV MFMA geometry (Py799-819) ---- */
    const bool USE_MFMA_32X32 = spec->use_mfma_32x32;
    ctx->USE_MFMA_32X32 = USE_MFMA_32X32;

    const int MFMA_N = ROCKE_ATTN_TILED_2D_MFMA_N; /* 16 */
    const int QK_MFMA_N = USE_MFMA_32X32 ? 32 : MFMA_N;
    const int QK_K_STEP = USE_MFMA_32X32 ? 16 : 32;
    const int PV_K_STEP = (T % 32 == 0) ? 32 : 16;
    const int QK_K_ITERS = HD / QK_K_STEP;
    const int QK_N_TILES = T / QK_MFMA_N;
    const int PV_K_ITERS = T / PV_K_STEP;
    const int PV_N_TILES = HD / MFMA_N;
    ctx->QK_MFMA_N = QK_MFMA_N;
    ctx->QK_K_STEP = QK_K_STEP;
    ctx->PV_K_STEP = PV_K_STEP;
    ctx->QK_K_ITERS = QK_K_ITERS;
    ctx->QK_N_TILES = QK_N_TILES;
    ctx->PV_K_ITERS = PV_K_ITERS;
    ctx->PV_N_TILES = PV_N_TILES;

    /* ---- threads / wave / async-DMA width (Py821-839) ---- */
    const int NUM_WARPS = spec->num_warps;
    const int WAVE = 64;
    const int THREADS = NUM_WARPS * WAVE;
    ctx->NUM_WARPS = NUM_WARPS;
    ctx->WAVE = WAVE;
    ctx->THREADS = THREADS;

    /* gfx950 async-DMA (raw.ptr.buffer.load.lds) widths come from the attention
     * capability table, dwords {1,3,4}; the fp8 loader picks the widest of
     * them the tile bytes allow, so the clamp is the max. */
    ctx->ASYNC_LDS_MAX_DWORDS = rocke_attn_max_lds_dma_dwords("gfx950");
    ctx->ASYNC_LDS_MAX_BYTES_PER_LANE = ctx->ASYNC_LDS_MAX_DWORDS * 4;
    /* lane_half_base (tid * 8 halves) is written for 4-dword lanes. */
    if(ctx->ASYNC_LDS_MAX_DWORDS != 4)
    {
        char msg[160];
        snprintf(msg,
                 sizeof msg,
                 "gfx950 tiled 2D attention lane addressing assumes a 4-dword LDS-DMA "
                 "width; the capability table gives %d",
                 ctx->ASYNC_LDS_MAX_DWORDS);
        rocke_g950_fail(b, ROCKE_ERR_VALUE, msg);
    }

    const int BLOCK_M_PER_WARP = spec->block_m_per_warp;
    const int M_ATOMS_PER_WARP = BLOCK_M_PER_WARP / ROCKE_ATTN_TILED_2D_MFMA_M; /* /16 */
    const int REGS_PER_LANE = rocke_attention_tiled_2d_spec_regs_per_lane(spec);
    const int SOFTMAX_STATE_SLOTS
        = (USE_MFMA_32X32 && ctx->TRANSPOSED_QK_32X32 && ctx->TRANSPOSED_SCALAR_STATE)
              ? 1
              : REGS_PER_LANE;
    ctx->BLOCK_M_PER_WARP = BLOCK_M_PER_WARP;
    ctx->M_ATOMS_PER_WARP = M_ATOMS_PER_WARP;
    ctx->REGS_PER_LANE = REGS_PER_LANE;
    ctx->SOFTMAX_STATE_SLOTS = SOFTMAX_STATE_SLOTS;

    /* ---- kernel name + attrs (Py841-847) ---- *
     * The driver inited b with spec.kernel_name(); mirror that name. */
    ctx->name = (b->kernel != NULL) ? b->kernel->name : NULL;
    if(b->kernel != NULL)
    {
        rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", THREADS);
        if(spec->has_waves_per_eu)
            rocke_attr_set_int(b, &b->kernel->attrs, "waves_per_eu", spec->waves_per_eu);
        if(spec->use_agpr_alloc_zero)
        {
            /* (0, 0) -- serialized as the bare-int list l:[ i:0, i:0 ] */
            const int64_t agpr_zero[2] = {0, 0};
            rocke_attr_set_int_list(b, &b->kernel->attrs, "agpr_alloc", agpr_zero, 2);
        }
    }

    /* ---- parameter declarations (Py850-889) ---- */
    {
        rocke_param_opts_t o;
        const rocke_type_t* ptr_dt = rocke_ptr_type(b, dtype, "global");
        const rocke_type_t* ptr_kvio = rocke_ptr_type(b, ctx->kv_io_dtype, "global");
        const rocke_type_t* ptr_i32 = rocke_ptr_type(b, rocke_i32(), "global");
        const rocke_type_t* ptr_f32 = rocke_ptr_type(b, rocke_f32(), "global");

        memset(&o, 0, sizeof(o));
        o.noalias = true;
        o.noalias_set = true;
        o.writeonly = true;
        o.writeonly_set = true;
        o.align = 16;
        o.align_set = true;
        ctx->output = rocke_b_param(b, "output_ptr", ptr_dt, &o);

        memset(&o, 0, sizeof(o));
        o.noalias = true;
        o.noalias_set = true;
        o.readonly = true;
        o.readonly_set = true;
        o.align = 16;
        o.align_set = true;
        ctx->query = rocke_b_param(b, "query_ptr", ptr_dt, &o);
        ctx->key = rocke_b_param(b, "key_cache_ptr", ptr_kvio, &o);
        ctx->value = rocke_b_param(b, "value_cache_ptr", ptr_kvio, &o);

        memset(&o, 0, sizeof(o));
        o.readonly = true;
        o.readonly_set = true;
        o.align = 16;
        o.align_set = true;
        ctx->sinks = rocke_b_param(b, "sink_ptr", ptr_dt, &o);

        memset(&o, 0, sizeof(o));
        o.readonly = true;
        o.readonly_set = true;
        o.align = 4;
        o.align_set = true;
        ctx->block_tables = rocke_b_param(b, "block_tables_ptr", ptr_i32, &o);
        ctx->seq_lens = rocke_b_param(b, "seq_lens_ptr", ptr_i32, &o);
        ctx->alibi_slopes_ptr = rocke_b_param(b, "alibi_slopes_ptr", ptr_f32, &o);
        ctx->qq_bias_ptr = rocke_b_param(b, "qq_bias_ptr", ptr_f32, &o);
        ctx->cu_q = rocke_b_param(b, "query_start_len_ptr", ptr_i32, &o);

        ctx->scale_p = rocke_b_param(b, "scale", rocke_f32(), NULL);
        ctx->k_scale_p = rocke_b_param(b, "k_scale", rocke_f32(), NULL);
        ctx->v_scale_p = rocke_b_param(b, "v_scale", rocke_f32(), NULL);
        ctx->out_scale = rocke_b_param(b, "out_scale", rocke_f32(), NULL);
        ctx->softcap_p = rocke_b_param(b, "softcap", rocke_f32(), NULL);
        ctx->num_seqs_p = rocke_b_param(b, "num_seqs", rocke_i32(), NULL);
        ctx->bt_stride_p = rocke_b_param(b, "block_table_stride", rocke_i32(), NULL);
        ctx->qq_bias_stride0_p = rocke_b_param(b, "qq_bias_stride0", rocke_i32(), NULL);
        ctx->num_qh_p = rocke_b_param(b, "num_query_heads", rocke_i32(), NULL);
        ctx->num_kv_p = rocke_b_param(b, "num_kv_heads", rocke_i32(), NULL);
        ctx->sliding_window_p = rocke_b_param(b, "sliding_window", rocke_i32(), NULL);
        /* Appended only when on, so the bias-off ABI and IR are unchanged. */
        if(spec->use_additive_bias)
            ctx->additive_bias = rocke_declare_additive_bias_params(b);
        /* Trailing LSE output, after the additive-bias params as in Python.
         * Off -> no param, ABI unchanged. */
        if(spec->emit_lse)
        {
            memset(&o, 0, sizeof(o));
            o.noalias = true;
            o.noalias_set = true;
            o.writeonly = true;
            o.writeonly_set = true;
            o.align = 4;
            o.align_set = true;
            ctx->lse = rocke_b_param(b, "lse_ptr", ptr_f32, &o);
        }
    }

    /* ---- grid ids + wave decomposition (Py891-904) ---- */
    ctx->kv_head_idx = rocke_b_block_id_x(b);
    ctx->q_block_global_idx = rocke_b_block_id_y(b);
    if(spec->use_qblock_reverse)
    {
        /* Longest-first query blocks: y -> num_q_blocks - 1 - y, with the grid y
         * extent total_q // BLOCK_Q + num_seqs (sequenced to match Python). */
        rocke_value_t* total_q = rocke_b_global_load_i32(b, ctx->cu_q, ctx->num_seqs_p, 0);
        rocke_value_t* c_block_q = rocke_b_const_i32(b, BLOCK_Q);
        rocke_value_t* nqb = rocke_b_add(b, rocke_b_div(b, total_q, c_block_q), ctx->num_seqs_p);
        rocke_value_t* c_one = rocke_b_const_i32(b, 1);
        ctx->q_block_global_idx
            = rocke_b_sub(b, rocke_b_sub(b, nqb, c_one), ctx->q_block_global_idx);
    }
    ctx->tid = rocke_b_thread_id_x(b);

    if(NUM_WARPS == 1)
    {
        ctx->lane = ctx->tid;
        ctx->wave_id = NULL;
        ctx->wave_row_base = rocke_b_const_i32(b, 0);
    }
    else
    {
        ctx->lane = rocke_b_mod(b, ctx->tid, rocke_b_const_i32(b, WAVE));
        ctx->wave_id = rocke_b_div(b, ctx->tid, rocke_b_const_i32(b, WAVE));
        ctx->wave_row_base = rocke_b_mul(b, ctx->wave_id, rocke_b_const_i32(b, BLOCK_M_PER_WARP));
    }

    /* ---- seq lookup + Q-block geometry (Py906-925) ---- */
    {
        rocke_value_t* trip = rocke_binary_search_seq_idx_trip_count(b, ctx->num_seqs_p);
        ctx->seq_idx = rocke_binary_search_seq_idx_dyn(
            b, ctx->cu_q, ctx->q_block_global_idx, ctx->num_seqs_p, BLOCK_Q, trip, false);
    }
    ctx->cu_q_start = rocke_b_global_load_i32(b, ctx->cu_q, ctx->seq_idx, 0);
    ctx->cu_q_stop = rocke_b_global_load_i32(
        b, ctx->cu_q, rocke_b_add(b, ctx->seq_idx, rocke_b_const_i32(b, 1)), 0);
    ctx->cur_batch_q_len = rocke_b_sub(b, ctx->cu_q_stop, ctx->cu_q_start);
    ctx->q_block_start_idx = rocke_b_add(
        b, rocke_b_div(b, ctx->cu_q_start, rocke_b_const_i32(b, BLOCK_Q)), ctx->seq_idx);
    ctx->q_block_local_idx = rocke_b_sub(b, ctx->q_block_global_idx, ctx->q_block_start_idx);
    ctx->seq_len = rocke_b_global_load_i32(b, ctx->seq_lens, ctx->seq_idx, 0);
    ctx->context_len = spec->causal_top_left ? rocke_b_const_i32(b, 0)
                                             : rocke_b_sub(b, ctx->seq_len, ctx->cur_batch_q_len);

    ctx->qb_start_pos = rocke_b_mul(b, ctx->q_block_local_idx, rocke_b_const_i32(b, BLOCK_Q));
    {
        rocke_if_t f
            = rocke_b_scf_if(b, rocke_b_cmp_ge(b, ctx->qb_start_pos, ctx->cur_batch_q_len));
        rocke_b_region_enter(b, f.then_region);
        rocke_b_ret(b);
        rocke_b_region_leave(b);
    }

    /* ---- Acc_lds stripe geometry (Py952-959) ---- */
    const int OUT_STRIPE_COLS = (HD <= 64) ? 32 : HD;
    const int OUT_STRIPES = HD / OUT_STRIPE_COLS;
    ctx->OUT_STRIPE_COLS = OUT_STRIPE_COLS;
    ctx->OUT_STRIPES = OUT_STRIPES;

    /* ---- LDS dtypes / buffering / sizes (Py1021-1037) ---- */
    const rocke_type_t* K_LDS_DTYPE = FP8_MFMA_QK ? rocke_fp8e4m3() : dtype;
    const rocke_type_t* V_LDS_DTYPE = FP8_MFMA_PV ? rocke_fp8e4m3() : dtype;
    const rocke_type_t* P_LDS_DTYPE = FP8_MFMA_PV ? rocke_fp8e4m3() : dtype;
    ctx->K_LDS_DTYPE = K_LDS_DTYPE;
    ctx->V_LDS_DTYPE = V_LDS_DTYPE;
    ctx->P_LDS_DTYPE = P_LDS_DTYPE;

    const int Q_BYTES = BLOCK_M * HD * 2;
    const int K_LDS_ELEM_BYTES = rocke_type_eq(K_LDS_DTYPE, rocke_fp8e4m3()) ? 1 : 2;
    const int K_BUF_BYTES = T * HD * K_LDS_ELEM_BYTES;
    const int K_TOTAL_BYTES = 2 * K_BUF_BYTES; /* K_lds Q-alias region (2 slots worth) */
    ctx->Q_BYTES = Q_BYTES;
    ctx->K_LDS_ELEM_BYTES = K_LDS_ELEM_BYTES;
    ctx->K_BUF_BYTES = K_BUF_BYTES;
    /* K single-buffer -> 1 slot (halves K_lds so T=64 fits 2 WG/CU). */
    ctx->K_BUFS = ctx->K_SINGLE_BUFFER ? 1 : (ctx->RING3 ? 3 : 2);
    ctx->K_TOTAL_BYTES = K_TOTAL_BYTES;

    /* K_lds slab pad (Python: spec.kq_lds_pad_slab_rows): one wave's async-DMA slab
     * fills KQ_SLAB_ROWS rows, and the pad between slabs keeps the DMA write contiguous. */
    ctx->KQ_SLAB_ROWS = rocke_attention_tiled_2d_spec_kq_lds_pad_slab_rows(spec);
    ctx->KQ_LDS_PAD = ctx->KQ_SLAB_ROWS ? spec->kq_lds_pad_halves : 0;

    /* Python: Q_ALIAS_K = spec.q_staged_in_k_lds (not under a Q re-read, whose K
     * prefetch would overwrite an aliased Q, nor with Q gathered straight to VGPRs). */
    const bool Q_ALIAS_K = rocke_attention_tiled_2d_spec_q_staged_in_k_lds(spec);
    ctx->Q_DIRECT_REG = spec->use_q_direct_reg;
    const bool Q_USES_DUAL_SLOT = Q_ALIAS_K && (BLOCK_M > T);
    ctx->Q_DIRECT_GLOBAL = false; /* gfx950 has no Q_DIRECT_GLOBAL path */
    ctx->Q_ALIAS_K = Q_ALIAS_K;
    ctx->Q_USES_DUAL_SLOT = Q_USES_DUAL_SLOT;

    /* ---- K_lds smem_alloc (Py1038) ---- */
    if(ctx->KQ_LDS_PAD)
    {
        int shp[3] = {ctx->K_BUFS, T / ctx->KQ_SLAB_ROWS, ctx->KQ_SLAB_ROWS * HD + ctx->KQ_LDS_PAD};
        ctx->K_lds = rocke_b_smem_alloc(b, K_LDS_DTYPE, shp, 3, "Klds");
    }
    else
    {
        int shp[3] = {ctx->K_BUFS, T, HD}; /* 1 slot when K single-buffer */
        ctx->K_lds = rocke_b_smem_alloc(b, K_LDS_DTYPE, shp, 3, "Klds");
    }

    const int V_BUFS = ctx->V_DOUBLE_BUF ? 2 : 1;
    ctx->V_BUFS = V_BUFS;

    /* ---- V_lds smem_alloc (Py1040-1060) ---- */
    if(FP8_MFMA_PV)
    {
        const int N_STRIPES = HD / 16;
        ctx->N_STRIPES = N_STRIPES;
        int shp[4] = {V_BUFS, N_STRIPES, T, 16};
        ctx->V_lds = rocke_b_smem_alloc(b, V_LDS_DTYPE, shp, 4, "VldsStripe");
    }
    else
    {
        int shp[3] = {V_BUFS, T, HD};
        ctx->V_lds = rocke_b_smem_alloc(b, V_LDS_DTYPE, shp, 3, "Vlds");
    }

    /* ---- P_lds (Py1061-1076) ----
     * The transposed-32x32 path keeps P entirely in registers (softmax publish
     * is a no-op, PV reads PT32_n from registers), so P_lds was dead LDS there.
     * Drop the allocation to free the occupancy-limiting LDS at HD=128.
     * Mirrors attention_tiled_2d.py P_LDS_DEAD. */
    const bool P_LDS_DEAD = USE_MFMA_32X32 && ctx->TRANSPOSED_QK_32X32;
    if(!ctx->REGISTER_PV && !P_LDS_DEAD)
    {
        const int P_LDS_PAD = FP8_MFMA_PV ? 16 : 8;
        ctx->P_LDS_PAD = P_LDS_PAD;
        int shp[2] = {BLOCK_M, T + P_LDS_PAD};
        ctx->P_lds = rocke_b_smem_alloc(b, P_LDS_DTYPE, shp, 2, "Plds");
    }
    else
    {
        ctx->P_lds = NULL;
    }

    /* ---- fp8 K/V staging slabs (Py1095-1097) ---- */
    if(KV_FP8 && spec->use_fp8_mfma_qk)
    {
        int kshp[3] = {2, T, HD};
        int vshp[3] = {1, T, HD};
        ctx->K_fp8_lds = rocke_b_smem_alloc(b, rocke_fp8e4m3(), kshp, 3, "Kfp8lds");
        ctx->V_fp8_lds = rocke_b_smem_alloc(b, rocke_fp8e4m3(), vshp, 3, "Vfp8lds");
    }

    /* ---- Q_lds (Py1098-1104) ---- */
    if(ctx->Q_DIRECT_REG)
    {
        ctx->Q_lds = NULL;
    }
    else if(Q_ALIAS_K)
    {
        ctx->Q_lds = ctx->K_lds;
    }
    else
    {
        int shp[2] = {BLOCK_M, HD};
        ctx->Q_lds = rocke_b_smem_alloc(b, dtype, shp, 2, "Qlds");
    }

    /* ---- Acc_lds (Py1113) ---- */
    {
        int shp[2] = {BLOCK_M, OUT_STRIPE_COLS};
        ctx->Acc_lds = rocke_b_smem_alloc(b, dtype, shp, 2, "Aclds");
    }

    /* ---- PV transpose-LDS reader bind (Py1128) ---- *
     * TransposeLdsReader(K=PV_K_STEP, M=16).bind(b, lane). Cache the unbound
     * descriptor and the bound SSA view for every PV atom. */
    ctx->pv_tr_reader_desc = rocke_transpose_lds_reader_make(PV_K_STEP);
    ctx->pv_tr_reader = rocke_transpose_lds_reader_bind(b, &ctx->pv_tr_reader_desc, ctx->lane);

    /* ---- SSA constants (Py1131-1150) ---- *
     * Match Python's exact creation order: neg_inf, zero_f, one_f, rcp_ln2,
     * qk_scale, then sw_const. (pv_fp8_scale (Py1149) and z8 (Py1151) are
     * emitted by the consuming phases; they are not ctx-carried per the
     * internal contract.) */
    ctx->neg_inf_v = rocke_b_const_f32(b, -INFINITY); /* neg_inf (1132) */
    ctx->zero_f = rocke_b_const_f32(b, 0.0); /* zero_f  (1133) */
    ctx->one_f_v = rocke_b_const_f32(b, 1.0); /* one_f   (1134) */
    {
        const double rcp_ln2 = 1.4426950408889634;
        ctx->rcp_ln2_v = rocke_b_const_f32(b, rcp_ln2); /* rcp_ln2 (1135) */
        rocke_value_t* qk_scale = rocke_b_fmul(b, ctx->scale_p, ctx->rcp_ln2_v); /* (1136) */
        if(FP8_NATIVE_QK)
            qk_scale = rocke_b_fmul(b, qk_scale, ctx->k_scale_p);
        ctx->qk_scale_v = qk_scale;
    }
    /* pv_fp8_scale = fdiv(v_scale, 240.0) when FP8_MFMA_PV (line 1149). Hoisted
     * here so the SSA id matches Python; the PV epilogue reuses this value. */
    ctx->pv_fp8_scale_v
        = FP8_MFMA_PV ? rocke_b_fdiv(b, ctx->v_scale_p, rocke_b_const_f32(b, 240.0)) : NULL;
    ctx->sw_const_v = ctx->sliding_window_p; /* sw_const = rt["sliding_window"] */

    /* ---- acc geometry the epilogue aliases (Py1381-1382) ---- */
    ctx->ACC_N_TILES = USE_MFMA_32X32 ? (HD / 32) : PV_N_TILES;
    ctx->ACC_M_ATOMS = USE_MFMA_32X32 ? 1 : M_ATOMS_PER_WARP;
    ctx->ml_count = 2 * SOFTMAX_STATE_SLOTS;

    return rocke_ir_builder_ok(b);
}

/* ===================================================================== *
 *  build_unified_attention_2d_tiled(spec, arch="gfx950")  (lines 711-3818)
 *
 *  The driver: populate the shared build ctx via rocke_g950_build_ctx_init_local
 *  (the prologue), then run the phase functions in Python execution order and
 *  return b->kernel from the epilogue.
 * ===================================================================== */
rocke_kernel_def_t* rocke_gfx950_build_unified_attention_2d_tiled(
    rocke_ir_builder_t* b, const rocke_attention_tiled_2d_spec_t* spec, const char* arch)
{
    /* Boundary: catch any reject raised by the prologue (rocke_g950_fail ->
     * ckc::raise_status) and record it on the builder as status + message,
     * returning nullptr -- the legacy non-throwing contract for this entry. */
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        rocke_gfx950_attn2d_build_ctx_t ctx;
        rocke_kernel_def_t* kernel;

        if(b == NULL || spec == NULL)
            return NULL;

        /* Re-entrancy: clear every cross-build static this generator caches against
         * the previous build's (now-freed) arena before emitting build N. Without
         * this, the lazily-built _C32_DIST distribution and the REGISTER_PV scratch
         * carry dangling pointers from build N-1 into the new IR (a NULL operand to
         * warp_shuffle_xor on the second call). The generator is invoked once per
         * workspace-query and once per buildPlan, per graph, so this runs many times
         * per process. */
        rocke_attn2d_c32_dist_reset();
        rocke_gfx950_attn2d_reset_softmax_scratch();

        /* Prologue: arch/dtype gate, wide-atom geometry select, config derivation,
         * kernel + params, grid / seq-idx / Q-block geometry, LDS layout +
         * smem_alloc, PV TransposeLdsReader bind, SSA constants. On any reject it
         * sets b's sticky error and returns false. */
        memset(&ctx, 0, sizeof(ctx));
        if(!rocke_gfx950_attn2d_build_ctx_init(&ctx, b, spec, arch))
            return NULL;

        /* The emission order below mirrors the single linear Python emitter exactly
         * (the byte-identity contract is on the lowered .ll, so the IR op stream must
         * be produced in Python source order):
         *
         *   q_load (1153) -> tile bounds + softmax iter-arg inits (1220-1398) ->
         *   pre-loop K/V buffer descriptors + _issue_k/_issue_v (1402-2249) -> Q VGPR
         *   gather (2250-2382) -> tile-0 K prefetch + cur_buf carry (2383-2400) ->
         *   LICM hoist (2402-2481) -> kv_step (2482) -> scf.for KV loop -> epilogue.
         */

        /* 1. Cooperatively stage Q[BLOCK_M, HD] global -> LDS (Py1153-1215). */
        rocke_gfx950_attn2d_emit_q_load(&ctx);

        /* 2. max_seq_prefix_len -> tile_start/tile_end + lane decomposition +
         *    online-softmax m/l/acc carry inits + named iter_args (Py1220-1398). */
        rocke_gfx950_attn2d_emit_loop_bounds_and_inits(&ctx);

        /* 3. Pre-loop: build K/V buffer descriptors + the paged-KV byte descriptor
         *    DAG + the fp8/bf16 loaders (Py1402-2249). */
        rocke_gfx950_attn2d_emit_preloop(&ctx);

        /* 4. Gather the per-lane Q MFMA A-operand to VGPRs (Py2250-2382). */
        rocke_gfx950_attn2d_emit_q_gather(&ctx);

        /* 5. tile-0 K prefetch into buffer 0 + ("cur_buf", 0) carry append
         *    (Py2383-2400). */
        rocke_gfx950_attn2d_emit_preloop_prefetch(&ctx);

        /* 6. LICM hoist of the per-reg row/pos/head/mask invariants (Py2402-2481). */
        rocke_gfx950_attn2d_emit_licm_hoist(&ctx);

        /* 7. kv_step const (Py2482). */
        rocke_gfx950_attn2d_emit_kv_step(&ctx);

        /* 8. KV-loop: build the scf.for over [tile_start, tile_end) with the named
         *    online-softmax carry and run one full KV-tile body inside it.
         *    drive_kv_loop returns the loop handle whose results are the rewritten
         *    carry the epilogue consumes; mirror them into ctx.out_carry. */
        rocke_for_t kvloop = rocke_gfx950_attn2d_drive_kv_loop(&ctx);
        if(kvloop.op != NULL)
        {
            int i;
            for(i = 0; i < kvloop.op->num_results; ++i)
                ctx.out_carry[i] = kvloop.op->results[i];
            ctx.out_carry_count = kvloop.op->num_results;
        }

        /* 9. Epilogue: drain async copies, read loop results, normalize + store;
         *    returns b->kernel on success (Py3585-3818). */
        kernel = rocke_gfx950_attn2d_emit_epilogue(&ctx);

        return rocke_ir_builder_ok(b) ? kernel : NULL;
    });
}

/* ===================================================================== *
 *  spec.kernel_name()  (Python lines 545-585), needed by the _new wrapper.
 * ===================================================================== */
static rocke_status_t rocke_g950_attn2d_kernel_name(const rocke_attention_tiled_2d_spec_t* s,
                                                    char* out,
                                                    size_t out_cap)
{
    char d_buf[32], b_buf[32], t_buf[32], hkv_buf[64], fhkv_buf[64], kv_buf[64];
    char sw_buf[32], w_buf[32], mw_buf[32], schedb_buf[32], smxil_buf[32], ring_buf[32];
    char rb_buf[32], alibi_buf[8];
    int nqh, nkv;

    if(s == NULL || out == NULL)
        return ROCKE_ERR_VALUE;

    nqh = s->num_query_heads;
    nkv = s->num_kv_heads;
    /* The name carries the GQA ratio; reject a spec it cannot be formed for. */
    if(nkv <= 0)
        return ROCKE_ERR_VALUE;
    /* An ALiBi kernel names its resolved mode. An unknown mode names no token
     * here: the build refuses it with the Python __post_init__ message. */
    {
        const char* alibi_token
            = rocke_attn_alibi_mode_token(rocke_gfx950_attn2d_resolved_alibi_mode(s));
        if(alibi_token != NULL)
            snprintf(alibi_buf, sizeof(alibi_buf), "am%s", alibi_token);
        else
            alibi_buf[0] = '\0';
    }

    snprintf(d_buf, sizeof(d_buf), "d%d", s->head_size);
    snprintf(b_buf, sizeof(b_buf), "b%d", s->block_size);
    if(rocke_attention_tiled_2d_spec_n_blocks_per_tile(s) != 1)
        snprintf(t_buf, sizeof(t_buf), "t%d", rocke_attention_tiled_2d_spec_tile_size_eff(s));
    else
        t_buf[0] = '\0';
    /* Head counts are kernargs; only the GQA ratio is baked. */
    snprintf(hkv_buf, sizeof(hkv_buf), "g%d", nqh / nkv);
    /* Except on the fast paged-KV descriptor path, whose shifts bake them. */
    if(s->use_fast_paged_kv_desc)
        snprintf(fhkv_buf, sizeof(fhkv_buf), "h%dkv%d", nqh, nkv);
    else
        fhkv_buf[0] = '\0';
    if(s->kv_storage_dtype)
        snprintf(kv_buf, sizeof(kv_buf), "kv%s", s->kv_storage_dtype);
    else
        kv_buf[0] = '\0';
    /* The window size is a kernarg; only whether the body masks one is baked. */
    if(s->sliding_window > 0)
        snprintf(sw_buf, sizeof(sw_buf), "sw");
    else
        sw_buf[0] = '\0';
    if(s->right_bound < 0)
        snprintf(rb_buf, sizeof(rb_buf), "rbu");
    else if(s->right_bound > 0)
        snprintf(rb_buf, sizeof(rb_buf), "rb%d", s->right_bound);
    else
        rb_buf[0] = '\0';
    if(s->num_warps != 1)
        snprintf(w_buf, sizeof(w_buf), "w%d", s->num_warps);
    else
        w_buf[0] = '\0';
    if(s->block_m_per_warp != 16)
        snprintf(mw_buf, sizeof(mw_buf), "mw%d", s->block_m_per_warp);
    else
        mw_buf[0] = '\0';
    if(s->use_sched_barrier)
        snprintf(schedb_buf, sizeof(schedb_buf), "schedb%d", s->sched_barrier_mask);
    else
        schedb_buf[0] = '\0';
    if(s->kv_ring_depth != 2)
        snprintf(ring_buf, sizeof(ring_buf), "ring%d", (int)s->kv_ring_depth);
    else
        ring_buf[0] = '\0';
    /* smxil<mode>[g<groups> for mode 2] -- mirrors Python kernel_name(). */
    if(s->use_softmax_mfma_interleave)
    {
        if(s->softmax_interleave_mode == 2)
            snprintf(smxil_buf,
                     sizeof(smxil_buf),
                     "smxil%dg%d",
                     s->softmax_interleave_mode,
                     s->softmax_interleave_groups);
        else
            snprintf(smxil_buf, sizeof(smxil_buf), "smxil%d", s->softmax_interleave_mode);
    }
    else
        smxil_buf[0] = '\0';

    {
        const char* parts[] = {
            d_buf,
            b_buf,
            t_buf,
            hkv_buf,
            fhkv_buf,
            s->dtype ? s->dtype : "",
            kv_buf,
            /* i64 K/V addressing changes the loaders, so it is a distinct kernel. */
            s->use_i64_kv_addr ? "i64" : "",
            s->use_sinks ? "sinks" : "",
            sw_buf,
            s->has_softcap ? "softcap" : "",
            s->use_alibi ? "alibi" : "",
            s->use_qq_bias ? "qqb" : "",
            s->use_additive_bias ? "addb" : "",
            s->causal_top_left ? "tl" : "",
            rb_buf,
            w_buf,
            mw_buf,
            s->use_mfma_32x32 ? "mfma32" : "",
            s->use_transposed_qk_32x32 ? "stqk" : "",
            s->use_transposed_scalar_state ? "s1" : "",
            s->use_transposed_mask_once ? "mask1" : "",
            s->use_transposed_invariant_hoist ? "hoist" : "",
            s->use_transposed_half_local_pv ? "hlpv" : "",
            s->use_mfma32_skip_legacy_qreg ? "skipqreg" : "",
            s->use_transposed_mask_limit ? "mlim" : "",
            s->use_grouped_kv2_softmax ? "gkv2" : "",
            s->use_fast_paged_kv_desc ? "fastkvdesc" : "",
            s->use_early_v_schedule ? "earlyv" : "",
            s->use_v_double_buffer ? "vdbuf" : "",
            s->use_k_single_buffer ? "ksb" : "", /* K single-buffer */
            s->use_mask_phase_split ? "mphsplit" : "",
            ring_buf,
            s->use_staggered_iter_wait ? "stgw" : "",
            schedb_buf,
            smxil_buf,
            s->use_q_reread ? "qrr" : "",
            s->use_q_direct_reg ? "qdreg" : "", /* Q direct-reg */
            s->use_agpr_alloc_zero ? "agpr0" : "",
            s->use_fp8_mfma_qk ? "fp8mfma" : "",
            s->use_fp8_mfma_pv ? "fp8pv" : "",
            s->use_register_pv ? "regpv" : "",
            s->use_qblock_reverse ? "qrev" : "",
            s->emit_lse ? (s->lse_head_major ? "lsehm" : "lse") : "",
            alibi_buf,
        };
        size_t num_parts = sizeof(parts) / sizeof(parts[0]);
        return rocke_kernel_name_join(
            "rocke_uattn2d_tiled", parts, num_parts, NULL, NULL, 0, out, out_cap, NULL);
    }
}

/* ===================================================================== *
 *  _new convenience: init builder via spec.kernel_name(), then build.
 * ===================================================================== */
rocke_kernel_def_t* rocke_gfx950_build_unified_attention_2d_tiled_new(
    rocke_ir_builder_t* b, const rocke_attention_tiled_2d_spec_t* spec, const char* arch)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char kname[1024];
        char why[160];
        if(b == NULL || spec == NULL)
            return NULL;
        /* Init before anything can fail: the lower convenience reads and frees
         * `b` whatever this returns. */
        if(rocke_ir_builder_init(b, "") != ROCKE_OK)
            return NULL;
        if(!rocke_attention_check_head_counts(
               spec->num_query_heads, spec->num_kv_heads, why, sizeof(why)))
            ckc::raise_status(ROCKE_ERR_VALUE, why);
        if(rocke_g950_attn2d_kernel_name(spec, kname, sizeof(kname)) != ROCKE_OK)
            ckc::raise_status(ROCKE_ERR_VALUE, "tiled 2D kernel_name encode failed");
        b->kernel->name = rocke_arena_strdup(&b->arena, kname);
        if(b->kernel->name == NULL)
            ckc::raise_status(ROCKE_ERR_OOM, "tiled 2D kernel name OOM");
        return rocke_gfx950_build_unified_attention_2d_tiled(b, spec, arch);
    });
}

/* ===================================================================== *
 *  build -> lower convenience.
 * ===================================================================== */
rocke_status_t
    rocke_gfx950_attention_tiled_2d_lower_to_llvm(const rocke_attention_tiled_2d_spec_t* spec,
                                                  const char* arch,
                                                  rocke_llvm_flavor_t flavor,
                                                  char** out_ll,
                                                  char* err,
                                                  size_t err_cap)
{
    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel;
    rocke_status_t st;

    if(out_ll != NULL)
        *out_ll = NULL;
    if(spec == NULL || out_ll == NULL)
    {
        rocke_g950_set_err(err, err_cap, "lower_to_llvm: null spec/out");
        return ROCKE_ERR_VALUE;
    }

    kernel = rocke_gfx950_build_unified_attention_2d_tiled_new(&b, spec, arch);
    if(kernel == NULL)
    {
        st = rocke_ir_builder_status(&b);
        rocke_g950_set_err(err, err_cap, rocke_ir_builder_error(&b));
        rocke_ir_builder_free(&b);
        return (st == ROCKE_OK) ? ROCKE_ERR_VALUE : st;
    }

    st = rocke_lower_kernel_to_llvm_ex(
        kernel, flavor, arch ? arch : "gfx950", out_ll, err, err_cap);
    rocke_ir_builder_free(&b);
    return st;
}
