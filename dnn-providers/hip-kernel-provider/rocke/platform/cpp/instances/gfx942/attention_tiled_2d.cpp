// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * helper_helper_rocke.instances.gfx942.attention_tiled_2d.c -- C99 port of the
 * task-named symbols from rocke/instances/gfx942/attention_tiled_2d.py.
 *
 * Ported: UnifiedAttention2DTiledSpec (-> rocke_attention_tiled_2d_spec_t +
 * default/validate/derived-property helpers), the build-head config derivation
 * (-> rocke_unified_attention_2d_tiled_config_from_spec), _mfma_32x32_c_row /
 * _mfma_32x32_c_col. The kernel build entry lives in the attention_tiled_2d_*
 * part-files.
 *
 * The two 32x32 C helpers reproduce the Python builder-call sequence
 * byte-faithfully: same div/mod constants, same calculate_x ys/ps wiring, same
 * trailing add for the N-tile base. _C32_DIST (built once at Python module
 * import from make_static_tile_distribution(make_c_warp_dstr_encoding(
 * MfmaAtom.f16_32x32x16()))) is reproduced as a lazily-built, process-lifetime
 * cached distribution off rocke_mfma_atom("f16", 32, 32, 16).
 *
 * Lifetime: every IR node is arena-owned (rocke_ir_builder_t.arena). Nothing is
 * freed individually. The cached _C32_DIST is built on the first call's builder
 * arena and is dtype-independent host-side analysis state (the Python caches it
 * at module scope). Because the C builder/arena is freed at the end of each
 * build, the cache is per-build (not process-lifetime): rocke_attn2d_c32_dist_reset()
 * clears it at every build entry so build N+1 never reads build N's freed arena.
 *
 * Error model: pure helpers return a sentinel (NULL/false); builder variants
 * latch the first Python ValueError/NotImplementedError onto the sticky-error
 * IRBuilder and return the sentinel. A dead/NULL builder is a no-op.
 */

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "rocke/error.hpp"
#include "rocke/helper_helper_rocke.instances.gfx942.attention_tiled_2d.h"
#include "rocke/helper_rocke.helpers.attention_band.h" /* rocke_is_sliding_window_below_i32_far */
#include "rocke/helper_rocke.instances.common._attention_alibi.h"
#include "rocke/helper_rocke.instances.common.attention_tiled_2d_rules.h" /* shared tiled-2D spec rules */
#include "rocke/instance_attention_unified_internal.h" /* rocke_attn_unified_band_label */
#include "rocke/ir.h"

/* ------------------------------------------------------------- error latch */

/* Raise the failure as a ckc::Error (mirroring the Python `raise`); the public
 * entry boundary catches it and records status + message on the builder, so the
 * C ABI is unchanged. [[noreturn]] keeps the existing
 * `return (T*)rocke_attn2d_set_err(...)` call sites valid -- the cast/return is
 * simply never reached. */
[[noreturn]] static void*
    rocke_attn2d_set_err(rocke_ir_builder_t* b, rocke_status_t st, const char* fmt, ...)
{
    (void)b;
    char msg[ROCKE_ERR_MSG_CAP];
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    msg[sizeof(msg) - 1] = '\0';
    ckc::raise_status(st, msg);
}

static bool rocke_streq(const char* a, const char* c)
{
    if(a == NULL || c == NULL)
    {
        return a == c;
    }
    return strcmp(a, c) == 0;
}

const char*
    rocke_attention_tiled_2d_spec_resolved_alibi_mode(const rocke_attention_tiled_2d_spec_t* s)
{
    if(!s->use_alibi)
        return NULL;
    if(s->alibi_mode != NULL && strcmp(s->alibi_mode, "auto") != 0)
        return s->alibi_mode;
    if(s->use_transposed_mask_limit)
        return s->head_size == 64 ? "pre_qk_invariant" : "pre_qk";
    if(s->use_register_pv && !s->use_mfma_32x32x8)
        return "post_qk";
    /* The 16x16 path takes post_qk wherever the spec check admits it; KV block 32
     * keeps the add (post_qk measured slower there on one compiler). */
    if(s->block_m_per_warp == 16 && s->block_size != 32 && !s->has_softcap && !s->use_qq_bias)
        return "post_qk";
    return "post_score";
}

/* ------------------------------------------- direct K / V read refusal */
bool rocke_attention_tiled_2d_spec_check_no_kv_hbm_direct(rocke_ir_builder_t* b,
                                                          const rocke_attention_tiled_2d_spec_t* s,
                                                          const char* message_prefix,
                                                          const char* reason)
{
    if(b == NULL)
    {
        return false;
    }
    if(s == NULL)
    {
        rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "attention_tiled_2d spec is NULL");
        return false;
    }
    if(s->use_k_hbm_direct || s->use_v_hbm_direct)
    {
        rocke_attn2d_set_err(b,
                             ROCKE_ERR_VALUE,
                             "%s use_k_hbm_direct=%s, use_v_hbm_direct=%s, expected both "
                             "False: %s",
                             message_prefix,
                             s->use_k_hbm_direct ? "True" : "False",
                             s->use_v_hbm_direct ? "True" : "False",
                             reason);
        return false;
    }
    return true;
}

/* --------------------------------------------------------- __post_init__ */
/* Faithful reproduction of the gfx942 __post_init__ validation order/messages.
 * Returns false + latches ROCKE_ERR_VALUE on the first failing check. */
bool rocke_attention_tiled_2d_spec_validate(rocke_ir_builder_t* b,
                                            const rocke_attention_tiled_2d_spec_t* s)
{
    int block_m;
    int t_eff;

    /* Internal builder ops raise on failure, so a reachable builder here is
     * always in the OK state; only the NULL guard remains. */
    if(b == NULL)
    {
        return false;
    }
    if(s == NULL)
    {
        rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "attention_tiled_2d spec is NULL");
        return false;
    }

    if(s->block_size <= 0)
    {
        rocke_attn2d_set_err(
            b, ROCKE_ERR_VALUE, "block_size must be positive, got %d", s->block_size);
        return false;
    }

    /* The window literal and context_len + qb_start_pos - sliding_window are i32. */
    {
        char why[ROCKE_ERR_MSG_CAP];
        if(!rocke_is_sliding_window_below_i32_far(s->sliding_window, why, sizeof(why)))
        {
            rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "%s", why);
            return false;
        }
    }

    {
        char msg[ROCKE_ERR_MSG_CAP];
        const char* why = rocke_attn_alibi_check_mode(s->alibi_mode,
                                                      s->use_alibi,
                                                      s->has_softcap,
                                                      s->use_qq_bias,
                                                      "QQ",
                                                      (s->use_mfma_32x32 || s->use_mfma_32x32x8)
                                                          && !s->use_transposed_qk_32x32,
                                                      s->use_transposed_mask_limit,
                                                      msg,
                                                      sizeof(msg));
        if(why != NULL)
        {
            rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "%s", why);
            return false;
        }
    }

    /* The Python gfx942 spec has no band fields; only a hand-built C spec can
     * carry one, so this message has no Python counterpart. */
    if(s->causal_top_left || s->right_bound != 0)
    {
        char label[64];
        rocke_attn_unified_band_label(s->causal_top_left, s->right_bound, label, sizeof(label));
        rocke_attn2d_set_err(
            b, ROCKE_ERR_VALUE, "gfx942 tiled attention does not implement %s masks", label);
        return false;
    }
    {
        const char* why = rocke_attn_alibi_mask_reason(
            s->use_alibi, s->use_sinks, s->emit_lse, s->causal_top_left);
        if(why != NULL)
        {
            rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "%s", why);
            return false;
        }
    }

    /* gfx950-only experimental knobs rejected up front on gfx942, named in
     * Python's order.
     * NOTE: use_agpr_alloc_zero is NOT an ISA feature -- it is a backend codegen
     * hint ("amdgpu-agpr-alloc"="0,0" + -amdgpu-mfma-vgpr-form) that keeps MFMA
     * accumulators in VGPR. It is legal on the gfx942 wide x8 transposed path;
     * the detailed pairing guard below enforces that. So it is gated there, not
     * blanket-rejected here. */
    {
        const char* const names[] = {"use_mfma_32x32",
                                     "use_transposed_half_local_pv",
                                     "use_mfma32_skip_legacy_qreg",
                                     "use_grouped_kv2_softmax",
                                     "use_fp8_mfma_qk",
                                     "use_fp8_mfma_pv"};
        const bool on[] = {s->use_mfma_32x32,
                           s->use_transposed_half_local_pv,
                           s->use_mfma32_skip_legacy_qreg,
                           s->use_grouped_kv2_softmax,
                           s->use_fp8_mfma_qk,
                           s->use_fp8_mfma_pv};
        char knobs[256] = "";
        size_t len = 0;
        for(size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i)
        {
            if(on[i])
            {
                len += (size_t)snprintf(
                    knobs + len, sizeof(knobs) - len, "%s%s", len ? ", " : "", names[i]);
            }
        }
        if(len > 0)
        {
            /* All six knobs exceed ROCKE_ERR_MSG_CAP, so raise directly rather
             * than through rocke_attn2d_set_err's buffer. */
            char msg[512];
            snprintf(msg,
                     sizeof(msg),
                     "gfx942 tiled-2D attention supports only the narrow 16x16x16 default path "
                     "and the K=8 32x32x8 wide path; these are not available on gfx942: %s",
                     knobs);
            ckc::raise_status(ROCKE_ERR_VALUE, msg);
        }
    }

    /* The gfx942 Python spec has no additive-bias field. */
    if(s->use_additive_bias)
    {
        rocke_attn2d_set_err(
            b, ROCKE_ERR_VALUE, "use_additive_bias is not implemented on gfx942 yet");
        return false;
    }

    /* transposed orientation legal only in the x8 pairing. */
    if(s->use_transposed_qk_32x32 && !s->use_mfma_32x32x8)
    {
        rocke_attn2d_set_err(
            b, ROCKE_ERR_VALUE, "gfx942: use_transposed_qk_32x32 requires use_mfma_32x32x8");
        return false;
    }

    /* fp8 K/V cache is gfx950-only here. */
    if(s->kv_storage_dtype != NULL)
    {
        rocke_attn2d_set_err(b,
                             ROCKE_ERR_VALUE,
                             "gfx942 tiled-2D attention does not support the fp8 K/V cache "
                             "(its PV path uses ds_read_tr_b8, a gfx950-only transpose read)");
        return false;
    }

    if(!(s->num_warps == 1 || s->num_warps == 2 || s->num_warps == 4 || s->num_warps == 8))
    {
        rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "num_warps must be in {1, 2, 4, 8}");
        return false;
    }

    if(!(s->block_m_per_warp == 16 || s->block_m_per_warp == 32))
    {
        rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "block_m_per_warp must be in {16, 32}");
        return false;
    }

    t_eff = rocke_attention_tiled_2d_spec_tile_size_eff(s);

    if(s->use_mfma_32x32x8)
    {
        if(s->use_mfma_32x32)
        {
            rocke_attn2d_set_err(
                b, ROCKE_ERR_VALUE, "use_mfma_32x32x8 and use_mfma_32x32 are mutually exclusive");
            return false;
        }
        if(!(rocke_streq(s->dtype, "fp16") || rocke_streq(s->dtype, "bf16")))
        {
            /* The gfx942-legal K=8 32x32x8 atom exists for both f16 and bf16
             * (mfma_f32_32x32x8_{f16,bf16}); only the K=16 bf16 atom is
             * gfx950-only. Mirrors the Python use_mfma_32x32x8 dtype gate. */
            rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "use_mfma_32x32x8 requires fp16 or bf16");
            return false;
        }
        if(s->block_m_per_warp != 32)
        {
            rocke_attn2d_set_err(
                b, ROCKE_ERR_VALUE, "use_mfma_32x32x8 requires block_m_per_warp=32");
            return false;
        }
        if(t_eff % 32 != 0)
        {
            rocke_attn2d_set_err(
                b, ROCKE_ERR_VALUE, "use_mfma_32x32x8 requires tile_size_eff %% 32 == 0");
            return false;
        }
        if(s->head_size % 32 != 0)
        {
            rocke_attn2d_set_err(
                b, ROCKE_ERR_VALUE, "use_mfma_32x32x8 requires head_size %% 32 == 0");
            return false;
        }
    }

    /* transposed sub-knob dependencies (the rule both tiled-2D specs share). */
    {
        char reason[ROCKE_ERR_MSG_CAP];
        if(!rocke_attention_tiled_2d_validate_transposed_sub_knobs(s, reason, sizeof(reason)))
        {
            rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "%s", reason);
            return false;
        }
    }

    /* conflict-free V feed requires the transposed-x8 orientation. */
    if(s->use_conflict_free_v && !(s->use_mfma_32x32x8 && s->use_transposed_qk_32x32))
    {
        rocke_attn2d_set_err(
            b, ROCKE_ERR_VALUE, "use_conflict_free_v requires the transposed-x8 path");
        return false;
    }
    if(s->use_conflict_free_v_store && !(s->use_mfma_32x32x8 && s->use_transposed_qk_32x32))
    {
        rocke_attn2d_set_err(
            b, ROCKE_ERR_VALUE, "use_conflict_free_v_store requires the transposed-x8 path");
        return false;
    }
    if(s->use_conflict_free_v_store && s->use_conflict_free_v)
    {
        rocke_attn2d_set_err(b,
                             ROCKE_ERR_VALUE,
                             "use_conflict_free_v_store and use_conflict_free_v are "
                             "mutually exclusive");
        return false;
    }

    /* K single-buffer occupancy lever. */
    if(s->use_k_single_buffer)
    {
        if(!(s->use_mfma_32x32x8 && s->use_transposed_qk_32x32))
        {
            rocke_attn2d_set_err(b,
                                 ROCKE_ERR_VALUE,
                                 "use_k_single_buffer requires the transposed-x8 PV orientation "
                                 "(use_mfma_32x32x8 + use_transposed_qk_32x32)");
            return false;
        }
        if(!(rocke_streq(s->dtype, "fp16") || rocke_streq(s->dtype, "bf16")))
        {
            rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "use_k_single_buffer requires fp16 or bf16");
            return false;
        }
        block_m = rocke_attention_tiled_2d_spec_block_m(s);
        if(block_m > t_eff)
        {
            rocke_attn2d_set_err(b,
                                 ROCKE_ERR_VALUE,
                                 "use_k_single_buffer requires BLOCK_M <= tile_size so Q still "
                                 "aliases the single K slot (BLOCK_M=%d, tile_size=%d)",
                                 block_m,
                                 t_eff);
            return false;
        }
    }

    /* K sliced ring + ldsseq dependencies. */
    if(s->use_k_sliced_ring
       && !(s->use_mfma_32x32x8 && s->use_transposed_qk_32x32 && s->use_conflict_free_v_store))
    {
        rocke_attn2d_set_err(
            b, ROCKE_ERR_VALUE, "use_k_sliced_ring requires the transposed-x8 cfvst path");
        return false;
    }
    if(s->use_k_sliced_ring)
    {
        /* The ring is byte-size driven, so fp16 and bf16 (both 2-byte) are legal.
         * Mirrors the Python gate. */
        if(!(rocke_streq(s->dtype, "fp16") || rocke_streq(s->dtype, "bf16"))
           || !(s->head_size == 64 || s->head_size == 128) || (s->head_size % 32 != 0)
           || !(t_eff == 64 || t_eff == 128))
        {
            rocke_attn2d_set_err(b,
                                 ROCKE_ERR_VALUE,
                                 "use_k_sliced_ring requires fp16/bf16, head_size in {64,128}, "
                                 "T in {64,128}");
            return false;
        }
        if(!(s->ring_depth == 2 || s->ring_depth == 3))
        {
            rocke_attn2d_set_err(b,
                                 ROCKE_ERR_VALUE,
                                 "ring_depth must be 2 or 3 when use_k_sliced_ring is set "
                                 "(got %d)",
                                 s->ring_depth);
            return false;
        }
        /* The head dim must split into whole slices, or the last slice would read
         * past the K_lds row. */
        if(s->k_slice_hd <= 0 || (s->head_size % s->k_slice_hd) != 0)
        {
            rocke_attn2d_set_err(b,
                                 ROCKE_ERR_VALUE,
                                 "k_slice_hd must divide head_size=%d (got %d)",
                                 s->head_size,
                                 s->k_slice_hd);
            return false;
        }
        /* The ring runs on the 32x32x8 path, so the QK atom consumes 8 head-dim
         * elements per step and the schedule takes k_steps_per_group = k_slice_hd
         * / QK_K_STEP. Below one full step that floors to zero and the slice emits
         * no MFMA at all, which is why 8 is the floor rather than merely the
         * narrowest useful width. */
        if((s->k_slice_hd % 8) != 0)
        {
            rocke_attn2d_set_err(b,
                                 ROCKE_ERR_VALUE,
                                 "k_slice_hd must be a multiple of the QK k-step 8 (got %d)",
                                 s->k_slice_hd);
            return false;
        }
        /* A single group is a ring with nothing to pipeline: the prologue's second
         * issue and the in-loop prefetch are both skipped, yet ring_depth slots are
         * still allocated and only slot 0 is ever touched. Reject it rather than
         * reserve dead LDS. */
        if((s->head_size / s->k_slice_hd) < 2)
        {
            rocke_attn2d_set_err(b,
                                 ROCKE_ERR_VALUE,
                                 "k_slice_hd=%d gives k_groups=%d at head_size=%d; the ring "
                                 "needs at least 2 slices",
                                 s->k_slice_hd,
                                 s->head_size / s->k_slice_hd,
                                 s->head_size);
            return false;
        }
    }
    if(s->use_k_sliced_ldsseq && !s->use_k_sliced_ring)
    {
        rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "use_k_sliced_ldsseq requires use_k_sliced_ring");
        return false;
    }
    if(s->use_k_sliced_ldsseq && s->ring_depth != 3)
    {
        /* The CK LdsSeq slot maps are 3-slot layouts; they are undefined for the
         * depth-2 ring (only slots {0, 1} exist). */
        rocke_attn2d_set_err(b,
                             ROCKE_ERR_VALUE,
                             "use_k_sliced_ldsseq requires ring_depth == 3 (got %d)",
                             s->ring_depth);
        return false;
    }

    if(s->use_q_direct_global && !(s->use_mfma_32x32x8 && s->use_transposed_qk_32x32))
    {
        rocke_attn2d_set_err(
            b, ROCKE_ERR_VALUE, "use_q_direct_global currently targets transposed-x8");
        return false;
    }

    if(s->use_qk_pv_sched_group_barrier)
    {
        if(!(s->use_mfma_32x32x8 && s->use_transposed_qk_32x32))
        {
            rocke_attn2d_set_err(b,
                                 ROCKE_ERR_VALUE,
                                 "use_qk_pv_sched_group_barrier requires the transposed-x8 path "
                                 "(use_mfma_32x32x8 + use_transposed_qk_32x32)");
            return false;
        }
        if(!(rocke_streq(s->dtype, "fp16") || rocke_streq(s->dtype, "bf16")))
        {
            rocke_attn2d_set_err(
                b, ROCKE_ERR_VALUE, "use_qk_pv_sched_group_barrier requires fp16 or bf16");
            return false;
        }
        if(s->use_iglp_opt)
        {
            rocke_attn2d_set_err(b,
                                 ROCKE_ERR_VALUE,
                                 "use_qk_pv_sched_group_barrier is mutually exclusive with "
                                 "use_iglp_opt (iglp_opt owns the loop schedule)");
            return false;
        }
    }

    if(s->num_warps == 8 && s->block_m_per_warp == 32
       && !(s->use_q_direct_global && s->use_conflict_free_v_store))
    {
        rocke_attn2d_set_err(b,
                             ROCKE_ERR_VALUE,
                             "num_warps=8 with block_m_per_warp=32 requires "
                             "use_q_direct_global + use_conflict_free_v_store");
        return false;
    }

    rocke_cache_policy_t kv_cache_bits;
    if(!rocke_cache_policy_from_name(s->kv_cache_policy, &kv_cache_bits))
    {
        rocke_attn2d_set_err(
            b, ROCKE_ERR_VALUE, "kv_cache_policy must be one of {all, global, stream, nt}");
        return false;
    }

    /* A direct K or V read is an i32 offset into the one cache buffer resource,
     * so it cannot reach the pages past 2 GiB that i64 addressing exists for:
     * they would read as zero. */
    {
        const char* const hbm_names[] = {"use_k_hbm_direct", "use_v_hbm_direct"};
        const char* const operands[] = {"K", "V"};
        const bool hbm_on[] = {s->use_k_hbm_direct, s->use_v_hbm_direct};
        for(int i = 0; i < 2; ++i)
        {
            if(hbm_on[i] && s->use_i64_kv_addr)
            {
                rocke_attn2d_set_err(b,
                                     ROCKE_ERR_VALUE,
                                     "gfx942 tiled 2D spec failed - use_i64_kv_addr=True with "
                                     "%s=True, expected %s=False: the direct %s read is an i32 "
                                     "offset into one %s cache buffer resource, which cannot "
                                     "reach pages past 2 GiB",
                                     hbm_names[i],
                                     hbm_names[i],
                                     operands[i],
                                     operands[i]);
                return false;
            }
        }
    }

    if(s->use_k_hbm_direct)
    {
        if(!(s->use_mfma_32x32x8 && s->use_transposed_qk_32x32))
        {
            rocke_attn2d_set_err(b,
                                 ROCKE_ERR_VALUE,
                                 "use_k_hbm_direct requires transposed-x8 "
                                 "(use_mfma_32x32x8 + use_transposed_qk_32x32); "
                                 "the 16x16 QK loop always reads K_lds");
            return false;
        }
        if(s->use_k_sliced_ring)
        {
            rocke_attn2d_set_err(b,
                                 ROCKE_ERR_VALUE,
                                 "use_k_hbm_direct is mutually exclusive with use_k_sliced_ring");
            return false;
        }
        if(s->use_global_load_lds_k)
        {
            rocke_attn2d_set_err(
                b,
                ROCKE_ERR_VALUE,
                "use_k_hbm_direct is mutually exclusive with use_global_load_lds_k");
            return false;
        }
    }
    if(s->use_global_load_lds_k && s->kv_storage_dtype != NULL)
    {
        rocke_attn2d_set_err(
            b, ROCKE_ERR_VALUE, "use_global_load_lds_k v1 supports bf16/fp16 KV only");
        return false;
    }

    /* use_mfma32_skip_legacy_qreg, then the transposed-softmax VALU opts (rules
     * both tiled-2D specs share), then the fast descriptor's K/V read refusal:
     * the Python relative order. */
    {
        char reason[ROCKE_ERR_MSG_CAP];
        if(!rocke_attention_tiled_2d_validate_skip_legacy_qreg(s, reason, sizeof(reason))
           || !rocke_attention_tiled_2d_validate_transposed_softmax_valu_opts(
               s, reason, sizeof(reason)))
        {
            rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "%s", reason);
            return false;
        }
    }
    if(s->use_fast_paged_kv_desc
       && !(rocke_streq(s->dtype, "bf16") && s->kv_storage_dtype == NULL && s->head_size == 64
            && s->block_size == 32 && t_eff == 64 && s->num_query_heads == 64
            && s->num_kv_heads == 8 && s->num_warps == 4))
    {
        rocke_attn2d_set_err(b,
                             ROCKE_ERR_VALUE,
                             "use_fast_paged_kv_desc is restricted to bf16 h64kv8 "
                             "HD=64 BS=32 T=64 num_warps=4");
        return false;
    }
    if(s->use_fast_paged_kv_desc
       && !rocke_attention_tiled_2d_spec_check_no_kv_hbm_direct(
           b,
           s,
           "gfx942 tiled 2D spec failed - use_fast_paged_kv_desc=True with",
           "the direct K and V reads address the cache through the paged-KV "
           "descriptor, which the fast descriptor path does not build"))
    {
        return false;
    }

    /* use_agpr_alloc_zero detailed pairing guard (mirrors Python
     * attention_tiled_2d.py line 765). On gfx942 the R4_s1mask_hlpv family is
     * gfx950-only (use_mfma_32x32 / use_transposed_half_local_pv are rejected
     * above), so the only legal pairing here is the wide x8 transposed path. */
    if(s->use_agpr_alloc_zero)
    {
        const bool agpr0_r4_s1mask_hlpv
            = s->use_mfma_32x32 && s->use_transposed_qk_32x32 && s->use_transposed_scalar_state
              && s->use_transposed_mask_once && s->use_transposed_half_local_pv;
        const bool agpr0_wide_x8 = s->use_mfma_32x32x8 && s->use_transposed_qk_32x32;
        if(!(agpr0_r4_s1mask_hlpv || agpr0_wide_x8))
        {
            rocke_attn2d_set_err(b,
                                 ROCKE_ERR_VALUE,
                                 "use_agpr_alloc_zero currently targets the R4_s1mask_hlpv "
                                 "path or the wide x8 transposed path "
                                 "(use_mfma_32x32x8 + use_transposed_qk_32x32)");
            return false;
        }
    }

    /* The use_mfma_32x32 and fp8 K/V arms of the Python check are unreachable
     * here: both are rejected up front on gfx942. */
    if(s->use_register_pv)
    {
        if(!rocke_streq(s->dtype, "bf16"))
        {
            rocke_attn2d_set_err(
                b, ROCKE_ERR_VALUE, "use_register_pv v1 is restricted to dtype='bf16'");
            return false;
        }
        if(s->sliding_window > 0 || s->has_softcap)
        {
            rocke_attn2d_set_err(
                b, ROCKE_ERR_VALUE, "use_register_pv v1 requires no sliding window and no softcap");
            return false;
        }
        if(s->use_qq_bias)
        {
            rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "use_register_pv v1 does not support QQ bias");
            return false;
        }
    }

    if(s->has_tile_size && (s->tile_size <= 0 || s->tile_size % s->block_size != 0))
    {
        rocke_attn2d_set_err(b,
                             ROCKE_ERR_VALUE,
                             "tile_size must be a positive multiple of block_size "
                             "(got tile_size=%d, block_size=%d)",
                             s->tile_size,
                             s->block_size);
        return false;
    }

    return true;
}

/* --------------------------------------------- config-from-spec (build head) */

bool rocke_unified_attention_2d_tiled_config_from_spec(
    rocke_ir_builder_t* b,
    const rocke_attention_tiled_2d_spec_t* spec,
    rocke_unified_attention_2d_tiled_config_t* out)
{
    if(b == NULL)
    {
        return false;
    }
    if(spec == NULL || out == NULL)
    {
        rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "config_from_spec: NULL spec/out");
        return false;
    }

    /* __post_init__ runs at dataclass construction; reproduce it here. */
    if(!rocke_attention_tiled_2d_spec_validate(b, spec))
    {
        return false;
    }

    /* dtype gate (Python NotImplementedError). */
    if(!(rocke_streq(spec->dtype, "fp16") || rocke_streq(spec->dtype, "bf16")))
    {
        rocke_attn2d_set_err(b, ROCKE_ERR_NOTIMPL, "tiled 2D kernel supports fp16/bf16");
        return false;
    }

    memset(out, 0, sizeof(*out));

    out->HD = spec->head_size;
    out->T = rocke_attention_tiled_2d_spec_tile_size_eff(spec);
    out->BS = spec->block_size;
    out->N_BLOCKS_PER_TILE = rocke_attention_tiled_2d_spec_n_blocks_per_tile(spec);
    out->BLOCK_M = rocke_attention_tiled_2d_spec_block_m(spec);
    out->BLOCK_Q = rocke_attention_tiled_2d_spec_block_q(spec);
    out->NQK = rocke_attention_tiled_2d_spec_num_queries_per_kv(spec);
    out->NUM_KV = spec->num_kv_heads;
    out->NUM_QH = spec->num_query_heads;
    out->SLIDING_WINDOW = spec->sliding_window;
    out->USE_SOFTCAP = spec->has_softcap;
    out->USE_SINKS = spec->use_sinks;
    out->USE_ALIBI = spec->use_alibi;
    out->USE_QQ_BIAS = spec->use_qq_bias;

    out->KV_FP8 = rocke_streq(spec->kv_storage_dtype, "fp8e4m3");
    out->FP8_MFMA_QK = out->KV_FP8 && spec->use_fp8_mfma_qk;
    out->FP8_MFMA_PV = out->KV_FP8 && spec->use_fp8_mfma_pv;
    out->FP8_NATIVE_QK = false; /* documented dead path */
    out->KV_BYTES = out->KV_FP8 ? 1 : 2;

    out->USE_MFMA_32X32X8 = spec->use_mfma_32x32x8;
    out->USE_MFMA_32X32 = spec->use_mfma_32x32 || out->USE_MFMA_32X32X8;

    out->REGISTER_PV = spec->use_register_pv;
    out->TRANSPOSED_QK_32X32 = spec->use_transposed_qk_32x32;
    out->CONFLICT_FREE_V = spec->use_conflict_free_v;
    out->CONFLICT_FREE_V_STORE = spec->use_conflict_free_v_store;
    out->K_SINGLE_BUF = spec->use_k_single_buffer;

    out->dtype = rocke_attention_tiled_2d_spec_dtype_ir(spec);
    out->kv_io_dtype = out->KV_FP8 ? rocke_fp8e4m3() : out->dtype;

    return true;
}

/* ------------------------------------------------------ _C32_DIST (cached) */
/* make_static_tile_distribution(make_c_warp_dstr_encoding(MfmaAtom.f16_32x32x16()))
 * -- a host-side distribution the Python caches at module scope. Built lazily on
 * the first 32x32-C-helper call of a build.
 *
 * Re-entrancy: the cached rocke_tile_distribution_t (and all its inner nodes) is
 * arena-allocated off the *current build's* rocke_ir_builder. When that builder is
 * freed at the end of a build, this pointer dangles; reusing it on the next
 * build feeds freed memory into calculate_x. So the cache is per-build, not
 * process-lifetime: rocke_attn2d_c32_dist_reset() clears it at each build entry.
 * Concurrent native builders must not share pointers into each other's arenas. */
static thread_local const rocke_tile_distribution_t* g_c32_dist = NULL;

/* Re-entrancy reset: drop the dangling per-build cache before a new build. */
void rocke_attn2d_c32_dist_reset(void)
{
    g_c32_dist = NULL;
}

static const rocke_tile_distribution_t* rocke_attn2d_c32_dist(rocke_ir_builder_t* b)
{
    const rocke_mfma_atom_t* atom;
    const rocke_tile_distribution_encoding_t* enc;
    const rocke_tile_distribution_t* dist;

    if(g_c32_dist != NULL)
    {
        return g_c32_dist;
    }
    if(b == NULL)
    {
        return NULL;
    }

    atom = rocke_mfma_atom("f16", 32, 32, 16);
    if(atom == NULL)
    {
        rocke_attn2d_set_err(b, ROCKE_ERR_VALUE, "_C32_DIST: no f16 32x32x16 MFMA atom");
        return NULL;
    }
    enc = rocke_make_c_warp_dstr_encoding(b, atom);
    if(enc == NULL)
    {
        return NULL;
    }
    dist = rocke_make_static_tile_distribution(b, enc);
    if(dist == NULL)
    {
        return NULL;
    }
    g_c32_dist = dist;
    return g_c32_dist;
}

/* ------------------------------------------------ _mfma_32x32_c_row / _col */

rocke_value_t* rocke__mfma_32x32_c_row(rocke_ir_builder_t* b, rocke_value_t* lane, int elem_idx)
{
    const rocke_tile_distribution_t* dist;
    rocke_value_t* m_blk;
    rocke_value_t* n;
    rocke_value_t* ys[2];
    rocke_value_t* ps0[2];
    rocke_value_t* const* ps[1];
    int ps_counts[1];
    rocke_value_t* out_x[2];

    if(b == NULL)
    {
        return NULL;
    }
    /* if not (0 <= elem_idx < 16): raise ValueError */
    if(!(elem_idx >= 0 && elem_idx < 16))
    {
        return (rocke_value_t*)rocke_attn2d_set_err(
            b, ROCKE_ERR_VALUE, "mfma_32x32x16 elem_idx must be 0..15, got %d", elem_idx);
    }

    dist = rocke_attn2d_c32_dist(b);
    if(dist == NULL)
    {
        return NULL;
    }

    /* m_blk = b.div(lane, 32); n = b.mod(lane, 32) */
    m_blk = rocke_b_div(b, lane, rocke_b_const_i32(b, 32));
    n = rocke_b_mod(b, lane, rocke_b_const_i32(b, 32));

    /* y0 = const(elem_idx // 4); y1 = const(elem_idx % 4) */
    ys[0] = rocke_b_const_i32(b, (int64_t)(elem_idx / 4));
    ys[1] = rocke_b_const_i32(b, (int64_t)(elem_idx % 4));

    /* ps=[[m_blk, n]] */
    ps0[0] = m_blk;
    ps0[1] = n;
    ps[0] = ps0;
    ps_counts[0] = 2;

    /* row, _col = _C32_DIST.calculate_x(b, ys=[y0, y1], ps=[[m_blk, n]]) */
    if(!rocke_tile_distribution_calculate_x(b, dist, ys, 2, ps, ps_counts, 1, out_x, 2))
    {
        return NULL;
    }
    return out_x[0]; /* row */
}

rocke_value_t* rocke__mfma_32x32_c_col(rocke_ir_builder_t* b, rocke_value_t* lane, int n_tile32)
{
    const rocke_tile_distribution_t* dist;
    rocke_value_t* m_blk;
    rocke_value_t* n;
    rocke_value_t* ys[2];
    rocke_value_t* ps0[2];
    rocke_value_t* const* ps[1];
    int ps_counts[1];
    rocke_value_t* out_x[2];
    rocke_value_t* col;

    if(b == NULL)
    {
        return NULL;
    }

    dist = rocke_attn2d_c32_dist(b);
    if(dist == NULL)
    {
        return NULL;
    }

    /* m_blk = b.div(lane, 32); n = b.mod(lane, 32) */
    m_blk = rocke_b_div(b, lane, rocke_b_const_i32(b, 32));
    n = rocke_b_mod(b, lane, rocke_b_const_i32(b, 32));

    /* ys=[const(0), const(0)] */
    ys[0] = rocke_b_const_i32(b, 0);
    ys[1] = rocke_b_const_i32(b, 0);

    /* ps=[[m_blk, n]] */
    ps0[0] = m_blk;
    ps0[1] = n;
    ps[0] = ps0;
    ps_counts[0] = 2;

    /* _row, col = _C32_DIST.calculate_x(b, ys=[0, 0], ps=[[m_blk, n]]) */
    if(!rocke_tile_distribution_calculate_x(b, dist, ys, 2, ps, ps_counts, 1, out_x, 2))
    {
        return NULL;
    }
    col = out_x[1];

    /* if n_tile32 == 0: return col; else return add(const(n_tile32*32), col) */
    if(n_tile32 == 0)
    {
        return col;
    }
    return rocke_b_add(b, rocke_b_const_i32(b, (int64_t)(n_tile32 * 32)), col);
}

/* NOTE: the kernel build entry ``rocke_build_unified_attention_2d_tiled_scalar``
 * lives in the chunked instance part-files (attention_tiled_2d_public_entry_glue.cpp
 * drives the phase functions). This TU keeps only the host-side
 * spec/config/derivation helpers and the two 32x32 C-row/C-col helpers that the
 * part-files consume (rocke__mfma_32x32_c_row / rocke__mfma_32x32_c_col). */
