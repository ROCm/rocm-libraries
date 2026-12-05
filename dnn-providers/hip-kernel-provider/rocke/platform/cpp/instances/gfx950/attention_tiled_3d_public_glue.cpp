// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_gfx950_attention_tiled_3d_gfx950_attention_tiled_3d_public_glue.c --
 * PUBLIC entry + glue for the C99 chunked port of
 * rocke/instances/gfx950/attention_tiled_3d.py (arch gfx950, WIDE-K split-KV
 * 3D attention).
 *
 * SCOPE (this TU only):
 *   - The shared spec PODs' _default() / _validate() (__post_init__) and every
 *     @property accessor (num_queries_per_kv, block_m=16, block_q, tile_size,
 *     dtype_ir, kernel_name via kernel_name_join). These
 *     spec struct/default definitions are GUARDED against the gfx942 3D
 * header's duplicate definitions (the two arch ports share the identical frozen
 *     dataclass shape -- see the SHARED SPEC POD note in
 *     rocke/instance_gfx950_attention_tiled_3d.h). When the gfx942 3D header is
 *     ALSO present in the build, that sibling TU owns these symbols; this TU's
 *     copies are skipped via ROCKE_INSTANCE_GFX942_ATTENTION_TILED_3D_H.
 *     (Python lines 99-185, 958-982.)
 *   - supports_tiled_3d coverage gate (pure host predicate, static reasons,
 *     routed through validate_tiled_attention_arch).  (Python lines 188-250.)
 *   - rocke_gfx950_attention_tiled_3d_ctx_init + the two config_from_spec
 *     derivations (validate + arch gate + dtype gate + every ALL-CAPS const +
 *     load-feed asserts + C16_DIST build).  (Python lines 270-301, 1005-1012.)
 *   - The two PUBLIC build entries that drive ctx_init then call the phase fns
 *     in Python execution order. (build_unified_attention_3d_tiled 253-950 ;
 *     build_unified_attention_reduce_tiled 985-1164.)
 *   - The two build -> lower-to-.ll convenience fns (own/free an internal
 *     IRBuilder, malloc *out_ll).
 *
 * The phase functions (declare_params / emit_prologue / emit_early_zero_fill /
 * emit_q_to_lds / emit_loop_init / emit_async_infra / emit_softmax_loop /
 * emit_epilogue and the reduce declare_and_prologue / max_pass / combine_pass /
 * normalize_pass) and the inner IR helpers (mfma_16x16_c_row / the KV load
 * issuers) are PEERS implemented in sibling TUs (the segment + reduce body
 * buckets) and declared in rocke/instance_gfx950_attention_tiled_3d_internal.h.
 * This TU calls them through that header but does not implement them.
 *
 * GFX950 vs GFX942 deltas reproduced here: arch default "gfx950"; wide-K config
 * (QK_K_STEP=32, transposed QK + PV, ASYNC_LDS_DWORDS=4, HALVES_PER_LANE=8); no
 * wide-sync / invariant-hoist / wide-KV knobs; tile_size ignores the override;
 * the kernel_name carries no gfx942 suffix nor hoist/wkv parts; the segment
 * driver also calls emit_q_to_lds and emit_async_infra phases in Python order.
 *
 * ARCH GATE NOTE (validate_tiled_attention_arch). The Python validator
 * (instances/common/attention_arch.py) admits the gfx950 wide-K + ds_read_tr
 * path and the gfx942 narrow 16x16x16 strided-V path. The C arch surface
 * (rocke/helper_rocke.core.arch.h) exposes op_for_shape but not the
 * memory.has_ds_read_tr predicate, so the wide-K admission is reproduced via
 * the catalogued 16x16x32 f16 atom only (the canonical wide-K marker). The
 * fallback reason strings mirror the Python text byte-for-byte.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/arena.h" /* rocke_arena_strdup */
#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_from_gfx, op_for_shape    */
#include "rocke/helper_rocke.helpers.atoms.h" /* rocke_mfma_atom, make_c_warp_dstr_encoding */
#include "rocke/helper_rocke.helpers.distribution.h" /* make_static_tile_distribution            */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join                     */
#include "rocke/ir.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */
#include "rocke/lower_llvm.h"
/* SHARED SPEC POD ownership: the gfx942 and gfx950 3D ports share the byte-
 * identical rocke_unified_attention_3d_tiled_spec_t / _reduce_tiled_spec_t PODs
 * and their _default() builders. When both arch ports are linked together those
 * non-arch-prefixed symbols would collide. Including the gfx942 3D header first
 * defines ROCKE_INSTANCE_GFX942_ATTENTION_TILED_3D_H, which makes the gfx950
 * header skip the duplicate spec typedefs/decls and makes this TU skip the
 * duplicate _default() definitions below -- the gfx942 TU owns them. The
 * structs are byte-identical so the single shared definition is correct for
 * both. */
#include "rocke/error_boundary.hpp" /* ckc::guard_builder boundary shim */
#include "rocke/helper_rocke.instances.common._fmha_common.h" /* rocke_attention_check_head_counts */
#include "rocke/instance_gfx942_attention_tiled_3d.h"
#include "rocke/instance_gfx950_attention_tiled_3d.h"
#include "rocke/instance_gfx950_attention_tiled_3d_internal.h"

/* Module consts (Python module-level MFMA_M / MFMA_N). */
#define ROCKE_ATTN3D950_MFMA_M 16
#define ROCKE_ATTN3D950_MFMA_N 16
/* Async K/V feed: one wave64 CTA, 4 DWORDs (8 halves) per lane per async call;
 * every call is one vmcnt event, and the gfx950 vmcnt field is 6 bits. */
#define ROCKE_ATTN3D950_SEGMENT_THREADS 64
#define ROCKE_ATTN3D950_KV_HALVES_PER_LANE 8
#define ROCKE_ATTN3D950_KV_HALVES_PER_CALL \
    (ROCKE_ATTN3D950_SEGMENT_THREADS * ROCKE_ATTN3D950_KV_HALVES_PER_LANE)
#define ROCKE_ATTN3D950_MAX_VMCNT ((1 << 6) - 1)

/* ===================================================================== *
 *  small helpers
 * ===================================================================== */

static bool rocke_attn3d950_streq(const char* a, const char* b)
{
    if(a == NULL || b == NULL)
    {
        return a == b;
    }
    return strcmp(a, b) == 0;
}

/* Copy `msg` into (err, err_cap), NUL-terminated and truncated. No-op if err is
 * NULL / err_cap is 0. */
static void rocke_attn3d950_set_err_buf(char* err, size_t err_cap, const char* msg)
{
    size_t n;
    if(err == NULL || err_cap == 0)
    {
        return;
    }
    if(msg == NULL)
    {
        msg = "";
    }
    n = strlen(msg);
    if(n >= err_cap)
    {
        n = err_cap - 1;
    }
    memcpy(err, msg, n);
    err[n] = '\0';
}

/* True iff the target catalog has the narrow 16x16x16 f16 AND bf16 (a,a,fp32)
 * atom (_narrow_k_mfma_available). */
static bool rocke_attn3d950_narrow_k_available(const rocke_archtarget_t* t)
{
    const rocke_mmaop_t* f16
        = rocke_archtarget_op_for_shape(t, "mma", "f16", "f16", "fp32", 16, 16, 16, nullptr);
    const rocke_mmaop_t* bf16
        = rocke_archtarget_op_for_shape(t, "mma", "bf16", "bf16", "fp32", 16, 16, 16, nullptr);
    return f16 != NULL && bf16 != NULL;
}

/* True iff the target catalog has the wide-K 16x16x32 f16 atom
 * (_wide_k_mfma_available, the queryable half; the ds_read_tr cross-check is
 * not exposed by the C arch surface -- see the ARCH GATE NOTE above). */
static bool rocke_attn3d950_wide_k_available(const rocke_archtarget_t* t)
{
    return rocke_archtarget_op_for_shape(t, "mma", "f16", "f16", "fp32", 16, 16, 32, nullptr)
           != NULL;
}

/* validate_tiled_attention_arch(arch) gate (shared by supports + config). On
 * success returns true; on failure returns false and (when reason!=NULL)
 * points *reason at a static buffer holding the Python reason text. */
static bool rocke_attn3d950_validate_arch(const char* eff_arch,
                                          char* rbuf,
                                          size_t rcap,
                                          const char** reason)
{
    const rocke_archtarget_t* target = rocke_archtarget_from_gfx(eff_arch);
    if(target == NULL)
    {
        if(reason != NULL)
        {
            snprintf(rbuf, rcap, "\"unknown gfx target '%s'\"", eff_arch);
            *reason = rbuf;
        }
        return false;
    }
    if(rocke_attn3d950_wide_k_available(target))
    {
        return true; /* gfx950 wide-K + ds_read_tr path (ds_read_tr not queryable)
                  */
    }
    if(rocke_attn3d950_streq(eff_arch, "gfx942") && rocke_attn3d950_narrow_k_available(target))
    {
        return true;
    }
    if(reason != NULL)
    {
        snprintf(rbuf,
                 rcap,
                 "tiled attention requires either the wide-K MFMA atoms "
                 "(mfma_f32_16x16x32 / mfma_f32_32x32x16, gfx950) or, on a narrow "
                 "variant arch (gfx942), the 16x16x16 f16/bf16 atom; neither path "
                 "is available on %s",
                 eff_arch);
        *reason = rbuf;
    }
    return false;
}

/* ===================================================================== *
 *  SHARED SPEC POD -- _default / _validate / @property
 *
 *  These definitions are byte-identical across the gfx942 and gfx950 3D
 *  ports; when the gfx942 header is present it owns them (see the header's
 *  SHARED SPEC POD guard). The accessor / build / lower symbols below carry
 *  the gfx950_ prefix and are always defined here.
 * ===================================================================== */
#ifndef ROCKE_INSTANCE_GFX942_ATTENTION_TILED_3D_H

rocke_unified_attention_3d_tiled_spec_t rocke_unified_attention_3d_tiled_spec_default(void)
{
    rocke_unified_attention_3d_tiled_spec_t s;
    memset(&s, 0, sizeof(s));
    /* required fields stay zero/NULL (caller must set). Defaulted fields: */
    s.use_alibi = false;
    s.use_qq_bias = false;
    s.num_seqs = 0;
    s.has_waves_per_eu = false;
    s.waves_per_eu = 0;
    s.kv_storage_dtype = NULL;
    s.has_tile_size_override = false;
    s.tile_size_override = 0;
    s.use_invariant_hoist = false;
    s.use_wide_kv_load = false;
    s.use_i64_kv_addr = false;
    s.use_decode_grid = false;
    s.kv_cache_policy = "all";
    s.use_kv_lds_swizzle = false;
    s.use_wave_page_id_load = false;
    s.emit_lse = false;
    return s;
}

rocke_unified_attention_reduce_tiled_spec_t rocke_unified_attention_reduce_tiled_spec_default(void)
{
    rocke_unified_attention_reduce_tiled_spec_t s;
    memset(&s, 0, sizeof(s));
    s.has_waves_per_eu = false;
    s.waves_per_eu = 0;
    s.emit_lse = false;
    return s;
}

#endif /* !ROCKE_INSTANCE_GFX942_ATTENTION_TILED_3D_H (shared spec POD         \
          defaults) */

/* __post_init__: kv_storage_dtype must be None or 'fp8e4m3'. */
bool rocke_gfx950_unified_attention_3d_tiled_spec_validate(
    rocke_ir_builder_t* b, const rocke_unified_attention_3d_tiled_spec_t* s)
{
    if(b == NULL || !rocke_ir_builder_ok(b))
    {
        return false;
    }
    if(s == NULL)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "attention_tiled_3d spec is NULL");
        return false;
    }
    if(s->kv_storage_dtype != NULL && !rocke_attn3d950_streq(s->kv_storage_dtype, "fp8e4m3"))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "kv_storage_dtype must be None or 'fp8e4m3' (got '%s')",
                        s->kv_storage_dtype);
        return false;
    }
    rocke_cache_policy_t kv_cache_bits;
    if(!rocke_cache_policy_from_name(s->kv_cache_policy, &kv_cache_bits))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "kv_cache_policy must be one of all, global, stream, nt (got '%s')",
                        s->kv_cache_policy ? s->kv_cache_policy : "(null)");
        return false;
    }
    if(kv_cache_bits != ROCKE_CACHE_ALL && s->kv_storage_dtype != NULL)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "kv_cache_policy applies to fp16/bf16 KV storage only");
        return false;
    }
    if(s->use_kv_lds_swizzle && s->kv_storage_dtype != NULL)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "use_kv_lds_swizzle needs fp16/bf16 KV");
        return false;
    }
    /* The swizzle XORs a row's 16-byte chunk index with row % chunks, which
   * stays inside the row only for a power-of-two chunk count. */
    {
        const int chunks = s->head_size / 8;
        if(s->use_kv_lds_swizzle && (chunks & (chunks - 1)) != 0)
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "use_kv_lds_swizzle needs head_size / 8 a power of two "
                            "(got head_size=%d)",
                            s->head_size);
            return false;
        }
    }
    if(s->use_wave_page_id_load && s->kv_storage_dtype != NULL)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "use_wave_page_id_load needs paged fp16/bf16 KV");
        return false;
    }
    if(s->has_tile_size_override)
    {
        const int t = s->tile_size_override;
        if(s->block_size <= 0
           || (rocke_gfx950_resolve_attention_kv_loader(
                   false, s->block_size, t, s->use_i64_kv_addr, false)
                   != ROCKE_ATTN_KV_PAGED_TOKEN_GATHER
               && (t < s->block_size || t % s->block_size != 0 || t > 128)))
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "tile_size_override must be a multiple of block_size in "
                            "[block_size, 128] (got %d, block_size=%d)",
                            t,
                            s->block_size);
            return false;
        }
        /* Multi-page tiles rely on the async page-id loader; the fp8 KV path
     * loads synchronously, so it keeps page-sized tiles. */
        if(t != s->block_size && s->kv_storage_dtype != NULL)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "multi-page tiles require fp16/bf16 KV storage");
            return false;
        }
        /* The loop waits on a tile's async calls with s_waitcnt vmcnt, which
     * counts at most ROCKE_ATTN3D950_MAX_VMCNT outstanding calls. */
        if((t * s->head_size) / ROCKE_ATTN3D950_KV_HALVES_PER_CALL > ROCKE_ATTN3D950_MAX_VMCNT)
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "tile_size_override=%d x head_size=%d needs more async calls per "
                            "tile than s_waitcnt can count",
                            t,
                            s->head_size);
            return false;
        }
    }
    return true;
}

int rocke_gfx950_unified_attention_3d_tiled_spec_num_queries_per_kv(
    const rocke_unified_attention_3d_tiled_spec_t* s)
{
    if(s == NULL || s->num_kv_heads == 0)
    {
        return -1;
    }
    return s->num_query_heads / s->num_kv_heads;
}

int rocke_gfx950_unified_attention_3d_tiled_spec_block_m(
    const rocke_unified_attention_3d_tiled_spec_t* s)
{
    (void)s;
    return 16;
}

int rocke_gfx950_unified_attention_3d_tiled_spec_block_q(
    const rocke_unified_attention_3d_tiled_spec_t* s)
{
    int nqk = rocke_gfx950_unified_attention_3d_tiled_spec_num_queries_per_kv(s);
    if(nqk <= 0)
    {
        return -1;
    }
    return 16 / nqk;
}

int rocke_gfx950_unified_attention_3d_tiled_spec_tile_size(
    const rocke_unified_attention_3d_tiled_spec_t* s)
{
    /* gfx950 @property: tile_size_override (a multiple of block_size: multi-page
   * tile) when set, else block_size. */
    if(s == NULL)
    {
        return -1;
    }
    return s->has_tile_size_override ? s->tile_size_override
                                     : (s->block_size == 1 ? 32 : s->block_size);
}

const rocke_type_t* rocke_gfx950_unified_attention_3d_tiled_spec_dtype_ir(
    const rocke_unified_attention_3d_tiled_spec_t* s)
{
    if(s != NULL && rocke_attn3d950_streq(s->dtype, "fp16"))
    {
        return rocke_f16();
    }
    return rocke_bf16();
}

int rocke_gfx950_unified_attention_3d_tiled_spec_binary_search_iters(
    const rocke_unified_attention_3d_tiled_spec_t* s)
{
    double v;
    int r;
    if(s == NULL)
    {
        return -1;
    }
    if(s->num_seqs <= 0)
    {
        return 32;
    }
    /* max(1, ceil(log2(num_seqs + 1))) */
    v = ceil(log2((double)(s->num_seqs + 1)));
    r = (int)v;
    return r < 1 ? 1 : r;
}

int rocke_gfx950_unified_attention_3d_tiled_spec_kernel_name(
    const rocke_unified_attention_3d_tiled_spec_t* s, char* buf, size_t cap)
{
    /* kernel_name_join("rocke_uattn3d_tiled", d.., b.., h..kv.., seg.., dtype,
   *   kv<...> if kv_storage_dtype else "", "sinks" if use_sinks else "",
   *   "sw<sw>" if sw>0 else "", "softcap" if has_softcap else "",
   *   "alibi" if use_alibi else "", "qqb" if use_qq_bias else "",
   *   "dg" if use_decode_grid else "",
   *   "kvcp<policy>" if kv_cache_policy != "all" else "",
   *   "kvswz" if use_kv_lds_swizzle else "",
   *   "wpid" if use_wave_page_id_load else "")
   *
   * Positional parts list (NOT flags=...): empty parts are skipped by
   * kernel_name_join. We materialise each part and feed the non-empty ones in
   * source order. NOTE the gfx950 name has NO gfx942 suffix and NO hoist/wkv
   * parts (those are gfx942-narrow-only knobs). */
    char d_part[32];
    char b_part[32];
    char t_part[32];
    char h_part[64];
    char seg_part[32];
    char kv_part[32];
    char sw_part[32];
    char kvcp_part[32];
    const char* parts[24];
    size_t np = 0;
    size_t out_len = 0;
    rocke_status_t st;

    if(s == NULL || buf == NULL || cap == 0)
    {
        return -1;
    }

    snprintf(d_part, sizeof(d_part), "d%d", s->head_size);
    snprintf(b_part, sizeof(b_part), "b%d", s->block_size);
    /* Head counts are kernargs; only the GQA ratio is baked. */
    if(s->num_kv_heads <= 0)
    {
        return -1;
    }
    snprintf(h_part, sizeof(h_part), "g%d", s->num_query_heads / s->num_kv_heads);
    snprintf(seg_part, sizeof(seg_part), "seg%d", s->num_segments);

    parts[np++] = "rocke_uattn3d_tiled";
    parts[np++] = d_part;
    parts[np++] = b_part;
    if(rocke_gfx950_unified_attention_3d_tiled_spec_tile_size(s) != s->block_size)
    {
        snprintf(t_part,
                 sizeof(t_part),
                 "t%d",
                 rocke_gfx950_unified_attention_3d_tiled_spec_tile_size(s));
        parts[np++] = t_part;
    }
    parts[np++] = h_part;
    parts[np++] = seg_part;
    parts[np++] = (s->dtype != NULL) ? s->dtype : "";
    if(s->kv_storage_dtype != NULL && s->kv_storage_dtype[0] != '\0')
    {
        snprintf(kv_part, sizeof(kv_part), "kv%s", s->kv_storage_dtype);
        parts[np++] = kv_part;
    }
    if(s->use_i64_kv_addr)
    {
        parts[np++] = "i64kv";
    }
    if(s->use_sinks)
    {
        parts[np++] = "sinks";
    }
    /* The window size is a kernarg; only whether the body masks one is baked. */
    if(s->sliding_window > 0)
    {
        snprintf(sw_part, sizeof(sw_part), "sw");
        parts[np++] = sw_part;
    }
    if(s->has_softcap)
    {
        parts[np++] = "softcap";
    }
    if(s->use_alibi)
    {
        parts[np++] = "alibi";
    }
    if(s->use_qq_bias)
    {
        parts[np++] = "qqb";
    }
    if(s->use_decode_grid)
    {
        parts[np++] = "dg";
    }
    if(s->kv_cache_policy != NULL && !rocke_attn3d950_streq(s->kv_cache_policy, "all"))
    {
        snprintf(kvcp_part, sizeof(kvcp_part), "kvcp%s", s->kv_cache_policy);
        parts[np++] = kvcp_part;
    }
    if(s->use_kv_lds_swizzle)
    {
        parts[np++] = "kvswz";
    }
    if(s->use_wave_page_id_load)
    {
        parts[np++] = "wpid";
    }
    if(s->emit_lse)
    {
        parts[np++] = "lse";
    }

    st = rocke_kernel_name_join("", parts, np, NULL, NULL, 0, buf, cap, &out_len);
    if(st != ROCKE_OK)
    {
        return -1;
    }
    return (int)out_len;
}

/* ===================================================================== *
 *  UnifiedAttentionReduceTiledSpec -- dtype_ir / kernel_name
 * ===================================================================== */

const rocke_type_t* rocke_gfx950_unified_attention_reduce_tiled_spec_dtype_ir(
    const rocke_unified_attention_reduce_tiled_spec_t* s)
{
    if(s != NULL && rocke_attn3d950_streq(s->dtype, "fp16"))
    {
        return rocke_f16();
    }
    return rocke_bf16();
}

int rocke_gfx950_unified_attention_reduce_tiled_spec_kernel_name(
    const rocke_unified_attention_reduce_tiled_spec_t* s, char* buf, size_t cap)
{
    /* kernel_name_join("rocke_uattn_reduce_tiled", d<HD>, seg<NUM_SEG>, dtype
   *   [, "lse"]); the head count is a kernarg. */
    char d_part[32];
    char seg_part[32];
    const char* parts[8];
    size_t np = 0;
    size_t out_len = 0;
    rocke_status_t st;

    if(s == NULL || buf == NULL || cap == 0)
    {
        return -1;
    }

    snprintf(d_part, sizeof(d_part), "d%d", s->head_size);
    snprintf(seg_part, sizeof(seg_part), "seg%d", s->num_segments);

    parts[np++] = "rocke_uattn_reduce_tiled";
    parts[np++] = d_part;
    parts[np++] = seg_part;
    parts[np++] = (s->dtype != NULL) ? s->dtype : "";
    if(s->emit_lse)
    {
        parts[np++] = "lse";
    }

    st = rocke_kernel_name_join("", parts, np, NULL, NULL, 0, buf, cap, &out_len);
    if(st != ROCKE_OK)
    {
        return -1;
    }
    return (int)out_len;
}

/* ===================================================================== *
 *  supports_tiled_3d coverage gate (pure host predicate, static reasons)
 *
 *  Faithful port of Python lines 188-250. arch default "gfx950".
 * ===================================================================== */
bool rocke_gfx950_attention_tiled_3d_supports(int head_size,
                                              int block_size,
                                              const char* dtype,
                                              int num_queries_per_kv,
                                              bool use_alibi,
                                              bool use_qq_bias,
                                              bool use_fp8,
                                              const char* q_dtype,
                                              const char* kv_storage_dtype,
                                              const char* arch,
                                              const char** out_reason)
{
    static char reason_buf[ROCKE_ERR_MSG_CAP];
    const char* eff_arch = (arch != NULL) ? arch : "gfx950";
    const char* arch_reason = NULL;

    (void)use_alibi;
    (void)use_qq_bias;

#define ATTN3D950_REASON(s)    \
    do                         \
    {                          \
        if(out_reason != NULL) \
        {                      \
            *out_reason = (s); \
        }                      \
    } while(0)

    /* arch_ok, arch_reason = validate_tiled_attention_arch(arch) */
    if(!rocke_attn3d950_validate_arch(eff_arch, reason_buf, sizeof(reason_buf), &arch_reason))
    {
        ATTN3D950_REASON(arch_reason);
        return false;
    }

    if(!rocke_attn3d950_streq(dtype, "fp16") && !rocke_attn3d950_streq(dtype, "bf16"))
    {
        snprintf(reason_buf,
                 sizeof(reason_buf),
                 "tiled 3D kernel currently supports fp16/bf16 (got '%s')",
                 dtype != NULL ? dtype : "(null)");
        ATTN3D950_REASON(reason_buf);
        return false;
    }
    if(head_size != 64 && head_size != 128 && head_size != 192 && head_size != 256)
    {
        snprintf(reason_buf,
                 sizeof(reason_buf),
                 "tiled 3D kernel only supports head_size in {64,128,192,256} (got %d)",
                 head_size);
        ATTN3D950_REASON(reason_buf);
        return false;
    }
    if(head_size % 32 != 0)
    {
        snprintf(reason_buf,
                 sizeof(reason_buf),
                 "tiled 3D kernel requires head_size divisible by 32 (got %d)",
                 head_size);
        ATTN3D950_REASON(reason_buf);
        return false;
    }
    if(block_size != 1 && block_size != 16 && block_size != 32 && block_size != 64)
    {
        snprintf(reason_buf,
                 sizeof(reason_buf),
                 "tiled 3D kernel only supports block_size in {1,16,32,64} (got %d)",
                 block_size);
        ATTN3D950_REASON(reason_buf);
        return false;
    }
    if(block_size == 1 && (use_fp8 || kv_storage_dtype != NULL))
    {
        ATTN3D950_REASON("one-token pages require fp16/bf16 KV storage");
        return false;
    }
    if(kv_storage_dtype != NULL && !rocke_attn3d950_streq(kv_storage_dtype, "fp8e4m3"))
    {
        snprintf(reason_buf,
                 sizeof(reason_buf),
                 "tiled 3D kernel: unsupported kv_storage_dtype '%s'",
                 kv_storage_dtype);
        ATTN3D950_REASON(reason_buf);
        return false;
    }
    if(use_fp8 && kv_storage_dtype == NULL)
    {
        ATTN3D950_REASON("tiled 3D kernel: use_fp8=True requires kv_storage_dtype='fp8e4m3'");
        return false;
    }
    if(q_dtype != NULL && !rocke_attn3d950_streq(q_dtype, "fp16")
       && !rocke_attn3d950_streq(q_dtype, "bf16"))
    {
        snprintf(
            reason_buf, sizeof(reason_buf), "tiled 3D kernel: unsupported q_dtype '%s'", q_dtype);
        ATTN3D950_REASON(reason_buf);
        return false;
    }
    if(num_queries_per_kv > 16 || num_queries_per_kv < 1)
    {
        snprintf(reason_buf,
                 sizeof(reason_buf),
                 "tiled 3D kernel needs 1<=num_queries_per_kv<=16 (got %d)",
                 num_queries_per_kv);
        ATTN3D950_REASON(reason_buf);
        return false;
    }
    /* A num_queries_per_kv that does not divide BLOCK_M=16 is supported: see
   * supports_tiled_3d in the Python twin. */
    ATTN3D950_REASON("supported");
    return true;
#undef ATTN3D950_REASON
}

/* ===================================================================== *
 *  config_from_spec -- segment kernel (Python lines 270-301, 564-643)
 * ===================================================================== */
bool rocke_gfx950_attn_tiled_3d_config_from_spec(
    rocke_ir_builder_t* b,
    const rocke_unified_attention_3d_tiled_spec_t* spec,
    const char* arch,
    rocke_gfx950_attn_tiled_3d_config_t* out)
{
    const char* eff_arch = (arch != NULL) ? arch : "gfx950";
    char rbuf[ROCKE_ERR_MSG_CAP];
    const char* arch_reason = NULL;
    int nqk;

    if(b == NULL || !rocke_ir_builder_ok(b))
    {
        return false;
    }
    if(spec == NULL || out == NULL)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "attn_tiled_3d config_from_spec: NULL spec/out");
        return false;
    }

    /* spec.__post_init__ validation first (validate()). */
    if(!rocke_gfx950_unified_attention_3d_tiled_spec_validate(b, spec))
    {
        return false;
    }

    /* require_tiled_attention_arch(arch): NotImplementedError on reject. */
    if(!rocke_attn3d950_validate_arch(eff_arch, rbuf, sizeof(rbuf), &arch_reason))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_NOTIMPL,
                        "%s",
                        arch_reason != NULL ? arch_reason : "tiled attention arch rejected");
        return false;
    }

    /* dtype gate fp16/bf16 (NotImplementedError). */
    if(!rocke_attn3d950_streq(spec->dtype, "fp16") && !rocke_attn3d950_streq(spec->dtype, "bf16"))
    {
        rocke_i_set_err(b, ROCKE_ERR_NOTIMPL, "tiled 3D kernel supports fp16/bf16");
        return false;
    }

    memset(out, 0, sizeof(*out));

    out->HD = spec->head_size;
    out->T = rocke_gfx950_unified_attention_3d_tiled_spec_tile_size(spec);
    out->BS = spec->block_size;
    out->BLOCK_M = rocke_gfx950_unified_attention_3d_tiled_spec_block_m(spec);
    out->BLOCK_Q = rocke_gfx950_unified_attention_3d_tiled_spec_block_q(spec);
    out->NQK = rocke_gfx950_unified_attention_3d_tiled_spec_num_queries_per_kv(spec);
    out->NUM_KV = spec->num_kv_heads;
    out->NUM_QH = spec->num_query_heads;
    out->NUM_SEG = spec->num_segments;
    out->SLIDING_WINDOW = spec->sliding_window;
    out->USE_SOFTCAP = spec->has_softcap;
    out->USE_SINKS = spec->use_sinks;
    out->USE_ALIBI = spec->use_alibi;
    out->USE_QQ_BIAS = spec->use_qq_bias;
    out->KV_FP8 = (spec->kv_storage_dtype != NULL
                   && rocke_attn3d950_streq(spec->kv_storage_dtype, "fp8e4m3"));
    out->I64_KV_ADDR = spec->use_i64_kv_addr;
    out->DECODE_GRID = spec->use_decode_grid;
    out->KV_SWZ = spec->use_kv_lds_swizzle;
    out->WAVE_PAGE_ID_LOAD = spec->use_wave_page_id_load;
    {
        /* KV_CACHE_BITS = cache_policy_from_name(spec.kv_cache_policy) (validated).
     */
        rocke_cache_policy_t bits = ROCKE_CACHE_ALL;
        (void)rocke_cache_policy_from_name(spec->kv_cache_policy, &bits);
        out->KV_CACHE_BITS = (int)bits;
    }
    out->KV_BYTES = out->KV_FP8 ? 1 : 2;
    out->KV_CHUNKS_PER_ROW = out->HD / 8;

    nqk = out->NQK;

    out->dtype = rocke_gfx950_unified_attention_3d_tiled_spec_dtype_ir(spec);
    out->kv_io_dtype = out->KV_FP8 ? rocke_fp8e4m3() : out->dtype;

    /* loop trip counts (Python QK_K_STEP / QK_K_ITERS / QK_N_TILES / PV_N_TILES).
   */
    out->QK_K_STEP = 32;
    out->QK_K_ITERS = out->QK_K_STEP > 0 ? out->HD / out->QK_K_STEP : 0;
    out->QK_N_TILES = out->T / ROCKE_ATTN3D950_MFMA_N;
    out->PV_N_TILES = out->HD / ROCKE_ATTN3D950_MFMA_N;

    out->THREADS = ROCKE_ATTN3D950_SEGMENT_THREADS;

    if(out->PV_N_TILES < 0 || out->PV_N_TILES > 16)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "attn_tiled_3d: PV_N_TILES=%d outside [0,16]", out->PV_N_TILES);
        return false;
    }

    /* ---- async / fp8 KV feed geometry (Python lines 564-643). CDNA4 async DMA
   * delivers 4 DWORDS (8 halves) per lane; no wide-b128 sync path. ---- */
    out->ASYNC_LDS_DWORDS = 4;
    out->HALVES_PER_LANE = out->ASYNC_LDS_DWORDS * 2; /* 8 */
    out->KV_HALVES_PER_CALL = out->THREADS * ROCKE_ATTN3D950_KV_HALVES_PER_LANE;

    /* assert (T * HD) % KV_HALVES_PER_CALL == 0 (Python line 570). */
    if(out->KV_HALVES_PER_CALL == 0 || (out->T * out->HD) % out->KV_HALVES_PER_CALL != 0)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "attn_tiled_3d: (T*HD)=%d not divisible by KV_HALVES_PER_CALL=%d",
                        out->T * out->HD,
                        out->KV_HALVES_PER_CALL);
        return false;
    }
    out->kv_calls_per_tile = (out->T * out->HD) / out->KV_HALVES_PER_CALL;
    out->bytes_per_call = out->KV_HALVES_PER_CALL * 2;
    out->kv_stride_h_b = out->HD * out->KV_BYTES;
    out->bytes_per_buf = out->T * out->HD * 2;
    const bool gather = rocke_gfx950_resolve_attention_kv_loader(
                            false, out->BS, out->T, spec->use_i64_kv_addr, false)
                        == ROCKE_ATTN_KV_PAGED_TOKEN_GATHER;
    out->N_BLOCKS_PER_TILE = gather ? 1 : (out->BS > 0 ? out->T / out->BS : 0);
    if(out->N_BLOCKS_PER_TILE < 1 || out->N_BLOCKS_PER_TILE > 8)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "attn_tiled_3d: T/BS=%d outside [1,8]", out->N_BLOCKS_PER_TILE);
        return false;
    }
    out->PAGE_IDS = !out->KV_FP8 && !gather;
    out->tokens_per_call = out->KV_HALVES_PER_CALL / out->HD;
    out->calls_per_block = 0;
    if(out->PAGE_IDS)
    {
        if(out->tokens_per_call <= 0 || out->BS % out->tokens_per_call != 0)
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "page-id loader needs whole calls per page (BS=%d, HD=%d)",
                            out->BS,
                            out->HD);
            return false;
        }
        out->calls_per_block = out->BS / out->tokens_per_call;
        /* The prologue caches each call's in-page token offset in call_tok_b. */
        if(out->calls_per_block > 64)
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "%d calls per page exceed the 64-entry offset table",
                            out->calls_per_block);
            return false;
        }
    }

    out->fp8_elems_per_chunk = 8;
    out->fp8_total_chunks = (out->T * out->HD) / out->fp8_elems_per_chunk;
    if(out->KV_FP8)
    {
        /* assert fp8_total_chunks % THREADS == 0 (Python lines 639-642). */
        if(out->fp8_total_chunks % out->THREADS != 0)
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "fp8 loader: total chunks %d must be divisible by "
                            "THREADS=%d (T=%d, HD=%d)",
                            out->fp8_total_chunks,
                            out->THREADS,
                            out->T,
                            out->HD);
            return false;
        }
    }
    out->fp8_chunks_per_thread = out->fp8_total_chunks / out->THREADS;

    /* Q -> LDS feed (Python lines 483-484) + segment tile-range const (515). */
    out->Q_VECS_PER_ROW = out->HD / 8;
    out->Q_VECS_PER_THREAD = (out->BLOCK_M * out->Q_VECS_PER_ROW) / out->THREADS;
    out->bm1_div_nqk = nqk > 0 ? (out->BLOCK_M - 1) / nqk : -1;

    /* reduce-kernel-only fields stay 0 for the segment kind. */
    out->HALFS_PER_THREAD = 0;
    out->SEG_PER_LANE = 0;

    if(!rocke_ir_builder_ok(b))
    {
        return false;
    }
    return true;
}

/* ===================================================================== *
 *  config_from_spec -- reduce kernel (Python lines 1005-1012)
 * ===================================================================== */
bool rocke_gfx950_attn_tiled_3d_reduce_config_from_spec(
    rocke_ir_builder_t* b,
    const rocke_unified_attention_reduce_tiled_spec_t* spec,
    rocke_gfx950_attn_tiled_3d_config_t* out)
{
    if(b == NULL || !rocke_ir_builder_ok(b))
    {
        return false;
    }
    if(spec == NULL || out == NULL)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "attn_tiled_3d reduce config_from_spec: NULL spec/out");
        return false;
    }

    memset(out, 0, sizeof(*out));

    out->HD = spec->head_size;
    out->NUM_SEG = spec->num_segments;
    out->NUM_QH = spec->num_query_heads;
    out->NUM_KV = spec->num_kv_heads;
    out->dtype = rocke_gfx950_unified_attention_reduce_tiled_spec_dtype_ir(spec);
    out->THREADS = 64;

    out->HALFS_PER_THREAD = out->HD / out->THREADS;
    /* assert HALFS_PER_THREAD * THREADS == HD (Python line 1012). */
    if(out->HALFS_PER_THREAD * out->THREADS != out->HD)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "attn_tiled_3d reduce: HALFS_PER_THREAD*THREADS != HD (HD=%d)",
                        out->HD);
        return false;
    }
    out->SEG_PER_LANE = (out->NUM_SEG + out->THREADS - 1) / out->THREADS;

    if(!rocke_ir_builder_ok(b))
    {
        return false;
    }
    return true;
}

/* ===================================================================== *
 *  rocke_gfx950_attention_tiled_3d_ctx_init
 *
 *  Zero-init the ctx, copy the spec slice + derive cfg + build C16_DIST.
 * ===================================================================== */
bool rocke_gfx950_attention_tiled_3d_ctx_init(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx,
    rocke_ir_builder_t* b,
    rocke_gfx950_attn_tiled_3d_kind_t kind,
    const rocke_unified_attention_3d_tiled_spec_t* spec,
    const rocke_unified_attention_reduce_tiled_spec_t* reduce_spec,
    const char* arch)
{
    const rocke_tile_distribution_encoding_t* enc;
    const rocke_mfma_atom_t* c_atom;

    if(ctx == NULL || b == NULL)
    {
        if(b != NULL)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "attn_tiled_3d ctx_init: NULL ctx");
        }
        return false;
    }
    if(!rocke_ir_builder_ok(b))
    {
        return false;
    }

    memset(ctx, 0, sizeof(*ctx));
    ctx->b = b;
    ctx->kind = kind;
    ctx->spec = NULL;
    ctx->reduce_spec = NULL;
    ctx->kernel = b->kernel;

    if(kind == ROCKE_GFX950_ATTN_TILED_3D_SEGMENT)
    {
        if(spec == NULL)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "attn_tiled_3d ctx_init: NULL segment spec");
            return false;
        }
        ctx->spec = spec;
        if(!rocke_gfx950_attn_tiled_3d_config_from_spec(b, spec, arch, &ctx->cfg))
        {
            return false;
        }
    }
    else /* ROCKE_GFX950_ATTN_TILED_3D_REDUCE */
    {
        if(reduce_spec == NULL)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "attn_tiled_3d ctx_init: NULL reduce spec");
            return false;
        }
        ctx->reduce_spec = reduce_spec;
        if(!rocke_gfx950_attn_tiled_3d_reduce_config_from_spec(b, reduce_spec, &ctx->cfg))
        {
            return false;
        }
    }

    /* _C16_DIST = make_static_tile_distribution(
   *                 make_c_warp_dstr_encoding(MfmaAtom.f16_16x16x16()))
   * (Python lines 76-78). The C accumulator layout is dtype/arch independent,
   * so the f16 atom drives it for both segment and reduce ctx. */
    c_atom = rocke_mfma_atom("f16", 16, 16, 16);
    if(c_atom == NULL)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "attn_tiled_3d: no f16 16x16x16 MFMA atom");
        return false;
    }
    enc = rocke_make_c_warp_dstr_encoding(b, c_atom);
    if(enc == NULL)
    {
        return false;
    }
    ctx->C16_DIST = rocke_make_static_tile_distribution(b, enc);
    if(ctx->C16_DIST == NULL)
    {
        return false;
    }

    if(!rocke_ir_builder_ok(b))
    {
        return false;
    }
    return true;
}

/* ===================================================================== *
 *  PUBLIC build entry -- segment kernel (Python lines 253-950)
 *
 *  Drives ctx_init then calls the phase fns in Python execution order.
 *  max_workgroup_size / waves_per_eu kernel attrs are set here (Python lines
 *  303-305) before the param declarations.
 * ===================================================================== */
static rocke_kernel_def_t* build_segment_gfx950(rocke_ir_builder_t* b,
                                                const rocke_unified_attention_3d_tiled_spec_t* spec,
                                                const char* arch,
                                                bool strided_kv,
                                                bool metadata_containment)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        rocke_gfx950_attention_tiled_3d_build_ctx_t ctx;

        if(b == NULL)
        {
            return NULL;
        }
        if(!rocke_ir_builder_ok(b))
        {
            return NULL;
        }
        if(spec == NULL)
        {
            rocke_i_set_err(
                b, ROCKE_ERR_VALUE, "build_unified_attention_3d_tiled_gfx950: NULL spec");
            return NULL;
        }

        if(strided_kv
           && (spec->kv_storage_dtype != NULL || spec->use_i64_kv_addr || spec->use_wide_kv_load))
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "strided KV requires fp16/bf16 async loads without paged "
                            "i64 addressing");
            return NULL;
        }
        if(strided_kv && spec->use_wave_page_id_load)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "use_wave_page_id_load needs paged fp16/bf16 KV");
            return NULL;
        }
        /* An async K/V copy moves KV_HALVES_PER_CALL halves. When that is not a
     * whole number of rows (head_size 192), each lane derives its own row,
     * which holds only while a tile is one page and its LDS rows are not
     * permuted. */
        if(!strided_kv && spec->kv_storage_dtype == NULL && spec->head_size > 0
           && ROCKE_ATTN3D950_KV_HALVES_PER_CALL % spec->head_size != 0
           && ((spec->has_tile_size_override && spec->tile_size_override != spec->block_size)
               || spec->use_kv_lds_swizzle))
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "head_size=%d K/V copies span partial rows: needs page-sized tiles "
                            "and no use_kv_lds_swizzle",
                            spec->head_size);
            return NULL;
        }

        if(metadata_containment
           && (strided_kv || !spec->use_decode_grid || spec->use_i64_kv_addr
               || spec->kv_storage_dtype != NULL || spec->use_wide_kv_load
               || spec->use_wave_page_id_load || spec->num_seqs <= 0 || spec->sliding_window < 0
               || !rocke_bounds_geometry(spec->head_size,
                                         spec->num_query_heads,
                                         spec->num_kv_heads,
                                         spec->num_segments,
                                         spec->dtype,
                                         arch,
                                         "gfx950")))
        {
            rocke_i_set_err(
                b, ROCKE_ERR_VALUE, "bounded decode requires paged T32 async decode grid");
            return NULL;
        }
        if(metadata_containment
           && spec->num_seqs > 0x7FFF0000
                                   / ((int64_t)spec->num_query_heads * spec->head_size
                                      * spec->num_segments * 4))
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "bounded decode workspace geometry exceeds i32");
            return NULL;
        }
        const int tile = rocke_gfx950_unified_attention_3d_tiled_spec_tile_size(spec);
        if(metadata_containment && tile != 32)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "bounded decode requires tile 32");
            return NULL;
        }
        if(metadata_containment
           && !rocke_bounds_validate_segment_lds(
               b,
               arch,
               spec->dtype,
               rocke_gfx950_unified_attention_3d_tiled_spec_block_m(spec),
               spec->head_size,
               tile))
            return NULL;
        if((spec->block_size != 1 && spec->block_size != 16 && spec->block_size != 32
            && spec->block_size != 64)
           || tile < 16 || tile > 128 || tile % 16 != 0)
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "tiled decode requires page size 1/16/32/64 and tile size "
                            "a multiple of 16 in [16, 128]");
            return NULL;
        }
        const rocke_attention_kv_loader_kind_t loader_kind
            = rocke_gfx950_resolve_attention_kv_loader(
                strided_kv, spec->block_size, tile, spec->use_i64_kv_addr, metadata_containment);
        if(loader_kind == ROCKE_ATTN_KV_PAGED_TOKEN_GATHER
           && (tile != 32 || spec->kv_storage_dtype != NULL || spec->use_i64_kv_addr
               || spec->use_wide_kv_load))
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "paged gather requires tile 32 and fp16/bf16 bounded async loads");
            return NULL;
        }

        if(loader_kind == ROCKE_ATTN_KV_PAGED_TOKEN_GATHER && spec->use_wave_page_id_load)
        {
            rocke_i_set_err(
                b, ROCKE_ERR_VALUE, "paged gather does not support use_wave_page_id_load");
            return NULL;
        }

        /* Name the kernel from spec.kernel_name() (Python b = IRBuilder(
     * spec.kernel_name())). The C entry reuses a caller-supplied builder. */
        if(b->kernel != NULL)
        {
            char name[256];
            if(rocke_gfx950_unified_attention_3d_tiled_spec_kernel_name(spec, name, sizeof(name))
               < 0)
            {
                rocke_i_set_err(b,
                                ROCKE_ERR_VALUE,
                                "build_unified_attention_3d_tiled_gfx950: kernel_name "
                                "encode failed");
                return NULL;
            }
            if(strided_kv)
            {
                const size_t len = strlen(name);
                if(len + sizeof("_stridedkv") > sizeof(name))
                {
                    rocke_i_set_err(b, ROCKE_ERR_VALUE, "strided KV kernel name too long");
                    return NULL;
                }
                memcpy(name + len, "_stridedkv", sizeof("_stridedkv"));
            }
            if((metadata_containment || loader_kind == ROCKE_ATTN_KV_PAGED_TOKEN_GATHER)
               && !rocke_paged_append_identity(name,
                                               sizeof(name),
                                               spec->num_query_heads,
                                               spec->num_kv_heads,
                                               metadata_containment,
                                               metadata_containment ? spec->sliding_window : -1,
                                               false))
            {
                rocke_i_set_err(b, ROCKE_ERR_VALUE, "paged metadata kernel name too long");
                return NULL;
            }
            b->kernel->name = rocke_arena_strdup(&b->arena, name);
            if(b->kernel->name == NULL)
            {
                rocke_i_set_err(b, ROCKE_ERR_OOM, "attn_tiled_3d: OOM kernel name");
                return NULL;
            }
        }

        if(!rocke_gfx950_attention_tiled_3d_ctx_init(
               &ctx, b, ROCKE_GFX950_ATTN_TILED_3D_SEGMENT, spec, NULL, arch))
        {
            return NULL;
        }

        ctx.metadata_containment = metadata_containment;
        ctx.strided_kv = strided_kv;
        ctx.kv_loader_kind = loader_kind;
        if(loader_kind == ROCKE_ATTN_KV_PAGED_TOKEN_GATHER)
            ctx.cfg.N_BLOCKS_PER_TILE = 1;
        /* Strided KV has no page table: it keeps the per-call strided offsets
     * (Python: PAGE_IDS = not KV_FP8 and kv_layout == "paged"). */
        if(strided_kv || metadata_containment)
        {
            ctx.cfg.PAGE_IDS = false;
        }

        /* b.kernel.attrs["max_workgroup_size"] = THREADS (line 303). */
        if(b->kernel != NULL)
        {
            rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", ctx.cfg.THREADS);
            /* waves_per_eu when set (lines 304-305). */
            if(spec->has_waves_per_eu)
            {
                rocke_attr_set_int(b, &b->kernel->attrs, "waves_per_eu", spec->waves_per_eu);
            }
        }

        /* ---- phase functions in Python execution order ----
     * declare_params (310-358) -> emit_prologue (360-534; emits the early
     * seg_start_tile_pos>=seq_len zero-fill via emit_early_zero_fill and the
     * Q->LDS feed via emit_q_to_lds in order) -> emit_loop_init (536-718;
     * builds carry inits, emits emit_async_infra + paged-KV desc + first K
     * load) -> online-softmax scf.for emit_softmax_loop (720-898) ->
     * segment-workspace epilogue emit_epilogue (900-948). */
        rocke_gfx950_attention_tiled_3d_declare_params(&ctx);
        rocke_gfx950_attention_tiled_3d_emit_prologue(&ctx);
        rocke_gfx950_attention_tiled_3d_emit_loop_init(&ctx);
        rocke_gfx950_attention_tiled_3d_emit_softmax_loop(&ctx);
        rocke_gfx950_attention_tiled_3d_emit_epilogue(&ctx);

        if(!rocke_ir_builder_ok(b))
        {
            return NULL;
        }
        return b->kernel; /* return b.kernel (line 950) */
    });
}

rocke_kernel_def_t* rocke_build_unified_attention_3d_tiled_gfx950(
    rocke_ir_builder_t* b, const rocke_unified_attention_3d_tiled_spec_t* spec, const char* arch)
{
    return build_segment_gfx950(b, spec, arch, false, false);
}

rocke_kernel_def_t* rocke_build_unified_attention_3d_tiled_strided_gfx950(
    rocke_ir_builder_t* b, const rocke_unified_attention_3d_tiled_spec_t* spec, const char* arch)
{
    return build_segment_gfx950(b, spec, arch, true, false);
}

/* ===================================================================== *
 *  PUBLIC build entry -- reduce kernel (Python lines 985-1164)
 * ===================================================================== */
static rocke_kernel_def_t*
    build_reduce_gfx950(rocke_ir_builder_t* b,
                        const rocke_unified_attention_reduce_tiled_spec_t* spec,
                        const char* arch,
                        bool metadata_containment)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        rocke_gfx950_attention_tiled_3d_build_ctx_t ctx;

        if(b == NULL)
        {
            return NULL;
        }
        if(!rocke_ir_builder_ok(b))
        {
            return NULL;
        }
        if(spec == NULL)
        {
            rocke_i_set_err(
                b, ROCKE_ERR_VALUE, "build_unified_attention_reduce_tiled_gfx950: NULL spec");
            return NULL;
        }

        if(metadata_containment
           && !rocke_bounds_geometry(spec->head_size,
                                     spec->num_query_heads,
                                     spec->num_kv_heads,
                                     spec->num_segments,
                                     spec->dtype,
                                     arch,
                                     "gfx950"))
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "bounded decode has invalid reducer geometry");
            return NULL;
        }

        if(b->kernel != NULL)
        {
            char name[256];
            if(rocke_gfx950_unified_attention_reduce_tiled_spec_kernel_name(
                   spec, name, sizeof(name))
               < 0)
            {
                rocke_i_set_err(
                    b, ROCKE_ERR_VALUE, "attn_reduce_tiled_gfx950: kernel_name encode failed");
                return NULL;
            }
            if(metadata_containment
               && !rocke_paged_append_identity(name,
                                               sizeof(name),
                                               spec->num_query_heads,
                                               spec->num_kv_heads,
                                               true,
                                               -1,
                                               spec->emit_lse))
            {
                rocke_i_set_err(b, ROCKE_ERR_VALUE, "paged metadata kernel name too long");
                return NULL;
            }
            b->kernel->name = rocke_arena_strdup(&b->arena, name);
            if(b->kernel->name == NULL)
            {
                rocke_i_set_err(b, ROCKE_ERR_OOM, "attn_reduce_tiled_gfx950: OOM kernel name");
                return NULL;
            }
        }

        if(!rocke_gfx950_attention_tiled_3d_ctx_init(
               &ctx, b, ROCKE_GFX950_ATTN_TILED_3D_REDUCE, NULL, spec, arch))
        {
            return NULL;
        }

        ctx.metadata_containment = metadata_containment;

        /* b.kernel.attrs["max_workgroup_size"] = THREADS (line 1015). */
        if(b->kernel != NULL)
        {
            rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", ctx.cfg.THREADS);
            if(spec->has_waves_per_eu)
            {
                rocke_attr_set_int(b, &b->kernel->attrs, "waves_per_eu", spec->waves_per_eu);
            }
        }

        /* ---- reduce phase functions in Python execution order ----
     * declare + prologue (1019-1080) -> pass1 max (1082-1105) -> pass2 combine
     * (1107-1132) -> pass3 normalize (1134-1162). */
        rocke_gfx950_attention_tiled_3d_reduce_declare_and_prologue(&ctx);
        rocke_gfx950_attention_tiled_3d_reduce_max_pass(&ctx);
        rocke_gfx950_attention_tiled_3d_reduce_combine_pass(&ctx);
        rocke_gfx950_attention_tiled_3d_reduce_normalize_pass(&ctx);

        if(!rocke_ir_builder_ok(b))
        {
            return NULL;
        }
        return b->kernel; /* return b.kernel (line 1164) */
    });
}

/* ===================================================================== *
 *  build -> lower-to-.ll convenience (own/free internal IRBuilder)
 * ===================================================================== */

rocke_kernel_def_t* rocke_build_unified_attention_reduce_tiled_gfx950(
    rocke_ir_builder_t* b,
    const rocke_unified_attention_reduce_tiled_spec_t* spec,
    const char* arch)
{
    return build_reduce_gfx950(b, spec, arch, false);
}
extern "C" rocke_kernel_def_t* rocke_build_paged_decode_bounded_v1_gfx950(
    rocke_ir_builder_t* b, const rocke_unified_attention_3d_tiled_spec_t* spec, const char* arch)
{
    return build_segment_gfx950(b, spec, arch, false, true);
}
extern "C" rocke_kernel_def_t* rocke_build_paged_decode_reduce_bounded_v1_gfx950(
    rocke_ir_builder_t* b,
    const rocke_unified_attention_reduce_tiled_spec_t* spec,
    const char* arch)
{
    return build_reduce_gfx950(b, spec, arch, true);
}
rocke_status_t rocke_build_unified_attention_3d_tiled_gfx950_lower_to_llvm(
    const rocke_unified_attention_3d_tiled_spec_t* spec,
    const char* arch,
    rocke_llvm_flavor_t flavor,
    char** out_ll,
    char* err,
    size_t err_cap)
{
    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel;
    rocke_status_t st;
    char name[256];

    if(out_ll != NULL)
    {
        *out_ll = NULL;
    }
    if(spec == NULL || out_ll == NULL)
    {
        rocke_attn3d950_set_err_buf(err, err_cap, "lower_to_llvm: null spec/out");
        return ROCKE_ERR_VALUE;
    }

    /* The name carries the GQA ratio: refuse a head pair it cannot be formed
   * for with the validator's reason, not the encoder's. */
    if(!rocke_attention_check_head_counts(spec->num_query_heads, spec->num_kv_heads, err, err_cap))
        return ROCKE_ERR_VALUE;
    if(rocke_gfx950_unified_attention_3d_tiled_spec_kernel_name(spec, name, sizeof(name)) < 0)
    {
        rocke_attn3d950_set_err_buf(err, err_cap, "lower_to_llvm: kernel_name encode failed");
        return ROCKE_ERR_VALUE;
    }
    if(rocke_ir_builder_init(&b, name) != ROCKE_OK)
    {
        rocke_attn3d950_set_err_buf(err, err_cap, "lower_to_llvm: IRBuilder init failed");
        return ROCKE_ERR_OOM;
    }

    kernel = rocke_build_unified_attention_3d_tiled_gfx950(&b, spec, arch);
    if(kernel == NULL)
    {
        const char* m = rocke_ir_builder_error(&b);
        st = rocke_ir_builder_status(&b);
        rocke_attn3d950_set_err_buf(
            err,
            err_cap,
            (m != NULL && m[0] != '\0') ? m : "build_unified_attention_3d_tiled_gfx950 failed");
        rocke_ir_builder_free(&b);
        return (st == ROCKE_OK) ? ROCKE_ERR_VALUE : st;
    }

    st = rocke_lower_kernel_to_llvm_ex(
        kernel, flavor, (arch != NULL) ? arch : "gfx950", out_ll, err, err_cap);
    rocke_ir_builder_free(&b);
    return st;
}

rocke_status_t rocke_build_unified_attention_reduce_tiled_gfx950_lower_to_llvm(
    const rocke_unified_attention_reduce_tiled_spec_t* spec,
    const char* arch,
    rocke_llvm_flavor_t flavor,
    char** out_ll,
    char* err,
    size_t err_cap)
{
    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel;
    rocke_status_t st;
    char name[256];

    if(out_ll != NULL)
    {
        *out_ll = NULL;
    }
    if(spec == NULL || out_ll == NULL)
    {
        rocke_attn3d950_set_err_buf(err, err_cap, "lower_to_llvm: null spec/out");
        return ROCKE_ERR_VALUE;
    }

    if(rocke_gfx950_unified_attention_reduce_tiled_spec_kernel_name(spec, name, sizeof(name)) < 0)
    {
        rocke_attn3d950_set_err_buf(err, err_cap, "lower_to_llvm: kernel_name encode failed");
        return ROCKE_ERR_VALUE;
    }
    if(rocke_ir_builder_init(&b, name) != ROCKE_OK)
    {
        rocke_attn3d950_set_err_buf(err, err_cap, "lower_to_llvm: IRBuilder init failed");
        return ROCKE_ERR_OOM;
    }

    kernel = rocke_build_unified_attention_reduce_tiled_gfx950(&b, spec, arch);
    if(kernel == NULL)
    {
        const char* m = rocke_ir_builder_error(&b);
        st = rocke_ir_builder_status(&b);
        rocke_attn3d950_set_err_buf(
            err,
            err_cap,
            (m != NULL && m[0] != '\0') ? m : "build_unified_attention_reduce_tiled_gfx950 failed");
        rocke_ir_builder_free(&b);
        return (st == ROCKE_OK) ? ROCKE_ERR_VALUE : st;
    }

    st = rocke_lower_kernel_to_llvm_ex(
        kernel, flavor, (arch != NULL) ? arch : "gfx950", out_ll, err, err_cap);
    rocke_ir_builder_free(&b);
    return st;
}
