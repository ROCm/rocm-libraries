// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/* Host-only port of library/kernels/gfx942/attention_dense.py. The shared
 * validator/decode registry remains in instances/common/attention_dense_spec.cpp.
 * No builder, launcher, or provider dependencies belong in this layer. */
#include "../common/attention_dense_spec_internal.h"
#include "rocke/arch_target.h"
#include "rocke/helper_rocke.instances.common.attention_mask_type.h"
#include "rocke/instance_gfx942_attention_dense.h"
#include "rocke/intexpr.h"

#include <limits.h>
#include <stdio.h>
#include <string.h>

#include <bit>
#include <string>

namespace
{
constexpr int kDefaultLdsRowPad = 8;
constexpr bool kDefaultIglp = false;
constexpr int kDefaultIglpMode = 0;
constexpr const char* kDefaultPvLoopOrder = "d_major";
constexpr int kDefaultOStoreWidth = 4;
constexpr int kSchedBarrierMaskMax = 0x7ff;
constexpr int kDmaElemsPerInstr = 128; /* 64 lanes * 1 dword (4 B) / 2 B */

const char* const kPersistDecodes[]
    = {"auto", "bt_hkv_minor", "hkv_major", "hq_minor_swz", "qb_major", "xcd_local"};

bool streq(const char* a, const char* b)
{
    return a != NULL && b != NULL && strcmp(a, b) == 0;
}

void clear_reason(char* reason, size_t cap)
{
    if(reason != NULL && cap > 0)
        reason[0] = '\0';
}

bool use_kdb(const rocke_gfx942_attention_dense_spec_t& s)
{
    return s.lds_num_buffers == 2;
}

bool use_vpf(const rocke_gfx942_attention_dense_spec_t& s)
{
    return s.v_reg_prefetch;
}

bool uses_pipeline(const rocke_gfx942_attention_dense_spec_t& s)
{
    return use_kdb(s) || use_vpf(s);
}

bool use_bias_x4_policy(const rocke_gfx942_attention_dense_spec_t& s)
{
    (void)s;
    return true;
}

/* The concrete spec's _aligned_causal veto: keys visible ahead of the diagonal. */
bool lookahead(const rocke_gfx942_attention_dense_spec_t& s)
{
    return s.right_bound != 0;
}

bool fp8_kv(const rocke_gfx942_attention_dense_spec_t& s)
{
    return streq(s.kv_storage_dtype, "fp8e4m3");
}

bool validate_arch(const void* ctx, char* reason, size_t cap)
{
    const auto* s = static_cast<const rocke_gfx942_attention_dense_spec_t*>(ctx);
    if(s == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense spec is NULL");
    if(!rocke_attn_check_dense_right_bound(s->right_bound,
                                           s->base.causal,
                                           s->base.causal_bottom_right,
                                           s->base.paged,
                                           s->base.varlen,
                                           reason,
                                           cap))
        return false;
    if(s->kv_storage_dtype != NULL && !fp8_kv(*s))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "kv_storage_dtype must be None or one of ['fp8e4m3'], got %s",
                        s->kv_storage_dtype);
    if(s->has_use_bias_x4 && !s->use_additive_bias)
        ROCKE_SPEC_FAIL(reason, cap, "use_bias_x4 applies only with use_additive_bias=True");
    if(fp8_kv(*s))
    {
        if(s->base.persistent)
            ROCKE_SPEC_FAIL(reason, cap, "fp8 KV is not yet supported with persistent=True");
        if(s->base.paged)
            ROCKE_SPEC_FAIL(reason, cap, "fp8 KV is not yet supported with paged KV");
        if(s->base.ragged)
            ROCKE_SPEC_FAIL(reason, cap, "fp8 KV is not yet supported with ragged=True");
        if(s->base.varlen)
            ROCKE_SPEC_FAIL(reason, cap, "fp8 KV is not yet supported with varlen=True");
    }
    clear_reason(reason, cap);
    return true;
}

std::string tuning_name_tags(const rocke_gfx942_attention_dense_spec_t& s)
{
    std::string out;
    auto push = [&](const std::string& p) {
        out.push_back('_');
        out += p;
    };
    char buf[64];
    if(use_kdb(s))
        push("kdb1");
    if(use_vpf(s))
        push("vpf1");
    if(s.lds_row_pad != kDefaultLdsRowPad)
    {
        snprintf(buf, sizeof(buf), "krowpad%d", s.lds_row_pad);
        push(buf);
    }
    const int64_t vp = rocke_gfx942_attention_dense_resolved_v_row_pad(&s);
    if(vp
       != rocke_gfx942_dense_v_row_pad(
           s.base.head_size, s.base.dtype, s.base.block_n, s.base.paged))
    {
        snprintf(buf, sizeof(buf), "vrowpad%lld", static_cast<long long>(vp));
        push(buf);
    }
    const bool cfvst = rocke_gfx942_attention_dense_resolved_use_cfvst(&s);
    const bool def_cfvst
        = rocke_gfx942_dense_default_use_cfvst(s.base.head_size, s.base.dtype, s.base.paged);
    if(cfvst != def_cfvst)
        push(cfvst ? "cfvst1" : "cfvst0");
    const bool swz = rocke_gfx942_attention_dense_resolved_use_v_swizzle(&s);
    if(swz
       != (cfvst && rocke_gfx942_dense_use_v_swizzle(s.base.head_size, s.base.dtype, s.base.paged)))
        push(swz ? "vswz1" : "vswz0");
    const bool e2f = rocke_gfx942_attention_dense_resolved_use_exp2_fast(&s);
    if(e2f
       != rocke_gfx942_dense_default_use_exp2_fast(
           s.base.head_size, s.base.dtype, s.base.persistent))
        push(e2f ? "e2f1" : "e2f0");
    if(s.iglp != kDefaultIglp)
        push(s.iglp ? "iglp1" : "iglp0");
    if(s.iglp_mode != kDefaultIglpMode)
    {
        snprintf(buf, sizeof(buf), "iglpm%d", s.iglp_mode);
        push(buf);
    }
    if(!streq(s.pv_loop_order, kDefaultPvLoopOrder))
        push("pvkmaj");
    if(s.o_store_width != kDefaultOStoreWidth)
    {
        snprintf(buf, sizeof(buf), "osw%d", s.o_store_width);
        push(buf);
    }
    if(s.pv_priority)
    {
        snprintf(buf, sizeof(buf), "prio%d", s.pv_priority);
        push(buf);
    }
    if(s.has_pv_sched_fence_mask)
    {
        snprintf(buf, sizeof(buf), "fence%x", static_cast<unsigned>(s.pv_sched_fence_mask));
        push(buf);
    }
    if(s.causal_diag_split)
        push("dsplit");
    if(s.window_wave_skip)
        push("wskip");
    if(s.emit_lse)
        push("lse");
    if(s.kv_segments != 1)
    {
        snprintf(buf, sizeof(buf), "kvs%d", s.kv_segments);
        push(buf);
    }
    if(s.use_additive_bias)
    {
        push("addb");
        const bool x4 = rocke_gfx942_attention_dense_resolved_use_bias_x4(&s);
        if(x4 != use_bias_x4_policy(s))
            push(x4 ? "bx41" : "bx40");
    }
    if(s.qk_lookahead)
        push("qkla");
    return out;
}

rocke_dense_detail::abi_t abi_of(const rocke_gfx942_attention_dense_spec_t& s)
{
    rocke_dense_detail::abi_t abi = {};
    abi.base = &s.base;
    abi.arch = "gfx942";
    abi.runtime_shape = rocke_gfx942_attention_dense_runtime_shape(&s);
    abi.lookahead = lookahead(s);
    abi.fp8_kv_dtype = fp8_kv(s) ? s.kv_storage_dtype : NULL;
    abi.emit_lse = s.emit_lse;
    abi.kv_segments = s.kv_segments;
    abi.use_additive_bias = s.use_additive_bias;
    return abi;
}
} // namespace

rocke_gfx942_attention_dense_spec_t rocke_gfx942_attention_dense_spec_default(void)
{
    rocke_gfx942_attention_dense_spec_t s = {};
    s.base = rocke_attention_dense_spec_default();
    s.lds_row_pad = kDefaultLdsRowPad;
    s.iglp = kDefaultIglp;
    s.lds_num_buffers = 1;
    s.v_reg_prefetch = false;
    s.iglp_mode = kDefaultIglpMode;
    s.pv_loop_order = kDefaultPvLoopOrder;
    s.o_store_width = kDefaultOStoreWidth;
    s.pv_priority = 0;
    s.causal_diag_split = false;
    s.window_wave_skip = false;
    s.emit_lse = false;
    s.kv_segments = 1;
    s.use_additive_bias = false;
    s.qk_lookahead = false;
    s.kv_storage_dtype = NULL;
    s.right_bound = 0;
    return s;
}

rocke_attention_dense_traits_t rocke_gfx942_attention_dense_traits(void)
{
    auto t = rocke_attention_dense_traits_base();
    t.type_name = "Gfx942AttentionDenseSpec";
    t.supports_noncausal_window = true;
    t.supports_noncausal_cross_length_ragged = true;
    t.supports_bottom_right_keyless_rows = true;
    t.persist_decodes = kPersistDecodes;
    t.num_persist_decodes = sizeof(kPersistDecodes) / sizeof(kPersistDecodes[0]);
    return t;
}

bool rocke_gfx942_attention_dense_spec_validate(const rocke_gfx942_attention_dense_spec_t* s,
                                                char* reason,
                                                size_t cap)
{
    if(s == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense spec is NULL");
    const auto t = rocke_gfx942_attention_dense_traits();
    return rocke_dense_detail::validate(&s->base,
                                        &t,
                                        lookahead(*s),
                                        rocke_gfx942_attention_dense_kv_elem_bytes(s),
                                        reason,
                                        cap)
           && validate_arch(s, reason, cap);
}

int rocke_gfx942_attention_dense_kv_elem_bytes(const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL)
        return 0;
    return fp8_kv(*s) ? 1 : rocke_dense_detail::base_kv_elem_bytes;
}

int rocke_gfx942_dense_rows_per_instr(int head_size)
{
    return head_size > 0 ? kDmaElemsPerInstr / head_size : 0;
}

bool rocke_gfx942_dense_default_use_exp2_fast(int head_size, const char* dtype, bool persistent)
{
    if(streq(dtype, "bf16") && head_size == 128 && !persistent)
        return false;
    return true;
}

bool rocke_gfx942_dense_default_use_cfvst(int head_size, const char* dtype, bool paged)
{
    (void)dtype;
    return rocke_gfx942_dense_rows_per_instr(head_size) == 1 && !paged;
}

int64_t rocke_gfx942_dense_v_swizzle_width(int block_n)
{
    // max(64, 1 << (block_n - 1).bit_length()), exact for every int block_n: the
    // width reaches 2^31 for block_n > 2^30, so it is int64 (bit_length takes |x|).
    const int64_t m = static_cast<int64_t>(block_n) - 1;
    const uint64_t mag = static_cast<uint64_t>(m < 0 ? -m : m);
    const int64_t pow2 = int64_t{1} << std::bit_width(mag);
    return pow2 > 64 ? pow2 : 64;
}

bool rocke_gfx942_dense_use_v_swizzle(int head_size, const char* dtype, bool paged)
{
    return rocke_gfx942_dense_default_use_cfvst(head_size, dtype, paged);
}

int64_t rocke_gfx942_dense_v_row_pad(int head_size, const char* dtype, int block_n, bool paged)
{
    if(!rocke_gfx942_dense_default_use_cfvst(head_size, dtype, paged))
        return 8;
    return rocke_gfx942_dense_v_swizzle_width(block_n) - block_n;
}

int rocke_gfx942_dense_tuned_waves_per_eu(int head_size, const char* dtype)
{
    if(streq(dtype, "bf16") && head_size == 64)
        return 4;
    return 2;
}

int64_t rocke_gfx942_dense_lds_row_stride(const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL)
        return 0;
    if(rocke_gfx942_dense_rows_per_instr(s->base.head_size) == 1)
        return static_cast<int64_t>(s->base.head_size) + s->lds_row_pad;
    return s->base.head_size;
}

bool rocke_gfx942_dense_k_group_pad_active(const rocke_attention_dense_spec_t* base)
{
    return base != NULL && base->lds_k_group_pad > 0
           && rocke_gfx942_dense_rows_per_instr(base->head_size) > 1;
}

int64_t rocke_gfx942_dense_k_group_stride(const rocke_attention_dense_spec_t* base)
{
    if(base == NULL)
        return 0;
    return static_cast<int64_t>(rocke_gfx942_dense_rows_per_instr(base->head_size))
               * base->head_size
           + base->lds_k_group_pad;
}

bool rocke_gfx942_dense_bf16_cfvst_supported(const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL)
        return false;
    const auto& b = s->base;
    return streq(b.dtype, "bf16") && b.head_size == 128 && b.causal && !b.causal_bottom_right
           && b.sliding_window == 0 && !b.use_sinks && s->right_bound == 0 && !b.ragged;
}

bool rocke_gfx942_dense_use_kdb(const rocke_gfx942_attention_dense_spec_t* s)
{
    return s != NULL && use_kdb(*s);
}

bool rocke_gfx942_dense_use_vpf(const rocke_gfx942_attention_dense_spec_t* s)
{
    return s != NULL && use_vpf(*s);
}

bool rocke_gfx942_dense_uses_pipeline(const rocke_gfx942_attention_dense_spec_t* s)
{
    return s != NULL && uses_pipeline(*s);
}

int64_t rocke_gfx942_dense_v_row_stride(const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL)
        return 0;
    return static_cast<int64_t>(s->base.block_n)
           + rocke_gfx942_attention_dense_resolved_v_row_pad(s);
}

bool rocke_gfx942_dense_reads_strides(const rocke_gfx942_attention_dense_spec_t* s)
{
    return s != NULL && rocke_gfx942_attention_dense_runtime_shape(s) && !s->use_additive_bias
           && s->kv_storage_dtype == NULL && !uses_pipeline(*s);
}

rocke_status_t rocke_gfx942_dense_lds_bytes(const rocke_gfx942_attention_dense_spec_t* s,
                                            int64_t* out)
{
    if(s == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    const auto& b = s->base;
    const int rpi = rocke_gfx942_dense_rows_per_instr(b.head_size);
    // No K/V row fits one async-DMA instruction (head_size outside 1..128): the
    // footprint is undefined, not zero.
    if(rpi <= 0)
        return ROCKE_ERR_VALUE;
    /* K and V tiles are bf16/fp16 (2 B). K rows go through the grouped stride when
     * the group pad is active; V is the transposed CFVST tile or the row stride. */
    int64_t k_bytes = 0;
    if(rocke_gfx942_dense_k_group_pad_active(&b))
    {
        if(!rocke_intexpr_checked_mul(
               b.block_n / rpi, rocke_gfx942_dense_k_group_stride(&b), &k_bytes)
           || !rocke_intexpr_checked_mul(k_bytes, 2, &k_bytes))
            return ROCKE_ERR_VALUE;
    }
    else
    {
        if(!rocke_intexpr_checked_mul(b.block_n, rocke_gfx942_dense_lds_row_stride(s), &k_bytes)
           || !rocke_intexpr_checked_mul(k_bytes, 2, &k_bytes))
            return ROCKE_ERR_VALUE;
    }
    if(!rocke_intexpr_checked_mul(k_bytes, s->lds_num_buffers, &k_bytes))
        return ROCKE_ERR_VALUE;

    int64_t v_bytes = 0;
    if(rocke_gfx942_attention_dense_resolved_use_cfvst(s))
    {
        const int64_t vrow = rocke_gfx942_dense_v_row_stride(s);
        if(!rocke_intexpr_checked_mul(b.head_size, vrow, &v_bytes)
           || !rocke_intexpr_checked_mul(v_bytes, 2, &v_bytes)
           || (s->qk_lookahead && !rocke_intexpr_checked_mul(v_bytes, 2, &v_bytes)))
            return ROCKE_ERR_VALUE;
    }
    else
    {
        if(!rocke_intexpr_checked_mul(b.block_n, rocke_gfx942_dense_lds_row_stride(s), &v_bytes)
           || !rocke_intexpr_checked_mul(v_bytes, 2, &v_bytes))
            return ROCKE_ERR_VALUE;
    }
    int64_t total = 0;
    if(!rocke_intexpr_checked_add(k_bytes, v_bytes, &total))
        return ROCKE_ERR_VALUE;
    *out = total;
    return ROCKE_OK;
}

bool rocke_gfx942_attention_dense_resolved_use_cfvst(const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL)
        return false;
    if(s->has_use_cfvst)
        return s->use_cfvst;
    return rocke_gfx942_dense_default_use_cfvst(s->base.head_size, s->base.dtype, s->base.paged);
}

int64_t
    rocke_gfx942_attention_dense_resolved_v_row_pad(const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL)
        return 0;
    if(s->has_v_row_pad)
        return s->v_row_pad;
    return rocke_gfx942_dense_v_row_pad(
        s->base.head_size, s->base.dtype, s->base.block_n, s->base.paged);
}

bool rocke_gfx942_attention_dense_resolved_use_v_swizzle(
    const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL || !rocke_gfx942_attention_dense_resolved_use_cfvst(s))
        return false;
    if(s->has_use_v_swizzle)
        return s->use_v_swizzle;
    return rocke_gfx942_dense_use_v_swizzle(s->base.head_size, s->base.dtype, s->base.paged);
}

bool rocke_gfx942_attention_dense_resolved_use_exp2_fast(
    const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL)
        return false;
    if(s->has_use_exp2_fast)
        return s->use_exp2_fast;
    return rocke_gfx942_dense_default_use_exp2_fast(
        s->base.head_size, s->base.dtype, s->base.persistent);
}

bool rocke_gfx942_attention_dense_resolved_use_bias_x4(const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL || !s->use_additive_bias)
        return false;
    if(s->has_use_bias_x4)
        return s->use_bias_x4;
    return use_bias_x4_policy(*s);
}

int rocke_gfx942_attention_dense_resolved_waves_per_eu(const rocke_gfx942_attention_dense_spec_t* s)
{
    return s == NULL ? 0 : s->base.waves_per_eu;
}

bool rocke_gfx942_attention_dense_runtime_shape(const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL)
        return false;
    return !(s->base.ragged || s->base.varlen || s->base.paged);
}

bool rocke_gfx942_attention_dense_has_keyless_bottom_right_rows(
    const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL)
        return false;
    const auto& b = s->base;
    return b.causal && b.causal_bottom_right
           && (rocke_gfx942_attention_dense_runtime_shape(s) || b.seqlen_q > b.seqlen_kv);
}

rocke_status_t
    rocke_gfx942_attention_dense_runtime_param_fields(const rocke_gfx942_attention_dense_spec_t* s,
                                                      rocke_attention_dense_fields_t* out)
{
    if(s == NULL)
        return ROCKE_ERR_VALUE;
    return rocke_dense_detail::abi_runtime_param_fields(abi_of(*s), out);
}

rocke_status_t rocke_gfx942_attention_dense_runtime_kernarg_fields(
    const rocke_gfx942_attention_dense_spec_t* s, rocke_attention_dense_fields_t* out)
{
    if(s == NULL)
        return ROCKE_ERR_VALUE;
    return rocke_dense_detail::abi_kernarg_fields(abi_of(*s), out);
}

rocke_status_t rocke_gfx942_attention_dense_name_parts(const rocke_gfx942_attention_dense_spec_t* s,
                                                       rocke_attention_dense_name_parts_t* out)
{
    if(s == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    if(rocke_attention_dense_name_parts_base(&s->base, lookahead(*s), out) != ROCKE_OK)
        return ROCKE_ERR_VALUE;
    if(!rocke_dense_detail::band_name_parts(s->right_bound, out))
        return ROCKE_ERR_VALUE;
    const bool rt = rocke_gfx942_attention_dense_runtime_shape(s);
    out->shape_parts = !rt;
    out->head_parts = !rt;
    return ROCKE_OK;
}

rocke_status_t rocke_gfx942_attention_dense_kernel_name(
    const rocke_gfx942_attention_dense_spec_t* s, char* out, size_t out_cap)
{
    if(s == NULL || out == NULL || out_cap == 0)
        return ROCKE_ERR_VALUE;
    rocke_attention_dense_name_parts_t parts;
    if(rocke_gfx942_attention_dense_name_parts(s, &parts) != ROCKE_OK)
        return ROCKE_ERR_VALUE;
    char base_name[ROCKE_ATTENTION_DENSE_NAME_CAP];
    const auto st = rocke_dense_detail::kernel_name(
        &s->base, &parts, fp8_kv(*s) ? "kvfp8e4m3" : NULL, base_name, sizeof(base_name));
    if(st != ROCKE_OK)
        return st;
    std::string full(base_name);
    full += "_gfx942";
    if(!rocke_gfx942_attention_dense_runtime_shape(s))
    {
        char bbuf[32];
        snprintf(bbuf, sizeof(bbuf), "_b%d", s->base.batch);
        full += bbuf;
    }
    char wbuf[32];
    snprintf(wbuf, sizeof(wbuf), "_wpe%d", rocke_gfx942_attention_dense_resolved_waves_per_eu(s));
    full += wbuf;
    full += tuning_name_tags(*s);
    if(full.size() + 1 > out_cap)
        return ROCKE_ERR_VALUE;
    memcpy(out, full.c_str(), full.size() + 1);
    return ROCKE_OK;
}

bool rocke_gfx942_supports_attention_dense(const rocke_gfx942_attention_dense_spec_t* s,
                                           const char* arch,
                                           char* reason,
                                           size_t cap)
{
    const char* target = arch != NULL ? arch : "gfx942";
    if(strcmp(target, "gfx942") != 0)
        ROCKE_SPEC_FAIL(
            reason, cap, "kernels.gfx942.attention_dense is gfx942-only (got %s)", target);
    if(s == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "spec must be an AttentionDenseSpec, got NoneType");
    const auto& b = s->base;
    if(b.causal_bottom_right && b.sliding_window)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "NOT_YET_IMPLEMENTED: gfx942 attention_dense: causal_bottom_right is not "
                        "supported with "
                        "sliding_window>0");
    if(!streq(b.dtype, "bf16") && !streq(b.dtype, "fp16"))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "gfx942 attention_dense supports ('bf16', 'fp16'), got %s",
                        b.dtype != NULL ? b.dtype : "None");
    if(b.head_size != 64 && b.head_size != 128)
        ROCKE_SPEC_FAIL(
            reason, cap, "gfx942 attention_dense scope is D[64, 128], got D%d", b.head_size);

    const auto traits = rocke_gfx942_attention_dense_traits();
    if(!rocke_dense_detail::preflight(&b,
                                      &traits,
                                      lookahead(*s),
                                      rocke_gfx942_attention_dense_kv_elem_bytes(s),
                                      validate_arch,
                                      s,
                                      reason,
                                      cap))
        return false;

    if(b.varlen)
        ROCKE_SPEC_FAIL(
            reason, cap, "NOT_YET_IMPLEMENTED: gfx942 attention_dense: varlen not yet supported");
    if(s->use_additive_bias)
    {
        if(s->kv_segments != 1)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "NOT_YET_IMPLEMENTED: gfx942 attention_dense: use_additive_bias is "
                            "not supported with kv_segments > 1 (the segment store skips the "
                            "bias epilogue)");
        if(b.paged)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "NOT_YET_IMPLEMENTED: gfx942 attention_dense: use_additive_bias is "
                            "not supported with paged K/V");
        if(b.ragged)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "gfx942 attention_dense: use_additive_bias is not supported with "
                            "ragged lengths (the bias read has no partial-tile bound)");
        if(uses_pipeline(*s))
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "NOT_YET_IMPLEMENTED: gfx942 attention_dense: use_additive_bias is "
                            "not supported with the lds_num_buffers=2 / v_reg_prefetch=True "
                            "pipeline");
    }

    if(b.block_m <= 0 || b.block_m % 32 != 0)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "block_m must be a positive multiple of 32, got %d: the body derives "
                        "WAVES = block_m // 32, which floors, so a non-multiple leaves the top "
                        "rows of every query block uncovered by any wave -- never computed and "
                        "never written",
                        b.block_m);
    const int64_t cta_threads = (static_cast<int64_t>(b.block_m) / 32) * 64;
    if(cta_threads > 1024)
        ROCKE_SPEC_FAIL(
            reason,
            cap,
            "block_m=%d needs a %lld-thread CTA, past the 1024-thread workgroup maximum",
            b.block_m,
            static_cast<long long>(cta_threads));
    if(b.ragged && b.paged)
    {
        const std::string detail = rocke_dense_detail::partial_tile_reason(&b);
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "gfx942 attention_dense: paged K/V with a partial query or key tile "
                        "(%s) is not yet supported",
                        detail.c_str());
    }
    if(!b.ragged && b.seqlen_q % b.block_m != 0)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "seqlen_q=%d must be a multiple of block_m=%d: the last query tile would "
                        "otherwise run past seqlen_q, and Q/O are addressed without a bounds check",
                        b.seqlen_q,
                        b.block_m);

    const struct
    {
        const char* name;
        int64_t val;
    } pads[] = {{"lds_row_pad", s->lds_row_pad},
                {"v_row_pad", rocke_gfx942_attention_dense_resolved_v_row_pad(s)}};
    for(const auto& p : pads)
    {
        if(p.val < 0 || p.val % 4 != 0)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "%s must be a non-negative multiple of 4 elements (8 bytes) so the "
                            "LDS pitch stays aligned for the n=4 ds_read, got %lld",
                            p.name,
                            static_cast<long long>(p.val));
    }

    const int wpe = rocke_gfx942_attention_dense_resolved_waves_per_eu(s);
    if(wpe <= 0)
        ROCKE_SPEC_FAIL(reason, cap, "waves_per_eu must be positive, got %d", wpe);

    const bool cfvst = rocke_gfx942_attention_dense_resolved_use_cfvst(s);
    const bool def_cfvst = rocke_gfx942_dense_default_use_cfvst(b.head_size, b.dtype, b.paged);
    if(cfvst && !def_cfvst)
    {
        if(b.paged)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "NOT_YET_IMPLEMENTED: use_cfvst=True is rejected with paged K/V: "
                            "the conflict-free-V loader has no block-table lookup");
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "NOT_YET_IMPLEMENTED: use_cfvst=True is rejected at D%d/%s: the "
                        "conflict-free-V store is only tile-exact on the rows-per-DMA==1 path",
                        b.head_size,
                        b.dtype);
    }

    if(s->has_use_v_swizzle && s->use_v_swizzle && !cfvst)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "use_v_swizzle=True is rejected at D%d/%s: the XOR bank-conflict swizzle "
                        "only exists on the conflict-free-V path -- there is no transposed "
                        "V_lds to swizzle otherwise",
                        b.head_size,
                        b.dtype);

    if(s->lds_num_buffers != 1 && s->lds_num_buffers != 2)
        ROCKE_SPEC_FAIL(reason, cap, "lds_num_buffers must be 1 or 2");
    if(uses_pipeline(*s)
       && !(b.persistent && rocke_gfx942_dense_bf16_cfvst_supported(s) && cfvst && b.block_n == 64))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "NOT_YET_IMPLEMENTED: lds_num_buffers=2 or v_reg_prefetch=True requires "
                        "persistent=True, bf16 D128 top-left causal CFVST at block_n=64, without "
                        "sliding_window, sinks, right_bound or ragged lengths");

    if(s->iglp_mode != 0 && s->iglp_mode != 1)
        ROCKE_SPEC_FAIL(reason, cap, "iglp_mode must be 0 or 1, got %d", s->iglp_mode);
    if(s->iglp_mode != kDefaultIglpMode && !s->iglp)
        ROCKE_SPEC_FAIL(reason, cap, "iglp_mode only applies with iglp=True");

    if(!streq(s->pv_loop_order, "d_major") && !streq(s->pv_loop_order, "k_major"))
    {
        if(s->pv_loop_order == NULL)
            ROCKE_SPEC_FAIL(
                reason, cap, "pv_loop_order must be one of ('d_major', 'k_major'), got None");
        const size_t n = rocke_py_str_repr(s->pv_loop_order, NULL, 0);
        char small[128];
        if(n < sizeof(small))
        {
            rocke_py_str_repr(s->pv_loop_order, small, sizeof(small));
            ROCKE_SPEC_FAIL(
                reason, cap, "pv_loop_order must be one of ('d_major', 'k_major'), got %s", small);
        }
        std::string quoted(n, '\0');
        rocke_py_str_repr(s->pv_loop_order, quoted.data(), quoted.size() + 1);
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "pv_loop_order must be one of ('d_major', 'k_major'), got %s",
                        quoted.c_str());
    }

    if(s->o_store_width != 1 && s->o_store_width != 2 && s->o_store_width != 4)
        ROCKE_SPEC_FAIL(
            reason, cap, "o_store_width must be one of (1, 2, 4), got %d", s->o_store_width);
    if(s->o_store_width != kDefaultOStoreWidth && streq(b.dtype, "fp16"))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "o_store_width=%d is bf16-only: narrower fp16 stores are not "
                        "bit-identical to the width-4 output",
                        s->o_store_width);

    if(s->pv_priority < 0 || s->pv_priority > 3)
        ROCKE_SPEC_FAIL(reason, cap, "pv_priority must be in 0..3, got %d", s->pv_priority);
    if(s->has_pv_sched_fence_mask)
    {
        if(s->pv_sched_fence_mask < 0 || s->pv_sched_fence_mask > kSchedBarrierMaskMax)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "pv_sched_fence_mask must be in 0..0x7ff, got %d",
                            s->pv_sched_fence_mask);
        if(s->iglp)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "pv_sched_fence_mask and iglp are exclusive: iglp owns the loop "
                            "schedule");
    }

    if(s->window_wave_skip && !(b.causal && b.sliding_window))
        ROCKE_SPEC_FAIL(reason, cap, "window_wave_skip applies only to a causal sliding window");
    if(s->causal_diag_split && (!b.causal || b.sliding_window))
        ROCKE_SPEC_FAIL(
            reason,
            cap,
            "causal_diag_split applies only to causal attention without a sliding window");
    if(s->qk_lookahead
       && !(use_kdb(*s) && use_vpf(*s) && cfvst
            && rocke_gfx942_attention_dense_resolved_use_v_swizzle(s) && s->causal_diag_split))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "qk_lookahead is built on the KDB/VPF pipeline: it needs "
                        "lds_num_buffers=2, v_reg_prefetch, CFVST with the V swizzle and "
                        "causal_diag_split");
    if(s->qk_lookahead
       && (s->lds_row_pad != 0 || rocke_gfx942_attention_dense_resolved_v_row_pad(s) != 0))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "qk_lookahead needs lds_row_pad=0 and v_row_pad=0: its two K and two "
                        "V^T slots fill the 64 KiB LDS");
    if(s->qk_lookahead && b.waves_per_eu > 2)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "qk_lookahead fills the 64 KiB LDS with 8 waves (2 waves/SIMD on "
                        "gfx942), so waves_per_eu=%d exceeds the hardware cap",
                        b.waves_per_eu);
    if(s->qk_lookahead && (s->iglp || s->pv_priority != 0 || s->has_pv_sched_fence_mask))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "qk_lookahead places every MFMA and VALU op itself: iglp, pv_priority "
                        "and pv_sched_fence_mask are exclusive with it");
    if(s->qk_lookahead && (b.block_m != 256 || s->emit_lse || b.paged || s->kv_segments != 1))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "NOT_YET_IMPLEMENTED: qk_lookahead supports block_m 256 only, without "
                        "LSE, paging or KV segments");
    if(s->qk_lookahead && s->o_store_width != kDefaultOStoreWidth)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "o_store_width=%d is rejected with qk_lookahead: "
                        "it stores O through LDS and does not read o_store_width",
                        s->o_store_width);

    if(!rocke_attention_dense_check_kv_segments(
           &b, s->kv_segments, s->emit_lse, s->use_additive_bias, reason, cap))
        return false;

    if(rocke_gfx942_attention_dense_resolved_use_v_swizzle(s))
    {
        const int64_t vldrow = rocke_gfx942_dense_v_row_stride(s);
        if(vldrow < 64 || (vldrow & (vldrow - 1)) != 0)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "use_v_swizzle needs a pow2 V^T row >= 64 but block_n=%d + v_row_pad "
                            "gives V_LDROW=%lld; leave v_row_pad=None (derived) or set "
                            "use_v_swizzle=False to sweep the pad",
                            b.block_n,
                            static_cast<long long>(vldrow));
    }

    const int waves = b.block_m / 32;
    const int rpi = rocke_gfx942_dense_rows_per_instr(b.head_size);
    if(b.block_n % waves != 0 || (b.block_n / waves) % rpi != 0)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "block_n=%d over %d waves gives ROWS_PER_WAVE=%d, not a multiple of "
                        "ROWS_PER_INSTR=%d (D=%d); the async K/V DMA would skip rows",
                        b.block_n,
                        waves,
                        b.block_n / waves,
                        rpi,
                        b.head_size);

    if(cfvst)
    {
        const int64_t threads = static_cast<int64_t>(waves) * 64;
        const int64_t vblocks = static_cast<int64_t>(b.block_n / 2) * (b.head_size / 2);
        if(vblocks % threads != 0)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "cfvst: V 2x2 block count %lld (block_n=%d, D=%d) is not a multiple "
                            "of the %lld-thread CTA",
                            static_cast<long long>(vblocks),
                            b.block_n,
                            b.head_size,
                            static_cast<long long>(threads));
    }

    int64_t lds = 0;
    if(rocke_gfx942_dense_lds_bytes(s, &lds) != ROCKE_OK)
        ROCKE_SPEC_FAIL(reason, cap, "LDS footprint overflow");
    const rocke_arch_target_t* arch_info = rocke_arch_target_from_gfx("gfx942");
    const int64_t capacity = arch_info != NULL ? arch_info->lds_capacity_bytes : 65536;
    if(lds > capacity)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "K_lds+V_lds needs %lld B at block_n=%d, D=%d, which exceeds the %s LDS "
                        "capacity (%lld B)",
                        static_cast<long long>(lds),
                        b.block_n,
                        b.head_size,
                        target,
                        static_cast<long long>(capacity));

    if(s->kv_storage_dtype != NULL)
    {
        char chunk_err[256];
        if(!rocke_attention_dense_fp8_kv_chunks_per_thread(
               b.block_n, b.head_size, waves * 64, NULL, chunk_err, sizeof(chunk_err)))
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "NOT_YET_IMPLEMENTED: gfx942 attention_dense: %s (block_m=%d); the "
                            "loader emits no tail guard",
                            chunk_err,
                            b.block_m);
        if(cfvst)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "NOT_YET_IMPLEMENTED: gfx942 attention_dense: fp8 KV with the "
                            "conflict-free transposed V path (use_cfvst); the sync-dequant "
                            "loader fills the natural [token, dim] V_lds, not the V^T layout");
        if(b.paged)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "NOT_YET_IMPLEMENTED: gfx942 attention_dense: fp8 KV with paged=True; "
                            "the sync-dequant loader reads a contiguous KV range");
        if(b.persistent)
            ROCKE_SPEC_FAIL(
                reason,
                cap,
                "NOT_YET_IMPLEMENTED: gfx942 attention_dense: fp8 KV with persistent=True");
        if(b.use_sinks)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "NOT_YET_IMPLEMENTED: gfx942 attention_dense: fp8 KV with attention "
                            "sinks; the combination emits but is unvalidated");
        if(s->use_additive_bias)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "NOT_YET_IMPLEMENTED: gfx942 attention_dense: fp8 KV with the "
                            "additive bias; the combination emits but is unvalidated");
    }

    clear_reason(reason, cap);
    return true;
}

rocke_status_t rocke_gfx942_attention_dense_grid(const rocke_gfx942_attention_dense_spec_t* s,
                                                 int out[3])
{
    if(s == NULL)
        return ROCKE_ERR_VALUE;
    return rocke_dense_detail::grid(&s->base, lookahead(*s), s->kv_segments, out);
}

rocke_status_t rocke_gfx942_attention_dense_block(const rocke_gfx942_attention_dense_spec_t* s,
                                                  int out[3])
{
    if(s == NULL)
        return ROCKE_ERR_VALUE;
    return rocke_dense_detail::block(&s->base, out);
}

rocke_status_t rocke_gfx942_attention_dense_signature(rocke_arena_t* arena,
                                                      const rocke_gfx942_attention_dense_spec_t* s,
                                                      const rocke_sig_entry_t** items,
                                                      size_t* count)
{
    if(s == NULL)
        return ROCKE_ERR_VALUE;
    return rocke_dense_detail::abi_signature(arena, abi_of(*s), items, count);
}

bool rocke_gfx942_attention_dense_runtime_args(const rocke_gfx942_attention_dense_spec_t* s,
                                               rocke_attention_dense_runtime_args_t* out,
                                               char* reason,
                                               size_t cap)
{
    if(s == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense runtime args are NULL");
    return rocke_dense_detail::abi_runtime_args(abi_of(*s), out, reason, cap);
}
