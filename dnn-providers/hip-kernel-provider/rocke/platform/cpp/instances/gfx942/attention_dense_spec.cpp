// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/* Host-only port of library/kernels/gfx942/attention_dense.py. The shared
 * validator/decode registry remains in instances/common/attention_dense_spec.cpp.
 * No builder, launcher, or provider dependencies belong in this layer. */
#include "../common/attention_dense_spec_internal.h"
#include "rocke/arch_target.h"
#include "rocke/instance_gfx942_attention_dense.h"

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
    = {"auto", "bt_hkv_minor", "hkv_major", "hq_minor_swz", "qb_major"};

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

bool use_bias_x4_policy(const rocke_gfx942_attention_dense_spec_t& s)
{
    (void)s;
    return true;
}

bool validate_arch(const void* ctx, char* reason, size_t cap)
{
    const auto* s = static_cast<const rocke_gfx942_attention_dense_spec_t*>(ctx);
    if(s == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense spec is NULL");
    if(s->has_use_bias_x4 && !s->use_additive_bias)
        ROCKE_SPEC_FAIL(reason, cap, "use_bias_x4 applies only with use_additive_bias=True");
    clear_reason(reason, cap);
    return true;
}

bool checked_mul_i64(int64_t a, int64_t b, int64_t* out)
{
    if(a != 0 && (b > INT64_MAX / (a > 0 ? a : -a) || b < INT64_MIN / (a > 0 ? a : -a)))
        return false;
    *out = a * b;
    return true;
}

bool checked_add_i64(int64_t a, int64_t b, int64_t* out)
{
    if((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b))
        return false;
    *out = a + b;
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
    const int vp = rocke_gfx942_attention_dense_resolved_v_row_pad(&s);
    if(vp
       != rocke_gfx942_dense_v_row_pad(
           s.base.head_size, s.base.dtype, s.base.block_n, s.base.paged))
    {
        snprintf(buf, sizeof(buf), "vrowpad%d", vp);
        push(buf);
    }
    const bool cfvst = rocke_gfx942_attention_dense_resolved_use_cfvst(&s);
    const bool def_cfvst
        = rocke_gfx942_dense_default_use_cfvst(s.base.head_size, s.base.dtype, s.base.paged);
    if(cfvst != def_cfvst)
        push(cfvst ? "cfvst1" : "cfvst0");
    const bool swz = rocke_gfx942_attention_dense_resolved_use_v_swizzle(&s);
    if(swz != (cfvst && def_cfvst))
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
    return out;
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
    return s;
}

rocke_attention_dense_traits_t rocke_gfx942_attention_dense_traits(void)
{
    auto t = rocke_attention_dense_traits_base();
    t.type_name = "Gfx942AttentionDenseSpec";
    t.supports_noncausal_window = false;
    t.supports_noncausal_cross_length_ragged = false;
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
    return rocke_dense_detail::validate(
               &s->base, &t, false, rocke_dense_detail::base_kv_elem_bytes, reason, cap)
           && validate_arch(s, reason, cap);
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

int rocke_gfx942_dense_v_swizzle_width(int block_n)
{
    if(block_n <= 1)
        return 64;
    const unsigned bw = std::bit_width(static_cast<unsigned>(block_n - 1));
    if(bw >= 30)
        return 0;
    const int pow2 = 1 << bw;
    return pow2 > 64 ? pow2 : 64;
}

bool rocke_gfx942_dense_use_v_swizzle(int head_size, const char* dtype, bool paged)
{
    return rocke_gfx942_dense_default_use_cfvst(head_size, dtype, paged);
}

int rocke_gfx942_dense_v_row_pad(int head_size, const char* dtype, int block_n, bool paged)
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

int rocke_gfx942_dense_lds_row_stride(const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL)
        return 0;
    if(rocke_gfx942_dense_rows_per_instr(s->base.head_size) == 1)
        return s->base.head_size + s->lds_row_pad;
    return s->base.head_size;
}

bool rocke_gfx942_dense_k_group_pad_active(const rocke_attention_dense_spec_t* base)
{
    return base != NULL && base->lds_k_group_pad > 0
           && rocke_gfx942_dense_rows_per_instr(base->head_size) > 1;
}

int rocke_gfx942_dense_k_group_stride(const rocke_attention_dense_spec_t* base)
{
    if(base == NULL)
        return 0;
    return rocke_gfx942_dense_rows_per_instr(base->head_size) * base->head_size
           + base->lds_k_group_pad;
}

bool rocke_gfx942_dense_bf16_cfvst_supported(const rocke_gfx942_attention_dense_spec_t* s)
{
    if(s == NULL)
        return false;
    const auto& b = s->base;
    return streq(b.dtype, "bf16") && b.head_size == 128 && b.causal && !b.causal_bottom_right
           && b.sliding_window == 0 && !b.use_sinks;
}

bool rocke_gfx942_dense_reads_strides(const rocke_gfx942_attention_dense_spec_t* s)
{
    return s != NULL && rocke_gfx942_attention_dense_runtime_shape(s) && !s->use_additive_bias
           && !(use_kdb(*s) || use_vpf(*s));
}

rocke_status_t rocke_gfx942_dense_lds_bytes(const rocke_gfx942_attention_dense_spec_t* s,
                                            int64_t* out)
{
    if(s == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    const auto& b = s->base;
    const int rpi = rocke_gfx942_dense_rows_per_instr(b.head_size);
    if(rpi <= 0)
    {
        *out = 0;
        return ROCKE_OK;
    }
    int64_t k_bytes = 0;
    if(rocke_gfx942_dense_k_group_pad_active(&b))
    {
        int64_t kgs = static_cast<int64_t>(rpi) * b.head_size + b.lds_k_group_pad;
        if(!checked_mul_i64(b.block_n / rpi, kgs, &k_bytes)
           || !checked_mul_i64(k_bytes, 2, &k_bytes))
            return ROCKE_ERR_VALUE;
    }
    else
    {
        int64_t row_stride
            = rpi == 1 ? static_cast<int64_t>(b.head_size) + s->lds_row_pad : b.head_size;
        if(!checked_mul_i64(b.block_n, row_stride, &k_bytes)
           || !checked_mul_i64(k_bytes, 2, &k_bytes))
            return ROCKE_ERR_VALUE;
    }
    if(!checked_mul_i64(k_bytes, s->lds_num_buffers, &k_bytes))
        return ROCKE_ERR_VALUE;

    int64_t v_bytes = 0;
    if(rocke_gfx942_attention_dense_resolved_use_cfvst(s))
    {
        int64_t vrow
            = static_cast<int64_t>(b.block_n) + rocke_gfx942_attention_dense_resolved_v_row_pad(s);
        if(!checked_mul_i64(b.head_size, vrow, &v_bytes) || !checked_mul_i64(v_bytes, 2, &v_bytes))
            return ROCKE_ERR_VALUE;
    }
    else
    {
        int64_t row_stride
            = rpi == 1 ? static_cast<int64_t>(b.head_size) + s->lds_row_pad : b.head_size;
        if(!checked_mul_i64(b.block_n, row_stride, &v_bytes)
           || !checked_mul_i64(v_bytes, 2, &v_bytes))
            return ROCKE_ERR_VALUE;
    }
    int64_t total = 0;
    if(!checked_add_i64(k_bytes, v_bytes, &total))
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

int rocke_gfx942_attention_dense_resolved_v_row_pad(const rocke_gfx942_attention_dense_spec_t* s)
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

rocke_status_t
    rocke_gfx942_attention_dense_runtime_param_fields(const rocke_gfx942_attention_dense_spec_t* s,
                                                      rocke_gfx942_dense_fields_t* out)
{
    if(s == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    *out = {};
    if(rocke_gfx942_attention_dense_runtime_shape(s))
    {
        const char* fields[]
            = {"batch", "seqlen_q", "seqlen_kv", "num_query_heads", "num_kv_heads"};
        for(const char* field : fields)
            out->names[out->count++] = field;
    }
    return ROCKE_OK;
}

rocke_status_t rocke_gfx942_attention_dense_runtime_kernarg_fields(
    const rocke_gfx942_attention_dense_spec_t* s, rocke_gfx942_dense_fields_t* out)
{
    if(rocke_gfx942_attention_dense_runtime_param_fields(s, out) != ROCKE_OK)
        return ROCKE_ERR_VALUE;
    if(out->count > 0 && s->base.persistent)
    {
        const rocke_attention_dense_divisor_t* const* fields;
        size_t count;
        if(rocke_attention_dense_persist_divisors(&s->base, false, &fields, &count) != ROCKE_OK)
            return ROCKE_ERR_VALUE;
        for(size_t i = 0; i < count; ++i)
        {
            out->names[out->count++] = fields[i]->magic_name;
            out->names[out->count++] = fields[i]->shift_name;
        }
    }
    return ROCKE_OK;
}

rocke_status_t rocke_gfx942_attention_dense_name_parts(const rocke_gfx942_attention_dense_spec_t* s,
                                                       rocke_attention_dense_name_parts_t* out)
{
    if(s == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    if(rocke_attention_dense_name_parts_base(&s->base, false, out) != ROCKE_OK)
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
    const auto st
        = rocke_dense_detail::kernel_name(&s->base, &parts, NULL, base_name, sizeof(base_name));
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
                        "gfx942 attention_dense: causal_bottom_right is not supported with "
                        "sliding_window>0");
    if(!streq(b.dtype, "bf16") && !streq(b.dtype, "fp16"))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "gfx942 attention_dense supports ('bf16', 'fp16'), got %s",
                        b.dtype != NULL ? b.dtype : "None");
    if(b.head_size != 64 && b.head_size != 128)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "gfx942 attention_dense scope is D[64, 128] (D256 is served by its own "
                        "wide-atom candidates), got D%d",
                        b.head_size);

    const auto traits = rocke_gfx942_attention_dense_traits();
    if(!rocke_dense_detail::preflight(&b,
                                      &traits,
                                      false,
                                      rocke_dense_detail::base_kv_elem_bytes,
                                      validate_arch,
                                      s,
                                      reason,
                                      cap))
        return false;

    if(b.varlen)
        ROCKE_SPEC_FAIL(reason, cap, "gfx942 attention_dense: varlen not yet supported");
    if(b.ragged)
    {
        const std::string detail = rocke_dense_detail::partial_tile_reason(&b);
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "gfx942 attention_dense needs whole tiles: %s "
                        "(the partial-tile path is not yet supported)",
                        detail.c_str());
    }
    if(s->use_additive_bias)
    {
        if(s->kv_segments != 1)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "gfx942 attention_dense: use_additive_bias is not supported with "
                            "kv_segments > 1 (the segment store skips the bias epilogue)");
        if(b.paged)
            ROCKE_SPEC_FAIL(
                reason,
                cap,
                "gfx942 attention_dense: use_additive_bias is not supported with paged K/V");
        if(use_kdb(*s) || use_vpf(*s))
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "gfx942 attention_dense: use_additive_bias is not supported with the "
                            "lds_num_buffers=2 / v_reg_prefetch=True pipeline");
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
    if(b.seqlen_q % b.block_m != 0)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "seqlen_q=%d must be a multiple of block_m=%d: the last query tile would "
                        "otherwise run past seqlen_q, and Q/O are addressed without a bounds check",
                        b.seqlen_q,
                        b.block_m);

    const struct
    {
        const char* name;
        int val;
    } pads[] = {{"lds_row_pad", s->lds_row_pad},
                {"v_row_pad", rocke_gfx942_attention_dense_resolved_v_row_pad(s)}};
    for(const auto& p : pads)
    {
        if(p.val < 0 || p.val % 4 != 0)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "%s must be a non-negative multiple of 4 elements (8 bytes) so the "
                            "LDS pitch stays aligned for the n=4 ds_read, got %d",
                            p.name,
                            p.val);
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
                            "use_cfvst=True is rejected with paged K/V: the conflict-free-V "
                            "loader has no block-table lookup -- see default_use_cfvst");
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "use_cfvst=True is rejected at D%d/%s: the conflict-free-V store is "
                        "measured-negative there (D64 is VGPR-bound and regresses), and it is "
                        "only tile-exact on the rows-per-DMA==1 path -- see default_use_cfvst",
                        b.head_size,
                        b.dtype);
    }

    if(s->has_use_v_swizzle && s->use_v_swizzle && !cfvst)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "use_v_swizzle=True is rejected at D%d/%s: the XOR bank-conflict swizzle "
                        "only exists on the conflict-free-V (D128) path -- there is no transposed "
                        "V_lds to swizzle otherwise",
                        b.head_size,
                        b.dtype);

    if(s->lds_num_buffers != 1 && s->lds_num_buffers != 2)
        ROCKE_SPEC_FAIL(reason, cap, "lds_num_buffers must be 1 or 2");
    if((use_kdb(*s) || use_vpf(*s))
       && !(b.persistent && rocke_gfx942_dense_bf16_cfvst_supported(s) && cfvst && b.block_n == 64))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "NOT_YET_IMPLEMENTED: lds_num_buffers=2 or v_reg_prefetch=True requires "
                        "persistent=True, bf16 D128 top-left causal CFVST at block_n=64, without "
                        "sliding_window or sinks");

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

    if(!rocke_attention_dense_check_kv_segments(
           &b, s->kv_segments, s->emit_lse, s->use_additive_bias, reason, cap))
        return false;

    if(rocke_gfx942_attention_dense_resolved_use_v_swizzle(s))
    {
        const int64_t vldrow
            = static_cast<int64_t>(b.block_n) + rocke_gfx942_attention_dense_resolved_v_row_pad(s);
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

    clear_reason(reason, cap);
    return true;
}

rocke_status_t rocke_gfx942_attention_dense_grid(const rocke_gfx942_attention_dense_spec_t* s,
                                                 int out[3])
{
    if(s == NULL)
        return ROCKE_ERR_VALUE;
    return rocke_dense_detail::grid(&s->base, false, s->kv_segments, out);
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
    if(s == NULL || items == NULL || count == NULL)
        return ROCKE_ERR_VALUE;
    rocke_gfx942_dense_fields_t fields;
    if(rocke_gfx942_attention_dense_runtime_kernarg_fields(s, &fields) != ROCKE_OK)
        return ROCKE_ERR_VALUE;
    rocke_signature_builder_t sig;
    if(rocke_signature_builder_init(&sig, arena) != ROCKE_OK)
        return ROCKE_ERR_VALUE;
    rocke_signature_builder_ptr(&sig, "q_ptr", s->base.dtype, "global");
    rocke_signature_builder_ptr(&sig, "k_ptr", s->base.dtype, "global");
    rocke_signature_builder_ptr(&sig, "v_ptr", s->base.dtype, "global");
    rocke_signature_builder_ptr(&sig, "o_ptr", s->base.dtype, "global");
    rocke_signature_builder_scalar(&sig, "scale", "f32");
    for(size_t i = 0; i < fields.count; ++i)
        rocke_signature_builder_scalar(&sig, fields.names[i], "i32");
    if(s->base.use_sinks)
        rocke_signature_builder_ptr(&sig, "sink_ptr", s->base.dtype, "global");
    if(s->base.paged)
    {
        rocke_signature_builder_ptr(&sig, "block_tables", "i32", "global");
        rocke_signature_builder_ptr(&sig, "kv_lens", "i32", "global");
        rocke_signature_builder_scalar(&sig, "block_table_stride", "i32");
    }
    if(s->emit_lse)
        rocke_signature_builder_ptr(&sig, "lse_ptr", "f32", "global");
    if(s->kv_segments > 1)
        for(const char* name : ROCKE_DENSE_SEGMENT_PARAMS)
            rocke_signature_builder_ptr(&sig, name, "f32", "global");
    if(s->use_additive_bias)
    {
        rocke_signature_builder_ptr(&sig, "additive_bias_ptr", "f32", "global");
        for(const char* name : ROCKE_DENSE_ADDITIVE_BIAS_STRIDE_PARAMS)
            rocke_signature_builder_scalar(&sig, name, "i32");
    }
    for(const char* name : ROCKE_DENSE_STRIDE_PARAMS)
        rocke_signature_builder_scalar(&sig, name, "i32");
    return rocke_signature_builder_build(&sig, items, count);
}

bool rocke_gfx942_attention_dense_runtime_args(const rocke_gfx942_attention_dense_spec_t* s,
                                               rocke_gfx942_dense_runtime_args_t* out,
                                               char* reason,
                                               size_t cap)
{
    if(s == NULL || out == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense runtime args are NULL");
    *out = {};
    rocke_gfx942_dense_fields_t fields;
    if(rocke_gfx942_attention_dense_runtime_param_fields(s, &fields) != ROCKE_OK)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense runtime fields are invalid");
    const int values[] = {s->base.batch,
                          s->base.seqlen_q,
                          s->base.seqlen_kv,
                          s->base.num_query_heads,
                          s->base.num_kv_heads};
    for(size_t i = 0; i < fields.count; ++i)
        out->items[out->count++] = {fields.names[i], values[i]};
    if(s->base.persistent && rocke_gfx942_attention_dense_runtime_shape(s))
    {
        rocke_attention_dense_fastdiv_values_t pairs;
        if(!rocke_attention_dense_fastdiv_values(&s->base, false, "gfx942", &pairs, reason, cap))
        {
            *out = {};
            return false;
        }
        const rocke_attention_dense_divisor_t* const* divisors;
        size_t n;
        if(rocke_attention_dense_persist_divisors(&s->base, false, &divisors, &n) != ROCKE_OK)
            ROCKE_SPEC_FAIL(reason, cap, "attention dense persistent decode is unknown");
        for(size_t i = 0; i < n; ++i)
        {
            out->items[out->count++] = {divisors[i]->magic_name, pairs.magic[i]};
            out->items[out->count++] = {divisors[i]->shift_name, pairs.shift[i]};
        }
    }
    int32_t strides[ROCKE_DENSE_STRIDE_COUNT];
    if(!rocke_attention_dense_packed_launch_strides(&s->base, strides, reason, cap))
    {
        *out = {};
        return false;
    }
    for(int i = 0; i < ROCKE_DENSE_STRIDE_COUNT; ++i)
        out->items[out->count++] = {ROCKE_DENSE_STRIDE_PARAMS[i], strides[i]};
    clear_reason(reason, cap);
    return true;
}
