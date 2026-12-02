// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_bias.cpp -- per-output-channel bias of the convolution forward kernels
 * (C++ twin of the library's kernels/conv/conv_bias.py). See
 * instance_conv_bias.h.
 */
#include "rocke/instance_conv_bias.h"

#include "rocke/ir_internal.h" /* rocke_i_set_err */

#include <math.h>
#include <string.h>

#include <vector>

/* The longest fp32 accumulator fragment (32x32 MFMA: 16 slots). */
#define ROCKE_CONV_BIAS_MAX_SLOTS 64

extern "C" {

void rocke_conv_bias_declare_params(rocke_ir_builder_t* b,
                                    const rocke_type_t* elem,
                                    rocke_value_t** bias,
                                    rocke_value_t** bias_bytes)
{
    rocke_param_opts_t o;
    memset(&o, 0, sizeof(o));
    o.noalias = true;
    o.noalias_set = true;
    o.readonly = true;
    o.readonly_set = true;
    o.align = 16;
    o.align_set = true;
    *bias = rocke_b_param(b, "Bias", rocke_ptr_type(b, elem, "global"), &o);
    *bias_bytes = rocke_b_param(b, "Bias_bytes", rocke_i32(), NULL);
    rocke_b_param(b, "Act_lo", rocke_f32(), NULL);
    rocke_b_param(b, "Act_hi", rocke_f32(), NULL);
}

/* The clamp bounds as the operands of v_med3_f32 (lo <= hi, never NaN), equal
 * to min(max(s, Act_lo), Act_hi) for every non-NaN s: a NaN bound is no bound
 * (maxnum / minnum), and Act_hi < Act_lo is the constant Act_hi. */
static void
    conv_bias_act_bounds(rocke_ir_builder_t* b, rocke_value_t** lo_out, rocke_value_t** hi_out)
{
    rocke_value_t* lo = rocke_b_get_param(b, "Act_lo");
    rocke_value_t* hi = rocke_b_get_param(b, "Act_hi");
    /* Emitted in conv_bias.py's order (compare, constant, select). */
    rocke_value_t* lo_nan = rocke_b_fcmp(b, "uno", lo, lo);
    rocke_value_t* neg_inf = rocke_b_const_f32(b, -INFINITY);
    lo = rocke_b_select(b, lo_nan, neg_inf, lo);
    rocke_value_t* hi_nan = rocke_b_fcmp(b, "uno", hi, hi);
    rocke_value_t* pos_inf = rocke_b_const_f32(b, INFINITY);
    hi = rocke_b_select(b, hi_nan, pos_inf, hi);
    rocke_value_t* inverted = rocke_b_fcmp(b, "olt", hi, lo);
    *lo_out = rocke_b_select(b, inverted, hi, lo);
    *hi_out = hi;
}

/* min(max(s, lo), hi) of an f32 scalar for lo <= hi, in one v_med3_f32; a NaN
 * s is dropped by the median (it gives lo). */
static rocke_value_t*
    conv_bias_med3(rocke_ir_builder_t* b, rocke_value_t* s, rocke_value_t* lo, rocke_value_t* hi)
{
    rocke_value_t* ops[3] = {s, lo, hi};
    const rocke_type_t* f32_ty = rocke_f32();
    rocke_inline_asm_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.sideeffect = false;
    opts.sideeffect_set = true;
    rocke_op_t* op
        = rocke_b_inline_asm(b, "v_med3_f32 $0, $1, $2, $3", "=v,v,v,v", ops, 3, &f32_ty, 1, &opts);
    return op ? op->results[0] : NULL;
}

/* conv_bias_med3 with a NaN s put back by a select on s != s. */
static rocke_value_t*
    conv_bias_act_f32(rocke_ir_builder_t* b, rocke_value_t* s, rocke_value_t* lo, rocke_value_t* hi)
{
    /* Emitted in conv_bias.py's order: the compare, then the clamp. */
    rocke_value_t* nan = rocke_b_fcmp(b, "uno", s, s);
    rocke_value_t* med = conv_bias_med3(b, s, lo, hi);
    return rocke_b_select(b, nan, s, med);
}

rocke_value_t* rocke_conv_bias_act(rocke_ir_builder_t* b, rocke_value_t* v)
{
    rocke_value_t *lo = NULL, *hi = NULL;
    conv_bias_act_bounds(b, &lo, &hi);
    if(v == NULL || v->type->kind != ROCKE_TYPE_VECTOR)
        return conv_bias_act_f32(b, v, lo, hi);
    const int count = v->type->count;
    if(count > ROCKE_CONV_BIAS_MAX_SLOTS)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "conv_bias_act: a vector of %d slots", count);
    rocke_value_t* comps[ROCKE_CONV_BIAS_MAX_SLOTS];
    for(int i = 0; i < count; ++i)
        comps[i] = conv_bias_act_f32(b, rocke_b_vec_extract(b, v, i), lo, hi);
    return rocke_b_vec_pack(b, comps, count, rocke_f32());
}

/* Slots per NaN-probe group of rocke_conv_bias_act_many: the branch yields a
 * group's slots as new values, so a larger group holds more registers at its
 * join. */
#define ROCKE_CONV_BIAS_NAN_GROUP_SLOTS 32
/* Fewest slots a group needs for its branch to pay: the probe and the branch
 * are a fixed latency, the saved selects scale with the slots. */
#define ROCKE_CONV_BIAS_NAN_BRANCH_MIN_SLOTS 16

/* The yielded vectors of one branch of a probe group: each slot clamped, with
 * the NaN select when `keep_nan`. */
static std::vector<rocke_value_t*>
    conv_bias_group_yield(rocke_ir_builder_t* b,
                          const std::vector<std::vector<rocke_value_t*>>& slots,
                          rocke_value_t* lo,
                          rocke_value_t* hi,
                          bool keep_nan)
{
    std::vector<rocke_value_t*> out;
    for(const auto& row : slots)
    {
        std::vector<rocke_value_t*> comps;
        for(rocke_value_t* s : row)
            comps.push_back(keep_nan ? conv_bias_act_f32(b, s, lo, hi)
                                     : conv_bias_med3(b, s, lo, hi));
        out.push_back(rocke_b_vec_pack(b, comps.data(), (int)comps.size(), rocke_f32()));
    }
    return out;
}

static void conv_bias_act_group(rocke_ir_builder_t* b,
                                rocke_value_t* const* vals,
                                int n,
                                rocke_value_t** out)
{
    int total_slots = 0;
    for(int i = 0; i < n; ++i)
        total_slots += vals[i]->type->count;
    if(total_slots < ROCKE_CONV_BIAS_NAN_BRANCH_MIN_SLOTS)
    {
        for(int i = 0; i < n; ++i)
            out[i] = rocke_conv_bias_act(b, vals[i]);
        return;
    }
    rocke_value_t *lo = NULL, *hi = NULL;
    conv_bias_act_bounds(b, &lo, &hi);
    std::vector<std::vector<rocke_value_t*>> slots;
    std::vector<rocke_value_t*> flat;
    std::vector<const rocke_type_t*> types;
    for(int i = 0; i < n; ++i)
    {
        std::vector<rocke_value_t*> row;
        for(int j = 0; j < vals[i]->type->count; ++j)
            row.push_back(rocke_b_vec_extract(b, vals[i], j));
        slots.push_back(row);
        types.push_back(vals[i]->type);
    }
    for(const auto& row : slots)
        flat.insert(flat.end(), row.begin(), row.end());
    /* A balanced tree of pair sums: the probe is a short dependency chain. */
    std::vector<rocke_value_t*> level;
    for(size_t j = 0; j + 1 < flat.size(); j += 2)
        level.push_back(rocke_b_vec_pack(b, &flat[j], 2, rocke_f32()));
    while(level.size() > 1)
    {
        std::vector<rocke_value_t*> nxt;
        for(size_t j = 0; j + 1 < level.size(); j += 2)
            nxt.push_back(rocke_b_fadd(b, level[j], level[j + 1]));
        if(level.size() % 2)
            nxt.push_back(level.back());
        level = nxt;
    }
    rocke_value_t* e0 = rocke_b_vec_extract(b, level[0], 0);
    rocke_value_t* e1 = rocke_b_vec_extract(b, level[0], 1);
    rocke_value_t* total = rocke_b_fadd(b, e0, e1);
    if(flat.size() % 2)
        total = rocke_b_fadd(b, total, flat.back());
    rocke_value_t* nan = rocke_b_fcmp(b, "uno", total, total);
    rocke_if_else_t ie = rocke_b_scf_if_else_results(b, nan, types.data(), (int)types.size());
    if(ie.op == NULL || ie.then_region == NULL || ie.else_region == NULL)
    {
        for(int i = 0; i < n; ++i)
            out[i] = vals[i];
        return;
    }
    rocke_b_region_enter(b, ie.then_region);
    /* side effect: keeps the branch from being flattened into selects */
    rocke_b_inline_asm(b, "", "", NULL, 0, NULL, 0, NULL);
    std::vector<rocke_value_t*> t = conv_bias_group_yield(b, slots, lo, hi, true);
    rocke_b_scf_yield(b, t.data(), (int)t.size());
    rocke_b_region_leave(b);
    rocke_b_region_enter(b, ie.else_region);
    std::vector<rocke_value_t*> f = conv_bias_group_yield(b, slots, lo, hi, false);
    rocke_b_scf_yield(b, f.data(), (int)f.size());
    rocke_b_region_leave(b);
    for(int i = 0; i < n; ++i)
        out[i] = ie.op->results[i];
}

void rocke_conv_bias_act_many(rocke_ir_builder_t* b,
                              rocke_value_t* const* vals,
                              int n,
                              rocke_value_t** out)
{
    int start = 0;
    int slots = 0;
    for(int i = 0; i < n; ++i)
    {
        const int count = vals[i]->type->count;
        if(i > start && slots + count > ROCKE_CONV_BIAS_NAN_GROUP_SLOTS)
        {
            conv_bias_act_group(b, vals + start, i - start, out + start);
            start = i;
            slots = 0;
        }
        slots += count;
    }
    if(n > start)
        conv_bias_act_group(b, vals + start, n - start, out + start);
}

rocke_value_t* rocke_conv_bias_add(rocke_ir_builder_t* b, rocke_value_t* acc, rocke_value_t* bias)
{
    return rocke_conv_bias_act(b, rocke_b_fadd(b, acc, bias));
}

rocke_value_t*
    rocke_conv_bias_rsrc(rocke_ir_builder_t* b, rocke_value_t* bias, rocke_value_t* bias_bytes)
{
    return rocke_b_buffer_rsrc(b, bias, bias_bytes);
}

/* Bytes of one bias element: the output dtypes a conv forward stores. Any
 * other dtype is an error (2 keeps the emission going; the builder fails). */
static int conv_bias_elem_bytes(rocke_ir_builder_t* b, const rocke_type_t* elem)
{
    if(strcmp(elem->name, "f32") == 0)
        return 4;
    if(strcmp(elem->name, "f16") != 0 && strcmp(elem->name, "bf16") != 0)
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "conv bias: no %s bias (f16, bf16 or f32 only)", elem->name);
    return 2;
}

rocke_value_t* rocke_conv_bias_load_f32(rocke_ir_builder_t* b,
                                        rocke_value_t* rsrc,
                                        rocke_value_t* k,
                                        const rocke_type_t* elem,
                                        rocke_value_t* c0)
{
    const int eb = conv_bias_elem_bytes(b, elem);
    rocke_value_t* c_eb = rocke_b_const_i32(b, eb);
    rocke_value_t* off = rocke_b_mul(b, k, c_eb);
    rocke_value_t* v = rocke_b_buffer_load(b, rsrc, off, c0, elem);
    return rocke_b_cast_to_f32(b, v);
}

rocke_value_t* rocke_conv_bias_load_vec_f32(rocke_ir_builder_t* b,
                                            rocke_value_t* rsrc,
                                            rocke_value_t* k,
                                            int n,
                                            const rocke_type_t* elem,
                                            rocke_value_t* c0)
{
    const int eb = conv_bias_elem_bytes(b, elem);
    const int per = n < 16 / eb ? n : 16 / eb;
    rocke_value_t* comps[ROCKE_CONV_BIAS_MAX_SLOTS];
    int count = 0;
    if(n <= 0 || n > ROCKE_CONV_BIAS_MAX_SLOTS || n % per != 0)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "load_conv_bias_vec_f32: %d elements in loads of %d", n, per);
        return NULL;
    }
    rocke_value_t* c_eb = rocke_b_const_i32(b, eb);
    rocke_value_t* off = rocke_b_mul(b, k, c_eb);
    for(int j = 0; j < n; j += per)
    {
        rocke_value_t* voff = off;
        if(j != 0)
        {
            rocke_value_t* c_j = rocke_b_const_i32(b, j * eb);
            voff = rocke_b_add(b, off, c_j);
        }
        rocke_value_t* v = rocke_b_buffer_load_vN(b, rsrc, voff, c0, elem, per);
        for(int i = 0; i < per; ++i)
        {
            rocke_value_t* e = rocke_b_vec_extract(b, v, i);
            comps[count++] = rocke_b_cast_to_f32(b, e);
        }
    }
    return rocke_b_vec_pack(b, comps, count, rocke_f32());
}

rocke_value_t* rocke_conv_bias_load_run_f32(rocke_ir_builder_t* b,
                                            rocke_value_t* rsrc,
                                            rocke_value_t* k,
                                            int n,
                                            const rocke_type_t* elem,
                                            rocke_value_t* c0)
{
    rocke_value_t* comps[ROCKE_CONV_BIAS_MAX_SLOTS];
    if(n <= 0 || n > ROCKE_CONV_BIAS_MAX_SLOTS)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "load_conv_bias_run_f32: %d elements", n);
        return NULL;
    }
    for(int j = 0; j < n; ++j)
    {
        rocke_value_t* k_j = k;
        if(j != 0)
        {
            rocke_value_t* c_j = rocke_b_const_i32(b, j);
            k_j = rocke_b_add(b, k, c_j);
        }
        comps[j] = rocke_conv_bias_load_f32(b, rsrc, k_j, elem, c0);
    }
    return rocke_b_vec_pack(b, comps, n, rocke_f32());
}

void rocke_conv_bias_add_to_accs(rocke_ir_builder_t* b,
                                 rocke_value_t* const* accs,
                                 rocke_value_t* const* bias_per_ni,
                                 int mfmas_m,
                                 int mfmas_n,
                                 rocke_value_t** out)
{
    rocke_value_t* splat[ROCKE_CONV_BIAS_MAX_NI];
    bool fits = mfmas_n > 0 && mfmas_n <= ROCKE_CONV_BIAS_MAX_NI;
    for(int ni = 0; fits && ni < mfmas_n; ++ni)
        fits = accs[ni]->type->count <= ROCKE_CONV_BIAS_MAX_SLOTS;
    if(!fits)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "add_conv_bias_to_accs: a %dx%d fragment grid past %d columns of "
                        "%d slots",
                        mfmas_m,
                        mfmas_n,
                        ROCKE_CONV_BIAS_MAX_NI,
                        ROCKE_CONV_BIAS_MAX_SLOTS);
        for(int i = 0; i < mfmas_m * mfmas_n; ++i)
            out[i] = accs[i];
        return;
    }
    for(int ni = 0; ni < mfmas_n; ++ni)
    {
        rocke_value_t* elems[ROCKE_CONV_BIAS_MAX_SLOTS];
        const int count = accs[ni]->type->count;
        for(int i = 0; i < count; ++i)
            elems[i] = bias_per_ni[ni];
        splat[ni] = rocke_b_vec_pack(b, elems, count, rocke_f32());
    }
    std::vector<rocke_value_t*> sums;
    for(int i = 0; i < mfmas_m * mfmas_n; ++i)
        sums.push_back(rocke_b_fadd(b, accs[i], splat[i % mfmas_n]));
    rocke_conv_bias_act_many(b, sums.data(), (int)sums.size(), out);
}

void rocke_conv_bias_load_implicit_gemm(rocke_ir_builder_t* b,
                                        const rocke_mmaop_t* op,
                                        const rocke_type_t* elem,
                                        rocke_value_t* bias,
                                        rocke_value_t* bias_bytes,
                                        rocke_value_t* lane,
                                        rocke_value_t* warp_n_idx,
                                        rocke_value_t* block_n_off,
                                        rocke_value_t* k_out_group_base,
                                        int mfmas_n,
                                        int warp_tile_n,
                                        rocke_value_t** vals)
{
    rocke_value_t* rsrc = rocke_conv_bias_rsrc(b, bias, bias_bytes);
    rocke_value_t* c0 = rocke_b_const_i32(b, 0);
    rocke_value_t* row = NULL;
    rocke_value_t* col = NULL;
    rocke_arch_layout_map_coord(rocke_mma_op_dst_layout(op, b), b, lane, 0, &row, &col);
    (void)row;
    rocke_value_t* c_wn = rocke_b_const_i32(b, mfmas_n * warp_tile_n);
    rocke_value_t* warp_n_off = rocke_b_mul(b, warp_n_idx, c_wn);
    rocke_value_t* k = rocke_b_add(b, rocke_b_add(b, block_n_off, warp_n_off), col);
    if(k_out_group_base != NULL)
        k = rocke_b_add(b, k_out_group_base, k);
    for(int ni = 0; ni < mfmas_n; ++ni)
    {
        rocke_value_t* k_ni = k;
        if(ni != 0)
        {
            rocke_value_t* c_ni = rocke_b_const_i32(b, ni * warp_tile_n);
            k_ni = rocke_b_add(b, k, c_ni);
        }
        vals[ni] = rocke_conv_bias_load_f32(b, rsrc, k_ni, elem, c0);
    }
}

void rocke_conv_bias_apply_implicit_gemm(rocke_ir_builder_t* b,
                                         rocke_value_t* const* accs,
                                         const rocke_mmaop_t* op,
                                         const rocke_type_t* elem,
                                         rocke_value_t* bias,
                                         rocke_value_t* bias_bytes,
                                         rocke_value_t* lane,
                                         rocke_value_t* warp_n_idx,
                                         rocke_value_t* block_n_off,
                                         rocke_value_t* k_out_group_base,
                                         int mfmas_m,
                                         int mfmas_n,
                                         int warp_tile_n,
                                         rocke_value_t** out)
{
    rocke_value_t* vals[ROCKE_CONV_BIAS_MAX_NI];
    if(mfmas_n <= 0 || mfmas_n > ROCKE_CONV_BIAS_MAX_NI)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "apply_implicit_gemm_conv_bias: %d fragment columns (at most %d)",
                        mfmas_n,
                        ROCKE_CONV_BIAS_MAX_NI);
        for(int i = 0; i < mfmas_m * mfmas_n; ++i)
            out[i] = accs[i];
        return;
    }
    rocke_conv_bias_load_implicit_gemm(b,
                                       op,
                                       elem,
                                       bias,
                                       bias_bytes,
                                       lane,
                                       warp_n_idx,
                                       block_n_off,
                                       k_out_group_base,
                                       mfmas_n,
                                       warp_tile_n,
                                       vals);
    rocke_conv_bias_add_to_accs(b, accs, vals, mfmas_m, mfmas_n, out);
}

} // extern "C"
