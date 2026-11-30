// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_abi.cpp -- the AOT convolution kernarg ABI (C++ twin of the library's
 * kernels/common/conv_abi.py). See instance_conv_abi.h.
 *
 * The list builders below follow the Python module function by function
 * (_dims, _magic, _grid, _fwd_arg_names, ...) so a change to one is easy to
 * mirror in the other; the byte-identity gate compares the kernels built from
 * both.
 */
#include "rocke/instance_conv_abi.h"

#include <stdio.h>
#include <string.h>

#include "rocke/ir_internal.h" /* rocke_i_set_err */

namespace
{

void push(rocke_conv_arg_list_t* out, const char* name, rocke_conv_arg_kind_t kind)
{
    if(out->count >= ROCKE_CONV_MAX_ARGS)
        return; /* capacity is sized for the largest list; never reached */
    rocke_conv_arg_t* a = &out->items[out->count++];
    snprintf(a->name, sizeof(a->name), "%s", name);
    a->kind = kind;
}

void push_i32(rocke_conv_arg_list_t* out, const char* name)
{
    push(out, name, ROCKE_CONV_ARG_I32);
}

void push_scalar(rocke_conv_arg_list_t* out, const char* name, bool addr64)
{
    push(out, name, addr64 ? ROCKE_CONV_ARG_I64 : ROCKE_CONV_ARG_I32);
}

/* _dims(is_3d): problem extents, filter extents and the conv attributes. */
void dims(rocke_conv_arg_list_t* out, bool is_3d)
{
    push_i32(out, "p_N");
    push_i32(out, "p_Hi");
    push_i32(out, "p_Wi");
    push_i32(out, "p_C");
    push_i32(out, "p_K");
    push_i32(out, "p_Y");
    push_i32(out, "p_X");
    if(is_3d)
    {
        push_i32(out, "p_Z");
        push_i32(out, "p_Di");
    }
    push_i32(out, "p_sH");
    push_i32(out, "p_sW");
    push_i32(out, "p_pH");
    push_i32(out, "p_pW");
    push_i32(out, "p_dH");
    push_i32(out, "p_dW");
    if(is_3d)
    {
        push_i32(out, "p_sD");
        push_i32(out, "p_pD");
        push_i32(out, "p_dD");
    }
    push_i32(out, "p_groups");
    push_i32(out, "p_Ho");
    push_i32(out, "p_Wo");
    if(is_3d)
        push_i32(out, "p_Do");
    push_i32(out, "p_cpg");
    push_i32(out, "p_kpg");
}

/* _magic(prefix, names): a (mult, shift) pair per divisor, in order. */
void magic(rocke_conv_arg_list_t* out, const char* prefix, const char* const* names, int n)
{
    char buf[ROCKE_CONV_ARG_NAME_CAP];
    for(int i = 0; i < n; ++i)
    {
        snprintf(buf, sizeof(buf), "p_magic_%s%s_mult", prefix, names[i]);
        push_i32(out, buf);
        snprintf(buf, sizeof(buf), "p_magic_%s%s_shift", prefix, names[i]);
        push_i32(out, buf);
    }
}

/* _magic over the 2-D divisors, with the 3-D one prepended when is_3d. */
void magic_2d3d(rocke_conv_arg_list_t* out,
                const char* prefix,
                bool is_3d,
                const char* outer_3d,
                const char* a,
                const char* b)
{
    const char* with_3d[3] = {outer_3d, a, b};
    const char* only_2d[2] = {a, b};
    if(is_3d)
        magic(out, prefix, with_3d, 3);
    else
        magic(out, prefix, only_2d, 2);
}

/* _grid() */
void grid(rocke_conv_arg_list_t* out)
{
    push_i32(out, "p_num_pid_m");
    push_i32(out, "p_num_pid_n");
}

/* Pointer triple + byte-size triple that opens every direction's list.
 * ``addr64`` widens the byte triple to i64 (large-tensor forward addressing). */
void leading(rocke_conv_arg_list_t* out,
             const char* a,
             const char* b,
             const char* d,
             bool addr64 = false)
{
    char buf[ROCKE_CONV_ARG_NAME_CAP];
    push(out, a, ROCKE_CONV_ARG_A);
    push(out, b, ROCKE_CONV_ARG_B);
    push(out, d, ROCKE_CONV_ARG_D);
    snprintf(buf, sizeof(buf), "%s_bytes", a);
    push_scalar(out, buf, addr64);
    snprintf(buf, sizeof(buf), "%s_bytes", b);
    push_scalar(out, buf, addr64);
    snprintf(buf, sizeof(buf), "%s_bytes", d);
    push_scalar(out, buf, addr64);
}

const int kLeadingArgs = 6;

/* split_k: the split-K binary's ABI -- the fp32 workspace its slices store
 * into, then the slice width and degree (wgrad's ks / ks_count). addr64:
 * the large-tensor forward-addressing ABI --
 * widens the byte triple, p_M, and the strides multiplying a possibly-huge
 * leading coord (p_A_stride_n[_di], p_B_stride_k, p_D_stride_n[_do]) to i64,
 * and drops the m_ magic pair (exact i64 division instead of magic
 * division). Callers reject addr64 combined with split_k or is_3d before
 * reaching here (see rocke_conv_arg_names_ex). */
void fwd_arg_names(rocke_conv_arg_list_t* out, bool is_3d, bool split_k, bool addr64)
{
    leading(out, "A", "B", "D", addr64);
    dims(out, is_3d);
    /* K_gemm = [Z*]Y*X*cpg (reduction), M = N*[Do*]Ho*Wo (output spatial). */
    push_i32(out, "p_K_gemm");
    push_scalar(out, "p_M", addr64);
    /* Row-major strides in elements. */
    push_scalar(out, "p_A_stride_n", addr64);
    if(is_3d)
        push_scalar(out, "p_A_stride_di", addr64);
    push_i32(out, "p_A_stride_hi");
    push_i32(out, "p_A_stride_wi");
    push_scalar(out, "p_B_stride_k", addr64);
    if(is_3d)
        push_i32(out, "p_B_stride_z");
    push_i32(out, "p_B_stride_y");
    push_i32(out, "p_B_stride_x");
    push_scalar(out, "p_D_stride_n", addr64);
    if(is_3d)
        push_scalar(out, "p_D_stride_do", addr64);
    push_i32(out, "p_D_stride_ho");
    push_i32(out, "p_D_stride_wo");
    if(!addr64)
    {
        /* m -> (n, [do,] ho, wo): divisors Wo, Ho[, Do]. */
        magic_2d3d(out, "m_", is_3d, "Do", "Ho", "Wo");
    }
    /* k -> ([z,] y, x, c): divisors cpg, X[, Y]. Unaffected by addr64. */
    magic_2d3d(out, "k_", is_3d, "Y", "X", "cpg");
    grid(out);
    if(split_k)
    {
        push(out, "ws_ptr", ROCKE_CONV_ARG_F32_PTR);
        push_i32(out, "ws_bytes");
        push_i32(out, "ks");
        push_i32(out, "ks_count");
    }
}

/* The stream-K launch block: the host-computed iteration partition. The
 * kernel is shape- and pool-agnostic, so every value the partition derives
 * from the launch shape and the CTA pool arrives here. Mirrors the Python
 * _STREAMK_SCALARS, in order. */
const char* const kStreamKScalars[] = {
    "sk_iters_per_tile",
    "sk_dp_tiles",
    "sk_ctas",
    "sk_iters_per_cta",
    "sk_extra_iters",
    "sk_pool",
    "sk_tree_rounds",
};
const int kNumStreamKScalars = (int)(sizeof(kStreamKScalars) / sizeof(kStreamKScalars[0]));

bool streamk_reduction_known(const char* red)
{
    return strcmp(red, "atomic") == 0 || strcmp(red, "workspace") == 0 || strcmp(red, "linear") == 0
           || strcmp(red, "tree") == 0;
}

/* addr64: the large-tensor wgrad-addressing ABI -- K_wg = N*[Do*]Ho*Wo is the
 * reduction axis here (not M, unlike fwd), so the byte triple, p_wg_K, the
 * dY/X leading strides and ks widen to i64, and the k_ magic pair (k_wg ->
 * (n, [do,] ho, wo)) drops since addr64 decodes it by exact i64 division.
 * dW's strides stay i32: dW is kpg*[Z*]Y*X*cpg-sized, bounded by the filter,
 * never by K_wg. Callers reject addr64 combined with is_3d before reaching
 * here (see rocke_conv_arg_names_ex). */
void wgrad_arg_names(
    rocke_conv_arg_list_t* out, bool is_3d, bool two_stage, const char* streamk, bool addr64)
{
    /* Not leading(): dW_bytes stays i32 under addr64 (dW is bounded by the
     * filter, never by K_wg), unlike fwd where all three operands scale with
     * a possibly-huge coordinate. */
    push(out, "dY", ROCKE_CONV_ARG_A);
    push(out, "X", ROCKE_CONV_ARG_B);
    push(out, "dW", ROCKE_CONV_ARG_D);
    push_scalar(out, "dY_bytes", addr64);
    push_scalar(out, "X_bytes", addr64);
    push_i32(out, "dW_bytes");
    dims(out, is_3d);
    push_i32(out, "p_wg_M");
    push_i32(out, "p_wg_N");
    push_scalar(out, "p_wg_K", addr64);
    push_scalar(out, "p_dY_stride_n", addr64);
    if(is_3d)
        push_scalar(out, "p_dY_stride_do", addr64);
    push_i32(out, "p_dY_stride_ho");
    push_i32(out, "p_dY_stride_wo");
    push_scalar(out, "p_X_stride_n", addr64);
    if(is_3d)
        push_scalar(out, "p_X_stride_di", addr64);
    push_i32(out, "p_X_stride_hi");
    push_i32(out, "p_X_stride_wi");
    push_i32(out, "p_dW_stride_k");
    if(is_3d)
        push_i32(out, "p_dW_stride_z");
    push_i32(out, "p_dW_stride_y");
    push_i32(out, "p_dW_stride_x");
    if(!addr64)
    {
        /* k_wg -> (n, [do,] ho, wo): divisors Wo, Ho[, Do]. addr64 decodes
         * k_wg by exact i64 division instead, so it carries no magic pair. */
        magic_2d3d(out, "k_", is_3d, "Do", "Ho", "Wo");
    }
    /* n_wg -> ([z,] y, x, c): divisors cpg, X[, Y]. Unaffected by addr64:
     * bounded by the filter size, never by K_wg. */
    magic_2d3d(out, "n_", is_3d, "Y", "X", "cpg");
    grid(out);
    /* ---- variant-specific extras ---- */
    if(two_stage || (streamk != NULL && strcmp(streamk, "workspace") == 0))
    {
        push(out, "ws_ptr", ROCKE_CONV_ARG_F32_PTR);
        push_i32(out, "ws_bytes");
    }
    /* The split-K slice width and degree, always. */
    push_scalar(out, "ks", addr64);
    push_i32(out, "ks_count");
    if(streamk != NULL)
    {
        if(strcmp(streamk, "linear") == 0 || strcmp(streamk, "tree") == 0)
        {
            push(out, "sk_flags", ROCKE_CONV_ARG_I32_PTR);
            push(out, "sk_partials", ROCKE_CONV_ARG_F32_PTR);
        }
        for(int i = 0; i < kNumStreamKScalars; ++i)
            push_i32(out, kStreamKScalars[i]);
    }
}

/* addr64: the large-tensor dgrad-addressing ABI -- M = N*[Di*]Hi*Wi is
 * dgrad's overflow-prone axis (both dY -- through N*Ho*Wo -- and dX --
 * through N*Hi*Wi -- scale with it), so dY_bytes/dX_bytes and their leading
 * strides (p_dY_stride_n[_do], p_dX_stride_n[_di]) widen to i64, and the m_
 * magic pair (m -> (n, [di,] hi, wi)) drops since addr64 decodes it through
 * the runtime tilde sub-GEMM record fields instead (general stride/dilation
 * is supported, not just the stride-1 fast path -- see DgradConvSpec.addr64's
 * docstring). W stays i32-bounded
 * regardless (bounded by the filter, never by M). Callers reject addr64
 * combined with is_3d before reaching here (see rocke_conv_arg_names_ex).
 * Not leading(): W_bytes stays i32 under addr64, unlike fwd where all three
 * operands scale with a possibly-huge coordinate. */
void dgrad_arg_names(rocke_conv_arg_list_t* out, bool is_3d, bool addr64)
{
    push(out, "dY", ROCKE_CONV_ARG_A);
    push(out, "W", ROCKE_CONV_ARG_B);
    push(out, "dX", ROCKE_CONV_ARG_D);
    push_scalar(out, "dY_bytes", addr64);
    push_i32(out, "W_bytes");
    push_scalar(out, "dX_bytes", addr64);
    dims(out, is_3d);
    push_scalar(out, "p_dg_M", addr64);
    push_i32(out, "p_dg_N");
    push_i32(out, "p_dg_K");
    push_scalar(out, "p_dY_stride_n", addr64);
    if(is_3d)
        push_scalar(out, "p_dY_stride_do", addr64);
    push_i32(out, "p_dY_stride_ho");
    push_i32(out, "p_dY_stride_wo");
    push_i32(out, "p_W_stride_k");
    if(is_3d)
        push_i32(out, "p_W_stride_z");
    push_i32(out, "p_W_stride_y");
    push_i32(out, "p_W_stride_x");
    push_scalar(out, "p_dX_stride_n", addr64);
    if(is_3d)
        push_scalar(out, "p_dX_stride_di", addr64);
    push_i32(out, "p_dX_stride_hi");
    push_i32(out, "p_dX_stride_wi");
    if(!addr64)
    {
        /* m -> (n, [di,] hi, wi): divisors Wi, Hi[, Di]. addr64 decodes m by
         * exact i64 division instead, so it carries no magic pair. */
        magic_2d3d(out, "m_", is_3d, "Di", "Hi", "Wi");
    }
    grid(out);
    /* The tilde decomposition record buffer is always present, even under
     * addr64: general stride/dilation decodes through per-record
     * h_tilde_slice/w_tilde_slice fields, and the stride-1 fast path still
     * passes through a one-record buffer. */
    push(out, "sub_gemm_buf", ROCKE_CONV_ARG_I32_PTR);
    push_i32(out, "num_sub_gemms");
}

} // namespace

extern "C" {

const char* rocke_conv_arg_kind_str(rocke_conv_arg_kind_t kind)
{
    switch(kind)
    {
    case ROCKE_CONV_ARG_A:
        return "a";
    case ROCKE_CONV_ARG_B:
        return "b";
    case ROCKE_CONV_ARG_D:
        return "d";
    case ROCKE_CONV_ARG_F32_PTR:
        return "f32*";
    case ROCKE_CONV_ARG_I32_PTR:
        return "i32*";
    case ROCKE_CONV_ARG_I32:
        return "i32";
    case ROCKE_CONV_ARG_I64:
        return "i64";
    }
    return "?";
}

bool rocke_conv_arg_names(const char* direction,
                          bool is_3d,
                          bool two_stage,
                          rocke_conv_arg_list_t* out)
{
    return rocke_conv_arg_names_ex(direction, is_3d, two_stage, NULL, /*addr64=*/false, out);
}

bool rocke_conv_arg_names_ex(const char* direction,
                             bool is_3d,
                             bool two_stage,
                             const char* streamk,
                             bool addr64,
                             rocke_conv_arg_list_t* out)
{
    out->count = 0;
    if(direction == NULL)
        return false;
    /* two_stage is wgrad's deterministic epilogue, and on fwd the split-K
     * binary (fp32 workspace slabs + a Stage 2 reduce). dgrad has neither, so
     * accepting it there would describe a kernel the flag cannot build. The
     * same goes for streamk (wgrad only), which additionally partitions K
     * itself and so cannot be combined with the two-stage split. */
    if(two_stage && strcmp(direction, "wgrad") != 0 && strcmp(direction, "fwd") != 0)
        return false;
    if(streamk != NULL)
    {
        if(strcmp(direction, "wgrad") != 0 || !streamk_reduction_known(streamk) || two_stage)
            return false;
    }
    if(addr64)
    {
        /* fwd, wgrad or dgrad, 2D-only -- same rejections as the Python
         * conv_arg_names(addr64=True). fwd has no split-K builder for addr64
         * yet (_fwd_arg_names raises on addr64+split_k); wgrad freely
         * combines addr64 with two_stage/split-K; dgrad's addr64 (any
         * stride/dilation, see DgradConvSpec.addr64) has no two_stage/streamk
         * variant either. */
        const bool is_fwd = strcmp(direction, "fwd") == 0;
        const bool is_wgrad = strcmp(direction, "wgrad") == 0;
        const bool is_dgrad = strcmp(direction, "dgrad") == 0;
        if((!is_fwd && !is_wgrad && !is_dgrad) || is_3d)
            return false;
        if(is_fwd && two_stage)
            return false;
    }
    if(strcmp(direction, "fwd") == 0)
        fwd_arg_names(out, is_3d, two_stage, addr64);
    else if(strcmp(direction, "wgrad") == 0)
        wgrad_arg_names(out, is_3d, two_stage, streamk, addr64);
    else if(strcmp(direction, "dgrad") == 0)
        dgrad_arg_names(out, is_3d, addr64);
    else
        return false;
    return true;
}

bool rocke_conv_direct_arg_names(const char* direction, rocke_conv_arg_list_t* out)
{
    out->count = 0;
    const bool is_dgrad = direction != NULL && strcmp(direction, "dgrad") == 0;
    const bool is_wgrad = direction != NULL && strcmp(direction, "wgrad") == 0;
    if(direction == NULL || (!is_dgrad && !is_wgrad && strcmp(direction, "fwd") != 0))
        return false;
    leading(out, "A", "B", "D");
    push_i32(out, "p_N");
    push_i32(out, "p_Hi");
    push_i32(out, "p_Wi");
    push_i32(out, "p_Ho");
    push_i32(out, "p_Wo");
    push_i32(out, "p_groups");
    push_i32(out, "p_total_c"); /* groups * cpg */
    push_i32(out, "p_total_k"); /* groups * kpg */
    /* Strides of the activation-shaped tensors. dgrad runs NHWK -> NHWC, so
     * the two stride triples follow the swapped layouts; wgrad reads dY
     * through A and X through B and writes the filter-shaped dW. */
    if(is_wgrad)
    {
        push_i32(out, "p_dY_stride_n");
        push_i32(out, "p_dY_stride_ho");
        push_i32(out, "p_dY_stride_wo");
        push_i32(out, "p_X_stride_n");
        push_i32(out, "p_X_stride_hi");
        push_i32(out, "p_X_stride_wi");
    }
    else if(is_dgrad)
    {
        push_i32(out, "p_dY_stride_n");
        push_i32(out, "p_dY_stride_ho");
        push_i32(out, "p_dY_stride_wo");
        push_i32(out, "p_dX_stride_n");
        push_i32(out, "p_dX_stride_hi");
        push_i32(out, "p_dX_stride_wi");
    }
    else
    {
        push_i32(out, "p_A_stride_n");
        push_i32(out, "p_A_stride_hi");
        push_i32(out, "p_A_stride_wi");
        push_i32(out, "p_D_stride_n");
        push_i32(out, "p_D_stride_ho");
        push_i32(out, "p_D_stride_wo");
    }
    return true;
}

void rocke_conv_fwd_problem_block(bool is_3d, rocke_conv_arg_list_t* out)
{
    rocke_conv_arg_list_t full;
    full.count = 0;
    fwd_arg_names(&full, is_3d, false, false);
    out->count = 0;
    for(int i = kLeadingArgs; i < full.count; ++i)
        push(out, full.items[i].name, full.items[i].kind);
}

bool rocke_conv_emit_param_block(rocke_ir_builder_t* b,
                                 const rocke_conv_arg_list_t* args,
                                 rocke_conv_declare_ptr_fn declare_ptr,
                                 void* user,
                                 const rocke_conv_param_slot_t* slots,
                                 int num_slots)
{
    for(int i = 0; i < args->count; ++i)
    {
        const rocke_conv_arg_t* a = &args->items[i];
        rocke_value_t* v;
        if(a->kind == ROCKE_CONV_ARG_I32)
        {
            v = rocke_b_param(b, a->name, rocke_i32(), NULL);
        }
        else if(a->kind == ROCKE_CONV_ARG_I64)
        {
            v = rocke_b_param(b, a->name, rocke_i64(), NULL);
        }
        else
        {
            if(declare_ptr == NULL)
            {
                rocke_i_set_err(b,
                                ROCKE_ERR_VALUE,
                                "AOT arg %s has kind %s but no declare_ptr callback was "
                                "supplied",
                                a->name,
                                rocke_conv_arg_kind_str(a->kind));
                return false;
            }
            v = declare_ptr(b, a->name, a->kind, user);
        }
        for(int s = 0; s < num_slots; ++s)
        {
            if(strcmp(slots[s].name, a->name) == 0)
            {
                *slots[s].slot = v;
                break;
            }
        }
    }
    return true;
}

} // extern "C"
