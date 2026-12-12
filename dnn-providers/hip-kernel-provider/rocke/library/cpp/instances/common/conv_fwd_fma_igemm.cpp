/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * C++ port of library/kernels/common/conv_fwd_fma_igemm.py
 *
 * Forward convolution as an implicit GEMM on scalar fused multiply-adds. One
 * block computes a 128 x tile_n output tile in 16-channel steps of the
 * reduction, from two double-buffered shared-memory tiles; the fused tail
 * (bias, activation, residual) follows the spec flags. Every SSA value,
 * constants included, is bound in the Python builder's evaluation order.
 */

#include <stdio.h>
#include <string.h>

#include <string>
#include <utility>
#include <vector>

#include "rocke/instance_conv_fwd_fma_igemm.h"

#include "rocke/arena.h"
#include "rocke/error_boundary.hpp" /* ckc::guard_builder */
#include "rocke/helper_rocke.helpers.activations.h" /* sigmoid / tanh via exp2 */
#include "rocke/helper_rocke.helpers.fuse.h" /* rocke_fuse_b_dtype_to_ir_str */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, SignatureBuilder */
#include "rocke/ir.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */
#include "rocke/lower_llvm.h"

namespace
{

typedef rocke_value_t* V;

/* Python module constants. */
const int TILE_M = ROCKE_CONV_FWD_FMA_IGEMM_TILE_M; /* output positions per block */
const int TILE_C = 16; /* reduction (channel) elements per step */
const int MICRO_M = 8; /* output positions per thread */
const int BLOCK_SIZE = ROCKE_CONV_FWD_FMA_IGEMM_BLOCK_SIZE;
const int LOAD_A = TILE_M * TILE_C / BLOCK_SIZE; /* input values a thread loads per step */
const int ROW_STEP = TILE_M / MICRO_M; /* distance between a thread's output positions */
const int COL_STEP = 16; /* distance between a thread's output channels */
const int LDS_PAD = 4; /* extra row elements, so a tile row is not a power of two */

/* Python rocke.helpers.activations constants. */
const double SOFTPLUS_THRESHOLD = 20.0;
const double LN2 = 0.6931471805599453;
const double LOG2E = 1.4426950408889634;

/* Python _ERF_BELOW_ONE / _ERF_ABOVE_ONE: the OCML f32 erf minimax polynomials,
 * highest power first. */
const double ERF_BELOW_ONE[] = {
    -0.0005618018,
    0.004913816,
    -0.026707515,
    0.11280011,
    -0.37612295,
    0.1283791,
};
const double ERF_ABOVE_ONE[] = {
    1.699881e-05,
    -0.00037867785,
    0.0038578159,
    -0.024181698,
    0.10666826,
    0.6349333,
    0.12868941,
};

/* Python _LN2_HIGH / _LN2_LOW / _EXPM1_POLY / _EXPM1_MIN_N / _EXPM1_SATURATED:
 * the OCML f32 expm1 reduction and polynomial, highest power first. */
const double LN2_HIGH = 0.6931472;
const double LN2_LOW = 1.9046542e-09;
const double EXPM1_POLY[] = {
    0.0001995105,
    0.00139305,
    0.0083332,
    0.04166651,
    0.16666667,
    0.5,
};
const double EXPM1_MIN_N = -24.0; /* 2^n - 1 is exact in fp32 down to here */
const double EXPM1_SATURATED = -18.0; /* expm1(x) rounds to -1 below */

/* The modes the kernel tests p_act against, in order. */
const int ACT_MODES[] = {
    ROCKE_CONV_FWD_FMA_IGEMM_ACT_RELU,
    ROCKE_CONV_FWD_FMA_IGEMM_ACT_SIGMOID,
    ROCKE_CONV_FWD_FMA_IGEMM_ACT_TANH,
    ROCKE_CONV_FWD_FMA_IGEMM_ACT_ELU,
    ROCKE_CONV_FWD_FMA_IGEMM_ACT_GELU,
    ROCKE_CONV_FWD_FMA_IGEMM_ACT_GELU_APPROX_TANH,
    ROCKE_CONV_FWD_FMA_IGEMM_ACT_SWISH,
    ROCKE_CONV_FWD_FMA_IGEMM_ACT_SOFTPLUS,
};
const int NUM_ACT_MODES = (int)(sizeof(ACT_MODES) / sizeof(ACT_MODES[0]));

/* Python: with b.scf_if_else(cond, result_types=[F32] * n) as (then, else),
 * each arm yielding the n values its function returns. Returns the results. */
template <class Then, class Else>
std::vector<V> if_else_f32(rocke_ir_builder_t* b, V cond, int n, Then then_fn, Else else_fn)
{
    std::vector<const rocke_type_t*> types((size_t)n, rocke_f32());
    rocke_if_else_t ife = rocke_b_scf_if_else_results(b, cond, types.data(), n);
    if(ife.op == NULL || ife.then_region == NULL || ife.else_region == NULL)
        return std::vector<V>((size_t)n, (V)NULL);
    rocke_b_region_enter(b, ife.then_region);
    std::vector<V> then_vals = then_fn();
    rocke_b_scf_yield(b, then_vals.data(), (int)then_vals.size());
    rocke_b_region_leave(b);
    rocke_b_region_enter(b, ife.else_region);
    std::vector<V> else_vals = else_fn();
    rocke_b_scf_yield(b, else_vals.data(), (int)else_vals.size());
    rocke_b_region_leave(b);
    if(ife.op->num_results != n)
        return std::vector<V>((size_t)n, (V)NULL);
    return std::vector<V>(ife.op->results, ife.op->results + n);
}

/* Python _horner: the polynomial of coeffs (highest power first) at x. */
template <size_t N>
V horner(rocke_ir_builder_t* b, V x, const double (&coeffs)[N])
{
    V acc = rocke_b_const_f32(b, coeffs[0]);
    for(size_t i = 1; i < N; ++i)
    {
        V c_coeff = rocke_b_const_f32(b, coeffs[i]);
        acc = rocke_b_fma(b, x, acc, c_coeff);
    }
    return acc;
}

/* Python _erf: one polynomial below |x| = 1, one in the exponent of 1 - exp
 * above. */
V emit_erf(rocke_ir_builder_t* b, V x)
{
    V ax = rocke_b_fabs(b, x);
    V ax2 = rocke_b_fmul(b, ax, ax);
    V below_poly = horner(b, ax2, ERF_BELOW_ONE);
    V below = rocke_b_fma(b, ax, below_poly, ax);
    V above_poly = horner(b, ax, ERF_ABOVE_ONE);
    V exponent = rocke_b_fma(b, ax, above_poly, ax);
    V c_one = rocke_b_const_f32(b, 1.0);
    V neg_exponent = rocke_b_fneg(b, exponent);
    V c_log2e = rocke_b_const_f32(b, LOG2E);
    V exponent_log2 = rocke_b_fmul(b, neg_exponent, c_log2e);
    V e = rocke_b_exp2(b, exponent_log2);
    V above = rocke_b_fsub(b, c_one, e);
    V c_split = rocke_b_const_f32(b, 1.0);
    V is_below = rocke_b_fcmp(b, "olt", ax, c_split);
    V magnitude = rocke_b_select(b, is_below, below, above);
    V c_zero = rocke_b_const_f32(b, 0.0);
    V is_negative = rocke_b_fcmp(b, "olt", x, c_zero);
    V negated = rocke_b_fneg(b, magnitude);
    return rocke_b_select(b, is_negative, negated, magnitude);
}

/* Python _expm1_nonpositive: expm1(x) for x <= 0, as 2^n * expm1(t) + (2^n - 1)
 * with x = n * ln2 + t. A positive x gives an unspecified value. */
V emit_expm1_nonpositive(rocke_ir_builder_t* b, V x)
{
    V c_log2e = rocke_b_const_f32(b, LOG2E);
    V x_log2 = rocke_b_fmul(b, x, c_log2e);
    V rounded = rocke_b_rint_f32(b, x_log2);
    V c_min_n = rocke_b_const_f32(b, EXPM1_MIN_N);
    V bounded = rocke_b_fmax(b, rounded, c_min_n);
    V c_zero = rocke_b_const_f32(b, 0.0);
    V n = rocke_b_fmin(b, bounded, c_zero);
    V neg_n = rocke_b_fneg(b, n);
    V c_ln2_low = rocke_b_const_f32(b, -LN2_LOW);
    V c_ln2_high = rocke_b_const_f32(b, LN2_HIGH);
    V t_high = rocke_b_fma(b, neg_n, c_ln2_high, x);
    V t = rocke_b_fma(b, neg_n, c_ln2_low, t_high);
    V poly = horner(b, t, EXPM1_POLY);
    V t_poly = rocke_b_fmul(b, t, poly);
    V expm1_t = rocke_b_fma(b, t, t_poly, t);
    /* n is an integer in [-24, 0], so the i8 conversion is exact. */
    V c_one = rocke_b_const_f32(b, 1.0);
    V n_i8 = rocke_b_cvt_f32_to_i8_sat(b, n);
    V n_i32 = rocke_b_sext(b, n_i8, rocke_i32());
    V two_n = rocke_b_ldexp(b, c_one, n_i32);
    V c_one_b = rocke_b_const_f32(b, 1.0);
    V two_n_m1 = rocke_b_fsub(b, two_n, c_one_b);
    V value = rocke_b_fma(b, two_n, expm1_t, two_n_m1);
    V c_saturated = rocke_b_const_f32(b, EXPM1_SATURATED);
    V is_saturated = rocke_b_fcmp(b, "olt", x, c_saturated);
    V c_minus_one = rocke_b_const_f32(b, -1.0);
    return rocke_b_select(b, is_saturated, c_minus_one, value);
}

/* Python _activation_modes: the emitter of one mode applied to v. */
V emit_activation(rocke_ir_builder_t* b, int mode, V v, V p0, V p1, V p2)
{
    switch(mode)
    {
    case ROCKE_CONV_FWD_FMA_IGEMM_ACT_RELU:
    {
        V below = rocke_b_fsub(b, v, p0);
        V sloped = rocke_b_fmul(b, p2, below);
        V ramp = rocke_b_fadd(b, sloped, p0);
        V is_low = rocke_b_fcmp(b, "ole", v, p0);
        V is_high = rocke_b_fcmp(b, "oge", v, p1);
        V clamped = rocke_b_select(b, is_high, p1, v);
        return rocke_b_select(b, is_low, ramp, clamped);
    }
    case ROCKE_CONV_FWD_FMA_IGEMM_ACT_SIGMOID:
        return rocke_sigmoid_via_exp2(b, v);
    case ROCKE_CONV_FWD_FMA_IGEMM_ACT_TANH:
        return rocke_tanh_via_exp2(b, v);
    case ROCKE_CONV_FWD_FMA_IGEMM_ACT_ELU:
    {
        V c_zero = rocke_b_const_f32(b, 0.0);
        V is_positive = rocke_b_fcmp(b, "ogt", v, c_zero);
        V em1 = emit_expm1_nonpositive(b, v);
        V scaled = rocke_b_fmul(b, p0, em1);
        return rocke_b_select(b, is_positive, v, scaled);
    }
    case ROCKE_CONV_FWD_FMA_IGEMM_ACT_GELU:
    {
        V c_half = rocke_b_const_f32(b, 0.5);
        V half_v = rocke_b_fmul(b, c_half, v);
        V c_one = rocke_b_const_f32(b, 1.0);
        V c_inv_sqrt2 = rocke_b_const_f32(b, 0.7071067811865476);
        V scaled = rocke_b_fmul(b, v, c_inv_sqrt2);
        V erf_v = emit_erf(b, scaled);
        V one_plus = rocke_b_fadd(b, c_one, erf_v);
        return rocke_b_fmul(b, half_v, one_plus);
    }
    case ROCKE_CONV_FWD_FMA_IGEMM_ACT_GELU_APPROX_TANH:
    {
        V v2 = rocke_b_fmul(b, v, v);
        V v3 = rocke_b_fmul(b, v2, v);
        V c_scale = rocke_b_const_f32(b, 0.7978845608028654);
        V c_cubic = rocke_b_const_f32(b, 0.044715);
        V cubic = rocke_b_fmul(b, c_cubic, v3);
        V sum = rocke_b_fadd(b, v, cubic);
        V inner = rocke_b_fmul(b, c_scale, sum);
        V c_half = rocke_b_const_f32(b, 0.5);
        V half_v = rocke_b_fmul(b, c_half, v);
        V c_one = rocke_b_const_f32(b, 1.0);
        V th = rocke_tanh_via_exp2(b, inner);
        V one_plus = rocke_b_fadd(b, c_one, th);
        return rocke_b_fmul(b, half_v, one_plus);
    }
    case ROCKE_CONV_FWD_FMA_IGEMM_ACT_SWISH:
    {
        V scaled = rocke_b_fmul(b, p0, v);
        V sig = rocke_sigmoid_via_exp2(b, scaled);
        return rocke_b_fmul(b, v, sig);
    }
    case ROCKE_CONV_FWD_FMA_IGEMM_ACT_SOFTPLUS:
    {
        V s = rocke_b_fmul(b, p0, v);
        V c_log2e = rocke_b_const_f32(b, LOG2E);
        V s_log2 = rocke_b_fmul(b, s, c_log2e);
        V e = rocke_b_exp2(b, s_log2);
        V c_one = rocke_b_const_f32(b, 1.0);
        V one_plus = rocke_b_fadd(b, c_one, e);
        V lg = rocke_b_log2(b, one_plus);
        V c_ln2 = rocke_b_const_f32(b, LN2);
        V ln = rocke_b_fmul(b, lg, c_ln2);
        V c_threshold = rocke_b_const_f32(b, SOFTPLUS_THRESHOLD);
        V is_large = rocke_b_fcmp(b, "ogt", s, c_threshold);
        V soft = rocke_b_fdiv(b, ln, p0);
        return rocke_b_select(b, is_large, v, soft);
    }
    default:
        return v;
    }
}

/* Python _activate / from_mode(index): one branch per mode, taken by the whole
 * block; a mode that is not listed leaves the values unchanged. */
std::vector<V>
    activate(rocke_ir_builder_t* b, const std::vector<V>& vals, V act, V p0, V p1, V p2, int index)
{
    if(index == NUM_ACT_MODES)
        return vals;
    const int mode = ACT_MODES[index];
    V c_mode = rocke_b_const_i32(b, mode);
    V is_mode = rocke_b_cmp_eq(b, act, c_mode);
    return if_else_f32(
        b,
        is_mode,
        (int)vals.size(),
        [&]() {
            std::vector<V> out;
            for(V v : vals)
                out.push_back(emit_activation(b, mode, v, p0, p1, p2));
            return out;
        },
        [&]() { return activate(b, vals, act, p0, p1, p2, index + 1); });
}

/* Bytes of one element of a validated dtype (Python _DTYPE_BYTES). */
int dtype_bytes(const char* dtype)
{
    return strcmp(dtype, "fp32") == 0 ? 4 : 2;
}

} // namespace

/* ---- spec helpers -------------------------------------------------------- */

rocke_conv_fwd_fma_igemm_spec_t rocke_conv_fwd_fma_igemm_spec_default(void)
{
    rocke_conv_fwd_fma_igemm_spec_t s;
    memset(&s, 0, sizeof(s));
    s.dtype = "fp32";
    s.channels_last = true;
    s.tile_n = 128;
    s.has_bias = false;
    s.has_act = false;
    s.has_residual = false;
    s.name = "conv_fwd_fma_igemm";
    return s;
}

rocke_status_t rocke_conv_fwd_fma_igemm_kernel_name(const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                                    char* out,
                                                    size_t out_cap)
{
    /* Python: kernel_name_join(name, f"n{tile_n}", "nhwc" | "nchw", ["bias"],
     *                          ["act"], ["res"], dtype) */
    char n_buf[24];
    const char* parts[6];
    int n_parts = 0;
    if(spec == NULL || out == NULL || spec->dtype == NULL)
        return ROCKE_ERR_VALUE;
    snprintf(n_buf, sizeof(n_buf), "n%d", spec->tile_n);
    parts[n_parts++] = n_buf;
    parts[n_parts++] = spec->channels_last ? "nhwc" : "nchw";
    if(spec->has_bias)
        parts[n_parts++] = "bias";
    if(spec->has_act)
        parts[n_parts++] = "act";
    if(spec->has_residual)
        parts[n_parts++] = "res";
    parts[n_parts++] = spec->dtype;
    return rocke_kernel_name_join(spec->name ? spec->name : "conv_fwd_fma_igemm",
                                  parts,
                                  (size_t)n_parts,
                                  NULL,
                                  NULL,
                                  0,
                                  out,
                                  out_cap,
                                  NULL);
}

bool rocke_conv_fwd_fma_igemm_is_valid_spec(const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                            char* reason,
                                            size_t reason_cap)
{
    const char* dtype;
    if(spec == NULL)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "spec is NULL");
        return false;
    }
    /* Python validate() rejects dtype=None; NULL is not a request for the
     * default (rocke_conv_fwd_fma_igemm_spec_default sets that). */
    dtype = spec->dtype;
    if(dtype == NULL)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "dtype must be fp32, fp16 or bf16 (got None)");
        return false;
    }
    if(strcmp(dtype, "fp32") != 0 && strcmp(dtype, "fp16") != 0 && strcmp(dtype, "bf16") != 0)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "dtype must be fp32, fp16 or bf16 (got %s)", dtype);
        return false;
    }
    if(spec->tile_n != 32 && spec->tile_n != 64 && spec->tile_n != 128)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "tile_n must be 32, 64 or 128 (got %d)", spec->tile_n);
        return false;
    }
    if(spec->has_act && !spec->has_bias)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "has_act requires has_bias");
        return false;
    }
    if(spec->has_residual && !spec->has_act)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "has_residual requires has_act");
        return false;
    }
    return true;
}

/* ---- main builder -------------------------------------------------------- */

rocke_kernel_def_t* rocke_build_conv_fwd_fma_igemm(rocke_ir_builder_t* b,
                                                   const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                                   const char* arch)
{
    char reason[256];
    (void)arch;
    if(b == NULL || spec == NULL)
        return NULL;
    if(!rocke_conv_fwd_fma_igemm_is_valid_spec(spec, reason, sizeof(reason)))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "conv_fwd_fma_igemm: %s", reason);
        return NULL;
    }

    const rocke_type_t* elem_t = rocke_fuse_b_dtype_to_ir_str(b, spec->dtype);
    const int elem_bytes = dtype_bytes(spec->dtype);
    const int tile_n = spec->tile_n;
    const int micro_n = tile_n / COL_STEP;
    const int load_b = tile_n * TILE_C / BLOCK_SIZE; /* weight values a thread loads per step */
    const int b_threads_per_row = TILE_C / load_b;
    const int b_row_shift = b_threads_per_row == 2 ? 1 : (b_threads_per_row == 4 ? 2 : 3);
    const int inner_c = tile_n == 128 ? 2 : 1; /* Python INNER_CHANNELS[tile_n] */
    const bool cl = spec->channels_last;
    const int n_acc = MICRO_M * micro_n;
    const int n_load = LOAD_A + load_b;
    const rocke_type_t* I32 = rocke_i32();
    const rocke_type_t* I64 = rocke_i64();
    const rocke_type_t* F32 = rocke_f32();

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BLOCK_SIZE);

    /* ---- params ---------------------------------------------------------- */
    rocke_param_opts_t ro;
    memset(&ro, 0, sizeof(ro));
    ro.noalias = ro.noalias_set = true;
    ro.readonly = ro.readonly_set = true;
    ro.align = elem_bytes;
    ro.align_set = true;

    rocke_param_opts_t wo;
    memset(&wo, 0, sizeof(wo));
    wo.noalias = wo.noalias_set = true;
    wo.writeonly = wo.writeonly_set = true;
    wo.align = elem_bytes;
    wo.align_set = true;

    const rocke_type_t* ptr_t = rocke_ptr_type(b, elem_t, "global");
    V A = rocke_b_param(b, "A", ptr_t, &ro);
    V B = rocke_b_param(b, "B", ptr_t, &ro);
    V D = rocke_b_param(b, "D", ptr_t, &wo);
    V bias = NULL;
    if(spec->has_bias)
        bias = rocke_b_param(b, "bias", ptr_t, &ro);
    V residual = NULL;
    if(spec->has_residual)
        residual = rocke_b_param(b, "residual", ptr_t, &ro);
    V p_N = rocke_b_param(b, "p_N", I32, NULL);
    V p_C = rocke_b_param(b, "p_C", I32, NULL);
    V p_Di = rocke_b_param(b, "p_Di", I32, NULL);
    V p_Hi = rocke_b_param(b, "p_Hi", I32, NULL);
    V p_Wi = rocke_b_param(b, "p_Wi", I32, NULL);
    V p_K = rocke_b_param(b, "p_K", I32, NULL);
    V p_Z = rocke_b_param(b, "p_Z", I32, NULL);
    V p_Y = rocke_b_param(b, "p_Y", I32, NULL);
    V p_X = rocke_b_param(b, "p_X", I32, NULL);
    V p_Do = rocke_b_param(b, "p_Do", I32, NULL);
    V p_Ho = rocke_b_param(b, "p_Ho", I32, NULL);
    V p_Wo = rocke_b_param(b, "p_Wo", I32, NULL);
    V p_sD = rocke_b_param(b, "p_sD", I32, NULL);
    V p_sH = rocke_b_param(b, "p_sH", I32, NULL);
    V p_sW = rocke_b_param(b, "p_sW", I32, NULL);
    V p_pD = rocke_b_param(b, "p_pD", I32, NULL);
    V p_pH = rocke_b_param(b, "p_pH", I32, NULL);
    V p_pW = rocke_b_param(b, "p_pW", I32, NULL);
    V p_dD = rocke_b_param(b, "p_dD", I32, NULL);
    V p_dH = rocke_b_param(b, "p_dH", I32, NULL);
    V p_dW = rocke_b_param(b, "p_dW", I32, NULL);
    V p_groups = rocke_b_param(b, "p_groups", I32, NULL);
    V p_act = NULL;
    V p_act_p0 = NULL;
    V p_act_p1 = NULL;
    V p_act_p2 = NULL;
    V p_has_bias = NULL;
    if(spec->has_act)
    {
        p_act = rocke_b_param(b, "p_act", I32, NULL);
        p_act_p0 = rocke_b_param(b, "p_act_p0", F32, NULL);
        p_act_p1 = rocke_b_param(b, "p_act_p1", F32, NULL);
        p_act_p2 = rocke_b_param(b, "p_act_p2", F32, NULL);
        p_has_bias = rocke_b_param(b, "p_has_bias", I32, NULL);
    }
    V p_residual_after_act = NULL;
    if(spec->has_residual)
        p_residual_after_act = rocke_b_param(b, "p_residual_after_act", I32, NULL);

    V c0 = rocke_b_const_i32(b, 0);
    V c1 = rocke_b_const_i32(b, 1);
    V zero = rocke_b_const_f32(b, 0.0);
    V zero64 = rocke_b_const_i64(b, 0);
    V elem_bytes64 = rocke_b_const_i64(b, elem_bytes);

    auto ci = [&](int value) { return rocke_b_const_i32(b, value); };
    auto i64 = [&](V v) { return rocke_b_sext(b, v, I64); };

    /* ---- block: its group, output-channel tile and output-position tile ---- */
    V tid = rocke_b_thread_id_x(b);
    V cpg = rocke_b_div(b, p_C, p_groups);
    V kpg = rocke_b_div(b, p_K, p_groups);
    V c_tile_n_m1 = ci(tile_n - 1);
    V kpg_up = rocke_b_add(b, kpg, c_tile_n_m1);
    V c_tile_n = ci(tile_n);
    V blocks_per_group = rocke_b_div(b, kpg_up, c_tile_n);
    V bid_y = rocke_b_block_id_y(b);
    V group = rocke_b_div(b, bid_y, blocks_per_group);
    V block_in_group = rocke_b_mod(b, bid_y, blocks_per_group);
    V c_tile_n_k0 = ci(tile_n);
    V k0 = rocke_b_mul(b, block_in_group, c_tile_n_k0);

    /* Element offsets are 64-bit: a tensor may hold more than 2^31 elements. */
    V Hi64 = i64(p_Hi);
    V Wi64 = i64(p_Wi);
    V C64 = i64(p_C);
    V K64 = i64(p_K);
    V cpg64 = i64(cpg);
    V kpg64 = i64(kpg);
    V group64 = i64(group);
    V Di64 = i64(p_Di);
    V sp_in_dh = rocke_b_mul(b, Di64, Hi64);
    V sp_in = rocke_b_mul(b, sp_in_dh, Wi64);
    V Do64_out = i64(p_Do);
    V Ho64_out = i64(p_Ho);
    V sp_out_dh = rocke_b_mul(b, Do64_out, Ho64_out);
    V Wo64_out = i64(p_Wo);
    V sp_out = rocke_b_mul(b, sp_out_dh, Wo64_out);
    V N64 = i64(p_N);
    V M = rocke_b_mul(b, N64, sp_out);
    V bid_x = rocke_b_block_id_x(b);
    V bid_x64 = i64(bid_x);
    V c_tile_m64 = rocke_b_const_i64(b, TILE_M);
    V m0 = rocke_b_mul(b, bid_x64, c_tile_m64);
    V taps_zy = rocke_b_mul(b, p_Z, p_Y);
    V taps = rocke_b_mul(b, taps_zy, p_X);
    V taps64 = i64(taps);

    /* ---- the thread's A-tile row: one output position, LOAD_A channels ---- */
    V a_row;
    V a_col;
    if(cl)
    {
        a_row = rocke_b_lshr(b, tid, c1);
        V a_half = rocke_b_land(b, tid, c1);
        V c_load_a = ci(LOAD_A);
        a_col = rocke_b_mul(b, a_half, c_load_a);
    }
    else
    {
        V c_row_mask = ci(TILE_M - 1);
        a_row = rocke_b_land(b, tid, c_row_mask);
        V c_row_shift = ci(7);
        V a_half = rocke_b_lshr(b, tid, c_row_shift);
        V c_load_a = ci(LOAD_A);
        a_col = rocke_b_mul(b, a_half, c_load_a);
    }
    V a_row64 = i64(a_row);
    V am = rocke_b_add(b, m0, a_row64);
    V am_ok = rocke_b_cmp_lt(b, am, M);
    /* A row past the last output position gathers from position 0, masked. */
    V rest = rocke_b_select(b, am_ok, am, zero64);
    V Wo64 = i64(p_Wo);
    V Ho64 = i64(p_Ho);
    V Do64 = i64(p_Do);
    V aow64 = rocke_b_mod(b, rest, Wo64);
    V aow = rocke_b_trunc(b, aow64, I32);
    rest = rocke_b_div(b, rest, Wo64);
    V aoh64 = rocke_b_mod(b, rest, Ho64);
    V aoh = rocke_b_trunc(b, aoh64, I32);
    rest = rocke_b_div(b, rest, Ho64);
    V aod64 = rocke_b_mod(b, rest, Do64);
    V aod = rocke_b_trunc(b, aod64, I32);
    V an = rocke_b_div(b, rest, Do64);
    V aod_s = rocke_b_mul(b, aod, p_sD);
    V di0 = rocke_b_sub(b, aod_s, p_pD);
    V aoh_s = rocke_b_mul(b, aoh, p_sH);
    V hi0 = rocke_b_sub(b, aoh_s, p_pH);
    V aow_s = rocke_b_mul(b, aow, p_sW);
    V wi0 = rocke_b_sub(b, aow_s, p_pW);
    V group_c = rocke_b_mul(b, group64, cpg64);
    V a_base;
    if(cl)
    {
        V an_sp = rocke_b_mul(b, an, sp_in);
        V an_c = rocke_b_mul(b, an_sp, C64);
        a_base = rocke_b_add(b, an_c, group_c);
    }
    else
    {
        V an_c = rocke_b_mul(b, an, C64);
        V an_gc = rocke_b_add(b, an_c, group_c);
        a_base = rocke_b_mul(b, an_gc, sp_in);
    }

    /* ---- the thread's B-tile row: one output channel, load_b channels ---- */
    V c_b_row_shift = ci(b_row_shift);
    V b_row = rocke_b_lshr(b, tid, c_b_row_shift);
    V c_b_col_mask = ci(b_threads_per_row - 1);
    V b_part = rocke_b_land(b, tid, c_b_col_mask);
    V c_load_b = ci(load_b);
    V b_col = rocke_b_mul(b, b_part, c_load_b);
    V bk = rocke_b_add(b, k0, b_row);
    V bk_ok = rocke_b_cmp_lt(b, bk, kpg);
    V group_k = rocke_b_mul(b, group64, kpg64);
    V bk_read = rocke_b_select(b, bk_ok, bk, c0);
    V bk_read64 = i64(bk_read);
    V bk_abs = rocke_b_add(b, group_k, bk_read64);
    V bk_taps = rocke_b_mul(b, bk_abs, taps64);
    V b_base = rocke_b_mul(b, bk_taps, cpg64);

    /* ---- the thread's register tile ---- */
    V tn;
    V tm;
    if(cl)
    {
        V c_col_mask = ci(COL_STEP - 1);
        tn = rocke_b_land(b, tid, c_col_mask);
        V c_shift = ci(4);
        tm = rocke_b_lshr(b, tid, c_shift);
    }
    else
    {
        V c_row_mask = ci(ROW_STEP - 1);
        tm = rocke_b_land(b, tid, c_row_mask);
        V c_shift = ci(4);
        tn = rocke_b_lshr(b, tid, c_shift);
    }

    const int a_shape[3] = {2, TILE_C, TILE_M + LDS_PAD};
    const int b_shape[3] = {2, TILE_C, tile_n + LDS_PAD};
    V a_tile = rocke_b_smem_alloc_f32(b, a_shape, 3, "a_tile");
    V b_tile = rocke_b_smem_alloc_f32(b, b_shape, 3, "b_tile");

    V c_chunk_m1 = ci(TILE_C - 1);
    V cpg_up = rocke_b_add(b, cpg, c_chunk_m1);
    V c_chunk = ci(TILE_C);
    V chunks = rocke_b_div(b, cpg_up, c_chunk);
    V steps = rocke_b_mul(b, taps, chunks);
    /* Dilated filter extent along x and y, where the walk over the taps wraps. */
    V x_extent = rocke_b_mul(b, p_X, p_dW);
    V y_extent = rocke_b_mul(b, p_Y, p_dH);

    /* The thread's first channel of a step is part of its two origin pointers,
     * so a step adds only what changes with the step. */
    V a_first;
    V b_first;
    if(cl)
    {
        V a_col64 = i64(a_col);
        a_first = rocke_b_add(b, a_base, a_col64);
        V b_col64 = i64(b_col);
        b_first = rocke_b_add(b, b_base, b_col64);
    }
    else
    {
        V a_col64 = i64(a_col);
        V a_col_sp = rocke_b_mul(b, a_col64, sp_in);
        a_first = rocke_b_add(b, a_base, a_col_sp);
        V b_col64 = i64(b_col);
        V b_col_taps = rocke_b_mul(b, b_col64, taps64);
        b_first = rocke_b_add(b, b_base, b_col_taps);
    }
    V a_first_bytes = rocke_b_mul(b, a_first, elem_bytes64);
    V a_origin = rocke_b_global_ptr_add(b, A, a_first_bytes);
    V b_first_bytes = rocke_b_mul(b, b_first, elem_bytes64);
    V b_origin = rocke_b_global_ptr_add(b, B, b_first_bytes);
    /* Bytes between two channels of one position (channels-first layouts). */
    V a_channel_bytes = rocke_b_mul(b, sp_in, elem_bytes64);
    V b_channel_bytes = rocke_b_mul(b, taps64, elem_bytes64);

    /* Python advance(at): the step after `at`: the next chunk of the tap, else
     * the first chunk of the next tap. A step is (first channel, tap, dilated
     * z, y, x of the tap), so the walk needs no division. */
    auto advance = [&](const std::vector<V>& at) -> std::vector<V> {
        V chan0 = at[0];
        V tap = at[1];
        V zd = at[2];
        V yd = at[3];
        V xd = at[4];
        V c_tile_c = ci(TILE_C);
        V chan_next = rocke_b_add(b, chan0, c_tile_c);
        V new_tap = rocke_b_cmp_ge(b, chan_next, cpg);
        V x_next = rocke_b_add(b, xd, p_dW);
        V x_wraps = rocke_b_cmp_ge(b, x_next, x_extent);
        V new_row = rocke_b_land(b, new_tap, x_wraps);
        V y_next = rocke_b_add(b, yd, p_dH);
        V y_wraps = rocke_b_cmp_ge(b, y_next, y_extent);
        V new_plane = rocke_b_land(b, new_row, y_wraps);
        std::vector<V> next;
        next.push_back(rocke_b_select(b, new_tap, c0, chan_next));
        V tap_next = rocke_b_add(b, tap, c1);
        next.push_back(rocke_b_select(b, new_tap, tap_next, tap));
        V z_next = rocke_b_add(b, zd, p_dD);
        next.push_back(rocke_b_select(b, new_plane, z_next, zd));
        V y_in_row = rocke_b_select(b, y_wraps, c0, y_next);
        next.push_back(rocke_b_select(b, new_row, y_in_row, yd));
        V x_in_row = rocke_b_select(b, x_wraps, c0, x_next);
        next.push_back(rocke_b_select(b, new_tap, x_in_row, xd));
        return next;
    };

    /* Python load(at): the thread's LOAD_A input values followed by its load_b
     * weight values of step `at`, as f32. */
    auto load = [&](const std::vector<V>& at) -> std::vector<V> {
        V chan0 = at[0];
        V tap = at[1];
        V di = rocke_b_add(b, di0, at[2]);
        V hi = rocke_b_add(b, hi0, at[3]);
        V wi = rocke_b_add(b, wi0, at[4]);
        V a_ok = am_ok;
        const V coords[3] = {di, hi, wi};
        const V extents[3] = {p_Di, p_Hi, p_Wi};
        for(int d = 0; d < 3; ++d)
        {
            V not_before = rocke_b_cmp_ge(b, coords[d], c0);
            a_ok = rocke_b_land(b, a_ok, not_before);
            V not_after = rocke_b_cmp_lt(b, coords[d], extents[d]);
            a_ok = rocke_b_land(b, a_ok, not_after);
        }
        /* A padded tap gathers from spatial position 0, masked. */
        V di64 = i64(di);
        V sp_d = rocke_b_mul(b, di64, Hi64);
        V hi64 = i64(hi);
        V sp_dh = rocke_b_add(b, sp_d, hi64);
        V sp_dh_w = rocke_b_mul(b, sp_dh, Wi64);
        V wi64 = i64(wi);
        V sp = rocke_b_add(b, sp_dh_w, wi64);
        V a_sp = rocke_b_select(b, a_ok, sp, zero64);
        V tap64 = i64(tap);
        V chan64 = i64(chan0);
        V a_step;
        V b_step;
        if(cl)
        {
            V a_sp_c = rocke_b_mul(b, a_sp, C64);
            a_step = rocke_b_add(b, a_sp_c, chan64);
            V tap_c = rocke_b_mul(b, tap64, cpg64);
            b_step = rocke_b_add(b, tap_c, chan64);
        }
        else
        {
            V chan_sp = rocke_b_mul(b, chan64, sp_in);
            a_step = rocke_b_add(b, a_sp, chan_sp);
            V chan_taps = rocke_b_mul(b, chan64, taps64);
            b_step = rocke_b_add(b, tap64, chan_taps);
        }
        V a_bytes = rocke_b_mul(b, a_step, elem_bytes64);
        V a_ptr = rocke_b_global_ptr_add(b, a_origin, a_bytes);
        V b_bytes = rocke_b_mul(b, b_step, elem_bytes64);
        V b_ptr = rocke_b_global_ptr_add(b, b_origin, b_bytes);

        /* Python places(ptr, count, channel_bytes): the pointer and the index
         * of each of the thread's `count` elements. */
        auto places = [&](V ptr, int count, V channel_bytes) -> std::vector<std::pair<V, V>> {
            std::vector<std::pair<V, V>> out;
            if(cl)
            {
                for(int i = 0; i < count; ++i)
                    out.emplace_back(ptr, ci(i));
                return out;
            }
            out.emplace_back(ptr, c0);
            for(int i = 1; i < count; ++i)
            {
                ptr = rocke_b_global_ptr_add(b, ptr, channel_bytes);
                out.emplace_back(ptr, c0);
            }
            return out;
        };

        /* The places, first channel and in-range flag of the input and the
         * weight values. */
        const std::vector<std::pair<V, V>> a_places = places(a_ptr, LOAD_A, a_channel_bytes);
        const std::vector<std::pair<V, V>> b_places = places(b_ptr, load_b, b_channel_bytes);
        const std::vector<std::pair<V, V>>* const wheres[2] = {&a_places, &b_places};
        const V cols[2] = {a_col, b_col};
        const V oks[2] = {a_ok, bk_ok};

        auto gather_all = [&](bool masked) -> std::vector<V> {
            std::vector<V> out;
            if(masked)
            {
                /* A partial chunk reads only the elements that exist. */
                for(int side = 0; side < 2; ++side)
                {
                    V after_chan0 = rocke_b_sub(b, cpg, chan0);
                    V left = rocke_b_sub(b, after_chan0, cols[side]);
                    for(size_t i = 0; i < wheres[side]->size(); ++i)
                    {
                        const std::pair<V, V>& where = (*wheres[side])[i];
                        V c_i = ci((int)i);
                        V exists = rocke_b_cmp_lt(b, c_i, left);
                        V keep = rocke_b_land(b, oks[side], exists);
                        std::vector<V> one = if_else_f32(
                            b,
                            keep,
                            1,
                            [&]() {
                                V stored = rocke_b_global_load(
                                    b, where.first, where.second, elem_t, elem_bytes);
                                return std::vector<V>(1, rocke_b_cast_to_f32(b, stored));
                            },
                            [&]() { return std::vector<V>(1, zero); });
                        out.push_back(one[0]);
                    }
                }
                return out;
            }
            /* Every load of the step is issued before the first value is
             * used, so the loads are in flight together. */
            std::vector<V> raw;
            std::vector<V> keeps;
            for(int side = 0; side < 2; ++side)
            {
                for(const std::pair<V, V>& where : *wheres[side])
                {
                    raw.push_back(
                        rocke_b_global_load(b, where.first, where.second, elem_t, elem_bytes));
                    keeps.push_back(oks[side]);
                }
            }
            for(size_t i = 0; i < raw.size(); ++i)
            {
                V value = rocke_b_cast_to_f32(b, raw[i]);
                out.push_back(rocke_b_select(b, keeps[i], value, zero));
            }
            return out;
        };

        /* Only the last chunk of a group can be partial; the test is the same
         * for every thread of the block. */
        V c_tile_c_end = ci(TILE_C);
        V chan_end = rocke_b_add(b, chan0, c_tile_c_end);
        V whole = rocke_b_cmp_le(b, chan_end, cpg);
        return if_else_f32(
            b,
            whole,
            n_load,
            [&]() { return gather_all(false); },
            [&]() { return gather_all(true); });
    };

    /* Python store(buf, ra, rb), `vals` being ra followed by rb. */
    auto store = [&](V buf, const std::vector<V>& vals) {
        for(int i = 0; i < LOAD_A; ++i)
        {
            V c_i = ci(i);
            V col = rocke_b_add(b, a_col, c_i);
            const V indices[3] = {buf, col, a_row};
            rocke_b_smem_store_vN_f32(b, a_tile, indices, 3, vals[(size_t)i], 1);
        }
        for(int i = 0; i < load_b; ++i)
        {
            V c_i = ci(i);
            V col = rocke_b_add(b, b_col, c_i);
            const V indices[3] = {buf, col, b_row};
            rocke_b_smem_store_vN_f32(b, b_tile, indices, 3, vals[(size_t)(LOAD_A + i)], 1);
        }
    };

    /* Python compute(buf, acc): acc[i * micro_n + j] += a[i] * b[j] over the
     * step's channels, in an inner loop of inner_c channels per iteration. */
    std::vector<std::string> sub_names;
    for(int n = 0; n < n_acc; ++n)
        sub_names.push_back("sub" + std::to_string(n));
    auto compute = [&](V buf, const std::vector<V>& acc) -> std::vector<V> {
        V c_tile_c = ci(TILE_C);
        V c_inner_c = ci(inner_c);
        std::vector<rocke_iter_arg_t> iter_args((size_t)n_acc);
        for(int n = 0; n < n_acc; ++n)
        {
            iter_args[(size_t)n].name = sub_names[(size_t)n].c_str();
            iter_args[(size_t)n].init = acc[(size_t)n];
        }
        rocke_for_t inner = rocke_b_scf_for_iter(b,
                                                 c0,
                                                 c_tile_c,
                                                 c_inner_c,
                                                 iter_args.data(),
                                                 n_acc,
                                                 "kk",
                                                 /*unroll=*/false,
                                                 /*elide_trailing_barrier=*/false);
        if(inner.op == NULL || inner.body == NULL || inner.num_iter_vars != n_acc)
            return std::vector<V>((size_t)n_acc, (V)NULL);
        rocke_b_region_enter(b, inner.body);
        {
            std::vector<V> sub(inner.iter_vars, inner.iter_vars + n_acc);
            for(int u = 0; u < inner_c; ++u)
            {
                V chan = inner.iv;
                if(u != 0)
                {
                    V c_u = ci(u);
                    chan = rocke_b_add(b, inner.iv, c_u);
                }
                V av[MICRO_M];
                for(int i = 0; i < MICRO_M; ++i)
                {
                    V c_row = ci(i * ROW_STEP);
                    V row = rocke_b_add(b, tm, c_row);
                    const V indices[3] = {buf, chan, row};
                    V loaded = rocke_b_smem_load_vN_f32(b, a_tile, indices, 3, 1);
                    av[i] = rocke_b_vec_extract(b, loaded, 0);
                }
                std::vector<V> bv((size_t)micro_n);
                for(int j = 0; j < micro_n; ++j)
                {
                    V c_col = ci(j * COL_STEP);
                    V col = rocke_b_add(b, tn, c_col);
                    const V indices[3] = {buf, chan, col};
                    V loaded = rocke_b_smem_load_vN_f32(b, b_tile, indices, 3, 1);
                    bv[(size_t)j] = rocke_b_vec_extract(b, loaded, 0);
                }
                for(int i = 0; i < MICRO_M; ++i)
                {
                    for(int j = 0; j < micro_n; ++j)
                    {
                        const size_t n = (size_t)(i * micro_n + j);
                        sub[n] = rocke_b_fma(b, av[i], bv[(size_t)j], sub[n]);
                    }
                }
            }
            rocke_b_scf_yield(b, sub.data(), n_acc);
        }
        rocke_b_region_leave(b);
        if(inner.op->num_results != n_acc)
            return std::vector<V>((size_t)n_acc, (V)NULL);
        return std::vector<V>(inner.op->results, inner.op->results + n_acc);
    };

    /* ---- reduction loop, software pipelined over the two shared buffers ---- */
    /* The loop carries the accumulators and the step to load next: its first
     * channel, tap and dilated tap coordinates. */
    static const char* const STEP_NAMES[] = {"chan", "tap", "zd", "yd", "xd"};
    const int n_step = (int)(sizeof(STEP_NAMES) / sizeof(STEP_NAMES[0]));
    const int n_carried = n_acc + n_step;
    std::vector<V> first = load(std::vector<V>((size_t)n_step, c0));
    store(c0, first);
    rocke_b_sync_fence(b, "compiler");
    std::vector<std::string> acc_names;
    for(int i = 0; i < MICRO_M; ++i)
    {
        for(int j = 0; j < micro_n; ++j)
            acc_names.push_back("acc" + std::to_string(i) + "x" + std::to_string(j));
    }
    std::vector<rocke_iter_arg_t> init((size_t)n_carried);
    for(int n = 0; n < n_acc; ++n)
    {
        init[(size_t)n].name = acc_names[(size_t)n].c_str();
        init[(size_t)n].init = zero;
    }
    for(int n = 0; n < n_step; ++n)
    {
        init[(size_t)(n_acc + n)].name = STEP_NAMES[n];
        init[(size_t)(n_acc + n)].init = c0;
    }
    rocke_for_t loop = rocke_b_scf_for_iter(b,
                                            c0,
                                            steps,
                                            c1,
                                            init.data(),
                                            n_carried,
                                            "it",
                                            /*unroll=*/false,
                                            /*elide_trailing_barrier=*/false);
    if(loop.op == NULL || loop.body == NULL || loop.num_iter_vars != n_carried)
        return NULL;
    rocke_b_region_enter(b, loop.body);
    {
        V buf = rocke_b_land(b, loop.iv, c1);
        V nxt = rocke_b_add(b, loop.iv, c1);
        V more = rocke_b_cmp_lt(b, nxt, steps);
        std::vector<V> carried(loop.iter_vars, loop.iter_vars + n_acc);
        std::vector<V> at(loop.iter_vars + n_acc, loop.iter_vars + n_carried);
        std::vector<V> ahead_at = advance(at);
        std::vector<V> loaded = if_else_f32(
            b,
            more,
            n_load,
            [&]() { return load(ahead_at); },
            [&]() { return std::vector<V>((size_t)n_load, zero); });
        std::vector<V> yielded = compute(buf, carried);
        rocke_if_t refill = rocke_b_scf_if(b, more);
        rocke_b_region_enter(b, refill.then_region);
        {
            V other = rocke_b_xor(b, buf, c1);
            store(other, loaded);
        }
        rocke_b_region_leave(b);
        rocke_b_sync_fence(b, "compiler");
        yielded.insert(yielded.end(), ahead_at.begin(), ahead_at.end());
        rocke_b_scf_yield(b, yielded.data(), n_carried);
    }
    rocke_b_region_leave(b);
    if(!rocke_ir_builder_ok(b) || loop.op->num_results != n_carried)
        return NULL;
    std::vector<V> acc(loop.op->results, loop.op->results + n_acc);

    /* ---- epilogue: bias, residual, activation, store ---- */
    std::vector<V> ks((size_t)micro_n);
    for(int j = 0; j < micro_n; ++j)
    {
        V k_first = rocke_b_add(b, k0, tn);
        V c_col = ci(j * COL_STEP);
        ks[(size_t)j] = rocke_b_add(b, k_first, c_col);
    }
    std::vector<V> k_ok((size_t)micro_n);
    for(int j = 0; j < micro_n; ++j)
        k_ok[(size_t)j] = rocke_b_cmp_lt(b, ks[(size_t)j], kpg);
    V group_k32 = rocke_b_mul(b, group, kpg);

    if(spec->has_bias)
    {
        V bias_on = NULL;
        if(spec->has_act)
            bias_on = rocke_b_cmp_ne(b, p_has_bias, c0);
        std::vector<V> bias_vals((size_t)micro_n);
        for(int j = 0; j < micro_n; ++j)
        {
            V read = k_ok[(size_t)j];
            if(bias_on != NULL)
                read = rocke_b_land(b, k_ok[(size_t)j], bias_on);
            std::vector<V> one = if_else_f32(
                b,
                read,
                1,
                [&]() {
                    V index = rocke_b_add(b, group_k32, ks[(size_t)j]);
                    V stored = rocke_b_global_load(b, bias, index, elem_t, elem_bytes);
                    return std::vector<V>(1, rocke_b_cast_to_f32(b, stored));
                },
                [&]() { return std::vector<V>(1, zero); });
            bias_vals[(size_t)j] = one[0];
        }
        for(int i = 0; i < MICRO_M; ++i)
        {
            for(int j = 0; j < micro_n; ++j)
            {
                const size_t n = (size_t)(i * micro_n + j);
                acc[n] = rocke_b_fadd(b, acc[n], bias_vals[(size_t)j]);
            }
        }
    }

    /* Output (and residual) element offset of each of the thread's values. */
    V m_ok[MICRO_M];
    std::vector<V> out_off((size_t)n_acc);
    for(int i = 0; i < MICRO_M; ++i)
    {
        V c_row = ci(i * ROW_STEP);
        V row_in_tile = rocke_b_add(b, tm, c_row);
        V row_in_tile64 = i64(row_in_tile);
        V m = rocke_b_add(b, m0, row_in_tile64);
        m_ok[i] = rocke_b_cmp_lt(b, m, M);
        if(cl)
        {
            V m_k = rocke_b_mul(b, m, K64);
            V row = rocke_b_add(b, m_k, group_k);
            for(int j = 0; j < micro_n; ++j)
            {
                V k64 = i64(ks[(size_t)j]);
                out_off[(size_t)(i * micro_n + j)] = rocke_b_add(b, row, k64);
            }
        }
        else
        {
            V n = rocke_b_div(b, m, sp_out);
            V n_k = rocke_b_mul(b, n, K64);
            V n_gk = rocke_b_add(b, n_k, group_k);
            V plane0 = rocke_b_mul(b, n_gk, sp_out);
            V n_first = rocke_b_mul(b, n, sp_out);
            V sp = rocke_b_sub(b, m, n_first);
            V row = rocke_b_add(b, plane0, sp);
            for(int j = 0; j < micro_n; ++j)
            {
                V k64 = i64(ks[(size_t)j]);
                V k_plane = rocke_b_mul(b, k64, sp_out);
                out_off[(size_t)(i * micro_n + j)] = rocke_b_add(b, row, k_plane);
            }
        }
    }

    /* With a residual the rows are finished one at a time: a row's residual
     * values are held across the activation of that row only. */
    if(spec->has_act && !spec->has_residual)
        acc = activate(b, acc, p_act, p_act_p0, p_act_p1, p_act_p2, 0);
    V after = NULL;
    if(spec->has_residual)
        after = rocke_b_cmp_ne(b, p_residual_after_act, c0);
    for(int i = 0; i < MICRO_M; ++i)
    {
        std::vector<V> row(acc.begin() + i * micro_n, acc.begin() + (i + 1) * micro_n);
        rocke_if_t row_guard = rocke_b_scf_if(b, m_ok[i]);
        rocke_b_region_enter(b, row_guard.then_region);
        if(spec->has_residual)
        {
            std::vector<V> res;
            for(int j = 0; j < micro_n; ++j)
            {
                std::vector<V> one = if_else_f32(
                    b,
                    k_ok[(size_t)j],
                    1,
                    [&]() {
                        V bytes = rocke_b_mul(b, out_off[(size_t)(i * micro_n + j)], elem_bytes64);
                        V ptr = rocke_b_global_ptr_add(b, residual, bytes);
                        V stored = rocke_b_global_load(b, ptr, c0, elem_t, elem_bytes);
                        return std::vector<V>(1, rocke_b_cast_to_f32(b, stored));
                    },
                    [&]() { return std::vector<V>(1, zero); });
                res.push_back(one[0]);
            }
            for(int j = 0; j < micro_n; ++j)
            {
                V sum = rocke_b_fadd(b, row[(size_t)j], res[(size_t)j]);
                row[(size_t)j] = rocke_b_select(b, after, row[(size_t)j], sum);
            }
            row = activate(b, row, p_act, p_act_p0, p_act_p1, p_act_p2, 0);
            for(int j = 0; j < micro_n; ++j)
            {
                V sum = rocke_b_fadd(b, row[(size_t)j], res[(size_t)j]);
                row[(size_t)j] = rocke_b_select(b, after, sum, row[(size_t)j]);
            }
        }
        for(int j = 0; j < micro_n; ++j)
        {
            rocke_if_t col_guard = rocke_b_scf_if(b, k_ok[(size_t)j]);
            rocke_b_region_enter(b, col_guard.then_region);
            {
                V bytes = rocke_b_mul(b, out_off[(size_t)(i * micro_n + j)], elem_bytes64);
                V ptr = rocke_b_global_ptr_add(b, D, bytes);
                V stored = rocke_b_cast_f32_to(b, row[(size_t)j], elem_t);
                rocke_b_global_store(b, ptr, c0, stored, elem_bytes);
            }
            rocke_b_region_leave(b);
        }
        rocke_b_region_leave(b);
    }

    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

rocke_kernel_def_t* rocke_build_conv_fwd_fma_igemm_new(rocke_ir_builder_t* b,
                                                       const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                                       const char* arch)
{
    if(b != NULL)
    {
        /* Zero first, so every early return below leaves a builder the caller
         * can safely query and rocke_ir_builder_free(). */
        memset(b, 0, sizeof(*b));
    }
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];
        char reason[256];
        if(b == NULL)
            return NULL;
        if(spec == NULL)
        {
            rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, "build_conv_fwd_fma_igemm: null spec");
            return NULL;
        }
        /* Python: spec.validate() runs before IRBuilder(spec.kernel_name()). */
        if(!rocke_conv_fwd_fma_igemm_is_valid_spec(spec, reason, sizeof(reason)))
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "conv_fwd_fma_igemm: %s", reason);
            return NULL;
        }
        if(rocke_conv_fwd_fma_igemm_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            rocke_i_set_err_msg(
                b, ROCKE_ERR_VALUE, "build_conv_fwd_fma_igemm: kernel name does not fit");
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
            return NULL;
        return rocke_build_conv_fwd_fma_igemm(b, spec, arch);
    });
}

void rocke_conv_fwd_fma_igemm_grid(const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                   long long M,
                                   long long kpg,
                                   long long groups,
                                   int* out_gx,
                                   int* out_gy,
                                   int* out_gz)
{
    const long long tile_n = spec->tile_n > 0 ? spec->tile_n : 1;
    const long long gx = (M + TILE_M - 1) / TILE_M;
    *out_gx = (int)(gx < 1 ? 1 : gx);
    *out_gy = (int)(groups * ((kpg + tile_n - 1) / tile_n));
    *out_gz = 1;
}

rocke_status_t rocke_conv_fwd_fma_igemm_signature(rocke_arena_t* arena,
                                                  const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                                  const rocke_sig_entry_t** out_items,
                                                  size_t* out_count)
{
    static const char* const kExtents[] = {
        "p_N",  "p_C",  "p_Di", "p_Hi", "p_Wi", "p_K",  "p_Z",  "p_Y",  "p_X",  "p_Do", "p_Ho",
        "p_Wo", "p_sD", "p_sH", "p_sW", "p_pD", "p_pH", "p_pW", "p_dD", "p_dH", "p_dW", "p_groups",
    };
    rocke_signature_builder_t sb;
    rocke_status_t st;
    if(arena == NULL || spec == NULL || spec->dtype == NULL || out_items == NULL
       || out_count == NULL)
        return ROCKE_ERR_VALUE;
    st = rocke_signature_builder_init(&sb, arena);
    if(st != ROCKE_OK)
        return st;
    rocke_signature_builder_ptr(&sb, "A", spec->dtype, NULL);
    rocke_signature_builder_ptr(&sb, "B", spec->dtype, NULL);
    rocke_signature_builder_ptr(&sb, "D", spec->dtype, NULL);
    if(spec->has_bias)
        rocke_signature_builder_ptr(&sb, "bias", spec->dtype, NULL);
    if(spec->has_residual)
        rocke_signature_builder_ptr(&sb, "residual", spec->dtype, NULL);
    for(size_t i = 0; i < sizeof(kExtents) / sizeof(kExtents[0]); ++i)
        rocke_signature_builder_scalar(&sb, kExtents[i], "i32");
    if(spec->has_act)
    {
        rocke_signature_builder_scalar(&sb, "p_act", "i32");
        rocke_signature_builder_scalar(&sb, "p_act_p0", "f32");
        rocke_signature_builder_scalar(&sb, "p_act_p1", "f32");
        rocke_signature_builder_scalar(&sb, "p_act_p2", "f32");
        rocke_signature_builder_scalar(&sb, "p_has_bias", "i32");
    }
    if(spec->has_residual)
        rocke_signature_builder_scalar(&sb, "p_residual_after_act", "i32");
    return rocke_signature_builder_build(&sb, out_items, out_count);
}

rocke_status_t rocke_conv_fwd_fma_igemm_lower_to_llvm(const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                                      const char* arch,
                                                      rocke_llvm_flavor_t flavor,
                                                      char** out_ll,
                                                      char* err,
                                                      size_t err_cap)
{
    rocke_ir_builder_t b;
    rocke_kernel_def_t* k;
    rocke_status_t st;

    if(out_ll != NULL)
        *out_ll = NULL;
    if(spec == NULL || out_ll == NULL)
        return ROCKE_ERR_VALUE;
    if(arch == NULL)
        arch = "gfx1151";

    k = rocke_build_conv_fwd_fma_igemm_new(&b, spec, arch);
    if(k == NULL)
    {
        /* Capture status BEFORE free (free memsets struct to zero). */
        st = rocke_ir_builder_status(&b);
        if(err != NULL && err_cap > 0)
        {
            const char* m = rocke_ir_builder_error(&b);
            size_t n;
            if(m == NULL)
                m = "build_conv_fwd_fma_igemm failed";
            n = strlen(m);
            if(n >= err_cap)
                n = err_cap - 1;
            memcpy(err, m, n);
            err[n] = '\0';
        }
        rocke_ir_builder_free(&b);
        return (st == ROCKE_OK) ? ROCKE_ERR_VALUE : st;
    }
    st = rocke_lower_kernel_to_llvm_ex(k, flavor, arch, out_ll, err, err_cap);
    rocke_ir_builder_free(&b);
    return st;
}
