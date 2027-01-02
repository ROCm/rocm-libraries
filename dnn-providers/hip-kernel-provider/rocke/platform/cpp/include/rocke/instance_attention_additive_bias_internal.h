// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/* Attention family internals. Mirrors the device side of library/kernels/common/
 * _attention_additive_bias.py: the four trailing kernel params and the load-and-add
 * of the fp32 bias at seq*batch_stride + q_head*head_stride + q_row*sq_stride + col
 * (a stride of 0 broadcasts that dimension). Used by the gfx950 tiled 2D and 3D
 * builders and both gfx942/gfx950 dense builders. Not a public caller-owned spec ABI.
 *
 *   Python (_attention_additive_bias.py)   C99 (this file)
 *   AdditiveBiasParams                     rocke_additive_bias_params_t
 *   declare_additive_bias_params           rocke_declare_additive_bias_params
 *   additive_bias_row                      rocke_additive_bias_row
 *   BIAS_FLOOR, BIAS_LIVE_ROW_MIN          ROCKE_ADDITIVE_BIAS_FLOOR, _LIVE_ROW_MIN
 *   BiasFloor, make_bias_floor             rocke_bias_floor_t, rocke_make_bias_floor
 *   _floored_term                          rocke_i_additive_bias_term
 *   add_additive_bias_at                   rocke_add_additive_bias_at
 *   additive_bias_elem_ptr                 rocke_additive_bias_elem_ptr
 *   add_additive_bias_x4_at                rocke_add_additive_bias_x4_at
 *   load_additive_bias_x4_at               rocke_load_additive_bias_x4_at
 *   apply_additive_bias_x4                 rocke_apply_additive_bias_x4
 *   add_additive_bias                      rocke_add_additive_bias
 *
 * One op per statement throughout: the emission order must match the Python
 * left-to-right evaluation. */
#ifndef ROCKE_INSTANCE_ATTENTION_ADDITIVE_BIAS_INTERNAL_H
#define ROCKE_INSTANCE_ATTENTION_ADDITIVE_BIAS_INTERNAL_H

#include <string.h>

#include "rocke/ir.h"

/* Natural-log (bias) units: a finite bias is raised to this floor before the log2
 * conversion, so a finite biased score stays strictly above a dense kernel's mask
 * sentinel. -inf and NaN pass through. */
#define ROCKE_ADDITIVE_BIAS_FLOOR (-0x1p97)
/* Log2 (score) units: a dense row whose running max is at or below this has no
 * live key. Each dense kernel holds mask_sentinel < this < floor * log2 e for its
 * own sentinel (Python's check_bias_constants). */
#define ROCKE_ADDITIVE_BIAS_LIVE_ROW_MIN (-0x1p98)

typedef struct rocke_additive_bias_params
{
    rocke_value_t* ptr;
    rocke_value_t* batch_stride;
    rocke_value_t* head_stride;
    rocke_value_t* sq_stride;
} rocke_additive_bias_params_t;

/* Appended after all other params, in this order; must match the host launcher
 * signature (append_additive_bias_signature). */
static inline rocke_additive_bias_params_t rocke_declare_additive_bias_params(rocke_ir_builder_t* b)
{
    rocke_additive_bias_params_t p;
    rocke_param_opts_t o;
    memset(&o, 0, sizeof(o));
    o.readonly = true;
    o.readonly_set = true;
    o.align = 4;
    o.align_set = true;
    p.ptr = rocke_b_param(b, "additive_bias_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &o);
    p.batch_stride = rocke_b_param(b, "additive_bias_batch_stride", rocke_i32(), NULL);
    p.head_stride = rocke_b_param(b, "additive_bias_head_stride", rocke_i32(), NULL);
    p.sq_stride = rocke_b_param(b, "additive_bias_sq_stride", rocke_i32(), NULL);
    return p;
}

/* Element index of key 0 in the bias row of (seq_idx, q_head, q_row). Loop-invariant
 * for a query row, so a kernel can hoist it out of its KV loop. Dense callers
 * must first bound all live indices with rocke_attention_dense_check_additive_bias_reach
 * or equivalent: the i32 multiplies and additions precede zero-extension. */
static inline rocke_value_t* rocke_additive_bias_row(rocke_ir_builder_t* b,
                                                     const rocke_additive_bias_params_t* p,
                                                     rocke_value_t* seq_idx,
                                                     rocke_value_t* q_head,
                                                     rocke_value_t* q_row)
{
    rocke_value_t* batch_off = rocke_b_mul(b, p->batch_stride, seq_idx);
    rocke_value_t* head_off = rocke_b_mul(b, p->head_stride, q_head);
    rocke_value_t* base = rocke_b_add(b, batch_off, head_off);
    rocke_value_t* row_off = rocke_b_mul(b, p->sq_stride, q_row);
    return rocke_b_add(b, base, row_off);
}

/* The constants of the floored bias path, score + max(bias, floor) * log2 e. The
 * bias is converted in quarter units (bias * log2 e / 4 cannot overflow fp32 even
 * for finfo(float32).min) and the 4 is folded back into the final fma. */
typedef struct rocke_bias_floor
{
    rocke_value_t* floor_q; /* floor * log2 e / 4 */
    rocke_value_t* rcp_ln2_q; /* log2 e / 4 */
    rocke_value_t* four;
    rocke_value_t* zero;
} rocke_bias_floor_t;

/* floor in natural-log units (finite, negative); rcp_ln2 = log2 e. */
static inline rocke_bias_floor_t
    rocke_make_bias_floor(rocke_ir_builder_t* b, double floor, double rcp_ln2)
{
    rocke_bias_floor_t f;
    f.floor_q = rocke_b_const_f32(b, floor * rcp_ln2 / 4);
    f.rcp_ln2_q = rocke_b_const_f32(b, rcp_ln2 / 4);
    f.four = rocke_b_const_f32(b, 4.0);
    f.zero = rocke_b_const_f32(b, 0.0);
    return f;
}

/* score + bias * rcp_ln2; with a floor, score + max(bias, floor) * log2 e, where
 * fma(bias, 0, floor_q) is NaN for -inf, +inf and NaN, so max passes those through
 * and only a finite bias is raised. */
static inline rocke_value_t* rocke_i_additive_bias_term(rocke_ir_builder_t* b,
                                                        rocke_value_t* score,
                                                        rocke_value_t* bias,
                                                        rocke_value_t* rcp_ln2,
                                                        const rocke_bias_floor_t* floor)
{
    if(floor == NULL)
    {
        rocke_value_t* scaled = rocke_b_fmul(b, bias, rcp_ln2);
        return rocke_b_fadd(b, score, scaled);
    }
    rocke_value_t* quarter = rocke_b_fmul(b, bias, floor->rcp_ln2_q);
    rocke_value_t* guard = rocke_b_fma(b, bias, floor->zero, floor->floor_q);
    rocke_value_t* raised = rocke_b_fmax(b, quarter, guard);
    return rocke_b_fma(b, raised, floor->four, score);
}

/* score + bias[row + col] * rcp_ln2 for a row from rocke_additive_bias_row; score is
 * in log2 units. Where mask is false the lane loads element 0 and adds 0; mask ==
 * NULL emits a plain, unchecked load, for callers whose every (row, col) is in range.
 * A non-NULL floor raises a finite bias to at least the floor (rcp_ln2 is then
 * unused). */
static inline rocke_value_t* rocke_add_additive_bias_at(rocke_ir_builder_t* b,
                                                        rocke_value_t* score,
                                                        const rocke_additive_bias_params_t* p,
                                                        rocke_value_t* row,
                                                        rocke_value_t* col,
                                                        rocke_value_t* mask,
                                                        rocke_value_t* rcp_ln2,
                                                        const rocke_bias_floor_t* floor)
{
    rocke_value_t* idx = rocke_b_add(b, row, col);
    rocke_value_t* bias;
    if(mask == NULL)
        bias = rocke_b_global_load(b, p->ptr, idx, rocke_f32(), 4);
    else
    {
        rocke_value_t* zero = rocke_b_const_f32(b, 0.0);
        bias = rocke_b_masked_global_load(b, p->ptr, idx, mask, zero, rocke_f32(), 4);
    }
    return rocke_i_additive_bias_term(b, score, bias, rcp_ln2, floor);
}

/* Global pointer to bias[row + col], for loads at constant element offsets from it.
 * row and col must address an element the launch reads: the host reach check then
 * bounds row + col below 2**31, so its zero-extension is exact. A padded row or tail
 * key may wrap the i32 add; use rocke_add_additive_bias_at with a mask there. */
static inline rocke_value_t* rocke_additive_bias_elem_ptr(rocke_ir_builder_t* b,
                                                          const rocke_additive_bias_params_t* p,
                                                          rocke_value_t* row,
                                                          rocke_value_t* col)
{
    rocke_value_t* idx = rocke_b_add(b, row, col);
    rocke_value_t* idx64 = rocke_b_zext(b, idx, rocke_i64());
    rocke_value_t* elem_bytes = rocke_b_const_i64(b, 4);
    rocke_value_t* byte_off = rocke_b_mul(b, idx64, elem_bytes);
    return rocke_b_global_ptr_add(b, p->ptr, byte_off);
}

/* The load step of rocke_add_additive_bias_x4_at: one element-aligned 16-byte load
 * of ptr[offset .. offset + 3] (ptr from rocke_additive_bias_elem_ptr), returned as
 * a 4-vector. A caller can issue several back to back and apply them later with
 * rocke_apply_additive_bias_x4, which is what the grid loop does to keep its bias
 * loads in one group ahead of QK. The load is plain and unchecked: all four keys
 * must be in range. */
static inline rocke_value_t*
    rocke_load_additive_bias_x4_at(rocke_ir_builder_t* b, rocke_value_t* ptr, int offset)
{
    rocke_value_t* elem_off = rocke_b_const_i32(b, offset);
    return rocke_b_global_load_vN(b, ptr, elem_off, rocke_f32(), 4, 4);
}

/* The apply step of rocke_add_additive_bias_x4_at: scores[j] + vec[j] * rcp_ln2, or
 * its floored form, for vec from rocke_load_additive_bias_x4_at. Same arithmetic, in
 * the same order, as the fused form. */
static inline void rocke_apply_additive_bias_x4(rocke_ir_builder_t* b,
                                                rocke_value_t* scores[4],
                                                rocke_value_t* vec,
                                                rocke_value_t* rcp_ln2,
                                                const rocke_bias_floor_t* floor)
{
    for(int j = 0; j < 4; ++j)
    {
        rocke_value_t* bias = rocke_b_vec_extract(b, vec, j);
        scores[j] = rocke_i_additive_bias_term(b, scores[j], bias, rcp_ln2, floor);
    }
}

/* Vector form of rocke_add_additive_bias_at for four consecutive in-range keys: one
 * element-aligned 16-byte load at the constant element offset from ptr (from
 * rocke_additive_bias_elem_ptr) replaces scores[j] by scores[j] + ptr[offset + j] *
 * rcp_ln2, or its floored form, for j in 0..3. The two halves split out above; this
 * stays the one-call form for every caller that does not hoist its loads. */
static inline void rocke_add_additive_bias_x4_at(rocke_ir_builder_t* b,
                                                 rocke_value_t* scores[4],
                                                 rocke_value_t* ptr,
                                                 int offset,
                                                 rocke_value_t* rcp_ln2,
                                                 const rocke_bias_floor_t* floor)
{
    rocke_value_t* vec = rocke_load_additive_bias_x4_at(b, ptr, offset);
    rocke_apply_additive_bias_x4(b, scores, vec, rcp_ln2, floor);
}

/* score + bias[idx] / ln2. Where ``mask`` is false (padding rows, tail columns)
 * the lane loads element 0 instead of an out-of-range index and adds 0. */
static inline rocke_value_t* rocke_add_additive_bias(rocke_ir_builder_t* b,
                                                     rocke_value_t* score,
                                                     const rocke_additive_bias_params_t* p,
                                                     rocke_value_t* seq_idx,
                                                     rocke_value_t* q_head,
                                                     rocke_value_t* q_row,
                                                     rocke_value_t* col,
                                                     rocke_value_t* mask,
                                                     rocke_value_t* rcp_ln2)
{
    rocke_value_t* row = rocke_additive_bias_row(b, p, seq_idx, q_head, q_row);
    return rocke_add_additive_bias_at(b, score, p, row, col, mask, rcp_ln2, NULL);
}
#endif
