// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * arch_target_arch_target_data.c -- bucket 0 of the C99 port of
 * rocke.core.arch.target: the frozen SSOT data, the lane-coord IR emitters,
 * and the shared lookup tables/helpers declared in
 * rocke/arch_target_internal.h.
 *
 * This file is a faithful, byte-identical translation of:
 *   - the _mfma / _wmma lane-coord closures                -> static rocke_lane_coord_fn
 *   - LayoutMap.coord                                      -> rocke_layout_map_coord
 *   - _MMA_FRAGMENT_INFO + _build_mma_op (precomputed)     -> per-op_id static
 *                                                            rocke_layout_map_t +
 *                                                            rocke_mma_op_t[] catalogs
 *   - the embedded core/arch/data/arch_specs.json          -> static
 *                                                            rocke_arch_target_t
 *                                                            singletons + registry
 *
 * The lane-coord emitters reproduce EXACTLY the index arithmetic of the Python
 * closures (same op order, same constants) so the emitted IR is byte-identical.
 * All catalog/target descriptors are static read-only storage (program-lifetime
 * borrows, mirroring the Python @lru_cache singletons); the only arena/IR use is
 * inside the layout-map emitters, which create Values in the supplied builder.
 */
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "rocke/arch_target_internal.h"
#include "rocke/wmma_scale_internal.h"

/* =========================================================================
 * lane-coord emitters (static rocke_lane_coord_fn)
 * =========================================================================
 *
 * Each fn reproduces, op-for-op, the Python closure of the same name, emitting
 * arith.* through the builder. On a failed/NULL builder the public rocke_b_*
 * helpers are sticky no-ops returning NULL; we additionally short-circuit so the
 * out params are left NULL (matching the "no-op leaving NULLs" contract).
 */

#define ROCKE_ATI_COORD_GUARD(b, out0, out1)       \
    do                                             \
    {                                              \
        if(out0)                                   \
            *(out0) = NULL;                        \
        if(out1)                                   \
            *(out1) = NULL;                        \
        if((b) == NULL || (b)->status != ROCKE_OK) \
            return;                                \
    } while(0)

/* MFMA 16x16 accumulator: slot i -> (m_blk*4 + i, lane % 16). */
static void _mfma_row_col_16x16(rocke_ir_builder_t* b,
                                rocke_value_t* lane,
                                int slot,
                                rocke_value_t** out0,
                                rocke_value_t** out1)
{
    rocke_value_t *c16, *n_in_atom, *m_blk, *row;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    n_in_atom = rocke_b_mod(b, lane, c16);
    m_blk = rocke_b_div(b, lane, c16);
    /* row = b.add(b.mul(m_blk, b.const_i32(4)), b.const_i32(slot)). Pin the mul
     * (with its const 4) to emit before const(slot) to match Python's
     * left-to-right arg evaluation (C call-arg order is unspecified). */
    {
        rocke_value_t* row_mul = rocke_b_mul(b, m_blk, rocke_b_const_i32(b, 4));
        row = rocke_b_add(b, row_mul, rocke_b_const_i32(b, slot));
    }
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = n_in_atom;
}

/* MFMA 32x32 accumulator:
 *   row = (slot//4)*8 + (lane//32)*4 + (slot%4), col = lane % 32. */
static void _mfma_row_col_32x32(rocke_ir_builder_t* b,
                                rocke_value_t* lane,
                                int slot,
                                rocke_value_t** out0,
                                rocke_value_t** out1)
{
    rocke_value_t *c32, *n_in_atom, *m_blk, *row;
    int rb, ri;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c32 = rocke_b_const_i32(b, 32);
    n_in_atom = rocke_b_mod(b, lane, c32);
    m_blk = rocke_b_div(b, lane, c32);
    rb = slot / 4;
    ri = slot % 4;
    /* row = b.add(b.add(b.const_i32(rb*8), b.mul(m_blk, b.const_i32(4))),
     *             b.const_i32(ri))
     * Python evaluates each add left-to-right: const(rb*8) first, then the mul
     * (const 4 + mul), then the inner add, then const(ri), then the outer add.
     * C call-arg order is unspecified (GCC: right-to-left); sequence into temps
     * to pin Python source-order. */
    {
        rocke_value_t* c_rb8 = rocke_b_const_i32(b, rb * 8);
        rocke_value_t* blk_mul = rocke_b_mul(b, m_blk, rocke_b_const_i32(b, 4));
        rocke_value_t* inner = rocke_b_add(b, c_rb8, blk_mul);
        row = rocke_b_add(b, inner, rocke_b_const_i32(b, ri));
    }
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = n_in_atom;
}

/* MFMA 16x16x4 fp32 / f64 A operand: one scalar per lane.
 * (lane % 16, lane // 16); slot is always 0 (a_frag_len == 1). */
static void _mfma_a_16x16x4(rocke_ir_builder_t* b,
                            rocke_value_t* lane,
                            int slot,
                            rocke_value_t** out0,
                            rocke_value_t** out1)
{
    rocke_value_t *c16, *m_in_atom, *k;
    (void)slot;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    m_in_atom = rocke_b_mod(b, lane, c16);
    k = rocke_b_div(b, lane, c16);
    if(out0)
        *out0 = m_in_atom;
    if(out1)
        *out1 = k;
}

/* MFMA 16x16x4 fp32 / f64 B operand: one scalar per lane.
 * (lane // 16, lane % 16); slot is always 0 (b_frag_len == 1). */
static void _mfma_b_16x16x4(rocke_ir_builder_t* b,
                            rocke_value_t* lane,
                            int slot,
                            rocke_value_t** out0,
                            rocke_value_t** out1)
{
    rocke_value_t *c16, *n_in_atom, *k;
    (void)slot;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    n_in_atom = rocke_b_mod(b, lane, c16);
    k = rocke_b_div(b, lane, c16);
    if(out0)
        *out0 = k;
    if(out1)
        *out1 = n_in_atom;
}

/* MFMA 32x32x2 fp32 A operand: scalar float per lane.
 * (lane % 32, lane // 32); slot is always 0 (a_frag_len == 1). */
static void _mfma_a_32x32x2_f32(rocke_ir_builder_t* b,
                                rocke_value_t* lane,
                                int slot,
                                rocke_value_t** out0,
                                rocke_value_t** out1)
{
    rocke_value_t *c32, *m_in_atom, *k;
    (void)slot;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c32 = rocke_b_const_i32(b, 32);
    m_in_atom = rocke_b_mod(b, lane, c32);
    k = rocke_b_div(b, lane, c32);
    if(out0)
        *out0 = m_in_atom;
    if(out1)
        *out1 = k;
}

/* MFMA 32x32x2 fp32 B operand: scalar float per lane.
 * (lane // 32, lane % 32); slot is always 0 (b_frag_len == 1). */
static void _mfma_b_32x32x2_f32(rocke_ir_builder_t* b,
                                rocke_value_t* lane,
                                int slot,
                                rocke_value_t** out0,
                                rocke_value_t** out1)
{
    rocke_value_t *c32, *n_in_atom, *k;
    (void)slot;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c32 = rocke_b_const_i32(b, 32);
    n_in_atom = rocke_b_mod(b, lane, c32);
    k = rocke_b_div(b, lane, c32);
    if(out0)
        *out0 = k;
    if(out1)
        *out1 = n_in_atom;
}

/* Dense MFMA A operand whose A has Rows rows (Python _mfma_operand_map's a_map):
 * (lane % Rows, (lane / Rows) * KPerLane + slot). Each lane's K run is one
 * contiguous block: for the K-packed CDNA3 16x16x32 f16 atom this packing is
 * hardware-verified to 1e-3, while the flat-concat alternative validates only
 * to 1e-2. */
template <int Rows, int KPerLane>
static void _mfma_operand_a(rocke_ir_builder_t* b,
                            rocke_value_t* lane,
                            int slot,
                            rocke_value_t** out0,
                            rocke_value_t** out1)
{
    rocke_value_t *c_rows, *row, *k_blk, *k;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c_rows = rocke_b_const_i32(b, Rows);
    row = rocke_b_mod(b, lane, c_rows);
    k_blk = rocke_b_div(b, lane, c_rows);
    /* Pin the mul (with its constant) before const(slot): Python evaluates
     * add's arguments left to right. */
    {
        rocke_value_t* k_mul = rocke_b_mul(b, k_blk, rocke_b_const_i32(b, KPerLane));
        k = rocke_b_add(b, k_mul, rocke_b_const_i32(b, slot));
    }
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = k;
}

/* Dense MFMA B operand (Python _mfma_operand_map's b_map): the A map with the
 * coordinates swapped, ((lane / Rows) * KPerLane + slot, lane % Rows). */
template <int Rows, int KPerLane>
static void _mfma_operand_b(rocke_ir_builder_t* b,
                            rocke_value_t* lane,
                            int slot,
                            rocke_value_t** out0,
                            rocke_value_t** out1)
{
    _mfma_operand_a<Rows, KPerLane>(b, lane, slot, out1, out0);
}

/* MFMA 16x16x4 f64 accumulator: slot i -> (i*4 + lane // 16, lane % 16). */
static void _mfma_row_col_16x16x4_f64(rocke_ir_builder_t* b,
                                      rocke_value_t* lane,
                                      int slot,
                                      rocke_value_t** out0,
                                      rocke_value_t** out1)
{
    rocke_value_t *c16, *n_in_atom, *m_blk, *row;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    n_in_atom = rocke_b_mod(b, lane, c16);
    m_blk = rocke_b_div(b, lane, c16);
    row = rocke_b_add(b, rocke_b_const_i32(b, slot * 4), m_blk);
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = n_in_atom;
}

/* MFMA 4x4x4 f64 B operand (4 blocks stacked along rows, one scalar per lane):
 * lane 16*k + 4*blk + n -> (blk*4 + k, n). */
static void _mfma_b_4x4x4_f64(rocke_ir_builder_t* b,
                              rocke_value_t* lane,
                              int slot,
                              rocke_value_t** out0,
                              rocke_value_t** out1)
{
    rocke_value_t *c4, *n_in_blk, *blk, *k, *row;
    (void)slot;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c4 = rocke_b_const_i32(b, 4);
    n_in_blk = rocke_b_mod(b, lane, c4);
    blk = rocke_b_mod(b, rocke_b_div(b, lane, c4), c4);
    k = rocke_b_div(b, lane, rocke_b_const_i32(b, 16));
    row = rocke_b_add(b, rocke_b_mul(b, blk, c4), k);
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = n_in_blk;
}

/* MFMA 4x4x4 f64 accumulator (4 blocks stacked along rows, one scalar per lane):
 * lane 16*m + 4*blk + n -> (blk*4 + m, n). */
static void _mfma_row_col_4x4x4_f64(rocke_ir_builder_t* b,
                                    rocke_value_t* lane,
                                    int slot,
                                    rocke_value_t** out0,
                                    rocke_value_t** out1)
{
    rocke_value_t *c4, *n_in_blk, *blk, *m, *row;
    (void)slot;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c4 = rocke_b_const_i32(b, 4);
    n_in_blk = rocke_b_mod(b, lane, c4);
    blk = rocke_b_mod(b, rocke_b_div(b, lane, c4), c4);
    m = rocke_b_div(b, lane, rocke_b_const_i32(b, 16));
    row = rocke_b_add(b, rocke_b_mul(b, blk, c4), m);
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = n_in_blk;
}

/* WMMA 16x16x16 accumulator (wave32): (2*slot + lane//16, lane % 16). */
static void _wmma_row_col_16x16(rocke_ir_builder_t* b,
                                rocke_value_t* lane,
                                int slot,
                                rocke_value_t** out0,
                                rocke_value_t** out1)
{
    rocke_value_t *c16, *col, *half, *row;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    col = rocke_b_mod(b, lane, c16);
    half = rocke_b_div(b, lane, c16);
    row = rocke_b_add(b, rocke_b_const_i32(b, 2 * slot), half);
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = col;
}

/* WMMA 16x16x16 A operand (wave32): (lane % 16, K=slot). */
static void _wmma_a_16x16(rocke_ir_builder_t* b,
                          rocke_value_t* lane,
                          int slot,
                          rocke_value_t** out0,
                          rocke_value_t** out1)
{
    rocke_value_t *c16, *row;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    row = rocke_b_mod(b, lane, c16);
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = rocke_b_const_i32(b, slot);
}

/* WMMA 16x16x16 B operand (wave32): (K=slot, lane % 16). */
static void _wmma_b_16x16(rocke_ir_builder_t* b,
                          rocke_value_t* lane,
                          int slot,
                          rocke_value_t** out0,
                          rocke_value_t** out1)
{
    rocke_value_t *c16, *col;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    col = rocke_b_mod(b, lane, c16);
    if(out0)
        *out0 = rocke_b_const_i32(b, slot);
    if(out1)
        *out1 = col;
}

/* iu8 WMMA A operand (wave32): (lane % 16, k_base = 4*slot). */
static void _wmma_a_16x16_iu8(rocke_ir_builder_t* b,
                              rocke_value_t* lane,
                              int slot,
                              rocke_value_t** out0,
                              rocke_value_t** out1)
{
    rocke_value_t *c16, *row;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    row = rocke_b_mod(b, lane, c16);
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = rocke_b_const_i32(b, 4 * slot);
}

/* iu8 WMMA B operand (wave32): (k_base = 4*slot, lane % 16). */
static void _wmma_b_16x16_iu8(rocke_ir_builder_t* b,
                              rocke_value_t* lane,
                              int slot,
                              rocke_value_t** out0,
                              rocke_value_t** out1)
{
    rocke_value_t *c16, *col;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    col = rocke_b_mod(b, lane, c16);
    if(out0)
        *out0 = rocke_b_const_i32(b, 4 * slot);
    if(out1)
        *out1 = col;
}

/* iu4 WMMA A operand (wave32): (lane % 16, k_base = 8*slot). */
static void _wmma_a_16x16_iu4(rocke_ir_builder_t* b,
                              rocke_value_t* lane,
                              int slot,
                              rocke_value_t** out0,
                              rocke_value_t** out1)
{
    rocke_value_t *c16, *row;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    row = rocke_b_mod(b, lane, c16);
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = rocke_b_const_i32(b, 8 * slot);
}

/* iu4 WMMA B operand (wave32): (k_base = 8*slot, lane % 16). */
static void _wmma_b_16x16_iu4(rocke_ir_builder_t* b,
                              rocke_value_t* lane,
                              int slot,
                              rocke_value_t** out0,
                              rocke_value_t** out1)
{
    rocke_value_t *c16, *col;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    col = rocke_b_mod(b, lane, c16);
    if(out0)
        *out0 = rocke_b_const_i32(b, 8 * slot);
    if(out1)
        *out1 = col;
}

/* RDNA4 WMMA 16x16x16 accumulator (wave32): ((lane//16)*8 + slot, lane % 16). */
static void _wmma_gfx12_row_col_16x16(rocke_ir_builder_t* b,
                                      rocke_value_t* lane,
                                      int slot,
                                      rocke_value_t** out0,
                                      rocke_value_t** out1)
{
    rocke_value_t *c16, *col, *half, *row;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    col = rocke_b_mod(b, lane, c16);
    half = rocke_b_div(b, lane, c16);
    /* row = b.add(b.mul(half, b.const_i32(8)), b.const_i32(slot)). Python
     * evaluates the add's args left-to-right (the mul, with its const 8, emits
     * BEFORE const(slot)). C call-arg order is unspecified (GCC: right-to-left),
     * which would emit const(slot) first and shift later SSA names. Hoist the
     * mul into a temp to pin Python source-order. */
    {
        rocke_value_t* row_mul = rocke_b_mul(b, half, rocke_b_const_i32(b, 8));
        row = rocke_b_add(b, row_mul, rocke_b_const_i32(b, slot));
    }
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = col;
}

/* RDNA4 WMMA 16x16x16 A operand (wave32): (lane % 16, (lane//16)*8 + slot). */
static void _wmma_gfx12_a_16x16(rocke_ir_builder_t* b,
                                rocke_value_t* lane,
                                int slot,
                                rocke_value_t** out0,
                                rocke_value_t** out1)
{
    rocke_value_t *c16, *row, *k_half, *k;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    row = rocke_b_mod(b, lane, c16);
    k_half = rocke_b_div(b, lane, c16);
    /* k = b.add(b.mul(k_half, b.const_i32(8)), b.const_i32(slot)). Pin the mul
     * (with its const 8) to emit before const(slot) to match Python's
     * left-to-right arg evaluation (C call-arg order is unspecified). */
    {
        rocke_value_t* k_mul = rocke_b_mul(b, k_half, rocke_b_const_i32(b, 8));
        k = rocke_b_add(b, k_mul, rocke_b_const_i32(b, slot));
    }
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = k;
}

/* RDNA4 WMMA 16x16x16 B operand (wave32): ((lane//16)*8 + slot, lane % 16). */
static void _wmma_gfx12_b_16x16(rocke_ir_builder_t* b,
                                rocke_value_t* lane,
                                int slot,
                                rocke_value_t** out0,
                                rocke_value_t** out1)
{
    rocke_value_t *c16, *col, *k_half, *k;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    col = rocke_b_mod(b, lane, c16);
    k_half = rocke_b_div(b, lane, c16);
    /* k = b.add(b.mul(k_half, b.const_i32(8)), b.const_i32(slot)). Pin the mul
     * (with its const 8) to emit before const(slot) to match Python's
     * left-to-right arg evaluation (C call-arg order is unspecified). */
    {
        rocke_value_t* k_mul = rocke_b_mul(b, k_half, rocke_b_const_i32(b, 8));
        k = rocke_b_add(b, k_mul, rocke_b_const_i32(b, slot));
    }
    if(out0)
        *out0 = k;
    if(out1)
        *out1 = col;
}

/* =========================================================================
 * LayoutMap.coord -> rocke_layout_map_coord
 * =========================================================================*/

bool rocke_layout_map_coord(const rocke_layout_map_t* m,
                            rocke_ir_builder_t* b,
                            rocke_value_t* lane,
                            int slot,
                            rocke_value_t** out0,
                            rocke_value_t** out1)
{
    if(out0)
        *out0 = NULL;
    if(out1)
        *out1 = NULL;
    if(m == NULL || m->fn == NULL)
    {
        return false;
    }
    /* Python LayoutMap.coord: ValueError if not (0 <= slot < frag_len). */
    if(!(slot >= 0 && slot < m->frag_len))
    {
        if(b != NULL)
        {
            const char* role_txt = (m->role == ROCKE_MMA_ROLE_SRC0)         ? "src0"
                                   : (m->role == ROCKE_MMA_ROLE_SRC1)       ? "src1"
                                   : (m->role == ROCKE_MMA_ROLE_SRC2)       ? "src2"
                                   : (m->role == ROCKE_MMA_ROLE_SCALE_SRC0) ? "scale_src0"
                                   : (m->role == ROCKE_MMA_ROLE_SCALE_SRC1) ? "scale_src1"
                                                                            : "dst";
            b->status = ROCKE_ERR_VALUE;
            snprintf(b->err,
                     ROCKE_ERR_MSG_CAP,
                     "fragment slot %d out of range [0, %d) for '%s' layout map",
                     slot,
                     m->frag_len,
                     role_txt);
        }
        return false;
    }
    m->fn(b, lane, slot, out0, out1);
    if(b != NULL && b->status != ROCKE_OK)
    {
        return false;
    }
    return true;
}

/* Scale slots describe logical K groups; both half-waves duplicate them. */
static void _wmma_gfx1250_a_scale(rocke_ir_builder_t* b,
                                  rocke_value_t* lane,
                                  int slot,
                                  rocke_value_t** out0,
                                  rocke_value_t** out1)
{
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    rocke_value_t* c16 = rocke_b_const_i32(b, 16);
    rocke_value_t* row = rocke_b_mod(b, lane, c16);
    rocke_value_t* group = rocke_b_const_i32(b, slot);
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = group;
}

static void _wmma_gfx1250_b_scale(rocke_ir_builder_t* b,
                                  rocke_value_t* lane,
                                  int slot,
                                  rocke_value_t** out0,
                                  rocke_value_t** out1)
{
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    rocke_value_t* c16 = rocke_b_const_i32(b, 16);
    rocke_value_t* col = rocke_b_mod(b, lane, c16);
    rocke_value_t* group = rocke_b_const_i32(b, slot);
    if(out0)
        *out0 = group;
    if(out1)
        *out1 = col;
}

/* One f8f6f4 operand's A map from its fragment layout (Python
 * _lane_map_from_fragment_layout): lane l slot s sits at row l % LanesPerGroup
 * and K (l / LanesPerGroup) * Chunk + (s / Chunk) * LaneGroups * Chunk
 * + s % Chunk, the coordinates rocke_matrix_fragment_layout_coord gives for
 * rocke_matrix_operand_layout. */
template <int Chunk, int LaneGroups, int LanesPerGroup>
static void _fragment_layout_a(rocke_ir_builder_t* b,
                               rocke_value_t* lane,
                               int slot,
                               rocke_value_t** out0,
                               rocke_value_t** out1)
{
    rocke_value_t *c_lanes, *index, *k;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c_lanes = rocke_b_const_i32(b, LanesPerGroup);
    index = rocke_b_mod(b, lane, c_lanes);
    /* Pin the mul (with its constant) before the slot's constant: Python
     * evaluates add's arguments left to right. */
    {
        rocke_value_t* k_run
            = rocke_b_mul(b, rocke_b_div(b, lane, c_lanes), rocke_b_const_i32(b, Chunk));
        k = rocke_b_add(
            b, k_run, rocke_b_const_i32(b, (slot / Chunk) * LaneGroups * Chunk + slot % Chunk));
    }
    if(out0)
        *out0 = index;
    if(out1)
        *out1 = k;
}

/* The B map: the A map with the coordinates swapped, (K, column). */
template <int Chunk, int LaneGroups, int LanesPerGroup>
static void _fragment_layout_b(rocke_ir_builder_t* b,
                               rocke_value_t* lane,
                               int slot,
                               rocke_value_t** out0,
                               rocke_value_t** out1)
{
    _fragment_layout_a<Chunk, LaneGroups, LanesPerGroup>(b, lane, slot, out1, out0);
}

/* =========================================================================
 * Per-op_id LayoutMap statics (the precomputed _build_mma_op output)
 * =========================================================================
 *
 * In Python _build_mma_op constructs, for each catalog row, up to three
 * LayoutMap instances from the op_id's _FragInfo (role + frag_len + wave_size +
 * fn). Because the maps depend ONLY on op_id (not on the per-arch row), we define
 * one static LayoutMap triplet per op_id here and point every arch's catalog rows
 * at them. A map is omitted (left NULL) when the _FragInfo has no fn for that
 * role or a zero frag_len (the `_mk(...) is None` case).
 *
 * Naming: lm_<opidkey>_{a,b,c}. Only op_ids with at least one verified map need a
 * struct; the rest carry NULL layout pointers in the catalog directly.
 */

static constexpr rocke_layout_map_t lm_wmma_scale_k32_a
    = {ROCKE_MMA_ROLE_SCALE_SRC0, 4, 32, _wmma_gfx1250_a_scale};
static constexpr rocke_layout_map_t lm_wmma_scale_k32_b
    = {ROCKE_MMA_ROLE_SCALE_SRC1, 4, 32, _wmma_gfx1250_b_scale};
static constexpr rocke_layout_map_t lm_wmma_scale_k16_a
    = {ROCKE_MMA_ROLE_SCALE_SRC0, 8, 32, _wmma_gfx1250_a_scale};
static constexpr rocke_layout_map_t lm_wmma_scale_k16_b
    = {ROCKE_MMA_ROLE_SCALE_SRC1, 8, 32, _wmma_gfx1250_b_scale};

/* gfx1250 f8f6f4 16x16x128 operands: 64 values per lane over two groups of 16
 * lanes, in K runs of 16 (8-bit formats) or 32 (6-bit and 4-bit formats). */
static constexpr rocke_layout_map_t lm_wmma_gfx1250_f8f6f4_run16_a
    = {ROCKE_MMA_ROLE_SRC0, 64, 32, _fragment_layout_a<16, 2, 16>};
static constexpr rocke_layout_map_t lm_wmma_gfx1250_f8f6f4_run16_b
    = {ROCKE_MMA_ROLE_SRC1, 64, 32, _fragment_layout_b<16, 2, 16>};
static constexpr rocke_layout_map_t lm_wmma_gfx1250_f8f6f4_run32_a
    = {ROCKE_MMA_ROLE_SRC0, 64, 32, _fragment_layout_a<32, 2, 16>};
static constexpr rocke_layout_map_t lm_wmma_gfx1250_f8f6f4_run32_b
    = {ROCKE_MMA_ROLE_SRC1, 64, 32, _fragment_layout_b<32, 2, 16>};

/* --- Dense MFMA A and B operand maps by (rows, K per lane): one formula,
 * _mfma_operand_a / _mfma_operand_b (Python _mfma_operand_map), for every
 * f16, bf16, xf32, fp8, bf8 and i8 atom. The f32 and f64 atoms, one element per
 * lane, use lm_mfma_16x16x4_a/_b and lm_mfma_32x32x2_f32_a/_b below. --- */
#define ROCKE_ATI_MFMA_OPERAND_MAPS(rows, k_per_lane)                               \
    static const rocke_layout_map_t lm_mfma_operand_##rows##_##k_per_lane##_a       \
        = {ROCKE_MMA_ROLE_SRC0, k_per_lane, 64, _mfma_operand_a<rows, k_per_lane>}; \
    static const rocke_layout_map_t lm_mfma_operand_##rows##_##k_per_lane##_b       \
        = {ROCKE_MMA_ROLE_SRC1, k_per_lane, 64, _mfma_operand_b<rows, k_per_lane>};
ROCKE_ATI_MFMA_OPERAND_MAPS(16, 2)
ROCKE_ATI_MFMA_OPERAND_MAPS(32, 2)
ROCKE_ATI_MFMA_OPERAND_MAPS(16, 4)
ROCKE_ATI_MFMA_OPERAND_MAPS(32, 4)
ROCKE_ATI_MFMA_OPERAND_MAPS(16, 8)
ROCKE_ATI_MFMA_OPERAND_MAPS(32, 8)
ROCKE_ATI_MFMA_OPERAND_MAPS(16, 16)
ROCKE_ATI_MFMA_OPERAND_MAPS(32, 16)
#undef ROCKE_ATI_MFMA_OPERAND_MAPS

/* --- 16x16 MFMA accumulators, 4 per lane (f16, bf16, xf32, fp8, bf8, i8) --- */
static constexpr rocke_layout_map_t lm_mfma_16x16x16_src2
    = {ROCKE_MMA_ROLE_SRC2, 4, 64, _mfma_row_col_16x16};
static constexpr rocke_layout_map_t lm_mfma_16x16x16_dst
    = {ROCKE_MMA_ROLE_DST, 4, 64, _mfma_row_col_16x16};
static constexpr rocke_layout_map_t lm_mfma_16x16x32_src2
    = {ROCKE_MMA_ROLE_SRC2, 4, 64, _mfma_row_col_16x16};
static constexpr rocke_layout_map_t lm_mfma_16x16x32_dst
    = {ROCKE_MMA_ROLE_DST, 4, 64, _mfma_row_col_16x16};

/* --- 32x32 MFMA accumulators, 16 per lane (f16, bf16, xf32, fp8, bf8, i8) --- */
static constexpr rocke_layout_map_t lm_mfma_32x32x8_src2
    = {ROCKE_MMA_ROLE_SRC2, 16, 64, _mfma_row_col_32x32};
static constexpr rocke_layout_map_t lm_mfma_32x32x8_dst
    = {ROCKE_MMA_ROLE_DST, 16, 64, _mfma_row_col_32x32};
static constexpr rocke_layout_map_t lm_mfma_32x32x16_src2
    = {ROCKE_MMA_ROLE_SRC2, 16, 64, _mfma_row_col_32x32};
static constexpr rocke_layout_map_t lm_mfma_32x32x16_dst
    = {ROCKE_MMA_ROLE_DST, 16, 64, _mfma_row_col_32x32};

/* --- mfma_f32_16x16x4_f32 (frag 1/1/4, wave64; also the f64 16x16x4 A and B):
 * one element per lane, K = lane / 16 --- */
static constexpr rocke_layout_map_t lm_mfma_16x16x4_a
    = {ROCKE_MMA_ROLE_SRC0, 1, 64, _mfma_a_16x16x4};
static constexpr rocke_layout_map_t lm_mfma_16x16x4_b
    = {ROCKE_MMA_ROLE_SRC1, 1, 64, _mfma_b_16x16x4};
static constexpr rocke_layout_map_t lm_mfma_16x16x4_f32_src2
    = {ROCKE_MMA_ROLE_SRC2, 4, 64, _mfma_row_col_16x16};
static constexpr rocke_layout_map_t lm_mfma_16x16x4_f32_dst
    = {ROCKE_MMA_ROLE_DST, 4, 64, _mfma_row_col_16x16};

/* --- mfma_f32_32x32x2_f32: scalar A/B, 16 accumulator/result slots per lane, wave64 --- */
static constexpr rocke_layout_map_t lm_mfma_32x32x2_f32_a
    = {ROCKE_MMA_ROLE_SRC0, 1, 64, _mfma_a_32x32x2_f32};
static constexpr rocke_layout_map_t lm_mfma_32x32x2_f32_b
    = {ROCKE_MMA_ROLE_SRC1, 1, 64, _mfma_b_32x32x2_f32};
static constexpr rocke_layout_map_t lm_mfma_32x32x2_f32_src2
    = {ROCKE_MMA_ROLE_SRC2, 16, 64, _mfma_row_col_32x32};
static constexpr rocke_layout_map_t lm_mfma_32x32x2_f32_dst
    = {ROCKE_MMA_ROLE_DST, 16, 64, _mfma_row_col_32x32};

/* --- mfma_f64_16x16x4_f64: a/b shared with fp32 16x16x4, own c (frag 1/1/4, wave64) --- */
static constexpr rocke_layout_map_t lm_mfma_16x16x4_f64_src2
    = {ROCKE_MMA_ROLE_SRC2, 4, 64, _mfma_row_col_16x16x4_f64};
static constexpr rocke_layout_map_t lm_mfma_16x16x4_f64_dst
    = {ROCKE_MMA_ROLE_DST, 4, 64, _mfma_row_col_16x16x4_f64};

/* --- mfma_f64_4x4x4_f64: a shared with 16x16x4 (frag 1/1/1, wave64) --- */
static constexpr rocke_layout_map_t lm_mfma_4x4x4_f64_b
    = {ROCKE_MMA_ROLE_SRC1, 1, 64, _mfma_b_4x4x4_f64};
static constexpr rocke_layout_map_t lm_mfma_4x4x4_f64_src2
    = {ROCKE_MMA_ROLE_SRC2, 1, 64, _mfma_row_col_4x4x4_f64};
static constexpr rocke_layout_map_t lm_mfma_4x4x4_f64_dst
    = {ROCKE_MMA_ROLE_DST, 1, 64, _mfma_row_col_4x4x4_f64};

/* --- wmma_f32_16x16x16_{f16,bf16}: a/b/c present (frag 16/16/8, wave32);
 * also the f16 -> f16 and bf16 -> bf16 ops --- */
static constexpr rocke_layout_map_t lm_wmma_16x16x16_a
    = {ROCKE_MMA_ROLE_SRC0, 16, 32, _wmma_a_16x16};
static constexpr rocke_layout_map_t lm_wmma_16x16x16_b
    = {ROCKE_MMA_ROLE_SRC1, 16, 32, _wmma_b_16x16};
static constexpr rocke_layout_map_t lm_wmma_16x16x16_src2
    = {ROCKE_MMA_ROLE_SRC2, 8, 32, _wmma_row_col_16x16};
static constexpr rocke_layout_map_t lm_wmma_16x16x16_dst
    = {ROCKE_MMA_ROLE_DST, 8, 32, _wmma_row_col_16x16};

/* --- wmma_i32_16x16x16_iu8: a/b/c present (frag 4/4/8, wave32) --- */
static constexpr rocke_layout_map_t lm_wmma_iu8_a = {ROCKE_MMA_ROLE_SRC0, 4, 32, _wmma_a_16x16_iu8};
static constexpr rocke_layout_map_t lm_wmma_iu8_b = {ROCKE_MMA_ROLE_SRC1, 4, 32, _wmma_b_16x16_iu8};
static constexpr rocke_layout_map_t lm_wmma_iu8_src2
    = {ROCKE_MMA_ROLE_SRC2, 8, 32, _wmma_row_col_16x16};
static constexpr rocke_layout_map_t lm_wmma_iu8_dst
    = {ROCKE_MMA_ROLE_DST, 8, 32, _wmma_row_col_16x16};

/* --- wmma_i32_16x16x16_iu4: a/b/c present (frag 2/2/8, wave32) --- */
static constexpr rocke_layout_map_t lm_wmma_iu4_a = {ROCKE_MMA_ROLE_SRC0, 2, 32, _wmma_a_16x16_iu4};
static constexpr rocke_layout_map_t lm_wmma_iu4_b = {ROCKE_MMA_ROLE_SRC1, 2, 32, _wmma_b_16x16_iu4};
static constexpr rocke_layout_map_t lm_wmma_iu4_src2
    = {ROCKE_MMA_ROLE_SRC2, 8, 32, _wmma_row_col_16x16};
static constexpr rocke_layout_map_t lm_wmma_iu4_dst
    = {ROCKE_MMA_ROLE_DST, 8, 32, _wmma_row_col_16x16};

/* --- wmma_gfx12_*_16x16x16_*: a/b/c present (frag 8/8/8, wave32); every gfx12
 * WMMA 16x16x16 shares these maps (Python target.py) --- */
static constexpr rocke_layout_map_t lm_wmma_gfx12_a
    = {ROCKE_MMA_ROLE_SRC0, 8, 32, _wmma_gfx12_a_16x16};
static constexpr rocke_layout_map_t lm_wmma_gfx12_b
    = {ROCKE_MMA_ROLE_SRC1, 8, 32, _wmma_gfx12_b_16x16};
static constexpr rocke_layout_map_t lm_wmma_gfx12_src2
    = {ROCKE_MMA_ROLE_SRC2, 8, 32, _wmma_gfx12_row_col_16x16};
static constexpr rocke_layout_map_t lm_wmma_gfx12_dst
    = {ROCKE_MMA_ROLE_DST, 8, 32, _wmma_gfx12_row_col_16x16};

/* The gfx1250 WMMA 16x16x4 fp32 A and B maps are CK-sourced (wmma_gfx12.hpp
 * parameters); not validated on hardware. Lane l holds row l % 16 of A (column
 * l % 16 of B) and the two K values 2 * (l / 16) + slot, so lanes 0-15 carry K
 * 0..1 and lanes 16-31 carry K 2..3. Mirror _wmma_gfx1250_{a,b}_16x16x4_f32 in
 * target.py. */
static void _wmma_gfx1250_a_16x16x4_f32(rocke_ir_builder_t* b,
                                        rocke_value_t* lane,
                                        int slot,
                                        rocke_value_t** out0,
                                        rocke_value_t** out1)
{
    rocke_value_t *c2, *c16, *row, *k;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c2 = rocke_b_const_i32(b, 2);
    c16 = rocke_b_const_i32(b, 16);
    row = rocke_b_mod(b, lane, c16);
    k = rocke_b_add(b, rocke_b_mul(b, rocke_b_div(b, lane, c16), c2), rocke_b_const_i32(b, slot));
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = k;
}

/* gfx1250 WMMA 16x16x4 fp32 B operand (wave32): col = lane % 16, K = 2 * (lane / 16) + slot. */
static void _wmma_gfx1250_b_16x16x4_f32(rocke_ir_builder_t* b,
                                        rocke_value_t* lane,
                                        int slot,
                                        rocke_value_t** out0,
                                        rocke_value_t** out1)
{
    rocke_value_t *c2, *c16, *col, *k;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c2 = rocke_b_const_i32(b, 2);
    c16 = rocke_b_const_i32(b, 16);
    col = rocke_b_mod(b, lane, c16);
    k = rocke_b_add(b, rocke_b_mul(b, rocke_b_div(b, lane, c16), c2), rocke_b_const_i32(b, slot));
    if(out0)
        *out0 = k;
    if(out1)
        *out1 = col;
}

/* --- wmma_gfx1250_f32_16x16x4_f32: a/b/c present (frag 2/2/8, wave32) --- */
static constexpr rocke_layout_map_t lm_wmma_gfx1250_f32_a
    = {ROCKE_MMA_ROLE_SRC0, 2, 32, _wmma_gfx1250_a_16x16x4_f32};
static constexpr rocke_layout_map_t lm_wmma_gfx1250_f32_b
    = {ROCKE_MMA_ROLE_SRC1, 2, 32, _wmma_gfx1250_b_16x16x4_f32};

/* gfx1250 WMMA 16x16x32 A operand (wave32): row = lane % 16,
 * k = (lane / 16) * 16 + slot  (slot in 0..15, a_frag_len=16).
 * Mirrors _wmma_gfx1250_a_16x16x32 in target.py. */
static void _wmma_gfx1250_a_16x16x32(rocke_ir_builder_t* b,
                                     rocke_value_t* lane,
                                     int slot,
                                     rocke_value_t** out0,
                                     rocke_value_t** out1)
{
    rocke_value_t *c16, *row, *k_half, *k;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    row = rocke_b_mod(b, lane, c16);
    k_half = rocke_b_div(b, lane, c16);
    {
        rocke_value_t* k_mul = rocke_b_mul(b, k_half, rocke_b_const_i32(b, 16));
        k = rocke_b_add(b, k_mul, rocke_b_const_i32(b, slot));
    }
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = k;
}

/* gfx1250 WMMA 16x16x32 B operand (wave32): k = (lane / 16) * 16 + slot,
 * col = lane % 16  (slot in 0..15, b_frag_len=16).
 * Mirrors _wmma_gfx1250_b_16x16x32 in target.py. */
static void _wmma_gfx1250_b_16x16x32(rocke_ir_builder_t* b,
                                     rocke_value_t* lane,
                                     int slot,
                                     rocke_value_t** out0,
                                     rocke_value_t** out1)
{
    rocke_value_t *c16, *col, *k_half, *k;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    col = rocke_b_mod(b, lane, c16);
    k_half = rocke_b_div(b, lane, c16);
    {
        rocke_value_t* k_mul = rocke_b_mul(b, k_half, rocke_b_const_i32(b, 16));
        k = rocke_b_add(b, k_mul, rocke_b_const_i32(b, slot));
    }
    if(out0)
        *out0 = k;
    if(out1)
        *out1 = col;
}

/* --- wmma_gfx1250_f32_16x16x32_{f16,bf16}: a/b/c present (frag 16/16/8, wave32) --- */
static constexpr rocke_layout_map_t lm_wmma_gfx1250_32_a
    = {ROCKE_MMA_ROLE_SRC0, 16, 32, _wmma_gfx1250_a_16x16x32};
static constexpr rocke_layout_map_t lm_wmma_gfx1250_32_b
    = {ROCKE_MMA_ROLE_SRC1, 16, 32, _wmma_gfx1250_b_16x16x32};

/* gfx1250 WMMA 16x16x64 fp8/bf8 A operand (wave32): row = lane % 16,
 * k = (lane / 16) * 32 + slot * 4  (slot in 0..7, a_frag_len=8).
 * Unlike the K=32 maps, slot indexes a dword of the <8 x i32> carrier rather
 * than an element: slot i is the dword holding K .. K+3, so an 8-slot walk
 * spans 32 K-elements. Mirrors _wmma_gfx1250_a_16x16x64_f8 in target.py. */
static void _wmma_gfx1250_a_16x16x64_f8(rocke_ir_builder_t* b,
                                        rocke_value_t* lane,
                                        int slot,
                                        rocke_value_t** out0,
                                        rocke_value_t** out1)
{
    rocke_value_t *c16, *row, *k_half, *k;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    row = rocke_b_mod(b, lane, c16);
    k_half = rocke_b_div(b, lane, c16);
    {
        rocke_value_t* k_mul = rocke_b_mul(b, k_half, rocke_b_const_i32(b, 32));
        k = rocke_b_add(b, k_mul, rocke_b_const_i32(b, slot * 4));
    }
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = k;
}

/* gfx1250 WMMA 16x16x64 fp8/bf8 B operand (wave32): k = (lane / 16) * 32 +
 * slot * 4, col = lane % 16  (slot in 0..7, b_frag_len=8). Slot is a dword of
 * the <8 x i32> carrier, as for A above.
 * Mirrors _wmma_gfx1250_b_16x16x64_f8 in target.py. */
static void _wmma_gfx1250_b_16x16x64_f8(rocke_ir_builder_t* b,
                                        rocke_value_t* lane,
                                        int slot,
                                        rocke_value_t** out0,
                                        rocke_value_t** out1)
{
    rocke_value_t *c16, *col, *k_half, *k;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    col = rocke_b_mod(b, lane, c16);
    k_half = rocke_b_div(b, lane, c16);
    {
        rocke_value_t* k_mul = rocke_b_mul(b, k_half, rocke_b_const_i32(b, 32));
        k = rocke_b_add(b, k_mul, rocke_b_const_i32(b, slot * 4));
    }
    if(out0)
        *out0 = k;
    if(out1)
        *out1 = col;
}

/* --- wmma_gfx1250_f32_16x16x64_{fp8,bf8}_{fp8,bf8}: frag 8/8/8, wave32 --- */
static const rocke_layout_map_t lm_wmma_gfx1250_64_f8_a
    = {ROCKE_MMA_ROLE_SRC0, 8, 32, _wmma_gfx1250_a_16x16x64_f8};
static const rocke_layout_map_t lm_wmma_gfx1250_64_f8_b
    = {ROCKE_MMA_ROLE_SRC1, 8, 32, _wmma_gfx1250_b_16x16x64_f8};

/* gfx1250 WMMA 16x16x128 8-bit A operand (wave32): row = lane % 16,
 * k = (lane / 16) * 64 + slot * 4  (slot in 0..15, a_frag_len=16).
 * Same lane math as the K=64 fp8 map with the per-lane K span doubled from 32
 * bytes to 64, carried as <16 x i32>. The K order is the GEMM's: A and B share
 * it, which is all a dot product needs; not for mixed formats or block scales.
 * Mirrors _wmma_gfx1250_a_16x16x128_f8 in target.py. */
static void _wmma_gfx1250_a_16x16x128_f8(rocke_ir_builder_t* b,
                                         rocke_value_t* lane,
                                         int slot,
                                         rocke_value_t** out0,
                                         rocke_value_t** out1)
{
    rocke_value_t *c16, *row, *k_half, *k;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    row = rocke_b_mod(b, lane, c16);
    k_half = rocke_b_div(b, lane, c16);
    {
        rocke_value_t* k_mul = rocke_b_mul(b, k_half, rocke_b_const_i32(b, 64));
        k = rocke_b_add(b, k_mul, rocke_b_const_i32(b, slot * 4));
    }
    if(out0)
        *out0 = row;
    if(out1)
        *out1 = k;
}

/* gfx1250 WMMA 16x16x128 8-bit B operand (wave32): k = (lane / 16) * 64 +
 * slot * 4, col = lane % 16  (slot in 0..15, b_frag_len=16).
 * Mirrors _wmma_gfx1250_b_16x16x128_f8 in target.py. */
static void _wmma_gfx1250_b_16x16x128_f8(rocke_ir_builder_t* b,
                                         rocke_value_t* lane,
                                         int slot,
                                         rocke_value_t** out0,
                                         rocke_value_t** out1)
{
    rocke_value_t *c16, *col, *k_half, *k;
    ROCKE_ATI_COORD_GUARD(b, out0, out1);
    c16 = rocke_b_const_i32(b, 16);
    col = rocke_b_mod(b, lane, c16);
    k_half = rocke_b_div(b, lane, c16);
    {
        rocke_value_t* k_mul = rocke_b_mul(b, k_half, rocke_b_const_i32(b, 64));
        k = rocke_b_add(b, k_mul, rocke_b_const_i32(b, slot * 4));
    }
    if(out0)
        *out0 = k;
    if(out1)
        *out1 = col;
}

/* --- wmma_gfx1250_f32_16x16x128_fp8_fp8: frag 16/16/8 in dword slots, wave32 --- */
static const rocke_layout_map_t lm_wmma_gfx1250_128_f8_a
    = {ROCKE_MMA_ROLE_SRC0, 16, 32, _wmma_gfx1250_a_16x16x128_f8};
static const rocke_layout_map_t lm_wmma_gfx1250_128_f8_b
    = {ROCKE_MMA_ROLE_SRC1, 16, 32, _wmma_gfx1250_b_16x16x128_f8};

/* =========================================================================
 * op_id -> accumulator-input and result fragment lengths, mirroring the
 * source2 and dst projections of target.py::_MMA_FRAGMENT_INFO.
 * =========================================================================
 *
 * This is the arch SSOT that rocke.core.ir.IRBuilder.mma (rocke_b_mma) consults
 * to size a tile.mma result vector from a bare op_id string; the ir bucket keeps
 * no private copy. It mirrors _MMA_FRAGMENT_INFO's dst_frag_len column exactly.
 * Unscaled atoms are listed here; scaled gfx1250 atoms are resolved from the
 * generated catalog below, avoiding a second copy of their IDs.
 *
 * `ati` = arch-target internal (see arch_target_internal.h): the naming prefix
 * reserved for storage private to this arch-target port, kept out of the public
 * rocke_ / rocke_arch_ namespace. This table is file-local static (only the
 * rocke_arch_mma_dst_frag_len lookup below reads it), so it is not extern'd in the
 * internal header like the cross-bucket rocke_ati_ symbols are. It holds
 * physical atoms only: an emulated atom's logical op_id has no row and resolves
 * through the physical atom it expands into.
 *
 * NOTE (drift): this is still a hand-maintained mirror of the Python
 * _MMA_FRAGMENT_INFO dst_frag_len column, not generated from it.
 * TODO: codegen this table from the Python SSOT (_MMA_FRAGMENT_INFO) at build
 * time so the two engines share a single source of truth. Until then there is
 * no direct mirror-agreement test; each side's frag lengths are pinned
 * independently -- C via tests/core/mma_frag_ssot.cpp (rocke_b_mma) and Python
 * via tests/core/test_mma_frag_tables.py (_MMA_FRAGMENT_INFO) -- and the
 * byte-identity gate (tools/check_byte_identity.py) catches any cross-engine
 * dst_frag_len drift, since a wrong length changes the emitted tile.mma result
 * vector width.
 */
typedef struct rocke_ati_mma_frag_row
{
    const char* op_id;
    int src2_frag_len;
    int dst_frag_len;

    constexpr rocke_ati_mma_frag_row(const char* id, int src2, int dst)
        : op_id(id)
        , src2_frag_len(src2)
        , dst_frag_len(dst)
    {
    }

    /* Current physical rows share a width; the representation does not require it. */
    constexpr rocke_ati_mma_frag_row(const char* id, int shared_width)
        : rocke_ati_mma_frag_row(id, shared_width, shared_width)
    {
    }
} rocke_ati_mma_frag_row_t;

/* Layout guard for the rocke_arch_mma_dst_frag_len lookup below, which derives its
 * row count from sizeof(table)/sizeof(row). That division is exact for any
 * element size, so padding of rocke_ati_mma_frag_row_t cannot desync the count.
 * These asserts
 * pin the field order so a future reorder/resize is caught at compile time. */
static_assert(offsetof(rocke_ati_mma_frag_row_t, op_id) == 0,
              "op_id must be the first field of rocke_ati_mma_frag_row_t");
static_assert(offsetof(rocke_ati_mma_frag_row_t, src2_frag_len) == sizeof(const char*),
              "src2_frag_len must immediately follow op_id");
static_assert(offsetof(rocke_ati_mma_frag_row_t, dst_frag_len) == sizeof(const char*) + sizeof(int),
              "dst_frag_len must immediately follow src2_frag_len");

static const rocke_ati_mma_frag_row_t rocke_ati_mma_frag[] = {
    {"mfma_f32_32x32x4_xf32", 16},
    {"mfma_f32_16x16x8_xf32", 4},
    /* --- MFMA fp32 (wave64) --- */
    {"mfma_f32_16x16x4_f32", 4},
    {"mfma_f32_32x32x2_f32", 16},
    /* --- MFMA fp64 (wave64) --- */
    {"mfma_f64_16x16x4_f64", 4},
    {"mfma_f64_4x4x4_f64", 1},
    /* --- MFMA f16 (wave64) --- */
    {"mfma_f32_16x16x16_f16", 4},
    {"mfma_f32_16x16x32_f16", 4},
    {"mfma_f32_32x32x8_f16", 16},
    {"mfma_f32_32x32x16_f16", 16},
    {"mfma_f32_4x4x4_f16", 4},
    {"mfma_f32_4x4x4_bf16", 4},
    /* --- MFMA bf16 (wave64) --- */
    {"mfma_f32_16x16x16_bf16", 4},
    {"mfma_f32_16x16x32_bf16", 4},
    {"mfma_f32_32x32x8_bf16", 16},
    {"mfma_f32_32x32x16_bf16", 16},
    /* --- MFMA fp8 / bf8 (wave64) --- */
    {"mfma_f32_16x16x32_fp8", 4},
    {"mfma_f32_16x16x32_bf8", 4},
    {"mfma_f32_32x32x16_fp8", 16},
    {"mfma_f32_32x32x16_bf8", 16},
    /* --- MFMA mixed fp8 x bf8 (wave64) --- */
    {"mfma_f32_16x16x32_fp8_bf8", 4},
    {"mfma_f32_16x16x32_bf8_fp8", 4},
    {"mfma_f32_32x32x16_fp8_bf8", 16},
    {"mfma_f32_32x32x16_bf8_fp8", 16},
    /* --- MFMA bf16 without the _1k suffix (wave64) --- */
    {"mfma_f32_16x16x8_bf16", 4},
    {"mfma_f32_32x32x4_bf16", 16},
    /* --- MFMA i8 -> i32 (wave64) --- */
    {"mfma_i32_16x16x16_i8", 4},
    {"mfma_i32_32x32x8_i8", 16},
    {"mfma_i32_16x16x32_i8", 4},
    {"mfma_i32_32x32x16_i8", 16},
    {"mfma_i32_16x16x64_i8", 4},
    {"mfma_i32_32x32x32_i8", 16},
    /* --- MFMA MX (wave64), frag lengths only --- */
    {"mfma_f32_16x16x128_fp8", 4},
    {"mfma_f32_16x16x128_fp4fp6fp8", 4},
    {"mfma_scale_f32_16x16x128_f8f6f4", 4},
    /* --- WMMA f16 / bf16 (wave32, RDNA) --- */
    {"wmma_f32_16x16x16_f16", 8},
    {"wmma_f32_16x16x16_bf16", 8},
    /* --- WMMA f16 -> f16, bf16 -> bf16 (wave32, RDNA3/3.5): eight logical
     * results --- */
    {"wmma_f16_16x16x16_f16", 8},
    {"wmma_bf16_16x16x16_bf16", 8},
    /* --- WMMA iu8 / iu4 (wave32, RDNA3/3.5), every signedness --- */
    {"wmma_i32_16x16x16_iu8", 8},
    {"wmma_i32_16x16x16_iu8_u8_i8", 8},
    {"wmma_i32_16x16x16_iu8_i8_u8", 8},
    {"wmma_i32_16x16x16_iu8_u8_u8", 8},
    {"wmma_i32_16x16x16_iu4", 8},
    {"wmma_i32_16x16x16_iu4_u4_i4", 8},
    {"wmma_i32_16x16x16_iu4_i4_u4", 8},
    {"wmma_i32_16x16x16_iu4_u4_u4", 8},
    /* --- WMMA f16 / bf16 (wave32, RDNA4 / gfx12) --- */
    {"wmma_gfx12_f32_16x16x16_f16", 8},
    {"wmma_gfx12_f32_16x16x16_bf16", 8},
    /* --- WMMA fp8 / bf8 -> f32, i8 -> i32, f16 -> f16, bf16 -> bf16 (gfx12) --- */
    {"wmma_gfx12_f32_16x16x16_fp8_fp8", 8},
    {"wmma_gfx12_f32_16x16x16_fp8_bf8", 8},
    {"wmma_gfx12_f32_16x16x16_bf8_fp8", 8},
    {"wmma_gfx12_f32_16x16x16_bf8_bf8", 8},
    {"wmma_gfx12_i32_16x16x16_iu8", 8},
    {"wmma_gfx12_i32_16x16x16_iu8_u8_i8", 8},
    {"wmma_gfx12_i32_16x16x16_iu8_i8_u8", 8},
    {"wmma_gfx12_i32_16x16x16_iu8_u8_u8", 8},
    /* --- WMMA i4 -> i32 (wave32, gfx12), every signedness --- */
    {"wmma_gfx12_i32_16x16x16_iu4", 8},
    {"wmma_gfx12_i32_16x16x16_iu4_u4_i4", 8},
    {"wmma_gfx12_i32_16x16x16_iu4_i4_u4", 8},
    {"wmma_gfx12_i32_16x16x16_iu4_u4_u4", 8},
    {"wmma_gfx12_i32_16x16x32_iu4", 8},
    {"wmma_gfx12_i32_16x16x32_iu4_u4_i4", 8},
    {"wmma_gfx12_i32_16x16x32_iu4_i4_u4", 8},
    {"wmma_gfx12_i32_16x16x32_iu4_u4_u4", 8},
    {"wmma_gfx12_f16_16x16x16_f16", 8},
    {"wmma_gfx12_bf16_16x16x16_bf16", 8},
    /* --- WMMA fp32 / f16 / bf16 / fp8 / bf8 (wave32, gfx1250 CDNA) --- */
    {"wmma_gfx1250_f32_16x16x4_f32", 8},
    {"wmma_gfx1250_f32_16x16x32_f16", 8},
    {"wmma_gfx1250_f32_16x16x32_bf16", 8},
    /* bf16 x bf16 with an fp32 accumulator: eight bf16 results */
    {"wmma_gfx1250_bf16f32_16x16x32_bf16", 8},
    {"wmma_gfx1250_f32_16x16x64_fp8_fp8", 8},
    {"wmma_gfx1250_f32_16x16x64_fp8_bf8", 8},
    {"wmma_gfx1250_f32_16x16x64_bf8_fp8", 8},
    {"wmma_gfx1250_f32_16x16x64_bf8_bf8", 8},
    /* 16-bit results, fp8 / bf8 -> f16 and i8 -> i32: eight results */
    {"wmma_gfx1250_f16_16x16x32_f16", 8},
    {"wmma_gfx1250_bf16_16x16x32_bf16", 8},
    {"wmma_gfx1250_f16_16x16x64_fp8_fp8", 8},
    {"wmma_gfx1250_f16_16x16x64_fp8_bf8", 8},
    {"wmma_gfx1250_f16_16x16x64_bf8_fp8", 8},
    {"wmma_gfx1250_f16_16x16x64_bf8_bf8", 8},
    {"wmma_gfx1250_f16_16x16x128_fp8_fp8", 8},
    {"wmma_gfx1250_f16_16x16x128_fp8_bf8", 8},
    {"wmma_gfx1250_f16_16x16x128_bf8_fp8", 8},
    {"wmma_gfx1250_f16_16x16x128_bf8_bf8", 8},
    {"wmma_gfx1250_i32_16x16x64_iu8", 8},
    {"wmma_gfx1250_i32_16x16x64_iu8_u8_i8", 8},
    {"wmma_gfx1250_i32_16x16x64_iu8_i8_u8", 8},
    {"wmma_gfx1250_i32_16x16x64_iu8_u8_u8", 8},
};

/* The frag-table row registered for op_id itself, or NULL. */
static const rocke_ati_mma_frag_row_t* rocke_ati_mma_frag_row_for(const char* op_id)
{
    size_t i;
    for(i = 0; i < sizeof(rocke_ati_mma_frag) / sizeof(rocke_ati_mma_frag[0]); ++i)
    {
        if(strcmp(rocke_ati_mma_frag[i].op_id, op_id) == 0)
        {
            return &rocke_ati_mma_frag[i];
        }
    }
    return NULL;
}

/* =========================================================================
 * Per-arch rocke_mma_op_t[] catalogs (the embedded arch_specs.json mma rows,
 * enriched with frag lengths + layout-map pointers, mirroring _build_mma_op).
 * =========================================================================
 *
 * Frag lengths come from _MMA_FRAGMENT_INFO[op_id]; op_ids absent from that
 * table carry (0,0,0,64) and NULL maps. dtype fields hold the normalised
 * (canonical) catalog keys from rocke_normalize_dtype, exactly as
 * normalize_dtype(o["a"/"b"/"c"]) would produce.
 *
 * Rows name source descriptors and the independent result explicitly.
 */

/* A batched MFMA 4x4x4 row (16 independent 4 x 4 x 4 blocks) without lane maps,
 * as _MMA_FRAGMENT_INFO gives it no maps: four `ab` values of A and of B and
 * four fp32 accumulator / result values per lane, wave64. */
static constexpr rocke_mma_op_t mfma_4x4x4_row(const char* ab, const char* op_id)
{
    return rocke_mma_op_t{.family = "mma",
                          .srcs = {{.dtype = ab,
                                    .frag_len = 4,
                                    .layout = NULL,
                                    .scale_dtype = NULL,
                                    .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                    .scale_frag_len = 0,
                                    .scale_layout = NULL},
                                   {.dtype = ab,
                                    .frag_len = 4,
                                    .layout = NULL,
                                    .scale_dtype = NULL,
                                    .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                    .scale_frag_len = 0,
                                    .scale_layout = NULL},
                                   {.dtype = "fp32",
                                    .frag_len = 4,
                                    .layout = NULL,
                                    .scale_dtype = NULL,
                                    .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                    .scale_frag_len = 0,
                                    .scale_layout = NULL}},
                          .dst = {.dtype = "fp32", .frag_len = 4, .layout = NULL},
                          .m = 4,
                          .n = 4,
                          .k = 4,
                          .op_id = op_id,
                          .wave_size = 64,
                          .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
                          .emulation_physical_op_id = NULL};
}

/* The batched MFMA f64 4x4x4 row (four independent 4 x 4 x 4 blocks stacked
 * along rows): one fp64 value of A, of B and of the accumulator / result per
 * lane, wave64. Every target that lists the atom shares these lane maps. */
static constexpr rocke_mma_op_t mfma_f64_4x4x4_row()
{
    return rocke_mma_op_t{.family = "mma",
                          .srcs = {{.dtype = "fp64",
                                    .frag_len = 1,
                                    .layout = &lm_mfma_16x16x4_a,
                                    .scale_dtype = NULL,
                                    .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                    .scale_frag_len = 0,
                                    .scale_layout = NULL},
                                   {.dtype = "fp64",
                                    .frag_len = 1,
                                    .layout = &lm_mfma_4x4x4_f64_b,
                                    .scale_dtype = NULL,
                                    .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                    .scale_frag_len = 0,
                                    .scale_layout = NULL},
                                   {.dtype = "fp64",
                                    .frag_len = 1,
                                    .layout = &lm_mfma_4x4x4_f64_src2,
                                    .scale_dtype = NULL,
                                    .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                    .scale_frag_len = 0,
                                    .scale_layout = NULL}},
                          .dst = {.dtype = "fp64", .frag_len = 1, .layout = &lm_mfma_4x4x4_f64_dst},
                          .m = 4,
                          .n = 4,
                          .k = 4,
                          .op_id = "mfma_f64_4x4x4_f64",
                          .wave_size = 64,
                          .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
                          .emulation_physical_op_id = NULL};
}

/* ----------------------------- gfx908 (CDNA1) ---------------------------- */
/* wave64, 64 KB LDS, no async_lds, no fp8/bf8, f64 or _1k bf16 MFMA; separate
 * 256-entry VGPR and AGPR files. f32, f16, i8 and (without the _1k suffix)
 * bf16 MFMA. */
static const rocke_mma_op_t k_mma_gfx908[] = {
    {.family = "mma",
     .srcs = {{.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x4_f32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x4_f32_dst},
     .m = 16,
     .n = 16,
     .k = 4,
     .op_id = "mfma_f32_16x16x4_f32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_32x32x2_f32_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_32x32x2_f32_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x2_f32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x2_f32_dst},
     .m = 32,
     .n = 32,
     .k = 2,
     .op_id = "mfma_f32_32x32x2_f32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "mfma_f32_16x16x16_f16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 8,
     .op_id = "mfma_f32_32x32x8_f16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "i8",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i8",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "i32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "mfma_i32_16x16x16_i8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "i8",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i8",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "i32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 8,
     .op_id = "mfma_i32_32x32x8_i8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 2,
               .layout = &lm_mfma_operand_16_2_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 2,
               .layout = &lm_mfma_operand_16_2_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 8,
     .op_id = "mfma_f32_16x16x8_bf16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 2,
               .layout = &lm_mfma_operand_32_2_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 2,
               .layout = &lm_mfma_operand_32_2_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 4,
     .op_id = "mfma_f32_32x32x4_bf16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    mfma_4x4x4_row("fp16", "mfma_f32_4x4x4_f16"),
};

/* ----------------------------- gfx90a (CDNA2) ---------------------------- */
/* gfx90a: wave64, 64 KB LDS, no async_lds, no fp8/bf8 native MFMA.
 * bf16 32x32x8 is hardware-supported (same MFMA atom dimensions as fp16 32x32x8;
 * bf16 arrived in CDNA2 with the same layout maps as fp16 for those shapes). */
static const rocke_mma_op_t k_mma_gfx90a[] = {
    {.family = "mma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "mfma_f32_16x16x16_f16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 8,
     .op_id = "mfma_f32_32x32x8_f16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "mfma_f32_16x16x16_bf16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 8,
     .op_id = "mfma_f32_32x32x8_bf16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    /* bf16 without the _1k suffix: two bf16 values of A and of B per lane. */
    {.family = "mma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 2,
               .layout = &lm_mfma_operand_16_2_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 2,
               .layout = &lm_mfma_operand_16_2_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 8,
     .op_id = "mfma_f32_16x16x8_bf16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 2,
               .layout = &lm_mfma_operand_32_2_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 2,
               .layout = &lm_mfma_operand_32_2_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 4,
     .op_id = "mfma_f32_32x32x4_bf16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x4_f32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x4_f32_dst},
     .m = 16,
     .n = 16,
     .k = 4,
     .op_id = "mfma_f32_16x16x4_f32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_32x32x2_f32_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_32x32x2_f32_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x2_f32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x2_f32_dst},
     .m = 32,
     .n = 32,
     .k = 2,
     .op_id = "mfma_f32_32x32x2_f32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "i8",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i8",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "i32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "mfma_i32_16x16x16_i8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "i8",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i8",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "i32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 8,
     .op_id = "mfma_i32_32x32x8_i8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp64",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp64",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp64",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x4_f64_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp64", .frag_len = 4, .layout = &lm_mfma_16x16x4_f64_dst},
     .m = 16,
     .n = 16,
     .k = 4,
     .op_id = "mfma_f64_16x16x4_f64",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    mfma_f64_4x4x4_row(),
    mfma_4x4x4_row("fp16", "mfma_f32_4x4x4_f16"),
    mfma_4x4x4_row("bf16", "mfma_f32_4x4x4_bf16"),
};

/* ----------------------------- gfx942 (CDNA) ----------------------------- */
static const rocke_mma_op_t k_mma_gfx942[] = {
    {.family = "mma",
     .srcs = {{.dtype = "tf32",
               .frag_len = 2,
               .layout = &lm_mfma_operand_16_2_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "tf32",
               .frag_len = 2,
               .layout = &lm_mfma_operand_16_2_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x4_f32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x4_f32_dst},
     .m = 16,
     .n = 16,
     .k = 8,
     .op_id = "mfma_f32_16x16x8_xf32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "tf32",
               .frag_len = 2,
               .layout = &lm_mfma_operand_32_2_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "tf32",
               .frag_len = 2,
               .layout = &lm_mfma_operand_32_2_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x2_f32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x2_f32_dst},
     .m = 32,
     .n = 32,
     .k = 4,
     .op_id = "mfma_f32_32x32x4_xf32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},

    {.family = "mma",
     .srcs = {{.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x4_f32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x4_f32_dst},
     .m = 16,
     .n = 16,
     .k = 4,
     .op_id = "mfma_f32_16x16x4_f32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_32x32x2_f32_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_32x32x2_f32_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x2_f32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x2_f32_dst},
     .m = 32,
     .n = 32,
     .k = 2,
     .op_id = "mfma_f32_32x32x2_f32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp64",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp64",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp64",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x4_f64_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp64", .frag_len = 4, .layout = &lm_mfma_16x16x4_f64_dst},
     .m = 16,
     .n = 16,
     .k = 4,
     .op_id = "mfma_f64_16x16x4_f64",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    mfma_f64_4x4x4_row(),
    {.family = "mma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "mfma_f32_16x16x16_f16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 8,
     .op_id = "mfma_f32_32x32x8_f16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "mfma_f32_16x16x16_bf16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 8,
     .op_id = "mfma_f32_32x32x8_bf16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x32_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_f32_16x16x32_fp8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x16_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_f32_32x32x16_fp8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x32_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_f32_16x16x32_bf8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x16_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_f32_32x32x16_bf8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "i8",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i8",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "i32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_i32_16x16x32_i8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "i8",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i8",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "i32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_i32_32x32x16_i8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_f32_16x16x32_fp8_bf8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_f32_16x16x32_bf8_fp8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_f32_32x32x16_fp8_bf8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_f32_32x32x16_bf8_fp8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    mfma_4x4x4_row("fp16", "mfma_f32_4x4x4_f16"),
    mfma_4x4x4_row("bf16", "mfma_f32_4x4x4_bf16"),
};

/* ----------------------------- gfx950 (CDNA) ----------------------------- */
static void mfma_scaled_a(
    rocke_ir_builder_t* b, rocke_value_t* lane, int slot, rocke_value_t** row, rocke_value_t** k)
{
    *row = rocke_b_mod(b, lane, rocke_b_const_i32(b, 32));
    *k = rocke_b_add(
        b,
        rocke_b_mul(b, rocke_b_div(b, lane, rocke_b_const_i32(b, 32)), rocke_b_const_i32(b, 32)),
        rocke_b_const_i32(b, slot));
}
static void mfma_scaled_f8_a(
    rocke_ir_builder_t* b, rocke_value_t* lane, int slot, rocke_value_t** row, rocke_value_t** k)
{
    *row = rocke_b_mod(b, lane, rocke_b_const_i32(b, 32));
    *k = rocke_b_add(
        b,
        rocke_b_mul(b, rocke_b_div(b, lane, rocke_b_const_i32(b, 32)), rocke_b_const_i32(b, 16)),
        rocke_b_const_i32(b, (slot / 16) * 32 + slot % 16));
}
static void mfma_scaled_f8_b(
    rocke_ir_builder_t* b, rocke_value_t* lane, int slot, rocke_value_t** k, rocke_value_t** col)
{
    mfma_scaled_f8_a(b, lane, slot, col, k);
}
static void mfma_scaled_b(
    rocke_ir_builder_t* b, rocke_value_t* lane, int slot, rocke_value_t** k, rocke_value_t** col)
{
    mfma_scaled_a(b, lane, slot, col, k);
}
static void mfma_scaled_scale_a(
    rocke_ir_builder_t* b, rocke_value_t* lane, int slot, rocke_value_t** row, rocke_value_t** k)
{
    (void)slot;
    *row = rocke_b_mod(b, lane, rocke_b_const_i32(b, 32));
    *k = rocke_b_div(b, lane, rocke_b_const_i32(b, 32));
}
static void mfma_scaled_scale_b(
    rocke_ir_builder_t* b, rocke_value_t* lane, int slot, rocke_value_t** k, rocke_value_t** col)
{
    mfma_scaled_scale_a(b, lane, slot, col, k);
}
static constexpr rocke_layout_map_t lm_mfma_scaled_f8_a
    = {ROCKE_MMA_ROLE_SRC0, 32, 64, mfma_scaled_f8_a};
static constexpr rocke_layout_map_t lm_mfma_scaled_f8_b
    = {ROCKE_MMA_ROLE_SRC1, 32, 64, mfma_scaled_f8_b};
static constexpr rocke_layout_map_t lm_mfma_scaled_a = {ROCKE_MMA_ROLE_SRC0, 32, 64, mfma_scaled_a};
static constexpr rocke_layout_map_t lm_mfma_scaled_b = {ROCKE_MMA_ROLE_SRC1, 32, 64, mfma_scaled_b};
static constexpr rocke_layout_map_t lm_mfma_scaled_src2
    = {ROCKE_MMA_ROLE_SRC2, 16, 64, _mfma_row_col_32x32};
static constexpr rocke_layout_map_t lm_mfma_scaled_dst
    = {ROCKE_MMA_ROLE_DST, 16, 64, _mfma_row_col_32x32};
static constexpr rocke_layout_map_t lm_mfma_scaled_sa
    = {ROCKE_MMA_ROLE_SCALE_SRC0, 1, 64, mfma_scaled_scale_a};
static constexpr rocke_layout_map_t lm_mfma_scaled_sb
    = {ROCKE_MMA_ROLE_SCALE_SRC1, 1, 64, mfma_scaled_scale_b};

static constexpr rocke_mma_op_t k_mma_gfx950_listed[] = {
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp8e4m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp8_fp8_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "bf8e5m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp8_bf8_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp6e2m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp8_fp6_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp6e3m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp8_bf6_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp4e2m1",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp8_fp4_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp8e4m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_bf8_fp8_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "bf8e5m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_bf8_bf8_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp6e2m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_bf8_fp6_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp6e3m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_bf8_bf6_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp4e2m1",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_bf8_fp4_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp6e2m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp8e4m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp6_fp8_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp6e2m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "bf8e5m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp6_bf8_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp6e2m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp6e2m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp6_fp6_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp6e2m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp6e3m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp6_bf6_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp6e2m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp4e2m1",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp6_fp4_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp6e3m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp8e4m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_bf6_fp8_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp6e3m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "bf8e5m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_bf6_bf8_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp6e3m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp6e2m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_bf6_fp6_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp6e3m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp6e3m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_bf6_bf6_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp6e3m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp4e2m1",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_bf6_fp4_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp4e2m1",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp8e4m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp4_fp8_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp4e2m1",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "bf8e5m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_f8_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp4_bf8_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp4e2m1",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp6e2m3",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp4_fp6_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp4e2m1",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp6e3m2",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp4_bf6_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mfma_scaled",
     .srcs = {{.dtype = "fp4e2m1",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_a,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sa},
              {.dtype = "fp4e2m1",
               .frag_len = 32,
               .layout = &lm_mfma_scaled_b,
               .scale_dtype = "e8m0",
               .scale_block_size = ROCKE_MMA_SCALE_K32,
               .scale_frag_len = 1,
               .scale_layout = &lm_mfma_scaled_sb},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_scaled_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_scaled_dst},
     .m = 32,
     .n = 32,
     .k = 64,
     .op_id = "mfma_gfx950_f32_32x32x64_fp4_fp4_scale_e8m0_e8m0_k32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x4_f32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x4_f32_dst},
     .m = 16,
     .n = 16,
     .k = 4,
     .op_id = "mfma_f32_16x16x4_f32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_32x32x2_f32_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 1,
               .layout = &lm_mfma_32x32x2_f32_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x2_f32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x2_f32_dst},
     .m = 32,
     .n = 32,
     .k = 2,
     .op_id = "mfma_f32_32x32x2_f32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "mfma_f32_16x16x16_f16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x32_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_f32_16x16x32_f16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 8,
     .op_id = "mfma_f32_32x32x8_f16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x16_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_f32_32x32x16_f16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_16_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "mfma_f32_16x16x16_bf16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x32_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_f32_16x16x32_bf16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 4,
               .layout = &lm_mfma_operand_32_4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 8,
     .op_id = "mfma_f32_32x32x8_bf16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x16_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_f32_32x32x16_bf16",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x32_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_f32_16x16x32_fp8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x16_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_f32_32x32x16_fp8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x32_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_f32_16x16x32_bf8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x16_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_f32_32x32x16_bf8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "i8",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i8",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "i32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_i32_16x16x32_i8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "i8",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i8",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "i32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_i32_32x32x16_i8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp64",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp64",
               .frag_len = 1,
               .layout = &lm_mfma_16x16x4_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp64",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x4_f64_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp64", .frag_len = 4, .layout = &lm_mfma_16x16x4_f64_dst},
     .m = 16,
     .n = 16,
     .k = 4,
     .op_id = "mfma_f64_16x16x4_f64",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    mfma_f64_4x4x4_row(),
    {.family = "mma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_f32_16x16x32_fp8_bf8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_f32_16x16x32_bf8_fp8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_f32_32x32x16_fp8_bf8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_f32_32x32x16_bf8_fp8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "i8",
               .frag_len = 16,
               .layout = &lm_mfma_operand_16_16_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i8",
               .frag_len = 16,
               .layout = &lm_mfma_operand_16_16_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "i32", .frag_len = 4, .layout = &lm_mfma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 64,
     .op_id = "mfma_i32_16x16x64_i8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "mma",
     .srcs = {{.dtype = "i8",
               .frag_len = 16,
               .layout = &lm_mfma_operand_32_16_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i8",
               .frag_len = 16,
               .layout = &lm_mfma_operand_32_16_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "i32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x8_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "i32", .frag_len = 16, .layout = &lm_mfma_32x32x8_dst},
     .m = 32,
     .n = 32,
     .k = 32,
     .op_id = "mfma_i32_32x32x32_i8",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    /* TF32 via BF16x3 emulation. No native encoding: each row issues three
     * mfma_*_bf16 over a Dekker-style split of the fp32 payload of its TF32
     * operands. Frag lengths, wave size and layout maps are inherited verbatim
     * from the physical atom -- they are the *same* fragment, differing only in
     * the element type handed to the instruction -- and
     * tests/core/test_xf32_catalog_rows.py pins them equal to the bf16 rows
     * above so the two cannot drift.
     *
     * These two rows must be spelled fully positionally, through
     * emulation_physical_op_id: C++ forbids mixing designated and positional
     * initializers in one braced-init-list, so reaching a trailing member means
     * naming every member before it. The NULL/0/NONE run is the unscaled
     * default that every other row gets from zero-init. */
    {.family = "mma",
     .srcs = {{.dtype = "tf32",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "tf32",
               .frag_len = 8,
               .layout = &lm_mfma_operand_16_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 4,
               .layout = &lm_mfma_16x16x32_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 4, .layout = &lm_mfma_16x16x32_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "mfma_f32_16x16x32_xf32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_BF16X3,
     .emulation_physical_op_id = "mfma_f32_16x16x32_bf16"},
    {.family = "mma",
     .srcs = {{.dtype = "tf32",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "tf32",
               .frag_len = 8,
               .layout = &lm_mfma_operand_32_8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 16,
               .layout = &lm_mfma_32x32x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 16, .layout = &lm_mfma_32x32x16_dst},
     .m = 32,
     .n = 32,
     .k = 16,
     .op_id = "mfma_f32_32x32x16_xf32",
     .wave_size = 64,
     .emulation_recipe = ROCKE_MMA_EMULATION_BF16X3,
     .emulation_physical_op_id = "mfma_f32_32x32x16_bf16"},
    mfma_4x4x4_row("fp16", "mfma_f32_4x4x4_f16"),
    mfma_4x4x4_row("bf16", "mfma_f32_4x4x4_bf16"),
};

/* gfx950 f8f6f4 operand maps: 32 values per lane in K runs of 16 (8-bit
 * formats) or 32 (6-bit and 4-bit formats), over four groups of 16 lanes at
 * 16x16x128 and two groups of 32 at 32x32x64 (the public CDNA4 ISA operand
 * tables). */
static constexpr rocke_layout_map_t lm_mfma_f8f6f4_16x16_run16_a
    = {ROCKE_MMA_ROLE_SRC0, 32, 64, _fragment_layout_a<16, 4, 16>};
static constexpr rocke_layout_map_t lm_mfma_f8f6f4_16x16_run16_b
    = {ROCKE_MMA_ROLE_SRC1, 32, 64, _fragment_layout_b<16, 4, 16>};
static constexpr rocke_layout_map_t lm_mfma_f8f6f4_16x16_run32_a
    = {ROCKE_MMA_ROLE_SRC0, 32, 64, _fragment_layout_a<32, 4, 16>};
static constexpr rocke_layout_map_t lm_mfma_f8f6f4_16x16_run32_b
    = {ROCKE_MMA_ROLE_SRC1, 32, 64, _fragment_layout_b<32, 4, 16>};
static constexpr rocke_layout_map_t lm_mfma_f8f6f4_32x32_run16_a
    = {ROCKE_MMA_ROLE_SRC0, 32, 64, _fragment_layout_a<16, 2, 32>};
static constexpr rocke_layout_map_t lm_mfma_f8f6f4_32x32_run16_b
    = {ROCKE_MMA_ROLE_SRC1, 32, 64, _fragment_layout_b<16, 2, 32>};
static constexpr rocke_layout_map_t lm_mfma_f8f6f4_32x32_run32_a
    = {ROCKE_MMA_ROLE_SRC0, 32, 64, _fragment_layout_a<32, 2, 32>};
static constexpr rocke_layout_map_t lm_mfma_f8f6f4_32x32_run32_b
    = {ROCKE_MMA_ROLE_SRC1, 32, 64, _fragment_layout_b<32, 2, 32>};

namespace
{
/* f8f6f4 -> f32 at 16x16x128 and at 32x32x64, every format pair with a 6-bit
 * or 4-bit operand (Python narrow_f8f6f4_op_ids): 32 values of A and of B per
 * lane, each in the operand layout of its own format, and the shape's f32
 * accumulator. Appended after the listed rows. */
constexpr int k_gfx950_f8f6f4_pairs = 21;
static_assert(k_rocke_narrow_matrix_format_pairs.count == k_gfx950_f8f6f4_pairs);
constexpr auto k_gfx950_f8f6f4_16x16_ids
    = rocke_make_narrow_f8f6f4_op_ids("mfma_f32_16x16x128_f8f6f4");
constexpr auto k_gfx950_f8f6f4_32x32_ids
    = rocke_make_narrow_f8f6f4_op_ids("mfma_f32_32x32x64_f8f6f4");
constexpr const rocke_layout_map_t* gfx950_f8f6f4_map(int format, bool for_b, bool m16)
{
    const bool run16 = rocke_matrix_format_bits(format) == 8;
    if(m16)
        return run16 ? (for_b ? &lm_mfma_f8f6f4_16x16_run16_b : &lm_mfma_f8f6f4_16x16_run16_a)
                     : (for_b ? &lm_mfma_f8f6f4_16x16_run32_b : &lm_mfma_f8f6f4_16x16_run32_a);
    return run16 ? (for_b ? &lm_mfma_f8f6f4_32x32_run16_b : &lm_mfma_f8f6f4_32x32_run16_a)
                 : (for_b ? &lm_mfma_f8f6f4_32x32_run32_b : &lm_mfma_f8f6f4_32x32_run32_a);
}
constexpr int k_gfx950_listed_count
    = (int)(sizeof(k_mma_gfx950_listed) / sizeof(k_mma_gfx950_listed[0]));

/* The same instructions for each 8-bit x 8-bit format pair (Python
 * gfx950_eight_bit_f8f6f4_op_ids), fp8 x fp8 at 16x16x128 under
 * k_rocke_gfx950_fp8_16x16x128_op_id. Appended after the narrow pairs. */
constexpr int k_gfx950_eight_bit_pairs = 4;
static_assert(k_rocke_eight_bit_matrix_format_pairs.count == k_gfx950_eight_bit_pairs);
constexpr auto k_gfx950_eight_bit_16x16_ids
    = rocke_make_gfx950_eight_bit_f8f6f4_op_ids("mfma_f32_16x16x128_f8f6f4", true);
constexpr auto k_gfx950_eight_bit_32x32_ids
    = rocke_make_gfx950_eight_bit_f8f6f4_op_ids("mfma_f32_32x32x64_f8f6f4", false);

/* One gfx950 f8f6f4 row: (a, b) -> f32 at 16x16x128 (`m16`) or 32x32x64, 32
 * values of A and of B per lane, each in the operand layout of its own format,
 * and the shape's f32 accumulator. */
constexpr rocke_mma_op_t
    gfx950_f8f6f4_row(const rocke_matrix_format_pair& pair, bool m16, const char* op_id)
{
    return {.family = "mma",
            .srcs = {{.dtype = k_rocke_matrix_formats[pair.a],
                      .frag_len = 32,
                      .layout = gfx950_f8f6f4_map(pair.a, false, m16),
                      .scale_dtype = NULL,
                      .scale_block_size = ROCKE_MMA_SCALE_NONE,
                      .scale_frag_len = 0,
                      .scale_layout = NULL},
                     {.dtype = k_rocke_matrix_formats[pair.b],
                      .frag_len = 32,
                      .layout = gfx950_f8f6f4_map(pair.b, true, m16),
                      .scale_dtype = NULL,
                      .scale_block_size = ROCKE_MMA_SCALE_NONE,
                      .scale_frag_len = 0,
                      .scale_layout = NULL},
                     {.dtype = "fp32",
                      .frag_len = m16 ? 4 : 16,
                      .layout = m16 ? &lm_mfma_16x16x16_src2 : &lm_mfma_32x32x8_src2,
                      .scale_dtype = NULL,
                      .scale_block_size = ROCKE_MMA_SCALE_NONE,
                      .scale_frag_len = 0,
                      .scale_layout = NULL}},
            .dst = {.dtype = "fp32",
                    .frag_len = m16 ? 4 : 16,
                    .layout = m16 ? &lm_mfma_16x16x16_dst : &lm_mfma_32x32x8_dst},
            .m = m16 ? 16 : 32,
            .n = m16 ? 16 : 32,
            .k = m16 ? 128 : 64,
            .op_id = op_id,
            .wave_size = 64,
            .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
            .emulation_physical_op_id = NULL};
}

struct gfx950_catalog
{
    rocke_mma_op_t
        ops[k_gfx950_listed_count + 2 * k_gfx950_f8f6f4_pairs + 2 * k_gfx950_eight_bit_pairs];
};
consteval gfx950_catalog make_gfx950_catalog()
{
    gfx950_catalog result{};
    for(int i = 0; i < k_gfx950_listed_count; ++i)
        result.ops[i] = k_mma_gfx950_listed[i];
    for(int shape = 0; shape < 2; ++shape)
    {
        const bool m16 = shape == 0;
        for(int i = 0; i < k_gfx950_f8f6f4_pairs; ++i)
        {
            result.ops[k_gfx950_listed_count + shape * k_gfx950_f8f6f4_pairs + i]
                = gfx950_f8f6f4_row(k_rocke_narrow_matrix_format_pairs.pairs[i],
                                    m16,
                                    m16 ? k_gfx950_f8f6f4_16x16_ids.ids[i]
                                        : k_gfx950_f8f6f4_32x32_ids.ids[i]);
        }
    }
    for(int shape = 0; shape < 2; ++shape)
    {
        const bool m16 = shape == 0;
        for(int i = 0; i < k_gfx950_eight_bit_pairs; ++i)
            result.ops[k_gfx950_listed_count + 2 * k_gfx950_f8f6f4_pairs
                       + shape * k_gfx950_eight_bit_pairs + i]
                = gfx950_f8f6f4_row(k_rocke_eight_bit_matrix_format_pairs.pairs[i],
                                    m16,
                                    m16 ? k_gfx950_eight_bit_16x16_ids.ids[i]
                                        : k_gfx950_eight_bit_32x32_ids.ids[i]);
    }
    return result;
}
constexpr auto k_mma_gfx950 = make_gfx950_catalog();
} // namespace

/* One integer WMMA catalog row: wave32, 16 x 16 x `k`, an i32 accumulator of
 * eight values per lane, `ab_frag` values of A and B per lane. An instruction
 * has one row per operand signedness (Python integer_mma_op_ids): the signed
 * op_id, then the op_id with _u<bits>_i<bits>, _i<bits>_u<bits> and
 * _u<bits>_u<bits> appended. */
static constexpr rocke_mma_op_t integer_wmma_row(const char* a,
                                                 const char* b,
                                                 int k,
                                                 const char* op_id,
                                                 int ab_frag,
                                                 const rocke_layout_map_t* a_layout,
                                                 const rocke_layout_map_t* b_layout,
                                                 const rocke_layout_map_t* src2_layout,
                                                 const rocke_layout_map_t* dst_layout)
{
    return rocke_mma_op_t{.family = "wmma",
                          .srcs = {{.dtype = a,
                                    .frag_len = ab_frag,
                                    .layout = a_layout,
                                    .scale_dtype = NULL,
                                    .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                    .scale_frag_len = 0,
                                    .scale_layout = NULL},
                                   {.dtype = b,
                                    .frag_len = ab_frag,
                                    .layout = b_layout,
                                    .scale_dtype = NULL,
                                    .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                    .scale_frag_len = 0,
                                    .scale_layout = NULL},
                                   {.dtype = "i32",
                                    .frag_len = 8,
                                    .layout = src2_layout,
                                    .scale_dtype = NULL,
                                    .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                    .scale_frag_len = 0,
                                    .scale_layout = NULL}},
                          .dst = {.dtype = "i32", .frag_len = 8, .layout = dst_layout},
                          .m = 16,
                          .n = 16,
                          .k = k,
                          .op_id = op_id,
                          .wave_size = 32,
                          .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
                          .emulation_physical_op_id = NULL};
}

/* --------------------------- gfx12-generic (RDNA4) ---------------------- */
static const rocke_mma_op_t k_mma_gfx12_generic[] = {
    {.family = "wmma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "wmma_gfx12_f32_16x16x16_f16",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "wmma_gfx12_f32_16x16x16_bf16",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "wmma_gfx12_f32_16x16x16_fp8_fp8",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "wmma_gfx12_f32_16x16x16_fp8_bf8",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "wmma_gfx12_f32_16x16x16_bf8_fp8",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "wmma_gfx12_f32_16x16x16_bf8_bf8",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    integer_wmma_row("i8",
                     "i8",
                     16,
                     "wmma_gfx12_i32_16x16x16_iu8",
                     8,
                     &lm_wmma_gfx12_a,
                     &lm_wmma_gfx12_b,
                     &lm_wmma_gfx12_src2,
                     &lm_wmma_gfx12_dst),
    integer_wmma_row("u8",
                     "i8",
                     16,
                     "wmma_gfx12_i32_16x16x16_iu8_u8_i8",
                     8,
                     &lm_wmma_gfx12_a,
                     &lm_wmma_gfx12_b,
                     &lm_wmma_gfx12_src2,
                     &lm_wmma_gfx12_dst),
    integer_wmma_row("i8",
                     "u8",
                     16,
                     "wmma_gfx12_i32_16x16x16_iu8_i8_u8",
                     8,
                     &lm_wmma_gfx12_a,
                     &lm_wmma_gfx12_b,
                     &lm_wmma_gfx12_src2,
                     &lm_wmma_gfx12_dst),
    integer_wmma_row("u8",
                     "u8",
                     16,
                     "wmma_gfx12_i32_16x16x16_iu8_u8_u8",
                     8,
                     &lm_wmma_gfx12_a,
                     &lm_wmma_gfx12_b,
                     &lm_wmma_gfx12_src2,
                     &lm_wmma_gfx12_dst),
    /* i4 -> i32: eight (K 16) or sixteen (K 32) i4 per lane; the K-32 operands
     * use the gfx1250 16x16x32 maps (the K run (lane / 16) * 16 + slot). */
    integer_wmma_row("i4",
                     "i4",
                     16,
                     "wmma_gfx12_i32_16x16x16_iu4",
                     8,
                     &lm_wmma_gfx12_a,
                     &lm_wmma_gfx12_b,
                     &lm_wmma_gfx12_src2,
                     &lm_wmma_gfx12_dst),
    integer_wmma_row("u4",
                     "i4",
                     16,
                     "wmma_gfx12_i32_16x16x16_iu4_u4_i4",
                     8,
                     &lm_wmma_gfx12_a,
                     &lm_wmma_gfx12_b,
                     &lm_wmma_gfx12_src2,
                     &lm_wmma_gfx12_dst),
    integer_wmma_row("i4",
                     "u4",
                     16,
                     "wmma_gfx12_i32_16x16x16_iu4_i4_u4",
                     8,
                     &lm_wmma_gfx12_a,
                     &lm_wmma_gfx12_b,
                     &lm_wmma_gfx12_src2,
                     &lm_wmma_gfx12_dst),
    integer_wmma_row("u4",
                     "u4",
                     16,
                     "wmma_gfx12_i32_16x16x16_iu4_u4_u4",
                     8,
                     &lm_wmma_gfx12_a,
                     &lm_wmma_gfx12_b,
                     &lm_wmma_gfx12_src2,
                     &lm_wmma_gfx12_dst),
    integer_wmma_row("i4",
                     "i4",
                     32,
                     "wmma_gfx12_i32_16x16x32_iu4",
                     16,
                     &lm_wmma_gfx1250_32_a,
                     &lm_wmma_gfx1250_32_b,
                     &lm_wmma_gfx12_src2,
                     &lm_wmma_gfx12_dst),
    integer_wmma_row("u4",
                     "i4",
                     32,
                     "wmma_gfx12_i32_16x16x32_iu4_u4_i4",
                     16,
                     &lm_wmma_gfx1250_32_a,
                     &lm_wmma_gfx1250_32_b,
                     &lm_wmma_gfx12_src2,
                     &lm_wmma_gfx12_dst),
    integer_wmma_row("i4",
                     "u4",
                     32,
                     "wmma_gfx12_i32_16x16x32_iu4_i4_u4",
                     16,
                     &lm_wmma_gfx1250_32_a,
                     &lm_wmma_gfx1250_32_b,
                     &lm_wmma_gfx12_src2,
                     &lm_wmma_gfx12_dst),
    integer_wmma_row("u4",
                     "u4",
                     32,
                     "wmma_gfx12_i32_16x16x32_iu4_u4_u4",
                     16,
                     &lm_wmma_gfx1250_32_a,
                     &lm_wmma_gfx1250_32_b,
                     &lm_wmma_gfx12_src2,
                     &lm_wmma_gfx12_dst),
    {.family = "wmma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp16", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "wmma_gfx12_f16_16x16x16_f16",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "bf16", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "wmma_gfx12_bf16_16x16x16_bf16",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
};

/* --------------------------- gfx11-generic (RDNA3) ---------------------- */
static const rocke_mma_op_t k_mma_gfx11_generic[] = {
    {.family = "wmma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 16,
               .layout = &lm_wmma_16x16x16_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 16,
               .layout = &lm_wmma_16x16x16_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "wmma_f32_16x16x16_f16",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 16,
               .layout = &lm_wmma_16x16x16_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 16,
               .layout = &lm_wmma_16x16x16_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "wmma_f32_16x16x16_bf16",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    /* f16 -> f16 and bf16 -> bf16: the eight logical results sit where the
     * f32 accumulator's eight slots do (Python target.py), so they take its
     * map; the lowering keeps them in the even halves of the register. */
    {.family = "wmma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 16,
               .layout = &lm_wmma_16x16x16_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 16,
               .layout = &lm_wmma_16x16x16_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 8,
               .layout = &lm_wmma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp16", .frag_len = 8, .layout = &lm_wmma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "wmma_f16_16x16x16_f16",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 16,
               .layout = &lm_wmma_16x16x16_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 16,
               .layout = &lm_wmma_16x16x16_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 8,
               .layout = &lm_wmma_16x16x16_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "bf16", .frag_len = 8, .layout = &lm_wmma_16x16x16_dst},
     .m = 16,
     .n = 16,
     .k = 16,
     .op_id = "wmma_bf16_16x16x16_bf16",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    integer_wmma_row("i8",
                     "i8",
                     16,
                     "wmma_i32_16x16x16_iu8",
                     4,
                     &lm_wmma_iu8_a,
                     &lm_wmma_iu8_b,
                     &lm_wmma_iu8_src2,
                     &lm_wmma_iu8_dst),
    integer_wmma_row("u8",
                     "i8",
                     16,
                     "wmma_i32_16x16x16_iu8_u8_i8",
                     4,
                     &lm_wmma_iu8_a,
                     &lm_wmma_iu8_b,
                     &lm_wmma_iu8_src2,
                     &lm_wmma_iu8_dst),
    integer_wmma_row("i8",
                     "u8",
                     16,
                     "wmma_i32_16x16x16_iu8_i8_u8",
                     4,
                     &lm_wmma_iu8_a,
                     &lm_wmma_iu8_b,
                     &lm_wmma_iu8_src2,
                     &lm_wmma_iu8_dst),
    integer_wmma_row("u8",
                     "u8",
                     16,
                     "wmma_i32_16x16x16_iu8_u8_u8",
                     4,
                     &lm_wmma_iu8_a,
                     &lm_wmma_iu8_b,
                     &lm_wmma_iu8_src2,
                     &lm_wmma_iu8_dst),
    integer_wmma_row("i4",
                     "i4",
                     16,
                     "wmma_i32_16x16x16_iu4",
                     2,
                     &lm_wmma_iu4_a,
                     &lm_wmma_iu4_b,
                     &lm_wmma_iu4_src2,
                     &lm_wmma_iu4_dst),
    integer_wmma_row("u4",
                     "i4",
                     16,
                     "wmma_i32_16x16x16_iu4_u4_i4",
                     2,
                     &lm_wmma_iu4_a,
                     &lm_wmma_iu4_b,
                     &lm_wmma_iu4_src2,
                     &lm_wmma_iu4_dst),
    integer_wmma_row("i4",
                     "u4",
                     16,
                     "wmma_i32_16x16x16_iu4_i4_u4",
                     2,
                     &lm_wmma_iu4_a,
                     &lm_wmma_iu4_b,
                     &lm_wmma_iu4_src2,
                     &lm_wmma_iu4_dst),
    integer_wmma_row("u4",
                     "u4",
                     16,
                     "wmma_i32_16x16x16_iu4_u4_u4",
                     2,
                     &lm_wmma_iu4_a,
                     &lm_wmma_iu4_b,
                     &lm_wmma_iu4_src2,
                     &lm_wmma_iu4_dst),
};

/* ----------------------------- gfx1250 (CDNA/GFX12) ---------------------- */
/* gfx1250: wave32, WMMA only (no MFMA). fp32 K=4 atom: two floats of A and of
 * B per lane (lm_wmma_gfx1250_f32_{a,b}, CK-sourced); accumulator is
 * <8 x float> in the gfx12 column-distributed layout (lm_wmma_gfx12_c,
 * dst_frag_len=8). Primary fp16/bf16 atom is 16x16x32 (K=32, not the gfx12 RDNA
 * 16x16x16): 16 fp16/bf16 elements per lane, the accumulator reusing
 * lm_wmma_gfx12_c (same 16x16 tile layout). The fp8/bf8 -> f32 K=64 atoms carry
 * frag_len=8 (8 i32 per lane) with NULL A/B maps. */

/* A gfx1250 WMMA row without lane maps (no map is checked against an
 * independent source yet): 16 x 16 x `k`, `ab_frag` logical values of A and of
 * B per lane and eight results. */
static constexpr rocke_mma_op_t gfx1250_unmapped_wmma_row(
    const char* a, const char* b, const char* c, int k, const char* op_id, int ab_frag)
{
    return rocke_mma_op_t{.family = "wmma",
                          .srcs = {{.dtype = a,
                                    .frag_len = ab_frag,
                                    .layout = NULL,
                                    .scale_dtype = NULL,
                                    .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                    .scale_frag_len = 0,
                                    .scale_layout = NULL},
                                   {.dtype = b,
                                    .frag_len = ab_frag,
                                    .layout = NULL,
                                    .scale_dtype = NULL,
                                    .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                    .scale_frag_len = 0,
                                    .scale_layout = NULL},
                                   {.dtype = c,
                                    .frag_len = 8,
                                    .layout = NULL,
                                    .scale_dtype = NULL,
                                    .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                    .scale_frag_len = 0,
                                    .scale_layout = NULL}},
                          .dst = {.dtype = c, .frag_len = 8, .layout = NULL},
                          .m = 16,
                          .n = 16,
                          .k = k,
                          .op_id = op_id,
                          .wave_size = 32,
                          .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
                          .emulation_physical_op_id = NULL};
}

static constexpr rocke_mma_op_t k_mma_gfx1250_unscaled[] = {
    {.family = "wmma",
     .srcs = {{.dtype = "fp32",
               .frag_len = 2,
               .layout = &lm_wmma_gfx1250_f32_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 2,
               .layout = &lm_wmma_gfx1250_f32_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 4,
     .op_id = "wmma_gfx1250_f32_16x16x4_f32",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "fp16",
               .frag_len = 16,
               .layout = &lm_wmma_gfx1250_32_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp16",
               .frag_len = 16,
               .layout = &lm_wmma_gfx1250_32_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "wmma_gfx1250_f32_16x16x32_f16",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 16,
               .layout = &lm_wmma_gfx1250_32_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 16,
               .layout = &lm_wmma_gfx1250_32_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "wmma_gfx1250_f32_16x16x32_bf16",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    /* The fp32 accumulator, a bf16 result (dst_dtype); no lane maps until one
     * is checked against an independent source. */
    {.family = "wmma",
     .srcs = {{.dtype = "bf16",
               .frag_len = 16,
               .layout = NULL,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf16",
               .frag_len = 16,
               .layout = NULL,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = NULL,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "bf16", .frag_len = 8, .layout = NULL},
     .m = 16,
     .n = 16,
     .k = 32,
     .op_id = "wmma_gfx1250_bf16f32_16x16x32_bf16",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    /* f16 -> f16 and bf16 -> bf16: sixteen values of A and of B per lane. */
    gfx1250_unmapped_wmma_row("fp16", "fp16", "fp16", 32, "wmma_gfx1250_f16_16x16x32_f16", 16),
    gfx1250_unmapped_wmma_row("bf16", "bf16", "bf16", 32, "wmma_gfx1250_bf16_16x16x32_bf16", 16),
    {.family = "wmma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_wmma_gfx1250_64_f8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_wmma_gfx1250_64_f8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 64,
     .op_id = "wmma_gfx1250_f32_16x16x64_fp8_fp8",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_wmma_gfx1250_64_f8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_wmma_gfx1250_64_f8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 64,
     .op_id = "wmma_gfx1250_f32_16x16x64_fp8_bf8",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_wmma_gfx1250_64_f8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 8,
               .layout = &lm_wmma_gfx1250_64_f8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 64,
     .op_id = "wmma_gfx1250_f32_16x16x64_bf8_fp8",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_wmma_gfx1250_64_f8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 8,
               .layout = &lm_wmma_gfx1250_64_f8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 64,
     .op_id = "wmma_gfx1250_f32_16x16x64_bf8_bf8",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    /* The same pairs at K 128: 64 values of A and of B per lane; no A or B map
     * is checked against an independent source yet. */
    {.family = "wmma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 16,
               .layout = &lm_wmma_gfx1250_128_f8_a,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 16,
               .layout = &lm_wmma_gfx1250_128_f8_b,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 128,
     .op_id = "wmma_gfx1250_f32_16x16x128_fp8_fp8",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "fp8e4m3",
               .frag_len = 64,
               .layout = NULL,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 64,
               .layout = NULL,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 128,
     .op_id = "wmma_gfx1250_f32_16x16x128_fp8_bf8",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 64,
               .layout = NULL,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp8e4m3",
               .frag_len = 64,
               .layout = NULL,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 128,
     .op_id = "wmma_gfx1250_f32_16x16x128_bf8_fp8",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    {.family = "wmma",
     .srcs = {{.dtype = "bf8e5m2",
               .frag_len = 64,
               .layout = NULL,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "bf8e5m2",
               .frag_len = 64,
               .layout = NULL,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL},
              {.dtype = "fp32",
               .frag_len = 8,
               .layout = &lm_wmma_gfx12_src2,
               .scale_dtype = NULL,
               .scale_block_size = ROCKE_MMA_SCALE_NONE,
               .scale_frag_len = 0,
               .scale_layout = NULL}},
     .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
     .m = 16,
     .n = 16,
     .k = 128,
     .op_id = "wmma_gfx1250_f32_16x16x128_bf8_bf8",
     .wave_size = 32,
     .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
     .emulation_physical_op_id = NULL},
    /* fp8 / bf8 -> f16 (K 64 and K 128) and i8 -> i32 in every operand
     * signedness (K 64), counted in logical values per lane. */
    gfx1250_unmapped_wmma_row(
        "fp8e4m3", "fp8e4m3", "fp16", 64, "wmma_gfx1250_f16_16x16x64_fp8_fp8", 32),
    gfx1250_unmapped_wmma_row(
        "fp8e4m3", "bf8e5m2", "fp16", 64, "wmma_gfx1250_f16_16x16x64_fp8_bf8", 32),
    gfx1250_unmapped_wmma_row(
        "bf8e5m2", "fp8e4m3", "fp16", 64, "wmma_gfx1250_f16_16x16x64_bf8_fp8", 32),
    gfx1250_unmapped_wmma_row(
        "bf8e5m2", "bf8e5m2", "fp16", 64, "wmma_gfx1250_f16_16x16x64_bf8_bf8", 32),
    gfx1250_unmapped_wmma_row(
        "fp8e4m3", "fp8e4m3", "fp16", 128, "wmma_gfx1250_f16_16x16x128_fp8_fp8", 64),
    gfx1250_unmapped_wmma_row(
        "fp8e4m3", "bf8e5m2", "fp16", 128, "wmma_gfx1250_f16_16x16x128_fp8_bf8", 64),
    gfx1250_unmapped_wmma_row(
        "bf8e5m2", "fp8e4m3", "fp16", 128, "wmma_gfx1250_f16_16x16x128_bf8_fp8", 64),
    gfx1250_unmapped_wmma_row(
        "bf8e5m2", "bf8e5m2", "fp16", 128, "wmma_gfx1250_f16_16x16x128_bf8_bf8", 64),
    gfx1250_unmapped_wmma_row("i8", "i8", "i32", 64, "wmma_gfx1250_i32_16x16x64_iu8", 32),
    gfx1250_unmapped_wmma_row("u8", "i8", "i32", 64, "wmma_gfx1250_i32_16x16x64_iu8_u8_i8", 32),
    gfx1250_unmapped_wmma_row("i8", "u8", "i32", 64, "wmma_gfx1250_i32_16x16x64_iu8_i8_u8", 32),
    gfx1250_unmapped_wmma_row("u8", "u8", "i32", 64, "wmma_gfx1250_i32_16x16x64_iu8_u8_u8", 32),
};

/* Private PODs evaluated at compile time. IDs have separate final static
 * storage: copying the descriptor array cannot leave pointers into temporaries.
 * Keep the same staged order as _gfx1250_scaled_rows; no runtime initialization,
 * allocation, STL, JSON parsing, or Python dependency. */
namespace
{
constexpr int k_scaled_count = 86;
constexpr int k_unscaled_count = 26;
constexpr const char* k_inputs[] = {"fp8", "bf8", "fp6", "bf6", "fp4"};
constexpr const char* k_input_dtypes[] = {"fp8e4m3", "bf8e5m2", "fp6e2m3", "fp6e3m2", "fp4e2m1"};
constexpr const char* k_scales[] = {"e8m0", "e5m3", "e4m3"};
constexpr int k_blocks[] = {32, 16};
// Native's original E8M0 seed order predates the JSON order; retain both.
constexpr int k_native_e8m0[][2]
    = {{0, 0}, {4, 0}, {2, 0}, {3, 0}, {1, 0}, {0, 1}, {4, 1}, {2, 1}, {3, 1}, {1, 1}};
struct scaled_key
{
    int a, b, sa, sb, mode;
};
struct scaled_keys
{
    scaled_key rows[k_scaled_count];
    int count;
};

consteval scaled_keys make_scaled_keys()
{
    scaled_keys result{};
    bool seen[2][5][5][3][3] = {};
    auto add = [&](int a, int b, int sa, int sb, int mode) {
        if(!rocke_scaled_wmma_formats_valid(a, b, sa, sb))
            return;
        if(!seen[mode][a][b][sa][sb])
        {
            if(result.count == k_scaled_count)
                throw "too many scaled MMA atoms";
            seen[mode][a][b][sa][sb] = true;
            result.rows[result.count++] = {a, b, sa, sb, mode};
        }
    };
    for(const auto& seed : k_native_e8m0)
        add(seed[0], seed[0], 0, 0, seed[1]);
    for(int mode = 0; mode < 2; ++mode)
        for(int a = 0; a < 5; ++a)
            for(int b = 0; b < 5; ++b)
                if(a != b)
                    add(a, b, 0, 0, mode);
    for(int mode = 0; mode < 2; ++mode)
    {
        for(int a = 0; a < 4; ++a)
            for(int sb = 1; sb < 3; ++sb)
                add(a, 4, 0, sb, mode);
        for(int b = 0; b < 4; ++b)
            for(int sa = 1; sa < 3; ++sa)
                add(4, b, sa, 0, mode);
        for(int scale = 1; scale < 3; ++scale)
            add(4, 4, scale, scale, mode);
    }
    return result;
}
constexpr auto k_scaled_keys = make_scaled_keys();
static_assert(k_scaled_keys.count == k_scaled_count);
static_assert(sizeof(k_mma_gfx1250_unscaled) / sizeof(k_mma_gfx1250_unscaled[0])
              == k_unscaled_count);

struct scaled_ids
{
    char rows[k_scaled_count][96];
};
consteval scaled_ids make_scaled_ids()
{
    scaled_ids result{};
    for(int i = 0; i < k_scaled_count; ++i)
    {
        const auto& key = k_scaled_keys.rows[i];
        int length = 0;
        auto append = [&](const char* text) {
            for(int j = 0; text[j]; ++j)
            {
                if(length >= 95)
                    throw "scaled MMA ID too long";
                result.rows[i][length++] = text[j];
            }
        };
        append("wmma_gfx1250_f32_16x16x128_");
        append(k_inputs[key.a]);
        append("_");
        append(k_inputs[key.b]);
        append("_scale_");
        append(k_scales[key.sa]);
        append("_");
        append(k_scales[key.sb]);
        append(key.mode == 0 ? "_k32" : "_k16");
    }
    return result;
}
constexpr auto k_scaled_ids = make_scaled_ids();

/* f8f6f4 -> f32 at 16x16x128, every format pair with a 6-bit or 4-bit operand
 * (Python narrow_f8f6f4_op_ids): 64 values of A and of B per lane, each in the
 * operand layout of its own format, and the gfx12 accumulator. Then f4 at
 * 32x16x128: 128 fp4 values of A and 64 of B per lane, sixteen results, no
 * lane maps until one is checked against an independent source. */
constexpr int k_f8f6f4_count = 21;
constexpr auto k_f8f6f4_ids = rocke_make_narrow_f8f6f4_op_ids("wmma_gfx1250_f32_16x16x128_f8f6f4");
static_assert(k_rocke_narrow_matrix_format_pairs.count == k_f8f6f4_count);
constexpr const rocke_layout_map_t* f8f6f4_map(int format, bool for_b)
{
    if(rocke_matrix_format_bits(format) == 8)
        return for_b ? &lm_wmma_gfx1250_f8f6f4_run16_b : &lm_wmma_gfx1250_f8f6f4_run16_a;
    return for_b ? &lm_wmma_gfx1250_f8f6f4_run32_b : &lm_wmma_gfx1250_f8f6f4_run32_a;
}
constexpr rocke_mma_op_t k_f4_32x16x128 = {.family = "wmma",
                                           .srcs = {{.dtype = "fp4e2m1",
                                                     .frag_len = 128,
                                                     .layout = NULL,
                                                     .scale_dtype = NULL,
                                                     .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                                     .scale_frag_len = 0,
                                                     .scale_layout = NULL},
                                                    {.dtype = "fp4e2m1",
                                                     .frag_len = 64,
                                                     .layout = NULL,
                                                     .scale_dtype = NULL,
                                                     .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                                     .scale_frag_len = 0,
                                                     .scale_layout = NULL},
                                                    {.dtype = "fp32",
                                                     .frag_len = 16,
                                                     .layout = NULL,
                                                     .scale_dtype = NULL,
                                                     .scale_block_size = ROCKE_MMA_SCALE_NONE,
                                                     .scale_frag_len = 0,
                                                     .scale_layout = NULL}},
                                           .dst = {.dtype = "fp32", .frag_len = 16, .layout = NULL},
                                           .m = 32,
                                           .n = 16,
                                           .k = 128,
                                           .op_id = "wmma_gfx1250_f32_32x16x128_f4",
                                           .wave_size = 32,
                                           .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
                                           .emulation_physical_op_id = NULL};
constexpr int k_dense_count = k_unscaled_count + k_f8f6f4_count + 1;

struct gfx1250_catalog
{
    rocke_mma_op_t ops[k_dense_count + k_scaled_count];
};
consteval gfx1250_catalog make_gfx1250_catalog()
{
    gfx1250_catalog result{};
    for(int i = 0; i < k_unscaled_count; ++i)
        result.ops[i] = k_mma_gfx1250_unscaled[i];
    for(int i = 0; i < k_f8f6f4_count; ++i)
    {
        const rocke_matrix_format_pair& pair = k_rocke_narrow_matrix_format_pairs.pairs[i];
        result.ops[k_unscaled_count + i]
            = {.family = "wmma",
               .srcs = {{.dtype = k_rocke_matrix_formats[pair.a],
                         .frag_len = 64,
                         .layout = f8f6f4_map(pair.a, false),
                         .scale_dtype = NULL,
                         .scale_block_size = ROCKE_MMA_SCALE_NONE,
                         .scale_frag_len = 0,
                         .scale_layout = NULL},
                        {.dtype = k_rocke_matrix_formats[pair.b],
                         .frag_len = 64,
                         .layout = f8f6f4_map(pair.b, true),
                         .scale_dtype = NULL,
                         .scale_block_size = ROCKE_MMA_SCALE_NONE,
                         .scale_frag_len = 0,
                         .scale_layout = NULL},
                        {.dtype = "fp32",
                         .frag_len = 8,
                         .layout = &lm_wmma_gfx12_src2,
                         .scale_dtype = NULL,
                         .scale_block_size = ROCKE_MMA_SCALE_NONE,
                         .scale_frag_len = 0,
                         .scale_layout = NULL}},
               .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
               .m = 16,
               .n = 16,
               .k = 128,
               .op_id = k_f8f6f4_ids.ids[i],
               .wave_size = 32,
               .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
               .emulation_physical_op_id = NULL};
    }
    result.ops[k_unscaled_count + k_f8f6f4_count] = k_f4_32x16x128;
    for(int i = 0; i < k_scaled_count; ++i)
    {
        const auto& key = k_scaled_keys.rows[i];
        const bool k32 = key.mode == 0;
        result.ops[k_dense_count + i]
            = {.family = "wmma_scaled",
               .srcs = {{.dtype = k_input_dtypes[key.a],
                         .frag_len = 16,
                         .layout = NULL,
                         .scale_dtype = k_scales[key.sa],
                         .scale_block_size = k32 ? ROCKE_MMA_SCALE_K32 : ROCKE_MMA_SCALE_K16,
                         .scale_frag_len = 128 / k_blocks[key.mode],
                         .scale_layout = k32 ? &lm_wmma_scale_k32_a : &lm_wmma_scale_k16_a},
                        {.dtype = k_input_dtypes[key.b],
                         .frag_len = 16,
                         .layout = NULL,
                         .scale_dtype = k_scales[key.sb],
                         .scale_block_size = k32 ? ROCKE_MMA_SCALE_K32 : ROCKE_MMA_SCALE_K16,
                         .scale_frag_len = 128 / k_blocks[key.mode],
                         .scale_layout = k32 ? &lm_wmma_scale_k32_b : &lm_wmma_scale_k16_b},
                        {.dtype = "fp32",
                         .frag_len = 8,
                         .layout = &lm_wmma_gfx12_src2,
                         .scale_dtype = NULL,
                         .scale_block_size = ROCKE_MMA_SCALE_NONE,
                         .scale_frag_len = 0,
                         .scale_layout = NULL}},
               .dst = {.dtype = "fp32", .frag_len = 8, .layout = &lm_wmma_gfx12_dst},
               .m = 16,
               .n = 16,
               .k = 128,
               .op_id = k_scaled_ids.rows[i],
               .wave_size = 32,
               .emulation_recipe = ROCKE_MMA_EMULATION_NONE,
               .emulation_physical_op_id = NULL};
    }
    return result;
}
constexpr auto k_mma_gfx1250 = make_gfx1250_catalog();
} // namespace

static int rocke_ati_mma_frag_len(const char* op_id, bool accumulator_input)
{
    if(!op_id)
    {
        return 0;
    }
    const rocke_ati_mma_frag_row_t* row = rocke_ati_mma_frag_row_for(op_id);
    if(!row)
    {
        /* Mirrors target._frag_info: an emulated atom has no fragment of its
         * own and borrows the one belonging to the instruction it issues, so a
         * bare logical op_id resolves through its physical atom. One hop only
         * -- the catalog refuses an expansion chain. */
        const char* physical = rocke_arch_mma_op_id_physical_op_id(op_id);
        row = physical ? rocke_ati_mma_frag_row_for(physical) : NULL;
    }
    if(row)
    {
        return accumulator_input ? row->src2_frag_len : row->dst_frag_len;
    }
    for(const auto& op : k_mma_gfx1250.ops)
    {
        if(strcmp(op.op_id, op_id) == 0)
            return accumulator_input ? op.srcs[2].frag_len : op.dst.frag_len;
    }
    /* An atom with no fragment row at all -- the gfx950 scaled MFMAs -- takes its
     * accumulator length from its catalog row. */
    const rocke_arch_target_t* target = rocke_arch_target_from_gfx("gfx950");
    const rocke_mma_op_t* atom = rocke_mma_catalog_by_op_id(&target->mma, op_id);
    if(atom)
        return accumulator_input ? atom->srcs[2].frag_len : atom->dst.frag_len;
    return 0; /* unknown atom: the zero-length _frag_info fallback */
}

int rocke_arch_mma_dst_frag_len(const char* op_id)
{
    return rocke_ati_mma_frag_len(op_id, false);
}

int rocke_arch_mma_c_frag_len(const char* op_id)
{
    return rocke_ati_mma_frag_len(op_id, true);
}

/* =========================================================================
 * Per-arch rocke_arch_target_t singletons (the embedded arches[gfx] entries).
 * =========================================================================
 *
 * Every field is spelled with a designated initializer, in declaration order,
 * so a field added to rocke_memory_caps_t (or any member struct) cannot shift
 * the values below into the wrong slot; an out-of-order or misspelled name is a
 * compile error, and so is an entry that leaves a field out (see the pragma
 * below). A new field must be named in every entry, with its value
 * mirroring arch_specs.json.
 */

#define K_NUM(arr) ((int)(sizeof(arr) / sizeof((arr)[0])))

/* The build passes -Wno-missing-field-initializers; turn it back on here so an
 * entry that omits a field fails to compile instead of zero-filling it. */
#pragma GCC diagnostic push
#pragma GCC diagnostic error "-Wmissing-field-initializers"

static const rocke_arch_target_t k_target_gfx908 = {
    .gfx = "gfx908",
    .family = "cdna",
    .target_family = "gfx9_mfma",
    .wave_size = 64,
    .lds_capacity_bytes = 65536,
    .vmcnt_bits = 6,
    .mma = {.ops = k_mma_gfx908, .num_ops = K_NUM(k_mma_gfx908)},
    .memory = {
        .has_async_lds = false,
        .has_async_global_lds = false,
        .has_ds_read_tr = false,
        .has_tdm = false,
        .buffer_load_max_dwords = 4,
        .async_lds_max_dwords = 0,
        .has_scalar_data_prefetch = false,
        .has_global_prefetch = false,
        .has_cluster_launch = false,
        .has_multicast_load = false,
        .has_global_float_atomic_add = false,
    },
    .limits = {.max_threads_per_block = 1024, .vgprs = 256, .agprs = 256, .sgprs = 102},
};

static const rocke_arch_target_t k_target_gfx90a = {
    .gfx = "gfx90a",
    .family = "cdna",
    .target_family = "gfx9_mfma",
    .wave_size = 64,
    .lds_capacity_bytes = 65536,
    .vmcnt_bits = 6,
    .mma = {.ops = k_mma_gfx90a, .num_ops = K_NUM(k_mma_gfx90a)},
    .memory = {
        .has_async_lds = false,
        .has_async_global_lds = false,
        .has_ds_read_tr = false,
        .has_tdm = false,
        .buffer_load_max_dwords = 4,
        .async_lds_max_dwords = 0,
        .has_scalar_data_prefetch = false,
        .has_global_prefetch = false,
        .has_cluster_launch = false,
        .has_multicast_load = false,
        .has_global_float_atomic_add = false,
    },
    .limits = {.max_threads_per_block = 1024, .vgprs = 512, .agprs = 256, .sgprs = 102},
};

static const rocke_arch_target_t k_target_gfx942 = {
    .gfx = "gfx942",
    .family = "cdna",
    .target_family = "gfx9_mfma",
    .wave_size = 64,
    .lds_capacity_bytes = 65536,
    .vmcnt_bits = 6,
    .mma = {.ops = k_mma_gfx942, .num_ops = K_NUM(k_mma_gfx942)},
    .memory = {
        .has_async_lds = true,
        .has_async_global_lds = true,
        .has_ds_read_tr = false,
        .has_tdm = false,
        .buffer_load_max_dwords = 4,
        .async_lds_max_dwords = 1,
        .has_scalar_data_prefetch = false,
        .has_global_prefetch = false,
        .has_cluster_launch = false,
        .has_multicast_load = false,
        .has_global_float_atomic_add = false,
    },
    .limits = {.max_threads_per_block = 1024, .vgprs = 512, .agprs = 256, .sgprs = 102},
};

static const rocke_arch_target_t k_target_gfx950 = {
    .gfx = "gfx950",
    .family = "cdna",
    .target_family = "gfx950",
    .wave_size = 64,
    .lds_capacity_bytes = 163840,
    .vmcnt_bits = 6,
    .mma = {.ops = k_mma_gfx950.ops, .num_ops = K_NUM(k_mma_gfx950.ops)},
    .memory = {
        .has_async_lds = true,
        .has_async_global_lds = true,
        .has_ds_read_tr = true,
        .has_tdm = false,
        .buffer_load_max_dwords = 4,
        .async_lds_max_dwords = 4,
        .has_scalar_data_prefetch = false,
        .has_global_prefetch = false,
        .has_cluster_launch = false,
        .has_multicast_load = false,
        .has_global_float_atomic_add = false,
    },
    .limits = {.max_threads_per_block = 1024, .vgprs = 512, .agprs = 256, .sgprs = 102},
};

static const rocke_arch_target_t k_target_gfx1250 = {
    .gfx = "gfx1250",
    .family = "cdna",
    .target_family = "gfx12_cdna",
    .wave_size = 32,
    .lds_capacity_bytes = 327680,
    .vmcnt_bits = 6,
    .mma = {.ops = k_mma_gfx1250.ops, .num_ops = K_NUM(k_mma_gfx1250.ops)},
    .memory = {
        .has_async_lds = false,
        .has_async_global_lds = true,
        .has_ds_read_tr = false,
        .has_tdm = true,
        .buffer_load_max_dwords = 4,
        .async_lds_max_dwords = 0,
        .has_scalar_data_prefetch = true,
        .has_global_prefetch = true,
        .has_cluster_launch = true,
        .has_multicast_load = true,
        .has_global_float_atomic_add = true,
    },
    .limits = {.max_threads_per_block = 1024, .vgprs = 256, .agprs = 0, .sgprs = 106},
};

static constexpr rocke_arch_target_t k_target_rdna2_generic = {
    .gfx = "gfx10-3-generic",
    .family = "rdna",
    .target_family = "gfx10_rdna",
    .wave_size = 32,
    .lds_capacity_bytes = 65536,
    .vmcnt_bits = 6,
    .mma = {},
    .memory = {
        .has_async_lds = false,
        .has_async_global_lds = false,
        .has_ds_read_tr = false,
        .has_tdm = false,
        .buffer_load_max_dwords = 4,
        .async_lds_max_dwords = 0,
        .has_scalar_data_prefetch = false,
        .has_global_prefetch = false,
        .has_cluster_launch = false,
        .has_multicast_load = false,
        .has_global_float_atomic_add = false,
    },
    .limits = {.max_threads_per_block = 1024, .vgprs = 256, .agprs = 0, .sgprs = 106},
};

static constexpr rocke_arch_target_t k_target_gfx11_generic = {
    .gfx = "gfx11-generic",
    .family = "rdna",
    .target_family = "gfx11_rdna",
    .wave_size = 32,
    .lds_capacity_bytes = 65536,
    .vmcnt_bits = 6,
    .mma = {.ops = k_mma_gfx11_generic, .num_ops = K_NUM(k_mma_gfx11_generic)},
    .memory = {
        .has_async_lds = false,
        .has_async_global_lds = false,
        .has_ds_read_tr = false,
        .has_tdm = false,
        .buffer_load_max_dwords = 4,
        .async_lds_max_dwords = 0,
        .has_scalar_data_prefetch = false,
        .has_global_prefetch = false,
        .has_cluster_launch = false,
        .has_multicast_load = false,
        .has_global_float_atomic_add = false,
    },
    .limits = {.max_threads_per_block = 1024, .vgprs = 256, .agprs = 0, .sgprs = 106},
};

static constexpr rocke_arch_target_t k_target_gfx12_generic = {
    .gfx = "gfx12-generic",
    .family = "rdna",
    .target_family = "gfx12_rdna",
    .wave_size = 32,
    .lds_capacity_bytes = 65536,
    .vmcnt_bits = 6,
    .mma = {.ops = k_mma_gfx12_generic, .num_ops = K_NUM(k_mma_gfx12_generic)},
    .memory = {
        .has_async_lds = false,
        .has_async_global_lds = false,
        .has_ds_read_tr = false,
        .has_tdm = false,
        .buffer_load_max_dwords = 4,
        .async_lds_max_dwords = 0,
        .has_scalar_data_prefetch = false,
        .has_global_prefetch = false,
        .has_cluster_launch = false,
        .has_multicast_load = false,
        .has_global_float_atomic_add = false,
    },
    .limits = {.max_threads_per_block = 1024, .vgprs = 256, .agprs = 0, .sgprs = 106},
};
#pragma GCC diagnostic pop

/* Rows that take their facts from another row (arch_specs.json "facts_of"):
 * a member of a supported generic target whose recorded facts are all those
 * of the generic target listing it. Its target is the generic's target with only
 * `gfx` replaced, so every fact has one home in this engine too. The generic
 * targets above are constexpr so these copies are made at compile time, never
 * by a static initialiser another translation unit could race. */
static constexpr rocke_arch_target_t facts_of(rocke_arch_target_t generic, const char* gfx)
{
    generic.gfx = gfx;
    return generic;
}

static constexpr rocke_arch_target_t k_target_gfx1030 = facts_of(k_target_rdna2_generic, "gfx1030");
static constexpr rocke_arch_target_t k_target_gfx1031 = facts_of(k_target_rdna2_generic, "gfx1031");
static constexpr rocke_arch_target_t k_target_gfx1032 = facts_of(k_target_rdna2_generic, "gfx1032");
static constexpr rocke_arch_target_t k_target_gfx1033 = facts_of(k_target_rdna2_generic, "gfx1033");
static constexpr rocke_arch_target_t k_target_gfx1034 = facts_of(k_target_rdna2_generic, "gfx1034");
static constexpr rocke_arch_target_t k_target_gfx1035 = facts_of(k_target_rdna2_generic, "gfx1035");
static constexpr rocke_arch_target_t k_target_gfx1036 = facts_of(k_target_rdna2_generic, "gfx1036");
static constexpr rocke_arch_target_t k_target_gfx1100 = facts_of(k_target_gfx11_generic, "gfx1100");
static constexpr rocke_arch_target_t k_target_gfx1101 = facts_of(k_target_gfx11_generic, "gfx1101");
static constexpr rocke_arch_target_t k_target_gfx1102 = facts_of(k_target_gfx11_generic, "gfx1102");
static constexpr rocke_arch_target_t k_target_gfx1103 = facts_of(k_target_gfx11_generic, "gfx1103");
static constexpr rocke_arch_target_t k_target_gfx1150 = facts_of(k_target_gfx11_generic, "gfx1150");
static constexpr rocke_arch_target_t k_target_gfx1151 = facts_of(k_target_gfx11_generic, "gfx1151");
static constexpr rocke_arch_target_t k_target_gfx1152 = facts_of(k_target_gfx11_generic, "gfx1152");
static constexpr rocke_arch_target_t k_target_gfx1153 = facts_of(k_target_gfx11_generic, "gfx1153");
static constexpr rocke_arch_target_t k_target_gfx1154 = facts_of(k_target_gfx11_generic, "gfx1154");
static constexpr rocke_arch_target_t k_target_gfx1200 = facts_of(k_target_gfx12_generic, "gfx1200");
static constexpr rocke_arch_target_t k_target_gfx1201 = facts_of(k_target_gfx12_generic, "gfx1201");

/* =========================================================================
 * Shared registry + known-arches (sorted by gfx token).
 * =========================================================================
 *
 * Python known_arches() returns tuple(sorted(specs)); sorted() on the gfx
 * strings yields "gfx10-3-generic", "gfx1030" .. "gfx1036",
 * "gfx11-generic", "gfx1100" .. "gfx1154", "gfx12-generic",
 * "gfx1200", "gfx1201", "gfx1250", "gfx908", "gfx90a", "gfx942", "gfx950".
 * ('-' (0x2D) < digits, so a generic name sorts before its family's
 * processors; digits < letters so "gfx908" sorts before "gfx90a"; '0' < '4' so
 * "gfx90a" sorts before "gfx942".)
 * The registry is kept in this same sorted order so rocke_known_arches can return
 * rocke_ati_known_arches directly.
 */

/* arch_specs.json "gemm" blocks (Python GemmCapabilities). */
static const int k_gemm_atoms_rdna[][3] = {{16, 16, 16}};
static const rocke_ati_gemm_caps_t k_gemm_rdna = {
    .wmma_atoms = k_gemm_atoms_rdna,
    .num_wmma_atoms = K_NUM(k_gemm_atoms_rdna),
};
static const int k_gemm_atoms_gfx1250[][3] = {{16, 16, 32}, {16, 16, 64}, {16, 16, 128}};
static const rocke_ati_gemm_caps_t k_gemm_gfx1250 = {
    .wmma_atoms = k_gemm_atoms_gfx1250,
    .num_wmma_atoms = K_NUM(k_gemm_atoms_gfx1250),
    .fp8_ab = true,
    .wmma_cshuffle = true,
    .cshuffle_lds_aliased = true,
};
static const rocke_ati_gemm_caps_t k_gemm_gfx950 = {
    .cshuffle_lds_aliased = true,
};

const rocke_ati_arch_row_t rocke_ati_arch_registry[] = {
    {"gfx10-3-generic", &k_target_rdna2_generic, NULL},
    {"gfx1030", &k_target_gfx1030, "gfx10-3-generic"},
    {"gfx1031", &k_target_gfx1031, "gfx10-3-generic"},
    {"gfx1032", &k_target_gfx1032, "gfx10-3-generic"},
    {"gfx1033", &k_target_gfx1033, "gfx10-3-generic"},
    {"gfx1034", &k_target_gfx1034, "gfx10-3-generic"},
    {"gfx1035", &k_target_gfx1035, "gfx10-3-generic"},
    {"gfx1036", &k_target_gfx1036, "gfx10-3-generic"},
    {"gfx11-generic", &k_target_gfx11_generic, NULL, &k_gemm_rdna},
    {"gfx1100", &k_target_gfx1100, "gfx11-generic"},
    {"gfx1101", &k_target_gfx1101, "gfx11-generic"},
    {"gfx1102", &k_target_gfx1102, "gfx11-generic"},
    {"gfx1103", &k_target_gfx1103, "gfx11-generic"},
    {"gfx1150", &k_target_gfx1150, "gfx11-generic"},
    {"gfx1151", &k_target_gfx1151, "gfx11-generic"},
    {"gfx1152", &k_target_gfx1152, "gfx11-generic"},
    {"gfx1153", &k_target_gfx1153, "gfx11-generic"},
    {"gfx1154", &k_target_gfx1154, "gfx11-generic"},
    {"gfx12-generic", &k_target_gfx12_generic, NULL, &k_gemm_rdna},
    {"gfx1200", &k_target_gfx1200, "gfx12-generic"},
    {"gfx1201", &k_target_gfx1201, "gfx12-generic"},
    {"gfx1250", &k_target_gfx1250, NULL, &k_gemm_gfx1250},
    {"gfx908", &k_target_gfx908},
    {"gfx90a", &k_target_gfx90a},
    {"gfx942", &k_target_gfx942},
    {"gfx950", &k_target_gfx950, NULL, &k_gemm_gfx950},
    {NULL, NULL}, /* terminator */
};

/* Rows before the NULL terminator, derived so a new row cannot be missed. */
const int rocke_ati_arch_registry_len = K_NUM(rocke_ati_arch_registry) - 1;

const char* const rocke_ati_known_arches[] = {
    "gfx10-3-generic", "gfx1030",       "gfx1031", "gfx1032", "gfx1033",       "gfx1034", "gfx1035",
    "gfx1036",         "gfx11-generic", "gfx1100", "gfx1101", "gfx1102",       "gfx1103", "gfx1150",
    "gfx1151",         "gfx1152",       "gfx1153", "gfx1154", "gfx12-generic", "gfx1200", "gfx1201",
    "gfx1250",         "gfx908",        "gfx90a",  "gfx942",  "gfx950",        NULL,
};

static_assert(K_NUM(rocke_ati_known_arches) == K_NUM(rocke_ati_arch_registry),
              "rocke_ati_known_arches must list exactly the registry's gfx tokens");

/* Mirror of arch_specs.json "generic_targets": each catalogued LLVM generic
 * processor followed by the concrete processors that load its code objects. */
static const char* const k_generic_gfx103_members[] = {
    "gfx1030",
    "gfx1031",
    "gfx1032",
    "gfx1033",
    "gfx1034",
    "gfx1035",
    "gfx1036",
    NULL,
};

static const char* const k_generic_gfx11_members[] = {
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1103",
    "gfx1150",
    "gfx1151",
    "gfx1152",
    "gfx1153",
    "gfx1154",
    NULL,
};

static const char* const k_generic_gfx12_members[] = {
    "gfx1200",
    "gfx1201",
    NULL,
};

const rocke_ati_generic_row_t rocke_ati_generic_targets[] = {
    {"gfx10-3-generic", k_generic_gfx103_members},
    {"gfx11-generic", k_generic_gfx11_members},
    {"gfx12-generic", k_generic_gfx12_members},
    {NULL, NULL}, /* terminator */
};
