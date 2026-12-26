// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * ir_ir_flow.c -- C99 port of the "ir_flow" bucket of rocke.core.ir:
 *   - cross-lane / dpp / permute + uniform-scalar helpers
 *   - transpose LDS reads
 *   - LDS pointer arithmetic + async/global DRAM->LDS
 *   - buffer rsrc + buffer loads/stores
 *   - barriers / scheduling hints
 *   - scf / cf control flow
 *
 * Pure C99 (libc only). All allocation goes through the builder arena via the
 * shared internal helpers (rocke_i_*); all error reporting goes through
 * rocke_i_set_err. Text/IR contract is rocke/ir.h -- no new IR types are invented.
 *
 * The shared helpers (rocke_i_op, rocke_i_op1, rocke_i_op0, rocke_i_attrs,
 * rocke_i_value_named, rocke_i_new_value, rocke_i_set_err, rocke_i_live, rocke_i_emit,
 * rocke_i_new_region, rocke_i_type_is, ...) are defined in bucket 0 (ir_core.c);
 * here we only call them via the internal header.
 */
#include "rocke/ir_internal.h"

#include <stdio.h>
#include <string.h>

/* ----- small local conveniences -------------------------------------------- */

/* Return true and leave the builder healthy if `t` is the i32 scalar. */
static bool rocke_flow_is_i32(const rocke_type_t* t)
{
    return rocke_i_type_is(t, "i32");
}

/* ============================ uniform / wave-scalar ====================== */

rocke_value_t* rocke_b_readfirstlane(rocke_ir_builder_t* b, rocke_value_t* v)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!v)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "readfirstlane: NULL operand");
    return rocke_i_op1(b, ROCKE_OP_TILE_READFIRSTLANE, &v, 1, v->type, NULL, "ufm");
}

rocke_value_t* rocke_b_pin_sgpr(rocke_ir_builder_t* b, rocke_value_t* v)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!v)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "pin_sgpr: NULL operand");
    return rocke_i_op1(b, ROCKE_OP_TILE_PIN_SGPR, &v, 1, v->type, NULL, "sgpr");
}

rocke_value_t* rocke_b_to_sgpr_u32(rocke_ir_builder_t* b, rocke_value_t* v)
{
    /* Convenience: pin_sgpr(readfirstlane(v)). */
    if(!rocke_i_live(b))
        return NULL;
    return rocke_b_pin_sgpr(b, rocke_b_readfirstlane(b, v));
}

rocke_value_t* rocke_b_lane_id(rocke_ir_builder_t* b)
{
    if(!rocke_i_live(b))
        return NULL;
    return rocke_i_op1(b, ROCKE_OP_TILE_LANE_ID, NULL, 0, rocke_i32(), NULL, "lane");
}

rocke_value_t* rocke_b_wave_all(rocke_ir_builder_t* b, rocke_value_t* predicate)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!predicate)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "wave_all: NULL predicate");
    return rocke_i_op1(b, ROCKE_OP_TILE_WAVE_ALL, &predicate, 1, rocke_i32(), NULL, "wave_all");
}

rocke_value_t* rocke_b_wave_any(rocke_ir_builder_t* b, rocke_value_t* predicate)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!predicate)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "wave_any: NULL predicate");
    return rocke_i_op1(b, ROCKE_OP_TILE_WAVE_ANY, &predicate, 1, rocke_i32(), NULL, "wave_any");
}

rocke_value_t* rocke_b_wave_ballot(rocke_ir_builder_t* b, rocke_value_t* predicate)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!predicate)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "wave_ballot: NULL predicate");
    return rocke_i_op1(b, ROCKE_OP_TILE_WAVE_BALLOT, &predicate, 1, rocke_i64(), NULL, "ballot");
}

/* ============================ cross-lane permute / dpp =================== */

rocke_value_t* rocke_b_ds_bpermute(rocke_ir_builder_t* b, rocke_value_t* addr, rocke_value_t* data)
{
    rocke_value_t* ops[2];
    if(!rocke_i_live(b))
        return NULL;
    if(!addr || !data)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "ds_bpermute: NULL operand");
    if(!rocke_flow_is_i32(addr->type) || !rocke_flow_is_i32(data->type))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "ds_bpermute requires i32 addr + i32 data");
    ops[0] = addr;
    ops[1] = data;
    return rocke_i_op1(b, ROCKE_OP_TILE_DS_BPERMUTE, ops, 2, rocke_i32(), NULL, "bp");
}

rocke_value_t*
    rocke_b_ds_bpermute_b64(rocke_ir_builder_t* b, rocke_value_t* addr, rocke_value_t* data)
{
    rocke_value_t* ops[2];
    if(!rocke_i_live(b))
        return NULL;
    if(!addr || !data)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "ds_bpermute_b64: NULL operand");
    if(!rocke_flow_is_i32(addr->type))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "ds_bpermute_b64 requires i32 addr");
    if(!rocke_i_type_is(data->type, "i64"))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "ds_bpermute_b64 requires i64 data");
    ops[0] = addr;
    ops[1] = data;
    return rocke_i_op1(b, ROCKE_OP_TILE_DS_BPERMUTE_B64, ops, 2, rocke_i64(), NULL, "bp64");
}

rocke_value_t* rocke_b_ds_swizzle_xor(rocke_ir_builder_t* b, rocke_value_t* data, int xor_mask)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return NULL;
    if(!data)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "ds_swizzle_xor: NULL data");
    if(!rocke_flow_is_i32(data->type))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "ds_swizzle_xor requires i32 data");
    if(!(xor_mask >= 1 && xor_mask <= 31))
        return (rocke_value_t*)rocke_i_set_err(
            b,
            ROCKE_ERR_VALUE,
            "ds_swizzle_xor xor_mask must be 1..31 (intra-32-lane), got %d",
            xor_mask);
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "xor_mask", (int64_t)xor_mask);
    return rocke_i_op1(b, ROCKE_OP_TILE_DS_SWIZZLE_XOR, &data, 1, rocke_i32(), &attrs, "sw");
}

rocke_value_t* rocke_b_ds_swizzle(rocke_ir_builder_t* b, rocke_value_t* data, int offset)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return NULL;
    if(!data)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "ds_swizzle: NULL data");
    if(!rocke_flow_is_i32(data->type))
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "ds_swizzle requires i32 data");
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "offset", (int64_t)((uint32_t)offset));
    return rocke_i_op1(b, ROCKE_OP_TILE_DS_SWIZZLE, &data, 1, rocke_i32(), &attrs, "dssw");
}

rocke_value_t* rocke_b_mov_dpp8(rocke_ir_builder_t* b, rocke_value_t* data, int sel)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return NULL;
    if(!data)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "mov_dpp8: NULL data");
    if(!rocke_i_type_is(data->type, "i32") && !rocke_i_type_is(data->type, "f32"))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "mov_dpp8 requires i32 or f32 data");
    if(sel < 0 || sel > 0xFFFFFF)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "mov_dpp8 sel must fit in 24 bits, got %d", sel);
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "sel", (int64_t)(sel & 0xFFFFFF));
    return rocke_i_op1(b, ROCKE_OP_TILE_MOV_DPP8, &data, 1, data->type, &attrs, "dpp8");
}

rocke_value_t*
    rocke_b_quad_perm(rocke_ir_builder_t* b, rocke_value_t* data, int p0, int p1, int p2, int p3)
{
    rocke_attr_map_t attrs;
    int ctrl;
    if(!rocke_i_live(b))
        return NULL;
    if(!data)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "quad_perm: NULL data");
    if(!rocke_flow_is_i32(data->type))
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "quad_perm requires i32 data");
    if(p0 < 0 || p0 > 3 || p1 < 0 || p1 > 3 || p2 < 0 || p2 > 3 || p3 < 0 || p3 > 3)
        return (rocke_value_t*)rocke_i_set_err(
            b,
            ROCKE_ERR_VALUE,
            "quad_perm lane selectors must be in 0..3, got [%d,%d,%d,%d]",
            p0,
            p1,
            p2,
            p3);
    ctrl = p0 | (p1 << 2) | (p2 << 4) | (p3 << 6);
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "ctrl", (int64_t)ctrl);
    return rocke_i_op1(b, ROCKE_OP_TILE_QUAD_PERM, &data, 1, rocke_i32(), &attrs, "qperm");
}

rocke_value_t* rocke_b_dpp_xor(rocke_ir_builder_t* b, rocke_value_t* data, int xor_mask)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return NULL;
    if(!data)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "dpp_xor: NULL data");
    if(!rocke_flow_is_i32(data->type))
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "dpp_xor requires i32 data");
    if(xor_mask < 1 || xor_mask > 15)
        return (rocke_value_t*)rocke_i_set_err(
            b,
            ROCKE_ERR_VALUE,
            "dpp_xor xor_mask must be 1..15 (intra-16-lane row), got %d",
            xor_mask);
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "xor_mask", (int64_t)xor_mask);
    return rocke_i_op1(b, ROCKE_OP_TILE_DPP_XOR, &data, 1, rocke_i32(), &attrs, "dppx");
}

rocke_value_t* rocke_b_warp_shuffle_xor_dpp(rocke_ir_builder_t* b, rocke_value_t* v, int lane_xor)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!v)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "warp_shuffle_xor_dpp: NULL operand");
    if(lane_xor < 1 || lane_xor > 15)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "warp_shuffle_xor_dpp lane_xor must be 1..15, got %d", lane_xor);
    if(rocke_i_type_is(v->type, "f32"))
    {
        rocke_value_t* v_i = rocke_b_bitcast(b, v, rocke_i32());
        rocke_value_t* r = rocke_b_dpp_xor(b, v_i, lane_xor);
        return rocke_b_bitcast(b, r, rocke_f32());
    }
    if(rocke_flow_is_i32(v->type))
        return rocke_b_dpp_xor(b, v, lane_xor);
    return (rocke_value_t*)rocke_i_set_err(
        b, ROCKE_ERR_VALUE, "warp_shuffle_xor_dpp: unsupported type %s", v->type->name);
}

int64_t rocke_i_dpp_xor_ctrl(int64_t xor_mask, bool has_row_xmask)
{
    /* Python rocke.core.ir.dpp_xor_ctrl / DPP_XOR_CTRL_NO_ROW_XMASK. Each
     * gfx9 entry is exactly lane i -> i ^ mask inside a 16-lane row. */
    if(xor_mask < 1 || xor_mask > 15)
        return -1;
    if(has_row_xmask)
        return 0x160 | xor_mask;
    switch(xor_mask)
    {
    case 1:
        return 0xB1; /* quad_perm [1, 0, 3, 2] */
    case 2:
        return 0x4E; /* quad_perm [2, 3, 0, 1] */
    case 3:
        return 0x1B; /* quad_perm [3, 2, 1, 0] */
    case 7:
        return 0x141; /* row_half_mirror */
    case 8:
        return 0x128; /* row_ror:8 */
    case 15:
        return 0x140; /* row_mirror */
    default:
        return -1;
    }
}

static bool flow_wave_reduce_allowed(const char* reduce_op, const char* ty)
{
    if(!reduce_op || !ty)
        return false;
    if(strcmp(ty, "f32") == 0)
        return strcmp(reduce_op, "fmax") == 0 || strcmp(reduce_op, "fadd") == 0;
    if(strcmp(ty, "i32") == 0)
        return strcmp(reduce_op, "add") == 0 || strcmp(reduce_op, "max") == 0
               || strcmp(reduce_op, "min") == 0;
    return false;
}

rocke_value_t* rocke_b_wave_reduce(rocke_ir_builder_t* b,
                                   rocke_value_t* v,
                                   const char* reduce_op,
                                   int strategy)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return NULL;
    if(!v)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "wave_reduce: NULL operand");
    if(!flow_wave_reduce_allowed(reduce_op, v->type->name))
        return (rocke_value_t*)rocke_i_set_err(b,
                                               ROCKE_ERR_VALUE,
                                               "wave_reduce unsupported pair reduce_op=%s type=%s",
                                               reduce_op ? reduce_op : "(null)",
                                               v->type->name ? v->type->name : "(null)");
    attrs = rocke_i_attrs(b);
    rocke_attr_set_str(b, &attrs, "reduce_op", reduce_op);
    rocke_attr_set_int(b, &attrs, "strategy", (int64_t)strategy);
    return rocke_i_op1(b, ROCKE_OP_TILE_WAVE_REDUCE, &v, 1, v->type, &attrs, "wred");
}

rocke_value_t* rocke_b_readlane(rocke_ir_builder_t* b, rocke_value_t* v, rocke_value_t* lane)
{
    rocke_value_t* ops[2];
    if(!rocke_i_live(b))
        return NULL;
    if(!v || !lane)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "readlane: NULL operand");
    if(!rocke_i_type_is(v->type, "i32") && !rocke_i_type_is(v->type, "f32"))
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "readlane supports i32 or f32");
    if(!rocke_flow_is_i32(lane->type))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "readlane lane index must be i32");
    ops[0] = v;
    ops[1] = lane;
    return rocke_i_op1(b, ROCKE_OP_TILE_READLANE, ops, 2, v->type, NULL, "rlane");
}

rocke_value_t* rocke_b_writelane(rocke_ir_builder_t* b,
                                 rocke_value_t* uniform_val,
                                 rocke_value_t* lane,
                                 rocke_value_t* passthrough)
{
    rocke_value_t* ops[3];
    if(!rocke_i_live(b))
        return NULL;
    if(!uniform_val || !lane || !passthrough)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "writelane: NULL operand");
    if(!rocke_i_type_is(uniform_val->type, "i32") && !rocke_i_type_is(uniform_val->type, "f32"))
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "writelane supports i32 or f32");
    if(passthrough->type != uniform_val->type)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "writelane passthrough must match uniform_val type");
    if(!rocke_flow_is_i32(lane->type))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "writelane lane index must be i32");
    ops[0] = uniform_val;
    ops[1] = lane;
    ops[2] = passthrough;
    return rocke_i_op1(b, ROCKE_OP_TILE_WRITELANE, ops, 3, uniform_val->type, NULL, "wlane");
}

rocke_value_t* rocke_b_permlane16(rocke_ir_builder_t* b,
                                  rocke_value_t* old,
                                  rocke_value_t* src0,
                                  rocke_value_t* src1,
                                  rocke_value_t* src2,
                                  bool fi,
                                  bool bound_ctrl)
{
    rocke_value_t* ops[4];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return NULL;
    if(!old || !src0 || !src1 || !src2)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "permlane16: NULL operand");
    if(!rocke_flow_is_i32(old->type) || !rocke_flow_is_i32(src0->type)
       || !rocke_flow_is_i32(src1->type) || !rocke_flow_is_i32(src2->type))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "permlane16 requires i32 operands");
    attrs = rocke_i_attrs(b);
    rocke_attr_set_bool(b, &attrs, "fi", fi);
    rocke_attr_set_bool(b, &attrs, "bound_ctrl", bound_ctrl);
    ops[0] = old;
    ops[1] = src0;
    ops[2] = src1;
    ops[3] = src2;
    return rocke_i_op1(b, ROCKE_OP_TILE_PERMLANE16, ops, 4, rocke_i32(), &attrs, "pl16");
}

rocke_value_t* rocke_b_permlane64(rocke_ir_builder_t* b, rocke_value_t* src)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!src)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "permlane64: NULL operand");
    if(!rocke_flow_is_i32(src->type))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "permlane64 requires i32 operand");
    return rocke_i_op1(b, ROCKE_OP_TILE_PERMLANE64, &src, 1, rocke_i32(), NULL, "pl64");
}

rocke_value_t* rocke_b_alignbyte(rocke_ir_builder_t* b,
                                 rocke_value_t* a,
                                 rocke_value_t* bb,
                                 rocke_value_t* shift)
{
    rocke_value_t* ops[3];
    if(!rocke_i_live(b))
        return NULL;
    if(!a || !bb || !shift)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "alignbyte: NULL operand");
    if(!rocke_flow_is_i32(a->type) || !rocke_flow_is_i32(bb->type)
       || !rocke_flow_is_i32(shift->type))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "alignbyte requires i32 operands");
    ops[0] = a;
    ops[1] = bb;
    ops[2] = shift;
    return rocke_i_op1(b, ROCKE_OP_TILE_ALIGNBYTE, ops, 3, rocke_i32(), NULL, "algn");
}

rocke_value_t* rocke_b_s_wqm(rocke_ir_builder_t* b, rocke_value_t* mask)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!mask)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "s_wqm: NULL mask");
    if(!rocke_i_type_is(mask->type, "i32") && !rocke_i_type_is(mask->type, "i64"))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "s_wqm requires i32 or i64 mask");
    return rocke_i_op1(b, ROCKE_OP_TILE_S_WQM, &mask, 1, mask->type, NULL, "wqm");
}

rocke_value_t* rocke_b_av_load_b128(rocke_ir_builder_t* b, rocke_value_t* ptr)
{
    const rocke_type_t* rty;
    if(!rocke_i_live(b))
        return NULL;
    if(!ptr)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "av_load_b128: NULL ptr");
    rty = rocke_vector_type(b, rocke_i32(), 4);
    if(!rty)
        return NULL;
    return rocke_i_op1(b, ROCKE_OP_TILE_AV_LOAD_B128, &ptr, 1, rty, NULL, "avld");
}

void rocke_b_av_store_b128(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* data)
{
    rocke_value_t* ops[2];
    if(!rocke_i_live(b))
        return;
    if(!ptr || !data)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "av_store_b128: NULL operand");
        return;
    }
    if(data->type->kind != ROCKE_TYPE_VECTOR || data->type->count != 4
       || !rocke_i_type_is(data->type->elem, "i32"))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "av_store_b128 requires <4 x i32> data");
        return;
    }
    ops[0] = ptr;
    ops[1] = data;
    rocke_i_op0(b, ROCKE_OP_TILE_AV_STORE_B128, ops, 2, NULL);
}

rocke_value_t* rocke_b_s_alloc_vgpr(rocke_ir_builder_t* b, int count)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return NULL;
    if(count <= 0)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "s_alloc_vgpr count must be positive");
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "count", (int64_t)count);
    return rocke_i_op1(b, ROCKE_OP_TILE_S_ALLOC_VGPR, NULL, 0, rocke_i32(), &attrs, "valloc");
}

rocke_value_t* rocke_b_mov_dpp(
    rocke_ir_builder_t* b, rocke_value_t* data, int row_shr, int row_shl, bool bound_ctrl)
{
    /* C ABI: exactly one of row_shr/row_shl must be >= 0 (other < 0 = unset). */
    rocke_attr_map_t attrs;
    bool has_shr, has_shl;
    int amt;
    if(!rocke_i_live(b))
        return NULL;
    if(!data)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "mov_dpp: NULL data");
    has_shr = (row_shr >= 0);
    has_shl = (row_shl >= 0);
    if(has_shr == has_shl)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "mov_dpp requires exactly one of row_shr / row_shl to be set");
    amt = has_shr ? row_shr : row_shl;
    if(!(amt == 1 || amt == 2 || amt == 4 || amt == 8 || amt == 15))
        return (rocke_value_t*)rocke_i_set_err(b,
                                               ROCKE_ERR_VALUE,
                                               "mov_dpp %s must be in {1,2,4,8,15}, got %d",
                                               has_shr ? "row_shr" : "row_shl",
                                               amt);
    if(!rocke_flow_is_i32(data->type))
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "mov_dpp requires i32 data");
    attrs = rocke_i_attrs(b);
    rocke_attr_set_bool(b, &attrs, "bound_ctrl", bound_ctrl);
    if(has_shr)
        rocke_attr_set_int(b, &attrs, "row_shr", (int64_t)row_shr);
    else
        rocke_attr_set_int(b, &attrs, "row_shl", (int64_t)row_shl);
    return rocke_i_op1(b, ROCKE_OP_TILE_MOV_DPP, &data, 1, rocke_i32(), &attrs, "dpp");
}

void rocke_b_permlane32_swap(rocke_ir_builder_t* b,
                             rocke_value_t* lo,
                             rocke_value_t* hi,
                             rocke_value_t** out_lo,
                             rocke_value_t** out_hi)
{
    rocke_value_t* ops[2];
    const rocke_type_t* rtys[2];
    rocke_op_t* op;
    if(out_lo)
        *out_lo = NULL;
    if(out_hi)
        *out_hi = NULL;
    if(!rocke_i_live(b))
        return;
    if(!lo || !hi)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "permlane32_swap: NULL operand");
        return;
    }
    if(!rocke_flow_is_i32(lo->type) || !rocke_flow_is_i32(hi->type))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "permlane32_swap requires i32 operands");
        return;
    }
    ops[0] = lo;
    ops[1] = hi;
    rtys[0] = rocke_i32();
    rtys[1] = rocke_i32();
    op = rocke_i_op(b, ROCKE_OP_TILE_PERMLANE32_SWAP, ops, 2, rtys, 2, NULL, NULL, 0, "psw", NULL);
    if(!op)
        return;
    if(out_lo)
        *out_lo = op->results[0];
    if(out_hi)
        *out_hi = op->results[1];
}

rocke_value_t* rocke_b_perm_b32(rocke_ir_builder_t* b,
                                rocke_value_t* src0,
                                rocke_value_t* src1,
                                rocke_value_t* sel)
{
    rocke_value_t* ops[3];
    if(!rocke_i_live(b))
        return NULL;
    if(!src0 || !src1 || !sel)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "perm_b32: NULL operand");
    if(!rocke_flow_is_i32(src0->type) || !rocke_flow_is_i32(src1->type)
       || !rocke_flow_is_i32(sel->type))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "perm_b32 requires i32 operands");
    ops[0] = src0;
    ops[1] = src1;
    ops[2] = sel;
    return rocke_i_op1(b, ROCKE_OP_TILE_PERM_B32, ops, 3, rocke_i32(), NULL, "perm");
}

rocke_value_t* rocke_b_permlanex16(rocke_ir_builder_t* b, rocke_value_t* v)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!v)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "permlanex16: NULL operand");
    if(!rocke_flow_is_i32(v->type))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "permlanex16 requires an i32 operand");
    return rocke_i_op1(b, ROCKE_OP_TILE_PERMLANEX16, &v, 1, rocke_i32(), NULL, "plx16");
}

rocke_value_t*
    rocke_b_byte_perm(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* bb, int64_t sel)
{
    rocke_value_t* ops[2];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return NULL;
    if(!a || !bb)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "byte_perm: NULL operand");
    if(!rocke_flow_is_i32(a->type) || !rocke_flow_is_i32(bb->type))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "byte_perm requires i32 operands");
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "sel", (int64_t)((uint64_t)sel & 0xFFFFFFFFu));
    ops[0] = a;
    ops[1] = bb;
    return rocke_i_op1(b, ROCKE_OP_TILE_BYTE_PERM, ops, 2, rocke_i32(), &attrs, "bperm");
}

rocke_value_t* rocke_b_warp_shuffle_xor(rocke_ir_builder_t* b, rocke_value_t* v, int lane_xor)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!v)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "warp_shuffle_xor: NULL operand");

    /* f64: split into two i32 halves and shuffle each on the 32-bit path. */
    if(rocke_i_type_is(v->type, "f64"))
    {
        rocke_value_t* halves = rocke_b_bitcast(b, v, rocke_vector_type(b, rocke_i32(), 2));
        rocke_value_t* parts[2];
        parts[0] = rocke_b_warp_shuffle_xor(b, rocke_b_vec_extract(b, halves, 0), lane_xor);
        parts[1] = rocke_b_warp_shuffle_xor(b, rocke_b_vec_extract(b, halves, 1), lane_xor);
        return rocke_b_bitcast(b, rocke_b_vec_pack(b, parts, 2, rocke_i32()), rocke_f64());
    }

    if(lane_xor >= 1 && lane_xor <= 31)
    {
        /* Intra-32-lane XOR -> ds_swizzle (1 LDS op, no addr-compute). */
        if(rocke_i_type_is(v->type, "f32"))
        {
            rocke_value_t* v_i = rocke_b_bitcast(b, v, rocke_i32());
            rocke_value_t* r = rocke_b_ds_swizzle_xor(b, v_i, lane_xor);
            return rocke_b_bitcast(b, r, rocke_f32());
        }
        if(rocke_flow_is_i32(v->type))
            return rocke_b_ds_swizzle_xor(b, v, lane_xor);
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "warp_shuffle_xor: unsupported type %s", v->type->name);
    }

    /* Wave-wide XOR (lane_xor >= 32): swizzle is intra-32-lane only, fall back
     * to ds_bpermute with an explicit per-lane source-lane address. */
    {
        rocke_value_t* lane = rocke_b_lane_id(b);
        rocke_value_t* xor_const = rocke_b_const_i32(b, (int64_t)lane_xor);
        /* Python uses result_name_hint="lxor"/"laddr" for these two ops (not the
         * default "xor"/"shl" of rocke_b_xor/rocke_b_shl), so emit via rocke_i_binop
         * with the matching hints to keep the SSA names byte-identical. */
        rocke_value_t* addr = rocke_i_binop(b, ROCKE_OP_ARITH_XOR, lane, xor_const, "lxor");
        rocke_value_t* addr_shl
            = rocke_i_binop(b, ROCKE_OP_ARITH_SHL, addr, rocke_b_const_i32(b, 2), "laddr");
        if(rocke_i_type_is(v->type, "f32"))
        {
            rocke_value_t* v_i = rocke_b_bitcast(b, v, rocke_i32());
            rocke_value_t* r = rocke_b_ds_bpermute(b, addr_shl, v_i);
            return rocke_b_bitcast(b, r, rocke_f32());
        }
        if(rocke_flow_is_i32(v->type))
            return rocke_b_ds_bpermute(b, addr_shl, v);
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "warp_shuffle_xor: unsupported type %s", v->type->name);
    }
}

/* ============================ transpose LDS reads ======================= */

/* Shared helper for the three ds_read_tr* ops: [smem, *indices] operands,
 * <count x dtype> result, attrs depend on the variant. */
static rocke_value_t* rocke_flow_ds_read_tr(rocke_ir_builder_t* b,
                                            rocke_opcode_t opcode,
                                            rocke_value_t* smem,
                                            rocke_value_t* const* indices,
                                            int num_indices,
                                            const rocke_type_t* dtype,
                                            int vec_count,
                                            const char* hint,
                                            bool attr_rank_elem)
{
    rocke_value_t** ops;
    const rocke_type_t* rty;
    rocke_attr_map_t attrs;
    int i;
    if(!smem)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "ds_read_tr: NULL smem");
    ops = (rocke_value_t**)rocke_arena_alloc(&b->arena,
                                             sizeof(rocke_value_t*) * (size_t)(num_indices + 1));
    if(!ops)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_OOM, "ds_read_tr: OOM");
    ops[0] = smem;
    for(i = 0; i < num_indices; ++i)
        ops[i + 1] = indices[i];
    rty = rocke_vector_type(b, dtype, vec_count);
    attrs = rocke_i_attrs(b);
    if(attr_rank_elem)
    {
        rocke_attr_set_int(b, &attrs, "rank", (int64_t)num_indices);
        rocke_attr_set_str(b, &attrs, "elem_type", dtype->name);
    }
    else
    {
        rocke_attr_set_str(b, &attrs, "dtype", dtype->name);
    }
    return rocke_i_op1(b, opcode, ops, num_indices + 1, rty, &attrs, hint);
}

rocke_value_t* rocke_b_ds_read_tr16_b64(rocke_ir_builder_t* b,
                                        rocke_value_t* smem,
                                        rocke_value_t* const* indices,
                                        int num_indices,
                                        const rocke_type_t* dtype)
{
    if(!rocke_i_live(b))
        return NULL;
    if(num_indices <= 0)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "ds_read_tr16_b64 needs at least one index");
    if(!dtype)
        dtype = rocke_f16();
    return rocke_flow_ds_read_tr(
        b, ROCKE_OP_TILE_DS_READ_TR16_B64, smem, indices, num_indices, dtype, 4, "dtr16", true);
}

rocke_value_t* rocke_b_ds_read_tr16_b128(rocke_ir_builder_t* b,
                                         rocke_value_t* smem,
                                         rocke_value_t* const* indices,
                                         int num_indices,
                                         const rocke_type_t* dtype)
{
    if(!rocke_i_live(b))
        return NULL;
    if(num_indices <= 0)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "ds_read_tr16_b128 needs at least one index");
    if(!dtype)
        dtype = rocke_f16();
    return rocke_flow_ds_read_tr(
        b, ROCKE_OP_TILE_DS_READ_TR16_B128, smem, indices, num_indices, dtype, 8, "dtr16w", true);
}

rocke_value_t* rocke_b_ds_read_tr_b8(rocke_ir_builder_t* b,
                                     rocke_value_t* smem,
                                     rocke_value_t* const* indices,
                                     int num_indices,
                                     const rocke_type_t* dtype)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!dtype)
        dtype = rocke_fp8e4m3();
    if(!rocke_i_type_is(dtype, "fp8e4m3") && !rocke_i_type_is(dtype, "bf8e5m2")
       && !rocke_i_type_is(dtype, "i8"))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "ds_read_tr_b8 expects fp8/bf8/i8 dtype, got %s", dtype->name);
    if(num_indices <= 0)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "ds_read_tr_b8 needs at least one index");
    return rocke_flow_ds_read_tr(
        b, ROCKE_OP_TILE_DS_READ_TR_B8, smem, indices, num_indices, dtype, 8, "dtr8", false);
}

/* ============================ LDS pointer arithmetic ==================== */

rocke_value_t* rocke_b_smem_addr_of(rocke_ir_builder_t* b, rocke_value_t* smem)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!smem)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "smem_addr_of: NULL smem");
    return rocke_i_op1(b, ROCKE_OP_TILE_SMEM_ADDR_OF, &smem, 1, rocke_i64(), NULL, "lds_addr");
}

rocke_value_t*
    rocke_b_smem_ptr_add(rocke_ir_builder_t* b, rocke_value_t* lds_addr, rocke_value_t* byte_off)
{
    rocke_value_t* ops[2];
    if(!rocke_i_live(b))
        return NULL;
    if(!lds_addr || !byte_off)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "smem_ptr_add: NULL operand");
    ops[0] = lds_addr;
    ops[1] = byte_off;
    return rocke_i_op1(b, ROCKE_OP_TILE_SMEM_PTR_ADD, ops, 2, rocke_i64(), NULL, "lds_addr");
}

rocke_value_t*
    rocke_b_global_addr_of(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* index)
{
    rocke_value_t* ops[2];
    if(!rocke_i_live(b))
        return NULL;
    if(!ptr || !index)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "global_addr_of: NULL operand");
    ops[0] = ptr;
    ops[1] = index;
    return rocke_i_op1(b, ROCKE_OP_TILE_GLOBAL_ADDR_OF, ops, 2, rocke_i64(), NULL, "gaddr");
}

void rocke_b_async_buffer_load_lds_addr(rocke_ir_builder_t* b,
                                        rocke_value_t* rsrc,
                                        rocke_value_t* lds_addr,
                                        rocke_value_t* voffset,
                                        rocke_value_t* soffset,
                                        int dwords,
                                        int coherency)
{
    rocke_value_t* ops[4];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!(dwords == 1 || dwords == 3 || dwords == 4))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "async_buffer_load_lds_addr dwords must be 1, 3, or 4 (got %d)",
                        dwords);
        return;
    }
    if(!(coherency >= 0 && coherency <= 3))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "coherency must be 0..3 (got %d)", coherency);
        return;
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "dwords", (int64_t)dwords);
    rocke_attr_set_int(b, &attrs, "aux", (int64_t)coherency);
    ops[0] = rsrc;
    ops[1] = lds_addr;
    ops[2] = voffset;
    ops[3] = soffset;
    rocke_i_op0(b, ROCKE_OP_TILE_ASYNC_BUFFER_LOAD_LDS_ADDR, ops, 4, &attrs);
}

void rocke_b_async_buffer_load_lds(rocke_ir_builder_t* b,
                                   rocke_value_t* rsrc,
                                   rocke_value_t* lds_ptr,
                                   rocke_value_t* voffset,
                                   rocke_value_t* soffset,
                                   int dwords,
                                   int coherency)
{
    rocke_value_t* ops[4];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!(dwords == 1 || dwords == 3 || dwords == 4))
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "async_buffer_load_lds dwords must be 1, 3, or 4 (got %d)", dwords);
        return;
    }
    if(!(coherency >= 0 && coherency <= 3))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "coherency must be 0..3 (got %d)", coherency);
        return;
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "dwords", (int64_t)dwords);
    rocke_attr_set_int(b, &attrs, "aux", (int64_t)coherency);
    ops[0] = rsrc;
    ops[1] = lds_ptr;
    ops[2] = voffset;
    ops[3] = soffset;
    rocke_i_op0(b, ROCKE_OP_TILE_ASYNC_BUFFER_LOAD_LDS, ops, 4, &attrs);
}

void rocke_b_buffer_load_lds_async(rocke_ir_builder_t* b,
                                   rocke_value_t* rsrc,
                                   rocke_value_t* lds_ptr,
                                   rocke_value_t* voffset,
                                   rocke_value_t* soffset,
                                   int dwords,
                                   int coherency)
{
    rocke_value_t* ops[4];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!(dwords == 1 || dwords == 3 || dwords == 4))
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "buffer_load_lds_async dwords must be 1, 3, or 4 (got %d)", dwords);
        return;
    }
    if(!(coherency >= 0 && coherency <= 3))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "coherency must be 0..3 (got %d)", coherency);
        return;
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "dwords", (int64_t)dwords);
    rocke_attr_set_int(b, &attrs, "aux", (int64_t)coherency);
    ops[0] = rsrc;
    ops[1] = lds_ptr;
    ops[2] = voffset;
    ops[3] = soffset;
    rocke_i_op0(b, ROCKE_OP_TILE_BUFFER_LOAD_LDS_ASYNC, ops, 4, &attrs);
}

void rocke_b_global_load_async_to_lds(rocke_ir_builder_t* b,
                                      rocke_value_t* src_ptr,
                                      rocke_value_t* src_index,
                                      rocke_value_t* lds_smem,
                                      rocke_value_t* const* lds_indices,
                                      int num_lds_indices,
                                      int width_bytes,
                                      int coherency,
                                      int offset_bytes)
{
    rocke_value_t* ops[3 + 8];
    rocke_attr_map_t attrs;
    int i;
    if(!rocke_i_live(b))
        return;
    if(!(width_bytes == 1 || width_bytes == 4 || width_bytes == 8 || width_bytes == 16))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "global_load_async_to_lds width_bytes must be 1, 4, 8, or 16 (got %d)",
                        width_bytes);
        return;
    }
    if(!(coherency >= 0 && coherency <= 3))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "coherency must be 0..3 (got %d)", coherency);
        return;
    }
    if(num_lds_indices < 0 || num_lds_indices > 8)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "global_load_async_to_lds: bad lds index rank %d", num_lds_indices);
        return;
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "width_bytes", (int64_t)width_bytes);
    rocke_attr_set_int(b, &attrs, "cpol", (int64_t)coherency);
    rocke_attr_set_int(b, &attrs, "offset_bytes", (int64_t)offset_bytes);
    ops[0] = src_ptr;
    ops[1] = src_index;
    ops[2] = lds_smem;
    for(i = 0; i < num_lds_indices; ++i)
        ops[3 + i] = lds_indices[i];
    rocke_i_op0(b, ROCKE_OP_TILE_GLOBAL_LOAD_ASYNC_TO_LDS, ops, 3 + num_lds_indices, &attrs);
}

static int rocke_i_is_local_ptr(const rocke_value_t* value)
{
    const rocke_type_t* type = value ? value->type : NULL;
    return type
           && ((type->kind == ROCKE_TYPE_SCALAR && type->scalar == ROCKE_SCALAR_I64)
               || (type->kind == ROCKE_TYPE_PTR && type->space
                   && strcmp(type->space, "local") == 0));
}

static int rocke_i_is_global_ptr(const rocke_value_t* value)
{
    const rocke_type_t* type = value ? value->type : NULL;
    return type && type->kind == ROCKE_TYPE_PTR && type->space
           && strcmp(type->space, "global") == 0;
}

static int rocke_i_check_cachepolicy(rocke_ir_builder_t* b, const char* op, int cachepolicy)
{
    if(cachepolicy < 0 || cachepolicy > 0x1F)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "%s cachepolicy must be in 0..31, got %d", op, cachepolicy);
        return 0;
    }
    return 1;
}

void rocke_b_global_store_async_from_lds(rocke_ir_builder_t* b,
                                         rocke_value_t* dst_ptr,
                                         rocke_value_t* lds_ptr,
                                         int width_bytes,
                                         int offset_bytes,
                                         int cachepolicy)
{
    rocke_value_t* ops[2];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!(width_bytes == 1 || width_bytes == 4 || width_bytes == 8 || width_bytes == 16))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "global_store_async_from_lds width_bytes must be 1, 4, 8, or 16 (got %d)",
                        width_bytes);
        return;
    }
    if(!rocke_i_is_global_ptr(dst_ptr))
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "global_store_async_from_lds dst_ptr must be a global pointer");
        return;
    }
    if(!rocke_i_is_local_ptr(lds_ptr))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "global_store_async_from_lds local pointer must be i64 from "
                        "smem_addr_of or ptr<...,local>");
        return;
    }
    if(!rocke_i_check_cachepolicy(b, "global_store_async_from_lds", cachepolicy))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "width_bytes", width_bytes);
    rocke_attr_set_int(b, &attrs, "offset_bytes", offset_bytes);
    rocke_attr_set_int(b, &attrs, "cachepolicy", cachepolicy);
    ops[0] = dst_ptr;
    ops[1] = lds_ptr;
    rocke_i_op0(b, ROCKE_OP_TILE_GLOBAL_STORE_ASYNC_FROM_LDS, ops, 2, &attrs);
}

rocke_value_t* rocke_b_global_load_tr16_b128(rocke_ir_builder_t* b,
                                             rocke_value_t* src_ptr,
                                             const rocke_type_t* dtype)
{
    rocke_attr_map_t attrs;
    const rocke_type_t* result_type;
    if(!rocke_i_live(b))
        return NULL;
    if(!rocke_i_is_global_ptr(src_ptr))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "global_load_tr16_b128 src_ptr must be a global pointer");
    if(!dtype
       || !(dtype->scalar == ROCKE_SCALAR_F16 || dtype->scalar == ROCKE_SCALAR_BF16
            || dtype->scalar == ROCKE_SCALAR_I16))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "global_load_tr16_b128 dtype must be f16/bf16/i16");
    result_type = rocke_vector_type(b, dtype, 8);
    attrs = rocke_i_attrs(b);
    rocke_attr_set_str(b, &attrs, "dtype", dtype->name);
    return rocke_i_op1(
        b, ROCKE_OP_TILE_GLOBAL_LOAD_TR16_B128, &src_ptr, 1, result_type, &attrs, "gtr");
}

static int rocke_i_check_tensor_group(
    rocke_ir_builder_t* b, const char* op, const char* field, rocke_value_t* value, int lanes)
{
    const rocke_type_t* type = value ? value->type : NULL;
    if(!type || type->kind != ROCKE_TYPE_VECTOR || type->count != lanes || !type->elem
       || type->elem->scalar != ROCKE_SCALAR_I32)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s %s must be vec<i32x%d>", op, field, lanes);
        return 0;
    }
    return 1;
}

static void rocke_b_tensor_lds_transfer(rocke_ir_builder_t* b,
                                        rocke_opcode_t opcode,
                                        const char* name,
                                        rocke_value_t* d0,
                                        rocke_value_t* d1,
                                        rocke_value_t* d2,
                                        rocke_value_t* d3,
                                        rocke_value_t* d4,
                                        int cachepolicy)
{
    rocke_value_t* ops[5] = {d0, d1, d2, d3, d4};
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_check_tensor_group(b, name, "d0", d0, 4)
       || !rocke_i_check_tensor_group(b, name, "d1", d1, 8)
       || !rocke_i_check_tensor_group(b, name, "d2", d2, 4)
       || !rocke_i_check_tensor_group(b, name, "d3", d3, 4)
       || !rocke_i_check_tensor_group(b, name, "d4", d4, 8)
       || !rocke_i_check_cachepolicy(b, name, cachepolicy))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "cachepolicy", cachepolicy);
    rocke_i_op0(b, opcode, ops, 5, &attrs);
}

void rocke_b_tensor_load_to_lds(rocke_ir_builder_t* b,
                                rocke_value_t* d0,
                                rocke_value_t* d1,
                                rocke_value_t* d2,
                                rocke_value_t* d3,
                                rocke_value_t* d4,
                                int cachepolicy)
{
    rocke_b_tensor_lds_transfer(
        b, ROCKE_OP_TILE_TENSOR_LOAD_TO_LDS, "tensor_load_to_lds", d0, d1, d2, d3, d4, cachepolicy);
}

void rocke_b_tensor_store_from_lds(rocke_ir_builder_t* b,
                                   rocke_value_t* d0,
                                   rocke_value_t* d1,
                                   rocke_value_t* d2,
                                   rocke_value_t* d3,
                                   rocke_value_t* d4,
                                   int cachepolicy)
{
    rocke_b_tensor_lds_transfer(b,
                                ROCKE_OP_TILE_TENSOR_STORE_FROM_LDS,
                                "tensor_store_from_lds",
                                d0,
                                d1,
                                d2,
                                d3,
                                d4,
                                cachepolicy);
}

void rocke_b_global_load_lds(rocke_ir_builder_t* b,
                             rocke_value_t* src_ptr,
                             rocke_value_t* byte_off,
                             rocke_value_t* lds_addr,
                             int size_bytes,
                             int coherency)
{
    rocke_value_t* ops[3];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!(size_bytes == 1 || size_bytes == 2 || size_bytes == 4 || size_bytes == 12
         || size_bytes == 16))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "global_load_lds size_bytes must be 1, 2, 4, 12, or 16 (got %d)",
                        size_bytes);
        return;
    }
    if(!(coherency >= 0 && coherency <= 3))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "coherency must be 0..3 (got %d)", coherency);
        return;
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "size_bytes", (int64_t)size_bytes);
    rocke_attr_set_int(b, &attrs, "aux", (int64_t)coherency);
    ops[0] = src_ptr;
    ops[1] = byte_off;
    ops[2] = lds_addr;
    rocke_i_op0(b, ROCKE_OP_TILE_GLOBAL_LOAD_LDS, ops, 3, &attrs);
}

/* ============================ global ptr + buffer rsrc ================== */

rocke_value_t*
    rocke_b_global_ptr_add(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* byte_off)
{
    rocke_value_t* ops[2];
    if(!rocke_i_live(b))
        return NULL;
    if(!ptr || !byte_off)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "global_ptr_add: NULL operand");
    ops[0] = ptr;
    ops[1] = byte_off;
    return rocke_i_op1(b, ROCKE_OP_TILE_GLOBAL_PTR_ADD, ops, 2, ptr->type, NULL, "gptr");
}

rocke_value_t*
    rocke_b_global_ptr_offset(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* byte_off)
{
    rocke_value_t* ops[2];
    char err[256];
    if(!rocke_i_live(b))
        return NULL;
    if(!ptr || !byte_off)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "global_ptr_offset: NULL operand");
    if(const char* error
       = rocke_i_global_ptr_offset_error(ptr->type, byte_off->type, NULL, err, sizeof err))
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", error);
    ops[0] = ptr;
    ops[1] = byte_off;
    return rocke_i_op1(b, ROCKE_OP_TILE_GLOBAL_PTR_OFFSET, ops, 2, ptr->type, NULL, "gptr");
}

rocke_value_t* rocke_b_global_ptr_to_i64(rocke_ir_builder_t* b, rocke_value_t* ptr)
{
    char err[256];
    if(!rocke_i_live(b))
        return NULL;
    if(!ptr)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "global_ptr_to_i64: NULL operand");
    if(const char* error = rocke_i_global_ptr_to_i64_error(ptr->type, NULL, err, sizeof err))
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", error);
    return rocke_i_op1(b, ROCKE_OP_TILE_GLOBAL_PTR_TO_I64, &ptr, 1, rocke_i64(), NULL, "gaddr");
}

rocke_value_t*
    rocke_b_buffer_rsrc(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* num_bytes)
{
    rocke_value_t* ops[2];
    const rocke_type_t* rty;
    if(!rocke_i_live(b))
        return NULL;
    if(!ptr || !num_bytes)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "buffer_rsrc: NULL operand");
    rty = rocke_vector_type(b, rocke_i32(), 4);
    ops[0] = ptr;
    ops[1] = num_bytes;
    return rocke_i_op1(b, ROCKE_OP_TILE_BUFFER_RSRC, ops, 2, rty, NULL, "rsrc");
}

rocke_value_t* rocke_b_buffer_load_vN_f16(rocke_ir_builder_t* b,
                                          rocke_value_t* rsrc,
                                          rocke_value_t* voffset,
                                          rocke_value_t* soffset,
                                          int dwords)
{
    rocke_value_t* ops[3];
    const rocke_type_t* rty;
    rocke_attr_map_t attrs;
    int halves;
    char hint[16];
    if(!rocke_i_live(b))
        return NULL;
    if(!(dwords == 1 || dwords == 2 || dwords == 4))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "buffer_load dwords must be 1, 2, or 4 (got %d)", dwords);
    halves = dwords * 2;
    rty = rocke_vector_type(b, rocke_f16(), halves);
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "dwords", (int64_t)dwords);
    /* result_name_hint = f"bl{halves}" */
    snprintf(hint, sizeof(hint), "bl%d", halves);
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    return rocke_i_op1(b, ROCKE_OP_TILE_BUFFER_LOAD_VN_F16, ops, 3, rty, &attrs, hint);
}

/* Dtype-generic vectorised buffer load (Python IRBuilder.buffer_load_vN): any
 * scalar whose width is whole bytes, n elements moving 1, 2, 4, 8 or 16 bytes;
 * the result is <n x dtype>. Attrs: dwords for a whole-dword access, then
 * elem_type, in the Python builder's order. */
rocke_value_t* rocke_b_buffer_load_vN(rocke_ir_builder_t* b,
                                      rocke_value_t* rsrc,
                                      rocke_value_t* voffset,
                                      rocke_value_t* soffset,
                                      const rocke_type_t* dtype,
                                      int n)
{
    rocke_value_t* ops[3];
    rocke_attr_map_t attrs;
    int nbytes;
    char err[ROCKE_ERR_MSG_CAP];
    char hint[16];
    if(!rocke_i_live(b))
        return NULL;
    if(!rsrc || !voffset || !soffset || !dtype)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "buffer_load_vN: NULL operand");
    nbytes = rocke_i_buffer_access_bytes("buffer_load_vN", dtype, n, err, sizeof(err));
    if(nbytes == 0)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", err);
    attrs = rocke_i_attrs(b);
    if(nbytes >= 4)
        rocke_attr_set_int(b, &attrs, "dwords", (int64_t)(nbytes / 4));
    rocke_attr_set_str(b, &attrs, "elem_type", dtype->name);
    /* result_name_hint = f"bl{n}" */
    snprintf(hint, sizeof(hint), "bl%d", n);
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    return rocke_i_op1(
        b, ROCKE_OP_TILE_BUFFER_LOAD_VN, ops, 3, rocke_vector_type(b, dtype, n), &attrs, hint);
}

rocke_value_t* rocke_b_buffer_load_f16(rocke_ir_builder_t* b,
                                       rocke_value_t* rsrc,
                                       rocke_value_t* voffset,
                                       rocke_value_t* soffset)
{
    rocke_value_t* ops[3];
    if(!rocke_i_live(b))
        return NULL;
    if(!rsrc || !voffset || !soffset)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "buffer_load_f16: NULL operand");
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    return rocke_i_op1(b, ROCKE_OP_TILE_BUFFER_LOAD_F16, ops, 3, rocke_f16(), NULL, "bl1");
}

/* D16-form scalar half buffer load: ``raw.ptr.buffer.load.f16`` returns
 * ``half`` directly (no i16 bitcast). Port of Python
 * IRBuilder.buffer_load_f16_d16 / the pinned PR9710
 * tile.buffer_load_f16_d16 op. */
rocke_value_t* rocke_b_buffer_load_f16_d16(rocke_ir_builder_t* b,
                                           rocke_value_t* rsrc,
                                           rocke_value_t* voffset,
                                           rocke_value_t* soffset)
{
    rocke_value_t* ops[3];
    if(!rocke_i_live(b))
        return NULL;
    if(!rsrc || !voffset || !soffset)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "buffer_load_f16_d16: NULL operand");
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    return rocke_i_op1(b, ROCKE_OP_TILE_BUFFER_LOAD_F16_D16, ops, 3, rocke_f16(), NULL, "bld16");
}

static int rocke_i_check_cachepolicy(rocke_ir_builder_t* b, const char* op, int cachepolicy);

/* Python IRBuilder.buffer_load: one f16 / bf16 / f32 / i32 element. */
rocke_value_t* rocke_b_buffer_load(rocke_ir_builder_t* b,
                                   rocke_value_t* rsrc,
                                   rocke_value_t* voffset,
                                   rocke_value_t* soffset,
                                   const rocke_type_t* dtype)
{
    rocke_value_t* ops[3];
    rocke_attr_map_t attrs;
    const char* name;
    if(!rocke_i_live(b))
        return NULL;
    if(!rsrc || !voffset || !soffset || !dtype)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "buffer_load: NULL operand");
    name = dtype->name;
    if(dtype->kind != ROCKE_TYPE_SCALAR
       || (strcmp(name, "f16") != 0 && strcmp(name, "bf16") != 0 && strcmp(name, "f32") != 0
           && strcmp(name, "i32") != 0))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "buffer_load: unsupported dtype '%s'", name);
    attrs = rocke_i_attrs(b);
    rocke_attr_set_str(b, &attrs, "elem_type", name);
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    return rocke_i_op1(b, ROCKE_OP_TILE_BUFFER_LOAD, ops, 3, dtype, &attrs, "bl1");
}

void rocke_b_buffer_store_vN_f16(rocke_ir_builder_t* b,
                                 rocke_value_t* rsrc,
                                 rocke_value_t* voffset,
                                 rocke_value_t* soffset,
                                 rocke_value_t* value,
                                 int dwords)
{
    rocke_b_buffer_store_vN_f16_ex(b, rsrc, voffset, soffset, value, dwords, 0);
}

void rocke_b_buffer_store_vN_f16_ex(rocke_ir_builder_t* b,
                                    rocke_value_t* rsrc,
                                    rocke_value_t* voffset,
                                    rocke_value_t* soffset,
                                    rocke_value_t* value,
                                    int dwords,
                                    int cachepolicy)
{
    rocke_value_t* ops[4];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!(dwords == 1 || dwords == 2 || dwords == 4))
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "buffer_store dwords must be 1, 2, or 4 (got %d)", dwords);
        return;
    }
    if(!rocke_i_check_cachepolicy(b, "buffer_store_vN_f16", cachepolicy))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "dwords", (int64_t)dwords);
    if(cachepolicy)
        rocke_attr_set_int(b, &attrs, "cachepolicy", (int64_t)cachepolicy);
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    ops[3] = value;
    rocke_i_op0(b, ROCKE_OP_TILE_BUFFER_STORE_VN_F16, ops, 4, &attrs);
}

void rocke_b_buffer_store_f16(rocke_ir_builder_t* b,
                              rocke_value_t* rsrc,
                              rocke_value_t* voffset,
                              rocke_value_t* soffset,
                              rocke_value_t* value)
{
    rocke_b_buffer_store_f16_ex(b, rsrc, voffset, soffset, value, 0);
}

void rocke_b_buffer_store_f16_ex(rocke_ir_builder_t* b,
                                 rocke_value_t* rsrc,
                                 rocke_value_t* voffset,
                                 rocke_value_t* soffset,
                                 rocke_value_t* value,
                                 int cachepolicy)
{
    rocke_value_t* ops[4];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_check_cachepolicy(b, "buffer_store_f16", cachepolicy))
        return;
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    ops[3] = value;
    if(!cachepolicy)
    {
        rocke_i_op0(b, ROCKE_OP_TILE_BUFFER_STORE_F16, ops, 4, NULL);
        return;
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "cachepolicy", (int64_t)cachepolicy);
    rocke_i_op0(b, ROCKE_OP_TILE_BUFFER_STORE_F16, ops, 4, &attrs);
}

rocke_value_t* rocke_b_buffer_load_bf16(rocke_ir_builder_t* b,
                                        rocke_value_t* rsrc,
                                        rocke_value_t* voffset,
                                        rocke_value_t* soffset)
{
    rocke_value_t* ops[3];
    if(!rocke_i_live(b))
        return NULL;
    if(!rsrc || !voffset || !soffset)
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "buffer_load_bf16: NULL operand");
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    return rocke_i_op1(b, ROCKE_OP_TILE_BUFFER_LOAD_BF16, ops, 3, rocke_bf16(), NULL, "bl1");
}

rocke_value_t* rocke_b_buffer_load_vN_bf16(rocke_ir_builder_t* b,
                                           rocke_value_t* rsrc,
                                           rocke_value_t* voffset,
                                           rocke_value_t* soffset,
                                           int dwords)
{
    rocke_value_t* ops[3];
    const rocke_type_t* rty;
    rocke_attr_map_t attrs;
    int halves;
    char hint[16];
    if(!rocke_i_live(b))
        return NULL;
    if(!(dwords == 1 || dwords == 2 || dwords == 4))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "buffer_load dwords must be 1, 2, or 4 (got %d)", dwords);
    halves = dwords * 2;
    rty = rocke_vector_type(b, rocke_bf16(), halves);
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "dwords", (int64_t)dwords);
    snprintf(hint, sizeof(hint), "bl%d", halves);
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    return rocke_i_op1(b, ROCKE_OP_TILE_BUFFER_LOAD_VN_BF16, ops, 3, rty, &attrs, hint);
}

void rocke_b_buffer_store_bf16(rocke_ir_builder_t* b,
                               rocke_value_t* rsrc,
                               rocke_value_t* voffset,
                               rocke_value_t* soffset,
                               rocke_value_t* value)
{
    rocke_b_buffer_store_bf16_ex(b, rsrc, voffset, soffset, value, 0);
}

void rocke_b_buffer_store_bf16_ex(rocke_ir_builder_t* b,
                                  rocke_value_t* rsrc,
                                  rocke_value_t* voffset,
                                  rocke_value_t* soffset,
                                  rocke_value_t* value,
                                  int cachepolicy)
{
    rocke_value_t* ops[4];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_check_cachepolicy(b, "buffer_store_bf16", cachepolicy))
        return;
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    ops[3] = value;
    if(!cachepolicy)
    {
        rocke_i_op0(b, ROCKE_OP_TILE_BUFFER_STORE_BF16, ops, 4, NULL);
        return;
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "cachepolicy", (int64_t)cachepolicy);
    rocke_i_op0(b, ROCKE_OP_TILE_BUFFER_STORE_BF16, ops, 4, &attrs);
}

void rocke_b_buffer_store_vN_bf16(rocke_ir_builder_t* b,
                                  rocke_value_t* rsrc,
                                  rocke_value_t* voffset,
                                  rocke_value_t* soffset,
                                  rocke_value_t* value,
                                  int dwords)
{
    rocke_b_buffer_store_vN_bf16_ex(b, rsrc, voffset, soffset, value, dwords, 0);
}

void rocke_b_buffer_store_vN_bf16_ex(rocke_ir_builder_t* b,
                                     rocke_value_t* rsrc,
                                     rocke_value_t* voffset,
                                     rocke_value_t* soffset,
                                     rocke_value_t* value,
                                     int dwords,
                                     int cachepolicy)
{
    rocke_value_t* ops[4];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!(dwords == 1 || dwords == 2 || dwords == 4))
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "buffer_store_vN_bf16 dwords must be 1, 2, or 4 (got %d)", dwords);
        return;
    }
    if(!rocke_i_check_cachepolicy(b, "buffer_store_vN_bf16", cachepolicy))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "dwords", (int64_t)dwords);
    if(cachepolicy)
        rocke_attr_set_int(b, &attrs, "cachepolicy", (int64_t)cachepolicy);
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    ops[3] = value;
    rocke_i_op0(b, ROCKE_OP_TILE_BUFFER_STORE_VN_BF16, ops, 4, &attrs);
}

void rocke_b_buffer_store_f32(rocke_ir_builder_t* b,
                              rocke_value_t* rsrc,
                              rocke_value_t* voffset,
                              rocke_value_t* soffset,
                              rocke_value_t* value)
{
    rocke_value_t* ops[4];
    if(!rocke_i_live(b))
        return;
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    ops[3] = value;
    rocke_i_op0(b, ROCKE_OP_TILE_BUFFER_STORE_F32, ops, 4, NULL);
}

void rocke_b_buffer_atomic_fadd_f32(rocke_ir_builder_t* b,
                                    rocke_value_t* rsrc,
                                    rocke_value_t* voffset,
                                    rocke_value_t* soffset,
                                    rocke_value_t* value,
                                    int cachepolicy)
{
    rocke_value_t* ops[4];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(cachepolicy < 0 || cachepolicy > 0x1F)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "buffer_atomic_fadd_f32 cachepolicy must be in 0..31, got %d",
                        cachepolicy);
        return;
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "cachepolicy", (int64_t)cachepolicy);
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    ops[3] = value;
    rocke_i_op0(b, ROCKE_OP_TILE_BUFFER_ATOMIC_FADD_F32, ops, 4, &attrs);
}

void rocke_b_buffer_store_vN_f32(rocke_ir_builder_t* b,
                                 rocke_value_t* rsrc,
                                 rocke_value_t* voffset,
                                 rocke_value_t* soffset,
                                 rocke_value_t* value,
                                 int n)
{
    rocke_value_t* ops[4];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!(n == 1 || n == 2 || n == 4))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "buffer_store_vN_f32 n must be 1, 2, or 4 (got %d)", n);
        return;
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "dwords", (int64_t)n);
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    ops[3] = value;
    rocke_i_op0(b, ROCKE_OP_TILE_BUFFER_STORE_VN_F32, ops, 4, &attrs);
}

/* Dtype-generic vectorised buffer store (Python IRBuilder.buffer_store_vN). */
void rocke_b_buffer_store_vN(rocke_ir_builder_t* b,
                             rocke_value_t* rsrc,
                             rocke_value_t* voffset,
                             rocke_value_t* soffset,
                             rocke_value_t* value)
{
    rocke_value_t* ops[4];
    char err[ROCKE_ERR_MSG_CAP];
    if(!rocke_i_live(b))
        return;
    if(!rsrc || !voffset || !soffset || !value)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "buffer_store_vN: NULL operand");
        return;
    }
    if(rocke_i_buffer_vector_bytes("buffer_store_vN", "value", value->type, err, sizeof(err)) == 0)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", err);
        return;
    }
    ops[0] = rsrc;
    ops[1] = voffset;
    ops[2] = soffset;
    ops[3] = value;
    rocke_i_op0(b, ROCKE_OP_TILE_BUFFER_STORE_VN, ops, 4, NULL);
}

/* ============================ barriers / scheduling ===================== */

void rocke_b_sync(rocke_ir_builder_t* b)
{
    if(!rocke_i_live(b))
        return;
    rocke_i_op0(b, ROCKE_OP_TILE_SYNC, NULL, 0, NULL);
}

void rocke_b_s_barrier_bare(rocke_ir_builder_t* b)
{
    if(!rocke_i_live(b))
        return;
    rocke_i_op0(b, ROCKE_OP_TILE_S_BARRIER_BARE, NULL, 0, NULL);
}

/* Python sync / sync_lds_only / s_barrier_bare(fence=mode): the same op with
 * the string attr fence=mode ("compiler" or "workgroup"; NULL or "none" is the
 * plain barrier). */
static void rocke_i_fenced_barrier(rocke_ir_builder_t* b, rocke_opcode_t opcode, const char* mode)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!mode || strcmp(mode, "none") == 0)
    {
        rocke_i_op0(b, opcode, NULL, 0, NULL);
        return;
    }
    if(strcmp(mode, "compiler") != 0 && strcmp(mode, "workgroup") != 0)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "barrier fence '%s' not in ('compiler', 'workgroup')", mode);
        return;
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_str(b, &attrs, "fence", mode);
    rocke_i_op0(b, opcode, NULL, 0, &attrs);
}

void rocke_b_sync_fence(rocke_ir_builder_t* b, const char* mode)
{
    rocke_i_fenced_barrier(b, ROCKE_OP_TILE_SYNC, mode);
}

void rocke_b_sync_lds_only_fence(rocke_ir_builder_t* b, const char* mode)
{
    rocke_i_fenced_barrier(b, ROCKE_OP_TILE_SYNC_LDS_ONLY, mode);
}

void rocke_b_s_barrier_bare_fence(rocke_ir_builder_t* b, const char* mode)
{
    rocke_i_fenced_barrier(b, ROCKE_OP_TILE_S_BARRIER_BARE, mode);
}

void rocke_b_sync_half_block(rocke_ir_builder_t* b, rocke_value_t* half_selector)
{
    if(!rocke_i_live(b))
        return;
    if(!half_selector)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "sync_half_block: NULL selector");
        return;
    }
    rocke_i_op0(b, ROCKE_OP_TILE_SYNC_HALF_BLOCK, &half_selector, 1, NULL);
}

void rocke_b_sync_lds_only(rocke_ir_builder_t* b)
{
    if(!rocke_i_live(b))
        return;
    rocke_i_op0(b, ROCKE_OP_TILE_SYNC_LDS_ONLY, NULL, 0, NULL);
}

void rocke_b_s_waitcnt(rocke_ir_builder_t* b, int vmcnt, int lgkmcnt, int expcnt)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "vmcnt", (int64_t)vmcnt);
    rocke_attr_set_int(b, &attrs, "lgkmcnt", (int64_t)lgkmcnt);
    rocke_attr_set_int(b, &attrs, "expcnt", (int64_t)expcnt);
    rocke_i_op0(b, ROCKE_OP_TILE_S_WAITCNT, NULL, 0, &attrs);
}

/* Range-check an immediate the intrinsic declares as i16 (Python _check_u16).
 * LLVM truncates a too-wide immediate silently (i16 70000 becomes i16 4464),
 * turning an out-of-range wait count into a WRONG wait count with no
 * diagnostic. Record the error instead; masking would be equally silent. */
static int rocke_i_check_u16(rocke_ir_builder_t* b, const char* op, const char* field, int value)
{
    if(value < 0 || value > 0xFFFF)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "%s %s must fit an unsigned i16 (0..65535), got %d",
                        op,
                        field,
                        value);
        return 0;
    }
    return 1;
}

void rocke_b_s_wait_asynccnt(rocke_ir_builder_t* b, int n)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_check_u16(b, "s_wait_asynccnt", "n", n))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "n", (int64_t)n);
    rocke_i_op0(b, ROCKE_OP_TILE_S_WAIT_ASYNCCNT, NULL, 0, &attrs);
}

void rocke_b_s_wait_tensorcnt(rocke_ir_builder_t* b, int n)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_check_u16(b, "s_wait_tensorcnt", "n", n))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "n", n);
    rocke_i_op0(b, ROCKE_OP_TILE_S_WAIT_TENSORCNT, NULL, 0, &attrs);
}

void rocke_b_s_barrier_signal(rocke_ir_builder_t* b, uint32_t barrier_type)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "barrier_type", barrier_type);
    rocke_i_op0(b, ROCKE_OP_TILE_S_BARRIER_SIGNAL, NULL, 0, &attrs);
}

static void rocke_b_s_barrier_u16(rocke_ir_builder_t* b,
                                  rocke_opcode_t opcode,
                                  const char* name,
                                  int barrier_type)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_check_u16(b, name, "barrier_type", barrier_type))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "barrier_type", barrier_type);
    rocke_i_op0(b, opcode, NULL, 0, &attrs);
}

void rocke_b_s_barrier_wait(rocke_ir_builder_t* b, int barrier_type)
{
    rocke_b_s_barrier_u16(b, ROCKE_OP_TILE_S_BARRIER_WAIT, "s_barrier_wait", barrier_type);
}

static int rocke_i_check_i32_value(rocke_ir_builder_t* b,
                                   const char* op,
                                   const char* field,
                                   rocke_value_t* value)
{
    if(!value || !value->type || value->type->kind != ROCKE_TYPE_SCALAR
       || value->type->scalar != ROCKE_SCALAR_I32)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s %s must be i32", op, field);
        return 0;
    }
    return 1;
}

static void rocke_b_named_barrier_two(rocke_ir_builder_t* b,
                                      rocke_opcode_t opcode,
                                      const char* name,
                                      rocke_value_t* barrier,
                                      rocke_value_t* member_count)
{
    rocke_value_t* ops[2] = {barrier, member_count};
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_is_local_ptr(barrier))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "%s local pointer must be i64 from smem_addr_of or ptr<...,local>",
                        name);
        return;
    }
    if(!rocke_i_check_i32_value(b, name, "member_count", member_count))
        return;
    rocke_i_op0(b, opcode, ops, 2, NULL);
}

void rocke_b_s_barrier_init(rocke_ir_builder_t* b,
                            rocke_value_t* barrier,
                            rocke_value_t* member_count)
{
    rocke_b_named_barrier_two(
        b, ROCKE_OP_TILE_S_BARRIER_INIT, "s_barrier_init", barrier, member_count);
}

void rocke_b_s_barrier_signal_var(rocke_ir_builder_t* b,
                                  rocke_value_t* barrier,
                                  rocke_value_t* member_count)
{
    rocke_b_named_barrier_two(
        b, ROCKE_OP_TILE_S_BARRIER_SIGNAL_VAR, "s_barrier_signal_var", barrier, member_count);
}

static void rocke_b_named_barrier_one(rocke_ir_builder_t* b,
                                      rocke_opcode_t opcode,
                                      const char* name,
                                      rocke_value_t* barrier)
{
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_is_local_ptr(barrier))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "%s local pointer must be i64 from smem_addr_of or ptr<...,local>",
                        name);
        return;
    }
    rocke_i_op0(b, opcode, &barrier, 1, NULL);
}

void rocke_b_s_barrier_join(rocke_ir_builder_t* b, rocke_value_t* barrier)
{
    rocke_b_named_barrier_one(b, ROCKE_OP_TILE_S_BARRIER_JOIN, "s_barrier_join", barrier);
}

void rocke_b_s_wakeup_barrier(rocke_ir_builder_t* b, rocke_value_t* barrier)
{
    rocke_b_named_barrier_one(b, ROCKE_OP_TILE_S_WAKEUP_BARRIER, "s_wakeup_barrier", barrier);
}

void rocke_b_s_barrier_leave(rocke_ir_builder_t* b, int barrier_type)
{
    rocke_b_s_barrier_u16(b, ROCKE_OP_TILE_S_BARRIER_LEAVE, "s_barrier_leave", barrier_type);
}

void rocke_b_asyncmark(rocke_ir_builder_t* b)
{
    if(!rocke_i_live(b))
        return;
    rocke_i_op0(b, ROCKE_OP_TILE_ASYNCMARK, NULL, 0, NULL);
}

void rocke_b_wait_asyncmark(rocke_ir_builder_t* b, int n)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_check_u16(b, "wait_asyncmark", "n", n))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "n", (int64_t)n);
    rocke_i_op0(b, ROCKE_OP_TILE_WAIT_ASYNCMARK, NULL, 0, &attrs);
}

void rocke_b_s_wait_event(rocke_ir_builder_t* b, int imm)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_check_u16(b, "s_wait_event", "imm", imm))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "imm", (int64_t)imm);
    rocke_i_op0(b, ROCKE_OP_TILE_S_WAIT_EVENT, NULL, 0, &attrs);
}

void rocke_b_s_prefetch_inst(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* length)
{
    rocke_value_t* ops[2];
    if(!rocke_i_live(b))
        return;
    if(!ptr || !length)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "s_prefetch_inst: NULL operand");
        return;
    }
    ops[0] = ptr;
    ops[1] = length;
    rocke_i_op0(b, ROCKE_OP_TILE_S_PREFETCH_INST, ops, 2, NULL);
}

/* ----- gfx1250 data prefetch (Python IRBuilder.s_setreg .. flat_prefetch) ----- */

void rocke_b_s_setreg(rocke_ir_builder_t* b, int simm16, rocke_value_t* value)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_check_u16(b, "s_setreg", "simm16", simm16))
        return;
    if(!rocke_i_check_i32_value(b, "s_setreg", "value", value))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "simm16", simm16);
    rocke_i_op0(b, ROCKE_OP_TILE_S_SETREG, &value, 1, &attrs);
}

void rocke_b_enable_scalar_prefetch(rocke_ir_builder_t* b)
{
    if(!rocke_i_live(b))
        return;
    rocke_b_s_setreg(b,
                     ROCKE_HWREG(ROCKE_HW_REG_MODE, ROCKE_MODE_SCALAR_PREFETCH_EN_BIT, 1),
                     rocke_b_const_i32(b, 1));
}

void rocke_b_s_prefetch_data(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* length)
{
    rocke_value_t* ops[2];
    if(!rocke_i_live(b))
        return;
    if(!ptr || !ptr->type || ptr->type->kind != ROCKE_TYPE_PTR)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "s_prefetch_data ptr must be a pointer");
        return;
    }
    if(!rocke_i_check_i32_value(b, "s_prefetch_data", "length", length))
        return;
    ops[0] = ptr;
    ops[1] = length;
    rocke_i_op0(b, ROCKE_OP_TILE_S_PREFETCH_DATA, ops, 2, NULL);
}

void rocke_b_s_buffer_prefetch_data(rocke_ir_builder_t* b,
                                    rocke_value_t* rsrc,
                                    rocke_value_t* length,
                                    int offset)
{
    rocke_value_t* ops[2];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_check_tensor_group(b, "s_buffer_prefetch_data", "rsrc", rsrc, 4))
        return;
    if(!rocke_i_check_i32_value(b, "s_buffer_prefetch_data", "length", length))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "offset", offset);
    ops[0] = rsrc;
    ops[1] = length;
    rocke_i_op0(b, ROCKE_OP_TILE_S_BUFFER_PREFETCH_DATA, ops, 2, &attrs);
}

void rocke_b_global_prefetch(rocke_ir_builder_t* b, rocke_value_t* ptr, int cachepolicy)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!rocke_i_is_global_ptr(ptr))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "global_prefetch ptr must be a global pointer");
        return;
    }
    if(!rocke_i_check_cachepolicy(b, "global_prefetch", cachepolicy))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "cachepolicy", cachepolicy);
    rocke_i_op0(b, ROCKE_OP_TILE_GLOBAL_PREFETCH, &ptr, 1, &attrs);
}

void rocke_b_flat_prefetch(rocke_ir_builder_t* b, rocke_value_t* ptr, int cachepolicy)
{
    rocke_attr_map_t attrs;
    const char* space;
    if(!rocke_i_live(b))
        return;
    /* shared/private lower to a bare (flat) `ptr`; the others carry an
     * explicit address space and are not flat pointers. */
    space = (ptr && ptr->type && ptr->type->kind == ROCKE_TYPE_PTR) ? ptr->type->space : NULL;
    if(!space || strcmp(space, "global") == 0 || strcmp(space, "constant") == 0
       || strcmp(space, "lds") == 0)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "flat_prefetch ptr must be a flat pointer");
        return;
    }
    if(!rocke_i_check_cachepolicy(b, "flat_prefetch", cachepolicy))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "cachepolicy", cachepolicy);
    rocke_i_op0(b, ROCKE_OP_TILE_FLAT_PREFETCH, &ptr, 1, &attrs);
}

void rocke_b_cluster_barrier(rocke_ir_builder_t* b)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    attrs = rocke_i_attrs(b);
    rocke_i_op0(b, ROCKE_OP_TILE_CLUSTER_BARRIER, NULL, 0, &attrs);
}

rocke_value_t* rocke_b_cluster_load(rocke_ir_builder_t* b,
                                    rocke_value_t* ptr,
                                    rocke_value_t* mask,
                                    int width_bytes,
                                    int cachepolicy)
{
    rocke_value_t* ops[2];
    rocke_attr_map_t attrs;
    const rocke_type_t* rty;
    int lanes;
    if(!rocke_i_live(b))
        return NULL;
    lanes = width_bytes == 4 ? 1 : width_bytes == 8 ? 2 : width_bytes == 16 ? 4 : 0;
    if(lanes == 0)
        return (rocke_value_t*)rocke_i_set_err(
            b,
            ROCKE_ERR_VALUE,
            "cluster_load width_bytes must be 4, 8, or 16 (got %d)",
            width_bytes);
    if(!rocke_i_is_global_ptr(ptr))
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "cluster_load ptr must be a global pointer");
    if(!rocke_i_check_i32_value(b, "cluster_load", "mask", mask))
        return NULL;
    if(!rocke_i_check_cachepolicy(b, "cluster_load", cachepolicy))
        return NULL;
    rty = lanes == 1 ? rocke_i32() : rocke_vector_type(b, rocke_i32(), lanes);
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "width_bytes", width_bytes);
    rocke_attr_set_int(b, &attrs, "cachepolicy", cachepolicy);
    ops[0] = ptr;
    ops[1] = mask;
    return rocke_i_op1(b, ROCKE_OP_TILE_CLUSTER_LOAD, ops, 2, rty, &attrs, "cld");
}

void rocke_b_cluster_load_async_to_lds(rocke_ir_builder_t* b,
                                       rocke_value_t* src_ptr,
                                       rocke_value_t* lds_ptr,
                                       rocke_value_t* mask,
                                       int width_bytes,
                                       int offset_bytes,
                                       int cachepolicy)
{
    rocke_value_t* ops[3];
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(!(width_bytes == 1 || width_bytes == 4 || width_bytes == 8 || width_bytes == 16))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "cluster_load_async_to_lds width_bytes must be 1, 4, 8, or 16 (got %d)",
                        width_bytes);
        return;
    }
    if(!rocke_i_is_global_ptr(src_ptr))
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "cluster_load_async_to_lds src_ptr must be a global pointer");
        return;
    }
    if(!rocke_i_is_local_ptr(lds_ptr))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "cluster_load_async_to_lds local pointer must be i64 from "
                        "smem_addr_of or ptr<...,local>");
        return;
    }
    if(!rocke_i_check_i32_value(b, "cluster_load_async_to_lds", "mask", mask))
        return;
    if(!rocke_i_check_cachepolicy(b, "cluster_load_async_to_lds", cachepolicy))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "width_bytes", width_bytes);
    rocke_attr_set_int(b, &attrs, "offset_bytes", offset_bytes);
    rocke_attr_set_int(b, &attrs, "cachepolicy", cachepolicy);
    ops[0] = src_ptr;
    ops[1] = lds_ptr;
    ops[2] = mask;
    rocke_i_op0(b, ROCKE_OP_TILE_CLUSTER_LOAD_ASYNC_TO_LDS, ops, 3, &attrs);
}

int rocke_encode_tdm_padding(int64_t interval_bytes,
                             int64_t pad_bytes,
                             int* out_pad_interval,
                             int* out_pad_amount,
                             char* reason,
                             size_t reason_cap)
{
    int64_t interval_dwords;
    int64_t pad_interval = 0;
    int64_t pad_amount;
    if(pad_bytes <= 0)
    {
        if(reason != NULL && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "encode_tdm_padding needs a positive pad; pass no pad_interval for an "
                     "unpadded tile");
        return 0;
    }
    if(interval_bytes % 4 || pad_bytes % 4)
    {
        if(reason != NULL && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "TDM padding is dword-granular, got interval=%lldB pad=%lldB",
                     (long long)interval_bytes,
                     (long long)pad_bytes);
        return 0;
    }
    interval_dwords = interval_bytes / 4;
    if(interval_dwords < 2 || (interval_dwords & (interval_dwords - 1)))
    {
        if(reason != NULL && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "TDM pad interval must be a power-of-two dword count >= 2, got %lld",
                     (long long)interval_dwords);
        return 0;
    }
    /* Python: interval_dwords.bit_length() - 2 (interval_dwords is a power of 2). */
    while((interval_dwords >> (pad_interval + 2)) != 0)
        ++pad_interval;
    pad_amount = pad_bytes / 4 - 1;
    if(pad_interval > ROCKE_TDM_PAD_INTERVAL_MAX)
    {
        if(reason != NULL && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "TDM pad_interval %lld exceeds %d (interval %lldB too large)",
                     (long long)pad_interval,
                     ROCKE_TDM_PAD_INTERVAL_MAX,
                     (long long)interval_bytes);
        return 0;
    }
    if(pad_amount > ROCKE_TDM_PAD_AMOUNT_MAX)
    {
        if(reason != NULL && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "TDM pad_amount %lld exceeds %d (pad %lldB too large)",
                     (long long)pad_amount,
                     ROCKE_TDM_PAD_AMOUNT_MAX,
                     (long long)pad_bytes);
        return 0;
    }
    if(out_pad_interval != NULL)
        *out_pad_interval = (int)pad_interval;
    if(out_pad_amount != NULL)
        *out_pad_amount = (int)pad_amount;
    return 1;
}

/* Descriptor words are raw bit patterns; emit them as signed i32 constants. */
static rocke_value_t* rocke_i_tdm_word(rocke_ir_builder_t* b, uint32_t value)
{
    return rocke_b_const_i32(b, (int64_t)(int32_t)value);
}

int rocke_b_tdm_descriptor_2d(rocke_ir_builder_t* b,
                              rocke_value_t* global_ptr,
                              rocke_value_t* lds_addr,
                              int elem_bytes,
                              rocke_value_t* tensor_dim0,
                              rocke_value_t* tensor_dim1,
                              rocke_value_t* row_stride,
                              int tile_dim0,
                              int tile_dim1,
                              int workgroup_mask,
                              int pad_interval,
                              int pad_amount,
                              rocke_value_t* out[5])
{
    static const char* name = "tdm_descriptor_2d";
    const rocke_type_t* lty = lds_addr ? lds_addr->type : NULL;
    int lds_is_i32, lds_is_i64, gptr_is_i64, data_size, pad_enable;
    uint32_t flags;
    rocke_value_t *c16, *lds32, *gaddr, *g_hi, *lo, *hi, *group0[4], *group1[8], *zero4;
    int i;
    if(!rocke_i_live(b))
        return 0;
    /* A global pointer, or the i64 address of one (tile.global_addr_of). */
    gptr_is_i64 = global_ptr != NULL && global_ptr->type != NULL
                  && global_ptr->type->kind == ROCKE_TYPE_SCALAR
                  && global_ptr->type->scalar == ROCKE_SCALAR_I64;
    if(!gptr_is_i64 && !rocke_i_is_global_ptr(global_ptr))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "%s global_ptr must be a global pointer or an i64 global address",
                        name);
        return 0;
    }
    lds_is_i32 = lty && lty->kind == ROCKE_TYPE_SCALAR && lty->scalar == ROCKE_SCALAR_I32;
    lds_is_i64 = lty && lty->kind == ROCKE_TYPE_SCALAR && lty->scalar == ROCKE_SCALAR_I64;
    if(!lds_is_i32 && !lds_is_i64)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s lds_addr must be i64 or i32", name);
        return 0;
    }
    if(!rocke_i_check_i32_value(b, name, "tensor_dim0", tensor_dim0)
       || !rocke_i_check_i32_value(b, name, "tensor_dim1", tensor_dim1)
       || !rocke_i_check_i32_value(b, name, "row_stride", row_stride))
        return 0;
    switch(elem_bytes)
    {
    case 1:
        data_size = 0;
        break;
    case 2:
        data_size = 1;
        break;
    case 4:
        data_size = 2;
        break;
    case 8:
        data_size = 3;
        break;
    default:
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "%s elem_bytes must be 1, 2, 4, or 8 (got %d)", name, elem_bytes);
        return 0;
    }
    if(tile_dim0 < 1 || tile_dim0 > 0xFFFF)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "%s tile_dim0 must be in 1..65535 (got %d)", name, tile_dim0);
        return 0;
    }
    if(tile_dim1 < 1 || tile_dim1 > 0xFFFF)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "%s tile_dim1 must be in 1..65535 (got %d)", name, tile_dim1);
        return 0;
    }
    if(workgroup_mask < 0 || workgroup_mask > 0xFFFF)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "%s workgroup_mask must be in 0..65535 (got %d)",
                        name,
                        workgroup_mask);
        return 0;
    }
    /* pad_interval < 0 means "no LDS padding" (Python: pad_interval=None). */
    pad_enable = pad_interval >= 0;
    if(pad_enable && pad_interval > ROCKE_TDM_PAD_INTERVAL_MAX)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "%s pad_interval must be in 0..%d (got %d)",
                        name,
                        ROCKE_TDM_PAD_INTERVAL_MAX,
                        pad_interval);
        return 0;
    }
    if(pad_amount < 0 || pad_amount > ROCKE_TDM_PAD_AMOUNT_MAX || (pad_amount && !pad_enable))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "%s pad_amount must be in 0..%d and needs pad_interval (got %d)",
                        name,
                        ROCKE_TDM_PAD_AMOUNT_MAX,
                        pad_amount);
        return 0;
    }

    /* Op order mirrors IRBuilder.tdm_descriptor_2d exactly (SSA names). */
    c16 = rocke_b_const_i32(b, 16);
    /* Group 0: count=1 | LDS byte address | global address lo | hi[24:0], type=2. */
    lds32 = lds_is_i32 ? lds_addr : rocke_b_trunc(b, lds_addr, rocke_i32());
    gaddr = gptr_is_i64 ? global_ptr : rocke_b_global_ptr_to_i64(b, global_ptr);
    g_hi = rocke_b_trunc(b, rocke_b_lshr(b, gaddr, rocke_b_const_i64(b, 32)), rocke_i32());
    group0[0] = rocke_b_const_i32(b, 1);
    group0[1] = lds32;
    group0[2] = rocke_b_trunc(b, gaddr, rocke_i32());
    /* Sibling builder calls are sequenced through temporaries: C leaves
     * argument evaluation order unspecified. */
    lo = rocke_b_land(b, g_hi, rocke_b_const_i32(b, 0x1FFFFFF));
    hi = rocke_i_tdm_word(b, 2u << 30);
    group0[3] = rocke_b_lor(b, lo, hi);
    /* Group 1: flags | tensor dims split 16/16 across words | tile dims |
     * dim-0 stride = row_stride; dim-1 stride = 1, as CK Tile programs rank 2. */
    flags = (uint32_t)workgroup_mask | (uint32_t)data_size << 16 | (uint32_t)pad_enable << 20
            | (uint32_t)(pad_enable ? pad_interval : 0) << 22 | (uint32_t)pad_amount << 25;
    group1[0] = rocke_i_tdm_word(b, flags);
    group1[1] = rocke_b_shl(b, tensor_dim0, c16);
    lo = rocke_b_lshr(b, tensor_dim0, c16);
    hi = rocke_b_shl(b, tensor_dim1, c16);
    group1[2] = rocke_b_lor(b, lo, hi);
    lo = rocke_b_lshr(b, tensor_dim1, c16);
    hi = rocke_i_tdm_word(b, (uint32_t)tile_dim0 << 16);
    group1[3] = rocke_b_lor(b, lo, hi);
    group1[4] = rocke_b_const_i32(b, tile_dim1);
    group1[5] = row_stride;
    group1[6] = rocke_b_const_i32(b, 1 << 16);
    group1[7] = rocke_b_const_i32(b, 0);
    for(i = 0; i < 4; ++i)
        group0[i] = rocke_b_readfirstlane(b, group0[i]);
    out[0] = rocke_b_vec_pack(b, group0, 4, rocke_i32());
    for(i = 0; i < 8; ++i)
        group1[i] = rocke_b_readfirstlane(b, group1[i]);
    out[1] = rocke_b_vec_pack(b, group1, 8, rocke_i32());
    zero4 = rocke_b_zero_vec(b, rocke_i32(), 4);
    out[2] = zero4;
    out[3] = zero4;
    out[4] = rocke_b_zero_vec(b, rocke_i32(), 8);
    return rocke_i_live(b);
}

void rocke_b_s_setprio(rocke_ir_builder_t* b, int level)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    if(level < 0 || level > 3)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "s_setprio level must be in 0..3");
        return;
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "level", (int64_t)level);
    rocke_i_op0(b, ROCKE_OP_TILE_S_SETPRIO, NULL, 0, &attrs);
}

void rocke_b_trap(rocke_ir_builder_t* b)
{
    if(!rocke_i_live(b))
        return;
    rocke_i_op0(b, ROCKE_OP_TILE_TRAP, NULL, 0, NULL);
}

void rocke_b_iglp_opt(rocke_ir_builder_t* b, int level)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "level", (int64_t)level);
    rocke_i_op0(b, ROCKE_OP_TILE_IGLP_OPT, NULL, 0, &attrs);
}

void rocke_b_sched_barrier(rocke_ir_builder_t* b, int mask)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "mask", (int64_t)mask);
    rocke_i_op0(b, ROCKE_OP_TILE_SCHED_BARRIER, NULL, 0, &attrs);
}

void rocke_b_sched_group_barrier(rocke_ir_builder_t* b, int mask, int count, int group)
{
    rocke_attr_map_t attrs;
    if(!rocke_i_live(b))
        return;
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "mask", (int64_t)mask);
    rocke_attr_set_int(b, &attrs, "count", (int64_t)count);
    rocke_attr_set_int(b, &attrs, "group", (int64_t)group);
    rocke_i_op0(b, ROCKE_OP_TILE_SCHED_GROUP_BARRIER, NULL, 0, &attrs);
}

/* ============================ scf / cf control flow ===================== */

/* Python _loop_with_body: the scf.for of `region` whose body is `body`, or
 * NULL. The loop is matched by its body, not by its place in `region`: a loop
 * handle may be created and other ops emitted after it before its body is
 * entered, so the loop need not be the last op of `region`. */
static const rocke_op_t* flow_loop_with_body(const rocke_region_t* region,
                                             const rocke_region_t* body)
{
    for(int i = region->num_ops - 1; i >= 0; --i)
    {
        const rocke_op_t* op = region->ops[i];
        if(op->opcode == ROCKE_OP_SCF_FOR && op->num_regions >= 1 && op->regions[0] == body)
            return op;
    }
    return NULL;
}

/* Python IRBuilder._enclosing_loop_value_names: the names of the induction
 * variables and carried values of every scf.for the builder is emitting inside,
 * at any depth, as an arena array of *out_count names: each region on the stack
 * that is a loop's body (flow_loop_with_body) makes that loop's values
 * (rocke_i_scf_for_value_names) visible from here. */
static const char** flow_enclosing_loop_value_names(rocke_ir_builder_t* b, size_t* out_count)
{
    size_t count = 0;
    for(int d = 1; d < b->region_depth; ++d)
    {
        const rocke_op_t* owner = flow_loop_with_body(b->region_stack[d - 1], b->region_stack[d]);
        if(owner)
            count += (size_t)rocke_i_scf_for_value_names(owner, NULL);
    }
    const char** names
        = (const char**)rocke_arena_alloc(&b->arena, sizeof(const char*) * (count ? count : 1));
    if(!names)
    {
        rocke_i_set_err(b, ROCKE_ERR_OOM, "scf.for loop names: OOM");
    }
    size_t filled = 0;
    for(int d = 1; d < b->region_depth; ++d)
    {
        const rocke_op_t* owner = flow_loop_with_body(b->region_stack[d - 1], b->region_stack[d]);
        if(owner)
            filled += (size_t)rocke_i_scf_for_value_names(owner, names + filled);
    }
    *out_count = filled;
    return names;
}

/* Python IRBuilder._refuse_taken_loop_names: refuse the names a new scf.for
 * gives its induction variable and carried values (`names`, in that order) when
 * one is taken (rocke_i_first_reused_loop_name) by a value of a loop the
 * builder is emitting inside, or by an earlier name in `names`. The serialized
 * IR refers to a value by its name, so a reused name inside a nested body is
 * ambiguous and the two engines would read different values. A refusal raises
 * a ValueError (rocke_i_set_err). */
static void flow_refuse_taken_loop_names(rocke_ir_builder_t* b, const char* const* names, int count)
{
    size_t n_taken = 0;
    const char** taken = flow_enclosing_loop_value_names(b, &n_taken);
    const char* reused = rocke_i_first_reused_loop_name(taken, n_taken, names, (size_t)count);
    if(reused)
    {
        char msg[ROCKE_ERR_MSG_CAP];
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "%s", rocke_i_reused_loop_name_message(reused, msg, sizeof msg));
    }
}

/* scf.for: build the op directly (with a "body" region) and a fresh induction
 * variable Value named "%<iv_name>" whose .op points at the for op. Mirrors
 * IRBuilder.scf_for: it does NOT funnel through _op because the iv Value is
 * constructed explicitly and is not an op result.
 *
 * In the C contract rocke_i_op creates the op, copies operands/attrs/regions into
 * the arena and emits it; we then back-patch the iv. rocke_i_op with 0 result
 * types matches the Python results=[] for the no-iter-args case. */
rocke_for_t rocke_b_scf_for(rocke_ir_builder_t* b,
                            rocke_value_t* lo,
                            rocke_value_t* hi,
                            rocke_value_t* step,
                            const char* iv_name)
{
    rocke_for_t out;
    rocke_value_t* ops[3];
    rocke_region_t* body;
    rocke_region_t* regions[1];
    rocke_attr_map_t attrs;
    rocke_op_t* op;
    char iv_full[128];
    const char* nm = iv_name ? iv_name : "k0";

    memset(&out, 0, sizeof(out));
    if(!rocke_i_live(b))
        return out;
    if(!lo || !hi || !step)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "scf_for: NULL bound/step");
        return out;
    }
    rocke_i_refuse_declared_name(b, "loop induction variable", nm);

    snprintf(iv_full, sizeof(iv_full), "%%%s", nm);
    {
        const char* names[1] = {iv_full};
        flow_refuse_taken_loop_names(b, names, 1);
    }

    body = rocke_i_new_region(b, "body");
    if(!body)
        return out;

    attrs = rocke_i_attrs(b);
    rocke_attr_set_str(b, &attrs, "iv", iv_full);
    rocke_attr_set_str(b, &attrs, "iv_type", lo->type->name);

    ops[0] = lo;
    ops[1] = hi;
    ops[2] = step;
    regions[0] = body;
    op = rocke_i_op(b, ROCKE_OP_SCF_FOR, ops, 3, NULL, 0, &attrs, regions, 1, "v", NULL);
    if(!op)
        return out;

    out.op = op;
    out.iv = rocke_i_value_named(b, iv_full, lo->type);
    if(out.iv)
        out.iv->op = op;
    out.body = body;
    out.iter_vars = NULL;
    out.num_iter_vars = 0;
    return out;
}

rocke_for_t rocke_b_scf_for_iter(rocke_ir_builder_t* b,
                                 rocke_value_t* lo,
                                 rocke_value_t* hi,
                                 rocke_value_t* step,
                                 const rocke_iter_arg_t* iter_args,
                                 int num_iter_args,
                                 const char* iv_name,
                                 bool unroll,
                                 bool elide_trailing_barrier)
{
    rocke_for_t out;
    rocke_value_t** ops;
    rocke_value_t** iter_vars;
    const rocke_type_t** rtys;
    rocke_region_t* body;
    rocke_region_t* regions[1];
    rocke_attr_map_t attrs;
    rocke_attr_map_t iter_list;
    rocke_op_t* op;
    char iv_full[128];
    int i;
    const char* nm = iv_name ? iv_name : "k0";

    memset(&out, 0, sizeof(out));
    if(!rocke_i_live(b))
        return out;
    if(!lo || !hi || !step)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "scf_for_iter: NULL bound/step");
        return out;
    }
    if(num_iter_args < 0)
        num_iter_args = 0;
    if(num_iter_args > 0 && !iter_args)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "scf_for_iter: NULL iter_args");
        return out;
    }
    for(i = 0; i < num_iter_args; ++i)
    {
        if(rocke_i_is_buffer_descriptor(iter_args[i].init))
        {
            char msg[ROCKE_ERR_MSG_CAP];
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "%s",
                            rocke_i_loop_carried_descriptor_message(i, msg, sizeof msg));
            return out;
        }
    }
    rocke_i_refuse_declared_name(b, "loop induction variable", nm);
    for(i = 0; i < num_iter_args; ++i)
    {
        rocke_i_refuse_declared_name(
            b, "loop-carried value", iter_args[i].name ? iter_args[i].name : "");
    }

    snprintf(iv_full, sizeof(iv_full), "%%%s", nm);
    {
        /* names = [iv, *carried], each "%<name>" as the op records it. */
        const char** names = (const char**)rocke_arena_alloc(
            &b->arena, sizeof(const char*) * (size_t)(1 + num_iter_args));
        if(!names)
        {
            rocke_i_set_err(b, ROCKE_ERR_OOM, "scf_for_iter: OOM");
            return out;
        }
        names[0] = iv_full;
        for(i = 0; i < num_iter_args; ++i)
        {
            char vn[128];
            snprintf(vn, sizeof(vn), "%%%s", iter_args[i].name ? iter_args[i].name : "");
            names[1 + i] = rocke_arena_strdup(&b->arena, vn);
            if(!names[1 + i])
            {
                rocke_i_set_err(b, ROCKE_ERR_OOM, "scf_for_iter: OOM");
                return out;
            }
        }
        flow_refuse_taken_loop_names(b, names, 1 + num_iter_args);
    }

    body = rocke_i_new_region(b, "body");
    if(!body)
        return out;

    /* operands = [lo, hi, step, *iter_inits] */
    ops = (rocke_value_t**)rocke_arena_alloc(&b->arena,
                                             sizeof(rocke_value_t*) * (size_t)(3 + num_iter_args));
    if(!ops)
    {
        rocke_i_set_err(b, ROCKE_ERR_OOM, "scf_for_iter: OOM");
        return out;
    }
    ops[0] = lo;
    ops[1] = hi;
    ops[2] = step;

    /* iter_vars: fresh Values named "%<arg_name>" carrying init type. These are
     * not op results; they are back-patched to point at the op like the iv. */
    iter_vars = NULL;
    if(num_iter_args > 0)
    {
        iter_vars = (rocke_value_t**)rocke_arena_alloc(
            &b->arena, sizeof(rocke_value_t*) * (size_t)num_iter_args);
        if(!iter_vars)
        {
            rocke_i_set_err(b, ROCKE_ERR_OOM, "scf_for_iter: OOM");
            return out;
        }
    }

    /* result types: one per iter arg, type = init type. rocke_i_op makes the
     * result Values, named with the "for" hint => "%for_<N>" matching
     * Python's self._fresh("for"). */
    rtys = NULL;
    if(num_iter_args > 0)
    {
        rtys = (const rocke_type_t**)rocke_arena_alloc(
            &b->arena, sizeof(const rocke_type_t*) * (size_t)num_iter_args);
        if(!rtys)
        {
            rocke_i_set_err(b, ROCKE_ERR_OOM, "scf_for_iter: OOM");
            return out;
        }
    }

    /* Build the iter_args metadata list attr: [{name, type}, ...]. */
    iter_list = rocke_i_attrs(b); /* used as a list container below */

    attrs = rocke_i_attrs(b);
    rocke_attr_set_str(b, &attrs, "iv", iv_full);
    rocke_attr_set_str(b, &attrs, "iv_type", lo->type->name);

    /* Assemble iter_args metadata + iter_inits + iter_vars + rtys. */
    {
        struct rocke_attr_map** items = NULL;
        if(num_iter_args > 0)
        {
            items = (struct rocke_attr_map**)rocke_arena_alloc(
                &b->arena, sizeof(struct rocke_attr_map*) * (size_t)num_iter_args);
            if(!items)
            {
                rocke_i_set_err(b, ROCKE_ERR_OOM, "scf_for_iter: OOM");
                return out;
            }
        }
        for(i = 0; i < num_iter_args; ++i)
        {
            char vn[128];
            const char* arg_name = iter_args[i].name ? iter_args[i].name : "";
            rocke_value_t* init = iter_args[i].init;
            struct rocke_attr_map* meta;
            if(!init)
            {
                rocke_i_set_err(b, ROCKE_ERR_VALUE, "scf_for_iter: NULL iter init");
                return out;
            }

            snprintf(vn, sizeof(vn), "%%%s", arg_name);
            iter_vars[i] = rocke_i_value_named(b, vn, init->type);
            if(!iter_vars[i])
                return out;
            ops[3 + i] = init;
            rtys[i] = init->type;

            /* meta entry: {"name": vn, "type": init.type.name} */
            meta = (struct rocke_attr_map*)rocke_arena_calloc(&b->arena, sizeof(*meta));
            if(!meta)
            {
                rocke_i_set_err(b, ROCKE_ERR_OOM, "scf_for_iter: OOM");
                return out;
            }
            rocke_attr_map_init(meta);
            rocke_attr_set_str(b, meta, "name", vn);
            rocke_attr_set_str(b, meta, "type", init->type->name);
            items[i] = meta;
        }
        /* attach the list attr "iter_args" */
        {
            rocke_attr_value_t lv;
            /* set a placeholder int so the entry exists, then overwrite kind */
            rocke_attr_set_int(b, &attrs, "iter_args", 0);
            {
                /* find the just-added entry and convert it to a LIST */
                int e;
                for(e = attrs.count - 1; e >= 0; --e)
                {
                    if(strcmp(attrs.entries[e].key, "iter_args") == 0)
                    {
                        lv.kind = ROCKE_ATTR_LIST;
                        lv.u.list.items = items;
                        lv.u.list.count = num_iter_args;
                        attrs.entries[e].value = lv;
                        break;
                    }
                }
            }
        }
    }
    (void)iter_list;

    rocke_attr_set_int(b, &attrs, "num_iter_args", (int64_t)num_iter_args);
    rocke_attr_set_bool(b, &attrs, "unroll", unroll);
    rocke_attr_set_bool(b, &attrs, "elide_trailing_barrier", elide_trailing_barrier);

    regions[0] = body;
    op = rocke_i_op(b,
                    ROCKE_OP_SCF_FOR,
                    ops,
                    3 + num_iter_args,
                    rtys,
                    num_iter_args,
                    &attrs,
                    regions,
                    1,
                    "for",
                    NULL);
    if(!op)
        return out;

    /* Back-patch iv + iter_vars to point at the op. Results already linked by
     * rocke_i_op. */
    out.op = op;
    out.iv = rocke_i_value_named(b, iv_full, lo->type);
    if(out.iv)
        out.iv->op = op;
    for(i = 0; i < num_iter_args; ++i)
    {
        if(iter_vars[i])
            iter_vars[i]->op = op;
    }
    out.body = body;
    out.iter_vars = iter_vars;
    out.num_iter_vars = num_iter_args;
    return out;
}

/* Python IRBuilder._current_region_is_loop_body: true while `b` is emitting
 * into an scf.for body. */
static bool current_region_is_loop_body(const rocke_ir_builder_t* b)
{
    if(b->region_depth < 2)
        return false;
    return flow_loop_with_body(b->region_stack[b->region_depth - 2],
                               b->region_stack[b->region_depth - 1])
           != NULL;
}

void rocke_b_scf_yield(rocke_ir_builder_t* b, rocke_value_t* const* values, int num_values)
{
    rocke_attr_map_t attrs;
    int i;
    if(!rocke_i_live(b))
        return;
    if(num_values < 0)
        num_values = 0;
    if(num_values > 0 && !values)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "scf_yield: NULL values");
        return;
    }
    /* Yielded values become the next iteration's iter_args in a loop body. */
    if(current_region_is_loop_body(b))
    {
        for(i = 0; i < num_values; ++i)
        {
            if(rocke_i_is_buffer_descriptor(values[i]))
            {
                char msg[ROCKE_ERR_MSG_CAP];
                rocke_i_set_err(b,
                                ROCKE_ERR_VALUE,
                                "%s",
                                rocke_i_loop_carried_descriptor_message(i, msg, sizeof msg));
                return;
            }
        }
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "num", (int64_t)num_values);
    rocke_i_op0(b, ROCKE_OP_SCF_YIELD, values, num_values, &attrs);
}

rocke_if_t rocke_b_scf_if(rocke_ir_builder_t* b, rocke_value_t* cond)
{
    rocke_if_t out;
    rocke_region_t* then_r;
    rocke_region_t* regions[1];
    rocke_op_t* op;

    memset(&out, 0, sizeof(out));
    if(!rocke_i_live(b))
        return out;
    if(!cond)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "scf_if: NULL cond");
        return out;
    }

    then_r = rocke_i_new_region(b, "then");
    if(!then_r)
        return out;
    regions[0] = then_r;
    op = rocke_i_op(b, ROCKE_OP_SCF_IF, &cond, 1, NULL, 0, NULL, regions, 1, "v", NULL);
    if(!op)
        return out;
    out.op = op;
    out.then_region = then_r;
    return out;
}

rocke_if_else_t rocke_b_scf_if_else(rocke_ir_builder_t* b, rocke_value_t* cond)
{
    return rocke_b_scf_if_else_results(b, cond, NULL, 0);
}

rocke_if_else_t rocke_b_scf_if_else_results(rocke_ir_builder_t* b,
                                            rocke_value_t* cond,
                                            const rocke_type_t* const* result_types,
                                            int num_results)
{
    rocke_if_else_t out;
    rocke_region_t* then_r;
    rocke_region_t* else_r;
    rocke_region_t* regions[2];
    rocke_op_t* op;

    memset(&out, 0, sizeof(out));
    if(!rocke_i_live(b))
        return out;
    if(!cond)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "scf_if_else: NULL cond");
        return out;
    }
    if(num_results < 0 || (num_results > 0 && !result_types))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "scf_if_else: NULL result types");
        return out;
    }
    for(int i = 0; i < num_results; i++)
    {
        char err[ROCKE_ERR_MSG_CAP];
        const rocke_status_t status
            = rocke_i_check_if_else_result_type(i, result_types[i], err, sizeof(err));
        if(status != ROCKE_OK)
        {
            rocke_i_set_err(b, status, "%s", err);
            return out;
        }
    }

    then_r = rocke_i_new_region(b, "then");
    else_r = rocke_i_new_region(b, "else");
    if(!then_r || !else_r)
        return out;
    regions[0] = then_r;
    regions[1] = else_r;
    /* Python names the results self._fresh("if"); an if/else without results
     * names nothing. */
    op = rocke_i_op(b,
                    ROCKE_OP_SCF_IF_ELSE,
                    &cond,
                    1,
                    result_types,
                    num_results,
                    NULL,
                    regions,
                    2,
                    num_results > 0 ? "if" : "v",
                    NULL);
    if(!op)
        return out;
    out.op = op;
    out.then_region = then_r;
    out.else_region = else_r;
    return out;
}

rocke_index_switch_t rocke_b_scf_index_switch(rocke_ir_builder_t* b,
                                              rocke_value_t* index,
                                              int num_cases,
                                              const rocke_type_t* const* result_types,
                                              int num_results,
                                              bool has_default)
{
    rocke_index_switch_t out;
    rocke_attr_map_t attrs;
    rocke_region_t** regions = NULL;
    rocke_op_t* op;

    memset(&out, 0, sizeof(out));
    if(!rocke_i_live(b))
        return out;
    if(!index)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "scf_index_switch: NULL index");
        return out;
    }
    if(num_results < 0 || (num_results > 0 && !result_types))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "scf_index_switch: NULL result types");
        return out;
    }
    /* A negative count gets no case regions; the attribute keeps the count as given,
     * and the checker refuses it. */
    const int num_case_regions = num_cases > 0 ? num_cases : 0;
    const int num_regions = num_case_regions + (has_default ? 1 : 0);
    if(num_regions > 0)
    {
        regions = (rocke_region_t**)rocke_arena_alloc(
            &b->arena, sizeof(rocke_region_t*) * (size_t)num_regions);
        if(!regions)
        {
            rocke_i_set_err(b, ROCKE_ERR_OOM, "scf_index_switch: OOM regions");
            return out;
        }
    }
    for(int i = 0; i < num_case_regions; i++)
    {
        char label[32];
        snprintf(label, sizeof label, "case%d", i);
        regions[i] = rocke_i_new_region(b, label);
        if(!regions[i])
            return out;
    }
    if(has_default)
    {
        regions[num_case_regions] = rocke_i_new_region(b, "default");
        if(!regions[num_case_regions])
            return out;
    }
    attrs = rocke_i_attrs(b);
    rocke_attr_set_int(b, &attrs, "num_cases", num_cases);
    rocke_attr_set_bool(b, &attrs, "default", has_default);
    /* Python names the results self._fresh("switch"); a switch without results
     * names nothing. */
    op = rocke_i_op(b,
                    ROCKE_OP_SCF_INDEX_SWITCH,
                    &index,
                    1,
                    result_types,
                    num_results,
                    &attrs,
                    regions,
                    num_regions,
                    num_results > 0 ? "switch" : "v",
                    NULL);
    if(!op)
        return out;
    out.op = op;
    out.cases = regions;
    out.num_cases = num_case_regions;
    out.default_region = has_default ? regions[num_case_regions] : NULL;
    return out;
}

const char* const ROCKE_ORPHAN_YIELD_ERROR = "scf.yield must be directly in an scf.for body or in "
                                             "a branch of an scf.if_else with results";

/* Python core/ir.py::_LOOP_EARLY_YIELD_ERROR, same text. */
static const char* const ROCKE_LOOP_EARLY_YIELD_ERROR
    = "scf.for body yields before its last op; a loop takes its values only from the scf.yield "
      "that ends its body";

static const rocke_op_t* nested_orphan_yield(const rocke_op_t* op);

const rocke_op_t* rocke_i_orphan_yield(const rocke_op_t* const* ops, int num_ops)
{
    for(int i = 0; i < num_ops; i++)
    {
        if(ops[i]->opcode == ROCKE_OP_SCF_YIELD)
            return ops[i];
        const rocke_op_t* found = nested_orphan_yield(ops[i]);
        if(found)
            return found;
    }
    return NULL;
}

/* Python core/ir.py::_nested_orphan_yield: the first scf.yield in a region of
 * `op` that takes no yields, searched through every such region nested in it;
 * NULL when there is none or `op` (an scf.for, scf.if_else or scf.index_switch, whose
 * own rule covers its regions) takes its regions' yields. A NULL region holds no op. */
static const rocke_op_t* nested_orphan_yield(const rocke_op_t* op)
{
    if(op->opcode == ROCKE_OP_SCF_FOR || op->opcode == ROCKE_OP_SCF_IF_ELSE
       || op->opcode == ROCKE_OP_SCF_INDEX_SWITCH)
        return NULL;
    for(int r = 0; r < op->num_regions; r++)
    {
        const rocke_region_t* region = op->regions[r];
        const rocke_op_t* found
            = region ? rocke_i_orphan_yield(region->ops, region->num_ops) : NULL;
        if(found)
            return found;
    }
    return NULL;
}

/* The regions `op` holds: a NULL region, which rocke_i_op leaves when given no
 * regions array, is not counted, so the rules refuse it before it is read. */
static int present_region_count(const rocke_op_t* op)
{
    int count = 0;
    for(int r = 0; r < op->num_regions; r++)
    {
        if(op->regions[r])
            count++;
    }
    return count;
}

/* Python core/ir.py::_single_region_error: the refusal for `op` when it does
 * not hold exactly one region, its `region_role` region ("body", "then"),
 * written into `buf`, or NULL when it does. A NULL region counts as missing
 * (present_region_count). */
static const char*
    single_region_error(const rocke_op_t* op, const char* region_role, char* buf, size_t cap)
{
    const int num_regions = present_region_count(op);
    if(op->num_regions == 1 && num_regions == 1)
        return NULL;
    snprintf(buf,
             cap,
             "%s: expected 1 %s region, got %d",
             rocke_opcode_name(op->opcode),
             region_role,
             num_regions);
    return buf;
}

const char* rocke_i_scf_for_region_error(const rocke_op_t* op, char* buf, size_t cap)
{
    return single_region_error(op, "body", buf, cap);
}

const char* rocke_i_scf_if_condition_error(const rocke_op_t* op, char* buf, size_t cap)
{
    if(op->num_operands == 1)
        return NULL;
    snprintf(buf, cap, "scf.if expects exactly 1 condition operand");
    return buf;
}

const char* rocke_i_scf_if_region_error(const rocke_op_t* op, char* buf, size_t cap)
{
    return single_region_error(op, "then", buf, cap);
}

const char* rocke_i_scf_if_error(const rocke_op_t* op, char* buf, size_t cap)
{
    if(rocke_i_scf_if_condition_error(op, buf, cap))
        return buf;
    return rocke_i_scf_if_region_error(op, buf, cap);
}

/* Python core/ir.py::_scf_for_carried_count_error: the refusal for the scf.for
 * `op` when its counts of carried values disagree, written into `buf`, or NULL
 * when they agree. The num_iter_args attr (0 when absent) gives the count, and
 * only an int attr can give it (a bool, a float or a string is refused, as
 * Python refuses anything but a plain int); the init operands (the operands
 * after lower, upper and step), the iter_args metadata list (empty when
 * absent) and the results each hold one entry per carried value. */
static const char* scf_for_carried_count_error(const rocke_op_t* op, char* buf, size_t cap)
{
    const rocke_attr_value_t* declared = rocke_attr_get(&op->attrs, "num_iter_args");
    if(declared && declared->kind != ROCKE_ATTR_INT)
    {
        snprintf(buf, cap, "scf.for num_iter_args must be an integer count of carried values");
        return buf;
    }
    const int64_t count = declared ? declared->u.i : 0;
    const rocke_attr_value_t* metadata = rocke_attr_get(&op->attrs, "iter_args");
    if(metadata && !rocke_i_attr_is_list(metadata))
    {
        snprintf(buf, cap, "scf.for iter_args metadata must be a list");
        return buf;
    }
    const struct
    {
        const char* what;
        int actual;
    } counts[] = {
        {"init operands", op->num_operands > 3 ? op->num_operands - 3 : 0},
        {"metadata entries", metadata ? metadata->u.list.count : 0},
        {"results", op->num_results},
    };
    for(const auto& entry : counts)
    {
        if(entry.actual != count)
        {
            snprintf(buf,
                     cap,
                     "scf.for declares %lld iter_args but has %d %s",
                     (long long)count,
                     entry.actual,
                     entry.what);
            return buf;
        }
    }
    return NULL;
}

/* Declared in ir_internal.h. "None" is Python's spelling of the missing type,
 * so both engines write the same text. */
bool rocke_i_untyped_value_message(const rocke_type_t* type,
                                   const char* what,
                                   int index,
                                   const char* expected,
                                   char* buf,
                                   size_t cap)
{
    if(type != NULL && type->name != NULL)
        return false;
    snprintf(buf, cap, "%s %d failed - type=None, expected %s", what, index, expected);
    return true;
}

/* Python core/ir.py::_scf_for_metadata_entry_error: whether the iter_args
 * metadata entries of the scf.for `op`, whose carried-value counts agree
 * (scf_for_carried_count_error), describe its carried values. Returns ROCKE_OK,
 * or the status of the Python engine's exception with its refusal written into
 * `buf`. Entry i is a map whose "name" is a non-empty string and whose "type"
 * names the type of init operand i (operand 3 + i); result i has that type too.
 * An init operand or result with no type is a ROCKE_ERR_TYPE refusal
 * (rocke_i_untyped_value_message), made before its type is read, so scf_for_yield_error
 * can rely on every init type being named once this passes; every other
 * refusal is ROCKE_ERR_VALUE. */
static rocke_status_t scf_for_metadata_entry_error(const rocke_op_t* op, char* buf, size_t cap)
{
    const rocke_attr_value_t* metadata = rocke_attr_get(&op->attrs, "iter_args");
    const int count = metadata ? metadata->u.list.count : 0;
    for(int i = 0; i < count; i++)
    {
        const rocke_attr_map_t* entry = metadata->u.list.items[i];
        if(!entry)
        {
            snprintf(buf, cap, "scf.for iter_arg %d metadata must be a map", i);
            return ROCKE_ERR_VALUE;
        }
        const char* name = rocke_attr_get_str(entry, "name");
        if(!name || !*name)
        {
            snprintf(buf, cap, "scf.for iter_arg %d metadata has no name", i);
            return ROCKE_ERR_VALUE;
        }
        const char* type_name = rocke_attr_get_str(entry, "type");
        if(!type_name)
        {
            rocke_i_untyped_loop_value_message(name, buf, cap);
            return ROCKE_ERR_VALUE;
        }
        const rocke_type_t* init_type = op->operands[3 + i]->type;
        if(rocke_i_untyped_value_message(
               init_type, "scf.for init operand", i, "an IR type", buf, cap))
            return ROCKE_ERR_TYPE;
        if(strcmp(type_name, init_type->name) != 0)
        {
            snprintf(buf,
                     cap,
                     "scf.for iter_arg %s metadata type '%s' does not match init type '%s'",
                     name,
                     type_name,
                     init_type->name);
            return ROCKE_ERR_VALUE;
        }
        const rocke_type_t* result_type = op->results[i]->type;
        if(rocke_i_untyped_value_message(
               result_type, "scf.for result", i, init_type->name, buf, cap))
            return ROCKE_ERR_TYPE;
        if(!rocke_type_eq(result_type, init_type))
        {
            snprintf(buf,
                     cap,
                     "scf.for result type '%s' does not match iter_arg %s type '%s'",
                     result_type->name,
                     name,
                     init_type->name);
            return ROCKE_ERR_VALUE;
        }
    }
    return ROCKE_OK;
}

/* Python core/ir.py::_scf_for_yield_error: whether the scf.yield ops directly
 * in the body of the scf.for `op`, whose carried-value counts agree
 * (scf_for_carried_count_error), are sound. Returns ROCKE_OK, or the status of
 * the Python engine's exception with its refusal written into `buf`. The loop
 * takes its carried values from the one scf.yield that ends its body, so the
 * body yields only at its end; it ends in a yield of one value per init operand
 * (the operands after lower, upper and step), of that operand's type, whenever
 * the loop carries any. A loop that carries none may end in an empty yield or
 * in none. A yielded value with no type is a ROCKE_ERR_TYPE refusal
 * (rocke_i_untyped_value_message), made before its type is read; every other refusal
 * is ROCKE_ERR_VALUE. The loop holds one body region
 * (rocke_i_scf_for_region_error). */
static rocke_status_t scf_for_yield_error(const rocke_op_t* op, char* buf, size_t cap)
{
    const rocke_region_t* body = op->regions[0];
    const int count = op->num_operands > 3 ? op->num_operands - 3 : 0;
    for(int i = 0; i + 1 < body->num_ops; i++)
    {
        if(body->ops[i]->opcode == ROCKE_OP_SCF_YIELD)
        {
            snprintf(buf, cap, "%s", ROCKE_LOOP_EARLY_YIELD_ERROR);
            return ROCKE_ERR_VALUE;
        }
    }
    if(body->num_ops == 0 || body->ops[body->num_ops - 1]->opcode != ROCKE_OP_SCF_YIELD)
    {
        if(count == 0)
            return ROCKE_OK;
        snprintf(buf,
                 cap,
                 "scf.for carries %d values, so its body must end in scf.yield of %d values",
                 count,
                 count);
        return ROCKE_ERR_VALUE;
    }
    const rocke_op_t* closing_yield = body->ops[body->num_ops - 1];
    if(closing_yield->num_operands != count)
    {
        snprintf(buf,
                 cap,
                 "scf.for carries %d values, but its body yields %d values",
                 count,
                 closing_yield->num_operands);
        return ROCKE_ERR_VALUE;
    }
    for(int i = 0; i < count; i++)
    {
        const rocke_type_t* init_type = op->operands[3 + i]->type;
        const rocke_type_t* value_type = closing_yield->operands[i]->type;
        if(rocke_i_untyped_value_message(
               value_type, "scf.for body yield", i, init_type->name, buf, cap))
            return ROCKE_ERR_TYPE;
        if(!rocke_type_eq(value_type, init_type))
        {
            snprintf(buf,
                     cap,
                     "scf.for iter_arg %d is %s, but its body yields %s",
                     i,
                     init_type->name,
                     value_type->name);
            return ROCKE_ERR_VALUE;
        }
    }
    return ROCKE_OK;
}

rocke_status_t rocke_i_scf_for_error(const rocke_op_t* op, char* buf, size_t cap)
{
    if(rocke_i_scf_for_region_error(op, buf, cap))
        return ROCKE_ERR_VALUE;
    if(scf_for_carried_count_error(op, buf, cap))
        return ROCKE_ERR_VALUE;
    rocke_status_t status = scf_for_metadata_entry_error(op, buf, cap);
    if(status != ROCKE_OK)
        return status;
    if(rocke_i_scf_for_carried_descriptor_error(op, buf, cap))
        return ROCKE_ERR_VALUE;
    status = scf_for_yield_error(op, buf, cap);
    if(status != ROCKE_OK)
        return status;
    const rocke_region_t* body = op->regions[0];
    for(int i = 0; i < body->num_ops; i++)
    {
        if(nested_orphan_yield(body->ops[i]))
        {
            snprintf(buf, cap, "%s", ROCKE_ORPHAN_YIELD_ERROR);
            return ROCKE_ERR_VALUE;
        }
    }
    return ROCKE_OK;
}

/* Python core/ir.py::_index_switch_check: the refusal for a malformed scf.index_switch,
 * written into `err`, or ROCKE_OK; on success *out_cases is its case count and
 * *out_default says whether it has a default region. Its attributes are read as the
 * Python checker does: num_cases an int of at least 1, default a bool when present. */
rocke_status_t rocke_i_index_switch_check(
    const rocke_op_t* op, int* out_cases, bool* out_default, char* err, size_t err_cap)
{
    int64_t cases = 0;
    bool has_default = false;
    const rocke_attr_value_t* default_attr = rocke_attr_get(&op->attrs, "default");
    if(!rocke_attr_get_int(&op->attrs, "num_cases", &cases) || cases < 1
       || (default_attr && default_attr->kind != ROCKE_ATTR_BOOL))
    {
        snprintf(
            err,
            err_cap,
            "scf.index_switch needs num_cases (an integer of at least 1) and default (a bool)");
        return ROCKE_ERR_VALUE;
    }
    if(default_attr)
        has_default = default_attr->u.b;
    if(op->num_operands != 1 || !rocke_type_eq(op->operands[0]->type, rocke_i32()))
    {
        snprintf(err, err_cap, "scf.index_switch takes one i32 index");
        return ROCKE_ERR_VALUE;
    }
    if((int64_t)op->num_regions != cases + (has_default ? 1 : 0))
    {
        snprintf(err,
                 err_cap,
                 "scf.index_switch with %lld case(s) and default %s has %d region(s)",
                 (long long)cases,
                 has_default ? "True" : "False",
                 op->num_regions);
        return ROCKE_ERR_VALUE;
    }
    for(int r = 0; r < op->num_regions; r++)
    {
        const rocke_region_t* region = op->regions[r];
        const rocke_op_t* last
            = region && region->num_ops > 0 ? region->ops[region->num_ops - 1] : NULL;
        const bool yields_here = last && last->opcode == ROCKE_OP_SCF_YIELD;
        if(op->num_results == 0)
        {
            if(yields_here)
            {
                snprintf(err, err_cap, "scf.index_switch without results: a region yields a value");
                return ROCKE_ERR_VALUE;
            }
            continue;
        }
        if(!yields_here || last->num_operands != op->num_results)
        {
            snprintf(err,
                     err_cap,
                     "scf.index_switch region %d must end in an scf.yield of %d value(s)",
                     r,
                     op->num_results);
            return ROCKE_ERR_VALUE;
        }
        for(int k = 0; k < op->num_results; k++)
        {
            const rocke_type_t* value_type = last->operands[k]->type;
            const rocke_type_t* result_type = op->results[k]->type;
            if(!rocke_type_eq(value_type, result_type))
            {
                snprintf(err,
                         err_cap,
                         "scf.index_switch region %d yields %s for a %s result",
                         r,
                         value_type->name,
                         result_type->name);
                return ROCKE_ERR_VALUE;
            }
        }
    }
    *out_cases = (int)cases;
    *out_default = has_default;
    return ROCKE_OK;
}

rocke_status_t rocke_i_check_control_flow(const rocke_region_t* region, char* err, size_t err_cap)
{
    if(!region)
        return ROCKE_OK;
    for(int i = 0; i < region->num_ops; i++)
    {
        const rocke_op_t* op = region->ops[i];
        if(op->opcode == ROCKE_OP_SCF_FOR)
        {
            const rocke_status_t status = rocke_i_scf_for_error(op, err, err_cap);
            if(status != ROCKE_OK)
                return status;
        }
        else if(op->opcode == ROCKE_OP_SCF_IF)
        {
            if(rocke_i_scf_if_error(op, err, err_cap))
                return ROCKE_ERR_VALUE;
        }
        else if(op->opcode == ROCKE_OP_SCF_IF_ELSE)
        {
            const rocke_op_t* yields[2];
            const rocke_status_t status = rocke_i_if_else_yields(op, yields, err, err_cap);
            if(status != ROCKE_OK)
                return status;
        }
        else if(op->opcode == ROCKE_OP_SCF_INDEX_SWITCH)
        {
            int cases;
            bool has_default;
            const rocke_status_t status
                = rocke_i_index_switch_check(op, &cases, &has_default, err, err_cap);
            if(status != ROCKE_OK)
                return status;
        }
        for(int r = 0; r < op->num_regions; r++)
        {
            const rocke_status_t status = rocke_i_check_control_flow(op->regions[r], err, err_cap);
            if(status != ROCKE_OK)
                return status;
        }
    }
    return ROCKE_OK;
}

/* Python core/ir.py::_if_else_result_type_error; the types and texts are the
 * Python engine's. A result with no type is refused first
 * (rocke_i_untyped_value_message), before its name is read; a packed-only type has no
 * value form; an LDS allocation is a name the lowerings resolve to its base,
 * not a value, so neither a phi nor a HIP variable can hold one. */
rocke_status_t rocke_i_check_if_else_result_type(int index,
                                                 const rocke_type_t* result_type,
                                                 char* err,
                                                 size_t err_cap)
{
    if(rocke_i_untyped_value_message(
           result_type, "scf.if_else result", index, "an IR type", err, err_cap))
    {
        return ROCKE_ERR_TYPE;
    }
    if(rocke_i_packed_only_value_error("scf.if_else", result_type, err, err_cap) != NULL)
    {
        return ROCKE_ERR_TYPE;
    }
    if(result_type && result_type->kind == ROCKE_TYPE_SMEM)
    {
        snprintf(err,
                 err_cap,
                 "scf.if_else result %d is an LDS allocation, which an if/else cannot carry; "
                 "allocate before the if/else and yield an offset into the allocation instead",
                 index);
        return ROCKE_ERR_VALUE;
    }
    return ROCKE_OK;
}

/* Python core/ir.py::_if_else_branch_yield_error, which returns the refusal
 * only, and _if_else_yields, which reads the closing yield: the scf.yield that
 * ends branch `branch` (0 then, 1 else) of the scf.if_else `op`, whose
 * condition and branch counts and result types rocke_i_if_else_yields has
 * checked, in `*out_yield` (NULL when `op` has no results). Only that closing
 * scf.yield has its values taken, so a branch holds no other, directly or in a
 * region nested in it that takes no yields (rocke_i_orphan_yield). Returns
 * ROCKE_OK, or the status of the Python engine's exception with its refusal
 * written into `err`: a TypeError for a yielded value with no type
 * (rocke_i_untyped_value_message), returned before any rule reads its type, and a
 * ValueError for every other refusal. */
static rocke_status_t if_else_branch_yield(
    const rocke_op_t* op, int branch, const rocke_op_t** out_yield, char* err, size_t err_cap)
{
    static const char* const branch_names[2] = {"then", "else"};
    const char* name = branch_names[branch];
    const rocke_region_t* region = op->regions[branch];
    const rocke_op_t* yld;
    int count = op->num_results;
    int i;

    *out_yield = NULL;
    if(count == 0)
    {
        if(rocke_i_orphan_yield(region->ops, region->num_ops))
        {
            snprintf(err,
                     err_cap,
                     "scf.if_else has no results, so its %s branch cannot contain scf.yield",
                     name);
            return ROCKE_ERR_VALUE;
        }
        return ROCKE_OK;
    }
    if(region->num_ops == 0 || region->ops[region->num_ops - 1]->opcode != ROCKE_OP_SCF_YIELD)
    {
        snprintf(err,
                 err_cap,
                 "scf.if_else has %d results, so its %s branch must end in scf.yield of %d values",
                 count,
                 name,
                 count);
        return ROCKE_ERR_VALUE;
    }
    if(rocke_i_orphan_yield(region->ops, region->num_ops - 1))
    {
        snprintf(err,
                 err_cap,
                 "scf.if_else has %d results, so its %s branch must yield only at its end",
                 count,
                 name);
        return ROCKE_ERR_VALUE;
    }
    yld = region->ops[region->num_ops - 1];
    if(yld->num_operands != count)
    {
        snprintf(err,
                 err_cap,
                 "scf.if_else has %d results, but its %s branch yields %d values",
                 count,
                 name,
                 yld->num_operands);
        return ROCKE_ERR_VALUE;
    }
    for(i = 0; i < count; i++)
    {
        const rocke_type_t* result_type = op->results[i]->type;
        const rocke_value_t* value = yld->operands[i];
        const rocke_type_t* value_type = value->type;
        /* Neither the phi (LLVM) nor the variable (HIP) that holds a result
         * can hold the lowered descriptor. */
        if(rocke_i_is_buffer_descriptor(value))
        {
            snprintf(err,
                     err_cap,
                     "scf.if_else result %d: its %s branch yields a buffer descriptor, which an "
                     "if/else cannot carry; yield the values the descriptor is built from and "
                     "build it after the if/else",
                     i,
                     name);
            return ROCKE_ERR_VALUE;
        }
        char what[32];
        snprintf(what, sizeof what, "scf.if_else %s branch yield", name);
        if(rocke_i_untyped_value_message(value_type, what, i, result_type->name, err, err_cap))
        {
            return ROCKE_ERR_TYPE;
        }
        if(!rocke_type_eq(value_type, result_type))
        {
            snprintf(err,
                     err_cap,
                     "scf.if_else result %d is %s, but its %s branch yields %s",
                     i,
                     result_type->name,
                     name,
                     value_type->name);
            return ROCKE_ERR_VALUE;
        }
    }
    *out_yield = yld;
    return ROCKE_OK;
}

rocke_status_t rocke_i_if_else_yields(const rocke_op_t* op,
                                      const rocke_op_t* out_yields[2],
                                      char* err,
                                      size_t err_cap)
{
    out_yields[0] = NULL;
    out_yields[1] = NULL;
    /* The counts first: serialized IR reaches the verifier and the lowerings
     * without passing the builder. A NULL branch is not counted
     * (present_region_count). */
    const int num_branches = present_region_count(op);
    if(op->num_operands != 1 || op->num_regions != 2 || num_branches != 2)
    {
        snprintf(err,
                 err_cap,
                 "scf.if_else: expected 1 condition / 2 branches, got %d / %d",
                 op->num_operands,
                 num_branches);
        return ROCKE_ERR_VALUE;
    }
    for(int i = 0; i < op->num_results; i++)
    {
        const rocke_status_t status
            = rocke_i_check_if_else_result_type(i, op->results[i]->type, err, err_cap);
        if(status != ROCKE_OK)
        {
            return status;
        }
    }
    for(int branch = 0; branch < 2; branch++)
    {
        const rocke_status_t status
            = if_else_branch_yield(op, branch, &out_yields[branch], err, err_cap);
        if(status != ROCKE_OK)
        {
            return status;
        }
    }
    return ROCKE_OK;
}

void rocke_b_ret(rocke_ir_builder_t* b)
{
    if(!rocke_i_live(b))
        return;
    rocke_i_op0(b, ROCKE_OP_CF_RETURN, NULL, 0, NULL);
}
