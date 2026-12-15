// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_tdm_gather.cpp -- C++ port of TdmGatherLoader
 * (kernels/common/_conv_implicit_gemm_common.py). The builder-call sequence of
 * each function is the Python one, so the emitted IR is byte-identical.
 */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "rocke/instance_conv_tdm_gather_internal.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */

bool rocke_conv_tdm_gather_pad_fields(const rocke_conv_tdm_gather_t* g,
                                      int* pad_interval,
                                      int* pad_amount,
                                      char* reason,
                                      size_t reason_cap)
{
    const int pad_elems = g->row_pitch_elems - g->tile_cols;
    if(pad_elems == 0)
    {
        *pad_interval = -1;
        *pad_amount = 0;
        return true;
    }
    return rocke_encode_tdm_padding((int64_t)g->tile_cols * g->elem_bytes,
                                    (int64_t)pad_elems * g->elem_bytes,
                                    pad_interval,
                                    pad_amount,
                                    reason,
                                    reason_cap)
           != 0;
}

void rocke_conv_tdm_gather_prepare(rocke_ir_builder_t* b,
                                   const rocke_conv_tdm_gather_t* g,
                                   rocke_value_t* tid,
                                   rocke_loads_descriptor_fn descriptor,
                                   void* descriptor_user,
                                   rocke_value_t* num_bytes,
                                   rocke_conv_tdm_gather_staged_t* out)
{
    const int num_slots = rocke_conv_tdm_gather_num_slots(g);
    int wave_shift = 0;
    rocke_value_t *c_elem_bytes, *c_oob, *wave, *lane, *row0, *c0;
    int slot;

    if(num_slots > ROCKE_CONV_TDM_GATHER_MAX_SLOTS)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "tdm_gather: too many row slots per wave");
        return;
    }
    while((1 << (wave_shift + 1)) <= g->wave_size)
        ++wave_shift;
    c_elem_bytes = rocke_b_const_i32(b, g->elem_bytes);
    c_oob = rocke_b_const_i32(b, -1);
    wave = rocke_b_readfirstlane(b, rocke_b_lshr(b, tid, rocke_b_const_i32(b, wave_shift)));
    lane = rocke_b_land(b, tid, rocke_b_const_i32(b, g->wave_size - 1));
    row0 = rocke_b_add(
        b,
        rocke_b_mul(b, wave, rocke_b_const_i32(b, rocke_conv_tdm_gather_rows_per_wave(g))),
        lane);
    c0 = rocke_b_const_i32(b, 0);
    out->wave = wave;
    out->num_slots = num_slots;
    for(slot = 0; slot < num_slots; ++slot)
    {
        rocke_value_t* valid = NULL;
        rocke_value_t* row
            = (slot == 0) ? row0 : rocke_b_add(b, row0, rocke_b_const_i32(b, slot * g->wave_size));
        rocke_value_t* off_elems = descriptor(b, row, c0, &valid, descriptor_user);
        rocke_value_t* in_bounds
            = rocke_b_cmp_ult(b, rocke_b_mul(b, off_elems, c_elem_bytes), num_bytes);
        rocke_value_t* ok = (valid == NULL) ? in_bounds : rocke_b_land(b, valid, in_bounds);
        out->indices[slot] = rocke_b_select(b, ok, off_elems, c_oob);
    }
}

void rocke_conv_tdm_gather_issue(rocke_ir_builder_t* b,
                                 const rocke_conv_tdm_gather_t* g,
                                 const rocke_conv_tdm_gather_staged_t* staged,
                                 rocke_value_t* ptr,
                                 rocke_value_t* smem_dst)
{
    int pad_interval, pad_amount;
    char reason[160];
    const int pitch_bytes = g->row_pitch_elems * g->elem_bytes;
    rocke_value_t *gaddr, *lds_base, *wave_off;
    int q;

    if(!rocke_conv_tdm_gather_pad_fields(g, &pad_interval, &pad_amount, reason, sizeof(reason)))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", reason);
        return;
    }
    gaddr = rocke_b_global_addr_of(b, ptr, rocke_b_const_i32(b, 0));
    lds_base = rocke_b_smem_addr_of(b, smem_dst);
    wave_off
        = rocke_b_mul(b,
                      staged->wave,
                      rocke_b_const_i32(b, rocke_conv_tdm_gather_rows_per_wave(g) * pitch_bytes));
    for(q = 0; q < rocke_conv_tdm_gather_num_insts(g); ++q)
    {
        const int slot = (q * ROCKE_TDM_GATHER_ROWS) / g->wave_size;
        const int lane0 = (q * ROCKE_TDM_GATHER_ROWS) % g->wave_size;
        rocke_value_t* rows[ROCKE_TDM_GATHER_ROWS];
        rocke_value_t* groups[5];
        rocke_value_t *byte_off, *lds;
        int t;
        for(t = 0; t < ROCKE_TDM_GATHER_ROWS; ++t)
        {
            rocke_value_t* c_lane = rocke_b_const_i32(b, lane0 + t);
            rows[t] = rocke_b_readlane(b, staged->indices[slot], c_lane);
        }
        byte_off = rocke_b_add(
            b, wave_off, rocke_b_const_i32(b, q * ROCKE_TDM_GATHER_ROWS * pitch_bytes));
        lds = rocke_b_smem_ptr_add(b, lds_base, rocke_b_zext(b, byte_off, rocke_i64()));
        if(!rocke_b_tdm_descriptor_gather(b,
                                          gaddr,
                                          lds,
                                          g->elem_bytes,
                                          rows,
                                          g->tile_cols,
                                          0,
                                          pad_interval,
                                          pad_amount,
                                          groups))
            return;
        rocke_b_tensor_load_to_lds(b, groups[0], groups[1], groups[2], groups[3], groups[4], 0);
    }
}
