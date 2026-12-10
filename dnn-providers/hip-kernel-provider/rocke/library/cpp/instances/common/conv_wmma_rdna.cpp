// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_wmma_rdna.cpp -- C++ port of library/kernels/common/conv_wmma_rdna.py:
 * the 16x16x16 WMMA atom and the register-staged LDS accesses of the wave32
 * WMMA direct families (forward and dgrad) on RDNA (see
 * rocke/instance_conv_wmma_rdna_internal.h).
 */
#include "rocke/instance_conv_wmma_rdna_internal.h"

#include <stdio.h>
#include <string.h>

#include <string>

#include "rocke/arch_target.h" /* rocke_mma_catalog_has_shape */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_spec_set_reason */
#include "rocke/instance_conv_fwd_wmma_gate_internal.h" /* rocke_wmma_ab_dtype */
#include "rocke/ir_internal.h" /* rocke_i_set_err_msg */

int rocke_rdna_wmma_frag(const rocke_archtarget_t* target)
{
    /* RDNA_STAGED_FAMILIES */
    if(target == NULL || target->target_family == NULL)
        return 0;
    if(strcmp(target->target_family, "gfx12_rdna") == 0)
        return 8;
    if(strcmp(target->target_family, "gfx11_rdna") == 0)
        return 16;
    return 0;
}

bool rocke_rdna_wmma_ok(const rocke_archtarget_t* target,
                        const char* arch,
                        const char* dtype,
                        char* reason,
                        size_t reason_cap)
{
    char msg[512];
    if(rocke_rdna_wmma_frag(target) == 0)
    {
        snprintf(msg, sizeof msg, "no register-staged WMMA layout on %s", arch);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    const char* ab = rocke_wmma_ab_dtype(dtype);
    if(!rocke_mma_catalog_has_shape(
           rocke_archtarget_mma(target), "wmma", ab, ab, "fp32", 16, 16, ROCKE_RDNA_WMMA_K))
    {
        snprintf(msg, sizeof msg, "missing wmma_f32_16x16x16_%s on %s", ab, arch);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    return true;
}

const char* rocke_rdna_wmma_op_id(rocke_ir_builder_t* b,
                                  const char* dtype,
                                  const char* arch,
                                  const char* who)
{
    const char* ab = rocke_wmma_ab_dtype(dtype);
    const rocke_archtarget_t* target = rocke_archtarget_from_gfx(arch);
    const rocke_mmaop_t* op
        = target == NULL || rocke_rdna_wmma_frag(target) == 0
              ? NULL
              : rocke_archtarget_op_for_shape(
                    target, "wmma", ab, ab, "fp32", 16, 16, ROCKE_RDNA_WMMA_K, NULL);
    if(op == NULL || op->op_id == NULL)
    {
        const std::string msg = std::string(who) + ": no WMMA atom";
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, msg.c_str());
        return NULL;
    }
    return op->op_id;
}

rocke_value_t* rocke_rdna_read_frag(rocke_ir_builder_t* b,
                                    rocke_value_t* smem,
                                    rocke_value_t* c0,
                                    rocke_value_t* addr,
                                    const rocke_type_t* io_type,
                                    int frag)
{
    rocke_value_t* idx[2] = {c0, addr};
    rocke_value_t* lo = rocke_b_smem_load_vN(b, smem, idx, 2, io_type, 8);
    if(frag == 8)
        return lo;
    rocke_value_t* idx_hi[2] = {c0, rocke_b_add(b, addr, rocke_b_const_i32(b, 8))};
    rocke_value_t* hi = rocke_b_smem_load_vN(b, smem, idx_hi, 2, io_type, 8);
    return rocke_b_vec_concat(b, lo, hi);
}

void rocke_rdna_stage_acc(rocke_ir_builder_t* b,
                          rocke_value_t* smem,
                          rocke_value_t* c0,
                          rocke_value_t* row_base,
                          rocke_value_t* col0,
                          rocke_value_t* lhalf,
                          rocke_value_t* val,
                          bool interleaved)
{
    if(!interleaved)
    {
        rocke_value_t* m = rocke_b_mul(b, lhalf, rocke_b_const_i32(b, 8));
        rocke_value_t* col = rocke_b_add(b, col0, m);
        rocke_value_t* off = rocke_b_add(b, row_base, col);
        rocke_value_t* idx[2] = {c0, off};
        rocke_b_smem_store_vN(b, smem, idx, 2, val, 8);
        return;
    }
    rocke_value_t* base = rocke_b_add(b, row_base, rocke_b_add(b, col0, lhalf));
    for(int i = 0; i < 8; ++i)
    {
        rocke_value_t* idx[2] = {c0, rocke_b_add(b, base, rocke_b_const_i32(b, 2 * i))};
        rocke_b_smem_store_vN(b, smem, idx, 2, rocke_b_vec_extract(b, val, i), 1);
    }
}

void rocke_rdna_transpose8(rocke_ir_builder_t* b,
                           rocke_value_t* const rows[8],
                           const rocke_type_t* elem,
                           rocke_value_t* out[8])
{
    rocke_value_t* w[8][4];
    rocke_value_t* words[8];
    for(int r = 0; r < 8; ++r)
        words[r] = rocke_b_vec_bitcast(b, rows[r], rocke_vector_type(b, rocke_i32(), 4));
    for(int r = 0; r < 8; ++r)
        for(int d = 0; d < 4; ++d)
            w[r][d] = rocke_b_vec_extract(b, words[r], d);
    for(int j = 0; j < 8; ++j)
    {
        const int d = j / 2;
        const int64_t sel = (j % 2) ? 0x07060302 : 0x05040100;
        rocke_value_t* dw[4];
        for(int e = 0; e < 4; ++e)
            dw[e] = rocke_b_byte_perm(b, w[2 * e + 1][d], w[2 * e][d], sel);
        rocke_value_t* packed = rocke_b_vec_pack(b, dw, 4, rocke_i32());
        out[j] = rocke_b_vec_bitcast(b, packed, rocke_vector_type(b, elem, 8));
    }
}
