// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * attention_dense_strides.cpp -- device side of kernels/common/_attention_dense_strides.py
 * (see rocke/instance_attention_dense_strides.h for the correspondence).
 */
#include "rocke/instance_attention_dense_strides.h"

rocke_dense_stride_params_t rocke_declare_dense_stride_params(rocke_ir_builder_t* b)
{
    rocke_dense_stride_params_t params;
    for(int i = 0; i < ROCKE_DENSE_STRIDE_COUNT; ++i)
        params.values[i] = rocke_b_param(b, ROCKE_DENSE_STRIDE_PARAMS[i], rocke_i32(), NULL);
    return params;
}

rocke_value_t* rocke_dense_stride(const rocke_dense_stride_params_t* params,
                                  rocke_dense_stride_tensor_t tensor,
                                  rocke_dense_stride_axis_t axis)
{
    return params->values[3 * tensor + axis];
}

rocke_value_t* rocke_emit_dense_slab_ptr(rocke_ir_builder_t* b,
                                         const rocke_dense_stride_params_t* params,
                                         rocke_value_t* ptr,
                                         rocke_value_t* batch,
                                         rocke_value_t* head,
                                         rocke_dense_stride_tensor_t tensor)
{
    rocke_value_t* batch64 = rocke_b_zext(b, batch, rocke_i64());
    rocke_value_t* batch_stride64 = rocke_b_zext(
        b, rocke_dense_stride(params, tensor, ROCKE_DENSE_STRIDE_BATCH), rocke_i64());
    rocke_value_t* batch_elems = rocke_b_mul(b, batch64, batch_stride64);
    rocke_value_t* head64 = rocke_b_zext(b, head, rocke_i64());
    rocke_value_t* head_stride64
        = rocke_b_zext(b, rocke_dense_stride(params, tensor, ROCKE_DENSE_STRIDE_HEAD), rocke_i64());
    rocke_value_t* head_elems = rocke_b_mul(b, head64, head_stride64);
    rocke_value_t* elems = rocke_b_add(b, batch_elems, head_elems);
    rocke_value_t* elem_bytes = rocke_b_const_i64(b, ROCKE_DENSE_ELEM_BYTES);
    rocke_value_t* byte_off = rocke_b_mul(b, elems, elem_bytes);
    return rocke_b_global_ptr_add(b, ptr, byte_off);
}

rocke_value_t* rocke_dense_slab_bytes(rocke_ir_builder_t* b,
                                      rocke_value_t* rows,
                                      rocke_value_t* token_stride,
                                      int head_size,
                                      int elem_bytes)
{
    rocke_value_t* one = rocke_b_const_i32(b, 1);
    rocke_value_t* last_row = rocke_b_sub(b, rows, one);
    rocke_value_t* last_row_elems = rocke_b_mul(b, last_row, token_stride);
    rocke_value_t* head = rocke_b_const_i32(b, head_size);
    rocke_value_t* last = rocke_b_add(b, last_row_elems, head);
    rocke_value_t* zero = rocke_b_const_i32(b, 0);
    rocke_value_t* nonempty = rocke_b_cmp_gt(b, rows, zero);
    rocke_value_t* bytes_per_elem = rocke_b_const_i32(b, elem_bytes);
    rocke_value_t* bytes = rocke_b_mul(b, last, bytes_per_elem);
    rocke_value_t* empty = rocke_b_const_i32(b, 0);
    return rocke_b_select(b, nonempty, bytes, empty);
}
