// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_attention_dense_strides.h -- device side of the dense attention
 * launch-time strides, C++ twin of the IR-emitting part of the library's
 * kernels/common/_attention_dense_strides.py. The parameter names and the host
 * values live in rocke/instance_attention_dense_spec.h
 * (ROCKE_DENSE_STRIDE_PARAMS, rocke_attention_dense_packed_launch_strides).
 *
 *   Python                                    C99
 *   DENSE_ELEM_BYTES                          ROCKE_DENSE_ELEM_BYTES
 *   declare_dense_stride_params(b)        ->  rocke_declare_dense_stride_params
 *   strides[f"stride_{t}_{axis}"]         ->  rocke_dense_stride(params, t, axis)
 *   emit_dense_slab_ptr(b, strides, ...)  ->  rocke_emit_dense_slab_ptr
 *   dense_slab_bytes(rows, stride, b=b)   ->  rocke_dense_slab_bytes
 *
 * Every function emits its ops one per statement, in the Python order: the
 * byte-identity gate holds the two engines together.
 */
#ifndef ROCKE_INSTANCE_ATTENTION_DENSE_STRIDES_H
#define ROCKE_INSTANCE_ATTENTION_DENSE_STRIDES_H

#include "rocke/instance_attention_dense_spec.h"
#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Bytes per element of every dense fp16 / bf16 tensor. */
#define ROCKE_DENSE_ELEM_BYTES 2

/* The tensors and axes of the 12 stride parameters, in declaration order
 * (ROCKE_DENSE_STRIDE_PARAMS[3 * tensor + axis]). */
typedef enum rocke_dense_stride_tensor
{
    ROCKE_DENSE_STRIDE_Q = 0,
    ROCKE_DENSE_STRIDE_K = 1,
    ROCKE_DENSE_STRIDE_V = 2,
    ROCKE_DENSE_STRIDE_O = 3,
} rocke_dense_stride_tensor_t;
typedef enum rocke_dense_stride_axis
{
    ROCKE_DENSE_STRIDE_BATCH = 0,
    ROCKE_DENSE_STRIDE_HEAD = 1,
    ROCKE_DENSE_STRIDE_TOKEN = 2,
} rocke_dense_stride_axis_t;

/* The 12 i32 stride parameters of a dense kernel, owned by the builder's arena. */
typedef struct rocke_dense_stride_params
{
    rocke_value_t* values[ROCKE_DENSE_STRIDE_COUNT];
} rocke_dense_stride_params_t;

/* Declare the 12 stride parameters on b, in ROCKE_DENSE_STRIDE_PARAMS order. Call it
 * after every other parameter: the strides are the constant tail of the dense ABI. */
rocke_dense_stride_params_t rocke_declare_dense_stride_params(rocke_ir_builder_t* b);

/* The stride parameter of one tensor along one axis. */
rocke_value_t* rocke_dense_stride(const rocke_dense_stride_params_t* params,
                                  rocke_dense_stride_tensor_t tensor,
                                  rocke_dense_stride_axis_t axis);

/* ptr moved to the (batch, head) slab of tensor: one 64-bit pointer add of
 * ROCKE_DENSE_ELEM_BYTES * (batch * stride_batch + head * stride_head) bytes, each
 * operand zero-extended to i64 first (the host admits only non-negative strides). */
rocke_value_t* rocke_emit_dense_slab_ptr(rocke_ir_builder_t* b,
                                         const rocke_dense_stride_params_t* params,
                                         rocke_value_t* ptr,
                                         rocke_value_t* batch,
                                         rocke_value_t* head,
                                         rocke_dense_stride_tensor_t tensor);

/* The i32 num_records of a K/V slab buffer resource over its first rows rows:
 * rows > 0 ? elem_bytes * ((rows - 1) * token_stride + head_size) : 0. */
rocke_value_t* rocke_dense_slab_bytes(rocke_ir_builder_t* b,
                                      rocke_value_t* rows,
                                      rocke_value_t* token_stride,
                                      int head_size,
                                      int elem_bytes);

#ifdef __cplusplus
} /* extern "C" */
#endif
#endif /* ROCKE_INSTANCE_ATTENTION_DENSE_STRIDES_H */
