/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_tdm_gather_internal.h -- PRIVATE port of
 * TdmGatherLoader (kernels/common/_conv_implicit_gemm_common.py), the gfx1250
 * TDM gather loader of the im2col A tile of the implicit-GEMM conv wavelet
 * pipelines (forward and data gradient). Declares no public API.
 *
 *   Python                                  C++ (this header)
 *   -------------------------------------   -----------------------------------
 *   TdmGatherLoader(...)                    rocke_conv_tdm_gather_t
 *   .pad_fields()                           rocke_conv_tdm_gather_pad_fields
 *   .prepare(b, tid=, descriptor=,          rocke_conv_tdm_gather_prepare
 *            num_bytes=)
 *   .issue(b, staged=, ptr=, smem_dst=)     rocke_conv_tdm_gather_issue
 *
 * The ops are emitted in the Python order (byte identity).
 */
#ifndef ROCKE_INSTANCE_CONV_TDM_GATHER_INTERNAL_H
#define ROCKE_INSTANCE_CONV_TDM_GATHER_INTERNAL_H

#include <stdbool.h>

#include "rocke/helper_rocke.helpers.loads.h" /* rocke_loads_descriptor_fn */
#include "rocke/ir.h"

/* The row-index slots of one wave: a slot holds wave_size rows. The widest
 * tile (256 rows over one load wave of 32 lanes) needs 8. */
#define ROCKE_CONV_TDM_GATHER_MAX_SLOTS 16

typedef struct rocke_conv_tdm_gather
{
    int tile_rows;
    int tile_cols;
    int num_waves;
    int wave_size;
    int elem_bytes;
    int row_pitch_elems;
} rocke_conv_tdm_gather_t;

/* What prepare() hands to issue(): the scalar load-wave index and, per slot,
 * each lane's row index. */
typedef struct rocke_conv_tdm_gather_staged
{
    rocke_value_t* wave;
    rocke_value_t* indices[ROCKE_CONV_TDM_GATHER_MAX_SLOTS];
    int num_slots;
} rocke_conv_tdm_gather_staged_t;

static inline int rocke_conv_tdm_gather_rows_per_wave(const rocke_conv_tdm_gather_t* g)
{
    return g->tile_rows / g->num_waves;
}

static inline int rocke_conv_tdm_gather_num_insts(const rocke_conv_tdm_gather_t* g)
{
    return rocke_conv_tdm_gather_rows_per_wave(g) / ROCKE_TDM_GATHER_ROWS;
}

static inline int rocke_conv_tdm_gather_num_slots(const rocke_conv_tdm_gather_t* g)
{
    return (rocke_conv_tdm_gather_rows_per_wave(g) + g->wave_size - 1) / g->wave_size;
}

/* The TDM (pad_interval, pad_amount) of the LDS row pad; *pad_interval is -1
 * for an unpadded row. Returns false with the encode_tdm_padding message in
 * `reason` when the pad cannot be expressed. */
bool rocke_conv_tdm_gather_pad_fields(const rocke_conv_tdm_gather_t* g,
                                      int* pad_interval,
                                      int* pad_amount,
                                      char* reason,
                                      size_t reason_cap);

void rocke_conv_tdm_gather_prepare(rocke_ir_builder_t* b,
                                   const rocke_conv_tdm_gather_t* g,
                                   rocke_value_t* tid,
                                   rocke_loads_descriptor_fn descriptor,
                                   void* descriptor_user,
                                   rocke_value_t* num_bytes,
                                   rocke_conv_tdm_gather_staged_t* out);

void rocke_conv_tdm_gather_issue(rocke_ir_builder_t* b,
                                 const rocke_conv_tdm_gather_t* g,
                                 const rocke_conv_tdm_gather_staged_t* staged,
                                 rocke_value_t* ptr,
                                 rocke_value_t* smem_dst);

#endif /* ROCKE_INSTANCE_CONV_TDM_GATHER_INTERNAL_H */
