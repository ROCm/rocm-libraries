/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_gemm_gett_hooks.h -- the `_gett` side channel of the
 * universal GEMM builder (Python spec._gett): the interface a native tensor
 * contraction (GETT) family implements to own the operand addressing, the
 * K-outer LDS layout, the fragment reads and the epilogue of a universal GEMM
 * body. The Python builder calls the same methods on whatever object is
 * attached. NULL keeps every GEMM kernel unchanged.
 */
#ifndef ROCKE_INSTANCE_GEMM_GETT_HOOKS_H
#define ROCKE_INSTANCE_GEMM_GETT_HOOKS_H

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The `_gett` side channel (opaque to C). */
struct rocke_gemm_gett_hooks;

#ifdef __cplusplus
}

#include <functional>
#include <vector>

struct rocke_gemm_gett_hooks
{
    using V = rocke_value_t;

    virtual ~rocke_gemm_gett_hooks() = default;

    /* mn: an MN-layout body (gemm_mn_operand owns the LDS stages); addr: the
     * hook owns the operand addressing; a_sub_perm: A's transpose reads in
     * QUAD_PERM order (MN body with the 16-byte epilogue) */
    bool mn = false;
    bool addr = true;
    bool a_sub_perm = false;

    /* geometry */
    virtual int lane_bytes(char nm) const = 0;
    virtual int passes(char nm) const = 0;
    virtual void lds_shape(char nm, int* shape) const = 0;
    virtual int wave_bytes(char nm) const = 0;
    virtual int pass_bytes(char nm) const = 0;

    /* params / bind / addressing */
    virtual void add_params(rocke_ir_builder_t* b) = 0;
    virtual void bind(rocke_ir_builder_t* b, V* tid, V* lane, V* warp_m_idx, V* warp_n_idx) = 0;
    virtual std::vector<V*> tile_voffs(rocke_ir_builder_t* b, char nm, V* mn0) = 0;
    virtual V* ktile_off_bytes(rocke_ir_builder_t* b, char nm, V* k_ld) = 0;
    virtual int pass_soff_bytes(char nm, int p) = 0;
    virtual V* frag(rocke_ir_builder_t* b, V* smem, char nm, int stage, int idx, int kk) = 0;
    virtual std::vector<V*> tile_end(rocke_ir_builder_t* b, const std::vector<V*>& acc) = 0;
    virtual void epilogue(rocke_ir_builder_t* b,
                          const std::vector<V*>& vals,
                          V* bm,
                          V* bn,
                          V* C,
                          V* warp_m_idx,
                          V* warp_n_idx,
                          V* lane,
                          const std::function<V*(V*)>& acc_out)
        = 0;
    /* epilogue_rve: the epilogue on the row-interleave vector epilogue's lane
     * layout (K-contiguous bodies): lane (q, cn) holds rows
     * row0 + v * mfmas_m + mi x columns col0 + ni as f32 accumulators
     * accf[mi * mfmas_n + ni][v] */
    virtual void epilogue_rve(rocke_ir_builder_t* b,
                              const std::vector<V*>& accf,
                              V* row0,
                              V* col0,
                              int mfmas_m,
                              int mfmas_n,
                              int c_per_lane,
                              V* C)
        = 0;
};

#endif /* __cplusplus */

#endif /* ROCKE_INSTANCE_GEMM_GETT_HOOKS_H */
