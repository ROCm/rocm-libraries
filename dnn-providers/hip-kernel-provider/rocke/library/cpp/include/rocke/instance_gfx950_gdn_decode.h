/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_gfx950_gdn_decode.h -- first draft by tr/abi.py from
 * library/kernels/gfx950/gdn_decode.py (sha256 7aef4188567a);
 * hand-maintained from here.
 *
 * Rules: designs/generated_abi.md of the translator. Lists a function
 * returns are owned by the caller (free with free(); a list of strings:
 * free each string, then the list); errors of entries
 * that take the builder are recorded on it (false / NULL / -1), the
 * others fill reason.
 */
#ifndef ROCKE_INSTANCE_GFX950_GDN_DECODE_H
#define ROCKE_INSTANCE_GFX950_GDN_DECODE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif
#define ROCKE_GFX950_GDN_DECODE_GDN_DTYPES_N 2
extern const char* const ROCKE_GFX950_GDN_DECODE_GDN_DTYPES[ROCKE_GFX950_GDN_DECODE_GDN_DTYPES_N];

#define ROCKE_GFX950_GDN_DECODE_STATE_DTYPES_N 3
extern const char* const
    ROCKE_GFX950_GDN_DECODE_STATE_DTYPES[ROCKE_GFX950_GDN_DECODE_STATE_DTYPES_N];

#define ROCKE_GFX950_GDN_DECODE_CONV_WIDTH 4

#define ROCKE_GFX950_GDN_DECODE_STATE_HINTS_N 2
extern const char* const ROCKE_GFX950_GDN_DECODE_STATE_HINTS[ROCKE_GFX950_GDN_DECODE_STATE_HINTS_N];

#define ROCKE_GFX950_GDN_DECODE_ROW_LOADS_N 3
extern const char* const ROCKE_GFX950_GDN_DECODE_ROW_LOADS[ROCKE_GFX950_GDN_DECODE_ROW_LOADS_N];

typedef struct rocke_gfx950_gdn_decode_spec rocke_gfx950_gdn_decode_spec_t;

/* py: GdnDecodeSpec */
typedef struct rocke_gfx950_gdn_decode_spec
{
    int num_k_heads;
    int num_v_heads;
    int head_k_dim;
    int head_v_dim;
    const char* dtype;
    const char* state_dtype;
    bool use_qk_l2norm;
    const char* gate_kind;
    double lower_bound;
    bool fuse_gate;
    int wave_size;
    int num_warps;
    int warp_threads_k;
    int blocks_per_v_dim;
    bool simple;
    bool fuse_conv;
    bool fuse_out_norm;
    const char* state_load_hint;
    const char* state_store_hint;
    bool dpp_reduce;
    bool xcd_remap;
    bool stream_rows;
    bool interleave_cols;
    bool conv_once;
    bool norm_gate_once;
    bool out_lds;
    int waves_per_eu;
    const char* row_loads;
    bool state_saddr;
    const char* name;
} rocke_gfx950_gdn_decode_spec_t;

/* py: GdnDecodeSpec.block_size */
int rocke_gfx950_gdn_decode_spec_block_size(const rocke_gfx950_gdn_decode_spec_t* self);

/* py: GdnDecodeSpec.v_per_k_head */
int rocke_gfx950_gdn_decode_spec_v_per_k_head(const rocke_gfx950_gdn_decode_spec_t* self);

/* py: GdnDecodeSpec.conv_dim. Channels of the packed ``[q | k | v]`` row that ``fuse_conv`` reads. */
int rocke_gfx950_gdn_decode_spec_conv_dim(const rocke_gfx950_gdn_decode_spec_t* self);

/* py: GdnDecodeSpec.out_gate_activation. ``"silu"`` or ``"sigmoid"``: the fused output norm's gate activation. */
rocke_status_t rocke_gfx950_gdn_decode_spec_out_gate_activation(
    const rocke_gfx950_gdn_decode_spec_t* self, char* out, size_t out_cap);

/* py: GdnDecodeSpec.rows_per_lane. State rows each lane owns in the warp-tiled body (WTV_ITERS). */
int rocke_gfx950_gdn_decode_spec_rows_per_lane(const rocke_gfx950_gdn_decode_spec_t* self);

/* py: GdnDecodeSpec.dpp_reduce_on */
bool rocke_gfx950_gdn_decode_spec_dpp_reduce_on(const rocke_gfx950_gdn_decode_spec_t* self);

/* py: GdnDecodeSpec.xcd_remap_on */
bool rocke_gfx950_gdn_decode_spec_xcd_remap_on(const rocke_gfx950_gdn_decode_spec_t* self);

/* py: GdnDecodeSpec.stream_rows_on */
bool rocke_gfx950_gdn_decode_spec_stream_rows_on(const rocke_gfx950_gdn_decode_spec_t* self);

/* py: GdnDecodeSpec.interleave_cols_on */
bool rocke_gfx950_gdn_decode_spec_interleave_cols_on(const rocke_gfx950_gdn_decode_spec_t* self);

/* py: GdnDecodeSpec.state_saddr_on */
bool rocke_gfx950_gdn_decode_spec_state_saddr_on(const rocke_gfx950_gdn_decode_spec_t* self);

/* py: GdnDecodeSpec.kernel_name */
rocke_status_t rocke_gfx950_gdn_decode_spec_kernel_name(const rocke_gfx950_gdn_decode_spec_t* self,
                                                        char* out,
                                                        size_t out_cap);

/* py: GdnDecodeSpec<default>. Python's field defaults. */
rocke_gfx950_gdn_decode_spec_t rocke_gfx950_gdn_decode_spec_default(void);

/* py: is_valid_spec. Reject impossible/unsupported GDN decode configs before IR is built. */
bool rocke_gfx950_gdn_decode_is_valid_spec(const rocke_gfx950_gdn_decode_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap);

/* py: build_gdn_decode. Build the IR for one GDN single-token decode instance (dispatch). */
rocke_kernel_def_t* rocke_build_gfx950_gdn_decode_new(rocke_ir_builder_t* b,
                                                      const rocke_gfx950_gdn_decode_spec_t* spec,
                                                      const char* arch);

/* py: gdn_decode_grid. One workgroup per (sequence, value head, v-sub-block). */
bool rocke_gfx950_gdn_decode_gdn_decode_grid(int batch,
                                             const rocke_gfx950_gdn_decode_spec_t* spec,
                                             int* out,
                                             char* reason,
                                             size_t reason_cap);

/* py: fuse_conv_heads_error. Why ``fuse_conv`` cannot run with these head counts, or ``None``. */
const char* rocke_gfx950_gdn_decode_fuse_conv_heads_error(int num_k_heads, int num_v_heads);

/* py: dpp_reduce_applies. ``dpp_reduce``: the warp-tiled in-group sum has an xor-4 stage (``warp_threads_k >= 8``). */
bool rocke_gfx950_gdn_decode_dpp_reduce_applies(const rocke_gfx950_gdn_decode_spec_t* spec);

/* py: xcd_remap_applies. ``xcd_remap``: the warp-tiled path (the reference path keeps the hardware workgroup order). */
bool rocke_gfx950_gdn_decode_xcd_remap_applies(const rocke_gfx950_gdn_decode_spec_t* spec);

/* py: stream_rows_applies. ``stream_rows``: a warp-tiled lane owns more than one state row, so there is a row loop to stream. */
bool rocke_gfx950_gdn_decode_stream_rows_applies(const rocke_gfx950_gdn_decode_spec_t* spec);

/* py: interleave_cols_applies. ``interleave_cols``: the warp-tiled path with an f32 state and more than one K lane. A 2-byte state already moves one 16 B run per lane, and a single K lane's runs are already contiguous. */
bool rocke_gfx950_gdn_decode_interleave_cols_applies(const rocke_gfx950_gdn_decode_spec_t* spec);

/* py: state_saddr_applies. ``state_saddr``: warp-tiled kernels (uniform SGPR state head/row base plus one zero-extended 32-bit per-lane byte offset). */
bool rocke_gfx950_gdn_decode_state_saddr_applies(const rocke_gfx950_gdn_decode_spec_t* spec);

/* py: row_loads_applies. ``row_loads``: a single wave with ``fuse_conv``, the one kernel whose rows' late inputs (each row's ``v`` conv inputs, each state chunk, the per-lane ``out_gate`` / ``norm_weight``) have two load orders. Every other warp-tiled kernel loads them first, and the reference path has no rows to order. */
bool rocke_gfx950_gdn_decode_row_loads_applies(const rocke_gfx950_gdn_decode_spec_t* spec);

/* py: auto_late_row_inputs. ``row_loads="auto"``'s order: whether the warp-tiled emitter loads each row's late inputs where the parent order did instead of first (ALGORITHM.md §4.3, "One exception"): each row's ``v`` conv inputs in the row loop, each state chunk at its decay, and the per-lane ``out_gate`` / ``norm_weight`` at the norm. */
bool rocke_gfx950_gdn_decode_auto_late_row_inputs(const rocke_gfx950_gdn_decode_spec_t* spec);

/* py: late_row_inputs. The order the emitter uses: ``row_loads`` where it applies and forces one (``"late"`` / ``"first"``), else :func:`auto_late_row_inputs`. */
bool rocke_gfx950_gdn_decode_late_row_inputs(const rocke_gfx950_gdn_decode_spec_t* spec);

/* py: row_loads_overrides. Whether ``row_loads`` changes the emitted code: it applies and forces the order ``auto`` does not choose. A forced order equal to auto's emits auto's kernel, so it adds no name token either. */
bool rocke_gfx950_gdn_decode_row_loads_overrides(const rocke_gfx950_gdn_decode_spec_t* spec);

/* py: register_demand. Registers per lane the warp-tiled body needs live at once (an estimate). */
int rocke_gfx950_gdn_decode_register_demand(const rocke_gfx950_gdn_decode_spec_t* spec);

/* py: register_budget. Registers one lane of ``spec``'s wave can hold values in on ``arch`` without spilling to scratch. */
int rocke_gfx950_gdn_decode_register_budget(const rocke_gfx950_gdn_decode_spec_t* spec,
                                            const char* arch,
                                            char* reason,
                                            size_t reason_cap);

/* py: register_error. Why ``spec``'s registers cannot fit a wave on ``arch`` (:func:`register_demand` over :func:`register_budget`), or None when they can or the spec is the reference path, which is not modelled. ``spec`` must pass :func:`is_valid_spec` (a zero ``warp_threads_k`` would divide by zero here). Not a correctness limit: such a spec builds and runs, spilling. The rule is dispatch's compile-time policy (``dispatch.gdn.rules.is_dispatchable_spec``). */
const char* rocke_gfx950_gdn_decode_register_error(const rocke_gfx950_gdn_decode_spec_t* spec,
                                                   const char* arch);
#ifdef __cplusplus
}
#endif
#endif /* ROCKE_INSTANCE_GFX950_GDN_DECODE_H */
