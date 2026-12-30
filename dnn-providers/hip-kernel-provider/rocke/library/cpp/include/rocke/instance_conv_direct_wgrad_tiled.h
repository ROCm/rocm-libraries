/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_direct_wgrad_tiled.h -- C++ engine port of the tiled
 * direct wgrad builder in library/kernels/common/conv_direct_wgrad_tiled.py.
 *
 * A stride-1 NHWC weight gradient: a wave owns wave_k16*16 x wave_c16*16
 * channels for all KH*KW taps, the block streams input rows of a 32-column
 * strip through LDS ring buffers filled by buffer_load ... lds, with an XOR
 * chunk swizzle that keeps the ds_read_b64_tr_b16 fragment reads bank-conflict
 * free, and atomically adds its fp32 accumulators into dW once at the end.
 *
 *   Python (conv_direct_wgrad_tiled.py)        C (this header)
 *   -----------------------------------   ------------------------------------
 *   @dataclass(frozen) DirectWgradTiledSpec rocke_direct_wgrad_tiled_spec_t
 *     derived @property geometry          rocke_direct_wgrad_tiled_{threads_per_block,
 *                                           unroll,acc_vgprs,lds_bytes,n_channel_tiles,
 *                                           n_segments,n_splits,launch_geometry}
 *     .kernel_name()                      rocke_direct_wgrad_tiled_kernel_name
 *   is_valid_wgrad_tiled_spec(spec, arch) rocke_direct_wgrad_tiled_is_valid_spec
 *   pick_swizzle(chunks, shifts, ...)     rocke_direct_wgrad_pick_swizzle
 *   build_direct_wgrad_tiled(spec, arch)  rocke_build_direct_wgrad_tiled(_new)
 *   (+ convenience: build -> lower .ll)   rocke_direct_wgrad_tiled_lower_to_llvm
 *
 * AOT: the kernel declares the direct-conv kernarg block of
 * rocke_conv_direct_arg_names("wgrad"); N, H, W, Ho, Wo, groups, the channel
 * totals and the strides are runtime, the filter, PAD, dtype and tile geometry
 * are baked. dW is fp32 and the caller zero-initialises it (the WIP knobs
 * one_split, dw16, pk16 and slab change that; see the struct).
 *
 *   WgradSlabFoldSpec / build_wgrad_slab_fold   rocke_wgrad_slab_fold_spec_t /
 *     (the slab epilogue's reduce)              rocke_build_wgrad_slab_fold(_new)
 */
#ifndef ROCKE_INSTANCE_CONV_DIRECT_WGRAD_TILED_H
#define ROCKE_INSTANCE_CONV_DIRECT_WGRAD_TILED_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/instance_conv_direct_grouped.h" /* rocke_direct_conv_problem_t */
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ===================================================================== *
 *  DirectWgradTiledSpec
 *
 *  @dataclass(frozen=True)
 *  class DirectWgradTiledSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_wgrad_tiled"
 *      wave_k16: int = 2
 *      wave_c16: int = 2
 *      waves_k: int = 4
 *      waves_c: int = 2
 *      rows_per_seg: int = 30
 *      prefetch: int = 2
 *      target_blocks: int = 256
 *      row_unroll: int = 0
 *      unfold_n: int = 1
 *      q_groups: int = 1
 *      pingpong: bool = False
 *      pp_tight: bool = False      # WIP
 *      row_tail: bool = False      # WIP
 *      one_split: bool = False     # WIP
 *      dw16: bool = False          # WIP
 *      pk16: bool = False          # WIP
 *      gpack: bool = False         # WIP
 *      slab: bool = False          # WIP
 *      l64: bool = False           # WIP
 *      pp_sched: bool = False
 *      kpad: bool = False          # WIP
 *      cw: bool = False            # WIP
 *      nhw_cap: int = 0            # WIP (launch only)
 *      nhw_floor: int = 0          # WIP (launch only)
 *      acc2: bool = False          # WIP
 *      lds_acc: bool = False       # WIP
 *      sflush: bool = False        # WIP
 *      ndy: bool = False           # WIP
 *      ndyw: int = 0               # WIP
 *      q2t: bool = False           # WIP
 *      sf_rot: int = 0             # WIP
 *      sf_per: int = 0             # WIP
 *  (seg_tail: bool = False, WIP, sits after row_tail in the dataclass; the
 *   struct appends it with the other later knobs.)
 * ===================================================================== */
typedef struct rocke_direct_wgrad_tiled_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_wgrad_tiled" */
    int wave_k16; /* default 2 */
    int wave_c16; /* default 2 */
    int waves_k; /* default 4 */
    int waves_c; /* default 2 */
    int rows_per_seg; /* default 30; 0 = whole strips, one-round grid */
    int prefetch; /* default 2 */
    int target_blocks; /* default 256 */
    int row_unroll; /* default 0 (= lcm(n_buffers, KH)) */
    int unfold_n; /* default 1; above 4 (up to 32) only for KW == 1 */
    int q_groups; /* default 1; 4 is WIP */
    bool pingpong; /* default false; with q_groups 1 or 4 the two wave halves */
    /* WIP (ping-pong in halves): no extra row buffer; each half waits for its
     * own LDS reads at the barrier that ends its read phase. */
    bool pp_tight;
    /* WIP (auto launch only): whole unrolled row blocks plus a tail of nested
     * row tests instead of rounding H up to the unroll. */
    bool row_tail;
    /* WIP: one block per channel tile walks every segment and stores dW. */
    bool one_split;
    /* WIP (one_split only): store dW in the activation dtype. */
    bool dw16;
    /* WIP (atomic tiles, fp16): add packed 16-bit pairs into the 16-bit dW. */
    bool pk16;
    /* WIP (grouped, kpg == wave_k, cpg == wave_c): every wave owns a group. */
    bool gpack;
    /* WIP: block `split` stores its fp32 tile into slab `split` of a
     * [n_splits][dW] scratch that the slab fold sums. */
    bool slab;
    /* WIP: dY / X descriptors rebased (64-bit) to each segment's first image. */
    bool l64;
    /* Ping-pong: schedule fences keep the next row's DMA setup inside the
     * memory phase, and a row's DMA addresses are all formed before its first
     * DMA. */
    bool pp_sched;
    /* WIP (fixed rows_per_seg only): the strip's rows are split evenly over
     * ceil(H / rows_per_seg) segments of ceil(H / segments) rows each, run as
     * whole unrolled blocks plus nested row tests (as row_tail). */
    bool seg_tail;
    /* WIP (small K, ungrouped, waves_k 1): admit kpg below one wave tile; the
     * MFMA M side runs padded into dW rows the epilogue never stores. */
    bool kpad;
    /* WIP (slab only): the split count is planned from the runtime shape
     * (cell_walk_splits) so the (channel tile, split) cells fill whole rounds
     * of target_blocks. */
    bool cw;
    /* WIP (launch only, label-carried): the instance serves only problems with
     * nhw_floor < N * Ho * Wo <= nhw_cap; 0 = no bound. The binary is the
     * plain spec's (neither is in the name or the IR). */
    int nhw_cap;
    int nhw_floor;
    /* WIP (numerics): each segment's MFMA chain starts at zero and is added
     * into a carried fp32 sum at the segment's end. */
    bool acc2;
    /* WIP (numerics, q_groups 2 / 4): the running dW tile lives in LDS (fp32);
     * each segment's chain is added into it with LDS atomics. */
    bool lds_acc;
    /* WIP (numerics, slab only): every segment's accumulators are added into
     * the block's own slab with buffer fp32 atomics at the segment's end. */
    bool sflush;
    /* WIP (NCHW dY, label-carried): dY is read straight from its NCHW tensor,
     * 8 consecutive output columns of one channel per DMA lane. */
    bool ndy;
    /* WIP (ndy, auto launch): the segment's dY planes (at most ndyw input rows
     * plus the KH - 1 halo rows) load into LDS once; the row steps DMA X only.
     * 0 = off. */
    int ndyw;
    /* WIP (q_groups 2 ping-pong): tight schedule; the X fragments are read
     * first, the MFMAs take the newest dY row last, and the epilogue's q-group
     * reduction is split evenly between the groups. */
    bool q2t;
    /* WIP (numerics, slab): rotating flush of sf_rot accumulator quads per
     * row-loop iteration into the block's own slab tile; 0 = off. */
    int sf_rot;
    /* WIP (with sf_rot): the flush runs on every sf_per-th row-loop
     * iteration; 0 / 1 = every iteration. */
    int sf_per;
} rocke_direct_wgrad_tiled_spec_t;

/* Spec with the Python dataclass defaults; problem == problem_default(). */
rocke_direct_wgrad_tiled_spec_t rocke_direct_wgrad_tiled_spec_default(void);

/* Derived geometry (Python @property / host-side methods). */
int rocke_direct_wgrad_tiled_threads_per_block(const rocke_direct_wgrad_tiled_spec_t* spec);
int rocke_direct_wgrad_tiled_unroll(const rocke_direct_wgrad_tiled_spec_t* spec);
int rocke_direct_wgrad_tiled_acc_vgprs(const rocke_direct_wgrad_tiled_spec_t* spec);
/* lds_bytes(): the padded dY / X rings plus the q-group reduction buffers. */
long rocke_direct_wgrad_tiled_lds_bytes(const rocke_direct_wgrad_tiled_spec_t* spec);
int rocke_direct_wgrad_tiled_n_channel_tiles(const rocke_direct_wgrad_tiled_spec_t* spec);
int rocke_direct_wgrad_tiled_n_segments(const rocke_direct_wgrad_tiled_spec_t* spec);
int rocke_direct_wgrad_tiled_n_splits(const rocke_direct_wgrad_tiled_spec_t* spec);
/* cell_walk_splits(tiles, seg_iters, dw_elems, slots): the split count of a
 * cw launch, the fewest rounds x segment iterations per cell (ties: fewer
 * splits), at most seg_iters and 16 splits, with every slab inside 2^25 fp32
 * elements. */
int rocke_direct_wgrad_tiled_cell_walk_splits(int tiles, int seg_iters, long dw_elems, int slots);
/* launch_geometry() -> (grid, block). */
void rocke_direct_wgrad_tiled_launch_geometry(const rocke_direct_wgrad_tiled_spec_t* spec,
                                              int grid[3],
                                              int block[3]);

/* kernel_name(): kernel_name_join(name, f{KH}x{KW}p{PAD}[x{PAD_W}],
 * wt{wk}x{wc}, w{waves_k}x{waves_c}, rps{n}, pf{n}, tb{n}, flags [bf16, u{n},
 * un{n}, qg{n}, pp, ppt, rt, stl, os, d16, pk, gp, sl, l64, pps, kp, cw, a2, la,
 * sf, ndy, ndyw{n}, q2t, sfr{n}, sfp{n}]). */
rocke_status_t rocke_direct_wgrad_tiled_kernel_name(const rocke_direct_wgrad_tiled_spec_t* spec,
                                                    char* out,
                                                    size_t out_cap);

/* is_valid_wgrad_tiled_spec(spec, arch) -> (ok, reason). arch NULL => "gfx950". */
bool rocke_direct_wgrad_tiled_is_valid_spec(const rocke_direct_wgrad_tiled_spec_t* spec,
                                            const char* arch,
                                            char* reason,
                                            size_t reason_cap);

/* pick_swizzle(chunks, shifts, wu, seg, col_origins): the bit selection
 * `bits` of the chunk XOR 2 * sum(((row >> bits[j]) & 1) << j) that makes
 * every fragment read conflict free (or none). Writes up to 6 bits into
 * bits_out and returns how many. Shared with conv_direct_wgrad_gather. */
int rocke_direct_wgrad_pick_swizzle(int chunks,
                                    const int* shifts,
                                    int n_shifts,
                                    int wu,
                                    int seg,
                                    const int* col_origins,
                                    int n_origins,
                                    int bits_out[6]);

/* build_direct_wgrad_tiled(spec, arch) into an already-initialised builder. */
rocke_kernel_def_t* rocke_build_direct_wgrad_tiled(rocke_ir_builder_t* b,
                                                   const rocke_direct_wgrad_tiled_spec_t* spec,
                                                   const char* arch);

/* Initialise `b` with the spec's kernel name, then build. */
rocke_kernel_def_t* rocke_build_direct_wgrad_tiled_new(rocke_ir_builder_t* b,
                                                       const rocke_direct_wgrad_tiled_spec_t* spec,
                                                       const char* arch);

/* Convenience: build + lower to LLVM IR text (*out_ll malloc'd). */
rocke_status_t rocke_direct_wgrad_tiled_lower_to_llvm(const rocke_direct_wgrad_tiled_spec_t* spec,
                                                      const char* arch,
                                                      rocke_llvm_flavor_t flavor,
                                                      char** out_ll,
                                                      char* err,
                                                      size_t err_cap);

/* ===================================================================== *
 *  WgradSlabFoldSpec (WIP): dW[e] = sum_split ws[split][e]
 *
 *  @dataclass(frozen=True)
 *  class WgradSlabFoldSpec:
 *      out: str = "fp16"
 *      slices: int = 8
 *      name: str = "direct_wgrad_slab_fold"
 *
 *  Kernargs: A (the fp32 slabs), D (dW, `out`), A_bytes, D_bytes, parts,
 *  n_elems.
 * ===================================================================== */
typedef struct rocke_wgrad_slab_fold_spec
{
    const char* out; /* default "fp16"; "fp32", "fp16" or "bf16" */
    int slices; /* default 8; divides 256, at most 64 */
    const char* name; /* default "direct_wgrad_slab_fold" */
} rocke_wgrad_slab_fold_spec_t;

rocke_wgrad_slab_fold_spec_t rocke_wgrad_slab_fold_spec_default(void);
/* kernel_name_join(name, s{slices}, out). */
rocke_status_t rocke_wgrad_slab_fold_kernel_name(const rocke_wgrad_slab_fold_spec_t* spec,
                                                 char* out,
                                                 size_t out_cap);
/* launch_geometry(n_elems) -> (grid, block). */
void rocke_wgrad_slab_fold_launch_geometry(const rocke_wgrad_slab_fold_spec_t* spec,
                                           int n_elems,
                                           int grid[3],
                                           int block[3]);
/* is_valid_slab_fold_spec(spec) -> (ok, reason). */
bool rocke_wgrad_slab_fold_is_valid_spec(const rocke_wgrad_slab_fold_spec_t* spec,
                                         char* reason,
                                         size_t reason_cap);
rocke_kernel_def_t* rocke_build_wgrad_slab_fold(rocke_ir_builder_t* b,
                                                const rocke_wgrad_slab_fold_spec_t* spec,
                                                const char* arch);
rocke_kernel_def_t* rocke_build_wgrad_slab_fold_new(rocke_ir_builder_t* b,
                                                    const rocke_wgrad_slab_fold_spec_t* spec,
                                                    const char* arch);
rocke_status_t rocke_wgrad_slab_fold_lower_to_llvm(const rocke_wgrad_slab_fold_spec_t* spec,
                                                   const char* arch,
                                                   rocke_llvm_flavor_t flavor,
                                                   char** out_ll,
                                                   char* err,
                                                   size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_DIRECT_WGRAD_TILED_H */
