/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_direct_nchw_fwd.h -- C++ engine port of the native-NCHW
 * direct forward convolution builder in
 * library/kernels/common/conv_direct_nchw_fwd.py.
 *
 * A dense (groups == 1; the grouped binaries: groups > 1, not depthwise)
 * forward that consumes X in NCHW and produces Y in
 * NKHW directly (no host transpose of the activations), reusing the design of
 * the native dgrad kernel: a workgroup owns a tile_i x tile_j block of
 * output positions and tile_k output channels, stages the input window in LDS
 * as [row][col][c] (c contiguous, padded by lds_pad; rows padded by
 * lds_wpad), and reads the window at column wo*S + s per filter tap s. At
 * stride 2, col_split splits the LDS columns into even/odd planes so the MFMA
 * fragment lanes read adjacent positions (bank-conflict free).
 *
 * smallk routes to the small-K builder of
 * library/kernels/common/conv_direct_nchw_fwd_smallk.py (K baked, every
 * output channel in one block; conv_direct_nchw_fwd_smallk.cpp).
 *
 *   Python (conv_direct_nchw_fwd.py)        C++ (this header)
 *   ------------------------------------    ---------------------------------
 *   @dataclass(frozen) DirectNchwFwdSpec     rocke_direct_nchw_fwd_spec_t
 *     .kernel_name()                        rocke_direct_nchw_fwd_kernel_name
 *   is_valid_direct_nchw_fwd_spec            rocke_direct_nchw_fwd_is_valid_spec
 *   build_direct_conv_nchw_fwd(spec, arch)   rocke_build_direct_nchw_fwd(_new)
 *   (+ convenience: build -> lower .ll)      rocke_direct_nchw_fwd_lower_to_llvm
 *
 * AOT: the kernel declares the forward direct-conv kernarg block
 * (rocke_dconv_emit_params, direction "fwd"). Batch, extents and both channel
 * counts are runtime; the filter, stride, PAD and every knob are baked.
 */
#ifndef ROCKE_INSTANCE_CONV_DIRECT_NCHW_FWD_H
#define ROCKE_INSTANCE_CONV_DIRECT_NCHW_FWD_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/instance_conv_direct_grouped.h" /* rocke_direct_conv_problem_t */
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ===================================================================== *
 *  DirectNchwFwdSpec
 *
 *  @dataclass(frozen=True)
 *  class DirectNchwFwdSpec:
 *      problem: DirectConvProblem
 *      name: str = "conv_direct_nchw_fwd"
 *      tile_i: int = 8
 *      tile_j: int = 32
 *      tile_k: int = 64
 *      ck: int = 32
 *      waves_m: int = 2
 *      waves_n: int = 2
 *      atom: str = "32x32x16"
 *      wave_size: int = 64
 *      lds_pad: int = 8
 *      lds_wpad: int = 0
 *      stage_group: int = 4
 *      col_split: bool = False
 *      waves_per_eu: int = 0
 *      pin_prefetch: bool = False
 *      split_c: int = 1
 *      whole_halo: bool = False
 *      smallk: bool = False
 *      chiplet_swizzle: bool = False
 *      swizzle_wgm: int = 8
 *      chiplet_chunk: int = 64
 *      num_xcds: int = 8
 *      commit_skew: int = 0
 *      load_spread: int = 0
 *      persist: int = 0
 *      num_cus: int = 256
 *      persist_ep: int = 0
 *      w_tail: bool = False
 *      c_tail: bool = False
 *      c_mask: bool = False
 *      grouped: bool = False
 *      row_bands: bool = False
 *      w_flip: bool = False
 *      w_kcyx: bool = False
 * ===================================================================== */
typedef struct rocke_direct_nchw_fwd_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "conv_direct_nchw_fwd" */
    int tile_i; /* default 8   */
    int tile_j; /* default 32  */
    int tile_k; /* default 64  */
    int ck; /* default 32  */
    int waves_m; /* default 2   */
    int waves_n; /* default 2   */
    const char* atom; /* default "32x32x16" */
    int wave_size; /* default 64  */
    int lds_pad; /* default 8   */
    int lds_wpad; /* default 0   */
    int stage_group; /* default 4   */
    bool col_split; /* default false */
    int waves_per_eu; /* default 0   */
    bool pin_prefetch; /* default false */
    /* Channel chunks split over this many workgroups per output tile; each
     * writes an fp32 slab of a packed [split_c, N, K, Ho, Wo] workspace bound
     * to D. 1/2/4/8/16. */
    int split_c; /* default 1   */
    /* Halos staged as whole aligned 8-column runs with the body. */
    bool whole_halo; /* default false */
    /* Small-K builder (K baked from problem.kpg). */
    bool smallk; /* default false */
    /* XCD-aware workgroup order: chiplet remap + super-tile swizzle. */
    bool chiplet_swizzle; /* default false */
    int swizzle_wgm; /* default 8   */
    int chiplet_chunk; /* default 64  */
    int num_xcds; /* default 8   */
    /* Dead 16-byte units after every 8 window columns. */
    int commit_skew; /* default 0   */
    /* Next chunk's loads issued in this many groups through the MFMAs. */
    int load_spread; /* default 0   */
    /* Persistent workgroups: persist * num_cus workgroups walk the tiles in
     * one flattened (tile, chunk) loop (0 = one workgroup per tile). */
    int persist; /* default 0   */
    int num_cus; /* default 256 */
    /* 1 = a tile's epilogue runs in the next iteration, after its commit. */
    int persist_ep; /* default 0   */
    /* Rows with W % 8 != 0 (and only those): staged elements at or past
     * column W are zeroed at commit time; with W odd the tiles that hold the
     * products of X's last element add them after the epilogue. */
    bool w_tail; /* default false */
    /* Rows with C % ck != 0 (and only those): ceil(C / ck) chunks, the loads
     * of channels at or past C read zero. */
    bool c_tail; /* default false */
    /* Rows with C % 8 != 0 (and only those): as c_tail, every X channel load
     * masked on its own, W repacked with C zero-padded to a multiple of 8. */
    bool c_mask; /* default false */
    /* Rows with groups > 1 (not depthwise): every group's k tiles in the grid
     * (group-major), C / K per group from the p_groups kernarg. */
    bool grouped; /* default false */
    /* Dilated filters (dil_h > 1, stride 1): stage the KH bands of tile_i rows
     * the filter rows read instead of the whole dilated row span. */
    bool row_bands; /* default false */
    /* The stride-1 dgrad through this kernel (problem = the dgrad's transposed
     * problem): W read with the taps reversed (the 180 degree rotation), from
     * the dgrad's CYXK repack. Only the W source offsets change. Appended. */
    bool w_flip; /* default false */
    /* W read in the graph's KCYX layout (no per-call repack): per lane runs of
     * FRAG channels over every tap (c_mask: element by element); with w_flip
     * the dgrad's KCYX filter by reduction rows, transposed in registers.
     * Appended. */
    bool w_kcyx; /* default false */
} rocke_direct_nchw_fwd_spec_t;

/* Spec with the Python dataclass defaults; problem == problem_default(). */
rocke_direct_nchw_fwd_spec_t rocke_direct_nchw_fwd_spec_default(void);

/* kernel_name(): kernel_name_join(name, f"f{KH}x{KW}s{stride}p{PAD}",
 * f"d{dil_h}x{dil_w}" (if dilated), f"t{tile_i}x{tile_j}x{tile_k}", f"ck{ck}", f"w{waves_m}x{waves_n}",
 * f"a{atom}", f"g{stage_group}", f"lp{lds_pad}", f"wp{lds_wpad}" (if nonzero),
 * "cs" (if col_split), f"wpe{waves_per_eu}" (if nonzero), "pin" (if
 * pin_prefetch), f"sc{split_c}" (if > 1), "wh" (if whole_halo), "sk" (if
 * smallk), f"xg{swizzle_wgm}" (if chiplet_swizzle), f"xc{chiplet_chunk}" (if
 * chiplet_swizzle and the chunk is not 64), f"nx{num_xcds}" (if
 * chiplet_swizzle and num_xcds is not 8), f"ks{commit_skew}" (if nonzero),
 * f"ls{load_spread}" (if nonzero), f"ps{persist}" (if nonzero),
 * f"pe{persist_ep}" (if nonzero), f"nc{num_cus}" (if persist and num_cus is
 * not 256), "wt" (if w_tail), "ct" (if c_tail), "cm" (if c_mask), "gr" (if
 * grouped), "rb" (if row_bands), "wf" (if w_flip), "wk" (if w_kcyx), "bf16"
 * (if bf16)). */
rocke_status_t rocke_direct_nchw_fwd_kernel_name(const rocke_direct_nchw_fwd_spec_t* spec,
                                                 char* out,
                                                 size_t out_cap);

/* spec.grid(): (tiles * split_c, 1, 1) (grouped: the k tiles of every group);
 * with persist,
 * (min(tiles * split_c, persist * num_cus), 1, 1). */
void rocke_direct_nchw_fwd_grid(const rocke_direct_nchw_fwd_spec_t* spec, int grid[3]);

/* is_valid_direct_nchw_fwd_spec(spec, arch) -> (ok, reason). `arch` NULL =>
 * "gfx950". */
bool rocke_direct_nchw_fwd_is_valid_spec(const rocke_direct_nchw_fwd_spec_t* spec,
                                         const char* arch,
                                         char* reason,
                                         size_t reason_cap);

/* build_direct_conv_nchw_fwd(spec, arch) into an already-initialised builder. */
rocke_kernel_def_t* rocke_build_direct_nchw_fwd(rocke_ir_builder_t* b,
                                                const rocke_direct_nchw_fwd_spec_t* spec,
                                                const char* arch);

/* Initialise `b` with the spec's kernel name, then build. */
rocke_kernel_def_t* rocke_build_direct_nchw_fwd_new(rocke_ir_builder_t* b,
                                                    const rocke_direct_nchw_fwd_spec_t* spec,
                                                    const char* arch);

/* Convenience: build + lower to LLVM IR text. *out_ll is malloc'd (caller
 * frees); on failure the builder/lowerer message is written to err. */
rocke_status_t rocke_direct_nchw_fwd_lower_to_llvm(const rocke_direct_nchw_fwd_spec_t* spec,
                                                   const char* arch,
                                                   rocke_llvm_flavor_t flavor,
                                                   char** out_ll,
                                                   char* err,
                                                   size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_DIRECT_NCHW_FWD_H */
