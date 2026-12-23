/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_direct_fwd_flex_mfma.h -- C++ engine port of the gfx950
 * flattened-pixel implicit-GEMM MFMA direct forward builder in
 * library/kernels/common/conv_direct_fwd_flex_mfma.py.
 *
 * A dense forward convolution of any filter, stride, dilation and padding as a
 * GEMM of output channels by flattened output pixels (N * Ho * Wo), reduced
 * over taps x 64-channel chunks. Both operands are staged with buffer_load ...
 * lds into two granule-XOR-swizzled stages; the 8 waves form two ping-pong
 * groups over a persistent grid, taps that read only padding are skipped, and
 * split_c > 1 writes fp32 slabs of the direct_split_reduce workspace.
 *
 *   Python (conv_direct_fwd_flex_mfma.py)    C (this header)
 *   ------------------------------------     ---------------------------------------
 *   @dataclass(frozen) FwdFlexMfmaSpec       rocke_fwd_flex_mfma_spec_t
 *     .kt / .threads_per_block               rocke_fwd_flex_mfma_{kt,threads_per_block,
 *     .items() / .grid()                       items,grid,workspace_bytes}
 *     .workspace_bytes
 *     .kernel_name()                         rocke_fwd_flex_mfma_kernel_name
 *   fwd_flex_mfma_reason                     rocke_fwd_flex_mfma_is_valid_spec
 *   build_fwd_flex_mfma(spec, *, arch)       rocke_build_fwd_flex_mfma(_new)
 *   (+ convenience: build -> lower .ll)      rocke_fwd_flex_mfma_lower_to_llvm
 *
 * AOT: the kernel declares the forward direct-conv kernarg block of
 * rocke_conv_direct_arg_names("fwd") ("dgrad" with ds). Batch, extents,
 * both channel counts (and the group count with grp) are runtime; the
 * filter, padding, stride, dilation, dtype, tile and knobs are baked.
 */
#ifndef ROCKE_INSTANCE_CONV_DIRECT_FWD_FLEX_MFMA_H
#define ROCKE_INSTANCE_CONV_DIRECT_FWD_FLEX_MFMA_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/instance_conv_direct_grouped.h" /* rocke_direct_conv_problem_t */
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ===================================================================== *
 *  FwdFlexMfmaSpec
 *
 *  @dataclass(frozen=True)
 *  class FwdFlexMfmaSpec:
 *      problem: DirectConvProblem
 *      bk: int = 256                # output channels per block tile (256, 192, 128, 64)
 *      split_c: int = 1             # pieces of the channel chunks
 *      xcd, kmaj, c_tail: bool      # WIP knobs (see the Python spec)
 *      bx: int = 256                # pixels per block tile (256 or 128)
 *      cs: int = 1                  # in-block reduction split (1, 2 or 4)
 *      wt, ds, h1, zf, k_tail, flat, xt8, grp, sw: bool
 *      onchw: bool                  # WIP: the output stored NCHW (cs 1 / 2)
 *      rb: int = 0                  # WIP register budget bits (1: min-register
 *                                   # scheduler, 2: lane bases at each use)
 *      cold_pf: int = 0             # WIP cold-robust loads (1: sw, or ds;
 *                                   # 2: ds only)
 *      spx: bool                    # WIP split-C piece-major XCD-local walk
 *      hcw: bool                    # WIP cs 2 counted waits
 *      pf: int = 0                  # WIP cold-robust weight prefetch (1..6)
 *      name: str = "fwd_flex_mfma"
 *      wave_size: int = 64
 * ===================================================================== */
typedef struct rocke_fwd_flex_mfma_spec
{
    rocke_direct_conv_problem_t problem;
    int bk; /* default 256 */
    int split_c; /* default 1 */
    int xcd; /* WIP: XCD-major block renumbering (0 off, 1 on, 2 contiguous
              * XCD runs, 3 no per-round rotation) */
    bool kmaj; /* WIP: K-major tile order (needs xcd) */
    bool c_tail; /* WIP: C % 64 != 0 (C % 8 == 0) */
    int bx; /* default 256; 128 for small outputs; 192 (cs 1) an exact fit */
    int cs; /* default 1; 2 or 4: in-block reduction split */
    bool wt; /* WIP: B is a dgrad's own KRSC filter */
    bool ds; /* WIP: a strided dgrad in one launch (needs wt) */
    bool h1; /* WIP: ds on a one-row dX */
    bool zf; /* WIP: ds storing the tapless phases' zeros */
    int zl; /* WIP: zf with light zero units (0: off) */
    bool k_tail; /* WIP: K % 8 != 0 (16-bit masked stores) */
    bool flat; /* WIP: flattened (tap, channel) reduction */
    bool xt8; /* WIP: a wave owns 128 pixels x bk / 4 channels */
    bool grp; /* WIP: grouped conv (groups > 1) */
    bool sw; /* WIP: the taps of a chunk unrolled */
    const char* name; /* default "fwd_flex_mfma" */
    int wave_size; /* default 64 */
    bool onchw; /* WIP: the epilogue stores the output NCHW (cs 1 / 2, split_c 1) */
    int rb; /* WIP register budget bits (0: off; 1: min-register scheduler;
             * 2: cs 1, the lane-derived LDS bases formed at each use) */
    int cold_pf; /* WIP cold-robust loads (0: off; 1: a third LDS stage, with
                  * sw on the forward or the ds cursor walk; 2: ds only, the
                  * cursor walk over four stages) */
    bool spx; /* WIP split-C item order: piece-major, XCD-local runs */
    bool hcw; /* WIP cs 2 counted waits (three-stage look-ahead of two) */
    int pf; /* WIP cold-robust weight prefetch by the blocks past the compute
             * ones (0: off; 1..6, see the Python spec) */
} rocke_fwd_flex_mfma_spec_t;

/* Spec with the Python dataclass defaults; problem == problem_default(). */
rocke_fwd_flex_mfma_spec_t rocke_fwd_flex_mfma_spec_default(void);

/* Derived geometry (Python @property / methods). */
int rocke_fwd_flex_mfma_kt(const rocke_fwd_flex_mfma_spec_t* spec);
int rocke_fwd_flex_mfma_threads_per_block(const rocke_fwd_flex_mfma_spec_t* spec);
/* spec.items() -> ceil(N * Ho * Wo / bx) * groups * ceil(kpg / bk) * split_c
 * (ds: phases * ceil(phase pixels / bx) * ceil(total_c / bk) * split_c). */
long long rocke_fwd_flex_mfma_items(const rocke_fwd_flex_mfma_spec_t* spec);
/* spec.grid() -> (min(items, 256), 1, 1): the persistent grid (pf: 256). */
void rocke_fwd_flex_mfma_grid(const rocke_fwd_flex_mfma_spec_t* spec, int grid[3]);
/* spec.workspace_bytes -> 0, or 4 * split_c * N * Ho * Wo * total_k
 * (ds: 4 * split_c * N * H * W * total_c). */
long long rocke_fwd_flex_mfma_workspace_bytes(const rocke_fwd_flex_mfma_spec_t* spec);

/* kernel_name(): kernel_name_join(name, f{KH}x{KW}, p{PAD}x{PAD_W}, s{stride},
 * d{dil_h}x{dil_w}, k{bk}, sc{split_c}, [x{bx}], [zl{zl}], [rb{rb}],
 * [cp{cold_pf}], [pf{pf}], flags bf16, xcd, xc2, xr0, km, ct, cs4, cs2, wt, ds,
 * h1, zf, kx, fr, x8, gr, sw, on, spx, hcw). */
rocke_status_t rocke_fwd_flex_mfma_kernel_name(const rocke_fwd_flex_mfma_spec_t* spec,
                                               char* out,
                                               size_t out_cap);

/* fwd_flex_mfma_reason(spec, arch) is None -> (ok, reason). `arch` NULL =>
 * "gfx950"; the reason texts are Python's. */
bool rocke_fwd_flex_mfma_is_valid_spec(const rocke_fwd_flex_mfma_spec_t* spec,
                                       const char* arch,
                                       char* reason,
                                       size_t reason_cap);

/* build_fwd_flex_mfma(spec, arch) into an already-initialised builder. */
rocke_kernel_def_t* rocke_build_fwd_flex_mfma(rocke_ir_builder_t* b,
                                              const rocke_fwd_flex_mfma_spec_t* spec,
                                              const char* arch);

/* Initialise `b` with the spec's kernel name, then build. */
rocke_kernel_def_t* rocke_build_fwd_flex_mfma_new(rocke_ir_builder_t* b,
                                                  const rocke_fwd_flex_mfma_spec_t* spec,
                                                  const char* arch);

/* Convenience: build + lower to LLVM IR text. *out_ll is malloc'd (caller
 * frees); on failure the builder/lowerer message is written to err. */
rocke_status_t rocke_fwd_flex_mfma_lower_to_llvm(const rocke_fwd_flex_mfma_spec_t* spec,
                                                 const char* arch,
                                                 rocke_llvm_flavor_t flavor,
                                                 char** out_ll,
                                                 char* err,
                                                 size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_DIRECT_FWD_FLEX_MFMA_H */
