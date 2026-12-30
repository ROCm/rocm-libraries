/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/helper_rocke.helpers.epilogues.h -- C99 port of two symbols from
 * rocke/helpers/epilogues.py:
 *
 *   Python                              C99 (this header)
 *   ---------------------------------   ---------------------------------------
 *   DirectEpilogue                      rocke_direct_epilogue_t + rocke_direct_epilogue_store
 *   CShuffleEpilogue                    rocke_cshuffle_epilogue_t + rocke_cshuffle_epilogue_*
 *
 * SCOPE: only these two epilogue helpers (the per-lane direct global store and
 * the LDS-staged C-shuffle store). Both are *frozen dataclasses* in Python with
 * a single public `store(...)` method; here each maps to a small value struct
 * plus free functions whose first argument is the struct.
 *
 * AddrFn callback
 * ---------------
 * The Python authoring input
 *     addr_fn : (b, m_global, n_global) -> (off_elements, valid)
 * is translated to a C function pointer that returns `off_elements` directly and
 * writes `valid` (the optional i1 OOB SSA, Python `None` => write NULL) through
 * an out-param. `user` carries the closure environment (the kernel's D
 * descriptor etc.).
 *
 * The op sequence emitted into the IRBuilder is byte-faithful to the Python:
 * the same const_i32 / add / mul / mod / div / select / cmp / land / trunc /
 * buffer_store / smem_load ops in the same order. Error paths (`raise
 * RuntimeError` for an unbound grid, `raise ValueError` for a bad acc count /
 * unsupported store width) map onto the builder sticky error (rocke_i_set_err)
 * exactly like the rest of the C port.
 *
 * Grid binding
 * ------------
 * The Python `WarpGrid` is not yet a standalone C type; the fields the
 * epilogues read are bundled into rocke_warp_grid_t below. A grid is "bound" when
 * `tid != NULL` (mirrors WarpGrid.is_bound == (self.tid is not None)).
 */
#ifndef ROCKE_HELPER_ROCKE_HELPERS_EPILOGUES_H
#define ROCKE_HELPER_ROCKE_HELPERS_EPILOGUES_H

#include <stdbool.h>

#include "rocke/helper_rocke.core.arch.h" /* rocke_mmaop_t, rocke_arch_layout_map_coord */
#include "rocke/helper_rocke.helpers.atoms.h" /* rocke_mfma_atom_t */
#include "rocke/ir.h" /* rocke_ir_builder_t, rocke_value_t */

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ WarpGrid *
 *
 * The subset of rocke.helpers.geometry.WarpGrid that the epilogues consume.
 * Compile-time geometry is plain ints; the runtime SSA values are populated by
 * WarpGrid.bind in the kernel author's code (here the caller fills them).
 *
 * Mirrors the Python @property derivations the epilogues use:
 *   mfmas_per_warp_m = tile_m / (warp_m * warp_tile_m)   (must divide evenly)
 *   mfmas_per_warp_n = tile_n / (warp_n * warp_tile_n)   (must divide evenly)
 *   block_size       = warp_m * warp_n * warp_k * wave_size
 *   is_bound         = (tid != NULL)
 *   warp_m_off(b)    = warp_m_idx * (mfmas_per_warp_m * warp_tile_m)
 *   warp_n_off(b)    = warp_n_idx * (mfmas_per_warp_n * warp_tile_n)
 */
typedef struct rocke_warp_grid
{
    /* compile-time geometry */
    int tile_m;
    int tile_n;
    int tile_k;
    int warp_m;
    int warp_n;
    int warp_k;
    int warp_tile_m;
    int warp_tile_n;
    int warp_tile_k;
    int wave_size;

    /* runtime IR values (populated by WarpGrid.bind; NULL when unbound) */
    rocke_value_t* tid;
    rocke_value_t* lane;
    rocke_value_t* warp_id;
    rocke_value_t* warp_m_idx;
    rocke_value_t* warp_n_idx;
    rocke_value_t* warp_k_idx;
    rocke_value_t* block_m_off;
    rocke_value_t* block_n_off;
    rocke_value_t* block_k_off;
} rocke_warp_grid_t;

/* WarpGrid @property analogues. The mfmas_per_warp_* functions return -1 and
 * set the builder sticky error (ROCKE_ERR_VALUE) when the tile is not divisible by
 * warp * warp_tile, matching the Python ValueError. `block_size`/`is_bound`
 * never fail. The warp_*_off functions emit the same mul as the Python and
 * return NULL with the unbound RuntimeError set when the grid is not bound. */
bool rocke_warp_grid_is_bound(const rocke_warp_grid_t* grid);
int rocke_warp_grid_block_size(const rocke_warp_grid_t* grid);
int rocke_warp_grid_mfmas_per_warp_m(rocke_ir_builder_t* b, const rocke_warp_grid_t* grid);
int rocke_warp_grid_mfmas_per_warp_n(rocke_ir_builder_t* b, const rocke_warp_grid_t* grid);
rocke_value_t* rocke_warp_grid_warp_m_off(rocke_ir_builder_t* b, const rocke_warp_grid_t* grid);
rocke_value_t* rocke_warp_grid_warp_n_off(rocke_ir_builder_t* b, const rocke_warp_grid_t* grid);

/* ------------------------------------------------------------------ AddrFn *
 *
 * Python: addr_fn(b, m_global, n_global) -> (off_elements, valid)
 *   - return value          == off_elements (i32 SSA linear element offset)
 *   - *out_valid (optional) == valid (i1 SSA, or NULL for Python None)
 *   - user                  == closure environment
 * `out_valid` is never NULL itself (callee always writes it); the *written*
 * value may be NULL to mean "no per-element validity". */
typedef rocke_value_t* (*rocke_epilogue_addr_fn)(rocke_ir_builder_t* b,
                                                 rocke_value_t* m_global,
                                                 rocke_value_t* n_global,
                                                 rocke_value_t** out_valid,
                                                 void* user);

/* ------------------------------------------------------------- DirectEpilogue *
 *
 * Python @dataclass(frozen=True) DirectEpilogue(atom, grid).
 * `atom` points at a static MFMA catalog entry (see atoms.h); `grid` is a bound
 * WarpGrid subset. */
typedef struct rocke_direct_epilogue
{
    const rocke_mfma_atom_t* atom;
    rocke_warp_grid_t grid;
    const char* out_dtype; /* "f16" (default), "bf16", or "fp32" */
} rocke_direct_epilogue_t;

/* @property _row_stride_per_slot: 4 for 16x16 / 4x4, 0 for 32x32 (scattered). */
int rocke_direct_epilogue_row_stride_per_slot(const rocke_direct_epilogue_t* epi);
/* @property _is_col_contiguous: always false (the Python keeps it simple). */
bool rocke_direct_epilogue_is_col_contiguous(const rocke_direct_epilogue_t* epi);

/* DirectEpilogue.store(b, accs, addr_fn, d_rsrc, bounds=None, vec_in_acc=False).
 *
 * `accs` is the flat row-major (mi, ni) accumulator list of length
 * num_accs == mfmas_per_warp_m * mfmas_per_warp_n. `bounds_m`/`bounds_n` are the
 * (M, N) i32 SSA values; pass both NULL to skip the OOB mask (Python
 * bounds=None). `addr_fn`/`addr_user` is the AddrFn closure. On error (unbound
 * grid, wrong acc count, unsupported vec width) the builder sticky error is set
 * and the function returns early. */
void rocke_direct_epilogue_store(rocke_ir_builder_t* b,
                                 const rocke_direct_epilogue_t* epi,
                                 rocke_value_t* const* accs,
                                 int num_accs,
                                 rocke_epilogue_addr_fn addr_fn,
                                 void* addr_user,
                                 rocke_value_t* d_rsrc,
                                 rocke_value_t* bounds_m, /* NULL => no bounds */
                                 rocke_value_t* bounds_n, /* NULL => no bounds */
                                 bool vec_in_acc);

/* DirectEpilogue._bounds_check(b, m, n, bounds, vec_n=1) -> Optional[Value].
 * Returns NULL for the Python `None` (bounds_m/bounds_n NULL) path, else the i1
 * `m < M && (n[+vec_n] cmp) N` SSA. Static method in Python; exposed because the
 * CShuffleEpilogue store calls it too. */
rocke_value_t* rocke_direct_epilogue_bounds_check(rocke_ir_builder_t* b,
                                                  rocke_value_t* m,
                                                  rocke_value_t* n,
                                                  rocke_value_t* bounds_m,
                                                  rocke_value_t* bounds_n,
                                                  int vec_n);

/* ----------------------------------------------------------- CShuffleEpilogue *
 *
 * Python @dataclass(frozen=True) CShuffleEpilogue(atom, grid, store_vec=8,
 *   smem_name_hint="C_smem", out_dtype="f16", war_barriers=1, mma_op=None). */
typedef struct rocke_cshuffle_epilogue
{
    const rocke_mfma_atom_t* atom; /* MFMA path: non-NULL; WMMA path: NULL */
    const rocke_mmaop_t* mma_op; /* WMMA path: non-NULL; MFMA path: NULL */
    rocke_warp_grid_t grid;
    int store_vec; /* elements per wide store; default 8 */
    const char* smem_name_hint; /* default "C_smem" */
    const char* out_dtype; /* "f16" (default), "bf16", or "fp32" */
    /* Number of step-0 WAR reuse barriers (default 1; wavelet uses 2). */
    int war_barriers;
    /* cshuffle "no-alias" mode: when true the C staging tile gets its own
     * exclusive LDS bytes (not aliased onto A/B) and the step-0 reuse barrier is
     * elided. Default false keeps the aliased/low-LDS behavior (byte-identical). */
    bool no_alias; /* default false */
    /* M-major store (0 = off, the default N-major store): the C tile is staged
     * transposed ([tile_n][tile_m + ROCKE_CSHUFFLE_M_MAJOR_LDS_PAD]) and each
     * thread stores m_major_vec consecutive GEMM-M elements of one GEMM-N
     * column (an NCHW Y / dX). addr_fn returns the first element's offset.
     * MFMA only, 16-bit output. Mirrors CShuffleEpilogue.m_major_vec. */
    int m_major_vec; /* default 0 */
    /* M-major store with an interleave (0 = off): runs of m_major_x adjacent
     * staged GEMM-N rows are one output row's interleaved columns (patch dgrad:
     * a filter row's taps); a stored vector is m_major_vec / m_major_x GEMM-M
     * positions times those columns, position major. Mirrors
     * CShuffleEpilogue.m_major_x. */
    int m_major_x; /* default 0 */
    /* atomic_store step 3 as lane-contiguous bf16 pairs (Python
     * atomic_pair_lanes, the checked form). Default false. */
    bool atomic_pair_lanes;
    /* Stage the C tile in m_chunks slabs of tile_m / m_chunks rows (Python
     * m_chunks; MFMA bf16 / fp32-store output). Default 1 (0 reads as 1). */
    int m_chunks;
    /* Workgroup barriers of the epilogue as LDS-only barriers (Python
     * lds_barriers -> sync_lds_only). Default false. */
    bool lds_barriers;
    /* atomic_pair_lanes: every pair's LDS read issued first, and (rows
     * wave-uniform, one iteration per lane at most) the rows' map done once
     * and read back with v_readlane (Python atomic_row_batch). Default false. */
    bool atomic_row_batch;
    /* atomic_pair_lanes: a workgroup whose tile is wholly in bounds skips the
     * per-pair checks and walks its pairs at a constant row step (Python
     * atomic_fast_full). Default false. */
    bool atomic_fast_full;
    /* store(): when fast_ok (an i1 the caller computes: tile in bounds and D
     * rows fast_row_pitch elements apart, offset = m * pitch + n +
     * fast_col_base) holds, the bf16 wide stores walk the tile at a constant
     * row step (Python fast_ok / fast_row_pitch / fast_col_base). NULL off. */
    rocke_value_t* fast_ok;
    rocke_value_t* fast_row_pitch;
    rocke_value_t* fast_col_base;
    /* atomic_store's packed bf16 atomics: LLVM sync scope (NULL = system,
     * the default; "agent" = device scope). Python atomic_syncscope. */
    const char* atomic_syncscope;
    /* atomic_store(row_map=): the destination row of tile row m (NULL = m).
     * Read by the atomic_pair_lanes paths. Default NULL. */
    rocke_value_t* (*atomic_row_map)(rocke_ir_builder_t* b, rocke_value_t* m, void* user);
    void* atomic_row_map_user;
} rocke_cshuffle_epilogue_t;

/* CShuffleEpilogue.M_MAJOR_LDS_PAD: the row pad (elements) of the transposed
 * M-major staging tile: 16-byte aligned rows, each shifted 4 banks, so a
 * 16x16 MFMA atom's 16 column-writers take distinct banks (a 32x32 atom's 32
 * take 16: lanes l and l + 16 share one). */
#define ROCKE_CSHUFFLE_M_MAJOR_LDS_PAD 8

/* Construct with the Python defaults (store_vec=8, smem_name_hint="C_smem",
 * out_dtype="f16", war_barriers=1). */
rocke_cshuffle_epilogue_t rocke_cshuffle_epilogue_make(const rocke_mfma_atom_t* atom,
                                                       const rocke_warp_grid_t* grid);

/* CShuffleEpilogue.pick_store_vec: the widest store width (<= max_store_vec,
 * and <= 4 for fp32 output) that spreads a tile_m x tile_n tile evenly over
 * block_size threads. The single store-width rule shared by from_grid,
 * from_grid_op and callers that need the width before building the epilogue. */
int rocke_cshuffle_pick_store_vec(
    int tile_m, int tile_n, int block_size, int max_store_vec, bool fp32_out);

/* CShuffleEpilogue.from_grid(atom, grid, max_store_vec=8):
 * pick the widest store_vec that distributes the tile evenly over block_size.
 * For fp32 output store_vec is capped at 4 (= 16 bytes, hw limit). */
rocke_cshuffle_epilogue_t rocke_cshuffle_epilogue_from_grid(const rocke_mfma_atom_t* atom,
                                                            const rocke_warp_grid_t* grid,
                                                            int max_store_vec);

/* CShuffleEpilogue.from_grid_op(op, grid, max_store_vec=8): WMMA variant.
 * Uses op->dst.frag_len / rocke_mma_op_dst_layout() for the LDS scatter in
 * place of the MFMA-specific atom.lane_to_output. */
rocke_cshuffle_epilogue_t rocke_cshuffle_epilogue_from_grid_op(const rocke_mmaop_t* op,
                                                               const rocke_warp_grid_t* grid,
                                                               int max_store_vec);

/* CShuffleEpilogue.store(b, accs, addr_fn, d_rsrc, bounds=None).
 * Same acc/bounds/addr_fn contract as the direct store. */
void rocke_cshuffle_epilogue_store(rocke_ir_builder_t* b,
                                   const rocke_cshuffle_epilogue_t* epi,
                                   rocke_value_t* const* accs,
                                   int num_accs,
                                   rocke_epilogue_addr_fn addr_fn,
                                   void* addr_user,
                                   rocke_value_t* d_rsrc,
                                   rocke_value_t* bounds_m, /* NULL => no bounds */
                                   rocke_value_t* bounds_n);

/* CShuffleEpilogue.atomic_store(b, accs, dw_ptr, wg_N, bounds=None).
 * Split-K variant: scatter MFMA accs to LDS (same as store step 1), sync,
 * then atomic-add each element from LDS into dw_ptr:
 *   fp32  -> global_atomic_add (scalar) per element in the sv-wide chunk.
 *   bf16  -> global_atomic_add_pk_bf16 (<2 x bfloat>) per adjacent pair.
 *   fp16  -> global_atomic_add_pk_f16  (<2 x half>)   per adjacent pair.
 * dw_ptr: i8* pointer to the dW global buffer (not a buffer-resource).
 * wg_N:   i32 SSA value — row stride of dW in elements.
 * bounds_m/bounds_n: NULL => no OOB guard. */
void rocke_cshuffle_epilogue_atomic_store(rocke_ir_builder_t* b,
                                          const rocke_cshuffle_epilogue_t* epi,
                                          rocke_value_t* const* accs,
                                          int num_accs,
                                          rocke_value_t* dw_ptr,
                                          rocke_value_t* wg_N,
                                          rocke_value_t* bounds_m, /* NULL => no bounds */
                                          rocke_value_t* bounds_n);
/* atomic_store(..., col_offset=): col_offset (NULL => none) is added to every
 * destination offset after the bounds check (e.g. a conv group's
 * output-channel slab base when wg_N is the full row stride). */
void rocke_cshuffle_epilogue_atomic_store_ex(rocke_ir_builder_t* b,
                                             const rocke_cshuffle_epilogue_t* epi,
                                             rocke_value_t* const* accs,
                                             int num_accs,
                                             rocke_value_t* dw_ptr,
                                             rocke_value_t* wg_N,
                                             rocke_value_t* bounds_m,
                                             rocke_value_t* bounds_n,
                                             rocke_value_t* col_offset);

/* CShuffleEpilogue.atomic_store(b, accs, dw_ptr, wg_N=None, bounds=None, addr_fn=...).
 * As rocke_cshuffle_epilogue_atomic_store, with an optional addr_fn for an
 * output that is not a flat m * wg_N + n matrix (dgrad's dX). addr_fn (NULL =>
 * m * wg_N + n) returns the element offset; its validity (NULL => none) is
 * and-ed into the guard. A pair's partner is offset + 1, so n must be
 * contiguous in memory over the store vector. wg_N may be NULL when addr_fn is
 * set; both NULL is an error. */
void rocke_cshuffle_epilogue_atomic_store_addr(rocke_ir_builder_t* b,
                                               const rocke_cshuffle_epilogue_t* epi,
                                               rocke_value_t* const* accs,
                                               int num_accs,
                                               rocke_value_t* dw_ptr,
                                               rocke_value_t* wg_N, /* NULL with addr_fn */
                                               rocke_epilogue_addr_fn addr_fn,
                                               void* addr_user,
                                               rocke_value_t* bounds_m, /* NULL => no bounds */
                                               rocke_value_t* bounds_n);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_HELPER_ROCKE_HELPERS_EPILOGUES_H */
