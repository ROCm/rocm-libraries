/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * helper_rocke.helpers.grid.h -- C99 port of rocke.helpers.grid.
 *
 * Grid / workgroup-id remapping helpers for chiplet locality.
 *
 * Public entries:
 *   super_tile_swizzle_dynamic, chiplet_aware_super_tile_dynamic,
 *   chiplet_aware_super_tile, chiplet_transform_chunked_runtime, xcd_remap_gated,
 *   xcd_remap_contiguous, xcd_remap_plane
 *
 * The chiplet-aware super-tile entries compose:
 *   chiplet_transform_chunked_dynamic  (helper, ported here as a file-local
 *                                       static so the public entry is exact)
 *   super_tile_swizzle_dynamic         (public: the GEMM group_m raster uses
 *                                       it without the chiplet remap)
 *
 * The op sequence emitted into the IRBuilder is byte-identical to the Python.
 */
#ifndef ROCKE_HELPER_ROCKE_HELPERS_GRID_H
#define ROCKE_HELPER_ROCKE_HELPERS_GRID_H

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* XCD (chiplet) count per gfx target (Python module constants). GFX942 is the
 * 304-CU gfx942 part; the 228-CU gfx942 part has 6 XCDs. */
#define ROCKE_NUM_XCDS_GFX942 8
#define ROCKE_NUM_XCDS_GFX950 8

/* Python: @dataclass(frozen=True) class SuperTileSwizzleResult
 *   row: Value  # i32 SSA, M-tile index
 *   col: Value  # i32 SSA, N-tile index
 */
typedef struct rocke_super_tile_swizzle_result
{
    rocke_value_t* row; /* i32 SSA, M-tile index */
    rocke_value_t* col; /* i32 SSA, N-tile index */
} rocke_super_tile_swizzle_result_t;

/* Runtime super-tile (GROUP_M) swizzle without the chiplet remap.
 *
 * Python signature:
 *   super_tile_swizzle_dynamic(b, wgid, *, num_pid_m, num_pid_n, wgm=8)
 *
 * wgid / num_pid_m / num_pid_n are i32 SSA Values; wgm is a compile-time
 * int. On wgm <= 0 the builder's sticky error is set and the result fields
 * are NULL.
 */
rocke_super_tile_swizzle_result_t rocke_super_tile_swizzle_dynamic(rocke_ir_builder_t* b,
                                                                   rocke_value_t* wgid,
                                                                   rocke_value_t* num_pid_m,
                                                                   rocke_value_t* num_pid_n,
                                                                   int wgm);

/* Runtime composition of chiplet remap + super-tile swizzle.
 *
 * Python signature:
 *   chiplet_aware_super_tile_dynamic(
 *       b, wgid, *, num_pid_m, num_pid_n, wgm=8,
 *       num_xcds=NUM_XCDS_GFX942, chunk_size=64)
 *
 * wgid / num_pid_m / num_pid_n are i32 SSA Values; wgm / num_xcds /
 * chunk_size are compile-time ints. On invalid args (matching the Python
 * ValueError paths) the builder's sticky error is set and result fields
 * are NULL.
 */
rocke_super_tile_swizzle_result_t rocke_chiplet_aware_super_tile_dynamic(rocke_ir_builder_t* b,
                                                                         rocke_value_t* wgid,
                                                                         rocke_value_t* num_pid_m,
                                                                         rocke_value_t* num_pid_n,
                                                                         int wgm,
                                                                         int num_xcds,
                                                                         int chunk_size);

/* Compile-time composition of chiplet remap + super-tile swizzle.
 *
 * Python signature:
 *   chiplet_aware_super_tile(
 *       b, wgid, *, num_pid_m, num_pid_n, wgm=8,
 *       num_xcds=NUM_XCDS_GFX942, chunk_size=64)
 *
 * Unlike the *_dynamic peer, num_pid_m / num_pid_n are compile-time ints, so
 * the tile-count derived quantities (limit, num_wgid_in_group, c_num_pid_m) are
 * emitted as folded i32 constants rather than as IR div/mul ops. wgid is an i32
 * SSA Value; wgm / num_xcds / chunk_size / num_pid_m / num_pid_n are
 * compile-time ints. The emitted op stream is byte-identical to the Python
 * compile-time helper. On invalid args the builder's sticky error is set and
 * result fields are NULL.
 */
rocke_super_tile_swizzle_result_t rocke_chiplet_aware_super_tile(rocke_ir_builder_t* b,
                                                                 rocke_value_t* wgid,
                                                                 int num_pid_m,
                                                                 int num_pid_n,
                                                                 int wgm,
                                                                 int num_xcds,
                                                                 int chunk_size);

/* XCD-contiguous remap with a runtime chunk (shape-generic kernels).
 *
 * Python signature:
 *   chiplet_transform_chunked_runtime(
 *       b, wgid, *, num_wgs, num_xcds, chunk_size=None)
 *
 * wgid / num_wgs / chunk_size are i32 SSA Values; chunk_size may be NULL
 * (Python None), in which case the chunk is num_wgs / num_xcds. The chunk is
 * clamped to >= 1 in-kernel. num_xcds is a compile-time int. On invalid args
 * the builder's sticky error is set and NULL is returned.
 */
rocke_value_t* rocke_chiplet_transform_chunked_runtime(rocke_ir_builder_t* b,
                                                       rocke_value_t* wgid,
                                                       rocke_value_t* num_wgs,
                                                       int num_xcds,
                                                       rocke_value_t* chunk_size);

/* Result of rocke_xcd_remap_plane. Python returns the tuple (x, y). */
typedef struct rocke_xcd_remap_plane_result
{
    rocke_value_t* x; /* i32 SSA, remapped x within the plane */
    rocke_value_t* y; /* i32 SSA, remapped y within the plane */
} rocke_xcd_remap_plane_result_t;

/* Chunked XCD remap with runtime XCD count and chunk (kernargs); the identity
 * when either is <= 0.
 *
 * Python: xcd_remap(b, wgid, *, num_wgs, num_xcds=n, chunk=chunk,
 *                   mode="gated")
 *
 * All arguments are i32 SSA Values. The other chunked forms of the Python
 * entry point (compile-time or runtime-chunk) are the existing
 * rocke_chiplet_transform_chunked_* helpers.
 */
rocke_value_t* rocke_xcd_remap_gated(rocke_ir_builder_t* b,
                                     rocke_value_t* wgid,
                                     rocke_value_t* num_wgs,
                                     rocke_value_t* n,
                                     rocke_value_t* chunk);

/* One contiguous ceil(npid / num_xcds) range per XCD; a bijection of
 * [0, npid).
 *
 * Python: xcd_remap(b, pid, *, num_wgs=npid, num_xcds=num_xcds,
 *                   mode="contiguous")
 *
 * pid / npid are i32 SSA Values; num_xcds is a compile-time int.
 */
rocke_value_t* rocke_xcd_remap_contiguous(rocke_ir_builder_t* b,
                                          rocke_value_t* pid,
                                          rocke_value_t* npid,
                                          int num_xcds);

/* Gated remap of one gx * gy batch plane; returns the remapped (x, y).
 *
 * Python: xcd_remap_plane(b, x, y, *, gx, gy, num_xcds=n, chunk=chunk)
 *
 * All arguments are i32 SSA Values; gx must be >= 1 at run time.
 */
rocke_xcd_remap_plane_result_t rocke_xcd_remap_plane(rocke_ir_builder_t* b,
                                                     rocke_value_t* x,
                                                     rocke_value_t* y,
                                                     rocke_value_t* gx,
                                                     rocke_value_t* gy,
                                                     rocke_value_t* n,
                                                     rocke_value_t* chunk);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_HELPER_ROCKE_HELPERS_GRID_H */
