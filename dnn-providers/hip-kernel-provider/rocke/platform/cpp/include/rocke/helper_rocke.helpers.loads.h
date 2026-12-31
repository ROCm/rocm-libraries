/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/helper_rocke.helpers.loads.h -- C99 port of two loader symbols from
 * rocke/helpers/loads.py:
 *
 *   Python                          C99 (this header)
 *   ------------------------------  -----------------------------------------
 *   CoalescedTileLoader (frozen dc) rocke_coalesced_tile_loader_t
 *     .choose_vec  (classmethod)      rocke_coalesced_tile_loader_choose_vec()
 *     .from_tile   (classmethod)      rocke_coalesced_tile_loader_from_tile()
 *     .vecs_per_thread (property)     rocke_coalesced_tile_loader_vecs_per_thread()
 *     .cols_per_vec    (property)     rocke_coalesced_tile_loader_cols_per_vec()
 *     .load        (method)          rocke_coalesced_tile_loader_load()
 *     .col_xor     (field check)     rocke_coalesced_tile_loader_set_col_xor()
 *   lds_col_xor_params (function)   rocke_lds_col_xor_params()
 *   swizzle_lds_col    (function)   rocke_swizzle_lds_col()
 *   RegTransposeTileLoader (frozen) rocke_reg_transpose_tile_loader_t
 *     .plan        (staticmethod)    rocke_reg_transpose_tile_loader_plan()
 *     .choose_vec  (classmethod)     rocke_reg_transpose_tile_loader_choose_vec()
 *     __post_init__                  rocke_reg_transpose_tile_loader_init()
 *     .load_global / .store_lds      rocke_reg_transpose_tile_loader_load_global() / _store_lds()
 *     .load        (method)          rocke_reg_transpose_tile_loader_load()
 *   AsyncTileLoader (frozen dc)     rocke_async_tile_loader_t
 *     .choose_dwords (classmethod)    rocke_async_tile_loader_choose_dwords()
 *     .from_tile     (classmethod)    rocke_async_tile_loader_from_tile()
 *     .halves_per_chunk (property)    rocke_async_tile_loader_halves_per_chunk()
 *     .bytes_per_chunk  (property)    rocke_async_tile_loader_bytes_per_chunk()
 *     .chunks_per_row   (property)    rocke_async_tile_loader_chunks_per_row()
 *     .wave_bytes       (property)    rocke_async_tile_loader_wave_bytes()
 *     .pass_bytes       (property)    rocke_async_tile_loader_pass_bytes()
 *     .bind          (method)         rocke_async_tile_loader_bind()
 *   AsyncTileLoaderSlot (frozen dc) rocke_async_tile_loader_slot_t
 *     .issue         (method)         rocke_async_tile_loader_slot_issue()
 *     .required_lds_bytes (method)    rocke_async_tile_loader_slot_required_lds_bytes()
 *
 * Tile loaders: global memory -> LDS. Both share the same authoring contract:
 *
 *   LDS[row, col] = global[block_row_off + row, block_col_off + col]
 *
 * The (row, col) -> (linear_element_offset, valid_predicate) mapping is supplied
 * by a `descriptor` callback so the loader stays convolution-aware. In Python
 * the descriptor returns `(off, valid)` where `valid` may be `None` ("always
 * in-bounds"). In C the callback writes the offset Value as its return and
 * stores the valid predicate through `*out_valid`; a NULL `*out_valid` means the
 * Python `None` ("always in-bounds").
 *
 *   CoalescedTileLoader -- the classic two-step pattern: each lane issues a
 *     buffer_load / global_load into a register then a matching smem_store
 *     writes that register to LDS.
 *   AsyncTileLoader -- direct DRAM->LDS via raw_ptr_buffer_load_lds (no register
 *     intermediate); completion is signalled via the VMEM counter so consumers
 *     must place an s_waitcnt(vmcnt=0) before reading the LDS.
 *
 * AsyncPingPongLoader, lane_contiguous_descriptor and the bare DescriptorFn
 * documentation alias from the Python module are NOT ported here (only
 * CoalescedTileLoader + AsyncTileLoader were requested); the descriptor typedef
 * below is the C spelling of the callback both loaders consume.
 *
 * Error model mirrors the rest of the C port: builder-emitting symbols are
 * no-ops returning NULL/void when `b` is already in error and record the
 * Python-matching message on the builder sticky error; pure value-type spellings
 * use a rocke_status_t out-param contract for the ValueError paths.
 */
#ifndef ROCKE_HELPER_ROCKE_HELPERS_LOADS_H
#define ROCKE_HELPER_ROCKE_HELPERS_LOADS_H

#include <stdbool.h>

#include "rocke/ir.h" /* rocke_status_t, rocke_ir_builder_t, rocke_value_t */

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------ DescriptorFn *
 *
 * Python:
 *   DescriptorFn = Callable[[IRBuilder, Value, Value],
 *                           Tuple[Value, Optional[Value]]]
 *
 * Maps (row, col) in the tile-local coordinate system to
 * (element_offset_in_global_array, valid_predicate). The returned offset is in
 * fp16 elements; the loader scales by 2 (sizeof half) when feeding it to a
 * buffer_load voffset. `valid` is an i1 Value, or "None" -- expressed here by
 * the callback storing NULL through *out_valid.
 *
 * Contract:
 *   - return value: the offset-in-elements Value (or NULL on error)
 *   - *out_valid:   the i1 valid Value, or NULL meaning "always in-bounds"
 *   - user:         opaque pointer threaded back to the callback unchanged
 *
 * `out_valid` is always non-NULL on entry; the callback must write to it. */
typedef rocke_value_t* (*rocke_loads_descriptor_fn)(rocke_ir_builder_t* b,
                                                    rocke_value_t* row,
                                                    rocke_value_t* col,
                                                    rocke_value_t** out_valid,
                                                    void* user);

/* ============================================================================
 * CoalescedTileLoader
 * ========================================================================== */

/* Value type mirroring rocke.helpers.loads.CoalescedTileLoader (frozen
 * dataclass). Fields are 1:1 with the Python declaration order. */
typedef struct rocke_coalesced_tile_loader
{
    int tile_rows;
    int tile_cols;
    int block_size;
    int load_vec; /* elements per thread per chunk */
    bool use_buffer_rsrc; /* Python default True */
    int oob_sentinel; /* Python default (1 << 31) - 1 */
    /* Python `vector_axis: str = "col"`. false = "col" (load_vec run along
     * columns, the historical default); true = "row" (run along rows, then
     * transpose-on-store into the row-major (M/N, K) LDS tile). See the Python
     * docstring in helpers/loads.py. */
    bool vector_axis_row;
    /* Python `inner_dim: Optional[int] = None`. Carried for field-parity;
     * inner_dim is consumer-side documentation only (the loader body never
     * reads it). has_inner_dim distinguishes None (false) from a set value. */
    bool has_inner_dim;
    int inner_dim;
    /* Python `elem_dtype: Type = F16`: the element type of both the buffer
     * load (byte-offset scaling) and the smem store. NULL is the F16 default,
     * so a zero-initialised or from_tile-built loader keeps the historical
     * fp16 path; set it after from_tile for bf16 / f32 / i32 tiles. */
    const rocke_type_t* elem_dtype;
    /* Python `col_xor: Optional[Tuple[int, int, int, int]] = None`: the
     * rocke_lds_col_xor_params tuple {row_shift, chunk_mask, chunk_log2,
     * flip_shift}. has_col_xor false is None (unswizzled stores, the historical
     * IR). When set, every LDS store writes logical [row, col] to
     * [row, rocke_swizzle_lds_col(row, col)]; set it through
     * rocke_coalesced_tile_loader_set_col_xor, which makes Python's
     * __post_init__ checks. Every loader built field by field must clear
     * has_col_xor. */
    bool has_col_xor;
    int col_xor[4];
} rocke_coalesced_tile_loader_t;

/* lds_col_xor_params(tile_cols, chunk=8): the conflict-free XOR swizzle of an
 * unpadded [rows][tile_cols] LDS tile of 16-bit elements read in chunk-element
 * (16-byte) runs. Writes {row_shift, chunk_mask, chunk_log2, flip_shift} to
 * out[4] and returns ROCKE_OK, or ROCKE_ERR_VALUE (out untouched) where Python
 * raises: chunk not a power of two, or tile_cols / chunk not a power of two in
 * [2, 16]. Pass chunk = 8 for the Python default. As in Python, the bank
 * claim holds (and is tested) only for 16-byte chunks (chunk = 8); any other
 * chunk is a valid in-row permutation with no conflict-freedom claim. The
 * byte-offset XOR_SWIZZLE_TABLE of rocke.helpers.layouts is the separate,
 * fixed-shape form; see the Python docstring. */
rocke_status_t rocke_lds_col_xor_params(int tile_cols, int chunk, int out[4]);

/* swizzle_lds_col(b, row, col, col_xor):
 *   col ^ ((((row >> row_shift) & chunk_mask) ^ ((row >> flip_shift) & 1))
 *          << chunk_log2)
 * emitted in the Python call order. NULL on a failed builder. */
rocke_value_t* rocke_swizzle_lds_col(rocke_ir_builder_t* b,
                                     rocke_value_t* row,
                                     rocke_value_t* col,
                                     const int col_xor[4]);

/* Set `self->col_xor` (has_col_xor = true) after Python __post_init__'s
 * checks: four non-negative ints; row_shift and flip_shift at most 31 and
 * chunk_log2 at most 30 (i32 shifts); each tile row holds whole XOR groups
 * (the 2^bit_length(chunk_mask | 1) chunks the XOR values span); and in "col"
 * mode load_vec divides the chunk. Returns ROCKE_ERR_VALUE and leaves
 * the loader unchanged when a check fails. */
rocke_status_t rocke_coalesced_tile_loader_set_col_xor(rocke_coalesced_tile_loader_t* self,
                                                       const int col_xor[4]);

/* CoalescedTileLoader.choose_vec classmethod.
 *
 * Picks the widest `load_vec` that distributes evenly. Writes the chosen vec to
 * *out_vec and returns ROCKE_OK, or ROCKE_ERR_VALUE on the Python ValueError path
 * ("no usable load_vec ...") leaving *out_vec untouched. max_vec default is 8
 * (pass 8 to match the Python default). */
rocke_status_t rocke_coalesced_tile_loader_choose_vec(
    int tile_rows, int tile_cols, int block_size, int max_vec, int* out_vec);

/* CoalescedTileLoader.choose_vec with the Python ``vector_axis`` argument.
 * ``vector_axis_row`` true checks ``tile_rows % vec`` (the run lies along rows);
 * false is identical to rocke_coalesced_tile_loader_choose_vec (columns). */
rocke_status_t rocke_coalesced_tile_loader_choose_vec_axis(
    int tile_rows, int tile_cols, int block_size, int max_vec, bool vector_axis_row, int* out_vec);

/* CoalescedTileLoader.from_tile classmethod.
 *
 * Builds a loader by running choose_vec. On success writes the loader to *out
 * and returns ROCKE_OK; propagates ROCKE_ERR_VALUE from choose_vec. max_vec default
 * 8, use_buffer_rsrc default true. */
rocke_status_t rocke_coalesced_tile_loader_from_tile(int tile_rows,
                                                     int tile_cols,
                                                     int block_size,
                                                     int max_vec,
                                                     bool use_buffer_rsrc,
                                                     rocke_coalesced_tile_loader_t* out);

/* CoalescedTileLoader.vecs_per_thread property.
 *
 *   total_vecs = tile_rows * tile_cols / load_vec
 *   return total_vecs / block_size
 *
 * Writes the result to *out and returns ROCKE_OK, or ROCKE_ERR_VALUE on the Python
 * ValueError path (total_vecs not divisible by block_size). */
rocke_status_t
    rocke_coalesced_tile_loader_vecs_per_thread(const rocke_coalesced_tile_loader_t* self,
                                                int* out);

/* CoalescedTileLoader.cols_per_vec property: tile_cols / load_vec. */
int rocke_coalesced_tile_loader_cols_per_vec(const rocke_coalesced_tile_loader_t* self);

/* CoalescedTileLoader.load method.
 *
 * Emits the per-thread load loop. `descriptor` (+ its `user`) defines the tile
 * -> global mapping. If use_buffer_rsrc, `rsrc` must be non-NULL; otherwise
 * `ptr` must be non-NULL (the unused one is NULL). On a NULL-arg precondition
 * miss it records the Python ValueError message on `b` and returns. No-op if `b`
 * is already in error. */
void rocke_coalesced_tile_loader_load(rocke_ir_builder_t* b,
                                      const rocke_coalesced_tile_loader_t* self,
                                      rocke_value_t* tid,
                                      rocke_value_t* smem_dst,
                                      rocke_loads_descriptor_fn descriptor,
                                      void* descriptor_user,
                                      rocke_value_t* rsrc,
                                      rocke_value_t* ptr);

/* Split load: staging slot for one (row, col, v) triple produced by
 * rocke_coalesced_tile_loader_load_global and consumed by
 * rocke_coalesced_tile_loader_store_lds.
 * Mirrors the Python list of (row, col, v) tuples returned by load_global(). */
typedef struct rocke_ctl_staged_vec
{
    rocke_value_t* row;
    rocke_value_t* col;
    rocke_value_t* v; /* loaded VGPR value (buffer_load_vN result) */
} rocke_ctl_staged_vec_t;

/* Maximum vecs_per_thread supported by the split-load helpers.
 * Sized for the largest tile (256x128 / 8 / 256 threads = 16). */
#define ROCKE_CTL_MAX_VECS_PER_THREAD 32

/* Staging buffer: holds up to ROCKE_CTL_MAX_VECS_PER_THREAD staged vectors for
 * one loader's load_global() call. */
typedef struct rocke_ctl_staged
{
    rocke_ctl_staged_vec_t vecs[ROCKE_CTL_MAX_VECS_PER_THREAD];
    int count;
} rocke_ctl_staged_t;

/* CoalescedTileLoader.load_global() -- emit only the buffer_load_vN ops.
 *
 * Issues the global memory reads into VGPR SSA values and stores them in
 * `staged` (which the caller must allocate). The matching smem_store_vN
 * ops are deferred to rocke_coalesced_tile_loader_store_lds(). This split is
 * required by CK pipeline_basic where the global read for tile k+1 must be issued
 * before the sync+mfma for tile k but the LDS write must come after.
 *
 * Mirrors Python CoalescedTileLoader.load_global() -> list[(row, col, v)]. */
void rocke_coalesced_tile_loader_load_global(rocke_ir_builder_t* b,
                                             const rocke_coalesced_tile_loader_t* self,
                                             rocke_value_t* tid,
                                             rocke_loads_descriptor_fn descriptor,
                                             void* descriptor_user,
                                             rocke_value_t* rsrc,
                                             rocke_value_t* ptr,
                                             rocke_ctl_staged_t* staged);

/* CoalescedTileLoader.store_lds() -- emit the smem_store_vN ops.
 *
 * Consumes a `staged` buffer filled by rocke_coalesced_tile_loader_load_global()
 * and emits the corresponding smem_store_vN instructions into `smem_dst`.
 * Mirrors Python CoalescedTileLoader.store_lds(b, smem_dst, staged). */
void rocke_coalesced_tile_loader_store_lds(rocke_ir_builder_t* b,
                                           const rocke_coalesced_tile_loader_t* self,
                                           rocke_value_t* smem_dst,
                                           const rocke_ctl_staged_t* staged);

/* Address-prefetch split (Python plan_slots / slot_offsets / issue_slots).
 *
 * Lets a K loop carry each chunk's byte offset across iterations instead of
 * deriving it right before the read. A staged buffer doubles as the slot list:
 * plan_slots fills row/col (v = NULL), issue_slots fills v, and store_lds then
 * consumes it unchanged. */

/* CoalescedTileLoader.plan_slots(): decode every per-thread chunk's tile-local
 * (row, col) into `slots` (count = vecs_per_thread, v left NULL). */
void rocke_coalesced_tile_loader_plan_slots(rocke_ir_builder_t* b,
                                            const rocke_coalesced_tile_loader_t* self,
                                            rocke_value_t* tid,
                                            rocke_ctl_staged_t* slots);

/* CoalescedTileLoader.slot_offsets(): one byte voffset per slot, invalid chunks
 * redirected to oob_sentinel. Writes slots->count values into out_offsets.
 * Buffer-resource loaders only. */
void rocke_coalesced_tile_loader_slot_offsets(rocke_ir_builder_t* b,
                                              const rocke_coalesced_tile_loader_t* self,
                                              const rocke_ctl_staged_t* slots,
                                              rocke_loads_descriptor_fn descriptor,
                                              void* descriptor_user,
                                              rocke_value_t** out_offsets);

/* CoalescedTileLoader.issue_slots(): one buffer read per slot from `offsets`
 * (slots->count entries). Copies row/col from `slots` into `staged` and fills
 * each staged v; `staged` may alias `slots`. */
void rocke_coalesced_tile_loader_issue_slots(rocke_ir_builder_t* b,
                                             const rocke_coalesced_tile_loader_t* self,
                                             rocke_value_t* rsrc,
                                             const rocke_ctl_staged_t* slots,
                                             rocke_value_t* const* offsets,
                                             rocke_ctl_staged_t* staged);

/* CoalescedTileLoader.load_async_to_lds() -- gfx1250 async variant of load().
 *
 * Same slot partition and descriptor contract as load() in vector_axis="col"
 * mode, but each in-range chunk is one per-lane global_load_async_to_lds of
 * load_vec elem_dtype elements from `ptr` to smem_dst[row, col]; `ptr` and
 * smem_dst must hold elements of elem_dtype's width. The copy has no
 * buffer-resource range check, so the one the resource would make (byte offset
 * below `num_bytes`, compared unsigned) is ANDed into the descriptor's valid; a
 * chunk failing either is zero-filled with an ordinary LDS store of elem_dtype
 * zeros instead. The caller drains the copies with s_wait_asynccnt (and the
 * zero stores with an LDS barrier). */
void rocke_coalesced_tile_loader_load_async_to_lds(rocke_ir_builder_t* b,
                                                   const rocke_coalesced_tile_loader_t* self,
                                                   rocke_value_t* tid,
                                                   rocke_value_t* smem_dst,
                                                   rocke_loads_descriptor_fn descriptor,
                                                   void* descriptor_user,
                                                   rocke_value_t* ptr,
                                                   rocke_value_t* num_bytes,
                                                   int coherency);

/* ============================================================================
 * RegTransposeTileLoader
 * ========================================================================== */

/* Python REGT_K_RUN: K elements of one register-transposed micro-tile (16
 * bytes of 16-bit data, one 16-byte LDS store per free-axis row). */
#define ROCKE_REGT_K_RUN 8

/* Most micro-tiles one thread loads per call (the staging capacity). A plan
 * that needs more is refused with a builder error; the conv tiles need at most
 * a few dozen. */
#define ROCKE_REGT_MAX_UNITS 256

/* Python RunDescriptorFn: (row, first K column) -> the (offset, valid) pairs of
 * the ROCKE_REGT_K_RUN consecutive K columns of a unit. Writes the offsets to
 * out_off[0..7] and the predicates to out_valid[0..7] (NULL = Python None). */
typedef void (*rocke_loads_run_descriptor_fn)(rocke_ir_builder_t* b,
                                              rocke_value_t* row,
                                              rocke_value_t* col,
                                              rocke_value_t** out_off,
                                              rocke_value_t** out_valid,
                                              void* user);

/* Python col_swizzle: (row, col) -> the LDS column a 16-byte unit starting at
 * (row, col) is written to. */
typedef rocke_value_t* (*rocke_loads_col_swizzle_fn)(rocke_ir_builder_t* b,
                                                     rocke_value_t* row,
                                                     rocke_value_t* col,
                                                     void* user);

/* Value type mirroring rocke.helpers.loads.RegTransposeTileLoader (frozen
 * dataclass): a sync global -> LDS load of an M-outer (free axis x K) tile
 * whose free axis is contiguous in global memory. Each thread loads micro-tiles
 * of vec free-axis rows x ROCKE_REGT_K_RUN K columns with vec-wide reads,
 * regroups them with byte permutes and writes each free-axis row with one
 * 16-byte LDS store. Build it with rocke_reg_transpose_tile_loader_init, which
 * makes Python's __post_init__ checks. */
typedef struct rocke_reg_transpose_tile_loader
{
    int tile_rows;
    int tile_cols;
    int block_size;
    int wave_size;
    int vec; /* free-axis load width, one of 8, 4, 2, 1 */
    const rocke_type_t* elem_dtype; /* NULL = F16 (Python default); 16-bit only */
    int oob_sentinel; /* Python default (1 << 31) - 1 */
    /* Python `col_swizzle: Optional[Callable] = None`; NULL is None (the
     * unswizzled IR). The consumer must read through the same map. */
    rocke_loads_col_swizzle_fn col_swizzle;
    void* col_swizzle_user;
} rocke_reg_transpose_tile_loader_t;

/* One staged micro-tile: Python (row, col, [v_0 .. v_7]). */
typedef struct rocke_regt_staged_unit
{
    rocke_value_t* row;
    rocke_value_t* col;
    rocke_value_t* vs[ROCKE_REGT_K_RUN];
} rocke_regt_staged_unit_t;

/* Python _RegTransposeStaged: the units of one load_global call plus the
 * wave-uniform participation predicate (NULL = every thread loads). */
typedef struct rocke_regt_staged
{
    rocke_regt_staged_unit_t units[ROCKE_REGT_MAX_UNITS];
    int count;
    rocke_value_t* active;
} rocke_regt_staged_t;

/* RegTransposeTileLoader.plan: the work split for one width. Returns ROCKE_OK
 * with *out_units / *out_active set (either may be NULL), or ROCKE_ERR_VALUE
 * with Python's reason in `why` (may be NULL) when the width is unusable. */
rocke_status_t rocke_reg_transpose_tile_loader_plan(int tile_rows,
                                                    int tile_cols,
                                                    int block_size,
                                                    int wave_size,
                                                    int vec,
                                                    int* out_units,
                                                    int* out_active,
                                                    char* why,
                                                    size_t why_cap);

/* RegTransposeTileLoader.choose_vec: the widest usable width <= max_vec
 * (Python default 8). ROCKE_ERR_VALUE where Python returns None. */
rocke_status_t rocke_reg_transpose_tile_loader_choose_vec(
    int tile_rows, int tile_cols, int block_size, int wave_size, int max_vec, int* out_vec);

/* RegTransposeTileLoader(...) with __post_init__: fills *self (oob_sentinel at
 * the Python default, no col_swizzle) and returns ROCKE_OK, or ROCKE_ERR_VALUE
 * with Python's ValueError text in `why` for a non-16-bit elem_dtype or an
 * unusable plan. */
rocke_status_t rocke_reg_transpose_tile_loader_init(rocke_reg_transpose_tile_loader_t* self,
                                                    int tile_rows,
                                                    int tile_cols,
                                                    int block_size,
                                                    int wave_size,
                                                    int vec,
                                                    const rocke_type_t* elem_dtype,
                                                    char* why,
                                                    size_t why_cap);

/* RegTransposeTileLoader.partial: only the first active_threads threads load. */
bool rocke_reg_transpose_tile_loader_partial(const rocke_reg_transpose_tile_loader_t* self);

/* RegTransposeTileLoader.guard_applies: whether load_global can take
 * guard=true (partial participation and vec > 1). */
bool rocke_reg_transpose_tile_loader_guard_applies(const rocke_reg_transpose_tile_loader_t* self);

/* RegTransposeTileLoader.load_global: emit the global reads into `staged`.
 * `masked` (Python default true) and `guard` (default false) as in Python;
 * `guard` without partial participation, `masked` and vec > 1 records
 * ROCKE_ERR_VALUE (Python raises ValueError). `run_fn` NULL is
 * run_descriptor=None. No-op if `b` is in error. */
void rocke_reg_transpose_tile_loader_load_global(rocke_ir_builder_t* b,
                                                 const rocke_reg_transpose_tile_loader_t* self,
                                                 rocke_value_t* tid,
                                                 rocke_loads_descriptor_fn descriptor,
                                                 void* descriptor_user,
                                                 rocke_value_t* rsrc,
                                                 bool masked,
                                                 rocke_loads_run_descriptor_fn run_fn,
                                                 void* run_user,
                                                 bool guard,
                                                 rocke_regt_staged_t* staged);

/* RegTransposeTileLoader.store_lds: transpose and write the staged units;
 * under partial participation the stores sit behind staged->active. */
void rocke_reg_transpose_tile_loader_store_lds(rocke_ir_builder_t* b,
                                               const rocke_reg_transpose_tile_loader_t* self,
                                               rocke_value_t* smem_dst,
                                               const rocke_regt_staged_t* staged);

/* RegTransposeTileLoader.load: read, transpose and write one tile; under
 * partial participation the idle waves skip the whole body. */
void rocke_reg_transpose_tile_loader_load(rocke_ir_builder_t* b,
                                          const rocke_reg_transpose_tile_loader_t* self,
                                          rocke_value_t* tid,
                                          rocke_value_t* smem_dst,
                                          rocke_loads_descriptor_fn descriptor,
                                          void* descriptor_user,
                                          rocke_value_t* rsrc,
                                          rocke_loads_run_descriptor_fn run_fn,
                                          void* run_user);

/* ============================================================================
 * AsyncTileLoader / AsyncTileLoaderSlot
 * ========================================================================== */

/* Value type mirroring rocke.helpers.loads.AsyncTileLoader (frozen dataclass).
 * Fields are 1:1 with the Python declaration order. */
typedef struct rocke_async_tile_loader
{
    int tile_rows;
    int tile_cols;
    int block_size;
    int wave_size;
    int dwords; /* 1, 3, or 4 */
    int chunks_total; /* tile_rows * tile_cols / (dwords * 2) */
    int chunks_per_pass; /* = block_size */
    int passes; /* ceil(chunks_total / block_size) */
    /* Python `contig_cols: Optional[int] = None`, spelled here as 0 => None.
     * Longest run of tile columns that is contiguous in global memory. When the
     * col axis is composite -- e.g. the conv reduction index (y, x, c), where
     * only c is stride-1 -- a chunk crossing one of those boundaries would fetch
     * the wrong elements silently. */
    int contig_cols;
    /* Python `elem_dtype: Type = F16` (NULL = F16). It sets how many elements
     * one dword chunk carries: elems_per_chunk = dwords * 4 / elem_bytes.
     * Build a non-F16 loader with rocke_async_tile_loader_from_tile_typed. */
    const rocke_type_t* elem_dtype;
} rocke_async_tile_loader_t;

/* Bound AsyncTileLoader (rocke.helpers.loads.AsyncTileLoaderSlot). */
typedef struct rocke_async_tile_loader_slot
{
    rocke_async_tile_loader_t loader; /* by value (frozen dataclass copy) */
    rocke_value_t* smem_dst;
    rocke_value_t* per_wave_lds_base; /* i64; lane 0 of the wave writes here */
} rocke_async_tile_loader_slot_t;

/* AsyncTileLoader.choose_dwords classmethod.
 *
 * Picks the widest `dwords` value (4, 3, or 1) that divides the tile evenly.
 * Writes it to *out and returns ROCKE_OK, or ROCKE_ERR_VALUE on the Python
 * ValueError path. max_dwords default 4 (values > 4 are clamped to 4, matching
 * Python). */
rocke_status_t rocke_async_tile_loader_choose_dwords(
    int tile_rows, int tile_cols, int block_size, int max_dwords, int contig_cols, int* out);

/* AsyncTileLoader.from_tile classmethod.
 *
 * Builds a loader by running choose_dwords then deriving chunks/passes. On
 * success writes the loader to *out and returns ROCKE_OK; propagates
 * ROCKE_ERR_VALUE. wave_size default 64, max_dwords default 4. */
rocke_status_t rocke_async_tile_loader_from_tile(int tile_rows,
                                                 int tile_cols,
                                                 int block_size,
                                                 int wave_size,
                                                 int max_dwords,
                                                 int contig_cols, /* 0 => None */
                                                 rocke_async_tile_loader_t* out);

/* AsyncTileLoader.from_tile with Python's `elem_dtype` argument (NULL = F16,
 * which is rocke_async_tile_loader_from_tile). Each chunk carries
 * dwords * 4 / elem_bytes elements; elem_dtype must be f16, bf16, f32 or i32
 * (Python _ELEM_BYTES), else ROCKE_ERR_VALUE. */
rocke_status_t rocke_async_tile_loader_from_tile_typed(int tile_rows,
                                                       int tile_cols,
                                                       int block_size,
                                                       int wave_size,
                                                       const rocke_type_t* elem_dtype,
                                                       int max_dwords,
                                                       int contig_cols, /* 0 => None */
                                                       rocke_async_tile_loader_t* out);

/* AsyncTileLoader properties (pure int arithmetic). halves_per_chunk is
 * Python's elems_per_chunk (its historical name): dwords * 4 / elem_bytes. */
int rocke_async_tile_loader_halves_per_chunk(const rocke_async_tile_loader_t* self);
int rocke_async_tile_loader_bytes_per_chunk(const rocke_async_tile_loader_t* self);
int rocke_async_tile_loader_chunks_per_row(const rocke_async_tile_loader_t* self);
int rocke_async_tile_loader_wave_bytes(const rocke_async_tile_loader_t* self);
int rocke_async_tile_loader_pass_bytes(const rocke_async_tile_loader_t* self);

/* AsyncTileLoader.bind method.
 *
 * Materialises the SSA values needed by issue (the per-wave LDS base offset,
 * hoisted into an SGPR via to_sgpr_u32). On success writes the slot to *out_slot
 * and returns ROCKE_OK. No-op returning b->status if `b` is already in error. */
rocke_status_t rocke_async_tile_loader_bind(rocke_ir_builder_t* b,
                                            const rocke_async_tile_loader_t* self,
                                            rocke_value_t* smem_dst,
                                            rocke_value_t* wave_id,
                                            rocke_async_tile_loader_slot_t* out_slot);

/* AsyncTileLoaderSlot.issue method.
 *
 * Fires all `passes * threads` async loads for this iteration. After issue the
 * LDS contents are in flight; consumers must place an s_waitcnt(vmcnt=0) before
 * reading. oob_sentinel default (1 << 31) - 1, coherency default 0. No-op if `b`
 * is already in error. */
void rocke_async_tile_loader_slot_issue(rocke_ir_builder_t* b,
                                        const rocke_async_tile_loader_slot_t* self,
                                        rocke_value_t* tid,
                                        rocke_value_t* rsrc,
                                        rocke_loads_descriptor_fn descriptor,
                                        void* descriptor_user,
                                        int oob_sentinel,
                                        int coherency);

/* AsyncTileLoaderSlot.required_lds_bytes method: passes * pass_bytes. */
int rocke_async_tile_loader_slot_required_lds_bytes(const rocke_async_tile_loader_slot_t* self);

#ifdef __cplusplus
}
#endif

#endif /* ROCKE_HELPER_ROCKE_HELPERS_LOADS_H */
