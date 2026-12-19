/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/arch_target.h -- PUBLIC API for the C99 port of
 * rocke.core.arch.target (the polymorphic-core arch SSOT).
 *
 * This is the single ROCKE-owned description of *what a gfx target supports*:
 * wave size, LDS capacity, the MMA atom catalog, memory capability bits, and
 * resource limits. Hardware facts only -- no pipeline/scheduler vocabulary, no
 * LLVM intrinsic text.
 *
 * Python -> C99 correspondence:
 *
 *   Python (target.py)                C99 (this header)
 *   ------------------------------    --------------------------------------
 *   class LayoutMap (frozen)          rocke_layout_map_t
 *     .fn closure                       rocke_lane_coord_fn (fn ptr + builder)
 *     .coord(builder, lane, slot)       rocke_layout_map_coord()
 *   class MmaOp (frozen)              rocke_mma_op_t
 *     .shape / .src_layout()/...        rocke_mma_op_shape() / *_layout() getters
 *   class MemoryCapabilities          rocke_memory_caps_t
 *   class ResourceLimits              rocke_resource_limits_t
 *   class MmaCatalog                  rocke_mma_catalog_t + rocke_mma_catalog_* ()
 *   class ArchTarget (frozen)         rocke_arch_target_t + rocke_arch_* () getters
 *   ArchTarget.from_gfx(gfx)          rocke_arch_target_from_gfx()
 *   known_arches()                    rocke_known_arches()
 *   _load_pointers().get(gfx)         rocke_arch_facts_of()
 *   arch_from_isa(isa)                rocke_arch_from_isa()
 *   target_id_from_isa(isa)           rocke_target_id_from_isa()
 *   parse_target_id(value)            rocke_parse_target_id()
 *   processor_from_target_id(id)      rocke_processor_from_target_id()
 *   base_arch_from_target_id(id)      rocke_base_arch_from_target_id()
 *   compiler_target_from_target_id(id) rocke_compiler_target_from_target_id()
 *   compiler_target_for_flavor(id, llvm_flavor=)
 *                                     rocke_compiler_target_for_flavor()
 *   generic_arch_from_target_id(id)   rocke_generic_arch_from_target_id()
 *
 * The Python loader reads core/arch/data/arch_specs.json at import time. The C99
 * port embeds that frozen SSOT as static tables (libc-only: no JSON parser), so
 * lookups never touch the filesystem. The catalog/target descriptors and their
 * layout maps are all stored in static read-only tables; an ArchTarget pointer
 * returned here is a borrow of that static storage and is valid for the program
 * lifetime (mirroring the Python @lru_cache singletons). The *only* arena use is
 * by the layout-map coordinate emitters, which create IR Values in the builder
 * passed at call time.
 *
 * Error model: unknown target lookups return NULL. Layout and ambiguous
 * catalog queries raise ckc::Error; public builder/lowering boundaries translate
 * it to status + message. Layout coordinate validation sets builder status.
 */
#ifndef ROCKE_ARCH_TARGET_H
#define ROCKE_ARCH_TARGET_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/dtypes.h"
#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================== layout map ============================== */

/* Machine-level MMA operand position. The stored contract is
 * src0/src1/src2 -> dst. */
typedef enum rocke_mma_role
{
    ROCKE_MMA_ROLE_SRC0 = 0, /* src0: coords (row, k) */
    ROCKE_MMA_ROLE_SRC1, /* src1: coords (k, col) */
    ROCKE_MMA_ROLE_SRC2, /* src2: coords (row, col) */
    ROCKE_MMA_ROLE_DST, /* dst: coords (row, col) */
    ROCKE_MMA_ROLE_SCALE_SRC0,
    ROCKE_MMA_ROLE_SCALE_SRC1
} rocke_mma_role_t;

/* The lane/slot -> tile-coordinate emitter. Given the builder, a runtime i32
 * lane Value and a compile-time slot index, it emits the index arithmetic for
 * the two coordinates and writes them to *out0 and *out1. This is the C analog of
 * the Python `_LaneCoordFn` closure (`(builder, lane, slot) -> (c0, c1)`); the
 * coordinate meaning depends on the role (see rocke_mma_role_t). On a failed
 * builder it is a no-op leaving *out0 and *out1 = NULL. */
typedef void (*rocke_lane_coord_fn)(rocke_ir_builder_t* b,
                                    rocke_value_t* lane,
                                    int slot,
                                    rocke_value_t** out0,
                                    rocke_value_t** out1);

/* Lane/slot -> tile-coordinate map for one MMA fragment role. Frozen / value
 * type; instances live in static storage. Mirrors LayoutMap. */
typedef struct rocke_layout_map
{
    rocke_mma_role_t role;
    int frag_len; /* fragment slots per lane for this role  */
    int wave_size; /* 64 (MFMA) / 32 (WMMA)                  */
    rocke_lane_coord_fn fn; /* NULL => "no verified map" (see below)  */
} rocke_layout_map_t;

/* Emit the index math for (lane, slot) and write the coordinate pair to
 * *out0 and *out1. Validates slot in [0, frag_len) (Python LayoutMap.coord's
 * ValueError); on out-of-range it sets the builder error (ROCKE_ERR_VALUE) and
 * writes NULLs. Returns true on success. Mirrors LayoutMap.coord. */
bool rocke_layout_map_coord(const rocke_layout_map_t* m,
                            rocke_ir_builder_t* b,
                            rocke_value_t* lane,
                            int slot,
                            rocke_value_t** out0,
                            rocke_value_t** out1);

/* ============================== MMA atom =============================== */

/* Shared K-group size. NONE is only the unscaled sentinel. */
typedef enum rocke_mma_scale_block_k
{
    ROCKE_MMA_SCALE_NONE = 0,
    ROCKE_MMA_SCALE_K16 = 16,
    ROCKE_MMA_SCALE_K32 = 32
} rocke_mma_scale_block_k_t;

/* How an emulated atom expands into physical matrix instructions. NONE is the
 * natively-encoded sentinel, so zero-init means "native". Mirrors
 * MmaEmulationRecipe. BF16X3 is three BF16 MMAs over a Dekker-style split of
 * each fp32 operand, threading one fp32 accumulator; the small*small cross term
 * is dropped as it is the same order as the split's own error. */
typedef enum rocke_mma_emulation_recipe
{
    ROCKE_MMA_EMULATION_NONE = 0,
    ROCKE_MMA_EMULATION_BF16X3 = 1
} rocke_mma_emulation_recipe_t;

/* Complete scale query: independent A/B types, shared K-group size.
 * {NULL, NULL, 0} selects unscaled atoms. */
typedef struct rocke_mma_scale_filter
{
    const char* a_scale_dtype;
    const char* b_scale_dtype;
    rocke_mma_scale_block_k_t scale_block_k;
} rocke_mma_scale_filter_t;

/* Metadata shared by one matrix src or dst. */
typedef struct rocke_mma_dst
{
    const char* dtype;
    int frag_len;
    const rocke_layout_map_t* layout; /* may be NULL */
} rocke_mma_dst_t;

/* A matrix source may have a distinct associated scale operand. NULL means
 * that the source is unscaled. Scales are not matrix fragments and therefore
 * are not flattened into the srcs[] array. */
typedef struct rocke_mma_src
{
    const char* dtype;
    int frag_len;
    const rocke_layout_map_t* layout; /* may be NULL */
    const char* scale_dtype; /* scale value format: e8m0/e4m3/e5m3; NULL if unscaled */
    rocke_mma_scale_block_k_t
        scale_block_size; /* source elements along K per scale: 16 or 32; 0 if unscaled */
    int scale_frag_len; /* logical scale elements per lane */
    const rocke_layout_map_t* scale_layout; /* may be NULL */
} rocke_mma_src_t;

/* A supported matrix-multiply-accumulate atom. Frozen, in static storage.
 * srcs[0..2] describe the multiplicands and accumulator input; dst describes
 * the independent result. Matrix dtypes are canonical catalog keys.
 * op_id is an opaque backend handle; lowering reads metadata, not its spelling.
 * Layout pointers are NULL when no verified lane map is registered. */
typedef struct rocke_mma_op
{
    const char* family;
    rocke_mma_src_t srcs[3];
    rocke_mma_dst_t dst;
    int m;
    int n;
    int k;
    const char* op_id;
    int wave_size;
    /* Expansion descriptor for an atom with no native encoding. Both fields are
     * NULL/NONE on a natively-encoded atom, which is every atom that predates
     * XF32; zero-init therefore gives the right answer for all of them.
     * emulation_physical_op_id names the instruction actually issued, and is the
     * SSOT for this row's frag lengths, wave size and layout maps: Python derives
     * them from it at catalog-build time, and because this static table has no
     * build step its rows restate them, pinned equal by
     * tests/core/test_mma_catalog_lookup.cpp (and test_xf32_catalog_rows.py on
     * the Python side). Test via
     * rocke_arch_mma_op_is_native. Appended ABI fields: consumers must rebuild. */
    rocke_mma_emulation_recipe_t emulation_recipe;
    const char* emulation_physical_op_id;
} rocke_mma_op_t;

/* MmaOp.shape -> (m, n, k) via out params. */
void rocke_mma_op_shape(const rocke_mma_op_t* op, int* m, int* n, int* k);

/* MmaOp.dst_dtype: the independent result dtype, op->dst.dtype.
 * A NULL op returns NULL. Static storage; do not free. */
const char* rocke_mma_op_dst_dtype(const rocke_mma_op_t* op);

/* Canonical physical-layout accessors. Each returns the verified map for the
 * machine operand position. Missing maps raise ckc::Error with ROCKE_ERR_NOTIMPL,
 * even with b=NULL; callers handle it at a C++ boundary as described below.
 * A NULL op returns NULL. Source indices outside [0, 3) raise ROCKE_ERR_VALUE. */
const rocke_layout_map_t*
    rocke_mma_op_src_layout(const rocke_mma_op_t* op, int index, rocke_ir_builder_t* b);
const rocke_layout_map_t* rocke_mma_op_dst_layout(const rocke_mma_op_t* op, rocke_ir_builder_t* b);

/* Mathematical-role compatibility accessors. A/B/C project src0/src1/src2;
 * results use the independent dst accessor. Missing maps raise ckc::Error with ROCKE_ERR_NOTIMPL, matching
 * Python's NotImplementedError. An enclosing public builder/lowering boundary
 * translates the exception to status + message; direct C++ callers must catch
 * it, even with b=NULL. A NULL op returns NULL. */
const rocke_layout_map_t* rocke_mma_op_a_layout(const rocke_mma_op_t* op, rocke_ir_builder_t* b);
const rocke_layout_map_t* rocke_mma_op_b_layout(const rocke_mma_op_t* op, rocke_ir_builder_t* b);
const rocke_layout_map_t* rocke_mma_op_c_layout(const rocke_mma_op_t* op, rocke_ir_builder_t* b);

const rocke_layout_map_t* rocke_mma_op_acc_layout(const rocke_mma_op_t* op, rocke_ir_builder_t* b);
const rocke_layout_map_t*
    rocke_mma_op_src_scale_layout(const rocke_mma_op_t* op, int index, rocke_ir_builder_t* b);
const rocke_layout_map_t* rocke_mma_op_a_scale_layout(const rocke_mma_op_t* op,
                                                      rocke_ir_builder_t* b);
const rocke_layout_map_t* rocke_mma_op_b_scale_layout(const rocke_mma_op_t* op,
                                                      rocke_ir_builder_t* b);

/* ====================== memory caps / resource limits ================== */

typedef struct rocke_memory_caps
{
    bool has_async_lds;
    /* Python defaults has_async_global_lds to has_async_lds when the JSON
     * omits it. */
    bool has_async_global_lds;
    bool has_ds_read_tr;
    bool has_tdm;
    int buffer_load_max_dwords;
    /* Widest per-lane DRAM->LDS DMA the buffer_load_lds family can do, in
     * dwords (0 where the arch has no such instruction). Distinct from
     * buffer_load_max_dwords, which is the *register* vector buffer-load
     * width: CDNA3 loads a full dwordx4 into VGPRs but only a dword into LDS.
     * Mirrors MemoryCapabilities.async_lds_max_dwords. */
    int async_lds_max_dwords;
    /* Feature flags; an arch sets one only after its feature passes a
     * functional run on a device. The lowerers admit the feature's operations
     * only on a target that sets it. */
    bool has_scalar_data_prefetch;
    bool has_global_prefetch;
    bool has_cluster_launch;
    bool has_multicast_load;
    /* Float add global atomics: scalar f32 global_atomic_add and the packed
     * <2 x bf16> / <2 x f16> global_atomic_pk_add. Gates the WMMA split-K wgrad
     * epilogue; MFMA targets do not consult it. Mirrors
     * MemoryCapabilities.has_global_float_atomic_add. */
    bool has_global_float_atomic_add;
} rocke_memory_caps_t;

typedef struct rocke_resource_limits
{
    int max_threads_per_block;
    int vgprs;
    int agprs;
    int sgprs;
} rocke_resource_limits_t;

/* ============================== MMA catalog ============================ */

/* The arch-selected set of MMA atoms. Mirrors MmaCatalog. The ops array is a
 * borrow of static storage owned by the ArchTarget; do not free. */
typedef struct rocke_mma_catalog
{
    const rocke_mma_op_t* ops; /* static array */
    int num_ops;
} rocke_mma_catalog_t;

/* MmaCatalog.ops accessor (count + pointer). */
const rocke_mma_op_t* rocke_mma_catalog_ops(const rocke_mma_catalog_t* cat, int* num_out);

/* Optional scale filter: NULL leaves scales unconstrained; {NULL, NULL, 0}
 * selects unscaled atoms. C callers supply the filter pointer explicitly.
 * Exact selection and largest-K ties raise a query error on ambiguity.
 * As with layout queries, C++ callers catch ckc::Error at their entry boundary.
 *
 * Optional result dtype (dst_dtype, after the scales): NULL means "equal to
 * c_dtype", not "any", so a query that names no result dtype only sees atoms
 * whose result is their accumulator. C callers pass it explicitly. */
#ifdef __cplusplus
#define ROCKE_MMA_DEFAULT_SCALES = nullptr
#define ROCKE_MMA_DEFAULT_DST = nullptr
#else
#define ROCKE_MMA_DEFAULT_SCALES
#define ROCKE_MMA_DEFAULT_DST
#endif

/* Indexed MmaCatalog.enumerate: filter atoms by family + the exact three src
 * dtypes and dst dtype. `src_dtypes` must contain three non-NULL entries.
 * In every indexed query, NULL dst_dtype defaults to src_dtypes[2]; an empty
 * string remains an explicit dtype filter and does not mean unspecified.
 * optional m/n. Writes up to `cap` matching op pointers into `out` and returns
 * the total number of matches (which may exceed `cap`). */
int rocke_mma_catalog_enumerate_indexed(const rocke_mma_catalog_t* cat,
                                        const char* family,
                                        const char* const src_dtypes[3],
                                        const char* dst_dtype,
                                        int m,
                                        int n,
                                        const rocke_mma_op_t** out,
                                        int cap,
                                        const rocke_mma_scale_filter_t* scales
                                            ROCKE_MMA_DEFAULT_SCALES);

/* Compatibility MmaCatalog.enumerate: filter atoms by family + A/B/C dtypes and
 * optional m/n. Writes up to `cap` matching op pointers into `out` and returns
 * the total number of matches (which may exceed `cap` -- the caller can size a
 * buffer with cap=0 to count first). Pass m<0 / n<0 to mean "any" (Python None).
 * `family` may be NULL => "mma". The dst dtype defaults to C. */
int rocke_mma_catalog_enumerate(const rocke_mma_catalog_t* cat,
                                const char* family,
                                const char* a_dtype,
                                const char* b_dtype,
                                const char* c_dtype,
                                int m,
                                int n,
                                const rocke_mma_op_t** out,
                                int cap,
                                const rocke_mma_scale_filter_t* scales ROCKE_MMA_DEFAULT_SCALES,
                                const char* dst_dtype ROCKE_MMA_DEFAULT_DST);

/* Indexed and compatibility MmaCatalog.has_shape variants. */
bool rocke_mma_catalog_has_shape_indexed(const rocke_mma_catalog_t* cat,
                                         const char* family,
                                         const char* const src_dtypes[3],
                                         const char* dst_dtype,
                                         int m,
                                         int n,
                                         int k,
                                         const rocke_mma_scale_filter_t* scales
                                             ROCKE_MMA_DEFAULT_SCALES);
bool rocke_mma_catalog_has_shape(const rocke_mma_catalog_t* cat,
                                 const char* family,
                                 const char* a_dtype,
                                 const char* b_dtype,
                                 const char* c_dtype,
                                 int m,
                                 int n,
                                 int k,
                                 const rocke_mma_scale_filter_t* scales ROCKE_MMA_DEFAULT_SCALES,
                                 const char* dst_dtype ROCKE_MMA_DEFAULT_DST);

/* Indexed and compatibility MmaCatalog.select_largest_k variants: matching
 * atom with largest k (k <= k_max if k_max >= 0; negative means Python None).
 * Returns NULL if none match. */
const rocke_mma_op_t* rocke_mma_catalog_select_largest_k_indexed(
    const rocke_mma_catalog_t* cat,
    const char* family,
    const char* const src_dtypes[3],
    const char* dst_dtype,
    int m,
    int n,
    int k_max,
    const rocke_mma_scale_filter_t* scales ROCKE_MMA_DEFAULT_SCALES);
const rocke_mma_op_t* rocke_mma_catalog_select_largest_k(
    const rocke_mma_catalog_t* cat,
    const char* family,
    const char* a_dtype,
    const char* b_dtype,
    const char* c_dtype,
    int m,
    int n,
    int k_max,
    const rocke_mma_scale_filter_t* scales ROCKE_MMA_DEFAULT_SCALES,
    const char* dst_dtype ROCKE_MMA_DEFAULT_DST);

/* MmaCatalog.by_op_id. Returns NULL if absent. */
const rocke_mma_op_t* rocke_mma_catalog_by_op_id(const rocke_mma_catalog_t* cat, const char* op_id);

/* Indexed and compatibility MmaCatalog.op_for_shape variants. */
const rocke_mma_op_t* rocke_mma_catalog_op_for_shape_indexed(const rocke_mma_catalog_t* cat,
                                                             const char* family,
                                                             const char* const src_dtypes[3],
                                                             const char* dst_dtype,
                                                             int m,
                                                             int n,
                                                             int k,
                                                             const rocke_mma_scale_filter_t* scales
                                                                 ROCKE_MMA_DEFAULT_SCALES);
const rocke_mma_op_t*
    rocke_mma_catalog_op_for_shape(const rocke_mma_catalog_t* cat,
                                   const char* family,
                                   const char* a_dtype,
                                   const char* b_dtype,
                                   const char* c_dtype,
                                   int m,
                                   int n,
                                   int k,
                                   const rocke_mma_scale_filter_t* scales ROCKE_MMA_DEFAULT_SCALES,
                                   const char* dst_dtype ROCKE_MMA_DEFAULT_DST);

#undef ROCKE_MMA_DEFAULT_SCALES

/* ===================== bare-op_id SSOT lookups ======================== */
/* These resolve a bare op_id string (no MmaOp / ArchTarget in hand) against the
 * arch SSOT, so the ir bucket can size a tile.mma result without duplicating
 * any atom metadata. They mirror the target.py module-level helpers that
 * rocke.core.ir.IRBuilder.mma consults. */

#undef ROCKE_MMA_DEFAULT_DST

/* dst fragment length for op_id -- the dst.frag_len projection of
 * target.py::_frag_info(op_id). An emulated atom's logical op_id resolves
 * through the physical atom it expands into
 * (rocke_arch_mma_op_id_physical_op_id). Returns 0 for an unknown atom,
 * matching the zero-length _FragInfo fallback. */
int rocke_arch_mma_dst_frag_len(const char* op_id);
/* Legacy C metadata projection: the accumulator input's fragment length. */
int rocke_arch_mma_c_frag_len(const char* op_id);

/* Canonical (normalised) result-dtype key, as produced by
 * rocke_normalize_dtype / the _DTYPE_ALIASES table. Compare an op_id's
 * result dtype against this instead of a raw string literal so the spelling
 * has a single definition site shared by producer (the normalise table) and
 * consumers (e.g. the integer-accumulator predicate in ir_tile). */
#define ROCKE_DTYPE_I32 "i32"

/* Normalised result dtype for op_id, aggregated across every arch's
 * catalog (mirrors target._op_id_dst_dtype()[op_id]). The dtype is invariant
 * across the arches that list an op_id, so the first catalog hit wins. Returns
 * NULL for an op_id absent from every catalog. The returned string is an
 * interned canonical key (e.g. ROCKE_DTYPE_I32 / "fp32"); do not free. */
const char* rocke_arch_mma_op_id_dst_dtype(const char* op_id);

/* Legacy C metadata projection: the accumulator input dtype, not the result. */
const char* rocke_arch_mma_op_id_c_dtype(const char* op_id);

/* True when the hardware encodes this atom directly, mirroring MmaOp.is_native.
 * A NULL op is reported native: callers that lost the row have no expansion to
 * perform. Prefer this over comparing emulation_recipe yourself. */
bool rocke_arch_mma_op_is_native(const rocke_mma_op_t* op);

/* The op_id of the instruction an emulated atom actually issues, mirroring
 * MmaOp.emulation.physical_op_id. Returns NULL for a native atom (and for a
 * NULL op), which is the same answer: nothing else to issue. Do not free. */
const char* rocke_arch_mma_op_physical_op_id(const rocke_mma_op_t* op);

/* The bare-op_id twin of rocke_arch_mma_op_physical_op_id, mirroring
 * target._op_id_physical_op_id()[op_id]: the first catalog row that emulates
 * op_id wins; natively-encoded rows contribute nothing. Returns NULL for an
 * op_id that no catalog emulates. Do not free. */
const char* rocke_arch_mma_op_id_physical_op_id(const char* op_id);

/* Operand fragment lengths of an emulated TF32 atom, mirroring
 * target._op_id_emulated_tf32_operands()[op_id]: the first catalog row that
 * emulates op_id with TF32 operands wins. Writes the A, B and accumulator
 * fragment lengths through the (optional) out params and returns true; returns
 * false, writing nothing, for every other op_id -- which is every ordinary atom,
 * so the verifier's hot path is one failed lookup. */
bool rocke_arch_mma_op_id_emulated_operands(const char* op_id, int* a_len, int* b_len, int* c_len);

/* Target-independent family projection. Unknown/NULL IDs return NULL;
 * conflicting families for one ID raise ROCKE_ERR_VALUE. */
const char* rocke_arch_mma_op_id_family(const char* op_id);

/* The catalog atom named op_id: the first hit in known-arch order (an op_id
 * names one atom, so every arch that lists it holds the same row). NULL when
 * no arch lists it. Mirrors target._mma_op_by_id. */
const rocke_mma_op_t* rocke_arch_mma_op_by_id(const char* op_id);

/* ============================== arch target =========================== */

/* Hardware-facts surface for one gfx target. Frozen; cheap to pass around.
 * Returned pointers are borrows of static storage (program-lifetime). Mirrors
 * ArchTarget. */
typedef struct rocke_arch_target
{
    const char* gfx;
    const char* family;
    const char* target_family;
    int wave_size;
    int lds_capacity_bytes;
    int vmcnt_bits;
    rocke_mma_catalog_t mma;
    rocke_memory_caps_t memory;
    rocke_resource_limits_t limits;
} rocke_arch_target_t;

/* ArchTarget.from_gfx: the canonical singleton descriptor for `gfx`. Returns
 * NULL for an unknown target (Python raises KeyError); the failure is pure data
 * lookup so no builder is involved. Mirrors ArchTarget.from_gfx / _build_target.
 */
const rocke_arch_target_t* rocke_arch_target_from_gfx(const char* gfx);

/* ArchTarget.isa_triple -> "amdgcn-amd-amdhsa--<gfx>". Writes into `out`
 * (>= out_cap bytes) and returns `out` (or NULL if out too small / NULL). */
const char* rocke_arch_isa_triple(const rocke_arch_target_t* t, char* out, size_t out_cap);

/* ArchTarget.fits_lds. */
bool rocke_arch_fits_lds(const rocke_arch_target_t* t, long bytes_in_use);

/* Indexed and compatibility ArchTarget.supports_dtype_combo variants. */
bool rocke_arch_supports_dtype_combo_indexed(const rocke_arch_target_t* t,
                                             const char* const src_dtypes[3],
                                             const char* dst_dtype,
                                             const char* family);
bool rocke_arch_supports_dtype_combo(
    const rocke_arch_target_t* t, const char* a, const char* b, const char* c, const char* family);

/* ArchTarget.max_vector_load_dwords (gated by the buffer-load path today, so the
 * dtype argument is accepted for parity but ignored). */
int rocke_arch_max_vector_load_dwords(const rocke_arch_target_t* t, const char* dtype);

/* ArchTarget.async_lds_max_dwords property: the widest per-lane DRAM->LDS DMA
 * this arch can do, in dwords (0 = no buffer_load_lds at all). */
int rocke_arch_async_lds_max_dwords(const rocke_arch_target_t* t);

/* Python: LDS_DMA_ENCODED_DWORDS. The per-lane widths, in dwords, that the
 * buffer_load ... lds encoding has (4, 12 and 16 bytes; no 2-dword form). */
#define ROCKE_LDS_DMA_ENCODED_DWORDS_N 3
extern const int rocke_lds_dma_encoded_dwords[ROCKE_LDS_DMA_ENCODED_DWORDS_N];

/* ArchTarget.async_lds_dwords property: the encoded widths up to
 * async_lds_max_dwords, ascending; none where the arch has no
 * buffer_load ... lds. Writes them to out (room for
 * ROCKE_LDS_DMA_ENCODED_DWORDS_N) and returns how many. */
int rocke_arch_async_lds_dwords(const rocke_arch_target_t* t,
                                int out[ROCKE_LDS_DMA_ENCODED_DWORDS_N]);

/* ArchTarget.max_threads_per_block property. */
int rocke_arch_max_threads_per_block(const rocke_arch_target_t* t);

/* ArchTarget.has_dpp_row_xmask property: DPP row_xmask (XOR with any mask
 * 1..15 inside a 16-lane row) exists, i.e. a gfx10+ family (gfx11_rdna,
 * gfx12_rdna, gfx12_cdna). False for the gfx9 CDNA families and NULL. */
bool rocke_arch_has_dpp_row_xmask(const rocke_arch_target_t* t);

/* ============================== module fns ============================ */

/* known_arches(): a sorted, NULL-terminated array of gfx tokens. Static
 * storage; do not free. If `count` is non-NULL it receives the element count
 * (excluding the terminating NULL). */
const char* const* rocke_known_arches(int* count);

/* The generic target whose facts the arch_specs.json row of `gfx` takes
 * ("facts_of"), or NULL when that row holds facts of its own or `gfx` has no row.
 * Static storage. A table keyed by target resolves a name it has no entry for
 * through this generic, as Python's listed_arch_for(gfx, table) does, so a
 * generic's members need no entries of their own. */
const char* rocke_arch_facts_of(const char* gfx);

/* Python repr() of the list of known arches `keep` accepts, in
 * rocke_known_arches order: "['gfx908', 'gfx90a']". A NULL `keep` keeps every
 * known arch. Writes as much as fits in out_cap bytes, NUL-terminated (NULL out
 * or zero out_cap writes nothing), and returns the length of the whole text, as
 * snprintf does, so a result >= out_cap means the text was cut. */
size_t rocke_known_arch_list_repr(char* out, size_t out_cap, bool (*keep)(const char* gfx));

/* Write str(KeyError) of ArchTarget.from_gfx's miss for `gfx` into out:
 *   "unknown gfx target '<gfx>'; known: ['gfx...', ...]. Add a row to arch_specs.json."
 * wrapped in double quotes, exactly as Python's is_valid_spec(...) reports
 * `return False, str(e)`. Truncates to out_cap; NULL/zero out is a no-op. */
void rocke_set_unknown_arch_reason(char* out, size_t out_cap, const char* gfx);

/* A buffer size (bytes, with the NUL) that holds rocke_set_unknown_arch_reason's
 * whole text for `gfx` (NULL is "None"): size the buffer with it, never with a
 * fixed number, so the text is not cut. The text is Python's exact str(KeyError):
 * CPython's repr escaping, non-printable Unicode included. */
size_t rocke_unknown_arch_reason_cap(const char* gfx);

/* Target identity helpers mirror rocke.core.arch.target. They do not validate
 * compiler support or query a GPU. Inputs and output buffers must not overlap.
 * Each writes at most out_cap - 1 bytes plus a NUL and returns out; a small
 * buffer receives a truncated result (the existing arch_from_isa convention).
 * NULL input/output or zero capacity returns NULL without writing. */

/* Extract from the last "gfx", preserving profile and feature suffixes.
 * If there is no "gfx", copy the input unchanged. Does not validate; see
 * rocke_parse_target_id. */
const char* rocke_target_id_from_isa(const char* isa, char* out, size_t out_cap);

/* parse_target_id(value): the target ID of an AMDHSA ISA name or a bare target
 * ID, refusing any other form. All of value must be an optional
 * "amdgcn-amd-amdhsa--" or "amdgcn-amd-amdhsa-unknown-" prefix, whose "amdgcn"
 * newer compilers write as "amdgpu" and the processor's version ("amdgpu9.42",
 * "amdgpu9.0a", "amdgpu11"; the version is not checked against the processor),
 * a processor (gfx942, gfx11-generic, gfx9-4-generic), then zero or more
 * ":feature+" or ":feature-" suffixes. On success writes the target ID without
 * the prefix (amdgcn-amd-amdhsa-unknown-gfx942:xnack- and
 * amdgpu9.42-amd-amdhsa-unknown-gfx942:xnack- give gfx942:xnack-) and returns out.
 * err is not written on success. On refusal returns NULL, leaves out untouched
 * and writes the text of Python's ValueError into err (truncated to err_cap;
 * NULL err or zero err_cap writes nothing). NULL value/out or zero out_cap
 * returns NULL without writing. */
const char*
    rocke_parse_target_id(const char* value, char* out, size_t out_cap, char* err, size_t err_cap);

/* Processor of a target ID, without profile or feature suffixes:
 * gfx942:sramecc+:xnack- gives gfx942, gfx1250-strict gives gfx1250, catalog
 * names such as gfx11-generic stay whole and a member of a generic target stays
 * itself (gfx1100 stays gfx1100; rocke_generic_arch_from_target_id gives its
 * generic). Any other name is cut to its leading gfx token of lower-case
 * letters and digits; a name that does not start with gfx is copied up to its
 * first ':'. Does not validate. */
const char* rocke_processor_from_target_id(const char* target_id, char* out, size_t out_cap);

/* Remove features and profiles for catalog lookup, preserving catalog names
 * such as gfx11-generic and gfx1100. gfx1250-strict and gfx942:xnack- become
 * gfx1250/gfx942. A generic-target member without its own row would use the
 * generic row; every catalogued generic's members have rows of their own. */
const char* rocke_base_arch_from_target_id(const char* target_id, char* out, size_t out_cap);

/* Remove profiles but preserve compiler features: gfx1250-strict:xnack-
 * becomes gfx1250:xnack-. */
const char* rocke_compiler_target_from_target_id(const char* target_id, char* out, size_t out_cap);

/* The compiler target to pass to the llvm_flavor compiler for target_id: the
 * rocke_compiler_target_from_target_id name, whose processor is then checked
 * against what that compiler was measured to accept. Accepted or never
 * measured, it stays; not accepted but its row points at a generic target the
 * compiler accepts, that generic replaces it and message (when non-NULL) says
 * so; otherwise NULL is returned and message holds the error. message is empty
 * when the processor stays.
 * The C++ engine has no compile path yet, so nothing in it calls this: it
 * exists for API parity with Python's compiler_target_for_flavor, which the
 * Python compile helpers use. */
const char* rocke_compiler_target_for_flavor(const char* target_id,
                                             const char* llvm_flavor,
                                             char* out,
                                             size_t out_cap,
                                             char* message,
                                             size_t message_cap);

/* Catalogued LLVM generic processor whose code objects load on target_id:
 * gfx1100 and gfx1151:xnack- become gfx11-generic; a generic name maps to
 * itself. Returns NULL (out untouched) when no generic target covers it. */
const char* rocke_generic_arch_from_target_id(const char* target_id, char* out, size_t out_cap);

/* Extract the target ID from an ISA name, then derive its base architecture. */
const char* rocke_arch_from_isa(const char* isa, char* out, size_t out_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_ARCH_TARGET_H */
