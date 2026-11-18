/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_gemm_universal.h -- C99 port of the universal GEMM kernel
 * instance builder rocke/instances/common/gemm_universal.py.
 *
 * This is the DSL-side counterpart of CK's
 * dispatcher/codegen/unified_gemm_codegen.py: given the exact same config
 * schema CK's dispatcher enumerates, build a CK DSL IR (rocke_kernel_def_t)
 * that lowers to AMDGPU LLVM IR.
 *
 *   Python (gemm_universal.py)            C99 (this header)
 *   -----------------------------------   --------------------------------------
 *   class TileSpec                        rocke_gemm_tile_spec_t
 *   class TraitSpec                       rocke_gemm_trait_spec_t
 *   class DataSpec                        rocke_gemm_data_spec_t
 *   class UniversalGemmSpec               rocke_gemm_universal_spec_t
 *   is_valid_spec(spec, arch)             rocke_gemm_universal_is_valid_spec(...)
 *   build_universal_gemm(spec, arch)      rocke_build_universal_gemm(...)
 *   (+ convenience: build -> lower .ll)   rocke_gemm_universal_lower_to_llvm(...)
 *
 * SPEC AS AN EXPLICIT C STRUCT. The Python dataclasses are frozen value types
 * with defaults + a __post_init__ that derives block_size. In C the caller
 * fills a rocke_gemm_universal_spec_t. rocke_gemm_universal_spec_default() returns
 * a struct with every field set to the Python dataclass default; the caller
 * then overrides the fields it cares about (name + tile geometry are required)
 * and calls rocke_gemm_universal_spec_finalize() which runs the
 * WarpTileBlockSizeMixin._init_block_size() derivation (block_size==0 =>
 * warp_m*warp_n*warp_k*wave_size).
 *
 * Error model mirrors the rest of the C port: build/lower routes errors through
 * the sticky-error IRBuilder (rocke_b_*); the validity gate returns a bool + a
 * reason string; the convenience lower returns a rocke_status_t.
 */
#ifndef ROCKE_INSTANCE_GEMM_UNIVERSAL_H
#define ROCKE_INSTANCE_GEMM_UNIVERSAL_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ TileSpec *
 *
 * Mirror of Python TileSpec. The three computed @property values
 * (mfmas_per_warp_m, mfmas_per_warp_n, k_atoms_per_tile_k) are NOT stored;
 * they are recomputed by the accessor helpers below (matching the Python
 * properties, including the divisibility ValueError -> -1 / builder error). */
typedef struct rocke_gemm_tile_spec
{
    int tile_m;
    int tile_n;
    int tile_k;
    int warp_m;
    int warp_n;
    int warp_k; /* default 1  */
    int warp_tile_m; /* default 32 */
    int warp_tile_n; /* default 32 */
    int warp_tile_k; /* default 16 */
} rocke_gemm_tile_spec_t;

/* TileSpec.mfmas_per_warp_m / _n / k_atoms_per_tile_k. Return -1 on the Python
 * divisibility ValueError (caller treats as invalid). */
int rocke_gemm_tile_mfmas_per_warp_m(const rocke_gemm_tile_spec_t* t);
int rocke_gemm_tile_mfmas_per_warp_n(const rocke_gemm_tile_spec_t* t);
int rocke_gemm_tile_k_atoms_per_tile_k(const rocke_gemm_tile_spec_t* t);

/* ----------------------------------------------------------------- TraitSpec *
 *
 * pipeline / scheduler / epilogue are the Python Literal strings:
 *   pipeline  : "mem" | "compv3" | "compv4" | "wsp3"
 *   scheduler : "intrawave" | "interwave"
 *   epilogue  : "default" | "cshuffle"
 * Stored as const char* (string literals); compared by strcmp like Python. */
typedef struct rocke_gemm_trait_spec
{
    const char* pipeline; /* default "compv4"    */
    const char* scheduler; /* default "intrawave" */
    const char* epilogue; /* default "cshuffle"  */
    bool pad_m;
    bool pad_n;
    bool pad_k;
    bool persistent;
    bool chiplet_swizzle;
    int chiplet_wgm; /* default 8  */
    int chiplet_num_xcds; /* default 8  */
    int chiplet_chunk_size; /* default 64 */
    /* Python waves_per_eu: Optional[int]. waves_per_eu_set==false => None. */
    bool waves_per_eu_set;
    int waves_per_eu;
    bool preshuffle_b;
    bool direct_to_lds;
    int dtl_cache_a; /* default 0 (CACHE_ALL)    */
    int dtl_cache_b; /* default 2 (CACHE_STREAM) */
    bool dtl_prefetch;
    bool active_tile_skip;
    int lds_k_pad; /* default 0 */
    /* TDM (Tensor Data Mover): replace per-lane coalesced stores with a single
     * tensor_load_to_lds descriptor per operand. gfx1250 only; mutually
     * exclusive with direct_to_lds. Python TraitSpec.tdm / TraitSpec.tdm_depth. */
    bool tdm; /* default false */
    int tdm_depth; /* buffer count; 1 = unpipelined, >=2 = ring; default 1 */
    bool lds_swizzle;
    /* compv4/compv3 schedule-hint policy. Python: Optional[bool] = None.
     * emit_sched_hints_set==false mirrors Python None (arch-resolved: hints
     * OFF on gfx950, ON elsewhere). When set, emit_sched_hints forces the
     * choice. Gates the per-cluster s_setprio/sched_barrier fences AND the
     * two-stage sched_group_barrier HotLoop interleave. */
    bool emit_sched_hints_set; /* false => Python None (arch-resolved) */
    bool emit_sched_hints;
    /* Split-K over the production universal body. When > 1, the kernel takes a
     * third grid dim block_id_z in [0, split_k) selecting a K-slice
     * [z*ks, (z+1)*ks) (ks = K // split_k) for the CTA's K-loop, replaces the
     * C output param with an f32 workspace Cf32[M, N], and the epilogue
     * atomic-adds each warp's f32 accumulator into it. split_k == 1 (default)
     * keeps the canonical single-K-pass body byte-identical.
     *
     * On pipeline "direct_a" it is instead the count of groups of warp_m waves
     * in one block (block_size is all of them): each computes the same output
     * tile over its own part of K and they sum their accumulators through
     * LDS. The grid and the arguments stay those of the unsplit kernel. */
    int split_k; /* default 1 */
    /* cshuffle epilogue LDS aliasing. False (default): the smem-pool packer
     * aliases the cshuffle C tile onto the A/B staging bytes (pool = max(ab,c))
     * with a step-0 reuse barrier. True: C gets its own LDS bytes (pool = ab+c)
     * and the barrier is elided -> lower small-tile latency, more LDS. Only
     * affects the cshuffle epilogue; False keeps byte-identical output. */
    bool cshuffle_no_alias; /* default false */
    /* Element width, in bytes, fed to the global A/B load-vector picker, which
     * caps the vector at 16/elem_bytes (the 4-dword buffer_load limit). Unset
     * (Python None) resolves it from data.dtype_a, so each operand type gets
     * the full 16 bytes. An explicit value overrides that; 2 reproduces the
     * older emission that capped 1-byte operands at an 8-byte load. No effect
     * on f16/bf16, which resolve to 2 either way. */
    bool ab_load_elem_bytes_set; /* false => Python None (dtype-resolved) */
    int ab_load_elem_bytes;
    /* Split the per-K-tile workgroup barrier of the TDM K-loop (depth-2
     * ping-pong or depth >= 3 ring) into a signal, raised once the wave's last
     * fragment reads of the tile have drained, and a wait at the top of the
     * next iteration. WMMA `mem` pipeline with tdm and tdm_depth >= 2 only.
     * Python TraitSpec.split_barrier. */
    bool split_barrier; /* default false */
    /* Waves 2p / 2p+1 issue the TDM fills of LDS half p instead of always
     * waves 0 / 1. tdm with tdm_depth == 2 and >= 4 waves only.
     * Python TraitSpec.tdm_alternate_issuers. */
    bool tdm_alternate_issuers; /* default false */
    /* Refill each LDS half as soon as every wave has read it: two K-tiles per
     * iteration with static parity. Needs split_barrier and
     * tdm_alternate_issuers. Python TraitSpec.tdm_early_refill. */
    bool tdm_early_refill; /* default false */
    /* In the compv4 double-buffered K loop, issue the next tile's global
     * loads, run the WMMAs, then store the tile to LDS, so the loads stay in
     * flight across the WMMAs. WMMA path with the double buffer only.
     * Python TraitSpec.lds_store_after_mma. */
    bool lds_store_after_mma; /* default false */
    /* GROUP_M raster: launch workgroups in groups of group_m M-tiles (the
     * super-tile walk without the XCD remap). 0 keeps the row-major order.
     * WMMA path only; exclusive with chiplet_swizzle. Python TraitSpec.group_m. */
    int group_m; /* default 0 */
    /* Per-workgroup K stagger in the compv4 double-buffered loop: workgroup w
     * starts at K tile (w mod k_stagger) * k_stagger_step and wraps at K.
     * 0 starts every workgroup at K tile 0. Needs the double buffer on the
     * WMMA path, split_k == 1 and no pad_k. Python TraitSpec.k_stagger /
     * k_stagger_step. */
    int k_stagger; /* default 0 */
    int k_stagger_step; /* default 1 */
    /* Permit one resident workgroup for the gfx1201 WMMA compv4 double
     * buffer. False retains the two-workgroup LDS budget. */
    bool lds_db_allow_1wg; /* default false */
    /* Prepared read paths: legacy preserves existing emission; auto selects
     * bounded buffer reads or full-width global reads once per workgroup;
     * global64 forces the full-width path. Python TraitSpec.global_addressing. */
    const char* global_addressing; /* default "legacy" */
    /* direct_a only: the kernel takes the A and B row strides, in elements,
     * as two more arguments (lda, ldb) after K. Python TraitSpec.row_strides. */
    bool row_strides; /* default false */
} rocke_gemm_trait_spec_t;

/* ------------------------------------------------------------------ DataSpec */
typedef struct rocke_gemm_data_spec
{
    const char* dtype_a; /* default "fp16" */
    const char* dtype_b; /* default "fp16" */
    const char* dtype_c; /* default "fp16" */
    const char* dtype_acc; /* default "fp32" */
    const char* layout; /* default "RCR"  */
} rocke_gemm_data_spec_t;

/* -------------------------------------------------------- UniversalGemmSpec *
 *
 * Which runtime K it accepts: dsl_docs/instances/gemm.md (Validation). */
typedef struct rocke_gemm_universal_spec
{
    const char* name;
    rocke_gemm_tile_spec_t tile;
    rocke_gemm_trait_spec_t trait;
    rocke_gemm_data_spec_t data;
    int wave_size; /* default 64 */
    int block_size; /* default 0 => derived at finalize() */
    bool batched;
    /* object.__setattr__(spec, "_fused_epilogue", ep) side-channel. NULL =>
     * matmul-only (Python getattr(spec, "_fused_epilogue", None) -> None). The
     * pointed-to object is a rocke_fused_epilogue_t (stock) or, when
     * _fused_epilogue_is_mde is set, a rocke_multi_d_epilogue_t whose first member
     * is that base (so the base methods view it unchanged; only apply_vec
     * dispatches to the _MultiDEpilogue override). Set via
     * rocke_gemm_universal_spec_set_fused_epilogue. */
    void* _fused_epilogue;
    bool _fused_epilogue_is_mde;
} rocke_gemm_universal_spec_t;

/* Default-constructed spec (every field == Python dataclass default). The
 * caller must still set `name` and the required `tile` geometry. */
rocke_gemm_universal_spec_t rocke_gemm_universal_spec_default(void);

/* WarpTileBlockSizeMixin._init_block_size(): when block_size==0, derive it as
 * warp_m*warp_n*warp_k*wave_size. Idempotent. Call after filling the spec. */
void rocke_gemm_universal_spec_finalize(rocke_gemm_universal_spec_t* spec);

/* UniversalGemmSpec.kernel_name() -> NUL-terminated into out (capacity out_cap).
 * Returns ROCKE_OK or ROCKE_ERR_VALUE (buffer too small). */
rocke_status_t rocke_gemm_universal_kernel_name(const rocke_gemm_universal_spec_t* spec,
                                                char* out,
                                                size_t out_cap);

/* is_valid_spec(spec, arch) -> (ok, reason). `arch` NULL => "gfx950". On a
 * reject, `reason` (if non-NULL, capacity reason_cap) receives the structured
 * message; returns false. On accept returns true and writes "ok". */
bool rocke_gemm_universal_is_valid_spec(const rocke_gemm_universal_spec_t* spec,
                                        const char* arch,
                                        char* reason,
                                        size_t reason_cap);

/* build_universal_gemm(spec, arch). Builds the IR into the supplied (already
 * rocke_ir_builder_init'd) builder `b`, exactly as the Python build does, and
 * returns the kernel (b->kernel) on success or NULL with b's sticky error set.
 * `arch` NULL => "gfx950". The kernel name is set by the builder init; this
 * routine does NOT re-init the builder (so the caller controls its lifetime).
 *
 * NOTE: like the Python, this expects the builder to have been created with the
 * spec's kernel_name(). Use rocke_build_universal_gemm_new() for the
 * init-from-spec convenience. */
rocke_kernel_def_t* rocke_build_universal_gemm(rocke_ir_builder_t* b,
                                               const rocke_gemm_universal_spec_t* spec,
                                               const char* arch);

/* Convenience: init `b` with spec.kernel_name(), then build. The caller owns
 * `b` and frees it with rocke_ir_builder_free(). Returns the kernel or NULL. */
rocke_kernel_def_t* rocke_build_universal_gemm_new(rocke_ir_builder_t* b,
                                                   const rocke_gemm_universal_spec_t* spec,
                                                   const char* arch);

/* Convenience: given a spec, init a builder, build, and lower to LLVM .ll text.
 * `arch` NULL => "gfx950". On ROCKE_OK *out_ll receives a malloc'd NUL-terminated
 * string the caller frees with free(); on failure it is left NULL and (if
 * err!=NULL, capacity err_cap) a diagnostic is written. Internally owns and
 * frees its IRBuilder. */
rocke_status_t rocke_gemm_universal_lower_to_llvm(const rocke_gemm_universal_spec_t* spec,
                                                  const char* arch,
                                                  rocke_llvm_flavor_t flavor,
                                                  char** out_ll,
                                                  char* err,
                                                  size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_GEMM_UNIVERSAL_H */
