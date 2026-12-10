/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_gfx950_kda_chunkwise.h -- first draft by tr/abi.py from
 * library/kernels/gfx950/kda_chunkwise.py (sha256 7e67356b9035);
 * hand-maintained from here.
 *
 * Rules: designs/generated_abi.md of the translator. Lists a function
 * returns are owned by the caller (free with free(); a list of strings:
 * free each string, then the list); errors of entries
 * that take the builder are recorded on it (false / NULL / -1), the
 * others fill reason.
 */
#ifndef ROCKE_INSTANCE_GFX950_KDA_CHUNKWISE_H
#define ROCKE_INSTANCE_GFX950_KDA_CHUNKWISE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rocke/helper_rocke.helpers.atoms.h"
#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif
#define ROCKE_GFX950_KDA_EXP2_CLAMP 126.0

#define ROCKE_GFX950_KDA_KDA_CHUNK_SIZES_N 2
extern const int ROCKE_GFX950_KDA_KDA_CHUNK_SIZES[ROCKE_GFX950_KDA_KDA_CHUNK_SIZES_N];

#define ROCKE_GFX950_KDA_KDA_DTYPES_N 1
extern const char* const ROCKE_GFX950_KDA_KDA_DTYPES[ROCKE_GFX950_KDA_KDA_DTYPES_N];

#define ROCKE_GFX950_KDA_LOG2E 1.4426950408889634

typedef struct rocke_gfx950_kda_chunk_fused_spec rocke_gfx950_kda_chunk_fused_spec_t;
typedef struct rocke_gfx950_kda_chunk_prep_spec rocke_gfx950_kda_chunk_prep_spec_t;
typedef struct rocke_gfx950_kda_chunk_scan_spec rocke_gfx950_kda_chunk_scan_spec_t;
typedef struct rocke_gfx950_kda_tile_spec rocke_gfx950_kda_tile_spec_t;

/* py: KdaTileSpec */
typedef struct rocke_gfx950_kda_tile_spec
{
    int chunk;
    int block_size;
    int pad_dk;
    int pad_c;
    int pad_cb;
    int tile_atom_m;
    int solve_block;
    int scan_atom_m;
    int waves_per_eu;
} rocke_gfx950_kda_tile_spec_t;

/* py: KdaChunkFusedSpec */
typedef struct rocke_gfx950_kda_chunk_fused_spec
{
    int head_k;
    int head_v;
    const char* dtype;
    rocke_gfx950_kda_tile_spec_t tile;
    bool has_initial_state;
    bool store_final_state;
    bool prefetch_inputs;
    bool overlay_lds;
    const char* name;
} rocke_gfx950_kda_chunk_fused_spec_t;

/* py: KdaChunkPrepSpec */
typedef struct rocke_gfx950_kda_chunk_prep_spec
{
    int head_k;
    int head_v;
    const char* dtype;
    rocke_gfx950_kda_tile_spec_t tile;
    const char* name;
    bool raw_inputs;
    bool fuse_qk_l2norm;
    bool fuse_gate;
    bool fuse_beta_sigmoid;
    bool has_dt_bias;
    double lower_bound;
    const char* gate_kind;
    int kv_group;
} rocke_gfx950_kda_chunk_prep_spec_t;

/* py: KdaChunkScanSpec */
typedef struct rocke_gfx950_kda_chunk_scan_spec
{
    int head_k;
    int head_v;
    const char* dtype;
    rocke_gfx950_kda_tile_spec_t tile;
    bool has_initial_state;
    bool store_final_state;
    int min_occupancy;
    int value_splits;
    bool token_major_io;
    const char* name;
} rocke_gfx950_kda_chunk_scan_spec_t;

/* py: KdaChunkFusedSpec.prep. The per-chunk tile builder whose emission this kernel reuses. */
rocke_gfx950_kda_chunk_prep_spec_t
    rocke_gfx950_kda_chunk_fused_spec_prep(const rocke_gfx950_kda_chunk_fused_spec_t* self);

/* py: KdaChunkFusedSpec.atom */
const rocke_mfma_atom_t*
    rocke_gfx950_kda_chunk_fused_spec_atom(const rocke_gfx950_kda_chunk_fused_spec_t* self);

/* py: KdaChunkFusedSpec.scan_atom. The atom the state scan runs on; see ``KdaTileSpec.scan_atom_m``. */
const rocke_mfma_atom_t*
    rocke_gfx950_kda_chunk_fused_spec_scan_atom(const rocke_gfx950_kda_chunk_fused_spec_t* self);

/* py: KdaChunkFusedSpec.state_tiles. Atom tiles per wave across the state's ``DK`` extent. */
int rocke_gfx950_kda_chunk_fused_spec_state_tiles(const rocke_gfx950_kda_chunk_fused_spec_t* self);

/* py: KdaChunkFusedSpec.lds_bytes. Exact fused allocation for the selected LDS schedule. */
int rocke_gfx950_kda_chunk_fused_spec_lds_bytes(const rocke_gfx950_kda_chunk_fused_spec_t* self,
                                                char* reason,
                                                size_t reason_cap);

/* py: KdaChunkFusedSpec.kernel_name */
rocke_status_t rocke_gfx950_kda_chunk_fused_spec_kernel_name(
    const rocke_gfx950_kda_chunk_fused_spec_t* self, char* out, size_t out_cap);

/* py: KdaChunkFusedSpec<default>. Python's field defaults. */
rocke_gfx950_kda_chunk_fused_spec_t rocke_gfx950_kda_chunk_fused_spec_default(void);

/* py: KdaChunkPrepSpec.atom. The bf16 atom used by the tile phase's C x C products. */
const rocke_mfma_atom_t*
    rocke_gfx950_kda_chunk_prep_spec_atom(const rocke_gfx950_kda_chunk_prep_spec_t* self);

/* py: KdaChunkPrepSpec.k_steps */
int rocke_gfx950_kda_chunk_prep_spec_k_steps(const rocke_gfx950_kda_chunk_prep_spec_t* self);

/* py: KdaChunkPrepSpec.lds_bytes */
int rocke_gfx950_kda_chunk_prep_spec_lds_bytes(const rocke_gfx950_kda_chunk_prep_spec_t* self);

/* py: KdaChunkPrepSpec.kernel_name */
rocke_status_t rocke_gfx950_kda_chunk_prep_spec_kernel_name(
    const rocke_gfx950_kda_chunk_prep_spec_t* self, char* out, size_t out_cap);

/* py: KdaChunkPrepSpec<default>. Python's field defaults. */
rocke_gfx950_kda_chunk_prep_spec_t rocke_gfx950_kda_chunk_prep_spec_default(void);

/* py: KdaChunkScanSpec.prep. The tile builder whose output this scan stages. */
rocke_gfx950_kda_chunk_prep_spec_t
    rocke_gfx950_kda_chunk_scan_spec_prep(const rocke_gfx950_kda_chunk_scan_spec_t* self);

/* py: KdaChunkScanSpec.atom */
const rocke_mfma_atom_t*
    rocke_gfx950_kda_chunk_scan_spec_atom(const rocke_gfx950_kda_chunk_scan_spec_t* self);

/* py: KdaChunkScanSpec.scan_atom. The atom the state scan runs on; see ``KdaTileSpec.scan_atom_m``. */
const rocke_mfma_atom_t*
    rocke_gfx950_kda_chunk_scan_spec_scan_atom(const rocke_gfx950_kda_chunk_scan_spec_t* self);

/* py: KdaChunkScanSpec.state_tiles. Atom tiles per wave across the state's ``DK`` extent. */
int rocke_gfx950_kda_chunk_scan_spec_state_tiles(const rocke_gfx950_kda_chunk_scan_spec_t* self);

/* py: KdaChunkScanSpec.lds_bytes. The six staged tiles plus the state mirror and ``V~``. */
int rocke_gfx950_kda_chunk_scan_spec_lds_bytes(const rocke_gfx950_kda_chunk_scan_spec_t* self);

/* py: KdaChunkScanSpec.kernel_name */
rocke_status_t rocke_gfx950_kda_chunk_scan_spec_kernel_name(
    const rocke_gfx950_kda_chunk_scan_spec_t* self, char* out, size_t out_cap);

/* py: KdaChunkScanSpec<default>. Python's field defaults. */
rocke_gfx950_kda_chunk_scan_spec_t rocke_gfx950_kda_chunk_scan_spec_default(void);

/* py: KdaTileSpec.wave_size */
int rocke_gfx950_kda_tile_spec_wave_size(const rocke_gfx950_kda_tile_spec_t* self);

/* py: KdaTileSpec.num_waves */
int rocke_gfx950_kda_tile_spec_num_waves(const rocke_gfx950_kda_tile_spec_t* self);

/* py: KdaTileSpec.name_parts */
bool rocke_gfx950_kda_tile_spec_name_parts(const rocke_gfx950_kda_tile_spec_t* self,
                                           const char*** out,
                                           int* n_out);

/* py: KdaTileSpec<default>. Python's field defaults. */
rocke_gfx950_kda_tile_spec_t rocke_gfx950_kda_tile_spec_default(void);

/* py: build_kda_chunk_fused. Build the IR for the fused chunkwise KDA forward. */
rocke_kernel_def_t* rocke_build_gfx950_kda_chunk_fused_new(
    rocke_ir_builder_t* b, const rocke_gfx950_kda_chunk_fused_spec_t* spec, const char* arch);

/* py: build_kda_chunk_prep. Build the IR for the per-chunk tile builder. */
rocke_kernel_def_t* rocke_build_gfx950_kda_chunk_prep_new(
    rocke_ir_builder_t* b, const rocke_gfx950_kda_chunk_prep_spec_t* spec, const char* arch);

/* py: build_kda_chunk_scan. Serial state scan over per-chunk tiles already materialized in HBM. */
rocke_kernel_def_t* rocke_build_gfx950_kda_chunk_scan_new(
    rocke_ir_builder_t* b, const rocke_gfx950_kda_chunk_scan_spec_t* spec, const char* arch);

/* py: is_valid_fused_spec. Return ``(ok, reason)`` for a fused spec on ``arch``. */
bool rocke_gfx950_kda_is_valid_fused_spec(const rocke_gfx950_kda_chunk_fused_spec_t* spec,
                                          const char* arch,
                                          char* reason,
                                          size_t reason_cap);

/* py: is_valid_scan_spec. Return ``(ok, reason)`` for a standalone scan spec on ``arch``. */
bool rocke_gfx950_kda_is_valid_scan_spec(const rocke_gfx950_kda_chunk_scan_spec_t* spec,
                                         const char* arch,
                                         char* reason,
                                         size_t reason_cap);

/* py: is_valid_spec. Return ``(ok, reason)`` for a prep spec on ``arch``. */
bool rocke_gfx950_kda_is_valid_spec(const rocke_gfx950_kda_chunk_prep_spec_t* spec,
                                    const char* arch,
                                    char* reason,
                                    size_t reason_cap);

/* py: kda_chunk_fused_grid. One workgroup per (batch, head). */
bool rocke_gfx950_kda_kda_chunk_fused_grid(const rocke_gfx950_kda_chunk_fused_spec_t* spec,
                                           int bh,
                                           int* out);

/* py: kda_chunk_prep_grid. One workgroup per chunk. ``num_tiles = BH * NC``. */
bool rocke_gfx950_kda_kda_chunk_prep_grid(const rocke_gfx950_kda_chunk_prep_spec_t* spec,
                                          int num_tiles,
                                          int* out);

/* py: kda_chunk_scan_grid. One workgroup per (batch, head), times ``value_splits`` v bands. */
bool rocke_gfx950_kda_kda_chunk_scan_grid(const rocke_gfx950_kda_chunk_scan_spec_t* spec,
                                          int bh,
                                          int* out);
#ifdef __cplusplus
}
#endif
#endif /* ROCKE_INSTANCE_GFX950_KDA_CHUNKWISE_H */
