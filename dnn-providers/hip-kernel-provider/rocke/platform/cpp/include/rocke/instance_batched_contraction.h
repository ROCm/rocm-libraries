/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_batched_contraction.h -- C ABI of the C++ twin of
 * platform/python/rocke/instances/common/batched_contraction.py;
 * hand-maintained.
 *
 * Rules: what a function returns is owned by the caller (free with free(); a
 * list of strings: free each string, then the list); errors of entries
 * that take the builder are recorded on it (false / NULL / -1), the
 * others fill reason.
 */
#ifndef ROCKE_INSTANCE_BATCHED_CONTRACTION_H
#define ROCKE_INSTANCE_BATCHED_CONTRACTION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rocke/instance_batched_gemm.h"
#include "rocke/instance_gemm_universal.h"
#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct rocke_batched_contraction_spec rocke_batched_contraction_spec_t;

/* py: BatchedContractionSpec */
typedef struct rocke_batched_contraction_spec
{
    rocke_gemm_tile_spec_t tile;
    int* batch_shape;
    int n_batch_shape;
    int cap_batch_shape;
    rocke_gemm_trait_spec_t trait;
    int wave_size;
    int block_size;
    const char* name;
    /* Hand-added (not a Python field): NULL, or the exact decimal text of a
     * block_size no C int holds (an explicit Python int, or the product
     * __post_init__ derives), in which case `block_size` is its clamp. The
     * validity gate prints and compares the exact value. */
    const char* block_size_exact;
} rocke_batched_contraction_spec_t;

/* py: BatchedContractionSpec.__post_init__. Returns the zeroed value for a NULL `spec` and where Python raises. */
void rocke_batched_contraction_spec_validate(rocke_batched_contraction_spec_t* self);

/* py: BatchedContractionSpec.batch_count. Returns -1 and writes the Python exception text into `reason` (cut to `reason_cap`, always terminated; NULL or 0 skips it) for a refusal: a NULL `spec`, an invalid argument or a Python raise. */
int rocke_batched_contraction_spec_batch_count(const rocke_batched_contraction_spec_t* self,
                                               char* reason,
                                               size_t reason_cap);

/* py: BatchedContractionSpec.to_batched_spec. Returns the zeroed value for a NULL `spec` and where Python raises. */
rocke_batched_gemm_spec_t
    rocke_batched_contraction_spec_to_batched_spec(const rocke_batched_contraction_spec_t* self);

/* py: BatchedContractionSpec.kernel_name. ROCKE_OK, or ROCKE_ERR_VALUE for a NULL `spec`, a NULL `out` or a buffer too small (`out` is then empty; the string is never cut, so size `out` from its inputs); ROCKE_ERR_OOM when an allocation fails. */
rocke_status_t rocke_batched_contraction_spec_kernel_name(
    const rocke_batched_contraction_spec_t* self, char* out, size_t out_cap);

/* py: BatchedContractionSpec<free>. Release the lists the struct owns. */
void rocke_batched_contraction_spec_free(rocke_batched_contraction_spec_t* self);

/* py: BatchedContractionSpec<default>. Python's field defaults. */
rocke_batched_contraction_spec_t rocke_batched_contraction_spec_default(void);

/* py: batched_contraction_grid. Launch grid: ``(N_tiles, M_tiles, batch_count)``. Returns false and writes the Python exception text into `reason` (cut to `reason_cap`, always terminated; NULL or 0 skips it) for a refusal: a NULL `spec` or `out`, an invalid argument or a Python raise. */
bool rocke_batched_contraction_grid(const rocke_batched_contraction_spec_t* spec,
                                    int m,
                                    int n,
                                    int* out,
                                    char* reason,
                                    size_t reason_cap);

/* py: build_batched_contraction. Build the IR for one batched contraction instance. Returns NULL for a NULL `b`; any other refusal (a NULL `spec`, an invalid spec, an unsupported arch) returns NULL with the builder's sticky error set (text cut to ROCKE_ERR_MSG_CAP). The caller frees `b` with rocke_ir_builder_free() in every case. */
rocke_kernel_def_t* rocke_build_batched_contraction_new(
    rocke_ir_builder_t* b, const rocke_batched_contraction_spec_t* spec, const char* arch);

/* py: flatten_batch_strides. Per-batch element stride along the flat batch axis for a row-major ``[*batch_shape, *inner_shape]`` tensor. Returns -1 where Python raises. */
int rocke_batched_contraction_flatten_batch_strides(const int* batch_shape,
                                                    int n_batch_shape,
                                                    int inner_size);

/* py: is_valid_spec. Return ``(ok, reason)`` for ``spec`` on ``arch``. Returns false and writes the Python exception text into `reason` (cut to `reason_cap`, always terminated; NULL or 0 skips it) for a refusal: a NULL `spec`, an invalid argument or a Python raise. */
bool rocke_batched_contraction_is_valid_spec(const rocke_batched_contraction_spec_t* spec,
                                             const char* arch,
                                             char* reason,
                                             size_t reason_cap);
#ifdef __cplusplus
}
#endif
#endif /* ROCKE_INSTANCE_BATCHED_CONTRACTION_H */
