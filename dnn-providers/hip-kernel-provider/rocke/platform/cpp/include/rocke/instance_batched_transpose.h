/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_batched_transpose.h -- C++ twin of the batched 2D transpose
 * kernel instance builder rocke/instances/common/batched_transpose.py.
 *
 * batched_transpose.py is the 2D transpose (coalesced HBM read -> LDS stage ->
 * coalesced HBM write, no MFMA atoms) with a batch axis on block_id_z. The
 * build entry mirrors the Python op-by-op so the emitted IR op stream is
 * byte-identical.
 *
 *   Python (batched_transpose.py)          C (this header)
 *   -----------------------------------    -------------------------------------
 *   class BatchedTranspose2DSpec           rocke_batched_transpose2d_spec_t
 *   BatchedTranspose2DSpec()               rocke_batched_transpose2d_spec_default()
 *   BatchedTranspose2DSpec.block_size      rocke_batched_transpose2d_block_size()
 *   BatchedTranspose2DSpec.kernel_name()   rocke_batched_transpose2d_kernel_name()
 *   is_valid_spec(spec, arch)              rocke_batched_transpose2d_is_valid_spec(...)
 *   build_batched_transpose2d(spec, arch)  rocke_build_batched_transpose2d_new(...)
 *
 * batched_transpose2d_grid and batched_transpose2d_signature are host-side
 * launch helpers with no C twin.
 *
 * Error model mirrors the rest of the C port: the build entry records the
 * Python raise on the builder and returns NULL; the validity gate returns a
 * bool + a reason string.
 */
#ifndef ROCKE_INSTANCE_BATCHED_TRANSPOSE_H
#define ROCKE_INSTANCE_BATCHED_TRANSPOSE_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Mirror of the Python frozen dataclass. dtype is "f16" | "bf16" (the DType
 * Literal; "fp16" is accepted as an alias of "f16"). */
typedef struct rocke_batched_transpose2d_spec
{
    int tile_m; /* default 64                          */
    int tile_n; /* default 64                          */
    int vec; /* default 8                           */
    const char* dtype; /* default "f16"                       */
    int lds_pad; /* default 8                           */
    const char* name; /* default "rocke_batched_transpose2d" */
} rocke_batched_transpose2d_spec_t;

/* Default-constructed spec (every field == Python dataclass default). */
rocke_batched_transpose2d_spec_t rocke_batched_transpose2d_spec_default(void);

/* BatchedTranspose2DSpec.block_size @property: (tile_m * tile_n) // vec, with
 * Python floor division, exact on 64 bits. Returns 0 for a NULL spec, for vec
 * == 0 (where the Python raises ZeroDivisionError) and for a quotient past a C
 * int (is_valid_spec carries it whole). */
int rocke_batched_transpose2d_block_size(const rocke_batched_transpose2d_spec_t* spec);

/* BatchedTranspose2DSpec.kernel_name() -> NUL-terminated into `out` (capacity
 * out_cap). Returns ROCKE_OK; ROCKE_ERR_VALUE for a NULL spec or `out` and a
 * buffer too small (`out` is then ""; never cut); ROCKE_ERR_OOM when an
 * allocation fails. A NULL name (Python's None) and a NULL dtype are dropped
 * from the name, as Python's join drops them. No length limit applies to the
 * name. */
rocke_status_t rocke_batched_transpose2d_kernel_name(const rocke_batched_transpose2d_spec_t* spec,
                                                     char* out,
                                                     size_t out_cap);

/* is_valid_spec(spec, arch) -> (ok, reason). `arch` NULL => "gfx950". On a
 * reject, `reason` (if non-NULL, capacity reason_cap; cut to it, ending in
 * "...", always terminated) receives the Python reason text and the call
 * returns false; on accept it returns true and writes "ok". A reason can be
 * longer than the builder's ROCKE_ERR_MSG_CAP error record (the unknown-arch
 * one is 289 characters): a caller that wants it whole reads it from here, not
 * from the build entry. vec == 0 is a reject carrying the Python
 * ZeroDivisionError text, a NULL spec is "null spec" and a NULL dtype is
 * Python's None ("unsupported dtype None"). The sizes it quotes are Python's
 * (exact for any C int tile). A dtype with a quote, a backslash or a
 * non-printing character is quoted raw, not as Python's repr. */
bool rocke_batched_transpose2d_is_valid_spec(const rocke_batched_transpose2d_spec_t* spec,
                                             const char* arch,
                                             char* reason,
                                             size_t reason_cap);

/* build_batched_transpose2d(spec, arch). Inits `b` with spec.kernel_name() and
 * builds the kernel into it. `arch` NULL => "gfx950". Returns the kernel
 * (b->kernel), or NULL with b's sticky error set (an invalid spec records
 * "invalid batched_transpose2d spec: <reason>", cut to ROCKE_ERR_MSG_CAP; the
 * Python's ZeroDivisionError for vec == 0 is recorded without the prefix). A
 * NULL `b` returns NULL; every other refusal, a NULL spec ("NULL spec") and an
 * allocation failure ("out of memory") included, leaves `b` initialised: the
 * caller owns it and frees it with rocke_ir_builder_free() in every case. */
rocke_kernel_def_t* rocke_build_batched_transpose2d_new(
    rocke_ir_builder_t* b, const rocke_batched_transpose2d_spec_t* spec, const char* arch);

/* rocke_build_batched_transpose2d_new with two overrides of what the Python
 * builder derives from a spec whose fields are not plain ints (a float tile,
 * a bool or float lds_pad, a falsy non-str name): `kernel_name` (NULL: derive
 * it from the spec as spec.kernel_name() does) names the kernel as given, and
 * `block_size_is_float` records the max_workgroup_size attribute as a float. */
rocke_kernel_def_t* rocke_build_batched_transpose2d_ex(rocke_ir_builder_t* b,
                                                       const rocke_batched_transpose2d_spec_t* spec,
                                                       const char* arch,
                                                       const char* kernel_name,
                                                       bool block_size_is_float);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_BATCHED_TRANSPOSE_H */
