/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_transpose_bc.h -- C++ twin of the no-LDS in-register
 * transpose kernel instance builder rocke/instances/common/transpose_bc.py.
 *
 * transpose_bc.py is a pure memory-movement kernel: each lane loads a vec x vec
 * sub-tile, transposes it in registers and stores it, with NO LDS and NO MFMA
 * atoms. The build entry mirrors the Python op-by-op so the emitted IR op
 * stream is byte-identical.
 *
 *   Python (transpose_bc.py)              C (this header)
 *   -----------------------------------   -------------------------------------
 *   class TransposeBcSpec                 rocke_transpose_bc_spec_t
 *   TransposeBcSpec()                     rocke_transpose_bc_spec_default()
 *   TransposeBcSpec.block_size            rocke_transpose_bc_block_size()
 *   TransposeBcSpec.kernel_name()         rocke_transpose_bc_kernel_name()
 *   is_valid_spec(spec, arch)             rocke_transpose_bc_is_valid_spec(...)
 *   build_transpose_bc(spec, arch)        rocke_build_transpose_bc_new(...)
 *
 * transpose_bc_grid and transpose_bc_signature are host-side launch helpers
 * with no C twin.
 *
 * Error model mirrors the rest of the C port: the build entry records the
 * Python raise on the builder and returns NULL; the validity gate returns a
 * bool + a reason string.
 */
#ifndef ROCKE_INSTANCE_TRANSPOSE_BC_H
#define ROCKE_INSTANCE_TRANSPOSE_BC_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Mirror of the Python frozen dataclass TransposeBcSpec. dtype is "f16" |
 * "bf16" (the Python Literal DType). */
typedef struct rocke_transpose_bc_spec
{
    int tile_m; /* default 64                   */
    int tile_n; /* default 64                   */
    int vec; /* default 8                    */
    const char* dtype; /* default "f16"                */
    bool use_buffer_io; /* default false                */
    const char* name; /* default "rocke_transpose_bc" */
} rocke_transpose_bc_spec_t;

/* Default-constructed spec (every field == Python dataclass default). */
rocke_transpose_bc_spec_t rocke_transpose_bc_spec_default(void);

/* TransposeBcSpec.block_size @property: (tile_m // vec) * (tile_n // vec),
 * with Python floor division, exact on 64 bits. Returns 0 for a NULL spec, for
 * vec == 0 and for a product past a C int (is_valid_spec carries it whole). */
int rocke_transpose_bc_block_size(const rocke_transpose_bc_spec_t* spec);

/* TransposeBcSpec.kernel_name() -> NUL-terminated into `out` (capacity
 * out_cap). Returns ROCKE_OK; ROCKE_ERR_VALUE for a NULL spec or `out` and a
 * buffer too small (`out` is then ""; never cut); ROCKE_ERR_OOM when an
 * allocation fails. A NULL name (Python's None) and a NULL dtype are dropped
 * from the name, as Python's join drops them. No length limit applies to the
 * name. */
rocke_status_t rocke_transpose_bc_kernel_name(const rocke_transpose_bc_spec_t* spec,
                                              char* out,
                                              size_t out_cap);

/* is_valid_spec(spec, arch) -> (ok, reason). `arch` NULL => "gfx950". On a
 * reject, `reason` (if non-NULL, capacity reason_cap; cut to it, ending in
 * "...", always terminated) receives the Python reason text and the call
 * returns false; on accept it returns true and writes "ok". A reason can be
 * longer than the builder's ROCKE_ERR_MSG_CAP error record (the unknown-arch
 * one is 289 characters): a caller that wants it whole reads it from here, not
 * from the build entry. A NULL spec is "null spec" and a NULL dtype is
 * Python's None ("unsupported dtype None"). The block size it quotes is
 * Python's (exact for any C int tile). A dtype with a quote, a backslash or a
 * non-printing character is quoted raw, not as Python's repr. */
bool rocke_transpose_bc_is_valid_spec(const rocke_transpose_bc_spec_t* spec,
                                      const char* arch,
                                      char* reason,
                                      size_t reason_cap);

/* build_transpose_bc(spec, arch). Inits `b` with spec.kernel_name() and builds
 * the kernel into it. `arch` NULL => "gfx950". Returns the kernel (b->kernel),
 * or NULL with b's sticky error set (an invalid spec records "invalid
 * transpose_bc spec: <reason>", cut to ROCKE_ERR_MSG_CAP). A NULL `b` returns
 * NULL; every other refusal, a NULL spec ("NULL spec") and an allocation
 * failure ("out of memory") included, leaves `b` initialised: the caller owns
 * it and frees it with rocke_ir_builder_free() in every case. */
rocke_kernel_def_t* rocke_build_transpose_bc_new(rocke_ir_builder_t* b,
                                                 const rocke_transpose_bc_spec_t* spec,
                                                 const char* arch);

/* rocke_build_transpose_bc_new with two overrides of what the Python builder
 * derives from a spec whose fields are not plain ints (a float tile, a falsy
 * non-str name): `kernel_name` (NULL: derive it from the spec as
 * spec.kernel_name() does) names the kernel as given, and
 * `block_size_is_float` records the max_workgroup_size attribute as a float. */
rocke_kernel_def_t* rocke_build_transpose_bc_ex(rocke_ir_builder_t* b,
                                                const rocke_transpose_bc_spec_t* spec,
                                                const char* arch,
                                                const char* kernel_name,
                                                bool block_size_is_float);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_TRANSPOSE_BC_H */
