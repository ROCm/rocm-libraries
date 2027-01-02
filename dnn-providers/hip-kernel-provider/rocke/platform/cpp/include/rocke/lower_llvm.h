/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/lower_llvm.h -- PUBLIC API for the C99 port of
 * rocke.core.lower_llvm (lower_kernel_to_llvm).
 *
 * Lowers a built CK DSL IR kernel (rocke_kernel_def_t) to AMDGPU LLVM IR
 * text. This is the fast-compile path: the emitted ``.ll`` is fed to
 * ``clang -x ir`` / libamd_comgr to produce a HSA code object.
 *
 * The Python entry point::
 *
 *     def lower_kernel_to_llvm(kernel, *, llvm_flavor=None, arch=None) -> str
 *
 * becomes ::
 *
 *     rocke_status_t rocke_lower_kernel_to_llvm(const rocke_kernel_def_t *kernel,
 *                                           rocke_llvm_flavor_t flavor,
 *                                           const char *arch,
 *                                           char **out_text);
 *
 * The result is a freshly malloc'd, NUL-terminated C string handed to the
 * caller (mirroring Python returning a new str); the caller frees it with
 * free(). On failure the function returns a non-ROCKE_OK status and *out_text
 * is left NULL.
 *
 * Error model: unlike the IR builder, the lowerer does not own a builder, so
 * errors are reported purely via the return status. Callers wanting a message
 * pass a non-NULL err buffer to the *_ex variant.
 */
#ifndef ROCKE_LOWER_LLVM_H
#define ROCKE_LOWER_LLVM_H

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ----------------------------------------------------------- LLVM flavor */

/* A small set of AMDGPU intrinsic signatures changed between LLVM 20
 * and LLVM 21+. The flavor selects a baseline datalayout and pins
 * the declaration text emitted up front (comgr verifies declares before the
 * auto-upgrade pass). Mirrors LLVM_FLAVOR_LLVM20 / LLVM_FLAVOR_LLVM22 /
 * LLVM_FLAVOR_LLVM23 / LLVM_FLAVOR_LLVM24. */
typedef enum rocke_llvm_flavor
{
    ROCKE_LLVM_FLAVOR_AUTO = 0, /* explicit override or loaded COMGR compiler */
    ROCKE_LLVM_FLAVOR_LLVM20, /* "llvm20" */
    ROCKE_LLVM_FLAVOR_LLVM22, /* "llvm22" */
    ROCKE_LLVM_FLAVOR_LLVM23, /* "llvm23" */
    ROCKE_LLVM_FLAVOR_LLVM24 /* "llvm24" */
} rocke_llvm_flavor_t;

/* Canonical flavor string ("llvm20"/"llvm22"/"llvm23"/"llvm24"), or "" for AUTO. */
const char* rocke_llvm_flavor_name(rocke_llvm_flavor_t flavor);
/* Reverse a canonical concrete flavor name; ROCKE_LLVM_FLAVOR_AUTO if unknown. */
rocke_llvm_flavor_t rocke_llvm_flavor_from_name(const char* name);

/* Enumerate the concrete (non-AUTO) flavors, oldest first, so a caller can
 * build a message or a list without restating the set. Adding a flavor is
 * then one table row in lower_llvm/core.cpp plus the enumerator above --
 * mirroring the Python side, where LLVM_FLAVORS is the single source and a
 * lint forbids hand-rolled membership lists. Index is [0, count). */
int rocke_llvm_flavor_count(void);
const char* rocke_llvm_flavor_at(int index);
/* True for a concrete flavor; false for AUTO or an out-of-range value. */
bool rocke_llvm_flavor_is_known(rocke_llvm_flavor_t flavor);

/* ------------------------------------------------------------ LDS pool */

/* Alignment (bytes) of the single LDS pool global that backs every smem
 * allocation (Python core.lower_llvm.SMEM_POOL_ALIGN). No segment can be
 * aligned more strictly than the pool it lives in. Public: the fused-MoE LDS
 * budget (rocke_mega_lds_pool_bytes) bounds the pool with it. */
#define ROCKE_SMEM_POOL_ALIGN 16

/* ------------------------------------------------------------ entry point */

/* Lower `kernel` to AMDGPU LLVM IR text.
 *
 *   flavor : ROCKE_LLVM_FLAVOR_AUTO resolves via $ROCKE_LLVM_FLAVOR, then
 *            a natively discovered COMGR candidate's LLVM version. If no compiler
 *            can be queried, lowering fails. When compilation is owned
 *            by the caller, pass an explicit flavor matching that compiler.
 *   arch   : ISA backend gfx string ("gfx942","gfx950",...). Required: NULL
 *            fails with ROCKE_ERR_VALUE, because there is no default target.
 *   out_text : on ROCKE_OK, receives a malloc'd NUL-terminated string the caller
 *              frees with free(); set to NULL on failure.
 *
 * Returns ROCKE_OK on success, or a rocke_status_t error code:
 *   ROCKE_ERR_VALUE   bad flavor / unsupported attr value
 *   ROCKE_ERR_NOTIMPL op or type with no LLVM lowering
 *   ROCKE_ERR_KEY     unknown arch backend
 *   ROCKE_ERR_OOM     allocation failure
 *
 * Threads: concurrent calls are safe when each lowers its own kernel; a kernel
 * must not be mutated while it is being lowered.
 */
rocke_status_t rocke_lower_kernel_to_llvm(const rocke_kernel_def_t* kernel,
                                          rocke_llvm_flavor_t flavor,
                                          const char* arch,
                                          char** out_text);

/* Variant that also writes a human-readable diagnostic on failure. `err` may
 * be NULL (then behaves like the base form); otherwise it must point to a
 * buffer of at least `err_cap` bytes (ROCKE_ERR_MSG_CAP is a good size). */
rocke_status_t rocke_lower_kernel_to_llvm_ex(const rocke_kernel_def_t* kernel,
                                             rocke_llvm_flavor_t flavor,
                                             const char* arch,
                                             char** out_text,
                                             char* err,
                                             size_t err_cap);

/* Parse the serialized ck.dsl.ir/v1 kernel `ir_text` (rocke/ir_serialize.h)
 * and lower it as rocke_lower_kernel_to_llvm_ex does, for `arch` (NULL or ""
 * names no target and is refused: there is no default) at `flavor` (AUTO
 * resolves as documented above, once the text has parsed): the route for a
 * host that holds a kernel as text rather than as a KernelDef. Every argument
 * is a C string, a pointer to one or an enum, so an FFI caller mirrors no
 * engine struct.
 *
 * On ROCKE_OK, *out_text receives the IR and *out_message (when out_message is
 * non-NULL) is NULL. On any other status, *out_text is NULL and *out_message
 * receives the reason -- the parser's or the lowerer's message, or one naming
 * the step that failed; never empty -- or NULL if allocating it failed. Both
 * strings are malloc'd; free them with rocke_text_free (rocke/strbuf.h) or
 * free(). NULL or empty `ir_text` is ROCKE_ERR_VALUE ("empty IR input"), and so
 * is a NULL `out_text` ("no output buffer"). An arch-domain refusal is
 * ROCKE_ERR_ARCH_DOMAIN with the lane's message; every other status is the
 * parser's or rocke_lower_kernel_to_llvm's. */
rocke_status_t rocke_lower_serialized_ir_to_llvm(const char* ir_text,
                                                 const char* arch,
                                                 rocke_llvm_flavor_t flavor,
                                                 char** out_text,
                                                 char** out_message);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_LOWER_LLVM_H */
