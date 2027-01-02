/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/lower_hip.h -- PUBLIC API for the C99 port of
 * rocke.core.lower_hip (lower_kernel_to_hip).
 *
 * Walks a frozen ckc IR KernelDef and emits a compilable HIP `__global__`
 * kernel source: a prologue of typedefs / AMDGPU vector aliases, an
 * `extern "C" __global__` signature derived from KernelDef.params, and the
 * lowered body (one C++ statement per IR op, plus any `__shared__` decls
 * emitted by tile.smem_alloc).
 *
 * This is the HIP-source mirror of the LLVM-IR path: the same IR in, a
 * human-readable HIP TU out, byte-identical to the Python lowerer's output for
 * the default gfx950 arch. The entry points are rocke_lower_kernel_to_hip() and,
 * for a kernel held as serialized IR text, rocke_lower_serialized_ir_to_hip()
 * and its char* twin rocke_lower_serialized_ir_to_hip_text();
 * the lowerer's shared internal plumbing is in lower_hip_internal.h.
 *
 * Binds strictly to the FROZEN IR contract in rocke/ir.h. No new IR types are
 * introduced here -- only the arch seam (rocke_hip_arch_t) and the output struct
 * are HIP-lowerer-local.
 */
#ifndef ROCKE_LOWER_HIP_H
#define ROCKE_LOWER_HIP_H

#include <stdbool.h>

#include "rocke/ir.h"
#include "rocke/strbuf.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------- arch seam */

/* The HIP path has no separate ISA backend class (it emits __builtin_amdgcn_*
 * directly). Which MMA atoms a target has comes from its ArchTarget MMA catalog
 * (rocke_arch_target_from_gfx); this struct holds the few other hardware facts
 * the lowerer reads:
 *
 *   - waitcnt encoding family: gfx9/gfx10 split-VMCNT vs gfx11 contiguous, or
 *     none where the target has no monolithic s_waitcnt (gfx1250),
 *   - whether ds_read_*_tr_* exists (gfx950-class only).
 *
 * Resolve one from a gfx string with rocke_hip_arch_from_gfx(); the default is
 * gfx950, which reproduces the byte-identical CDNA baseline. */
typedef enum rocke_hip_waitcnt_family
{
    ROCKE_HIP_WAITCNT_GFX9_10 = 0, /* split VMCNT [3:0]+[15:14], lgkm [11:8]     */
    ROCKE_HIP_WAITCNT_GFX11, /* contiguous exp[2:0] lgkm[9:4] vm[15:10]    */
    ROCKE_HIP_WAITCNT_NONE /* no monolithic s_waitcnt (split wait counters) */
} rocke_hip_waitcnt_family_t;

typedef struct rocke_hip_arch
{
    const char* gfx; /* canonical gfx string, e.g. "gfx950" */
    rocke_hip_waitcnt_family_t waitcnt_family; /* s_waitcnt immediate layout        */
    bool has_ds_read_tr; /* ds_read_b{64,128}_tr_b16 present   */
} rocke_hip_arch_t;

/* Resolve an arch seam from a gfx name (NULL => gfx950 default). Always returns
 * a fully-populated struct; an unrecognised gfx falls back to gfx950 facts. */
rocke_hip_arch_t rocke_hip_arch_from_gfx(const char* gfx);

/* ------------------------------------------------------------- options/output */

/* Options for rocke_lower_kernel_to_hip (the Python keyword-only args). A *_set
 * companion flag distinguishes "unset" (use default) from an explicit value, so
 * defaults match Python (launch_bounds=max_workgroup_size, include_prologue=
 * true, arch=gfx950). */
typedef struct rocke_lower_hip_opts
{
    int launch_bounds;
    bool launch_bounds_set; /* default max_wg_size */
    bool include_prologue;
    bool include_prologue_set; /* default true     */
    const char* arch; /* NULL => gfx950                              */
} rocke_lower_hip_opts_t;

/* The compilable-HIP prologue text (typedefs + AMDGPU vector aliases + LLVM
 * intrinsic shims). Pasted at the top of every lowered source. Static storage;
 * never freed. Mirrors Python HIP_PROLOGUE byte-for-byte. */
extern const char* const ROCKE_HIP_PROLOGUE;

/* --------------------------------------------------------------- entry point */

/* Lower `kernel` to a compilable HIP source, appending the full text to `out`
 * (the caller owns/initialises the strbuf). `opts` may be NULL for all
 * defaults. Returns ROCKE_OK on success; on failure returns a non-OK status and
 * leaves a message reachable via the builder error channel embedded in the
 * lowerer (the partial text in `out` is unspecified). An op with no HIP handler
 * yields ROCKE_ERR_NOTIMPL, mirroring Python NotImplementedError.
 *
 * `b` provides the arena for transient allocations (per-op temporaries, smem
 * decl accumulation) and the sticky error channel; it is not mutated as an IR
 * graph. Pass the same builder that owns `kernel`.
 *
 * Threads: concurrent calls are safe when each uses its own builder (and so its
 * own kernel); a builder must not be lowered or mutated from two threads at
 * once, since lowering allocates from its arena and sets its error channel. */
rocke_status_t rocke_lower_kernel_to_hip(rocke_ir_builder_t* b,
                                         const rocke_kernel_def_t* kernel,
                                         const rocke_lower_hip_opts_t* opts,
                                         rocke_strbuf_t* out);

/* Parse the serialized ck.dsl.ir/v1 kernel `ir_text` (rocke/ir_serialize.h)
 * and lower it as rocke_lower_kernel_to_hip does for `arch`, with every other
 * option at its default: the route for a host that holds a kernel as text
 * rather than as a KernelDef. On ROCKE_OK the source is appended to `out`. On
 * any other status the reason -- the parser's or the lowerer's message, or one
 * naming the step that failed; never empty -- is appended to `message`, and
 * `out` is unspecified. NULL or empty `ir_text` is ROCKE_ERR_VALUE ("empty IR
 * input"), and so is a NULL `out` ("no output buffer"). Unlike
 * rocke_lower_kernel_to_hip there is no default target, as for
 * rocke_lower_serialized_ir_to_llvm: a NULL or empty `arch` is ROCKE_ERR_VALUE
 * ("lowering requires an explicit gfx target (there is no default)").
 * `message` is optional: NULL means "do not report the reason", and the status
 * is the same as with a buffer. The caller owns and initialises each buffer it
 * passes. */
rocke_status_t rocke_lower_serialized_ir_to_hip(const char* ir_text,
                                                const char* arch,
                                                rocke_strbuf_t* out,
                                                rocke_strbuf_t* message);

/* rocke_lower_serialized_ir_to_hip with C strings instead of caller-owned
 * buffers, for an FFI caller that mirrors no engine struct; the HIP twin of
 * rocke_lower_serialized_ir_to_llvm (rocke/lower_llvm.h). Same lowering, same
 * statuses and the same reasons. On ROCKE_OK, *out_text receives the source and
 * *out_message (when out_message is non-NULL) is NULL. On any other status,
 * *out_text is NULL and *out_message receives the reason, never empty, or NULL
 * if allocating it failed. Both strings are malloc'd; free them with
 * rocke_text_free (rocke/strbuf.h) or free(). A NULL `out_text` is
 * ROCKE_ERR_VALUE ("no output buffer"). */
rocke_status_t rocke_lower_serialized_ir_to_hip_text(const char* ir_text,
                                                     const char* arch,
                                                     char** out_text,
                                                     char** out_message);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_LOWER_HIP_H */
