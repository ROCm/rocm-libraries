// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * lower_llvm_core.c -- BUCKET 0 (the SPINE) of the C99 port of
 * rocke.core.lower_llvm.
 *
 * This file owns the lowerer state plumbing that every other bucket calls:
 *   - the public entry points (rocke_lower_kernel_to_llvm[_ex]),
 *   - the rocke_ll_dispatch table + rocke_ll_set_handler,
 *   - the op / region walkers (rocke_ll_lower_op / rocke_ll_lower_region),
 *   - the _Block / CFG model (current/new_block/block_at/emit/...),
 *   - the smem pre-pass + smem-global lookup,
 *   - finalize (module assembly),
 *   - flavor helpers + the ISA backend resolver,
 *   - and ALL the rocke_ll_* operand / type / constant / fresh-name / need
 *     utility helpers the per-op buckets consume.
 *
 * Faithful translation of rocke.core.lower_llvm (_Lowerer + module helpers).
 * Every spine helper below is fully ported from its Python counterpart; no
 * stub bodies remain in this file.
 */
#include "rocke/arch_domain.h"
#include "rocke/arch_target.h"
#include "rocke/checked_arith.h"
#include "rocke/ir_internal.h"
#include "rocke/lower_llvm_internal.h"
#include "rocke/tf32_internal.h"

#include "compiler_version.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/error.hpp" /* ckc::Error boundary translation */

#include <exception>
#include <new>
#include <vector>

/* The lowerer's private symbols live in namespace ckc; public entry points stay
 * at global scope under their extern "C" header declarations. */
namespace ckc
{

/* Resolve from the compiler loaded by COMGR. Explicit flavors keep offline
 * emission independent of a runtime installation. If no compiler can be
 * queried, reject AUTO; offline callers must supply an explicit flavor.
 * Python-driven C++ lowering passes its resolved flavor explicitly. */
static rocke_llvm_flavor_t ll_resolve_flavor(void)
{
    rocke_llvm_flavor_t explicit_flavor = rocke_ll_explicit_flavor(getenv("ROCKE_LLVM_FLAVOR"));
    if(explicit_flavor != ROCKE_LLVM_FLAVOR_AUTO)
        return explicit_flavor;
    const ckc::CompilerInfo* info = ckc::candidate_compiler_info();
    if(!info || !info->llvm_major)
        throw ckc::ValueError(
            "Cannot determine LLVM flavor: COMGR could not be loaded or queried. "
            "Select a queryable COMGR library or an explicit LLVM flavor for offline IR emission.");
    return rocke_ll_flavor_for_llvm_major(info->llvm_major);
}

/* ====================================================================== */
/* ISA backend (lower_llvm_internal.h's own backend struct)               */
/* ====================================================================== */

/* Every backend the lowerer resolves. The waitcnt encoders, barrier drains and
 * tr16 opcode selections are defined in the control / crosslane buckets next to
 * the handlers that call them. Static storage: returned by pointer.
 *
 * Written with designated initializers so a row reads as the set of Python
 * ISABackend overrides it stands for -- the defaults (legacy s_waitcnt, no
 * async counter, no wide tr16 read) are what the Python base class supplies. */
#define LL_BACKEND_CDNA_DEFAULTS                                                              \
    .datalayout = NULL, .triple = NULL, .buffer_rsrc_word3 = ROCKE_LL_BUFFER_RSRC_WORD3_CDNA, \
    .encode_waitcnt = rocke_ll_encode_waitcnt_gfx9_10, .kind = ROCKE_LL_ISA_CDNA,             \
    .has_async_lds_counter = false, .emits_legacy_s_waitcnt = true,                           \
    .emit_lds_barrier_drain = rocke_ll_emit_lds_barrier_drain_legacy

/* RDNA backends (Python Gfx11RdnaBackend / Gfx12RdnaBackend): same
 * datalayout/triple as CDNA on the ROCm releases we target, but the RDNA buffer
 * SRD word3 and the contiguous gfx11 s_waitcnt layout. gfx12 differs from gfx11
 * only in WMMA fragment width, which the op_id ("wmma_gfx12_*") encodes. */
#define LL_BACKEND_RDNA_DEFAULTS                                                              \
    .datalayout = NULL, .triple = NULL, .buffer_rsrc_word3 = ROCKE_LL_BUFFER_RSRC_WORD3_RDNA, \
    .encode_waitcnt = rocke_ll_encode_waitcnt_gfx11, .kind = ROCKE_LL_ISA_RDNA,               \
    .has_async_lds_counter = false, .emits_legacy_s_waitcnt = true,                           \
    .emit_lds_barrier_drain = rocke_ll_emit_lds_barrier_drain_legacy

static const rocke_ll_isa_backend_t LL_BACKEND_GFX950
    = {.gfx = "gfx950", LL_BACKEND_CDNA_DEFAULTS, .has_fp8_scale_conversion = true};
static const rocke_ll_isa_backend_t LL_BACKEND_GFX942 = {.gfx = "gfx942", LL_BACKEND_CDNA_DEFAULTS};
static const rocke_ll_isa_backend_t LL_BACKEND_GFX908 = {.gfx = "gfx908", LL_BACKEND_CDNA_DEFAULTS};
static const rocke_ll_isa_backend_t LL_BACKEND_GFX90A = {.gfx = "gfx90a", LL_BACKEND_CDNA_DEFAULTS};
static const rocke_ll_isa_backend_t LL_BACKEND_GFX11_GENERIC
    = {.gfx = "gfx11-generic", LL_BACKEND_RDNA_DEFAULTS};
static const rocke_ll_isa_backend_t LL_BACKEND_GFX12_GENERIC
    = {.gfx = "gfx12-generic", LL_BACKEND_RDNA_DEFAULTS};

/* gfx1250 (Python Gfx1250Backend, which derives from Gfx12RdnaBackend). It is a
 * CDNA part programmed on the GFX12 model: wave32, WMMA-only, with the K=32
 * f16/bf16 and K=64 fp8/bf8 atoms. Datalayout and triple are byte-identical to
 * gfx950/gfx1201 on the ROCm releases we target.
 *
 * The buffer SRD word3 and the gfx11 s_waitcnt *layout* are inherited
 * placeholders, adequate for the flat-global WMMA GEMM path; the gfx1250 57-bit
 * SRD is deferred, and the layout is unreachable anyway because
 * emits_legacy_s_waitcnt is false. What does diverge: split wait counters
 * (llvm.amdgcn.s.waitcnt is not selectable, and the pre-barrier drain is
 * s_wait_loadcnt / s_wait_dscnt), a dedicated async-DMA counter, and the
 * element-typed ds_load_tr16_b128 opcodes. */
static const rocke_ll_isa_backend_t LL_BACKEND_GFX1250
    = {.gfx = "gfx1250",
       .datalayout = NULL,
       .triple = NULL,
       .buffer_rsrc_word3 = ROCKE_LL_BUFFER_RSRC_WORD3_RDNA,
       .encode_waitcnt = rocke_ll_encode_waitcnt_gfx11,
       .kind = ROCKE_LL_ISA_RDNA,
       .has_async_lds_counter = true,
       .blocks_ds_load_tr16 = true,
       .emits_legacy_s_waitcnt = false,
       .emit_lds_barrier_drain = rocke_ll_emit_lds_barrier_drain_split,
       .ds_tr16_b128_spec = rocke_ll_tr16_spec_b128_gfx1250};

#undef LL_BACKEND_CDNA_DEFAULTS
#undef LL_BACKEND_RDNA_DEFAULTS

/* One backend per target whose arch_specs.json row holds facts of its own
 * (Python BACKEND_REGISTRY). */
static const rocke_ll_isa_backend_t* const LL_BACKENDS[] = {
    &LL_BACKEND_GFX908,
    &LL_BACKEND_GFX90A,
    &LL_BACKEND_GFX942,
    &LL_BACKEND_GFX950,
    &LL_BACKEND_GFX1250,
    &LL_BACKEND_GFX11_GENERIC,
    &LL_BACKEND_GFX12_GENERIC,
};

static const rocke_ll_isa_backend_t* ll_registered_backend(const char* gfx)
{
    for(const rocke_ll_isa_backend_t* backend : LL_BACKENDS)
    {
        if(strcmp(backend->gfx, gfx) == 0)
        {
            return backend;
        }
    }
    return NULL;
}

/* A target whose row takes its facts from a generic target lowers through the
 * generic's backend under its own name (Python: backend_for builds the generic's
 * class on the target's own ArchTarget), so its arch-domain cells and messages
 * stay its own. These backends are derived from the arch registry once, on first
 * use; a function-local static is initialised exactly once even when lowerers
 * start on several threads. */
static const rocke_ll_isa_backend_t* ll_member_backend(const char* gfx)
{
    static const std::vector<rocke_ll_isa_backend_t> member_backends = [] {
        std::vector<rocke_ll_isa_backend_t> backends;
        int count = 0;
        const char* const* arches = rocke_known_arches(&count);
        for(int i = 0; i < count; ++i)
        {
            const char* generic = rocke_arch_facts_of(arches[i]);
            const rocke_ll_isa_backend_t* shared
                = generic != NULL ? ll_registered_backend(generic) : NULL;
            if(shared != NULL)
            {
                rocke_ll_isa_backend_t backend = *shared;
                backend.gfx = arches[i]; /* static storage */
                backends.push_back(backend);
            }
        }
        return backends;
    }();
    for(const rocke_ll_isa_backend_t& backend : member_backends)
    {
        if(strcmp(backend.gfx, gfx) == 0)
        {
            return &backend;
        }
    }
    return NULL;
}

const rocke_ll_isa_backend_t* rocke_ll_backend_for(const char* arch, rocke_status_t* st)
{
    /* No default. A NULL arch used to resolve to gfx950 silently, so a caller
     * that forgot the target lowered for one arch and compiled for another.
     * Mirrors the Python lowerer, which raises on `arch=None`. */
    if(arch == NULL)
    {
        if(st)
        {
            *st = ROCKE_ERR_VALUE;
        }
        return NULL;
    }
    const rocke_ll_isa_backend_t* base = ll_registered_backend(arch);
    if(base == NULL)
    {
        base = ll_member_backend(arch);
    }
    if(st)
    {
        *st = base != NULL ? ROCKE_OK : ROCKE_ERR_KEY;
    }
    return base;
}

/* ====================================================================== */
/* Error model                                                            */
/* ====================================================================== */

[[noreturn]] void rocke_ll_fail(rocke_lower_t* L, rocke_status_t st, const char* fmt, ...)
{
    /* Format the reason once (bounded exactly like the legacy sink), then raise.
     * This [[noreturn]]s via ckc::raise_status. The thrown exception is caught at
     * the lowerer boundary and translated back into the status code + caller
     * `err` buffer, so the extern "C" ABI is unchanged. */
    (void)L; /* the lowerer no longer carries a sticky error; we raise instead */
    char buf[ROCKE_ERR_MSG_CAP];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    buf[sizeof buf - 1] = '\0';
    ckc::raise_status(st, buf);
}

bool rocke_ll_live(const rocke_lower_t* L)
{
    return L != NULL;
}

static const char* ll_target_fact_name(rocke_ll_target_fact_t fact)
{
    switch(fact)
    {
    case ROCKE_LL_FACT_TDM:
        return "memory.has_tdm";
    case ROCKE_LL_FACT_CLUSTER_LAUNCH:
        return "memory.has_cluster_launch";
    case ROCKE_LL_FACT_MULTICAST_LOAD:
        return "memory.has_multicast_load";
    case ROCKE_LL_FACT_SCALAR_DATA_PREFETCH:
        return "memory.has_scalar_data_prefetch";
    case ROCKE_LL_FACT_GLOBAL_PREFETCH:
        return "memory.has_global_prefetch";
    case ROCKE_LL_FACT_GFX12_CDNA_FAMILY:
        return "target_family gfx12_cdna";
    }
    return "(unknown fact)";
}

static bool ll_target_fact_holds(const rocke_arch_target_t* t, rocke_ll_target_fact_t fact)
{
    switch(fact)
    {
    case ROCKE_LL_FACT_TDM:
        return t->memory.has_tdm;
    case ROCKE_LL_FACT_CLUSTER_LAUNCH:
        return t->memory.has_cluster_launch;
    case ROCKE_LL_FACT_MULTICAST_LOAD:
        return t->memory.has_multicast_load;
    case ROCKE_LL_FACT_SCALAR_DATA_PREFETCH:
        return t->memory.has_scalar_data_prefetch;
    case ROCKE_LL_FACT_GLOBAL_PREFETCH:
        return t->memory.has_global_prefetch;
    case ROCKE_LL_FACT_GFX12_CDNA_FAMILY:
        return strcmp(t->target_family, "gfx12_cdna") == 0;
    }
    return false;
}

void rocke_ll_require_llvm23_target_fact(rocke_lower_t* L,
                                         const char* op,
                                         rocke_ll_target_fact_t fact)
{
    const char* gfx = (L->backend && L->backend->gfx) ? L->backend->gfx : NULL;
    const rocke_arch_target_t* target = gfx ? rocke_arch_target_from_gfx(gfx) : NULL;
    if(!target || !ll_target_fact_holds(target, fact))
    {
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "%s requires a target with %s, got %s",
                      op,
                      ll_target_fact_name(fact),
                      gfx ? gfx : "(unknown)");
    }
    if(!rocke_ll_profile_has(L->flavor, ROCKE_LL_CAP_LLVM23_TARGET_OPS))
    {
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "%s requires LLVM flavor llvm23, got %s",
                      op,
                      rocke_llvm_flavor_name(L->flavor));
    }
}

/* ====================================================================== */
/* Block / CFG model (Python _Block)                                      */
/* ====================================================================== */

rocke_ll_block_t* rocke_ll_current(rocke_lower_t* L)
{
    if(!L || L->blocks.len == 0)
    {
        return NULL;
    }
    return L->blocks.data[L->blocks.len - 1];
}

static rocke_ll_block_t* ll_make_block(rocke_lower_t* L, const char* label)
{
    rocke_ll_block_t* blk = (rocke_ll_block_t*)rocke_arena_calloc(&L->arena, sizeof(*blk));
    if(!blk)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "block alloc");
    }
    blk->label = rocke_arena_strdup(&L->arena, label ? label : "");
    rocke_vec_init(&blk->lines);
    blk->terminated = false;
    int rc;
    rocke_vec_push(&L->arena, &L->blocks, blk, rc);
    if(rc != 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "blocks push");
    }
    return blk;
}

rocke_ll_block_t* rocke_ll_new_block(rocke_lower_t* L, const char* base)
{
    if(!L)
    {
        return NULL;
    }
    L->block_counter += 1;
    char* label = rocke_arena_printf(&L->arena, "%s.%d", base ? base : "", L->block_counter);
    if(!label)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "new_block label");
    }
    return ll_make_block(L, label);
}

rocke_ll_block_t* rocke_ll_block_at(rocke_lower_t* L, int idx)
{
    if(!L || idx < 0 || (size_t)idx >= L->blocks.len)
    {
        return NULL;
    }
    return L->blocks.data[idx];
}

int rocke_ll_block_count(const rocke_lower_t* L)
{
    return L ? (int)L->blocks.len : 0;
}

void rocke_ll_block_emit(rocke_lower_t* L, rocke_ll_block_t* blk, const char* line)
{
    if(!L || !blk)
    {
        return;
    }
    if(blk->terminated)
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "block %s already terminated", blk->label);
    }
    char* copy = rocke_arena_strdup(&L->arena, line ? line : "");
    if(!copy)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "emit strdup");
    }
    int rc;
    rocke_vec_push(&L->arena, &blk->lines, copy, rc);
    if(rc != 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "emit push");
    }
}

void rocke_ll_block_emitf(rocke_lower_t* L, rocke_ll_block_t* blk, const char* fmt, ...)
{
    if(!L || !blk)
    {
        return;
    }
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if(n >= 0 && (size_t)n < sizeof buf)
    {
        rocke_ll_block_emit(L, blk, buf);
        return;
    }
    /* Long line: size the buffer from vsnprintf's count rather than a fixed
     * cap, which used to truncate lines past 8191 bytes silently (a long
     * inline-asm template is one line). */
    size_t need = (n >= 0) ? (size_t)n + 1 : 8192;
    char* big = (char*)rocke_arena_alloc(&L->arena, need);
    va_start(ap, fmt);
    vsnprintf(big, need, fmt, ap);
    va_end(ap);
    rocke_ll_block_emit(L, blk, big);
}

void rocke_ll_emit(rocke_lower_t* L, const char* line)
{
    rocke_ll_block_emit(L, rocke_ll_current(L), line);
}

void rocke_ll_emitf(rocke_lower_t* L, const char* fmt, ...)
{
    rocke_ll_block_t* blk = rocke_ll_current(L);
    if(!L || !blk)
    {
        return;
    }
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if(n >= 0 && (size_t)n < sizeof buf)
    {
        rocke_ll_block_emit(L, blk, buf);
        return;
    }
    /* Long line: size the buffer from vsnprintf's count rather than a fixed
     * cap, which used to truncate lines past 8191 bytes silently (a long
     * inline-asm template is one line). */
    size_t need = (n >= 0) ? (size_t)n + 1 : 8192;
    char* big = (char*)rocke_arena_alloc(&L->arena, need);
    va_start(ap, fmt);
    vsnprintf(big, need, fmt, ap);
    va_end(ap);
    rocke_ll_block_emit(L, blk, big);
}

/* ====================================================================== */
/* Fresh names (Python _fresh)                                            */
/* ====================================================================== */

const char* rocke_ll_fresh(rocke_lower_t* L, const char* hint)
{
    if(!L)
    {
        return "";
    }
    L->tmp_counter += 1;
    char* s = rocke_arena_printf(&L->arena, "%%%s.%d", hint ? hint : "t", L->tmp_counter);
    if(!s)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "fresh");
    }
    return s;
}

/* ====================================================================== */
/* Intrinsic need-tracking (Python _need / self._decls)                   */
/* ====================================================================== */

/* Resolve a decl key to its declaration text: dyn_decls first, then the
 * flavor's resolved table (rocke_ll_decl_text). NULL if unknown. */
static const char* ll_resolve_decl(rocke_lower_t* L, const char* key)
{
    if(!L || !key)
    {
        return NULL;
    }
    for(size_t i = 0; i < L->dyn_decls.len; i++)
    {
        if(strcmp(L->dyn_decls.data[i].key, key) == 0)
        {
            return L->dyn_decls.data[i].decl;
        }
    }
    return rocke_ll_decl_text(L->flavor, key);
}

static bool ll_need_has(const rocke_lower_t* L, const char* key)
{
    for(size_t i = 0; i < L->needs.len; i++)
    {
        if(strcmp(L->needs.data[i].key, key) == 0)
        {
            return true;
        }
    }
    return false;
}

/* Python: _Lowerer._check_arch_domain. Refuses the lowering when the committed
 * arch-domain table says this target cannot lower `key`, the lane is in error
 * mode, and no waiver covers the cell. Warn mode has nothing to do here: this
 * engine has no warning channel, so the Python side reports what it emitted
 * (lower_llvm.check_arch_domain_in_ir). Run once per key, as Python does. */
static void ll_check_arch_domain(rocke_lower_t* L, const char* key)
{
    if(L->arch_domain_mode != ROCKE_ARCH_DOMAIN_ERROR)
    {
        return;
    }
    char msg[ROCKE_ERR_MSG_CAP];
    const char* flavor = rocke_arch_domain_column_flavor(rocke_llvm_flavor_name(L->flavor));
    const rocke_arch_domain_cell_t* cell = rocke_arch_domain_negative(flavor, key, L->backend->gfx);
    if(cell == NULL || cell->waived)
    {
        return;
    }
    rocke_arch_domain_message(cell, flavor, msg, sizeof msg);
    rocke_ll_fail(L, ROCKE_ERR_ARCH_DOMAIN, "%s", msg);
}

void rocke_ll_need(rocke_lower_t* L, const char* key)
{
    if(!L || !key)
    {
        return;
    }
    if(ll_need_has(L, key))
    {
        return;
    }
    rocke_ll_need_t rec;
    rec.key = rocke_arena_strdup(&L->arena, key);
    rec.decl = ll_resolve_decl(L, key); /* may be NULL; finalize tolerates */
    int rc;
    rocke_vec_push(&L->arena, &L->needs, rec, rc);
    if(rc != 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "need push");
    }
    ll_check_arch_domain(L, key);
}

void rocke_ll_need_dynamic(rocke_lower_t* L, const char* key, const char* decl)
{
    if(!L || !key)
    {
        return;
    }
    /* Register/replace the dynamic decl text (Python self._decls[key] = decl). */
    for(size_t i = 0; i < L->dyn_decls.len; i++)
    {
        if(strcmp(L->dyn_decls.data[i].key, key) == 0)
        {
            L->dyn_decls.data[i].decl = rocke_arena_strdup(&L->arena, decl ? decl : "");
            rocke_ll_need(L, key);
            return;
        }
    }
    rocke_ll_decl_t d;
    d.key = rocke_arena_strdup(&L->arena, key);
    d.decl = rocke_arena_strdup(&L->arena, decl ? decl : "");
    int rc;
    rocke_vec_push(&L->arena, &L->dyn_decls, d, rc);
    if(rc != 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "dyn_decl push");
    }
    rocke_ll_need(L, key);
}

/* ====================================================================== */
/* Type rendering (Python _llvm_type)                                     */
/* ====================================================================== */

const char* rocke_ll_llvm_type(rocke_lower_t* L, const rocke_type_t* t)
{
    if(!t)
    {
        if(L)
        {
            rocke_ll_fail(L, ROCKE_ERR_NOTIMPL, "no LLVM mapping for (null) type");
        }
        return "";
    }
    if(t->kind == ROCKE_TYPE_PTR)
    {
        const char* sp = t->space;
        if(sp && strcmp(sp, "global") == 0)
            return "ptr addrspace(1)";
        if(sp && strcmp(sp, "lds") == 0)
            return "ptr addrspace(3)";
        if(sp && strcmp(sp, "constant") == 0)
            return "ptr addrspace(4)";
        return "ptr";
    }
    if(t->kind == ROCKE_TYPE_VECTOR)
    {
        const char* elem = rocke_ll_llvm_type(L, t->elem);
        return rocke_arena_printf(&L->arena, "<%d x %s>", t->count, elem);
    }
    if(t->kind == ROCKE_TYPE_SMEM)
    {
        return "ptr addrspace(3)";
    }
    /* scalar. No packed-only type has an entry: rocke_i_refuse_packed_only_value
     * keeps its values out of the IR. */
    const char* n = t->name;
    if(n)
    {
        if(strcmp(n, "i1") == 0)
            return "i1";
        /* LLVM integers carry no sign; signedness lives in the operations. */
        if(strcmp(n, "i8") == 0 || strcmp(n, "u8") == 0)
            return "i8";
        if(strcmp(n, "i16") == 0)
            return "i16";
        if(strcmp(n, "i32") == 0 || strcmp(n, "tf32") == 0)
            return "i32";
        if(strcmp(n, "i64") == 0)
            return "i64";
        if(strcmp(n, "f16") == 0)
            return "half";
        if(strcmp(n, "bf16") == 0)
            return "bfloat";
        if(strcmp(n, "fp8e4m3") == 0)
            return "i8";
        if(strcmp(n, "bf8e5m2") == 0)
            return "i8";
        if(strcmp(n, "f32") == 0)
            return "float";
        if(strcmp(n, "f64") == 0)
            return "double";
    }
    rocke_ll_fail(L, ROCKE_ERR_NOTIMPL, "no LLVM mapping for type %s", n ? n : "(null)");
}

const char* rocke_ll_param_llvm_type(rocke_lower_t* L, const rocke_param_t* p)
{
    const char* ovr;
    if(!p)
        return "";
    if(p->type && p->type->kind == ROCKE_TYPE_PTR)
    {
        /* addr_space override (P17): a pointer param can be pinned to a
         * different space than its IR type says. The function header and any
         * call site passing that param must name the same type. */
        ovr = rocke_attr_get_str(&p->attrs, "addr_space");
        if(ovr && strcmp(ovr, "constant") == 0)
            return "ptr addrspace(4)";
        if(ovr && strcmp(ovr, "global") == 0)
            return "ptr addrspace(1)";
    }
    return rocke_ll_llvm_type(L, p->type);
}

const rocke_param_t* rocke_ll_value_param(const rocke_lower_t* L, const rocke_value_t* v)
{
    if(!L || !L->kernel || !v || !v->name || v->name[0] != '%')
        return NULL;
    for(int i = 0; i < L->kernel->num_params; i++)
    {
        const rocke_param_t* p = L->kernel->params[i];
        if(p && p->name && strcmp(v->name + 1, p->name) == 0)
            return p;
    }
    return NULL;
}

const char* rocke_ll_value_ptr_type(rocke_lower_t* L, const rocke_value_t* v)
{
    if(!v)
        return "";
    /* Python _Lowerer._ptr_llvm_type: kernel params carry the header's type. */
    const rocke_param_t* param = rocke_ll_value_param(L, v);
    if(param)
        return rocke_ll_param_llvm_type(L, param);
    return rocke_ll_llvm_type(L, v->type);
}

void rocke_ll_require_header_ptr(rocke_lower_t* L,
                                 const char* op_name,
                                 const rocke_value_t* ptr,
                                 const char* operand,
                                 const char* space,
                                 const char* expected)
{
    const char* header = rocke_ll_value_ptr_type(L, ptr);
    if(strcmp(header, expected) == 0)
        return;
    const rocke_param_t* param = rocke_ll_value_param(L, ptr);
    const bool moved
        = param
          && strcmp(rocke_ll_param_llvm_type(L, param), rocke_ll_llvm_type(L, param->type)) != 0;
    rocke_ll_fail(L,
                  ROCKE_ERR_TYPE,
                  "%s %s must be a %s pointer, got %s%s",
                  op_name,
                  operand,
                  space,
                  header,
                  moved ? " (its parameter's addr_space)" : "");
}

void rocke_ll_require_global_header_ptr(rocke_lower_t* L,
                                        const char* op_name,
                                        const rocke_value_t* ptr,
                                        const char* operand)
{
    rocke_ll_require_header_ptr(L, op_name, ptr, operand, "global", "ptr addrspace(1)");
}

int rocke_ll_anyptr_space(rocke_lower_t* L,
                          const char* op,
                          const rocke_value_t* ptr,
                          const rocke_ll_anyptr_space_t* allowed,
                          int count,
                          const char** out_ptr_ty)
{
    const char* ty = rocke_ll_value_ptr_type(L, ptr);
    char list[128];
    size_t used = 0;
    int i;
    for(i = 0; i < count; i++)
    {
        if(strcmp(ty, allowed[i].ptr_ty) == 0)
        {
            if(out_ptr_ty)
                *out_ptr_ty = allowed[i].ptr_ty;
            return allowed[i].space;
        }
    }
    list[0] = '\0';
    for(i = 0; i < count && used + 1 < sizeof(list); i++)
    {
        int n
            = snprintf(list + used, sizeof(list) - used, "%s%s", i ? ", " : "", allowed[i].ptr_ty);
        if(n < 0)
            break;
        used += (size_t)n;
    }
    rocke_ll_fail(
        L, ROCKE_ERR_TYPE, "%s: pointer operand is %s, but the op accepts only %s", op, ty, list);
}

const char* rocke_ll_smem_storage_type(rocke_lower_t* L, const rocke_type_t* smem)
{
    if(!L || !smem)
    {
        return "";
    }
    const char* out = rocke_ll_llvm_type(L, smem->elem);
    /* Wrap from innermost (last dim) to outermost (first dim). */
    for(int d = smem->rank - 1; d >= 0; d--)
    {
        out = rocke_arena_printf(&L->arena, "[%d x %s]", smem->shape[d], out);
        if(!out)
        {
            rocke_ll_fail(L, ROCKE_ERR_OOM, "smem_storage_type");
        }
    }
    return out;
}

/* ====================================================================== */
/* FP hex constants (Python _fp64_hex / llvm_f32_literal / _fp16_hex)     */
/* ====================================================================== */

const char* rocke_ll_fp64_hex(rocke_lower_t* L, double x)
{
    /* LLVM textual IR spells `double` hex constants as the raw IEEE-754 bits. */
    uint64_t bits;
    memcpy(&bits, &x, sizeof bits);
    return rocke_arena_printf(&L->arena, "0x%016llX", (unsigned long long)bits);
}

const char* rocke_ll_fp32_hex(rocke_lower_t* L, double x)
{
    /* LLVM spells a float hex constant as the 64-bit hex of the double value
     * of the rounded fp32 constant. */
    float f = (float)x;
    double rounded = (double)f;
    uint64_t bits;
    memcpy(&bits, &rounded, sizeof bits);
    return rocke_arena_printf(&L->arena, "0x%016llX", (unsigned long long)bits);
}

const char* rocke_ll_fp16_hex(rocke_lower_t* L, double x)
{
    /* LLVM IR: half 0xH<4 hex>. Convert double -> IEEE-754 binary16 (round to
     * nearest even) without relying on _Float16 support. */
    float f = (float)x;
    uint32_t fb;
    memcpy(&fb, &f, sizeof fb);
    uint32_t sign = (fb >> 16) & 0x8000u;
    int32_t exp = (int32_t)((fb >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = fb & 0x7FFFFFu;
    uint16_t h;
    if(((fb >> 23) & 0xFF) == 0xFF)
    {
        /* inf / nan */
        h = (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    else if(exp >= 0x1F)
    {
        h = (uint16_t)(sign | 0x7C00u); /* overflow -> inf */
    }
    else if(exp <= 0)
    {
        if(exp < -10)
        {
            h = (uint16_t)sign; /* underflow -> 0 */
        }
        else
        {
            mant |= 0x800000u;
            uint32_t shift = (uint32_t)(14 - exp);
            uint32_t halfmant = mant >> shift;
            /* round to nearest even */
            uint32_t rem = mant & ((1u << shift) - 1u);
            uint32_t halfway = 1u << (shift - 1);
            if(rem > halfway || (rem == halfway && (halfmant & 1u)))
            {
                halfmant += 1;
            }
            h = (uint16_t)(sign | halfmant);
        }
    }
    else
    {
        uint16_t hm = (uint16_t)(mant >> 13);
        uint32_t rem = mant & 0x1FFFu;
        h = (uint16_t)(sign | ((uint16_t)exp << 10) | hm);
        if(rem > 0x1000u || (rem == 0x1000u && (hm & 1u)))
        {
            h += 1; /* carries into exponent naturally */
        }
    }
    return rocke_arena_printf(&L->arena, "0xH%04X", (unsigned)h);
}

/* ====================================================================== */
/* asm string escaping (Python _escape_llvm_asm_string)                   */
/* ====================================================================== */

const char* rocke_ll_escape_asm_string(rocke_lower_t* L, const char* s)
{
    if(!L)
    {
        return "";
    }
    if(!s)
    {
        return rocke_arena_strdup(&L->arena, "");
    }
    /* worst case 4x ("\XX"+1) -- be generous. */
    size_t n = strlen(s);
    size_t cap = n * 4 + 1;
    char* out = (char*)rocke_arena_alloc(&L->arena, cap);
    if(!out)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "escape_asm");
    }
    size_t w = 0;
    for(size_t i = 0; i < n; i++)
    {
        unsigned char c = (unsigned char)s[i];
        if(c == '\\')
        {
            w += (size_t)snprintf(out + w, cap - w, "\\5C");
        }
        else if(c == '"')
        {
            w += (size_t)snprintf(out + w, cap - w, "\\22");
        }
        else if(c >= 0x20 && c <= 0x7E)
        {
            out[w++] = (char)c;
        }
        else
        {
            w += (size_t)snprintf(out + w, cap - w, "\\%02X", c);
        }
    }
    out[w] = '\0';
    return out;
}

/* ====================================================================== */
/* Constant helpers (Python _is_constant / _eval_constant / _operand)     */
/* ====================================================================== */

bool rocke_ll_is_constant(const rocke_value_t* v)
{
    return v && v->op && v->op->opcode == ROCKE_OP_ARITH_CONSTANT;
}

int64_t rocke_ll_eval_constant(rocke_lower_t* L, const rocke_value_t* v)
{
    if(!rocke_ll_is_constant(v))
    {
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "Value %s is not a compile-time constant",
                      (v && v->name) ? v->name : "(null)");
    }
    int64_t iv = 0;
    if(rocke_attr_get_int(&v->op->attrs, "value", &iv))
    {
        return iv;
    }
    double fv = 0.0;
    if(rocke_attr_get_float(&v->op->attrs, "value", &fv))
    {
        return (int64_t)fv;
    }
    return 0;
}

const char* rocke_ll_operand(rocke_lower_t* L, const rocke_value_t* v)
{
    if(!v)
    {
        return "";
    }
    const rocke_op_t* op = v->op;
    if(op == NULL)
    {
        return v->name;
    }
    if(op->opcode == ROCKE_OP_ARITH_ASSUME_RANGE && op->num_operands >= 1)
    {
        /* A range marker is its first operand: it emits no instruction. */
        return rocke_ll_operand(L, op->operands[0]);
    }
    if(op->opcode == ROCKE_OP_ARITH_CONSTANT)
    {
        const char* ity = rocke_attr_get_str(&op->attrs, "ity");
        if(ity == NULL)
        {
            ity = "i32";
        }
        if(strcmp(ity, "f64") == 0)
        {
            double fv = 0.0;
            rocke_attr_get_float(&op->attrs, "value", &fv);
            return rocke_ll_fp64_hex(L, fv);
        }
        if(strcmp(ity, "f32") == 0)
        {
            double fv = 0.0;
            rocke_attr_get_float(&op->attrs, "value", &fv);
            return rocke_ll_fp32_hex(L, fv);
        }
        if(strcmp(ity, "f16") == 0)
        {
            double fv = 0.0;
            rocke_attr_get_float(&op->attrs, "value", &fv);
            return rocke_ll_fp16_hex(L, fv);
        }
        int64_t iv = 0;
        if(!rocke_attr_get_int(&op->attrs, "value", &iv))
        {
            double fv = 0.0;
            if(rocke_attr_get_float(&op->attrs, "value", &fv))
            {
                iv = (int64_t)fv;
            }
        }
        return rocke_arena_printf(&L->arena, "%lld", (long long)iv);
    }
    return v->name;
}

const char* rocke_ll_operand_with_type(rocke_lower_t* L, const rocke_value_t* v)
{
    if(!v)
    {
        return "";
    }
    const char* ty = rocke_ll_llvm_type(L, v->type);
    const char* op = rocke_ll_operand(L, v);
    return rocke_arena_printf(&L->arena, "%s %s", ty, op);
}

const char* rocke_ll_reinterpret(rocke_lower_t* L,
                                 const rocke_value_t* v,
                                 const rocke_type_t* register_type)
{
    /* The fresh name is taken before the operand is rendered, as in Python. */
    const char* reinterpreted = rocke_ll_fresh(L, "reg");
    rocke_ll_emitf(L,
                   "  %s = bitcast %s to %s",
                   reinterpreted,
                   rocke_ll_operand_with_type(L, v),
                   rocke_ll_llvm_type(L, register_type));
    return reinterpreted;
}

/* ====================================================================== */
/* Shared binary-op helpers (Python _binop / _vector_binop)               */
/* ====================================================================== */

void rocke_ll_binop(rocke_lower_t* L, const rocke_op_t* op, const char* llvm_op)
{
    if(!rocke_ll_live(L) || !op || op->num_results < 1 || op->num_operands < 2)
    {
        return;
    }
    const rocke_value_t* res = op->results[0];
    const rocke_value_t* a = op->operands[0];
    const rocke_value_t* b = op->operands[1];
    rocke_ll_emitf(L,
                   "  %s = %s %s %s, %s",
                   res->name,
                   llvm_op,
                   rocke_ll_llvm_type(L, res->type),
                   rocke_ll_operand(L, a),
                   rocke_ll_operand(L, b));
}

void rocke_ll_vector_binop(rocke_lower_t* L, const rocke_op_t* op, const char* llvm_op)
{
    if(!rocke_ll_live(L) || !op || op->num_results < 1 || op->num_operands < 2)
    {
        return;
    }
    const rocke_value_t* res = op->results[0];
    const rocke_value_t* a = op->operands[0];
    const rocke_value_t* b = op->operands[1];
    rocke_ll_emitf(L,
                   "  %s = %s %s %s, %s",
                   res->name,
                   llvm_op,
                   rocke_ll_llvm_type(L, a->type),
                   rocke_ll_operand(L, a),
                   rocke_ll_operand(L, b));
}

const char* rocke_ll_icmp_predicate(rocke_lower_t* L,
                                    const char* op_name,
                                    const char* pred,
                                    const rocke_type_t* t)
{
    static const struct
    {
        const char* pred;
        const char* signed_form;
        const char* unsigned_form;
    } k_icmp[] = {
        /* "ult" is the explicit unsigned compare: unsigned whatever the type. */
        {"ult", "ult", "ult"},
        {"lt", "slt", "ult"},
        {"le", "sle", "ule"},
        {"gt", "sgt", "ugt"},
        {"ge", "sge", "uge"},
        {"eq", "eq", "eq"},
        {"ne", "ne", "ne"},
    };
    for(const auto& row : k_icmp)
    {
        if(strcmp(pred, row.pred) == 0)
        {
            return rocke_type_is_unsigned(t) ? row.unsigned_form : row.signed_form;
        }
    }
    rocke_ll_fail(L, ROCKE_ERR_KEY, "%s: unknown pred %s", op_name, pred);
}

/* ====================================================================== */
/* smem pre-pass (Python _collect_smem / _smem_global_name)               */
/* ====================================================================== */

void rocke_ll_collect_smem(rocke_lower_t* L, const rocke_region_t* region)
{
    if(!L || !region)
    {
        return;
    }
    for(int i = 0; i < region->num_ops; i++)
    {
        const rocke_op_t* op = region->ops[i];
        if(!op)
        {
            continue;
        }
        if(op->opcode == ROCKE_OP_TILE_SMEM_ALLOC && op->num_results > 0)
        {
            const rocke_value_t* res = op->results[0];
            const char* short_name = res->name;
            if(short_name && short_name[0] == '%')
            {
                short_name += 1;
            }
            const char* kname = L->kernel ? L->kernel->name : "";
            char* gname = rocke_arena_printf(
                &L->arena, "@%s.%s", short_name ? short_name : "", kname ? kname : "");
            rocke_ll_smem_global_t g;
            g.gname = gname;
            g.stype = res->type;
            int rc;
            rocke_vec_push(&L->arena, &L->smem_globals, g, rc);
            if(rc != 0)
            {
                rocke_ll_fail(L, ROCKE_ERR_OOM, "smem_globals push");
            }
            rocke_ll_smem_name_t nm;
            nm.value_name = res->name;
            nm.gname = gname;
            rocke_vec_push(&L->arena, &L->smem_names, nm, rc);
            if(rc != 0)
            {
                rocke_ll_fail(L, ROCKE_ERR_OOM, "smem_names push");
            }
        }
        for(int r = 0; r < op->num_regions; r++)
        {
            rocke_ll_collect_smem(L, op->regions[r]);
        }
    }
}

const char* rocke_ll_smem_global_name(rocke_lower_t* L,
                                      const rocke_value_t* smem,
                                      const rocke_type_t** out_stype)
{
    if(out_stype)
    {
        *out_stype = NULL;
    }
    if(!L || !smem)
    {
        return NULL;
    }
    for(size_t i = 0; i < L->smem_names.len; i++)
    {
        if(smem->name && L->smem_names.data[i].value_name
           && strcmp(L->smem_names.data[i].value_name, smem->name) == 0)
        {
            if(out_stype)
            {
                *out_stype = smem->type;
            }
            return L->smem_names.data[i].gname;
        }
    }
    rocke_ll_fail(
        L, ROCKE_ERR_KEY, "smem value %s never allocated", smem->name ? smem->name : "(null)");
}

/* ====================================================================== */
/* smem live-interval analysis + pool layout (_compute_smem_layout)       */
/* ====================================================================== */

/* Live-interval entry: (first_seq, last_seq) for one smem global. `used` is
 * set when the global appears as an operand of some op (i.e. is actually read,
 * written or address-taken); an allocation that is only defined but never used
 * is dead and must not consume pool space (mirrors Python's `used` set). */
typedef struct ll_live_interval
{
    const char* gname;
    int first_seq;
    int last_seq;
    int used;
} ll_live_interval_t;

/* Mutable state threaded through the DFS walk (mirrors Python closures). */
typedef struct ll_liveness_walk_ctx
{
    rocke_lower_t* L;
    ll_live_interval_t* intervals; /* flat array, len == smem_globals.len */
    size_t num_intervals;
    int counter; /* preorder sequence counter */
} ll_liveness_walk_ctx_t;

/* Return the index into intervals[] for gname, or -1 if not found. */
static int ll_interval_index(const ll_liveness_walk_ctx_t* ctx, const char* gname)
{
    for(size_t i = 0; i < ctx->num_intervals; i++)
    {
        if(strcmp(ctx->intervals[i].gname, gname) == 0)
            return (int)i;
    }
    return -1;
}

/* Look up the global name for an IR value name (%foo) via smem_names. */
static const char* ll_val_to_gname(const rocke_lower_t* L, const char* value_name)
{
    if(!value_name)
        return NULL;
    for(size_t i = 0; i < L->smem_names.len; i++)
    {
        if(L->smem_names.data[i].value_name
           && strcmp(L->smem_names.data[i].value_name, value_name) == 0)
            return L->smem_names.data[i].gname;
    }
    return NULL;
}

/* Number of preorder counter ticks for `op` and its descendants -- mirrors
 * Python `_subtree_size`.  Matches ll_liveness_walk exactly: one tick per op
 * slot (a NULL op still ticks the counter but does not recurse), plus every
 * op in each sub-region.  The subtree rooted at index `idx` therefore occupies
 * contiguous sequence indices [idx, idx + ll_subtree_size(op) - 1]. */
static int ll_subtree_size(const rocke_op_t* op)
{
    int n = 1;
    if(!op)
        return n;
    for(int r = 0; r < op->num_regions; r++)
    {
        const rocke_region_t* reg = op->regions[r];
        if(!reg)
            continue;
        for(int i = 0; i < reg->num_ops; i++)
            n += ll_subtree_size(reg->ops[i]);
    }
    return n;
}

/* DFS preorder walk -- mirrors Python `walk(ops, loop_end)`. */
static void
    ll_liveness_walk(ll_liveness_walk_ctx_t* ctx, const rocke_region_t* region, int loop_end)
{
    if(!region)
        return;
    for(int i = 0; i < region->num_ops; i++)
    {
        const rocke_op_t* op = region->ops[i];
        if(!op)
        {
            ctx->counter++;
            continue;
        }
        int idx = ctx->counter++;

        /* Definition point: tile.smem_alloc */
        if(op->opcode == ROCKE_OP_TILE_SMEM_ALLOC && op->num_results > 0)
        {
            const rocke_value_t* res = op->results[0];
            const char* gn = ll_val_to_gname(ctx->L, res ? res->name : NULL);
            if(gn)
            {
                int ii = ll_interval_index(ctx, gn);
                if(ii >= 0 && ctx->intervals[ii].first_seq < 0)
                {
                    ctx->intervals[ii].first_seq = idx;
                    ctx->intervals[ii].last_seq = idx;
                }
            }
        }

        /* Any operand that is an smem value extends its live range. */
        for(int j = 0; j < op->num_operands; j++)
        {
            const rocke_value_t* v = op->operands[j];
            if(!v || !v->name)
                continue;
            const char* gn = ll_val_to_gname(ctx->L, v->name);
            if(!gn)
                continue;
            int ii = ll_interval_index(ctx, gn);
            if(ii < 0)
                continue;
            ctx->intervals[ii].used = 1;
            int first = (ctx->intervals[ii].first_seq < 0) ? idx : ctx->intervals[ii].first_seq;
            int new_last = (loop_end >= 0) ? loop_end : idx;
            int last = ctx->intervals[ii].last_seq;
            ctx->intervals[ii].first_seq = (first < idx) ? first : idx;
            ctx->intervals[ii].last_seq = (last > new_last) ? last : new_last;
        }

        /* Recurse into sub-regions. scf.for gets a conservative loop_end: the
         * last preorder index of the loop subtree (idx + size - 1), not the
         * for-op's own (earlier) index, so allocations defined inside the loop
         * are extended across the whole loop and interfere as they must.
         *
         * For a nested loop, an allocation used only in the inner loop can be
         * re-read on a later outer iteration, so its live range must reach the
         * enclosing loop's end too -- take the max with any enclosing loop_end
         * (loop_end < 0 means "no enclosing loop", i.e. Python's None). */
        for(int r = 0; r < op->num_regions; r++)
        {
            int child_loop_end;
            if(op->opcode == ROCKE_OP_SCF_FOR)
            {
                int own_last = idx + ll_subtree_size(op) - 1;
                child_loop_end
                    = (loop_end < 0) ? own_last : (own_last > loop_end ? own_last : loop_end);
            }
            else
            {
                child_loop_end = loop_end;
            }
            ll_liveness_walk(ctx, op->regions[r], child_loop_end);
        }
    }
}

/* Size of one smem allocation in bytes (Python _seg_size), measured with
 * the same element width the accesses claim (rocke_i_type_bytes). 64-bit: a
 * Python int does not wrap, and a 2**30-element f32 buffer is 2**32 bytes. A
 * size past int64 (no Python spec reaches it) returns false for the caller to
 * refuse. A size of zero or below is valid (Python's `tile_m * (tile_n +
 * lds_pad) * 2` can be): the caller keeps it as it is. */
static bool ll_smem_seg_size(const rocke_type_t* stype, int64_t* out)
{
    if(!stype || !stype->elem || !stype->elem->name)
    {
        *out = 0;
        return true;
    }
    int64_t seg = rocke_i_type_bytes(stype->elem);
    for(int d = 0; d < stype->rank; d++)
    {
        if(rocke_mul_overflow_i64(seg, (int64_t)stype->shape[d], &seg))
            return false;
    }
    *out = seg; /* may be zero or negative: Python's int is */
    return true;
}

/* a + b for the LDS pool layout. Python ints do not wrap; a sum past 64 bits is
 * refused rather than wrapped. */
static int64_t ll_add64(rocke_lower_t* L, int64_t a, int64_t b)
{
    int64_t r;
    if(rocke_add_overflow_i64(a, b, &r))
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "smem_layout: pool size overflows 64 bits");
    return r;
}

/* Record, per smem global, the widest alignment any access to it claims
 * (Python _collect_smem_access_align). widest[] is parallel to smem_globals
 * and starts at 0 ("no aligned access"). */
static void
    ll_collect_smem_access_align(rocke_lower_t* L, const rocke_region_t* region, int* widest)
{
    if(!region)
        return;
    for(int i = 0; i < region->num_ops; i++)
    {
        const rocke_op_t* op = region->ops[i];
        if(!op)
            continue;
        int align = rocke_ll_lds_access_align(op);
        if(align > 0 && op->num_operands > 0 && op->operands[0])
        {
            const char* gn = ll_val_to_gname(L, op->operands[0]->name);
            for(size_t g = 0; gn && g < L->smem_globals.len; g++)
            {
                if(strcmp(L->smem_globals.data[g].gname, gn) == 0)
                {
                    if(align > widest[g])
                        widest[g] = align;
                    break;
                }
            }
        }
        for(int r = 0; r < op->num_regions; r++)
            ll_collect_smem_access_align(L, op->regions[r], widest);
    }
}

/* Alignment for one smem allocation (Python _align): the larger of the
 * element rule and the widest alignment its accesses claim. A packed-only
 * type never reaches here: rocke_i_refuse_packed_only_value refuses its LDS
 * tiles.
 *
 * The element rule is not redundant with `widest`: it is the only alignment
 * for accesses that print no `align` and so are absent from `widest` -- the
 * transpose reads, the async global-to-LDS copies and the LDS atomic.
 * Byte-element segments get 16 bytes because ds_read_b64_tr_b8 on i8 / fp8
 * tiles needs a 16-byte aligned base. Any other element gets at least the
 * 4-byte LDS word, and an 8-byte element (f64, i64) its own width. */
static int ll_smem_align(const rocke_type_t* stype, int widest)
{
    int elem_bytes = (stype && stype->elem) ? rocke_i_type_bytes(stype->elem) : 4;
    int elem_align = elem_bytes == 1 ? 16 : (elem_bytes > 4 ? elem_bytes : 4);
    return (widest > elem_align) ? widest : elem_align;
}

void rocke_ll_compute_smem_layout(rocke_lower_t* L)
{
    if(!L)
        return;

    /* Build the pool name unconditionally (needed even when empty). */
    const char* kname = L->kernel ? L->kernel->name : "";
    L->smem_pool_name = rocke_arena_printf(&L->arena, "@smem_pool.%s", kname ? kname : "");
    L->smem_pool_size = 0;

    /* Initialize offset vector to zero. */
    rocke_vec_init(&L->smem_offsets);
    rocke_vec_init(&L->smem_sizes);
    rocke_vec_init(&L->smem_live);

    size_t n = L->smem_globals.len;
    if(n == 0)
        return;

    /* ---- live-interval analysis ---- */
    ll_live_interval_t* intervals
        = (ll_live_interval_t*)rocke_arena_calloc(&L->arena, n * sizeof(*intervals));
    if(!intervals)
        rocke_ll_fail(L, ROCKE_ERR_OOM, "smem_layout: intervals alloc");

    for(size_t i = 0; i < n; i++)
    {
        intervals[i].gname = L->smem_globals.data[i].gname;
        intervals[i].first_seq = -1; /* unset */
        intervals[i].last_seq = -1;
        intervals[i].used = 0;
    }

    ll_liveness_walk_ctx_t ctx;
    ctx.L = L;
    ctx.intervals = intervals;
    ctx.num_intervals = n;
    ctx.counter = 0;
    ll_liveness_walk(&ctx, L->kernel ? L->kernel->body : NULL, -1);

    int* access_align = (int*)rocke_arena_calloc(&L->arena, n * sizeof(int));
    if(!access_align)
        rocke_ll_fail(L, ROCKE_ERR_OOM, "smem_layout: access_align alloc");
    ll_collect_smem_access_align(L, L->kernel ? L->kernel->body : NULL, access_align);

    /* Fix up allocations with no uses: first_seq = last_seq = 0. */
    for(size_t i = 0; i < n; i++)
    {
        if(intervals[i].first_seq < 0)
        {
            intervals[i].first_seq = 0;
            intervals[i].last_seq = 0;
        }
    }

    /* ---- sort by live-interval start (stable: preserve declaration order for
     *      ties, like Python's sorted key) ---- */
    /* Build an index array and sort it. Simple insertion sort (few allocs). */
    int* order = (int*)rocke_arena_calloc(&L->arena, n * sizeof(int));
    if(!order)
        rocke_ll_fail(L, ROCKE_ERR_OOM, "smem_layout: order alloc");
    for(size_t i = 0; i < n; i++)
        order[i] = (int)i;
    /* Insertion sort by first_seq. */
    for(size_t i = 1; i < n; i++)
    {
        int key = order[i];
        int key_first = intervals[key].first_seq;
        int j = (int)i - 1;
        while(j >= 0 && intervals[order[j]].first_seq > key_first)
        {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key;
    }

    /* ---- greedy interval packing ---- */
    /* Each slot: (offset, size, last_seq). */
    typedef struct ll_slot
    {
        int64_t offset;
        int64_t size;
        int last_seq;
    } ll_slot_t;

    ll_slot_t* slots = (ll_slot_t*)rocke_arena_calloc(&L->arena, n * sizeof(*slots));
    if(!slots)
        rocke_ll_fail(L, ROCKE_ERR_OOM, "smem_layout: slots alloc");
    int num_slots = 0;

    /* Offset array in declaration order (parallel to smem_globals). */
    int64_t* offsets = (int64_t*)rocke_arena_calloc(&L->arena, n * sizeof(int64_t));
    if(!offsets)
        rocke_ll_fail(L, ROCKE_ERR_OOM, "smem_layout: offsets alloc");
    /* Bytes each placed allocation spans (Python _smem_sizes); 0 if dead. */
    int64_t* sizes = (int64_t*)rocke_arena_calloc(&L->arena, n * sizeof(int64_t));
    if(!sizes)
        rocke_ll_fail(L, ROCKE_ERR_OOM, "smem_layout: sizes alloc");

    for(size_t si = 0; si < n; si++)
    {
        int gi = order[si]; /* smem_globals index */
        /* Dead allocations (never read/written/address-taken) consume no pool
         * space: the pre-pool lowering emitted them as their own addrspace(3)
         * globals that the AMDGPU backend dead-strips. Folding them into the
         * single referenced pool would make their bytes count and can overflow
         * the 64 KB LDS limit (the fp16 D128 nw=4 attention Acc_lds regression).
         * offsets[] is calloc'd to 0, so a dead alloc keeps a harmless offset 0
         * and is simply not given a slot. Mirrors Python's `used` filter. */
        if(!intervals[gi].used)
            continue;
        const rocke_type_t* stype = L->smem_globals.data[gi].stype;
        int64_t seg = 0;
        if(!ll_smem_seg_size(stype, &seg))
            rocke_ll_fail(L, ROCKE_ERR_VALUE, "smem_layout: allocation size overflows 64 bits");
        sizes[gi] = seg;
        int aln = ll_smem_align(stype, access_align[gi]);
        int first_seq = intervals[gi].first_seq;
        int last_seq = intervals[gi].last_seq;
        /* Exclusive (cshuffle no-alias) allocations must not reuse another
         * allocation's slot and must never be reused, so they occupy their own
         * byte range. Skipping the reuse search forces a fresh slot; recording
         * it with the sentinel last_seq below keeps it permanently "live" so
         * nothing else packs onto it. (Mirrors Python's _EXCL_LAST_SEQ.) */
        int excl = stype ? stype->smem_exclusive : 0;
        const int ROCKE_LL_EXCL_LAST_SEQ = 1 << 30;

        /* Find the best (lowest aligned-offset) free slot. */
        int best = -1;
        int64_t best_aligned = -1;
        for(int k = 0; excl ? 0 : (k < num_slots); k++)
        {
            if(slots[k].last_seq >= first_seq)
                continue; /* still live, interference */
            int64_t aligned_off = (slots[k].offset + aln - 1) & ~((int64_t)aln - 1);
            /* Reusing slot k places this allocation at [aligned_off,
             * aligned_off+seg). Because it may be larger than slot k's original
             * footprint, that range can spill upward into a DIFFERENT slot that
             * is still live while this allocation is live -- which would alias
             * two simultaneously-live allocations and corrupt data. Reject any
             * candidate whose placed range overlaps a still-live slot; slots
             * already dead before first_seq are safe to overlap. */
            int64_t placed_end = ll_add64(L, aligned_off, seg);
            int conflict = 0;
            for(int j = 0; j < num_slots; j++)
            {
                if(j == k || slots[j].last_seq < first_seq)
                    continue;
                if(aligned_off < ll_add64(L, slots[j].offset, slots[j].size)
                   && slots[j].offset < placed_end)
                {
                    conflict = 1;
                    break;
                }
            }
            if(conflict)
                continue;
            if(best < 0 || aligned_off < best_aligned)
            {
                best = k;
                best_aligned = aligned_off;
            }
        }

        if(best >= 0)
        {
            int64_t aligned_off = best_aligned;
            offsets[gi] = aligned_off;
            int64_t new_size = slots[best].size;
            int64_t end_needed = ll_add64(L, aligned_off - slots[best].offset, seg);
            if(end_needed > new_size)
                new_size = end_needed;
            slots[best].size = new_size;
            slots[best].last_seq = last_seq;
        }
        else
        {
            /* No reusable slot; open a new one at the end of the pool. */
            /* Python: max(slot ends, default=0). The maximum starts at the
             * FIRST slot, not at 0: a slot of negative size (a spec whose
             * allocation is negative) leaves the next free offset negative. */
            int64_t current_end = 0;
            for(int k = 0; k < num_slots; k++)
            {
                int64_t e = ll_add64(L, slots[k].offset, slots[k].size);
                if(k == 0 || e > current_end)
                    current_end = e;
            }
            int64_t aligned_off = ll_add64(L, current_end, aln - 1) & ~((int64_t)aln - 1);
            offsets[gi] = aligned_off;
            slots[num_slots].offset = aligned_off;
            slots[num_slots].size = seg;
            slots[num_slots].last_seq = excl ? ROCKE_LL_EXCL_LAST_SEQ : last_seq;
            num_slots++;
        }
    }

    /* Compute pool size: Python max(slot ends), rounded to 16. Taken from the
     * first slot, so an all-zero or negative pool keeps its zero or negative
     * size (`[0 x i8]`, `[-128 x i8]`). No slot (every allocation dead) is 0. */
    int64_t pool_size = 0;
    for(int k = 0; k < num_slots; k++)
    {
        int64_t e = ll_add64(L, slots[k].offset, slots[k].size);
        if(k == 0 || e > pool_size)
            pool_size = e;
    }
    L->smem_pool_size
        = ll_add64(L, pool_size, ROCKE_SMEM_POOL_ALIGN - 1) & ~(int64_t)(ROCKE_SMEM_POOL_ALIGN - 1);

    /* Populate L->smem_offsets in declaration order. */
    for(size_t i = 0; i < n; i++)
    {
        int rc;
        rocke_vec_push(&L->arena, &L->smem_offsets, offsets[i], rc);
        if(rc != 0)
            rocke_ll_fail(L, ROCKE_ERR_OOM, "smem_layout: offsets push");
        /* Python _smem_sizes: only allocations that got a pool slot. A size is
         * any 64-bit value (zero or negative included), so liveness is its own
         * flag, not a sentinel size. */
        int rc2;
        rocke_vec_push(&L->arena, &L->smem_sizes, sizes[i], rc);
        rocke_vec_push(&L->arena, &L->smem_live, (uint8_t)(intervals[i].used ? 1 : 0), rc2);
        if(rc2 != 0)
            rc = rc2;
        if(rc != 0)
            rocke_ll_fail(L, ROCKE_ERR_OOM, "smem_layout: sizes push");
    }
}

/* ---------------------------------------------------------------------- */
/* LDS alias scopes (Python _lds_aa_names / _lds_aa_suffix / _lds_aa_render) */
/* ---------------------------------------------------------------------- */

#define ROCKE_LL_LDS_AA_BASE 900000

/* Indices (into smem_globals) of the used allocations, sorted by gname. */
static size_t ll_lds_aa_names(rocke_lower_t* L, size_t* idx)
{
    size_t n = 0;
    for(size_t i = 0; i < L->smem_globals.len && i < L->smem_live.len; i++)
    {
        if(!L->smem_live.data[i])
            continue;
        size_t k = n++;
        while(k > 0
              && strcmp(L->smem_globals.data[idx[k - 1]].gname, L->smem_globals.data[i].gname) > 0)
        {
            idx[k] = idx[k - 1];
            k--;
        }
        idx[k] = i;
    }
    return n;
}

const char* rocke_ll_lds_aa_suffix(rocke_lower_t* L, const char* gname)
{
    if(!L || !L->lds_aa || !gname)
        return "";
    size_t* idx = (size_t*)rocke_arena_alloc(&L->arena, sizeof(size_t) * (L->smem_globals.len + 1));
    size_t n = ll_lds_aa_names(L, idx);
    for(size_t i = 0; i < n; i++)
    {
        if(strcmp(L->smem_globals.data[idx[i]].gname, gname) == 0)
        {
            L->lds_aa_used = true;
            long long b = ROCKE_LL_LDS_AA_BASE;
            return rocke_arena_printf(&L->arena,
                                      ", !alias.scope !%lld, !noalias !%lld",
                                      b + 1 + (long long)n + (long long)i,
                                      b + 1 + 2 * (long long)n + (long long)i);
        }
    }
    return "";
}

static void ll_lds_aa_render(rocke_lower_t* L, rocke_strbuf_t* out)
{
    size_t* idx = (size_t*)rocke_arena_alloc(&L->arena, sizeof(size_t) * (L->smem_globals.len + 1));
    size_t n = ll_lds_aa_names(L, idx);
    long long b = ROCKE_LL_LDS_AA_BASE;
    rocke_strbuf_append(out, "\n");
    rocke_strbuf_append(
        out, rocke_arena_printf(&L->arena, "!%lld = distinct !{!%lld, !\"rocke.lds\"}\n", b, b));
    for(size_t i = 0; i < n; i++)
        rocke_strbuf_append(out,
                            rocke_arena_printf(&L->arena,
                                               "!%lld = distinct !{!%lld, !%lld, !\"%s\"}\n",
                                               b + 1 + (long long)i,
                                               b + 1 + (long long)i,
                                               b,
                                               L->smem_globals.data[idx[i]].gname));
    for(size_t i = 0; i < n; i++)
        rocke_strbuf_append(out,
                            rocke_arena_printf(&L->arena,
                                               "!%lld = !{!%lld}\n",
                                               b + 1 + (long long)n + (long long)i,
                                               b + 1 + (long long)i));
    for(size_t i = 0; i < n; i++)
    {
        size_t gi = idx[i];
        int64_t lo = L->smem_offsets.data[gi];
        int64_t hi = ll_add64(L, lo, L->smem_sizes.data[gi]);
        rocke_strbuf_append(
            out,
            rocke_arena_printf(&L->arena, "!%lld = !{", b + 1 + 2 * (long long)n + (long long)i));
        int first = 1;
        for(size_t j = 0; j < n; j++)
        {
            if(j == i)
                continue;
            size_t gj = idx[j];
            int64_t lo2 = L->smem_offsets.data[gj];
            int64_t hi2 = ll_add64(L, lo2, L->smem_sizes.data[gj]);
            if(lo2 >= hi || hi2 <= lo)
            {
                rocke_strbuf_append(
                    out,
                    rocke_arena_printf(
                        &L->arena, "%s!%lld", first ? "" : ", ", b + 1 + (long long)j));
                first = 0;
            }
        }
        rocke_strbuf_append(out, "}\n");
    }
}

void rocke_ll_lds_prov_set(rocke_lower_t* L, const rocke_value_t* v, const char* gname)
{
    int rc;
    rocke_ll_lds_prov_t p;
    p.value = v;
    p.gname = gname;
    rocke_vec_push(&L->arena, &L->lds_prov, p, rc);
    if(rc != 0)
        rocke_ll_fail(L, ROCKE_ERR_OOM, "lds_prov push");
}

const char* rocke_ll_lds_prov_get(rocke_lower_t* L, const rocke_value_t* v)
{
    for(size_t i = 0; i < L->lds_prov.len; i++)
        if(L->lds_prov.data[i].value == v)
            return L->lds_prov.data[i].gname;
    return NULL;
}

const char*
    rocke_ll_emit_smem_base_ptr(rocke_lower_t* L, const char* gname, const rocke_type_t* stype)
{
    if(!L)
        return "";
    if(!gname)
        return L->smem_pool_name ? L->smem_pool_name : "";

    /* Find the offset for this global. */
    int64_t offset = 0;
    for(size_t i = 0; i < L->smem_globals.len; i++)
    {
        if(L->smem_globals.data[i].gname && strcmp(L->smem_globals.data[i].gname, gname) == 0)
        {
            if(i < L->smem_offsets.len)
                offset = L->smem_offsets.data[i];
            break;
        }
    }

    if(offset == 0)
        return L->smem_pool_name;

    /* Reuse a base pointer already computed for this allocation in the current
     * block: the byte offset is a compile-time constant, so one GEP per
     * (block, allocation) suffices and dominates all later same-block uses
     * (instructions within a block execute sequentially). Mirrors Python
     * _smem_base_cache. */
    const rocke_ll_block_t* blk = rocke_ll_current(L);
    for(size_t i = 0; i < L->smem_base_cache.len; i++)
    {
        if(L->smem_base_cache.data[i].block == blk && L->smem_base_cache.data[i].gname
           && strcmp(L->smem_base_cache.data[i].gname, gname) == 0)
            return L->smem_base_cache.data[i].base;
    }

    const char* agg_ty = rocke_ll_smem_storage_type(L, stype);
    (void)agg_ty; /* not needed for the byte-GEP */
    const char* base = rocke_ll_fresh(L, "smem_base");
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds i8, ptr addrspace(3) %s, i32 %lld",
                   base,
                   L->smem_pool_name,
                   (long long)offset);

    rocke_ll_smem_base_cache_t ent;
    ent.block = blk;
    ent.gname = gname;
    ent.base = base;
    int rc;
    rocke_vec_push(&L->arena, &L->smem_base_cache, ent, rc);
    if(rc != 0)
        rocke_ll_fail(L, ROCKE_ERR_OOM, "smem_base_cache push");
    return base;
}

/* ====================================================================== */
/* yield-stack helpers DEFINED IN CONTROL bucket -- not here.             */
/* ====================================================================== */

/* ====================================================================== */
/* Op dispatch table                                                      */
/* ====================================================================== */

rocke_ll_op_fn rocke_ll_dispatch[ROCKE_OP__COUNT];

void rocke_ll_set_handler(rocke_opcode_t opcode, rocke_ll_op_fn fn)
{
    if(opcode > ROCKE_OP_INVALID && opcode < ROCKE_OP__COUNT)
    {
        rocke_ll_dispatch[(int)opcode] = fn;
    }
}

void rocke_ll_lower_op(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L) || !op)
    {
        return;
    }
    const char* tf32_error = rocke_tf32_op_error(op);
    if(tf32_error)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", tf32_error);
    char operand_error[ROCKE_ERR_MSG_CAP];
    const rocke_status_t operand_status
        = rocke_i_operand_rules_error(op, operand_error, sizeof operand_error);
    if(operand_status != ROCKE_OK)
        rocke_ll_fail(L, operand_status, "%s", operand_error);
    rocke_opcode_t oc = op->opcode;
    rocke_ll_op_fn fn = NULL;
    if(oc > ROCKE_OP_INVALID && oc < ROCKE_OP__COUNT)
    {
        fn = rocke_ll_dispatch[(int)oc];
    }
    if(fn == NULL)
    {
        rocke_ll_fail(L,
                      ROCKE_ERR_NOTIMPL,
                      "no LLVM lowering for op %s",
                      op->name ? op->name : rocke_opcode_name(oc));
    }
    int dbg = (L->debug && op->loc) ? rocke_ll_debug_location_id(L, L->debug, op->loc) : -1;
    if(dbg < 0)
    {
        fn(L, op);
        return;
    }
    /* One op can append to several blocks and can create new ones (scf.for
     * builds a header/body/latch/exit diamond), so remember where each block
     * ended and label only what this op added. Ops with nested regions lower
     * their children first, and those keep their own tighter locations.
     * Keyed on the block pointer, not the index, because the CFG builders
     * back-patch earlier blocks. */
    size_t n_before = L->blocks.len;
    size_t marks_base = L->dbg_marks.len;
    for(size_t i = 0; i < n_before; i++)
    {
        rocke_ll_dbg_mark_t m;
        m.block = L->blocks.data[i];
        m.len = L->blocks.data[i]->lines.len;
        int rc;
        rocke_vec_push(&L->arena, &L->dbg_marks, m, rc);
        if(rc != 0)
        {
            rocke_ll_fail(L, ROCKE_ERR_OOM, "debug marks");
        }
    }
    fn(L, op);
    for(size_t i = 0; i < L->blocks.len; i++)
    {
        rocke_ll_block_t* blk = L->blocks.data[i];
        size_t start = 0;
        for(size_t j = marks_base; j < L->dbg_marks.len; j++)
        {
            if(L->dbg_marks.data[j].block == blk)
            {
                start = L->dbg_marks.data[j].len;
                break;
            }
        }
        rocke_ll_debug_annotate(L, blk, start, dbg);
    }
    L->dbg_marks.len = marks_base;
}

void rocke_ll_lower_region(rocke_lower_t* L, const rocke_region_t* region)
{
    if(!L || !region)
    {
        return;
    }
    for(int i = 0; i < region->num_ops && rocke_ll_live(L); i++)
    {
        rocke_ll_lower_op(L, region->ops[i]);
    }
}

/* Build the dispatch table once: call every per-bucket registration hook. */
static void ll_register_all(void)
{
    memset(rocke_ll_dispatch, 0, sizeof rocke_ll_dispatch);
    rocke_ll_register_arith();
    rocke_ll_register_convert();
    rocke_ll_register_mem();
    rocke_ll_register_mma();
    rocke_ll_register_crosslane();
    rocke_ll_register_vector();
}

/* ====================================================================== */
/* finalize trailers (Python _param_attrs / _format_agpr_alloc)           */
/* ====================================================================== */

const char* rocke_ll_param_attrs(rocke_lower_t* L, const rocke_param_t* p)
{
    if(!L || !p)
    {
        return "";
    }
    if(!p->type || p->type->kind != ROCKE_TYPE_PTR)
    {
        return "";
    }
    char buf[256];
    size_t w = 0;
    buf[0] = '\0';
#define LL_APPEND_ATTR(txt)                                                      \
    do                                                                           \
    {                                                                            \
        int _n = snprintf(buf + w, sizeof buf - w, "%s%s", w ? " " : "", (txt)); \
        if(_n > 0)                                                               \
        {                                                                        \
            w += (size_t)_n;                                                     \
        }                                                                        \
    } while(0)
    if(rocke_attr_get_bool(&p->attrs, "noalias", false))
        LL_APPEND_ATTR("noalias");
    if(rocke_attr_get_bool(&p->attrs, "readonly", false))
        LL_APPEND_ATTR("readonly");
    if(rocke_attr_get_bool(&p->attrs, "writeonly", false))
        LL_APPEND_ATTR("writeonly");
    if(rocke_attr_get_bool(&p->attrs, "nocapture", true))
        LL_APPEND_ATTR("nocapture");
    if(rocke_attr_get_bool(&p->attrs, "nonnull", false))
        LL_APPEND_ATTR("nonnull");
    int64_t align = 0;
    if(rocke_attr_get_int(&p->attrs, "align", &align))
    {
        char a[48];
        snprintf(a, sizeof a, "align %lld", (long long)align);
        LL_APPEND_ATTR(a);
    }
    int64_t deref = 0;
    if(rocke_attr_get_int(&p->attrs, "dereferenceable", &deref))
    {
        char d[64];
        snprintf(d, sizeof d, "dereferenceable(%lld)", (long long)deref);
        LL_APPEND_ATTR(d);
    }
#undef LL_APPEND_ATTR
    if(w == 0)
    {
        return "";
    }
    return rocke_arena_printf(&L->arena, " %s", buf);
}

const char* rocke_ll_format_agpr_alloc(rocke_lower_t* L, const rocke_attr_value_t* v)
{
    if(!L || !v)
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "agpr_alloc must be a (min, max) pair");
    }
    long lo = 0, hi = 0;
    if(v->kind == ROCKE_ATTR_STR)
    {
        const char* text = v->u.s;
        if(!text || !*text)
        {
            rocke_ll_fail(
                L, ROCKE_ERR_VALUE, "agpr_alloc string must be 'min,max', not empty/'none'");
        }
        /* skip leading ws */
        while(*text == ' ' || *text == '\t')
        {
            text++;
        }
        if(strncmp(text, "none", 4) == 0 || strncmp(text, "None", 4) == 0)
        {
            rocke_ll_fail(
                L, ROCKE_ERR_VALUE, "agpr_alloc string must be 'min,max', not empty/'none'");
        }
        const char* comma = strchr(text, ',');
        if(!comma)
        {
            rocke_ll_fail(L, ROCKE_ERR_VALUE, "agpr_alloc must contain two unsigned integers");
        }
        lo = strtol(text, NULL, 10);
        hi = strtol(comma + 1, NULL, 10);
    }
    else if(v->kind == ROCKE_ATTR_INT_LIST && v->u.ilist.count == 2)
    {
        /* A two-element list of bare ints (the (min, max) pair). */
        lo = (long)v->u.ilist.ints[0];
        hi = (long)v->u.ilist.ints[1];
    }
    else if(v->kind == ROCKE_ATTR_LIST && v->u.list.count == 2)
    {
        /* A two-element list of int maps; tolerate by reading [0]/[1] ints. */
        const rocke_attr_value_t* e0 = rocke_attr_get(v->u.list.items[0], "value");
        const rocke_attr_value_t* e1 = rocke_attr_get(v->u.list.items[1], "value");
        lo = (e0 && e0->kind == ROCKE_ATTR_INT) ? (long)e0->u.i : 0;
        hi = (e1 && e1->kind == ROCKE_ATTR_INT) ? (long)e1->u.i : 0;
    }
    else if(v->kind == ROCKE_ATTR_INT)
    {
        lo = hi = (long)v->u.i;
    }
    else
    {
        rocke_ll_fail(
            L, ROCKE_ERR_VALUE, "agpr_alloc must be a (min, max) pair or 'min,max' string");
    }
    if(lo < 0 || hi < 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "agpr_alloc values must be unsigned");
    }
    if(lo > hi)
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "agpr_alloc min must be <= max");
    }
    return rocke_arena_printf(&L->arena, "%ld,%ld", lo, hi);
}

/* gfx1250 workgroup-cluster shape; mirrors Python ir.check_cluster_dims (same
 * limits and messages) behind the cluster-launch + llvm23 gate. The backend copies
 * the attribute to the code-object .cluster_dims metadata unchecked. */
#define ROCKE_LL_MAX_CLUSTER_DIM 15
#define ROCKE_LL_MAX_CLUSTER_WORKGROUPS 16

static const char* rocke_ll_format_cluster_dims(rocke_lower_t* L, const rocke_attr_value_t* v)
{
    rocke_ll_require_llvm23_target_fact(L, "cluster_dims", ROCKE_LL_FACT_CLUSTER_LAUNCH);
    if(!v || v->kind != ROCKE_ATTR_INT_LIST || v->u.ilist.count != 3)
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "cluster_dims must be three integers (x, y, z)");
    }
    const long long x = (long long)v->u.ilist.ints[0];
    const long long y = (long long)v->u.ilist.ints[1];
    const long long z = (long long)v->u.ilist.ints[2];
    if(x < 1 || y < 1 || z < 1 || x > ROCKE_LL_MAX_CLUSTER_DIM || y > ROCKE_LL_MAX_CLUSTER_DIM
       || z > ROCKE_LL_MAX_CLUSTER_DIM)
    {
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "cluster_dims (%lld, %lld, %lld): each dimension must be in 1..%d",
                      x,
                      y,
                      z,
                      ROCKE_LL_MAX_CLUSTER_DIM);
    }
    if(x * y * z > ROCKE_LL_MAX_CLUSTER_WORKGROUPS)
    {
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "cluster_dims (%lld, %lld, %lld): %lld workgroups exceeds the "
                      "cluster limit of %d",
                      x,
                      y,
                      z,
                      x * y * z,
                      ROCKE_LL_MAX_CLUSTER_WORKGROUPS);
    }
    return rocke_arena_printf(&L->arena, "%lld,%lld,%lld", x, y, z);
}

static const char* rocke_ll_scheduler_strategy(rocke_lower_t* L, const rocke_attr_value_t* v)
{
    if(!v || v->kind != ROCKE_ATTR_STR || !v->u.s)
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "scheduler_strategy must be a string");
    }
    const char* strategy = v->u.s;
    char why[ROCKE_ERR_MSG_CAP];
    if(rocke_scheduler_strategy_reason(strategy, why, sizeof why))
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", why);
    return strategy;
}

/* ====================================================================== */
/* finalize (Python finalize)                                             */
/* ====================================================================== */

void rocke_ll_finalize(rocke_lower_t* L, rocke_strbuf_t* out)
{
    if(!L || !out)
    {
        return;
    }
    /* Terminate the current block with ret void. */
    rocke_ll_block_t* cur = rocke_ll_current(L);
    if(cur && !cur->terminated)
    {
        rocke_ll_block_emit(L, cur, " ret void");
        cur->terminated = true;
    }

    const char* dl = L->backend ? L->backend->datalayout : ROCKE_LL_DATALAYOUT;
    const char* tr = L->backend ? L->backend->triple : ROCKE_LL_TRIPLE;
    rocke_strbuf_appendf(out, "target datalayout = \"%s\"\n", dl ? dl : "");
    rocke_strbuf_appendf(out, "target triple = \"%s\"\n", tr ? tr : "");
    rocke_strbuf_append(out, "\n");

    /* smem pool: a single unified addrspace(3) global backing all smem allocations.
     * The pool alignment bounds every segment alignment (an access claims at
     * most the pool alignment; see rocke_ll_lds_access_align). */
    /* Python emits the pool global when _smem_globals is non-empty, and it clears
     * that list only when every allocation is dead. A pool of used allocations
     * that are all zero bytes (a block_size 0 sampler) is therefore emitted as
     * `[0 x i8]`, so the gate is "some allocation is used", not size > 0. */
    bool pool_has_used_alloc = false;
    for(size_t i = 0; i < L->smem_live.len; i++)
    {
        if(L->smem_live.data[i])
        {
            pool_has_used_alloc = true;
            break;
        }
    }
    if(L->smem_globals.len > 0 && L->smem_pool_name && pool_has_used_alloc)
    {
        rocke_strbuf_appendf(out,
                             "%s = internal unnamed_addr addrspace(3) "
                             "global [%lld x i8] poison, align %d\n",
                             L->smem_pool_name,
                             (long long)L->smem_pool_size,
                             ROCKE_SMEM_POOL_ALIGN);
        rocke_strbuf_append(out, "\n");
    }

    /* The GPU-check word, when a gpu_checked_value failure path stores to it:
     * zero at load, read and cleared by the host after the launch. */
    if(L->gpu_check_word)
    {
        rocke_strbuf_appendf(out,
                             "@%s = protected addrspace(1) externally_initialized global i32 0, "
                             "align 4\n",
                             L->gpu_check_word);
        rocke_strbuf_append(out, "\n");
    }

    /* Needed intrinsic declarations, in the flavor's resolved table order
     * (then dynamic decls). This mirrors finalize iterating self._decls in
     * insertion order: _decls_for_flavor only replaces the text of base keys,
     * so every key keeps its base-table position and takes the text the
     * flavor resolves (rocke_ll_decl_at). */
    bool any_need = false;
    for(int i = 0; i < ROCKE_LL_INTRINSIC_DECLS_COUNT; i++)
    {
        rocke_ll_decl_t d = rocke_ll_decl_at(L->flavor, i);
        if(ll_need_has(L, d.key))
        {
            rocke_strbuf_appendf(out, "%s\n", d.decl);
            any_need = true;
        }
    }
    /* The matrix-call declarations follow the base keys, as in Python. */
    for(int i = 0; const char* key = rocke_ll_matrix_decl_key_at(i); i++)
    {
        if(ll_need_has(L, key))
        {
            rocke_strbuf_appendf(out, "%s\n", rocke_ll_decl_text(L->flavor, key));
            any_need = true;
        }
    }
    /* Dynamic decls not in either static table. */
    for(size_t i = 0; i < L->dyn_decls.len; i++)
    {
        const char* k = L->dyn_decls.data[i].key;
        if(!ll_need_has(L, k))
        {
            continue;
        }
        if(ll_resolve_decl(L, k) == L->dyn_decls.data[i].decl && ll_resolve_decl(L, k) != NULL)
        {
            /* only emit if not already covered by a static table row */
            bool in_static = false;
            for(int j = 0; j < ROCKE_LL_INTRINSIC_DECLS_COUNT; j++)
            {
                if(strcmp(ROCKE_LL_INTRINSIC_DECLS[j].key, k) == 0)
                {
                    in_static = true;
                    break;
                }
            }
            if(!in_static)
            {
                rocke_strbuf_appendf(out, "%s\n", L->dyn_decls.data[i].decl);
                any_need = true;
            }
        }
    }
    if(any_need)
    {
        rocke_strbuf_append(out, "\n");
    }

    /* Function header. */
    rocke_strbuf_appendf(out, "define amdgpu_kernel void @%s(", L->kernel ? L->kernel->name : "");
    if(L->kernel)
    {
        for(int i = 0; i < L->kernel->num_params; i++)
        {
            const rocke_param_t* p = L->kernel->params[i];
            const char* tstr = rocke_ll_param_llvm_type(L, p);
            const char* attrs = rocke_ll_param_attrs(L, p);
            rocke_strbuf_appendf(out, "%s%s%s %%%s", i ? ", " : "", tstr, attrs, p->name);
        }
    }
    if(rocke_ll_debug_has_locations(L->debug))
    {
        rocke_strbuf_appendf(out, ") #0 !dbg !%d {\n", L->debug->subprogram_id);
    }
    else
    {
        rocke_strbuf_append(out, ") #0 {\n");
    }

    for(size_t i = 0; i < L->blocks.len; i++)
    {
        const rocke_ll_block_t* blk = L->blocks.data[i];
        rocke_strbuf_appendf(out, "%s:\n", blk->label);
        for(size_t j = 0; j < blk->lines.len; j++)
        {
            rocke_strbuf_appendf(out, "%s\n", blk->lines.data[j]);
        }
    }
    rocke_strbuf_append(out, "}\n\n");

    /* attributes #0. */
    int64_t max_wg = 256;
    {
        char wg_msg[256];
        wg_msg[0] = '\0';
        if(L->kernel
           && rocke_kernel_max_workgroup_size_checked(L->kernel, &max_wg, wg_msg, sizeof wg_msg)
                  != ROCKE_OK)
            rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", wg_msg);
    }
    const rocke_arch_target_t* target = rocke_arch_target_from_gfx(L->backend->gfx);
    if(target == NULL)
        rocke_ll_fail(L, ROCKE_ERR_KEY, "arch metadata not present for %s", L->backend->gfx);
    int64_t min_wg = target->wave_size < max_wg ? target->wave_size : max_wg;
    rocke_strbuf_append(out, "attributes #0 = { ");
    rocke_strbuf_append(out, "\"uniform-work-group-size\"=\"true\" ");
    rocke_strbuf_appendf(
        out, "\"amdgpu-flat-work-group-size\"=\"%lld,%lld\"", (long long)min_wg, (long long)max_wg);

    if(L->kernel)
    {
        const rocke_attr_value_t* scheduler
            = rocke_attr_get(&L->kernel->attrs, "scheduler_strategy");
        if(scheduler)
        {
            rocke_strbuf_appendf(out,
                                 " \"amdgpu-sched-strategy\"=\"%s\"",
                                 rocke_ll_scheduler_strategy(L, scheduler));
        }
        /* waves_per_eu mirrors the Python lowerer: a bare int N emits "N,N",
         * a 2-element tuple (lo,hi) -- serialized as the INT_LIST l:[ i:lo, i:hi ]
         * -- emits "lo,hi". */
        const rocke_attr_value_t* wpe_v = rocke_attr_get(&L->kernel->attrs, "waves_per_eu");
        if(wpe_v && wpe_v->kind == ROCKE_ATTR_INT)
        {
            long long n = (long long)wpe_v->u.i;
            rocke_strbuf_appendf(out, " \"amdgpu-waves-per-eu\"=\"%lld,%lld\"", n, n);
        }
        else if(wpe_v && wpe_v->kind == ROCKE_ATTR_INT_LIST && wpe_v->u.ilist.count == 2)
        {
            rocke_strbuf_appendf(out,
                                 " \"amdgpu-waves-per-eu\"=\"%lld,%lld\"",
                                 (long long)wpe_v->u.ilist.ints[0],
                                 (long long)wpe_v->u.ilist.ints[1]);
        }
        const rocke_attr_value_t* agpr = rocke_attr_get(&L->kernel->attrs, "agpr_alloc");
        if(agpr)
        {
            const char* fa = rocke_ll_format_agpr_alloc(L, agpr);
            rocke_strbuf_appendf(out, " \"amdgpu-agpr-alloc\"=\"%s\"", fa);
        }
        const rocke_attr_value_t* cluster = rocke_attr_get(&L->kernel->attrs, "cluster_dims");
        if(cluster)
        {
            rocke_strbuf_appendf(
                out, " \"amdgpu-cluster-dims\"=\"%s\"", rocke_ll_format_cluster_dims(L, cluster));
        }
    }
    rocke_strbuf_append(out, " norecurse nounwind }\n");

    /* Python finalize does "\n".join(out) with a trailing "" element, so the
     * file ends in a single newline; when the fp-atomic metadata is present it
     * is preceded by a blank line (out.append("") before "!1 = !{}"). */
    if(L->needs_fp_atomic_md)
    {
        rocke_strbuf_append(out, "\n!1 = !{}\n");
    }
    if(L->needs_av_scope_md)
    {
        rocke_strbuf_append(out, "\n!3 = !{!\"agent\"}\n");
    }
    if(L->needs_nontemporal_md)
    {
        rocke_strbuf_append(out, "\n!5 = !{i32 1}\n");
    }
    if(L->lds_aa_used)
    {
        ll_lds_aa_render(L, out);
    }
    if(L->debug)
    {
        rocke_ll_debug_render(L, L->debug, out);
    }
}

/* ====================================================================== */
/* Public entry points (Python lower_kernel_to_llvm)                      */
/* ====================================================================== */

/* Run the lowering against an initialized lowerer `L`. On any failure the
 * per-op handlers (and the spine helpers) raise via rocke_ll_fail -> throw, so
 * this body has no in-band error returns; success produces the heap-owned IR
 * text in *out_text. The caller owns L.arena and destroys it on both paths. */
static void ll_lower_into(rocke_lower_t* L,
                          const rocke_kernel_def_t* kernel,
                          rocke_llvm_flavor_t flavor,
                          const char* arch,
                          char** out_text)
{
    /* Resolve flavor. */
    L->flavor = (flavor == ROCKE_LLVM_FLAVOR_AUTO) ? ll_resolve_flavor() : flavor;
    if(!rocke_llvm_flavor_is_known(L->flavor))
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "unknown LLVM flavor");
    }

    /* Resolve ISA backend. */
    rocke_status_t bst = ROCKE_OK;
    const rocke_ll_isa_backend_t* row = rocke_ll_backend_for(arch, &bst);
    if(row == NULL || bst != ROCKE_OK)
    {
        if(arch == NULL)
        {
            rocke_ll_fail(L, ROCKE_ERR_VALUE, ROCKE_NO_TARGET_REASON);
        }
        rocke_ll_fail(L, bst != ROCKE_OK ? bst : ROCKE_ERR_KEY, "unknown arch backend %s", arch);
    }
    /* The lane's mode is read here, once, so a misspelled ROCKE_ARCH_DOMAIN
     * fails every lowering and not only one that demands an intrinsic -- the
     * same check lower_kernel_to_llvm makes on the Python side. Reading it per
     * demand let one bad value pass or fail depending on what the kernel asked
     * for, and parsed the environment again for every distinct intrinsic. */
    {
        char msg[ROCKE_ERR_MSG_CAP];
        if(rocke_arch_domain_mode(
               getenv(ROCKE_ARCH_DOMAIN_ENV), &L->arch_domain_mode, msg, sizeof msg)
           != ROCKE_OK)
        {
            rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", msg);
        }
    }
    /* This lowering's own copy of the target's row, with the triple and the
     * AMDGPU datalayout filled in. The datalayout is FLAVOR-KEYED (Python
     * backend.datalayout(flavor) via _datalayout_for_flavor): the p8 field
     * drifts between LLVM20 and LLVM22. Copying keeps the shared per-arch rows
     * read-only, so lowerings for different targets or flavors never see each
     * other's fill-in. */
    L->backend_resolved = *row;
    L->backend_resolved.datalayout = rocke_ll_datalayout_for_flavor(L->flavor);
    L->backend_resolved.triple = ROCKE_LL_TRIPLE;
    L->backend = &L->backend_resolved;

    /* Debug metadata is opt-in: the kernel carries `debug_info` only when it was
     * built with location capture on, and an op's @loc rides the same
     * serialization, so the engine sees exactly what the Python lowerer sees. */
    const rocke_attr_value_t* dbg_attr = rocke_attr_get(&kernel->attrs, "debug_info");
    if(dbg_attr
       && ((dbg_attr->kind == ROCKE_ATTR_BOOL && dbg_attr->u.b)
           || (dbg_attr->kind == ROCKE_ATTR_INT && dbg_attr->u.i)))
    {
        L->debug = rocke_ll_debug_create(L, kernel->name);
    }
    /* Entry block (ll_make_block raises on OOM). */
    ll_make_block(L, "entry");

    /* Pre-pass + lowering. */
    rocke_ll_collect_smem(L, kernel->body);
    rocke_ll_compute_smem_layout(L);
    rocke_ll_lower_region(L, kernel->body);

    rocke_strbuf_t sb;
    if(rocke_strbuf_init(&sb, 4096) != 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "out buffer");
    }
    /* finalize raises (rocke_ll_fail -> throw) on OOM; free `sb` before the
     * exception propagates so the throw path does not leak its heap buffer.
     * Codegen-neutral: the success path is unchanged. */
    try
    {
        rocke_ll_finalize(L, &sb);
    }
    catch(...)
    {
        rocke_strbuf_free(&sb);
        throw;
    }
    if(sb.oom)
    {
        rocke_strbuf_free(&sb);
        rocke_ll_fail(L, ROCKE_ERR_OOM, "finalize OOM");
    }
    char* text = rocke_strbuf_detach(&sb);
    if(text == NULL)
    {
        /* empty builder -> hand back an empty heap string */
        text = (char*)malloc(1);
        if(text == NULL)
        {
            rocke_ll_fail(L, ROCKE_ERR_OOM, "detach");
        }
        text[0] = '\0';
    }
    *out_text = text;
}

static rocke_status_t ll_lower_kernel_to_llvm_ex_impl(const rocke_kernel_def_t* kernel,
                                                      rocke_llvm_flavor_t flavor,
                                                      const char* arch,
                                                      char** out_text,
                                                      char* err,
                                                      size_t err_cap)
{
    if(out_text)
    {
        *out_text = NULL;
    }
    if(err && err_cap > 0)
    {
        err[0] = '\0';
    }
    if(!kernel || !out_text)
    {
        return ROCKE_ERR_VALUE;
    }

    /* Build the dispatch table (idempotent across calls). */
    ll_register_all();

    rocke_lower_t L;
    memset(&L, 0, sizeof L);
    if(rocke_arena_init(&L.arena, 0) != 0)
    {
        return ROCKE_ERR_OOM;
    }
    L.kernel = kernel;
    L.status = ROCKE_OK;
    L.err = (char*)rocke_arena_calloc(&L.arena, ROCKE_ERR_MSG_CAP);
    L.unroll_elide_sync_op = NULL;
    L.needs_fp_atomic_md = false;
    L.needs_av_scope_md = false;
    L.needs_nontemporal_md = false;
    L.arch_domain_mode = ROCKE_ARCH_DOMAIN_WARN; /* replaced by ll_lower_into */
    rocke_vec_init(&L.blocks);
    rocke_vec_init(&L.needs);
    rocke_vec_init(&L.dyn_decls);
    rocke_vec_init(&L.smem_globals);
    rocke_vec_init(&L.smem_names);
    rocke_vec_init(&L.smem_offsets);
    rocke_vec_init(&L.smem_sizes);
    rocke_vec_init(&L.smem_live);
    rocke_vec_init(&L.lds_prov);
    rocke_vec_init(&L.loop_header_names);
    L.lds_aa = rocke_attr_get_bool(&kernel->attrs, "lds_alias_scopes", false);
    L.lds_aa_used = false;
    L.smem_pool_size = 0;
    L.smem_pool_name = NULL;
    L.gpu_check_word = NULL;
    rocke_vec_init(&L.yield_stack);
    rocke_vec_init(&L.dbg_marks);

    /* A failure anywhere in lowering raises a ckc::Error; catch it here so the
     * arena is always destroyed, then translate it into the legacy status code +
     * caller `err` buffer (keeping the extern "C" ABI unchanged). */
    try
    {
        ll_lower_into(&L, kernel, flavor, arch, out_text);
        rocke_arena_destroy(&L.arena);
        return ROCKE_OK;
    }
    catch(const ckc::Error& e)
    {
        if(err && err_cap > 0)
        {
            snprintf(err, err_cap, "%s", e.what());
        }
        rocke_arena_destroy(&L.arena);
        return e.code();
    }
    catch(const std::bad_alloc& e)
    {
        if(err && err_cap > 0)
        {
            snprintf(err, err_cap, "%s", e.what());
        }
        rocke_arena_destroy(&L.arena);
        return ROCKE_ERR_OOM;
    }
    catch(const std::exception& e)
    {
        if(err && err_cap > 0)
        {
            snprintf(err, err_cap, "%s", e.what());
        }
        rocke_arena_destroy(&L.arena);
        return ROCKE_ERR_VALUE;
    }
    catch(...)
    {
        if(err && err_cap > 0)
        {
            snprintf(err, err_cap, "%s", "unknown C++ exception at extern \"C\" boundary");
        }
        rocke_arena_destroy(&L.arena);
        return ROCKE_ERR_VALUE;
    }
}

} /* namespace ckc */

rocke_status_t rocke_lower_kernel_to_llvm_ex(const rocke_kernel_def_t* kernel,
                                             rocke_llvm_flavor_t flavor,
                                             const char* arch,
                                             char** out_text,
                                             char* err,
                                             size_t err_cap)
{
    return ckc::ll_lower_kernel_to_llvm_ex_impl(kernel, flavor, arch, out_text, err, err_cap);
}

rocke_status_t rocke_lower_kernel_to_llvm(const rocke_kernel_def_t* kernel,
                                          rocke_llvm_flavor_t flavor,
                                          const char* arch,
                                          char** out_text)
{
    return rocke_lower_kernel_to_llvm_ex(kernel, flavor, arch, out_text, NULL, 0);
}
