// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * rocke/isa_backend.c -- C99 port of rocke.core.isa.backend.
 *
 * See rocke/isa_backend.h for the Python -> C mapping. This file binds to the
 * frozen IR contract (rocke/ir.h) for the WMMA spec types and emits via
 * rocke_strbuf. It carries hardware facts only (no IR graph allocation), so it
 * does not need a builder arena.
 */
#include "rocke/isa_backend.h"

#include <stdio.h>
#include <string.h>

#include "rocke/arch_target.h"
#include "rocke/llvm_profile_internal.h"

/* ================================ registry ============================== */

/* gfx -> backend descriptor, one row per target whose arch_specs.json row holds
 * facts of its own (Python BACKEND_REGISTRY). A target whose row takes its facts
 * from a generic target resolves through that generic's row under its own name
 * (registry_row_for). Adding a CDNA gfx is one row here. vmcnt_bits records
 * arch.vmcnt_bits, the hardware width of the s_waitcnt VMCNT field; the lowerer
 * keys future divergence on it. The wired CDNA targets all share the gfx9/10
 * split waitcnt layout and its 6-bit VMCNT field. */
typedef struct registry_row
{
    const char* gfx;
    rocke_isa_kind_t kind;
    int vmcnt_bits;
    uint32_t word3;
    rocke_waitcnt_layout_t waitcnt;
    int wave_size;
} registry_row_t;

static const registry_row_t REGISTRY[] = {
    {"gfx908", ROCKE_ISA_GFX9_MFMA, 6, ROCKE_BUFFER_RSRC_WORD3_CDNA, ROCKE_WAITCNT_GFX9_10, 64},
    {"gfx90a", ROCKE_ISA_GFX9_MFMA, 6, ROCKE_BUFFER_RSRC_WORD3_CDNA, ROCKE_WAITCNT_GFX9_10, 64},
    {"gfx942", ROCKE_ISA_GFX9_MFMA, 6, ROCKE_BUFFER_RSRC_WORD3_CDNA, ROCKE_WAITCNT_GFX9_10, 64},
    {"gfx950", ROCKE_ISA_GFX950, 6, ROCKE_BUFFER_RSRC_WORD3_CDNA, ROCKE_WAITCNT_GFX9_10, 64},
    {"gfx10-3-generic",
     ROCKE_ISA_GFX103_RDNA,
     6,
     ROCKE_BUFFER_RSRC_WORD3_RDNA,
     ROCKE_WAITCNT_GFX9_10,
     32},
    {"gfx11-generic",
     ROCKE_ISA_GFX11_RDNA,
     6,
     ROCKE_BUFFER_RSRC_WORD3_RDNA,
     ROCKE_WAITCNT_GFX11,
     32},
    {"gfx12-generic",
     ROCKE_ISA_GFX12_RDNA,
     6,
     ROCKE_BUFFER_RSRC_WORD3_RDNA,
     ROCKE_WAITCNT_GFX11,
     32},
    /* gfx1250: a CDNA part on the GFX12 programming model (wave32, WMMA-only).
     * The RDNA SRD word3 and gfx11 waitcnt layout are inherited placeholders,
     * as in Python's Gfx1250Backend; the gfx1250 57-bit SRD is deferred, and
     * the waitcnt layout is moot because gfx1250 emits split counters rather
     * than the monolithic s_waitcnt. */
    {"gfx1250", ROCKE_ISA_GFX1250, 6, ROCKE_BUFFER_RSRC_WORD3_RDNA, ROCKE_WAITCNT_GFX11, 32},
};
static const int REGISTRY_N = (int)(sizeof(REGISTRY) / sizeof(REGISTRY[0]));

static const registry_row_t* registry_find(const char* gfx)
{
    int i;
    if(gfx == NULL)
    {
        return NULL;
    }
    for(i = 0; i < REGISTRY_N; ++i)
    {
        if(strcmp(REGISTRY[i].gfx, gfx) == 0)
        {
            return &REGISTRY[i];
        }
    }
    return NULL;
}

/* The row gfx lowers through: its own, else the row of the generic target its
 * arch_specs.json row points at (Python _backend_class / listed_arch_for). */
static const registry_row_t* registry_row_for(const char* gfx)
{
    const registry_row_t* own = registry_find(gfx);
    return own != NULL ? own : registry_find(rocke_arch_facts_of(gfx));
}

static bool has_backend_row(const char* gfx)
{
    return registry_row_for(gfx) != NULL;
}

/* Python _no_backend: "no ISA backend registered for '<gfx>'; known: [...]",
 * where known lists every known arch registry_row_for resolves, in
 * rocke_known_arches order.
 *
 * The text goes in a per-thread buffer because *err hands the caller a pointer
 * that must stay valid until it reads it; a shared buffer would let a miss on
 * another thread rewrite it first. It stays valid until this thread's next miss.
 * 1024 bytes holds the message for every known arch with room to spare; only an
 * absurdly long `gfx` would be cut. The ctest rocke_isa_backend_targets compares
 * the whole text with Python's, so a known list that outgrew the buffer fails
 * there instead of being cut silently. */
static const char* no_backend_message(const char* gfx)
{
    static thread_local char message[1024];
    int wrote;
    size_t pos;

    if(gfx != NULL)
    {
        wrote = snprintf(
            message, sizeof(message), "no ISA backend registered for '%s'; known: ", gfx);
    }
    else
    {
        wrote = snprintf(message, sizeof(message), "no ISA backend registered for None; known: ");
    }
    pos = wrote > 0 ? (size_t)wrote : 0;
    if(pos < sizeof(message))
    {
        rocke_known_arch_list_repr(message + pos, sizeof(message) - pos, has_backend_row);
    }
    return message;
}

rocke_isa_backend_t rocke_backend_for(const char* gfx, const char** err)
{
    rocke_isa_backend_t be;
    const registry_row_t* row;

    memset(&be, 0, sizeof(be));
    be.valid = false;

    row = registry_row_for(gfx);
    if(row == NULL)
    {
        if(err != NULL)
        {
            *err = no_backend_message(gfx);
        }
        return be;
    }
    be.kind = row->kind;
    /* The target's own name, in static storage: the row's for a registered
     * target, the arch registry's for one resolved through its generic. */
    be.gfx = strcmp(row->gfx, gfx) == 0 ? row->gfx : rocke_arch_target_from_gfx(gfx)->gfx;
    be.vmcnt_bits = row->vmcnt_bits;
    be.buffer_rsrc_word3 = row->word3;
    be.waitcnt_layout = row->waitcnt;
    be.wave_size = row->wave_size;
    be.valid = true;
    if(err != NULL)
    {
        *err = NULL;
    }
    return be;
}

bool rocke_backend_is_known(const char* gfx)
{
    return registry_row_for(gfx) != NULL;
}

/* =========================== MMA catalog gate =========================== */

/* The op_ids of the two K=128 f8f6f4 builder methods, each with the catalog
 * row of the same instruction (Python BUILDER_ONLY_MMA_OP_IDS). Their A and B
 * formats are op attributes, so no catalog row of their own can state them; the
 * gate admits them on a target whose catalog lists that row.
 * TODO: make these builder aliases that emit the per-format catalog op_ids, then
 * delete this table. */
typedef struct builder_only_mma_op
{
    const char* op_id;
    const char* listed_as;
} builder_only_mma_op_t;

static const builder_only_mma_op_t BUILDER_ONLY_MMA_OP_IDS[] = {
    {"mfma_scale_f32_16x16x128_f8f6f4", "mfma_f32_16x16x128_fp8"},
    {"mfma_f32_16x16x128_fp4fp6fp8", "mfma_f32_16x16x128_fp8"},
};

/* The catalog row whose presence admits `op_id`: its builder-only row, else
 * op_id itself. */
static const char* catalog_row_admitting(const char* op_id)
{
    for(const builder_only_mma_op_t& builder_only : BUILDER_ONLY_MMA_OP_IDS)
        if(strcmp(op_id, builder_only.op_id) == 0)
            return builder_only.listed_as;
    return op_id;
}

bool rocke_isa_mma_catalog_refusal(const char* gfx, const char* op_id, char* out, size_t cap)
{
    const rocke_arch_target_t* target = gfx ? rocke_arch_target_from_gfx(gfx) : NULL;
    if(target && rocke_mma_catalog_by_op_id(&target->mma, catalog_row_admitting(op_id)))
        return false;
    snprintf(out,
             cap,
             "tile.%s is not available on %s: its MMA catalog does not list it",
             op_id,
             gfx ? gfx : "(unknown)");
    return true;
}

/* ============================ module preamble =========================== */

const char* rocke_isa_triple(const rocke_isa_backend_t* be)
{
    (void)be; /* shared across all wired targets */
    return ckc::ROCKE_LL_TRIPLE;
}

/* Python backend.datalayout(llvm_flavor) -> _datalayout_for_flavor. The ISA
 * adapter delegates to the shared profile resolver; an unknown lane returns
 * NULL rather than silently choosing a structural profile. */
const char* rocke_isa_datalayout_for_flavor(const rocke_isa_backend_t* be,
                                            rocke_llvm_flavor_t flavor)
{
    (void)be; /* shared across all wired targets; only the profile drives it */
    return ckc::rocke_ll_datalayout_for_flavor(flavor);
}

const char* rocke_isa_datalayout(const rocke_isa_backend_t* be)
{
    /* Flavor-agnostic accessor: historical shared form (LLVM20). Flavor-keyed
     * callers use rocke_isa_datalayout_for_flavor. */
    return rocke_isa_datalayout_for_flavor(be, ROCKE_LLVM_FLAVOR_LLVM20);
}

/* Python backend.module_preamble(llvm_flavor): the two leading IR lines, with
 * the datalayout keyed by flavor and the (flavor-invariant) triple. */
int rocke_isa_module_preamble_for_flavor(const rocke_isa_backend_t* be,
                                         rocke_llvm_flavor_t flavor,
                                         rocke_strbuf_t* out)
{
    if(out == NULL)
    {
        return -1;
    }
    rocke_strbuf_clear(out);
    const char* datalayout = rocke_isa_datalayout_for_flavor(be, flavor);
    if(datalayout == NULL)
    {
        return -1;
    }
    if(rocke_strbuf_appendf(out,
                            "target datalayout = \"%s\"\ntarget triple = \"%s\"",
                            datalayout,
                            rocke_isa_triple(be))
       != 0)
    {
        return -1;
    }
    return 0;
}

int rocke_isa_module_preamble(const rocke_isa_backend_t* be, rocke_strbuf_t* out)
{
    return rocke_isa_module_preamble_for_flavor(be, ROCKE_LLVM_FLAVOR_LLVM20, out);
}

uint32_t rocke_isa_buffer_rsrc_word3(const rocke_isa_backend_t* be)
{
    if(be == NULL || !be->valid)
    {
        return ROCKE_BUFFER_RSRC_WORD3_CDNA; /* base-class default */
    }
    return be->buffer_rsrc_word3;
}

/* =============================== s_waitcnt ============================== */

/* min(max(v,0),hi) for non-negative clamp; v<0 means "no wait" => hi. */
static int waitcnt_clamp(int v, int hi)
{
    if(v < 0)
    {
        return hi; /* "no wait" => field maximum */
    }
    if(v > hi)
    {
        return hi; /* clamp to field maximum (never wrap) */
    }
    return v;
}

int rocke_encode_waitcnt_gfx9_10(int vmcnt, int expcnt, int lgkmcnt)
{
    int vm_b = waitcnt_clamp(vmcnt, 0x3F);
    int ec_b = waitcnt_clamp(expcnt, 0x7);
    int lk_b = waitcnt_clamp(lgkmcnt, 0xF);
    int vm_lo = vm_b & 0xF;
    int vm_hi = (vm_b >> 4) & 0x3;
    return vm_lo | (ec_b << 4) | (lk_b << 8) | (vm_hi << 14);
}

int rocke_encode_waitcnt_gfx11(int vmcnt, int expcnt, int lgkmcnt)
{
    int vm_b = waitcnt_clamp(vmcnt, 0x3F);
    int ec_b = waitcnt_clamp(expcnt, 0x7);
    int lk_b = waitcnt_clamp(lgkmcnt, 0x3F);
    return (ec_b & 0x7) | ((lk_b & 0x3F) << 4) | ((vm_b & 0x3F) << 10);
}

int rocke_isa_encode_waitcnt(const rocke_isa_backend_t* be, int vmcnt, int expcnt, int lgkmcnt)
{
    if(be != NULL && be->valid && be->waitcnt_layout == ROCKE_WAITCNT_GFX11)
    {
        return rocke_encode_waitcnt_gfx11(vmcnt, expcnt, lgkmcnt);
    }
    return rocke_encode_waitcnt_gfx9_10(vmcnt, expcnt, lgkmcnt);
}

/* =============================== WMMA tables ============================ */

/* _RDNA_WMMA: RDNA3/3.5 float WMMA. frag_width = 16 (cross-half duplication). */
static const rocke_wmma_spec_t RDNA_WMMA[] = {
    {"tile.wmma_f32_16x16x16_f16",
     "wmma.f32.16x16x16.f16",
     "llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16",
     "half",
     "half",
     16,
     ROCKE_WMMA_SHAPE_AB_C},
    {"tile.wmma_f32_16x16x16_bf16",
     "wmma.f32.16x16x16.bf16",
     "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16",
     "bfloat",
     "i16",
     16,
     ROCKE_WMMA_SHAPE_AB_C},
};
static const int RDNA_WMMA_N = (int)(sizeof(RDNA_WMMA) / sizeof(RDNA_WMMA[0]));

/* _RDNA_GFX12_WMMA: RDNA4 float WMMA. frag_width = 8 (no cross-half dup). */
static const rocke_wmma_spec_t RDNA_GFX12_WMMA[] = {
    {"tile.wmma_gfx12_f32_16x16x16_f16",
     "wmma.gfx12.f32.16x16x16.f16",
     "llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16",
     "half",
     "half",
     8,
     ROCKE_WMMA_SHAPE_AB_C},
    {"tile.wmma_gfx12_f32_16x16x16_bf16",
     "wmma.gfx12.f32.16x16x16.bf16",
     "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16",
     "bfloat",
     "i16",
     8,
     ROCKE_WMMA_SHAPE_AB_C},
};
static const int RDNA_GFX12_WMMA_N = (int)(sizeof(RDNA_GFX12_WMMA) / sizeof(RDNA_GFX12_WMMA[0]));

/* _GFX1250_WMMA + _GFX1250_WMMA_FP8: the gfx1250 atoms. K=32 f16/bf16 keeps
 * frag_width 16 but takes the 8-operand signature, and unlike gfx11/gfx12 the
 * bf16 form takes <16 x bfloat> directly (ssa_elt == call_elt, no bitcast).
 * K=64 fp8/bf8 arrives as <8 x i32> (32 packed bytes per lane). */
static const rocke_wmma_spec_t GFX1250_WMMA[] = {
    {"tile.wmma_gfx1250_f32_16x16x32_f16",
     "wmma.gfx1250.f32.16x16x32.f16",
     "llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16",
     "half",
     "half",
     16,
     ROCKE_WMMA_SHAPE_GFX1250},
    {"tile.wmma_gfx1250_f32_16x16x32_bf16",
     "wmma.gfx1250.f32.16x16x32.bf16",
     "llvm.amdgcn.wmma.f32.16x16x32.bf16.v8f32.v16bf16",
     "bfloat",
     "bfloat",
     16,
     ROCKE_WMMA_SHAPE_GFX1250},
    {"tile.wmma_gfx1250_f32_16x16x64_fp8_fp8",
     "wmma.gfx1250.f32.16x16x64.fp8.fp8",
     "llvm.amdgcn.wmma.f32.16x16x64.fp8.fp8.v8f32.v8i32",
     "i32",
     "i32",
     8,
     ROCKE_WMMA_SHAPE_GFX1250_FP8},
    {"tile.wmma_gfx1250_f32_16x16x64_fp8_bf8",
     "wmma.gfx1250.f32.16x16x64.fp8.bf8",
     "llvm.amdgcn.wmma.f32.16x16x64.fp8.bf8.v8f32.v8i32",
     "i32",
     "i32",
     8,
     ROCKE_WMMA_SHAPE_GFX1250_FP8},
    {"tile.wmma_gfx1250_f32_16x16x64_bf8_fp8",
     "wmma.gfx1250.f32.16x16x64.bf8.fp8",
     "llvm.amdgcn.wmma.f32.16x16x64.bf8.fp8.v8f32.v8i32",
     "i32",
     "i32",
     8,
     ROCKE_WMMA_SHAPE_GFX1250_FP8},
    {"tile.wmma_gfx1250_f32_16x16x64_bf8_bf8",
     "wmma.gfx1250.f32.16x16x64.bf8.bf8",
     "llvm.amdgcn.wmma.f32.16x16x64.bf8.bf8.v8f32.v8i32",
     "i32",
     "i32",
     8,
     ROCKE_WMMA_SHAPE_GFX1250_FP8},
};
static const int GFX1250_WMMA_N = (int)(sizeof(GFX1250_WMMA) / sizeof(GFX1250_WMMA[0]));

const rocke_wmma_spec_t* rocke_isa_wmma_lookup(const char* op_name)
{
    int i;
    if(op_name == NULL)
    {
        return NULL;
    }
    for(i = 0; i < RDNA_WMMA_N; ++i)
    {
        if(strcmp(RDNA_WMMA[i].op_name, op_name) == 0)
        {
            return &RDNA_WMMA[i];
        }
    }
    return NULL;
}

const rocke_wmma_spec_t* rocke_isa_wmma_gfx12_lookup(const char* op_name)
{
    int i;
    if(op_name == NULL)
    {
        return NULL;
    }
    for(i = 0; i < RDNA_GFX12_WMMA_N; ++i)
    {
        if(strcmp(RDNA_GFX12_WMMA[i].op_name, op_name) == 0)
        {
            return &RDNA_GFX12_WMMA[i];
        }
    }
    return NULL;
}

const rocke_wmma_spec_t* rocke_isa_wmma_gfx1250_lookup(const char* op_name)
{
    int i;
    if(op_name == NULL)
    {
        return NULL;
    }
    for(i = 0; i < GFX1250_WMMA_N; ++i)
    {
        if(strcmp(GFX1250_WMMA[i].op_name, op_name) == 0)
        {
            return &GFX1250_WMMA[i];
        }
    }
    return NULL;
}

const rocke_wmma_spec_t* rocke_isa_resolve_wmma(const rocke_isa_backend_t* be, const char* op_name)
{
    if(be == NULL || !be->valid)
    {
        return NULL;
    }
    if(be->kind == ROCKE_ISA_GFX1250)
    {
        return rocke_isa_wmma_gfx1250_lookup(op_name);
    }
    if(be->kind == ROCKE_ISA_GFX12_RDNA)
    {
        return rocke_isa_wmma_gfx12_lookup(op_name);
    }
    if(be->kind == ROCKE_ISA_GFX11_RDNA)
    {
        return rocke_isa_wmma_lookup(op_name);
    }
    /* CDNA kinds reject WMMA (Python emit_wmma raises NotImplementedError;
     * MFMA lowers inline in the lowerer). */
    return NULL;
}

/* ============================ WMMA call emission ======================= */

int rocke_isa_emit_wmma_call(rocke_strbuf_t* out,
                             const rocke_wmma_spec_t* spec,
                             const char* result_name,
                             const char* a_name,
                             const char* b_name,
                             const char* c_name,
                             const char* a_cast_name,
                             const char* b_cast_name)
{
    const char* a_arg;
    const char* b_arg;
    int w;

    if(out == NULL || spec == NULL || result_name == NULL || a_name == NULL || b_name == NULL
       || c_name == NULL)
    {
        return -1;
    }
    w = spec->frag_width;
    a_arg = a_name;
    b_arg = b_name;

    if(strcmp(spec->call_elt, spec->ssa_elt) != 0)
    {
        /* bf16: bitcast <W x ssa_elt> -> <W x call_elt> before the call. The
         * caller supplies the fresh names (lowerer._fresh("wmma_a"/"wmma_b")). */
        if(a_cast_name == NULL || b_cast_name == NULL)
        {
            return ROCKE_ERR_NOTIMPL;
        }
        if(rocke_strbuf_appendf(out,
                                "  %s = bitcast <%d x %s> %s to <%d x %s>\n",
                                a_cast_name,
                                w,
                                spec->ssa_elt,
                                a_name,
                                w,
                                spec->call_elt)
           != 0)
        {
            return -1;
        }
        if(rocke_strbuf_appendf(out,
                                "  %s = bitcast <%d x %s> %s to <%d x %s>\n",
                                b_cast_name,
                                w,
                                spec->ssa_elt,
                                b_name,
                                w,
                                spec->call_elt)
           != 0)
        {
            return -1;
        }
        a_arg = a_cast_name;
        b_arg = b_cast_name;
    }

    if(spec->shape == ROCKE_WMMA_SHAPE_GFX1250)
    {
        /* gfx1250 8-operand form: (i1 negA, A, i1 negB, B, i16 fmt, C,
         * i1 reuseA, i1 reuseB), immediates pinned to the plain unscaled MMA. */
        return rocke_strbuf_appendf(out,
                                    "  %s = call <8 x float> @%s("
                                    "i1 false, <%d x %s> %s, "
                                    "i1 false, <%d x %s> %s, "
                                    "i16 0, <8 x float> %s, "
                                    "i1 false, i1 false)\n",
                                    result_name,
                                    spec->intrinsic,
                                    w,
                                    spec->call_elt,
                                    a_arg,
                                    w,
                                    spec->call_elt,
                                    b_arg,
                                    c_name)
                       != 0
                   ? -1
                   : 0;
    }
    if(spec->shape == ROCKE_WMMA_SHAPE_GFX1250_FP8)
    {
        /* gfx1250 K=64 6-operand form: (A, B, i16 fmt, C, i1, i1). */
        return rocke_strbuf_appendf(out,
                                    "  %s = call <8 x float> @%s("
                                    "<%d x %s> %s, <%d x %s> %s, "
                                    "i16 0, <8 x float> %s, "
                                    "i1 false, i1 false)\n",
                                    result_name,
                                    spec->intrinsic,
                                    w,
                                    spec->call_elt,
                                    a_arg,
                                    w,
                                    spec->call_elt,
                                    b_arg,
                                    c_name)
                       != 0
                   ? -1
                   : 0;
    }
    if(rocke_strbuf_appendf(out,
                            "  %s = call <8 x float> @%s("
                            "<%d x %s> %s, <%d x %s> %s, <8 x float> %s)\n",
                            result_name,
                            spec->intrinsic,
                            w,
                            spec->call_elt,
                            a_arg,
                            w,
                            spec->call_elt,
                            b_arg,
                            c_name)
       != 0)
    {
        return -1;
    }
    return 0;
}

/* ---------------------------------------------------------------------------
 * emit_mma / emit_wmma full lowerer dispatch -- ported in lower_llvm.
 *
 * The Python ISABackend.emit_mma rebuilds the legacy ISA-named op
 *   Op(name="tile.<op_id>", operands=..., results=..., attrs=...-{op_id}, loc=...)
 * and dispatches it through lowerer.lower_op (CDNA MFMA) or self.emit_wmma
 * (RDNA). emit_wmma itself drives the live lowerer: lowerer._need(decl_key),
 * lowerer._operand(v), lowerer._fresh("wmma_a"), lowerer._current().emit(...).
 *
 * Because that path is lowerer-driven, it lives with the lowerer state
 * (rocke_lower_t), not behind this stateless backend-fact API. It is fully
 * ported in src/lower_llvm_lower_llvm_mma.c.c as the `_op_tile_mma` op_id
 * router (registered for ROCKE_OP_TILE_MMA): it reads op->attrs "op_id" via
 * rocke_attr_get_str and dispatches each CDNA atom to its file-static
 * `_op_tile_mfma_*` handler (which drive rocke_ll_need / rocke_ll_operand /
 * rocke_ll_fresh / rocke_ll_emit -- the C analogues of _need/_operand/_fresh/
 * _current().emit), reproducing the historical MFMA text byte-for-byte. The
 * Python NotImplementedError raised when a WMMA op_id reaches a CDNA target is
 * mirrored there by `_op_tile_wmma_*` handlers that rocke_ll_fail(ROCKE_ERR_NOTIMPL)
 * with the same message, and an unknown op_id likewise maps to ROCKE_ERR_NOTIMPL.
 *
 * What is self-contained and therefore lives HERE -- the byte-identical WMMA
 * call text and its bf16 bitcast prologue given SSA operand name strings -- is
 * rocke_isa_emit_wmma_call above, and the full
 * op.name -> spec resolution is rocke_isa_resolve_wmma / the lookup functions.
 * --------------------------------------------------------------------------- */
