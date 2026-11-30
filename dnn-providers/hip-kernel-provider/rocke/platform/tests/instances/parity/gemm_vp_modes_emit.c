/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT */
/*
 * tests/parity/gemm_vp_modes_emit.c -- C-side emitter of the gemm_vp_modes parity family
 * (the register-staged global prefetch body of the universal GEMM; see
 * _gemm_vp_common.py). Builds the specs of gemm_vp_modes_emit.py (same order, same
 * values) through the C API so run_diff.py can byte-compare the two engines.
 * The case rows come from `python gemm_vp_modes_emit.py --c-cases`; run_diff.py writes
 * them to gemm_vp_modes_emit_cases.inc when it builds this emitter.
 *
 * vgpr_prefetch modes 1-4 with depth 1-3, vp_unroll, the mode-4 main-loop levers singly and combined, pads (tight resources), the K tail, split-K (atomic, aligned slices, in-launch serial reduction), swizzle / schedule / epilogue variants, gfx950, and the out_f32 prologue.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/instance_gemm_prologue.h"
#include "rocke/instance_gemm_universal.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

typedef struct vp_case
{
    const char* name;
    const char* arch;
    const char* dtype;
    int tile[9]; /* tile_m, tile_n, tile_k, warp_m, warp_n, warp_k, warp_tile_m/n/k */
    int block_size;
    const char* trait; /* "field=value,..." (non-default TraitSpec fields) */
    const char* pro; /* "field=value,..." of the Prologue, or NULL (none) */
    int batched;
} vp_case_t;

static const vp_case_t k_cases[] = {
#include "gemm_vp_modes_emit_cases.inc"
};

static const char* keep_str(const char* s, size_t n)
{
    static const char* const known[]
        = {"compv4", "compv3", "mem",  "intrawave", "interwave", "default", "cshuffle", "same",
           "cvt",    "f32",    "x3",   "x4",        "x6",        "x9",      "use",      "load",
           "rne",    "trunc",  "rnef", "abs",       "neg",       "exp",     "relu"};
    for(size_t i = 0; i < sizeof(known) / sizeof(known[0]); ++i)
        if(strlen(known[i]) == n && strncmp(known[i], s, n) == 0)
            return known[i];
    return NULL;
}

static bool parse_bool(const char* v, size_t n, bool* out)
{
    if(n == 4 && strncmp(v, "true", 4) == 0)
        *out = true;
    else if(n == 5 && strncmp(v, "false", 5) == 0)
        *out = false;
    else
        return false;
    return true;
}

static bool parse_int(const char* v, size_t n, int* out)
{
    char buf[32];
    if(n == 0 || n >= sizeof buf)
        return false;
    memcpy(buf, v, n);
    buf[n] = 0;
    char* end = NULL;
    long x = strtol(buf, &end, 10);
    if(*end != 0)
        return false;
    *out = (int)x;
    return true;
}

#define KEY(s) (kn == sizeof(s) - 1 && strncmp(k, s, kn) == 0)

/* one TraitSpec field (the fields the case rows use) */
static bool
    set_trait(rocke_gemm_trait_spec_t* t, const char* k, size_t kn, const char* v, size_t vn)
{
#define B(f)    \
    if(KEY(#f)) \
        return parse_bool(v, vn, &t->f);
#define I(f)    \
    if(KEY(#f)) \
        return parse_int(v, vn, &t->f);
#define S(f)                    \
    if(KEY(#f))                 \
    {                           \
        t->f = keep_str(v, vn); \
        return t->f != NULL;    \
    }
#define OB(f)                                     \
    if(KEY(#f))                                   \
    {                                             \
        if(vn == 4 && strncmp(v, "none", 4) == 0) \
        {                                         \
            t->f##_set = false;                   \
            return true;                          \
        }                                         \
        t->f##_set = true;                        \
        return parse_bool(v, vn, &t->f);          \
    }
#define OI(f)                                     \
    if(KEY(#f))                                   \
    {                                             \
        if(vn == 4 && strncmp(v, "none", 4) == 0) \
        {                                         \
            t->f##_set = false;                   \
            return true;                          \
        }                                         \
        t->f##_set = true;                        \
        return parse_int(v, vn, &t->f);           \
    }
    S(pipeline)
    S(scheduler)
    S(epilogue)
    B(pad_m)
    B(pad_n)
    B(pad_k)
    B(chiplet_swizzle)
    I(chiplet_wgm)
    I(chiplet_num_xcds)
    I(chiplet_chunk_size)
    OI(waves_per_eu)
    B(lds_swizzle)
    I(lds_swizzle_r)
    I(split_k)
    OB(emit_sched_hints)
    OB(ab_double_buffer)
    B(interwave_setprio)
    B(mfma_swap_ab)
    B(acc_agpr)
    B(pad_fast_tile)
    B(direct_to_lds)
    B(dtl_prefetch)
    I(dtl_stages)
    B(dtl_frag_prefetch)
    B(mfma_interleave)
    B(dtl_hoist)
    B(dtl_tight_rsrc)
    I(vgpr_prefetch)
    I(vgpr_prefetch_depth)
    I(vp_unroll)
    I(vp_late_reads)
    I(vp_release_atoms)
    I(vp_tail_pack)
    I(vp_pair_reads)
    I(vp_mfma_first)
    B(split_k_aligned)
    I(split_k_serial)
    I(lds_swizzle_l)
    B(wide_addr)
    B(pad_fast_tile)
#undef B
#undef I
#undef S
#undef OB
#undef OI
    return false;
}

/* one Prologue field */
static bool set_pro(rocke_gemm_prologue_t* p, const char* k, size_t kn, const char* v, size_t vn)
{
#define PB(f)   \
    if(KEY(#f)) \
        return parse_bool(v, vn, &p->f);
#define PS(f)   \
    if(KEY(#f)) \
        return (p->f = keep_str(v, vn)) != NULL;
    PB(out_f32)
    PB(cap)
    PB(psub)
    PB(cplx_b)
    PB(conj_a)
    PB(conj_b)
    PB(pin_v)
    PB(fast_exp)
    PS(src)
    PS(recipe)
    PS(split_at)
    PS(split_mode)
    PS(unary_a)
    PS(unary_b)
#undef PB
#undef PS
    return false;
}

#undef KEY

/* "k=v,k=v" -> setter; false on an unknown field / value */
static bool apply(const char* s, void* obj, bool is_pro)
{
    while(s != NULL && *s)
    {
        const char* eq = strchr(s, '=');
        if(eq == NULL)
            return false;
        const char* end = strchr(eq + 1, ',');
        size_t vn = end ? (size_t)(end - eq - 1) : strlen(eq + 1);
        bool ok = is_pro
                      ? set_pro((rocke_gemm_prologue_t*)obj, s, (size_t)(eq - s), eq + 1, vn)
                      : set_trait((rocke_gemm_trait_spec_t*)obj, s, (size_t)(eq - s), eq + 1, vn);
        if(!ok)
        {
            fprintf(stderr, "bad case field %.*s\n", (int)(eq - s), s);
            return false;
        }
        s = end ? end + 1 : NULL;
    }
    return true;
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        fprintf(stderr, "usage: gemm_vp_modes_emit <config_index> [ll|ir|verify]\n");
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";
    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    if(idx < 0 || (size_t)idx >= sizeof(k_cases) / sizeof(k_cases[0]))
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }
    const vp_case_t* c = &k_cases[idx];
    rocke_gemm_universal_spec_t spec = rocke_gemm_universal_spec_default();
    spec.name = c->name;
    spec.tile.tile_m = c->tile[0];
    spec.tile.tile_n = c->tile[1];
    spec.tile.tile_k = c->tile[2];
    spec.tile.warp_m = c->tile[3];
    spec.tile.warp_n = c->tile[4];
    spec.tile.warp_k = c->tile[5];
    spec.tile.warp_tile_m = c->tile[6];
    spec.tile.warp_tile_n = c->tile[7];
    spec.tile.warp_tile_k = c->tile[8];
    spec.block_size = c->block_size;
    spec.batched = c->batched != 0;
    spec.data.dtype_a = c->dtype;
    spec.data.dtype_b = c->dtype;
    spec.data.dtype_c = c->dtype;
    if(!apply(c->trait, &spec.trait, false))
        return 2;
    rocke_gemm_prologue_t pro = rocke_gemm_prologue_default();
    char reason[512];
    if(c->pro != NULL)
    {
        if(!apply(c->pro, &pro, true))
            return 2;
        if(!rocke_gemm_prologue_check(&pro, reason, sizeof reason))
        {
            fprintf(stderr, "prologue: %s\n", reason);
            return 1;
        }
        spec._prologue = &pro;
    }
    if(!rocke_gemm_universal_is_valid_spec(&spec, c->arch, reason, sizeof reason))
    {
        fprintf(stderr, "invalid spec: %s\n", reason);
        return 1;
    }
    rocke_ir_builder_t b;
    memset(&b, 0, sizeof b);
    rocke_kernel_def_t* kernel = rocke_build_universal_gemm_new(&b, &spec, c->arch);
    if(kernel == NULL)
    {
        fprintf(stderr, "builder error: %s\n", rocke_ir_builder_error(&b));
        rocke_ir_builder_free(&b);
        return 1;
    }
    int rc = 0;
    if(strcmp(mode, "ll") == 0)
    {
        char* llvm_text = NULL;
        char err[ROCKE_ERR_MSG_CAP];
        err[0] = 0;
        rocke_status_t st = rocke_lower_kernel_to_llvm_ex(
            kernel, ROCKE_LLVM_FLAVOR_AUTO, c->arch, &llvm_text, err, sizeof err);
        if(st != ROCKE_OK || !llvm_text)
        {
            fprintf(stderr, "lower failed: status=%d err=%s\n", (int)st, err);
            rc = 1;
        }
        else
        {
            fputs(llvm_text, stdout);
            free(llvm_text);
        }
    }
    else if(strcmp(mode, "ir") == 0)
    {
        char* text = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &text);
        if(st != ROCKE_OK || !text)
        {
            fprintf(stderr, "serialize failed: status=%d\n", (int)st);
            rc = 1;
        }
        else
        {
            fputs(text, stdout);
            free(text);
        }
    }
    else
    {
        rocke_diag_t* d = NULL;
        size_t n = 0;
        rocke_verify(kernel, &d, &n);
        for(size_t i = 0; i < n; i++)
        {
            char* s = rocke_diag_to_string(&d[i]);
            if(s)
            {
                puts(s);
                free(s);
            }
        }
        rocke_diags_free(d, n);
    }
    rocke_ir_builder_free(&b);
    return rc;
}
