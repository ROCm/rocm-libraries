/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/batched_contraction_emit.c -- C-side emitter for the batched
 * N-D contraction instance parity harness. Selects one of the 25 sampled
 * configs by argv[1] (the config index), builds rocke_batched_contraction_spec_t
 * identically to the Python emitter batched_contraction_emit.py, validates it
 * through rocke_batched_contraction_is_valid_spec, builds into a fresh
 * IRBuilder via rocke_build_batched_contraction_new, lowers via
 * rocke_lower_kernel_to_llvm (flavor AUTO, the config's arch) and prints the
 * .ll to stdout so the two outputs can be byte-compared.
 *
 * Configs 0..16 and 25..26 build; configs 17..24 are rejected. A rejected config
 * prints "builder error: invalid batched_contraction spec for <arch>: <reason>"
 * to stderr (no stdout) and exits 1; the Python emitter raises the same
 * ValueError text, so the gate compares the refusal messages. The
 * validator reports into a caller-owned buffer (the builder's own error
 * record is a fixed ROCKE_ERR_MSG_CAP field and would cut a long reason).
 *
 * Optional argv[2] = mode: "ll" (default), "ir", "verify".
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_batched_contraction.h"
#include "rocke/instance_gemm_universal.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Python: _tile(m, n, k, wm, wn, wtm, wtn, wtk) -> TileSpec(...) with every
 * other field at its dataclass default. */
static rocke_gemm_tile_spec_t
    make_tile(int m, int n, int k, int wm, int wn, int wtm, int wtn, int wtk)
{
    rocke_gemm_tile_spec_t t = rocke_gemm_universal_spec_default().tile;
    t.tile_m = m;
    t.tile_n = n;
    t.tile_k = k;
    t.warp_m = wm;
    t.warp_n = wn;
    t.warp_tile_m = wtm;
    t.warp_tile_n = wtn;
    t.warp_tile_k = wtk;
    return t;
}

/* The caller owns the list the struct holds (rocke_batched_contraction_spec_free). */
static int set_batch_shape(rocke_batched_contraction_spec_t* s, const int* dims, int n)
{
    free(s->batch_shape);
    s->batch_shape = NULL;
    s->n_batch_shape = 0;
    s->cap_batch_shape = 0;
    if(n > 0)
    {
        s->batch_shape = (int*)malloc((size_t)n * sizeof(int));
        if(s->batch_shape == NULL)
            return -1;
        memcpy(s->batch_shape, dims, (size_t)n * sizeof(int));
        s->n_batch_shape = n;
        s->cap_batch_shape = n;
    }
    return 0;
}

/* Fill `spec` and `arch` for config index `idx`. Returns 0 on success, -1 if
 * unknown. */
static int make_spec(int idx, rocke_batched_contraction_spec_t* spec, const char** arch)
{
    /* The default 32x32x16 f16 MFMA atom on gfx950. */
    const rocke_gemm_tile_spec_t t64 = make_tile(64, 64, 32, 2, 2, 32, 32, 16);
    /* The 32x32x8 atom, legal on both gfx942 and gfx950. */
    const rocke_gemm_tile_spec_t t8 = make_tile(64, 64, 32, 2, 2, 32, 32, 8);
    /* The 16x16x16 atom, legal on both gfx942 and gfx950. */
    const rocke_gemm_tile_spec_t t16 = make_tile(64, 64, 32, 2, 2, 16, 16, 16);
    /* The widest 256x256 tile whose cshuffle C staging still fits gfx950's LDS. */
    const rocke_gemm_tile_spec_t t256 = make_tile(256, 256, 64, 4, 4, 32, 32, 16);
    static const int s23[] = {2, 3};
    int rc = 0;

    *spec = rocke_batched_contraction_spec_default();
    *arch = "gfx950";
    spec->tile = t64;

    switch(idx)
    {
    case 0: /* every field at the default (compv4 + cshuffle) */
        rc = set_batch_shape(spec, s23, 2);
        break;
    case 1: /* no batch dims at all: batch_count 1 ("bscalar") */
        rc = set_batch_shape(spec, NULL, 0);
        break;
    case 2:
    {
        const int d[] = {1};
        rc = set_batch_shape(spec, d, 1);
        break;
    }
    case 3:
    {
        const int d[] = {4};
        rc = set_batch_shape(spec, d, 1);
        break;
    }
    case 4:
    {
        const int d[] = {3, 2};
        rc = set_batch_shape(spec, d, 2);
        break;
    }
    case 5:
    {
        const int d[] = {2, 3, 2};
        rc = set_batch_shape(spec, d, 3);
        break;
    }
    case 6: /* rank-4 batch: the CK Tile cap on leading dims */
    {
        const int d[] = {1, 1, 1, 1};
        rc = set_batch_shape(spec, d, 4);
        break;
    }
    case 7:
    {
        const int d[] = {8, 4, 2};
        rc = set_batch_shape(spec, d, 3);
        break;
    }
    case 8:
        rc = set_batch_shape(spec, s23, 2);
        spec->trait.pipeline = "mem";
        spec->trait.epilogue = "default";
        break;
    case 9:
        rc = set_batch_shape(spec, s23, 2);
        spec->trait.pipeline = "compv3";
        spec->trait.epilogue = "default";
        break;
    case 10:
        rc = set_batch_shape(spec, s23, 2);
        spec->trait.pipeline = "compv3";
        spec->trait.epilogue = "cshuffle";
        break;
    case 11:
        rc = set_batch_shape(spec, s23, 2);
        spec->trait.pipeline = "wsp3";
        spec->trait.epilogue = "cshuffle";
        break;
    case 12:
        rc = set_batch_shape(spec, s23, 2);
        spec->trait.pipeline = "mem";
        spec->trait.scheduler = "interwave";
        spec->trait.epilogue = "default";
        break;
    case 13:
        spec->tile = t256;
        rc = set_batch_shape(spec, s23, 2);
        break;
    case 14: /* gfx942: 32x32x8 atom through the compv3 + cshuffle path */
        spec->tile = t8;
        rc = set_batch_shape(spec, s23, 2);
        spec->trait.pipeline = "compv3";
        spec->trait.epilogue = "cshuffle";
        *arch = "gfx942";
        break;
    case 15: /* gfx942: 16x16x16 atom */
        spec->tile = t16;
        rc = set_batch_shape(spec, s23, 2);
        spec->trait.pipeline = "mem";
        spec->trait.epilogue = "cshuffle";
        *arch = "gfx942";
        break;
    case 16:
        rc = set_batch_shape(spec, s23, 2);
        spec->name = "rocke_bc_custom";
        break;
    /* ---- Refusals (the validator rejects each one) ---- */
    case 17: /* unknown arch string */
        rc = set_batch_shape(spec, s23, 2);
        *arch = "gfx000";
        break;
    case 18: /* the wide 32x32x16 atom exists only on gfx950 */
        rc = set_batch_shape(spec, s23, 2);
        *arch = "gfx942";
        break;
    case 19: /* tile_m not divisible by warp_m * warp_tile_m */
        spec->tile = make_tile(65, 64, 32, 2, 2, 32, 32, 16);
        rc = set_batch_shape(spec, s23, 2);
        break;
    case 20: /* tile_k not divisible by warp_tile_k */
        spec->tile = make_tile(64, 64, 30, 2, 2, 32, 32, 16);
        rc = set_batch_shape(spec, s23, 2);
        break;
    case 21: /* block_size overrides the derived warp_m * warp_n * wave_size */
        rc = set_batch_shape(spec, s23, 2);
        spec->block_size = 999;
        break;
    case 22: /* a zero batch dim makes the flattened batch invalid */
    {
        const int d[] = {0, 3};
        rc = set_batch_shape(spec, d, 2);
        break;
    }
    case 23: /* a negative batch dim makes the flattened batch invalid */
    {
        const int d[] = {2, -3};
        rc = set_batch_shape(spec, d, 2);
        break;
    }
    case 24: /* wave_size 32 mismatches the CDNA target's wave64 */
        rc = set_batch_shape(spec, s23, 2);
        spec->wave_size = 32;
        break;
    /* ---- Valid specs whose name holds control characters (kept verbatim) ---- */
    case 25: /* an SOH, a DEL and a TAB in the name */
        rc = set_batch_shape(spec, s23, 2);
        spec->name = "bc\x01\x7f\t_ctl";
        break;
    case 26: /* quotes, a backslash, a newline, non-ASCII text and U+2028 (UTF-8 bytes) */
        rc = set_batch_shape(spec, s23, 2);
        spec->name = "n\xc3\xa9m\xc3\xa9 \"q\" 'a' \\ \n\xe2\x80\xa8";
        break;
    default:
        return -1;
    }
    if(rc != 0)
        return -1;
    /* __post_init__: derive block_size when it is still the 0 sentinel. */
    rocke_batched_contraction_spec_validate(spec);
    return 0;
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <config_index 0..26> [mode]\n", argv[0]);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";

    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }

    rocke_batched_contraction_spec_t spec;
    const char* arch = NULL;
    if(make_spec(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        rocke_batched_contraction_spec_free(&spec);
        return 2;
    }

    char reason[2048];
    reason[0] = 0;
    if(!rocke_batched_contraction_is_valid_spec(&spec, arch, reason, sizeof reason))
    {
        fprintf(stderr,
                "builder error: invalid batched_contraction spec for %s: %s\n",
                arch != NULL ? arch : "gfx950",
                reason);
        rocke_batched_contraction_spec_free(&spec);
        return 1;
    }

    /* Init IRBuilder with spec.kernel_name() and build into it. */
    rocke_ir_builder_t b;
    memset(&b, 0, sizeof(b));
    rocke_kernel_def_t* kernel = rocke_build_batched_contraction_new(&b, &spec, arch);
    if(!kernel)
    {
        const char* m = rocke_ir_builder_error(&b);
        fprintf(stderr, "builder error: %s\n", m ? m : "(no message)");
        rocke_ir_builder_free(&b);
        rocke_batched_contraction_spec_free(&spec);
        return 1;
    }

    if(strcmp(mode, "ir") == 0)
    {
        char* t = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &t);
        if(st != ROCKE_OK || !t)
        {
            fprintf(stderr, "ir_serialize failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            rocke_batched_contraction_spec_free(&spec);
            return 1;
        }
        fputs(t, stdout);
        free(t);
    }
    else if(strcmp(mode, "verify") == 0)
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
    else
    {
        /* mode == "ll" */
        char* llvm_text = NULL;
        rocke_status_t st
            = rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, arch, &llvm_text);
        if(st != ROCKE_OK || !llvm_text)
        {
            fprintf(stderr, "lower failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            rocke_batched_contraction_spec_free(&spec);
            return 1;
        }
        fputs(llvm_text, stdout);
        free(llvm_text);
    }
    rocke_ir_builder_free(&b);
    rocke_batched_contraction_spec_free(&spec);
    return 0;
}
