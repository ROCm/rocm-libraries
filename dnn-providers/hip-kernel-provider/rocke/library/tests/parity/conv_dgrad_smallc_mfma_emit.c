/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_dgrad_smallc_mfma_emit.c -- C-side emitter for the gfx950
 * wave64 MFMA small-C NHWC dgrad parity harness. Selects one of N sampled spec
 * configs by argv[1] (the config index), builds the
 * rocke_dgrad_smallc_mfma_spec_t identically to the Python emitter
 * conv_dgrad_smallc_mfma_emit.py, builds the kernel via
 * rocke_build_dgrad_smallc_mfma_new and lowers via rocke_lower_kernel_to_llvm
 * (per-config arch, flavor AUTO), printing the .ll to stdout so the two
 * outputs can be byte-compared.
 *
 * Config index table: see the Python emitter (must stay in sync).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_conv_dgrad_smallc_mfma.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

static rocke_direct_conv_problem_t
    make_problem(int K, int PAD, int C, const char* dtype, int S, int Kout)
{
    rocke_direct_conv_problem_t p = rocke_direct_conv_problem_default();
    p.N = 2;
    p.H = 64;
    p.W = 64;
    p.groups = 1;
    p.cpg = C;
    p.kpg = Kout;
    p.KH = K;
    p.KW = K;
    p.PAD = PAD;
    p.stride = S;
    p.dtype = dtype;
    return p;
}

/* {K, PAD, C, bf16, S, Kout} / {waves, out_h, out_w, ck, waves_per_eu}. */
typedef struct
{
    int K, PAD, C, bf16, S, Kout;
    int waves, out_h, out_w, ck, wpe;
} row_t;

static const row_t k_rows[] = {
    /* 0 */ {3, 1, 4, 0, 1, 128, 4, 4, 16, 64, 2},
    /* 1 */ {3, 1, 16, 1, 1, 128, 4, 8, 16, 64, 2},
    /* 2 */ {3, 1, 4, 1, 1, 128, 4, 8, 8, 64, 2},
    /* 3 */ {3, 1, 4, 1, 1, 128, 2, 4, 16, 64, 2},
    /* 4 */ {3, 1, 16, 0, 1, 128, 4, 8, 8, 128, 2},
    /* 5 */ {5, 2, 8, 1, 1, 128, 4, 4, 16, 32, 1},
    /* 6 */ {3, 1, 4, 0, 1, 128, 4, 4, 32, 64, 2},
    /* 7 */ {3, 1, 4, 1, 1, 128, 8, 8, 32, 64, 2},
    /* 8 */ {3, 1, 4, 0, 1, 128, 4, 8, 8, 128, 2},
    /* 9 */ {2, 0, 4, 1, 1, 64, 2, 1, 64, 32, 2},
    /* 10 gfx942 */ {3, 1, 4, 0, 1, 128, 4, 4, 16, 64, 2},
    /* 11 */ {3, 1, 3, 0, 1, 128, 4, 4, 16, 64, 2},
    /* 12 */ {3, 1, 4, 0, 2, 128, 4, 4, 16, 64, 2},
    /* 13 */ {3, 1, 4, 0, 1, 96, 4, 4, 16, 64, 2},
    /* 14 */ {3, 1, 16, 0, 1, 128, 4, 4, 32, 64, 2},
    /* 15 */ {3, 1, 16, 0, 1, 128, 8, 8, 32, 64, 2},
};
#define N_ROWS ((int)(sizeof k_rows / sizeof k_rows[0]))

static int make_cfg(int idx, rocke_dgrad_smallc_mfma_spec_t* s, const char** arch)
{
    if(idx < 0 || idx >= N_ROWS)
    {
        return -1;
    }
    const row_t* r = &k_rows[idx];
    *s = rocke_dgrad_smallc_mfma_spec_default();
    s->problem = make_problem(r->K, r->PAD, r->C, r->bf16 ? "bf16" : "fp16", r->S, r->Kout);
    s->waves = r->waves;
    s->out_h = r->out_h;
    s->out_w = r->out_w;
    s->ck = r->ck;
    s->waves_per_eu = r->wpe;
    *arch = idx == 10 ? "gfx942" : "gfx950";
    return 0;
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <config_index> [ll|ir|verify]\n", argv[0]);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";

    rocke_dgrad_smallc_mfma_spec_t spec;
    const char* arch = "gfx950";
    if(make_cfg(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_dgrad_smallc_mfma_new(&b, &spec, arch);
    if(kernel == NULL)
    {
        const char* m = rocke_ir_builder_error(&b);
        fprintf(stderr, "build failed: %s\n", m ? m : "(no message)");
        rocke_ir_builder_free(&b);
        return 1;
    }

    int ret = 0;
    if(strcmp(mode, "ll") == 0)
    {
        char* llvm_text = NULL;
        rocke_status_t st
            = rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, arch, &llvm_text);
        if(st != ROCKE_OK || !llvm_text)
        {
            fprintf(stderr, "lower failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(llvm_text, stdout);
        free(llvm_text);
    }
    else if(strcmp(mode, "ir") == 0)
    {
        char* ir_text = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &ir_text);
        if(st != ROCKE_OK || !ir_text)
        {
            fprintf(stderr, "serialize failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(ir_text, stdout);
        free(ir_text);
    }
    else if(strcmp(mode, "verify") == 0)
    {
        rocke_diag_t* diags = NULL;
        size_t ndiag = 0;
        rocke_verify(kernel, &diags, &ndiag);
        for(size_t i = 0; i < ndiag; i++)
        {
            char* s = rocke_diag_to_string(&diags[i]);
            if(s)
            {
                fputs(s, stdout);
                fputc('\n', stdout);
                free(s);
            }
        }
        rocke_diags_free(diags, ndiag);
    }
    else
    {
        fprintf(stderr, "unknown mode '%s' (expected ll|ir|verify)\n", mode);
        ret = 2;
    }

    rocke_ir_builder_free(&b);
    return ret;
}
