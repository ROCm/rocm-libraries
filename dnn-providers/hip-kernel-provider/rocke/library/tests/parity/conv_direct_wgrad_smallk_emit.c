/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_direct_wgrad_smallk_emit.c -- C-side emitter for the dense
 * small-K direct wgrad (gfx12 RDNA) parity harness. Selects one config by
 * argv[1], fills rocke_direct_wgrad_smallk_spec_t identically to the Python
 * emitter conv_direct_wgrad_smallk_emit.py, builds the kernel via
 * rocke_build_direct_wgrad_smallk_new and lowers it via
 * rocke_lower_kernel_to_llvm (per-config arch, flavor AUTO), printing the .ll
 * so the two outputs can be byte-compared.
 *
 * Config index table (must stay in sync with the Python emitter):
 *   0  K=4 3x3 bf16, cpl 2, 4 waves, unroll 8, gfx1201
 *   1  K=3 3x3 fp16, cpl 4, 4 waves, unroll 4, gfx1201
 *   2  K=1 1x1 bf16, cpl 8, 2 waves, gfx1200
 *   3  K=8 3x3 bf16, one wave (no block reduction), gfx12-generic
 *   4  K=2 5x5 fp16, 2 waves, unroll 16, gfx1201
 *   5  K=5 3x1 bf16 (K slot of 8, two stage reads per pixel), gfx1201
 *   6-16  must reject (see the Python emitter)
 *  17-22  configs 0..5 on gfx11 RDNA
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/instance_conv_direct_wgrad_smallk.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* _p(): N=2 H=12 W=20 groups=1 cpg=320 kpg=4 3x3 PAD=1 stride=1 bf16. */
static rocke_direct_conv_problem_t mk_p(void)
{
    rocke_direct_conv_problem_t p = rocke_direct_conv_problem_default();
    p.N = 2;
    p.H = 12;
    p.W = 20;
    p.groups = 1;
    p.cpg = 320;
    p.kpg = 4;
    p.KH = 3;
    p.KW = 3;
    p.PAD = 1;
    p.stride = 1;
    p.dtype = "bf16";
    return p;
}

/* Fill the spec for config index `idx`. Returns 0 on success, -1 if unknown. */
static int make_cfg(int idx, rocke_direct_wgrad_smallk_spec_t* s, const char** arch)
{
    if(idx >= 17 && idx < 23)
    {
        /* 17..22: configs 0..5 on gfx11 RDNA. */
        static const char* const gfx11[6]
            = {"gfx1100", "gfx11-generic", "gfx1151", "gfx1100", "gfx11-generic", "gfx1151"};
        if(make_cfg(idx - 17, s, arch) != 0)
            return -1;
        *arch = gfx11[idx - 17];
        return 0;
    }
    *s = rocke_direct_wgrad_smallk_spec_default();
    s->problem = mk_p();
    *arch = "gfx1201";
    switch(idx)
    {
    case 0:
        return 0;
    case 1:
        s->problem.kpg = 3;
        s->problem.dtype = "fp16";
        s->cpl = 4;
        s->unroll = 4;
        s->target_blocks = 256;
        return 0;
    case 2:
        s->problem.kpg = 1;
        s->problem.KH = 1;
        s->problem.KW = 1;
        s->problem.PAD = 0;
        s->problem.cpg = 512;
        s->cpl = 8;
        s->waves = 2;
        s->target_blocks = 1024;
        *arch = "gfx1200";
        return 0;
    case 3:
        s->problem.kpg = 8;
        s->problem.cpg = 96;
        s->waves = 1;
        *arch = "gfx12-generic";
        return 0;
    case 4:
        s->problem.kpg = 2;
        s->problem.KH = 5;
        s->problem.KW = 5;
        s->problem.PAD = 2;
        s->problem.dtype = "fp16";
        s->problem.W = 40;
        s->waves = 2;
        s->unroll = 16;
        s->target_blocks = 256;
        return 0;
    case 5:
        s->problem.kpg = 5;
        s->problem.KW = 1;
        s->problem.PAD = 0;
        s->waves = 2;
        return 0;
    case 6: /* must reject: not RDNA */
        *arch = "gfx950";
        return 0;
    case 7:
        *arch = "gfx942";
        return 0;
    case 8:
        *arch = "gfx1250";
        return 0;
    case 9: /* must reject: stride 2 */
        s->problem.stride = 2;
        return 0;
    case 10: /* must reject: K = 16 */
        s->problem.kpg = 16;
        return 0;
    case 11: /* must reject: 144 fp16 accumulators */
        s->problem.kpg = 8;
        s->problem.dtype = "fp16";
        return 0;
    case 12: /* must reject: LDS */
        s->cpl = 4;
        s->waves = 4;
        return 0;
    case 13: /* must reject: C not a multiple of cpl */
        s->problem.cpg = 322;
        s->cpl = 4;
        return 0;
    case 14: /* must reject: grouped */
        s->problem.groups = 2;
        s->problem.cpg = 160;
        s->problem.kpg = 2;
        return 0;
    case 15: /* must reject: dilated */
        s->problem.dil_h = 2;
        s->problem.dil_w = 2;
        return 0;
    case 16: /* must reject: a padding as wide as the filter */
        s->problem.PAD = 3;
        return 0;
    default:
        return -1;
    }
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <config_index> [ll|ir|verify]\n", argv[0]);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";

    rocke_direct_wgrad_smallk_spec_t spec;
    const char* arch = "gfx1201";
    if(make_cfg(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_direct_wgrad_smallk_new(&b, &spec, arch);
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
