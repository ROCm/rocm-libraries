/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_direct_fwd_wmma_emit.c -- C-side emitter for the wave32
 * WMMA direct forward parity harness. Selects one of N sampled spec configs by
 * argv[1] (the config index), builds the rocke_direct_fwd_wmma_spec_t
 * identically to the Python emitter conv_direct_fwd_wmma_emit.py, builds the
 * kernel via rocke_build_direct_fwd_wmma_new and lowers via
 * rocke_lower_kernel_to_llvm (per-config arch, flavor AUTO), printing the .ll
 * to stdout so the two outputs can be byte-compared.
 *
 * Config index table: see the Python emitter (must stay in sync).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/instance_conv_direct_fwd_wmma.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* make_problem(KH, PAD, stride, groups, cpg, kpg, dil_h, dil_w, dtype); the
 * Python emitter's _p() defaults are 3, 1, 1, 1, 64, 96, 1, 1, "bf16". */
static rocke_direct_conv_problem_t make_problem(int KH,
                                                int PAD,
                                                int stride,
                                                int groups,
                                                int cpg,
                                                int kpg,
                                                int dil_h,
                                                int dil_w,
                                                const char* dtype)
{
    rocke_direct_conv_problem_t p = rocke_direct_conv_problem_default();
    p.N = 2;
    p.H = 20;
    p.W = 24;
    p.groups = groups;
    p.cpg = cpg;
    p.kpg = kpg;
    p.KH = KH;
    p.KW = KH;
    p.PAD = PAD;
    p.stride = stride;
    p.dtype = dtype;
    p.dil_h = dil_h;
    p.dil_w = dil_w;
    return p;
}

/* make_problem_1d(R, dilation, column padding, stride, cpg, kpg, dtype): the
 * Python emitter's _p1d() (1 x R on a 1 x 300 signal, PAD 0). */
static rocke_direct_conv_problem_t
    make_problem_1d(int R, int d, int pw, int stride, int cpg, int kpg, const char* dtype)
{
    rocke_direct_conv_problem_t p = make_problem(1, 0, stride, 1, cpg, kpg, 1, d, dtype);
    p.H = 1;
    p.W = 300;
    p.KW = R;
    p.pad_w = pw;
    return p;
}

/* make_problem_rect(KH, KW, PAD, column padding, H, W, stride, dtype): the
 * Python emitter's _pr() (N 2, dense cpg 64 / kpg 96, undilated). */
static rocke_direct_conv_problem_t
    make_problem_rect(int KH, int KW, int PAD, int pw, int H, int W, int stride, const char* dtype)
{
    rocke_direct_conv_problem_t p = make_problem(KH, PAD, stride, 1, 64, 96, 1, 1, dtype);
    p.H = H;
    p.W = W;
    p.KW = KW;
    p.pad_w = pw;
    return p;
}

static void knobs(
    rocke_direct_fwd_wmma_spec_t* s, int wk, int wp, int tk, int tp, int tw, int tn, int ck, int st)
{
    s->waves_k = wk;
    s->waves_p = wp;
    s->tiles_k = tk;
    s->tiles_p = tp;
    s->tile_w = tw;
    s->tile_n = tn;
    s->ck = ck;
    s->stages = st;
}

static void pf(rocke_direct_fwd_wmma_spec_t* s)
{
    s->prefetch = true;
    s->sched = "iterative-ilp";
}

static int make_cfg(int idx, rocke_direct_fwd_wmma_spec_t* s, const char** arch)
{
    *s = rocke_direct_fwd_wmma_spec_default();
    *arch = "gfx1250";
    switch(idx)
    {
    case 0:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        return 0;
    case 1:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "fp16");
        knobs(s, 2, 4, 2, 2, 8, 2, 32, 3);
        pf(s);
        return 0;
    case 2:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 4, 4, 6, 16, 2, 32, 2);
        s->split_barrier = true;
        s->wave_epilogue = true;
        pf(s);
        return 0;
    case 3:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 8, 6, 8, 32, 1, 32, 3);
        s->row_ring = true;
        return 0;
    case 4:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "fp16");
        knobs(s, 2, 4, 2, 4, 16, 1, 32, 3);
        s->tap_ring = true;
        return 0;
    case 5:
        s->problem = make_problem(3, 1, 2, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 4, 6, 2, 16, 1, 32, 2);
        pf(s);
        return 0;
    case 6:
        s->problem = make_problem(3, 1, 2, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 2, 2, 1, 4, 16, 1, 64, 2);
        s->phase_split = true;
        pf(s);
        return 0;
    case 7:
        s->problem = make_problem(2, 0, 2, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 4, 2, 2, 16, 1, 64, 2);
        s->phase_split = true;
        return 0;
    case 8:
        s->problem = make_problem(3, 1, 1, 8, 4, 4, 1, 1, "bf16");
        knobs(s, 1, 4, 2, 4, 32, 1, 32, 2);
        s->pack_groups = 8;
        pf(s);
        return 0;
    case 9:
        s->problem = make_problem(3, 1, 2, 4, 8, 8, 1, 1, "fp16");
        knobs(s, 2, 4, 1, 2, 32, 2, 32, 2);
        s->pack_groups = 4;
        s->phase_split = true;
        pf(s);
        return 0;
    case 10:
        s->problem = make_problem(3, 2, 1, 1, 64, 96, 1, 2, "bf16");
        knobs(s, 1, 4, 2, 6, 16, 1, 64, 2);
        pf(s);
        return 0;
    case 11:
        s->problem = make_problem(3, 1, 2, 1, 64, 96, 3, 1, "bf16");
        knobs(s, 1, 4, 2, 2, 32, 2, 32, 2);
        pf(s);
        return 0;
    case 12:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 2, 4, 4, 10, 16, 1, 32, 2);
        s->pingpong = true;
        return 0;
    case 13:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "fp16");
        knobs(s, 2, 4, 4, 6, 16, 1, 32, 2);
        s->pingpong = true;
        s->pp_group = 3;
        s->sched = "iterative-ilp";
        return 0;
    case 14:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 4, 4, 4, 16, 1, 32, 2);
        s->tap_reuse = true;
        pf(s);
        return 0;
    case 15:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 4, 2, 4, 32, 1, 32, 2);
        s->tap_reuse = true;
        s->tap_shift = true;
        return 0;
    case 16:
        s->problem = make_problem(3, 2, 1, 1, 64, 96, 1, 2, "bf16");
        knobs(s, 1, 4, 2, 4, 16, 1, 32, 2);
        s->tap_reuse = true;
        s->tap_shift = true;
        s->split_barrier = true;
        return 0;
    case 17:
        s->problem = make_problem(3, 1, 2, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 4, 2, 2, 16, 1, 32, 3);
        s->phase_split = true;
        s->row_ring = true;
        return 0;
    case 18:
        s->problem = make_problem(3, 1, 2, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 2, 4, 2, 2, 16, 1, 32, 2);
        s->phase_split = true;
        s->pingpong = true;
        s->pp_group = 2;
        return 0;
    case 19:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        *arch = "gfx950";
        return 0;
    case 20:
        s->problem = make_problem(3, 1, 3, 1, 64, 96, 1, 1, "bf16");
        return 0;
    case 21:
        s->problem = make_problem(5, 2, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 4, 2, 4, 16, 1, 32, 2);
        s->prefetch = true;
        s->sched = "max-ilp";
        return 0;
    case 22:
        s->problem = make_problem_1d(3, 1, 1, 1, 64, 96, "bf16");
        knobs(s, 1, 4, 2, 4, 256, 1, 32, 2);
        return 0;
    case 23:
        s->problem = make_problem_1d(7, 3, 9, 1, 64, 96, "fp16");
        knobs(s, 2, 4, 4, 4, 256, 1, 32, 3);
        s->prefetch = true;
        s->split_barrier = true;
        return 0;
    case 24:
        s->problem = make_problem_1d(11, 1, 5, 1, 64, 96, "bf16");
        knobs(s, 2, 4, 4, 8, 512, 1, 32, 2);
        s->pingpong = true;
        return 0;
    case 25:
        s->problem = make_problem_1d(3, 1, 1, 1, 128, 128, "fp16");
        knobs(s, 2, 4, 4, 4, 256, 1, 64, 2);
        return 0;
    case 26:
        s->problem = make_problem_1d(3, 3, 3, 2, 64, 96, "bf16");
        return 0;
    case 27:
        s->problem = make_problem_1d(7, 3, 19, 1, 64, 96, "bf16");
        return 0;
    case 28:
        s->problem = make_problem_1d(11, 5, 25, 1, 64, 96, "fp16");
        knobs(s, 1, 8, 2, 4, 512, 1, 32, 2);
        return 0;
    case 29:
        s->problem = make_problem_rect(7, 1, 3, 0, 17, 17, 1, "bf16");
        knobs(s, 1, 4, 4, 5, 20, 2, 32, 2);
        pf(s);
        return 0;
    case 30:
        s->problem = make_problem_rect(1, 7, 0, 3, 17, 17, 1, "fp16");
        knobs(s, 2, 2, 1, 5, 20, 2, 32, 3);
        pf(s);
        return 0;
    case 31:
        s->problem = make_problem_rect(3, 1, 1, 0, 8, 8, 1, "bf16");
        knobs(s, 4, 2, 2, 2, 8, 1, 32, 3);
        pf(s);
        return 0;
    case 32:
        s->problem = make_problem_rect(1, 3, 0, 1, 8, 8, 1, "fp16");
        knobs(s, 2, 2, 2, 4, 8, 2, 32, 2);
        pf(s);
        return 0;
    case 33:
        s->problem = make_problem_rect(3, 3, 0, -1, 35, 35, 2, "bf16");
        knobs(s, 2, 2, 2, 5, 20, 2, 32, 2);
        pf(s);
        return 0;
    case 34:
        s->problem = make_problem_rect(3, 3, 0, -1, 17, 17, 2, "fp16");
        knobs(s, 4, 2, 2, 5, 20, 2, 32, 2);
        s->phase_split = true;
        pf(s);
        return 0;
    case 35:
        s->problem = make_problem_rect(7, 1, 3, 0, 17, 17, 1, "bf16");
        s->problem.groups = 2;
        s->problem.cpg = 8;
        s->problem.kpg = 8;
        s->pack_groups = 2;
        return 0;
    case 36:
        s->problem = make_problem_rect(3, 1, 2, 0, 17, 17, 1, "bf16");
        s->problem.dil_h = 2;
        return 0;
    case 37:
        s->problem = make_problem(1, 0, 2, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 2, 2, 4, 4, 8, 1, 64, 2);
        s->strided_view = true;
        return 0;
    case 38:
        s->problem = make_problem(1, 0, 2, 1, 64, 96, 1, 1, "fp16");
        knobs(s, 2, 1, 4, 4, 8, 1, 64, 3);
        s->strided_view = true;
        s->fold_n = true;
        pf(s);
        return 0;
    case 39:
        s->problem = make_problem(2, 0, 2, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 2, 4, 4, 32, 1, 64, 2);
        s->strided_view = true;
        s->fold_n = true;
        pf(s);
        return 0;
    case 40:
        s->problem = make_problem(2, 0, 2, 1, 64, 96, 1, 1, "fp16");
        knobs(s, 2, 1, 4, 4, 8, 1, 64, 3);
        s->strided_view = true;
        pf(s);
        return 0;
    case 41:
        s->problem = make_problem(1, 0, 2, 1, 256, 96, 1, 1, "bf16");
        knobs(s, 2, 1, 1, 1, 8, 1, 128, 3);
        s->strided_view = true;
        pf(s);
        return 0;
    case 42:
        s->problem = make_problem(1, 0, 2, 1, 64, 96, 1, 1, "bf16");
        s->fold_n = true;
        return 0;
    case 43:
        s->problem = make_problem(3, 1, 2, 1, 64, 96, 1, 1, "bf16");
        s->strided_view = true;
        return 0;
    case 44:
        s->problem = make_problem_rect(1, 16, 0, 4, 1, 512, 8, "bf16");
        knobs(s, 1, 4, 4, 4, 256, 1, 64, 2);
        s->poly_view = true;
        pf(s);
        return 0;
    case 45:
        s->problem = make_problem_rect(1, 4, 0, 1, 1, 600, 2, "fp16");
        knobs(s, 2, 2, 2, 4, 128, 1, 32, 3);
        s->poly_view = true;
        return 0;
    case 46:
        s->problem = make_problem_rect(1, 16, 0, 4, 1, 512, 8, "fp16");
        knobs(s, 2, 2, 4, 8, 256, 1, 64, 2);
        s->poly_view = true;
        pf(s);
        return 0;
    case 47:
        s->problem = make_problem_rect(1, 3, 0, 1, 1, 600, 2, "bf16");
        s->poly_view = true;
        return 0;
    case 49:
        s->problem = make_problem(3, 1, 2, 1, 64, 128, 1, 1, "fp16");
        knobs(s, 2, 5, 4, 4, 40, 1, 32, 3);
        s->phase_split = true;
        s->row_ring = true;
        pf(s);
        return 0;
    case 50:
        s->problem = make_problem(3, 1, 2, 1, 64, 128, 1, 1, "bf16");
        knobs(s, 2, 4, 4, 4, 8, 4, 32, 3);
        s->row_ring = true;
        return 0;
    case 48:
        s->problem = make_problem_rect(1, 4, 0, 1, 1, 600, 2, "bf16");
        s->problem.cpg = 96;
        knobs(s, 2, 2, 2, 4, 128, 1, 64, 2);
        s->poly_view = true;
        return 0;
    /* The register-staged path (gfx1201). */
    case 51:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 8, 4, 4, 16, 1, 16, 1);
        *arch = "gfx1201";
        return 0;
    case 52:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "fp16");
        knobs(s, 1, 8, 2, 4, 16, 1, 16, 2);
        *arch = "gfx1201";
        return 0;
    case 53:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 8, 2, 2, 8, 4, 16, 2);
        *arch = "gfx1201";
        return 0;
    case 54:
        s->problem = make_problem(3, 1, 1, 8, 4, 4, 1, 1, "bf16");
        knobs(s, 1, 8, 2, 2, 16, 2, 32, 1);
        s->pack_groups = 8;
        *arch = "gfx1201";
        return 0;
    case 55:
        s->problem = make_problem_1d(11, 5, 25, 1, 64, 96, "fp16");
        knobs(s, 1, 4, 2, 4, 256, 1, 16, 2);
        *arch = "gfx1201";
        return 0;
    case 56:
        s->problem = make_problem(3, 1, 2, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 8, 4, 2, 16, 1, 16, 1);
        *arch = "gfx1201";
        return 0;
    case 57:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "fp16");
        knobs(s, 1, 7, 4, 2, 28, 1, 16, 1);
        pf(s);
        *arch = "gfx1201";
        return 0;
    case 58:
        s->problem = make_problem(3, 2, 1, 1, 64, 96, 1, 2, "bf16");
        knobs(s, 1, 8, 2, 4, 16, 1, 16, 2);
        *arch = "gfx1201";
        return 0;
    case 59:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 8, 4, 4, 16, 1, 16, 3);
        *arch = "gfx1201";
        return 0;
    case 60:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 8, 4, 4, 16, 1, 16, 2);
        s->split_barrier = true;
        *arch = "gfx1201";
        return 0;
    case 61:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 8, 4, 4, 16, 1, 16, 2);
        *arch = "gfx1100";
        return 0;
    case 62:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 8, 4, 4, 16, 1, 16, 2);
        return 0;
    case 63:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "fp16");
        knobs(s, 1, 8, 2, 4, 16, 1, 16, 2);
        *arch = "gfx1100";
        return 0;
    case 64:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 8, 2, 2, 8, 4, 16, 2);
        *arch = "gfx11-generic";
        return 0;
    case 65:
        s->problem = make_problem(3, 1, 1, 8, 4, 4, 1, 1, "bf16");
        knobs(s, 1, 8, 2, 2, 16, 2, 32, 1);
        s->pack_groups = 8;
        *arch = "gfx1151";
        return 0;
    case 66:
        s->problem = make_problem_1d(11, 5, 25, 1, 64, 96, "fp16");
        knobs(s, 1, 4, 2, 4, 256, 1, 16, 2);
        *arch = "gfx11-generic";
        return 0;
    case 67:
        s->problem = make_problem(3, 1, 2, 1, 64, 96, 1, 1, "bf16");
        knobs(s, 1, 8, 4, 2, 16, 1, 16, 1);
        *arch = "gfx1100";
        return 0;
    case 68:
        s->problem = make_problem(3, 1, 1, 1, 64, 96, 1, 1, "fp16");
        knobs(s, 1, 7, 4, 2, 28, 1, 16, 1);
        pf(s);
        *arch = "gfx1100";
        return 0;
    case 69:
        s->problem = make_problem(3, 2, 1, 1, 64, 96, 1, 2, "bf16");
        knobs(s, 1, 8, 2, 4, 16, 1, 16, 2);
        *arch = "gfx11-generic";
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

    rocke_direct_fwd_wmma_spec_t spec;
    const char* arch = "gfx1250";
    if(make_cfg(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_direct_fwd_wmma_new(&b, &spec, arch);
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
