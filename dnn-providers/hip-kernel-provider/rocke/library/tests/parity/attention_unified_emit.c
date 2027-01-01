/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/attention_unified_emit.c -- C-side emitter for the unified
 * scalar attention parity harness. Selects one of the sampled configs by
 * argv[1] (the config index), fills a rocke_unified_attention_problem_t
 * identically to the Python emitter attention_unified_emit.py and builds
 * configs 0-5 as the scalar 2D kernel via rocke_build_unified_attention_2d_scalar
 * (kernel name from rocke_unified_attention_2d_scalar_kernel_name), configs 6-7
 * as the scalar split-3D reduce (8 segments) of the problem named in
 * reduce_source() via rocke_build_unified_attention_reduce_scalar_new, and
 * configs 8-10 as the scalar split-3D segment kernel (8 segments; config 10 with
 * a sliding window) of the problem named in segment_source() via
 * rocke_build_unified_attention_3d_scalar_new. Configs 11-15 are further scalar
 * 2D kernels, 16-20 split-3D segment kernels and 21-22 split-3D reduces, each of
 * its own problem with the segment count from own_segments(). Configs 23 and 24
 * are the scalar 2D and split-3D segment kernels given an additive-bias problem,
 * which both engines refuse. Configs 25-30 are scalar 2D kernels with a band
 * bound at the edge of I32_FAR (2**30): 25 and 28 build, the others are refused
 * with the reason the Python emitter pins. It lowers the returned KernelDef
 * via rocke_lower_kernel_to_llvm_ex (arch gfx950, flavor AUTO) and prints the .ll
 * to stdout so the two outputs can be byte-compared.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_attention_unified.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill `p` for config index `idx`. Returns 0 on success, -1 on unknown idx. */
static int make_problem(int idx, rocke_unified_attention_problem_t* p)
{
    *p = rocke_unified_attention_problem_default();
    /* num_seqs is a runtime kernel param (not a build-time constant) in the
     * scalar builders, so its value does not affect the emitted IR. Mirror the
     * Python emitter's choice for clarity; a config may override it. */
    p->num_seqs = 1;
    switch(idx)
    {
    case 0:
        p->head_size = 64;
        p->block_size = 32;
        p->dtype = "bf16";
        p->num_query_heads = 64;
        p->num_kv_heads = 8;
        p->total_q = 128;
        p->max_seqlen_q = 512;
        p->max_seqlen_k = 512;
        p->use_sinks = true;
        p->softcap = 0.0;
        break;
    case 1:
        p->head_size = 128;
        p->block_size = 32;
        p->dtype = "bf16";
        p->num_query_heads = 64;
        p->num_kv_heads = 8;
        p->total_q = 256;
        p->max_seqlen_q = 1024;
        p->max_seqlen_k = 1024;
        p->use_sinks = true;
        p->softcap = 0.0;
        break;
    case 2:
        p->head_size = 256;
        p->block_size = 16;
        p->dtype = "fp16";
        p->num_query_heads = 32;
        p->num_kv_heads = 4;
        p->total_q = 64;
        p->max_seqlen_q = 256;
        p->max_seqlen_k = 256;
        p->use_sinks = false;
        p->softcap = 0.0;
        break;
    case 3:
        p->head_size = 64;
        p->block_size = 16;
        p->dtype = "bf16";
        p->num_query_heads = 16;
        p->num_kv_heads = 2;
        p->total_q = 512;
        p->max_seqlen_q = 2048;
        p->max_seqlen_k = 2048;
        p->use_sinks = true;
        p->sliding_window = 128;
        p->softcap = 0.0;
        break;
    case 4:
        p->head_size = 128;
        p->block_size = 32;
        p->dtype = "bf16";
        p->num_query_heads = 64;
        p->num_kv_heads = 8;
        p->total_q = 1;
        p->max_seqlen_q = 1;
        p->max_seqlen_k = 4096;
        p->use_sinks = false;
        p->softcap = 0.0;
        break;
    case 5:
        p->head_size = 64;
        p->block_size = 32;
        p->dtype = "bf16";
        p->num_query_heads = 128;
        p->num_kv_heads = 16;
        p->total_q = 1024;
        p->max_seqlen_q = 4096;
        p->max_seqlen_k = 4096;
        p->use_sinks = true;
        p->softcap = 50.0;
        break;
    case 11:
        p->head_size = 128;
        p->block_size = 32;
        p->dtype = "bf16";
        p->num_query_heads = 32;
        p->num_kv_heads = 8;
        p->total_q = 64;
        p->max_seqlen_q = 64;
        p->max_seqlen_k = 1024;
        p->use_fp8 = true;
        break;
    case 12:
        p->head_size = 64;
        p->block_size = 16;
        p->dtype = "fp16";
        p->num_query_heads = 16;
        p->num_kv_heads = 4;
        p->total_q = 256;
        p->max_seqlen_q = 256;
        p->max_seqlen_k = 512;
        p->sliding_window = 64;
        p->causal_top_left = true;
        break;
    case 13:
        p->head_size = 128;
        p->block_size = 32;
        p->dtype = "bf16";
        p->num_query_heads = 64;
        p->num_kv_heads = 8;
        p->total_q = 128;
        p->max_seqlen_q = 128;
        p->max_seqlen_k = 1024;
        p->use_sinks = true;
        p->right_bound = 5;
        break;
    case 14:
        p->head_size = 64;
        p->block_size = 64;
        p->dtype = "bf16";
        p->num_query_heads = 8;
        p->num_kv_heads = 8;
        p->total_q = 512;
        p->max_seqlen_q = 512;
        p->max_seqlen_k = 512;
        p->softcap = 30.0;
        p->right_bound = -1;
        break;
    case 15:
        p->head_size = 256;
        p->block_size = 16;
        p->dtype = "fp16";
        p->num_query_heads = 16;
        p->num_kv_heads = 2;
        p->total_q = 32;
        p->max_seqlen_q = 32;
        p->max_seqlen_k = 2048;
        p->use_fp8 = true;
        p->causal_top_left = true;
        p->right_bound = 3;
        break;
    case 16:
        p->head_size = 128;
        p->block_size = 16;
        p->dtype = "bf16";
        p->num_query_heads = 32;
        p->num_kv_heads = 8;
        p->total_q = 4;
        p->max_seqlen_q = 1;
        p->max_seqlen_k = 4096;
        p->num_seqs = 4;
        break;
    case 17:
        p->head_size = 64;
        p->block_size = 32;
        p->dtype = "fp16";
        p->num_query_heads = 16;
        p->num_kv_heads = 16;
        p->total_q = 8;
        p->max_seqlen_q = 2;
        p->max_seqlen_k = 8192;
        p->sliding_window = 256;
        p->num_seqs = 4;
        break;
    case 18:
        p->head_size = 64;
        p->block_size = 16;
        p->dtype = "bf16";
        p->num_query_heads = 64;
        p->num_kv_heads = 8;
        p->total_q = 4;
        p->max_seqlen_q = 1;
        p->max_seqlen_k = 4096;
        p->sliding_window = 128;
        p->causal_top_left = true;
        p->num_seqs = 4;
        break;
    case 19:
        p->head_size = 128;
        p->block_size = 32;
        p->dtype = "fp16";
        p->num_query_heads = 32;
        p->num_kv_heads = 4;
        p->total_q = 16;
        p->max_seqlen_q = 4;
        p->max_seqlen_k = 4096;
        p->use_sinks = true;
        p->right_bound = -1;
        p->num_seqs = 4;
        break;
    case 20:
        p->head_size = 256;
        p->block_size = 64;
        p->dtype = "bf16";
        p->num_query_heads = 16;
        p->num_kv_heads = 2;
        p->total_q = 2;
        p->max_seqlen_q = 1;
        p->max_seqlen_k = 8192;
        p->right_bound = 7;
        p->num_seqs = 2;
        break;
    case 21:
        p->head_size = 128;
        p->block_size = 16;
        p->dtype = "bf16";
        p->num_query_heads = 32;
        p->num_kv_heads = 8;
        p->total_q = 4;
        p->max_seqlen_q = 1;
        p->max_seqlen_k = 4096;
        p->num_seqs = 4;
        break;
    case 22:
        p->head_size = 64;
        p->block_size = 32;
        p->dtype = "fp16";
        p->num_query_heads = 16;
        p->num_kv_heads = 16;
        p->total_q = 8;
        p->max_seqlen_q = 2;
        p->max_seqlen_k = 8192;
        p->num_seqs = 4;
        break;
    case 23: /* config 2 + additive bias: the scalar kernels refuse it. */
        make_problem(2, p);
        p->use_additive_bias = true;
        break;
    /* Configs 25-30: a band bound at the edge of I32_FAR (2**30). */
    case 25: /* config 2 + the largest window below it: built. */
        make_problem(2, p);
        p->sliding_window = (1 << 30) - 1;
        break;
    case 26: /* config 2 + a window at it: refused. */
        make_problem(2, p);
        p->sliding_window = 1 << 30;
        break;
    case 27: /* config 2 + a window of INT32_MAX: refused. */
        make_problem(2, p);
        p->sliding_window = 2147483647;
        break;
    case 28: /* config 13 + the largest right bound below it: built. */
        make_problem(13, p);
        p->right_bound = (1 << 30) - 1;
        break;
    case 29: /* config 13 + a right bound at it: refused. */
        make_problem(13, p);
        p->right_bound = 1 << 30;
        break;
    case 30: /* config 13 + a right bound below -1: refused. */
        make_problem(13, p);
        p->right_bound = -2;
        break;
    default:
        return -1;
    }
    return 0;
}

/* Reduce config index -> the 2D config whose problem it reduces (mirrors the
 * Python _REDUCE_CONFIGS), or -1 for any other config. */
#define NUM_SEGMENTS 8
static int reduce_source(int idx)
{
    switch(idx)
    {
    case 6:
        return 2;
    case 7:
        return 1;
    default:
        return -1;
    }
}

/* Segment config index -> the 2D config whose problem the split-3D segment
 * kernel runs (mirrors the Python _SEGMENT_CONFIGS), or -1 for any other config. */
static int segment_source(int idx)
{
    switch(idx)
    {
    case 8:
        return 2;
    case 9:
        return 1;
    case 10:
        return 3;
    case 24:
        return 23;
    default:
        return -1;
    }
}

/* Configs 16-20 are scalar split-3D segment kernels and 21-22 scalar split-3D
 * reduces of their own problem; their segment count (mirrors the Python
 * _SEGMENTS), or -1 for any other config. */
static int own_segments(int idx)
{
    switch(idx)
    {
    case 16:
        return 8;
    case 17:
        return 4;
    case 18:
        return 8;
    case 19:
        return 16;
    case 20:
        return 8;
    case 21:
        return 8;
    case 22:
        return 16;
    default:
        return -1;
    }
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

    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }

    rocke_unified_attention_problem_t p;
    int red_src = reduce_source(idx);
    int seg_src = segment_source(idx);
    int src = red_src >= 0 ? red_src : (seg_src >= 0 ? seg_src : idx);
    if(make_problem(src, &p) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 1;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = NULL;
    int own_seg = own_segments(idx);
    if(own_seg > 0 && idx >= 21)
    {
        kernel = rocke_build_unified_attention_reduce_scalar_new(&b, &p, own_seg, NULL);
    }
    else if(own_seg > 0)
    {
        kernel = rocke_build_unified_attention_3d_scalar_new(&b, &p, NULL, own_seg);
    }
    else if(red_src >= 0)
    {
        /* The _new entry names the kernel and initializes the builder. */
        kernel = rocke_build_unified_attention_reduce_scalar_new(&b, &p, NUM_SEGMENTS, NULL);
    }
    else if(seg_src >= 0)
    {
        kernel = rocke_build_unified_attention_3d_scalar_new(&b, &p, NULL, NUM_SEGMENTS);
    }
    else
    {
        char kname[256];
        kname[0] = 0;
        rocke_status_t nst
            = rocke_unified_attention_2d_scalar_kernel_name(&p, NULL, kname, sizeof kname);
        if(nst != ROCKE_OK)
        {
            fprintf(stderr, "kernel_name failed: status=%d\n", (int)nst);
            return 1;
        }
        rocke_ir_builder_init(&b, kname);
        kernel = rocke_build_unified_attention_2d_scalar(&b, &p, NULL);
    }
    if(!kernel)
    {
        fprintf(stderr, "build failed for config %d: %s\n", idx, rocke_ir_builder_error(&b));
        return 1;
    }

    if(strcmp(mode, "ll") == 0)
    {
        char* llvm_text = NULL;
        char err[ROCKE_ERR_MSG_CAP];
        err[0] = 0;
        rocke_status_t st = rocke_lower_kernel_to_llvm_ex(
            kernel, ROCKE_LLVM_FLAVOR_AUTO, "gfx950", &llvm_text, err, sizeof err);
        if(st != ROCKE_OK || !llvm_text)
        {
            fprintf(stderr, "lower failed: status=%d err=%s\n", (int)st, err);
            return 1;
        }
        fputs(llvm_text, stdout);
        free(llvm_text);
    }
    else if(strcmp(mode, "ir") == 0)
    {
        char* t = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &t);
        if(st != ROCKE_OK || !t)
        {
            fprintf(stderr, "serialize failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(t, stdout);
        free(t);
    }
    else
    { /* verify */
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
    return 0;
}
