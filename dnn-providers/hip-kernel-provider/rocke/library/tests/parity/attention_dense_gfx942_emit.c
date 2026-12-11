/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_gfx942_attention_dense_builder.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

static int make_spec(long idx, rocke_gfx942_attention_dense_spec_t* s)
{
    *s = rocke_gfx942_attention_dense_spec_default();
    rocke_attention_dense_spec_t* b = &s->base;
    b->batch = 1;
    b->seqlen_q = b->seqlen_kv = 512;
    b->num_query_heads = 16;
    b->num_kv_heads = 4;
    b->head_size = 128;
    b->dtype = "bf16";
    b->causal = true;
    b->block_n = 64;

#define ROW(i, ...)  \
    case i:          \
        __VA_ARGS__; \
        break
#define OPT(field, value)  \
    s->has_##field = true; \
    s->field = (value)
#define LENGTHS(q, k)  \
    b->seqlen_q = (q); \
    b->seqlen_kv = (k)
#define EMPTY_WINDOW  \
    LENGTHS(256, 64); \
    b->sliding_window = 64
#define PAGED              \
    b->paged = true;       \
    b->block_size = 16;    \
    b->num_kv_blocks = 64; \
    b->sliding_window = 256
#define PERSIST           \
    b->persistent = true; \
    b->num_persistent = 304
#define BIAS s->use_additive_bias = true
#define KDB  \
    PERSIST; \
    s->lds_num_buffers = 2
#define VPF  \
    PERSIST; \
    s->v_reg_prefetch = true
#define KDBVPF \
    KDB;       \
    s->v_reg_prefetch = true

    switch(idx)
    {
        ROW(0, (void)0);
        ROW(1, b->dtype = "fp16");
        ROW(2, b->causal = false);
        ROW(3, b->dtype = "fp16"; b->causal = false);
        ROW(4, b->head_size = 64; b->lds_k_group_pad = 0);
        ROW(5, b->head_size = 64; b->dtype = "fp16"; b->lds_k_group_pad = 0);
        ROW(6, b->head_size = 64; b->causal = false; b->lds_k_group_pad = 0);
        ROW(7, b->head_size = 64; b->dtype = "fp16"; b->causal = false; b->lds_k_group_pad = 0);
        ROW(8, b->head_size = 64; b->waves_per_eu = 4);
        ROW(9, b->head_size = 64; b->dtype = "fp16");
        ROW(10, b->head_size = 64; b->block_n = 128; b->lds_k_group_pad = 0);
        ROW(11, b->head_size = 64; b->block_n = 128; b->waves_per_eu = 4);
        ROW(12, b->block_m = 128);
        ROW(13, b->block_m = 128; b->block_n = 32);
        ROW(14, b->block_m = 64; b->block_n = 64; b->head_size = 64; b->waves_per_eu = 4);
        ROW(15, b->nonpersist_decode = "qb_minor");
        ROW(16, b->nonpersist_decode = "bt_hkv_minor");
        ROW(17, b->nonpersist_decode = "hq_minor_swz");
        ROW(18, s->causal_diag_split = true);
        ROW(19, b->causal_bottom_right = true);
        ROW(20, b->causal_bottom_right = true; s->causal_diag_split = true);
        ROW(21, b->causal_bottom_right = true; s->causal_diag_split = true; s->kv_segments = 4);
        ROW(22, b->causal_bottom_right = true; s->causal_diag_split = true; b->head_size = 64);
        ROW(23, s->kv_segments = 2);
        ROW(24, s->kv_segments = 2; s->causal_diag_split = true);
        ROW(25, PERSIST);
        ROW(26, b->dtype = "fp16"; PERSIST);
        ROW(27, b->causal = false; PERSIST);
        ROW(28, b->head_size = 64; b->lds_k_group_pad = 0; PERSIST);
        ROW(29, b->head_size = 64; b->waves_per_eu = 4; PERSIST);
        ROW(30, b->persist_decode = "qb_major"; PERSIST);
        ROW(31, b->persist_decode = "hkv_major"; b->dtype = "fp16"; PERSIST);
        ROW(32, b->persist_decode = "hq_minor_swz"; PERSIST);
        ROW(33, b->interleave = true; PERSIST);
        ROW(34, b->causal_bottom_right = true; PERSIST);
        ROW(35, b->sliding_window = 128);
        ROW(36, b->sliding_window = 256);
        ROW(37, b->sliding_window = 128; s->window_wave_skip = true);
        ROW(38, b->sliding_window = 256; s->window_wave_skip = true);
        ROW(39, b->sliding_window = 128; b->head_size = 64; b->waves_per_eu = 4);
        ROW(40, b->sliding_window = 128; PERSIST);
        ROW(41, b->sliding_window = 256; PERSIST);
        ROW(42, b->sliding_window = 128; s->window_wave_skip = true; PERSIST);
        ROW(43, EMPTY_WINDOW);
        ROW(44, EMPTY_WINDOW; PERSIST);
        ROW(45, b->use_sinks = true);
        ROW(46, b->use_sinks = true; b->head_size = 64; b->waves_per_eu = 4);
        ROW(47, b->use_sinks = true; b->sliding_window = 128);
        ROW(48, b->use_sinks = true; b->sliding_window = 128; PERSIST);
        ROW(49, b->use_sinks = true; PERSIST);
        ROW(50, s->emit_lse = true);
        ROW(51, s->emit_lse = true; PERSIST);
        ROW(52, s->emit_lse = true; EMPTY_WINDOW);
        ROW(53, s->emit_lse = true; EMPTY_WINDOW; PERSIST);
        ROW(54, s->emit_lse = true; b->use_sinks = true; EMPTY_WINDOW; PERSIST);
        ROW(55, PAGED; b->dtype = "fp16");
        ROW(56, PAGED; b->dtype = "fp16"; b->sliding_window = 0);
        ROW(57, PAGED; b->dtype = "fp16"; b->head_size = 64);
        ROW(58, PAGED; b->dtype = "fp16"; b->sliding_window = 0; b->block_m = 128);
        ROW(59, PAGED; b->dtype = "fp16"; b->block_m = 128; b->block_n = 32;
            s->window_wave_skip = true);
        ROW(60, PAGED; b->dtype = "bf16"; b->head_size = 64; b->block_m = 64; b->block_size = 32);
        ROW(61, KDB);
        ROW(62, VPF);
        ROW(63, KDBVPF);
        ROW(64, KDB; b->persist_decode = "qb_major");
        ROW(65, VPF; b->persist_decode = "qb_major");
        ROW(66, KDBVPF; b->persist_decode = "qb_major");
        ROW(67, KDBVPF; s->emit_lse = true);
        ROW(68, KDB; s->causal_diag_split = true);
        ROW(69, VPF; s->causal_diag_split = true);
        ROW(70, KDBVPF; s->lds_row_pad = 4; s->causal_diag_split = true);
        ROW(71, BIAS);
        ROW(72, BIAS; OPT(use_bias_x4, false));
        ROW(73, BIAS; b->dtype = "fp16"; b->causal = false);
        ROW(74, BIAS; b->head_size = 64; b->waves_per_eu = 4);
        ROW(75, BIAS; b->head_size = 64; OPT(use_bias_x4, false));
        ROW(76, BIAS; b->head_size = 64; b->dtype = "fp16"; b->causal = false);
        ROW(77, BIAS; PERSIST);
        ROW(78, BIAS; OPT(use_bias_x4, false); PERSIST);
        ROW(79, BIAS; b->dtype = "fp16"; b->persist_decode = "hkv_major"; PERSIST);
        ROW(80, BIAS; s->emit_lse = true; b->sliding_window = 128);
        ROW(81, BIAS; b->sliding_window = 128; s->window_wave_skip = true; b->dtype = "fp16");
        ROW(82, BIAS; s->emit_lse = true; b->use_sinks = true);
        ROW(83, BIAS; b->causal_bottom_right = true; s->causal_diag_split = true);
        ROW(84, BIAS; b->nonpersist_decode = "qb_minor"; b->block_m = 256; b->block_n = 32;
            s->emit_lse = true);
        ROW(85, s->iglp = true; s->iglp_mode = 0);
        ROW(86, s->iglp = true; s->iglp_mode = 1);
        ROW(87, s->pv_loop_order = "k_major");
        ROW(88, s->pv_loop_order = "k_major"; s->pv_priority = 1);
        ROW(89, s->o_store_width = 1);
        ROW(90, s->o_store_width = 2);
        ROW(91, s->pv_priority = 2);
        ROW(92, OPT(pv_sched_fence_mask, 0x10));
        ROW(93, OPT(use_cfvst, false));
        ROW(94, OPT(use_v_swizzle, false));
        ROW(95, OPT(v_row_pad, 8); OPT(use_v_swizzle, false));
        ROW(96, OPT(use_exp2_fast, true));
        ROW(97, OPT(use_exp2_fast, false); PERSIST);
        ROW(98, s->lds_row_pad = 0; PERSIST);
    default:
        return -1;
    }
#undef KDBVPF
#undef VPF
#undef KDB
#undef BIAS
#undef PERSIST
#undef PAGED
#undef EMPTY_WINDOW
#undef LENGTHS
#undef OPT
#undef ROW
    return 0;
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2 || argc > 3)
    {
        fprintf(stderr, "usage: %s <config_index> [ll|ir|verify]\n", argv[0]);
        return 2;
    }
    const char* mode = argc == 3 ? argv[2] : "ll";
    if(strcmp(mode, "ll") && strcmp(mode, "ir") && strcmp(mode, "verify"))
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    char* end;
    long idx = strtol(argv[1], &end, 10);
    rocke_gfx942_attention_dense_spec_t spec;
    if(end == argv[1] || *end || make_spec(idx, &spec) != 0)
    {
        fprintf(stderr, "unknown config index %s\n", argv[1]);
        return 1;
    }
    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_gfx942_build_attention_dense_new(&b, &spec, "gfx942");
    int rc = 0;
    if(!kernel)
    {
        fprintf(stderr, "build failed: err=%s\n", b.err);
        rc = 1;
    }
    else if(strcmp(mode, "verify") == 0)
    {
        rocke_diag_t* diags = NULL;
        size_t n = 0;
        rocke_verify(kernel, &diags, &n);
        for(size_t i = 0; i < n; ++i)
        {
            char* text = rocke_diag_to_string(&diags[i]);
            if(text)
                puts(text);
            else
                rc = 1;
            free(text);
        }
        rocke_diags_free(diags, n);
    }
    else
    {
        char* text = NULL;
        rocke_status_t status
            = strcmp(mode, "ir") == 0
                  ? rocke_ir_serialize(kernel, &text)
                  : rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, "gfx942", &text);
        if(status == ROCKE_OK && text)
            fputs(text, stdout);
        else
        {
            fprintf(stderr, "%s emission failed: status=%d\n", mode, (int)status);
            rc = 1;
        }
        free(text);
    }
    rocke_ir_builder_free(&b);
    return rc;
}
