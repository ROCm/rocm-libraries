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
#define CHUNKED                    \
    LENGTHS(256, 1024);            \
    b->causal_bottom_right = true; \
    s->causal_diag_split = true;   \
    b->num_persistent = 304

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
        ROW(99, KDB; b->persist_decode = "bt_hkv_minor"; s->emit_lse = true);
        ROW(100, VPF; b->persist_decode = "bt_hkv_minor"; s->emit_lse = true);
        ROW(101, BIAS; b->sliding_window = 128);
        ROW(102, BIAS; b->sliding_window = 128; PERSIST);
        ROW(103, BIAS; b->sliding_window = 128; s->emit_lse = true; PERSIST);
        ROW(104, BIAS; b->dtype = "fp16"; b->sliding_window = 128; b->block_m = 128;
            b->block_n = 32;
            s->window_wave_skip = true);
        ROW(105, BIAS; b->seqlen_kv = 1024; b->causal_bottom_right = true;
            s->causal_diag_split = true);
        ROW(106, BIAS; b->head_size = 64; s->emit_lse = true; OPT(use_bias_x4, true); PERSIST);
        ROW(107, BIAS; b->head_size = 64);
        ROW(108, BIAS; b->head_size = 64; s->emit_lse = true; OPT(use_bias_x4, false); PERSIST);
        ROW(109, BIAS; b->block_m = 128; b->block_n = 32; b->nonpersist_decode = "bt_hkv_minor");
        ROW(110, BIAS; b->block_m = 128; b->block_n = 32; b->nonpersist_decode = "bt_hkv_minor";
            s->emit_lse = true);
        ROW(111, BIAS; b->causal = false; b->dtype = "fp16"; b->block_m = 128; b->block_n = 32;
            b->nonpersist_decode = "qb_minor");
        ROW(112, BIAS; b->head_size = 64; b->causal = false; b->block_m = 128;
            b->nonpersist_decode = "qb_minor");
        ROW(113, BIAS; b->head_size = 64; b->block_m = 128; b->nonpersist_decode = "bt_hkv_minor";
            s->emit_lse = true);
        /* 114..121: the eight dispatcher kv-split specs, batch 1 (kvs8) and 4 (kvs4); the
         * batch-8 (kvs2) twins are 135..138 (see the Python table). */
        ROW(114, CHUNKED; s->kv_segments = 8);
        ROW(115, CHUNKED; s->kv_segments = 8; b->dtype = "fp16");
        ROW(116, CHUNKED; s->kv_segments = 8; b->head_size = 64; b->waves_per_eu = 4);
        ROW(117, CHUNKED; s->kv_segments = 8; b->head_size = 64; b->dtype = "fp16");
        ROW(118, CHUNKED; s->kv_segments = 4; b->batch = 4);
        ROW(119, CHUNKED; s->kv_segments = 4; b->batch = 4; b->dtype = "fp16");
        ROW(120, CHUNKED; s->kv_segments = 4; b->batch = 4; b->head_size = 64; b->waves_per_eu = 4);
        ROW(121, CHUNKED; s->kv_segments = 4; b->batch = 4; b->head_size = 64; b->dtype = "fp16");
        ROW(122, b->seqlen_kv = 1024; b->causal_bottom_right = true);
        ROW(123, b->seqlen_kv = 2048; b->block_m = 128; b->causal_bottom_right = true;
            s->causal_diag_split = true;
            s->kv_segments = 4);
        ROW(124, b->seqlen_kv = 1024; b->head_size = 64; b->causal_bottom_right = true;
            s->causal_diag_split = true);
        ROW(125, b->seqlen_kv = 1024; b->causal_bottom_right = true; PERSIST);
        /* 126/127: kernel-name token only (lazyrs); bodies match rows 0 and 25 on gfx942. */
        ROW(126, b->lazy_rescale = false);
        ROW(127, b->lazy_rescale = false; PERSIST);
        ROW(128, b->nonpersist_decode = "hq_minor_swz"; b->chiplet_num_xcds = 4);
        ROW(129, b->nonpersist_decode = "hq_minor_swz"; b->chiplet_num_xcds = 1);
        ROW(130, b->persist_decode = "hq_minor_swz"; b->chiplet_num_xcds = 4; PERSIST);
        ROW(131, b->persist_decode = "hq_minor_swz"; b->chiplet_num_xcds = 1; PERSIST);
        /* 132: auto nonpersist decode resolves to hq_minor_swz (MHA, nqb 16, 8192 units). */
        ROW(132, b->batch = 32; LENGTHS(4096, 4096); b->num_kv_heads = 16; b->chiplet_num_xcds = 4);
        /* 133..134: tile extremes (BM512 = 16 waves; D64 BN256 BM256 fills LDS exactly). */
        ROW(133, b->block_m = 512);
        ROW(134, b->head_size = 64; b->block_n = 256; b->block_m = 256; b->lds_k_group_pad = 0);
        /* 135..138: the dispatcher's batch-8 kv-split specs, 118..121 with batch 8 and kvs2. */
        ROW(135, CHUNKED; s->kv_segments = 2; b->batch = 8);
        ROW(136, CHUNKED; s->kv_segments = 2; b->batch = 8; b->dtype = "fp16");
        ROW(137, CHUNKED; s->kv_segments = 2; b->batch = 8; b->head_size = 64; b->waves_per_eu = 4);
        ROW(138, CHUNKED; s->kv_segments = 2; b->batch = 8; b->head_size = 64; b->dtype = "fp16");
        /* 139..146: iglp / k_major crossed with supported grids and features. */
        ROW(139, KDB; s->iglp = true; s->iglp_mode = 0);
        ROW(140, VPF; s->iglp = true; s->iglp_mode = 1);
        ROW(141, KDBVPF; s->iglp = true; s->iglp_mode = 1);
        ROW(142, s->iglp = true; s->iglp_mode = 0; PERSIST);
        ROW(143, s->iglp = true; s->iglp_mode = 0; BIAS);
        ROW(144, s->iglp = true; s->iglp_mode = 1; b->head_size = 64; b->waves_per_eu = 4);
        ROW(145, s->pv_loop_order = "k_major"; b->head_size = 64; b->waves_per_eu = 4; PERSIST);
        ROW(146, s->pv_loop_order = "k_major"; BIAS);
        /* 147..151: o_store_width with LSE / bias, and paged + LSE. */
        ROW(147, s->o_store_width = 1; s->emit_lse = true);
        ROW(148, s->o_store_width = 2; s->emit_lse = true);
        ROW(149, s->o_store_width = 1; BIAS);
        ROW(150, s->o_store_width = 2; BIAS);
        ROW(151, PAGED; b->dtype = "fp16"; s->emit_lse = true);
        /* 152..169: remaining library golden specs not already IR-identical to 0..151. */
        ROW(152, b->head_size = 64; b->block_m = 128; b->waves_per_eu = 4; b->num_persistent = 304);
        ROW(153, b->head_size = 64; b->dtype = "fp16"; b->block_m = 128; b->num_persistent = 304);
        ROW(154, b->head_size = 64; b->block_n = 128);
        ROW(155, b->head_size = 64; b->dtype = "fp16"; b->persist_decode = "qb_major"; PERSIST);
        ROW(156, b->head_size = 64; b->persist_decode = "hkv_major"; PERSIST);
        ROW(157, b->dtype = "fp16"; b->sliding_window = 256);
        ROW(158, b->sliding_window = 128; b->block_m = 128; b->block_n = 32;
            b->num_persistent = 304;
            s->window_wave_skip = true);
        ROW(159, b->head_size = 64; b->sliding_window = 128; b->block_m = 64; b->waves_per_eu = 4;
            b->num_persistent = 304;
            b->use_sinks = true);
        ROW(160, b->dtype = "fp16"; b->sliding_window = 128; b->block_m = 128; b->block_n = 32;
            b->persist_decode = "qb_major";
            s->window_wave_skip = true;
            PERSIST);
        ROW(161, b->head_size = 64; b->sliding_window = 128);
        ROW(162, b->causal = false; b->dtype = "fp16"; b->use_sinks = true);
        ROW(163, b->head_size = 64; b->dtype = "fp16"; b->lds_k_group_pad = 0; b->use_sinks = true);
        ROW(164, b->persist_decode = "qb_major"; b->use_sinks = true; PERSIST);
        ROW(165, b->dtype = "fp16"; b->persist_decode = "hkv_major"; b->use_sinks = true; PERSIST);
        ROW(166, b->head_size = 64; b->block_m = 128; b->waves_per_eu = 4; b->num_persistent = 304;
            b->use_sinks = true);
        ROW(167, b->block_m = 128; s->emit_lse = true; PERSIST);
        ROW(168, b->causal = false; b->dtype = "fp16"; b->block_m = 128; b->block_n = 32;
            b->num_persistent = 304;
            b->nonpersist_decode = "qb_minor";
            s->emit_lse = true;
            s->use_additive_bias = true);
        ROW(169, b->head_size = 64; b->dtype = "fp16"; b->block_m = 128; b->num_persistent = 304;
            s->use_additive_bias = true);
        ROW(170, b->num_query_heads = 32; b->num_kv_heads = 8; b->persist_decode = "xcd_local";
            PERSIST);
        /* 171..174: fp8 KV cache (e4m3fnuz sync-dequant loader). */
        ROW(171, b->head_size = 64; s->kv_storage_dtype = "fp8e4m3");
        ROW(172, b->head_size = 64; b->dtype = "fp16"; s->kv_storage_dtype = "fp8e4m3");
        ROW(173, OPT(use_cfvst, false); s->kv_storage_dtype = "fp8e4m3");
        ROW(174, b->dtype = "fp16"; b->seqlen_kv = 1024; b->causal_bottom_right = true;
            OPT(use_cfvst, false);
            s->emit_lse = true;
            s->kv_storage_dtype = "fp8e4m3");
        /* 175..194: paged KV with multi-sequence, i64 page and persistent forms. */
        ROW(175, PAGED; b->varlen = true; b->batch = 2);
        ROW(176, PAGED; b->varlen = true; b->batch = 2; b->sliding_window = 0);
        ROW(177, PAGED; b->varlen = true; b->batch = 2; s->pv_loop_order = "k_major";
            s->o_store_width = 2);
        ROW(178, PAGED; b->varlen = true; b->batch = 2; b->sliding_window = 0;
            b->causal_bottom_right = true;
            b->head_size = 64;
            b->dtype = "fp16");
        ROW(179, PAGED; b->varlen = true; b->batch = 2; b->sliding_window = 0;
            b->causal_bottom_right = true;
            s->causal_diag_split = true;
            b->seqlen_kv = 1024);
        ROW(180, PAGED; b->varlen = true; b->batch = 2; b->sliding_window = 0;
            s->causal_diag_split = true);
        ROW(181, PAGED; b->varlen = true; b->batch = 2; b->head_size = 64; b->dtype = "fp16");
        ROW(182, PAGED; b->varlen = true; b->batch = 2; b->head_size = 64; b->lds_k_group_pad = 0);
        ROW(183, PAGED; b->varlen = true; b->batch = 2; OPT(use_cfvst, false));
        ROW(184, PAGED; b->varlen = true; b->batch = 2; b->sliding_window = 128; b->block_m = 128;
            b->block_n = 32;
            s->window_wave_skip = true);
        ROW(185, PAGED; b->varlen = true; b->batch = 2; b->use_sinks = true);
        ROW(186, PAGED; b->use_i64_kv_addr = true; b->num_kv_blocks = 1 << 20);
        ROW(187, PAGED; b->use_i64_kv_addr = true; b->num_kv_blocks = 1 << 20; b->varlen = true;
            b->batch = 2;
            b->head_size = 64;
            b->dtype = "fp16";
            b->sliding_window = 0);
        ROW(188, PAGED; b->sliding_window = 0; PERSIST);
        ROW(189, PAGED; b->use_sinks = true; PERSIST);
        ROW(190, PAGED; b->sliding_window = 0; b->use_i64_kv_addr = true; b->head_size = 64;
            b->dtype = "fp16";
            PERSIST);
        ROW(191, PAGED; b->use_sinks = true);
        ROW(192, PAGED; b->varlen = true; b->batch = 2; b->sliding_window = 0;
            b->causal_bottom_right = true;
            b->use_i64_kv_addr = true);
        ROW(193, PAGED; b->head_size = 64; b->sliding_window = 0);
        ROW(194, PAGED; b->varlen = true; b->batch = 3; LENGTHS(1000, 1000));
    default:
        return -1;
    }
#undef KDBVPF
#undef VPF
#undef KDB
#undef BIAS
#undef PERSIST
#undef CHUNKED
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
