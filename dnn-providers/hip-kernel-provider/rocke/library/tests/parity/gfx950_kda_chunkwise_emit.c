/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * library/tests/parity/gfx950_kda_chunkwise_emit.c -- C parity emitter for the
 * gfx950 chunkwise KDA & GDN kernel family (prep, fused, scan).
 *
 * Mirrors library/tests/parity/gfx950_kda_chunkwise_emit.py index-for-index:
 *   0..25, 78..81, 100..107 valid prep, fused, and scan configs (including all 20 golden cases)
 *   26..77, 82..99 invalid specs exercising every reachable refusal path
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_gfx950_kda_chunkwise.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

typedef enum
{
    KDA_KIND_PREP = 0,
    KDA_KIND_FUSED = 1,
    KDA_KIND_SCAN = 2,
} kda_kind_t;

typedef struct
{
    kda_kind_t kind;
    const char* arch;
    rocke_gfx950_kda_chunk_prep_spec_t prep;
    rocke_gfx950_kda_chunk_fused_spec_t fused;
    rocke_gfx950_kda_chunk_scan_spec_t scan;
} kda_case_t;

static rocke_gfx950_kda_tile_spec_t c16_tile(void)
{
    rocke_gfx950_kda_tile_spec_t t = rocke_gfx950_kda_tile_spec_default();
    t.chunk = 16;
    t.block_size = 512;
    t.pad_cb = 16;
    t.tile_atom_m = 16;
    t.scan_atom_m = 16;
    return t;
}

static int make_case(long idx, kda_case_t* c)
{
    c->kind = KDA_KIND_PREP;
    c->arch = "gfx950";
    c->prep = rocke_gfx950_kda_chunk_prep_spec_default();
    c->fused = rocke_gfx950_kda_chunk_fused_spec_default();
    c->scan = rocke_gfx950_kda_chunk_scan_spec_default();

    rocke_gfx950_kda_chunk_prep_spec_t* p = &c->prep;
    rocke_gfx950_kda_chunk_fused_spec_t* f = &c->fused;
    rocke_gfx950_kda_chunk_scan_spec_t* s = &c->scan;

#define PREP(i, ...)             \
    case i:                      \
        c->kind = KDA_KIND_PREP; \
        __VA_ARGS__;             \
        break
#define FUSED(i, ...)             \
    case i:                       \
        c->kind = KDA_KIND_FUSED; \
        __VA_ARGS__;              \
        break
#define SCAN(i, ...)             \
    case i:                      \
        c->kind = KDA_KIND_SCAN; \
        __VA_ARGS__;             \
        break

    switch(idx)
    {
        /* ---- 0..19: the 20 existing golden cases ---- */
        PREP(0, (void)0);
        PREP(1, p->tile = c16_tile());
        PREP(2, p->raw_inputs = true; p->fuse_qk_l2norm = true; p->fuse_gate = true;
             p->fuse_beta_sigmoid = true;
             p->has_dt_bias = true);
        PREP(3, p->raw_inputs = true; p->fuse_qk_l2norm = true; p->fuse_gate = true;
             p->fuse_beta_sigmoid = true;
             p->has_dt_bias = true;
             p->gate_kind = "gdn");
        PREP(4, p->raw_inputs = true; p->fuse_qk_l2norm = true; p->fuse_gate = true;
             p->fuse_beta_sigmoid = true;
             p->has_dt_bias = true;
             p->gate_kind = "gdn";
             p->kv_group = 2);
        SCAN(5, (void)0);
        SCAN(6, s->tile = c16_tile());
        SCAN(7, s->has_initial_state = true);
        SCAN(8, s->store_final_state = false);
        SCAN(9, s->has_initial_state = true; s->store_final_state = false);
        SCAN(10, s->tile.block_size = 128; s->tile.scan_atom_m = 0; s->value_splits = 2;
             s->token_major_io = true);
        SCAN(11, s->tile.block_size = 64; s->tile.scan_atom_m = 0; s->value_splits = 4;
             s->token_major_io = true);
        SCAN(12, s->tile.block_size = 64; s->tile.scan_atom_m = 16; s->value_splits = 8;
             s->token_major_io = true);
        FUSED(13, (void)0);
        FUSED(14, f->tile = rocke_gfx950_kda_tile_spec_default());
        FUSED(15, f->tile = c16_tile());
        FUSED(16, f->has_initial_state = true);
        FUSED(17, f->store_final_state = false);
        FUSED(18, f->has_initial_state = true; f->store_final_state = false);
        FUSED(19, f->tile = rocke_gfx950_kda_tile_spec_default(); f->prefetch_inputs = false;
              f->overlay_lds = true);

        /* ---- 20..25: additional valid modes ---- */
        PREP(20, p->raw_inputs = true; p->fuse_gate = true; p->lower_bound = -3.5);
        PREP(21, p->raw_inputs = true; p->fuse_qk_l2norm = true; p->fuse_beta_sigmoid = true);
        PREP(22, p->raw_inputs = true; p->fuse_qk_l2norm = true; p->fuse_gate = true;
             p->fuse_beta_sigmoid = true;
             p->has_dt_bias = false;
             p->gate_kind = "gdn";
             p->kv_group = 4);
        PREP(23, p->tile.block_size = 512; p->tile.pad_dk = 16; p->tile.pad_c = 8;
             p->tile.pad_cb = 16;
             p->tile.tile_atom_m = 16;
             p->tile.solve_block = 32;
             p->tile.waves_per_eu = 2);
        FUSED(24, f->has_initial_state = true; f->store_final_state = false;
              f->prefetch_inputs = false;
              f->overlay_lds = true;
              f->tile = rocke_gfx950_kda_tile_spec_default();
              f->tile.block_size = 512;
              f->tile.pad_dk = 8;
              f->tile.pad_cb = 8;
              f->tile.tile_atom_m = 16;
              f->tile.scan_atom_m = 16;
              f->tile.solve_block = 16;
              f->tile.waves_per_eu = 2);
        SCAN(25, s->tile.pad_dk = 16; s->tile.pad_cb = 16; s->tile.waves_per_eu = 2;
             s->min_occupancy = 1;
             s->token_major_io = true);

        /* ---- 26..55: invalid prep specs ---- */
        PREP(26, c->arch = "gfx942");
        PREP(27, p->dtype = "fp16");
        PREP(28, p->gate_kind = "banana");
        PREP(29, p->gate_kind = "gdn");
        PREP(30, p->raw_inputs = true; p->fuse_qk_l2norm = true; p->gate_kind = "gdn");
        PREP(31, p->raw_inputs = true; p->fuse_gate = true; p->fuse_beta_sigmoid = true;
             p->gate_kind = "gdn");
        PREP(32, p->raw_inputs = true; p->fuse_gate = true; p->fuse_qk_l2norm = true;
             p->gate_kind = "gdn");
        PREP(33, p->kv_group = 0);
        PREP(34, p->raw_inputs = true; p->fuse_qk_l2norm = true; p->fuse_gate = true;
             p->fuse_beta_sigmoid = true;
             p->gate_kind = "gdn";
             p->kv_group = 3);
        PREP(35, p->kv_group = 2);
        PREP(36, p->raw_inputs = true; p->has_dt_bias = true);
        PREP(37, p->fuse_gate = true);
        PREP(38, p->head_k = 64; p->raw_inputs = true; p->fuse_qk_l2norm = true);
        PREP(39, p->raw_inputs = true);
        PREP(40, p->tile.tile_atom_m = 24);
        PREP(41, p->tile.chunk = 64);
        PREP(42, p->tile.chunk = 16; p->tile.tile_atom_m = 32);
        PREP(43, p->head_k = 64; p->tile.chunk = 32; p->tile.tile_atom_m = 16;
             p->tile.block_size = 128);
        PREP(44, p->head_k = 24);
        PREP(45, p->tile.chunk = 16; p->tile.block_size = 512; p->tile.pad_cb = 8;
             p->tile.tile_atom_m = 16);
        PREP(46, p->tile.block_size = 128);
        PREP(47, p->head_k = 64; p->tile.block_size = 384);
        PREP(48, p->head_k = 32; p->tile.block_size = 256);
        PREP(49, p->tile.solve_block = 4);
        PREP(50, p->tile.solve_block = 12);
        PREP(51, p->head_k = 16; p->tile.block_size = 32);
        PREP(52, p->tile.pad_dk = 4);
        PREP(53, p->tile.pad_c = 2);
        PREP(54, p->tile.pad_cb = 4);
        PREP(55, p->head_k = 512; p->tile.block_size = 1024);

        /* ---- 56..63: invalid fused specs (plus scan partition check at 60) ---- */
        FUSED(56, c->arch = "gfx942");
        FUSED(57, f->tile = rocke_gfx950_kda_tile_spec_default(); f->overlay_lds = true);
        FUSED(58, f->tile = c16_tile(); f->prefetch_inputs = false; f->overlay_lds = true);
        FUSED(59, f->head_v = 64);
        SCAN(60, s->head_k = 48; s->head_v = 128; s->tile.chunk = 32; s->tile.tile_atom_m = 32;
             s->tile.scan_atom_m = 32;
             s->tile.block_size = 256);
        FUSED(61, f->head_v = 128; f->tile = rocke_gfx950_kda_tile_spec_default();
              f->tile.chunk = 16;
              f->tile.block_size = 256;
              f->tile.pad_cb = 16;
              f->tile.tile_atom_m = 16;
              f->tile.scan_atom_m = 32);
        FUSED(62, f->head_k = 256; f->head_v = 256; f->tile = rocke_gfx950_kda_tile_spec_default();
              f->tile.block_size = 512;
              f->tile.pad_dk = 16;
              f->tile.pad_cb = 16;
              f->tile.tile_atom_m = 32;
              f->tile.scan_atom_m = 32;
              f->prefetch_inputs = false;
              f->overlay_lds = false);
        FUSED(63, f->tile = rocke_gfx950_kda_tile_spec_default(); f->tile.scan_atom_m = 24);

        /* ---- 64..77: invalid scan specs + _fused_lds_layout overflow ---- */
        SCAN(64, c->arch = "gfx942");
        SCAN(65, s->dtype = "f32");
        SCAN(66, s->value_splits = 3);
        SCAN(67, s->head_v = 100; s->value_splits = 8);
        SCAN(68, s->head_v = 16; s->tile.block_size = 64; s->tile.scan_atom_m = 32);
        SCAN(69, s->head_v = 64);
        SCAN(70, s->tile.pad_dk = 4);
        SCAN(71, s->tile.pad_cb = 4);
        SCAN(72, s->head_k = 96);
        SCAN(73, s->head_k = 2048);
        SCAN(74, s->min_occupancy = 3);
        SCAN(75, s->min_occupancy = 0);
        SCAN(76, s->min_occupancy = -1);
        FUSED(77, f->prefetch_inputs = false; f->overlay_lds = true;
              f->tile = rocke_gfx950_kda_tile_spec_default();
              f->tile.block_size = 512;
              f->tile.pad_dk = 16;
              f->tile.pad_cb = 16;
              f->tile.tile_atom_m = 16;
              f->tile.scan_atom_m = 16);

        /* ---- 78..81: additional valid parity reach ---- */
        PREP(78, p->name = "custom_kda_prep");
        PREP(79, p->head_k = 64);
        PREP(80, p->raw_inputs = true; p->fuse_qk_l2norm = true);
        FUSED(81, f->prefetch_inputs = false; f->overlay_lds = false);

        /* ---- 82..85: non-positive head_k refused identically by both engines ---- */
        PREP(82, p->head_k = 0);
        PREP(83, p->head_k = -8);
        SCAN(84, s->head_k = 0);
        FUSED(85, f->head_k = 0);

        /* ---- 86..88: non-positive head_v refused identically by the fused and scan validators ---- */
        FUSED(86, f->head_v = 0);
        SCAN(87, s->head_v = 0);
        SCAN(88, s->head_v = -16);

        /* ---- 89..91: zero or negative waves, which satisfy the v-slice == atom.m * waves equality ---- */
        SCAN(89, s->head_v = 0; s->tile.block_size = 0);
        SCAN(90, s->head_v = 0; s->tile.block_size = 32);
        SCAN(91, s->tile.block_size = 0);
        /* 92: negative waves reach the n_slot % block_size slot check (floor-mod signs) */
        SCAN(92, s->head_v = -128; s->tile.block_size = -256);

        /* ---- 93..99: refusals (single-wave prep, solve_block == 0, lower_bound) ---- */
        PREP(93, p->head_k = 32; p->tile.chunk = 32; p->tile.tile_atom_m = 32;
             p->tile.block_size = 64;
             p->tile.solve_block = 16);
        PREP(94, p->tile.solve_block = 0);
        FUSED(95, f->tile.solve_block = 0);
        PREP(96, p->raw_inputs = true; p->fuse_gate = true; p->lower_bound = 0.0);
        PREP(97, p->raw_inputs = true; p->fuse_gate = true; p->lower_bound = 1.5);
        PREP(98, p->raw_inputs = true; p->fuse_gate = true; p->lower_bound = -INFINITY);
        PREP(99, p->raw_inputs = true; p->fuse_gate = true; p->lower_bound = NAN);

        /* ---- 100..107: valid configs ---- */
        FUSED(100, f->head_k = 16; f->head_v = 16; f->tile = rocke_gfx950_kda_tile_spec_default();
              f->tile.chunk = 32;
              f->tile.block_size = 64;
              f->tile.tile_atom_m = 32;
              f->tile.solve_block = 8;
              f->tile.scan_atom_m = 16);
        PREP(101, p->raw_inputs = true; p->fuse_beta_sigmoid = true);
        PREP(102, p->raw_inputs = true; p->fuse_gate = true; p->has_dt_bias = true);
        PREP(103, p->raw_inputs = true; p->fuse_qk_l2norm = true; p->fuse_gate = true);
        PREP(104, p->raw_inputs = true; p->fuse_qk_l2norm = true; p->fuse_gate = true;
             p->has_dt_bias = true);
        PREP(105, p->raw_inputs = true; p->fuse_gate = true; p->fuse_beta_sigmoid = true);
        PREP(106, p->raw_inputs = true; p->fuse_gate = true; p->fuse_beta_sigmoid = true;
             p->has_dt_bias = true);
        PREP(107, p->raw_inputs = true; p->fuse_qk_l2norm = true; p->fuse_gate = true;
             p->fuse_beta_sigmoid = true);
        PREP(108, p->raw_inputs = true; p->fuse_gate = true; p->lower_bound = 0.1);

    default:
        return -1;
    }

#undef PREP
#undef FUSED
#undef SCAN
    return 0;
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2 || argc > 3)
    {
        fprintf(stderr, "usage: %s <config_index 0..108> [ll|ir|verify]\n", argv[0]);
        return 2;
    }
    const char* mode = argc == 3 ? argv[2] : "ll";
    if(strcmp(mode, "ll") && strcmp(mode, "ir") && strcmp(mode, "verify"))
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    char* end = NULL;
    long idx = strtol(argv[1], &end, 10);
    kda_case_t c;
    if(end == argv[1] || *end || make_case(idx, &c) != 0)
    {
        fprintf(stderr, "unknown config index %s\n", argv[1]);
        return 1;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = NULL;
    if(c.kind == KDA_KIND_PREP)
        kernel = rocke_build_gfx950_kda_chunk_prep_new(&b, &c.prep, c.arch);
    else if(c.kind == KDA_KIND_FUSED)
        kernel = rocke_build_gfx950_kda_chunk_fused_new(&b, &c.fused, c.arch);
    else
        kernel = rocke_build_gfx950_kda_chunk_scan_new(&b, &c.scan, c.arch);

    int rc = 0;
    if(!kernel)
    {
        const char* m = rocke_ir_builder_error(&b);
        fprintf(stderr, "builder error: %s\n", m ? m : "(no message)");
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
                  : rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, c.arch, &text);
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
