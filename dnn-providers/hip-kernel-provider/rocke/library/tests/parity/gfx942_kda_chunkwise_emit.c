/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * library/tests/parity/gfx942_kda_chunkwise_emit.c -- C parity emitter for the
 * gfx942 chunkwise KDA kernel family (prep, fused, scan).
 *
 * Mirrors library/tests/parity/gfx942_kda_chunkwise_emit.py index-for-index:
 *   0..17, 72..78  valid prep, fused, and scan configs
 *   18..71, 79..82 invalid specs exercising every reachable refusal path
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_gfx942_kda_chunkwise.h"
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
    rocke_gfx942_kda_chunk_prep_spec_t prep;
    rocke_gfx942_kda_chunk_fused_spec_t fused;
    rocke_gfx942_kda_chunk_scan_spec_t scan;
} kda_case_t;

static int make_case(long idx, kda_case_t* c)
{
    c->kind = KDA_KIND_PREP;
    c->arch = "gfx942";
    c->prep = rocke_gfx942_kda_chunk_prep_spec_default();
    c->fused = rocke_gfx942_kda_chunk_fused_spec_default();
    c->scan = rocke_gfx942_kda_chunk_scan_spec_default();

    rocke_gfx942_kda_chunk_prep_spec_t* p = &c->prep;
    rocke_gfx942_kda_chunk_fused_spec_t* f = &c->fused;
    rocke_gfx942_kda_chunk_scan_spec_t* s = &c->scan;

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
        /* ---- 0..4: the five existing golden cases ---- */
        PREP(0, (void)0);
        SCAN(1, (void)0);
        SCAN(2, s->has_initial_state = true);
        FUSED(3, (void)0);
        FUSED(4, f->has_initial_state = true);

        /* ---- 5..8: additional valid prep configs ---- */
        PREP(5, p->tile.solve_block = 16);
        PREP(6, p->tile.pad_dk = 16; p->tile.pad_c = 8; p->tile.pad_cb = 16;
             p->tile.waves_per_eu = 2);
        PREP(7, p->head_k = 64; p->tile.chunk = 32; p->tile.tile_atom_m = 16;
             p->tile.solve_block = 8);
        PREP(8, p->head_k = 64; p->tile.chunk = 32; p->tile.tile_atom_m = 32;
             p->tile.solve_block = 16);

        /* ---- 9..12: additional valid fused configs ---- */
        FUSED(9, f->store_final_state = false; f->prefetch_inputs = false);
        FUSED(10, f->has_initial_state = true; f->store_final_state = false;
              f->prefetch_inputs = false;
              f->tile.scan_atom_m = 0;
              f->tile.waves_per_eu = 2);
        FUSED(11, f->head_k = 64; f->head_v = 64; f->tile.chunk = 32; f->tile.tile_atom_m = 16;
              f->tile.scan_atom_m = 16;
              f->tile.solve_block = 8;
              f->prefetch_inputs = false;
              f->overlay_lds = true);
        FUSED(12, f->head_k = 64; f->head_v = 128; f->tile.chunk = 32; f->tile.tile_atom_m = 32;
              f->tile.scan_atom_m = 32;
              f->tile.solve_block = 16;
              f->has_initial_state = true;
              f->prefetch_inputs = false;
              f->overlay_lds = true);

        /* ---- 13..15: additional valid scan configs ---- */
        SCAN(13, s->store_final_state = false);
        SCAN(14, s->has_initial_state = true; s->store_final_state = false; s->tile.scan_atom_m = 0;
             s->tile.waves_per_eu = 2);
        SCAN(15, s->head_k = 64; s->head_v = 128; s->tile.chunk = 32; s->tile.tile_atom_m = 32;
             s->tile.scan_atom_m = 32);

        /* ---- 16..17: additional valid block_size / min_occupancy configs ---- */
        PREP(16, p->tile.block_size = 512);
        SCAN(17, s->head_k = 64; s->head_v = 32; s->tile.block_size = 128; s->min_occupancy = 2);

        /* ---- 18..35: invalid prep specs ---- */
        PREP(18, c->arch = "gfx950");
        PREP(19, p->dtype = "fp16");
        PREP(20, p->tile.tile_atom_m = 24);
        PREP(21, p->tile.chunk = 64);
        PREP(22, p->tile.chunk = 16; p->tile.tile_atom_m = 32);
        PREP(23, p->head_k = 64; p->tile.chunk = 32; p->tile.tile_atom_m = 16;
             p->tile.block_size = 128);
        PREP(24, p->head_k = 24);
        PREP(25, p->tile.chunk = 16; p->tile.pad_cb = -8);
        PREP(26, p->tile.block_size = 128);
        PREP(27, p->head_k = 64; p->tile.block_size = 384);
        PREP(28, p->head_k = 32; p->tile.block_size = 256);
        PREP(29, p->tile.solve_block = 4);
        PREP(30, p->tile.solve_block = 12);
        PREP(31, p->head_k = 16; p->tile.block_size = 32);
        PREP(32, p->tile.pad_dk = 4);
        PREP(33, p->tile.pad_c = 2);
        PREP(34, p->tile.pad_cb = 4);
        PREP(35, p->tile.chunk = 32; p->tile.tile_atom_m = 16; p->tile.scan_atom_m = 16);

        /* ---- 36..43: invalid fused specs (plus scan partition check at 40) ---- */
        FUSED(36, c->arch = "gfx950");
        FUSED(37, f->overlay_lds = true);
        FUSED(38, f->overlay_lds = true; f->prefetch_inputs = false);
        FUSED(39, f->head_v = 128);
        SCAN(40, s->head_k = 48; s->head_v = 128; s->tile.chunk = 32; s->tile.tile_atom_m = 16;
             s->tile.scan_atom_m = 32;
             s->tile.block_size = 256);
        FUSED(41, f->head_v = 128; f->tile.chunk = 16; f->tile.tile_atom_m = 16;
              f->tile.scan_atom_m = 32);
        FUSED(42, f->head_k = 64; f->head_v = 64; f->tile.chunk = 32; f->tile.tile_atom_m = 16;
              f->tile.scan_atom_m = 16;
              f->prefetch_inputs = false;
              f->overlay_lds = false);
        FUSED(43, f->tile.scan_atom_m = 24);

        /* ---- 44..51: invalid scan specs ---- */
        SCAN(44, c->arch = "gfx950");
        SCAN(45, s->dtype = "f32");
        SCAN(46, s->head_v = 128);
        SCAN(47, s->tile.pad_dk = 4);
        SCAN(48, s->tile.pad_cb = 4);
        SCAN(49, s->min_occupancy = 2);
        SCAN(50, s->min_occupancy = 0);
        SCAN(51, s->min_occupancy = -1);

        /* ---- 52..62: non-positive head_k, single-wave prep, str repr escaping ---- */
        PREP(52, p->head_k = 0);
        PREP(53, p->head_k = -16);
        FUSED(54, f->head_k = 0);
        PREP(55, p->head_k = 32; p->tile.block_size = 64);
        PREP(56, p->dtype = "fp16\n");
        PREP(57, p->dtype = "fp16\t");
        PREP(58,
             p->dtype = "a\x01"
                        "b");
        PREP(59, p->dtype = "it's\n");
        PREP(60,
             p->dtype = "a\x7f"
                        "b\\c\rd");
        PREP(61,
             p->dtype = "x\xc2\x85"
                        "y\xc3\xa9");
        PREP(62, p->dtype = "a'b\"c\n");

        /* ---- 63..65: non-positive head_k refused identically by both scan validators ---- */
        SCAN(63, s->head_k = 0);
        SCAN(64, s->head_k = -16);
        SCAN(65, s->head_k = -128);

        /* ---- 66..68: non-positive head_v refused identically by the fused and scan validators ---- */
        FUSED(66, f->head_v = 0);
        SCAN(67, s->head_v = 0);
        SCAN(68, s->head_v = -16);

        /* ---- 69..71: zero or negative waves, which satisfy the head_v == atom.m * waves equality ---- */
        SCAN(69, s->head_v = 0; s->tile.block_size = 0);
        SCAN(70, s->head_v = -16; s->tile.block_size = -64);
        SCAN(71, s->tile.block_size = 0);

        /* ---- 72..78: valid configs setting fields the C++ twin reads ---- */
        PREP(72, p->name = "custom_kda_prep");
        PREP(73, p->head_v = 128);
        FUSED(74, f->name = "custom_kda_fused");
        FUSED(75, f->tile.pad_dk = 16; f->tile.pad_c = 8);
        FUSED(76, f->head_k = 64; f->head_v = 32; f->tile.block_size = 128; f->tile.pad_cb = 16);
        SCAN(77, s->name = "custom_kda_scan");
        SCAN(78, s->tile.pad_dk = 16; s->tile.pad_c = 8; s->tile.pad_cb = 16);

        /* ---- 79..82: refusals (solve_block == 0, repr of U+00A0 / U+00AD) ---- */
        PREP(79, p->tile.solve_block = 0);
        FUSED(80, f->tile.solve_block = 0);
        PREP(81,
             p->dtype = "a\xc2\xa0"
                        "b");
        PREP(82,
             p->dtype = "a\xc2\xad"
                        "b");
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
        fprintf(stderr, "usage: %s <config_index 0..82> [ll|ir|verify]\n", argv[0]);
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
        kernel = rocke_build_gfx942_kda_chunk_prep_new(&b, &c.prep, c.arch);
    else if(c.kind == KDA_KIND_FUSED)
        kernel = rocke_build_gfx942_kda_chunk_fused_new(&b, &c.fused, c.arch);
    else
        kernel = rocke_build_gfx942_kda_chunk_scan_new(&b, &c.scan, c.arch);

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
