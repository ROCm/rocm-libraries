/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/attention_fwd_band_emit.c -- C-side emitter for the forward
 * band of helper_rocke.helpers.attention_band.h (TiledBand, diagonal_offset).
 * Builds, identically to the Python emitter attention_fwd_band_emit.py, a probe
 * kernel that calls every entry point once, lowers it via
 * rocke_lower_kernel_to_llvm (flavor AUTO) and prints the .ll to stdout so the
 * two outputs can be byte-compared.
 *
 * argv[1] is the config index (arch, tile, right_bound, window, top_left;
 * decoded exactly as _decode in the Python emitter). Optional argv[2] selects
 * the output mode:
 *   "ll"     (default) - lower to LLVM and print
 *   "ir"               - print ck.dsl.ir/v1 serialization
 *   "verify"           - run verifier; print each diagnostic on its own line
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/helper_rocke.helpers.attention_band.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

typedef struct
{
    int last_row, block_k;
} tile_t;

/* Same tile lists as TILES in the Python emitter. */
static const tile_t TILES_GFX942[] = {{15, 32}, {63, 64}};
static const tile_t TILES_GFX950[] = {{15, 64}, {31, 128}};

typedef struct
{
    const char* arch;
    const tile_t* tiles;
    int n_tiles;
} arch_tiles_t;

static const arch_tiles_t ARCHES[] = {
    {"gfx942", TILES_GFX942, (int)(sizeof(TILES_GFX942) / sizeof(TILES_GFX942[0]))},
    {"gfx950", TILES_GFX950, (int)(sizeof(TILES_GFX950) / sizeof(TILES_GFX950[0]))},
};

/* Same order as RIGHTS / WINDOWS / TOP_LEFT in the Python emitter. */
static const int RIGHTS[] = {-1, 0, 3};
#define N_RIGHTS 3
#define N_WINDOWS 2
#define N_TOP_LEFT 2
#define SPAN (N_RIGHTS * N_WINDOWS * N_TOP_LEFT)

typedef struct
{
    const char* arch;
    tile_t tile;
    int right;
    bool has_window;
    bool top_left;
} config_t;

/* Decode `idx`; returns 0 on success, -1 if unknown. */
static int decode(int idx, config_t* cfg)
{
    int base = 0;
    for(size_t a = 0; a < sizeof(ARCHES) / sizeof(ARCHES[0]); ++a)
    {
        int span = ARCHES[a].n_tiles * SPAN;
        if(idx >= 0 && idx < base + span)
        {
            int rel = idx - base;
            int rest = rel % SPAN;
            cfg->arch = ARCHES[a].arch;
            cfg->tile = ARCHES[a].tiles[rel / SPAN];
            cfg->right = RIGHTS[rest / (N_WINDOWS * N_TOP_LEFT)];
            rest %= N_WINDOWS * N_TOP_LEFT;
            cfg->has_window = (rest / N_TOP_LEFT) != 0;
            cfg->top_left = (rest % N_TOP_LEFT) != 0;
            return 0;
        }
        base += span;
    }
    return -1;
}

#define MAX_RES 32

typedef struct
{
    rocke_value_t* v[MAX_RES];
    int n;
} results_t;

static void push(results_t* r, rocke_value_t* v)
{
    if(v != NULL && r->n < MAX_RES)
    {
        r->v[r->n++] = v;
    }
}

/* Build the probe kernel of config `cfg` into `b`. 0 on success. */
static int build(const config_t* cfg, rocke_ir_builder_t* b)
{
    const int last_row = cfg->tile.last_row;
    const int block_k = cfg->tile.block_k;

    rocke_value_t* q_len = rocke_b_param(b, "q_len", rocke_i32(), NULL);
    rocke_value_t* kv_len = rocke_b_param(b, "kv_len", rocke_i32(), NULL);
    rocke_value_t* qb = rocke_b_param(b, "qb", rocke_i32(), NULL);
    rocke_value_t* window = rocke_b_param(b, "window", rocke_i32(), NULL);
    const rocke_type_t* out_ty = rocke_ptr_type(b, rocke_i32(), "global");
    rocke_value_t* out = rocke_b_param(b, "out", out_ty, NULL);
    rocke_value_t* col = rocke_b_thread_id_x(b);
    rocke_value_t* qpos = rocke_b_block_id_x(b);

    rocke_value_t* ctx = rocke_attn_diagonal_offset(b, cfg->top_left, kv_len, q_len);
    rocke_tiled_band_t band;
    if(rocke_tiled_band_init(&band, b, cfg->right, cfg->has_window ? window : NULL) != ROCKE_OK)
    {
        return 1;
    }
    rocke_value_t* causal_lim = rocke_tiled_band_causal_limit(&band, ctx, qpos);
    results_t res;
    res.n = 0;
    push(&res, ctx);
    push(&res, rocke_tiled_band_upper_lim(&band, causal_lim));
    push(&res, rocke_tiled_band_last_key(&band, ctx, qpos, kv_len));
    push(&res, rocke_tiled_band_valid_tail(&band, causal_lim, col));
    rocke_value_t* upper = rocke_tiled_band_upper_ok(&band, col, causal_lim);
    push(&res, upper);
    rocke_value_t* row_ok = rocke_b_cmp_lt(b, qpos, q_len);
    rocke_value_t* in_prefix = rocke_b_cmp_lt(b, col, kv_len);
    push(&res, rocke_tiled_band_row_mask(&band, row_ok, upper, in_prefix));
    push(&res, rocke_tiled_band_window_ok(&band, causal_lim, col));
    rocke_value_t *msp, *num_tiles, *start, *end;
    rocke_tiled_band_k_tile_range(
        &band, ctx, qb, last_row, q_len, kv_len, block_k, &msp, &num_tiles, &start, &end);
    push(&res, msp);
    push(&res, num_tiles);
    push(&res, start);
    push(&res, end);
    push(&res, rocke_tiled_band_cell_mask(&band, row_ok, col, causal_lim, msp));
    if(!cfg->has_window)
    {
        push(&res, rocke_tiled_band_unmasked_tile_split(&band, ctx, qb, msp, block_k, start, end));
        push(&res,
             rocke_tiled_band_diagonal_tile_split(
                 &band, ctx, qb, msp, block_k, start, end, cfg->top_left));
    }

    /* Whole-block bodies (the gfx942 4-warp GQA kernels). */
    push(&res, rocke_tiled_band_cell_dropped(&band, col, causal_lim, kv_len));
    const int rows = last_row + 1;
    rocke_value_t* end4 = rocke_tiled_band_diagonal_tile_end(&band, ctx, qb, rows, kv_len, block_k);
    rocke_value_t* start4 = rocke_tiled_band_window_tile_start(&band, ctx, qb, block_k);
    push(&res, end4);
    push(&res, start4);
    if(cfg->right >= 0)
    {
        push(&res, rocke_tiled_band_keyless_row(&band, ctx, qpos, kv_len, cfg->top_left));
        rocke_value_t *a, *c;
        if(rocke_tiled_band_interior_tile_range(
               &band, ctx, qb, rows, kv_len, block_k, start4, end4, &a, &c)
           != ROCKE_OK)
        {
            return 1;
        }
        push(&res, a);
        push(&res, c);
    }

    /* Keep every result live: one store per value. */
    for(int i = 0; i < res.n; ++i)
    {
        rocke_value_t* v = res.v[i];
        if(rocke_type_eq(v->type, rocke_i1()))
        {
            v = rocke_b_zext(b, v, rocke_i32());
        }
        rocke_value_t* at = rocke_b_const_i32(b, i);
        rocke_b_global_store(b, out, at, v, 1);
    }
    rocke_b_ret(b);
    return 0;
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <config_index> [mode]\n", argv[0]);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";
    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    config_t cfg;
    if(decode(idx, &cfg) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }
    rocke_ir_builder_t b;
    if(rocke_ir_builder_init(&b, "attn_fwd_band_probe") != ROCKE_OK)
    {
        fprintf(stderr, "builder init failed\n");
        return 1;
    }
    int rc = build(&cfg, &b);
    if(rc != 0 || !rocke_ir_builder_ok(&b))
    {
        const char* msg = rocke_ir_builder_error(&b);
        fprintf(stderr, "build failed for config %d: %s\n", idx, msg ? msg : "");
        rocke_ir_builder_free(&b);
        return 1;
    }
    rocke_kernel_def_t* kernel = rocke_ir_builder_kernel(&b);

    int ret = 0;
    if(strcmp(mode, "ll") == 0)
    {
        char* text = NULL;
        rocke_status_t st
            = rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, cfg.arch, &text);
        if(st != ROCKE_OK || !text)
        {
            fprintf(stderr, "lower failed: status=%d\n", (int)st);
            ret = 1;
        }
        else
        {
            fputs(text, stdout);
        }
        free(text);
    }
    else if(strcmp(mode, "ir") == 0)
    {
        char* t = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &t);
        if(st != ROCKE_OK || !t)
        {
            fprintf(stderr, "ir_serialize failed: status=%d\n", (int)st);
            ret = 1;
        }
        else
        {
            fputs(t, stdout);
        }
        free(t);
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
    return ret;
}
