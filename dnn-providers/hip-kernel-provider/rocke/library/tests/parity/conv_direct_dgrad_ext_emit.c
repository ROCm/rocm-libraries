/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_direct_dgrad_ext_emit.c -- C-side emitter for the direct
 * dgrad parity family the AOT dgrad kernels added after conv_direct_grouped
 * extend. Selects one config by argv[1], builds the spec identically to the
 * Python emitter conv_direct_dgrad_ext_emit.py, builds the kernel and lowers
 * it via rocke_lower_kernel_to_llvm (per-config arch, flavor AUTO), printing
 * the .ll to stdout so the two outputs can be byte-compared.
 *
 * Indices 0..10: rocke_direct_depthwise_dgrad_win_spec_t, VALU and dot2 forms;
 * 11..18: its Toeplitz MFMA form; 19: block_h = 0 (both reject).
 * Indices 20..29: rocke_direct_conv_4c_spec_t, the 4c dgrad kernel on the
 * transposed problem (fused gathered / LDS-staged weights, the row-staged
 * runtime row stream; 28 and 29 both reject) -- mirrors _FOURC_CFGS.
 * Indices 30..44: rocke_direct_conv_spec_t, the generic kernel: the
 * fused-weight dgrad and row-stream knobs, three rejects (39, 40, 44) and
 * develop's persistent / waves_k / runtime-channel forms -- mirrors
 * _GENERIC_CFGS.
 * Indices 45..49: the Toeplitz MFMA form with fwd (the rotated filter; 48,
 * fwd without mfma, both reject; 49, a 9x9 depthwise filter) -- mirrors
 * _WIN_FWD_CFGS.
 * Indices 50..58: its grouped forward form (cpg = kpg = 8 / 16 / 32; 52 the
 * grouped dgrad without fwd; 55, a block narrower than a group, both reject) and the
 * forward form at stride 2 (56..58; 58, an odd block_h, both reject). Indices
 * 59..61: the non-power-of-two group sizes cpg 24 and cpg 56 (stride 1) and
 * cpg 64 (stride 2) -- mirrors _WIN_G8_CFGS.
 * Indices 62..72: the Toeplitz WMMA form (mfma at wave_size 32, gfx1250);
 * 68..70 and 72 (fwd at stride 2, a wave64 mode) both reject, 71 is the
 * depthwise fwd at stride 1 -- mirrors _WMMA_WIN_CFGS.
 * Indices 73..88: the fp32-storage configs -- mirrors _F32_CFG_BASE.
 * Indices 89..112: the later windowed knobs (grouped and stride-2 dgrad, cpg
 * 2 / 4 packing, dense, lds_swz, xcd_tiles); 105..112 both reject; 113..120
 * the LDS-DMA copies (dma, wdma), 119..120 both reject -- mirrors
 * _WIN_EXT_CFGS.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_conv_direct_grouped.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

typedef struct win_cfg
{
    int N, H, W, G, KH, KW, PAD;
    const char* dtype;
    const char* arch;
    int block_w, block_waves, ch_per_lane, block_h, dot2, mfma, w_fold, prefetch_rows;
} win_cfg_t;

/* Knob columns: block_w, block_waves, ch_per_lane, block_h, dot2, mfma,
 * w_fold, prefetch_rows (the spec defaults where the Python leaves them). */
static const win_cfg_t WIN_CFGS[] = {
    {2, 14, 14, 64, 7, 7, 3, "bf16", "gfx950", 7, 1, 1, 14, 0, 0, 1, 1},
    {2, 14, 14, 64, 7, 7, 3, "bf16", "gfx950", 7, 1, 1, 14, 1, 0, 1, 1},
    {2, 12, 12, 128, 3, 3, 1, "fp16", "gfx950", 6, 2, 2, 12, 0, 0, 1, 1},
    {2, 13, 13, 64, 5, 5, 2, "fp16", "gfx950", 5, 1, 1, 4, 0, 0, 1, 1},
    {1, 8, 13, 40, 3, 3, 1, "bf16", "gfx950", 4, 1, 1, 4, 1, 0, 1, 1},
    {2, 9, 9, 72, 4, 4, 1, "fp16", "gfx950", 8, 1, 1, 9, 1, 0, 1, 1},
    {2, 8, 8, 64, 3, 3, 1, "bf16", "gfx942", 4, 1, 1, 8, 1, 0, 1, 1},
    {2, 7, 7, 128, 3, 3, 1, "bf16", "gfx950", 4, 1, 4, 8, 0, 0, 1, 1},
    {2, 9, 11, 96, 3, 1, 1, "fp16", "gfx950", 5, 1, 1, 9, 1, 0, 1, 1},
    {1, 13, 10, 72, 3, 5, 2, "fp16", "gfx950", 10, 2, 1, 5, 1, 0, 1, 1},
    {2, 9, 9, 64, 5, 5, 2, "fp16", "gfx942", 8, 4, 1, 7, 0, 0, 1, 1},
    {3, 14, 14, 64, 7, 7, 3, "bf16", "gfx950", 8, 8, 1, 14, 0, 1, 2, 2},
    {2, 13, 37, 40, 5, 5, 2, "fp16", "gfx950", 8, 4, 1, 4, 0, 1, 1, 1},
    {2, 10, 11, 16, 9, 9, 4, "bf16", "gfx950", 8, 2, 1, 5, 0, 1, 4, 3},
    {1, 13, 13, 64, 11, 11, 5, "fp16", "gfx950", 8, 8, 1, 4, 0, 1, 2, 2},
    {2, 14, 14, 64, 7, 7, 3, "bf16", "gfx942", 8, 8, 1, 14, 0, 1, 2, 2},
    {1, 9, 12, 8, 3, 3, 0, "fp16", "gfx950", 8, 1, 1, 9, 0, 1, 2, 1},
    {2, 14, 14, 12, 7, 7, 3, "bf16", "gfx950", 8, 1, 1, 14, 0, 1, 2, 2},
    {2, 11, 15, 32, 7, 5, 2, "bf16", "gfx950", 8, 4, 1, 12, 0, 1, 2, 2},
    {2, 8, 8, 64, 3, 3, 1, "fp16", "gfx950", 8, 1, 1, 0, 0, 0, 1, 1},
};

/* Toeplitz WMMA configs, emitted as WMMA_WIN_CFG_BASE + idx (mirrors
 * _WMMA_WIN_CFGS): the WIN_CFGS columns plus the wave size, fwd and
 * out_stride. */
#define WMMA_WIN_CFG_BASE 62
typedef struct wmma_win_cfg
{
    win_cfg_t win;
    int wave_size, fwd, out_stride;
} wmma_win_cfg_t;

static const wmma_win_cfg_t WMMA_WIN_CFGS[] = {
    {{2, 30, 33, 64, 7, 7, 3, "bf16", "gfx1250", 8, 8, 1, 28, 0, 1, 1, 2}, 32, 0, 1},
    {{3, 32, 20, 32, 7, 7, 3, "fp16", "gfx1250", 8, 4, 1, 32, 0, 1, 2, 2}, 32, 0, 1},
    {{5, 13, 9, 40, 5, 5, 2, "bf16", "gfx1250", 8, 4, 1, 8, 0, 1, 4, 2}, 32, 0, 1},
    {{2, 14, 14, 64, 5, 5, 2, "fp16", "gfx1250", 8, 8, 1, 14, 0, 1, 2, 1}, 32, 0, 1},
    {{1, 13, 13, 64, 7, 7, 3, "fp16", "gfx1250", 8, 8, 1, 4, 0, 1, 2, 2}, 32, 0, 1},
    {{1, 9, 12, 8, 3, 3, 0, "bf16", "gfx1250", 8, 1, 1, 9, 0, 1, 2, 1}, 32, 0, 1},
    {{2, 10, 11, 16, 9, 9, 4, "bf16", "gfx1250", 8, 2, 1, 5, 0, 1, 4, 1}, 32, 0, 1},
    {{2, 14, 14, 64, 7, 7, 3, "bf16", "gfx950", 8, 8, 1, 14, 0, 1, 2, 2}, 32, 0, 1},
    {{2, 14, 14, 64, 7, 7, 3, "bf16", "gfx1250", 8, 8, 1, 14, 0, 1, 2, 2}, 64, 0, 1},
    {{2, 14, 14, 64, 3, 3, 1, "fp16", "gfx1250", 8, 8, 1, 14, 0, 1, 2, 2}, 32, 1, 1},
    {{2, 14, 14, 64, 3, 3, 1, "bf16", "gfx1250", 8, 8, 1, 14, 0, 1, 2, 2}, 32, 1, 2},
};

static void fill_win_spec(const win_cfg_t* c,
                          rocke_direct_depthwise_dgrad_win_spec_t* spec,
                          const char** arch)
{
    *spec = rocke_direct_depthwise_dgrad_win_spec_default();
    spec->problem = rocke_direct_conv_problem_default();
    spec->problem.N = c->N;
    spec->problem.H = c->H;
    spec->problem.W = c->W;
    spec->problem.groups = c->G;
    spec->problem.cpg = 1;
    spec->problem.kpg = 1;
    spec->problem.KH = c->KH;
    spec->problem.KW = c->KW;
    spec->problem.PAD = c->PAD;
    spec->problem.stride = 1;
    spec->problem.dtype = c->dtype;
    spec->block_w = c->block_w;
    spec->block_waves = c->block_waves;
    spec->ch_per_lane = c->ch_per_lane;
    spec->block_h = c->block_h;
    spec->dot2 = c->dot2 != 0;
    spec->mfma = c->mfma != 0;
    spec->w_fold = c->w_fold;
    spec->prefetch_rows = c->prefetch_rows;
    *arch = c->arch;
}

static int make_cfg(int idx, rocke_direct_depthwise_dgrad_win_spec_t* spec, const char** arch)
{
    const int n = (int)(sizeof(WIN_CFGS) / sizeof(WIN_CFGS[0]));
    if(idx < 0 || idx >= n)
        return -1;
    fill_win_spec(&WIN_CFGS[idx], spec, arch);
    return 0;
}

static int make_wmma_cfg(int idx, rocke_direct_depthwise_dgrad_win_spec_t* spec, const char** arch)
{
    const int n = (int)(sizeof(WMMA_WIN_CFGS) / sizeof(WMMA_WIN_CFGS[0]));
    if(idx < 0 || idx >= n)
        return -1;
    fill_win_spec(&WMMA_WIN_CFGS[idx].win, spec, arch);
    spec->wave_size = WMMA_WIN_CFGS[idx].wave_size;
    spec->fwd = WMMA_WIN_CFGS[idx].fwd != 0;
    spec->out_stride = WMMA_WIN_CFGS[idx].out_stride;
    return 0;
}

/* 4c dgrad configs, emitted as FOURC_CFG_BASE + idx (mirrors _FOURC_CFGS). */
#define FOURC_CFG_BASE 20
typedef struct fourc_cfg
{
    int N, H, W, G, KH;
    const char* dtype;
    const char* arch;
    int block_q, block_groups, lds, stage_rows;
} fourc_cfg_t;

static const fourc_cfg_t FOURC_CFGS[] = {
    {2, 13, 13, 32, 3, "bf16", "gfx950", 4, 16, 0, 0},
    {1, 8, 8, 16, 3, "fp16", "gfx942", 8, 16, 0, 0},
    {2, 15, 15, 32, 3, "bf16", "gfx950", 16, 32, 1, 0},
    {1, 7, 9, 64, 1, "fp16", "gfx950", 4, 64, 1, 0},
    {2, 13, 13, 32, 3, "bf16", "gfx950", 4, 16, 1, 1},
    {1, 7, 9, 64, 1, "fp16", "gfx950", 4, 64, 1, 1},
    {2, 9, 21, 64, 3, "bf16", "gfx950", 8, 32, 1, 1},
    {1, 1, 6, 16, 3, "fp16", "gfx950", 4, 16, 1, 1},
    {2, 13, 13, 32, 3, "bf16", "gfx942", 4, 16, 1, 0},
    {1, 8, 8, 16, 5, "fp16", "gfx950", 4, 16, 0, 0},
};

static void
    fill_fourc_spec(const fourc_cfg_t* c, rocke_direct_conv_4c_spec_t* spec, const char** arch);

static int make_fourc_cfg(int idx, rocke_direct_conv_4c_spec_t* spec, const char** arch)
{
    const int n = (int)(sizeof(FOURC_CFGS) / sizeof(FOURC_CFGS[0]));
    if(idx < 0 || idx >= n)
        return -1;
    fill_fourc_spec(&FOURC_CFGS[idx], spec, arch);
    return 0;
}

static void
    fill_fourc_spec(const fourc_cfg_t* c, rocke_direct_conv_4c_spec_t* spec, const char** arch)
{
    *spec = rocke_direct_conv_4c_spec_default();
    spec->problem = rocke_direct_conv_problem_default();
    spec->problem.N = c->N;
    spec->problem.H = c->H;
    spec->problem.W = c->W;
    spec->problem.groups = c->G;
    spec->problem.cpg = 4;
    spec->problem.kpg = 4;
    spec->problem.KH = c->KH;
    spec->problem.KW = c->KH;
    spec->problem.PAD = (c->KH - 1) / 2;
    spec->problem.stride = 1;
    spec->problem.dtype = c->dtype;
    spec->name = "direct_conv_4c_dgrad";
    spec->block_q = c->block_q;
    spec->block_groups = c->block_groups;
    spec->dgrad_fused_weights = true;
    spec->dgrad_weights_lds = c->lds != 0;
    spec->stage_rows = c->stage_rows != 0;
    spec->waves_q = c->stage_rows ? c->block_q / 4 : 1;
    *arch = c->arch;
}

/* Generic DirectConvSpec configs, emitted as GENERIC_CFG_BASE + idx (mirrors
 * _GENERIC_CFGS; every knob column is spelled out, the spec defaults where
 * the Python leaves them). */
#define GENERIC_CFG_BASE 30
typedef struct generic_cfg
{
    int N, H, W, G, cpg, kpg, K;
    const char* dtype;
    const char* arch;
    int block_q, block_groups, block_h, double_buffer, waves_q, waves_k, runtime_k_loop,
        persistent_grid, persistent_rounds, fold_k32, runtime_channels, k_atoms, m_tiles,
        preload_weights, dgrad_fused_weights, dgrad_weights_lds, waves_per_eu, row_guard,
        prefetch_rows, lds_only_sync, waves_m, xcd_tiles, lds_pad, stage_out, row_exit;
} generic_cfg_t;

/* clang-format off */
static const generic_cfg_t GENERIC_CFGS[] = {
    /* N, H, W, G, cpg, kpg, K, dtype, arch, then the knob columns in struct order */
    {2, 9, 17, 8, 16, 16, 3, "bf16", "gfx950", 16, 2, 16, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0},
    {2, 9, 17, 8, 16, 16, 3, "fp16", "gfx950", 16, 2, 16, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 1, 1, 4, 1, 0, 0, 1, 0, 0, 0, 0},
    {2, 9, 17, 4, 12, 20, 3, "fp16", "gfx950", 16, 2, 16, 0, 1, 1, 0, 0, 64, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0},
    {9, 10, 13, 32, 16, 16, 3, "bf16", "gfx950", 16, 2, 16, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 1, 1, 4, 1, 2, 1, 1, 1, 8, 1, 0},
    {8, 11, 19, 32, 16, 16, 3, "fp16", "gfx950", 32, 2, 8, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 1, 1, 1, 8, 0, 1},
    {8, 7, 14, 16, 32, 32, 3, "bf16", "gfx950", 16, 1, 16, 1, 1, 1, 0, 0, 64, 1, 0, 0, 0, 0, 1, 1, 0, 0, 2, 1, 2, 1, 8, 1, 0},
    {2, 9, 14, 8, 8, 32, 5, "fp16", "gfx950", 16, 1, 4, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 1, 0, 0, 1, 3, 1, 2, 0, 0, 1, 0},
    {2, 6, 21, 8, 20, 8, 1, "bf16", "gfx950", 16, 4, 32, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1},
    {2, 9, 17, 8, 16, 16, 3, "fp16", "gfx942", 16, 2, 4, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 1, 0, 0, 1, 2, 1, 1, 0, 8, 0, 0},
    {2, 9, 17, 8, 16, 16, 3, "bf16", "gfx942", 16, 2, 16, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0},
    {9, 9, 17, 8, 16, 16, 3, "bf16", "gfx942", 16, 2, 16, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0},
    {2, 9, 17, 4, 16, 16, 3, "fp16", "gfx950", 16, 1, 4, 1, 1, 1, 1, 1, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0},
    {2, 9, 17, 4, 32, 16, 3, "bf16", "gfx950", 32, 1, 16, 1, 2, 2, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0},
    {2, 9, 17, 4, 24, 24, 3, "fp16", "gfx950", 16, 1, 8, 1, 1, 1, 0, 0, 64, 0, 1, 2, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0},
    {2, 9, 17, 8, 16, 16, 3, "bf16", "gfx950", 16, 2, 16, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0},
};
/* clang-format on */

static void
    fill_generic_spec(const generic_cfg_t* c, rocke_direct_conv_spec_t* spec, const char** arch);

static int make_generic_cfg(int idx, rocke_direct_conv_spec_t* spec, const char** arch)
{
    const int n = (int)(sizeof(GENERIC_CFGS) / sizeof(GENERIC_CFGS[0]));
    if(idx < 0 || idx >= n)
        return -1;
    fill_generic_spec(&GENERIC_CFGS[idx], spec, arch);
    return 0;
}

static void
    fill_generic_spec(const generic_cfg_t* c, rocke_direct_conv_spec_t* spec, const char** arch)
{
    *spec = rocke_direct_conv_spec_default();
    spec->problem = rocke_direct_conv_problem_default();
    spec->problem.N = c->N;
    spec->problem.H = c->H;
    spec->problem.W = c->W;
    spec->problem.groups = c->G;
    spec->problem.cpg = c->cpg;
    spec->problem.kpg = c->kpg;
    spec->problem.KH = c->K;
    spec->problem.KW = c->K;
    spec->problem.PAD = (c->K - 1) / 2;
    spec->problem.stride = 1;
    spec->problem.dtype = c->dtype;
    spec->block_q = c->block_q;
    spec->block_groups = c->block_groups;
    spec->block_h = c->block_h;
    spec->double_buffer = c->double_buffer != 0;
    spec->waves_q = c->waves_q;
    spec->waves_k = c->waves_k;
    spec->runtime_k_loop = c->runtime_k_loop != 0;
    spec->persistent_grid = c->persistent_grid != 0;
    spec->persistent_rounds = c->persistent_rounds;
    spec->fold_k32 = c->fold_k32 != 0;
    spec->runtime_channels = c->runtime_channels != 0;
    spec->k_atoms = c->k_atoms;
    spec->m_tiles = c->m_tiles;
    spec->preload_weights = c->preload_weights != 0;
    spec->dgrad_fused_weights = c->dgrad_fused_weights != 0;
    spec->dgrad_weights_lds = c->dgrad_weights_lds != 0;
    spec->waves_per_eu = c->waves_per_eu;
    spec->row_guard = c->row_guard != 0;
    spec->prefetch_rows = c->prefetch_rows;
    spec->lds_only_sync = c->lds_only_sync != 0;
    spec->waves_m = c->waves_m;
    spec->xcd_tiles = c->xcd_tiles != 0;
    spec->lds_pad = c->lds_pad;
    spec->stage_out = c->stage_out != 0;
    spec->row_exit = c->row_exit != 0;
    *arch = c->arch;
}

/* The Toeplitz MFMA form with fwd (the rotated filter), emitted as
 * WIN_FWD_CFG_BASE + idx (mirrors _WIN_FWD_CFGS); 48 (fwd without mfma) both
 * reject; 49 a 9x9 depthwise filter. */
#define WIN_FWD_CFG_BASE 45
static const win_cfg_t WIN_FWD_CFGS[] = {
    {3, 14, 14, 64, 7, 7, 3, "bf16", "gfx950", 8, 8, 1, 14, 0, 1, 2, 2},
    {2, 13, 37, 40, 5, 5, 2, "fp16", "gfx950", 8, 4, 1, 4, 0, 1, 1, 1},
    {1, 13, 13, 64, 3, 3, 1, "fp16", "gfx950", 8, 8, 1, 4, 0, 1, 4, 3},
    {2, 14, 14, 64, 7, 7, 3, "bf16", "gfx950", 7, 1, 1, 14, 0, 0, 1, 1},
    {2, 17, 19, 32, 9, 9, 4, "fp16", "gfx950", 8, 4, 1, 8, 0, 1, 1, 2},
};

static int
    make_win_fwd_cfg(int idx, rocke_direct_depthwise_dgrad_win_spec_t* spec, const char** arch)
{
    const int n = (int)(sizeof(WIN_FWD_CFGS) / sizeof(WIN_FWD_CFGS[0]));
    if(idx < 0 || idx >= n)
        return -1;
    const win_cfg_t* c = &WIN_FWD_CFGS[idx];
    *spec = rocke_direct_depthwise_dgrad_win_spec_default();
    spec->problem = rocke_direct_conv_problem_default();
    spec->problem.N = c->N;
    spec->problem.H = c->H;
    spec->problem.W = c->W;
    spec->problem.groups = c->G;
    spec->problem.cpg = 1;
    spec->problem.kpg = 1;
    spec->problem.KH = c->KH;
    spec->problem.KW = c->KW;
    spec->problem.PAD = c->PAD;
    spec->problem.stride = 1;
    spec->problem.dtype = c->dtype;
    spec->block_w = c->block_w;
    spec->block_waves = c->block_waves;
    spec->ch_per_lane = c->ch_per_lane;
    spec->block_h = c->block_h;
    spec->dot2 = c->dot2 != 0;
    spec->mfma = c->mfma != 0;
    spec->w_fold = c->w_fold;
    spec->prefetch_rows = c->prefetch_rows;
    spec->fwd = true;
    *arch = c->arch;
    return 0;
}

/* The grouped forward form (cpg = kpg = 8, G counts groups), emitted as
 * WIN_G8_CFG_BASE + idx (mirrors _WIN_G8_CFGS); WIN_G8_FWD / WIN_G8_CPG /
 * WIN_G8_STRIDE hold each config's fwd, cpg and out_stride. 52 (no fwd) is
 * the grouped dgrad. 59..61: cpg 24 and cpg 56 (not powers of two, stride 1) and cpg 64
 * (the DW_WIN_MAX_GROUP_CH cap, stride 2). */
#define WIN_G8_CFG_BASE 50
static const win_cfg_t WIN_G8_CFGS[] = {
    {2, 13, 21, 10, 3, 3, 1, "fp16", "gfx950", 8, 4, 1, 8, 0, 1, 2, 2},
    {3, 14, 14, 8, 7, 7, 3, "bf16", "gfx950", 8, 8, 1, 14, 0, 1, 2, 2},
    {2, 13, 21, 16, 3, 3, 1, "fp16", "gfx950", 8, 4, 1, 8, 0, 1, 1, 1},
    {2, 13, 21, 6, 3, 3, 1, "fp16", "gfx950", 8, 4, 1, 8, 0, 1, 2, 2},
    {2, 9, 11, 4, 3, 3, 1, "bf16", "gfx950", 8, 8, 1, 9, 0, 1, 1, 2},
    {2, 13, 21, 6, 3, 3, 1, "fp16", "gfx950", 8, 1, 1, 8, 0, 1, 1, 1},
    {2, 14, 22, 64, 3, 3, 1, "fp16", "gfx950", 8, 8, 1, 8, 0, 1, 1, 2},
    {2, 10, 12, 6, 3, 3, 1, "bf16", "gfx950", 8, 4, 1, 4, 0, 1, 2, 2},
    {2, 14, 22, 64, 3, 3, 1, "fp16", "gfx950", 8, 8, 1, 7, 0, 1, 1, 2},
    {2, 12, 14, 3, 3, 3, 1, "fp16", "gfx950", 8, 3, 1, 12, 0, 1, 2, 2},
    {2, 10, 13, 2, 3, 3, 1, "bf16", "gfx950", 8, 7, 1, 4, 0, 1, 1, 2},
    {2, 12, 12, 2, 3, 3, 1, "fp16", "gfx950", 8, 8, 1, 8, 0, 1, 2, 2},
};
static const int WIN_G8_FWD[] = {1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const int WIN_G8_CPG[] = {8, 8, 8, 16, 32, 16, 1, 16, 1, 24, 56, 64};
static const int WIN_G8_STRIDE[] = {1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 2};

static int
    make_win_g8_cfg(int idx, rocke_direct_depthwise_dgrad_win_spec_t* spec, const char** arch)
{
    const int n = (int)(sizeof(WIN_G8_CFGS) / sizeof(WIN_G8_CFGS[0]));
    if(idx < 0 || idx >= n)
        return -1;
    const win_cfg_t* c = &WIN_G8_CFGS[idx];
    *spec = rocke_direct_depthwise_dgrad_win_spec_default();
    spec->problem = rocke_direct_conv_problem_default();
    spec->problem.N = c->N;
    spec->problem.H = c->H;
    spec->problem.W = c->W;
    spec->problem.groups = c->G;
    spec->problem.cpg = WIN_G8_CPG[idx];
    spec->problem.kpg = WIN_G8_CPG[idx];
    spec->problem.KH = c->KH;
    spec->problem.KW = c->KW;
    spec->problem.PAD = c->PAD;
    spec->problem.stride = 1;
    spec->problem.dtype = c->dtype;
    spec->block_w = c->block_w;
    spec->block_waves = c->block_waves;
    spec->ch_per_lane = c->ch_per_lane;
    spec->block_h = c->block_h;
    spec->dot2 = c->dot2 != 0;
    spec->mfma = c->mfma != 0;
    spec->w_fold = c->w_fold;
    spec->prefetch_rows = c->prefetch_rows;
    spec->fwd = WIN_G8_FWD[idx] != 0;
    spec->out_stride = WIN_G8_STRIDE[idx];
    *arch = c->arch;
    return 0;
}

/* fp32-storage configs, emitted as F32_CFG_BASE + idx (mirrors _F32_CFG_BASE:
 * _F32_GENERIC_CFGS, then _F32_FOURC_CFGS), after the Toeplitz WMMA ones. */
#define F32_CFG_BASE 73
/* clang-format off */
static const generic_cfg_t F32_GENERIC_CFGS[] = {
    /* N, H, W, G, cpg, kpg, K, dtype, arch, then the knob columns in struct order */
    {8, 11, 19, 32, 16, 16, 3, "tf32", "gfx950", 32, 2, 8, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 1, 8, 0, 1},
    {8, 11, 19, 32, 16, 16, 3, "fp32", "gfx950", 32, 2, 8, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 1, 8, 0, 1},
    {2, 9, 14, 8, 8, 32, 5, "fp32", "gfx942", 16, 1, 4, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 1, 0, 0, 0, 0},
    {2, 9, 14, 8, 8, 32, 5, "tf32", "gfx942", 16, 1, 4, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 1, 0, 0, 0, 0},
    {9, 10, 13, 32, 16, 16, 3, "tf32", "gfx942", 16, 2, 16, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 8, 1, 0},
    {2, 6, 21, 8, 20, 8, 1, "tf32", "gfx950", 16, 4, 32, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1},
    {2, 6, 21, 8, 20, 8, 1, "fp32", "gfx942", 16, 4, 32, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1},
    {2, 9, 17, 8, 16, 16, 3, "tf32", "gfx942", 16, 2, 16, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0},
    {2, 9, 17, 8, 16, 16, 3, "fp32", "gfx950", 16, 2, 16, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0},
    {2, 9, 17, 8, 16, 32, 3, "fp32", "gfx942", 16, 2, 16, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0},
    {2, 9, 14, 8, 16, 32, 3, "tf32", "gfx950", 16, 1, 4, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 1, 2, 0, 8, 1, 0},
    {8, 7, 14, 16, 32, 32, 3, "tf32", "gfx942", 16, 1, 16, 1, 1, 1, 0, 0, 64, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 1, 0},
    {2, 9, 17, 4, 32, 32, 3, "fp32", "gfx950", 16, 1, 16, 1, 1, 1, 0, 0, 64, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0},
    {2, 9, 17, 8, 64, 64, 3, "fp32", "gfx942", 64, 2, 16, 0, 1, 1, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0},
};
/* clang-format on */
static const fourc_cfg_t F32_FOURC_CFGS[] = {
    {1, 8, 8, 16, 3, "fp32", "gfx942", 8, 16, 0, 0},
    {2, 13, 13, 32, 3, "tf32", "gfx950", 4, 16, 1, 0},
};

/* 1 = generic, 2 = 4c, 0 past the last one. */
static int make_f32_cfg(int idx,
                        rocke_direct_conv_spec_t* specgen,
                        rocke_direct_conv_4c_spec_t* spec4c,
                        const char** arch)
{
    const int ng = (int)(sizeof(F32_GENERIC_CFGS) / sizeof(F32_GENERIC_CFGS[0]));
    const int n4 = (int)(sizeof(F32_FOURC_CFGS) / sizeof(F32_FOURC_CFGS[0]));
    if(idx < 0)
        return 0;
    if(idx < ng)
    {
        fill_generic_spec(&F32_GENERIC_CFGS[idx], specgen, arch);
        return 1;
    }
    idx -= ng;
    if(idx < n4)
    {
        fill_fourc_spec(&F32_FOURC_CFGS[idx], spec4c, arch);
        return 2;
    }
    return 0;
}

/* The windowed knobs added after the grouped forward form, emitted as
 * WIN_EXT_CFG_BASE + idx (mirrors _WIN_EXT_CFGS), after the fp32-storage ones:
 * the grouped dgrad, the cpg 2 / 4 forward packing, the dense form, lds_swz,
 * xcd_tiles, 16-wave blocks and the stride-2 dgrad; 105..112 both reject;
 * 113..118 the dense lds_swz form with the LDS-DMA copies (dma, wdma: forward
 * and dgrad, cpg 32 / 64; 118 dma alone), 119..120 both reject (dma without
 * dense, wdma without dma). */
#define WIN_EXT_CFG_BASE 89
typedef struct win_ext_cfg
{
    int N, H, W, G, cpg, stride, KH, KW, PAD;
    const char* dtype;
    const char* arch;
    int block_w, block_waves, block_h, mfma, w_fold, prefetch_rows, wave_size, fwd, out_stride;
    int dense, lds_swz, xcd_tiles, dma, wdma;
} win_ext_cfg_t;
/* clang-format off */
static const win_ext_cfg_t WIN_EXT_CFGS[] = {
    {2, 13, 21, 6, 8, 1, 3, 3, 1, "fp16", "gfx950", 8, 4, 8, 1, 2, 2, 64, 0, 1, 0, 0, 0, 0, 0},
    {2, 11, 13, 5, 16, 1, 5, 5, 2, "bf16", "gfx950", 8, 8, 6, 1, 1, 1, 64, 0, 1, 0, 0, 0, 0, 0},
    {3, 12, 17, 4, 32, 1, 3, 3, 1, "fp16", "gfx950", 8, 8, 6, 1, 2, 2, 64, 0, 1, 0, 1, 1, 0, 0},
    {2, 12, 14, 16, 2, 1, 3, 3, 1, "fp16", "gfx950", 8, 4, 8, 1, 2, 2, 64, 1, 1, 0, 0, 0, 0, 0},
    {2, 12, 14, 10, 4, 1, 3, 3, 1, "bf16", "gfx950", 8, 2, 8, 1, 1, 2, 64, 1, 2, 0, 0, 0, 0, 0},
    {2, 9, 19, 3, 32, 1, 3, 3, 1, "fp16", "gfx950", 8, 4, 4, 1, 1, 2, 64, 1, 1, 1, 0, 0, 0, 0},
    {3, 10, 11, 2, 64, 1, 3, 3, 1, "bf16", "gfx950", 8, 4, 6, 1, 2, 1, 64, 0, 1, 1, 0, 0, 0, 0},
    {2, 9, 19, 3, 32, 1, 3, 3, 1, "bf16", "gfx950", 8, 4, 4, 1, 2, 2, 64, 1, 1, 1, 1, 1, 0, 0},
    {2, 15, 30, 64, 1, 1, 7, 7, 3, "bf16", "gfx950", 8, 8, 14, 1, 2, 2, 64, 0, 1, 0, 1, 1, 0, 0},
    {5, 13, 9, 128, 1, 1, 7, 7, 3, "fp16", "gfx950", 8, 16, 10, 1, 4, 2, 64, 0, 1, 0, 1, 0, 0, 0},
    {2, 14, 14, 64, 1, 1, 3, 3, 1, "fp16", "gfx950", 8, 8, 8, 1, 1, 2, 64, 1, 2, 0, 1, 0, 0, 0},
    {2, 13, 37, 40, 1, 1, 5, 5, 2, "bf16", "gfx950", 8, 8, 12, 1, 1, 3, 64, 0, 1, 0, 0, 1, 0, 0},
    {2, 20, 22, 128, 1, 1, 3, 3, 1, "bf16", "gfx950", 8, 16, 10, 1, 1, 2, 64, 0, 1, 0, 0, 0, 0, 0},
    {2, 15, 17, 32, 1, 2, 3, 3, 1, "fp16", "gfx950", 8, 4, 8, 1, 2, 2, 64, 0, 1, 0, 0, 0, 0, 0},
    {2, 14, 13, 4, 8, 2, 5, 5, 2, "bf16", "gfx950", 8, 4, 6, 1, 1, 2, 64, 0, 1, 0, 1, 0, 0, 0},
    {2, 12, 14, 2, 32, 2, 3, 3, 1, "fp16", "gfx950", 8, 4, 4, 1, 2, 2, 64, 0, 1, 1, 0, 0, 0, 0},
    {2, 15, 17, 32, 1, 2, 3, 3, 1, "fp16", "gfx950", 8, 4, 7, 1, 2, 2, 64, 0, 1, 0, 0, 0, 0, 0},
    {2, 15, 17, 32, 1, 2, 3, 3, 1, "fp16", "gfx950", 8, 4, 8, 1, 2, 2, 64, 1, 1, 0, 0, 0, 0, 0},
    {2, 12, 14, 16, 2, 1, 3, 3, 1, "fp16", "gfx950", 8, 4, 8, 1, 2, 2, 64, 0, 1, 0, 0, 0, 0, 0},
    {2, 13, 21, 4, 16, 1, 3, 3, 1, "fp16", "gfx950", 8, 4, 8, 1, 1, 1, 64, 1, 1, 1, 0, 0, 0, 0},
    {2, 9, 9, 64, 1, 1, 5, 5, 2, "fp16", "gfx942", 8, 4, 7, 0, 1, 1, 64, 0, 1, 0, 0, 1, 0, 0},
    {2, 9, 9, 64, 1, 1, 5, 5, 2, "fp16", "gfx950", 8, 4, 7, 0, 1, 1, 64, 0, 1, 0, 1, 0, 0, 0},
    {2, 14, 14, 64, 1, 1, 7, 7, 3, "bf16", "gfx1250", 8, 8, 14, 1, 2, 2, 32, 0, 1, 0, 1, 0, 0, 0},
    {2, 9, 9, 64, 1, 1, 5, 5, 2, "fp16", "gfx950", 8, 4, 7, 0, 1, 1, 64, 0, 1, 1, 0, 0, 0, 0},
    {2, 14, 14, 4, 32, 1, 3, 3, 1, "fp16", "gfx950", 8, 4, 14, 1, 1, 2, 64, 1, 1, 1, 1, 0, 1, 1},
    {2, 16, 16, 4, 32, 1, 3, 3, 1, "bf16", "gfx950", 8, 4, 16, 1, 1, 2, 64, 1, 1, 1, 1, 0, 1, 1},
    {2, 12, 12, 2, 64, 1, 3, 3, 1, "fp16", "gfx950", 8, 4, 8, 1, 1, 2, 64, 1, 1, 1, 1, 0, 1, 1},
    {2, 14, 14, 4, 32, 1, 3, 3, 1, "fp16", "gfx950", 8, 4, 14, 1, 1, 2, 64, 0, 1, 1, 1, 0, 1, 1},
    {2, 16, 16, 2, 64, 1, 3, 3, 1, "bf16", "gfx950", 8, 4, 16, 1, 1, 2, 64, 0, 1, 1, 1, 0, 1, 1},
    {2, 14, 14, 4, 32, 1, 3, 3, 1, "bf16", "gfx950", 8, 4, 14, 1, 1, 2, 64, 0, 1, 1, 1, 0, 1, 0},
    {2, 14, 14, 64, 1, 1, 3, 3, 1, "fp16", "gfx950", 8, 4, 14, 1, 1, 2, 64, 1, 1, 0, 1, 0, 1, 0},
    {2, 14, 14, 4, 32, 1, 3, 3, 1, "fp16", "gfx950", 8, 4, 14, 1, 1, 2, 64, 1, 1, 1, 1, 0, 0, 1},
};
/* clang-format on */

static int
    make_win_ext_cfg(int idx, rocke_direct_depthwise_dgrad_win_spec_t* spec, const char** arch)
{
    const int n = (int)(sizeof(WIN_EXT_CFGS) / sizeof(WIN_EXT_CFGS[0]));
    if(idx < 0 || idx >= n)
        return -1;
    const win_ext_cfg_t* c = &WIN_EXT_CFGS[idx];
    *spec = rocke_direct_depthwise_dgrad_win_spec_default();
    spec->problem = rocke_direct_conv_problem_default();
    spec->problem.N = c->N;
    spec->problem.H = c->H;
    spec->problem.W = c->W;
    spec->problem.groups = c->G;
    spec->problem.cpg = c->cpg;
    spec->problem.kpg = c->cpg;
    spec->problem.KH = c->KH;
    spec->problem.KW = c->KW;
    spec->problem.PAD = c->PAD;
    spec->problem.stride = c->stride;
    spec->problem.dtype = c->dtype;
    spec->block_w = c->block_w;
    spec->block_waves = c->block_waves;
    spec->block_h = c->block_h;
    spec->mfma = c->mfma != 0;
    spec->w_fold = c->w_fold;
    spec->prefetch_rows = c->prefetch_rows;
    spec->wave_size = c->wave_size;
    spec->fwd = c->fwd != 0;
    spec->out_stride = c->out_stride;
    spec->dense = c->dense != 0;
    spec->lds_swz = c->lds_swz != 0;
    spec->xcd_tiles = c->xcd_tiles != 0;
    spec->dma = c->dma != 0;
    spec->wdma = c->wdma != 0;
    *arch = c->arch;
    return 0;
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <config_index>\n", argv[0]);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";

    rocke_direct_depthwise_dgrad_win_spec_t spec;
    rocke_direct_conv_4c_spec_t spec4c;
    rocke_direct_conv_spec_t specgen;
    const char* arch = "gfx950";
    int is_4c = 0;
    int is_generic = 0;
    if(idx >= WIN_EXT_CFG_BASE)
    {
        if(make_win_ext_cfg(idx - WIN_EXT_CFG_BASE, &spec, &arch) != 0)
        {
            fprintf(stderr, "unknown config index %d\n", idx);
            return 2;
        }
    }
    else if(idx >= F32_CFG_BASE)
    {
        const int k = make_f32_cfg(idx - F32_CFG_BASE, &specgen, &spec4c, &arch);
        if(k == 0)
        {
            fprintf(stderr, "unknown config index %d\n", idx);
            return 2;
        }
        is_generic = k == 1;
        is_4c = k == 2;
    }
    else if(make_wmma_cfg(idx - WMMA_WIN_CFG_BASE, &spec, &arch) == 0)
    {
        /* the windowed spec, Toeplitz WMMA form */
    }
    else if(make_win_g8_cfg(idx - WIN_G8_CFG_BASE, &spec, &arch) == 0)
    {
        /* the windowed kernel, grouped forward form */
    }
    else if(make_win_fwd_cfg(idx - WIN_FWD_CFG_BASE, &spec, &arch) == 0)
    {
        /* the windowed kernel, rotated filter */
    }
    else if(make_generic_cfg(idx - GENERIC_CFG_BASE, &specgen, &arch) == 0)
    {
        is_generic = 1;
    }
    else if(make_fourc_cfg(idx - FOURC_CFG_BASE, &spec4c, &arch) == 0)
    {
        is_4c = 1;
    }
    else if(make_cfg(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel;
    if(is_generic)
        kernel = rocke_build_direct_conv_new(&b, &specgen, arch);
    else if(is_4c)
        kernel = rocke_build_direct_conv_4c_new(&b, &spec4c, arch);
    else
        kernel = rocke_build_direct_depthwise_dgrad_win_new(&b, &spec, arch);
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
        char* t = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &t);
        if(st != ROCKE_OK || !t)
        {
            fprintf(stderr, "ir_serialize failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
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
        fprintf(stderr, "unknown mode %s\n", mode);
        rocke_ir_builder_free(&b);
        return 2;
    }
    rocke_ir_builder_free(&b);
    return ret;
}
