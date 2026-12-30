/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_implicit_gemm_dgrad_emit.c -- C-side emitter for the
 * implicit-GEMM backward-data convolution parity harness.  Selects one of N
 * sampled spec configs by argv[1] (the config index), builds
 * rocke_dgrad_conv_spec_t identically to the Python emitter
 * conv_implicit_gemm_dgrad_emit.py, builds the kernel via
 * rocke_build_implicit_gemm_conv_dgrad_new and lowers via
 * rocke_lower_kernel_to_llvm (per-config arch, flavor AUTO), printing the .ll
 * to stdout so the two outputs can be byte-compared.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_conv_implicit_gemm_dgrad.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill the config for index `idx`.  Returns 0 on success, -1 if unknown.
 * On success sets *spec and *arch. */
/* TF32 compute (mma_dtype "tf32"): fp32 dY / W / dX, each LDS fragment bitcast
 * to vec<tf32xN> for the arch's TF32 atom -- native XF32 on gfx942 (16x16x8,
 * 32x32x4), BF16x3 emulation on gfx950 (16x16x32, 32x32x16). N=2 16x16 C=K=64
 * 3x3 pad 1, 64x64 tile, 2x2 warps. Keep in lockstep with _tf32_spec() in
 * conv_implicit_gemm_dgrad_emit.py (which lists what each index covers). */
static int make_cfg_tf32(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    static const struct
    {
        const char* arch;
        int m;
        int k;
        int tile_k;
        int stride;
        const char* pipeline;
        const char* epilogue;
        int split_k;
    } cfgs[] = {
        {"gfx950", 16, 32, 64, 1, "mem", "default", 1}, /* 57 */
        {"gfx950", 32, 16, 32, 2, "compv4", "cshuffle", 1}, /* 58 */
        {"gfx942", 16, 8, 32, 1, "compv3", "cshuffle", 1}, /* 59 */
        {"gfx942", 32, 4, 32, 2, "mem", "default", 1}, /* 60 */
        {"gfx950", 16, 32, 64, 2, "mem", "cshuffle", 2}, /* 61 */
        {"gfx942", 16, 8, 32, 1, "mem", "default", 2}, /* 62: groups=2 */
        {"gfx950", 16, 32, 64, 1, "mem", "default", 1}, /* 63: tap_outer_k + dy_halo */
        {"gfx942", 32, 4, 32, 2, "compv4", "default", 1}, /* 64: uniform_k_decode */
        {"gfx950", 16, 32, 64, 1, "mem", "default", 1}, /* 65: lds_k_outer, rejected */
        {"gfx950", 16, 8, 32, 1, "mem", "default", 1}, /* 66: gfx942's atom, rejected */
    };
    const int i = idx - 57;
    const int groups = (idx == 62) ? 2 : 1;
    const int s = cfgs[i].stride;
    spec->problem
        = rocke_conv_problem_make(2, 16, 16, 64 * groups, 64 * groups, 3, 3, s, s, 1, 1, 1, 1);
    spec->problem.groups = groups;
    spec->dtype_a = "fp32";
    spec->dtype_b = "fp32";
    spec->dtype_d = "fp32";
    spec->mma_dtype = "tf32";
    spec->tile_k = cfgs[i].tile_k;
    spec->warp_tile_m = cfgs[i].m;
    spec->warp_tile_n = cfgs[i].m;
    spec->warp_tile_k = cfgs[i].k;
    spec->pipeline = cfgs[i].pipeline;
    spec->epilogue = cfgs[i].epilogue;
    spec->split_k = cfgs[i].split_k;
    if(idx == 63)
    {
        spec->tap_outer_k = true;
        spec->dy_halo = 2;
        spec->halo_max_wo = 16;
    }
    spec->uniform_k_decode = (idx == 64);
    spec->lds_k_outer = (idx == 65);
    *arch = cfgs[i].arch;
    return 0;
}

/* Split-K with the cshuffle epilogue on gfx950: the staged tile is atomic-added
 * into dX through the tilde address function. Keep in lockstep with
 * _split_k_cshuffle_spec() in conv_implicit_gemm_dgrad_emit.py (which lists
 * what each index covers). */
static int make_cfg_split_k_cshuffle(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    const int stride = (idx == 67) ? 2 : 1;
    const int groups = (idx == 68) ? 2 : 1;
    spec->problem = rocke_conv_problem_make(
        2, 16, 16, 64 * groups, 128 * groups, 3, 3, stride, stride, 1, 1, 1, 1);
    spec->problem.groups = groups;
    spec->tile_m = 64;
    spec->tile_n = 64;
    spec->tile_k = 64;
    spec->warp_m = 2;
    spec->warp_n = 4;
    spec->warp_tile_m = 16;
    spec->warp_tile_n = 16;
    spec->warp_tile_k = 32;
    spec->pipeline = "mem";
    spec->epilogue = "cshuffle";
    spec->lds_k_outer = true;
    spec->has_vector_size_a = true;
    spec->vector_size_a = 8;
    spec->has_vector_size_b = true;
    spec->vector_size_b = 8;
    spec->has_vector_size_c = true;
    spec->vector_size_c = 2;
    spec->split_k = 2;
    switch(idx)
    {
    case 67:
        spec->tile_m = 32;
        spec->tile_n = 128;
        spec->split_k = 4;
        break;
    case 68:
        spec->dtype_a = "bf16";
        spec->dtype_b = "bf16";
        spec->dtype_d = "bf16";
        spec->pipeline = "compv3";
        break;
    case 69:
        spec->tile_n = 128;
        spec->split_k = 8;
        spec->vector_size_c = 8;
        break;
    case 70:
        spec->vector_size_c = 1;
        break;
    default:
        return -1;
    }
    *arch = "gfx950";
    return 0;
}

/* The register-prefetch uniform-K loop, the patch dgrad's XCD-grouped tile
 * order and patch split-K with the cshuffle epilogue (configs 71-77; 75, 76
 * and 77 are rejected by both engines). Keep in
 * lockstep with _ukd_patch_knob_spec() in conv_implicit_gemm_dgrad_emit.py. */
static int make_cfg_ukd_patch_knobs(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    *arch = "gfx950";
    if(idx == 73 || idx == 74 || idx == 76)
    {
        spec->problem
            = rocke_conv_problem_make(4, 32, 32, idx == 73 ? 3 : 4, 64, 4, 4, 4, 4, 0, 0, 1, 1);
        spec->tile_m = 128;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->epilogue = "cshuffle";
        spec->has_vector_size_a = true;
        spec->vector_size_a = 8;
        spec->has_vector_size_b = true;
        spec->vector_size_b = 4;
        spec->has_vector_size_c = true;
        spec->vector_size_c = 4;
        spec->lds_k_outer = true;
        spec->uniform_k_decode = true;
        spec->patch = true;
        if(idx == 73)
            spec->chiplet_swizzle = true;
        else
            spec->split_k = 2;
        if(idx == 76)
            spec->epilogue = "default";
        return 0;
    }
    if(idx == 72)
    {
        spec->problem = rocke_conv_problem_make(2, 16, 16, 128, 192, 1, 1, 2, 2, 0, 0, 1, 1);
        spec->problem.groups = 2;
        spec->dtype_a = "bf16";
        spec->dtype_b = "bf16";
        spec->dtype_d = "bf16";
        spec->epilogue = "cshuffle";
        spec->uniform_k_decode = true;
        spec->prefetch_global_regs = true;
        return 0;
    }
    spec->problem = rocke_conv_problem_make(2, 16, 16, 64, 64, 3, 3, 2, 2, 1, 1, 1, 1);
    switch(idx)
    {
    case 71:
        spec->uniform_k_decode = true;
        spec->prefetch_global_regs = true;
        return 0;
    case 75:
        spec->prefetch_global_regs = true;
        return 0;
    case 77:
        spec->chiplet_swizzle = true;
        return 0;
    default:
        return -1;
    }
}

/* Register-reduction knobs (lds_frag_window, stage_ab_sequential). Keep in
 * lockstep with _reg_knob_spec() in conv_implicit_gemm_dgrad_emit.py. */
static int make_cfg_reg_knobs(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    *arch = "gfx950";
    if(idx == 78)
    {
        spec->problem = rocke_conv_problem_make(2, 16, 16, 32, 64, 3, 3, 2, 2, 1, 1, 1, 1);
        spec->dtype_a = "bf16";
        spec->dtype_b = "bf16";
        spec->dtype_d = "bf16";
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->tile_k = 64;
        spec->warp_m = 1;
        spec->warp_n = 4;
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
        spec->pipeline = "compv3";
        spec->epilogue = "cshuffle";
        spec->lds_k_outer = true;
        spec->has_vector_size_a = true;
        spec->vector_size_a = 8;
        spec->has_vector_size_b = true;
        spec->vector_size_b = 8;
        spec->has_vector_size_c = true;
        spec->vector_size_c = 8;
        spec->uniform_k_decode = true;
        spec->lds_frag_window = 1;
        spec->stage_ab_sequential = true;
        return 0;
    }
    spec->problem = rocke_conv_problem_make(2, 16, 16, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
    switch(idx)
    {
    case 79:
        spec->lds_frag_window = 2;
        return 0;
    case 80:
        spec->stage_ab_sequential = true;
        return 0;
    case 81:
        spec->lds_frag_window = 4;
        return 0;
    case 82:
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->wave_size = 32;
        spec->lds_frag_window = 1;
        *arch = "gfx1250";
        return 0;
    case 83:
        spec->tap_outer_k = true;
        spec->stage_ab_sequential = true;
        return 0;
    case 84:
        spec->tap_outer_k = true;
        spec->dy_halo = 1;
        spec->halo_max_wo = 16;
        spec->stage_ab_sequential = true;
        return 0;
    case 85: /* gfx942 ukd + lfw=1 + seqab (32x32x8 atom, tile_k=32) */
        spec->dtype_a = "bf16";
        spec->dtype_b = "bf16";
        spec->dtype_d = "bf16";
        spec->tile_k = 32;
        spec->warp_tile_k = 8;
        spec->uniform_k_decode = true;
        spec->lds_frag_window = 1;
        spec->stage_ab_sequential = true;
        *arch = "gfx942";
        return 0;
    case 86: /* gfx950 tap_outer_k + lfw=1 */
        spec->tap_outer_k = true;
        spec->lds_frag_window = 1;
        return 0;
    case 87: /* must reject: wavelet + lfw=1 */
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->wave_size = 32;
        spec->pipeline = "wavelet";
        spec->lds_frag_window = 1;
        *arch = "gfx1250";
        return 0;
    case 88: /* must reject: wavelet + seqab */
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->wave_size = 32;
        spec->pipeline = "wavelet";
        spec->stage_ab_sequential = true;
        *arch = "gfx1250";
        return 0;
    case 89: /* must reject: wave32 WMMA + seqab */
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->wave_size = 32;
        spec->stage_ab_sequential = true;
        *arch = "gfx1250";
        return 0;
    case 90: /* must reject: negative lds_frag_window */
        spec->lds_frag_window = -1;
        return 0;
    case 91: /* must reject: async_dma + seqab */
        spec->async_dma = true;
        spec->stage_ab_sequential = true;
        return 0;
    default:
        return -1;
    }
}

/* gfx950 dgrad knobs: dtl, prefetch_global_regs, chiplet_swizzle on the
 * patch GEMM, lds_k_pad 16, tile_k 128, patch split-K, the run-time
 * zero-residue fill (configs 92-106). Keep in lockstep with _gfx950_knob_spec() in
 * conv_implicit_gemm_dgrad_emit.py (which lists what each index covers). */
static int make_cfg_gfx950_knobs(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    spec->problem = rocke_conv_problem_make(1, 16, 16, 64, 64, 2, 2, 2, 2, 0, 0, 1, 1);
    spec->tile_m = 128;
    spec->tile_n = 128;
    spec->tile_k = 64;
    spec->warp_m = 2;
    spec->warp_n = 2;
    spec->warp_tile_m = 16;
    spec->warp_tile_n = 16;
    spec->warp_tile_k = 32;
    spec->pipeline = "mem";
    spec->epilogue = "cshuffle";
    spec->lds_k_outer = true;
    spec->has_vector_size_a = true;
    spec->vector_size_a = 8;
    spec->has_vector_size_b = true;
    spec->vector_size_b = 8;
    spec->has_vector_size_c = true;
    spec->vector_size_c = 8;
    spec->patch = true;
    spec->uniform_k_decode = true;
    *arch = "gfx950";
    if(idx == 93 || idx == 95 || idx == 97 || idx == 100)
    {
        spec->dtype_a = "bf16";
        spec->dtype_b = "bf16";
        spec->dtype_d = "bf16";
    }
    /* dtl: the DMA-staged loop replaces uniform_k_decode, XCD-grouped order */
    if(idx == 92 || idx == 93 || idx == 101 || idx == 105 || idx == 106)
    {
        spec->uniform_k_decode = false;
        spec->chiplet_swizzle = true;
        spec->dtl = true;
    }
    switch(idx)
    {
    case 92:
        return 0;
    case 93:
        spec->tile_m = 32;
        spec->tile_n = 64;
        spec->tile_k = 128;
        return 0;
    case 94:
        spec->tile_m = 64;
        spec->tile_n = 128;
        spec->warp_m = 4;
        spec->pipeline = "compv4";
        spec->chiplet_swizzle = true;
        return 0;
    case 95:
        spec->chiplet_swizzle = true;
        spec->prefetch_global_regs = true;
        spec->has_lds_k_pad = true;
        spec->lds_k_pad = 16;
        return 0;
    case 96:
        spec->tile_m = 32;
        spec->tile_n = 64;
        spec->tile_k = 128;
        spec->prefetch_global_regs = true;
        spec->has_lds_k_pad = true;
        spec->lds_k_pad = 16;
        return 0;
    case 97:
        spec->problem = rocke_conv_problem_make(1, 16, 16, 128, 128, 3, 3, 2, 2, 1, 1, 1, 1);
        spec->problem.groups = 2;
        spec->warp_n = 4;
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
        spec->pipeline = "compv3";
        spec->patch = false;
        spec->prefetch_global_regs = true;
        spec->has_lds_k_pad = true;
        spec->lds_k_pad = 16;
        return 0;
    case 98:
        spec->problem = rocke_conv_problem_make(2, 16, 16, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_m = 64;
        spec->tile_n = 64;
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
        spec->epilogue = "default";
        spec->lds_k_outer = false;
        spec->has_vector_size_c = false;
        spec->vector_size_c = 0;
        spec->patch = false;
        spec->prefetch_global_regs = true;
        return 0;
    case 99:
        spec->split_k = 2;
        spec->uniform_k_decode = false;
        return 0;
    case 100:
        spec->problem = rocke_conv_problem_make(2, 16, 16, 64, 96, 1, 1, 2, 2, 0, 0, 1, 1);
        spec->tile_m = 64;
        spec->tile_n = 64;
        spec->patch = false;
        return 0;
    case 101:
        spec->patch = false;
        return 0;
    case 102:
        spec->uniform_k_decode = false;
        spec->prefetch_global_regs = true;
        return 0;
    case 103:
        spec->split_k = 2;
        spec->uniform_k_decode = false;
        spec->epilogue = "default";
        spec->has_vector_size_c = false;
        spec->vector_size_c = 0;
        return 0;
    case 104:
        spec->problem = rocke_conv_problem_make(2, 16, 16, 64, 64, 3, 3, 2, 2, 1, 1, 1, 1);
        spec->patch = false;
        spec->chiplet_swizzle = true;
        return 0;
    case 105:
        spec->prefetch_global_regs = true;
        return 0;
    case 106:
        spec->tile_m = 64;
        spec->tile_n = 64;
        spec->tile_k = 32;
        return 0;
    default:
        return -1;
    }
}

/* gfx942 3-D tap-outer configs; mirrors _GFX942_3D in the Python emitter (the
 * table is there). make_cfg_3d numbers them from 57; parity config N is its
 * config N - GFX942_3D_OFFSET (they follow configs 0-120). */
#define GFX942_3D_OFFSET 64

static int make_cfg_3d(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    *spec = rocke_dgrad_conv_spec_default();
    *arch = "gfx942";
    if(idx == 63)
        spec->problem = rocke_conv_problem_make(1, 16, 16, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1);
    else
        spec->problem = rocke_conv_problem_make_3d(
            1, 16, 16, 16, 128, 128, 3, 3, 3, 1, 1, 1, idx == 65 ? 0 : 1, 1, 1, 1, 1, 1);
    spec->problem.groups = idx == 64 ? 1 : 2;
    const char* dt = idx == 62 ? "fp16" : "bf16";
    spec->dtype_a = dt;
    spec->dtype_b = dt;
    spec->dtype_d = dt;
    spec->warp_tile_m = 16;
    spec->warp_tile_n = 16;
    spec->warp_tile_k = 16;
    spec->has_vector_size_a = true;
    spec->vector_size_a = 8;
    spec->has_vector_size_b = true;
    spec->vector_size_b = 8;
    spec->has_vector_size_c = true;
    spec->vector_size_c = 8;
    spec->has_lds_k_pad = true;
    spec->lds_k_pad = 0;
    spec->pipeline = "mem";
    spec->epilogue = "cshuffle";
    spec->tap_outer_k = true;
    const bool s1 = idx >= 60 && idx <= 62;
    if(s1)
    {
        spec->tile_m = 256;
        spec->tile_n = 64;
        spec->tile_k = 32;
        spec->warp_m = 4;
        spec->warp_n = 1;
        spec->xcd_remap = 6;
        spec->has_waves_per_eu = true;
        spec->waves_per_eu = 2;
        spec->tapk_prefetch = idx == 60 ? 3 : idx == 61 ? 2 : 1;
        spec->b_kpack = idx == 62 ? 0 : 2;
        return 0;
    }
    spec->tile_m = 128;
    spec->tile_n = 256;
    spec->tile_k = 64;
    spec->warp_m = 2;
    spec->warp_n = 4;
    if(idx == 58 || idx == 63 || idx == 64)
    {
        spec->tapk_prefetch = 1;
        spec->b_kpack = 4;
        spec->xcd_remap = 6;
    }
    if(idx == 59)
    {
        spec->tapk_prefetch = 3;
        spec->b_kpack = 4;
    }
    if(idx >= 66 && idx <= 70)
    {
        static const int pp[5] = {4, 4, 4, 5, 3};
        static const int pps[5] = {2, 5, 12, 1, 2};
        static const int pbs[5] = {0, 3, 2, 0, 0};
        spec->tapk_prefetch = 1;
        spec->b_kpack = 4;
        spec->xcd_remap = 6;
        spec->lds_xor = true;
        spec->tapk_pingpong = pp[idx - 66];
        spec->tapk_pp_sched = pps[idx - 66];
        spec->tapk_pp_bslab = pbs[idx - 66];
    }
    return 0;
}

/* 71-76, 84-94, 97-109: the ping-pong / box record kernels; mirrors _GFX942_3D_PP in the
 * Python emitter (the table is there). */
static int make_cfg_3d_pp(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    make_cfg_3d(57, spec, arch);
    spec->tapk_prefetch = 1;
    spec->b_kpack = 4;
    spec->tapk_pingpong = 4;
    spec->lds_xor = true;
    spec->xcd_remap = 6;
    const bool t256 = idx == 71 || idx == 72 || idx == 74;
    if(t256)
    {
        spec->tile_m = 256;
        spec->tile_n = 256;
        spec->tile_k = 32;
        spec->warp_m = 4;
        spec->warp_n = 2;
    }
    static const int pps[6] = {5, 5, 2, 12, 5, 2};
    static const int pbs[6] = {3, 0, 3, 3, 0, 0};
    static const int mch[6] = {2, 4, 1, 2, 1, 1};
    static const int sk[6] = {8, 8, 1, 3, 4, 8};
    static const int pbx[6] = {7, 7, 77, 77, 77, 7};
    static const int pbo[6] = {2, 2, 2, 0, 3, 1};
    static const int pbd[6] = {1, 1, 0, 1, 1, 1};
    if(idx == 84)
    {
        /* no boxes: tapk_ztrim, the partial dY tile, stride-1 pp_epi 2 */
        spec->tile_m = 224;
        spec->tile_n = 256;
        spec->tile_k = 32;
        spec->warp_m = 2;
        spec->warp_n = 4;
        spec->tapk_pp_sched = 5;
        spec->tapk_pp_epi = 2;
        spec->tapk_ztrim = 1;
        spec->tapk_pp_bslab = 3;
        spec->cshuffle_m_chunks = 7;
        return 0;
    }
    if(idx >= 107 && idx <= 109)
    {
        /* tapk_pingpong 1 / 2 / 3, tapk_pp_sched 0 */
        spec->tapk_pingpong = idx - 106;
        spec->lds_xor = idx != 108;
        spec->split_k = idx == 109 ? 4 : 1;
        return 0;
    }
    if(idx == 106)
    {
        /* xh_epi_lin on the dense pp_epi 2 store */
        spec->tapk_pp_sched = 5;
        spec->tapk_pp_epi = 2;
        spec->xh_epi_lin = true;
        spec->epi_lds_barriers = true;
        return 0;
    }
    if(idx >= 101 && idx <= 105)
    {
        /* pp_zskip and the split box stores */
        static const int pps101[5] = {5, 2, 2, 7, 12};
        static const int sk101[5] = {1, 3, 4, 8, 4};
        static const int pbx101[5] = {0, 5, 3, 113, 7};
        static const int pbo101[5] = {0, 2, 2, 1, 2};
        const int i = idx - 101;
        if(idx == 105)
        {
            spec->tile_m = 256;
            spec->tile_n = 256;
            spec->tile_k = 32;
            spec->warp_m = 4;
            spec->warp_n = 2;
            spec->tapk_pp_bslab = 3;
            spec->cshuffle_m_chunks = 2;
        }
        spec->tapk_pp_sched = pps101[i];
        spec->split_k = sk101[i];
        spec->pp_boxes = pbx101[i];
        spec->pp_box_order = pbo101[i];
        spec->pp_box_det = idx == 102 ? 2 : 0;
        spec->pp_zskip = idx == 101 || idx == 102 || idx == 104;
        spec->epi_lds_barriers = idx == 103;
        spec->split_atomic_pairs = idx == 104;
        return 0;
    }
    if(idx == 99 || idx == 100)
    {
        /* split-K ping-pong without boxes */
        spec->tapk_pp_sched = idx == 99 ? 5 : 2;
        spec->split_k = idx == 99 ? 4 : 3;
        spec->split_atomic_pairs = idx == 100;
        return 0;
    }
    if(idx == 97 || idx == 98)
    {
        /* tapk_pp_sched 7: split boxes (97), plain (98) */
        spec->tapk_pp_sched = 7;
        if(idx == 97)
        {
            spec->split_k = 8;
            spec->pp_boxes = 7;
            spec->pp_box_order = 2;
            spec->pp_box_det = 1;
        }
        return 0;
    }
    if(idx == 93 || idx == 94)
    {
        /* 93: non-box pp, plain cshuffle store in m_chunks; 94: pbd 2 boxes */
        spec->tapk_pp_sched = idx == 93 ? 5 : 2;
        if(idx == 93)
            spec->cshuffle_m_chunks = 2;
        else
        {
            spec->split_k = 8;
            spec->pp_boxes = 7;
            spec->pp_box_order = 1;
            spec->pp_box_det = 2;
        }
        return 0;
    }
    if(idx >= 88 && idx <= 92)
    {
        /* the other two-ahead schedules; m_band on the non-box ping-pong */
        static const int pps88[5] = {4, 3, 6, 11, 1};
        spec->tapk_pp_sched = pps88[idx - 88];
        if(idx == 88)
        {
            spec->tile_m = 256;
            spec->tile_n = 128;
            spec->tile_k = 64;
            spec->warp_m = 4;
            spec->warp_n = 2;
            spec->tapk_pp_epi = 2;
            spec->tapk_ztrim = 1;
        }
        if(idx == 92)
        {
            spec->tile_m = 512;
            spec->tile_n = 128;
            spec->tile_k = 32;
            spec->warp_m = 4;
            spec->warp_n = 2;
            spec->tapk_pp_epi = 2;
            spec->tapk_pp_bslab = 1;
            spec->m_band = 11;
            spec->cshuffle_m_chunks = 2;
        }
        return 0;
    }
    if(idx >= 85 && idx <= 87)
    {
        /* split_atomic_pairs on pixel-list boxes */
        if(idx > 85)
        {
            spec->tile_m = 256;
            spec->tile_n = 256;
            spec->tile_k = 32;
            spec->warp_m = 4;
            spec->warp_n = 2;
            spec->tapk_pp_sched = 12;
            spec->tapk_pp_bslab = 3;
            spec->cshuffle_m_chunks = idx == 86 ? 2 : 4;
            spec->pp_boxes = idx == 86 ? 77 : 7;
            spec->epi_lds_barriers = true;
            if(idx == 87)
            {
                spec->pp_box_cus = 456;
                spec->pp_box_order = 2;
            }
        }
        else
        {
            spec->tapk_pp_sched = 2;
            spec->pp_boxes = 7;
            spec->pp_box_order = 1;
        }
        spec->split_k = 8;
        spec->split_atomic_pairs = true;
        return 0;
    }
    const int i = idx - 71;
    spec->tapk_pp_sched = pps[i];
    spec->tapk_pp_bslab = pbs[i];
    spec->cshuffle_m_chunks = mch[i];
    spec->split_k = sk[i];
    spec->pp_boxes = pbx[i];
    spec->pp_box_order = pbo[i];
    spec->pp_box_det = pbd[i];
    if(idx == 73)
    {
        spec->tapk_pp_epi = 2;
        spec->epi_lds_barriers = true;
    }
    return 0;
}

/* 77-80: the x-halo record kernel family; mirrors _GFX942_3D_XH in the
 * Python emitter (the table is there). */
static int make_cfg_3d_xh(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    make_cfg_3d(57, spec, arch);
    if(idx == 80)
        spec->problem = rocke_conv_problem_make(1, 16, 16, 128, 128, 3, 3, 1, 1, 1, 0, 1, 1);
    else
        spec->problem = rocke_conv_problem_make_3d(
            1, 16, 16, 16, 128, 128, 3, 3, 3, 1, 1, 1, 1, 1, 0, 1, 1, 1);
    spec->problem.groups = 2;
    spec->tile_m = 256;
    spec->tile_n = 64;
    spec->tile_k = 32;
    spec->warp_m = 4;
    spec->warp_n = 1;
    spec->tapk_xhalo = true;
    spec->b_kpack = 2;
    spec->xhalo_exact = true;
    spec->xh_a_k4 = true;
    spec->xh_b_wide = true;
    spec->xh_b_kpad = 4;
    spec->lds_xor = true;
    spec->has_waves_per_eu = true;
    spec->waves_per_eu = 2;
    if(idx == 77 || idx >= 80)
    {
        spec->tapk_prefetch = 3;
        spec->tapk_ilv = 4;
        spec->tapk_lds_ahead = 1;
        spec->tapk_lds_barrier = true;
        spec->xh_order = 6;
        spec->xh_defer = 4;
        spec->xh_fast_a = 1;
        spec->xh_epi = 1;
        spec->tapk_setprio = 1;
        spec->xcd_remap = 6;
        spec->m_band = 11;
        spec->xh_stride_m = true;
        spec->xh_epi_lin = true;
        spec->epi_lds_barriers = true;
        spec->xh_tap_rsrc = true;
        spec->tapk_ztrim = idx == 77 ? 2 : 0;
        spec->cshuffle_m_chunks = 2;
    }
    if(idx >= 81)
    {
        spec->xh_yring = idx == 81 ? 130 : 66;
        spec->tapk_ztrim = 1;
        spec->no_agpr = idx != 83;
        if(idx == 81)
            spec->xh_order = 7;
        else if(idx == 82)
            spec->xh_defer = 0;
        else
        {
            spec->xh_order = 1;
            spec->xh_defer = 2;
        }
    }
    if(idx == 78)
    {
        spec->tapk_prefetch = 3;
        spec->xh_order = 1;
        spec->tapk_setprio = 1;
        spec->tapk_lds_barrier = true;
        spec->tapk_ilv = 4;
    }
    if(idx == 79)
    {
        spec->tapk_prefetch = 1;
        spec->tapk_ztrim = 1;
        spec->xh_fast_a = 1;
        spec->xh_tap_rsrc = true;
        spec->xh_epi = 1;
        spec->tapk_lds_ahead = 1;
        spec->xh_defer = 2;
    }
    return 0;
}

/* The gfx942 3-D configs by their own number (from 57); mirrors
 * _gfx942_3d_any() in the Python emitter. */
static int make_cfg_3d_any(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    if(idx >= 128 && idx <= 132)
    {
        /* knob values both validators refuse; mirrors _GFX942_3D_BAD */
        static const int base[5] = {57, 58, 77, 57, 77};
        const int r = make_cfg_3d_any(base[idx - 128], spec, arch);
        if(idx == 128)
            spec->b_kpack = 3;
        else if(idx == 129)
            spec->tap_outer_k = false;
        else if(idx == 130)
            spec->problem.pW = 1;
        else if(idx == 131)
            spec->tapk_prefetch = 2;
        else
            spec->xh_defer = 128;
        return r;
    }
    if(idx >= 122 && idx <= 124)
    {
        /* the shipped x-halo pin forms: 77 + m_band 8 + xh_dx_wmask; 81 with
         * xh_order 6, xh_defer 3, xh_dx_wmask; t256x128x16 with b_kpack 4,
         * tapk_prefetch 1, xh_order 2, m_band 16, xh_dx_wmask */
        const int r = make_cfg_3d_xh(idx == 123 ? 81 : 77, spec, arch);
        spec->xh_dx_wmask = true;
        if(idx == 122)
            spec->m_band = 8;
        else if(idx == 123)
        {
            spec->xh_order = 6;
            spec->xh_defer = 3;
        }
        else
        {
            spec->tile_n = 128;
            spec->tile_k = 16;
            spec->b_kpack = 4;
            spec->tapk_prefetch = 1;
            spec->xh_order = 2;
            spec->xh_defer = 0;
            spec->m_band = 16;
        }
        return r;
    }
    if(idx >= 125 && idx <= 127)
    {
        /* the shipped box forms: pp_boxes 8 / 77 split-K with pp_box_det 1;
         * pp_boxes 8 unsplit with tapk_pp_epi 2 */
        const int r = make_cfg_3d(57, spec, arch);
        spec->tapk_prefetch = 1;
        spec->b_kpack = 4;
        spec->tapk_pingpong = 4;
        spec->lds_xor = true;
        spec->xcd_remap = 6;
        spec->epi_lds_barriers = true;
        spec->tapk_pp_sched = idx == 127 ? 5 : 2;
        spec->pp_boxes = idx == 126 ? 77 : 8;
        if(idx == 127)
        {
            spec->tapk_pp_epi = 2;
            spec->pp_box_order = 2;
            return r;
        }
        spec->split_k = idx == 125 ? 8 : 4;
        spec->pp_box_order = 1;
        spec->pp_box_det = 1;
        if(idx == 125)
            spec->pp_box_cus = 684;
        return r;
    }
    if(idx >= 113 && idx <= 115)
    {
        /* xh_dx_wmask on 77 (linear store), 77 without xh_epi_lin, and 81 */
        const int r = make_cfg_3d_xh(idx == 115 ? 81 : 77, spec, arch);
        spec->xh_dx_wmask = true;
        if(idx == 114)
            spec->xh_epi_lin = false;
        return r;
    }
    if(idx >= 118 && idx <= 121)
    {
        /* xh_epi 2 (no xh_stride_m) / 3 on 77's loop, 120-121 with xh_dx_wmask */
        const int r = make_cfg_3d_xh(77, spec, arch);
        spec->xh_epi = (idx % 2 == 0) ? 2 : 3;
        spec->xh_epi_lin = false;
        if(spec->xh_epi == 2)
            spec->xh_stride_m = false;
        spec->xh_dx_wmask = idx >= 120;
        return r;
    }
    if(idx == 116 || idx == 117)
    {
        /* pp_boxes 8 (pp_boxes 7's binary) on 105 and 76 */
        const int r = make_cfg_3d_pp(idx == 116 ? 105 : 76, spec, arch);
        spec->pp_boxes = 8;
        return r;
    }
    if(idx == 95 || idx == 96)
    {
        /* xh_fast_a without xh_tap_rsrc on 77 / 79 */
        const int r = make_cfg_3d_xh(idx == 95 ? 77 : 79, spec, arch);
        spec->xh_tap_rsrc = false;
        return r;
    }
    if(idx == 112)
    {
        /* 77 with the B tiles swizzled under lds_xor (xh_b_kpad 0) */
        const int r = make_cfg_3d_xh(77, spec, arch);
        spec->xh_b_kpad = 0;
        return r;
    }
    if(idx == 110 || idx == 111)
    {
        /* 110: tapk_setprio 2 on 77's loop; 111: the y-ring (82) through the
         * per-tap MFMA phase. Both without tapk_ilv / tapk_lds_ahead /
         * xh_defer / xh_stride_m. */
        const int r = make_cfg_3d_xh(idx == 110 ? 77 : 82, spec, arch);
        if(idx == 110)
            spec->tapk_setprio = 2;
        spec->tapk_ilv = 0;
        spec->tapk_lds_ahead = 0;
        spec->xh_defer = 0;
        spec->xh_stride_m = false;
        return r;
    }
    if(idx >= 77 && idx <= 83)
        return make_cfg_3d_xh(idx, spec, arch);
    if((idx >= 71 && idx <= 76) || (idx >= 84 && idx <= 94) || (idx >= 97 && idx <= 109))
        return make_cfg_3d_pp(idx, spec, arch);
    if(idx >= 57 && idx <= 70)
        return make_cfg_3d(idx, spec, arch);
    return -1;
}

static int make_cfg(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch);

/* NCHW dX (out_nchw) on gfx950 MFMA (configs 108-120). Keep in lockstep with
 * _out_nchw_spec() in conv_implicit_gemm_dgrad_emit.py (which lists what each
 * index covers). */
static int make_cfg_out_nchw(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    if(idx == 120)
    {
        /* Config 113 on a 4x4 stride-4 probe: X != out_nchw. */
        if(make_cfg_out_nchw(113, spec, arch) != 0)
            return -1;
        spec->problem.Y = 4;
        spec->problem.X = 4;
        spec->problem.sH = 4;
        spec->problem.sW = 4;
        return 0;
    }
    if(idx == 113 || idx == 114 || idx == 116)
    {
        if(make_cfg_gfx950_knobs(idx == 114 ? 93 : 94, spec, arch) != 0)
            return -1;
        spec->out_nchw = (idx == 116) ? 1 : 2;
        return 0;
    }
    if(idx == 119)
    {
        const int rc = make_cfg(19, spec, arch);
        spec->epilogue = "cshuffle";
        spec->out_nchw = 8;
        return rc;
    }
    spec->problem = rocke_conv_problem_make(2, 16, 16, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
    spec->tile_m = 64;
    spec->tile_n = 64;
    spec->tile_k = 64;
    spec->warp_m = 2;
    spec->warp_n = 2;
    spec->warp_tile_m = 16;
    spec->warp_tile_n = 16;
    spec->warp_tile_k = 32;
    spec->pipeline = "mem";
    spec->epilogue = "cshuffle";
    spec->has_vector_size_a = true;
    spec->vector_size_a = 8;
    spec->has_vector_size_b = true;
    spec->vector_size_b = 8;
    spec->has_vector_size_c = true;
    spec->vector_size_c = 8;
    spec->out_nchw = 8;
    *arch = "gfx950";
    switch(idx)
    {
    case 108:
        return 0;
    case 109:
        spec->problem = rocke_conv_problem_make(1, 16, 16, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 2;
        spec->dtype_a = "bf16";
        spec->dtype_b = "bf16";
        spec->dtype_d = "bf16";
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
        spec->pipeline = "compv3";
        spec->lds_k_outer = true;
        spec->uniform_k_decode = true;
        spec->out_nchw = 4;
        return 0;
    case 110:
        spec->tile_m = 128;
        spec->warp_m = 4;
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
        spec->out_nchw = 2;
        return 0;
    case 111:
        spec->out_nchw = 1;
        return 0;
    case 112:
        spec->problem = rocke_conv_problem_make(2, 16, 16, 64, 64, 3, 3, 1, 1, 2, 2, 2, 2);
        return 0;
    case 115:
        spec->out_nchw = 5;
        return 0;
    case 117:
        spec->split_k = 2;
        return 0;
    case 118:
        spec->epilogue = "default";
        spec->has_vector_size_c = false;
        spec->vector_size_c = 0;
        return 0;
    default:
        return -1;
    }
}

/* cshuffle_no_alias (197-200) and a non-identity acc_epilogue (201-206) on
 * earlier configs. Keep in lockstep with _EPI_ALIAS in
 * conv_implicit_gemm_dgrad_emit.py (which lists what each index covers). */
static int make_cfg_epi_alias(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    static const int base[10] = {2, 16, 67, 151, 0, 16, 141, 148, 13, 0};
    const int r = make_cfg(base[idx - 197], spec, arch);
    if(r != 0)
        return r;
    if(idx <= 200)
    {
        spec->cshuffle_no_alias = true;
        return 0;
    }
    rocke_conv_acc_epilogue_t* e = &spec->acc_epilogue;
    if(idx == 201 || idx == 204)
    {
        /* _EPI_A */
        e->bias = 0.5;
        e->scale = 2.0;
        e->relu = true;
    }
    else if(idx == 202 || idx == 205)
    {
        /* _EPI_B */
        e->scale = 0.25;
        e->has_clamp_min = true;
        e->clamp_min = -1.0;
        e->has_clamp_max = true;
        e->clamp_max = 6.0;
    }
    else if(idx == 203)
    {
        /* _EPI_C */
        e->relu = true;
        e->has_clamp_max = true;
        e->clamp_max = 6.0;
    }
    else
    {
        /* clamp_min > clamp_max */
        e->has_clamp_min = true;
        e->clamp_min = 2.0;
        e->has_clamp_max = true;
        e->clamp_max = 1.0;
    }
    return 0;
}

static int make_cfg(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    if(idx >= 197 && idx <= 206)
        return make_cfg_epi_alias(idx, spec, arch);
    if(idx >= 57 + GFX942_3D_OFFSET)
        return make_cfg_3d_any(idx - GFX942_3D_OFFSET, spec, arch);
    *spec = rocke_dgrad_conv_spec_default();
    spec->tile_m = 64;
    spec->tile_n = 64;
    spec->tile_k = 64;
    spec->warp_m = 2;
    spec->warp_n = 2;
    spec->warp_tile_m = 32;
    spec->warp_tile_n = 32;
    spec->warp_tile_k = 16;
    spec->pipeline = "mem";
    spec->epilogue = "default";

    if(idx >= 57 && idx <= 66)
        return make_cfg_tf32(idx, spec, arch);
    if(idx >= 67 && idx <= 70)
        return make_cfg_split_k_cshuffle(idx, spec, arch);
    if(idx >= 71 && idx <= 77)
        return make_cfg_ukd_patch_knobs(idx, spec, arch);
    if(idx >= 78 && idx <= 91)
        return make_cfg_reg_knobs(idx, spec, arch);
    if(idx >= 92 && idx <= 106)
        return make_cfg_gfx950_knobs(idx, spec, arch);
    if(idx == 107)
    {
        /* Config 19 (uniform_k_decode on the gfx1201 wave32 WMMA loop) with
         * prefetch_global_regs: rejected by both engines (a wave64 MFMA loop). */
        const int rc = make_cfg(19, spec, arch);
        spec->prefetch_global_regs = true;
        return rc;
    }
    if(idx >= 108 && idx <= 120)
        return make_cfg_out_nchw(idx, spec, arch);

    switch(idx)
    {
    case 0:
        /* Baseline stride=1, default tile geometry, gfx950 */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        *arch = "gfx950";
        return 0;
    case 1:
        /* Larger tile, compv4 pipeline, gfx950 */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->tile_k = 64;
        spec->pipeline = "compv4";
        *arch = "gfx950";
        return 0;
    case 2:
        /* cshuffle epilogue, gfx950 */
        spec->problem = rocke_conv_problem_make(16, 112, 112, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->epilogue = "cshuffle";
        *arch = "gfx950";
        return 0;
    case 3:
        /* async_dma pipeline, gfx950 */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->async_dma = true;
        *arch = "gfx950";
        return 0;
    case 4:
        /* 1x1 filter (no spatial reduction), gfx950 */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 1, 1);
        *arch = "gfx950";
        return 0;
    case 5:
        /* stride=2, pad=1, 3x3 -- tilde path (2x2 = 4 sub-GEMMs), gfx950 */
        spec->problem = rocke_conv_problem_make(4, 28, 28, 64, 64, 3, 3, 2, 2, 1, 1, 1, 1);
        *arch = "gfx950";
        return 0;
    case 6:
        /* stride=2, pad=1, 4x4 -- JIRA ticket scope, gfx950 */
        spec->problem = rocke_conv_problem_make(4, 28, 28, 64, 64, 4, 4, 2, 2, 1, 1, 1, 1);
        *arch = "gfx950";
        return 0;
    case 7:
        /* split_k=2, stride=1, gfx950 */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->split_k = 2;
        *arch = "gfx950";
        return 0;
    case 8:
        /* WMMA wave32, gfx1151 */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 16;
        spec->wave_size = 32;
        *arch = "gfx1151";
        return 0;
    case 9:
        /* WMMA wave32, gfx1201 */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 16;
        spec->wave_size = 32;
        *arch = "gfx1201";
        return 0;
    case 10:
        /* chiplet_swizzle, gfx950 */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->tile_k = 64;
        spec->chiplet_swizzle = true;
        spec->chiplet_wgm = 8;
        spec->chiplet_num_xcds = 8;
        spec->chiplet_chunk_size = 64;
        *arch = "gfx950";
        return 0;
    case 11:
        /* K-outer B tile + ds_read_tr16_b64 transpose read, 32x32x16 atom.
         * cshuffle deliberately: the validator rejects 16-bit dtype_d with the
         * default epilogue, and a rejected config lands as BOTH_REJECTED, which
         * the gate counts as a pass -- it would compare nothing. */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->tile_k = 64;
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
        spec->epilogue = "cshuffle";
        spec->lds_k_outer = true;
        *arch = "gfx950";
        return 0;
    case 12:
        /* Same path on the 16x16x16 atom, where b_frag_len is 4 rather than 8. */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_m = 64;
        spec->tile_n = 64;
        spec->tile_k = 32;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 16;
        spec->epilogue = "cshuffle";
        spec->lds_k_outer = true;
        *arch = "gfx950";
        return 0;
    case 13:
        /* gfx1250 wave32 WMMA 16x16x32 K-outer. The shared transpose-read
         * helper takes its wave32 branch here and lowers to ds_load_tr16_b128
         * (8 per lane), so a 16-element fragment is two reads. Configs 11 and
         * 12 are both wave64. */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_m = 32;
        spec->tile_n = 32;
        spec->tile_k = 32;
        spec->warp_m = 1;
        spec->warp_n = 1;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->wave_size = 32;
        spec->pipeline = "mem";
        spec->epilogue = "default";
        spec->lds_k_outer = true;
        *arch = "gfx1250";
        return 0;
    case 14:
        /* Rejected by both validators: explicit vector_size_a 8 on a 16x32 dY
         * tile gives 64 chunks for a 128-thread block. */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_m = 16;
        spec->tile_n = 32;
        spec->tile_k = 32;
        spec->warp_m = 1;
        spec->warp_n = 2;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->has_vector_size_a = true;
        spec->vector_size_a = 8;
        *arch = "gfx950";
        return 0;
    case 15:
        /* uniform_k_decode, stride 1: the per-tile decode loop plus the plain
         * fallback loop, sharing one MFMA phase. */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->uniform_k_decode = true;
        *arch = "gfx950";
        return 0;
    case 16:
        /* uniform_k_decode on the strided tilde path with the K-outer B tile
         * and the cshuffle epilogue. */
        spec->problem = rocke_conv_problem_make(4, 28, 28, 64, 64, 3, 3, 2, 2, 1, 1, 1, 1);
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->tile_k = 64;
        spec->pipeline = "compv3";
        spec->epilogue = "cshuffle";
        spec->lds_k_outer = true;
        spec->uniform_k_decode = true;
        *arch = "gfx950";
        return 0;
    case 17:
        /* uniform_k_decode with split-K: decode from a non-zero k_lo. */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_k = 32;
        spec->split_k = 2;
        spec->uniform_k_decode = true;
        *arch = "gfx950";
        return 0;
    case 18:
        /* uniform_k_decode on a pointwise problem. */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 1, 1);
        spec->uniform_k_decode = true;
        *arch = "gfx950";
        return 0;
    case 19:
        /* uniform_k_decode on WMMA wave32 (gfx1201). */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 16;
        spec->wave_size = 32;
        spec->uniform_k_decode = true;
        *arch = "gfx1201";
        return 0;
    case 20:
        /* Rejected by both validators: wavelet has its own K loop. */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_k = 32;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->wave_size = 32;
        spec->pipeline = "wavelet";
        spec->uniform_k_decode = true;
        *arch = "gfx1250";
        return 0;
    /* Configs 21-33: grouped convolution (groups > 1). The conv group rides
     * blockIdx.y; the reduction decodes by kpg, the dY/W channel is offset by
     * g*kpg, W's channel stride is cpg and dX's channel is offset by g*cpg.
     * Every epilogue leaf, the uniform_k_decode loop and the per-group vector
     * widths are covered, plus the two grouped rejections. All use fp16
     * operands: the C++ tile loader stages through f16-typed LDS stores, so a
     * bf16 operand differs from Python in that IR type alone, grouped or not. */
    case 21:
        /* Grouped stride 1, direct epilogue. */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 4;
        *arch = "gfx950";
        return 0;
    case 22:
        /* Grouped stride 1 with uniform_k_decode: the decode divides by kpg,
         * and both per-tile offsets carry the group's output-channel base. */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 4;
        spec->uniform_k_decode = true;
        *arch = "gfx950";
        return 0;
    case 23:
        /* Grouped cshuffle with cpg = kpg = 6: the load and store widths
         * follow the per-group channel run (2), not the dense C (8). */
        spec->problem = rocke_conv_problem_make(4, 28, 28, 24, 24, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 4;
        spec->epilogue = "cshuffle";
        *arch = "gfx950";
        return 0;
    case 24:
        /* Grouped uniform_k_decode with the K-outer B tile and cshuffle. */
        spec->problem = rocke_conv_problem_make(8, 28, 28, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 4;
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->epilogue = "cshuffle";
        spec->lds_k_outer = true;
        spec->uniform_k_decode = true;
        *arch = "gfx950";
        return 0;
    case 25:
        /* Grouped stride 2: the tilde path with the direct tilde epilogue. */
        spec->problem = rocke_conv_problem_make(4, 28, 28, 64, 64, 3, 3, 2, 2, 1, 1, 1, 1);
        spec->problem.groups = 4;
        *arch = "gfx950";
        return 0;
    case 26:
        /* Grouped stride 2 with uniform_k_decode and the tilde cshuffle
         * epilogue. cpg = 12, so the tilde store is 4 wide: it follows the
         * per-group channel run like the stride-1 cshuffle, not a fixed 8. */
        spec->problem = rocke_conv_problem_make(4, 28, 28, 24, 24, 3, 3, 2, 2, 1, 1, 1, 1);
        spec->problem.groups = 2;
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->pipeline = "compv3";
        spec->epilogue = "cshuffle";
        spec->uniform_k_decode = true;
        *arch = "gfx950";
        return 0;
    case 27:
        /* Grouped split-K with uniform_k_decode: the packed fp16 atomic
         * epilogue on the absolute dX channel. */
        spec->problem = rocke_conv_problem_make(8, 28, 28, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 2;
        spec->tile_k = 32;
        spec->split_k = 2;
        spec->uniform_k_decode = true;
        *arch = "gfx950";
        return 0;
    case 28:
        /* Grouped split-K on the strided tilde path (packed fp16 atomics). */
        spec->problem = rocke_conv_problem_make(4, 28, 28, 64, 64, 3, 3, 2, 2, 1, 1, 1, 1);
        spec->problem.groups = 4;
        spec->tile_k = 32;
        spec->split_k = 2;
        *arch = "gfx950";
        return 0;
    case 29:
        /* Grouped 1x1 with uniform_k_decode: a grouped problem never takes the
         * ungrouped pointwise fast path. */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 1, 1);
        spec->problem.groups = 4;
        spec->uniform_k_decode = true;
        *arch = "gfx950";
        return 0;
    case 30:
        /* Grouped WMMA wave32 stride 1 with uniform_k_decode (the WMMA direct
         * epilogue). */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 4;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 16;
        spec->wave_size = 32;
        spec->uniform_k_decode = true;
        *arch = "gfx1201";
        return 0;
    case 31:
        /* Grouped WMMA wave32 stride 2 (the WMMA tilde direct epilogue). */
        spec->problem = rocke_conv_problem_make(4, 28, 28, 64, 64, 3, 3, 2, 2, 1, 1, 1, 1);
        spec->problem.groups = 4;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 16;
        spec->wave_size = 32;
        *arch = "gfx1201";
        return 0;
    case 32:
        /* Grouped depthwise (channels-per-group == 1): a one-column GEMM per
         * group, every operand scalar. cshuffle so the config is accepted
         * (the default epilogue rejects a 16-bit dX). */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 64;
        spec->epilogue = "cshuffle";
        *arch = "gfx950";
        return 0;
    case 33:
        /* Rejected by both validators: packed fp16 split-K atomics need an even
         * channels-per-group (C = 12 is even, cpg = 3 is not). */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 12, 12, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 4;
        spec->tile_k = 32;
        spec->split_k = 2;
        *arch = "gfx950";
        return 0;
    case 34:
        /* patch: a patch embedding (stride == filter, no padding) as one GEMM
         * over the filter's (y, x, c) -- the tilde cshuffle store splits each
         * column into a filter row and its run of X*C. */
        spec->problem = rocke_conv_problem_make(4, 32, 32, 3, 64, 4, 4, 4, 4, 0, 0, 1, 1);
        spec->tile_m = 128;
        spec->tile_n = 64;
        spec->tile_k = 64;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->epilogue = "cshuffle";
        spec->has_vector_size_a = true;
        spec->vector_size_a = 8;
        spec->has_vector_size_b = true;
        spec->vector_size_b = 4;
        spec->has_vector_size_c = true;
        spec->vector_size_c = 4;
        spec->lds_k_outer = true;
        spec->uniform_k_decode = true;
        spec->patch = true;
        *arch = "gfx950";
        return 0;
    case 35:
        /* patch with the scalar (default) tilde store and stride > filter. */
        spec->problem = rocke_conv_problem_make(2, 30, 30, 4, 32, 2, 2, 3, 3, 0, 0, 1, 1);
        spec->tile_k = 32;
        spec->patch = true;
        *arch = "gfx950";
        return 0;
    case 36:
        /* Rejected: the dgrad builder has no K-unrolled loop. */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->unroll_k = true;
        *arch = "gfx950";
        return 0;
    case 37:
        /* Rejected: 512 fp32 accumulators per lane (> 256). */
        spec->problem = rocke_conv_problem_make(4, 12, 12, 384, 384, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_m = 256;
        spec->tile_n = 256;
        spec->warp_m = 1;
        spec->warp_n = 2;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        *arch = "gfx950";
        return 0;
    case 38:
        /* Accepted: compv4 is charged one A and one B tile, so 128x128x64
         * fits gfx942's LDS. */
        spec->problem = rocke_conv_problem_make(4, 28, 28, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->warp_tile_k = 8;
        spec->pipeline = "compv4";
        *arch = "gfx942";
        return 0;
    case 39:
        /* Accepted: a non-default A row pad reaches the kernel name ("_kp0"). */
        spec->problem = rocke_conv_problem_make(8, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->has_lds_k_pad = true;
        spec->lds_k_pad = 0;
        *arch = "gfx950";
        return 0;
    case 40:
        /* Stride 1, dilation 2: folded record, tilde epilogue. */
        spec->problem = rocke_conv_problem_make(4, 20, 20, 64, 64, 3, 3, 1, 1, 2, 2, 2, 2);
        spec->uniform_k_decode = true;
        *arch = "gfx950";
        return 0;
    case 41:
        /* Grouped 5x5, pad 0: K-outer, uniform_k_decode, cshuffle, widths. */
        spec->problem = rocke_conv_problem_make(2, 24, 20, 128, 256, 5, 5, 1, 1, 0, 0, 1, 1);
        spec->problem.groups = 2;
        spec->tile_m = 128;
        spec->pipeline = "compv3";
        spec->epilogue = "cshuffle";
        spec->lds_k_outer = true;
        spec->uniform_k_decode = true;
        spec->has_vector_size_a = true;
        spec->vector_size_a = 8;
        spec->has_vector_size_b = true;
        spec->vector_size_b = 8;
        spec->has_vector_size_c = true;
        spec->vector_size_c = 8;
        *arch = "gfx950";
        return 0;
    case 42:
        /* Stride 1 split-K: folded gemm_k_padded. */
        spec->problem = rocke_conv_problem_make(4, 14, 14, 64, 96, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_k = 32;
        spec->epilogue = "cshuffle";
        spec->split_k = 2;
        *arch = "gfx950";
        return 0;
    case 43:
        /* gfx942, grouped 1x3 filter with pad (0, 1). */
        spec->problem = rocke_conv_problem_make(2, 12, 16, 64, 128, 1, 3, 1, 1, 0, 1, 1, 1);
        spec->problem.groups = 4;
        spec->tile_k = 32;
        spec->warp_tile_k = 8;
        *arch = "gfx942";
        return 0;
    case 44:
        /* tap_outer_k, grouped 3x3: K-outer, cshuffle, widths. */
        spec->problem = rocke_conv_problem_make(2, 14, 14, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 2;
        spec->epilogue = "cshuffle";
        spec->lds_k_outer = true;
        spec->has_vector_size_a = true;
        spec->vector_size_a = 8;
        spec->has_vector_size_b = true;
        spec->vector_size_b = 8;
        spec->has_vector_size_c = true;
        spec->vector_size_c = 8;
        spec->tap_outer_k = true;
        *arch = "gfx950";
        return 0;
    case 45:
        /* tap_outer_k, ungrouped 5x5 pad 2, M-outer, several chunks per tap. */
        spec->problem = rocke_conv_problem_make(2, 13, 9, 64, 128, 5, 5, 1, 1, 2, 2, 1, 1);
        spec->tile_k = 32;
        spec->pipeline = "compv4";
        spec->tap_outer_k = true;
        *arch = "gfx950";
        return 0;
    case 46:
        /* tap_outer_k, gfx942, grouped 1x3 filter with pad (0, 1). */
        spec->problem = rocke_conv_problem_make(2, 12, 16, 64, 128, 1, 3, 1, 1, 0, 1, 1, 1);
        spec->problem.groups = 4;
        spec->tile_k = 32;
        spec->warp_tile_k = 8;
        spec->tap_outer_k = true;
        *arch = "gfx942";
        return 0;
    case 47:
        /* Rejected: tap_outer_k with kpg = 96 not a multiple of tile_k = 64. */
        spec->problem = rocke_conv_problem_make(2, 14, 14, 64, 96, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tap_outer_k = true;
        *arch = "gfx950";
        return 0;
    case 48:
        /* Rejected: tap_outer_k at stride 2. */
        spec->problem = rocke_conv_problem_make(2, 14, 14, 64, 64, 3, 3, 2, 2, 1, 1, 1, 1);
        spec->tap_outer_k = true;
        *arch = "gfx950";
        return 0;
    case 49:
    case 50:
        /* XCD-contiguous tile order, grouped 3x3 stride 1 on gfx950: 49
         * emits the remap (the default), 50 is the launch-order build. */
        spec->problem = rocke_conv_problem_make(1, 8, 8, 256, 256, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 4;
        spec->xcd_tile_order = (idx == 49);
        *arch = "gfx950";
        return 0;
    /* 51-56: the dY halo mode of the tap-outer loop. 55 (no tap-outer loop)
     * and 56 (Wo > halo_max_wo) are rejected by both validators. */
    case 51:
        spec->problem = rocke_conv_problem_make(2, 10, 14, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 2;
        spec->epilogue = "cshuffle";
        spec->lds_k_outer = true;
        spec->has_vector_size_a = true;
        spec->vector_size_a = 8;
        spec->has_vector_size_b = true;
        spec->vector_size_b = 8;
        spec->has_vector_size_c = true;
        spec->vector_size_c = 8;
        spec->tap_outer_k = true;
        spec->dy_halo = 2;
        spec->halo_max_wo = 16;
        *arch = "gfx950";
        return 0;
    case 52:
        spec->problem = rocke_conv_problem_make(1, 9, 20, 64, 128, 5, 5, 1, 1, 2, 2, 1, 1);
        spec->tile_m = 128;
        spec->warp_m = 4;
        spec->warp_n = 1;
        spec->lds_k_outer = true;
        spec->tap_outer_k = true;
        spec->dy_halo = 1;
        spec->dy_halo_setprio = 1;
        spec->dy_halo_kouter_pad = 32;
        spec->halo_max_wo = 32;
        *arch = "gfx950";
        return 0;
    case 53:
        spec->problem = rocke_conv_problem_make(2, 8, 8, 64, 64, 7, 7, 1, 1, 3, 3, 1, 1);
        spec->tile_m = 256;
        spec->warp_m = 4;
        spec->warp_n = 1;
        spec->epilogue = "cshuffle";
        spec->lds_k_outer = true;
        spec->tap_outer_k = true;
        spec->dy_halo = 2;
        spec->dy_halo_setprio = 2;
        spec->halo_max_wo = 8;
        *arch = "gfx950";
        return 0;
    case 54:
        spec->problem = rocke_conv_problem_make(1, 6, 19, 256, 256, 3, 5, 1, 1, 1, 2, 1, 1);
        spec->problem.groups = 4;
        spec->tap_outer_k = true;
        spec->dy_halo = 2;
        spec->halo_max_wo = 24;
        *arch = "gfx950";
        return 0;
    case 55:
        spec->problem = rocke_conv_problem_make(2, 10, 14, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->lds_k_outer = true;
        spec->dy_halo = 2;
        spec->halo_max_wo = 16;
        *arch = "gfx950";
        return 0;
    case 56:
        spec->problem = rocke_conv_problem_make(2, 10, 40, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->lds_k_outer = true;
        spec->tap_outer_k = true;
        spec->dy_halo = 2;
        spec->halo_max_wo = 32;
        *arch = "gfx950";
        return 0;
    default:
        return -1;
    }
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

    rocke_dgrad_conv_spec_t spec;
    const char* arch = "gfx950";
    if(make_cfg(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_implicit_gemm_conv_dgrad_new(&b, &spec, arch);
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
