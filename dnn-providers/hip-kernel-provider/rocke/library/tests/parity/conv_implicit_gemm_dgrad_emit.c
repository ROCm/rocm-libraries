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
        {"gfx950", 16, 32, 64, 1, "mem", "default", 1}, /* 65: lds_k_outer, read in place */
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

/* 3-D (NDHWC) tilde kernel on gfx950. Keep in lockstep with _3d_spec() in
 * conv_implicit_gemm_dgrad_emit.py (which lists what each index covers). */
static int make_cfg_3d(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    static const struct
    {
        int f;
        int s;
        int pad;
        int groups;
    } cfgs[] = {
        {3, 1, 1, 1}, /* 71 */
        {3, 2, 1, 1}, /* 72 */
        {2, 2, 0, 1}, /* 73 */
        {3, 1, 1, 2}, /* 74 */
        {1, 1, 0, 1}, /* 75 */
        {3, 2, 1, 1}, /* 76 */
    };
    const int i = idx - 71;
    const int f = cfgs[i].f;
    const int s = cfgs[i].s;
    const int pad = cfgs[i].pad;
    const int groups = cfgs[i].groups;
    spec->problem = rocke_conv_problem_make_3d(
        1, 8, 8, 8, 32 * groups, 64 * groups, f, f, f, s, s, s, pad, pad, pad, 1, 1, 1);
    spec->problem.groups = groups;
    const bool fp32 = idx != 74;
    if(fp32)
    {
        spec->dtype_a = "fp32";
        spec->dtype_b = "fp32";
        spec->dtype_d = "fp32";
    }
    spec->tile_m = 64;
    spec->tile_n = 32;
    spec->tile_k = 32;
    spec->warp_m = 2;
    spec->warp_n = 2;
    spec->warp_tile_m = 16;
    spec->warp_tile_n = 16;
    spec->warp_tile_k = fp32 ? 4 : 16;
    spec->pipeline = "mem";
    spec->epilogue = "cshuffle";
    spec->has_vector_size_a = true;
    spec->vector_size_a = 4;
    spec->has_vector_size_b = true;
    spec->vector_size_b = 4;
    spec->has_vector_size_c = true;
    spec->vector_size_c = 4;
    spec->uniform_k_decode = (idx == 71 || idx == 73 || idx == 74);
    switch(idx)
    {
    case 72:
        spec->epilogue = "default";
        spec->pipeline = "compv3";
        spec->vector_size_c = 1;
        break;
    case 74:
        spec->lds_k_outer = true;
        spec->vector_size_a = 8;
        spec->vector_size_b = 8;
        spec->vector_size_c = 8;
        break;
    case 75:
        spec->epilogue = "default";
        spec->vector_size_c = 1;
        break;
    case 76:
        spec->split_k = 2;
        break;
    default:
        break;
    }
    *arch = "gfx950";
    return 0;
}

/* fp32 on the native fp32 MFMA atoms: the K-packed MFMA phase on gfx950, with
 * the row pad DgradConvSpec.default_lds_k_pad picks. Keep in lockstep with
 * _f32_k_pack_spec() in conv_implicit_gemm_dgrad_emit.py (which lists what
 * each index covers). */
static int make_cfg_f32_k_pack(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    const int stride = (idx == 78) ? 2 : 1;
    spec->problem = rocke_conv_problem_make(2, 16, 16, 64, 64, 3, 3, stride, stride, 1, 1, 1, 1);
    spec->dtype_a = "fp32";
    spec->dtype_b = "fp32";
    spec->dtype_d = "fp32";
    spec->warp_tile_m = 16;
    spec->warp_tile_n = 16;
    spec->warp_tile_k = 4;
    spec->tile_k = 32;
    spec->has_vector_size_a = true;
    spec->vector_size_a = 4;
    spec->has_vector_size_b = true;
    spec->vector_size_b = 4;
    *arch = "gfx950";
    switch(idx)
    {
    case 77:
        spec->tap_outer_k = true;
        spec->pipeline = "compv4";
        spec->epilogue = "cshuffle";
        spec->has_vector_size_c = true;
        spec->vector_size_c = 4;
        spec->has_lds_k_pad = true;
        spec->lds_k_pad = 4;
        break;
    case 78:
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 2;
        spec->tile_k = 16;
        spec->has_lds_k_pad = true;
        spec->lds_k_pad = 4;
        break;
    case 79:
        spec->tile_k = 8;
        spec->pipeline = "compv3";
        spec->vector_size_a = 2;
        spec->vector_size_b = 2;
        break;
    case 80:
        *arch = "gfx942";
        break;
    default:
        return -1;
    }
    return 0;
}

/* fp32 storage on gfx950 with the K-outer B tile read in place: TF32 and fp32
 * math, plus the TF32 M-outer row pad. Mirrors _f32_storage_kouter_spec() in
 * conv_implicit_gemm_dgrad_emit.py (configs 81-87). */
static int make_cfg_f32_storage_kouter(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    const bool tf32 = idx == 81 || idx == 82 || idx == 83 || idx >= 87;
    const int stride = (idx == 82 || idx == 83 || idx == 85 || idx == 89) ? 2 : 1;
    spec->problem = rocke_conv_problem_make(2, 16, 16, 64, 64, 3, 3, stride, stride, 1, 1, 1, 1);
    spec->dtype_a = "fp32";
    spec->dtype_b = "fp32";
    spec->dtype_d = "fp32";
    if(tf32)
        spec->mma_dtype = "tf32";
    spec->has_vector_size_a = true;
    spec->vector_size_a = 4;
    spec->has_vector_size_b = true;
    spec->vector_size_b = 4;
    spec->lds_k_outer = idx != 87;
    *arch = "gfx950";
    switch(idx)
    {
    case 81:
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
        spec->tile_k = 32;
        spec->tap_outer_k = true;
        spec->pipeline = "compv4";
        spec->epilogue = "cshuffle";
        break;
    case 82:
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->tile_k = 64;
        break;
    case 83:
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
        spec->tile_k = 32;
        spec->split_k = 2;
        spec->epilogue = "cshuffle";
        break;
    case 84:
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 4;
        spec->tile_k = 32;
        spec->tap_outer_k = true;
        spec->pipeline = "compv4";
        spec->epilogue = "cshuffle";
        break;
    case 85:
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 2;
        spec->tile_k = 16;
        break;
    case 86:
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 4;
        spec->tile_k = 4;
        spec->warp_m = 1;
        spec->warp_n = 1;
        break;
    case 87:
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->tile_k = 64;
        spec->tap_outer_k = true;
        break;
    case 88:
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
        spec->tile_k = 32;
        spec->tap_outer_k = true;
        spec->pipeline = "compv4";
        spec->epilogue = "cshuffle";
        break;
    case 89:
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->tile_k = 64;
        spec->split_k = 2;
        spec->epilogue = "cshuffle";
        break;
    case 90:
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
        spec->tile_k = 32;
        spec->uniform_k_decode = true;
        spec->pipeline = "compv3";
        break;
    default:
        return -1;
    }
    /* 88-90: the default pad, which stages a TF32 K-outer tile pre-split. */
    if(spec->tile_k >= 16 && idx < 88)
    {
        spec->has_lds_k_pad = true;
        spec->lds_k_pad = 4;
    }
    if(strcmp(spec->epilogue, "cshuffle") == 0)
    {
        spec->has_vector_size_c = true;
        spec->vector_size_c = spec->split_k > 1 ? 2 : 4;
    }
    return 0;
}

/* The W-axis halo K loop on the K-outer B tiles. Mirrors _whalo_spec() in
 * conv_implicit_gemm_dgrad_emit.py.
 *   91: config 71 on TF32 16x16x32 with a K-outer B tile (pre-split tiles)
 *   92: config 71 with an fp32-storage K-outer B tile and row pad 4 */
static int make_cfg_3d_whalo(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    if(make_cfg_3d(71, spec, arch) != 0)
        return -1;
    spec->lds_k_outer = true;
    if(idx == 91)
    {
        spec->mma_dtype = "tf32";
        spec->warp_tile_k = 32;
    }
    else
    {
        spec->has_lds_k_pad = true;
        spec->lds_k_pad = 4;
    }
    return 0;
}

/* TF32 global pre-split operands on every loop that stages pre-split tiles.
 * Mirrors _gps_spec() in conv_implicit_gemm_dgrad_emit.py.
 *   93: config 88 (tap-outer loop), both operands
 *   94: config 88, B only
 *   95: config 90 (uniform-decode loop), A only
 *   96: config 89 (plain loop, stride 2, split_k=2), both operands
 *   97: config 91 (3-D W-axis halo loop), B only
 *   98: config 91, both operands
 *   99: config 93 with 2-wide A and 1-wide B loads
 *  100: config 87 (M-outer B tile, no pre-split tiles) with B: rejected */
static int make_cfg_gps(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    static const int base[] = {88, 88, 90, 89, 91, 91, 88, 87};
    const int from = base[idx - 93];
    const int rc = from == 91 ? make_cfg_3d_whalo(from, spec, arch)
                              : make_cfg_f32_storage_kouter(from, spec, arch);
    if(rc != 0)
        return rc;
    spec->tf32_global_presplit_a = idx == 93 || idx == 95 || idx == 96 || idx >= 98;
    spec->tf32_global_presplit_b = idx != 95;
    if(idx == 100)
        spec->tf32_global_presplit_a = false;
    if(idx == 99)
    {
        spec->vector_size_a = 2;
        spec->vector_size_b = 1;
    }
    return 0;
}

/* zero_flag (the in-kernel dX clear of the atomic split-K kernel). Mirrors
 * _zf_spec() in conv_implicit_gemm_dgrad_emit.py.
 *  101: config 83 (TF32, stride 2: tilde records, split_k=2, cshuffle)
 *  102: config 89 (pre-split TF32, stride 2, split_k=2, cshuffle)
 *  103: config 84 (fp32, stride 1: the folded record) on the uniform-decode
 *       loop, groups=2, split_k=4, the atomic default epilogue
 *  104: config 82 (split_k=1): rejected by both engines */
static int make_cfg_zf(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    static const int base[] = {83, 89, 84, 82};
    const int rc = make_cfg_f32_storage_kouter(base[idx - 101], spec, arch);
    if(rc != 0)
        return rc;
    if(idx == 103)
    {
        spec->problem.groups = 2;
        spec->tap_outer_k = false;
        spec->uniform_k_decode = true;
        spec->pipeline = "mem";
        spec->epilogue = "default";
        spec->has_vector_size_c = true;
        spec->vector_size_c = 1;
        spec->split_k = 4;
    }
    spec->zero_flag = true;
    return 0;
}

/* split_order (the split-slice launch order of the split-K kernel). Mirrors
 * _sko_spec() in conv_implicit_gemm_dgrad_emit.py.
 *  105: config 84 (fp32, stride 1: the folded record) on the uniform-decode
 *       loop, compv4/cshuffle, split_k=8
 *  106: config 84 grouped (groups=2), split_k=4, mem, the atomic default
 *       epilogue, with zero_flag
 *  107: config 84 with tile_k=16 (the 64x64x16 tile), compv3, split_k=16
 *  108: config 82 (split_k=1): rejected by both engines
 *  109: config 83 (stride 2: tilde records, no folded record): rejected by
 *       both engines */
static int make_cfg_sko(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
    static const int base[] = {84, 84, 84, 82, 83};
    const int rc = make_cfg_f32_storage_kouter(base[idx - 105], spec, arch);
    if(rc != 0)
        return rc;
    if(idx >= 105 && idx <= 107)
    {
        static const int sk[] = {8, 4, 16};
        spec->tap_outer_k = false;
        spec->uniform_k_decode = true;
        spec->split_k = sk[idx - 105];
        spec->has_vector_size_c = true;
        spec->vector_size_c = 1;
    }
    if(idx == 106)
    {
        spec->problem.groups = 2;
        spec->pipeline = "mem";
        spec->epilogue = "default";
        spec->zero_flag = true;
    }
    if(idx == 107)
    {
        spec->tile_k = 16;
        spec->pipeline = "compv3";
    }
    spec->split_order = true;
    return 0;
}

static int make_cfg(int idx, rocke_dgrad_conv_spec_t* spec, const char** arch)
{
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
    if(idx >= 71 && idx <= 76)
        return make_cfg_3d(idx, spec, arch);
    if(idx >= 77 && idx <= 80)
        return make_cfg_f32_k_pack(idx, spec, arch);
    if(idx >= 81 && idx <= 90)
        return make_cfg_f32_storage_kouter(idx, spec, arch);
    if(idx >= 91 && idx <= 92)
        return make_cfg_3d_whalo(idx, spec, arch);
    if(idx >= 93 && idx <= 100)
        return make_cfg_gps(idx, spec, arch);
    if(idx >= 101 && idx <= 104)
        return make_cfg_zf(idx, spec, arch);
    if(idx >= 105 && idx <= 109)
        return make_cfg_sko(idx, spec, arch);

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
