/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_implicit_gemm_emit.c -- C-side emitter for the implicit-GEMM
 * convolution parity harness. Selects one of N sampled spec configs by argv[1]
 * (the config index), builds the rocke_implicit_gemm_conv_spec_t identically to
 * the Python emitter conv_implicit_gemm_emit.py, builds the kernel via
 * rocke_build_implicit_gemm_conv_new (initialized builder + spec + arch, NULL
 * overrides = stock conv body) and lowers via rocke_lower_kernel_to_llvm
 * (per-config arch, flavor AUTO), printing the .ll to stdout so the two outputs
 * can be byte-compared.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_conv_implicit_gemm.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill the config for index `idx`. Returns 0 on success, -1 if unknown.
 * On success sets *spec and *arch. */
static int make_cfg_raw(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    *spec = rocke_implicit_gemm_conv_spec_default();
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

    switch(idx)
    {
    case 0:
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 3, 3);
        *arch = "gfx950";
        return 0;
    case 1:
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 3, 3);
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->tile_k = 64;
        spec->pipeline = "compv4";
        *arch = "gfx950";
        return 0;
    case 2:
        spec->problem = rocke_conv_problem_default(16, 112, 112, 128, 128, 3, 3);
        spec->epilogue = "cshuffle";
        *arch = "gfx950";
        return 0;
    case 3:
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 3, 3);
        spec->async_dma = true;
        *arch = "gfx950";
        return 0;
    case 4:
        spec->problem = rocke_conv_problem_default(1, 224, 224, 3, 64, 7, 7);
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->tile_k = 64;
        *arch = "gfx950";
        return 0;
    case 5:
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 1, 1);
        *arch = "gfx950";
        return 0;
    case 6:
    case 7:
    case 8:
        /* WMMA wave32 RDNA targets: 16x16x16 / mem / default, w32. */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 3, 3);
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 16;
        spec->wave_size = 32;
        *arch = (idx == 6) ? "gfx1151" : (idx == 7) ? "gfx1201" : "gfx11-generic";
        return 0;
    case 9:
        /* chiplet_swizzle gfx950. */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 3, 3);
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->tile_k = 64;
        spec->chiplet_swizzle = true;
        spec->chiplet_wgm = 8;
        spec->chiplet_num_xcds = 8;
        spec->chiplet_chunk_size = 64;
        *arch = "gfx950";
        return 0;
    case 10:
        /* cshuffle with cshuffle_no_alias=True (idx 2 shape). */
        spec->problem = rocke_conv_problem_default(16, 112, 112, 128, 128, 3, 3);
        spec->epilogue = "cshuffle";
        spec->cshuffle_no_alias = true;
        *arch = "gfx950";
        return 0;
    case 11:
        /* basic pipeline, default epilogue. */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 3, 3);
        spec->pipeline = "basic";
        *arch = "gfx950";
        return 0;
    case 12:
        /* basic pipeline, cshuffle epilogue. */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 3, 3);
        spec->pipeline = "basic";
        spec->epilogue = "cshuffle";
        *arch = "gfx950";
        return 0;
    case 13:
        /* wavelet pipeline, default epilogue (gfx1250 WMMA).
         * warp_tile_k=32: gfx1250 WMMA requires the 16x16x32 atom.
         * vector_size_c=1: K=64 auto-derives vec_c=8 which blocks default epilogue. */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 3, 3);
        spec->tile_m = 32;
        spec->tile_n = 32;
        spec->tile_k = 32;
        spec->warp_m = 1;
        spec->warp_n = 1;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->wave_size = 32;
        spec->pipeline = "wavelet";
        spec->epilogue = "default";
        spec->has_vector_size_c = true;
        spec->vector_size_c = 1;
        spec->num_load_waves = 2;
        *arch = "gfx1250";
        return 0;
    case 14:
        /* wavelet pipeline, cshuffle epilogue (gfx1250 WMMA).
         * warp_tile_k=32: gfx1250 WMMA requires the 16x16x32 atom. */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 3, 3);
        spec->tile_m = 32;
        spec->tile_n = 32;
        spec->tile_k = 32;
        spec->warp_m = 1;
        spec->warp_n = 1;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->wave_size = 32;
        spec->pipeline = "wavelet";
        spec->epilogue = "cshuffle";
        spec->num_load_waves = 2;
        *arch = "gfx1250";
        return 0;
    case 15:
        /* Grouped conv: groups=4, C=64->cpg=16, K=64->kpg=16. */
        spec->problem = rocke_conv_problem_make(2, 14, 14, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 4;
        *arch = "gfx950";
        return 0;
    case 16:
        /* Cardinality-grouped conv: groups=32, C=256->cpg=8, K=256->kpg=8. */
        spec->problem = rocke_conv_problem_make(2, 8, 8, 256, 256, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 32;
        *arch = "gfx950";
        return 0;
    case 17:
        /* Pointwise + cshuffle: the pointwise d_addr closure on the cshuffle
         * store (idx 5 covers it on the direct store). */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 1, 1);
        spec->epilogue = "cshuffle";
        *arch = "gfx950";
        return 0;
    case 18:
        /* Rejected by both validators: explicit vec 8 on a 16x32 A tile gives
         * 64 chunks for a 128-thread block (rocke_conv_coalesced_load_ok). */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 3, 3);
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
        spec->has_vector_size_b = true;
        spec->vector_size_b = 8;
        *arch = "gfx950";
        return 0;
    case 19:
        /* unroll_k double-buffered K loop + its "unroll" name tag; K_gemm is
         * 9 tiles of 64 (odd). */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 3, 3);
        spec->epilogue = "cshuffle";
        spec->unroll_k = true;
        *arch = "gfx950";
        return 0;
    case 20:
        /* gfx942 (CDNA3) async_dma: same shape as config 3, but on an arch
         * whose buffer_load_lds moves only a dword (not CDNA4's b128) per
         * lane -- covers the arch-width cap in the C++ async-conv port,
         * which previously had parity coverage only on gfx950. warp_tile is
         * 16x16x16 (not config 3's 32x32x16): that atom is CDNA4-only,
         * gfx942's MFMA catalog tops out at 16x16x16 / 32x32x8. */
        spec->problem = rocke_conv_problem_default(8, 56, 56, 64, 64, 3, 3);
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 16;
        spec->async_dma = true;
        *arch = "gfx942";
        return 0;
    /* --- depthwise + merged groups ---------------------------------------
     * Every config below is depthwise (C == K == groups, so cpg == kpg == 1),
     * which is the only shape group_merge admits. 21 is the unmerged control:
     * without it the merged configs would have nothing to differ *from*, and
     * the depthwise path itself carried no structural coverage at all.
     *
     * 22-26 span the axes that change emitted IR under merge: the shift/mask
     * width (log2 Gm) of the merged k decode, Gm == groups (one merged group,
     * the grouped decode still engaged), which epilogue consumes the merged
     * dims, and the unroll_k K loop over the in-kernel merged extent. Keep in
     * lockstep with the matching block in conv_implicit_gemm_emit.py. */
    case 21:
    case 22:
    case 23:
    case 24:
    case 25:
    case 26:
    {
        /* groups=64, C=64 -> cpg=1, K=64 -> kpg=1. M = 2*14*14 = 392. */
        spec->problem = rocke_conv_problem_make(2, 14, 14, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 64;
        static const int kGm[] = {1, 8, 32, 4, 64, 8}; /* idx 21..26 */
        spec->group_merge = kGm[idx - 21];
        /* 24 keeps the *direct* epilogue by pinning vector_size_c=1 -- merged
         * kpg would otherwise auto-derive vec_c > 1, which the validator turns
         * into a cshuffle requirement, so without the pin no merged config
         * would exercise rocke_conv_emit_direct_epilogue. */
        if(idx == 24)
        {
            spec->has_vector_size_c = true;
            spec->vector_size_c = 1;
        }
        else if(idx != 21)
        {
            spec->epilogue = "cshuffle";
        }
        spec->unroll_k = (idx == 26);
        *arch = "gfx950";
        return 0;
    }
    case 27:
    case 28:
    {
        /* The 1-wide cshuffle store (store_vec == 1): 27 is merged Gm=8 pinned
         * to vector_size_c=1, 28 the unmerged depthwise control whose open
         * store width derives from kpg == 1. Same depthwise problem as 21-26.
         * Keep in lockstep with conv_implicit_gemm_emit.py. */
        spec->problem = rocke_conv_problem_make(2, 14, 14, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 64;
        spec->epilogue = "cshuffle";
        if(idx == 27)
        {
            spec->group_merge = 8;
            spec->has_vector_size_c = true;
            spec->vector_size_c = 1;
        }
        *arch = "gfx950";
        return 0;
    }
    case 29:
    case 30:
    case 31:
    case 32:
    {
        /* Group merging on WMMA (wave32). Same depthwise problem as 21-28.
         * 29: gfx1250 mem/cshuffle, 30: gfx1250 wavelet/cshuffle, 31: gfx1250
         * direct epilogue (vector_size_c pinned to 1), 32: gfx1151 (gfx11
         * WMMA, 16x16x16 atom) mem/cshuffle. Keep in lockstep with
         * conv_implicit_gemm_emit.py. */
        static const int kGm[] = {8, 16, 4, 8}; /* idx 29..32 */
        spec->problem = rocke_conv_problem_make(2, 14, 14, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 64;
        spec->group_merge = kGm[idx - 29];
        spec->tile_m = 32;
        spec->tile_n = 32;
        spec->tile_k = 32;
        spec->warp_m = 1;
        spec->warp_n = 1;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = (idx == 32) ? 16 : 32;
        spec->wave_size = 32;
        if(idx == 30)
        {
            spec->pipeline = "wavelet";
            spec->num_load_waves = 2;
        }
        if(idx == 31)
        {
            spec->has_vector_size_c = true;
            spec->vector_size_c = 1;
        }
        else
        {
            spec->epilogue = "cshuffle";
        }
        *arch = (idx == 32) ? "gfx1151" : "gfx1250";
        return 0;
    }
    case 33:
    case 34:
    case 35:
    {
        /* Grid-per-group WMMA (unmerged) on gfx1250 grouped problems.
         * 33: groups=4 (cpg=kpg=16) mem/cshuffle, 34:
         * depthwise (cpg=kpg=1) mem/default, 35: groups=4 wavelet/cshuffle.
         * Keep in lockstep with conv_implicit_gemm_emit.py. */
        spec->problem = rocke_conv_problem_make(2, 14, 14, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = (idx == 34) ? 64 : 4;
        spec->tile_m = 32;
        spec->tile_n = 32;
        spec->tile_k = 32;
        spec->warp_m = 2;
        spec->warp_n = 1;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->wave_size = 32;
        if(idx == 35)
        {
            spec->pipeline = "wavelet";
            spec->num_load_waves = 2;
        }
        if(idx != 34)
        {
            spec->epilogue = "cshuffle";
        }
        *arch = "gfx1250";
        return 0;
    }
    case 36:
    case 37:
    case 38:
        /* Grouped pointwise (1x1, stride 1, no pad): the flat fast path with
         * the group's channel slab on A, the within-group filter bound on B and
         * the group's columns in D's K-wide rows. groups=4, cpg=kpg=16. 36:
         * direct store, 37: cshuffle store, 38: async_dma loaders. Keep in
         * lockstep with conv_implicit_gemm_emit.py. */
        spec->problem = rocke_conv_problem_default(2, 14, 14, 64, 64, 1, 1);
        spec->problem.groups = 4;
        if(idx == 37)
            spec->epilogue = "cshuffle";
        if(idx == 38)
            spec->async_dma = true;
        *arch = "gfx950";
        return 0;
    case 39:
        /* Grouped pointwise on the WMMA direct store, which spells the
         * pointwise D offset out inline rather than through d_addr. */
        spec->problem = rocke_conv_problem_default(2, 14, 14, 64, 64, 1, 1);
        spec->problem.groups = 4;
        spec->tile_m = 32;
        spec->tile_n = 32;
        spec->tile_k = 32;
        spec->warp_m = 2;
        spec->warp_n = 1;
        spec->warp_tile_m = 16;
        spec->warp_tile_n = 16;
        spec->warp_tile_k = 32;
        spec->wave_size = 32;
        *arch = "gfx1250";
        return 0;
    default:
        return -1;
    }
}

/* Split-K forward (split_k > 1) and its single-launch cluster form
 * (split_k_cluster) on gfx1250 WMMA, plus one gfx950 MFMA split. Keep in
 * lockstep with _split_k_spec() in conv_implicit_gemm_emit.py.
 *   40: wavelet/cshuffle, 16x16x64 tile (small M, deep K)
 *   41: mem/cshuffle, 64x64 tile, 2x2 warps
 *   42: mem/default (vector_size_c=1), 32x32x32 tile
 *   43: grouped (groups=2) wavelet/cshuffle
 *   44: cluster S=4, mem/cshuffle, 16x16x64 tile
 *   45: cluster S=8, mem/cshuffle, 64x64 tile
 *   46: cluster S=15, mem/cshuffle, 16x16x64 tile
 *   47: cluster S=4, grouped (groups=2), 32x32 tile, 1x2 warps
 *   48: cluster S=12, mem/default, 32x32x32 tile
 *   49: split_k=2 on gfx950 (MFMA mem/cshuffle, 64x64 tile)
 *   50: split_k=2 with a bias acc_epilogue: rejected by both engines
 *   51: split_k=0: rejected by both engines
 *   52: cluster S=4 with K=kpg=10 (not a multiple of 4): rejected by both
 *   53: cluster S=4 on gfx1201 (no cluster launch): rejected by both engines */
static int make_cfg_split_k(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    const rocke_conv_problem_t small_m
        = rocke_conv_problem_make(1, 7, 7, 256, 64, 3, 3, 1, 1, 1, 1, 1, 1);
    const rocke_conv_problem_t csh_64
        = rocke_conv_problem_make(2, 12, 12, 128, 96, 3, 3, 1, 1, 1, 1, 1, 1);
    const rocke_conv_problem_t dflt
        = rocke_conv_problem_make(1, 9, 9, 64, 40, 3, 3, 1, 1, 1, 1, 1, 1);
    rocke_conv_problem_t grouped
        = rocke_conv_problem_make(1, 10, 10, 128, 64, 3, 3, 1, 1, 1, 1, 1, 1);
    const rocke_conv_problem_t odd_k
        = rocke_conv_problem_make(1, 7, 7, 256, 10, 3, 3, 1, 1, 1, 1, 1, 1);
    grouped.groups = 2;

    *spec = rocke_implicit_gemm_conv_spec_default();
    spec->tile_m = 16;
    spec->tile_n = 16;
    spec->tile_k = 64;
    spec->warp_m = 1;
    spec->warp_n = 1;
    spec->warp_tile_m = 16;
    spec->warp_tile_n = 16;
    spec->warp_tile_k = 32;
    spec->wave_size = 32;
    spec->has_vector_size_a = true;
    spec->vector_size_a = 8;
    spec->has_vector_size_b = true;
    spec->vector_size_b = 8;
    spec->has_vector_size_c = true;
    spec->vector_size_c = 8;
    spec->pipeline = "wavelet";
    spec->epilogue = "cshuffle";
    spec->num_load_waves = 1;
    spec->split_k = 2;
    *arch = "gfx1250";

    switch(idx)
    {
    case 40:
        spec->problem = small_m;
        return 0;
    case 41:
    case 45:
        spec->problem = csh_64;
        spec->tile_m = 64;
        spec->tile_n = 64;
        spec->warp_m = 2;
        spec->warp_n = 2;
        spec->pipeline = "mem";
        spec->split_k_cluster = (idx == 45) ? 8 : 0;
        return 0;
    case 42:
    case 48:
        spec->problem = dflt;
        spec->tile_m = 32;
        spec->tile_n = 32;
        spec->tile_k = 32;
        spec->warp_m = 2;
        spec->warp_n = 1;
        spec->epilogue = "default";
        spec->vector_size_c = 1;
        spec->pipeline = "mem";
        spec->split_k_cluster = (idx == 48) ? 12 : 0;
        return 0;
    case 43:
        spec->problem = grouped;
        return 0;
    case 44:
    case 46:
        spec->problem = small_m;
        spec->pipeline = "mem";
        spec->split_k_cluster = (idx == 44) ? 4 : 15;
        return 0;
    case 47:
        spec->problem = grouped;
        spec->tile_m = 32;
        spec->tile_n = 32;
        spec->warp_m = 1;
        spec->warp_n = 2;
        spec->pipeline = "mem";
        spec->split_k_cluster = 4;
        return 0;
    case 49:
        spec->problem = csh_64;
        spec->tile_m = 64;
        spec->tile_n = 64;
        spec->warp_m = 2;
        spec->warp_n = 2;
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
        spec->wave_size = 64;
        spec->pipeline = "mem";
        *arch = "gfx950";
        return 0;
    case 50:
        spec->problem = small_m;
        spec->pipeline = "mem";
        spec->acc_epilogue.bias = 1.0;
        return 0;
    case 51:
        spec->problem = small_m;
        spec->split_k = 0;
        return 0;
    case 52:
        spec->problem = odd_k;
        spec->pipeline = "mem";
        spec->split_k_cluster = 4;
        spec->vector_size_c = 2;
        return 0;
    case 53:
        spec->problem = small_m;
        spec->pipeline = "mem";
        spec->split_k_cluster = 4;
        spec->warp_tile_k = 16;
        *arch = "gfx1201";
        return 0;
    default:
        return -1;
    }
}

/* TF32 compute (mma_dtype "tf32"): fp32 storage, each LDS fragment bitcast to
 * vec<tf32xN> for the arch's TF32 atom -- native XF32 on gfx942 (16x16x8,
 * 32x32x4), BF16x3 emulation on gfx950 (16x16x32, 32x32x16). 64x64x32 tile,
 * 2x2 warps. Keep in lockstep with _tf32_spec() in conv_implicit_gemm_emit.py
 * (which lists what each index covers). */
static int make_cfg_tf32(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    /* idx: is_3d, depthwise, arch, warp tile m=n, k, pipeline, epilogue */
    static const struct
    {
        int is_3d;
        int depthwise;
        const char* arch;
        int m;
        int k;
        const char* pipeline;
        const char* epilogue;
    } cfgs[] = {
        {0, 0, "gfx950", 16, 32, "mem", "cshuffle"}, /* 54 */
        {0, 0, "gfx950", 32, 16, "compv4", "default"}, /* 55 */
        {0, 0, "gfx942", 16, 8, "compv3", "cshuffle"}, /* 56 */
        {0, 0, "gfx942", 32, 4, "compv4", "default"}, /* 57 */
        {1, 0, "gfx950", 16, 32, "compv3", "cshuffle"}, /* 58 */
        {1, 0, "gfx942", 16, 8, "mem", "default"}, /* 59 */
        {0, 0, "gfx950", 32, 16, "mem", "cshuffle"}, /* 60: async_dma */
        {0, 0, "gfx942", 32, 4, "compv4", "cshuffle"}, /* 61: unroll_k */
        {0, 0, "gfx950", 16, 32, "basic", "default"}, /* 62 */
        {0, 1, "gfx942", 16, 8, "mem", "cshuffle"}, /* 63: group_merge=4 */
        {0, 0, "gfx942", 16, 32, "mem", "cshuffle"}, /* 64: rejected */
        {0, 0, "gfx950", 16, 32, "mem", "cshuffle"}, /* 65: lds_k_pad=2, rejected */
    };
    const int i = idx - 54;
    *spec = rocke_implicit_gemm_conv_spec_default();
    if(cfgs[i].is_3d)
        spec->problem
            = rocke_conv_problem_make_3d(1, 4, 6, 6, 32, 32, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    else if(cfgs[i].depthwise)
    {
        spec->problem = rocke_conv_problem_make(2, 14, 14, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 64;
        spec->group_merge = 4;
    }
    else
        spec->problem = rocke_conv_problem_make(2, 14, 14, 32, 64, 3, 3, 1, 1, 1, 1, 1, 1);
    spec->dtype_a = "fp32";
    spec->dtype_b = "fp32";
    spec->dtype_d = "fp32";
    spec->mma_dtype = "tf32";
    spec->tile_m = 64;
    spec->tile_n = 64;
    spec->tile_k = 32;
    spec->warp_m = 2;
    spec->warp_n = 2;
    spec->warp_tile_m = cfgs[i].m;
    spec->warp_tile_n = cfgs[i].m;
    spec->warp_tile_k = cfgs[i].k;
    spec->pipeline = cfgs[i].pipeline;
    spec->epilogue = cfgs[i].epilogue;
    spec->async_dma = (idx == 60);
    spec->unroll_k = (idx == 61);
    if(idx == 65)
    {
        spec->has_lds_k_pad = true;
        spec->lds_k_pad = 2;
    }
    *arch = cfgs[i].arch;
    return 0;
}

/* Split-K forward on gfx950 MFMA (wave64): the plain mem / compv3 / compv4 K
 * loops over one slice, the tile / warp-tile axes the AOT grid varies, a
 * 4-wide-vector variant, the direct epilogue, and the MFMA loops the split is
 * not wired for.
 * fp16 only: this engine's forward builder stages A/B as f16 whatever the
 * dtype, so bf16 is covered by the representative golden and the GPU numerics
 * instead. Keep in lockstep with _mfma_split_k_spec() in
 * conv_implicit_gemm_emit.py. The rocke_conv_implicit_gemm_spec_guards CTest
 * (platform/tests/instances/conv_implicit_gemm_spec_guards.cpp) compiles this
 * file and checks the C++ verdicts on configs 66..85, which the CI goldens
 * run with the Python engine only: a config added to that range needs a case
 * there too.
 *   66: mem/cshuffle, 32x32x64 tile, 2x2 warps, 16x16x32 warp tile
 *   67: compv3/cshuffle, 64x128x64 tile, 2x4 warps
 *   68: mem/cshuffle, grouped (groups=2), 64x64x64 tile, 4-wide vectors
 *   69: compv4/cshuffle, 128x64x64 tile, 4x2 warps
 *   70: compv3/default (vector_size_c=1), 32x32x32 tile, 2x1 warps
 *   71: basic pipeline: rejected by both engines (mem/compv3/compv4 only)
 *   72: mem with async_dma: rejected by both engines
 *   73: compv3/cshuffle, 128x128x64 tile, 4x2 warps */
static int make_cfg_split_k_mfma(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    const rocke_conv_problem_t small_m
        = rocke_conv_problem_make(1, 7, 7, 256, 64, 3, 3, 1, 1, 1, 1, 1, 1);
    const rocke_conv_problem_t csh_64
        = rocke_conv_problem_make(2, 12, 12, 128, 96, 3, 3, 1, 1, 1, 1, 1, 1);
    const rocke_conv_problem_t dflt
        = rocke_conv_problem_make(1, 9, 9, 64, 40, 3, 3, 1, 1, 1, 1, 1, 1);
    rocke_conv_problem_t grouped
        = rocke_conv_problem_make(1, 10, 10, 128, 64, 3, 3, 1, 1, 1, 1, 1, 1);
    grouped.groups = 2;

    *spec = rocke_implicit_gemm_conv_spec_default();
    spec->problem = small_m;
    spec->tile_m = 32;
    spec->tile_n = 32;
    spec->tile_k = 64;
    spec->warp_m = 2;
    spec->warp_n = 2;
    spec->warp_tile_m = 16;
    spec->warp_tile_n = 16;
    spec->warp_tile_k = 32;
    spec->wave_size = 64;
    spec->has_vector_size_a = true;
    spec->vector_size_a = 8;
    spec->has_vector_size_b = true;
    spec->vector_size_b = 8;
    spec->has_vector_size_c = true;
    spec->vector_size_c = 8;
    spec->pipeline = "mem";
    spec->epilogue = "cshuffle";
    spec->split_k = 2;
    *arch = "gfx950";

    const bool wt32 = idx == 67 || idx == 68 || idx == 69 || idx == 73;
    if(wt32)
    {
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
    }

    switch(idx)
    {
    case 66:
        return 0;
    case 67:
        spec->problem = csh_64;
        spec->tile_m = 64;
        spec->tile_n = 128;
        spec->warp_n = 4;
        spec->pipeline = "compv3";
        return 0;
    case 68:
        spec->problem = grouped;
        spec->tile_m = 64;
        spec->tile_n = 64;
        spec->vector_size_a = 4;
        spec->vector_size_b = 4;
        spec->vector_size_c = 4;
        return 0;
    case 69:
        spec->tile_m = 128;
        spec->tile_n = 64;
        spec->warp_m = 4;
        spec->warp_n = 2;
        spec->pipeline = "compv4";
        return 0;
    case 70:
        spec->problem = dflt;
        spec->tile_k = 32;
        spec->warp_n = 1;
        spec->pipeline = "compv3";
        spec->epilogue = "default";
        spec->vector_size_c = 1;
        return 0;
    case 71:
        spec->pipeline = "basic";
        return 0;
    case 72:
        spec->async_dma = true;
        return 0;
    case 73:
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->warp_m = 4;
        spec->pipeline = "compv3";
        return 0;
    default:
        return -1;
    }
}

/* The gfx950 spec gate around the MFMA split: a missing (NULL) pipeline or
 * epilogue, split or not, and the LDS budget that charges compv4 one A/B
 * tile. Built on config 66 (mem/cshuffle, 32x32x64 tile, split_k=2). Keep in
 * lockstep with _mfma_gate_spec() in conv_implicit_gemm_emit.py.
 *   74: unsplit, pipeline NULL: rejected by both engines
 *   75: unsplit, epilogue NULL: rejected by both engines
 *   76: split, pipeline NULL: rejected by both engines
 *   77: split, epilogue NULL: rejected by both engines
 *   78: split compv4/cshuffle, 128x64x256 tile, 4x2 warps, lds_k_pad=0 (fits
 *       only because compv4 is charged one A/B tile)
 *   79: config 78 unsplit
 *   80: config 78 unsplit on compv3 with unroll_k (two A/B tiles): rejected
 *       by both engines on the LDS budget
 *   81: config 78 at 256x128x256: rejected by both engines on the LDS budget */
static int make_cfg_mfma_gate(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    if(make_cfg_split_k_mfma(66, spec, arch) != 0)
        return -1;
    if(idx >= 78)
    {
        spec->tile_m = 128;
        spec->tile_n = 64;
        spec->tile_k = 256;
        spec->warp_m = 4;
        spec->warp_n = 2;
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
        spec->has_lds_k_pad = true;
        spec->lds_k_pad = 0;
        spec->pipeline = "compv4";
    }
    switch(idx)
    {
    case 74:
        spec->split_k = 1;
        spec->pipeline = NULL;
        return 0;
    case 75:
        spec->split_k = 1;
        spec->epilogue = NULL;
        return 0;
    case 76:
        spec->pipeline = NULL;
        return 0;
    case 77:
        spec->epilogue = NULL;
        return 0;
    case 78:
        return 0;
    case 79:
        spec->split_k = 1;
        return 0;
    case 80:
        spec->split_k = 1;
        spec->pipeline = "compv3";
        spec->unroll_k = true;
        return 0;
    case 81:
        spec->tile_m = 256;
        spec->tile_n = 128;
        return 0;
    default:
        return -1;
    }
}

/* fp32 output under the two-stage split: Stage 2 casts to fp16 / bf16 only,
 * on every family, and the cluster form folds the slabs with the same cast,
 * so both engines reject either. Keep in lockstep with
 * _tf32_split_k_spec() in conv_implicit_gemm_emit.py.
 *   82: config 54 (gfx950 TF32 16x16x32, mem/cshuffle) with split_k=2
 *   83: config 56 (gfx942 TF32 16x16x8, compv3/cshuffle) with split_k=2
 *   84: config 41 (gfx1250 WMMA, mem/cshuffle, split_k=2) in fp32 storage on
 *       the 16x16x4 fp32 atom, 4-wide vectors
 *   85: config 84 in the cluster form (split_k_cluster=4): rejected by both */
static int make_cfg_tf32_split_k(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    if(idx == 84 || idx == 85)
    {
        if(make_cfg_split_k(41, spec, arch) != 0)
            return -1;
        spec->dtype_a = "fp32";
        spec->dtype_b = "fp32";
        spec->dtype_d = "fp32";
        spec->warp_tile_k = 4;
        spec->vector_size_a = 4;
        spec->vector_size_b = 4;
        spec->vector_size_c = 4;
        spec->split_k_cluster = (idx == 85) ? 4 : 0;
        return 0;
    }
    if(idx != 82 && idx != 83)
        return -1;
    if(make_cfg_tf32(idx == 82 ? 54 : 56, spec, arch) != 0)
        return -1;
    spec->split_k = 2;
    return 0;
}

/* The register-prefetch K loop (prefetch_global_regs) on gfx950, built on
 * config 66 unsplit. Keep in lockstep with _pgr_spec() in
 * conv_implicit_gemm_emit.py.
 *   86: mem/cshuffle
 *   87: compv3/cshuffle, 128x64x64 tile, 4x2 warps, 32x32x16 warp tile
 *   88: compv4/cshuffle, 128x128x64 tile, bf16
 *   89: compv3/default (vector_size_c=1), 32x32x32 tile, 2x1 warps
 *   90: basic/cshuffle, grouped (groups=2), 4-wide vectors
 *   91: split_k=2 (the slice bounds of the loop)
 *   92: depthwise group_merge=8, 64x64x64 tile, 32x32x16 warp tile, widths
 *       derived (the merged B descriptor, scalar B loads)
 *   93: async_dma: rejected by both engines
 *   94: unroll_k: rejected by both engines
 *   95: gfx1250 WMMA (config 41 unsplit): rejected by both engines
 *   96: scalar A loads on a 256-row tile (64 loads per thread): rejected by
 *       both engines
 *   97: scalar A loads on a 128-row tile (32 loads per thread, the limit) */
static int make_cfg_pgr(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    if(idx == 95)
    {
        if(make_cfg_split_k(41, spec, arch) != 0)
            return -1;
        spec->split_k = 1;
        spec->prefetch_global_regs = true;
        return 0;
    }
    if(make_cfg_split_k_mfma(66, spec, arch) != 0)
        return -1;
    spec->split_k = 1;
    spec->prefetch_global_regs = true;
    const bool wt32 = idx == 87 || idx == 92;
    if(wt32)
    {
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
    }
    switch(idx)
    {
    case 86:
        return 0;
    case 87:
        spec->problem = rocke_conv_problem_make(2, 12, 12, 128, 96, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_m = 128;
        spec->tile_n = 64;
        spec->warp_m = 4;
        spec->warp_n = 2;
        spec->pipeline = "compv3";
        return 0;
    case 88:
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->pipeline = "compv4";
        spec->dtype_a = "bf16";
        spec->dtype_b = "bf16";
        spec->dtype_d = "bf16";
        return 0;
    case 89:
        spec->problem = rocke_conv_problem_make(1, 9, 9, 64, 40, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->tile_k = 32;
        spec->warp_n = 1;
        spec->pipeline = "compv3";
        spec->epilogue = "default";
        spec->vector_size_c = 1;
        return 0;
    case 90:
        spec->problem = rocke_conv_problem_make(1, 10, 10, 128, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 2;
        spec->pipeline = "basic";
        spec->vector_size_a = 4;
        spec->vector_size_b = 4;
        spec->vector_size_c = 4;
        return 0;
    case 91:
        spec->split_k = 2;
        return 0;
    case 92:
        spec->problem = rocke_conv_problem_make(2, 14, 14, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 64;
        spec->tile_m = 64;
        spec->tile_n = 64;
        spec->has_vector_size_a = false;
        spec->vector_size_a = 0;
        spec->has_vector_size_b = false;
        spec->vector_size_b = 0;
        spec->has_vector_size_c = false;
        spec->vector_size_c = 0;
        spec->group_merge = 8;
        return 0;
    case 93:
        spec->async_dma = true;
        return 0;
    case 94:
        spec->unroll_k = true;
        return 0;
    case 96:
    case 97:
        spec->tile_m = (idx == 96) ? 256 : 128;
        spec->tile_n = 64;
        spec->vector_size_a = 1;
        spec->vector_size_b = 1;
        return 0;
    default:
        return -1;
    }
}

/* gfx950 forward knobs: the width-folded patch GEMM (patch), its DMA-staged
 * two-stage K loop (dtl), the XCD-grouped tile order on it (chiplet_swizzle)
 * and the 16-element LDS K-row pad (lds_k_pad=16). Keep in lockstep with
 * _patch_dtl_spec() in conv_implicit_gemm_emit.py (which lists what each
 * index covers). */
static int make_cfg_patch_dtl(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    *spec = rocke_implicit_gemm_conv_spec_default();
    spec->problem = rocke_conv_problem_make(1, 16, 8, 128, 64, 2, 1, 2, 1, 0, 0, 1, 1);
    spec->tile_m = 32;
    spec->tile_n = 32;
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
    spec->patch = true;
    *arch = "gfx950";

    const bool bf16 = idx == 99 || idx == 101 || idx == 105;
    if(bf16)
    {
        spec->dtype_a = "bf16";
        spec->dtype_b = "bf16";
        spec->dtype_d = "bf16";
    }
    if(idx == 99 || idx == 101)
    {
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
    }
    if(idx == 104 || idx == 105)
    {
        spec->problem = rocke_conv_problem_make(1, 16, 16, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 2;
        spec->patch = false;
        spec->has_lds_k_pad = true;
        spec->lds_k_pad = 16;
    }
    switch(idx)
    {
    case 98:
        spec->chiplet_swizzle = true;
        return 0;
    case 99:
        spec->tile_m = 64;
        spec->tile_n = 64;
        spec->pipeline = "compv4";
        spec->chiplet_swizzle = true;
        spec->prefetch_global_regs = true;
        return 0;
    case 100:
        spec->chiplet_swizzle = true;
        spec->dtl = true;
        return 0;
    case 101:
        spec->tile_m = 64;
        spec->tile_n = 64;
        spec->chiplet_swizzle = true;
        spec->dtl = true;
        return 0;
    case 102:
        spec->tile_m = 64;
        spec->tile_n = 64;
        spec->tile_k = 32;
        spec->pipeline = "compv3";
        return 0;
    case 103:
        spec->tile_m = 64;
        spec->tile_n = 64;
        spec->tile_k = 32;
        spec->dtl = true;
        return 0;
    case 104:
        spec->tile_n = 64;
        spec->warp_m = 1;
        spec->warp_n = 4;
        return 0;
    case 105:
        spec->tile_m = 16;
        spec->tile_n = 16;
        spec->warp_m = 1;
        spec->warp_n = 1;
        spec->pipeline = "compv3";
        spec->prefetch_global_regs = true;
        return 0;
    case 106:
        spec->patch = false;
        spec->dtl = true;
        return 0;
    case 107:
        spec->dtl = true;
        spec->prefetch_global_regs = true;
        return 0;
    case 108:
        spec->problem = rocke_conv_problem_make(1, 16, 16, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1);
        return 0;
    default:
        return -1;
    }
}

/* The forward patch-embedding GEMM (patch) on gfx950: config 66 unsplit on a
 * width-folded 4x4 stride-4 patch embedding (X == 1, Y == sH == 4, C 64). Its
 * B load reads the filter rows through the runtime filter stride. Mirrors
 * _patch_spec() in conv_implicit_gemm_emit.py.
 *   109: mem/cshuffle, 32x32x64 tile, 2x2 warps, 16x16x32 warp tile */
static int make_cfg_patch(rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    if(make_cfg_split_k_mfma(66, spec, arch) != 0)
        return -1;
    spec->split_k = 1;
    spec->patch = true;
    spec->problem = rocke_conv_problem_make(2, 32, 8, 64, 64, 4, 1, 4, 1, 0, 0, 1, 1);
    return 0;
}

/* NCHW output (out_nchw) on gfx950 MFMA, a 3x3 pad-1 problem. Keep in
 * lockstep with _out_nchw_spec() in conv_implicit_gemm_emit.py (which lists
 * what each index covers). */
static int make_cfg_out_nchw(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    if(idx == 119)
    {
        if(make_cfg_split_k(41, spec, arch) != 0)
            return -1;
        spec->split_k = 1;
        spec->out_nchw = 8;
        return 0;
    }
    *spec = rocke_implicit_gemm_conv_spec_default();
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
    if(idx == 111 || idx == 112)
    {
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 16;
    }
    switch(idx)
    {
    case 110:
        return 0;
    case 111:
        spec->dtype_a = "bf16";
        spec->dtype_b = "bf16";
        spec->dtype_d = "bf16";
        spec->problem = rocke_conv_problem_make(1, 16, 16, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 2;
        spec->pipeline = "compv3";
        spec->out_nchw = 4;
        return 0;
    case 112:
        spec->tile_m = 128;
        spec->warp_m = 4;
        spec->pipeline = "compv4";
        spec->out_nchw = 2;
        return 0;
    case 113:
        spec->out_nchw = 1;
        return 0;
    case 114:
        spec->tile_m = 32;
        spec->tile_n = 32;
        return 0;
    case 115:
        spec->out_nchw = 3;
        return 0;
    case 116:
        spec->epilogue = "default";
        spec->vector_size_c = 1;
        return 0;
    case 117:
        spec->split_k = 2;
        return 0;
    case 118:
        spec->problem = rocke_conv_problem_make(1, 16, 8, 128, 64, 2, 1, 2, 1, 0, 0, 1, 1);
        spec->patch = true;
        return 0;
    case 120:
        spec->problem
            = rocke_conv_problem_make_3d(2, 4, 16, 16, 64, 64, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1);
        return 0;
    default:
        return -1;
    }
}

/* gfx942 (wave64 MFMA) 3-D NDHWC configs: the 3x3x3 / pad-1 problem the
 * AOT cache builds its 3-D binaries against. Keep in lockstep with
 * _gfx942_3d_spec() in conv_implicit_gemm_emit.py (the index table is there).
 * make_cfg_3d numbers them from 54; parity config N is its config
 * N - GFX942_3D_OFFSET (they follow configs 54-120). */
#define GFX942_3D_OFFSET 67

static rocke_conv_problem_t problem_3d(int groups, int f, int s)
{
    int pad = (f - 1) / 2;
    rocke_conv_problem_t p = rocke_conv_problem_make_3d(
        1, 16, 16, 16, 128, 128, f, f, f, s, s, s, pad, pad, pad, 1, 1, 1);
    p.groups = groups;
    return p;
}

static void set_dtype(rocke_implicit_gemm_conv_spec_t* spec, const char* dt)
{
    spec->dtype_a = dt;
    spec->dtype_b = dt;
    spec->dtype_d = dt;
}

static void set_t256(rocke_implicit_gemm_conv_spec_t* spec)
{
    spec->tile_m = 256;
    spec->tile_n = 64;
    spec->tile_k = 32;
    spec->warp_m = 4;
    spec->warp_n = 1;
    spec->warp_tile_m = 16;
    spec->warp_tile_n = 16;
    spec->warp_tile_k = 16;
    spec->has_vector_size_a = true;
    spec->vector_size_a = 8;
    spec->has_vector_size_b = true;
    spec->vector_size_b = 8;
    spec->has_vector_size_c = true;
    spec->vector_size_c = 8;
    spec->pipeline = "mem";
    spec->epilogue = "cshuffle";
}

static int make_cfg_3d_base(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch);

/* Knob configs 58+: a base 3-D config with opt-in knobs layered on. */
static int make_cfg_3d(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    switch(idx)
    {
    case 58:
    case 59:
    case 61:
    case 62:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->xcd_remap = idx == 62 ? 0 : 6;
        spec->m_band = (idx == 59 || idx == 62) ? 32 : 0;
        spec->chiplet_swizzle = idx == 61;
        return 0;
    case 60:
        if(make_cfg_3d_base(54, spec, arch) != 0)
            return -1;
        spec->xcd_remap = 8;
        spec->has_waves_per_eu = true;
        spec->waves_per_eu = 2;
        return 0;
    case 63:
    case 65:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->split_k = 2;
        spec->xcd_remap = idx == 65 ? 6 : 0;
        spec->m_band = idx == 65 ? 32 : 0;
        return 0;
    case 64:
        if(make_cfg_3d_base(54, spec, arch) != 0)
            return -1;
        spec->split_k = 4;
        return 0;
    case 66:
        if(make_cfg_3d_base(56, spec, arch) != 0)
            return -1;
        spec->split_k = 2;
        return 0;
    case 67:
    case 68:
    case 69:
    case 70:
    case 71:
    case 73:
    case 74:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->reg_prefetch = idx == 73 ? 0 : idx == 68 ? 2 : 1;
        spec->lds_xor = idx >= 69;
        spec->lds_kpack_read = idx == 70 || idx == 71;
        spec->lds_xor_rowkey = idx == 70 || idx == 74;
        spec->xcd_remap = idx == 70 ? 6 : 0;
        spec->m_band = idx == 70 ? 32 : 0;
        spec->split_k = idx == 71 ? 2 : 1;
        return 0;
    case 75:
    case 76:
    case 77:
    case 78:
    case 79:
    case 82:
        if(make_cfg_3d(idx == 75 ? 70 : (idx == 78 || idx == 82) ? 71 : 55, spec, arch) != 0)
            return -1;
        spec->uniform_k_decode = true;
        if(idx == 77)
            spec->reg_prefetch = 2;
        if(idx == 79)
        {
            spec->reg_prefetch = 1;
            spec->lds_xor = true;
        }
        spec->uk_tap_fast = idx >= 77;
        spec->uk_nopad = idx >= 77 && idx <= 79;
        spec->fb_skip_empty = idx == 77 || idx == 78;
        spec->uk_chunk_group = (idx == 79 || idx == 82) ? 2 : 0;
        if(idx == 78)
            spec->xcd_remap = 6;
        return 0;
    case 83:
    case 84:
    case 85:
    case 86:
    case 87:
    case 88:
    case 89:
    case 91:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->tile_n = 128;
        spec->tile_k = 64;
        spec->warp_n = 2;
        spec->split_k = 2;
        spec->uniform_k_decode = true;
        spec->reg_prefetch = 1;
        spec->lds_xor = true;
        spec->lds_kpack_read = true;
        spec->uk_tap_fast = true;
        spec->uk_nopad = true;
        spec->fb_skip_empty = true;
        spec->xcd_remap = 6;
        switch(idx)
        {
        case 84:
        case 85:
            spec->rpf_pingpong = 5;
            spec->vmem_interleave = idx == 84 ? 5 : 6;
            spec->pp_b_double = true;
            spec->pp_split_fetch = idx == 84 ? 3 : 4;
            break;
        case 86:
            spec->rpf_pingpong = 4;
            spec->rpf_setprio = 1;
            spec->pp_pre_mfma = 2;
            break;
        case 87:
            spec->rpf_pingpong = 1;
            break;
        case 88:
            spec->rpf_pingpong = 3;
            spec->pp_b_double = true;
            break;
        case 89:
            spec->rpf_pingpong = 5;
            spec->vmem_interleave = 5;
            spec->pp_split_fetch = 10;
            break;
        case 91:
            spec->rpf_pingpong = 5;
            break;
        default:
            break;
        }
        return 0;
    case 92:
    case 93:
    case 94:
    case 95:
    case 96:
    case 97:
        if(make_cfg_3d(idx == 94 ? 85 : (idx == 95 || idx == 96) ? 83 : 84, spec, arch) != 0)
            return -1;
        spec->split_tail = idx == 92 || idx == 93 || idx == 96;
        spec->split_atomic_pairs = idx == 92 || idx == 93 || idx == 95;
        spec->split_det = (idx == 92 || idx == 96) ? 2 : idx == 94 ? 1 : 0;
        if(idx == 96)
            spec->m_band = 32;
        if(idx == 97)
            spec->uk_chunk_group = 2;
        return 0;
    case 99:
    case 100:
    case 101:
        if(make_cfg_3d(idx == 99 ? 92 : idx == 100 ? 93 : 83, spec, arch) != 0)
            return -1;
        spec->cshuffle_m_chunks = idx == 100 ? 4 : 2;
        spec->epi_lds_barriers = idx == 99;
        return 0;
    case 104:
    case 105:
    case 106:
    case 107:
        if(make_cfg_3d(idx == 104 ? 85 : idx == 106 ? 84 : 83, spec, arch) != 0)
            return -1;
        if(idx == 104 || idx == 106)
        {
            spec->xcd_remap = 0;
            spec->split_xcd_remap = 6;
        }
        spec->split_atomic_pairs = idx == 104;
        spec->split_det = idx == 106 ? 0 : 3;
        spec->cshuffle_m_chunks = idx == 105 ? 2 : 1;
        spec->split_tail = idx == 107;
        return 0;
    case 108:
    case 109:
    case 113:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->tile_n = 256;
        spec->tile_k = 32;
        spec->warp_n = 2;
        spec->split_k = 2;
        spec->uniform_k_decode = true;
        spec->reg_prefetch = 1;
        spec->lds_xor = true;
        spec->uk_tap_fast = true;
        spec->cshuffle_m_chunks = 4;
        spec->uk_nopad = true;
        spec->vmem_interleave = 5;
        spec->lds_kpack_read = true;
        spec->uk_chunk_group = 2;
        spec->rpf_pingpong = 5;
        spec->lds_xor_rowkey = true;
        spec->split_atomic_pairs = true;
        spec->pp_split_fetch = 10;
        spec->fb_skip_empty = true;
        spec->split_hybrid = idx == 108 ? 16 : idx == 109 ? 8 : 0;
        spec->split_det = idx == 108 ? 3 : idx == 109 ? 2 : 0;
        spec->split_streamk = idx == 113;
        return 0;
    case 110:
    case 111:
    case 112:
        if(make_cfg_3d(idx == 111 ? 83 : 84, spec, arch) != 0)
            return -1;
        spec->xcd_remap = 0;
        spec->split_streamk = idx != 111;
        spec->split_hybrid = idx == 111 ? 4 : 0;
        spec->split_det = idx == 111 ? 1 : idx == 112 ? 2 : 0;
        return 0;
    case 114:
    case 115:
    case 116:
    case 117:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->uniform_k_decode = true;
        spec->reg_prefetch = 1;
        spec->xcd_remap = 6;
        spec->lds_xor = true;
        spec->uk_xhalo = idx == 115 ? 4 : 8;
        spec->rpf_setprio = idx == 115 ? 1 : 2;
        spec->lds_xor_rowkey = true;
        spec->xh_wait_smem = true;
        spec->epi_quad_xpose = idx == 117 ? 3 : 4;
        spec->xh_stride_m = true;
        spec->fxh_dma = idx == 115 ? 2016 : 1036;
        spec->lds_kpack_read = true;
        spec->no_agpr = idx == 115;
        spec->m_band = idx == 115 ? 32 : 0;
        spec->uk_tap_fast = idx == 116;
        return 0;
    case 119:
    case 120:
        if(make_cfg_3d(116, spec, arch) != 0)
            return -1;
        spec->xh_yring = idx == 119 ? 14 : 2;
        return 0;
    case 118:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->xh_stride_m = true;
        return 0;
    case 121:
    case 122:
    case 123:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->reg_prefetch = 1;
        spec->uniform_k_decode = idx == 122;
        spec->rpf_lds_barrier = idx != 122;
        spec->rpf_fetch_late = idx != 121;
        spec->sched_strategy = idx == 123 ? 2 : 0;
        return 0;
    case 124:
    case 125:
    case 126:
        if(make_cfg_3d_base(56, spec, arch) != 0)
            return -1;
        spec->lds_ahead = true;
        if(idx == 124)
        {
            spec->pipeline = "compv4";
            spec->uniform_k_decode = true;
            spec->reg_prefetch = 1;
            spec->xcd_remap = 6;
            spec->lds_xor = true;
            spec->uk_tap_fast = true;
            spec->lds_kpack_read = true;
            spec->defer_mfma = 3;
            spec->vmem_interleave = 4;
            return 0;
        }
        spec->pipeline = "compv3";
        spec->reg_prefetch = idx == 125 ? 1 : 2;
        spec->defer_mfma = idx == 125 ? 2 : 0;
        spec->defer_mfma_per_write = idx == 125 ? 3 : 0;
        return 0;
    case 154:
    case 157:
        /* 57 + epi_quad_xpose=1 (the pointwise D address) / + split_k=2:
         * rejected (pointwise atomic split) */
        if(make_cfg_3d_base(57, spec, arch) != 0)
            return -1;
        if(idx == 154)
            spec->epi_quad_xpose = 1;
        else
            spec->split_k = 2;
        return 0;
    case 155:
    case 156:
        /* 114 with warp_m=1 / tile_n=128: the x-halo B DMA list without the
         * 4-wave form (155: a 65-segment wave range) */
        if(make_cfg_3d(114, spec, arch) != 0)
            return -1;
        if(idx == 155)
            spec->warp_m = 1;
        else
            spec->tile_n = 128;
        return 0;
    case 158:
        /* 111 with split_det=0 + split_zero_first: rejected (split_hybrid
         * runs the stream-K loop) */
        if(make_cfg_3d(111, spec, arch) != 0)
            return -1;
        spec->split_det = 0;
        spec->split_zero_first = true;
        return 0;
    case 159:
        /* 94 without xcd_remap + split_xcd_remap=6: rejected (the split_det 1
         * owner dispatched before its slices) */
        if(make_cfg_3d(94, spec, arch) != 0)
            return -1;
        spec->xcd_remap = 0;
        spec->split_xcd_remap = 6;
        return 0;
    case 152:
        /* 55 + split_k=2, split_atomic: rejected (a 3-D split is atomic already) */
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->split_k = 2;
        spec->split_atomic = true;
        return 0;
    case 148:
    case 149:
    case 150:
        /* 115 / 119 / 114 + xh_pad (the padded-input x-halo DMA loop) */
        if(make_cfg_3d(idx == 148 ? 115 : idx == 149 ? 119 : 114, spec, arch) != 0)
            return -1;
        spec->xh_pad = true;
        return 0;
    case 146:
    case 147:
        /* 55 / 54 + split_addr_k_decode */
        if(make_cfg_3d_base(idx == 146 ? 55 : 54, spec, arch) != 0)
            return -1;
        spec->split_addr_k_decode = true;
        return 0;
    case 144:
    case 145:
        /* 84 / 87 + pp_end_guard */
        if(make_cfg_3d(idx == 144 ? 84 : 87, spec, arch) != 0)
            return -1;
        spec->pp_end_guard = true;
        return 0;
    case 142:
    case 143:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->split_k = 2;
        spec->split_tail = true;
        spec->split_tail_compact = true;
        spec->split_zero_first = idx == 143;
        return 0;
    case 138:
    case 139:
    case 140:
    case 141:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->split_k = 2;
        spec->split_flag_store = idx == 138 || idx == 141;
        spec->split_zero_first = idx == 139 || idx == 140;
        spec->split_tail = idx == 140;
        if(idx == 141)
        {
            spec->reg_prefetch = 1;
            spec->split_atomic_pairs = true;
        }
        return 0;
    case 136:
    case 137:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->epi_store_fast = true;
        if(idx == 137)
        {
            spec->reg_prefetch = 1;
            spec->split_k = 2;
            spec->split_atomic_pairs = true;
        }
        return 0;
    case 133:
    case 134:
    case 135:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->split_k = 2;
        spec->split_atomic_agent = idx != 135;
        spec->split_atomic_pairs = idx != 133;
        spec->split_atomic_fast = idx == 135;
        return 0;
    case 131:
    case 132:
        if(make_cfg_3d(130, spec, arch) != 0)
            return -1;
        spec->epi_quad_xpose = idx == 131 ? 4 : 3;
        spec->xh_stride_m = true;
        if(idx == 131)
        {
            spec->defer_mfma = 2;
            spec->vmem_interleave = 2;
        }
        else
        {
            spec->uk_xhalo = 4;
            spec->uk_tap_fast = true;
            spec->uk_chunk_group = 2;
            spec->lds_ahead = true;
        }
        return 0;
    case 128:
    case 129:
    case 130:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->uniform_k_decode = true;
        spec->reg_prefetch = 1;
        spec->xcd_remap = 6;
        spec->lds_xor = true;
        spec->uk_xhalo = idx == 129 ? 4 : 8;
        spec->rpf_setprio = idx == 129 ? 0 : 2;
        spec->lds_xor_rowkey = true;
        spec->xh_wait_smem = true;
        spec->epi_quad_xpose = idx == 130 ? 0 : 4;
        spec->lds_kpack_read = true;
        if(idx == 128)
        {
            spec->defer_mfma = 2;
            spec->vmem_interleave = 2;
            spec->no_agpr = true;
            spec->m_band = 32;
        }
        if(idx == 129)
        {
            spec->uk_tap_fast = true;
            spec->uk_chunk_group = 2;
            spec->lds_ahead = true;
            spec->defer_mfma = 2;
            spec->vmem_interleave = 2;
        }
        return 0;
    case 127:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->reg_prefetch = 1;
        spec->defer_mfma = 1;
        spec->rpf_setprio = 2;
        return 0;
    case 102:
        if(make_cfg_3d_base(55, spec, arch) != 0)
            return -1;
        spec->reg_prefetch = 1;
        spec->cshuffle_m_chunks = 2;
        spec->epi_lds_barriers = true;
        return 0;
    case 103:
        if(make_cfg_3d_base(54, spec, arch) != 0)
            return -1;
        spec->cshuffle_m_chunks = 2;
        return 0;
    case 98:
        if(make_cfg_3d_base(54, spec, arch) != 0)
            return -1;
        spec->split_k = 2;
        spec->split_det = 2;
        return 0;
    case 90:
        if(make_cfg_3d_base(54, spec, arch) != 0)
            return -1;
        spec->pipeline = "compv3";
        spec->reg_prefetch = 1;
        spec->vmem_interleave = 2;
        spec->rpf_setprio = 1;
        return 0;
    case 80:
        if(make_cfg_3d_base(56, spec, arch) != 0)
            return -1;
        spec->uniform_k_decode = true;
        spec->reg_prefetch = 1;
        spec->lds_kpack_read = true;
        return 0;
    case 81:
        if(make_cfg_3d_base(57, spec, arch) != 0)
            return -1;
        spec->uniform_k_decode = true;
        return 0;
    case 72:
        if(make_cfg_3d_base(54, spec, arch) != 0)
            return -1;
        spec->pipeline = "compv3";
        spec->reg_prefetch = 2;
        spec->lds_kpack_read = true;
        return 0;
    default:
        return make_cfg_3d_base(idx, spec, arch);
    }
}

static int make_cfg_3d_base(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    *spec = rocke_implicit_gemm_conv_spec_default();
    *arch = "gfx942";
    switch(idx)
    {
    case 54:
        spec->problem = problem_3d(1, 3, 1);
        set_dtype(spec, "fp16");
        set_t256(spec);
        return 0;
    case 55:
        spec->problem = problem_3d(2, 3, 1);
        set_dtype(spec, "bf16");
        set_t256(spec);
        return 0;
    case 56:
        spec->problem = problem_3d(1, 3, 2);
        set_dtype(spec, "bf16");
        spec->tile_m = 128;
        spec->tile_n = 128;
        spec->tile_k = 32;
        spec->warp_m = 2;
        spec->warp_n = 2;
        spec->warp_tile_m = 32;
        spec->warp_tile_n = 32;
        spec->warp_tile_k = 8;
        spec->pipeline = "mem";
        spec->epilogue = "default";
        return 0;
    case 57:
        spec->problem = problem_3d(2, 1, 1);
        set_dtype(spec, "bf16");
        set_t256(spec);
        spec->tile_m = 128;
        spec->warp_m = 2;
        spec->warp_n = 2;
        return 0;
    case 151:
        /* 55 on the 2-D 16x16 problem + split_k=2, split_atomic: the wave64
         * MFMA atomic split-K on a 2-D problem */
        spec->problem = rocke_conv_problem_make(1, 16, 16, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1);
        spec->problem.groups = 2;
        set_dtype(spec, "bf16");
        set_t256(spec);
        spec->split_k = 2;
        spec->split_atomic = true;
        return 0;
    case 153:
        /* 151 without split_atomic (the two-stage workspace split) +
         * uniform_k_decode: rejected (an atomic-split K loop) */
        if(make_cfg_3d_base(151, spec, arch) != 0)
            return -1;
        spec->split_atomic = false;
        spec->uniform_k_decode = true;
        return 0;
    default:
        return -1;
    }
}

/* The default epilogue stores one element per lane, so the validator rejects
 * it with the vec_c the spec would auto-derive from kpg (8 here). Configs that
 * leave vector_size_c unset get vector_size_c=1 -- otherwise they do not build
 * and the gate only compares two rejections. Mirrors _spec() in
 * conv_implicit_gemm_emit.py. */
static int make_cfg(int idx, rocke_implicit_gemm_conv_spec_t* spec, const char** arch)
{
    if(idx >= 40 && idx <= 53)
    {
        if(make_cfg_split_k(idx, spec, arch) != 0)
            return -1;
    }
    else if(idx >= 54 && idx <= 65)
    {
        if(make_cfg_tf32(idx, spec, arch) != 0)
            return -1;
    }
    else if(idx >= 66 && idx <= 73)
    {
        if(make_cfg_split_k_mfma(idx, spec, arch) != 0)
            return -1;
    }
    else if(idx >= 74 && idx <= 81)
    {
        if(make_cfg_mfma_gate(idx, spec, arch) != 0)
            return -1;
    }
    else if(idx >= 82 && idx <= 85)
    {
        if(make_cfg_tf32_split_k(idx, spec, arch) != 0)
            return -1;
    }
    else if(idx >= 86 && idx <= 97)
    {
        if(make_cfg_pgr(idx, spec, arch) != 0)
            return -1;
    }
    else if(idx >= 98 && idx <= 108)
    {
        if(make_cfg_patch_dtl(idx, spec, arch) != 0)
            return -1;
    }
    else if(idx == 109)
    {
        if(make_cfg_patch(spec, arch) != 0)
            return -1;
    }
    else if(idx >= 110 && idx <= 120)
    {
        if(make_cfg_out_nchw(idx, spec, arch) != 0)
            return -1;
    }
    else if(idx >= 54 + GFX942_3D_OFFSET)
    {
        if(make_cfg_3d(idx - GFX942_3D_OFFSET, spec, arch) != 0)
            return -1;
    }
    else if(make_cfg_raw(idx, spec, arch) != 0)
        return -1;
    if(spec->epilogue != NULL && strcmp(spec->epilogue, "default") == 0 && !spec->has_vector_size_c)
    {
        spec->has_vector_size_c = true;
        spec->vector_size_c = 1;
    }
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

    rocke_implicit_gemm_conv_spec_t spec;
    const char* arch = "gfx950";
    if(make_cfg(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_implicit_gemm_conv_new(&b, &spec, arch, NULL);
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
