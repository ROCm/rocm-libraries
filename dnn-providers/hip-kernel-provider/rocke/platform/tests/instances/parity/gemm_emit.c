/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/gemm_emit.c -- C-side emitter for the universal-GEMM parity
 * harness. Selects one of 7 sampled (spec,knobs) configs by argv[1] (the
 * config index 0..6), builds rocke_gemm_universal_spec_t identically to the
 * Python emitter gemm_emit.py, lowers via rocke_gemm_universal_lower_to_llvm
 * (arch gfx950, flavor AUTO) and prints the .ll to stdout so the two outputs
 * can be byte-compared.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_gemm_universal.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill `spec` for config index `idx`. Returns 0 on success, -1 if unknown. */
static int make_spec(int idx, rocke_gemm_universal_spec_t* spec)
{
    *spec = rocke_gemm_universal_spec_default();

    switch(idx)
    {
    case 0: /* test1 */
        spec->name = "test1";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 128,
                                              .tile_n = 128,
                                              .tile_k = 32,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv3";
        spec->trait.epilogue = "default";
        spec->data.dtype_a = "fp16";
        spec->data.dtype_b = "fp16";
        spec->data.dtype_c = "fp16";
        spec->data.dtype_acc = "fp32";
        spec->wave_size = 64;
        spec->block_size = 256;
        spec->batched = false;
        break;
    case 1: /* test2 */
        spec->name = "test2";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 256,
                                              .tile_n = 256,
                                              .tile_k = 64,
                                              .warp_m = 4,
                                              .warp_n = 4,
                                              .warp_k = 1,
                                              .warp_tile_m = 32,
                                              .warp_tile_n = 32,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv4";
        spec->trait.epilogue = "cshuffle";
        spec->data.dtype_a = "fp16";
        spec->wave_size = 64;
        spec->block_size = 1024;
        spec->batched = false;
        break;
    case 2: /* test3 */
        spec->name = "test3";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 256,
                                              .tile_n = 128,
                                              .tile_k = 32,
                                              .warp_m = 2,
                                              .warp_n = 4,
                                              .warp_k = 1,
                                              .warp_tile_m = 32,
                                              .warp_tile_n = 32,
                                              .warp_tile_k = 8};
        spec->trait.pipeline = "compv4";
        spec->trait.epilogue = "default";
        spec->data.dtype_a = "bf16";
        spec->data.dtype_b = "bf16";
        spec->data.dtype_c = "bf16";
        spec->wave_size = 64;
        spec->block_size = 512;
        spec->batched = false;
        break;
    case 3: /* test4 */
        spec->name = "test4";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 128,
                                              .tile_n = 256,
                                              .tile_k = 64,
                                              .warp_m = 4,
                                              .warp_n = 1,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 32};
        spec->trait.pipeline = "mem";
        spec->trait.epilogue = "default";
        spec->data.dtype_a = "fp16";
        spec->wave_size = 64;
        spec->block_size = 256;
        spec->batched = false;
        break;
    case 4: /* test5 */
        spec->name = "test5";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 64,
                                              .tile_n = 64,
                                              .tile_k = 64,
                                              .warp_m = 1,
                                              .warp_n = 1,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv3";
        spec->trait.epilogue = "cshuffle";
        spec->trait.chiplet_swizzle = true;
        spec->data.dtype_a = "fp16";
        spec->wave_size = 64;
        spec->block_size = 64;
        spec->batched = false;
        break;
    case 5: /* test6 */
        spec->name = "test6";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 256,
                                              .tile_n = 256,
                                              .tile_k = 128,
                                              .warp_m = 4,
                                              .warp_n = 4,
                                              .warp_k = 1,
                                              .warp_tile_m = 32,
                                              .warp_tile_n = 32,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv4";
        spec->trait.epilogue = "default";
        spec->trait.direct_to_lds = true;
        spec->data.dtype_a = "fp16";
        spec->wave_size = 64;
        spec->block_size = 1024;
        spec->batched = true;
        break;
    case 6: /* test7 */
        spec->name = "test7";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 192,
                                              .tile_n = 192,
                                              .tile_k = 32,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 32,
                                              .warp_tile_n = 32,
                                              .warp_tile_k = 32};
        spec->trait.pipeline = "compv4";
        spec->trait.epilogue = "cshuffle";
        spec->trait.lds_swizzle = true;
        spec->data.dtype_a = "fp16";
        spec->wave_size = 64;
        spec->block_size = 256;
        spec->batched = false;
        break;
    case 7: /* test8 -- split-K regression: split_k=1, byte-identical to idx 0 */
        spec->name = "test8";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 128,
                                              .tile_n = 128,
                                              .tile_k = 32,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv3";
        spec->trait.epilogue = "default";
        spec->trait.split_k = 1;
        spec->data.dtype_a = "fp16";
        spec->data.dtype_b = "fp16";
        spec->data.dtype_c = "fp16";
        spec->data.dtype_acc = "fp32";
        spec->wave_size = 64;
        spec->block_size = 256;
        spec->batched = false;
        break;
    case 8: /* test9 -- split-K active: split_k=8, decode shape, atomic-add */
        spec->name = "test9";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 16,
                                              .tile_n = 64,
                                              .tile_k = 64,
                                              .warp_m = 1,
                                              .warp_n = 4,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv4";
        spec->trait.epilogue = "default";
        spec->trait.split_k = 8;
        spec->data.dtype_a = "bf16";
        spec->data.dtype_b = "bf16";
        spec->data.dtype_c = "bf16";
        spec->wave_size = 64;
        spec->block_size = 256;
        spec->batched = false;
        break;
    case 9: /* test1 shape, lowered for gfx942 (CDNA coverage of common GEMM) */
        spec->name = "test1_gfx942";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 128,
                                              .tile_n = 128,
                                              .tile_k = 32,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv3";
        spec->trait.epilogue = "default";
        spec->data.dtype_a = "fp16";
        spec->data.dtype_b = "fp16";
        spec->data.dtype_c = "fp16";
        spec->data.dtype_acc = "fp32";
        spec->wave_size = 64;
        spec->block_size = 256;
        spec->batched = false;
        break;
    case 10: /* test_noalc: cshuffle with cshuffle_no_alias=True (idx 1 shape) */
        spec->name = "test_noalc";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 256,
                                              .tile_n = 256,
                                              .tile_k = 64,
                                              .warp_m = 4,
                                              .warp_n = 4,
                                              .warp_k = 1,
                                              .warp_tile_m = 32,
                                              .warp_tile_n = 32,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv4";
        spec->trait.epilogue = "cshuffle";
        spec->trait.cshuffle_no_alias = true;
        spec->data.dtype_a = "fp16";
        spec->wave_size = 64;
        spec->block_size = 1024;
        spec->batched = false;
        break;
    case 11: /* test_f64: fp64 compv4 / default / pad_m,n,k on gfx942 */
        spec->name = "test_f64";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 64,
                                              .tile_n = 64,
                                              .tile_k = 16,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 4};
        spec->trait.pipeline = "compv4";
        spec->trait.epilogue = "default";
        spec->trait.pad_m = true;
        spec->trait.pad_n = true;
        spec->trait.pad_k = true;
        spec->data.dtype_a = "fp64";
        spec->data.dtype_b = "fp64";
        spec->data.dtype_c = "fp64";
        spec->data.dtype_acc = "fp64";
        spec->wave_size = 64;
        spec->block_size = 256;
        spec->batched = false;
        break;
    case 12: /* test_f64_cshuffle: fp64 single-wave compv3 / cshuffle on gfx942 */
        spec->name = "test_f64_cshuffle";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 16,
                                              .tile_n = 16,
                                              .tile_k = 4,
                                              .warp_m = 1,
                                              .warp_n = 1,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 4};
        spec->trait.pipeline = "compv3";
        spec->trait.epilogue = "cshuffle";
        spec->data.dtype_a = "fp64";
        spec->data.dtype_b = "fp64";
        spec->data.dtype_c = "fp64";
        spec->data.dtype_acc = "fp64";
        spec->wave_size = 64;
        spec->block_size = 64;
        spec->batched = false;
        break;
    case 13: /* test_fp8_gfx1250: fp8e4m3 A/B -> bf16 C on the 16x16x64 WMMA atom */
        spec->name = "test_fp8_gfx1250";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 64,
                                              .tile_n = 64,
                                              .tile_k = 64,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 64};
        spec->trait.pipeline = "mem";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "default";
        spec->trait.pad_m = true;
        spec->trait.pad_n = true;
        spec->trait.pad_k = true;
        spec->data.dtype_a = "fp8e4m3";
        spec->data.dtype_b = "fp8e4m3";
        spec->data.dtype_c = "bf16";
        spec->data.dtype_acc = "fp32";
        spec->data.layout = "RCR";
        spec->wave_size = 32;
        spec->block_size = 128;
        spec->batched = false;
        break;
    case 14: /* config 13 with the A/B load width pinned to the old 2-byte ladder */
        spec->name = "test_fp8_gfx1250_abeb2";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 64,
                                              .tile_n = 64,
                                              .tile_k = 64,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 64};
        spec->trait.pipeline = "mem";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "default";
        spec->trait.pad_m = false;
        spec->trait.pad_n = false;
        spec->trait.pad_k = false;
        spec->trait.ab_load_elem_bytes_set = true;
        spec->trait.ab_load_elem_bytes = 2;
        spec->data.dtype_a = "fp8e4m3";
        spec->data.dtype_b = "fp8e4m3";
        spec->data.dtype_c = "bf16";
        spec->data.dtype_acc = "fp32";
        spec->data.layout = "RCR";
        spec->wave_size = 32;
        spec->block_size = 128;
        spec->batched = false;
        break;
    case 15: /* config 13 with an lds_k_pad the 16-element LDS vector does not divide */
        spec->name = "test_fp8_gfx1250_ldspad";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 64,
                                              .tile_n = 64,
                                              .tile_k = 64,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 64};
        spec->trait.pipeline = "mem";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "default";
        spec->trait.pad_m = true;
        spec->trait.pad_n = true;
        spec->trait.pad_k = true;
        spec->trait.lds_k_pad = 56;
        spec->data.dtype_a = "fp8e4m3";
        spec->data.dtype_b = "fp8e4m3";
        spec->data.dtype_c = "bf16";
        spec->data.dtype_acc = "fp32";
        spec->data.layout = "RCR";
        spec->wave_size = 32;
        spec->block_size = 128;
        spec->batched = false;
        break;
    /* gfx1250 TDM load path, one config per K-loop shape (configs 16-19).
     * Appended last so inserting earlier does not renumber existing configs.
     * Mirrors gemm_emit.py _TDM_CONFIGS. */
    case 16: /* depth 1: single-buffer loop, multi-wave */
    case 17: /* depth 2: ping-pong, multi-wave */
    case 18: /* depth 3: modular ring, multi-wave */
    case 19: /* depth 4: modular ring, single wave, unpadded */
    {
        static const int depths[] = {1, 2, 3, 4};
        static const char* names[]
            = {"test_tdm_d1", "test_tdm_d2", "test_tdm_d3_ring", "test_tdm_d4_ring_1wave"};
        static const int pads[] = {8, 8, 8, 0};
        int i = idx - 16;
        bool single_wave = (i == 3);
        spec->name = names[i];
        if(single_wave)
        {
            spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 64,
                                                  .tile_n = 64,
                                                  .tile_k = 64,
                                                  .warp_m = 1,
                                                  .warp_n = 1,
                                                  .warp_k = 1,
                                                  .warp_tile_m = 16,
                                                  .warp_tile_n = 16,
                                                  .warp_tile_k = 32};
        }
        else
        {
            spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 128,
                                                  .tile_n = 128,
                                                  .tile_k = 32,
                                                  .warp_m = 2,
                                                  .warp_n = 2,
                                                  .warp_k = 1,
                                                  .warp_tile_m = 16,
                                                  .warp_tile_n = 16,
                                                  .warp_tile_k = 32};
        }
        spec->trait.pipeline = "mem";
        spec->trait.epilogue = "default";
        spec->trait.tdm = true;
        spec->trait.tdm_depth = depths[i];
        spec->trait.lds_k_pad = pads[i];
        spec->data.dtype_a = "bf16";
        spec->data.dtype_b = "bf16";
        spec->data.dtype_c = "bf16";
        spec->data.dtype_acc = "fp32";
        spec->wave_size = 32;
        spec->block_size = single_wave ? 32 : 128;
        spec->batched = false;
        break;
    }
    case 20: /* fp8 A/B -> bf16 C, unpadded: C staging dtype + the wide store */
    case 21: /* bf16 throughout, padded: the guarded per-element store branch */
    {
        /* gfx1250 WMMA cshuffle. Every other cshuffle config here is MFMA,
         * and the WMMA path rejected the epilogue until it was ported, so
         * these are the only two that reach the staging scatter on wave32.
         * The pair splits what can regress independently: 18 has A/B and C
         * at different widths (so it pins the staging tile to the C dtype)
         * and is unpadded (so step 4 emits the wide store the epilogue
         * exists for); 19 agrees on dtype and pads, which is the other
         * branch of step 4. */
        bool is_fp8 = (idx == 20);
        int warp_tile_k = is_fp8 ? 64 : 32;
        spec->name = is_fp8 ? "test_cshuffle_wmma_fp8" : "test_cshuffle_wmma_bf16_pad";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 64,
                                              .tile_n = 64,
                                              .tile_k = warp_tile_k,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = warp_tile_k};
        spec->trait.pipeline = "mem";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "cshuffle";
        spec->trait.pad_m = !is_fp8;
        spec->trait.pad_n = !is_fp8;
        spec->trait.pad_k = true;
        spec->data.dtype_a = is_fp8 ? "fp8e4m3" : "bf16";
        spec->data.dtype_b = is_fp8 ? "fp8e4m3" : "bf16";
        spec->data.dtype_c = "bf16";
        spec->data.dtype_acc = "fp32";
        spec->data.layout = "RCR";
        spec->wave_size = 32;
        spec->block_size = 128;
        spec->batched = false;
        break;
    }
    case 22: /* the geometry the old AB + C LDS budget wrongly rejected */
        /* A 256x256 C staging tile is 128 KiB; charged on top of a depth-2 TDM
         * ring's A/B it overflowed the gfx1250 cap, so this geometry -- the
         * champion of the fp8 square sweep -- was never admitted with cshuffle.
         * The packer aliases C onto the A/B pool, so real usage is max(AB, C)
         * and it fits. Here to keep the gate honest about that. */
        spec->name = "test_cshuffle_wmma_aliased_lds";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 256,
                                              .tile_n = 256,
                                              .tile_k = 256,
                                              .warp_m = 4,
                                              .warp_n = 8,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 64};
        spec->trait.pipeline = "mem";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "cshuffle";
        spec->trait.tdm = true;
        spec->trait.tdm_depth = 2;
        spec->trait.lds_k_pad = 48;
        spec->data.dtype_a = "fp8e4m3";
        spec->data.dtype_b = "fp8e4m3";
        spec->data.dtype_c = "bf16";
        spec->data.dtype_acc = "fp32";
        spec->data.layout = "RCR";
        spec->wave_size = 32;
        spec->block_size = 1024;
        spec->batched = false;
        break;
    case 23: /* the 16x16x128 fp8 atom (the dedicated fp8 x fp8 instruction) */
        /* The only non-TDM config on the wide 8-bit atom; the name predates
         * the dedicated instruction, when the atom was the f8f6f4 opcode with
         * FP8 formats. Its operand carrier is <16 x i32> rather than
         * <8 x i32>, so neither the K=64 configs above nor the scaled
         * 16x16x128 atoms (a different opcode and a different arity) would
         * catch a drift in this call shape. tile_k is two atom steps so the K
         * loop is emitted, not peeled to one. */
        spec->name = "test_wmma_f8f6f4_k128";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 128,
                                              .tile_n = 128,
                                              .tile_k = 256,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 128};
        spec->trait.pipeline = "mem";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "cshuffle";
        spec->trait.tdm = true;
        spec->trait.tdm_depth = 2;
        spec->trait.lds_k_pad = 48;
        spec->data.dtype_a = "fp8e4m3";
        spec->data.dtype_b = "fp8e4m3";
        spec->data.dtype_c = "bf16";
        spec->data.dtype_acc = "fp32";
        spec->data.layout = "RCR";
        spec->wave_size = 32;
        spec->block_size = 128;
        spec->batched = false;
        break;
    case 24: /* TDM sync traits on config 23's geometry */
    case 25:
    case 26:
    case 27:
    case 28:
    case 32: /* config 28 batched: the TDM fills take the batch offset in i64 */
    {
        /* idx -> (name, tdm_depth, split_barrier, tdm_alternate_issuers,
         * tdm_early_refill); mirrors _TDM_SYNC_CONFIGS in gemm_emit.py. */
        static const struct
        {
            const char* name;
            int depth;
            bool split;
            bool alt;
            bool early;
        } sync_cfgs[] = {
            {"test_tdm_split_barrier_d2", 2, true, false, false},
            {"test_tdm_split_barrier_d3_ring", 3, true, false, false},
            {"test_tdm_alternate_issuers", 2, false, true, false},
            {"test_tdm_split_alternate", 2, true, true, false},
            {"test_tdm_early_refill", 2, true, true, true},
        };
        bool batched = idx == 32;
        int c = batched ? 28 - 24 : idx - 24;
        spec->name = batched ? "test_tdm_early_refill_batched" : sync_cfgs[c].name;
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 128,
                                              .tile_n = 128,
                                              .tile_k = 256,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 128};
        spec->trait.pipeline = "mem";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "cshuffle";
        spec->trait.tdm = true;
        spec->trait.tdm_depth = sync_cfgs[c].depth;
        spec->trait.lds_k_pad = 48;
        spec->trait.split_barrier = sync_cfgs[c].split;
        spec->trait.tdm_alternate_issuers = sync_cfgs[c].alt;
        spec->trait.tdm_early_refill = sync_cfgs[c].early;
        spec->data.dtype_a = "fp8e4m3";
        spec->data.dtype_b = "fp8e4m3";
        spec->data.dtype_c = "bf16";
        spec->data.dtype_acc = "fp32";
        spec->data.layout = "RCR";
        spec->wave_size = 32;
        spec->block_size = 128;
        spec->batched = batched;
        break;
    }
    case 29: /* the only bf8 config: bf8 x bf8 K=64 atom, TDM ping-pong */
        spec->name = "test_wmma_bf8_k64";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 128,
                                              .tile_n = 128,
                                              .tile_k = 128,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 64};
        spec->trait.pipeline = "mem";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "cshuffle";
        spec->trait.tdm = true;
        spec->trait.tdm_depth = 2;
        spec->trait.lds_k_pad = 16;
        spec->data.dtype_a = "bf8e5m2";
        spec->data.dtype_b = "bf8e5m2";
        spec->data.dtype_c = "bf16";
        spec->data.dtype_acc = "fp32";
        spec->data.layout = "RCR";
        spec->wave_size = 32;
        spec->block_size = 128;
        spec->batched = false;
        break;
    case 30: /* config 13 with an fp16 C */
        spec->name = "test_fp8_gfx1250_c_fp16";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 64,
                                              .tile_n = 64,
                                              .tile_k = 64,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 64};
        spec->trait.pipeline = "mem";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "default";
        spec->trait.pad_m = true;
        spec->trait.pad_n = true;
        spec->trait.pad_k = true;
        spec->data.dtype_a = "fp8e4m3";
        spec->data.dtype_b = "fp8e4m3";
        spec->data.dtype_c = "fp16";
        spec->data.dtype_acc = "fp32";
        spec->data.layout = "RCR";
        spec->wave_size = 32;
        spec->block_size = 128;
        spec->batched = false;
        break;
    case 31: /* fp8 A/B on gfx950: only the gfx1250-only dtype gate rejects it */
        spec->name = "test_fp8_gfx950_rejected";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 128,
                                              .tile_n = 128,
                                              .tile_k = 128,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 32,
                                              .warp_tile_n = 32,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "mem";
        spec->trait.epilogue = "default";
        spec->data.dtype_a = "fp8e4m3";
        spec->data.dtype_b = "fp8e4m3";
        spec->data.dtype_c = "bf16";
        spec->data.dtype_acc = "fp32";
        spec->data.layout = "RCR";
        spec->wave_size = 64;
        spec->block_size = 256;
        spec->batched = false;
        break;
    case 33: /* gfx1201 compv4: double-buffered WMMA K loop, 128x128x32 2x2 waves */
    case 34: /* config 33's loop with lds_swizzle, 128x64x32 2x1 waves */
    case 35: /* swizzled 33 with the LDS stores after the WMMAs */
    case 36: /* swizzled 33 with the GROUP_M raster (group_m = 4) */
    case 37: /* swizzled 34 with all K-loop traits, a K stagger 3 x 2 tiles */
    {
        /* mirrors _GFX1201_COMPV4_CONFIGS in gemm_emit.py */
        static const struct
        {
            const char* name;
            int tn, wn;
            bool swz, lsam;
            int group_m, k_stagger, k_stagger_step;
        } cfgs[] = {
            {"test_gfx1201_compv4", 128, 2, false, false, 0, 0, 1},
            {"test_gfx1201_compv4_swizzle", 64, 1, true, false, 0, 0, 1},
            {"test_gfx1201_compv4_lsam", 128, 2, true, true, 0, 0, 1},
            {"test_gfx1201_compv4_group_m", 128, 2, true, false, 4, 0, 1},
            {"test_gfx1201_compv4_kloop_traits", 64, 1, true, true, 8, 3, 2},
        };
        const int i = idx - 33;
        spec->name = cfgs[i].name;
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 128,
                                              .tile_n = cfgs[i].tn,
                                              .tile_k = 32,
                                              .warp_m = 2,
                                              .warp_n = cfgs[i].wn,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv4";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "default";
        spec->trait.lds_swizzle = cfgs[i].swz;
        spec->trait.lds_store_after_mma = cfgs[i].lsam;
        spec->trait.group_m = cfgs[i].group_m;
        spec->trait.k_stagger = cfgs[i].k_stagger;
        spec->trait.k_stagger_step = cfgs[i].k_stagger_step;
        spec->data.dtype_a = "fp16";
        spec->wave_size = 32;
        spec->block_size = 32 * 2 * cfgs[i].wn;
        spec->batched = false;
        break;
    }
    case 38: /* one-workgroup LDS double buffer, 128x128x64 */
    case 39: /* one-workgroup LDS double buffer, 256x128x32 */
    case 40: /* one-workgroup LDS double buffer, 128x256x32 */
    {
        static const struct
        {
            const char* name;
            int tm, tn, tk, wm, wn;
        } cfgs[] = {
            {"test_gfx1201_compv4_db1wg_128x128x64", 128, 128, 64, 2, 4},
            {"test_gfx1201_compv4_db1wg_256x128x32", 256, 128, 32, 4, 2},
            {"test_gfx1201_compv4_db1wg_128x256x32", 128, 256, 32, 2, 4},
        };
        const int i = idx - 38;
        spec->name = cfgs[i].name;
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = cfgs[i].tm,
                                              .tile_n = cfgs[i].tn,
                                              .tile_k = cfgs[i].tk,
                                              .warp_m = cfgs[i].wm,
                                              .warp_n = cfgs[i].wn,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv4";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "default";
        spec->trait.lds_swizzle = true;
        spec->trait.lds_db_allow_1wg = true;
        spec->trait.lds_store_after_mma = true;
        spec->trait.group_m = 4;
        spec->trait.k_stagger = 8;
        spec->trait.k_stagger_step = 4;
        spec->data.dtype_a = "fp16";
        spec->wave_size = 32;
        spec->block_size = 32 * cfgs[i].wm * cfgs[i].wn;
        spec->batched = false;
        break;
    }
    case 41: /* prepared reads, auto, 128x128x32 */
    case 42: /* prepared reads, auto, 64x64x64 */
    case 43: /* prepared reads, auto, one-workgroup 128x128x64 */
    case 44: /* prepared reads, global64 only, 128x128x32 */
    {
        /* mirrors _GFX1201_PREPARED_READ_CONFIGS in gemm_emit.py */
        static const struct
        {
            const char* name;
            int tm, tn, tk, wm, wn;
            bool one_wg;
            const char* addressing;
        } cfgs[] = {
            {"test_gfx1201_compv4_reads_128x128x32", 128, 128, 32, 2, 2, false, "auto"},
            {"test_gfx1201_compv4_reads_64x64x64", 64, 64, 64, 2, 2, false, "auto"},
            {"test_gfx1201_compv4_reads_128x128x64", 128, 128, 64, 2, 4, true, "auto"},
            {"test_gfx1201_compv4_reads_128x128x32", 128, 128, 32, 2, 2, false, "global64"},
        };
        const int i = idx - 41;
        spec->name = cfgs[i].name;
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = cfgs[i].tm,
                                              .tile_n = cfgs[i].tn,
                                              .tile_k = cfgs[i].tk,
                                              .warp_m = cfgs[i].wm,
                                              .warp_n = cfgs[i].wn,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv4";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "default";
        spec->trait.lds_swizzle = true;
        spec->trait.lds_db_allow_1wg = cfgs[i].one_wg;
        spec->trait.lds_store_after_mma = true;
        spec->trait.group_m = 4;
        spec->trait.k_stagger = 8;
        spec->trait.k_stagger_step = 4;
        spec->trait.global_addressing = cfgs[i].addressing;
        spec->data.dtype_a = "fp16";
        spec->wave_size = 32;
        spec->block_size = 32 * cfgs[i].wm * cfgs[i].wn;
        spec->batched = false;
        break;
    }
    case 45: /* direct_a 128x64x64, B fragments read one atom ahead */
    case 46: /* direct_a 128x96x64, no read-ahead */
    case 47: /* direct_a 64x64x64, GROUP_M 8, no stagger */
    case 48: /* direct_a 64x32x32 two waves, no swizzle, no raster */
    case 49: /* direct_a 128x64x64, BF16 A/B/C */
    case 50: /* direct_a 128x64x64, FP16 A/B, FP32 C */
    case 51: /* direct_a 128x96x64, BF16 A/B, FP32 C */
    case 52: /* direct_a 128x64x64, row strides, stagger step 1 */
    case 53: /* direct_a 16x16x128, one wave */
    case 54: /* direct_a 32x32x128, two waves, BF16, row strides */
    case 55: /* direct_a 128x96x64, FP32 C, row strides */
    case 56: /* direct_a 64x16x256, the narrowest B tile and longest K step */
    case 57: /* direct_a 64x32x128, GROUP_M 16, row strides */
    case 58: /* direct_a 128x48x64, BF16 */
    case 59: /* direct_a 192x48x64, 48 rows a wave */
    case 60: /* direct_a 128x128x32, FP32 C */
    case 61: /* direct_a 16x16x128, split-K 8 */
    case 62: /* direct_a 16x16x128, split-K 4, BF16, row strides */
    case 63: /* direct_a 32x32x128, split-K 4, FP32 C */
    case 64: /* direct_a 32x32x128, split-K 2 */
    case 65: /* direct_a 64x16x256, split-K 2, no swizzle, no stagger */
    case 66: /* direct_a 32x32x64 one wave, B in registers, split-K 4 */
    case 67: /* direct_a 32x32x64 one wave, split-K 2, BF16, FP32 C, row strides */
    case 68: /* direct_a 48x16x64 one wave, no swizzle, raster or stagger */
    case 69: /* direct_a 32x16x128 one wave, fragments do not fit: B in LDS */
    case 70: /* direct_a 48x48x32 one wave, split-K 4 */
    {
        /* mirrors _GFX1201_DIRECT_A_CONFIGS in gemm_emit.py */
        static const struct
        {
            int tm, tn, tk, wm;
            bool swizzle;
            int group_m, k_stagger, k_stagger_step;
            const char* ab;
            const char* c;
            bool row_strides;
        } cfgs[] = {
            {128, 64, 64, 4, true, 4, 8, 4, "fp16", "fp16", false},
            {128, 96, 64, 4, true, 4, 8, 4, "fp16", "fp16", false},
            {64, 64, 64, 4, true, 8, 0, 1, "fp16", "fp16", false},
            {64, 32, 32, 2, false, 0, 4, 1, "fp16", "fp16", false},
            {128, 64, 64, 4, true, 4, 8, 4, "bf16", "bf16", false},
            {128, 64, 64, 4, true, 4, 8, 4, "fp16", "fp32", false},
            {128, 96, 64, 4, true, 4, 8, 4, "bf16", "fp32", false},
            {128, 64, 64, 4, true, 4, 8, 1, "fp16", "fp16", true},
            {16, 16, 128, 1, true, 4, 8, 1, "fp16", "fp16", false},
            {32, 32, 128, 2, true, 4, 8, 1, "bf16", "bf16", true},
            {128, 96, 64, 4, true, 4, 8, 1, "fp16", "fp32", true},
            {64, 16, 256, 4, true, 8, 8, 1, "fp16", "fp16", false},
            {64, 32, 128, 4, true, 16, 8, 1, "fp16", "fp16", true},
            {128, 48, 64, 4, true, 8, 8, 1, "bf16", "bf16", false},
            {192, 48, 64, 4, true, 8, 8, 1, "fp16", "fp16", false},
            {128, 128, 32, 4, true, 4, 8, 1, "fp16", "fp32", false},
            {16, 16, 128, 1, true, 4, 8, 1, "fp16", "fp16", false},
            {16, 16, 128, 1, true, 4, 8, 1, "bf16", "bf16", true},
            {32, 32, 128, 2, true, 4, 8, 1, "fp16", "fp32", false},
            {32, 32, 128, 2, true, 4, 8, 1, "fp16", "fp16", false},
            {64, 16, 256, 4, false, 8, 0, 1, "fp16", "fp16", false},
            {32, 32, 64, 1, true, 4, 8, 1, "fp16", "fp16", false},
            {32, 32, 64, 1, true, 4, 8, 1, "bf16", "fp32", true},
            {48, 16, 64, 1, false, 0, 0, 1, "fp16", "fp16", false},
            {32, 16, 128, 1, true, 4, 8, 1, "fp16", "fp16", false},
            {48, 48, 32, 1, true, 4, 8, 1, "fp16", "fp16", false},
        };
        /* mirrors _GFX1201_DIRECT_A_SPLIT_K: groups of warp_m waves */
        static const int split_ks[] = {8, 4, 4, 2, 2, 4, 2, 1, 1, 4};
        static char name[64];
        const int i = idx - 45;
        const int split_k = idx >= 61 ? split_ks[idx - 61] : 1;
        snprintf(name,
                 sizeof(name),
                 "test_gfx1201_direct_a_%dx%dx%d",
                 cfgs[i].tm,
                 cfgs[i].tn,
                 cfgs[i].tk);
        spec->name = name;
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = cfgs[i].tm,
                                              .tile_n = cfgs[i].tn,
                                              .tile_k = cfgs[i].tk,
                                              .warp_m = cfgs[i].wm,
                                              .warp_n = 1,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "direct_a";
        spec->trait.scheduler = "intrawave";
        spec->trait.epilogue = "default";
        spec->trait.lds_swizzle = cfgs[i].swizzle;
        spec->trait.group_m = cfgs[i].group_m;
        spec->trait.k_stagger = cfgs[i].k_stagger;
        spec->trait.k_stagger_step = cfgs[i].k_stagger_step;
        spec->trait.row_strides = cfgs[i].row_strides;
        spec->trait.split_k = split_k;
        spec->data.dtype_a = cfgs[i].ab;
        spec->data.dtype_b = cfgs[i].ab;
        spec->data.dtype_c = cfgs[i].c;
        spec->wave_size = 32;
        spec->block_size = 32 * cfgs[i].wm * split_k;
        spec->batched = false;
        break;
    }
    default:
        return -1;
    }
    rocke_gemm_universal_spec_finalize(spec);
    return 0;
}

/* Configs 9, 11 and 12 exercise gfx942; configs 13-30 and 32 gfx1250; 33-70
 * gfx1201; the rest use the gfx950 baseline. */
static const char* arch_for(int idx)
{
    if(idx == 9 || idx == 11 || idx == 12)
    {
        return "gfx942";
    }
    if((idx >= 13 && idx <= 30) || idx == 32)
    {
        return "gfx1250";
    }
    if(idx >= 33 && idx <= 70)
    {
        return "gfx1201";
    }
    return "gfx950";
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <config_index 0..70>\n", argv[0]);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";
    const char* arch = arch_for(idx);

    rocke_gemm_universal_spec_t spec;
    if(make_spec(idx, &spec) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    if(strcmp(mode, "ll") == 0)
    {
        char* llvm_text = NULL;
        char err[ROCKE_ERR_MSG_CAP];
        err[0] = 0;
        rocke_status_t st = rocke_gemm_universal_lower_to_llvm(
            &spec, arch, ROCKE_LLVM_FLAVOR_AUTO, &llvm_text, err, sizeof err);
        if(st != ROCKE_OK || !llvm_text)
        {
            fprintf(stderr, "lower failed: status=%d err=%s\n", (int)st, err);
            return 1;
        }
        fputs(llvm_text, stdout);
        free(llvm_text);
        return 0;
    }

    /* ir / verify modes need the kernel object */
    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_universal_gemm_new(&b, &spec, arch);
    if(!kernel || !rocke_ir_builder_ok(&b))
    {
        fprintf(stderr, "build failed: %s\n", rocke_ir_builder_error(&b));
        rocke_ir_builder_free(&b);
        return 1;
    }

    int ret = 0;
    if(strcmp(mode, "ir") == 0)
    {
        char* t = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &t);
        if(st != ROCKE_OK || !t)
        {
            fprintf(stderr, "serialize failed: status=%d\n", (int)st);
            ret = 1;
        }
        else
        {
            fputs(t, stdout);
            free(t);
        }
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
        ret = 2;
    }
    rocke_ir_builder_free(&b);
    return ret;
}
