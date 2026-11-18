#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/gemm_emit.py -- Python reference emitter for the universal-GEMM
# parity harness. Selects one of 7 sampled (spec,knobs) configs by argv[1] (the
# config index 0..6), builds the UniversalGemmSpec, builds the kernel via
# build_universal_gemm and prints lower_kernel_to_llvm(arch='gfx950') to stdout
# so it can be byte-compared with the C emitter gemm_emit.c.
from rocke.instances.common.gemm_universal import (
    UniversalGemmSpec,
    TileSpec,
    TraitSpec,
    DataSpec,
    build_universal_gemm,
)
from _emit_common import run_emit


def _spec(idx: int) -> UniversalGemmSpec:
    if idx == 0:
        return UniversalGemmSpec(
            name="test1",
            tile=TileSpec(
                tile_m=128,
                tile_n=128,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_k=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
            ),
            trait=TraitSpec(pipeline="compv3", epilogue="default"),
            data=DataSpec(
                dtype_a="fp16", dtype_b="fp16", dtype_c="fp16", dtype_acc="fp32"
            ),
            wave_size=64,
            block_size=256,
            batched=False,
        )
    if idx == 1:
        return UniversalGemmSpec(
            name="test2",
            tile=TileSpec(
                tile_m=256,
                tile_n=256,
                tile_k=64,
                warp_m=4,
                warp_n=4,
                warp_k=1,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
            ),
            trait=TraitSpec(pipeline="compv4", epilogue="cshuffle"),
            data=DataSpec(dtype_a="fp16"),
            wave_size=64,
            block_size=1024,
            batched=False,
        )
    if idx == 2:
        return UniversalGemmSpec(
            name="test3",
            tile=TileSpec(
                tile_m=256,
                tile_n=128,
                tile_k=32,
                warp_m=2,
                warp_n=4,
                warp_k=1,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=8,
            ),
            trait=TraitSpec(pipeline="compv4", epilogue="default"),
            data=DataSpec(dtype_a="bf16", dtype_b="bf16", dtype_c="bf16"),
            wave_size=64,
            block_size=512,
            batched=False,
        )
    if idx == 3:
        return UniversalGemmSpec(
            name="test4",
            tile=TileSpec(
                tile_m=128,
                tile_n=256,
                tile_k=64,
                warp_m=4,
                warp_n=1,
                warp_k=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=32,
            ),
            trait=TraitSpec(pipeline="mem", epilogue="default"),
            data=DataSpec(dtype_a="fp16"),
            wave_size=64,
            block_size=256,
            batched=False,
        )
    if idx == 4:
        return UniversalGemmSpec(
            name="test5",
            tile=TileSpec(
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=1,
                warp_n=1,
                warp_k=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
            ),
            trait=TraitSpec(
                pipeline="compv3", epilogue="cshuffle", chiplet_swizzle=True
            ),
            data=DataSpec(dtype_a="fp16"),
            wave_size=64,
            block_size=64,
            batched=False,
        )
    if idx == 5:
        return UniversalGemmSpec(
            name="test6",
            tile=TileSpec(
                tile_m=256,
                tile_n=256,
                tile_k=128,
                warp_m=4,
                warp_n=4,
                warp_k=1,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
            ),
            trait=TraitSpec(pipeline="compv4", epilogue="default", direct_to_lds=True),
            data=DataSpec(dtype_a="fp16"),
            wave_size=64,
            block_size=1024,
            batched=True,
        )
    if idx == 6:
        return UniversalGemmSpec(
            name="test7",
            tile=TileSpec(
                tile_m=192,
                tile_n=192,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_k=1,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=32,
            ),
            trait=TraitSpec(pipeline="compv4", epilogue="cshuffle", lds_swizzle=True),
            data=DataSpec(dtype_a="fp16"),
            wave_size=64,
            block_size=256,
            batched=False,
        )
    if idx == 7:
        # Split-K regression: split_k=1 must stay byte-identical to the
        # single-K-pass body (same shape as idx 0).
        return UniversalGemmSpec(
            name="test8",
            tile=TileSpec(
                tile_m=128,
                tile_n=128,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_k=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
            ),
            trait=TraitSpec(pipeline="compv3", epilogue="default", split_k=1),
            data=DataSpec(
                dtype_a="fp16", dtype_b="fp16", dtype_c="fp16", dtype_acc="fp32"
            ),
            wave_size=64,
            block_size=256,
            batched=False,
        )
    if idx == 8:
        # Split-K active: split_k=8 on the M=2 N=4096 K=4096 bf16 decode
        # shape, tile 16x64x64. Exercises the f32 Cf32 workspace + atomic-add
        # epilogue (atomicrmw fadd).
        return UniversalGemmSpec(
            name="test9",
            tile=TileSpec(
                tile_m=16,
                tile_n=64,
                tile_k=64,
                warp_m=1,
                warp_n=4,
                warp_k=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
            ),
            trait=TraitSpec(pipeline="compv4", epilogue="default", split_k=8),
            data=DataSpec(dtype_a="bf16", dtype_b="bf16", dtype_c="bf16"),
            wave_size=64,
            block_size=256,
            batched=False,
        )
    if idx == 9:
        # gfx942 (CDNA) coverage of the universal-GEMM common family: the test1
        # shape, but built+lowered for gfx942 so the gate exercises gfx942's
        # datalayout / waitcnt / MFMA-catalog lowering, not only gfx950. Same
        # wave64 MFMA spec is valid on both CDNA archs; both engines must agree.
        return (
            UniversalGemmSpec(
                name="test1_gfx942",
                tile=TileSpec(
                    tile_m=128,
                    tile_n=128,
                    tile_k=32,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=16,
                ),
                trait=TraitSpec(pipeline="compv3", epilogue="default"),
                data=DataSpec(
                    dtype_a="fp16", dtype_b="fp16", dtype_c="fp16", dtype_acc="fp32"
                ),
                wave_size=64,
                block_size=256,
                batched=False,
            ),
            "gfx942",
        )
    if idx == 10:
        # cshuffle epilogue with cshuffle_no_alias=True: the C staging tile gets
        # its own exclusive LDS bytes (not aliased onto A/B) and the step-0 reuse
        # barrier is elided. Same shape as idx 1 (the aliased cshuffle config) so
        # the two configs isolate the no-alias knob. Both engines must agree.
        return UniversalGemmSpec(
            name="test_noalc",
            tile=TileSpec(
                tile_m=256,
                tile_n=256,
                tile_k=64,
                warp_m=4,
                warp_n=4,
                warp_k=1,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
            ),
            trait=TraitSpec(
                pipeline="compv4", epilogue="cshuffle", cshuffle_no_alias=True
            ),
            data=DataSpec(dtype_a="fp16"),
            wave_size=64,
            block_size=1024,
            batched=False,
        )
    if idx == 11:
        # fp64 on gfx942: compv4 double buffer, default epilogue, pad_m/n/k.
        return (
            UniversalGemmSpec(
                name="test_f64",
                tile=TileSpec(
                    tile_m=64,
                    tile_n=64,
                    tile_k=16,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=4,
                ),
                trait=TraitSpec(
                    pipeline="compv4",
                    epilogue="default",
                    pad_m=True,
                    pad_n=True,
                    pad_k=True,
                ),
                data=DataSpec(
                    dtype_a="fp64", dtype_b="fp64", dtype_c="fp64", dtype_acc="fp64"
                ),
                wave_size=64,
                block_size=256,
                batched=False,
            ),
            "gfx942",
        )
    if idx == 12:
        # fp64 on gfx942: single-wave tile (scalar global -> LDS copy), compv3,
        # cshuffle epilogue.
        return (
            UniversalGemmSpec(
                name="test_f64_cshuffle",
                tile=TileSpec(
                    tile_m=16,
                    tile_n=16,
                    tile_k=4,
                    warp_m=1,
                    warp_n=1,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=4,
                ),
                trait=TraitSpec(pipeline="compv3", epilogue="cshuffle"),
                data=DataSpec(
                    dtype_a="fp64", dtype_b="fp64", dtype_c="fp64", dtype_acc="fp64"
                ),
                wave_size=64,
                block_size=64,
                batched=False,
            ),
            "gfx942",
        )
    if idx == 13:
        # gfx1250 (RDNA) fp8 coverage: fp8e4m3 A/B into a bf16 C on the
        # 16x16x64 WMMA atom. The only config in this family whose A/B and C
        # dtypes differ, and the only one on a wave32 arch -- it exercises the
        # K=64 low-bit intrinsic ABI (no leading sign-extend immargs), the
        # dword-carried LDS fragment load, and the truncated i8 padding zero,
        # none of which the fp16/bf16 configs above reach. Padding is on so the
        # masked-load path is covered too.
        return (
            UniversalGemmSpec(
                name="test_fp8_gfx1250",
                tile=TileSpec(
                    tile_m=64,
                    tile_n=64,
                    tile_k=64,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=64,
                ),
                trait=TraitSpec(
                    pipeline="mem",
                    scheduler="intrawave",
                    epilogue="default",
                    pad_m=True,
                    pad_n=True,
                    pad_k=True,
                ),
                data=DataSpec(
                    dtype_a="fp8e4m3",
                    dtype_b="fp8e4m3",
                    dtype_c="bf16",
                    dtype_acc="fp32",
                    layout="RCR",
                ),
                wave_size=32,
                block_size=128,
                batched=False,
            ),
            "gfx1250",
        )
    if idx == 14:
        # Config 13 with the global A/B load width pinned to the old 2-byte
        # ladder. The resolved default gives a 1-byte operand all 16 bytes;
        # this is the only config that exercises the override, and it is the
        # arm the lever harness measures the default against. Unpadded so the
        # whole-vector load path is the one compared -- config 13 already
        # covers the padded per-element gather at the wider width.
        return (
            UniversalGemmSpec(
                name="test_fp8_gfx1250_abeb2",
                tile=TileSpec(
                    tile_m=64,
                    tile_n=64,
                    tile_k=64,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=64,
                ),
                trait=TraitSpec(
                    pipeline="mem",
                    scheduler="intrawave",
                    epilogue="default",
                    pad_m=False,
                    pad_n=False,
                    pad_k=False,
                    ab_load_elem_bytes=2,
                ),
                data=DataSpec(
                    dtype_a="fp8e4m3",
                    dtype_b="fp8e4m3",
                    dtype_c="bf16",
                    dtype_acc="fp32",
                    layout="RCR",
                ),
                wave_size=32,
                block_size=128,
                batched=False,
            ),
            "gfx1250",
        )
    if idx == 15:
        # Config 13 with an lds_k_pad that is NOT a multiple of the 16-element
        # LDS vector width. The staged tile's row stride becomes 64+56=120
        # elements, so alternate rows start off a 16-byte boundary and the
        # access can only claim align 8. Every other config in this family has a
        # stride the vector width divides, which makes this the only one where
        # the alignment is bounded by the stride rather than by the vector --
        # i.e. the only config that would catch the alignment attribute being
        # derived from the vector shape alone.
        return (
            UniversalGemmSpec(
                name="test_fp8_gfx1250_ldspad",
                tile=TileSpec(
                    tile_m=64,
                    tile_n=64,
                    tile_k=64,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=64,
                ),
                trait=TraitSpec(
                    pipeline="mem",
                    scheduler="intrawave",
                    epilogue="default",
                    pad_m=True,
                    pad_n=True,
                    pad_k=True,
                    lds_k_pad=56,
                ),
                data=DataSpec(
                    dtype_a="fp8e4m3",
                    dtype_b="fp8e4m3",
                    dtype_c="bf16",
                    dtype_acc="fp32",
                    layout="RCR",
                ),
                wave_size=32,
                block_size=128,
                batched=False,
            ),
            "gfx1250",
        )
    # gfx1250 TDM load path, one config per K-loop shape. Appended last (configs
    # 16–19) so that inserting earlier does not renumber existing configs.
    # Ported from the upstream parity suite; deliberately bf16 so the path is
    # not gated by the fp8/bf8 atom and the spec builder stays simple.
    if idx in _TDM_CONFIGS:
        # depth 1 = single-buffer loop, depth 2 = ping-pong, depth 3/4 = ring.
        # Multi-wave configs gate each operand's descriptor to one wave; the
        # single-wave config (depth 4) issues both unconditionally.
        name, depth, epilogue, pad, single_wave = _TDM_CONFIGS[idx]
        tile = (
            TileSpec(
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=1,
                warp_n=1,
                warp_k=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=32,
            )
            if single_wave
            else TileSpec(
                tile_m=128,
                tile_n=128,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_k=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=32,
            )
        )
        return (
            UniversalGemmSpec(
                name=name,
                tile=tile,
                trait=TraitSpec(
                    pipeline="mem",
                    epilogue=epilogue,
                    tdm=True,
                    tdm_depth=depth,
                    lds_k_pad=pad,
                ),
                data=DataSpec(
                    dtype_a="bf16", dtype_b="bf16", dtype_c="bf16", dtype_acc="fp32"
                ),
                wave_size=32,
                block_size=32 if single_wave else 128,
                batched=False,
            ),
            "gfx1250",
        )
    if idx in _WMMA_CSHUFFLE_CONFIGS:
        # gfx1250 WMMA cshuffle coverage. Every other cshuffle config in this
        # family is MFMA, and the WMMA path rejected the epilogue outright
        # until it was ported, so without these two the gate says nothing
        # about the staging scatter or the C staging tile's dtype.
        #
        # The pair is chosen to split the two halves that can regress
        # independently:
        #   * fp8, unpadded -- A/B (8-bit) and C (16-bit) disagree, so it pins
        #     the staging tile to the *C* dtype; unpadded keeps the wide
        #     global store the epilogue exists to produce.
        #   * bf16, padded -- A/B and C agree, and pad_n decomposes that wide
        #     store back into guarded per-element stores, which is the other
        #     branch of step 4.
        name, dtype, pad = _WMMA_CSHUFFLE_CONFIGS[idx]
        warp_tile_k = 64 if dtype.startswith(("fp8", "bf8")) else 32
        return (
            UniversalGemmSpec(
                name=name,
                tile=TileSpec(
                    tile_m=64,
                    tile_n=64,
                    tile_k=warp_tile_k,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=warp_tile_k,
                ),
                trait=TraitSpec(
                    pipeline="mem",
                    scheduler="intrawave",
                    epilogue="cshuffle",
                    pad_m=pad,
                    pad_n=pad,
                    pad_k=True,
                ),
                data=DataSpec(
                    dtype_a=dtype,
                    dtype_b=dtype,
                    dtype_c="bf16" if dtype.startswith(("fp8", "bf8")) else dtype,
                    dtype_acc="fp32",
                    layout="RCR",
                ),
                wave_size=32,
                block_size=128,
                batched=False,
            ),
            "gfx1250",
        )
    if idx == 22:
        # The config the LDS budget used to reject. A 256x256 C staging tile is
        # 128 KiB; charged on top of a depth-2 TDM ring's A/B it overflowed the
        # gfx1250 cap, so this geometry -- the champion of the fp8 square sweep
        # -- was never admitted with cshuffle. The packer aliases C onto the A/B
        # pool, so real usage is max(AB, C) and it fits. Here to keep the gate
        # honest about that: the previous budget rejects this spec outright, and
        # a rejection on one engine and not the other is an ASYMMETRIC drift.
        return (
            UniversalGemmSpec(
                name="test_cshuffle_wmma_aliased_lds",
                tile=TileSpec(
                    tile_m=256,
                    tile_n=256,
                    tile_k=256,
                    warp_m=4,
                    warp_n=8,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=64,
                ),
                trait=TraitSpec(
                    pipeline="mem",
                    scheduler="intrawave",
                    epilogue="cshuffle",
                    tdm=True,
                    tdm_depth=2,
                    lds_k_pad=48,
                ),
                data=DataSpec(
                    dtype_a="fp8e4m3",
                    dtype_b="fp8e4m3",
                    dtype_c="bf16",
                    dtype_acc="fp32",
                    layout="RCR",
                ),
                wave_size=32,
                block_size=1024,
                batched=False,
            ),
            "gfx1250",
        )
    if idx == 23:
        # The only non-TDM config on the 16x16x128 fp8 atom (the dedicated
        # fp8 x fp8 instruction; the name predates it, when the atom was the
        # f8f6f4 opcode with FP8 formats). Its operand carrier is <16 x i32>
        # rather than <8 x i32>, so neither the K=64 configs above nor the
        # scaled 16x16x128 atoms (a different opcode and a different arity)
        # would catch a drift in this call shape. tile_k is two atom steps so
        # the K loop is emitted, not peeled to one.
        return (
            UniversalGemmSpec(
                name="test_wmma_f8f6f4_k128",
                tile=TileSpec(
                    tile_m=128,
                    tile_n=128,
                    tile_k=256,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=128,
                ),
                trait=TraitSpec(
                    pipeline="mem",
                    scheduler="intrawave",
                    epilogue="cshuffle",
                    tdm=True,
                    tdm_depth=2,
                    lds_k_pad=48,
                ),
                data=DataSpec(
                    dtype_a="fp8e4m3",
                    dtype_b="fp8e4m3",
                    dtype_c="bf16",
                    dtype_acc="fp32",
                    layout="RCR",
                ),
                wave_size=32,
                block_size=128,
                batched=False,
            ),
            "gfx1250",
        )
    if idx in _TDM_SYNC_CONFIGS or idx == _TDM_BATCHED_CONFIG:
        # The gfx1250 TDM K-loop synchronisation traits, on config 23's
        # geometry (four waves, so the alternating issuers have two pairs).
        # Each trait reshapes a different loop -- the depth-2 ping-pong, the
        # depth >= 3 ring, the issuer gates of the load phase, and the two-tile
        # early-refill loop -- so each needs its own config to be compared.
        # Config 32 is config 28 batched: its TDM fills take the batch offset
        # in i64.
        batched = idx == _TDM_BATCHED_CONFIG
        name, depth, split, alt, early = _TDM_SYNC_CONFIGS[28 if batched else idx]
        if batched:
            name = "test_tdm_early_refill_batched"
        return (
            UniversalGemmSpec(
                name=name,
                tile=TileSpec(
                    tile_m=128,
                    tile_n=128,
                    tile_k=256,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=128,
                ),
                trait=TraitSpec(
                    pipeline="mem",
                    scheduler="intrawave",
                    epilogue="cshuffle",
                    tdm=True,
                    tdm_depth=depth,
                    lds_k_pad=48,
                    split_barrier=split,
                    tdm_alternate_issuers=alt,
                    tdm_early_refill=early,
                ),
                data=DataSpec(
                    dtype_a="fp8e4m3",
                    dtype_b="fp8e4m3",
                    dtype_c="bf16",
                    dtype_acc="fp32",
                    layout="RCR",
                ),
                wave_size=32,
                block_size=128,
                batched=batched,
            ),
            "gfx1250",
        )
    if idx == 29:
        # The only bf8 GEMM config. bf8 e5m2 shares every code path with fp8
        # e4m3 except the operand dtype, which selects the bf8 x bf8 K=64 WMMA
        # intrinsic and the operand element type -- exactly what an fp8 config
        # cannot catch. TDM ping-pong + cshuffle, the shape the fp8 work ships.
        return (
            UniversalGemmSpec(
                name="test_wmma_bf8_k64",
                tile=TileSpec(
                    tile_m=128,
                    tile_n=128,
                    tile_k=128,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=64,
                ),
                trait=TraitSpec(
                    pipeline="mem",
                    scheduler="intrawave",
                    epilogue="cshuffle",
                    tdm=True,
                    tdm_depth=2,
                    lds_k_pad=16,
                ),
                data=DataSpec(
                    dtype_a="bf8e5m2",
                    dtype_b="bf8e5m2",
                    dtype_c="bf16",
                    dtype_acc="fp32",
                    layout="RCR",
                ),
                wave_size=32,
                block_size=128,
                batched=False,
            ),
            "gfx1250",
        )
    if idx == 30:
        # Config 13 with an fp16 C: the 8-bit path's other 16-bit output. The
        # f32 -> C cast and the C pointer type are the only things that move.
        return (
            UniversalGemmSpec(
                name="test_fp8_gfx1250_c_fp16",
                tile=TileSpec(
                    tile_m=64,
                    tile_n=64,
                    tile_k=64,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=64,
                ),
                trait=TraitSpec(
                    pipeline="mem",
                    scheduler="intrawave",
                    epilogue="default",
                    pad_m=True,
                    pad_n=True,
                    pad_k=True,
                ),
                data=DataSpec(
                    dtype_a="fp8e4m3",
                    dtype_b="fp8e4m3",
                    dtype_c="fp16",
                    dtype_acc="fp32",
                    layout="RCR",
                ),
                wave_size=32,
                block_size=128,
                batched=False,
            ),
            "gfx1250",
        )
    if idx == 31:
        # fp8 A/B on gfx950: the geometry is valid there and gfx950 has the fp8
        # MFMA atom, so only the gfx1250-only dtype gate rejects it. Both
        # engines must reject; one accepting is an ASYMMETRIC drift.
        return (
            UniversalGemmSpec(
                name="test_fp8_gfx950_rejected",
                tile=TileSpec(
                    tile_m=128,
                    tile_n=128,
                    tile_k=128,
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=32,
                    warp_tile_n=32,
                    warp_tile_k=16,
                ),
                trait=TraitSpec(pipeline="mem", epilogue="default"),
                data=DataSpec(
                    dtype_a="fp8e4m3",
                    dtype_b="fp8e4m3",
                    dtype_c="bf16",
                    dtype_acc="fp32",
                    layout="RCR",
                ),
                wave_size=64,
                block_size=256,
                batched=False,
            ),
            "gfx950",
        )
    if idx in _GFX1201_COMPV4_CONFIGS:
        # gfx1201 compv4: the double-buffered WMMA K loop, whose fragment reads
        # follow the LDS parity the loop filled. 34 adds lds_swizzle, whose
        # WMMA read applies the store's XOR on the parity-free row. 35-37 add
        # the K-loop traits: stores after the WMMAs, the GROUP_M raster, and
        # all three with a K stagger whose span wraps.
        name, tm, tn, wm, wn, swizzle, *knobs = _GFX1201_COMPV4_CONFIGS[idx]
        lsam, group_m, k_stagger, k_stagger_step = knobs or (False, 0, 0, 1)
        return (
            UniversalGemmSpec(
                name=name,
                tile=TileSpec(
                    tile_m=tm,
                    tile_n=tn,
                    tile_k=32,
                    warp_m=wm,
                    warp_n=wn,
                    warp_k=1,
                    warp_tile_m=16,
                    warp_tile_n=16,
                    warp_tile_k=16,
                ),
                trait=TraitSpec(
                    pipeline="compv4",
                    scheduler="intrawave",
                    epilogue="default",
                    lds_swizzle=swizzle,
                    lds_store_after_mma=lsam,
                    group_m=group_m,
                    k_stagger=k_stagger,
                    k_stagger_step=k_stagger_step,
                ),
                data=DataSpec(dtype_a="fp16", dtype_b="fp16", dtype_c="fp16"),
                wave_size=32,
                block_size=32 * wm * wn,
                batched=False,
            ),
            "gfx1201",
        )
    if idx in _GFX1201_DB1WG_CONFIGS:
        tm, tn, tk, wm, wn = _GFX1201_DB1WG_CONFIGS[idx]
        return (
            UniversalGemmSpec(
                name=f"test_gfx1201_compv4_db1wg_{tm}x{tn}x{tk}",
                tile=TileSpec(tm, tn, tk, wm, wn, 1, 16, 16, 16),
                trait=TraitSpec(
                    pipeline="compv4",
                    scheduler="intrawave",
                    epilogue="default",
                    lds_swizzle=True,
                    lds_store_after_mma=True,
                    group_m=4,
                    k_stagger=8,
                    k_stagger_step=4,
                    lds_db_allow_1wg=True,
                ),
                data=DataSpec(dtype_a="fp16", dtype_b="fp16", dtype_c="fp16"),
                wave_size=32,
                block_size=32 * wm * wn,
                batched=False,
            ),
            "gfx1201",
        )
    if idx in _GFX1201_PREPARED_READ_CONFIGS:
        # Prepared global reads: invariant A/B coordinates bound once outside
        # the K loop, one workgroup-uniform buffer/global64 selection (auto) or
        # the full-width path alone (global64), and wide C offsets.
        tm, tn, tk, wm, wn, one_wg, addressing = _GFX1201_PREPARED_READ_CONFIGS[idx]
        return (
            UniversalGemmSpec(
                name=f"test_gfx1201_compv4_reads_{tm}x{tn}x{tk}",
                tile=TileSpec(tm, tn, tk, wm, wn, 1, 16, 16, 16),
                trait=TraitSpec(
                    pipeline="compv4",
                    scheduler="intrawave",
                    epilogue="default",
                    lds_swizzle=True,
                    lds_store_after_mma=True,
                    group_m=4,
                    k_stagger=8,
                    k_stagger_step=4,
                    lds_db_allow_1wg=one_wg,
                    global_addressing=addressing,
                ),
                data=DataSpec(dtype_a="fp16", dtype_b="fp16", dtype_c="fp16"),
                wave_size=32,
                block_size=32 * wm * wn,
                batched=False,
            ),
            "gfx1201",
        )
    if idx in _GFX1201_DIRECT_A_CONFIGS:
        # direct_a: A fragments straight from global memory, B through one LDS
        # buffer (or straight into registers on a one-wave tile), bounded
        # buffer loads and stores with partial M/N tiles.
        (
            tm,
            tn,
            tk,
            wm,
            swizzle,
            group_m,
            k_stagger,
            k_stagger_step,
            ab,
            c,
            row_strides,
        ) = _GFX1201_DIRECT_A_CONFIGS[idx]
        split_k = _GFX1201_DIRECT_A_SPLIT_K.get(idx, 1)
        return (
            UniversalGemmSpec(
                name=f"test_gfx1201_direct_a_{tm}x{tn}x{tk}",
                tile=TileSpec(tm, tn, tk, wm, 1, 1, 16, 16, 16),
                trait=TraitSpec(
                    pipeline="direct_a",
                    scheduler="intrawave",
                    epilogue="default",
                    lds_swizzle=swizzle,
                    group_m=group_m,
                    k_stagger=k_stagger,
                    k_stagger_step=k_stagger_step,
                    row_strides=row_strides,
                    split_k=split_k,
                ),
                data=DataSpec(dtype_a=ab, dtype_b=ab, dtype_c=c),
                wave_size=32,
                block_size=32 * wm * split_k,
                batched=False,
            ),
            "gfx1201",
        )
    raise SystemExit(f"unknown config index {idx}")


# idx -> (name, dtype_ab, pad_m/pad_n). Appended after the TDM block for the
# same reason it was: a new index must not renumber the existing ones.
_WMMA_CSHUFFLE_CONFIGS = {
    20: ("test_cshuffle_wmma_fp8", "fp8e4m3", False),
    21: ("test_cshuffle_wmma_bf16_pad", "bf16", True),
}


# idx -> (name, tdm_depth, epilogue, lds_k_pad, single_wave)
_TDM_CONFIGS = {
    16: ("test_tdm_d1", 1, "default", 8, False),
    17: ("test_tdm_d2", 2, "default", 8, False),
    18: ("test_tdm_d3_ring", 3, "default", 8, False),
    19: ("test_tdm_d4_ring_1wave", 4, "default", 0, True),
}


# idx -> (name, tdm_depth, split_barrier, tdm_alternate_issuers,
# tdm_early_refill). Appended after config 23 so no existing index moves.
_TDM_SYNC_CONFIGS = {
    24: ("test_tdm_split_barrier_d2", 2, True, False, False),
    25: ("test_tdm_split_barrier_d3_ring", 3, True, False, False),
    26: ("test_tdm_alternate_issuers", 2, False, True, False),
    27: ("test_tdm_split_alternate", 2, True, True, False),
    28: ("test_tdm_early_refill", 2, True, True, True),
}

# Config 28 with ``batched=True``, appended after config 31.
_TDM_BATCHED_CONFIG = 32

# idx -> (name, tile_m, tile_n, warp_m, warp_n, lds_swizzle
#         [, lds_store_after_mma, group_m, k_stagger, k_stagger_step]).
# Appended after config 32 so no existing index moves.
_GFX1201_COMPV4_CONFIGS = {
    33: ("test_gfx1201_compv4", 128, 128, 2, 2, False),
    34: ("test_gfx1201_compv4_swizzle", 128, 64, 2, 1, True),
    35: ("test_gfx1201_compv4_lsam", 128, 128, 2, 2, True, True, 0, 0, 1),
    36: ("test_gfx1201_compv4_group_m", 128, 128, 2, 2, True, False, 4, 0, 1),
    37: ("test_gfx1201_compv4_kloop_traits", 128, 64, 2, 1, True, True, 8, 3, 2),
}

# idx -> (tile_m, tile_n, tile_k, warp_m, warp_n). Explicit one-WG LDS budget.
_GFX1201_DB1WG_CONFIGS = {
    38: (128, 128, 64, 2, 4),
    39: (256, 128, 32, 4, 2),
    40: (128, 256, 32, 2, 4),
}

# idx -> (tile_m, tile_n, tile_k, warp_m, warp_n, one_wg, global_addressing).
_GFX1201_PREPARED_READ_CONFIGS = {
    41: (128, 128, 32, 2, 2, False, "auto"),
    42: (64, 64, 64, 2, 2, False, "auto"),
    43: (128, 128, 64, 2, 4, True, "auto"),
    44: (128, 128, 32, 2, 2, False, "global64"),
}

# idx -> (tile_m, tile_n, tile_k, warp_m, lds_swizzle, group_m, k_stagger,
#         k_stagger_step, A/B dtype, C dtype, row_strides).
_GFX1201_DIRECT_A_CONFIGS = {
    45: (128, 64, 64, 4, True, 4, 8, 4, "fp16", "fp16", False),
    46: (128, 96, 64, 4, True, 4, 8, 4, "fp16", "fp16", False),
    47: (64, 64, 64, 4, True, 8, 0, 1, "fp16", "fp16", False),
    48: (64, 32, 32, 2, False, 0, 4, 1, "fp16", "fp16", False),
    49: (128, 64, 64, 4, True, 4, 8, 4, "bf16", "bf16", False),
    50: (128, 64, 64, 4, True, 4, 8, 4, "fp16", "fp32", False),
    51: (128, 96, 64, 4, True, 4, 8, 4, "bf16", "fp32", False),
    # Row strides as arguments, and the one- and two-wave K-128 tiles.
    52: (128, 64, 64, 4, True, 4, 8, 1, "fp16", "fp16", True),
    53: (16, 16, 128, 1, True, 4, 8, 1, "fp16", "fp16", False),
    54: (32, 32, 128, 2, True, 4, 8, 1, "bf16", "bf16", True),
    55: (128, 96, 64, 4, True, 4, 8, 1, "fp16", "fp32", True),
    # The tiles of the swept dispatch classes.
    56: (64, 16, 256, 4, True, 8, 8, 1, "fp16", "fp16", False),
    57: (64, 32, 128, 4, True, 16, 8, 1, "fp16", "fp16", True),
    58: (128, 48, 64, 4, True, 8, 8, 1, "bf16", "bf16", False),
    59: (192, 48, 64, 4, True, 8, 8, 1, "fp16", "fp16", False),
    60: (128, 128, 32, 4, True, 4, 8, 1, "fp16", "fp32", False),
    # Split-K (the group counts are in _GFX1201_DIRECT_A_SPLIT_K).
    61: (16, 16, 128, 1, True, 4, 8, 1, "fp16", "fp16", False),
    62: (16, 16, 128, 1, True, 4, 8, 1, "bf16", "bf16", True),
    63: (32, 32, 128, 2, True, 4, 8, 1, "fp16", "fp32", False),
    64: (32, 32, 128, 2, True, 4, 8, 1, "fp16", "fp16", False),
    65: (64, 16, 256, 4, False, 8, 0, 1, "fp16", "fp16", False),
    # One-wave tiles that read B straight into registers, split and whole,
    # and one whose fragments do not fit, which keeps B in LDS.
    66: (32, 32, 64, 1, True, 4, 8, 1, "fp16", "fp16", False),
    67: (32, 32, 64, 1, True, 4, 8, 1, "bf16", "fp32", True),
    68: (48, 16, 64, 1, False, 0, 0, 1, "fp16", "fp16", False),
    69: (32, 16, 128, 1, True, 4, 8, 1, "fp16", "fp16", False),
    70: (48, 48, 32, 1, True, 4, 8, 1, "fp16", "fp16", False),
}

# idx -> split_k: that many groups of warp_m waves in the block.
_GFX1201_DIRECT_A_SPLIT_K = {61: 8, 62: 4, 63: 4, 64: 2, 65: 2, 66: 4, 67: 2, 70: 4}


def main() -> int:
    return run_emit(
        _spec,
        build_universal_gemm,
        usage="usage: gemm_emit.py <config_index 0..70>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
