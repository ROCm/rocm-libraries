#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/batched_contraction_emit.py -- Python reference emitter for the
# batched N-D contraction instance parity harness. Selects one of the sampled
# configs by argv[1] (the config index), builds the BatchedContractionSpec,
# builds the kernel via build_batched_contraction(spec, arch) and prints
# lower_kernel_to_llvm(arch) to stdout so it can be byte-compared with the C
# emitter batched_contraction_emit.c.
#
# The kernel delegates to build_batched_gemm with the flattened batch count
# baked into the kernel name, so the corpus covers the flatten (empty /
# 1-D / multi-D / rank-4 batch shapes), every CDNA pipeline (mem / compv3 /
# compv4 / wsp3), both epilogues, both schedulers, both gfx942-legal MFMA
# atoms (32x32x8 and 16x16x16), a custom kernel name and the widest 256x256
# tile gfx950's cshuffle LDS budget still admits.
#
# Configs 17..24 are rejected: an unknown arch, a gfx950-only atom pinned to
# gfx942, a tile_m that is not a multiple of warp_m * warp_tile_m, a tile_k
# that is not a multiple of warp_tile_k, a block_size that overrides the
# derived value, a zero batch dim, a negative batch dim and a wave_size
# mismatch. Both engines refuse a rejected config from the build entry with no
# stdout (Python raises ValueError, the native emitter reports "builder error:
# <message>"), so the gate compares the refusal messages themselves and
# _EXPECTED_REJECTIONS pins the reason of each.
from rocke.instances.common.batched_contraction import (
    BatchedContractionSpec,
    build_batched_contraction,
)
from rocke.instances.common.gemm_universal import TileSpec, TraitSpec
from _emit_common import run_emit


def _tile(m, n, k, wm, wn, wtm, wtn, wtk):
    return TileSpec(
        tile_m=m,
        tile_n=n,
        tile_k=k,
        warp_m=wm,
        warp_n=wn,
        warp_tile_m=wtm,
        warp_tile_n=wtn,
        warp_tile_k=wtk,
    )


# The default 32x32x16 f16 MFMA atom on gfx950.
_T64 = _tile(64, 64, 32, 2, 2, 32, 32, 16)
# The 32x32x8 atom, legal on both gfx942 and gfx950.
_T8 = _tile(64, 64, 32, 2, 2, 32, 32, 8)
# The 16x16x16 atom, legal on both gfx942 and gfx950.
_T16 = _tile(64, 64, 32, 2, 2, 16, 16, 16)
# The widest 256x256 tile whose cshuffle C staging still fits gfx950's LDS.
_T256 = _tile(256, 256, 64, 4, 4, 32, 32, 16)


def _spec(idx: int):
    if idx == 0:
        # Every field at the dataclass default (compv4 + cshuffle).
        return BatchedContractionSpec(tile=_T64, batch_shape=(2, 3))
    if idx == 1:
        # No batch dims at all: batch_count 1 ("bscalar" kernel).
        return BatchedContractionSpec(tile=_T64, batch_shape=())
    if idx == 2:
        return BatchedContractionSpec(tile=_T64, batch_shape=(1,))
    if idx == 3:
        return BatchedContractionSpec(tile=_T64, batch_shape=(4,))
    if idx == 4:
        return BatchedContractionSpec(tile=_T64, batch_shape=(3, 2))
    if idx == 5:
        return BatchedContractionSpec(tile=_T64, batch_shape=(2, 3, 2))
    if idx == 6:
        # Rank-4 batch: the CK Tile cap on leading dims.
        return BatchedContractionSpec(tile=_T64, batch_shape=(1, 1, 1, 1))
    if idx == 7:
        return BatchedContractionSpec(tile=_T64, batch_shape=(8, 4, 2))
    if idx == 8:
        return BatchedContractionSpec(
            tile=_T64,
            batch_shape=(2, 3),
            trait=TraitSpec(pipeline="mem", epilogue="default"),
        )
    if idx == 9:
        return BatchedContractionSpec(
            tile=_T64,
            batch_shape=(2, 3),
            trait=TraitSpec(pipeline="compv3", epilogue="default"),
        )
    if idx == 10:
        return BatchedContractionSpec(
            tile=_T64,
            batch_shape=(2, 3),
            trait=TraitSpec(pipeline="compv3", epilogue="cshuffle"),
        )
    if idx == 11:
        return BatchedContractionSpec(
            tile=_T64,
            batch_shape=(2, 3),
            trait=TraitSpec(pipeline="wsp3", epilogue="cshuffle"),
        )
    if idx == 12:
        return BatchedContractionSpec(
            tile=_T64,
            batch_shape=(2, 3),
            trait=TraitSpec(pipeline="mem", scheduler="interwave", epilogue="default"),
        )
    if idx == 13:
        return BatchedContractionSpec(tile=_T256, batch_shape=(2, 3))
    if idx == 14:
        # gfx942: 32x32x8 atom through the compv3 + cshuffle path.
        return (
            BatchedContractionSpec(
                tile=_T8,
                batch_shape=(2, 3),
                trait=TraitSpec(pipeline="compv3", epilogue="cshuffle"),
            ),
            "gfx942",
        )
    if idx == 15:
        # gfx942: 16x16x16 atom.
        return (
            BatchedContractionSpec(
                tile=_T16,
                batch_shape=(2, 3),
                trait=TraitSpec(pipeline="mem", epilogue="cshuffle"),
            ),
            "gfx942",
        )
    if idx == 16:
        return BatchedContractionSpec(
            tile=_T64, batch_shape=(2, 3), name="rocke_bc_custom"
        )
    # ---- Refusals (the Python validator rejects each one) ----
    if idx == 17:
        # Unknown arch string.
        return BatchedContractionSpec(tile=_T64, batch_shape=(2, 3)), "gfx000"
    if idx == 18:
        # The wide 32x32x16 atom exists only on gfx950.
        return BatchedContractionSpec(tile=_T64, batch_shape=(2, 3)), "gfx942"
    if idx == 19:
        # tile_m not divisible by warp_m * warp_tile_m.
        return BatchedContractionSpec(
            tile=_tile(65, 64, 32, 2, 2, 32, 32, 16), batch_shape=(2, 3)
        )
    if idx == 20:
        # tile_k not divisible by warp_tile_k.
        return BatchedContractionSpec(
            tile=_tile(64, 64, 30, 2, 2, 32, 32, 16), batch_shape=(2, 3)
        )
    if idx == 21:
        # block_size overrides the derived warp_m * warp_n * wave_size.
        return BatchedContractionSpec(tile=_T64, batch_shape=(2, 3), block_size=999)
    if idx == 22:
        # A zero batch dim makes the flattened batch invalid.
        return BatchedContractionSpec(tile=_T64, batch_shape=(0, 3))
    if idx == 23:
        # A negative batch dim makes the flattened batch invalid.
        return BatchedContractionSpec(tile=_T64, batch_shape=(2, -3))
    if idx == 24:
        # wave_size 32 mismatches the CDNA target's wave64.
        return BatchedContractionSpec(tile=_T64, batch_shape=(2, 3), wave_size=32)
    # ---- Valid specs whose name holds control characters (kept verbatim) ----
    if idx == 25:
        # An SOH, a DEL and a TAB in the name.
        return BatchedContractionSpec(
            tile=_T64, batch_shape=(2, 3), name="bc\x01\x7f\t_ctl"
        )
    if idx == 26:
        # Quotes, a backslash, a newline, non-ASCII text and U+2028.
        return BatchedContractionSpec(
            tile=_T64,
            batch_shape=(2, 3),
            name="n\u00e9m\u00e9 \"q\" 'a' \\ \n\u2028",
        )
    raise SystemExit(f"unknown config index {idx}")


# Configs both engines must reject, with the reason each one pins (run_diff
# requires the regex in both engines' stderr).
_EXPECTED_REJECTIONS = {
    17: r"invalid batched_contraction spec for gfx000: base batched_gemm spec invalid: \"unknown gfx target 'gfx000'; known: ",
    18: r"invalid batched_contraction spec for gfx942: base batched_gemm spec invalid: unsupported fp16 warp_tile \(32, 32, 16\) on gfx942",
    19: r"base batched_gemm spec invalid: tile_m not divisible by warp_m \* warp_tile_m",
    20: r"base batched_gemm spec invalid: tile_k not divisible by warp_tile_k",
    21: r"base batched_gemm spec invalid: block_size 999 != warp_m\*warp_n\*wave_size = 256",
    22: r"batch_shape must be all positive, got \[0, 3\]",
    23: r"batch_shape must be all positive, got \[2, -3\]",
    24: r"base batched_gemm spec invalid: spec wave_size 32 != gfx950 wave_size 64",
}


def _build(spec, arch="gfx950"):
    return build_batched_contraction(spec, arch)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage="usage: batched_contraction_emit.py <config_index 0..26> [mode]\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
