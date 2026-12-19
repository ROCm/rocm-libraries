#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/batched_transpose_emit.py -- Python reference emitter for the
# batched 2D transpose instance parity harness. Selects one of the sampled
# configs by argv[1] (the config index), builds the BatchedTranspose2DSpec,
# builds the kernel via build_batched_transpose2d and prints
# lower_kernel_to_llvm(arch) to stdout so it can be byte-compared with the C
# emitter batched_transpose_emit.c.
#
# The configs cover every square tile (16/32/64), every vec width (2/4/8),
# both dtypes plus the "fp16" alias, LDS pads 0/4/8/16, a non-default kernel
# name, the largest block (64x64 v4 = 1024 threads) and one gfx1151 build
# (the kernel has no wave-width dependence; arch only feeds the validator).
#
# Configs 9..13 are rejected: an unknown arch, an unsupported dtype, a vec
# outside {2, 4, 8}, a non-square tile and a negative tile whose block_size
# floors to -2. Both engines refuse them from the build entry (Python raises
# ValueError, the native emitter reports "builder error: <message>") with no
# stdout, so the gate compares the refusal messages themselves and
# _EXPECTED_REJECTIONS pins the reason of each.
from rocke.instances.common.batched_transpose import (
    BatchedTranspose2DSpec,
    build_batched_transpose2d,
)
from _emit_common import run_emit


def _spec(idx: int):
    if idx == 0:
        return BatchedTranspose2DSpec(
            tile_m=16, tile_n=16, vec=2, dtype="f16", lds_pad=8
        )
    if idx == 1:
        return BatchedTranspose2DSpec(
            tile_m=32, tile_n=32, vec=4, dtype="f16", lds_pad=8
        )
    if idx == 2:
        # Every field at the dataclass default.
        return BatchedTranspose2DSpec()
    if idx == 3:
        return BatchedTranspose2DSpec(
            tile_m=64, tile_n=64, vec=8, dtype="bf16", lds_pad=8
        )
    if idx == 4:
        return BatchedTranspose2DSpec(
            tile_m=32, tile_n=32, vec=8, dtype="bf16", lds_pad=0
        )
    if idx == 5:
        return BatchedTranspose2DSpec(
            tile_m=16, tile_n=16, vec=4, dtype="f16", lds_pad=4
        )
    if idx == 6:
        return BatchedTranspose2DSpec(
            tile_m=64, tile_n=64, vec=4, dtype="bf16", lds_pad=16
        )
    if idx == 7:
        return BatchedTranspose2DSpec(
            tile_m=32,
            tile_n=32,
            vec=2,
            dtype="fp16",
            lds_pad=8,
            name="rocke_bxpose_custom",
        )
    if idx == 8:
        return (
            BatchedTranspose2DSpec(tile_m=32, tile_n=32, vec=4, dtype="f16", lds_pad=8),
            "gfx1151",
        )
    if idx == 9:
        return BatchedTranspose2DSpec(), "gfx000"
    if idx == 10:
        return BatchedTranspose2DSpec(dtype="f32")
    if idx == 11:
        return BatchedTranspose2DSpec(tile_m=32, tile_n=32, vec=3)
    if idx == 12:
        return BatchedTranspose2DSpec(tile_m=32, tile_n=16, vec=4)
    if idx == 13:
        # (tile_m * tile_n) // vec floors to -2.
        return BatchedTranspose2DSpec(tile_m=-3, tile_n=1, vec=2)
    # Configs 14..16 build, with an LDS staging size of zero or below: Python
    # lowers a `[0 x i8]` / `[-128 x i8]` / `[-2**38 x i8]` pool (appended after
    # the rejected configs so every earlier index keeps its meaning).
    if idx == 14:
        return BatchedTranspose2DSpec(
            tile_m=64, tile_n=64, vec=8, dtype="f16", lds_pad=-64
        )
    if idx == 15:
        return BatchedTranspose2DSpec(
            tile_m=32, tile_n=32, vec=4, dtype="bf16", lds_pad=-33
        )
    if idx == 16:
        return BatchedTranspose2DSpec(
            tile_m=64, tile_n=64, vec=8, dtype="f16", lds_pad=-(2**31)
        )
    raise SystemExit(f"unknown config index {idx}")


# Configs both engines must reject, with the reason each one pins: run_diff
# requires the regex in both engines' stderr (BOTH_REJECTED alone accepts any
# reason, a typo included).
_EXPECTED_REJECTIONS = {
    9: r"invalid batched_transpose2d spec: \"unknown gfx target 'gfx000'; known: ",
    10: r"invalid batched_transpose2d spec: unsupported dtype 'f32'",
    11: r"invalid batched_transpose2d spec: block_size 341 not in \{64, 256, 128, 512, 1024\}",
    12: r"invalid batched_transpose2d spec: non-square tiles not yet supported",
    13: r"invalid batched_transpose2d spec: block_size -2 not in \{64, 256, 128, 512, 1024\}",
}


def _build(spec, arch="gfx950"):
    return build_batched_transpose2d(spec, arch)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage="usage: batched_transpose_emit.py <config_index 0..16> [mode]\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
