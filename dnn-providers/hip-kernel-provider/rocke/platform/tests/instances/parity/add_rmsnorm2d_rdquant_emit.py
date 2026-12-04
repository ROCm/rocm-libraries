#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/add_rmsnorm2d_rdquant_emit.py -- Python reference emitter for the
# add_rmsnorm2d_rdquant parity harness. Selects one of the sampled configs by
# argv[1] (the config index), builds the AddRmsnorm2DRdquantSpec, builds the
# kernel via build_add_rmsnorm2d_rdquant (which validates it) at the config's
# arch (gfx950, or gfx942 for the configs that cover its FNUZ fp8 / bf8
# encoding) and prints its .ll to stdout so it can be byte-compared with the C
# emitter add_rmsnorm2d_rdquant_emit.c.
from rocke.instances.common.add_rmsnorm2d_rdquant import (
    AddRmsnorm2DRdquantSpec,
    build_add_rmsnorm2d_rdquant,
)
from _emit_common import run_emit


def _spec(
    idx: int,
) -> AddRmsnorm2DRdquantSpec | tuple[AddRmsnorm2DRdquantSpec, str]:
    if idx == 0:
        return AddRmsnorm2DRdquantSpec(
            n_per_block=4096,
            dtype="f16",
            out_dtype="i8",
            block_size=256,
            vec=4,
            save_residual=True,
            save_yscale=True,
            wave_size=64,
        )
    if idx == 1:
        return AddRmsnorm2DRdquantSpec(
            n_per_block=8192,
            dtype="f16",
            out_dtype="fp8e4m3",
            block_size=256,
            vec=8,
            save_residual=True,
            save_yscale=True,
            wave_size=64,
        )
    if idx == 2:
        return AddRmsnorm2DRdquantSpec(
            n_per_block=2048,
            dtype="bf16",
            out_dtype="bf8e5m2",
            block_size=128,
            vec=4,
            save_residual=False,
            save_yscale=False,
            wave_size=64,
        )
    if idx == 3:
        return AddRmsnorm2DRdquantSpec(
            n_per_block=16384,
            dtype="f16",
            out_dtype="i8",
            block_size=256,
            vec=4,
            save_residual=True,
            save_yscale=True,
            wave_size=64,
        )
    if idx == 4:
        return AddRmsnorm2DRdquantSpec(
            n_per_block=1024,
            dtype="bf16",
            out_dtype="i8",
            block_size=64,
            vec=4,
            save_residual=True,
            save_yscale=True,
            wave_size=64,
        )
    if idx == 5:
        return AddRmsnorm2DRdquantSpec(
            n_per_block=6144,
            dtype="f16",
            out_dtype="fp8e4m3",
            block_size=256,
            vec=2,
            save_residual=True,
            save_yscale=False,
            wave_size=64,
        )
    # gfx942 converts to the FNUZ encodings: fp8e4m3 clamps to 240, not 448.
    if idx == 6:
        return (
            AddRmsnorm2DRdquantSpec(
                n_per_block=8192,
                dtype="f16",
                out_dtype="fp8e4m3",
                block_size=256,
                vec=8,
                save_residual=True,
                save_yscale=True,
                wave_size=64,
            ),
            "gfx942",
        )
    if idx == 7:
        return (
            AddRmsnorm2DRdquantSpec(
                n_per_block=2048,
                dtype="bf16",
                out_dtype="bf8e5m2",
                block_size=128,
                vec=4,
                save_residual=False,
                save_yscale=False,
                wave_size=64,
            ),
            "gfx942",
        )
    raise SystemExit(f"unknown config index {idx}")


def _build(spec, arch):
    return build_add_rmsnorm2d_rdquant(spec, arch=arch)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage=(
            "usage: add_rmsnorm2d_rdquant_emit.py <config_index 0..7> "
            "[ll|ir|verify|hip-case]\n"
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
