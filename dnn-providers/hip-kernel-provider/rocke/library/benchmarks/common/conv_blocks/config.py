# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Geometry of a conv block kernel, derived by the production spec.

A block kernel is described by the same knobs an implicit-GEMM instance record
carries (``tile``, ``warps``, ``warp_tile``, ``vector``, ``pipeline``,
``epilogue``, ``dtype``). :class:`BlockConfig` turns them into a real
:class:`~kernels.common.conv_implicit_gemm.ImplicitGemmConvSpec` on a pointwise
carrier problem and reads every derived quantity (the MFMA atom, the LDS
layout, the loader vector widths, the store width) off that spec with the
functions the forward builder itself calls. A block therefore changes when the
derivation changes, not only when a helper's emission does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kernels.common._conv_implicit_gemm_common import (
    ConvDataSpec,
    ConvProblem,
    _ir_dtype,
    _smem_dtype_for,
)
from kernels.common.conv_implicit_gemm import (
    ImplicitGemmConvSpec,
    _resolve_conv_op,
    _sync_load_vecs,
    is_valid_spec,
)

__all__ = [
    "DEFAULT_CONFIGS",
    "BlockConfig",
    "Geometry",
    "config_from_record",
    "geometry",
]

# Bytes one per-lane global or LDS access moves at most (a dwordx4 load or
# store, a ds_read_b128 / ds_write_b128).
ACCESS_BYTES = 16


@dataclass(frozen=True)
class BlockConfig:
    """The implicit-GEMM knobs a block kernel is built for.

    Field names and value forms are those of an instance record in
    ``dispatch/grouped_convolution_instances/<arch>_<direction>.json``; a
    ``vector`` entry of 0 leaves that width to the spec's default.
    """

    dtype: str = "fp16"
    tile: tuple[int, int, int] = (128, 128, 64)
    warps: tuple[int, int] = (2, 2)
    warp_tile: tuple[int, int, int] = (32, 32, 16)
    vector: tuple[int, int, int] = (8, 8, 8)
    pipeline: str = "mem"
    epilogue: str = "cshuffle"

    @property
    def label(self) -> str:
        """A short name for tables and file names."""
        t, w, a = self.tile, self.warps, self.warp_tile
        return (
            f"{self.dtype}_t{t[0]}x{t[1]}x{t[2]}_w{w[0]}x{w[1]}"
            f"_a{a[0]}x{a[1]}x{a[2]}_v{'-'.join(map(str, self.vector))}"
            f"_{self.pipeline}_{self.epilogue}"
        )

    def to_json(self) -> dict[str, Any]:
        """The record form (lists, as in an instance list file)."""
        return {
            "dtype": self.dtype,
            "tile": list(self.tile),
            "warps": list(self.warps),
            "warp_tile": list(self.warp_tile),
            "vector": list(self.vector),
            "pipeline": self.pipeline,
            "epilogue": self.epilogue,
        }

    def spec(self) -> ImplicitGemmConvSpec:
        """The forward spec these knobs select, on a pointwise carrier problem.

        The problem only has to make the spec valid: its channel counts are
        multiples of every vector width, so a width left open resolves to the
        widest one, as it does for the layers the catalog instances serve.
        """
        tile_m, tile_n, tile_k = self.tile
        va, vb, vc = (v or None for v in self.vector)
        return ImplicitGemmConvSpec(
            problem=ConvProblem(
                N=1, Hi=tile_m, Wi=4, C=4 * tile_k, K=max(tile_n, 8), Y=1, X=1
            ),
            data=ConvDataSpec(
                dtype_a=self.dtype, dtype_b=self.dtype, dtype_d=self.dtype
            ),
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            warp_m=self.warps[0],
            warp_n=self.warps[1],
            warp_tile_m=self.warp_tile[0],
            warp_tile_n=self.warp_tile[1],
            warp_tile_k=self.warp_tile[2],
            pipeline=self.pipeline,
            epilogue=self.epilogue,
            vector_size_a=va,
            vector_size_b=vb,
            vector_size_c=vc,
        )


def config_from_record(record: dict[str, Any]) -> BlockConfig:
    """The block config of one implicit-GEMM instance record.

    Only the knobs the blocks model are read; the rest of the record (the
    direction's own loop options, the filter geometry) does not change which
    shared helper calls the instance makes for these stages.
    """
    if record.get("algorithm", "implicit_gemm") != "implicit_gemm":
        raise ValueError(
            f"conv blocks model implicit_gemm instances, not {record['algorithm']!r}"
        )
    dtype = record["dtype"]
    if not isinstance(dtype, str):
        raise ValueError(  # noqa: TRY004 - a record value, not a Python type error
            f"conv blocks need one dtype for A, B and D, got {dtype!r}"
        )
    return BlockConfig(
        dtype=dtype,
        tile=tuple(record["tile"]),
        warps=tuple(record["warps"]),
        warp_tile=tuple(record["warp_tile"]),
        vector=tuple(record["vector"]),
        pipeline=record["pipeline"],
        epilogue=record["epilogue"],
    )


@dataclass(frozen=True)
class Geometry:
    """What the forward builder derives from a spec before it emits a stage."""

    config: BlockConfig
    arch: str
    spec: ImplicitGemmConvSpec
    op: Any
    atom: Any
    ir_dtype: Any
    smem_dtype: Any
    lds_layout: Any
    load_vec_a: int
    load_vec_b: int
    store_vec: int
    elem_bytes: int

    @property
    def threads(self) -> int:
        """Threads of one workgroup."""
        return self.spec.block_size

    @property
    def tile_m(self) -> int:
        return self.spec.tile_m

    @property
    def tile_n(self) -> int:
        return self.spec.tile_n

    @property
    def tile_k(self) -> int:
        return self.spec.tile_k

    @property
    def mfmas_m(self) -> int:
        return self.spec.mfmas_per_warp_m

    @property
    def mfmas_n(self) -> int:
        return self.spec.mfmas_per_warp_n

    @property
    def k_atoms(self) -> int:
        return self.spec.k_atoms_per_tile_k

    @property
    def mfmas_per_k_tile(self) -> int:
        """MFMAs one wave issues for one K tile."""
        return self.k_atoms * self.mfmas_m * self.mfmas_n


def geometry(config: BlockConfig, arch: str = "gfx950") -> Geometry:
    """Resolve ``config`` on ``arch`` through the forward builder's own steps."""
    spec = config.spec()
    spec.validate()
    ok, why = is_valid_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"block config {config.label} is not valid on {arch}: {why}")
    op = _resolve_conv_op(spec, arch)
    if op.family != "mma":
        raise ValueError(
            f"conv blocks cover the MFMA archs; {arch} resolves a {op.family} atom"
        )
    load_vec_a, load_vec_b = _sync_load_vecs(spec)
    p = spec.merged_problem
    store_vec = (
        spec.vector_size_c
        if spec.vector_size_c is not None
        else ImplicitGemmConvSpec.default_vector_sizes(p.cpg, p.kpg, spec.data.dtype_d)[
            2
        ]
    )
    return Geometry(
        config=config,
        arch=arch,
        spec=spec,
        op=op,
        atom=spec.atom,
        ir_dtype=_ir_dtype(spec.data.dtype_a),
        smem_dtype=_smem_dtype_for(spec.data.dtype_a),
        lds_layout=spec.effective_lds_layout(),
        load_vec_a=load_vec_a,
        load_vec_b=load_vec_b,
        store_vec=store_vec,
        elem_bytes=2,
    )


# Knob sets of the gfx950 instance lists: one record of each MFMA atom, and
# one that stores through the direct epilogue (the lists are short, so each
# is shared by few instances; the test keeps them records of the lists).
# `python -m benchmarks.common.conv_blocks configs` prints the tally they were
# read from.
DEFAULT_CONFIGS: tuple[BlockConfig, ...] = (
    BlockConfig(
        dtype="fp16",
        tile=(128, 64, 32),
        warps=(4, 1),
        warp_tile=(32, 32, 16),
        vector=(8, 8, 8),
        pipeline="mem",
        epilogue="cshuffle",
    ),
    BlockConfig(
        dtype="bf16",
        tile=(32, 32, 64),
        warps=(2, 2),
        warp_tile=(16, 16, 32),
        vector=(8, 8, 8),
        pipeline="compv4",
        epilogue="cshuffle",
    ),
    BlockConfig(
        dtype="fp16",
        tile=(128, 256, 64),
        warps=(1, 4),
        warp_tile=(16, 16, 32),
        vector=(8, 8, 1),
        pipeline="compv3",
        epilogue="default",
    ),
)
