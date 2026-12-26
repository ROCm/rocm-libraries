# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The patch forward (``ImplicitGemmConvSpec.patch``) loads the bytes the
general split addressing loads, on the host (no GPU).

``patch`` replaces the A addressing of a folded patch embedding (X == 1, no
padding) with a cheaper one: the row part of ``a_offset_split`` without the
padding and a ``k = y * C + c`` channel decode. Every A and B buffer-load byte
offset (the in-bounds offset or the out-of-range sentinel) of every thread of
every block, at every K step, must equal the knob-off kernel's, over several
tile geometries and with A and B strides that are not packed (a padded image
row and a padded filter row: the kernel reads them from kernargs).
"""

from __future__ import annotations

import dataclasses

import pytest

from kernels.common._conv_implicit_gemm_common import ConvProblem
from kernels.common.conv_args import ConvArgs
from kernels.common.conv_implicit_gemm import (
    ImplicitGemmConvSpec,
    build_implicit_gemm_conv,
)

from ._dense_ir_integer_walk import IntegerThread, path_walk, walk_ops

# (name, problem, tile_m, tile_n, tile_k, warp_m, warp_n)
_GEOMETRIES = [
    # the parity emitter's config 98: a 4x4 stride-4 patch folded to X == 1
    (
        "patch4_t32",
        ConvProblem(N=2, Hi=32, Wi=8, C=64, K=64, Y=4, X=1, sH=4, sW=1),
        32,
        32,
        64,
        2,
        2,
    ),
    (
        "patch4_t64",
        ConvProblem(N=2, Hi=32, Wi=8, C=64, K=128, Y=4, X=1, sH=4, sW=1),
        64,
        64,
        32,
        2,
        2,
    ),
    (
        "patch2_m_tail",
        ConvProblem(N=3, Hi=10, Wi=6, C=128, K=64, Y=2, X=1, sH=2, sW=2),
        64,
        32,
        64,
        2,
        2,
    ),
]

# Extra elements past each packed A image row and each packed B filter row.
_ROW_PAD = 24


def _spec(problem, tile_m, tile_n, tile_k, warp_m, warp_n, patch):
    return ImplicitGemmConvSpec(
        problem=problem,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        warp_m=warp_m,
        warp_n=warp_n,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=32,
        wave_size=64,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        pipeline="mem",
        epilogue="cshuffle",
        patch=patch,
    )


def _params(spec, padded):
    p = spec.problem
    values = ConvArgs.from_problem(
        p, tile_m=spec.tile_m, tile_n=spec.tile_n, tile_k=spec.tile_k
    ).to_launch_values(0, 0, 0, 1 << 30, 1 << 30, 1 << 30)
    if padded:
        # NHWC image rows and KYXC filter rows with room past each row.
        s_wi = values["p_A_stride_wi"]
        s_hi = p.Wi * s_wi + _ROW_PAD
        values["p_A_stride_hi"] = s_hi
        values["p_A_stride_n"] = p.Hi * s_hi
        s_y = values["p_B_stride_y"] + _ROW_PAD
        values["p_B_stride_y"] = s_y
        values["p_B_stride_k"] = p.Y * s_y
    return {f"%{k}": v for k, v in values.items()}


def _load_offsets(spec, params):
    """(tensor, block, thread, K step, byte offset) of every A / B buffer load."""
    kernel = build_implicit_gemm_conv(spec)
    tensor_of = {
        id(op): op.operands[0].op.operands[0].name
        for op in walk_ops(kernel.body)
        if op.name == "tile.buffer_load_vN"
    }
    assert set(tensor_of.values()) == {"%A", "%B"}
    walk = path_walk(lambda op: id(op) in tensor_of, "an A / B load")
    blocks = -(-spec.grid_M // spec.tile_m) * -(-spec.grid_N_gemm // spec.tile_n)
    out = []
    for bx in range(blocks):
        for tid in range(spec.block_size):
            thread = IntegerThread(params, (bx, 0, 0), tid)

            def visit(op, th, loops, bx=bx, tid=tid):
                step = loops[-1][1] if loops else None
                out.append((tensor_of[id(op)], bx, tid, step, th.value(op.operands[1])))

            walk(kernel.body, thread, visit)
    return out


@pytest.mark.parametrize("geometry", _GEOMETRIES, ids=[g[0] for g in _GEOMETRIES])
@pytest.mark.parametrize("padded", [False, True], ids=["packed", "padded_rows"])
def test_patch_loads_the_bytes_of_the_split_addressing(geometry, padded):
    _, problem, *tile = geometry
    on = _spec(problem, *tile, patch=True)
    off = dataclasses.replace(on, patch=False)
    params = _params(on, padded)
    got = _load_offsets(on, params)
    want = _load_offsets(off, params)
    assert len(got) == len(want) > 0
    assert got == want


def test_patch_reads_the_runtime_strides():
    """A padded row moves the patch kernel's offsets: it reads the strides from
    kernargs rather than assuming a packed tensor."""
    _, problem, *tile = _GEOMETRIES[0]
    on = _spec(problem, *tile, patch=True)
    packed = _load_offsets(on, _params(on, padded=False))
    padded = _load_offsets(on, _params(on, padded=True))
    for tensor in ("%A", "%B"):
        assert [r for r in packed if r[0] == tensor] != [
            r for r in padded if r[0] == tensor
        ], tensor
