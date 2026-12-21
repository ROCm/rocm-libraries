# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The tiled wgrad's ``l64`` segments DMA the bytes the knob-off kernel DMAs, on
the host (no GPU).

``l64`` rebases each segment's dY / X buffer descriptors on a 64-bit base (the
segment's first image, ``n0 * image bytes``) and makes the per-lane offset
image-relative (``img * stride_n`` instead of ``n * stride_n``). Every DMA of
every thread of every block, at every loop iteration, must reach the same
absolute byte (descriptor base plus lane offset) as the knob-off kernel, or be
out of range in both, over geometries with several images, an image tail (N
not a multiple of the segment's images) and a column tail.

The channel tiles are whole (kpg a multiple of the 128-channel K tile, cpg of
the 64-channel C tile): a lane of a partial K tile reads the channels past K
unmasked (its dW rows are never stored), so at an image's last pixel the
knob-off kernel reads the next image's bytes there and the l64 kernel, whose
descriptor ends at the image, reads zeros. Neither reaches dW.
"""

from __future__ import annotations

import dataclasses

import pytest

from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_wgrad_tiled import (
    DirectWgradTiledSpec,
    build_direct_wgrad_tiled,
    is_valid_wgrad_tiled_spec,
)

from ._dense_ir_integer_walk import IntegerThread, path_walk, walk_ops

_U32 = 0xFFFFFFFF

# (name, problem fields, spec knobs)
_GEOMETRIES = [
    ("n3", dict(N=3, H=6, W=20), {}),
    # Two images keep the rebasing past the first image; the column tail is the
    # width, so more images only repeat the same per-image arithmetic.
    ("n2_col_tail", dict(N=2, H=5, W=37, PAD=1), {}),
    ("n2_k1", dict(N=2, H=7, W=12, KH=1, KW=1, PAD=0), {}),
    ("n3_unfold2_image_tail", dict(N=3, H=4, W=8), {"unfold_n": 2}),
]

# Rough single-worker CI seconds of the geometries whose walk is long (every
# thread of every block), so the CI shards and their workers place them
# (rocke.tests.ctest_shard); the others take a few seconds.
_SHARD_COSTS = {"n3": 5, "n2_col_tail": 7}


def _geometry_param(geometry):
    cost = _SHARD_COSTS.get(geometry[0])
    marks = [pytest.mark.rocke_shard_cost(cost)] if cost else []
    return pytest.param(geometry, id=geometry[0], marks=marks)


def _spec(problem: dict, knobs: dict, l64: bool) -> DirectWgradTiledSpec:
    kw = dict(groups=1, cpg=64, kpg=128, KH=3, KW=3, PAD=1, stride=1, dtype="bf16")
    kw.update(problem)
    spec = DirectWgradTiledSpec(problem=DirectConvProblem(**kw), l64=l64, **knobs)
    ok, why = is_valid_wgrad_tiled_spec(spec)
    assert ok, why
    return spec


def _params(spec: DirectWgradTiledSpec) -> dict:
    """NHWC dY / X / dW kernargs of the spec's problem (packed)."""
    p = spec.problem
    c, k = p.total_c, p.total_k
    values = {
        "A_bytes": 2 * p.N * p.Ho * p.Wo * k,
        "B_bytes": 2 * p.N * p.H * p.W * c,
        "D_bytes": 4 * k * p.KH * p.KW * p.cpg,
        "p_N": p.N,
        "p_Hi": p.H,
        "p_Wi": p.W,
        "p_Ho": p.Ho,
        "p_Wo": p.Wo,
        "p_groups": p.groups,
        "p_total_c": c,
        "p_total_k": k,
        "p_dY_stride_n": p.Ho * p.Wo * k,
        "p_dY_stride_ho": p.Wo * k,
        "p_dY_stride_wo": k,
        "p_X_stride_n": p.H * p.W * c,
        "p_X_stride_hi": p.W * c,
        "p_X_stride_wi": c,
    }
    return {f"%{name}": v for name, v in values.items()}


def _dma_bytes(spec: DirectWgradTiledSpec):
    """(tensor, block, thread, loop iterations, absolute byte or None) of every
    dY / X DMA: None when the lane offset is outside its descriptor's range."""
    kernel = build_direct_wgrad_tiled(spec, arch="gfx950")
    dmas = {
        id(op)
        for op in walk_ops(kernel.body)
        if op.name == "tile.async_buffer_load_lds"
    }
    assert dmas
    walk = path_walk(lambda op: id(op) in dmas, "a dY / X DMA")
    params = _params(spec)
    (blocks, _, _), (threads, _, _) = spec.launch_geometry()
    out = []
    for bx in range(blocks):
        for tid in range(threads):
            thread = IntegerThread(params, (bx, 0, 0), tid)

            def visit(op, th, loops, bx=bx, tid=tid):
                rsrc = op.operands[0].op
                assert rsrc.name == "tile.buffer_rsrc"
                base, records = rsrc.operands[0], th.value(rsrc.operands[1])
                base_off = 0
                if base.op is not None and base.op.name == "tile.global_ptr_offset":
                    base_off = th.value(base.op.operands[1])
                    base = base.op.operands[0]
                voff = th.value(op.operands[2]) & _U32
                byte = base_off + voff if voff < records else None
                iters = tuple(i for _, i in loops)
                out.append((base.name, bx, tid, iters, byte))

            walk(kernel.body, thread, visit)
    return out


@pytest.mark.parametrize("geometry", [_geometry_param(g) for g in _GEOMETRIES])
def test_l64_dmas_the_bytes_of_the_absolute_addressing(geometry):
    _, problem, knobs = geometry
    on = _spec(problem, knobs, l64=True)
    off = dataclasses.replace(on, l64=False)
    got = _dma_bytes(on)
    want = _dma_bytes(off)
    assert len(got) == len(want) > 0
    # Both tensors are reached, and some lanes are in range.
    assert {r[0] for r in want} == {"%A", "%B"}
    assert any(r[4] is not None for r in want)
    assert got == want


def test_l64_rebases_past_the_first_image():
    """The comparison is not vacuous: with several images the l64 kernel's lane
    offsets differ from the absolute ones (the base carries the image)."""
    _, problem, knobs = _GEOMETRIES[0]
    on = _spec(problem, knobs, l64=True)
    kernel = build_direct_wgrad_tiled(on, arch="gfx950")
    assert any(op.name == "tile.global_ptr_offset" for op in walk_ops(kernel.body))
