# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for the label-carried knobs of the tiled direct wgrad
(``direct_wgrad_tiled``): ``cw`` (split count planned from the runtime shape),
``seg_tail`` (even cover of a fixed-rows strip), ``q2t`` (tight two-group
ping-pong), ``kpad`` (fewer output channels than one wave tile), ``nhw_cap`` /
``nhw_floor`` (launch-only bounds), ``ndy`` / ``ndyw`` (dY read in place from
its NCHW tensor, the segment's dY planes) and ``sf_rot`` / ``sf_per`` (the
rotating partial flush into the block's slab and its period).

CPU: each knob's validator rule, its kernel-name mark, the split planner
against a brute force, the LDS footprint of the dY planes. GPU (gfx950): each
knob on a small layer, the dW (the slabs summed on the host for ``slab``)
against a float64 numpy reference of the stored operands.

Run:
    PYTHONPATH=rocke/platform/python:rocke/library python -m pytest \\
        rocke/library/tests/test_direct_wgrad_tiled_knobs.py -v
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from rocke.numeric import storage
from rocke.numeric.compare import peak_relative_error
from rocke.runtime.device_array import DeviceArray
from rocke.tests.gpu import current_device_arch_in

from kernels.common.conv_abi import conv_direct_args_signature
from kernels.common.conv_args import ConvArgs
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_wgrad_tiled import (
    CW_MAX_SPLITS,
    CW_SLAB_ELEMS,
    DirectWgradTiledSpec,
    build_direct_wgrad_tiled,
    cell_walk_splits,
    is_valid_wgrad_tiled_spec,
)

from ._direct_conv_numeric import direct_wgrad_reference, stored_uniform

_Q2 = dict(q_groups=2, pingpong=True, waves_k=2, wave_k16=1, prefetch=3)
_AUTO = dict(row_tail=True, rows_per_seg=0)


def _wp(**over) -> DirectConvProblem:
    kw = dict(
        N=2, H=16, W=32, groups=1, cpg=64, kpg=64, KH=3, KW=3, PAD=1, stride=1,
        dtype="bf16",
    )  # fmt: skip
    kw.update(over)
    return DirectConvProblem(**kw)


# One layer per knob (the parity configs of conv_direct_grouped_emit.py
# 467..487 that both engines build).
_CASES = {
    "cw_auto": dict(problem=_wp(H=13), slab=True, cw=True, target_blocks=64, **_AUTO),
    "cw_rows": dict(
        problem=_wp(H=40, dtype="fp16"), slab=True, cw=True, rows_per_seg=12
    ),
    "seg_tail": dict(problem=_wp(H=30), rows_per_seg=12, seg_tail=True),
    "cw_seg_tail": dict(
        problem=_wp(H=40, dtype="fp16"),
        slab=True,
        cw=True,
        rows_per_seg=12,
        seg_tail=True,
    ),
    "q2t_cw": dict(
        problem=_wp(N=8, H=13),
        slab=True,
        cw=True,
        q2t=True,
        target_blocks=64,
        **_Q2,
        **_AUTO,
    ),
    "q2t_cw_seg_tail": dict(
        problem=_wp(H=30),
        slab=True,
        cw=True,
        q2t=True,
        rows_per_seg=12,
        seg_tail=True,
        **_Q2,
    ),
    "q2t": dict(problem=_wp(), q2t=True, rows_per_seg=12, **_Q2),
    "kpad": dict(problem=_wp(kpg=8), kpad=True, waves_k=1, wave_k16=1, rows_per_seg=12),
    "nhw_bounds": dict(problem=_wp(), nhw_cap=4096, nhw_floor=1024, rows_per_seg=12),
    "ndy": dict(problem=_wp(), ndy=True, rows_per_seg=12),
    "ndyw": dict(problem=_wp(H=8, dtype="fp16"), ndy=True, ndyw=8, **_AUTO),
    "ndyw_q2": dict(problem=_wp(H=8), ndy=True, ndyw=8, **_Q2, **_AUTO),
    "sf_rot": dict(problem=_wp(H=13), slab=True, sf_rot=2, pingpong=True, **_AUTO),
    "sf_per": dict(
        problem=_wp(H=30, dtype="fp16"),
        slab=True,
        sf_rot=4,
        sf_per=3,
        pingpong=True,
        rows_per_seg=12,
    ),
    "sf_rot_q2": dict(problem=_wp(H=13), slab=True, sf_rot=3, **_Q2, **_AUTO),
    "sf_per_q2_seg_tail": dict(
        problem=_wp(H=30),
        slab=True,
        sf_rot=2,
        sf_per=2,
        rows_per_seg=12,
        seg_tail=True,
        **_Q2,
    ),
}


def _spec(case: str) -> DirectWgradTiledSpec:
    return DirectWgradTiledSpec(**_CASES[case])


# --------------------------------------------------------------------------- CPU


@pytest.mark.parametrize("case", sorted(_CASES))
def test_every_case_is_valid(case):
    ok, why = is_valid_wgrad_tiled_spec(_spec(case))
    assert ok, why


@pytest.mark.parametrize(
    "over, message",
    [
        (dict(cw=True), "cw plans the split count: needs slab"),
        (dict(nhw_cap=-1), "nhw_cap / nhw_floor must be >= 0"),
        (dict(nhw_cap=64, nhw_floor=64), "nhw_floor must be below nhw_cap"),
        (
            dict(q2t=True, q_groups=2, waves_k=2, wave_k16=1),
            "q2t: the q_groups 2 ping-pong",
        ),
        (dict(sf_rot=2, pingpong=True), "sf_rot adds into the block's own slab"),
        (dict(sf_per=2), "sf_per: >= 0, a period of the sf_rot flush"),
        (dict(slab=True, sf_rot=5, pingpong=True), "sf_rot must divide"),
        (dict(seg_tail=True, row_tail=True, rows_per_seg=0), "seg_tail needs a fixed"),
        (dict(ndyw=8, row_tail=True, rows_per_seg=0), "ndyw: needs ndy"),
        (dict(ndy=True, l64=True), "ndy: not with gpack / l64 / kpad"),
        (dict(kpad=True), "kpad: ungrouped, one wave along K"),
    ],
    ids=lambda v: str(v)[:40],
)
def test_validator_refuses_each_bad_knob(over, message):
    kw = dict(problem=_wp(), rows_per_seg=12)
    kw.update(over)
    ok, why = is_valid_wgrad_tiled_spec(DirectWgradTiledSpec(**kw))
    assert not ok
    assert message in why, why


@pytest.mark.parametrize(
    "case, mark",
    [
        ("cw_rows", "cw"),
        ("seg_tail", "stl"),
        ("q2t", "q2t"),
        ("kpad", "kp"),
        ("ndy", "ndy"),
        ("ndyw", "ndyw8"),
        ("sf_rot", "sfr2"),
        ("sf_per", "sfp3"),
    ],
)
def test_kernel_name_marks_each_knob(case, mark):
    assert mark in _spec(case).kernel_name().split("_"), _spec(case).kernel_name()


def test_launch_only_bounds_keep_the_plain_binary():
    plain = DirectWgradTiledSpec(problem=_wp(), rows_per_seg=12)
    assert _spec("nhw_bounds").kernel_name() == plain.kernel_name()


def _brute_cell_walk(tiles, seg_iters, dw_elems, slots):
    most = min(seg_iters, CW_MAX_SPLITS, max(1, CW_SLAB_ELEMS // max(dw_elems, 1)))
    cost = {s: -(-tiles * s // slots) * -(-seg_iters // s) for s in range(1, most + 1)}
    return min(cost, key=lambda s: (cost[s], s))


@pytest.mark.parametrize(
    "tiles, seg_iters, dw_elems, slots",
    list(
        itertools.product(
            (1, 3, 16, 70), (1, 5, 32, 200), (9 * 64 * 64, 1 << 24), (64, 256)
        )
    ),
)
def test_cell_walk_splits_is_the_fewest_rounds(tiles, seg_iters, dw_elems, slots):
    assert cell_walk_splits(tiles, seg_iters, dw_elems, slots) == _brute_cell_walk(
        tiles, seg_iters, dw_elems, slots
    )


def test_cw_splits_follow_the_shape():
    spec = _spec("cw_rows")
    p = spec.problem
    assert spec.n_splits() == cell_walk_splits(
        spec.n_channel_tiles(),
        -(-spec.n_segments() // spec.q_groups),
        p.total_k * p.KH * p.KW * p.cpg,
        spec.target_blocks,
    )


def test_ndyw_planes_replace_the_dy_ring():
    spec = _spec("ndyw")
    ik, ic = spec.dma_instrs()
    plain = DirectWgradTiledSpec(problem=spec.problem, ndy=True, **_AUTO)
    planes = spec.q_groups * spec.n_waves * spec.ndyw_instrs() * 64 * 8 * 2
    ring_dy = spec.n_buffers * spec.q_groups * spec.n_waves * ik * 64 * 8 * 2
    assert spec.lds_bytes() == plain.lds_bytes() - ring_dy + planes


def test_q2t_reduces_every_groups_slice():
    assert _spec("q2t").red_slices() == 2
    plain = DirectWgradTiledSpec(problem=_wp(), rows_per_seg=12, **_Q2)
    assert plain.red_slices() == 1


# --------------------------------------------------------------------------- GPU


def _run(spec: DirectWgradTiledSpec, x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """One launch of ``spec``; returns dW (the slabs summed for ``slab``) as host
    floats. dY goes NCHW for ``ndy``."""
    from rocke import compile_kernel
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    p = spec.problem
    art = compile_kernel(build_direct_wgrad_tiled(spec, arch="gfx950"), arch="gfx950")
    k_shape = (p.total_k, p.KH, p.KW, p.cpg)
    n_dw = int(np.prod(k_shape))
    if spec.slab:
        # Every slab element is stored (or, with sf_rot, zeroed by its block
        # first): start the scratch as NaNs.
        d0 = np.full(spec.n_splits() * n_dw, np.nan, np.float32)
    else:
        d0 = np.zeros(n_dw, np.float32)
    dy_dev = np.ascontiguousarray(dy.transpose(0, 3, 1, 2)) if spec.ndy else dy
    bufs = [
        DeviceArray(dy_dev, p.dtype),
        DeviceArray(x, p.dtype),
        DeviceArray(d0, "fp32"),
    ]
    values = ConvArgs.from_problem(p, direction="wgrad").to_launch_values(
        *(b.data_ptr() for b in bufs), *(b.nbytes for b in bufs)
    )
    grid, block = spec.launch_geometry()
    KernelLauncher(
        hsaco=art.hsaco,
        kernel_name=art.kernel_name,
        signature=conv_direct_args_signature(p.dtype, direction="wgrad", spec=spec),
    )(values, config=LaunchConfig(grid=grid, block=block, fence=True))
    out = bufs[2].read().reshape(-1, *k_shape)
    return out.sum(axis=0)


@pytest.mark.gpu
@pytest.mark.parametrize("case", sorted(_CASES))
def test_wgrad_matches_the_reference(case):
    current_device_arch_in(("gfx950",), subject="the tiled wgrad knobs")
    spec = _spec(case)
    p = spec.problem
    rng = np.random.default_rng(0)
    x = stored_uniform(rng, (p.N, p.H, p.W, p.total_c), p.dtype)
    dy = stored_uniform(rng, (p.N, p.Ho, p.Wo, p.total_k), p.dtype)
    dw = _run(spec, x, dy)
    ref = direct_wgrad_reference(
        p, storage.decode(x, p.dtype), storage.decode(dy, p.dtype)
    )
    assert not np.isnan(dw).any()
    tol = 2e-2 if p.dtype == "bf16" else 5e-3
    assert peak_relative_error(dw, ref, floor=1.0) < tol
