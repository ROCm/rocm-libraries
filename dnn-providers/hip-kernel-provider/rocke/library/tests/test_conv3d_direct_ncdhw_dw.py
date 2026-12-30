# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native-NCDHW depthwise 3-D convolution: host checks (CPU only).

The builder is executed op by op on the numpy model of the 2-D depthwise tests
and compared with a reference on odd extents, partial tiles and partial volume
groups; the packaged instances of the gfx950 conv AOT engines are read back.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from builders.common.convolution3d_ncdhw_dw import (
    INSTANCES_GFX942,
    Gfx950Conv3dDwAotSpec,
    conv3d_dw_instance_id,
    supports_gfx950_conv3d_ncdhw_dw_aot,
)
from kernels.common import conv3d_direct_ncdhw_dw as dw3
from tests.test_conv_direct_nchw_dw_bwd import _WgradBuilder

_DESCRIPTORS = (
    Path(__file__).resolve().parents[3]
    / "src/engines/kernel_ingestor_engine/descriptors/rocKE"
)


class _Builder(_WgradBuilder):
    def _store(self, rsrc, voff, soff, val):
        off = np.where(self._active(), voff + soff, -1)
        super()._store(rsrc, off, 0, val)

    buffer_store_f16 = _store
    buffer_store_bf16 = _store


def _taps(p):
    return [np.unravel_index(t, p.filt) for t in range(int(np.prod(p.filt)))]


def _at(p, k):
    """The slices of the padded X the outputs read through tap ``k``."""
    return (slice(None), slice(None)) + tuple(
        slice(t, t + s * o, s) for t, s, o in zip(k, p.stride, p.out_dhw)
    )


def _pad(p, x):
    return np.pad(x, ((0, 0), (0, 0)) + tuple((q, q) for q in p.pad))


def _reference(p, direction, x, w, y):
    xp = _pad(p, x)
    if direction == "fwd":
        return sum(
            w[(slice(None), 0) + k][None, :, None, None, None] * xp[_at(p, k)]
            for k in _taps(p)
        )
    if direction == "wgrad":
        out = np.zeros_like(w)
        for k in _taps(p):
            out[(slice(None), 0) + k] = (y * xp[_at(p, k)]).sum(axis=(0, 2, 3, 4))
        return out
    out = np.zeros_like(xp)
    for k in _taps(p):
        out[_at(p, k)] += w[(slice(None), 0) + k][None, :, None, None, None] * y
    return out[
        (slice(None), slice(None))
        + tuple(slice(q, q + e) for q, e in zip(p.pad, p.in_dhw))
    ]


def _run(spec, x, w, y):
    p = spec.problem
    a, b, out = {"fwd": (x, w, y), "dgrad": (y, w, x), "wgrad": (y, x, w)}[
        spec.direction
    ]
    d = np.full(out.size, np.nan, dtype=np.float32)
    bufs = {"A": a.ravel(), "B": b.ravel(), "D": d}
    values = (2 * a.size, 2 * b.size, 2 * d.size, p.N, p.C, *p.in_dhw, *p.out_dhw)
    args = dict(zip(dw3.ARG_NAMES[3:], values))
    gx, gy, _ = spec.grid()
    orig = dw3.IRBuilder
    try:
        for by in range(gy):
            for bx in range(gx):
                dw3.IRBuilder = _Builder(
                    spec.threads_per_block, bx, args, bufs, p.dtype, by
                )
                dw3.build_direct_conv3d_ncdhw_dw(spec)
    finally:
        dw3.IRBuilder = orig
    assert not np.isnan(d).any(), "unwritten outputs"
    return d.reshape(out.shape)


def _check(spec):
    ok, why = dw3.is_valid_direct_ncdhw_dw_spec(spec)
    assert ok, why
    p = spec.problem
    rng = np.random.default_rng(0)
    x = rng.integers(-4, 5, (p.N, p.C, *p.in_dhw)).astype(np.float32)
    w = rng.integers(-3, 4, (p.C, 1, *p.filt)).astype(np.float32)
    y = rng.integers(-3, 4, (p.N, p.C, *p.out_dhw)).astype(np.float32)
    np.testing.assert_array_equal(
        _run(spec, x, w, y), _reference(p, spec.direction, x, w, y)
    )


@pytest.mark.parametrize("dhw", [(5, 7, 9), (4, 6, 8), (1, 2, 1)])
@pytest.mark.parametrize("stride", [(1, 1, 1), (2, 2, 2), (1, 2, 2)])
@pytest.mark.parametrize("direction", ["fwd", "dgrad"])
def test_model_matches_reference(direction, stride, dhw):
    p = dw3.Conv3dDwProblem(2, 5, *dhw, stride=stride)
    vec = 8 if direction == "dgrad" and stride[2] == 2 else 4
    _check(
        dw3.DirectNcdhwDwSpec(
            p,
            direction,
            tile_d=4,
            tile_h=4,
            tile_w=8,
            deps=2,
            rows=2,
            vec=vec,
            planes=8 * vec // 4,
        )
    )


@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("split_z", [False, True])
@pytest.mark.parametrize("stride", [(1, 1, 1), (2, 2, 2)])
def test_wgrad_model_matches_reference(stride, split_z, prefetch):
    # One work unit (the model's loop runs at most once).
    p = dw3.Conv3dDwProblem(2, 3, *(3 * s for s in stride), stride=stride)
    _check(
        dw3.DirectNcdhwDwSpec(
            p,
            "wgrad",
            tile_d=4,
            tile_h=8,
            tile_w=8,
            deps=1,
            rows=1,
            vec=4,
            planes=2,
            split_z=split_z,
            prefetch=prefetch,
        )
    )


def _packaged(arch="gfx950"):
    for d in ("fwd", "dgrad", "wgrad"):
        for name in ("ncdhw_dw_fp16", "ncdhw_dw_v2_fp16"):
            path = (
                _DESCRIPTORS
                / f"{arch}_conv_{d}_aot/{arch}_conv_{d}_aot_{name}.kdp.json"
            )
            if not path.exists():
                continue
            for kernel in json.loads(path.read_text())["kernelDescriptors"]:
                yield d, kernel


@pytest.mark.parametrize("arch", ("gfx950", "gfx942"))
def test_packaged_instances(arch):
    seen = []
    for direction, kernel in _packaged(arch):
        spec = Gfx950Conv3dDwAotSpec(**kernel["kernel_source"]["spec"])
        ok, why = supports_gfx950_conv3d_ncdhw_dw_aot(spec, arch=arch)
        assert ok, why
        kernel_spec = spec.kernel_spec()
        assert kernel_spec.direction == direction
        assert conv3d_dw_instance_id(kernel_spec) == spec.instance_id
        assert kernel["metadata"]["instance_id"] == spec.instance_id
        seen.append(spec.instance_id)
    assert len(seen) == len(set(seen)) == len(list(_packaged(arch))) > 0
    if arch == "gfx942":
        assert tuple(seen) == INSTANCES_GFX942


def test_the_kernel_reads_its_extents_at_run_time():
    from dataclasses import replace

    from rocke.core.ir_print import print_ir

    for _, kernel in (*_packaged(), *_packaged("gfx942")):
        spec = Gfx950Conv3dDwAotSpec(**kernel["kernel_source"]["spec"]).kernel_spec()
        other = replace(spec, problem=replace(spec.problem, N=1, C=7, D=9, H=40, W=33))
        assert print_ir(dw3.build_direct_conv3d_ncdhw_dw(spec)) == print_ir(
            dw3.build_direct_conv3d_ncdhw_dw(other)
        )


def test_refusals():
    p = dw3.Conv3dDwProblem(1, 4, 8, 8, 8)
    for kw, why in (
        (dict(split_z=True), "split_z"),
        (dict(prefetch=True), "prefetch"),
        (dict(vec=2), "vec"),
        (dict(planes=5, tile_w=8, tile_h=2), "whole wave64"),
        (dict(planes=8), "too many threads"),
    ):
        ok, msg = dw3.is_valid_direct_ncdhw_dw_spec(dw3.DirectNcdhwDwSpec(p, **kw))
        assert not ok and why in msg, msg
    assert not supports_gfx950_conv3d_ncdhw_dw_aot(Gfx950Conv3dDwAotSpec("x"))[0]
