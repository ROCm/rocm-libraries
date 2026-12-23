# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native-NCHW depthwise dgrad / wgrad (``direct_nchw_dw_{dgrad,wgrad}``):
host checks.

CPU only. As for the forward (test_conv_direct_nchw_dw_fwd), the builders are
executed op by op on a numpy model of one workgroup with the buffer
resources' out-of-bounds rule and compared with a reference: the dgrad's
stride-phase gather (window origin, per-output taps, alignment) and the
wgrad's unit decode, window staging, dY masking, butterfly / LDS reduction and
partial-slot layout (folded here as ``direct_wgrad_fold`` does). The model
runs a loop body once, so the wgrad cases take one unit per partition (the
partition count is the unit count). Validation, the AOT grid, the fold helper
job, selection, plans and shape invariance too. GPU runs live in the harness.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from kernels.common import conv_direct_nchw_dw_bwd as dwb
from kernels.common import conv_direct_nchw_dw_fwd as dw
from kernels.common.conv_args import ConvArgs
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.conv import direct_aot_jobs as daj
from kernels.conv.direct_variants import (
    DIRECT_NCHW_DGRAD,
    DIRECT_NCHW_DW_DGRAD,
    DIRECT_NCHW_DW_WGRAD,
    DIRECT_NCHW_WGRAD,
    DIRECT_WGRAD_FOLD,
    DIRECT_WGRAD_FOLDED,
    PER_AXIS_PAD_VARIANTS,
    direct_spec_for_problem,
    make_direct_spec,
    validate_direct_spec,
    variant_layout,
)
from tests import _direct_nchw_numeric as dnum
from tests import _nchw_conv_ref as nref
from tests.test_conv_direct_nchw_dw_fwd import _FakeBuilder

_ARCH = "gfx950"


def _problem(**kw) -> DirectConvProblem:
    shape = dict(N=2, H=13, W=19, groups=6, cpg=1, kpg=1, KH=3, KW=3, PAD=1)
    shape.update(kw)
    return DirectConvProblem(**shape)


# ---------------------------------------------------------------------------
# numpy model: the forward's fake builder plus the wgrad's loop, cross-lane
# and global-store ops
# ---------------------------------------------------------------------------


class _Loop:
    def __init__(self, fb, lo, hi, inits):
        trip = int(hi - lo)
        assert trip in (0, 1), "the model runs one unit per partition"
        self.fb, self.lo, self.trip, self.inits = fb, lo, trip, inits
        self.yielded = None

    def __enter__(self):
        self.fb.loops.append(self)
        return self.lo, list(self.inits)

    def __exit__(self, *exc):
        self.fb.loops.pop()
        return False

    @property
    def results(self):
        return self.yielded if self.trip else self.inits


class _Masked:
    def __init__(self, fb, cond):
        self.fb = fb
        self.cond = np.broadcast_to(np.asarray(cond, dtype=bool), (fb.T,))

    def __enter__(self):
        self.fb.masks.append(self.cond)

    def __exit__(self, *exc):
        self.fb.masks.pop()
        return False


class _WgradBuilder(_FakeBuilder):
    def __init__(self, threads, block_id, args, buffers, dtype, block_y=0):
        super().__init__(threads, block_id, args, buffers, dtype)
        self.bid_y, self.loops, self.masks = block_y, [], []

    def block_id_y(self):
        return np.int64(self.bid_y)

    smin = staticmethod(lambda a, b: np.minimum(a, b))
    cmp_eq = staticmethod(lambda a, b: np.asarray(a == b))

    @staticmethod
    def fadd(a, b):
        return np.asarray(a + b, dtype=np.float32)

    def scf_for_iter(self, lo, hi, step, iter_args, **_):
        assert int(step) == 1
        return _Loop(self, lo, hi, [v for _, v in iter_args])

    def scf_yield(self, *vals):
        self.loops[-1].yielded = list(vals)

    def scf_if(self, cond):
        return _Masked(self, cond)

    def warp_shuffle_xor(self, v, m):
        assert 1 <= m <= 16
        v = np.broadcast_to(v, (self.T,))
        return v[np.arange(self.T) ^ m]

    def _active(self):
        act = np.ones(self.T, dtype=bool)
        for m in self.masks:
            act &= m
        return act

    def smem_store_vN(self, lds, indices, val, n):
        assert n == 1
        act = self._active()
        idx = np.broadcast_to(indices[1], (self.T,))[act]
        assert idx.size == 0 or (idx.min() >= 0 and idx.max() < lds.data.size)
        lds.data[idx] = np.broadcast_to(val, (self.T,))[act]

    def smem_load_vN(self, lds, row, idx, *, dtype, n):
        # Lanes outside an scf_if do not read.
        idx = np.where(self._active(), np.broadcast_to(idx, (self.T,)), 0)
        return super().smem_load_vN(lds, row, idx, dtype=dtype, n=n)

    def global_store(self, ptr, idx, val, align=1):
        act = self._active()
        idx = np.broadcast_to(idx, (self.T,))[act]
        assert len(set(idx.tolist())) == len(idx), "two lanes store one slot"
        assert idx.size == 0 or (idx.min() >= 0 and idx.max() < ptr.size)
        assert np.isnan(ptr[idx]).all(), "slot stored twice"
        ptr[idx] = np.broadcast_to(val, (self.T,))[act]


def _run_dgrad(spec, dy: np.ndarray, w: np.ndarray) -> np.ndarray:
    p = spec.problem
    dx = np.full(p.N * p.total_c * p.H * p.W, np.nan, dtype=np.float32)
    bufs = {"A": dy.ravel().astype(np.float32), "B": w.ravel().astype(np.float32)}
    bufs["D"] = dx
    args = ConvArgs.from_problem(p, direction="fwd").to_launch_values(
        1, 2, 3, 2 * dy.size, 2 * w.size, 2 * dx.size
    )
    orig = dw.IRBuilder
    try:
        for bid in range(spec.grid()[0]):
            dw.IRBuilder = _FakeBuilder(
                spec.threads_per_block, bid, args, bufs, p.dtype
            )
            dwb.build_direct_conv_nchw_dw_dgrad(spec, _ARCH)
    finally:
        dw.IRBuilder = orig
    return dx.reshape(p.N, p.total_c, p.H, p.W)


def _run_wgrad(spec, x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """The pass on every workgroup, then the fold of its partial slots."""
    p = spec.problem
    gx, gy, _ = spec.grid()
    assert gy == spec.n_units(), "one unit per partition in the model"
    ws = np.full(spec.workspace_bytes() // 4, np.nan, dtype=np.float32)
    bufs = {"A": dy.ravel().astype(np.float32), "B": x.ravel().astype(np.float32)}
    bufs["D"] = ws
    args = ConvArgs.from_problem(p, direction="wgrad").to_launch_values(
        1, 2, 3, 2 * dy.size, 2 * x.size, ws.nbytes
    )
    orig = dwb.IRBuilder
    try:
        for by in range(gy):
            for bx in range(gx):
                dwb.IRBuilder = _WgradBuilder(
                    spec.threads_per_block, bx, args, bufs, p.dtype, by
                )
                dwb.build_direct_conv_nchw_dw_wgrad(spec, _ARCH)
    finally:
        dwb.IRBuilder = orig
    assert not np.isnan(ws).any(), "unwritten partial slots"
    # direct_wgrad_fold: dW[c, tap] = sum_part ws[part][tap][c].
    slots = ws.reshape(gy, spec.taps, p.total_c)
    return slots.sum(axis=0).T.reshape(p.total_c, 1, p.KH, p.KW)


def _ref_dgrad(p: DirectConvProblem, dy: np.ndarray, w: np.ndarray) -> np.ndarray:
    return dnum.nchw_dgrad_reference(p, dy, w)


def _ref_wgrad(p: DirectConvProblem, x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    return dnum.nchw_wgrad_reference(p, x, dy)


def _data(p: DirectConvProblem):
    rng = np.random.default_rng(0)
    x = rng.integers(-4, 5, (p.N, p.total_c, p.H, p.W)).astype(np.float32)
    w = rng.integers(-3, 4, (p.total_c, 1, p.KH, p.KW)).astype(np.float32)
    dy = rng.integers(-3, 4, (p.N, p.total_c, p.Ho, p.Wo)).astype(np.float32)
    return x, w, dy


def _check_dgrad(p: DirectConvProblem, knobs: dict) -> None:
    spec = make_direct_spec(DIRECT_NCHW_DW_DGRAD, p, knobs, 64)
    ok, why = validate_direct_spec(DIRECT_NCHW_DW_DGRAD, spec, _ARCH)
    assert ok, why
    _, w, dy = _data(p)
    got = _run_dgrad(spec, dy, w)
    assert not np.isnan(got).any(), "unwritten outputs"
    np.testing.assert_array_equal(got, _ref_dgrad(p, dy, w))


def _check_wgrad(p: DirectConvProblem, knobs: dict) -> None:
    spec = make_direct_spec(DIRECT_NCHW_DW_WGRAD, p, knobs, 64)
    # One unit per partition (see the module docstring).
    spec = replace(spec, target_blocks=p.total_c * spec.n_units())
    ok, why = validate_direct_spec(DIRECT_NCHW_DW_WGRAD, spec, _ARCH)
    assert ok, why
    x, _, dy = _data(p)
    np.testing.assert_array_equal(_run_wgrad(spec, x, dy), _ref_wgrad(p, x, dy))


_SHAPES = [
    dict(),  # 3x3 s1 p1, odd extents, 12 planes (partial plane group)
    dict(stride=2, H=14, W=17),
    dict(stride=2, H=13, W=18, PAD=0),
    dict(KH=5, KW=5, PAD=2, stride=2, H=9, W=11, groups=5),
    dict(KH=5, KW=5, PAD=2, H=8, W=9, groups=3),
    dict(KH=7, KW=7, PAD=3, H=7, W=7, N=1, groups=3),
    dict(KH=7, KW=7, PAD=0, H=9, W=8, N=1, groups=4),
    dict(KH=1, KW=7, PAD=0, pad_w=3, H=1, W=21, N=3, groups=2),
    dict(KH=3, KW=3, PAD=2, pad_w=0, H=6, W=10, N=1, groups=2, stride=2),
]

_SMALL_DGRAD_KNOBS = (
    dict(tile_h=4, tile_w=8, rows=2, vec=8, planes=32),
    dict(tile_h=4, tile_w=16, rows=2, vec=8, planes=16),
    dict(tile_h=8, tile_w=8, rows=2, vec=8, planes=16),
)


@pytest.mark.parametrize("knobs", _SMALL_DGRAD_KNOBS)
@pytest.mark.parametrize("shape", _SHAPES)
def test_dgrad_model_matches_reference(shape, knobs):
    _check_dgrad(_problem(**shape), knobs)


@pytest.mark.parametrize("shape", [s for s in _SHAPES if s.get("stride", 1) == 1])
def test_dgrad_model_stride1_vec4(shape):
    _check_dgrad(_problem(**shape), dict(tile_h=4, tile_w=8, rows=1, vec=4, planes=16))


_SMALL_WGRAD_KNOBS = (
    dict(tile_h=4, tile_w=8, rows=2, vec=4, planes=16),
    dict(tile_h=2, tile_w=16, rows=1, vec=8, planes=16),
    dict(tile_h=8, tile_w=8, rows=2, vec=4, planes=8),
)


@pytest.mark.parametrize("knobs", _SMALL_WGRAD_KNOBS)
@pytest.mark.parametrize("shape", _SHAPES)
def test_wgrad_model_matches_reference(shape, knobs):
    _check_wgrad(_problem(**shape), knobs)


@pytest.mark.parametrize(
    "variant,caps_i", [(DIRECT_NCHW_DW_DGRAD, i) for i in range(6)]
)
def test_dgrad_model_grid_geometries(variant, caps_i):
    """Every cached dgrad geometry of a caps row on a shape that leaves a
    partial tile in both axes and a partial plane group."""
    caps = daj.DIRECT_NCHW_CAPABILITIES[variant][1][caps_i]
    for knobs in daj._knob_grid(variant, _ARCH, "fp16", caps):
        if knobs.get("dot2") or knobs.get("mfma"):
            continue  # the opt-in paths: GPU-checked (test_gpu_dgrad_*)
        th, tw, planes = knobs["tile_h"], knobs["tile_w"], knobs["planes"]
        p = _problem(
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            stride=caps.stride,
            H=th + 3,
            W=tw + 5,
            N=1,
            groups=planes + 1,
        )
        _check_dgrad(p, knobs)


@pytest.mark.parametrize("caps_i", range(8))
def test_wgrad_model_grid_geometries(caps_i):
    caps = daj.DIRECT_NCHW_CAPABILITIES[DIRECT_NCHW_DW_WGRAD][1][caps_i]
    for knobs in daj._knob_grid(DIRECT_NCHW_DW_WGRAD, _ARCH, "fp16", caps):
        th, tw, planes = knobs["tile_h"], knobs["tile_w"], knobs["planes"]
        S = caps.stride
        p = _problem(
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            pad_w=caps.pad_w,
            stride=S,
            H=1 if caps.KH == 1 else S * th + caps.KH + 1,
            W=S * tw + caps.KW + 3,
            N=planes + 1,
            groups=2,
        )
        _check_wgrad(p, knobs)


def test_dgrad_window_math():
    """The stride-1 dgrad is the rotated-filter forward: same window, the
    paddings mirrored; at stride 2 every output gathers its phase's taps."""
    for KH, PAD in ((3, 1), (5, 2), (7, 3), (7, 0), (3, 0)):
        p = _problem(KH=KH, KW=KH, PAD=PAD, H=20, W=20)
        spec = dwb.DirectNchwDwDgradSpec(problem=p)
        assert spec.win_y0 == PAD - KH + 1
        assert spec.win_h == spec.tile_h + KH - 1
        assert spec.seg == spec.vec + KH - 1
        assert spec.thread_rows == spec.rows + KH - 1
    p = _problem(stride=2, H=20, W=20)
    spec = dwb.DirectNchwDwDgradSpec(problem=p, vec=8)
    assert (spec.win_y0, spec.x_row_step, spec.x_col_step) == (0, 1, 4)
    assert spec.win_h == 9 and spec.win_w == 17


# ---------------------------------------------------------------------------
# validation / grid / selection
# ---------------------------------------------------------------------------


def test_validation_refusals():
    dg = dict(tile_h=16, tile_w=32, rows=2, vec=8, planes=4)
    for prob, why in (
        (_problem(cpg=2, kpg=2), "depthwise"),
        (_problem(stride=3), "stride"),
        (_problem(dil_h=2, dil_w=2), "dilation"),
        (_problem(dtype="fp32"), "dtype"),
        (_problem(N=4096, groups=1024, H=512, W=512), "masked-access"),
    ):
        for cls, knobs in (
            (dwb.DirectNchwDwDgradSpec, dg),
            (dwb.DirectNchwDwWgradSpec, dict(dg, vec=4)),
        ):
            ok, msg = dw.is_valid_direct_nchw_dw_fwd_spec(
                cls(problem=prob, **knobs), _ARCH
            )
            assert not ok and why in msg, (cls, prob, msg)
    s2 = _problem(stride=2)
    for knobs, why in (
        (dict(dg, vec=4), "vec / stride"),
        (dict(dg, rows=1), "a multiple of the stride"),
    ):
        ok, msg = dw.is_valid_direct_nchw_dw_fwd_spec(
            dwb.DirectNchwDwDgradSpec(problem=s2, **knobs), _ARCH
        )
        assert not ok and why in msg, (knobs, msg)
    ok, msg = dw.is_valid_direct_nchw_dw_fwd_spec(
        dwb.DirectNchwDwWgradSpec(problem=_problem(), target_blocks=0), _ARCH
    )
    assert not ok and "target_blocks" in msg
    for opt in ("dot2", "mfma"):
        ok, msg = dw.is_valid_direct_nchw_dw_fwd_spec(
            dwb.DirectNchwDwWgradSpec(problem=_problem(), **{opt: True}), _ARCH
        )
        assert not ok and "no dot2 / mfma path" in msg, (opt, msg)


def test_layout_per_axis_padding_and_fold():
    for v in (DIRECT_NCHW_DW_DGRAD, DIRECT_NCHW_DW_WGRAD):
        assert variant_layout(v) == "NCHW"
    # No dgrad caps row has a column padding of its own.
    assert DIRECT_NCHW_DW_WGRAD in PER_AXIS_PAD_VARIANTS
    assert DIRECT_NCHW_DW_DGRAD not in PER_AXIS_PAD_VARIANTS
    assert DIRECT_NCHW_DW_WGRAD in DIRECT_WGRAD_FOLDED
    assert DIRECT_NCHW_DW_DGRAD not in DIRECT_WGRAD_FOLDED


def test_grid_probe_and_count():
    """Caps rows, geometries, probes that every knob validates on, identities
    that round-trip, the wgrad's fold helper job, and the instance count."""
    want = {
        DIRECT_NCHW_DW_DGRAD: (
            "dgrad",
            {
                (3, 3, 1, 1, 1),
                (3, 3, 1, 1, 2),
                (5, 5, 2, 2, 1),
                (5, 5, 2, 2, 2),
                (7, 7, 3, 3, 1),
                (7, 7, 0, 0, 1),
            },
            31,  # 22 scalar-path + 9 packed (dot2) / Toeplitz MFMA geometries
        ),
        DIRECT_NCHW_DW_WGRAD: (
            "wgrad",
            {
                (3, 3, 1, 1, 1),
                (3, 3, 1, 1, 2),
                (5, 5, 2, 2, 1),
                (5, 5, 2, 2, 2),
                (7, 7, 3, 3, 1),
                (7, 7, 0, 0, 1),
                (11, 11, 5, 5, 1),
                (1, 31, 0, 15, 1),
            },
            26,
        ),
    }
    for v, (want_dir, want_keys, want_n) in want.items():
        direction, rows = daj.DIRECT_NCHW_CAPABILITIES[v]
        assert direction == want_dir
        assert {(c.KH, c.KW, c.PAD, c.PAD_W, c.stride) for c in rows} == want_keys
        n = 0
        for c in rows:
            assert (c.cpg, c.kpg) == (1, 1)
            _, jobs = daj._caps_jobs(_ARCH, 64, v, direction, c, "fp16")
            grid = list(daj._knob_grid(v, _ARCH, "fp16", c))
            mains = [j for _, j in jobs if j.identity.algorithm == v]
            assert len(mains) == len(grid)
            folds = [j for _, j in jobs if j.identity.algorithm == DIRECT_WGRAD_FOLD]
            if v == DIRECT_NCHW_DW_WGRAD:
                # The fp32 fold and the one that writes the 16-bit dW itself.
                assert {json.dumps(j.spec_kwargs) for j in folds} == {
                    json.dumps({"taps": c.KH * c.KW}),
                    json.dumps({"taps": c.KH * c.KW, "out": "fp16"}),
                }
            else:
                assert not folds
            for job in mains:
                probe = daj.probe_problem(c, "fp16", v, job.spec_kwargs)
                assert probe.cpg == probe.kpg == 1 and probe.groups > 1
                assert daj.direct_job_for_identity(job.identity).spec_kwargs == (
                    job.spec_kwargs
                )
            n += len(mains)
        assert n == want_n, v


def test_ir_is_shape_invariant():
    """Batch, channels and extents are kernargs: one binary per caps row."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    from kernels.conv.direct_variants import select_direct_kernel_builder

    for v in (DIRECT_NCHW_DW_DGRAD, DIRECT_NCHW_DW_WGRAD):
        for c in daj.DIRECT_NCHW_CAPABILITIES[v][1][:2]:
            knobs = next(daj._knob_grid(v, _ARCH, "fp16", c))
            probe = daj.probe_problem(c, "fp16", v, knobs)
            shas = set()
            for N, H, W, G in ((1, 64, 64, 256), (3, 17, 23, 5), (2, 30, 30, 960)):
                p = replace(probe, N=N, H=H, W=W, groups=G)
                spec = make_direct_spec(v, p, knobs, 64)
                kd = select_direct_kernel_builder(v, spec, _ARCH)
                ir = lower_kernel_to_llvm(kd, arch=_ARCH)
                shas.add(hashlib.sha256(ir.encode()).hexdigest())
            assert len(shas) == 1, (v, c)


def test_selection():
    """Depthwise (multiplier 1) problems validate on the families; dense,
    grouped and multiplier-2 ones do not, and the dense native-NCHW dgrad /
    wgrad still refuse depthwise."""
    dg = dict(tile_h=16, tile_w=32, rows=2, vec=8, planes=4)
    wg = dict(tile_h=16, tile_w=32, rows=2, vec=4, planes=4, target_blocks=2048)
    good = (
        _problem(N=128, H=30, W=30, groups=960),
        _problem(N=1, H=7, W=7, groups=512, KH=7, KW=7, PAD=3),
        _problem(H=60, W=80, groups=256, stride=2),
        _problem(N=1, H=480, W=640, groups=3, KH=11, KW=11, PAD=5),
    )
    for p in good:
        for v, knobs, dense in (
            (DIRECT_NCHW_DW_DGRAD, dg, DIRECT_NCHW_DGRAD),
            (DIRECT_NCHW_DW_WGRAD, wg, DIRECT_NCHW_WGRAD),
        ):
            spec, why = direct_spec_for_problem(v, p, knobs, _ARCH, 64)
            assert spec is not None, (v, p, why)
            dense_spec, _ = direct_spec_for_problem(dense, p, {}, _ARCH, 64)
            assert dense_spec is None
    p = _problem(H=1, W=200, groups=80, KH=1, KW=31, PAD=0, pad_w=15)
    spec, why = direct_spec_for_problem(DIRECT_NCHW_DW_WGRAD, p, wg, _ARCH, 64)
    assert spec is not None, why
    for p in (
        _problem(groups=1, cpg=64, kpg=64),
        _problem(groups=4, cpg=16, kpg=16),
        _problem(groups=16, cpg=1, kpg=2),
    ):
        for v, knobs in ((DIRECT_NCHW_DW_DGRAD, dg), (DIRECT_NCHW_DW_WGRAD, wg)):
            spec, _ = direct_spec_for_problem(v, p, knobs, _ARCH, 64)
            assert spec is None, (v, p)


def test_plans_bind_the_direct_abi_and_the_fold():
    """plan_for: the dgrad is one forward-ABI step over the forward problem
    (dY, W, dX); the wgrad a wgrad-ABI pass into ``ws`` plus the fold into
    dW, with the partition count and workspace of the spec."""
    from benchmarks.common import direct_kernel_sweep as dks
    from kernels.common.conv_abi import conv_direct_args_signature

    class _Cache:
        def __init__(self):
            self.root = None

        def entry_meta(self, ident):
            return {"kernel_name": f"helper_{ident.algorithm}"}

        def hsaco_path(self, ident):
            return f"/cache/{ident.algorithm}.hsaco"

    p = _problem(N=4, H=30, W=30, groups=96, dtype="fp16")
    for v in (DIRECT_NCHW_DW_DGRAD, DIRECT_NCHW_DW_WGRAD):
        caps = daj.DIRECT_NCHW_CAPABILITIES[v][1][0]
        knobs = next(daj._knob_grid(v, _ARCH, "fp16", caps))
        ident = daj._identity(
            _ARCH, 64, v, f"direct_{daj.DIRECT_NCHW_CAPABILITIES[v][0]}", caps, knobs
        )
        plan, why = dks.plan_for(
            _Cache(), ident, "/cache/x.hsaco", {"kernel_name": "k"}, p, _ARCH
        )
        assert plan is not None, why
        spec = make_direct_spec(v, p, knobs, 64)
        if v == DIRECT_NCHW_DW_DGRAD:
            (step,) = plan.steps
            assert step.buffers == ("dy", "w", "dx")
            assert step.signature == conv_direct_args_signature("fp16")
            assert step.grid == spec.grid()
            assert step.conv_args.direction == "fwd"
        else:
            main, fold = plan.steps
            assert main.buffers == ("dy", "x", "ws")
            assert main.signature == conv_direct_args_signature(
                "fp16", direction="wgrad"
            )
            assert main.grid == (96, spec.n_partitions(), 1)
            assert plan.workspaces == {"ws": spec.workspace_bytes()}
            assert dict(fold.scalars) == {
                "parts": spec.n_partitions(),
                "channels": 96,
            }
            assert fold.buffers == ("ws", None, "dw")


def test_front_end_takes_depthwise_wgrad_column_padding():
    parse_miopen_cmd_direct = nref.import_parse_miopen_cmd_direct()

    p, dt, _ = parse_miopen_cmd_direct(
        "convbfp16 -F 4 -n 16 -c 80 -k 80 -H 1 -W 200 -y 1 -x 31 -p 0 "
        "-q 15 -u 1 -v 1 -l 1 -j 1 -g 80 -m conv -I NHWC -O NHWC -f NHWC"
    )
    assert (p.groups, p.cpg, p.kpg, p.PAD, p.PAD_W) == (80, 1, 1, 0, 15)


# ---------------------------------------------------------------------------
# GPU (gfx950): dX / dW against a numpy reference. dgrad reuses the numpy
# launcher of the shared NCHW helpers (forward ABI); the wgrad runs its pass
# and the fold.
# ---------------------------------------------------------------------------


def _gpu_skip_reason() -> str:
    from rocke.runtime.hip_module import get_device_arch

    arch = get_device_arch(0)
    if not arch:
        return "no ROCm GPU detected"
    if arch != _ARCH:
        return f"needs a {_ARCH} GPU (got {arch!r})"
    return ""


_GPU_SHAPES = [
    dict(N=2, H=30, W=30, groups=96),
    dict(N=3, H=28, W=28, groups=40, stride=2),
    dict(N=1, H=7, W=7, groups=200, KH=7, KW=7, PAD=3),
    dict(N=3, H=33, W=45, groups=40, KH=5, KW=5, PAD=2, stride=2),
    # The packed (dot2) and Toeplitz MFMA dgrad geometries of the "same" 3x3 /
    # 7x7 stride-1 rows (_NCHW_DW_DOT2 / _NCHW_DW_MFMA) at their plane sizes.
    dict(N=2, H=56, W=56, groups=32),
    dict(N=1, H=56, W=56, groups=24, KH=7, KW=7, PAD=3),
]


def _gpu_dgrad_inputs(p: DirectConvProblem, dtype: str):
    """Device arrays W (C, 1, KH, KW), dY, the fp64 reference dX and its
    magnitude (the reference on the operands' absolute values)."""
    W, w32 = nref.device_array(nref.seeded_uniform((p.total_c, 1, p.KH, p.KW)), dtype)
    dY, dy32 = nref.device_array(
        nref.seeded_uniform((p.N, p.total_c, p.Ho, p.Wo), 1), dtype
    )
    dx = dnum.nchw_dgrad_reference(p, dy32, w32)
    return W, dY, dx, dnum.nchw_dgrad_reference(p, np.abs(dy32), np.abs(w32))


def _gpu_wgrad_inputs(p: DirectConvProblem, dtype: str):
    """Device arrays X, dY and the fp64 reference dW (C, 1, KH, KW)."""
    X, x32 = nref.device_array(nref.seeded_uniform((p.N, p.total_c, p.H, p.W)), dtype)
    dY, dy32 = nref.device_array(
        nref.seeded_uniform((p.N, p.total_c, p.Ho, p.Wo), 1), dtype
    )
    return X, dY, dnum.nchw_wgrad_reference(p, x32, dy32)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("shape", _GPU_SHAPES)
def test_gpu_inputs_build_on_cpu(shape, dtype):
    p = _problem(dtype=dtype, **shape)
    _, dY, dx, _ = _gpu_dgrad_inputs(p, dtype)
    assert dx.shape == (p.N, p.total_c, p.H, p.W) and np.isfinite(dx).all()
    X, dY, dw_ = _gpu_wgrad_inputs(p, dtype)
    assert dw_.shape == (p.total_c, 1, p.KH, p.KW) and np.isfinite(dw_).all()
    assert X.shape == (p.N, p.total_c, p.H, p.W)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("shape", _GPU_SHAPES)
def test_gpu_dgrad_matches_reference(shape, dtype):
    why = _gpu_skip_reason()
    if why:
        pytest.skip(why)
    from rocke import compile_kernel

    p = _problem(dtype=dtype, **shape)
    W, dY, dx, mag = _gpu_dgrad_inputs(p, dtype)
    caps = daj.DirectCaps(KH=p.KH, PAD=p.PAD, stride=p.stride, cpg=1, kpg=1)
    for knobs in daj._nchw_dw_knobs(caps, DIRECT_NCHW_DW_DGRAD):
        spec = make_direct_spec(DIRECT_NCHW_DW_DGRAD, p, knobs, 64)
        art = compile_kernel(
            dwb.build_direct_conv_nchw_dw_dgrad(spec, _ARCH), arch=_ARCH
        )
        out = nref.launch_direct(
            art,
            p,
            spec.threads_per_block,
            spec.grid(),
            dY,
            W,
            nref.nan_fill(dx.shape, dtype),
        )
        dnum.assert_sum_of_products_close(
            nref.from_device(out, dtype),
            dx,
            mag,
            dtype,
            p.KH * p.KW,
            context=spec.kernel_name(),
        )


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("shape", _GPU_SHAPES)
def test_gpu_wgrad_matches_reference(shape, dtype):
    why = _gpu_skip_reason()
    if why:
        pytest.skip(why)
    from rocke import compile_kernel
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_direct_dw_wgrad import (
        DwWgradFoldSpec,
        build_dw_wgrad_fold,
        dw_wgrad_fold_signature,
    )

    p = _problem(dtype=dtype, **shape)
    X, dY, want = _gpu_wgrad_inputs(p, dtype)
    fold = DwWgradFoldSpec(taps=p.KH * p.KW)
    fold_art = compile_kernel(build_dw_wgrad_fold(fold, _ARCH), arch=_ARCH)
    caps = daj.DirectCaps(KH=p.KH, PAD=p.PAD, stride=p.stride, cpg=1, kpg=1)
    for knobs in daj._nchw_dw_knobs(caps, DIRECT_NCHW_DW_WGRAD):
        spec = make_direct_spec(DIRECT_NCHW_DW_WGRAD, p, knobs, 64)
        art = compile_kernel(
            dwb.build_direct_conv_nchw_dw_wgrad(spec, _ARCH), arch=_ARCH
        )
        dW = np.full((p.total_c, 1, p.KH, p.KW), np.nan, np.float32)
        rt = Runtime()
        ws_bytes = spec.workspace_bytes()
        bufs = [rt.alloc(n) for n in (dY.nbytes, X.nbytes, ws_bytes, dW.nbytes)]
        try:
            rt.memcpy_h2d(bufs[0], nref.u8(dY), dY.nbytes)
            rt.memcpy_h2d(bufs[1], nref.u8(X), X.nbytes)
            rt.memcpy_h2d(bufs[3], nref.u8(dW), dW.nbytes)
            KernelLauncher(
                hsaco=art.hsaco,
                kernel_name=art.kernel_name,
                signature=conv_direct_args_signature(dtype, direction="wgrad"),
            )(
                ConvArgs.from_problem(p, direction="wgrad").to_launch_values(
                    int(bufs[0]),
                    int(bufs[1]),
                    int(bufs[2]),
                    dY.nbytes,
                    X.nbytes,
                    ws_bytes,
                ),
                config=LaunchConfig(
                    grid=spec.grid(), block=(spec.threads_per_block, 1, 1)
                ),
            )
            grid, block = fold.launch_geometry(p.total_c)
            KernelLauncher(
                hsaco=fold_art.hsaco,
                kernel_name=fold_art.kernel_name,
                signature=dw_wgrad_fold_signature(fold),
            )(
                {
                    "A": int(bufs[2]),
                    "D": int(bufs[3]),
                    "A_bytes": ws_bytes,
                    "D_bytes": dW.nbytes,
                    "parts": spec.n_partitions(),
                    "channels": p.total_c,
                },
                config=LaunchConfig(grid=grid, block=block, fence=True),
            )
            synchronize_and_release(0)
            rt.memcpy_d2h(nref.u8(dW), bufs[3], dW.nbytes)
        finally:
            for b_ in bufs:
                rt.free(b_)
        assert np.isfinite(dW).all(), spec.kernel_name()
        rel = nref.rel_err(dW, want)
        assert rel < 1e-3, (spec.kernel_name(), rel)


def test_dot2_tile_step_refusals():
    """The dot2 tile-origin and column-step rules (mirrored in
    conv_direct_nchw_host.cpp), with the specs next to them that pass."""
    knobs = dict(rows=1, vec=4, planes=4)
    for cls, S, th, tw, opt, why in (
        (dw.DirectNchwDwFwdSpec, 1, 16, 12, "dot2", "the tile origin must advance"),
        (dwb.DirectNchwDwDgradSpec, 1, 16, 12, "dot2", "the tile origin must advance"),
        (dwb.DirectNchwDwDgradSpec, 2, 8, 16, "dot2", "column step must be a multiple"),
        (dwb.DirectNchwDwDgradSpec, 1, 8, 8, "dot2", None),
        (dwb.DirectNchwDwDgradSpec, 1, 16, 16, "mfma", None),
    ):
        p = _problem(H=56, W=56, groups=8, stride=S)
        spec = cls(problem=p, tile_h=th, tile_w=tw, **knobs, **{opt: True})
        ok, msg = dw.is_valid_direct_nchw_dw_fwd_spec(spec, _ARCH)
        if why is None:
            assert ok, (cls, opt, msg)
        else:
            assert not ok and why in msg, (cls, S, tw, msg)
