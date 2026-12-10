# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Real-GPU numeric checks of the batchnorm2d kernel families against an fp64
numpy reference (no torch).

One test per kernel kind x dtype, on small shapes: dynamic forward (train and
inference), flat inference, dynamic split reduce + apply, single-launch backward,
split backward, NHWC (infer / train / backward), multi-channel-per-wave and the
read-once persistent-grid kernels.  Training checks ``Y``, the running mean, the
*unbiased* running variance and the saved mean / inverse std; backward checks
``dx``, ``dscale`` and ``dbias``.  Machines without a gfx9 device skip.

The read-once kernels spin on a grid-wide barrier, so their plans are capped at the
device's co-resident CTA capacity (occupancy x CUs) and every wait is bounded; a
run that exhausts its bound reports through ``Err`` and fails the test instead of
hanging.  The exhaustive candidate sweeps are not part of this file.
"""

import ctypes

import numpy as np
import pytest

from rocke.dispatch.families import batchnorm as dispatch_bn
from rocke.helpers import compile_kernel
from rocke.instances.common import batchnorm2d as bn
from rocke.instances.common import batchnorm2d_ro as ro
from rocke.numeric.batchnorm_reference import (
    batchnorm_backward_reference,
    batchnorm_forward_reference,
    round_to_dtype,
)
from rocke.runtime._norm_buffer import NormBuffer
from rocke.runtime.hip_module import get_device_arch
from rocke.runtime.launcher import KernelLauncher, LaunchConfig, synchronize_and_release

# Every test launches kernels: they run in the GPU entry (tests/pytest.ini).
pytestmark = pytest.mark.gpu

DTYPES = ("f16", "bf16", "f32")
EPS = 1e-5
MOMENTUM = 0.5  # large, so a missing Bessel correction shows in the running variance
# Output tolerance of the storage dtype (values are O(1)).
_Y_TOL = {"f16": (2e-2, 2e-2), "bf16": (5e-2, 5e-2), "f32": (2e-4, 2e-4)}
# f32 accumulators / f32 buffers: dtype-independent.
_STAT_TOL = (3e-4, 3e-4)

_ARTIFACTS = {}

# Mean of the batch statistics inputs: a large mean with a small spread is where a variance
# computed as E[x^2] - E[x]^2 loses every significant bit.  0 is the plain O(1) data.
OFFSETS = pytest.mark.parametrize(
    "offset", (0.0, 1e3, 1e4, 1e5), ids=lambda o: f"off{o:g}"
)


def _ulp(value, dtype):
    """Spacing of ``dtype`` just above ``value`` (``dtype`` in f16 / bf16 / f32)."""
    mant = {"f16": 10, "bf16": 7, "f32": 23}[dtype]
    return 2.0 ** (np.floor(np.log2(max(abs(value), 1.0))) - mant)


def _skip_offset(dtype, offset):
    if offset and dtype == "f16" and offset > 3e4:
        pytest.skip("beyond the f16 range")


def _x_data(rng, shape, dtype, offset):
    """``x`` in [offset - spread, offset + spread] rounded to ``dtype``; the spread is a few
    dozen steps of the dtype at ``offset`` (at least 1), so x keeps many distinct values.
    """
    if not offset:
        return round_to_dtype(rng.uniform(-1.0, 1.0, shape), dtype)
    spread = max(1.0, 24 * _ulp(offset, dtype))
    return round_to_dtype(offset + spread * rng.uniform(-1.0, 1.0, shape), dtype)


def _offset_slack(offset, scale):
    """Absolute slack of an output ``scale`` * (x - mean): the mean is an f32 value, so it
    is off by half a step of f32 at ``offset``; the slack is two steps (``scale`` = the
    largest ``invstd * gamma`` of the case)."""
    return 2.0 * _ulp(offset, "f32") * scale if offset else 0.0


# ``Y`` / ``dY`` stream dtype of a case: ``None`` = same as ``x``, ``"f32"`` = the mixed
# (upcast) form that only an f16 / bf16 ``x`` has.
OUTS = pytest.mark.parametrize("out", (None, "f32"), ids=("same", "of32"))


def _skip_unmixable(dtype, out):
    if out and dtype == "f32":
        pytest.skip("only an f16 / bf16 x has a wider output stream")


@pytest.fixture(scope="module")
def arch():
    target = get_device_arch(0)
    if target not in ("gfx942", "gfx950"):
        pytest.skip(f"requires a gfx942 or gfx950 device; detected {target}")
    return target


def _launcher(kernel, arch):
    art = _ARTIFACTS.get((kernel.name, arch))
    if art is None:
        art = _ARTIFACTS[(kernel.name, arch)] = compile_kernel(kernel, arch=arch)
    return KernelLauncher.from_artifact(art)


def _wave(arch):
    from rocke.core.arch import ArchTarget

    return ArchTarget.from_gfx(arch).wave_size


def _close(got, want, rtol, atol, what):
    np.testing.assert_allclose(
        np.asarray(got, dtype=np.float64),
        np.asarray(want, dtype=np.float64),
        rtol=rtol,
        atol=atol,
        err_msg=what,
    )


def _sum_tol(want):
    """Tolerance of an f32 sum of many terms: relative to the largest magnitude."""
    return 2e-3, 2e-3 * max(1.0, float(np.abs(want).max()))


class _Fwd:
    """Device buffers + reference of one forward case (any memory layout).

    Gamma / beta / statistics are f32 whatever ``dtype``.  Training options:
    ``running`` (pass the running-statistics outputs, else null), ``saved`` (pass
    the saved mean / inverse std, else null), ``alias`` (running Out == In, else
    separate Out buffers primed with a sentinel).  Inference: ``stat_form`` (the
    runtime ``inv_var`` flag of the one inference kernel)."""

    def __init__(
        self, shape, dtype, training, layout="NCHW", seed=0xBA7C,
        stat_form="var_eps", running=True, saved=True, alias=True, out=None,
        offset=0.0,
    ):  # fmt: skip
        rng = np.random.default_rng(seed)
        self.dtype, self.training = dtype, training
        self.out = out or dtype
        self.layout, self.stat_form = layout, stat_form
        self.running, self.saved, self.alias = running, saved, alias
        self.axis = 1 if layout == "NCHW" else -1
        n, c, h, w = shape  # logical (N, C, H, W)
        mem = (n, c, h, w) if layout == "NCHW" else (n, h, w, c)
        self.n, self.c, self.h, self.w = n, c, h, w
        r = lambda lo, hi, sh: round_to_dtype(
            rng.uniform(lo, hi, sh), dtype
        )  # noqa: E731
        f32 = lambda lo, hi: round_to_dtype(
            rng.uniform(lo, hi, (c,)), "f32"
        )  # noqa: E731
        self.offset = offset
        self.x = _x_data(rng, mem, dtype, offset)
        self.gamma = f32(0.5, 1.5)
        self.beta = f32(-0.5, 0.5)
        self.rm = f32(-0.3, 0.3)
        # inference "inv_var" takes the inverse standard deviation, not a variance
        self.rv = (
            f32(0.8, 1.2)
            if (not training and stat_form == "inv_var")
            else f32(0.5, 1.5)
        )
        self.ref = batchnorm_forward_reference(
            self.x, self.gamma, self.beta, self.rm, self.rv,
            training=training, eps=EPS, momentum=MOMENTUM, channel_axis=self.axis,
            stat_form=stat_form,
        )  # fmt: skip
        d = NormBuffer.from_host
        self.bufs = {
            "x": d(self.x, dtype),
            "gamma": d(self.gamma, "f32"),
            "beta": d(self.beta, "f32"),
            "y": NormBuffer(mem, self.out),
            "rm": d(self.rm, "f32"),
            "rv": d(self.rv, "f32"),
        }
        if training and not alias:
            self.bufs["rm_out"] = d(np.full(c, 7.0), "f32")
            self.bufs["rv_out"] = d(np.full(c, 7.0), "f32")
        if training:
            self.bufs["mean"] = NormBuffer((c,), "f32")
            self.bufs["invstd"] = NormBuffer((c,), "f32")

    @property
    def dims(self):
        return {"N": self.n, "C": self.c, "H": self.h, "W": self.w}

    def values(self, with_saved=None):
        p = lambda k: self.bufs[k].data_ptr()  # noqa: E731
        v = {
            "X": p("x"), "Gamma": p("gamma"), "Beta": p("beta"), "Y": p("y"),
            **self.dims,
        }  # fmt: skip
        if not self.training:
            v["Mean"] = p("rm")
            v["VarOrInvVar"] = p("rv")
            v["eps"] = EPS
            v["inv_var"] = 1 if self.stat_form == "inv_var" else 0
            return v
        saved = self.saved if with_saved is None else with_saved
        out_m = p("rm_out") if "rm_out" in self.bufs else p("rm")
        out_v = p("rv_out") if "rv_out" in self.bufs else p("rv")
        v.update({
            "RunningMeanIn": p("rm"), "RunningVarIn": p("rv"),
            "RunningMeanOut": out_m if self.running else 0,
            "RunningVarOut": out_v if self.running else 0,
            "SavedMean": p("mean") if saved else 0,
            "SavedInvStd": p("invstd") if saved else 0,
            "eps": EPS, "momentum": MOMENTUM,
        })  # fmt: skip
        return v

    def check(self, saved=True):
        rtol, atol = _Y_TOL[self.out]
        ref = self.ref
        if self.training:
            atol += _offset_slack(self.offset, np.max(ref["invstd"] * self.gamma))
        _close(self.bufs["y"].read(), ref["y"], rtol, atol, "y")
        if not self.training:
            return
        out_m = self.bufs.get("rm_out", self.bufs["rm"])
        out_v = self.bufs.get("rv_out", self.bufs["rv"])
        if self.running:
            _close(out_m.read(), ref["running_mean"], *_STAT_TOL, "running_mean")
            _close(out_v.read(), ref["running_var"], *_STAT_TOL, "running_var")
        elif self.alias:  # null Out: the In buffers are untouched
            _close(out_m.read(), self.rm, 0, 0, "running_mean untouched")
            _close(out_v.read(), self.rv, 0, 0, "running_var untouched")
        else:
            _close(out_m.read(), 7.0, 0, 0, "running_mean Out untouched")
        if self.running and not self.alias:  # separate Out: In is never written
            _close(self.bufs["rm"].read(), self.rm, 0, 0, "running_mean In")
            _close(self.bufs["rv"].read(), self.rv, 0, 0, "running_var In")
        if self.saved and saved:
            _close(self.bufs["mean"].read(), ref["mean"], *_STAT_TOL, "saved mean")
            _close(
                self.bufs["invstd"].read(), ref["invstd"], *_STAT_TOL, "saved invstd"
            )


class _Bwd:
    def __init__(self, shape, dtype, layout="NCHW", seed=0xBA7D, out=None, offset=0.0):
        rng = np.random.default_rng(seed)
        self.dtype, self.layout = dtype, layout
        self.out = out or dtype
        axis = 1 if layout == "NCHW" else -1
        n, c, h, w = shape
        mem = (n, c, h, w) if layout == "NCHW" else (n, h, w, c)
        self.n, self.c, self.h, self.w = n, c, h, w
        self.offset = offset
        self.x = _x_data(rng, mem, dtype, offset)
        self.dy = round_to_dtype(rng.uniform(-1, 1, mem), self.out)
        f32 = (
            lambda lo, hi: rng.uniform(lo, hi, (c,))
            .astype(np.float32)
            .astype(np.float64)
        )  # noqa: E731
        # Saved statistics are f32 (what the forward kinds store).
        self.scale = f32(0.5, 1.5)
        self.mean = f32(-0.1, 0.1)
        self.invstd = f32(0.8, 1.2)
        self.ref = batchnorm_backward_reference(
            self.x, self.dy, self.scale, self.mean, self.invstd, channel_axis=axis
        )
        d = NormBuffer.from_host
        self.bufs = {
            "x": d(self.x, dtype),
            "dy": d(self.dy, self.out),
            "scale": d(self.scale, "f32"),
            "mean": d(self.mean, "f32"),
            "invstd": d(self.invstd, "f32"),
            "dx": NormBuffer(mem, dtype),
            "dscale": NormBuffer((c,), "f32"),
            "dbias": NormBuffer((c,), "f32"),
        }

    @property
    def dims(self):
        return {"N": self.n, "C": self.c, "H": self.h, "W": self.w}

    def values(self):
        p = lambda k: self.bufs[k].data_ptr()  # noqa: E731
        return {
            "X": p("x"), "dY": p("dy"), "Scale": p("scale"), "Mean": p("mean"),
            "InvStd": p("invstd"), "dX": p("dx"), "dScale": p("dscale"),
            "dBias": p("dbias"), **self.dims,
        }  # fmt: skip

    def check(self):
        rtol, atol = _Y_TOL[self.dtype]
        # recomputed statistics (an offset case): xhat is off by the f32 step of the mean
        # times invstd, which reaches dx through the scale and dscale through sum(dy)
        slack = _offset_slack(self.offset, float(np.max(self.ref["invstd"])))
        _close(
            self.bufs["dx"].read(), self.ref["dx"], rtol,
            2 * atol + 4 * slack * float(np.max(self.scale) * np.max(self.ref["invstd"])),
            "dx",
        )  # fmt: skip
        for k in ("dscale", "dbias"):
            rt, at = _sum_tol(self.ref[k])
            _close(
                self.bufs[k].read(), self.ref[k], rt,
                at + (slack * float(np.max(np.abs(self.ref["dbias"]))) if k == "dscale" else 0.0), k,
            )  # fmt: skip


def _launch(launcher, values, grid, block):
    launcher(values, config=LaunchConfig(grid=grid, block=(block, 1, 1)))
    synchronize_and_release()


# --------------------------------------------------------------------- #
# Dynamic forward + flat inference
# --------------------------------------------------------------------- #

# (block_size, vec, channels_per_block, n_groups, fast_reduce)
_DYN_VARIANTS = (
    (256, 4, 1, 1, False),
    (256, 2, 1, 1, True),
    (128, 4, 2, 1, False),
    (256, 4, 1, 4, False),
)
_DYN_SHAPES = ((4, 8, 3, 5), (4, 8, 8, 8))  # tail / exact fit


# (running, saved, alias) combinations of a training launch
_STAT_COMBOS = (
    (True, True, True),
    (True, True, False),
    (True, False, True),
    (False, True, True),
    (False, False, True),
)


@pytest.mark.parametrize(
    "mode",
    (
        ("train", "var_eps"),
        ("infer", "var_eps"),
        ("infer", "inv_var"),
    ),
    ids=lambda m: "_".join(m),
)
@OFFSETS
@OUTS
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "variant", _DYN_VARIANTS, ids=lambda v: "b%d_v%d_cpb%d_ng%d_fr%d" % v
)
def test_dynamic_forward(arch, dtype, mode, variant, out, offset):
    _skip_unmixable(dtype, out)
    _skip_offset(dtype, offset)
    training, stat_form = mode[0] == "train", mode[1]
    if offset and not training:
        pytest.skip("the offset exercises the batch statistics (training)")
    bs, vec, cpb, ng, fr = variant
    if fr and not training:
        pytest.skip("fast_reduce is training-only")
    spec = bn.BatchNorm2DSpec(
        n=ng, c=cpb, h=1, w=1, block_size=bs, vec=vec, dtype=dtype, training=training,
        out_dtype=out or "", channels_per_block=cpb, n_groups=ng,
        fast_reduce=fr, wave_size=_wave(arch), dynamic=True,
    )  # fmt: skip
    ok, why = bn.is_valid_spec(spec, arch)
    if not ok:
        pytest.skip(why)
    launcher = _launcher(bn.build_batchnorm2d(spec), arch)
    combos = _STAT_COMBOS if training else ((True, True, True),)
    for shape in _DYN_SHAPES:
        for running, saved, alias in combos:
            case = _Fwd(
                shape, dtype, training, stat_form=stat_form,
                running=running, saved=saved, alias=alias, out=out, offset=offset,
            )  # fmt: skip
            _launch(launcher, case.values(), bn.batchnorm2d_grid(case.c, spec), bs)
            case.check()


# (block_size, vec, reg_chunks, fast_reduce, ragged) of the register-cached training forward
_CACHED_TRAIN_VARIANTS = (
    (256, 4, 2, False, False),
    (256, 8, 2, True, False),
    (512, 1, 3, True, False),
    (128, 2, 4, False, False),
    (256, 4, 2, True, True),
    (128, 8, 2, False, True),
)
_CACHED_TRAIN_SHAPES = (
    (4, 8, 8, 8),
    (2, 3, 4, 6),
    (16, 4, 14, 14),
    (3, 5, 5, 5),
    (2, 3, 7, 7),
    (3, 2, 3, 3),
)


@OFFSETS
@OUTS
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "variant", _CACHED_TRAIN_VARIANTS, ids=lambda v: "b%d_v%d_k%d_fr%d_rg%d" % v
)
def test_training_cached(arch, dtype, variant, out, offset):
    """Register-cached single-pass training forward: the channel is read once, the
    statistics come from one reduction round, ``Y`` is written from the registers."""
    _skip_unmixable(dtype, out)
    _skip_offset(dtype, offset)
    bs, vec, k, fr, rg = variant
    spec = bn.BatchNorm2DSpec(
        n=1, c=1, h=1, w=1, block_size=bs, vec=vec, dtype=dtype, training=True,
        out_dtype=out or "", fast_reduce=fr, wave_size=_wave(arch), dynamic=True,
        reg_chunks=k, ragged=rg,
    )  # fmt: skip
    ok, why = bn.is_valid_spec(spec, arch)
    if not ok:
        pytest.skip(why)
    launcher = _launcher(bn.build_batchnorm2d(spec), arch)
    ran = 0
    for shape in _CACHED_TRAIN_SHAPES:
        if not bn.train_cached_admits(spec, *shape)[0]:
            continue
        ran += 1
        for running, saved, alias in _STAT_COMBOS:
            case = _Fwd(
                shape, dtype, True, running=running, saved=saved, alias=alias,
                out=out, offset=offset,
            )  # fmt: skip
            _launch(launcher, case.values(), bn.batchnorm2d_grid(case.c, spec), bs)
            case.check()
        # a null Y is a statistics-only launch: the saved statistics, no output write
        case = _Fwd(
            shape, dtype, True, running=False, saved=True, out=out, offset=offset
        )
        values = case.values()
        values["Y"] = 0
        _launch(launcher, values, bn.batchnorm2d_grid(case.c, spec), bs)
        _close(case.bufs["mean"].read(), case.ref["mean"], *_STAT_TOL, "saved mean")
        _close(
            case.bufs["invstd"].read(), case.ref["invstd"], *_STAT_TOL, "saved invstd"
        )
    assert ran, "no shape of the list fits this variant"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "geom",
    (
        (256, 8, 1, True),
        (256, 4, 2, True),
        (128, 2, 4, True),
        (256, 4, 1, False),
        (256, 1, 1, True),
    ),
    ids=lambda g: "b%d_v%d_u%d_al%d" % g,
)
@pytest.mark.parametrize("stat_form", ("var_eps", "inv_var"))
@OUTS
def test_flat_inference(arch, dtype, geom, stat_form, out):
    _skip_unmixable(dtype, out)
    bs, vec, unroll, aligned = geom
    if dtype == "f32" and vec == 8:
        pytest.skip("an f32 vector is at most 16 bytes")
    spec = bn.BatchNorm2DFlatInferSpec(
        block_size=bs, vec=vec, unroll=unroll, aligned=aligned, dtype=dtype,
        wave_size=_wave(arch), out_dtype=out or "",
    )  # fmt: skip
    assert bn.is_valid_flat_infer_spec(spec, arch)[0]
    shape = (3, 8, 8, 8) if aligned else (3, 8, 3, 5)
    ok, why = bn.flat_infer_admits(spec, *shape)
    if not ok:
        pytest.skip(why)
    case = _Fwd(shape, dtype, training=False, stat_form=stat_form, out=out)
    launcher = _launcher(bn.build_batchnorm2d_flat_infer(spec), arch)
    grid = bn.batchnorm2d_flat_infer_grid(case.n, case.c, case.h, case.w, spec)
    _launch(launcher, case.values(), grid, bs)
    case.check()


# --------------------------------------------------------------------- #
# Split (two launches)
# --------------------------------------------------------------------- #

_SPLIT_PLANS = ((2, 1), (1, 2), (2, 2))  # (sn_req, sh_req)
_SPLIT_SHAPES = ((4, 8, 32, 32), (3, 8, 30, 30))  # exact fit / spatial tail


def _split_cases(spec, make_case):
    """``(case, plan)`` for every split plan the spec admits on the test shapes."""
    out = []
    for shape in _SPLIT_SHAPES:
        for sn_req, sh_req in _SPLIT_PLANS:
            case = make_case(shape)
            plan = bn.batchnorm2d_split_plan(
                spec, case.n, case.h, case.w, sn_req=sn_req, sh_req=sh_req
            )
            if plan is not None:
                out.append((case, plan))
    assert out, "no split plan admits the test shapes"
    return out


def _geom(plan, case):
    return {
        **case.dims, "NChunk": plan.n_chunk, "HwChunk": plan.hw_chunk,
        "SplitHw": plan.sh, "SplitN": plan.sn,
    }  # fmt: skip


@OFFSETS
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fast_reduce", (False, True), ids=("flat", "fr"))
@OUTS
def test_split_forward(arch, dtype, fast_reduce, out, offset):
    _skip_unmixable(dtype, out)
    _skip_offset(dtype, offset)
    vec = 4
    spec = bn.BatchNorm2DSplitDynSpec(
        block_size=128, vec=vec, dtype=dtype, fast_reduce=fast_reduce,
        wave_size=_wave(arch), out_dtype=out or "",
    )  # fmt: skip
    ok, why = bn.is_valid_split_dyn_spec(spec, arch)
    if not ok:
        pytest.skip(why)
    red = _launcher(bn.build_batchnorm2d_split_dyn_reduce(spec), arch)
    app = _launcher(bn.build_batchnorm2d_split_dyn_apply(spec), arch)
    for case, plan in _split_cases(
        spec, lambda sh: _Fwd(sh, dtype, training=True, out=out, offset=offset)
    ):
        ws = NormBuffer(
            (bn.batchnorm2d_split_dyn_workspace_floats(case.c, plan),), "f32"
        )
        geom = _geom(plan, case)
        grid = bn.batchnorm2d_split_dyn_grid(case.c, plan)
        _launch(
            red,
            {"X": case.bufs["x"].data_ptr(), "Workspace": ws.data_ptr(), **geom},
            grid,
            spec.block_size,
        )
        _launch(
            app,
            {**case.values(), "Workspace": ws.data_ptr(), **geom},
            grid,
            spec.block_size,
        )
        case.check()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fast_reduce", (False, True), ids=("flat", "fr"))
@OUTS
def test_split_backward(arch, dtype, fast_reduce, out):
    _skip_unmixable(dtype, out)
    spec = bn.BatchNorm2DBwdSplitSpec(
        block_size=128, vec=4, dtype=dtype, fast_reduce=fast_reduce,
        wave_size=_wave(arch), out_dtype=out or "",
    )  # fmt: skip
    ok, why = bn.is_valid_split_dyn_spec(spec, arch)
    if not ok:
        pytest.skip(why)
    red = _launcher(bn.build_batchnorm2d_bwd_split_reduce(spec), arch)
    app = _launcher(bn.build_batchnorm2d_bwd_split_apply(spec), arch)
    for case, plan in _split_cases(spec, lambda sh: _Bwd(sh, dtype, out=out)):
        ws = NormBuffer(
            (bn.batchnorm2d_bwd_split_workspace_floats(case.c, plan),), "f32"
        )
        geom = _geom(plan, case)
        v = case.values()
        grid = bn.batchnorm2d_split_dyn_grid(case.c, plan)
        _launch(
            red,
            {k: v[k] for k in ("X", "dY", "Mean", "InvStd")} | {"Workspace": ws.data_ptr(), **geom},
            grid, spec.block_size,
        )  # fmt: skip
        _launch(app, {**v, "Workspace": ws.data_ptr(), **geom}, grid, spec.block_size)
        case.check()


# --------------------------------------------------------------------- #
# Single-launch backward
# --------------------------------------------------------------------- #

_BWD_VARIANTS = (
    (256, 4, 1, 1, False),
    (256, 2, 1, 1, True),
    (128, 4, 2, 1, False),
    (256, 4, 1, 4, False),
)


@OUTS
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "variant", _BWD_VARIANTS, ids=lambda v: "b%d_v%d_cpb%d_ng%d_fr%d" % v
)
def test_backward_single_launch(arch, dtype, variant, out):
    _skip_unmixable(dtype, out)
    bs, vec, cpb, ng, fr = variant
    spec = bn.BatchNorm2DBwdSpec(
        block_size=bs, vec=vec, dtype=dtype, channels_per_block=cpb, n_groups=ng,
        fast_reduce=fr, wave_size=_wave(arch), out_dtype=out or "",
    )  # fmt: skip
    ok, why = bn.is_valid_bwd_spec(spec, arch)
    if not ok:
        pytest.skip(why)
    launcher = _launcher(bn.build_batchnorm2d_bwd_dynamic(spec), arch)
    for shape in ((4, 8, 3, 5), (4, 8, 8, 8)):
        case = _Bwd(shape, dtype, out=out)
        _launch(launcher, case.values(), bn.batchnorm2d_bwd_grid(case.c, spec), bs)
        case.check()


# --------------------------------------------------------------------- #
# Backward without saved statistics: statistics pass (training twin, null Y) + backward
# --------------------------------------------------------------------- #


def _recompute_reference(case, eps):
    """Point ``case`` at the reference that recomputes the statistics from ``x``."""
    axis = 1 if case.layout == "NCHW" else -1
    case.ref = batchnorm_backward_reference(
        case.x, case.dy, case.scale, None, None, eps=eps, channel_axis=axis
    )


@pytest.mark.parametrize("eps", (1e-5, 0.1))
@OUTS
@OFFSETS
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "variant", _BWD_VARIANTS, ids=lambda v: "b%d_v%d_cpb%d_ng%d_fr%d" % v
)
def test_backward_single_launch_without_saved_stats(
    arch, dtype, variant, eps, out, offset
):
    _skip_unmixable(dtype, out)
    _skip_offset(dtype, offset)
    bs, vec, cpb, ng, fr = variant
    kw = dict(
        block_size=bs, vec=vec, dtype=dtype, channels_per_block=cpb, n_groups=ng,
        fast_reduce=fr, wave_size=_wave(arch),
    )  # fmt: skip
    # The statistics twin stores no Y and reads no dY: it is the same-dtype kernel.
    bwd_spec = bn.BatchNorm2DBwdSpec(**kw, out_dtype=out or "")
    ok, why = bn.is_valid_bwd_spec(bwd_spec, arch)
    if not ok:
        pytest.skip(why)
    twin = bn.BatchNorm2DSpec(
        n=max(ng, 1), c=max(cpb, 1), h=1, w=1, training=True, dynamic=True, **kw
    )
    ok, why = bn.is_valid_spec(twin, arch)
    assert ok, why  # the statistics twin exists wherever the backward kernel does
    stats = _launcher(bn.build_batchnorm2d(twin), arch)
    bwd = _launcher(bn.build_batchnorm2d_bwd_dynamic(bwd_spec), arch)
    for shape in ((4, 8, 3, 5), (4, 8, 8, 8)):
        case = _Bwd(shape, dtype, out=out, offset=offset)
        _recompute_reference(case, eps)
        n, c, h, w = shape
        ws = NormBuffer((2 * c,), "f32")
        mean_p, inv_p = ws.data_ptr(), ws.data_ptr() + 4 * c
        sc = case.bufs["scale"].data_ptr()
        _launch(
            stats,
            {
                "X": case.bufs["x"].data_ptr(), "Gamma": sc, "Beta": sc, "Y": 0,
                "RunningMeanIn": 0, "RunningVarIn": 0, "RunningMeanOut": 0,
                "RunningVarOut": 0, "SavedMean": mean_p, "SavedInvStd": inv_p,
                **case.dims, "eps": eps, "momentum": 0.0,
            },
            bn.batchnorm2d_grid(c, twin, n=n, h=h, w=w), bs,
        )  # fmt: skip
        v = case.values()
        v["Mean"], v["InvStd"] = mean_p, inv_p
        _launch(bwd, v, bn.batchnorm2d_bwd_grid(c, bwd_spec), bs)
        case.check()


# Fused (statistics + backward in one launch) and register-cached single-pass backward.
_FUSED_VARIANTS = (
    # (block, vec, cpb, ng, fast_reduce, reg_chunks): reg_chunks 0 = the loop kernel
    (256, 4, 1, 1, False, 0),
    (256, 2, 1, 4, True, 0),
    (128, 4, 2, 1, False, 0),
    (256, 4, 1, 1, False, 4),
    (128, 8, 1, 1, True, 2),
    (256, 2, 1, 1, False, 8),
    (256, 1, 1, 1, True, 16),
)


@pytest.mark.parametrize("eps", (1e-5, 0.1))
@OUTS
@OFFSETS
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "variant", _FUSED_VARIANTS, ids=lambda v: "b%d_v%d_cpb%d_ng%d_fr%d_k%d" % v
)
def test_backward_fused_without_saved_stats(arch, dtype, variant, eps, out, offset):
    _skip_unmixable(dtype, out)
    _skip_offset(dtype, offset)
    bs, vec, cpb, ng, fr, k = variant
    spec = bn.BatchNorm2DBwdSpec(
        block_size=bs, vec=vec, dtype=dtype, channels_per_block=cpb, n_groups=ng,
        fast_reduce=fr, wave_size=_wave(arch), out_dtype=out or "",
        recompute_stats=True, reg_chunks=k,
    )  # fmt: skip
    ok, why = bn.is_valid_bwd_spec(spec, arch)
    if not ok:
        pytest.skip(why)
    launcher = _launcher(bn.build_batchnorm2d_bwd_dynamic(spec), arch)
    ran = False
    for shape in ((4, 8, 3, 5), (4, 8, 8, 8), (3, 8, 4, 4), (2, 3, 1, 1)):
        if k and not bn.bwd_cached_admits(spec, *shape)[0]:
            continue
        if shape[1] % cpb or shape[0] % ng:
            continue  # the candidate's divisibility relations
        case = _Bwd(shape, dtype, out=out, offset=offset)
        _recompute_reference(case, eps)
        v = case.values()
        del v["Mean"], v["InvStd"]
        v["eps"] = eps
        _launch(launcher, v, bn.batchnorm2d_bwd_grid(case.c, spec), bs)
        case.check()
        ran = True
    if not ran:
        pytest.skip("no test shape fits the register cache")


@pytest.mark.parametrize("dtype", DTYPES)
@OUTS
@pytest.mark.parametrize(
    "variant",
    [v for v in _FUSED_VARIANTS if v[5]],
    ids=lambda v: "b%d_v%d_cpb%d_ng%d_fr%d_k%d" % v,
)
def test_backward_cached_with_saved_stats(arch, dtype, variant, out):
    _skip_unmixable(dtype, out)
    bs, vec, cpb, ng, fr, k = variant
    spec = bn.BatchNorm2DBwdSpec(
        block_size=bs, vec=vec, dtype=dtype, fast_reduce=fr, wave_size=_wave(arch),
        out_dtype=out or "", reg_chunks=k,
    )  # fmt: skip
    ok, why = bn.is_valid_bwd_spec(spec, arch)
    if not ok:
        pytest.skip(why)
    launcher = _launcher(bn.build_batchnorm2d_bwd_dynamic(spec), arch)
    ran = False
    for shape in ((4, 8, 3, 5), (4, 8, 8, 8), (3, 8, 4, 4)):
        if not bn.bwd_cached_admits(spec, *shape)[0]:
            continue
        case = _Bwd(shape, dtype, out=out)
        _launch(launcher, case.values(), bn.batchnorm2d_bwd_grid(case.c, spec), bs)
        case.check()
        ran = True
    if not ran:
        pytest.skip("no test shape fits the register cache")


# (block, vec, fast_reduce, reg_chunks) of the ragged register-cached backward: H*W need not be
# a multiple of vec (an end-aligned last chunk per row, overlapped lanes masked out of the sums)
_RAGGED_BWD_VARIANTS = (
    (256, 4, False, 4),
    (128, 8, True, 2),
    (256, 2, True, 8),
)
_RAGGED_BWD_SHAPES = ((4, 8, 3, 5), (3, 8, 5, 5), (2, 3, 7, 7), (4, 5, 9, 9))


@pytest.mark.parametrize("dtype", DTYPES)
@OUTS
@OFFSETS
@pytest.mark.parametrize("fused", (False, True), ids=("saved", "fused"))
@pytest.mark.parametrize(
    "variant", _RAGGED_BWD_VARIANTS, ids=lambda v: "b%d_v%d_fr%d_k%d" % v
)
def test_backward_cached_ragged(arch, dtype, variant, fused, out, offset):
    _skip_unmixable(dtype, out)
    _skip_offset(dtype, offset)
    if offset and not fused:
        pytest.skip("the offset exercises recomputed statistics (fused)")
    bs, vec, fr, k = variant
    spec = bn.BatchNorm2DBwdSpec(
        block_size=bs, vec=vec, dtype=dtype, fast_reduce=fr, wave_size=_wave(arch),
        out_dtype=out or "", recompute_stats=fused, reg_chunks=k, ragged=True,
    )  # fmt: skip
    ok, why = bn.is_valid_bwd_spec(spec, arch)
    if not ok:
        pytest.skip(why)
    launcher = _launcher(bn.build_batchnorm2d_bwd_dynamic(spec), arch)
    ran = False
    for shape in _RAGGED_BWD_SHAPES:
        if not bn.bwd_cached_admits(spec, *shape)[0]:
            continue
        case = _Bwd(shape, dtype, out=out, offset=offset)
        v = case.values()
        if fused:
            _recompute_reference(case, EPS)
            v = case.values()
            del v["Mean"], v["InvStd"]
            v["eps"] = EPS
        _launch(launcher, v, bn.batchnorm2d_bwd_grid(case.c, spec), bs)
        case.check()
        ran = True
    if not ran:
        pytest.skip("no test shape fits the register cache")


@pytest.mark.parametrize("eps", (1e-5, 0.1))
@OUTS
@OFFSETS
@pytest.mark.parametrize("dtype", DTYPES)
def test_split_backward_without_saved_stats(arch, dtype, eps, out, offset):
    _skip_unmixable(dtype, out)
    _skip_offset(dtype, offset)
    kw = dict(
        block_size=128, vec=4, dtype=dtype, fast_reduce=False, wave_size=_wave(arch)
    )
    bwd_spec = bn.BatchNorm2DBwdSplitSpec(**kw, out_dtype=out or "")
    twin = bn.BatchNorm2DSplitDynSpec(**kw)
    ok, why = bn.is_valid_split_dyn_spec(bwd_spec, arch)
    if not ok:
        pytest.skip(why)
    assert bn.is_valid_split_dyn_spec(twin, arch)[0]
    t_red = _launcher(bn.build_batchnorm2d_split_dyn_reduce(twin), arch)
    t_app = _launcher(bn.build_batchnorm2d_split_dyn_apply(twin), arch)
    red = _launcher(bn.build_batchnorm2d_bwd_split_reduce(bwd_spec), arch)
    app = _launcher(bn.build_batchnorm2d_bwd_split_apply(bwd_spec), arch)
    for case, plan in _split_cases(
        bwd_spec, lambda sh: _Bwd(sh, dtype, out=out, offset=offset)
    ):
        _recompute_reference(case, eps)
        c = case.c
        scratch = max(
            bn.batchnorm2d_split_dyn_workspace_floats(c, plan),
            bn.batchnorm2d_bwd_split_workspace_floats(c, plan),
        )
        ws = NormBuffer((2 * c + scratch,), "f32")
        mean_p, inv_p, scr_p = (
            ws.data_ptr(),
            ws.data_ptr() + 4 * c,
            ws.data_ptr() + 8 * c,
        )
        geom = _geom(plan, case)
        grid = bn.batchnorm2d_split_dyn_grid(c, plan)
        sc = case.bufs["scale"].data_ptr()
        x = case.bufs["x"].data_ptr()
        _launch(t_red, {"X": x, "Workspace": scr_p, **geom}, grid, 128)
        _launch(
            t_app,
            {
                "X": x, "Workspace": scr_p, "Gamma": sc, "Beta": sc, "Y": 0,
                "RunningMeanIn": 0, "RunningVarIn": 0, "RunningMeanOut": 0,
                "RunningVarOut": 0, "SavedMean": mean_p, "SavedInvStd": inv_p,
                "eps": eps, "momentum": 0.0, **geom,
            },
            grid, 128,
        )  # fmt: skip
        v = case.values()
        v["Mean"], v["InvStd"] = mean_p, inv_p
        _launch(
            red,
            {k: v[k] for k in ("X", "dY", "Mean", "InvStd")}
            | {"Workspace": scr_p, **geom},
            grid,
            128,
        )
        _launch(app, {**v, "Workspace": scr_p, **geom}, grid, 128)
        case.check()


# --------------------------------------------------------------------- #
# NHWC
# --------------------------------------------------------------------- #

_NHWC_SHAPE = (32, 64, 16, 16)  # N, C, H, W (memory order N, H, W, C)


def _nhwc_runs(arch, mode, dtype, out=None):
    """Yield ``(candidate, plan, spec)`` of the first shipped geometries admitting the shape."""
    n, c, h, w = _NHWC_SHAPE
    got = 0
    for cand in dispatch_bn.dynamic_batchnorm_nhwc_candidates(mode):
        spec = cand.spec(dtype, arch, out or "")
        for plan in cand.plans(n, c, h, w, dtype, arch, out or "")[:2]:
            yield cand, plan, spec
            got += 1
        if got >= 6:
            return


@pytest.mark.parametrize(
    "mode,stat_form",
    (
        ("infer", "var_eps"),
        ("infer", "inv_var"),
        ("train", "var_eps"),
        ("bwd", "var_eps"),
    ),
)
@pytest.mark.parametrize("dtype", ("f16", "bf16", "f32"))
@OUTS
@OFFSETS
def test_nhwc(arch, mode, stat_form, dtype, out, offset):
    _skip_unmixable(dtype, out)
    _skip_offset(dtype, offset)
    if offset and mode != "train":
        pytest.skip("the offset exercises the batch statistics (training)")
    runs = list(_nhwc_runs(arch, mode, dtype, out))
    if not runs:
        pytest.skip("no shipped NHWC geometry admits the shape")
    for cand, plan, spec in runs:
        launchers = [
            _launcher(cand.build(kind, spec, arch), arch) for kind in cand.kinds
        ]
        grid = bn.batchnorm2d_nhwc_grid(_NHWC_SHAPE[1], plan)
        ws = None
        if cand.variant == "split":
            ws = NormBuffer((cand.workspace_floats(_NHWC_SHAPE[1], plan),), "f32")
        wsp = {"Workspace": ws.data_ptr()} if ws is not None else {}
        geom = {"RowsPerCta": plan.rows_per_cta}
        if mode == "bwd":
            case = _Bwd(_NHWC_SHAPE, dtype, layout="NHWC", out=out)
            full = case.values()
            if cand.variant == "split":
                red = {
                    k: full[k]
                    for k in ("X", "dY", "Mean", "InvStd", "N", "C", "H", "W")
                }
                seq = [
                    {**red, **wsp, **geom},
                    {**full, **wsp, **geom, "Splits": plan.splits},
                ]
            else:
                seq = [full]
        else:
            case = _Fwd(
                _NHWC_SHAPE, dtype, training=(mode == "train"), layout="NHWC",
                stat_form=stat_form, out=out, offset=offset,
            )  # fmt: skip
            full = case.values()
            if mode == "infer":
                seq = [{**full, **geom}]
            elif cand.variant == "split":
                red = {"X": full["X"], **case.dims}
                seq = [
                    {**red, **wsp, **geom},
                    {**full, **wsp, **geom, "Splits": plan.splits},
                ]
            else:
                seq = [full]
        for launcher, vals in zip(launchers, seq):
            _launch(launcher, vals, grid, spec.block_size)
        case.check()


# --------------------------------------------------------------------- #
# Multi-channel-per-wave
# --------------------------------------------------------------------- #


def _mcw_shapes(cand, spec, arch):
    """Shapes the candidate admits: its exact geometry and a ragged one."""
    lpc = _wave(arch) // cand.cpw
    hw = cand.vec * lpc * cand.slots
    out = []
    for n, h in (
        (cand.waves * cand.npw, hw),
        (cand.waves * cand.npw - 1, hw - cand.vec),
    ):
        shape = (n, 2 * cand.cpw, 1, h)
        if n > 0 and h > 0 and bn.mcw_admits(spec, *shape)[0]:
            out.append(shape)
    return out


@pytest.mark.parametrize("mode", ("train", "bwd"))
@pytest.mark.parametrize("dtype", DTYPES)
@OUTS
@OFFSETS
def test_mcw_shipped(arch, mode, dtype, out, offset):
    _skip_unmixable(dtype, out)
    _skip_offset(dtype, offset)
    if offset and mode != "train":
        pytest.skip("the offset exercises the batch statistics (training)")
    d = {"f16": "fp16", "f32": "fp32"}.get(dtype, dtype)
    cands = dispatch_bn.shipped_batchnorm_mcw_candidates(mode, d)
    assert cands, "empty shipped multi-channel-per-wave set"
    ran = 0
    for cand in cands:
        spec = cand.spec(dtype, arch, out or "")
        launcher = _launcher(bn.build_batchnorm2d_mcw(spec), arch)
        for shape in _mcw_shapes(cand, spec, arch):
            case = (
                _Bwd(shape, dtype, out=out)
                if mode == "bwd"
                else _Fwd(shape, dtype, True, out=out, offset=offset)
            )
            _launch(
                launcher,
                case.values(),
                bn.batchnorm2d_mcw_grid(case.c, spec),
                cand.block_size,
            )
            case.check()
            ran += 1
    assert ran >= len(cands)


# --------------------------------------------------------------------- #
# Read-once (persistent grid, grid-wide barrier)
# --------------------------------------------------------------------- #


def _resident_ctas(launcher, block_size):
    """CTAs of this kernel that can be co-resident on the device (occupancy x CUs)."""
    from rocke.runtime.hip_module import _resolve_hip, get_device_num_cus

    fn = _resolve_hip().hipModuleOccupancyMaxActiveBlocksPerMultiprocessor
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
    ]
    fn.restype = ctypes.c_int
    blocks = ctypes.c_int(0)
    rc = fn(ctypes.byref(blocks), launcher._live_fn().p, block_size, 0)
    cus = get_device_num_cus(0) or 0
    if rc != 0 or blocks.value < 1 or cus <= 0:
        pytest.skip("occupancy query unavailable")
    return int(blocks.value) * cus


_RO_GEOMS = ((256, 8, 4), (256, 4, 16), (512, 8, 2))  # block, vec, regs
_RO_SHAPE = (4, 8, 8, 8)


@pytest.mark.parametrize("backward", (False, True), ids=("train", "bwd"))
@pytest.mark.parametrize("dtype", ("f16", "bf16", "f32"))
@pytest.mark.parametrize("geom", _RO_GEOMS, ids=lambda g: "b%d_v%d_r%d" % g)
@OUTS
@OFFSETS
def test_read_once(arch, dtype, backward, geom, out, offset):
    _skip_unmixable(dtype, out)
    _skip_offset(dtype, offset)
    if offset and backward:
        pytest.skip("the offset exercises the batch statistics (training)")
    bs, vec, regs = geom
    if dtype == "f32":
        vec //= 2
    spec = ro.BatchNorm2DRoSpec(
        block_size=bs,
        vec=vec,
        regs=regs,
        dtype=dtype,
        wave_size=_wave(arch),
        out_dtype=out or "",
    )
    ok, why = ro.is_valid_ro_spec(spec, arch)
    if not ok:
        pytest.skip(why)
    kernel = (
        ro.build_batchnorm2d_ro_bwd if backward else ro.build_batchnorm2d_ro_train
    )(spec)
    launcher = _launcher(kernel, arch)
    cap = _resident_ctas(launcher, bs)
    n, c, h, w = _RO_SHAPE
    plans = []
    for sn_req, sh_req in ((1, 2), (2, 1), (2, 2), (4, 2)):
        p = ro.batchnorm2d_ro_plan(
            spec, n, c, h, w, sn_req=sn_req, sh_req=sh_req, max_resident=cap
        )
        if p is not None and p not in plans and p.splits >= 2:
            plans.append(p)
    if not plans:
        pytest.skip("no read-once plan admits the shape")
    for plan in plans:
        assert plan.grid <= cap  # co-residency: the barrier would deadlock otherwise
        case = (
            _Bwd(_RO_SHAPE, dtype, out=out)
            if backward
            else _Fwd(_RO_SHAPE, dtype, True, out=out, offset=offset)
        )
        sync = NormBuffer((ro.batchnorm2d_ro_sync_ints(c) + 64,), "i32")
        err = NormBuffer((1,), "i32")
        vals = {
            **case.values(), "SyncI": sync.data_ptr(), "SyncF": sync.data_ptr(),
            "Err": err.data_ptr(), "NChunk": plan.n_chunk, "HwChunk": plan.hw_chunk,
            "SplitHw": plan.sh, "SplitN": plan.sn, "Grid": plan.grid, "MaxSpin": 500_000,
            "Epoch": 0,
        }  # fmt: skip
        _launch(launcher, vals, (plan.grid, 1, 1), bs)
        assert int(err.read()[0]) == 0, "read-once barrier spin bound exhausted"
        case.check()
