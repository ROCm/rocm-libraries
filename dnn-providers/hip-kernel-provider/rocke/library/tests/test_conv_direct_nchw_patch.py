# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native-NCHW patch family (``direct_nchw_patch_{fwd,dgrad,wgrad}``): host
checks.

CPU only. Besides validation, the AOT grid, selection and shape invariance,
every builder is executed op by op on a numpy SIMT model, one workgroup at a
time over the whole grid, and the result is compared with a reference
convolution (the wgrad's partial slots folded as ``direct_wgrad_fold`` does).
The model runs every lane at once; a loop's iterations run at once too, as a
new leading axis of every value computed in its body (the patch loops only
accumulate MFMA products, so the carried accumulators are the sum over that
axis); ``scf_if_else`` runs both regions under a lane mask;
``mfma_f32_32x32x8`` uses the CDNA operand / accumulator lane layout; buffer
loads apply the per-dword range check of the buffer resource and stores
assert alignment and a single writer per element. This checks the kernels'
own index math -- GEMM decode, the dgrad's phase / shift algebra (``m = 2``
overlap), the wgrad partitions, masks at the image and buffer ends -- on small
extents with partial tiles. GPU runs live in the harness, not here.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np
import pytest

from kernels.common import conv_direct_nchw_patch as pt
from kernels.common.conv_args import ConvArgs
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.conv import direct_aot_jobs as daj
from kernels.conv.direct_variants import (
    DIRECT_NCHW_DGRAD,
    DIRECT_NCHW_FWD,
    DIRECT_NCHW_PATCH_DGRAD,
    DIRECT_NCHW_PATCH_FWD,
    DIRECT_NCHW_PATCH_WGRAD,
    DIRECT_NCHW_WGRAD,
    DIRECT_WGRAD_FOLD,
    DIRECT_WGRAD_FOLDED,
    PER_AXIS_PAD_VARIANTS,
    direct_spec_for_problem,
    make_direct_spec,
    variant_layout,
)
from tests import _nchw_conv_ref as nref

_ARCH = "gfx950"


# ---------------------------------------------------------------------------
# numpy SIMT model
# ---------------------------------------------------------------------------


class _Kernel:
    def __init__(self):
        self.attrs = {}


class _Rsrc:
    def __init__(self, buf: np.ndarray, nbytes: int, written: np.ndarray):
        self.buf, self.nbytes, self.written = buf, int(nbytes), written


class _Masked:
    def __init__(self, fb, cond):
        self.fb, self.cond = fb, cond

    def __enter__(self):
        self.fb.masks.append(self.fb.masks[-1] & self.cond)

    def __exit__(self, *exc):
        self.fb.masks.pop()


class _IfElse:
    def __init__(self, fb, cond):
        c = np.broadcast_to(np.asarray(cond, dtype=bool), (fb.T,))
        self.ctx = (_Masked(fb, c), _Masked(fb, ~c))

    def __enter__(self):
        return self.ctx

    def __exit__(self, *exc):
        return False


class _Loop:
    """Uniform bounds; iterations evaluated together on a new leading axis."""

    def __init__(self, fb, lo, hi, inits):
        lo, hi = np.asarray(lo), np.asarray(hi)
        assert lo.ndim == 0 and hi.ndim == 0, "non-uniform loop bounds"
        self.fb, self.lo, self.n = fb, int(lo), max(0, int(hi) - int(lo))
        self.inits = [np.asarray(v, dtype=float) for v in inits]
        self.results = None

    def __enter__(self):
        fb = self.fb
        iv = (self.lo + np.arange(self.n, dtype=np.int64)).reshape(
            (self.n,) + (1,) * (fb.depth + 1)
        )
        fb.depth += 1
        self.mark = len(fb.yields)
        return iv, [np.zeros((self.n,) + v.shape) for v in self.inits]

    def __exit__(self, *exc):
        if exc[0] is not None:
            return False
        fb = self.fb
        fb.depth -= 1
        ys = fb.yields.pop()
        assert len(fb.yields) == self.mark
        self.results = [
            init + np.broadcast_to(y, (self.n,) + init.shape).sum(axis=0)
            for init, y in zip(self.inits, ys)
        ]
        return False


class _FakeBuilder:
    def __init__(self, threads, block_id, args, buffers, written):
        self.kernel = _Kernel()
        self.T, self.bid = threads, block_id
        self.args, self.buffers, self.written_all = args, buffers, written
        self.masks = [np.ones(threads, dtype=bool)]
        self.yields, self.depth = [], 0

    def __call__(self, name):  # IRBuilder(name)
        return self

    def param(self, name, *_a, **_k):
        return self.buffers.get(name, self.args.get(name))

    def const_i32(self, v):
        return np.int64(v)

    def thread_id_x(self):
        return np.arange(self.T, dtype=np.int64)

    def block_id_x(self):
        return np.int64(self.bid)

    add = staticmethod(lambda a, b: np.asarray(a + b, dtype=np.int64))
    sub = staticmethod(lambda a, b: np.asarray(a - b, dtype=np.int64))
    mul = staticmethod(lambda a, b: np.asarray(a * b, dtype=np.int64))

    @staticmethod
    def div(a, b):  # sdiv: truncation towards zero
        a, b = np.asarray(a), np.asarray(b)
        return np.asarray(np.sign(a) * np.sign(b) * (np.abs(a) // np.abs(b)), np.int64)

    @staticmethod
    def mod(a, b):
        a = np.asarray(a)
        return np.asarray(a - _FakeBuilder.div(a, b) * b, dtype=np.int64)

    smin = staticmethod(np.minimum)
    smax = staticmethod(np.maximum)
    cmp_lt = staticmethod(lambda a, b: np.asarray(a < b))
    cmp_ge = staticmethod(lambda a, b: np.asarray(a >= b))
    cmp_eq = staticmethod(lambda a, b: np.asarray(a == b))
    land = staticmethod(lambda a, b: np.asarray(a & b))

    @staticmethod
    def select(c, a, b):
        return np.where(c, a, b)

    def buffer_rsrc(self, buf, nbytes):
        return _Rsrc(buf, nbytes, self.written_all[id(buf)])

    def _ld(self, rsrc, voff, soff, n):
        off = np.asarray(voff + soff, np.int64)
        if n > 1:
            assert np.all((off % 8 == 0) | (off >= pt._OOB_BASE)), "unaligned load"
        out = []
        for e in range(n):
            o = off + 2 * e
            # The range check is per dword for a multi-dword load.
            end = (o // 4) * 4 + 4 if n > 1 else o + 2
            ok = (o >= 0) & (end <= rsrc.nbytes)
            out.append(np.where(ok, rsrc.buf[np.where(ok, o // 2, 0)], 0.0))
        return np.stack(out, axis=-1)

    def buffer_load_vN_f16(self, rsrc, voff, soff, dwords):
        return self._ld(rsrc, voff, soff, 2 * dwords)

    buffer_load_vN_bf16 = buffer_load_vN_f16

    def buffer_load_f16(self, rsrc, voff, soff):
        return self._ld(rsrc, voff, soff, 1)[..., 0]

    buffer_load_bf16 = buffer_load_f16

    def _st(self, rsrc, voff, soff, vals, eb):
        assert self.depth == 0, "store inside a loop"
        off = np.broadcast_to(np.asarray(voff + soff, np.int64), (self.T,))
        vals = np.asarray(vals, dtype=np.float64).reshape(self.T, -1)
        n, mask = vals.shape[1], self.masks[-1]
        if n > 1:
            assert np.all((off % (eb * n) == 0) | ~mask), "unaligned store"
        for e in range(n):
            o = off + eb * e
            ok = mask & (o >= 0) & (o + eb <= rsrc.nbytes)
            idx = o[ok] // eb
            assert len(set(idx.tolist())) == len(idx), "two lanes store one element"
            assert not np.any(rsrc.written[idx]), "element stored twice"
            rsrc.written[idx] = True
            rsrc.buf[idx] = vals[ok, e]

    def buffer_store_vN_f16(self, rsrc, voff, soff, val, dwords, cachepolicy=0):
        assert np.shape(val)[-1] == 2 * dwords
        self._st(rsrc, voff, soff, val, 2)

    buffer_store_vN_bf16 = buffer_store_vN_f16

    def buffer_store_f16(self, rsrc, voff, soff, val):
        self._st(rsrc, voff, soff, val, 2)

    buffer_store_bf16 = buffer_store_f16

    def buffer_store_vN_f32(self, rsrc, voff, soff, val, n):
        assert np.shape(val)[-1] == n
        self._st(rsrc, voff, soff, val, 4)

    def buffer_store_f32(self, rsrc, voff, soff, val):
        self._st(rsrc, voff, soff, val, 4)

    def zero_vec_f32(self, n):
        return np.zeros((self.T, n))

    def vec_pack(self, comps, _elem):
        comps = np.broadcast_arrays(*[np.asarray(c, dtype=float) for c in comps])
        return np.stack(comps, axis=-1)

    @staticmethod
    def vec_extract(v, i):
        return v[..., i]

    vec_trunc_f32_to_f16 = vec_trunc_f32_to_bf16 = staticmethod(lambda v: v)

    def _mfma(self, a, bv, acc):
        """32x32x8: lane l = 32*hi + lo holds A[lo][4*hi + j] and
        B[4*hi + j][lo]; accumulator v of lane l is D[8*(v//4) + 4*hi + v%4][lo]."""
        lead = np.broadcast_shapes(a.shape[:-2], bv.shape[:-2], acc.shape[:-2])
        a = np.broadcast_to(a, lead + (self.T, 4))
        bv = np.broadcast_to(bv, lead + (self.T, 4))
        acc = np.broadcast_to(acc, lead + (self.T, 16))
        nw = self.T // 64
        a6 = a.reshape(lead + (nw, 2, 32, 4))  # hi, lo, j
        A = np.moveaxis(a6, -3, -2).reshape(lead + (nw, 32, 8))  # lo, (hi j)
        b6 = bv.reshape(lead + (nw, 2, 32, 4))
        B = np.moveaxis(b6, -2, -1).reshape(lead + (nw, 8, 32))  # (hi j), lo
        c = acc.reshape(lead + (nw, 2, 32, 4, 4))  # hi, lo, vq, ve
        D = np.moveaxis(c, -3, -1)  # hi, vq, ve, lo
        D = np.moveaxis(D, -4, -3)  # vq, hi, ve, lo
        D = D.reshape(lead + (nw, 32, 32)) + A @ B
        D = D.reshape(lead + (nw, 4, 2, 4, 32))  # vq, hi, ve, lo
        D = np.moveaxis(D, -3, -4)  # hi, vq, ve, lo
        D = np.moveaxis(D, -1, -3)  # hi, lo, vq, ve
        return D.reshape(lead + (self.T, 16))

    mfma_f32_32x32x8_f16 = mfma_f32_32x32x8_bf16 = _mfma

    def scf_if_else(self, cond, result_types=()):
        return _IfElse(self, cond)

    def scf_yield(self, *vals):
        self.yields.append(list(vals))

    def scf_for_iter(self, lo, hi, step, iter_args, **_):
        assert int(step) == 1
        return _Loop(self, lo, hi, [v for _, v in iter_args])


def _run(build, spec, args, bufs):
    written = {id(v): np.zeros(v.size, dtype=bool) for v in bufs.values()}
    orig = pt.IRBuilder
    try:
        for bid in range(spec.grid()[0]):
            pt.IRBuilder = _FakeBuilder(
                spec.threads_per_block, bid, args, bufs, written
            )
            build(spec, _ARCH)
    finally:
        pt.IRBuilder = orig
    return written


# ---------------------------------------------------------------------------
# references
# ---------------------------------------------------------------------------


def _xpad(p, x):
    S = p.stride
    xp = np.zeros(
        (p.N, p.total_c, p.H + 2 * p.PAD + p.KH + S, p.W + 2 * p.PAD_W + p.KW + S)
    )
    xp[:, :, p.PAD : p.PAD + p.H, p.PAD_W : p.PAD_W + p.W] = x
    return xp


def _ref_fwd(p, x, w):
    xp, S = _xpad(p, x), p.stride
    y = np.zeros((p.N, p.total_k, p.Ho, p.Wo))
    for r in range(p.KH):
        for s in range(p.KW):
            win = xp[:, :, r : r + S * p.Ho : S, s : s + S * p.Wo : S]
            y += np.einsum("nchw,kc->nkhw", win, w[:, :, r, s])
    return y


def _ref_dgrad(p, dy, w):
    S = p.stride
    xp = np.zeros(
        (p.N, p.total_c, p.H + 2 * p.PAD + p.KH + S, p.W + 2 * p.PAD_W + p.KW + S)
    )
    for r in range(p.KH):
        for s in range(p.KW):
            xp[:, :, r : r + S * p.Ho : S, s : s + S * p.Wo : S] += np.einsum(
                "nkhw,kc->nchw", dy, w[:, :, r, s]
            )
    return xp[:, :, p.PAD : p.PAD + p.H, p.PAD_W : p.PAD_W + p.W]


def _ref_wgrad(p, x, dy):
    xp, S = _xpad(p, x), p.stride
    dw = np.zeros((p.total_k, p.total_c, p.KH, p.KW))
    for r in range(p.KH):
        for s in range(p.KW):
            win = xp[:, :, r : r + S * p.Ho : S, s : s + S * p.Wo : S]
            dw[:, :, r, s] = np.einsum("nchw,nkhw->kc", win, dy)
    return dw


def _prob(**kw):
    d = dict(N=2, H=12, W=16, groups=1, cpg=3, kpg=40, KH=4, KW=4, PAD=0, stride=4)
    d.update(kw)
    return DirectConvProblem(**d)


def _data(p, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(-3, 4, (p.N, p.total_c, p.H, p.W)).astype(np.float64)
    w = rng.integers(-3, 4, (p.total_k, p.total_c, p.KH, p.KW)).astype(np.float64)
    dy = rng.integers(-3, 4, (p.N, p.total_k, p.Ho, p.Wo)).astype(np.float64)
    return x, w, dy


def model_fwd(spec, x, w):
    p = spec.problem
    y = np.full(p.N * p.total_k * p.Ho * p.Wo, np.nan)
    bufs = {"A": x.ravel().copy(), "B": w.ravel().copy(), "D": y}
    args = ConvArgs.from_problem(p, direction="fwd").to_launch_values(
        1, 2, 3, 2 * x.size, 2 * w.size, 2 * y.size
    )
    _run(pt.build_direct_conv_nchw_patch_fwd, spec, args, bufs)
    return y.reshape(p.N, p.total_k, p.Ho, p.Wo)


def model_dgrad(spec, dy, w):
    p = spec.problem
    wr = np.ascontiguousarray(w.transpose(1, 2, 3, 0))  # [C][KH][KW][K]
    dx = np.full(p.N * p.total_c * p.H * p.W, np.nan)
    bufs = {"A": dy.ravel().copy(), "B": wr.ravel(), "D": dx}
    args = ConvArgs.from_problem(p, direction="fwd").to_launch_values(
        1, 2, 3, 2 * dy.size, 2 * wr.size, 2 * dx.size
    )
    _run(pt.build_direct_conv_nchw_patch_dgrad, spec, args, bufs)
    return dx.reshape(p.N, p.total_c, p.H, p.W)


def model_wgrad(spec, x, dy):
    p = spec.problem
    parts, T, K = spec.n_partitions(), spec.taps, p.total_k
    ws = np.full(parts * T * K, np.nan)
    bufs = {"A": dy.ravel().copy(), "B": x.ravel().copy(), "D": ws}
    args = ConvArgs.from_problem(p, direction="wgrad").to_launch_values(
        1, 2, 3, 2 * dy.size, 2 * x.size, spec.workspace_bytes()
    )
    written = _run(pt.build_direct_conv_nchw_patch_wgrad, spec, args, bufs)
    assert written[id(ws)].all(), "partial slot left unwritten"
    # direct_wgrad_fold: dW[k * taps + t] = sum_part ws[part][t][k].
    dw = ws.reshape(parts, T, K).sum(axis=0).T
    return dw.reshape(K, p.cpg, p.KH, p.KW)


# ---------------------------------------------------------------------------
# model vs reference
# ---------------------------------------------------------------------------

_SMALL = dict(tm=1, tn=1, waves_m=1, waves_n=2, ku=2)
_BIG = dict(tm=2, tn=2, waves_m=2, waves_n=2, ku=1)
_TALL = dict(tm=2, tn=1, waves_m=1, waves_n=1, ku=4)

_SHAPES = {
    # 4x4 s4 C3 stem, partial tiles (K 40), Wo 4
    "s4": dict(),
    # odd image count, Wo 3 (scalar epilogue path), 16x16 s16
    "s16": dict(N=3, H=32, W=48, KH=16, KW=16, stride=16, kpg=40),
    # 1x16 s(1,8) p(0,4) audio, m = 2 overlap, W % 8 != 0
    "a8": dict(N=2, H=1, W=40, KH=1, KW=16, stride=8, pad_w=4, cpg=16, kpg=40),
    "a8w": dict(N=1, H=1, W=64, KH=1, KW=16, stride=8, pad_w=4, cpg=8, kpg=16),
    # m = 2 on both axes with row and column padding (a generality check)
    "m22": dict(N=1, H=10, W=12, KH=8, KW=8, stride=4, PAD=2, pad_w=4, cpg=2, kpg=8),
}


@pytest.mark.parametrize("knobs", [_SMALL, _BIG, _TALL], ids=["small", "big", "tall"])
@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_fwd_model_matches_reference(shape, knobs):
    p = _prob(**_SHAPES[shape])
    spec = pt.DirectNchwPatchFwdSpec(problem=p, **knobs)
    ok, why = pt.is_valid_direct_nchw_patch_fwd_spec(spec, _ARCH)
    assert ok, why
    x, w, _ = _data(p)
    np.testing.assert_array_equal(model_fwd(spec, x, w), _ref_fwd(p, x, w))


@pytest.mark.parametrize("knobs", [_SMALL, _BIG, _TALL], ids=["small", "big", "tall"])
@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_dgrad_model_matches_reference(shape, knobs):
    p = _prob(**_SHAPES[shape])
    spec = pt.DirectNchwPatchDgradSpec(problem=p, **knobs)
    ok, why = pt.is_valid_direct_nchw_patch_dgrad_spec(spec, _ARCH)
    assert ok, why
    _, w, dy = _data(p)
    np.testing.assert_array_equal(model_dgrad(spec, dy, w), _ref_dgrad(p, dy, w))


@pytest.mark.parametrize("tb", [1, 7, 64])
@pytest.mark.parametrize("knobs", [_SMALL, _BIG], ids=["small", "big"])
@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_wgrad_model_matches_reference(shape, knobs, tb):
    p = _prob(**_SHAPES[shape])
    spec = pt.DirectNchwPatchWgradSpec(problem=p, target_blocks=tb, **knobs)
    ok, why = pt.is_valid_direct_nchw_patch_wgrad_spec(spec, _ARCH)
    assert ok, why
    x, _, dy = _data(p)
    np.testing.assert_array_equal(model_wgrad(spec, x, dy), _ref_wgrad(p, x, dy))


def test_tail_probe_exact():
    """The harness tail probe (one at the first and last element of every
    plane, the other operand ones) on a shape whose buffers end on a partial
    tile: every element reaches its outputs."""
    p = _prob(**_SHAPES["a8"])
    x, w, dy = (np.zeros(s) for s in ((2, 16, 1, 40), (40, 16, 1, 16), (2, 40, 1, 5)))
    x[:, :, 0, 0] = x[:, :, -1, -1] = 1
    dy[:, :, 0, 0] = dy[:, :, -1, -1] = 1
    w1 = np.ones_like(w)
    for kn in (_SMALL, _BIG):
        np.testing.assert_array_equal(
            model_fwd(pt.DirectNchwPatchFwdSpec(problem=p, **kn), x, w1),
            _ref_fwd(p, x, w1),
        )
        np.testing.assert_array_equal(
            model_dgrad(pt.DirectNchwPatchDgradSpec(problem=p, **kn), dy, w1),
            _ref_dgrad(p, dy, w1),
        )
        np.testing.assert_array_equal(
            model_wgrad(
                pt.DirectNchwPatchWgradSpec(problem=p, **kn), x, np.ones_like(dy)
            ),
            _ref_wgrad(p, x, np.ones_like(dy)),
        )


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def test_validation_refusals():
    cases = (
        (pt.DirectNchwPatchFwdSpec, _prob(W=18), "multiples of 4"),
        (
            pt.DirectNchwPatchFwdSpec,
            _prob(KH=3, KW=3, stride=3, W=18),
            "multiples of 4",
        ),
        (pt.DirectNchwPatchFwdSpec, _prob(groups=3, cpg=1, kpg=8), "groups"),
        (pt.DirectNchwPatchFwdSpec, _prob(dtype="fp32"), "dtype"),
        (pt.DirectNchwPatchFwdSpec, _prob(dil_h=2, dil_w=2), "dilation"),
        (pt.DirectNchwPatchDgradSpec, _prob(KH=12, KW=12, H=24, W=24), "strides"),
        (pt.DirectNchwPatchDgradSpec, _prob(kpg=36), "multiple of 8"),
        # a 1 x 16 s8 filter on a 2-D image (H > 1) is not a patch dgrad
        (pt.DirectNchwPatchDgradSpec, _prob(**dict(_SHAPES["a8"], H=2)), "row strides"),
        (pt.DirectNchwPatchWgradSpec, _prob(kpg=38), "multiple of 4"),
        (
            pt.DirectNchwPatchFwdSpec,
            _prob(N=4096, cpg=64, H=512, W=512),
            "masked-access",
        ),
    )
    for cls, p, why in cases:
        ok, msg = pt._is_valid(cls(problem=p), _ARCH)
        assert not ok and why in msg, (cls.__name__, p, msg)
    for knobs in (dict(tm=3), dict(ku=3), dict(waves_m=8, waves_n=4), dict(tm=4, tn=4)):
        ok, _ = pt._is_valid(pt.DirectNchwPatchFwdSpec(problem=_prob(), **knobs), _ARCH)
        assert not ok, knobs


def test_row_step_and_grid():
    a8 = _prob(**_SHAPES["a8"])
    assert pt.patch_row_step(a8) == 1 and pt.patch_row_step(_prob()) == 4
    d = pt.DirectNchwPatchDgradSpec(problem=a8)
    assert d.phase_grid() == (1, 6) and d.gemm_dims() == (16 * 8, 2 * 6)
    f = pt.DirectNchwPatchFwdSpec(problem=_prob(), **_SMALL)
    assert f.grid() == (-(-2 * 3 * 4 // 32) * -(-40 // 64), 1, 1)
    wg = pt.DirectNchwPatchWgradSpec(problem=_prob(), target_blocks=7, **_SMALL)
    assert wg.tiles() == 2 and wg.n_partitions() == 3 and wg.grid() == (6, 1, 1)
    assert wg.workspace_bytes() == 4 * 3 * 40 * 48 and wg.fold_channels() == 40


def test_names_are_unique_per_knob():
    seen = set()
    for cls in (
        pt.DirectNchwPatchFwdSpec,
        pt.DirectNchwPatchDgradSpec,
        pt.DirectNchwPatchWgradSpec,
    ):
        for kn in (_SMALL, _BIG, _TALL):
            for p in (
                _prob(),
                _prob(**_SHAPES["a8"]),
                dataclasses.replace(_prob(), dtype="bf16"),
            ):
                n = cls(problem=p, **kn).kernel_name()
                assert n not in seen
                seen.add(n)


# ---------------------------------------------------------------------------
# registry / AOT grid / selection
# ---------------------------------------------------------------------------

_VARIANTS = (DIRECT_NCHW_PATCH_FWD, DIRECT_NCHW_PATCH_DGRAD, DIRECT_NCHW_PATCH_WGRAD)


def test_layout_per_axis_padding_and_fold():
    for v in _VARIANTS:
        assert variant_layout(v) == "NCHW"
        assert v in PER_AXIS_PAD_VARIANTS
    assert DIRECT_NCHW_PATCH_WGRAD in DIRECT_WGRAD_FOLDED
    assert DIRECT_NCHW_PATCH_FWD not in DIRECT_WGRAD_FOLDED


def test_grid_probe_and_count():
    """Caps rows, knobs, probes every knob validates on, identities that
    round-trip, the wgrad's fold jobs, and the instance count (+28 per dtype:
    6 fwd, 6 dgrad, 8 wgrad, 8 folds: fp32 and 16-bit dW)."""
    want = {
        DIRECT_NCHW_PATCH_FWD: (
            "fwd",
            {(4, 4, 0, 0, 4, 0), (16, 16, 0, 0, 16, 0), (1, 16, 0, 4, 8, 0)},
        ),
        DIRECT_NCHW_PATCH_DGRAD: (
            "dgrad",
            {(4, 4, 0, 0, 4, 0), (16, 16, 0, 0, 16, 0), (1, 16, 0, 4, 8, 0)},
        ),
        DIRECT_NCHW_PATCH_WGRAD: (
            "wgrad",
            {
                (4, 4, 0, 0, 4, 3),
                (16, 16, 0, 0, 16, 3),
                (1, 16, 0, 4, 8, 128),
                (1, 16, 0, 4, 8, 256),
            },
        ),
    }
    seen = set()
    for v, (want_dir, want_keys) in want.items():
        direction, rows = daj.DIRECT_NCHW_CAPABILITIES[v]
        assert direction == want_dir
        assert {
            (c.KH, c.KW, c.PAD, c.PAD_W, c.stride, c.cpg) for c in rows
        } == want_keys
        for c in rows:
            _, jobs = daj._caps_jobs(_ARCH, 64, v, direction, c, "fp16")
            grid = list(daj._knob_grid(v, _ARCH, "fp16", c))
            mains = [j for _, j in jobs if j.identity.algorithm == v]
            assert len(mains) == len(grid) == 2
            folds = [j for _, j in jobs if j.identity.algorithm == DIRECT_WGRAD_FOLD]
            if v == DIRECT_NCHW_PATCH_WGRAD:
                # The fp32 fold and the one that writes the 16-bit dW itself.
                taps = c.cpg * c.KH * c.KW
                assert {json.dumps(j.spec_kwargs) for j in folds} == {
                    json.dumps({"taps": taps}),
                    json.dumps({"taps": taps, "out": "fp16"}),
                }
            else:
                assert not folds
            for job in mains:
                probe = daj.probe_problem(c, "fp16", v, job.spec_kwargs)
                spec, why = direct_spec_for_problem(
                    v, probe, job.spec_kwargs, _ARCH, 64
                )
                assert spec is not None, why
                assert (
                    daj.direct_job_for_identity(job.identity).spec_kwargs
                    == job.spec_kwargs
                )
            seen.update(key for key, _ in jobs)
    assert len(seen) == 28


def test_ir_is_shape_invariant():
    """Batch, channels (fwd / dgrad), K and the extents are kernargs."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    from kernels.conv.direct_variants import select_direct_kernel_builder

    for v in _VARIANTS:
        for c in daj.DIRECT_NCHW_CAPABILITIES[v][1]:
            knobs = next(daj._knob_grid(v, _ARCH, "fp16", c))
            probe = daj.probe_problem(c, "fp16", v, knobs)
            shas = set()
            for n, h, w, cc, k in ((1, 1, 1, 1, 0), (3, 2, 2, 2, 8), (2, 4, 3, 4, 24)):
                one_d = probe.H == 1
                p = dataclasses.replace(
                    probe,
                    N=n,
                    H=1 if one_d else probe.H * h,
                    W=probe.W * w,
                    cpg=probe.cpg if v == DIRECT_NCHW_PATCH_WGRAD else probe.cpg * cc,
                    kpg=probe.kpg + k,
                )
                spec = make_direct_spec(v, p, knobs, 64)
                ir = lower_kernel_to_llvm(
                    select_direct_kernel_builder(v, spec, _ARCH), arch=_ARCH
                )
                shas.add(hashlib.sha256(ir.encode()).hexdigest())
            assert len(shas) == 1, (v, c)


_CORPUS = (
    # (cmd shape, dtype) of each Z3 class
    "convbfp16 -F {d} -n 64 -c 3 -k 128 -H 224 -W 224 -y 4 -x 4 -p 0 -q 0 -u 4 -v 4",
    "convbfp16 -F {d} -n 16 -c 3 -k 1280 -H 1024 -W 1024 -y 16 -x 16 -p 0 -q 0 -u 16 -v 16",
    "convbfp16 -F {d} -n 128 -c 3 -k 768 -H 224 -W 224 -y 16 -x 16 -p 0 -q 0 -u 16 -v 16",
    "convfp16 -F {d} -n 32 -c 128 -k 256 -H 1 -W 25600 -y 1 -x 16 -p 0 -q 4 -u 1 -v 8",
    "convfp16 -F {d} -n 1 -c 256 -k 512 -H 1 -W 1600 -y 1 -x 16 -p 0 -q 4 -u 1 -v 8",
)


@pytest.mark.parametrize("cmd", _CORPUS)
def test_corpus_rows_select_the_family(cmd):
    """Every Z3 class passes the front end (the audio rows' (1, 8) stride
    folded into 8) and every cached knob of its caps row serves it; the dense
    native-NCHW families still refuse it."""
    parse_miopen_cmd_direct = nref.import_parse_miopen_cmd_direct()

    tail = " -l 1 -j 1 -g 1 -m conv -I NHWC -O NHWC -f NHWC"
    for d, v, dense in (
        (1, DIRECT_NCHW_PATCH_FWD, DIRECT_NCHW_FWD),
        (2, DIRECT_NCHW_PATCH_DGRAD, DIRECT_NCHW_DGRAD),
        (4, DIRECT_NCHW_PATCH_WGRAD, DIRECT_NCHW_WGRAD),
    ):
        p, _dt, _ = parse_miopen_cmd_direct(cmd.format(d=d) + tail)
        rows = [
            c
            for c in daj.DIRECT_NCHW_CAPABILITIES[v][1]
            if (c.KH, c.KW, c.stride, c.PAD, c.PAD_W)
            == (p.KH, p.KW, p.stride, p.PAD, p.PAD_W)
            and c.cpg in (0, p.cpg)
        ]
        assert len(rows) == 1, (v, p)
        for knobs in daj._knob_grid(v, _ARCH, p.dtype, rows[0]):
            spec, why = direct_spec_for_problem(v, p, knobs, _ARCH, 64)
            assert spec is not None, (v, why)
        spec, _ = direct_spec_for_problem(dense, p, {}, _ARCH, 64)
        assert spec is None


def test_plans_bind_the_direct_abi_and_the_fold():
    from benchmarks.common import direct_kernel_sweep as dks
    from kernels.common.conv_abi import conv_direct_args_signature

    class _Cache:
        def entry_meta(self, ident):
            return {"kernel_name": f"helper_{ident.algorithm}"}

        def hsaco_path(self, ident):
            return f"/cache/{ident.algorithm}.hsaco"

    p = _prob(N=4, H=224, W=224, kpg=128, dtype="bf16")
    for v in _VARIANTS:
        caps = daj.DIRECT_NCHW_CAPABILITIES[v][1][0]
        knobs = next(daj._knob_grid(v, _ARCH, "bf16", caps))
        ident = daj._identity(
            _ARCH,
            64,
            v,
            f"direct_{daj.DIRECT_NCHW_CAPABILITIES[v][0]}",
            caps,
            knobs,
            "bf16",
        )
        plan, why = dks.plan_for(
            _Cache(), ident, "/cache/x.hsaco", {"kernel_name": "k"}, p, _ARCH
        )
        assert plan is not None, why
        spec = make_direct_spec(v, p, knobs, 64)
        if v != DIRECT_NCHW_PATCH_WGRAD:
            (step,) = plan.steps
            assert step.grid == spec.grid() and step.conv_args.direction == "fwd"
            assert step.signature == conv_direct_args_signature("bf16")
        else:
            main, fold = plan.steps
            assert main.buffers == ("dy", "x", "ws") and main.grid == spec.grid()
            assert main.signature == conv_direct_args_signature(
                "bf16", direction="wgrad"
            )
            assert plan.workspaces == {"ws": spec.workspace_bytes()}
            assert dict(fold.scalars) == {"parts": spec.n_partitions(), "channels": 128}


# ---------------------------------------------------------------------------
# GPU (gfx950, not run on the host): against a numpy reference, one shape per
# class
# ---------------------------------------------------------------------------

_TOL = {"fp16": 5e-3, "bf16": 1.5e-2}


def _gpu_skip_reason() -> str:
    from rocke.runtime.hip_module import get_device_arch

    arch = get_device_arch(0)
    if not arch:
        return "no ROCm GPU detected"
    if arch != _ARCH:
        return f"needs a {_ARCH} GPU (got {arch!r})"
    return ""


_GPU_SHAPES = [
    dict(N=3, H=56, W=60, cpg=3, kpg=128, dtype="bf16"),
    dict(N=2, H=64, W=48, cpg=3, kpg=96, KH=16, KW=16, stride=16, dtype="bf16"),
    dict(N=3, H=1, W=200, cpg=32, kpg=64, KH=1, KW=16, stride=8, pad_w=4, dtype="fp16"),
]


def _gpu_conv_kw(p):
    return dict(stride=(1 if p.H == 1 else p.stride, p.stride), pad=(p.PAD, p.PAD_W))


def _gpu_weights(p):
    return nref.device_array(
        nref.seeded_uniform((p.total_k, p.cpg, p.KH, p.KW)), p.dtype
    )


def _gpu_fwd_data(p):
    """Device X, W (KCYX) and the fp64 reference Y."""
    W, w32 = _gpu_weights(p)
    X, x32 = nref.device_array(
        nref.seeded_uniform((p.N, p.total_c, p.H, p.W), 1), p.dtype
    )
    return X, W, nref.conv_fwd(x32, w32, **_gpu_conv_kw(p))


def _gpu_dgrad_data(p):
    """Device dY, W (KCYX) and the fp64 reference dX."""
    W, w32 = _gpu_weights(p)
    dY, dy32 = nref.device_array(
        nref.seeded_uniform((p.N, p.total_k, p.Ho, p.Wo), 1), p.dtype
    )
    dx = nref.conv_dgrad(dy32, w32, (p.N, p.total_c, p.H, p.W), **_gpu_conv_kw(p))
    return dY, W, dx


def _gpu_wgrad_data(p):
    """Device X, dY and the fp64 reference dW."""
    X, x32 = nref.device_array(nref.seeded_uniform((p.N, p.total_c, p.H, p.W)), p.dtype)
    dY, dy32 = nref.device_array(
        nref.seeded_uniform((p.N, p.total_k, p.Ho, p.Wo), 1), p.dtype
    )
    dw_ = nref.conv_wgrad(x32, dy32, (p.total_k, p.cpg, p.KH, p.KW), **_gpu_conv_kw(p))
    return X, dY, dw_


@pytest.mark.parametrize("shape", _GPU_SHAPES)
def test_gpu_inputs_build_on_cpu(shape):
    p = _prob(**shape)
    X, W, y = _gpu_fwd_data(p)
    assert y.shape == (p.N, p.total_k, p.Ho, p.Wo) and np.isfinite(y).all()
    dY, W, dx = _gpu_dgrad_data(p)
    assert dx.shape == (p.N, p.total_c, p.H, p.W) and np.isfinite(dx).all()
    X, dY, dw_ = _gpu_wgrad_data(p)
    assert dw_.shape == (p.total_k, p.cpg, p.KH, p.KW) and np.isfinite(dw_).all()


@pytest.mark.gpu
@pytest.mark.parametrize("shape", _GPU_SHAPES)
@pytest.mark.parametrize("direction", ["fwd", "dgrad"])
def test_gpu_fwd_dgrad_match_reference(shape, direction):
    why = _gpu_skip_reason()
    if why:
        pytest.skip(why)
    from rocke import compile_kernel

    p = _prob(**shape)
    for knobs in (
        dict(tm=1, tn=1, waves_m=2, waves_n=2, ku=2),
        dict(tm=2, tn=2, waves_m=2, waves_n=2, ku=4),
    ):
        if direction == "fwd":
            X, W, want = _gpu_fwd_data(p)
            spec = pt.DirectNchwPatchFwdSpec(problem=p, **knobs)
            art = compile_kernel(
                pt.build_direct_conv_nchw_patch_fwd(spec, _ARCH), arch=_ARCH
            )
            a, b = X, W
        else:
            dY, W, want = _gpu_dgrad_data(p)
            spec = pt.DirectNchwPatchDgradSpec(problem=p, **knobs)
            art = compile_kernel(
                pt.build_direct_conv_nchw_patch_dgrad(spec, _ARCH), arch=_ARCH
            )
            a, b = dY, np.ascontiguousarray(W.transpose(1, 2, 3, 0))
        out = nref.launch_direct(
            art,
            p,
            spec.threads_per_block,
            spec.grid(),
            a,
            b,
            nref.nan_fill(want.shape, p.dtype),
        )
        rel = nref.rel_err(nref.from_device(out, p.dtype), want)
        assert rel < _TOL[p.dtype], (spec.kernel_name(), rel, _TOL[p.dtype])


@pytest.mark.gpu
@pytest.mark.parametrize("shape", _GPU_SHAPES)
def test_gpu_wgrad_matches_reference(shape):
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

    p = _prob(**shape)
    X, dY, want = _gpu_wgrad_data(p)
    spec = pt.DirectNchwPatchWgradSpec(problem=p, target_blocks=64)
    fold = DwWgradFoldSpec(taps=spec.taps)
    art = compile_kernel(pt.build_direct_conv_nchw_patch_wgrad(spec, _ARCH), arch=_ARCH)
    fold_art = compile_kernel(build_dw_wgrad_fold(fold, _ARCH), arch=_ARCH)
    dW = np.full((p.total_k, p.cpg, p.KH, p.KW), np.nan, np.float32)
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
            signature=conv_direct_args_signature(p.dtype, direction="wgrad"),
        )(
            ConvArgs.from_problem(p, direction="wgrad").to_launch_values(
                int(bufs[0]), int(bufs[1]), int(bufs[2]), dY.nbytes, X.nbytes, ws_bytes
            ),
            config=LaunchConfig(grid=spec.grid(), block=(spec.threads_per_block, 1, 1)),
        )
        grid, block = fold.launch_geometry(p.total_k)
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
                "channels": p.total_k,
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
    assert rel < 1e-2, (spec.kernel_name(), rel)
