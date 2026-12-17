# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native-NCHW W / Wo tails at the end of a buffer, and the tail caps rows of
the strided pointwise and 5x5 wgrad / dgrad layers.

The ``w_tail`` binaries load 8-element runs that cross the row end (the
commit zeroes the columns past ``W``). The range check of a multi-dword buffer
load is per dword: when the buffer's last run has an odd number of elements
left, the dword that holds its last element and the first one past the buffer
reads zero, and that element is lost (one term of the outputs that read it;
a fp16 3x3 stride-2 stem at N 64 failed verify by that term alone). The loads
and the commit stay as they were; the workgroups whose window holds that
element (a uniform condition on the tile, the chunk and the image) re-read it
with a 2-byte load and, after a barrier, write it over its LDS slot
(``tail_end_load``), out of the common path.

CPU checks: a numpy model of the run loads (per-dword range check; the
channel in the voffset as fwd / dgrad, or in the soffset as wgrad, gives the
same offsets) shows the loads lose exactly the buffer's last element when the
width is odd and nothing else, so restoring that one element restores the
tensor; on the stem shape it reproduces the harness error the GPU reported;
the AOT rows and count, names, IR shape invariance, the selection of the
corpus shapes. The GPU class (skipped without a gfx950) checks the w_tail
binaries with data only in the last row; it is not run on the CPU node.
"""

from __future__ import annotations

import numpy as np
import pytest

from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.conv import direct_aot_jobs as daj
from kernels.conv.direct_variants import (
    DIRECT_NCHW_DGRAD,
    DIRECT_NCHW_FWD,
    DIRECT_NCHW_WGRAD,
    direct_spec_for_problem,
    make_direct_spec,
    select_direct_kernel_builder,
    validate_direct_spec,
)
from tests import _direct_nchw_numeric as dnum
from tests import _nchw_conv_ref as nref

_ARCH = "gfx950"
_RUN = 8


# ---------------------------------------------------------------------------
# numpy model of the run loads
# ---------------------------------------------------------------------------


def _buffer_load(mem, a, width):
    """``width``-element loads at byte offsets ``a`` (any parity) with the
    per-dword range check: a dword not wholly inside the buffer reads zero."""
    nbytes = 2 * mem.size
    out = np.zeros(a.shape + (width,), mem.dtype)
    for j in range(width):
        d = a + 4 * (j // 2)  # the dword element j is in
        ok = (d >= 0) & (d + 4 <= nbytes)
        idx = np.clip(a // 2 + j, 0, mem.size - 1)
        out[..., j] = np.where(ok, mem[idx], 0)
    return out


def _staged(X, fix=True):
    """What the w_tail staging of the NCHW tensor ``X`` [N, C, H, W] puts in
    LDS: every row in 8-wide runs from column 0, the columns past ``W``
    dropped; with ``fix``, the buffer's last element written over its slot
    (in the model every workgroup holds it)."""
    N, C, H, W = X.shape
    mem = X.reshape(-1)
    n, c, h, v = np.meshgrid(
        np.arange(N),
        np.arange(C),
        np.arange(H),
        np.arange(-(-W // _RUN)),
        indexing="ij",
    )
    w0 = v * _RUN
    rem = W - w0
    a = 2 * (((n * C + c) * H + h) * W + w0)
    runs = _buffer_load(mem, a, _RUN)
    seen = np.full(X.shape, np.nan, np.float32)
    for e in range(_RUN):
        keep = e < rem
        seen[n[keep], c[keep], h[keep], w0[keep] + e] = runs[..., e][keep]
    if fix:
        seen[-1, -1, -1, -1] = mem[-1]
    return seen


@pytest.mark.parametrize(
    "shape",
    [
        (1, 3, 5, 299),
        (2, 3, 4, 19),
        (2, 48, 3, 35),
        (1, 768, 1, 1),  # dY of the 5x5 "valid" layer on 5x5 maps
        (2, 2016, 1, 7),  # dY of the strided pointwise on 14x14 maps
        (2, 5, 5, 5),
        (2, 8, 3, 7),  # the 7x7 wgrad maps
        (1, 9, 2, 3),
        (2, 4, 3, 14),  # even widths never lose an element
        (1, 3, 2, 17),
        (1, 1, 1, 3),  # a single run
    ],
)
def test_run_load_model(shape):
    X = (np.arange(np.prod(shape), dtype=np.float32) % 1000 + 1).reshape(shape)
    assert np.array_equal(_staged(X), X)
    old = _staged(X, fix=False)
    lost = np.argwhere(old.reshape(-1) != X.reshape(-1)).reshape(-1)
    assert lost.tolist() == ([X.size - 1] if shape[3] % 2 else [])


def _stem_image(i, last=None):
    """Image ``i`` of the stem data (fp16, uniform in [-1, 1]); ``last``
    pins the image's last element."""
    rng = np.random.default_rng(i)
    X = (rng.random((1, 3, 299, 299), dtype=np.float32) * 2 - 1).astype(np.float16)
    if last is not None:
        X[0, -1, -1, -1] = last
    return X


def _stem_weights():
    rng = np.random.default_rng(1 << 20)
    return (rng.random((32, 3, 3, 3), dtype=np.float32) * 2 - 1).astype(np.float16)


def _stem_conv(X, W):
    return dnum.conv_fwd(X.astype(np.float32), W.astype(np.float32), 2).astype(
        np.float32
    )


@pytest.mark.parametrize(
    "N, last, exceeds",
    [(64, 0.99, True), (1, 0.05, False), (16, 0.05, False), (128, 0.05, False)],
)
def test_stem_harness_error(N, last, exceeds):
    """The fp16 3x3 stride-2 stem (C 3, K 32, 299 x 299) at N 64: losing X's
    last element is the error a GPU verify reported for both binaries (a bound
    of 0.05); the loss is one product of the element with a weight, over the
    largest output of the batch, so it exceeds the bound for an element near
    the top of the data range and stays under it for a small one. The fix
    restores the element. Image ``i`` of the batch is seeded by ``i``; the
    last image's last element is pinned."""
    from benchmarks.common.direct_kernel_sweep import DIRECT_VERIFY_TOL

    tol = DIRECT_VERIFY_TOL["fp16"]
    W = _stem_weights()
    top = 0.0
    for i in range(N - 1):
        top = max(top, float(np.abs(_stem_conv(_stem_image(i), W)).max()))
    X = _stem_image(N - 1, last)
    want = _stem_conv(X, W)
    top = max(top, float(np.abs(want).max()), 1.0)
    tail = X[:, -1:, -2:].astype(np.float32)  # the last plane's last two rows
    assert np.array_equal(_staged(tail), tail)
    old = _staged(tail, fix=False)
    Xo = X.copy()
    Xo[:, -1:, -2:] = old.astype(np.float16)
    out = _stem_conv(Xo, W)
    rel = float(np.abs(out.astype(np.float16).astype(np.float32) - want).max() / top)
    assert (rel > tol) == exceeds, (N, rel)


# The kernels' fix: the products of the lost element, added after the
# epilogue by the workgroups that computed with it (fwd / dgrad: the outputs of
# their tile; wgrad: their dW slice, the tiles of their split, the X element's
# product with the dY element only once). Reference: numpy, fp64.


def _ref(direction, X, Wt, dY, S, P, D):
    """fp64 reference; ``S`` / ``P`` / ``D`` are scalars of both axes."""
    if direction == "fwd":
        return dnum.conv_fwd(X, Wt, S, P, D)
    if direction == "dgrad":
        return dnum.conv_dgrad(dY, Wt, X.shape, S, P, D)
    return dnum.conv_wgrad(X, dY, Wt.shape, S, P, D)


def _tdiv(a, b):
    """The kernels' signed division (truncating)."""
    return int(a / b)


def _lost(t):
    out = t.copy()
    out.flat[-1] = 0
    return out


@pytest.mark.parametrize(
    "shape",
    [
        # N, C, K, H, W, KH, KW, S, P, D, TI, TJ
        (2, 3, 4, 19, 19, 3, 3, 2, 0, 1, 4, 8),
        (2, 3, 5, 9, 35, 5, 5, 1, 2, 1, 8, 16),
        (1, 2, 3, 13, 13, 3, 3, 1, 2, 2, 4, 8),
        (2, 2, 3, 7, 7, 3, 3, 1, 1, 1, 8, 16),
        (1, 2, 2, 5, 5, 5, 5, 1, 0, 1, 1, 32),
        (2, 3, 2, 14, 14, 1, 1, 2, 0, 1, 4, 8),
        (1, 2, 3, 17, 17, 3, 3, 2, 1, 1, 2, 8),
        (2, 2, 2, 23, 23, 3, 3, 1, 4, 4, 4, 8),
        (1, 2, 2, 33, 33, 3, 3, 1, 12, 12, 2, 16),
    ],
)
def test_lost_element_fix_model(shape):
    """fwd / dgrad / wgrad: the plain result without the lost element plus
    the per-workgroup fix of the kernels equals the reference; the kernels'
    uniform gate (tile against the window of the element's outputs, split
    against the window's tiles) admits every workgroup that has a product."""
    N, C, K, H, W, KH, KW, S, P, D, TI, TJ = shape
    rng = np.random.default_rng(1)
    X = rng.random((N, C, H, W)) - 0.5
    Wt = rng.random((K, C, KH, KW)) - 0.5
    Ho = (H + 2 * P - D * (KH - 1) - 1) // S + 1
    Wo = (W + 2 * P - D * (KW - 1) - 1) // S + 1
    dY = rng.random((N, K, Ho, Wo)) - 0.5
    x_l, dy_l = X.flat[-1], dY.flat[-1]

    # fwd: Y[N-1, k, ho, wo] += X_last * W[k, C-1, r, s], per output tile.
    Y = _ref("fwd", _lost(X), Wt, dY, S, P, D)
    h_top, w_top = H - 1 + P, W - 1 + P
    ho_lo, ho_hi = _tdiv(h_top - (KH - 1) * D, S), _tdiv(h_top, S)
    wo_lo, wo_hi = _tdiv(w_top - (KW - 1) * D, S), _tdiv(w_top, S)
    for i0 in range(0, Ho, TI):
        for j0 in range(0, Wo, TJ):
            gate = i0 <= ho_hi and i0 + TI > ho_lo and j0 <= wo_hi and j0 + TJ > wo_lo
            for r in range(KH):
                hn = H - 1 + P - r * D
                if hn < 0 or hn % S or not i0 <= hn // S < min(i0 + TI, Ho):
                    continue
                for s in range(KW):
                    wn = W - 1 + P - s * D
                    if wn < 0 or wn % S or not j0 <= wn // S < min(j0 + TJ, Wo):
                        continue
                    assert gate
                    Y[N - 1, :, hn // S, wn // S] += x_l * Wt[:, C - 1, r, s]
    assert np.allclose(Y, _ref("fwd", X, Wt, dY, S, P, D))

    # dgrad: dX[N-1, c, h, w] += dY_last * W[K-1, c, r, s], per dX tile in
    # phase-grid units (h // S, w // S).
    dX = _ref("dgrad", X, Wt, _lost(dY), S, P, D)
    lo = (Ho - 1) * S - P
    hq_lo, hq_hi = _tdiv(lo, S), _tdiv(lo + (KH - 1) * D, S)
    wq_lo, wq_hi = _tdiv((Wo - 1) * S - P, S), _tdiv((Wo - 1) * S - P + (KW - 1) * D, S)
    for i0 in range(0, -(-H // S), TI):
        for j0 in range(0, -(-W // S), TJ):
            gate = i0 <= hq_hi and i0 + TI > hq_lo and j0 <= wq_hi and j0 + TJ > wq_lo
            for r in range(KH):
                h = (Ho - 1) * S - P + r * D
                if not (0 <= h < H and i0 <= h // S < i0 + TI):
                    continue
                for s in range(KW):
                    w = (Wo - 1) * S - P + s * D
                    if 0 <= w < W and j0 <= w // S < j0 + TJ:
                        assert gate
                        dX[N - 1, :, h, w] += dy_l * Wt[K - 1, :, r, s]
    assert np.allclose(dX, _ref("dgrad", X, Wt, dY, S, P, D))

    # wgrad: both lost; the spatial tiles of image-major order split over
    # three workgroups; filter rows in two groups where KH allows.
    # (Only an odd width loses its tail element.)
    Xp, dYp = _lost(X) if W % 2 else X, _lost(dY) if Wo % 2 else dY
    dW = _ref("wgrad", Xp, Wt, dYp, S, P, D)
    TH, TW = 2, 8
    nht, nwt = -(-Ho // TH), -(-Wo // TW)
    n_t = N * nht * nwt
    per = -(-n_t // 3)
    yg = KH // 2 if KH % 2 == 0 and KH > 1 else KH
    for z in range(3):
        t_lo, t_hi = z * per, min(z * per + per, n_t)

        def tile(ho, wo):
            return ((N - 1) * nht + _tdiv(ho, TH)) * nwt + _tdiv(wo, TW)

        def in_wg(ho, wo):
            return t_lo <= tile(ho, wo) < t_hi

        for y0 in range(0, KH, yg):
            hi, wi = H + P - 1 - y0 * D, W + P - 1
            span = (
                tile(
                    _tdiv(max(hi - (yg - 1) * D, 0), S),
                    _tdiv(max(wi - (KW - 1) * D, 0), S),
                )
                < t_hi
                and tile(min(_tdiv(hi, S), Ho - 1), min(_tdiv(wi, S), Wo - 1)) >= t_lo
            )
            for r in range(y0, y0 + yg):
                hn = H - 1 + P - r * D
                if W % 2 and hn >= 0 and hn % S == 0 and hn // S < Ho:
                    for s in range(KW):
                        wn = W - 1 + P - s * D
                        if wn < 0 or wn % S or wn // S >= Wo:
                            continue
                        if in_wg(hn // S, wn // S):
                            assert span
                            dW[:, C - 1, r, s] += x_l * dY[N - 1, :, hn // S, wn // S]
                if not (Wo % 2 and in_wg(Ho - 1, Wo - 1)):
                    continue
                h = (Ho - 1) * S - P + r * D
                for s in range(KW):
                    w = (Wo - 1) * S - P + s * D
                    if not (0 <= h < H and 0 <= w < W):
                        continue
                    for c in range(C):
                        if W % 2 and c == C - 1 and (h, w) == (H - 1, W - 1):
                            continue  # in the X fix already
                        dW[K - 1, c, r, s] += dy_l * X[N - 1, c, h, w]
    ref = _ref("wgrad", X, Wt, dY, S, P, D)
    assert np.allclose(dW, ref)


# ---------------------------------------------------------------------------
# refusals, AOT rows, names, IR, selection
# ---------------------------------------------------------------------------


def _p(N, C, K, H, W, KH=3, KW=3, P=1, s=1, dtype="fp16"):
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=1,
        cpg=C,
        kpg=K,
        KH=KH,
        KW=KW,
        PAD=P,
        stride=s,
        dtype=dtype,
    )


# The tail caps rows (variant, (KH, KW, PAD, PAD_W, stride)) -> their knobs.
_NEW = {
    (DIRECT_NCHW_DGRAD, (5, 5, 2, 2, 1)): (
        dict(lds_pad=8, stage_group=4, w_tail=True),
        dict(lds_pad=8, stage_group=8, w_tail=True),
    ),
    (DIRECT_NCHW_WGRAD, (5, 5, 2, 2, 1)): (
        dict(tile_c=16, waves_c=1, waves_t=5, w_tail=True),
        dict(tile_c=16, waves_c=1, w_tail=True),
    ),
    (DIRECT_NCHW_WGRAD, (5, 5, 0, 0, 1)): (
        dict(daj._WG_1D, tile_w=32, w_tail=True),
        dict(daj._WG_1D, waves_c=1, waves_t=5, tile_w=32, w_tail=True),
    ),
    (DIRECT_NCHW_WGRAD, (1, 1, 0, 0, 2)): (
        dict(c_tail=True),
        dict(tile_c=32, c_tail=True),
        dict(w_tail=True, c_tail=True),
    ),
}

# The corpus shapes (N, C, K, H, W) per row.
_CORPUS = {
    (DIRECT_NCHW_DGRAD, (5, 5, 2, 2, 1)): [(128, 48, 64, 35, 35), (16, 48, 64, 35, 35)],
    (DIRECT_NCHW_WGRAD, (5, 5, 2, 2, 1)): [(128, 48, 64, 35, 35), (16, 48, 64, 35, 35)],
    (DIRECT_NCHW_WGRAD, (5, 5, 0, 0, 1)): [(128, 128, 768, 5, 5), (16, 128, 768, 5, 5)],
    (DIRECT_NCHW_WGRAD, (1, 1, 0, 0, 2)): [
        (n, c, k, h, h)
        for n in (128, 16)
        for c, k, h in (
            (896, 2016, 14),
            (224, 448, 56),
            (32, 224, 112),
            (896, 2016, 16),
            (224, 448, 64),
            (32, 224, 128),
        )
    ],
}


def _caps(variant, key):
    for c in daj.DIRECT_NCHW_CAPABILITIES[variant][1]:
        if (c.KH, c.KW, c.PAD, c.PAD_W, c.stride) == key and (c.dil_h, c.dil_w) == (
            1,
            1,
        ):
            return c
    raise KeyError(key)


def _grid(variant, c):
    return [dict(k) for k in daj._knob_grid(variant, _ARCH, "fp16", c)]


def test_aot_rows_and_count():
    """9 knobs per dtype (dgrad 2, wgrad 7), each on a probe it validates on;
    the 5x5 "valid" wgrad row carries its tail knobs only."""
    n = 0
    for (variant, key), knobs in _NEW.items():
        c = _caps(variant, key)
        grid = _grid(variant, c)
        assert all(k in grid for k in knobs), (variant, key)
        direction = {DIRECT_NCHW_DGRAD: "dgrad", DIRECT_NCHW_WGRAD: "wgrad"}[variant]
        _, jobs = daj._caps_jobs(_ARCH, 64, variant, direction, c, "fp16")
        built = [j.spec_kwargs for _, j in jobs if j.identity.algorithm == variant]
        for k in knobs:
            assert k in built, (variant, key, k)
            probe = daj.probe_problem(c, "fp16", variant, k)
            assert validate_direct_spec(
                variant, make_direct_spec(variant, probe, k), _ARCH
            )[0]
        n += len(knobs)
    assert n == 9
    c = _caps(DIRECT_NCHW_WGRAD, (5, 5, 0, 0, 1))
    assert c in daj._NCHW_WGRAD_TAIL_ONLY_CAPS
    assert _grid(DIRECT_NCHW_WGRAD, c) == list(
        _NEW[(DIRECT_NCHW_WGRAD, (5, 5, 0, 0, 1))]
    )


def test_names():
    """The new binaries' names are unique in their family; a w_tail binary
    keeps its name (the fix is in the IR only)."""
    for variant in (DIRECT_NCHW_DGRAD, DIRECT_NCHW_WGRAD):
        names = {}
        for c in daj.DIRECT_NCHW_CAPABILITIES[variant][1]:
            for knobs in daj._knob_grid(variant, _ARCH, "fp16", c):
                probe = daj.probe_problem(c, "fp16", variant, knobs)
                name = make_direct_spec(variant, probe, knobs).kernel_name()
                assert name not in names, (c, knobs, names.get(name))
                names[name] = (c, knobs)
    stem = _p(64, 3, 32, 299, 299, P=0, s=2)
    knobs = dict(atom="32x32x8", ck=8, stage_group=4, lds_pad=0, c_mask=True)
    spec = make_direct_spec(DIRECT_NCHW_FWD, stem, dict(knobs, w_tail=True))
    assert spec.kernel_name() == (
        "conv_direct_nchw_fwd_f3x3s2p0_t8x32x64_ck8_w2x2_a32x32x8_g4_lp0_wt_cm"
    )


def test_ir_is_shape_invariant():
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    for (variant, key), knobs in _NEW.items():
        c = _caps(variant, key)
        for k in knobs[:1]:
            irs = set()
            for shape in _CORPUS[(variant, key)][:2] + [
                daj.probe_problem(c, "fp16", variant, k)
            ]:
                p = shape if isinstance(shape, DirectConvProblem) else None
                if p is None:
                    N, C, K, H, W = shape
                    if k.get("w_tail") and W % 8 == 0 and (W // key[4]) % 8 == 0:
                        continue
                    if not k.get("w_tail") and W in (14, 56):
                        continue
                    p = _p(N, C, K, H, W, KH=key[0], KW=key[1], P=key[2], s=key[4])
                spec, why = direct_spec_for_problem(variant, p, k, _ARCH)
                if spec is None:
                    continue
                irs.add(
                    lower_kernel_to_llvm(
                        select_direct_kernel_builder(variant, spec, _ARCH), arch=_ARCH
                    )
                )
            assert len(irs) == 1, (variant, key, k)


@pytest.mark.parametrize("row", sorted(_CORPUS))
def test_corpus_shapes_select(row):
    """Every corpus shape of a row is served, by the row's new knobs only, and
    the new knobs refuse the aligned shapes of before."""
    from kernels.conv.kernel_identity import identity_supports_problem

    variant, key = row
    c = _caps(variant, key)
    direction = {DIRECT_NCHW_DGRAD: "direct_dgrad", DIRECT_NCHW_WGRAD: "direct_wgrad"}
    for shape in _CORPUS[row]:
        N, C, K, H, W = shape
        p = _p(N, C, K, H, W, KH=key[0], KW=key[1], P=key[2], s=key[4])
        served = []
        for knobs in _grid(variant, c):
            spec, _ = direct_spec_for_problem(variant, p, knobs, _ARCH)
            if spec is not None:
                served.append(knobs)
                ident = daj._identity(
                    _ARCH, 64, variant, direction[variant], c, knobs, "fp16"
                )
                assert identity_supports_problem(ident, p, ident.llvm_flavor)[0]
        assert served and all(k in _NEW[row] for k in served), (row, shape, served)
    aligned = {
        (DIRECT_NCHW_DGRAD, (5, 5, 2, 2, 1)): _p(16, 64, 64, 32, 32, KH=5, KW=5, P=2),
        (DIRECT_NCHW_WGRAD, (5, 5, 2, 2, 1)): _p(16, 48, 64, 32, 32, KH=5, KW=5, P=2),
        # ("valid" 5x5: W and W - 4 are never both multiples of 8; a K the
        # 32-wide tiles do not divide instead.)
        (DIRECT_NCHW_WGRAD, (5, 5, 0, 0, 1)): _p(16, 128, 784, 5, 5, KH=5, KW=5, P=0),
        (DIRECT_NCHW_WGRAD, (1, 1, 0, 0, 2)): _p(
            16, 256, 512, 32, 32, KH=1, KW=1, P=0, s=2
        ),
    }[row]
    for knobs in _NEW[row]:
        assert direct_spec_for_problem(variant, aligned, knobs, _ARCH)[0] is None


# ---------------------------------------------------------------------------
# GPU (gfx950): w_tail binaries with data only in the buffers' last row
# ---------------------------------------------------------------------------


def _gpu_skip() -> str:
    from rocke.runtime.hip_module import get_device_arch

    arch = get_device_arch(0)
    if not arch:
        return "no ROCm GPU detected"
    if arch != _ARCH:
        return f"needs {_ARCH} (got {arch!r})"
    return ""


# (variant, caps key, (N, C, K, H, W)): odd widths, small forms of the rows.
_GPU_CASES = (
    (DIRECT_NCHW_FWD, (3, 3, 0, 0, 2), (2, 3, 32, 19, 19)),
    (DIRECT_NCHW_FWD, (3, 3, 1, 1, 1), (2, 64, 64, 9, 35)),
    (DIRECT_NCHW_DGRAD, (5, 5, 2, 2, 1), (2, 48, 64, 9, 35)),
    (DIRECT_NCHW_DGRAD, (5, 5, 0, 0, 1), (2, 128, 64, 5, 5)),
    (DIRECT_NCHW_WGRAD, (5, 5, 2, 2, 1), (2, 48, 64, 9, 35)),
    (DIRECT_NCHW_WGRAD, (5, 5, 0, 0, 1), (2, 128, 64, 5, 5)),
    (DIRECT_NCHW_WGRAD, (1, 1, 0, 0, 2), (2, 96, 96, 14, 14)),
)


def _tail_only(t):
    """``t`` zeroed but the last row of the last plane of the last image."""
    out = np.zeros_like(t)
    out[-1, -1, -1] = t[-1, -1, -1]
    return out


def _run(variant, spec, a, b_):
    """Launch ``spec`` on host device-dtype arrays: fwd (X, W), dgrad (dY, W),
    wgrad (X, dY); returns the output as fp32."""
    from rocke import compile_kernel
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_direct_nchw_dgrad import repack_weights_cyxk
    from kernels.common.conv_direct_nchw_fwd import repack_weights_krsc
    from kernels.common.conv_direct_nchw_wgrad import (
        direct_nchw_wgrad_launch_values,
        direct_nchw_wgrad_signature,
    )

    p = spec.problem
    art = compile_kernel(select_direct_kernel_builder(variant, spec, _ARCH), arch=_ARCH)
    if variant == DIRECT_NCHW_WGRAD:
        ins = (b_, a)  # dY, X
        out = np.zeros((p.kpg, p.cpg, p.KH, p.KW), a.dtype)
        sig = direct_nchw_wgrad_signature(spec)
    elif variant == DIRECT_NCHW_DGRAD:
        wk = repack_weights_cyxk(nref.tensor_like(b_), spec.weight_k_align)
        ins = (a, np.ascontiguousarray(wk))
        out = np.zeros((p.N, p.cpg, p.H, p.W), a.dtype)
        sig = conv_direct_args_signature(p.dtype)
    else:
        wk = repack_weights_krsc(nref.tensor_like(b_), spec.weight_c_align)
        ins = (a, np.ascontiguousarray(wk))
        out = np.zeros((p.N, p.kpg, p.Ho, p.Wo), a.dtype)
        sig = conv_direct_args_signature(p.dtype)
    rt = Runtime()
    bufs = [rt.alloc(t.nbytes) for t in (*ins, out)]
    try:
        for buf, t in zip(bufs, (*ins, out)):
            rt.memcpy_h2d(buf, nref.u8(t), t.nbytes)
        kl = KernelLauncher(hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig)
        if variant == DIRECT_NCHW_WGRAD:
            vals = direct_nchw_wgrad_launch_values(
                spec, bufs[0], bufs[1], bufs[2], ins[0].nbytes, ins[1].nbytes, 1
            )
            grid, block = spec.launch_grid(1), spec.threads
        else:
            vals = ConvArgs.from_problem(p).to_launch_values(
                int(bufs[0]),
                int(bufs[1]),
                int(bufs[2]),
                ins[0].nbytes,
                ins[1].nbytes,
                out.nbytes,
            )
            grid, block = spec.grid(), spec.threads_per_block
        kl(vals, config=LaunchConfig(grid=grid, block=(block, 1, 1), fence=True))
        res = np.empty_like(out)
        rt.memcpy_d2h(nref.u8(res), bufs[2], out.nbytes)
    finally:
        for buf in bufs:
            rt.free(buf)
        synchronize_and_release(0)
    return nref.from_device(res, p.dtype)


def _gpu_data(case, dtype):
    """``(p, datas, ref)``: the problem, the operand pairs (device dtype) and
    the fp64 reference of one operand pair (``ref(a, b, True)``: on their
    absolute values, the reference's magnitude)."""
    variant, key, (N, C, K, H, W) = _GPU_CASES[case]
    p = _p(N, C, K, H, W, KH=key[0], KW=key[1], P=key[2], s=key[4], dtype=dtype)
    X, _ = nref.device_array(nref.seeded_uniform((N, C, H, W)), dtype)
    Wt, _ = nref.device_array(nref.seeded_uniform((K, C, key[0], key[1]), 1), dtype)
    dY, _ = nref.device_array(nref.seeded_uniform((N, K, p.Ho, p.Wo), 2), dtype)
    kw = dict(stride=key[4], pad=(key[2], key[3]))

    def f32(t, absolute=False):
        v = nref.from_device(t, dtype)
        return np.abs(v) if absolute else v

    if variant == DIRECT_NCHW_FWD:
        datas = [(X, Wt), (_tail_only(X), Wt)]

        def ref(a, b_, m=False):
            return dnum.conv_fwd(f32(a, m), f32(b_, m), **kw)

    elif variant == DIRECT_NCHW_DGRAD:
        datas = [(dY, Wt), (_tail_only(dY), Wt)]

        def ref(a, b_, m=False):
            return dnum.conv_dgrad(f32(a, m), f32(b_, m), X.shape, **kw)

    else:
        datas = [(X, dY), (_tail_only(X), dY), (X, _tail_only(dY))]

        def ref(a, b_, m=False):
            return dnum.conv_wgrad(f32(a, m), f32(b_, m), Wt.shape, **kw)

    return p, datas, ref


@pytest.mark.parametrize("dtype", ("fp16", "bf16"))
@pytest.mark.parametrize("case", range(len(_GPU_CASES)))
def test_gpu_inputs_build_on_cpu(dtype, case):
    p, datas, ref = _gpu_data(case, dtype)
    assert len(datas) in (2, 3)
    for a, b_ in datas:
        want = ref(a, b_)
        assert np.isfinite(want).all() and want.size
    # The tail-only operand keeps exactly the last row of its last plane.
    nz = nref.from_device(datas[1][0], dtype) != 0
    assert not nz[:-1].any() and not nz[-1, :-1].any() and not nz[-1, -1, :-1].any()


@pytest.mark.gpu
@pytest.mark.skipif(bool(_gpu_skip()), reason=_gpu_skip() or "gpu")
@pytest.mark.parametrize("dtype", ("fp16", "bf16"))
@pytest.mark.parametrize("case", range(len(_GPU_CASES)))
def test_gpu_tail_rows(dtype, case):
    variant, key, _ = _GPU_CASES[case]
    p, datas, ref = _gpu_data(case, dtype)
    n = 0
    for knobs in daj._knob_grid(variant, _ARCH, dtype, _caps(variant, key)):
        if not knobs.get("w_tail"):
            continue
        spec, _ = direct_spec_for_problem(variant, p, knobs, _ARCH)
        if spec is None:
            continue
        for a, b_ in datas:
            out, r = _run(variant, spec, a, b_), ref(a, b_)
            if variant == DIRECT_NCHW_WGRAD:
                # Packed 16-bit atomics meet the partials: a peak bound.
                rel = nref.rel_err(out, r)
                assert np.isfinite(out).all() and rel < 5e-2, (knobs, rel)
                continue
            dnum.assert_sum_of_products_close(
                out,
                r,
                ref(a, b_, True),
                dtype,
                max(p.cpg, p.kpg) * p.KH * p.KW,
                restored=True,
                context=str(knobs),
            )
        n += 1
    assert n, (variant, key)
