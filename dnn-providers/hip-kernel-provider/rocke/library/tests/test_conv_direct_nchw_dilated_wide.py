# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Dilated filters with halos past 8 columns in the native-NCHW families.

The ASPP-style "same" 3x3 at dilation 12 / 24 / 36 and the 1 x 7 / 1 x 11 at
column dilation 3 / 5: the halos are staged as several aligned 8-column runs
per side (:func:`nchw_halo_runs`), the forward / dgrad 3x3 stage only the
``KH`` row bands the filter rows read (``row_bands``), the wgrad takes one
filter row per workgroup (``y_groups`` 3) and the 1 x R column padding of its
own (``PAD_W``).

CPU checks: the window geometry, numpy models of each family's staging (every
body / halo run with the kernel's validity masks, the w_tail zeroing and the
row-band map, read from a flat plane so a wrong run reads a neighbouring row)
and its tap reads against a reference dilated convolution, refusals, names,
the AOT rows and selection of the corpus rows, and the front end. The GPU
binaries are checked by the GPU class of ``test_conv_direct_nchw_dilated.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_dgrad import (
    DirectNchwDgradSpec,
    is_valid_direct_nchw_dgrad_spec,
)
from kernels.common.conv_direct_nchw_fwd import (
    DirectNchwFwdSpec,
    is_valid_direct_nchw_fwd_spec,
)
from kernels.common.conv_direct_nchw_wgrad import (
    DirectNchwWgradSpec,
    is_valid_direct_nchw_wgrad_spec,
)
from kernels.conv import direct_aot_jobs as daj
from kernels.conv.direct_variants import (
    DIRECT_NCHW_DGRAD,
    DIRECT_NCHW_FWD,
    DIRECT_NCHW_WGRAD,
    PER_AXIS_PAD_VARIANTS,
    direct_spec_for_problem,
)
from tests import _nchw_conv_ref as nref

_ARCH = "gfx950"
_VARIANTS = (DIRECT_NCHW_FWD, DIRECT_NCHW_DGRAD, DIRECT_NCHW_WGRAD)
_GARBAGE = 1.0e6  # what a read outside the plane returns in the models


def _p(N=1, C=2, K=3, H=29, W=40, KH=3, KW=3, P=12, PW=-1, d=(12, 12), **kw):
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
        pad_w=PW,
        stride=1,
        dil_h=d[0],
        dil_w=d[1],
        **kw,
    )


def _one_d(kw, d, W=200, **kw_):
    return _p(H=1, W=W, KH=1, KW=kw, P=0, PW=(kw - 1) * d // 2, d=(1, d), **kw_)


# ---------------------------------------------------------------------------
# the whole-run window geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h", (9, 12, 16, 17, 25, 36))
def test_whole_run_geometry(h):
    """ceil(h / 8) whole runs per side; the far runs' unused columns are slack
    (forward: per-row slack of whole_halo; dgrad / wgrad: col_lead before
    window column 0 and the tail of the widened window)."""
    n = -(-h // 8)
    p = _p(N=2, C=64, K=64, H=64, W=64, P=h, d=(h, h))
    f = DirectNchwFwdSpec(problem=p, tile_i=2, row_bands=True, whole_halo=True)
    assert (f.halo_l, f.halo_r) == (h, h)
    assert f.wh_lead == 8 * n - h and f.wh_slack == 8 * n - h
    g = DirectNchwDgradSpec(problem=p, tile_i=2, row_bands=True)
    assert g.wide_halo and g.halo_runs == (n, n)
    assert g.lds_w == g.tile_j + 16 * n and g.col_lead == 8 * n - h
    w = DirectNchwWgradSpec(problem=p, y_groups=3, epilogue="direct", tile_h=2)
    assert w.wide_halo and w.lds_w == w.tile_w + 16 * n and w.col_lead == 8 * n - h
    # Up to 8 columns: the narrow-halo layout of before.
    q = _p(N=2, C=64, K=64, H=64, W=64, P=4, d=(4, 4))
    assert not DirectNchwDgradSpec(problem=q).wide_halo
    assert DirectNchwDgradSpec(problem=q).col_lead == 0
    assert DirectNchwWgradSpec(problem=q).lds_w == 4 + 32 + 4


# ---------------------------------------------------------------------------
# numpy models of the staging (flat plane reads) and the tap reads
# ---------------------------------------------------------------------------


def _load(plane, h, w0, H, W, valid):
    """8 elements a run at (row h, column w0) loads: zero when masked, else a
    flat read of the plane (past the row end: the next row; outside the plane:
    garbage)."""
    flat = plane.reshape(plane.shape[0], -1)
    out = np.zeros((plane.shape[0], 8))
    if not valid:
        return out
    for e in range(8):
        i = h * W + w0 + e
        out[:, e] = flat[:, i] if 0 <= i < H * W else _GARBAGE
    return out


def _stage(planes, H, W, rows_hw, col0, runs, w_tail, lead, lds_w):
    """The staged window [C, len(rows_hw), lds_w] (window columns) of the
    whole 8-column runs ``(n_left, n_body, n_right)``: run v reads source
    column col0 + 8*(v - n_left), valid when its first column is in [0, W)
    and the row is; its element e lands on window column 8*v + e - lead
    (outside [0, lds_w): slack, never read). ``rows_hw``: the source row of
    every window row."""
    C = planes.shape[0]
    lds = np.full((C, len(rows_hw), lds_w), np.nan)
    nl = runs[0]
    for row, h in enumerate(rows_hw):
        ok_h = 0 <= h < H
        for v in range(sum(runs)):
            w0 = col0 + 8 * (v - nl)
            vals = _load(planes, h, w0, H, W, ok_h and 0 <= w0 < W)
            for e in range(8):
                x = 8 * v + e - lead
                if 0 <= x < lds_w:
                    lds[:, row, x] = 0.0 if w_tail and not e < W - w0 else vals[:, e]
    return lds


def _runs(halo_l, body, halo_r):
    return (-(-halo_l // 8), body // 8, -(-halo_r // 8))


def _ref_fwd(X, Wt, p):
    C, H, W = X.shape
    Xp = np.zeros((C, H + 2 * p.PAD, W + 2 * p.PAD_W))
    Xp[:, p.PAD : p.PAD + H, p.PAD_W : p.PAD_W + W] = X
    Y = np.zeros((Wt.shape[0], p.Ho, p.Wo))
    for r in range(p.KH):
        for s in range(p.KW):
            win = Xp[
                :, r * p.dil_h : r * p.dil_h + p.Ho, s * p.dil_w : s * p.dil_w + p.Wo
            ]
            Y += np.einsum("kc,chw->khw", Wt[:, :, r, s], win)
    return Y


_WIDE_ROWS = (
    dict(H=29, W=40, P=12, d=(12, 12)),
    dict(H=37, W=48, P=24, d=(24, 24)),
    dict(H=41, W=40, P=36, d=(36, 36)),
    dict(H=29, W=37, P=12, d=(12, 12)),  # W tail
    dict(H=1, W=96, KH=1, KW=7, P=0, PW=9, d=(1, 3)),
    dict(H=1, W=120, KH=1, KW=11, P=0, PW=25, d=(1, 5)),
    dict(H=1, W=77, KH=1, KW=11, P=0, PW=15, d=(1, 3)),  # W tail
)


@pytest.mark.parametrize("tiles", ((2, 8), (4, 16)))
@pytest.mark.parametrize("row", _WIDE_ROWS)
def test_fwd_window_model(row, tiles):
    rng = np.random.default_rng(0)
    p = _p(**row)
    ti, tj = (1, tiles[1]) if p.H == 1 else tiles
    wt = p.W % 8 != 0
    spec = DirectNchwFwdSpec(
        problem=p,
        tile_i=ti,
        tile_j=tj,
        row_bands=p.KH > 1,
        whole_halo=True,
        w_tail=wt,
    )
    runs = _runs(spec.halo_l, spec.body_w, spec.halo_r)
    # The left runs' slack sits before the window (wh_lead / row slack).
    lead = 8 * runs[0] - spec.halo_l
    assert lead == spec.wh_lead and 8 * runs[2] - spec.halo_r <= spec.wh_slack
    X = rng.standard_normal((p.cpg, p.H, p.W))
    Wt = rng.standard_normal((p.kpg, p.cpg, p.KH, p.KW))
    Y = np.zeros((p.kpg, p.Ho, p.Wo))
    DH, DW = p.dil_h, p.dil_w
    for i0 in range(0, p.Ho, ti):
        for j0 in range(0, p.Wo, tj):
            row0 = i0 - p.PAD
            if spec.row_bands:
                rows = [row0 + (r // ti) * DH + r % ti for r in range(spec.lds_h)]
            else:
                rows = [row0 + r for r in range(spec.lds_h)]
            lds = _stage(X, p.H, p.W, rows, j0, runs, wt, lead, spec.lds_w)
            for i in range(ti):
                for j in range(tj):
                    if i0 + i >= p.Ho or j0 + j >= p.Wo:
                        continue
                    for r in range(p.KH):
                        for s in range(p.KW):
                            lrow = r * ti + i if spec.row_bands else i + r * DH
                            Y[:, i0 + i, j0 + j] += (
                                Wt[:, :, r, s] @ lds[:, lrow, j + s * DW]
                            )
    np.testing.assert_allclose(Y, _ref_fwd(X, Wt, p), atol=1e-9)


@pytest.mark.parametrize("tiles", ((2, 8), (4, 16)))
@pytest.mark.parametrize("row", _WIDE_ROWS)
def test_dgrad_window_model(row, tiles):
    rng = np.random.default_rng(1)
    p = _p(**row)
    ti, tj = (1, tiles[1]) if p.H == 1 else tiles
    wt = p.Wo % 8 != 0
    spec = DirectNchwDgradSpec(
        problem=p, tile_i=ti, tile_j=tj, row_bands=p.KH > 1, w_tail=wt
    )
    assert spec.wide_halo
    nl, nr = spec.halo_runs
    dY = rng.standard_normal((p.kpg, p.Ho, p.Wo))
    Wt = rng.standard_normal((p.kpg, p.cpg, p.KH, p.KW))
    (lo_h, _), (lo_w, _) = spec.d_h, spec.d_w
    DH = p.dil_h
    dX = np.zeros((p.cpg, p.H, p.W))
    for i0 in range(0, p.H, ti):
        for j0 in range(0, p.W, tj):
            row0 = i0 + lo_h
            if spec.row_bands:
                rows = [row0 + (r // ti) * DH + r % ti for r in range(spec.lds_h)]
            else:
                rows = [row0 + r for r in range(spec.lds_h)]
            # LDS columns are run columns: lead 0, reads shifted by col_lead.
            lds = _stage(dY, p.Ho, p.Wo, rows, j0, (nl, tj // 8, nr), wt, 0, spec.lds_w)
            for i in range(ti):
                for j in range(tj):
                    if i0 + i >= p.H or j0 + j >= p.W:
                        continue
                    for r, dh in spec.taps_h[0]:
                        for s, dw in spec.taps_w[0]:
                            if spec.row_bands:
                                lr = (dh - lo_h) // DH * ti + i
                            else:
                                lr = i + dh - lo_h
                            v = lds[:, lr, j + dw - lo_w + spec.col_lead]
                            dX[:, i0 + i, j0 + j] += Wt[:, :, r, s].T @ v
    ref = np.zeros((p.cpg, p.H + 2 * p.PAD, p.W + 2 * p.PAD_W))
    for r in range(p.KH):
        for s in range(p.KW):
            ref[
                :, r * p.dil_h : r * p.dil_h + p.Ho, s * p.dil_w : s * p.dil_w + p.Wo
            ] += np.einsum("kc,khw->chw", Wt[:, :, r, s], dY)
    ref = ref[:, p.PAD : p.PAD + p.H, p.PAD_W : p.PAD_W + p.W]
    np.testing.assert_allclose(dX, ref, atol=1e-9)


@pytest.mark.parametrize("row", _WIDE_ROWS)
def test_wgrad_window_model(row):
    rng = np.random.default_rng(2)
    p = _p(**row)
    th, tw = (1, 32) if p.H == 1 else (2, 8)
    yg = p.KH  # the large dilated 3x3: one filter row per workgroup
    wt = p.W % 8 != 0 or p.Wo % 8 != 0
    spec = DirectNchwWgradSpec(
        problem=p,
        tile_h=th,
        tile_w=tw,
        y_groups=yg,
        epilogue="direct" if yg > 1 else "lds",
        w_tail=wt,
    )
    assert spec.lds_h == th and spec.wide_halo  # no dilated row span
    nl, nr = spec.halo_runs
    X = rng.standard_normal((p.cpg, p.H, p.W))
    dY = rng.standard_normal((p.kpg, p.Ho, p.Wo))
    dW = np.zeros((p.kpg, p.cpg, p.KH, p.KW))
    rpg = spec.rows_per_group
    for g in range(yg):
        y0 = g * rpg
        for ho0 in range(0, p.Ho, th):
            for wo0 in range(0, p.Wo, tw):
                h0 = ho0 - p.PAD + y0 * p.dil_h
                rows = [h0 + r for r in range(spec.lds_h)]
                win = _stage(
                    X, p.H, p.W, rows, wo0, (nl, tw // 8, nr), wt, 0, spec.lds_w
                )
                for a in range(th):
                    for b in range(tw):
                        if ho0 + a >= p.Ho or wo0 + b >= p.Wo:
                            continue
                        for t in range(spec.wg_taps):
                            y, x = t // p.KW, t % p.KW
                            lc = b + x * p.dil_w + spec.col_lead
                            v = win[:, a + y * p.dil_h, lc]
                            dW[:, :, y0 + y, x] += np.outer(dY[:, ho0 + a, wo0 + b], v)
    Xp = np.zeros((p.cpg, p.H + 2 * p.PAD, p.W + 2 * p.PAD_W))
    Xp[:, p.PAD : p.PAD + p.H, p.PAD_W : p.PAD_W + p.W] = X
    ref = np.zeros_like(dW)
    for r in range(p.KH):
        for s in range(p.KW):
            win = Xp[
                :, r * p.dil_h : r * p.dil_h + p.Ho, s * p.dil_w : s * p.dil_w + p.Wo
            ]
            ref[:, :, r, s] = np.einsum("khw,chw->kc", dY, win)
    np.testing.assert_allclose(dW, ref, atol=1e-9)


def test_row_bands_window_is_kh_bands():
    p = _p(N=16, C=2048, K=256, H=128, W=128, P=36, d=(36, 36))
    f = DirectNchwFwdSpec(
        problem=p, tile_i=2, tile_j=128, row_bands=True, whole_halo=True
    )
    assert (f.lds_h, f.halo_l, f.halo_r, f.lds_w) == (6, 36, 36, 200)
    assert DirectNchwFwdSpec(problem=p, tile_i=2).lds_h == 74  # the dilated span
    g = DirectNchwDgradSpec(problem=p, tile_i=4, tile_j=64, row_bands=True)
    assert (g.lds_h, g.halo_l, g.halo_r, g.lds_w) == (12, 36, 36, 144)


# ---------------------------------------------------------------------------
# validation, names
# ---------------------------------------------------------------------------


_VALID = {
    DIRECT_NCHW_FWD: is_valid_direct_nchw_fwd_spec,
    DIRECT_NCHW_DGRAD: is_valid_direct_nchw_dgrad_spec,
    DIRECT_NCHW_WGRAD: is_valid_direct_nchw_wgrad_spec,
}


def _why(spec, variant):
    ok, why = _VALID[variant](spec, _ARCH)
    assert not ok
    return why


def test_refusals():
    aspp = _p(N=2, C=256, K=256, H=64, W=64, P=12, d=(12, 12))
    for spec_cls, v in (
        (DirectNchwFwdSpec, DIRECT_NCHW_FWD),
        (DirectNchwDgradSpec, DIRECT_NCHW_DGRAD),
    ):
        # Row bands: dilated rows only, stride 1.
        und = _p(N=2, C=256, K=256, H=64, W=64, P=1, d=(1, 1))
        assert "row_bands" in _why(spec_cls(problem=und, row_bands=True), v)
        one_d = _one_d(7, 3, C=64, K=64)
        assert "row_bands" in _why(spec_cls(problem=one_d, row_bands=True), v)
        # Past the multi-run limit.
        far = _p(N=2, C=256, K=256, H=200, W=200, P=68, d=(36, 36))
        assert "halo wider than 64 columns" in _why(
            spec_cls(problem=far, tile_i=2, ck=16, row_bands=True), v
        )
    # The forward stages a halo past 8 columns only as whole runs.
    assert "needs whole_halo" in _why(
        DirectNchwFwdSpec(problem=aspp, row_bands=True), DIRECT_NCHW_FWD
    )
    assert is_valid_direct_nchw_fwd_spec(
        DirectNchwFwdSpec(problem=aspp, row_bands=True, whole_halo=True), _ARCH
    )[0]
    assert "halo wider than 64 columns" in _why(
        DirectNchwWgradSpec(
            problem=_p(N=2, C=64, K=64, H=200, W=200, P=68, d=(36, 36)),
            y_groups=3,
            epilogue="direct",
        ),
        DIRECT_NCHW_WGRAD,
    )


def test_corpus_rows_validate():
    rows = [
        _p(N=16, C=2048, K=256, H=128, W=128, P=d, d=(d, d)) for d in (12, 24, 36)
    ] + [_one_d(kw, d, W=1600, C=256, K=256) for kw, d in daj._NCHW_DIL_1D]
    for v in _VARIANTS:
        caps_rows = [
            c
            for c in daj.DIRECT_NCHW_CAPABILITIES[v][1]
            if (c.dil_h, c.dil_w) != (1, 1) and c.PAD_W > 4
        ]
        for p in rows:
            if v != DIRECT_NCHW_WGRAD and p.KW == 3 and p.KH == 1:
                continue  # 1 x 3 forward / dgrad: P6a rows (halo <= 8)
            caps = [
                c
                for c in caps_rows + list(daj._nchw_dilated_caps(v))
                if (c.KH, c.KW, c.PAD, c.PAD_W, c.dil_h, c.dil_w)
                == (p.KH, p.KW, p.PAD, p.PAD_W, p.dil_h, p.dil_w)
            ]
            assert caps, (v, p)
            served = [
                k
                for k in daj._knob_grid(v, _ARCH, "fp16", caps[0])
                if not k.get("w_tail")
                and direct_spec_for_problem(v, p, k, _ARCH)[0] is not None
            ]
            assert served, (v, p)


def test_names():
    p = _p(N=2, C=256, K=256, H=64, W=64)
    assert (
        DirectNchwFwdSpec(problem=p, row_bands=True)
        .kernel_name()
        .endswith("_d12x12_t8x32x64_ck32_w2x2_a32x32x16_g4_lp8_rb")
    )
    assert "_rb" in DirectNchwDgradSpec(problem=p, row_bands=True).kernel_name()
    plain = _p(N=2, C=256, K=256, H=64, W=64, P=1, d=(1, 1))
    for cls in (DirectNchwFwdSpec, DirectNchwDgradSpec, DirectNchwWgradSpec):
        assert "rb" not in cls(problem=plain).kernel_name().split("_")
    w = DirectNchwWgradSpec(problem=_one_d(11, 5, C=64, K=64), tile_h=1, tile_w=64)
    assert "_f1x11s1p0_d1x5_" in w.kernel_name()


def test_undilated_grids_take_no_new_knob():
    for v in _VARIANTS:
        for c in daj.DIRECT_NCHW_CAPABILITIES[v][1]:
            if (c.dil_h, c.dil_w) != (1, 1):
                continue
            for knobs in daj._knob_grid(v, _ARCH, "fp16", c):
                assert "row_bands" not in knobs
    assert DIRECT_NCHW_WGRAD in PER_AXIS_PAD_VARIANTS
    # The wgrad caps rows with a column padding of their own: the dilated
    # 1 x R and the undilated per-axis rows.
    per_axis = [
        c
        for c in daj.DIRECT_NCHW_CAPABILITIES[DIRECT_NCHW_WGRAD][1]
        if c.PAD_W != c.PAD
    ]
    assert per_axis and all(
        (c.KH == 1 and c.dil_w > 1) or c in daj._NCHW_WGRAD_PER_AXIS_CAPS
        for c in per_axis
    )


def test_aot_count_delta():
    """The wide rows add 28 forward, 28 dgrad and 24 wgrad knobs per dtype."""
    n = {}
    for v in _VARIANTS:
        n[v] = sum(
            len(list(daj._knob_grid(v, _ARCH, "fp16", c)))
            for c in daj.DIRECT_NCHW_CAPABILITIES[v][1]
            if (c.dil_h, c.dil_w) != (1, 1)
            and (c.PAD_W > 8 or v == DIRECT_NCHW_WGRAD)
            and not (v == DIRECT_NCHW_WGRAD and c.dil_h in (2, 4))
        )
    assert n == {DIRECT_NCHW_FWD: 28, DIRECT_NCHW_DGRAD: 28, DIRECT_NCHW_WGRAD: 24}


def test_front_end():
    parse_miopen_cmd_direct = nref.import_parse_miopen_cmd_direct()

    one_d = (
        "convfp16 -n 16 -c 256 -k 256 -H 1 -W 1600 -y 1 -x 11 -p 0 -q 25 -u 1 -v 1 "
        "-l 1 -j 5 -g 1 -m conv"
    )
    for forw in (1, 2, 4):
        p, _, _ = parse_miopen_cmd_direct(f"{one_d} -F {forw}")
        assert (p.PAD, p.PAD_W, p.KW, p.dil_w) == (0, 25, 11, 5)
    # The undilated 1 x R wgrad takes its column padding too (Z1 rows).
    und = one_d.replace("-l 1 -j 5", "-l 1 -j 1").replace("-q 25", "-q 5")
    p, _, _ = parse_miopen_cmd_direct(f"{und} -F 4")
    assert (p.PAD, p.PAD_W, p.KW, p.dil_w) == (0, 5, 11, 1)
    aspp = (
        "convfp16 -n 16 -c 2048 -k 256 -H 65 -W 65 -y 3 -x 3 -p 36 -q 36 -u 1 -v 1 "
        "-l 36 -j 36 -g 1 -m conv"
    )
    for forw in (1, 2, 4):
        p, _, _ = parse_miopen_cmd_direct(f"{aspp} -F {forw}")
        assert (p.PAD, p.dil_h, p.Ho, p.Wo) == (36, 36, 65, 65)
