# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Dilated filters of the native-NCHW forward / dgrad / wgrad families.

Dilation is tap-offset scaling (tap ``(r, s)`` at ``(r*dil_h, s*dil_w)``),
baked like the filter; stride 1 only. The halos past 8 columns (dilation
12 / 24 / 36, the 1 x 7 / 1 x 11 at dilation 3 / 5) have CPU models of their
own in ``test_conv_direct_nchw_dilated_wide.py``.

CPU checks: validation (accepted rows, refused strides and wide halos), the
window geometry, a numpy model of each family's window / tap-offset math
against a reference dilated convolution (every tap read inside the staged
window, outputs equal), kernel names, IR shape invariance of every dilated
AOT instance, the AOT caps / knob grid / probe, selection and the MIOpen
command front end. The GPU class (skipped without a gfx950) checks the
binaries against a numpy reference.
"""

from __future__ import annotations


import numpy as np
import pytest

from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_dgrad import (
    DirectNchwDgradSpec,
    is_valid_direct_nchw_dgrad_spec,
    phase_taps,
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
    direct_spec_for_problem,
    make_direct_spec,
    select_direct_kernel_builder,
    validate_direct_spec,
)
from tests import _nchw_conv_ref as nref

_ARCH = "gfx950"
_VARIANTS = (DIRECT_NCHW_FWD, DIRECT_NCHW_DGRAD, DIRECT_NCHW_WGRAD)
_VALID = {
    DIRECT_NCHW_FWD: is_valid_direct_nchw_fwd_spec,
    DIRECT_NCHW_DGRAD: is_valid_direct_nchw_dgrad_spec,
    DIRECT_NCHW_WGRAD: is_valid_direct_nchw_wgrad_spec,
}
_SPEC = {
    DIRECT_NCHW_FWD: DirectNchwFwdSpec,
    DIRECT_NCHW_DGRAD: DirectNchwDgradSpec,
    DIRECT_NCHW_WGRAD: DirectNchwWgradSpec,
}


def _p(N=2, C=64, K=64, H=32, W=32, KH=3, KW=3, P=2, PW=-1, d=(2, 2), s=1, **kw):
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
        stride=s,
        dil_h=d[0],
        dil_w=d[1],
        **kw,
    )


def _dilated_caps(variant):
    return [
        c
        for c in daj.DIRECT_NCHW_CAPABILITIES[variant][1]
        if (c.dil_h, c.dil_w) != (1, 1)
    ]


# The corpus' dilated classes: (KH, KW, PAD, PAD_W, dil_h, dil_w).
_SERVED = {
    v: {(3, 3, d, d, d, d) for d in (2, 4, 12, 24, 36)}
    | {(1, kw, 0, (kw - 1) * d // 2, 1, d) for kw in (3, 7, 11) for d in (3, 5)}
    for v in (DIRECT_NCHW_FWD, DIRECT_NCHW_DGRAD, DIRECT_NCHW_WGRAD)
}


# ---------------------------------------------------------------------------
# validation and geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", _VARIANTS)
def test_corpus_rows_validate(variant):
    rows = [
        _p(N=16, C=256, K=256, H=128, W=128, P=2, d=(2, 2)),
        _p(N=16, C=512, K=512, H=128, W=128, P=4, d=(4, 4)),
    ]
    rows += [
        _p(N=16, C=256, K=256, H=1, W=1600, KH=1, P=0, PW=3, d=(1, 3)),
        _p(N=32, C=32, K=32, H=1, W=102400, KH=1, P=0, PW=5, d=(1, 5)),
    ]
    for p in rows:
        spec = _wide_1d_spec(variant, p) if p.H == 1 else _SPEC[variant](problem=p)
        ok, why = _VALID[variant](spec, _ARCH)
        assert ok, (p.short() if hasattr(p, "short") else p, why)


def _wide_1d_spec(variant, p):
    """A 1 x R spec of the dilated 1-D knob shapes (one-row tiles; the forward
    stages a halo past 8 columns as whole runs)."""
    if variant == DIRECT_NCHW_WGRAD:
        return DirectNchwWgradSpec(
            problem=p, tile_m=32, tile_c=32, waves_m=1, waves_c=1,
            waves_t=p.KW, tile_h=1, tile_w=64,
        )  # fmt: skip
    wide = variant == DIRECT_NCHW_FWD and p.PAD_W > 8
    return _SPEC[variant](
        problem=p, tile_i=1, waves_n=1, **({"whole_halo": True} if wide else {})
    )


@pytest.mark.parametrize("variant", _VARIANTS)
def test_refusals(variant):
    def why(p):
        ok, w = _VALID[variant](_SPEC[variant](problem=p), _ARCH)
        assert not ok
        return w

    # Strided dilation: no corpus row, refused.
    assert "stride 1 only" in why(_p(P=2, d=(2, 2), s=2))
    # Halos past the multi-run limit (64 columns per side).
    assert "halo wider than 64 columns" in why(_p(H=200, W=200, P=68, d=(36, 36)))
    # 1 x 7 / 1 x 11 at dilation 3 / 5 (halos of 9..25 columns) and, for the
    # wgrad, the 1 x 3 with its column padding of its own: accepted.
    for kw, d in ((3, 3), (7, 3), (11, 3), (7, 5), (11, 5)):
        pad = (kw - 1) * d // 2
        p = _p(H=1, W=256, KH=1, KW=kw, P=0, PW=pad, d=(1, d))
        assert _VALID[variant](_wide_1d_spec(variant, p), _ARCH)[0]


def test_window_geometry():
    f = DirectNchwFwdSpec(problem=_p(P=4, d=(4, 4)), tile_i=8, tile_j=32)
    assert (f.kh_eff, f.kw_eff) == (9, 9)
    assert (f.lds_h, f.halo_l, f.halo_r, f.lds_w) == (16, 4, 4, 40)
    f1 = DirectNchwFwdSpec(problem=_p(H=1, KH=1, P=0, PW=5, d=(1, 5)), tile_i=1)
    assert (f1.lds_h, f1.halo_l, f1.halo_r) == (1, 5, 5)
    g = DirectNchwDgradSpec(problem=_p(P=2, d=(2, 2)))
    assert g.taps_h == [[(0, 2), (1, 0), (2, -2)]]
    assert (g.d_h, g.d_w, g.halo_l, g.halo_r) == ((-2, 2), (-2, 2), 2, 2)
    assert g.lds_h == g.tile_i + 4 and g.lds_w == g.tile_j + 4
    w = DirectNchwWgradSpec(problem=_p(P=4, d=(4, 4)), tile_h=4, tile_w=32)
    assert (w.lds_h, w.halo_l, w.halo_r, w.lds_w) == (12, 4, 4, 40)
    wy = DirectNchwWgradSpec(
        problem=_p(P=2, d=(2, 2)), y_groups=3, epilogue="direct", tile_h=4
    )
    assert wy.lds_h == 4  # one filter row per workgroup: no dilated span


def test_phase_taps_dilated():
    assert phase_taps(3, 2, 1, 2) == [[(0, 2), (1, 0), (2, -2)]]
    assert phase_taps(3, 3, 1, 3) == [[(0, 3), (1, 0), (2, -3)]]
    # Stride 2, even dilation: phase 1 gets no tap (its dX rows are zero).
    assert phase_taps(3, 2, 2, 2) == [[(0, 1), (1, 0), (2, -1)], []]
    # Dilation 1 is the undilated table.
    assert phase_taps(5, 2, 2, 1) == phase_taps(5, 2, 2)


# ---------------------------------------------------------------------------
# numpy models of the window / tap-offset math
# ---------------------------------------------------------------------------


def _ref_fwd(X, Wt, p):
    """Reference dilated forward, X [C, H, W], Wt [K, C, KH, KW]."""
    C, H, W = X.shape
    Xp = np.zeros((C, H + 2 * p.PAD, W + 2 * p.PAD_W))
    Xp[:, p.PAD : p.PAD + H, p.PAD_W : p.PAD_W + W] = X
    Y = np.zeros((Wt.shape[0], p.Ho, p.Wo))
    for r in range(p.KH):
        for s in range(p.KW):
            rows = Xp[:, r * p.dil_h : r * p.dil_h + p.stride * p.Ho : p.stride]
            win = rows[:, :, s * p.dil_w : s * p.dil_w + p.stride * p.Wo : p.stride]
            Y += np.einsum("kc,chw->khw", Wt[:, :, r, s], win)
    return Y


def _window(X, r0, c0, h, w):
    """X rows r0.., columns c0.. (zero outside the image), [C, h, w]."""
    C, H, W = X.shape
    out = np.zeros((C, h, w))
    for i in range(h):
        for j in range(w):
            if 0 <= r0 + i < H and 0 <= c0 + j < W:
                out[:, i, j] = X[:, r0 + i, c0 + j]
    return out


_MODEL_ROWS = (
    dict(H=13, W=21, P=2, d=(2, 2)),
    dict(H=19, W=24, P=4, d=(4, 4)),
    dict(H=9, W=17, P=1, d=(2, 2)),  # less than "same" padding
    dict(H=1, W=40, KH=1, P=0, PW=3, d=(1, 3)),
    dict(H=1, W=37, KH=1, P=0, PW=5, d=(1, 5)),
)


@pytest.mark.parametrize("row", _MODEL_ROWS)
def test_fwd_window_model(row):
    rng = np.random.default_rng(0)
    p = _p(N=1, C=2, K=3, **row)
    spec = DirectNchwFwdSpec(problem=p, tile_i=4 if p.H > 1 else 1, tile_j=8)
    X = rng.standard_normal((2, p.H, p.W))
    Wt = rng.standard_normal((3, 2, p.KH, p.KW))
    Y = np.zeros((3, p.Ho, p.Wo))
    for i0 in range(0, p.Ho, spec.tile_i):
        for j0 in range(0, p.Wo, spec.tile_j):
            # The staged window: rows i0*S - PAD .., columns j0*S - halo_l ..
            win = _window(
                X,
                i0 * p.stride - p.PAD,
                j0 * p.stride - spec.halo_l,
                spec.lds_h,
                spec.lds_w,
            )
            for row_ in range(spec.tile_i):
                for j in range(spec.tile_j):
                    if i0 + row_ >= p.Ho or j0 + j >= p.Wo:
                        continue
                    for r in range(p.KH):
                        for s in range(p.KW):
                            lrow = row_ * p.stride + r * p.dil_h
                            col = j * p.stride + s * p.dil_w
                            assert lrow < spec.lds_h and col < spec.lds_w
                            Y[:, i0 + row_, j0 + j] += (
                                Wt[:, :, r, s] @ win[:, lrow, col]
                            )
    np.testing.assert_allclose(Y, _ref_fwd(X, Wt, p), atol=1e-9)


@pytest.mark.parametrize("row", _MODEL_ROWS)
def test_dgrad_phase_model(row):
    rng = np.random.default_rng(1)
    p = _p(N=1, C=2, K=3, **row)
    spec = DirectNchwDgradSpec(problem=p, tile_i=4 if p.H > 1 else 1, tile_j=8)
    dY = rng.standard_normal((3, p.Ho, p.Wo))
    Wt = rng.standard_normal((3, 2, p.KH, p.KW))
    (lo_h, _), (lo_w, _) = spec.d_h, spec.d_w
    dX = np.zeros((2, p.H, p.W))
    for i0 in range(0, p.H, spec.tile_i):
        for j0 in range(0, p.W, spec.tile_j):
            # The staged dY window: rows i0 + d_h[0] .., columns j0 + d_w[0] ..
            win = _window(dY, i0 + lo_h, j0 + lo_w, spec.lds_h, spec.lds_w)
            for i in range(spec.tile_i):
                for j in range(spec.tile_j):
                    if i0 + i >= p.H or j0 + j >= p.W:
                        continue
                    for r, dh in spec.taps_h[0]:
                        for s, dw in spec.taps_w[0]:
                            lr, lc = i + dh - lo_h, j + dw - lo_w
                            assert 0 <= lr < spec.lds_h and 0 <= lc < spec.lds_w
                            dX[:, i0 + i, j0 + j] += Wt[:, :, r, s].T @ win[:, lr, lc]
    # Reference: the adjoint of the dilated forward.
    ref = np.zeros((2, p.H + 2 * p.PAD, p.W + 2 * p.PAD_W))
    for r in range(p.KH):
        for s in range(p.KW):
            for ho in range(p.Ho):
                for wo in range(p.Wo):
                    ref[:, ho + r * p.dil_h, wo + s * p.dil_w] += (
                        Wt[:, :, r, s].T @ dY[:, ho, wo]
                    )
    ref = ref[:, p.PAD : p.PAD + p.H, p.PAD_W : p.PAD_W + p.W]
    np.testing.assert_allclose(dX, ref, atol=1e-9)


@pytest.mark.parametrize("y_groups", (1, 3))
@pytest.mark.parametrize("row", _MODEL_ROWS[:3])
def test_wgrad_window_model(row, y_groups):
    rng = np.random.default_rng(2)
    p = _p(N=1, C=2, K=3, **row)
    spec = DirectNchwWgradSpec(
        problem=p,
        tile_h=2,
        tile_w=8,
        y_groups=y_groups,
        epilogue="direct" if y_groups > 1 else "lds",
    )
    X = rng.standard_normal((2, p.H, p.W))
    dY = rng.standard_normal((3, p.Ho, p.Wo))
    dW = np.zeros((3, 2, p.KH, p.KW))
    rpg = spec.rows_per_group
    for g in range(y_groups):
        y0 = g * rpg
        for ho0 in range(0, p.Ho, spec.tile_h):
            for wo0 in range(0, p.Wo, spec.tile_w):
                # Window rows S*ho0 - P + y0*dil_h .., columns S*wo0 - P ..
                win = _window(
                    X,
                    ho0 * p.stride - p.PAD + y0 * p.dil_h,
                    wo0 * p.stride - spec.halo_l,
                    spec.lds_h,
                    spec.lds_w,
                )
                for a in range(spec.tile_h):
                    for b in range(spec.tile_w):
                        if ho0 + a >= p.Ho or wo0 + b >= p.Wo:
                            continue
                        for t in range(spec.wg_taps):
                            y, x = t // p.KW, t % p.KW
                            lr = a * p.stride + y * p.dil_h
                            lc = b * p.stride + x * p.dil_w
                            assert lr < spec.lds_h and lc < spec.lds_w
                            dW[:, :, y0 + y, x] += np.outer(
                                dY[:, ho0 + a, wo0 + b], win[:, lr, lc]
                            )
    # Reference: dW = d(sum Y * dY) / dW of the dilated forward.
    ref = np.zeros_like(dW)
    Xp = np.zeros((2, p.H + 2 * p.PAD, p.W + 2 * p.PAD))
    Xp[:, p.PAD : p.PAD + p.H, p.PAD : p.PAD + p.W] = X
    for r in range(p.KH):
        for s in range(p.KW):
            win = Xp[
                :, r * p.dil_h : r * p.dil_h + p.Ho, s * p.dil_w : s * p.dil_w + p.Wo
            ]
            ref[:, :, r, s] = np.einsum("khw,chw->kc", dY, win)
    np.testing.assert_allclose(dW, ref, atol=1e-9)


# ---------------------------------------------------------------------------
# names, IR, AOT grid, selection, front end
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", _VARIANTS)
def test_name_carries_dilation_only_when_dilated(variant):
    spec = _SPEC[variant]
    plain = spec(problem=_p(P=1, d=(1, 1))).kernel_name()
    assert "_d1x1" not in plain and "_d2" not in plain
    assert "_d2x2_" in spec(problem=_p(P=2, d=(2, 2))).kernel_name()
    name = spec(problem=_p(H=1, KH=1, P=0, PW=5, d=(1, 5))).kernel_name()
    assert "_d1x5_" in name


@pytest.mark.parametrize("variant", _VARIANTS)
def test_aot_rows_and_knobs(variant):
    caps = _dilated_caps(variant)
    assert {(c.KH, c.KW, c.PAD, c.PAD_W, c.dil_h, c.dil_w) for c in caps} == (
        _SERVED[variant]
    )
    assert all(c.stride == 1 and c.cpg == c.kpg == 0 for c in caps)
    n = 0
    for c in caps:
        grid = list(daj._knob_grid(variant, _ARCH, "fp16", c))
        assert 2 <= len(grid) <= 4
        _, jobs = daj._caps_jobs(
            _ARCH, 64, variant, daj.DIRECT_NCHW_CAPABILITIES[variant][0], c, "fp16"
        )
        mains = [j for _, j in jobs if j.identity.algorithm == variant]
        assert len(mains) == len(grid)
        for job in mains:
            ident = job.identity
            assert (ident.dilation_h, ident.dilation_w) == (c.dil_h, c.dil_w)
            probe = daj.probe_problem(c, "fp16", variant, job.spec_kwargs)
            assert (probe.dil_h, probe.dil_w) == (c.dil_h, c.dil_w)
            # The probe's (dilated) output width follows the w_tail rule.
            wo8 = probe.Wo % 8 == 0 and (
                variant != DIRECT_NCHW_WGRAD or probe.W % 8 == 0
            )
            if variant == DIRECT_NCHW_FWD:
                wo8 = probe.W % 8 == 0
            assert wo8 != bool(job.spec_kwargs.get("w_tail"))
            spec = make_direct_spec(variant, probe, job.spec_kwargs)
            assert validate_direct_spec(variant, spec, _ARCH)[0]
            assert daj.direct_job_for_identity(ident).spec_kwargs == job.spec_kwargs
        n += len(mains)
    assert (
        n
        == {DIRECT_NCHW_FWD: 44, DIRECT_NCHW_DGRAD: 44, DIRECT_NCHW_WGRAD: 32}[variant]
    )


def test_undilated_rows_keep_their_knobs():
    """The dilated rows are additions: no undilated caps row yields a knob of
    the dilated 1-D table (and the dilated rows yield only their own)."""
    for variant in (DIRECT_NCHW_FWD, DIRECT_NCHW_DGRAD):
        one_d = [c for c in _dilated_caps(variant) if c.KH == 1][0]
        table = list(daj._nchw_dilated_knobs(variant, one_d))
        assert list(daj._knob_grid(variant, _ARCH, "fp16", one_d)) == table
        for c in daj.DIRECT_NCHW_CAPABILITIES[variant][1]:
            if (c.dil_h, c.dil_w) == (1, 1):
                for knobs in daj._knob_grid(variant, _ARCH, "fp16", c):
                    assert knobs not in table


@pytest.mark.parametrize("variant", _VARIANTS)
def test_ir_is_shape_invariant(variant):
    """Extents stay kernargs with a dilated filter: one binary per knob."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    for c in _dilated_caps(variant):
        for knobs in daj._knob_grid(variant, _ARCH, "fp16", c):
            probe = daj.probe_problem(c, "fp16", variant, knobs)
            irs = set()
            for N, C, H, W in (
                (probe.N, probe.cpg, probe.H, probe.W),
                (3, 128, 40, 0),
                (1, 512, 1, 0),
            ):
                if c.KH == 3 and H == 1:
                    H = 33
                W = W or (probe.W + 64 if not knobs.get("w_tail") else probe.W + 32)
                p = DirectConvProblem(
                    N=N,
                    H=H,
                    W=W,
                    groups=1,
                    cpg=C,
                    kpg=C,
                    KH=c.KH,
                    KW=c.KW,
                    PAD=c.PAD,
                    pad_w=c.pad_w,
                    stride=1,
                    dil_h=c.dil_h,
                    dil_w=c.dil_w,
                    dtype="fp16",
                )
                spec = make_direct_spec(variant, p, knobs)
                ok, why = validate_direct_spec(variant, spec, _ARCH)
                assert ok, (c, knobs, why)
                irs.add(
                    lower_kernel_to_llvm(
                        select_direct_kernel_builder(variant, spec, _ARCH), arch=_ARCH
                    )
                )
            assert len(irs) == 1, (c, knobs)


def test_selection():
    from kernels.conv.kernel_identity import identity_supports_problem

    p = _p(N=16, C=256, K=256, H=128, W=128, P=2, d=(2, 2))
    plain = _p(N=16, C=256, K=256, H=128, W=128, P=1, d=(1, 1))
    for variant in _VARIANTS:
        direction = daj.DIRECT_NCHW_CAPABILITIES[variant][0]
        dil = [c for c in _dilated_caps(variant) if c.dil_h == 2][0]
        und = [
            c
            for c in daj.DIRECT_NCHW_CAPABILITIES[variant][1]
            if (c.KH, c.KW, c.PAD, c.PAD_W, c.stride, c.dil_h) == (3, 3, 1, 1, 1, 1)
        ][0]
        for caps, prob, other in ((dil, p, plain), (und, plain, p)):
            knobs = next(
                k
                for k in daj._knob_grid(variant, _ARCH, "fp16", caps)
                if not k.get("w_tail")
                and not k.get("c_tail")
                and not k.get("c_mask")
                and not k.get("grouped")
                and not k.get("kpg")
            )
            ident = daj._identity(
                _ARCH, 64, variant, f"direct_{direction}", caps, knobs
            )
            flavor = ident.llvm_flavor
            assert identity_supports_problem(ident, prob, flavor)[0]
            ok, why = identity_supports_problem(ident, other, flavor)
            assert not ok and "dilation" in why
            spec, why = direct_spec_for_problem(variant, prob, knobs, _ARCH)
            assert spec is not None, why


def test_front_end():
    parse_miopen_cmd_direct = nref.import_parse_miopen_cmd_direct()

    base = "convfp16 -n 16 -c 256 -k 256 -H 128 -W 128 -y 3 -x 3 -p 2 -q 2 -u 1 -v 1 -l 2 -j 2 -m conv"
    for forw in (1, 2, 4):
        p, dt, f = parse_miopen_cmd_direct(f"{base} -F {forw} -g 1")
        assert (p.dil_h, p.dil_w, f) == (2, 2, forw)
    with pytest.raises(ValueError):
        parse_miopen_cmd_direct(f"{base} -F 4 -g 2")
    one_d = "convfp16 -n 16 -c 256 -k 256 -H 1 -W 1600 -y 1 -x 3 -p 0 -q 3 -u 1 -v 1 -l 1 -j 3 -g 1 -m conv"
    for forw in (1, 2, 4):
        p, _, _ = parse_miopen_cmd_direct(f"{one_d} -F {forw}")
        assert (p.PAD, p.PAD_W, p.dil_w) == (0, 3, 3)


# ---------------------------------------------------------------------------
# GPU (gfx950): the dilated AOT knobs against a numpy reference
# ---------------------------------------------------------------------------


def _gpu_skip() -> str:
    from rocke.runtime.hip_module import get_device_arch

    arch = get_device_arch(0)
    if not arch:
        return "no ROCm GPU detected"
    if arch != _ARCH:
        return f"needs {_ARCH} (got {arch!r})"
    return ""


_GPU_CASES = (
    dict(N=2, C=64, K=64, H=24, W=32, P=2, d=(2, 2)),
    dict(N=1, C=64, K=96, H=33, W=65, P=4, d=(4, 4)),  # W / Wo tail
    dict(N=2, C=64, K=64, H=1, W=256, KH=1, P=0, PW=3, d=(1, 3)),
    dict(N=1, C=32, K=32, H=1, W=200, KH=1, P=0, PW=5, d=(1, 5)),
    # Halos past 8 columns: row bands / one filter row per workgroup, runs.
    dict(N=2, C=128, K=128, H=40, W=48, P=12, d=(12, 12)),
    dict(N=1, C=128, K=128, H=65, W=65, P=36, d=(36, 36)),  # W / Wo tail
    dict(N=2, C=64, K=64, H=1, W=256, KH=1, KW=7, P=0, PW=9, d=(1, 3)),
    dict(N=1, C=32, K=32, H=1, W=400, KH=1, KW=11, P=0, PW=25, d=(1, 5)),
)


def _gpu_data(p, dtype):
    """Device arrays X, W, dY (NCHW / KCYX / NKHW) and their fp32 values."""
    X, x32 = nref.device_array(nref.seeded_uniform((p.N, p.cpg, p.H, p.W)), dtype)
    Wt, w32 = nref.device_array(
        nref.seeded_uniform((p.kpg, p.cpg, p.KH, p.KW), 1), dtype
    )
    dY, dy32 = nref.device_array(
        nref.seeded_uniform((p.N, p.kpg, p.Ho, p.Wo), 2), dtype
    )
    return (X, Wt, dY), (x32, w32, dy32)


def _gpu_ref(variant, p, f32):
    x32, w32, dy32 = f32
    kw = dict(stride=1, pad=(p.PAD, p.PAD_W), dilation=(p.dil_h, p.dil_w))
    if variant == DIRECT_NCHW_FWD:
        return nref.conv_fwd(x32, w32, **kw)
    if variant == DIRECT_NCHW_DGRAD:
        return nref.conv_dgrad(dy32, w32, x32.shape, **kw)
    return nref.conv_wgrad(x32, dy32, w32.shape, **kw)


@pytest.mark.parametrize("variant", _VARIANTS)
@pytest.mark.parametrize("dtype", ("fp16", "bf16"))
def test_gpu_inputs_build_on_cpu(variant, dtype):
    p = _p(dtype=dtype, **_GPU_CASES[0])
    dev, f32 = _gpu_data(p, dtype)
    want = _gpu_ref(variant, p, f32)
    assert np.isfinite(want).all() and dev[0].shape == f32[0].shape
    assert (
        want.shape
        == {
            DIRECT_NCHW_FWD: dev[2].shape,
            DIRECT_NCHW_DGRAD: dev[0].shape,
            DIRECT_NCHW_WGRAD: dev[1].shape,
        }[variant]
    )


@pytest.mark.gpu
@pytest.mark.skipif(bool(_gpu_skip()), reason=_gpu_skip() or "gpu")
@pytest.mark.parametrize("variant", _VARIANTS)
@pytest.mark.parametrize("dtype", ("fp16", "bf16"))
def test_gpu_dilated_knobs(variant, dtype):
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

    tol = (
        5e-2 if variant == DIRECT_NCHW_WGRAD else (5e-3 if dtype == "fp16" else 1.5e-2)
    )
    for case in _GPU_CASES:
        p = _p(dtype=dtype, **case)
        caps = next(
            c
            for c in _dilated_caps(variant)
            if (c.KH, c.KW, c.dil_h, c.dil_w) == (p.KH, p.KW, p.dil_h, p.dil_w)
        )
        (X, Wt, dY), f32 = _gpu_data(p, dtype)
        want = _gpu_ref(variant, p, f32)
        for knobs in daj._knob_grid(variant, _ARCH, dtype, caps):
            spec = make_direct_spec(variant, p, knobs)
            if not validate_direct_spec(variant, spec, _ARCH)[0]:
                continue
            art = compile_kernel(
                select_direct_kernel_builder(variant, spec, _ARCH), arch=_ARCH
            )
            rt = Runtime()
            if variant == DIRECT_NCHW_FWD:
                if spec.split_c > 1:
                    continue  # needs the split fold (harness path)
                wk = repack_weights_krsc(nref.tensor_like(Wt), spec.weight_c_align)
                ins = (X, np.ascontiguousarray(wk))
                O = nref.nan_fill(dY.shape, dtype)
                sig = conv_direct_args_signature(dtype)
            elif variant == DIRECT_NCHW_DGRAD:
                wk = repack_weights_cyxk(nref.tensor_like(Wt), spec.weight_k_align)
                ins = (dY, np.ascontiguousarray(wk))
                O = nref.nan_fill(X.shape, dtype)
                sig = conv_direct_args_signature(dtype, direction="fwd")
            else:
                ins = (dY, X)
                O = np.zeros(Wt.shape, X.dtype)
                sig = direct_nchw_wgrad_signature(spec)
            bufs = [rt.alloc(t.nbytes) for t in (*ins, O)]
            try:
                for b_, t in zip(bufs, (*ins, O)):
                    rt.memcpy_h2d(b_, nref.u8(t), t.nbytes)
                kl = KernelLauncher(
                    hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig
                )
                if variant == DIRECT_NCHW_WGRAD:
                    vals = direct_nchw_wgrad_launch_values(
                        spec, bufs[0], bufs[1], bufs[2], ins[0].nbytes, ins[1].nbytes, 1
                    )
                    cfg = LaunchConfig(
                        grid=spec.launch_grid(1), block=(spec.threads, 1, 1), fence=True
                    )
                else:
                    vals = ConvArgs.from_problem(p, direction="fwd").to_launch_values(
                        int(bufs[0]),
                        int(bufs[1]),
                        int(bufs[2]),
                        ins[0].nbytes,
                        ins[1].nbytes,
                        O.nbytes,
                    )
                    cfg = LaunchConfig(
                        grid=spec.grid(),
                        block=(spec.threads_per_block, 1, 1),
                        fence=True,
                    )
                kl(vals, config=cfg)
                out = np.empty_like(O)
                rt.memcpy_d2h(nref.u8(out), bufs[2], O.nbytes)
            finally:
                for b_ in bufs:
                    rt.free(b_)
                synchronize_and_release(0)
            rel = nref.rel_err(nref.from_device(out, dtype), want)
            assert np.isfinite(rel) and rel < tol, (case, knobs, rel)
