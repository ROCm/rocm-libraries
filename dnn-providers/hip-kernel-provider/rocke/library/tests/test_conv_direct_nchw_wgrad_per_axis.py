# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native-NCHW wgrad with a padding of its own per axis (undilated).

The 1 x R / R x 1 filters of the Inception-style and 1-D audio layers: 1 x 3
p(0, 1), 1 x 7 p(0, 3), 1 x 11 p(0, 5), 3 x 1 p(1, 0), 7 x 1 p(3, 0) and the
1-D 1 x 4 at column stride 2 p(0, 1) (``-u 1 -v 2`` on one row: the front end
folds the row stride into the problem's one stride, exact as ``Ho == 1``).
The kernel already offsets its window rows by the row padding and its halo
columns by the column padding (``DirectNchwWgradSpec.halo_l``); these rows
add caps rows with their own knobs (``_NCHW_WGRAD_PER_AXIS_CAPS``) and let
the front end through.

CPU checks: the window geometry, a numpy model of the staging (body runs and
the narrow left / right halo loads with the kernel's validity masks and the
w_tail zeroing, read from a flat plane so a wrong run reads a neighbouring
row) and of the tap reads against a reference per-axis padded, strided
convolution, refusals, names, the AOT rows, IR shape invariance, selection of
the corpus shapes and the front end. The GPU class (skipped without a gfx950)
checks the knobs against a numpy reference; it is not run on the CPU node.
"""

from __future__ import annotations

import numpy as np
import pytest

from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_wgrad import (
    DirectNchwWgradSpec,
    is_valid_direct_nchw_wgrad_spec,
)
from kernels.conv import direct_aot_jobs as daj
from kernels.conv.direct_variants import (
    DIRECT_NCHW_WGRAD,
    direct_spec_for_problem,
    make_direct_spec,
    select_direct_kernel_builder,
    validate_direct_spec,
)
from tests import _nchw_conv_ref as nref

_ARCH = "gfx950"
_V = DIRECT_NCHW_WGRAD
_GARBAGE = 1.0e6  # what a read outside the plane returns in the model

# (KH, KW, PAD, PAD_W, stride) of the six rows.
_ROWS = {
    (1, 3, 0, 1, 1),
    (1, 4, 0, 1, 2),
    (1, 7, 0, 3, 1),
    (1, 11, 0, 5, 1),
    (3, 1, 1, 0, 1),
    (7, 1, 3, 0, 1),
}


def _p(N=1, C=32, K=32, H=1, W=64, KH=1, KW=7, P=0, PW=3, s=1, **kw):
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
        pad_w=-1 if PW == P else PW,
        stride=s,
        **kw,
    )


def _key(c):
    return (c.KH, c.KW, c.PAD, c.PAD_W, c.stride)


def _caps(key):
    return next(c for c in daj._NCHW_WGRAD_PER_AXIS_CAPS if _key(c) == key)


# The corpus shapes per row: (N, C, K, H, W).
_CORPUS = {
    (1, 3, 0, 1, 1): [
        (32, 256, 256, 1, 1600),
        (16, 128, 128, 1, 12800),
        (32, 32, 32, 1, 102400),
        (128, 384, 384, 8, 8),
    ],
    (1, 4, 0, 1, 2): [(32, 64, 128, 1, 25600), (16, 32, 64, 1, 102400)],
    (1, 7, 0, 3, 1): [
        (32, 256, 256, 1, 3200),
        (16, 32, 32, 1, 102400),
        (32, 80, 512, 1, 200),  # C 80: c_tail
        (32, 32, 1, 1, 51200),  # K 1: c_mask
        (128, 160, 192, 17, 17),  # w_tail
        (16, 128, 128, 17, 17),
    ],
    (1, 11, 0, 5, 1): [(32, 256, 256, 1, 1600), (16, 32, 32, 1, 102400)],
    (3, 1, 1, 0, 1): [(128, 384, 384, 8, 8), (16, 384, 384, 8, 8)],
    (7, 1, 3, 0, 1): [(128, 192, 192, 17, 17), (16, 160, 192, 17, 17)],
}


def _corpus_problem(key, shape, dtype="fp16"):
    KH, KW, P, PW, s = key
    N, C, K, H, W = shape
    return _p(N=N, C=C, K=K, H=H, W=W, KH=KH, KW=KW, P=P, PW=PW, s=s, dtype=dtype)


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------


def test_window_geometry():
    """Halo columns from the column padding only, window rows from the row
    padding only (the row padding offsets the first window row)."""
    s = DirectNchwWgradSpec(problem=_p(KW=7, PW=3), tile_h=1, tile_w=64)
    assert (s.halo_l, s.halo_r, s.lds_h, s.lds_w) == (3, 3, 1, 70)
    s = DirectNchwWgradSpec(problem=_p(KW=11, PW=5), tile_h=1, tile_w=64)
    assert (s.halo_l, s.halo_r, s.lds_w, s.wide_halo) == (5, 5, 74, False)
    s = DirectNchwWgradSpec(problem=_p(W=256, KW=4, PW=1, s=2), tile_h=1, tile_w=64)
    assert (s.halo_l, s.halo_r, s.lds_h, s.lds_w) == (1, 1, 1, 130)
    s = DirectNchwWgradSpec(
        problem=_p(H=17, W=17, KH=7, KW=1, P=3, PW=0), tile_h=4, tile_w=32, w_tail=True
    )
    assert (s.halo_l, s.halo_r, s.lds_h, s.lds_w) == (0, 0, 10, 32)
    s = DirectNchwWgradSpec(
        problem=_p(H=8, W=8, KH=3, KW=1, P=1, PW=0), tile_h=4, tile_w=8
    )
    assert (s.halo_l, s.halo_r, s.lds_h, s.lds_w) == (0, 0, 6, 8)


# ---------------------------------------------------------------------------
# numpy model of the staging and the tap reads
# ---------------------------------------------------------------------------


def _flat(plane, h, c0, n, H, W, valid):
    """``n`` elements a load at (row h, column c0) returns: zero when masked,
    else a flat read of the plane (past the row end: the next row; outside the
    plane: garbage)."""
    flat = plane.reshape(plane.shape[0], -1)
    out = np.zeros((plane.shape[0], n))
    if not valid:
        return out
    for e in range(n):
        i = h * W + c0 + e
        out[:, e] = flat[:, i] if 0 <= i < H * W else _GARBAGE
    return out


def _stage(spec, X, h0, w0):
    """The kernel's X window of one spatial tile [C, lds_h, lds_w]: body runs
    (8 columns from S*wo0 + 8v, valid when the row is and the first column is
    left of W), the left halo (an aligned hv-wide load ending at the body,
    valid when it starts at column >= 0, its last halo_l elements) and the
    right one (an hv-wide load from the body's end, valid when that column is
    left of W, its first halo_r elements); w_tail zeroes every element at or
    past column W."""
    p = spec.problem
    S, TW, HL, HR = spec.S, spec.tile_w, spec.halo_l, spec.halo_r
    lds = np.full((p.cpg, spec.lds_h, spec.lds_w), np.nan)

    def put(row, col0, vals, first_col):
        for e in range(vals.shape[1]):
            if spec.w_tail and first_col + e >= p.W:
                vals[:, e] = 0.0
            lds[:, row, col0 + e] = vals[:, e]

    for wr in range(spec.lds_h):
        h = h0 + wr
        ok_h = 0 <= h < p.H
        for v in range(S * TW // 8):
            c = w0 + 8 * v
            put(wr, HL + 8 * v, _flat(X, h, c, 8, p.H, p.W, ok_h and c < p.W), c)
        if HL:
            hv = spec.halo_vec(HL)
            c = w0 - hv
            vals = _flat(X, h, c, hv, p.H, p.W, ok_h and c >= 0)[:, hv - HL :]
            put(wr, 0, vals, c + hv - HL)
        if HR:
            hv = spec.halo_vec(HR)
            c = w0 + S * TW
            vals = _flat(X, h, c, hv, p.H, p.W, ok_h and c < p.W)[:, :HR]
            put(wr, HL + S * TW, vals, c)
    return lds


def _model(spec, X, dY):
    p, S = spec.problem, spec.S
    th, tw = spec.tile_h, spec.tile_w
    dW = np.zeros((p.kpg, p.cpg, p.KH, p.KW))
    for ho0 in range(0, p.Ho, th):
        for wo0 in range(0, p.Wo, tw):
            win = _stage(spec, X, ho0 * S - p.PAD, wo0 * S)
            for a in range(th):
                for b in range(tw):
                    if ho0 + a >= p.Ho or wo0 + b >= p.Wo:
                        continue  # dY there is masked / zeroed
                    for y in range(p.KH):
                        for x in range(p.KW):
                            v = win[:, a * S + y, b * S + x]
                            dW[:, :, y, x] += np.outer(dY[:, ho0 + a, wo0 + b], v)
    return dW


def _ref(X, dY, p, stride):
    sh, sw = stride
    Xp = np.zeros((p.cpg, p.H + 2 * p.PAD, p.W + 2 * p.PAD_W))
    Xp[:, p.PAD : p.PAD + p.H, p.PAD_W : p.PAD_W + p.W] = X
    Ho, Wo = dY.shape[1:]
    ref = np.zeros((p.kpg, p.cpg, p.KH, p.KW))
    for r in range(p.KH):
        for s in range(p.KW):
            win = Xp[:, r : r + sh * (Ho - 1) + 1 : sh, s : s + sw * (Wo - 1) + 1 : sw]
            ref[:, :, r, s] = np.einsum("khw,chw->kc", dY, win)
    return ref


# (KH, KW, P, PW, stride, H, W, tile_h, tile_w): every row at a small shape,
# the 17x17 / 8x8 maps at the tiles of their knobs, 1-D rows at two widths.
_MODEL_ROWS = (
    (1, 3, 0, 1, 1, 1, 64, 1, 32),
    (1, 3, 0, 1, 1, 8, 8, 4, 8),
    (1, 4, 0, 1, 2, 1, 128, 1, 32),
    (1, 4, 0, 1, 2, 1, 96, 1, 16),
    (1, 7, 0, 3, 1, 1, 96, 1, 32),
    (1, 7, 0, 3, 1, 17, 17, 2, 16),
    (1, 7, 0, 3, 1, 17, 17, 4, 32),
    (1, 11, 0, 5, 1, 1, 80, 1, 32),
    (3, 1, 1, 0, 1, 8, 8, 4, 8),
    (3, 1, 1, 0, 1, 8, 8, 8, 8),
    (7, 1, 3, 0, 1, 17, 17, 2, 16),
    (7, 1, 3, 0, 1, 17, 17, 4, 32),
)


@pytest.mark.parametrize("row", _MODEL_ROWS)
def test_wgrad_window_model(row):
    KH, KW, P, PW, s, H, W, th, tw = row
    rng = np.random.default_rng(3)
    p = _p(C=3, K=2, H=H, W=W, KH=KH, KW=KW, P=P, PW=PW, s=s)
    wt = p.W % 8 != 0 or p.Wo % 8 != 0
    spec = DirectNchwWgradSpec(problem=p, tile_h=th, tile_w=tw, w_tail=wt)
    X = rng.standard_normal((p.cpg, p.H, p.W))
    dY = rng.standard_normal((p.kpg, p.Ho, p.Wo))
    got = _model(spec, X, dY)
    # A 1-D row's reference takes its own (1, S) stride: the front end's
    # fold of the row stride into the problem's one is exact (Ho == 1).
    stride = (1, s) if p.H == 1 and p.KH == 1 and p.PAD == 0 else (s, s)
    np.testing.assert_allclose(got, _ref(X, dY, p, stride), atol=1e-9)
    if p.H == 1:
        np.testing.assert_allclose(got, _ref(X, dY, p, (s, s)), atol=1e-9)
    # The model tells the paddings apart: one padding for both axes (the
    # row one) is a different convolution.
    if P != PW and P + 2 * PW <= 8:
        one = _p(C=3, K=2, H=H, W=W, KH=KH, KW=KW, P=P, PW=P, s=s)
        if (one.Ho, one.Wo) == (p.Ho, p.Wo):
            assert not np.allclose(got, _ref(X, dY, one, stride))


# ---------------------------------------------------------------------------
# validation, names
# ---------------------------------------------------------------------------


def _why(spec):
    ok, why = is_valid_direct_nchw_wgrad_spec(spec, _ARCH)
    assert not ok
    return why


def test_refusals():
    # The 1 x 16 column stride 8 (a Z3 row): one stride of 1 or 2 only.
    p = _p(N=16, C=128, K=256, W=1600, KW=16, PW=4, s=8)
    assert "not supported (1 or 2)" in _why(DirectNchwWgradSpec(problem=p))
    # 17-wide maps need the w_tail binaries; w_tail serves only them.
    p = _p(N=16, C=128, K=128, H=17, W=17, KH=7, KW=1, P=3, PW=0)
    assert "multiples of 8" in _why(
        DirectNchwWgradSpec(problem=p, tile_m=32, tile_c=32, waves_m=2, waves_c=2)
    )
    p = _p(N=16, C=128, K=128, H=8, W=8, KH=3, KW=1, P=1, PW=0)
    assert "w_tail binaries serve" in _why(
        DirectNchwWgradSpec(problem=p, tile_h=4, tile_w=8, w_tail=True)
    )
    # A column padding below -1 (the "same as the rows" marker).
    spec, why = direct_spec_for_problem(_V, _p(PW=-2), {}, _ARCH)
    assert spec is None and "pad_w must be -1" in why


def test_names():
    """The names carry the filter, stride and row padding (the column padding
    of a caps row follows from its filter); no two binaries of the variant's
    grid share a name, and the rows of before keep theirs."""
    names = {}
    for c in daj.DIRECT_NCHW_CAPABILITIES[_V][1]:
        for knobs in daj._knob_grid(_V, _ARCH, "fp16", c):
            probe = daj.probe_problem(c, "fp16", _V, knobs)
            name = make_direct_spec(_V, probe, knobs).kernel_name()
            assert name not in names, (c, knobs, names.get(name))
            names[name] = (c, knobs)
    new = [n for n, (c, _) in names.items() if c in daj._NCHW_WGRAD_PER_AXIS_CAPS]
    assert len(new) == 18
    assert "conv_direct_nchw_wgrad_f1x7s1p0_t32x32_s1x64_w2x2x1_g4_p8" in new
    assert "conv_direct_nchw_wgrad_f7x1s1p3_t32x32_s4x32_w2x2x1_g4_p8_wt" in new
    plain = _p(N=2, C=64, K=64, H=32, W=32, KH=3, KW=3, P=1, PW=1)
    assert DirectNchwWgradSpec(problem=plain).kernel_name() == (
        "conv_direct_nchw_wgrad_f3x3s1p1_t64x64_s4x32_w2x2x1_g4_p8"
    )


# ---------------------------------------------------------------------------
# AOT rows, IR, selection, front end
# ---------------------------------------------------------------------------


def test_aot_rows_and_knobs():
    rows = [c for c in daj.DIRECT_NCHW_CAPABILITIES[_V][1] if c.PAD_W != c.PAD]
    und = [c for c in rows if (c.dil_h, c.dil_w) == (1, 1)]
    assert {_key(c) for c in und} == _ROWS
    assert und == list(daj._NCHW_WGRAD_PER_AXIS_CAPS)
    n = 0
    for c in und:
        grid = list(daj._knob_grid(_V, _ARCH, "fp16", c))
        assert grid == list(daj._NCHW_WGRAD_PER_AXIS_KNOBS[_key(c)])
        assert 2 <= len(grid) <= 6
        _, jobs = daj._caps_jobs(_ARCH, 64, _V, "wgrad", c, "fp16")
        mains = [j for _, j in jobs if j.identity.algorithm == _V]
        assert len(mains) == len(grid)
        for job in mains:
            ident = job.identity
            assert (ident.filter_h, ident.filter_w) == (c.KH, c.KW)
            assert (ident.pad_h, ident.pad_w) == (c.PAD, c.PAD_W)
            probe = daj.probe_problem(c, "fp16", _V, job.spec_kwargs)
            wo8 = probe.Wo % 8 == 0 and probe.W % 8 == 0
            assert wo8 != bool(job.spec_kwargs.get("w_tail"))
            spec = make_direct_spec(_V, probe, job.spec_kwargs)
            assert validate_direct_spec(_V, spec, _ARCH)[0]
            assert daj.direct_job_for_identity(ident).spec_kwargs == job.spec_kwargs
        n += len(mains)
    assert n == 18  # per dtype


def test_aot_count_delta():
    """18 knobs per dtype on the six rows; no other caps row changes."""
    total = sum(
        len(list(daj._knob_grid(_V, _ARCH, "fp16", c)))
        for c in daj.DIRECT_NCHW_CAPABILITIES[_V][1]
    )
    new = sum(
        len(list(daj._knob_grid(_V, _ARCH, "fp16", c)))
        for c in daj._NCHW_WGRAD_PER_AXIS_CAPS
    )
    assert new == 18 and total > new
    # The 1 x R / R x 1 of the forward / dgrad keep their knobs and are not
    # among the wgrad rows twice.
    assert len(set(daj._NCHW_WGRAD_PER_AXIS_CAPS)) == 6


def test_ir_is_shape_invariant():
    """Extents stay kernargs with a per-axis padding: one binary per knob."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    for c in daj._NCHW_WGRAD_PER_AXIS_CAPS:
        for knobs in daj._knob_grid(_V, _ARCH, "fp16", c):
            probe = daj.probe_problem(c, "fp16", _V, knobs)
            irs = set()
            for N, H, W in ((probe.N, probe.H, probe.W), (3, 1, 0), (2, 40, 0)):
                if c.KH > 1 and H == 1:
                    H = 17
                W = W or (probe.W + 64 * c.stride)
                p = DirectConvProblem(
                    N=N,
                    H=H,
                    W=W,
                    groups=1,
                    cpg=probe.cpg,
                    kpg=probe.kpg,
                    KH=c.KH,
                    KW=c.KW,
                    PAD=c.PAD,
                    pad_w=c.pad_w,
                    stride=c.stride,
                    dtype="fp16",
                )
                spec = make_direct_spec(_V, p, knobs)
                ok, why = validate_direct_spec(_V, spec, _ARCH)
                assert ok, (c, knobs, why)
                irs.add(
                    lower_kernel_to_llvm(
                        select_direct_kernel_builder(_V, spec, _ARCH), arch=_ARCH
                    )
                )
            assert len(irs) == 1, (c, knobs)


@pytest.mark.parametrize("key", sorted(_CORPUS))
def test_corpus_shapes_select(key):
    """Every corpus shape of a row is served by a knob of that row, through
    the identity match and the cache selection; the row's binaries serve no
    problem with one padding for both axes."""
    from kernels.conv.kernel_identity import identity_supports_problem

    c = _caps(key)
    for shape in _CORPUS[key]:
        p = _corpus_problem(key, shape)
        served = []
        for knobs in daj._knob_grid(_V, _ARCH, "fp16", c):
            ident = daj._identity(_ARCH, 64, _V, "direct_wgrad", c, knobs, "fp16")
            ok, why = identity_supports_problem(ident, p, ident.llvm_flavor)
            assert ok, (shape, why)
            spec, _ = direct_spec_for_problem(_V, p, knobs, _ARCH)
            if spec is not None:
                served.append(knobs)
        assert served, (key, shape)
        one = _corpus_problem((key[0], key[1], key[2], key[2], key[4]), shape)
        assert not identity_supports_problem(ident, one, ident.llvm_flavor)[0]


def test_front_end():
    parse_miopen_cmd_direct = nref.import_parse_miopen_cmd_direct()

    def cmd(**kw):
        a = dict(n=16, c=64, k=64, H=1, W=1600, y=1, x=7, p=0, q=3, u=1, v=1, g=1)
        a.update(kw)
        return (
            "convfp16 -F 4 "
            + " ".join(f"-{k} {v}" for k, v in a.items())
            + " -l 1 -j 1 -m conv -I NHWC -O NHWC -f NHWC"  # (the harness swaps NCHW)
        )

    for KH, KW, P, PW, s in sorted(_ROWS):
        H = 17 if KH > 1 else 1
        p, _, f = parse_miopen_cmd_direct(
            cmd(H=H, W=17 if KH > 1 else 256, y=KH, x=KW, p=P, q=PW, v=s)
        )
        assert f == 4 and (p.KH, p.KW, p.PAD, p.PAD_W, p.stride) == (KH, KW, P, PW, s)
    # 1-D, column stride 2: one output row, the column stride the problem's.
    p, _, _ = parse_miopen_cmd_direct(cmd(W=25600, x=4, q=1, v=2))
    assert (p.Ho, p.Wo) == (1, 12800)
    # Still refused: grouped per-axis, a 2-D asymmetric stride.
    with pytest.raises(ValueError, match="one padding for both axes"):
        parse_miopen_cmd_direct(cmd(g=2))
    with pytest.raises(ValueError, match="one stride for both axes"):
        parse_miopen_cmd_direct(cmd(H=8, W=64, v=2))


def test_reference_of_the_1d_fold():
    """The harness reference takes the row's (1, 2) stride; on a 1-D row it
    equals the folded (2, 2) problem's."""
    X = nref.seeded_uniform((2, 4, 1, 64), 0).astype(np.float64)
    dY = nref.seeded_uniform((2, 3, 1, 32), 1).astype(np.float64)
    a = nref.conv_wgrad(X, dY, (3, 4, 1, 4), stride=(1, 2), pad=(0, 1))
    b = nref.conv_wgrad(X, dY, (3, 4, 1, 4), stride=(2, 2), pad=(0, 1))
    assert a.shape == (3, 4, 1, 4) and np.abs(a).max() > 0
    assert np.allclose(a, b)


# ---------------------------------------------------------------------------
# GPU (gfx950): the per-axis knobs against a numpy reference
# ---------------------------------------------------------------------------


def _gpu_skip() -> str:
    from rocke.runtime.hip_module import get_device_arch

    arch = get_device_arch(0)
    if not arch:
        return "no ROCm GPU detected"
    if arch != _ARCH:
        return f"needs {_ARCH} (got {arch!r})"
    return ""


# (row key, (N, C, K, H, W)): small forms of the corpus shapes.
_GPU_CASES = (
    ((1, 3, 0, 1, 1), (2, 64, 64, 1, 512)),
    ((1, 3, 0, 1, 1), (2, 64, 64, 8, 8)),
    ((1, 4, 0, 1, 2), (2, 32, 64, 1, 1024)),
    ((1, 7, 0, 3, 1), (2, 64, 64, 1, 400)),
    ((1, 7, 0, 3, 1), (2, 80, 64, 1, 200)),
    ((1, 7, 0, 3, 1), (2, 32, 1, 1, 512)),
    ((1, 7, 0, 3, 1), (2, 160, 64, 17, 17)),
    ((1, 11, 0, 5, 1), (2, 32, 32, 1, 512)),
    ((3, 1, 1, 0, 1), (2, 64, 64, 8, 8)),
    ((7, 1, 3, 0, 1), (2, 160, 192, 17, 17)),
)


def _gpu_data(key, shape, dtype):
    """``(p, X, dY, dW_ref)``: the corpus problem, device-dtype X / dY and the
    fp64 reference weight gradient."""
    p = _corpus_problem(key, shape, dtype)
    X, x32 = nref.device_array(nref.seeded_uniform((p.N, p.cpg, p.H, p.W)), dtype)
    dY, dy32 = nref.device_array(
        nref.seeded_uniform((p.N, p.kpg, p.Ho, p.Wo), 1), dtype
    )
    stride = (1, key[4]) if p.H == 1 else key[4]
    want = nref.conv_wgrad(
        x32,
        dy32,
        (p.kpg, p.cpg, p.KH, p.KW),
        stride=stride,
        pad=(p.PAD, p.PAD_W),
    )
    return p, X, dY, want


@pytest.mark.parametrize("dtype", ("fp16", "bf16"))
@pytest.mark.parametrize("case", range(len(_GPU_CASES)))
def test_gpu_inputs_build_on_cpu(dtype, case):
    key, shape = _GPU_CASES[case]
    p, X, dY, want = _gpu_data(key, shape, dtype)
    assert want.shape == (p.kpg, p.cpg, p.KH, p.KW) and np.isfinite(want).all()
    assert X.shape == (p.N, p.cpg, p.H, p.W) and dY.shape[:2] == (p.N, p.kpg)


@pytest.mark.gpu
@pytest.mark.skipif(bool(_gpu_skip()), reason=_gpu_skip() or "gpu")
@pytest.mark.parametrize("dtype", ("fp16", "bf16"))
def test_gpu_per_axis_knobs(dtype):
    from rocke import compile_kernel
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    from kernels.common.conv_direct_nchw_wgrad import (
        direct_nchw_wgrad_launch_values,
        direct_nchw_wgrad_signature,
    )

    for key, shape in _GPU_CASES:
        p, X, dY, want = _gpu_data(key, shape, dtype)
        n = 0
        for knobs in daj._knob_grid(_V, _ARCH, dtype, _caps(key)):
            spec, _ = direct_spec_for_problem(_V, p, knobs, _ARCH)
            if spec is None:
                continue
            art = compile_kernel(
                select_direct_kernel_builder(_V, spec, _ARCH), arch=_ARCH
            )
            rt = Runtime()
            O = np.zeros((p.kpg, p.cpg, p.KH, p.KW), X.dtype)
            bufs = [rt.alloc(t.nbytes) for t in (dY, X, O)]
            try:
                for b_, t in zip(bufs, (dY, X, O)):
                    rt.memcpy_h2d(b_, nref.u8(t), t.nbytes)
                kl = KernelLauncher(
                    hsaco=art.hsaco,
                    kernel_name=art.kernel_name,
                    signature=direct_nchw_wgrad_signature(spec),
                )
                vals = direct_nchw_wgrad_launch_values(
                    spec, bufs[0], bufs[1], bufs[2], dY.nbytes, X.nbytes, 1
                )
                cfg = LaunchConfig(
                    grid=spec.launch_grid(1), block=(spec.threads, 1, 1), fence=True
                )
                kl(vals, config=cfg)
                out = np.empty_like(O)
                rt.memcpy_d2h(nref.u8(out), bufs[2], O.nbytes)
            finally:
                for b_ in bufs:
                    rt.free(b_)
                synchronize_and_release(0)
            rel = nref.rel_err(nref.from_device(out, dtype), want)
            assert np.isfinite(rel), (key, shape, knobs)
            assert rel < 5e-2, (key, shape, knobs, rel)
            n += 1
        assert n, (key, shape)
