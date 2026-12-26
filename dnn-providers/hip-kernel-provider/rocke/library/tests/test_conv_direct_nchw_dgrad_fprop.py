# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The stride-1 native-NCHW dgrad through the native-NCHW forward kernel
(``direct_nchw_dgrad_fprop``): host checks.

CPU only. A numpy model of what the forward kernel computes with ``w_flip``
-- the W element of (output channel, tap, reduction channel) read at the
builder's offset ``(k_row * KH*KW + (KH*KW-1 - tap)) * C_W + c`` from the
dgrad's CYXK repack, the forward conv over the transposed problem (padding
``KH-1-PAD`` per axis, C <-> K per group) -- equals the dgrad reference, on
dense and grouped problems, odd paddings, per-axis paddings and padded K.
Plus the routing (spec, kernargs, plan), the refusals, the AOT rows, and the
emitted code (the flip changes the binary, the shape does not). GPU runs live
in the harness.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from kernels.common.conv_args import ConvArgs
from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    dgrad_4c_transposed_problem,
)
from kernels.common.conv_direct_nchw_fwd import DirectNchwFwdSpec, nchw_fwd_knobs
from kernels.conv import direct_aot_jobs as daj
from kernels.conv.direct_variants import (
    DIRECT_NCHW_DGRAD_FPROP,
    DIRECT_NCHW_FWD,
    PER_AXIS_PAD_VARIANTS,
    direct_dgrad_kernarg_direction,
    direct_spec_for_problem,
    make_direct_spec,
    select_direct_kernel_builder,
    validate_direct_spec,
    variant_layout,
)

_ARCH = "gfx950"
_V = DIRECT_NCHW_DGRAD_FPROP


def _p(N, C, K, H, W, KH=3, KW=3, P=1, PW=-1, s=1, g=1, dil=1, dtype="fp16"):
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=g,
        cpg=C // g,
        kpg=K // g,
        KH=KH,
        KW=KW,
        PAD=P,
        pad_w=PW,
        stride=s,
        dtype=dtype,
        dil_h=dil,
        dil_w=dil,
    )


# ---------------------------------------------------------------------------
# numpy model: flip + transpose through the forward == the dgrad
# ---------------------------------------------------------------------------


def _dgrad_ref(dY, W, p):
    """dX of a stride-1, dilation-1 conv (scatter form): every (n, k, ho, wo)
    output gradient times W[k, c, r, s] lands on x row ho - PAD + r, column
    wo - PAD_W + s."""
    N, G, kpg, cpg = p.N, p.groups, p.kpg, p.cpg
    dX = np.zeros((N, G * cpg, p.H, p.W))
    for g in range(G):
        for k in range(kpg):
            kk = g * kpg + k
            for c in range(cpg):
                cc = g * cpg + c
                for r in range(p.KH):
                    for s in range(p.KW):
                        for ho in range(p.Ho):
                            h = ho - p.PAD + r
                            if not 0 <= h < p.H:
                                continue
                            for wo in range(p.Wo):
                                w = wo - p.PAD_W + s
                                if 0 <= w < p.W:
                                    dX[:, cc, h, w] += (
                                        dY[:, kk, ho, wo] * W[kk, c, r, s]
                                    )
    return dX


def _cyxk(W, p, k_align):
    """repack_weights_cyxk, flat: [groups * cpg][KH][KW][kpg padded]."""
    G, kpg, cpg = p.groups, p.kpg, p.cpg
    kp = -(-kpg // k_align) * k_align
    out = np.zeros((G * cpg, p.KH, p.KW, kp))
    for g in range(G):
        out[g * cpg : (g + 1) * cpg, :, :, :kpg] = W[g * kpg : (g + 1) * kpg].transpose(
            1, 2, 3, 0
        )
    return out.reshape(-1), kp


def _fprop_model(dY, Wflat, C_W, spec):
    """The forward kernel with w_flip on the transposed problem: tap (r, s) of
    output channel k' (group g) and reduction channel c' reads W element
    ``(k_row * T + (T - 1 - (r*KW + s))) * C_W + c'``, k_row = g*kpg' + k'."""
    t = spec.problem
    T = t.KH * t.KW
    out = np.zeros((t.N, t.total_k, t.Ho, t.Wo))
    for g in range(t.groups):
        for k in range(t.kpg):
            k_row = g * t.kpg + k
            for c in range(t.cpg):
                for r in range(t.KH):
                    for s in range(t.KW):
                        tap = r * t.KW + s
                        w = Wflat[(k_row * T + (T - 1 - tap)) * C_W + c]
                        for ho in range(t.Ho):
                            h = ho - t.PAD + r
                            if not 0 <= h < t.H:
                                continue
                            for wo in range(t.Wo):
                                x = wo - t.PAD_W + s
                                if 0 <= x < t.W:
                                    out[:, k_row, ho, wo] += (
                                        w * dY[:, g * t.cpg + c, h, x]
                                    )
    return out


_MODEL_CASES = [
    # (problem, k_align)
    (_p(2, 8, 16, 7, 9), 1),  # dense "same" 3x3, C != K, odd extents
    (_p(1, 8, 8, 9, 11, P=0), 1),  # "valid" 3x3 -> pad' 2
    (_p(1, 8, 8, 7, 7, KH=5, KW=5, P=0), 1),  # "valid" 5x5 -> pad' 4
    (_p(1, 8, 8, 6, 6, KH=5, KW=5, P=2), 1),  # "same" 5x5
    (_p(2, 8, 16, 1, 21, KH=1, KW=7, P=0, PW=3), 1),  # audio 1 x 7
    (_p(1, 8, 8, 9, 5, KH=7, KW=1, P=3, PW=0), 1),  # 7 x 1
    (_p(1, 8, 8, 5, 6, KH=3, KW=1, P=1, PW=0), 1),  # 3 x 1
    (_p(1, 8, 16, 5, 7, KH=3, KW=3, P=1, PW=0), 1),  # per-axis pad
    (_p(2, 16, 32, 5, 6, g=4), 1),  # grouped, cpg 4 != kpg 8
    (_p(1, 8, 5, 5, 5), 8),  # K % 8 != 0: K padded to 8 (c_mask's C')
]


@pytest.mark.parametrize("case", range(len(_MODEL_CASES)))
def test_flip_transpose_model_equals_dgrad(case):
    p, k_align = _MODEL_CASES[case]
    rng = np.random.default_rng(case)
    W = rng.integers(-3, 4, (p.total_k, p.cpg, p.KH, p.KW)).astype(np.float64)
    dY = rng.integers(-3, 4, (p.N, p.total_k, p.Ho, p.Wo)).astype(np.float64)
    spec = make_direct_spec(_V, p, {})
    Wflat, C_W = _cyxk(W, p, k_align)
    got = _fprop_model(dY, Wflat, C_W, spec)
    assert got.shape == (p.N, p.total_c, p.H, p.W)
    np.testing.assert_array_equal(got, _dgrad_ref(dY, W, p))
    # without the flip the same buffer gives another (wrong) dX unless the
    # filter is symmetric: the model does read the rotation
    if p.KH * p.KW > 1:
        T = p.KH * p.KW
        Wn = Wflat.reshape(-1, T, C_W)[:, ::-1, :].reshape(-1)
        assert not np.array_equal(_fprop_model(dY, Wn, C_W, spec), got)


def test_scatter_reference_agrees():
    """The scatter reference above is the shared float64 NCHW dgrad reference
    (grouped, per-axis padding)."""
    from ._direct_nchw_numeric import nchw_dgrad_reference

    for p, _ in _MODEL_CASES[:2] + _MODEL_CASES[4:5] + _MODEL_CASES[8:9]:
        rng = np.random.default_rng(1)
        W = rng.integers(-3, 4, (p.total_k, p.cpg, p.KH, p.KW)).astype(np.float64)
        dY = rng.integers(-3, 4, (p.N, p.total_k, p.Ho, p.Wo)).astype(np.float64)
        np.testing.assert_array_equal(
            nchw_dgrad_reference(p, dY, W), _dgrad_ref(dY, W, p)
        )


def test_cyxk_model_is_the_harness_repack():
    """_cyxk is repack_weights_cyxk (the buffer the dgrad candidates take)."""
    from kernels.common.conv_direct_nchw_dgrad import repack_weights_cyxk

    for p, k_align in _MODEL_CASES:
        W = np.arange(p.total_k * p.cpg * p.KH * p.KW, dtype=np.float64)
        W = W.reshape(p.total_k, p.cpg, p.KH, p.KW)
        flat, _ = _cyxk(W, p, k_align)
        r = repack_weights_cyxk(W, k_align, groups=p.groups)
        np.testing.assert_array_equal(np.ascontiguousarray(r).reshape(-1), flat)


# ---------------------------------------------------------------------------
# routing, kernargs, plan
# ---------------------------------------------------------------------------


def test_spec_is_the_forward_on_the_transpose():
    p = _p(4, 64, 128, 14, 16, KH=1, KW=7, P=0, PW=3)
    spec = make_direct_spec(_V, p, dict(lds_pad=8))
    assert isinstance(spec, DirectNchwFwdSpec) and spec.w_flip
    t = spec.problem
    assert t == dgrad_4c_transposed_problem(p)
    assert (t.cpg, t.kpg, t.H, t.W) == (p.kpg, p.cpg, p.Ho, p.Wo)
    assert (t.PAD, t.PAD_W) == (p.KH - 1 - p.PAD, p.KW - 1 - p.PAD_W)
    assert (t.Ho, t.Wo) == (p.H, p.W)
    assert validate_direct_spec(_V, spec, _ARCH) == (True, "ok")
    name = spec.kernel_name()
    assert name.startswith("conv_direct_nchw_dgrad_fprop_") and "_wf" in name
    assert direct_dgrad_kernarg_direction(_V) == "fwd"
    assert _V in PER_AXIS_PAD_VARIANTS and variant_layout(_V) == "NCHW"
    # the forward family itself is unchanged: no flip, no "wf"
    f = make_direct_spec(DIRECT_NCHW_FWD, t, dict(lds_pad=8))
    assert not f.w_flip and "_wf" not in f.kernel_name()
    # ... and refuses a flip; the dgrad through the forward sets its own.
    with pytest.raises(ValueError, match="a plain forward does not flip"):
        make_direct_spec(DIRECT_NCHW_FWD, t, dict(w_flip=True))
    with pytest.raises(ValueError, match="sets w_flip itself"):
        make_direct_spec(_V, p, dict(w_flip=True))


@pytest.mark.parametrize(
    "p, knobs, why",
    [
        (_p(2, 64, 64, 16, 16, s=2), {}, "w_flip"),  # stride 2
        (_p(2, 64, 64, 16, 16, P=2, dil=2), {}, "w_flip"),  # dilated
        (_p(2, 64, 64, 16, 16, g=64), {}, "groups"),  # depthwise
        (_p(2, 64, 64, 16, 16, g=8), {}, "groups"),  # grouped needs the grouped knob
        (_p(2, 64, 64, 12, 12, P=3), {}, "w_flip"),  # PAD > KH-1
        (_p(2, 64, 64, 1, 16, KH=1, KW=3, P=0, PW=3), {}, "w_flip"),  # PAD_W > KW-1
        (_p(2, 64, 4, 16, 16), dict(smallk=True), "w_flip"),  # small-K forward
        (_p(2, 64, 64, 16, 12), {}, "W 12 must be a multiple"),  # dY width tail
    ],
)
def test_refusals(p, knobs, why):
    spec, msg = direct_spec_for_problem(_V, p, knobs, _ARCH)
    assert spec is None and why in msg, msg


def test_grouped_and_tails_take_their_knobs():
    gr = daj._NCHW_GROUPED_KNOBS[DIRECT_NCHW_FWD][(3, 3, 1, 1, 1)]
    p = _p(2, 256, 256, 16, 16, g=8)  # 32 channels per group
    ok = [k for k in gr if direct_spec_for_problem(_V, p, k, _ARCH)[0] is not None]
    assert ok and all(k.get("grouped") for k in ok)
    pt = _p(2, 64, 64, 16, 12)  # Wo 12: the w_tail forms
    wt = dict(lds_pad=8, waves_per_eu=0, pin_prefetch=True, w_tail=True)
    assert direct_spec_for_problem(_V, pt, wt, _ARCH)[0] is not None


class _Cache:
    def entry_meta(self, identity):
        return {"kernel_name": "fold"}

    def hsaco_path(self, identity):
        return "fold.hsaco"


def _ident(knobs):
    caps = daj._NCHW_DGRAD_FPROP_CAPS[0]
    _, jobs = daj._caps_jobs(_ARCH, 64, _V, "dgrad", caps, "fp16")
    for _, j in jobs:
        if j.identity.algorithm == _V and j.spec_kwargs == knobs:
            return j.identity
    raise KeyError(knobs)


def test_plan_single_split_and_chunks():
    from benchmarks.common.direct_kernel_sweep import plan_for

    rows = daj._DGRAD_FPROP_GEOMS
    knobs = list(nchw_fwd_knobs(1, rows=rows))
    plain = next(k for k in knobs if k.get("split_c", 1) == 1 and not k.get("w_tail"))
    split = next(k for k in knobs if k.get("split_c", 1) > 1 and not k.get("w_tail"))
    meta = {"kernel_name": "k"}
    p = _p(2, 256, 512, 16, 16)  # C' = 512: every split degree
    t = dgrad_4c_transposed_problem(p)
    plan, why = plan_for(_Cache(), _ident(plain), "k.hsaco", meta, p, _ARCH)
    assert plan is not None, why
    (st,) = plan.steps
    assert st.buffers == ("dy", "w", "dx")
    assert st.conv_args == ConvArgs.from_problem(t, direction="fwd")
    plan, why = plan_for(_Cache(), _ident(split), "k.hsaco", meta, p, _ARCH)
    assert plan is not None, why
    assert [s.buffers for s in plan.steps] == [
        ("dy", "w", "ws_split"),
        ("ws_split", "w", "dx"),
    ]
    assert plan.steps[0].conv_args == ConvArgs.from_problem(t, direction="fwd")
    assert plan.workspaces == {
        "ws_split": 4 * split["split_c"] * t.N * t.total_k * t.Ho * t.Wo
    }
    # past the masked-access offset: one launch per image window, transposed kernargs
    big = _p(256, 256, 256, 128, 128)  # 2 GiB of dY
    plan, why = plan_for(_Cache(), _ident(plain), "k.hsaco", meta, big, _ARCH)
    assert plan is not None and len(plan.steps) > 1, why
    tb = dgrad_4c_transposed_problem(big)
    ns = []
    for s in plan.steps:
        ns += [
            n
            for n in range(1, big.N)
            if s.conv_args
            == ConvArgs.from_problem(dataclasses.replace(tb, N=n), direction="fwd")
        ]
    assert len(ns) == len(plan.steps) and sum(ns) == big.N


# ---------------------------------------------------------------------------
# AOT rows and the emitted code
# ---------------------------------------------------------------------------


def test_aot_rows_and_count():
    """162 knobs per dtype, each validating on its probe, all forward knobs
    (the 3x3 ones: rows of the forward's own grid, no new geometry, except the
    searched w_tail rows of _DGRAD_FPROP_S12_P1 / _P0: 20 + 3, and the
    RG rows of _RG_DGRAD_FPROP: 3)."""
    caps = daj.DIRECT_NCHW_CAPABILITIES[_V]
    assert caps[0] == "dgrad"
    n = 0
    s12 = [
        dict(k)
        for rows in (daj._DGRAD_FPROP_S12_P1, daj._DGRAD_FPROP_S12_P0)
        for k in nchw_fwd_knobs(1, rows=rows)
    ]
    fwd33 = [
        dict(k)
        for k in daj._knob_grid(
            DIRECT_NCHW_FWD,
            _ARCH,
            "fp16",
            daj.DirectCaps(KH=3, PAD=1, stride=1, cpg=0, kpg=0),
        )
    ]
    rg = [dict(k) for rows in daj._RG_DGRAD_FPROP.values() for k in rows] + [
        dict(k) for k in nchw_fwd_knobs(1, rows=daj._DGRAD_FPROP_TAIL_PERSIST_GEOMS)
    ]
    for c in caps[1]:
        _, jobs = daj._caps_jobs(_ARCH, 64, _V, "dgrad", c, "fp16")
        built = [j.spec_kwargs for _, j in jobs if j.identity.algorithm == _V]
        grid = [dict(k) for k in daj._knob_grid(_V, _ARCH, "fp16", c)]
        assert built == grid, c
        if (c.KH, c.KW, c.PAD, c.PAD_W) == (3, 3, 1, 1):
            assert all(k in fwd33 or k in s12 or k in rg for k in grid)
        n += len(built)
    assert n == 162


def test_ir_flip_and_shape_invariance():
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    knobs = dict(lds_pad=8, waves_per_eu=0, pin_prefetch=True)
    irs = set()
    for p in (_p(2, 64, 128, 16, 16), _p(8, 256, 64, 32, 64)):
        spec, why = direct_spec_for_problem(_V, p, knobs, _ARCH)
        assert spec is not None, why
        irs.add(
            lower_kernel_to_llvm(
                select_direct_kernel_builder(_V, spec, _ARCH), arch=_ARCH
            )
        )
    assert len(irs) == 1
    plain = dataclasses.replace(spec, w_flip=False, name="conv_direct_nchw_dgrad_fprop")
    ir0 = lower_kernel_to_llvm(
        select_direct_kernel_builder(DIRECT_NCHW_FWD, plain, _ARCH), arch=_ARCH
    )
    ir1 = irs.pop()
    assert ir0 != ir1
    # the names aside, the flip only adds the tap reversal: a handful of lines
    strip = lambda s: [
        l for l in s.splitlines() if "conv_direct_nchw_dgrad_fprop" not in l
    ]
    a, b = strip(ir0), strip(ir1)
    assert 0 < len(b) - len(a) <= 16
