# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side gates of the NCHW-output (``out_nchw``, tagged ``onchw<v>``)
implicit-GEMM fwd / dgrad kernels.

No GPU and no comgr: what ``identity_supports_problem`` admits on the problem
rocKE's callers launch (the width-folded one), and that it agrees with the
hipDNN host's rule on the unfolded problem (ConvDgradAotNative.cpp).
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from kernels.common._conv_implicit_gemm_common import ConvProblem
from kernels.common.conv_implicit_gemm_dgrad import fold_width
from kernels.conv.kernel_identity import KernelIdentity, identity_supports_problem

_DGRAD = (
    "dgrad-implicit_gemm-bf16-2d-t128x128x64-w1x4-a32x32x16-v8x8x8-compv3-"
    "cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24"
)
_PATCH = (
    "dgrad-implicit_gemm-fp16-2d-t128x128x64-w2x2-a16x16x32-v8x8x8-mem-"
    "cshuffle-chip-kouter-patch-dtl-msg1024-wave64-gfx950-llvm24"
)


def _ident(label: str, v: int) -> KernelIdentity:
    return replace(KernelIdentity.from_label(label), out_nchw=v)


def _admits(ident: KernelIdentity, problem) -> tuple[bool, str]:
    return identity_supports_problem(ident, problem, ident.llvm_flavor)


def _host_admits_dgrad(ident: KernelIdentity, p: ConvProblem) -> bool:
    """The hipDNN host's gate (ConvDgradAotNative.cpp) on the unfolded problem."""
    v = ident.out_nchw
    if ident.patch:
        return (
            v >= 2
            and 8 % v == 0
            and p.groups == 1
            and p.pH == p.pW == 0
            and p.dH == p.dW == 1
            and p.X == v == p.sW
            and p.Y == p.sH
            and p.Ho * p.sH == p.Hi
            and p.Wo * v == p.Wi
            and p.Wo % (8 // v) == 0
        )
    return p.sH == p.sW == 1 and (p.Hi * p.Wi) % v == 0


def test_fold_records_its_factor():
    p = ConvProblem(N=2, Hi=16, Wi=32, C=64, K=64, Y=1, X=2, sW=2)
    q = fold_width(p)
    assert (q.C, q.Wi, q.X, q.sW, q.width_fold_factor) == (128, 16, 1, 1, 2)
    # Not part of equality or the repr: the folded convolution is a shape.
    assert q == replace(q, width_fold_factor=1)
    assert "width_fold_factor" not in repr(q)
    assert fold_width(q) is q
    with pytest.raises(ValueError):
        replace(p, width_fold_factor=0)


def test_non_patch_dgrad_refuses_a_folded_problem():
    """The review's case: a stride-2 1x2 dgrad folds into a stride-1 problem
    whose NCHW dX is another tensor; the kernel must not be offered for it."""
    ident = _ident(_DGRAD, 8)
    p = ConvProblem(N=2, Hi=16, Wi=32, C=64, K=64, Y=1, X=2, sH=1, sW=2)
    assert not _host_admits_dgrad(ident, p)
    ok, why = _admits(ident, p)
    assert not ok and "stride 1 only" in why, why
    folded = fold_width(p)
    assert (folded.C, folded.Wi, folded.X, folded.sW) == (128, 16, 1, 1)
    ok, why = _admits(ident, folded)
    assert not ok and "width_fold_factor=2" in why, why
    # The same shape as a genuine stride-1 problem is served.
    ok, why = _admits(ident, replace(folded, width_fold_factor=1))
    assert ok, why


def test_patch_dgrad_is_admitted_on_the_folded_problem():
    """The review's other case: a patch twin launches on the fold by X, which
    is what every rocKE caller passes; the unfolded problem is the host's."""
    ident = _ident(_PATCH, 2)
    p = ConvProblem(N=2, Hi=32, Wi=64, C=64, K=128, Y=2, X=2, sH=2, sW=2)
    assert _host_admits_dgrad(ident, p)
    folded = fold_width(p)
    assert folded.width_fold_factor == 2
    ok, why = _admits(ident, folded)
    assert ok, why
    # Unfolded it is not the problem the kernel launches on.
    ok, why = _admits(ident, p)
    assert not ok and "folded by out_nchw=2" in why, why


@pytest.mark.parametrize(
    "shape",
    [
        dict(N=2, Hi=32, Wi=64, C=64, K=128, Y=2, X=2, sH=2, sW=2),
        dict(N=1, Hi=33, Wi=64, C=64, K=128, Y=2, X=2, sH=2, sW=2),  # H residue
        dict(N=1, Hi=32, Wi=66, C=64, K=128, Y=2, X=2, sH=2, sW=2),  # W residue
        dict(N=1, Hi=32, Wi=12, C=64, K=128, Y=2, X=2, sH=2, sW=2),  # Wo % 4
        dict(N=1, Hi=32, Wi=64, C=64, K=128, Y=4, X=2, sH=4, sW=2),
        dict(N=1, Hi=32, Wi=64, C=64, K=128, Y=2, X=4, sH=2, sW=4),  # X != 2
        dict(N=1, Hi=32, Wi=64, C=64, K=128, Y=2, X=2, sH=1, sW=2),  # Y != sH
        dict(N=1, Hi=16, Wi=32, C=64, K=64, Y=1, X=1),
        dict(N=1, Hi=16, Wi=32, C=64, K=64, Y=3, X=3, pH=1, pW=1),
        dict(N=2, Hi=16, Wi=32, C=64, K=64, Y=1, X=2, sW=2),
        dict(N=1, Hi=15, Wi=15, C=64, K=64, Y=3, X=3, pH=1, pW=1),
    ],
)
@pytest.mark.parametrize("label,v", [(_PATCH, 2), (_DGRAD, 8), (_DGRAD, 1)])
def test_dgrad_agrees_with_the_host(shape, label, v):
    """On the problem rocKE launches (fold_width), the predicate's out_nchw
    verdict is the host's on the unfolded problem."""
    ident = _ident(label, v)
    p = ConvProblem(**shape)
    host = _host_admits_dgrad(ident, p)
    ok, why = _admits(ident, fold_width(p))
    if host:
        assert ok, why
    elif not ok:
        return
    else:
        # Refused by a rule other than the out_nchw one is fine; admitted
        # where the host refuses is not.
        pytest.fail(f"admitted where the host refuses: {p}")


def test_forward_y_is_the_same_folded_or_not():
    fwd = (
        "fwd-implicit_gemm-fp16-2d-t64x64x64-w2x2-a32x32x16-v8x8x8-mem-"
        "cshuffle-grp-wave64-gfx950-llvm24"
    )
    ident = _ident(fwd, 8)
    p = ConvProblem(N=2, Hi=16, Wi=32, C=64, K=64, Y=1, X=2, sW=2)
    assert _admits(ident, p)[0]
    assert _admits(ident, fold_width(p))[0]


def test_the_nhwc_benchmark_drops_the_twins():
    """The cache benchmark times NHWC tensors only: a twin is neither timed nor
    ranked there (it would store another layout, and a patch twin read a KCYX
    filter as KYXC)."""
    from benchmarks.common.benchmark_implicit_gemm_conv import _nhwc_candidates

    base = KernelIdentity.from_label(
        "fwd-implicit_gemm-fp16-2d-t64x64x64-w2x2-a32x32x16-v8x8x8-mem-"
        "cshuffle-grp-wave64-gfx950-llvm24"
    )
    candidates = [(base, None, None), (replace(base, out_nchw=8), None, None)]
    assert _nhwc_candidates(iter(candidates)) == candidates[:1]


def test_the_dgrad_nchw_benchmark_drops_the_twins(monkeypatch):
    """benchmark_dgrad_nchw_native_vs_transpose's NHWC arm times NHWC tensors
    against an NHWC reference: a twin (which stores dX NCHW) is not built
    there."""
    from types import SimpleNamespace

    import kernels.conv.aot_jobs as aj
    import kernels.conv.kernel_identity as ki
    from benchmarks.common import benchmark_dgrad_nchw_native_vs_transpose as bench

    base = KernelIdentity.from_label(_DGRAD)
    jobs = [
        SimpleNamespace(
            identity=ident, spec_kwargs=dict(vector_size_a=8, vector_size_b=8), caps={}
        )
        for ident in (base, replace(base, out_nchw=4))
    ]
    monkeypatch.setattr(aj, "_direction_jobs", lambda *a, **k: iter(jobs))
    monkeypatch.setattr(ki, "identity_supports_problem", lambda *a, **k: (True, ""))
    monkeypatch.setattr(aj, "_aot_excluded", lambda *a, **k: False)
    monkeypatch.setattr(aj, "_spec_is_valid", lambda *a, **k: True)
    assert bench._nhwc_jobs([bench.Shape(2, 32, 32, 64, 64, 1)]) == jobs[:1]


def _fwd_spec(**kw):
    """Parity config 110 of conv_implicit_gemm_emit.py: fp16 out_nchw=8."""
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec
    from kernels.common.conv_implicit_gemm import ImplicitGemmConvSpec

    base = dict(
        problem=ConvProblem(N=2, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1),
        data=ConvDataSpec("fp16", "fp16", "fp16"),
        tile_m=64,
        tile_n=64,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=32,
        pipeline="mem",
        epilogue="cshuffle",
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        out_nchw=8,
    )
    base.update(kw)
    return ImplicitGemmConvSpec(**base)


def _patch_dgrad_spec(**kw):
    """A patch dgrad twin's probe: 2x2 stride 2, out_nchw = X = 2."""
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec
    from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec

    base = dict(
        problem=ConvProblem(N=1, Hi=16, Wi=16, C=64, K=64, Y=2, X=2, sH=2, sW=2),
        data=ConvDataSpec("fp16", "fp16", "fp16"),
        tile_m=64,
        tile_n=128,
        tile_k=64,
        warp_m=4,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=32,
        pipeline="compv4",
        epilogue="cshuffle",
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        lds_k_outer=True,
        uniform_k_decode=True,
        patch=True,
        out_nchw=2,
    )
    base.update(kw)
    return DgradConvSpec(**base)


def test_forward_refuses_a_3d_problem():
    from kernels.common.conv_implicit_gemm import is_valid_spec

    assert is_valid_spec(_fwd_spec(), "gfx950") == (True, "ok")
    p3 = ConvProblem(
        N=2, Di=4, Hi=16, Wi=16, C=64, K=64, Z=3, Y=3, X=3,
        sD=1, pD=1, dD=1, pH=1, pW=1,
    )  # fmt: skip
    assert is_valid_spec(_fwd_spec(problem=p3), "gfx950") == (
        False,
        "out_nchw: 2-D only",
    )


def test_patch_dgrad_takes_the_filter_width():
    from kernels.common.conv_implicit_gemm_dgrad import is_valid_dgrad_spec

    spec = _patch_dgrad_spec()
    assert is_valid_dgrad_spec(spec, "gfx950") == (True, "ok")
    four = replace(spec, problem=replace(spec.problem, Y=4, X=4, sH=4, sW=4))
    assert is_valid_dgrad_spec(four, "gfx950") == (
        False,
        "patch out_nchw is the filter width: X=4, out_nchw=2",
    )


@pytest.mark.parametrize("bad", [True, 2.0, "8"])
def test_out_nchw_is_an_int(bad):
    """out_nchw names the kernel (onchw<v>): True would build onchw1 as
    onchwTrue."""
    with pytest.raises(TypeError, match="out_nchw must be an int"):
        _fwd_spec(out_nchw=bad)
    with pytest.raises(TypeError, match="out_nchw must be an int"):
        _patch_dgrad_spec(out_nchw=bad)


def test_the_cpp_engine_refuses_like_python():
    from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

    from kernels.conv.engine_bridge import conv_implicit_gemm_spec_to_dict

    eng = import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
    p3 = ConvProblem(
        N=2, Di=4, Hi=16, Wi=16, C=64, K=64, Z=3, Y=3, X=3,
        sD=1, pD=1, dD=1, pH=1, pW=1,
    )  # fmt: skip
    with pytest.raises(RuntimeError, match="out_nchw: 2-D only"):
        eng.conv_implicit_gemm_lower_llvm(
            conv_implicit_gemm_spec_to_dict(_fwd_spec(problem=p3)), "gfx950"
        )
    d = conv_implicit_gemm_spec_to_dict(_fwd_spec())
    d["out_nchw"] = True
    with pytest.raises(TypeError, match="out_nchw must be an int"):
        eng.conv_implicit_gemm_lower_llvm(d, "gfx950")


_PATCH_UKD = (
    "dgrad-implicit_gemm-fp16-2d-t128x256x64-w1x4-a16x16x32-v8x8x8-compv4-"
    "cshuffle-kpad16-kouter-ukd-patch-msg1024-wave64-gfx950-llvm24"
)
_FWD = (
    "fwd-implicit_gemm-fp16-2d-t64x64x64-w2x2-a32x32x16-v8x8x8-mem-"
    "cshuffle-grp-wave64-gfx950-llvm24"
)


@pytest.mark.parametrize(
    "label,v,problem,refusal",
    [
        # fwd: Y runs along K, which vector_size_c (8) would have to divide.
        (
            _FWD,
            8,
            ConvProblem(N=1, Hi=16, Wi=16, C=64, K=60, Y=3, X=3, pH=1, pW=1),
            "kpg=60 not divisible by vector_size_c=8",
        ),
        # patch dgrad: dX's channel run of one filter row (2 * C = 12).
        (
            _PATCH_UKD,
            2,
            fold_width(
                ConvProblem(N=1, Hi=32, Wi=64, C=6, K=128, Y=2, X=2, sH=2, sW=2)
            ),
            "dX run=12 not divisible by vector_size_c=8",
        ),
    ],
)
def test_the_store_width_is_out_nchw_not_vector_size_c(label, v, problem, refusal):
    """A twin stores out_nchw GEMM-M elements along (h, w): vector_size_c caps
    the N-major store it does not issue, so it does not bound the twin."""
    ident = _ident(label, v)
    assert _admits(replace(ident, out_nchw=0), problem) == (False, refusal)
    ok, why = _admits(ident, problem)
    assert ok, why
