# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``WgradConvSpec.addr64``'s validate() guards: the scope the K-loop's
per-iteration i64 tile-origin decode has actually been wired for (2D, MFMA,
non-pointwise, non-group_merge, non-streamk, plain sync K-loop, and the
Ho*Wo-multiple-of-tile_k / per-image-fits-i32 preconditions the addr64
descriptors rely on -- see make_dy_descriptor_addr64/
make_x_wgrad_descriptor_addr64's docstrings), plus the ABI shape addr64
widens. Grouped conv, split-K, and two-stage are all in scope and accepted.

CPU only -- no GPU numeric coverage for wgrad addr64 exists in this repo yet
(fwd's addr64 has one in test_conv_addr64_descriptor.py; wgrad's K-loop
per-iteration decode does not have an equivalent).
"""

from __future__ import annotations

import pytest

from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from kernels.common.conv_abi import conv_arg_names, conv_args_signature
from kernels.common.conv_args import ConvArgs
from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

_FP16 = ConvDataSpec("fp16", "fp16", "fp32")
# Ho = Wo = 16 (Hi=Wi=16, Y=X=3, pH=pW=1, sH=sW=1): 16 is a multiple of
# tile_k=16, so this geometry satisfies the addr64 image-boundary precondition.
_PROBLEM = ConvProblem(N=4, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1)


def _wgrad(**kwargs):
    defaults = dict(
        tile_m=64,
        tile_n=64,
        tile_k=16,
        warp_m=2,
        warp_n=2,
        warp_tile_m=32,
        warp_tile_n=32,
        warp_tile_k=16,
    )
    defaults.update(kwargs.pop("tile_overrides", {}))
    return WgradConvSpec(problem=kwargs.pop("problem", _PROBLEM), data=_FP16, **defaults, **kwargs)


def test_addr64_plain_validates():
    _wgrad(addr64=True).validate()


def test_addr64_grouped_validates():
    p = ConvProblem(N=4, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=4)
    _wgrad(problem=p, addr64=True).validate()


def test_addr64_split_k_and_two_stage_validate():
    _wgrad(addr64=True, split_k=4).validate()
    _wgrad(addr64=True, split_k=4, two_stage=True).validate()


def test_addr64_default_is_off_and_unaffected():
    _wgrad().validate()


def test_addr64_rejects_is_3d():
    p = ConvProblem(
        N=4, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1,
        Z=3, Di=16, sD=1, pD=1, dD=1,
    )
    with pytest.raises(ValueError, match="is_3d"):
        _wgrad(problem=p, addr64=True).validate()


def test_addr64_rejects_is_pointwise():
    p = ConvProblem(N=4, Hi=16, Wi=16, C=64, K=64, Y=1, X=1, pH=0, pW=0)
    with pytest.raises(ValueError, match="is_pointwise"):
        _wgrad(problem=p, addr64=True, tile_overrides=dict(tile_k=16)).validate()


def test_addr64_rejects_group_merge():
    p = ConvProblem(N=4, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=4)
    with pytest.raises(ValueError, match="group_merge"):
        _wgrad(problem=p, addr64=True, group_merge=2).validate()


def test_addr64_rejects_streamk():
    with pytest.raises(ValueError, match="stream-K"):
        _wgrad(addr64=True, streamk="dp_sk").validate()


def test_addr64_rejects_chiplet_swizzle():
    with pytest.raises(ValueError, match="chiplet_swizzle"):
        _wgrad(addr64=True, chiplet_swizzle=True).validate()


def test_addr64_rejects_unroll_and_prefetch_and_lds_k_outer():
    with pytest.raises(ValueError, match="async_dma/unroll_k/prefetch_addr"):
        _wgrad(addr64=True, unroll_k=True).validate()
    with pytest.raises(ValueError, match="async_dma/unroll_k/prefetch_addr"):
        _wgrad(addr64=True, prefetch_addr=True).validate()
    with pytest.raises(ValueError, match="prefetch_global_regs"):
        _wgrad(addr64=True, prefetch_global_regs=True).validate()
    with pytest.raises(ValueError, match="lds_k_outer"):
        _wgrad(addr64=True, lds_k_outer=True).validate()


def test_addr64_requires_ho_wo_multiple_of_tile_k():
    # Ho = Wo = 14 (Hi=Wi=14, Y=X=3, pH=pW=1, sH=sW=1): 196 is not a multiple
    # of tile_k=16 -- a K-tile could straddle an image boundary.
    p = ConvProblem(N=4, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    with pytest.raises(ValueError, match="Ho\\*Wo"):
        _wgrad(problem=p, addr64=True).validate()


def test_addr64_rejects_oversized_image_bytes():
    # Ho=Wo=8192 is a multiple of tile_k=16 (so the Ho*Wo%tile_k precondition
    # above is satisfied), but a single image's dY footprint alone --
    # Ho*Wo*K*2 bytes at fp16 -- already exceeds i32 addressing, independent
    # of K_wg/N: the i64 tile origin only widens the "n" term, the in-image
    # hi/wi/k_out offsets stay i32.
    p = ConvProblem(N=1, Hi=8192, Wi=8192, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    with pytest.raises(ValueError, match="i32"):
        _wgrad(problem=p, addr64=True).validate()


def test_addr64_kernel_name_tags_when_set():
    name = _wgrad(addr64=True).kernel_name()
    assert "a64" in name
    assert "a64" not in _wgrad().kernel_name()


# ---------------------------------------------------------------------
# Split-K resolver overflow guard (kernels.common.conv_split_k): splitting K
# partitions which CTA computes a given K_wg index, not the absolute byte
# offset that index maps to, so no split-K degree narrows the i32 byte range
# a non-addr64 launch's CTAs must reach. resolve_conv_split_k(addr64=False)
# must fail fast on an overflowing problem instead of handing back a degree
# that still produces a corrupting kernel.
# ---------------------------------------------------------------------

from kernels.common.conv_split_k import resolve_conv_split_k

# N chosen so N*Ho*Wo*K*2 bytes (fp16) exceeds 2**31 - 1 with Ho=Wo=16, K=64.
_HUGE_N = 65537
_HUGE_PROBLEM = ConvProblem(N=_HUGE_N, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1)


def _resolve(problem=_HUGE_PROBLEM, **kwargs):
    return resolve_conv_split_k(
        "wgrad",
        problem,
        arch="gfx950",
        dtype="fp16",
        tile_m=64,
        tile_n=64,
        tile_k=16,
        block_size=256,
        **kwargs,
    )


def test_split_k_resolver_rejects_overflowing_non_addr64_wgrad():
    with pytest.raises(ValueError, match="addr64"):
        _resolve()


def test_split_k_resolver_allows_overflowing_addr64_wgrad():
    # No ValueError: addr64's i64 addressing makes the problem safe to split
    # at any degree, so the guard does not apply.
    _resolve(addr64=True)


def test_split_k_resolver_unaffected_for_small_problems():
    small = ConvProblem(N=4, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    _resolve(small)  # does not raise, addr64 default False


def test_split_k_resolver_checks_the_operand_dtype_not_only_the_output_dtype():
    # At N=40000 (Ho=Wo=16, K=64): dY/X bytes at fp32 (4 bytes/elem) exceed
    # i32, but at fp16 (2 bytes/elem, the output dtype here) they do not.
    # Passing dtype_a/dtype_b="fp32" must catch the real operand size instead
    # of silently passing on the (here, too-small) output-dtype fallback.
    mixed = ConvProblem(N=40000, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    with pytest.raises(ValueError, match="addr64"):
        _resolve(mixed, dtype_a="fp32", dtype_b="fp32")
    # The fallback (no dtype_a/dtype_b) sizes dY/X as the output dtype
    # (fp16) and so does not catch this particular mismatch -- callers with
    # a mixed-precision spec must pass dtype_a/dtype_b explicitly.
    _resolve(mixed)


# ---------------------------------------------------------------------
# ConvArgs.to_launch_values: an AOT addr64 kernel is built once against a
# synthetic probe problem (Ho=Wo=16, a multiple of every catalog tile_k),
# so WgradConvSpec.validate() passing at build time says nothing about
# whether the *real* launch problem satisfies the same preconditions.
# ---------------------------------------------------------------------


def test_addr64_launch_rejects_misaligned_real_problem():
    real = ConvProblem(N=4, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    args = ConvArgs.from_problem(real, direction="wgrad", tile_m=64, tile_n=64, tile_k=16)
    with pytest.raises(ValueError, match=r"Ho\*Wo"):
        args.to_launch_values(1, 2, 3, 4, 5, 6, addr64=True)


def test_addr64_launch_rejects_oversized_image_bytes():
    huge = ConvProblem(N=1, Hi=8192, Wi=8192, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    args = ConvArgs.from_problem(huge, direction="wgrad", tile_m=64, tile_n=64, tile_k=16)
    dy_bytes = huge.N * huge.Ho * huge.Wo * huge.K * 2  # fp16
    x_bytes = huge.N * huge.Hi * huge.Wi * huge.C * 2
    with pytest.raises(ValueError, match="i32"):
        args.to_launch_values(1, 2, 3, dy_bytes, x_bytes, 1000, addr64=True)


def test_addr64_launch_allows_the_aligned_in_range_problem():
    ok = ConvProblem(N=4, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    args = ConvArgs.from_problem(ok, direction="wgrad", tile_m=64, tile_n=64, tile_k=16)
    args.to_launch_values(1, 2, 3, 4, 5, 6, addr64=True)


def test_plain_launch_rejects_an_i32_kernarg_out_of_range():
    # A non-addr64 kernel's A/B/D byte sizes are i32 kernargs; past the i32
    # range they wrap silently on the GPU instead of failing host-side.
    p = ConvProblem(N=4, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    args = ConvArgs.from_problem(p, direction="wgrad", tile_m=64, tile_n=64, tile_k=16)
    with pytest.raises(ValueError, match="i32"):
        args.to_launch_values(1, 2, 3, (1 << 31), 10, 10)


# ---------------------------------------------------------------------
# CPU lowering: no GPU required, but a kernel must actually *build* (not
# just validate()) with the i64 ABI terms it claims, for the plain and the
# split-K atomic reduction.
# ---------------------------------------------------------------------


def test_addr64_builds_plain_and_split_k_kernels_with_i64_abi():
    from rocke.core.ir import I64

    from kernels.common.conv_implicit_gemm_wgrad import build_implicit_gemm_conv_wgrad

    expected = [n for n, _ in conv_arg_names(direction="wgrad", addr64=True)]
    for split_k in (1, 4):
        kernel = build_implicit_gemm_conv_wgrad(
            _wgrad(addr64=True, split_k=split_k), arch="gfx950"
        )
        assert [p.name for p in kernel.params] == expected
        by_name = {p.name: p for p in kernel.params}
        assert by_name["dY_bytes"].type is I64
        assert by_name["X_bytes"].type is I64
        assert by_name["p_dY_stride_n"].type is I64
        assert by_name["dW_bytes"].type is not I64
        assert by_name["p_dW_stride_k"].type is not I64


# ---------------------------------------------------------------------
# ABI shape (kernels.common.conv_abi): moved here from test_conv_abi.py so
# the wgrad addr64 ABI guard runs in the same CI lane as the rest of this
# file's coverage (test_conv_abi.py itself has no CI lane).
# ---------------------------------------------------------------------


def test_wgrad_addr64_abi_rejects_3d_and_dgrad():
    with pytest.raises(ValueError, match="is_3d"):
        conv_arg_names(direction="wgrad", addr64=True, is_3d=True)
    with pytest.raises(ValueError, match="fwd/wgrad-only"):
        conv_arg_names(direction="dgrad", addr64=True)


def test_wgrad_addr64_signature_matches_arg_names():
    sig = conv_args_signature("fp16", direction="wgrad", addr64=True)
    assert [a["name"] for a in sig] == [
        n for n, _ in conv_arg_names(direction="wgrad", addr64=True)
    ]
    by_name = {a["name"]: a for a in sig}
    assert by_name["dY_bytes"]["type"] == "i64"
    assert by_name["dY_bytes"]["size_bytes"] == 8
    assert by_name["X_bytes"]["type"] == "i64"
    assert by_name["p_dY_stride_n"]["type"] == "i64"
    assert by_name["p_dY_stride_ho"]["type"] == "i32"
    # dW stays i32: bounded by the filter, never by K_wg.
    assert by_name["dW_bytes"]["type"] == "i32"
    assert by_name["p_dW_stride_k"]["type"] == "i32"
    # k_ magic pair dropped under addr64 (exact i64 division instead);
    # n_ is unaffected (bounded by the filter, same as fwd's k_).
    names = [n for n, _ in conv_arg_names(direction="wgrad", addr64=True)]
    assert not any(n.startswith("p_magic_k_") for n in names)
    assert any(n.startswith("p_magic_n_") for n in names)


def test_wgrad_addr64_grouped_and_split_k_allowed_at_abi_level():
    # The ABI accepts grouped/split-K/two-stage wgrad addr64 -- group/split-K
    # args (p_groups/p_cpg/p_kpg, ks/ks_count) are direction-shared and
    # unaffected by addr64. WgradConvSpec.validate() accepts all three too
    # (see test_addr64_grouped_validates / test_addr64_split_k_and_two_stage_validate
    # above) -- it is only direct conv wgrad and the split-K resolver's own
    # overflow floor that addr64 does not reach yet (see
    # WgradConvSpec.addr64's docstring).
    plain = conv_arg_names(direction="wgrad", addr64=True)
    two_stage = conv_arg_names(direction="wgrad", addr64=True, two_stage=True)
    assert "ws_ptr" in [n for n, _ in two_stage]
    assert "ws_ptr" not in [n for n, _ in plain]
    assert {n for n, _ in plain} <= {n for n, _ in two_stage}


# ---------------------------------------------------------------------
# C++ engine: rocke_implicit_gemm_conv_wgrad_spec_t has no addr64 field yet
# (platform/AGENTS.md's byte-identity rule is not satisfied for this flag --
# see WgradConvSpec.addr64's docstring). conv_wgrad_build_spec must refuse a
# truthy addr64 instead of silently dropping it and building the plain i32
# kernel. Skipped when the optional C++ binding is not importable.
# ---------------------------------------------------------------------


def _engine_dict(spec):
    import dataclasses

    d = {
        f.name: getattr(spec, f.name)
        for f in dataclasses.fields(spec)
        if f.name not in ("problem", "data", "acc_epilogue", "lds_layout")
    }
    d = {k: v for k, v in d.items() if v is not None}
    d["problem"] = {
        k: v for k, v in dataclasses.asdict(spec.problem).items() if v is not None
    }
    d["dtype_a"] = spec.data.dtype_a
    d["dtype_b"] = spec.data.dtype_b
    d["dtype_d"] = spec.data.dtype_d
    return d


def test_cpp_engine_refuses_addr64_instead_of_silently_building_plain():
    from rocke.core import BackendError, import_engine

    from kernels.conv.engine_bridge import ENGINE_MODULE

    try:
        eng = import_engine(ENGINE_MODULE)
    except BackendError as e:
        pytest.skip(f"C++ engine not importable: {e}")

    spec = _wgrad(addr64=True)
    with pytest.raises((ValueError, RuntimeError), match="addr64"):
        eng.conv_wgrad_lower_llvm(_engine_dict(spec), "gfx950")


# ---------------------------------------------------------------------
# builders.common.conv_reference.wgrad_ramp_{reference,operands}: the closed
# form must agree with a direct brute-force reduction over the same (dY, X)
# operands, and the operands must come back in the (dY, X) order the wgrad
# ABI binds to (A, B) -- a swap here previously made --verify-ramp launch
# every cached wgrad kernel with dY and X in the wrong kernarg slots.
# ---------------------------------------------------------------------


def test_wgrad_ramp_reference_matches_brute_force():
    torch = pytest.importorskip("torch")

    from builders.common.conv_reference import wgrad_ramp_operands, wgrad_ramp_reference

    p = ConvProblem(N=3, Hi=5, Wi=5, C=2, K=2, Y=3, X=3, pH=1, pW=1)
    dY, X = wgrad_ramp_operands(p, period=17)
    assert dY.shape == (p.N, p.Ho, p.Wo, p.K)
    assert X.shape == (p.N, p.Hi, p.Wi, p.C)

    expected = wgrad_ramp_reference(p, period=17)
    for y in range(p.Y):
        for x in range(p.X):
            total = 0.0
            for n in range(p.N):
                for ho in range(p.Ho):
                    hi = ho * p.sH - p.pH + y * p.dH
                    if not (0 <= hi < p.Hi):
                        continue
                    for wo in range(p.Wo):
                        wi = wo * p.sW - p.pW + x * p.dW
                        if not (0 <= wi < p.Wi):
                            continue
                        total += dY[n, ho, wo, 0].item() * X[n, hi, wi, 0].item()
            assert total == pytest.approx(expected[y][x], abs=1e-4), (y, x)


def test_wgrad_ramp_reference_sees_an_in_image_origin_slip():
    # dY[ho, wo] varies with position (not just a constant), so a reference
    # computed against a shifted (ho, wo) origin disagrees with the correct
    # one -- the whole point of N5's fix (a position-invariant dY could never
    # tell a wrong ho0/wo0 tile-origin decode from a right one).
    torch = pytest.importorskip("torch")

    from builders.common.conv_reference import wgrad_ramp_operands

    p = ConvProblem(N=2, Hi=6, Wi=6, C=1, K=1, Y=1, X=1, pH=0, pW=0)
    dY, _X = wgrad_ramp_operands(p, period=17)
    shifted = torch.roll(dY, shifts=1, dims=1)
    assert not torch.equal(dY, shifted)
