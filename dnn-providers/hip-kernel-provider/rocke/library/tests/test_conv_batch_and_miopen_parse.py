# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side conv helpers that decide *which* problem runs, and how it is cut.

* ``parse_miopen_cmd`` / ``parse_miopen_cmd_direct`` -- the MIOpenDriver
  keyword is the first non-flag token. A flag value (the ``conv`` of
  ``-m conv``) must never be taken for it: the flags before it would be
  dropped, and the problem silently replaced by defaults.
* ``_batch_chunks`` -- the batch slices one AOT launch each covers, so no
  operand exceeds the kernels' i32 byte addressing.
* ``_batch_slices`` -- the batch slices the float64 references run, so no
  slice's activation exceeds a byte cap (checked here with fp32 elements and
  a 2^31-byte cap).
* ``_pool_size`` -- how many compile workers a sweep starts: an explicit
  ``--jobs`` as given; ``--jobs 0`` one per CPU, but never so many that a
  worker's start-up outweighs its share of the kernels.

CPU only; no kernel is built or launched.
"""

from __future__ import annotations

import os

import pytest

from kernels.common.conv_implicit_gemm import ConvProblem

_INT32_MAX = 2**31 - 1

# fwd-style command with every geometry flag *before* ``-m conv``.
_FLAGS = (
    "-n 8 -c 64 -H 56 -W 28 -k 64 -y 3 -x 3 -p 1 -q 1 -u 1 -v 1 "
    "-l 1 -j 1 -m conv -g {g} -F {f} -t 1 -in_layout NHWC"
)


# ---------------------------------------------------------------------------
# parse_miopen_cmd (implicit GEMM)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kw, dtype",
    [
        ("conv", "fp32"),
        ("convfp32", "fp32"),
        ("convfp16", "fp16"),
        ("convbfp16", "bf16"),
    ],
)
def test_implicit_parse_keeps_flags_before_mode(kw, dtype):
    from benchmarks.common.benchmark_implicit_gemm_conv import parse_miopen_cmd

    problem, got_dtype, forw = parse_miopen_cmd(
        f"./bin/MIOpenDriver {kw} " + _FLAGS.format(g=1, f=2)
    )
    assert got_dtype == dtype
    assert forw == 2
    # Taking the "conv" of "-m conv" for the keyword parses only what follows
    # it, and every field below falls back to its default of 1.
    assert (problem.N, problem.C, problem.K) == (8, 64, 64)
    assert (problem.Hi, problem.Wi, problem.Y, problem.X) == (56, 28, 3, 3)
    assert (problem.pH, problem.pW) == (1, 1)


def test_implicit_parse_rejects_mode_value_as_keyword():
    from benchmarks.common.benchmark_implicit_gemm_conv import parse_miopen_cmd

    with pytest.raises(ValueError, match="No MIOpenDriver keyword"):
        parse_miopen_cmd("./bin/MIOpenDriver " + _FLAGS.format(g=1, f=1))


# ---------------------------------------------------------------------------
# parse_miopen_cmd_direct
# ---------------------------------------------------------------------------


def test_direct_parse_keeps_flags_before_mode():
    from benchmarks.common.benchmark_direct_conv import parse_miopen_cmd_direct

    problem, dtype, forw = parse_miopen_cmd_direct(
        "MIOpenDriver convbfp16 " + _FLAGS.format(g=64, f=1)
    )
    assert (dtype, forw) == ("bf16", 1)
    assert (problem.N, problem.H, problem.W) == (8, 56, 28)
    assert (problem.groups, problem.cpg, problem.kpg) == (64, 1, 1)
    assert (problem.KH, problem.KW, problem.PAD, problem.stride) == (3, 3, 1, 1)


def test_direct_explicit_directions_override_a_zero_forw():
    """``--run-from-cache --directions wgrad`` with ``-F 0`` still lists the
    case (under the requested direction); without the override it has none."""
    from benchmarks.common.benchmark_direct_conv import (
        _case_direction,
        parse_miopen_cmd_direct,
    )

    cmd = "MIOpenDriver convfp16 " + _FLAGS.format(g=64, f=0)
    _, _, forw = parse_miopen_cmd_direct(cmd, ("wgrad",))
    assert forw == 0
    assert _case_direction(forw, None) is None
    assert _case_direction(forw, ()) is None
    assert _case_direction(forw, ("wgrad", "fwd")) == "wgrad"
    assert _case_direction(1, None) == "fwd"


def test_direct_run_directions_helper():
    """One rule for the run directions: the requested ones, else the -F one,
    else none (the dilation check and both main() branches read it)."""
    from benchmarks.common.benchmark_direct_conv import _run_directions

    assert _run_directions(0, None) == ()
    assert _run_directions(0, ()) == ()
    assert _run_directions(0, ("wgrad",)) == ("wgrad",)
    assert _run_directions(1, ("wgrad", "fwd")) == ("wgrad", "fwd")
    assert _run_directions(1, None) == ("fwd",)
    assert _run_directions(2, None) == ("dgrad",)
    assert _run_directions(4, []) == ("wgrad",)


@pytest.mark.parametrize("kw", ["conv", "convfp32"])
def test_direct_parse_reads_fp32_from_its_own_keyword(kw):
    from benchmarks.common.benchmark_direct_conv import parse_miopen_cmd_direct

    # The fp32 driver keywords give fp32 problems, and TF32 under -M 0 (the
    # direct kernels take fp32 storage).
    cmd = f"MIOpenDriver {kw} " + _FLAGS.format(g=64, f=1)
    assert parse_miopen_cmd_direct(cmd)[1] == "fp32"
    assert parse_miopen_cmd_direct(cmd + " -M 0")[1] == "tf32"


def test_direct_parse_takes_dtype_from_keyword_not_mode_value():
    from benchmarks.common.benchmark_direct_conv import parse_miopen_cmd_direct

    # "-m conv" is a flag value, not the fp32 driver keyword.
    cmd = "MIOpenDriver convfp16 " + _FLAGS.format(g=64, f=1)
    assert parse_miopen_cmd_direct(cmd)[1] == "fp16"
    assert parse_miopen_cmd_direct(cmd + " -M 0")[1] == "fp16"


def test_direct_parse_rejects_mode_value_as_keyword():
    from benchmarks.common.benchmark_direct_conv import parse_miopen_cmd_direct

    with pytest.raises(ValueError, match="No MIOpenDriver keyword"):
        parse_miopen_cmd_direct("MIOpenDriver " + _FLAGS.format(g=64, f=1))


@pytest.mark.parametrize(
    "geom, what",
    [("-u 2 -v 1 -p 1 -q 1", "stride"), ("-u 1 -v 1 -p 1 -q 0", "padding")],
)
def test_direct_parse_rejects_per_axis_stride_or_padding(geom, what):
    from benchmarks.common.benchmark_direct_conv import parse_miopen_cmd_direct

    # Grouped, not depthwise: the native-NCHW depthwise forward takes a column
    # padding of its own (test_conv_direct_nchw_dw_fwd).
    with pytest.raises(ValueError, match=f"one {what} for both axes"):
        parse_miopen_cmd_direct(
            "MIOpenDriver convfp16 -n 2 -c 64 -H 16 -W 16 -k 64 -y 3 -x 3 "
            f"{geom} -g 16 -F 1"
        )


# A 1x31 depthwise conv with "same" column padding (the Conformer conv module).
_DW_1X31 = (
    "MIOpenDriver convbfp16 -n 2 -c 64 -H 6 -W 80 -k 64 -y 1 -x 31 "
    "-p 0 -q 15 -u {u} -v {u} -g 64 -F {f}"
)


# -F 6 (dgrad + wgrad) runs wgrad, as -F 4 does.
@pytest.mark.parametrize("forw", [4, 6])
def test_direct_parse_takes_column_padding_for_depthwise_wgrad(forw):
    """A stride-1 depthwise wgrad keeps its column padding (the Toeplitz WMMA
    kernel computes it)."""
    from benchmarks.common.benchmark_direct_conv import parse_miopen_cmd_direct

    problem, dtype, forw = parse_miopen_cmd_direct(_DW_1X31.format(u=1, f=forw))
    assert dtype == "bf16"
    assert (problem.KH, problem.KW, problem.PAD, problem.stride) == (1, 31, 0, 1)
    assert (problem.pad_w, problem.PAD_W) == (15, 15)


def test_direct_parse_takes_column_padding_for_strided_depthwise_wgrad():
    """A strided depthwise wgrad keeps its column padding (the native-NCHW
    depthwise wgrad takes any stride); a strided grouped one does not."""
    from benchmarks.common.benchmark_direct_conv import parse_miopen_cmd_direct

    problem, _, _ = parse_miopen_cmd_direct(_DW_1X31.format(u=2, f=4))
    assert (problem.stride, problem.pad_w) == (2, 15)
    with pytest.raises(ValueError, match="one padding for both axes"):
        parse_miopen_cmd_direct(_DW_1X31.format(u=2, f=4).replace("-g 64", "-g 16"))


# Dense, dilated, stride 2, a column padding of its own: the forward takes it
# (the flattened-pixel MFMA forward), the wgrad does not.
_DILATED_S2 = (
    "MIOpenDriver convfp16 -n 2 -c 64 -H 20 -W 20 -k 64 -y 3 -x 3 "
    "-p 2 -q 1 -u 2 -v 2 -l 2 -j 2 -g 1 -F {f}"
)


def test_direct_parse_padding_gate_follows_requested_directions():
    """--run-from-cache --directions overrides -F, so the per-axis padding
    gate checks the directions that will run, not the -F one."""
    from benchmarks.common.benchmark_direct_conv import parse_miopen_cmd_direct

    # -F 1 (fwd) keeps the column padding ...
    assert parse_miopen_cmd_direct(_DILATED_S2.format(f=1))[0].pad_w == 1
    # ... a wgrad run of the same command refuses it,
    with pytest.raises(ValueError, match="one padding for both axes"):
        parse_miopen_cmd_direct(_DILATED_S2.format(f=1), ("wgrad",))
    # and a -F 4 command refuses it unless it is asked for fwd only.
    with pytest.raises(ValueError, match="one padding for both axes"):
        parse_miopen_cmd_direct(_DILATED_S2.format(f=4))
    problem, _, _ = parse_miopen_cmd_direct(_DILATED_S2.format(f=4), ("fwd",))
    assert problem.pad_w == 1


_DILATED = (
    "MIOpenDriver convfp16 -n 2 -c 64 -H 20 -W 20 -k 64 -y 3 -x 3 "
    "-p 2 -q 2 -u 1 -v 1 -l 2 -j 2 -g {g} -F {f}"
)


def test_direct_parse_dilation_gate_follows_requested_directions():
    """--run-from-cache --directions overrides -F, so the dilation gate
    checks the directions that will run, not the -F one. Every direction takes
    an ungrouped dilated problem (the native-NCHW families compute the dgrad
    and the wgrad); a grouped one is refused whatever runs."""
    from benchmarks.common.benchmark_direct_conv import parse_miopen_cmd_direct

    for f in (1, 2, 4):
        parse_miopen_cmd_direct(_DILATED.format(f=f, g=1))
    parse_miopen_cmd_direct(_DILATED.format(f=1, g=1), ("wgrad",))
    for f, dirs in ((1, ()), (4, ()), (4, ("fwd",)), (1, ("wgrad",))):
        with pytest.raises(ValueError, match="dilated convolution only"):
            parse_miopen_cmd_direct(_DILATED.format(f=f, g=2), dirs)


def test_per_axis_pad_variants_name_every_per_axis_variant():
    """The parser's per-axis padding rule comes from per_axis_pad_variants,
    which states a shape for each PER_AXIS_PAD_VARIANTS entry."""
    from kernels.conv.direct_variants import (
        PER_AXIS_PAD_VARIANTS,
        per_axis_pad_variants,
    )

    def variants(direction, groups=1, cpg=64, kpg=64, stride=1, KH=3, PAD=1, **kw):
        return per_axis_pad_variants(
            direction,
            groups=groups,
            cpg=cpg,
            kpg=kpg,
            stride=stride,
            KH=KH,
            PAD=PAD,
            dil_h=kw.get("dil_h", 1),
            dil_w=kw.get("dil_w", 1),
            one_d=kw.get("one_d", False),
        )

    dw = dict(groups=64, cpg=1, kpg=1)
    assert variants("dgrad", **dw) == (
        "direct_depthwise_tiled_dgrad",
        "direct_fwd_flex_mfma",
        "direct_nchw_dgrad_fprop",
        "direct_dgrad_wmma",
    )
    assert variants("dgrad") == (
        "direct_fwd_flex_mfma",
        "direct_nchw_dgrad",
        "direct_nchw_dgrad_fprop",
        "direct_nchw_patch_dgrad",
        "direct_dgrad_wmma",
    )
    # The native-NCHW dgrad through the forward kernel: stride 1, not dilated.
    assert "direct_nchw_dgrad_fprop" not in variants("dgrad", dil_h=2, dil_w=2)
    assert variants("dgrad", stride=2) == (
        "direct_dgrad_flex_mfma",
        "direct_nchw_dgrad",
        "direct_nchw_patch_dgrad",
    )
    assert variants("wgrad", **dw) == (
        "direct_nchw_dw_wgrad",
        "direct_depthwise_wgrad_wmma",
    )
    assert variants("wgrad", stride=2, **dw) == ("direct_nchw_dw_wgrad",)
    assert variants("fwd", KH=1, PAD=0) == (
        "direct_fwd_flex_mfma",
        "direct_fwd_tap1d_mfma",
        "direct_fwd_smallk_wmma",
        "direct_fwd_smallk_mfma",
        "direct_fwd_wmma",
        "direct_nchw_fwd",
        "direct_nchw_patch_fwd",
    )
    assert variants("fwd", stride=2, KH=1, PAD=0, one_d=True) == (
        "direct_fwd_flex_mfma",
        "direct_fwd_wmma",
        "direct_nchw_fwd",
        "direct_nchw_patch_fwd",
    )
    assert variants("fwd", groups=2, cpg=32, kpg=32) == ()
    assert variants("wgrad") == (
        "direct_wgrad_tiled",
        "direct_nchw_wgrad",
        "direct_nchw_patch_wgrad",
    )
    assert variants("wgrad", groups=2, cpg=32, kpg=32) == ()
    named = set(variants("dgrad", **dw) + variants("wgrad", **dw))
    named |= set(variants("fwd", KH=1, PAD=0) + variants("fwd") + variants("fwd", **dw))
    named |= set(variants("dgrad", stride=2) + variants("wgrad"))
    assert named == set(PER_AXIS_PAD_VARIANTS)


# ---------------------------------------------------------------------------
# _batch_chunks (AOT launches)
# ---------------------------------------------------------------------------


def _chunks(direction, problem, dtype="fp16"):
    from benchmarks.common.benchmark_implicit_gemm_conv import _batch_chunks

    return _batch_chunks(direction, problem, dtype)


def _image(N, C=64, K=64, **kw):
    """1024x1024 1x1 problem: C=K=64 fp16 is exactly 2^27 bytes per image."""
    return ConvProblem(N=N, Hi=1024, Wi=1024, C=C, K=K, Y=1, X=1, **kw)


def _assert_partition(chunks, N, max_images):
    assert chunks[0][0] == 0
    for (n0, n), (n1, _) in zip(chunks, chunks[1:]):
        assert n0 + n == n1
    assert chunks[-1][0] + chunks[-1][1] == N
    assert all(0 < n <= max_images for _, n in chunks)


@pytest.mark.parametrize("direction", ["fwd", "dgrad", "wgrad"])
def test_batch_chunks_single_launch_up_to_the_limit(direction):
    # 15 * 2^27 bytes is the largest whole-image count under 2^31.
    assert _chunks(direction, _image(15)) == [(0, 15)]


@pytest.mark.parametrize("direction", ["fwd", "dgrad", "wgrad"])
def test_batch_chunks_splits_one_past_the_limit(direction):
    # 16 images are exactly 2^31 bytes: one byte past the i32 maximum.
    assert _chunks(direction, _image(16)) == [(0, 8), (8, 8)]


def test_batch_chunks_balances_slices():
    chunks = _chunks("fwd", _image(31))
    assert chunks == [(0, 11), (11, 11), (22, 9)]
    _assert_partition(chunks, 31, 15)


def test_batch_chunks_fp32_doubles_the_bytes():
    # tf32 is fp32 storage with a TF32 math mode: 4-byte operands too.
    for dtype in ("fp32", "tf32"):
        assert _chunks("fwd", _image(7), dtype) == [(0, 7)]
        assert _chunks("fwd", _image(8), dtype) == [(0, 4), (4, 4)]


def test_batch_chunks_sized_by_the_larger_activation():
    # The input is 2^24 bytes per image, the output 2^27: the output decides.
    assert _chunks("dgrad", _image(16, C=8, K=64)) == [(0, 8), (8, 8)]
    assert _chunks("fwd", _image(16, C=64, K=8)) == [(0, 8), (8, 8)]


def test_batch_chunks_output_extent_from_stride():
    # Stride 2 quarters the output; the input (2^27 per image) still decides.
    p = ConvProblem(N=16, Hi=1024, Wi=1024, C=64, K=64, Y=1, X=1, sH=2, sW=2)
    assert _chunks("fwd", p) == [(0, 8), (8, 8)]
    # With a 4x wider K the 512x512 output equals the input again.
    p = ConvProblem(N=16, Hi=1024, Wi=1024, C=16, K=64, Y=1, X=1, sH=2, sW=2)
    assert _chunks("fwd", p) == [(0, 16)]


def test_batch_chunks_3d_counts_depth():
    p = ConvProblem(
        N=16, Hi=256, Wi=256, C=64, K=64, Y=1, X=1, Di=16, Z=1, sD=1, pD=0, dD=1
    )
    assert _chunks("fwd", p) == [(0, 8), (8, 8)]


def test_wgrad_slices_need_a_kernel_that_accumulates():
    """A wgrad problem past the limit runs as slices that all add into the one
    dW: only the packed-atomic split-K kernels accumulate into it."""
    from types import SimpleNamespace

    from benchmarks.common.benchmark_implicit_gemm_conv import _wgrad_accumulates

    def ident(split_k, two_stage=False, streamk="off"):
        return SimpleNamespace(split_k=split_k, two_stage=two_stage, streamk=streamk)

    assert _wgrad_accumulates(ident(4))
    assert not _wgrad_accumulates(ident(1))
    assert not _wgrad_accumulates(ident(4, two_stage=True))
    assert not _wgrad_accumulates(ident(4, streamk="linear"))


def test_batch_chunks_rejects_one_oversized_image():
    p = ConvProblem(N=1, Hi=8192, Wi=8192, C=32, K=32, Y=1, X=1)
    with pytest.raises(ValueError, match="one image's activations"):
        _chunks("fwd", p)


def test_batch_chunks_rejects_oversized_weights():
    # K * cpg * 2 bytes == 2^31; grouping it 2 ways halves cpg and fits.
    p = ConvProblem(N=1, Hi=1, Wi=1, C=32768, K=32768, Y=1, X=1)
    with pytest.raises(ValueError, match="weight tensor"):
        _chunks("fwd", p)
    p = ConvProblem(N=1, Hi=1, Wi=1, C=32768, K=32768, Y=1, X=1, groups=2)
    assert _chunks("fwd", p) == [(0, 1)]


# ---------------------------------------------------------------------------
# _batch_slices
# ---------------------------------------------------------------------------


def _slices(p, n):
    from builders.common.conv_reference import _batch_slices

    return _batch_slices(p, n, element_bytes=4, max_bytes=2**31 - 1)


def test_batch_slices_small_batch_is_one_slice():
    p = ConvProblem(N=4, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    assert _slices(p, 4) == [(0, 4)]


def test_batch_slices_fp32_cap():
    # 2^26 elements -> 2^28 fp32 bytes per image: 7 fit under 2^31.
    p = _image(16)
    assert _slices(p, 7) == [(0, 7)]
    slices = _slices(p, 16)
    assert slices == [(0, 7), (7, 7), (14, 2)]
    _assert_partition(slices, 16, 7)


def test_batch_slices_float64_reference_cap():
    # The float64 references slice at REFERENCE_SLICE_BYTES (2^28): a 1024x1024
    # image with C=K=8 is 2^23 elements, 2^26 float64 bytes, so 4 per slice.
    from builders.common.conv_reference import REFERENCE_SLICE_BYTES, _batch_slices

    p = _image(9, C=8, K=8)
    slices = _batch_slices(p, 9, element_bytes=8, max_bytes=REFERENCE_SLICE_BYTES)
    assert slices == [(0, 4), (4, 4), (8, 1)]
    _assert_partition(slices, 9, 4)


def test_batch_slices_sized_by_the_larger_activation():
    # Output 2^26 elements, input 2^23: the output decides.
    assert _slices(_image(16, C=8, K=64), 16) == [(0, 7), (7, 7), (14, 2)]
    # Padding grows the output: a 1022x1022 image is just under 2^28 fp32
    # bytes (8 per slice); padded by 1 its output is 1024x1024, exactly 2^28.
    p = ConvProblem(N=8, Hi=1022, Wi=1022, C=64, K=64, Y=1, X=1)
    assert _slices(p, 8) == [(0, 8)]
    p = ConvProblem(N=8, Hi=1022, Wi=1022, C=64, K=64, Y=1, X=1, pH=1, pW=1)
    assert _slices(p, 8) == [(0, 7), (7, 1)]


def test_batch_slices_3d_counts_depth():
    p = ConvProblem(
        N=8, Hi=256, Wi=256, C=64, K=64, Y=1, X=1, Di=16, Z=1, sD=1, pD=0, dD=1
    )
    assert _slices(p, 8) == [(0, 7), (7, 1)]


def test_batch_slices_oversized_image_runs_alone():
    p = ConvProblem(N=3, Hi=8192, Wi=8192, C=32, K=32, Y=1, X=1)
    assert _slices(p, 3) == [(0, 1), (1, 1), (2, 1)]


def test_batch_slices_strided_stem_is_sized_by_its_output():
    # A 16x16 stride-16 patch stem on a 1024x1024 image: 64x64x1280 outputs
    # (20 MiB fp32) per image. Bounding the output by the padded input
    # (1024x1024x1280, 5 GiB) refused even one image.
    p = ConvProblem(N=200, Hi=1024, Wi=1024, C=3, K=1280, Y=16, X=16, sH=16, sW=16)
    step = (2**31 - 1) // (4 * 64 * 64 * 1280)
    assert _slices(p, 200) == [(0, step), (step, 200 - step)]


# ---------------------------------------------------------------------------
# _pool_size (the sweep's compile pool)
# ---------------------------------------------------------------------------


def test_pool_size_keeps_an_explicit_job_count():
    from benchmarks.common.benchmark_implicit_gemm_conv import _pool_size

    assert _pool_size(3, 1000) == 3
    assert _pool_size(500, 10) == 500


def test_pool_size_auto_gives_each_worker_its_share_of_the_work():
    from benchmarks.common.benchmark_implicit_gemm_conv import (
        _ITEMS_PER_AUTO_WORKER,
        _pool_size,
    )

    cpus = os.cpu_count() or 1
    # A 444-combo dgrad test sweep: one worker per 16 combos, rounded up.
    assert _pool_size(0, 444) == min(cpus, -(-444 // _ITEMS_PER_AUTO_WORKER))
    assert _pool_size(0, 1) == 1
    assert _pool_size(0, 0) == 1
    # A full tuning grid: one worker per CPU.
    assert _pool_size(0, cpus * _ITEMS_PER_AUTO_WORKER * 2) == cpus
