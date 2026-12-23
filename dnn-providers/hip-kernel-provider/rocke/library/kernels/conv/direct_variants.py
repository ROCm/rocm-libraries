# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""One table over the direct convolution kernel variants.

A direct-conv AOT identity names its kernel by ``algorithm`` (the variant)
plus a JSON of tuning knobs. This module is the single place such a
``(variant, problem, knobs)`` triple turns into a kernel spec, is validated,
and is built -- used by the AOT cache build and run side
(``benchmarks.common.direct_kernel_sweep``) and by the grouped-convolution
dispatcher (``dispatch.grouped_convolution``), so the two cannot disagree on
which shapes a direct instance serves.
"""

from __future__ import annotations

from dataclasses import replace

__all__ = [
    "DIRECT_WGRAD_FOLD",
    "DIRECT_WGRAD_SLAB_FOLD",
    "DIRECT_WGRAD_FOLDED",
    "DIRECT_DGRAD_REORGANIZE",
    "DIRECT_DGRAD_REORGANIZE_RTC",
    "DIRECT_DGRAD_TRANSPOSE",
    "DIRECT_DGRAD_TRANSPOSE_RTC",
    "DIRECT_DGRAD_PATCH_WMMA",
    "DIRECT_DGRAD_PP_MFMA",
    "DIRECT_DGRAD_SMALLC_WMMA",
    "DIRECT_DGRAD_SMALLC_MFMA",
    "DIRECT_DGRAD_WMMA",
    "DIRECT_DEPTHWISE_WIN_FWD",
    "DIRECT_DEPTHWISE_SPATIAL_DGRAD",
    "DIRECT_FWD_SMALLC_WMMA",
    "DIRECT_FWD_SMALLC_MFMA",
    "DIRECT_FWD_SMALLK_MFMA",
    "DIRECT_FWD_FLEX_MFMA",
    "DIRECT_DGRAD_FLEX_MFMA",
    "DIRECT_FWD_PP_MFMA",
    "DIRECT_FWD_SMALLK_WMMA",
    "DIRECT_FWD_WMMA",
    "DIRECT_DW_FWD_WMMA",
    "DIRECT_FWD_GSTREAM_WMMA",
    "DIRECT_FWD_TAPOUTER_WMMA",
    "DIRECT_NCHW_FWD",
    "DIRECT_NCHW_DGRAD",
    "DIRECT_NCHW_DGRAD_FPROP",
    "DIRECT_NCHW_WGRAD",
    "DIRECT_NCHW_DW_FWD",
    "DIRECT_NCHW_DW_DGRAD",
    "DIRECT_NCHW_DW_WGRAD",
    "DIRECT_NCHW_PATCH_FWD",
    "DIRECT_NCHW_PATCH_DGRAD",
    "DIRECT_NCHW_PATCH_WGRAD",
    "DIRECT_LAYOUTS",
    "DIRECT_NCHW_VARIANTS",
    "DIRECT_GROUPED_HALO",
    "DIRECT_HALO_VARIANTS",
    "DIRECT_MFMA_DGRAD",
    "DIRECT_MFMA_HELPERS",
    "DIRECT_SPLIT_REDUCE",
    "DIRECT_FWD_RR_MFMA",
    "DIRECT_FWD_RR_WFMT",
    "DIRECT_FWD_TAP1D_MFMA",
    "DIRECT_FWD_ROWSTREAM_MFMA",
    "DIRECT_WGRAD_REDUCE",
    "DIRECT_WGRAD_WS_REDUCE",
    "DIRECT_WGRAD_TILED",
    "DIRECT_WGRAD_TWO_STAGE",
    "PER_AXIS_PAD_VARIANTS",
    "per_axis_pad_variants",
    "direct_dgrad_kernarg_direction",
    "direct_dgrad_weight_transforms",
    "direct_dgrad_workspaces",
    "direct_mfma_knobs_reason",
    "direct_spec_for_problem",
    "direct_wgrad_fold_knobs",
    "direct_uses_coalesced_weights",
    "direct_wgrad_reduce_spec",
    "direct_wgrad_replicas",
    "direct_wgrad_workspaces",
    "make_direct_spec",
    "select_direct_kernel_builder",
    "validate_direct_spec",
    "check_direct_layout",
    "variant_layout",
]

# Weight-transform kernels of the MFMA dgrad pipeline, cached as their own
# entries and found by exact identity. The _RTC pair takes the channel counts
# as kernargs (one binary per filter and fold_k32).
DIRECT_DGRAD_TRANSPOSE = "direct_dgrad_transpose"
DIRECT_DGRAD_REORGANIZE = "direct_dgrad_reorganize"
DIRECT_DGRAD_TRANSPOSE_RTC = "direct_dgrad_transpose_rtc"
DIRECT_DGRAD_REORGANIZE_RTC = "direct_dgrad_reorganize_rtc"
DIRECT_MFMA_DGRAD = ("direct_grouped_dgrad_mfma", "direct_dgrad_mfma_rtc")
# Wave32 WMMA direct dgrad (stride 1, dense and grouped, channels runtime).
DIRECT_DGRAD_WMMA = "direct_dgrad_wmma"
# Wave64 MFMA dense stride-1 dgrad (gfx950, channels runtime): LDS DMA
# staging, a two-rank ping-pong schedule, and the original filter read flipped
# and transposed in-kernel (no weight pre-pass).
DIRECT_DGRAD_PP_MFMA = "direct_dgrad_pp_mfma"
# Single-kernel dgrad variants that run a forward kernel on the transposed
# problem (fused weights, no pre-pass): one step with the forward ABI.
DIRECT_DGRAD_FPROP_SINGLE = (
    "direct_grouped_dgrad_4c",
    "direct_grouped_dgrad_fused",
    DIRECT_DGRAD_PP_MFMA,
)


def direct_dgrad_kernarg_direction(algorithm: str) -> str:
    """Which problem orientation and :class:`ConvArgs` direction a direct dgrad
    instance's kernargs come from: ``"fwd"``, over the transposed problem, for a
    FPROP_SINGLE algorithm (``direct_grouped_dgrad_4c``/``_fused`` and
    ``direct_dgrad_pp_mfma``: a forward pass over the transposed problem with no
    weight-transform helpers to gate on, reading the original weights itself)
    and for :data:`DIRECT_NCHW_DGRAD_FPROP` (the same, reading the native-NCHW
    dgrad's repacked weights); ``"dgrad"`` otherwise.

    The one place every reader of :data:`DIRECT_DGRAD_FPROP_SINGLE` -- the
    dispatcher's ``launch_plan_for``/``_signature``, the AOT adapter
    (``builders.common.convolution_backward_data``), and the benchmark sweep
    (``benchmarks.common.direct_kernel_sweep``) -- reads, so none of them can
    independently drift on which orientation an instance's kernargs are built
    from.
    """
    if algorithm in DIRECT_DGRAD_FPROP_SINGLE or algorithm == DIRECT_NCHW_DGRAD_FPROP:
        return "fwd"
    return "dgrad"


# Depthwise (and 8..64-channel grouped) forward, stride 1 or 2, square filter,
# on the windowed dgrad kernel's Toeplitz MFMA form with the filter rotated
# (``fwd=True``): the spec's problem is the transposed stride-1 grid
# (dw_win_fwd_problem); the kernel takes the forward kernarg block.
DIRECT_DEPTHWISE_WIN_FWD = "direct_depthwise_win"
# Wave32 WMMA dgrad of stem convolutions (C <= 4, ungrouped): a patch
# embedding as one GEMM with a pixel-shuffle store, and overlapping stems as a
# GEMM over the flattened (r, s, c) followed by col2im in LDS.
DIRECT_DGRAD_PATCH_WMMA = "direct_dgrad_patch_wmma"
DIRECT_DGRAD_SMALLC_WMMA = "direct_dgrad_smallc_wmma"
# Wave64 MFMA small-C NHWC dgrad (gfx950, C 4 / 8 / 16 baked, stride 1): GEMM
# over the flattened (r, s, c) into an LDS column tile, then col2im in LDS.
DIRECT_DGRAD_SMALLC_MFMA = "direct_dgrad_smallc_mfma"
# Wave32 WMMA direct forward (dense and grouped, channels runtime; small
# groups packed into block-diagonal super-groups; stride 1 and 2, dilation).
DIRECT_FWD_WMMA = "direct_fwd_wmma"
# Wave32 WMMA forward of convolutions with a tiny channel count (ungrouped):
# few input channels (stems) as one GEMM over the flattened (r, s, c), and few
# output channels as a GEMM over (r, s, k) followed by an overlap-add in LDS.
DIRECT_FWD_SMALLC_WMMA = "direct_fwd_smallc_wmma"
DIRECT_FWD_SMALLK_WMMA = "direct_fwd_smallk_wmma"
# Wave64 MFMA (gfx950) port of the small-C stem forward: the same flattened
# (r, s, c) GEMM on 16x16x32 MFMA, the input window staged by buffer loads.
DIRECT_FWD_SMALLC_MFMA = "direct_fwd_smallc_mfma"
# ... and of the few-output-channel forward: Z = X * W[(r, s, k), c] per window
# pixel on 16x16x32 MFMA, then the overlap-add from fp32 LDS.
DIRECT_FWD_SMALLK_MFMA = "direct_fwd_smallk_mfma"
# Wave64 MFMA (gfx950) dense stride-1 forward with LDS DMA staging and a
# two-rank ping-pong schedule (weights per tap, input per channel chunk).
DIRECT_FWD_PP_MFMA = "direct_fwd_pp_mfma"
# Wave32 WMMA depthwise forward (stride 1): one-hot weights times 8 channels
# per 16x16x32 WMMA (the Toeplitz form of the windowed depthwise dgrad).
DIRECT_DW_FWD_WMMA = "direct_dw_fwd_wmma"
# Wave32 WMMA grouped forward for small groups (8-64 channels per group): a
# block walks row bands through a ring of halo slots, weights in registers,
# filter taps paired in the WMMA K below 32 channels per group.
DIRECT_FWD_GSTREAM_WMMA = "direct_fwd_gstream_wmma"
# Wave32 WMMA forward of large dilations: the taps as shifted 1x1 GEMMs over
# TDM windows, the taps whose window lies in the padding skipped.
DIRECT_FWD_TAPOUTER_WMMA = "direct_fwd_tapouter_wmma"
# gfx950 native-NCHW direct forward (X NCHW -> Y NKHW, no host transpose);
# stride 1 or 2, fp16/bf16, groups == 1. AOT-buildable, not yet dispatch-wired.
DIRECT_NCHW_FWD = "direct_nchw_fwd"
# gfx950 native-NCHW direct dgrad (dY NKHW -> dX NCHW, no host transpose);
# stride 1 or 2, fp16/bf16, groups == 1. AOT-buildable, not yet dispatch-wired.
DIRECT_NCHW_DGRAD = "direct_nchw_dgrad"
# The stride-1 native-NCHW dgrad (dense and grouped, dilation 1) through the
# native-NCHW forward kernel: the forward conv of dY over the transposed
# problem (dgrad_4c_transposed_problem: C <-> K, pad KH-1-PAD per axis) with
# the filter rotated in the W loads (DirectNchwFwdSpec.w_flip), W in the
# dgrad's CYXK repack (repack_weights_cyxk), or with w_kcyx the graph's KCYX
# filter as it is. Forward kernargs over the
# transposed problem (direct_dgrad_kernarg_direction). AOT-buildable, not
# dispatch-wired.
DIRECT_NCHW_DGRAD_FPROP = "direct_nchw_dgrad_fprop"
# gfx950 native-NCHW direct wgrad (X NCHW + dY NKHW -> dW KCYX, no host
# transpose); stride 1 or 2, fp16/bf16, groups == 1. AOT-buildable, not yet
# dispatch-wired.
DIRECT_NCHW_WGRAD = "direct_nchw_wgrad"
# gfx950 native-NCHW depthwise forward (groups == C, one channel per group;
# X NCHW -> Y NCHW): VALU stencil per (n, c) plane, stride 1 or 2, any
# padding (per axis too), fp16/bf16. AOT-buildable, not yet dispatch-wired.
DIRECT_NCHW_DW_FWD = "direct_nchw_dw_fwd"
# Its backward pair (conv_direct_nchw_dw_bwd): the dgrad is the forward's
# builder with the stride-phase gather index math (dY window, W as is); the
# wgrad reduces each channel's X (x) dY into partial slots that
# DIRECT_WGRAD_FOLD sums into the fp32 dW. AOT-buildable, not dispatch-wired.
DIRECT_NCHW_DW_DGRAD = "direct_nchw_dw_dgrad"
DIRECT_NCHW_DW_WGRAD = "direct_nchw_dw_wgrad"
# gfx950 native-NCHW "patch" family (conv_direct_nchw_patch): filters that tile
# the input in whole stride steps (KH = mH * S, KW = mW * S, m 1 or 2: the
# 4x4 s4 / 16x16 s16 stems, the 1 x 16 s8 audio layers), one implicit GEMM per
# direction with no halo; the wgrad stores partial slots DIRECT_WGRAD_FOLD
# sums into the fp32 dW. AOT-buildable, not dispatch-wired.
DIRECT_NCHW_PATCH_FWD = "direct_nchw_patch_fwd"
DIRECT_NCHW_PATCH_DGRAD = "direct_nchw_patch_dgrad"
DIRECT_NCHW_PATCH_WGRAD = "direct_nchw_patch_wgrad"
# Every variant whose binary reads and writes NCHW activations; every other
# variant is NHWC (variant_layout).
DIRECT_NCHW_VARIANTS = (
    DIRECT_NCHW_FWD,
    DIRECT_NCHW_DGRAD,
    DIRECT_NCHW_DGRAD_FPROP,
    DIRECT_NCHW_WGRAD,
    DIRECT_NCHW_DW_FWD,
    DIRECT_NCHW_DW_DGRAD,
    DIRECT_NCHW_DW_WGRAD,
    DIRECT_NCHW_PATCH_FWD,
    DIRECT_NCHW_PATCH_DGRAD,
    DIRECT_NCHW_PATCH_WGRAD,
)
# The activation layouts a direct conv variant can have.
DIRECT_LAYOUTS = ("NHWC", "NCHW")
# Grouped forward through the non-grouped kernel's LDS-halo pipeline (runtime
# groups/channels, small cpg merged into one MFMA problem).
DIRECT_GROUPED_HALO = "direct_grouped_halo"
# Variants built by conv_direct_nongrouped (dense, and grouped via merging).
DIRECT_HALO_VARIANTS = ("direct_nongrouped", DIRECT_GROUPED_HALO)
# Second pass of a split-C non-grouped forward kernel: folds the fp32 partial
# sums into the output. Shape-independent (one binary per split_c and dtype),
# cached under its own direction and found by exact identity.
DIRECT_SPLIT_REDUCE = "direct_split_reduce"
# Wave64 MFMA (gfx950) flattened-pixel implicit-GEMM forward for dense layers
# of any filter / stride / dilation / padding (conv_direct_fwd_flex_mfma);
# split_c > 1 writes the direct_split_reduce workspace.
DIRECT_FWD_FLEX_MFMA = "direct_fwd_flex_mfma"
# WIP: the same kernel running a strided dense dgrad in one launch over the
# stride's output phases, on the dgrad's own filter (FwdFlexMfmaSpec ds + wt);
# dgrad ABI, split_c > 1 folds through direct_split_reduce.
DIRECT_DGRAD_FLEX_MFMA = "direct_dgrad_flex_mfma"
# Wave64 MFMA (gfx950) dense 3x3 stride-1 forward that keeps input rows in
# registers across the filter rows and reads pre-formatted weights straight
# into VGPRs (conv_direct_fwd_rr_mfma) ...
DIRECT_FWD_RR_MFMA = "direct_fwd_rr_mfma"
# ... and its weight-format pass (KRSC -> MFMA operand tiles), a forward
# helper like the split-C reduction: shape-independent (C and K are
# kernargs), one binary per dtype, found by exact identity.
DIRECT_FWD_RR_WFMT = "direct_fwd_rr_wfmt"
# Wave64 MFMA (gfx950) 1-D tap-reuse forward for dense 1 x S filters, stride 1,
# any width dilation and padding (conv_direct_fwd_tap1d_mfma); workspace always 0.
DIRECT_FWD_TAP1D_MFMA = "direct_fwd_tap1d_mfma"
# Wave64 MFMA (gfx950) row-streaming forward for dense 3x3 stride-1 pad-1
# layers with K 32/64 and C <= 192 (conv_direct_fwd_rowstream_mfma); C and K
# are baked (weights live in VGPRs); workspace always 0.
DIRECT_FWD_ROWSTREAM_MFMA = "direct_fwd_rowstream_mfma"
# Stride-1 depthwise dgrad through the output-stationary forward kernel with
# the filter rotated by 180 degrees (DirectDepthwiseTiledSpec(dgrad=True)).
DIRECT_DEPTHWISE_TILED_DGRAD = "direct_depthwise_tiled_dgrad"
# Stride-1 depthwise dgrad through the small-group spatial forward kernel with
# the filter rotated by 180 degrees (DirectDepthwiseSpatialSpec(dgrad=True)):
# "same" padding, groups up to the wave size (lanes over channels x columns).
DIRECT_DEPTHWISE_SPATIAL_DGRAD = "direct_depthwise_spatial_dgrad"
# The gfx950 tiled direct wgrad kernel (conv_direct_wgrad_tiled.py); see
# PER_AXIS_PAD_VARIANTS for what membership in that tuple does to its two
# consumers.
DIRECT_WGRAD_TILED = "direct_wgrad_tiled"
# The variants whose problem may carry a column padding independent of the
# row one (problem.PAD_W != problem.PAD) and the only ones with a non-square
# filter: the rotated-filter depthwise dgrad, the tiled direct wgrad, the
# flex-MFMA forward and its WIP strided-dgrad pass, the rows-in-registers
# forward, the 1-D tap-reuse forward, the stride-1 WMMA dgrad (1x3 / 3x1
# "same"), the depthwise WMMA wgrad and the small-K/dense WMMA forwards, and
# the native-NCHW forward, dgrad, wgrad and depthwise forward and wgrad (their
# specs read PAD_W / KW; the dense NCHW wgrad's caps rows with a column
# padding of their own are the dilated 1 x R ones and the undilated 1 x R /
# R x 1; the depthwise dgrad reads it, but no caps row of it has a column
# padding of its own), and the native-NCHW patch family (the 1 x 16 audio
# rows). Every other variant takes one padding for both axes. Two consumers
# read this list and relax their one-padding assumption only for its members:
# the cache selection (direct_spec_for_problem, below) refuses a mismatched
# pad_w for everything else, and the AOT identity lookup
# (direct_aot_jobs.direct_job_for_identity) only accepts a non-square filter
# or an independent pad_w for a row here -- so a new entry's identity and
# caps plumbing must carry pad_w end to end, including its C++ port, or a
# packaged instance silently answers the wrong column padding.
PER_AXIS_PAD_VARIANTS = (
    DIRECT_DEPTHWISE_TILED_DGRAD,
    DIRECT_WGRAD_TILED,
    DIRECT_FWD_FLEX_MFMA,
    DIRECT_DGRAD_FLEX_MFMA,
    DIRECT_FWD_RR_MFMA,
    DIRECT_FWD_TAP1D_MFMA,
    DIRECT_FWD_SMALLK_WMMA,
    DIRECT_FWD_SMALLK_MFMA,
    DIRECT_FWD_WMMA,
    DIRECT_NCHW_FWD,
    DIRECT_NCHW_DGRAD,
    DIRECT_NCHW_DGRAD_FPROP,
    DIRECT_NCHW_WGRAD,
    DIRECT_NCHW_DW_FWD,
    DIRECT_NCHW_DW_WGRAD,
    DIRECT_NCHW_PATCH_FWD,
    DIRECT_NCHW_PATCH_DGRAD,
    DIRECT_NCHW_PATCH_WGRAD,
    "direct_depthwise_wgrad_wmma",
    DIRECT_DGRAD_WMMA,
)


def per_axis_pad_variants(
    direction: str,
    *,
    groups: int,
    cpg: int,
    kpg: int,
    stride: int,
    KH: int,
    PAD: int,
    dil_h: int,
    dil_w: int,
    one_d: bool = False,
) -> tuple[str, ...]:
    """The PER_AXIS_PAD_VARIANTS whose kernel computes a ``direction``
    (``"fwd"``, ``"dgrad"`` or ``"wgrad"``) problem of this shape with a column
    padding of its own; empty when every direct kernel needs one padding for
    both axes. For a front end that decides before a variant is picked (the
    MIOpen-command parser); the cache selection still checks each variant.
    ``one_d``: H = 1, a 1 x R filter and no row padding, whose column stride
    is ``stride``. A variant added to PER_AXIS_PAD_VARIANTS must state its
    shape here (a KeyError otherwise)."""
    dilated = dil_h != 1 or dil_w != 1
    depthwise_s1 = cpg == 1 and kpg == 1 and stride == 1
    dense = groups == 1
    shapes = {
        # The rotated-filter tiled depthwise dgrad.
        DIRECT_DEPTHWISE_TILED_DGRAD: direction == "dgrad" and depthwise_s1,
        # The gfx1250 WMMA dgrad: a column padding of its own at stride 1.
        DIRECT_DGRAD_WMMA: direction == "dgrad" and stride == 1,
        # The Toeplitz WMMA depthwise wgrad.
        "direct_depthwise_wgrad_wmma": direction == "wgrad" and depthwise_s1,
        # The gfx950 flattened-pixel forward: any ungrouped forward (filter,
        # stride, dilation and column padding are all its own); a stride-1
        # dgrad runs through it as a forward (dilated when ungrouped).
        DIRECT_FWD_FLEX_MFMA: (direction == "fwd" and dense)
        or (direction == "dgrad" and stride == 1 and (dense or not dilated)),
        # Its strided dgrad in one launch (ds): ungrouped, not dilated.
        DIRECT_DGRAD_FLEX_MFMA: (
            direction == "dgrad" and dense and stride >= 2 and not dilated
        ),
        # The tiled wgrad: an ungrouped stride-1 wgrad.
        DIRECT_WGRAD_TILED: (
            direction == "wgrad" and dense and stride == 1 and not dilated
        ),
        # The register-resident 3 x 3 / 3 x 1 forward: ungrouped, stride 1,
        # no dilation.
        DIRECT_FWD_RR_MFMA: (
            direction == "fwd" and dense and stride == 1 and KH == 3 and not dilated
        ),
        # The 1 x S forward: ungrouped, stride 1, no row padding.
        DIRECT_FWD_TAP1D_MFMA: (
            direction == "fwd" and dense and stride == 1 and KH == 1 and PAD == 0
        ),
        # An ungrouped stride-1 forward; the MFMA small-K form validates its
        # shape through the same rule as the WMMA one (_common_shape_reason).
        DIRECT_FWD_SMALLK_WMMA: (
            direction == "fwd" and dense and stride == 1 and not dilated
        ),
        DIRECT_FWD_SMALLK_MFMA: (
            direction == "fwd" and dense and stride == 1 and not dilated
        ),
        # An ungrouped 1-D strided forward (poly_view), and an ungrouped
        # stride-1 1 x R forward, dilated along the columns or not.
        DIRECT_FWD_WMMA: (
            direction == "fwd"
            and dense
            and (
                (one_d and not dilated)
                or (stride == 1 and KH == 1 and PAD == 0 and dil_h == 1)
            )
        ),
    }
    # The native-NCHW forward, dgrad and wgrad: every ungrouped undilated
    # shape (also strided; the wgrad's row and column paddings are its
    # window's rows and halo columns), and the stride-1 1 x R with column
    # dilation and no row padding.
    nchw = dense and (
        not dilated or (stride == 1 and KH == 1 and PAD == 0 and dil_h == 1)
    )
    depthwise = cpg == 1 and kpg == 1 and not dilated
    shapes.update(
        {
            DIRECT_NCHW_FWD: direction == "fwd" and nchw,
            DIRECT_NCHW_DGRAD: direction == "dgrad" and nchw,
            # The stride-1 native-NCHW dgrad through the forward kernel
            # (dense and grouped, not dilated).
            DIRECT_NCHW_DGRAD_FPROP: (
                direction == "dgrad" and stride == 1 and not dilated
            ),
            DIRECT_NCHW_WGRAD: direction == "wgrad" and nchw,
            # The native-NCHW depthwise forward and wgrad: any stride.
            DIRECT_NCHW_DW_FWD: direction == "fwd" and depthwise,
            DIRECT_NCHW_DW_WGRAD: direction == "wgrad" and depthwise,
            # The native-NCHW patch family (the 1 x 16 audio rows): ungrouped,
            # not dilated.
            DIRECT_NCHW_PATCH_FWD: direction == "fwd" and dense and not dilated,
            DIRECT_NCHW_PATCH_DGRAD: direction == "dgrad" and dense and not dilated,
            DIRECT_NCHW_PATCH_WGRAD: direction == "wgrad" and dense and not dilated,
        }
    )
    missing = [v for v in PER_AXIS_PAD_VARIANTS if v not in shapes]
    if missing:
        raise KeyError(f"per_axis_pad_variants states no shape for {missing}")
    return tuple(v for v in PER_AXIS_PAD_VARIANTS if shapes[v])


# variant -> (transpose helper, reorganize helper)
DIRECT_MFMA_HELPERS = {
    "direct_grouped_dgrad_mfma": (DIRECT_DGRAD_TRANSPOSE, DIRECT_DGRAD_REORGANIZE),
    "direct_dgrad_mfma_rtc": (DIRECT_DGRAD_TRANSPOSE_RTC, DIRECT_DGRAD_REORGANIZE_RTC),
}
# Partial-slot fold of the wgrad kernels that store one slot per partition
# instead of atomically adding into dW; cached as its own entry, keyed by the
# number of dW elements per output channel it folds (``taps``).
DIRECT_WGRAD_FOLD = "direct_wgrad_fold"
DIRECT_WGRAD_FOLDED = (
    DIRECT_NCHW_DW_WGRAD,
    DIRECT_NCHW_PATCH_WGRAD,
    "direct_wgrad_dw",
    "direct_wgrad_dw_cols",
    "direct_wgrad_dw_mfma",
    "direct_wgrad_gather",
    "direct_wgrad_grouped_mfma",
    "direct_wgrad_grouped_wmma",
)
# WIP: the fold of the tiled wgrad's ``slab`` scratch into the 16-bit dW;
# shape-generic, keyed by its output dtype and slice count.
DIRECT_WGRAD_SLAB_FOLD = "direct_wgrad_slab_fold"
_HELPERS = (
    DIRECT_DGRAD_TRANSPOSE,
    DIRECT_DGRAD_REORGANIZE,
    DIRECT_DGRAD_TRANSPOSE_RTC,
    DIRECT_DGRAD_REORGANIZE_RTC,
    DIRECT_WGRAD_FOLD,
    DIRECT_WGRAD_SLAB_FOLD,
)
# Stage 2 of the two-stage direct wgrad kernels: folds the ws_replicas fp32
# scratch slabs into dW. Cached as its own entry (one per replica count) and
# found by exact identity, like the dgrad weight transforms.
DIRECT_WGRAD_REDUCE = "direct_wgrad_reduce"
# Stage 2 of a two-stage implicit-GEMM wgrad binary: folds its ws_replicas f32
# scratch slabs into the 16-bit dW (the instance's own dtype, unlike
# DIRECT_WGRAD_REDUCE's fp32 dW). Its extents are kernargs, so like the split-C
# reduction it is shape-independent -- one binary per dtype and replica count,
# cached under the wgrad helpers and found by exact identity.
DIRECT_WGRAD_WS_REDUCE = "direct_wgrad_ws_reduce"
# Wgrad variants that write a replicated scratch which DIRECT_WGRAD_REDUCE
# folds (when their ws_replicas > 1). Each one's scratch is
# ``[groups][ws_replicas][wg_M][wg_N]`` fp32 (direct_wgrad_reduce_dims).
DIRECT_WGRAD_TWO_STAGE = (
    "direct_wgrad",
    "direct_wgrad_small_c",
    "direct_wgrad_small_k",
    "direct_depthwise_wgrad",
    "direct_depthwise_wgrad_wmma",
)
# Register budget for the MFMA dgrad fprop pass's preloaded weights and
# accumulators (see direct_mfma_knobs_reason): three quarters of the 512-VGPR
# file, leaving the rest for the LDS fragments and addressing.
_MFMA_PRELOAD_VGPR_BUDGET = 384
# The same budget with fp32 storage (fp32 / tf32): the LDS fragments are
# twice as wide, so half the file is left for them. Calibrated on gfx942 and
# gfx950 builds of the fp32 / tf32 grid, where binaries past it spilled.
_MFMA_PRELOAD_F32_VGPR_BUDGET = 256
# The same estimate's cut for a runtime-channel preloading binary whose wave
# covers two 16-column Q subtiles (block_q 32): above it the binary computed a
# wrong dX on gfx950 (see direct_mfma_knobs_reason).
_RTC_WIDE_Q_PRELOAD_VGPR_BUDGET = 216


# Variants whose kernel is written for any wave size (scalar FMA, one lane per
# channel or per channel and column): their spec takes the target's wave size,
# so the binary matches the wave size the identity records (and the tiled and
# column-streamed validators require it). The one other spec that takes it is
# the Toeplitz matrix form of the windowed depthwise dgrad (knob ``mfma``),
# whose atom follows the target's waves: see direct_spec_takes_target_wave,
# the single home of the rule. Every other variant keeps its spec default
# (wave64 for the MFMA kernels, wave32 for the gfx1250 WMMA ones), which its
# validator checks against the target.
DIRECT_WAVE_PARAMETRIC = frozenset(
    {
        "direct_depthwise",
        "direct_depthwise_spatial",
        "direct_depthwise_tiled",
        "direct_depthwise_col",
        DIRECT_DEPTHWISE_TILED_DGRAD,
        DIRECT_DEPTHWISE_SPATIAL_DGRAD,
    }
)


def direct_spec_takes_target_wave(variant: str, knobs: dict) -> bool:
    """Whether the spec of ``variant`` built with ``knobs`` takes the target's
    wave size (rather than keeping its spec default).

    True for the :data:`DIRECT_WAVE_PARAMETRIC` variants and for the Toeplitz
    matrix form of the windowed depthwise dgrad (``mfma``): the MFMA at wave64,
    the WMMA at wave32. Its VALU form groups threads in logical wave64s on
    every target and keeps the default. The one rule behind the spec
    (:func:`make_direct_spec`), the wave size the build records
    (``direct_aot_jobs.direct_kernel_for_job``) and the cache guard
    (:func:`direct_entry_wave_reason`).
    """
    if variant in DIRECT_WAVE_PARAMETRIC:
        return True
    return variant == "direct_depthwise_dgrad_win" and bool(knobs.get("mfma"))


def check_direct_layout(layout) -> str:
    """``layout`` if it is one of :data:`DIRECT_LAYOUTS`, else ``ValueError``.

    The shared guard of every ``layout=`` argument of the AOT sweep, so a typo
    (``"nchw"``, say) fails loudly instead of selecting nothing."""
    if not isinstance(layout, str) or layout not in DIRECT_LAYOUTS:
        raise ValueError(f"layout must be one of {DIRECT_LAYOUTS}, not {layout!r}")
    return layout


def variant_layout(variant: str) -> str:
    """Activation layout ``variant``'s binary reads and writes: ``"NCHW"`` for
    :data:`DIRECT_NCHW_VARIANTS`, ``"NHWC"`` for every other variant."""
    return "NCHW" if variant in DIRECT_NCHW_VARIANTS else "NHWC"


def make_direct_spec(variant: str, problem, knobs: dict, wave_size: int = 64):
    """The spec ``variant`` builds for ``problem``.

    For the MFMA dgrad pipeline this is the spec of its compute pass (a
    forward kernel on the transposed problem); the weight transforms are
    derived from the original problem separately. ``wave_size`` is the
    target's; only the specs :func:`direct_spec_takes_target_wave` names take
    it, and an explicit ``wave_size`` knob that conflicts with it is rejected.
    """
    from kernels.common import conv_direct_grouped as dc
    from kernels.common import conv_direct_nongrouped as dn

    if direct_spec_takes_target_wave(variant, knobs):
        if "wave_size" in knobs and knobs["wave_size"] != wave_size:
            raise ValueError(
                f"knob wave_size {knobs['wave_size']!r} conflicts with wave_size "
                f"{wave_size!r}"
            )
        knobs = dict(knobs, wave_size=wave_size)

    if variant == "direct_grouped":
        return dc.DirectConvSpec(problem=problem, name="rocke_direct_conv", **knobs)
    if variant == DIRECT_DGRAD_WMMA:
        from kernels.common.conv_direct_dgrad_wmma import DirectDgradWmmaSpec

        return DirectDgradWmmaSpec(
            problem=problem, name="rocke_direct_dgrad_wmma", **knobs
        )
    if variant == DIRECT_DGRAD_PP_MFMA:
        # The forward pass over the transposed problem (no problem check
        # here: plan_for re-validates the spec on the real shape).
        from kernels.common.conv_direct_dgrad_pp_mfma import (
            DgradPpMfmaSpec,
            dgrad_pp_mfma_problem,
        )

        return DgradPpMfmaSpec(
            problem=dgrad_pp_mfma_problem(problem), name="rocke_dgrad_pp_mfma", **knobs
        )
    if variant == DIRECT_DGRAD_PATCH_WMMA:
        from kernels.common.conv_dgrad_patch_wmma import DgradPatchWmmaSpec

        return DgradPatchWmmaSpec(
            problem=problem, name="rocke_dgrad_patch_wmma", **knobs
        )
    if variant == DIRECT_DGRAD_SMALLC_WMMA:
        from kernels.common.conv_dgrad_smallc_wmma import DgradSmallcWmmaSpec

        return DgradSmallcWmmaSpec(
            problem=problem, name="rocke_dgrad_smallc_wmma", **knobs
        )
    if variant == DIRECT_DGRAD_SMALLC_MFMA:
        from kernels.common.conv_dgrad_smallc_mfma import DgradSmallcMfmaSpec

        return DgradSmallcMfmaSpec(
            problem=problem, name="rocke_dgrad_smallc_mfma", **knobs
        )
    if variant == DIRECT_FWD_WMMA:
        from kernels.common.conv_direct_fwd_wmma import DirectFwdWmmaSpec

        return DirectFwdWmmaSpec(problem=problem, name="rocke_direct_fwd_wmma", **knobs)
    if variant == DIRECT_FWD_SMALLC_WMMA:
        from kernels.common.conv_fwd_small_wmma import FwdSmallcWmmaSpec

        return FwdSmallcWmmaSpec(problem=problem, name="rocke_fwd_smallc_wmma", **knobs)
    if variant == DIRECT_FWD_SMALLC_MFMA:
        from kernels.common.conv_fwd_small_mfma import FwdSmallcMfmaSpec

        return FwdSmallcMfmaSpec(problem=problem, name="rocke_fwd_smallc_mfma", **knobs)
    if variant == DIRECT_FWD_SMALLK_MFMA:
        from kernels.common.conv_fwd_small_mfma import FwdSmallkMfmaSpec

        return FwdSmallkMfmaSpec(problem=problem, name="rocke_fwd_smallk_mfma", **knobs)
    if variant == DIRECT_FWD_PP_MFMA:
        from kernels.common.conv_direct_fwd_pp_mfma import FwdPpMfmaSpec

        return FwdPpMfmaSpec(problem=problem, name="rocke_fwd_pp_mfma", **knobs)
    if variant == DIRECT_FWD_SMALLK_WMMA:
        from kernels.common.conv_fwd_small_wmma import FwdSmallkWmmaSpec

        return FwdSmallkWmmaSpec(problem=problem, name="rocke_fwd_smallk_wmma", **knobs)
    if variant == DIRECT_DW_FWD_WMMA:
        from kernels.common.conv_direct_dw_fwd_wmma import DwFwdWmmaSpec

        return DwFwdWmmaSpec(problem=problem, name="rocke_direct_dw_fwd_wmma", **knobs)
    if variant == DIRECT_FWD_GSTREAM_WMMA:
        from kernels.common.conv_direct_fwd_gstream_wmma import FwdGstreamWmmaSpec

        return FwdGstreamWmmaSpec(
            problem=problem, name="rocke_direct_fwd_gstream_wmma", **knobs
        )
    if variant == DIRECT_FWD_TAPOUTER_WMMA:
        from kernels.common.conv_direct_fwd_tapouter_wmma import DirectFwdTapOuterSpec

        return DirectFwdTapOuterSpec(
            problem=problem, name="rocke_direct_fwd_tapouter_wmma", **knobs
        )
    if variant == DIRECT_NCHW_FWD:
        from kernels.common.conv_direct_nchw_fwd import DirectNchwFwdSpec

        if knobs.get("w_flip"):
            raise ValueError(
                "w_flip is the dgrad through the forward's "
                f"({DIRECT_NCHW_DGRAD_FPROP}); a plain forward does not flip"
            )
        return DirectNchwFwdSpec(problem=problem, name="conv_direct_nchw_fwd", **knobs)
    if variant == DIRECT_NCHW_DGRAD:
        from kernels.common.conv_direct_nchw_dgrad import DirectNchwDgradSpec

        return DirectNchwDgradSpec(
            problem=problem, name="conv_direct_nchw_dgrad", **knobs
        )
    if variant == DIRECT_NCHW_DGRAD_FPROP:
        # ``problem`` is the dgrad's (forward) problem; the spec runs the
        # forward kernel on its transpose.
        from kernels.common.conv_direct_nchw_fwd import DirectNchwFwdSpec

        if "w_flip" in knobs:
            raise ValueError(f"{DIRECT_NCHW_DGRAD_FPROP} sets w_flip itself")
        return DirectNchwFwdSpec(
            problem=dc.dgrad_4c_transposed_problem(problem),
            name="conv_direct_nchw_dgrad_fprop",
            w_flip=True,
            **knobs,
        )
    if variant == DIRECT_NCHW_WGRAD:
        from kernels.common.conv_direct_nchw_wgrad import DirectNchwWgradSpec

        return DirectNchwWgradSpec(
            problem=problem, name="conv_direct_nchw_wgrad", **knobs
        )
    if variant == DIRECT_NCHW_DW_FWD:
        from kernels.common.conv_direct_nchw_dw_fwd import DirectNchwDwFwdSpec

        return DirectNchwDwFwdSpec(
            problem=problem, name="conv_direct_nchw_dw_fwd", **knobs
        )
    if variant == DIRECT_NCHW_DW_DGRAD:
        from kernels.common.conv_direct_nchw_dw_bwd import DirectNchwDwDgradSpec

        return DirectNchwDwDgradSpec(problem=problem, **knobs)
    if variant == DIRECT_NCHW_DW_WGRAD:
        from kernels.common.conv_direct_nchw_dw_bwd import DirectNchwDwWgradSpec

        return DirectNchwDwWgradSpec(problem=problem, **knobs)
    if variant in (
        DIRECT_NCHW_PATCH_FWD,
        DIRECT_NCHW_PATCH_DGRAD,
        DIRECT_NCHW_PATCH_WGRAD,
    ):
        from kernels.common import conv_direct_nchw_patch as dnp

        cls = {
            DIRECT_NCHW_PATCH_FWD: dnp.DirectNchwPatchFwdSpec,
            DIRECT_NCHW_PATCH_DGRAD: dnp.DirectNchwPatchDgradSpec,
            DIRECT_NCHW_PATCH_WGRAD: dnp.DirectNchwPatchWgradSpec,
        }[variant]
        return cls(problem=problem, **knobs)
    if variant == "direct_nongrouped":
        return dn.DirectNongroupedConvSpec(
            problem=problem, name="rocke_direct_conv_nongrouped", **knobs
        )
    if variant == DIRECT_GROUPED_HALO:
        return dn.DirectNongroupedConvSpec(
            problem=problem, name="rocke_direct_conv_grouped_halo", **knobs
        )
    if variant == "direct_depthwise":
        return dc.DirectDepthwiseSpec(
            problem=problem, name="rocke_direct_depthwise", **knobs
        )
    if variant == "direct_depthwise_spatial":
        return dc.DirectDepthwiseSpatialSpec(
            problem=problem, name="rocke_direct_depthwise_spatial", **knobs
        )
    if variant == "direct_depthwise_tiled":
        return dc.DirectDepthwiseTiledSpec(
            problem=problem, name="rocke_direct_depthwise_tiled", **knobs
        )
    if variant == DIRECT_DEPTHWISE_TILED_DGRAD:
        return dc.DirectDepthwiseTiledSpec(
            problem=problem, name="rocke_direct_dw_tiled_dgrad", dgrad=True, **knobs
        )
    if variant == DIRECT_DEPTHWISE_SPATIAL_DGRAD:
        return dc.DirectDepthwiseSpatialSpec(
            problem=problem, name="rocke_direct_dw_spatial_dgrad", dgrad=True, **knobs
        )
    if variant == "direct_depthwise_col":
        # The col spec carries its own element type; a binary serves only the
        # dtype it was built for, so it follows the problem's.
        return dc.DirectDepthwiseColSpec(
            problem=problem,
            name="rocke_direct_depthwise_col",
            dtype=problem.dtype,
            **knobs,
        )
    if variant == "direct_depthwise_dgrad":
        return dc.DirectDepthwiseDgradStreamSpec(
            problem=problem, name="rocke_direct_dw_dgrad", **knobs
        )
    if variant == "direct_depthwise_dgrad_win":
        return dc.DirectDepthwiseDgradWindowedSpec(
            problem=problem, name="rocke_direct_dw_dgrad_win", **knobs
        )
    if variant == DIRECT_DEPTHWISE_WIN_FWD:
        return dc.DirectDepthwiseDgradWindowedSpec(
            problem=dc.dw_win_fwd_problem(problem),
            name="rocke_direct_dw_win_fwd",
            mfma=True,
            fwd=True,
            out_stride=problem.stride,
            **knobs,
        )
    if variant == "direct_grouped_dgrad":
        return dc.DirectConvDgradSpec(
            problem=problem, name="rocke_direct_dgrad", **knobs
        )
    if variant == "direct_grouped_dgrad_4c":
        # The forward 4c kernel on the transposed problem (no problem check
        # here: plan_for re-validates the spec on the real shape).
        stage_rows = knobs["stage_rows"]
        return dc.DirectConv4cSpec(
            problem=dc.dgrad_4c_transposed_problem(problem),
            name="rocke_direct_dgrad_4c",
            block_q=knobs["block_q"],
            block_groups=knobs["block_groups"],
            dgrad_fused_weights=True,
            dgrad_weights_lds=knobs["dgrad_weights_lds"],
            stage_rows=stage_rows,
            waves_q=knobs["block_q"] // 4 if stage_rows else 1,
        )
    if variant == "direct_grouped_dgrad_fused":
        # The generic forward kernel on the transposed problem, reading the
        # original weights (no problem check here: plan_for re-validates the
        # spec on the real shape). Every tile carries the row guard: a tile
        # may reach past the image on any problem whose height it does not
        # divide.
        spec = dc.make_dgrad_fprop_spec(
            problem,
            dgrad_fused_weights=True,
            row_guard=True,
            **knobs,
        )
        return replace(spec, name="rocke_direct_dgrad_fused")
    if variant == "direct_grouped_dgrad_mfma":
        fold_k32 = knobs["fold_k32"]
        spec = dc.make_dgrad_fprop_spec(
            problem, **{k: v for k, v in knobs.items() if k != "fold_k32"}
        )
        return replace(spec, fold_k32=fold_k32) if fold_k32 else spec
    if variant == "direct_dgrad_mfma_rtc":
        fold_k32 = knobs["fold_k32"]
        spec = dc.make_dgrad_fprop_spec(
            problem,
            runtime_channels=True,
            **{k: v for k, v in knobs.items() if k != "fold_k32"},
        )
        return replace(spec, fold_k32=fold_k32) if fold_k32 else spec
    if variant == "direct_wgrad":
        return dc.DirectConvWgradSpec(
            problem=problem,
            name="rocke_direct_conv_wgrad",
            runtime_channels=True,
            **knobs,
        )
    if variant == DIRECT_WGRAD_TILED:
        from kernels.common.conv_direct_wgrad_tiled import DirectWgradTiledSpec

        return DirectWgradTiledSpec(
            problem=problem, name="rocke_direct_wgrad_tiled", **knobs
        )
    if variant == "direct_wgrad_dw":
        from kernels.common.conv_direct_dw_wgrad import DwWgradLdsSpec

        return DwWgradLdsSpec(problem=problem, name="rocke_direct_wgrad_dw", **knobs)
    if variant == "direct_wgrad_dw_cols":
        from kernels.common.conv_direct_dw_wgrad import DwWgradColsSpec

        # ``channels`` names the C the binary bakes; the spec reads it off
        # the problem, and direct_spec_for_problem holds the two equal.
        return DwWgradColsSpec(
            problem=problem,
            name="rocke_direct_wgrad_dw_cols",
            **{k: v for k, v in knobs.items() if k != "channels"},
        )
    if variant == "direct_wgrad_gather":
        from kernels.common.conv_direct_wgrad_gather import WgradGatherSpec

        return WgradGatherSpec(
            problem=problem, name="rocke_direct_wgrad_gather", **knobs
        )
    if variant == "direct_wgrad_dw_mfma":
        from kernels.common.conv_direct_dw_wgrad_mfma import DwWgradMfmaSpec

        return DwWgradMfmaSpec(
            problem=problem, name="rocke_direct_wgrad_dw_mfma", **knobs
        )
    if variant == "direct_wgrad_grouped_mfma":
        from kernels.common.conv_direct_grouped_wgrad_mfma import (
            GroupedWgradMfmaSpec,
        )

        return GroupedWgradMfmaSpec(
            problem=problem, name="rocke_direct_wgrad_grouped_mfma", **knobs
        )
    if variant == "direct_wgrad_wmma":
        from kernels.common.conv_direct_wgrad_wmma import DirectWgradWmmaSpec

        return DirectWgradWmmaSpec(
            problem=problem, name="rocke_direct_wgrad_wmma", **knobs
        )
    if variant == "direct_wgrad_grouped_wmma":
        from kernels.common.conv_direct_grouped_wgrad_wmma import (
            GroupedWgradWmmaSpec,
        )

        return GroupedWgradWmmaSpec(
            problem=problem, name="rocke_direct_wgrad_grouped_wmma", **knobs
        )
    if variant == DIRECT_WGRAD_SLAB_FOLD:
        from kernels.common.conv_direct_wgrad_tiled import WgradSlabFoldSpec

        return WgradSlabFoldSpec(name="rocke_direct_wgrad_slab_fold", **knobs)
    if variant == DIRECT_WGRAD_FOLD:
        from kernels.common.conv_direct_dw_wgrad import DwWgradFoldSpec

        return DwWgradFoldSpec(name="rocke_direct_wgrad_fold", **knobs)
    if variant == DIRECT_SPLIT_REDUCE:
        return dn.DirectSplitReduceSpec(dtype=problem.dtype, **knobs)
    if variant == DIRECT_FWD_FLEX_MFMA:
        from kernels.common.conv_direct_fwd_flex_mfma import FwdFlexMfmaSpec

        return FwdFlexMfmaSpec(problem=problem, name="rocke_fwd_flex_mfma", **knobs)
    if variant == DIRECT_DGRAD_FLEX_MFMA:
        from kernels.common.conv_direct_fwd_flex_mfma import FwdFlexMfmaSpec

        return FwdFlexMfmaSpec(
            problem=problem, name="rocke_dgrad_flex_mfma", ds=True, **knobs
        )
    if variant == DIRECT_FWD_RR_MFMA:
        from kernels.common.conv_direct_fwd_rr_mfma import FwdRrMfmaSpec

        return FwdRrMfmaSpec(problem=problem, name="rocke_fwd_rr_mfma", **knobs)
    if variant == DIRECT_FWD_RR_WFMT:
        from kernels.common.conv_direct_fwd_rr_mfma import FwdRrWfmtSpec

        return FwdRrWfmtSpec(problem=problem, name="rocke_fwd_rr_wfmt", **knobs)
    if variant == DIRECT_FWD_TAP1D_MFMA:
        from kernels.common.conv_direct_fwd_tap1d_mfma import FwdTap1dMfmaSpec

        return FwdTap1dMfmaSpec(problem=problem, name="rocke_fwd_tap1d_mfma", **knobs)
    if variant == DIRECT_FWD_ROWSTREAM_MFMA:
        from kernels.common.conv_direct_fwd_rowstream_mfma import FwdRowstreamMfmaSpec

        return FwdRowstreamMfmaSpec(
            problem=problem, name="rocke_fwd_rowstream_mfma", **knobs
        )
    if variant == "direct_wgrad_small_c":
        # Bakes its channel counts: the im2col decode walks the (s, c) run.
        return dc.DirectConvWgradSpec(
            problem=problem,
            name="rocke_direct_conv_wgrad_sc",
            wave_size=32,
            mfma_k=32,
            small_c=True,
            **knobs,
        )
    if variant == "direct_wgrad_small_k":
        # small_c on the swapped problem (see DirectConvWgradSpec.small_k).
        return dc.DirectConvWgradSpec(
            problem=problem,
            name="rocke_direct_conv_wgrad_sk",
            wave_size=32,
            mfma_k=32,
            small_c=True,
            small_k=True,
            **knobs,
        )
    if variant == "direct_depthwise_wgrad":
        return dc.DirectDepthwiseWgradSpec(
            problem=problem, name="rocke_direct_dw_wgrad", **knobs
        )
    if variant == "direct_depthwise_wgrad_wmma":
        from kernels.common.conv_direct_dw_wgrad_wmma import DwWgradWmmaSpec

        return DwWgradWmmaSpec(
            problem=problem, name="rocke_direct_dw_wgrad_wmma", **knobs
        )
    if variant == DIRECT_WGRAD_REDUCE:
        return direct_wgrad_reduce_spec(
            "direct_wgrad", problem, knobs["ws_replicas"], knobs.get("dtype_d", "fp32")
        )
    if variant == DIRECT_WGRAD_WS_REDUCE:
        from kernels.common.conv_wgrad_workspace_reduce import wgrad_reduce_aot_spec

        return wgrad_reduce_aot_spec(problem.dtype, **knobs)
    if variant == DIRECT_DGRAD_TRANSPOSE:
        return dc.DirectTransposeWeightsDgradSpec(problem=problem)
    if variant == DIRECT_DGRAD_REORGANIZE:
        return dc.DirectReorganizeWeightsSpec(problem=problem, **knobs)
    if variant == DIRECT_DGRAD_TRANSPOSE_RTC:
        return dc.DirectTransposeWeightsDgradSpec(
            problem=problem, runtime_channels=True, **knobs
        )
    if variant == DIRECT_DGRAD_REORGANIZE_RTC:
        return dc.DirectReorganizeWeightsSpec(
            problem=problem, runtime_channels=True, **knobs
        )
    raise ValueError(f"unknown direct conv variant {variant!r}")


def dgrad_frag_vgprs(fold_k32: bool, dtype: str, arch: str | None = None) -> int:
    """Registers per lane one preloaded weight fragment of the MFMA dgrad's
    fprop pass holds: a K-atom's 8 (``fold_k32``) or 4 elements per lane, two
    to a register with 16-bit storage and one with fp32 storage (``"fp32"`` /
    ``"tf32"``).

    With ``arch`` given, TF32 on an emulating arch (gfx950: BF16x3) adds the
    fragment's split: the weights are loop-invariant, so the backend keeps
    each one's bf16 "big" and "small" halves live next to it. The halves span
    the emulated atom's fragment -- together as many registers as its eight
    fp32 elements, twice the fragment's own for a K-16 fragment zero-padded to
    the K-32 atom. That is deliberately more than ``nongrouped_live_regs``
    charges (one fragment's worth per operand): the padded half is kept live
    too, and the estimate stays conservative.
    """
    from kernels.common import conv_direct_grouped as dc

    load_vec = 8 if fold_k32 else 4
    regs = load_vec * dc._elem_bytes(dtype) // 4
    if arch is not None and dtype == "tf32":
        try:
            plan = dc._f32_mma_plan(arch, dtype, 16, load_vec)
        except KeyError:
            plan = None
        if plan is not None and not plan[0].is_native:
            op, chunks, _pad = plan
            regs += op.a_frag_len * chunks
    return regs


def dgrad_rtc_vgprs(
    knobs: dict, KH: int, KW: int, dtype: str = "fp16", arch: str | None = None
) -> int:
    """Registers per lane the compute pass of a runtime-channel dgrad binary
    holds in its weights (preloading splits only) and accumulators.

    ``dtype`` is the problem's (the knobs do not name it); ``arch`` adds the
    split of emulated TF32 weights (:func:`dgrad_frag_vgprs`)."""
    acc = (knobs["block_q"] // knobs["waves_q"] // 16) * knobs["m_tiles"] * KH * 4
    if knobs["waves_k"] == 1:
        return acc
    per_wave = knobs["k_atoms"] // knobs["waves_k"]
    frag = dgrad_frag_vgprs(knobs["fold_k32"], dtype, arch)
    return acc + KH * KW * per_wave * knobs["m_tiles"] * frag


def _mfma_preload_budget(dtype: str, knobs: dict) -> int:
    """The preload budget of an MFMA dgrad binary for problem dtype ``dtype``:
    the 16-bit or fp32-storage one, split between the block's waves that
    share a SIMD (more than four halve it)."""
    from kernels.common import conv_direct_grouped as dc

    if dc._elem_bytes(dtype) == 4:
        budget = _MFMA_PRELOAD_F32_VGPR_BUDGET
    else:
        budget = _MFMA_PRELOAD_VGPR_BUDGET
    waves = knobs.get("block_groups", 1) * knobs.get("waves_q", 1) * knobs["waves_k"]
    return budget // -(-waves // 4)


def direct_mfma_knobs_reason(
    problem, knobs: dict, arch: str | None = None
) -> str | None:
    """Constraints of the MFMA dgrad pipeline that its spec cannot see.

    The fprop spec validates K-atoms as ``ceil(cpg/16)``; with ``fold_k32``
    the pass actually runs ``kpg/32`` atoms of 32, and each wave along K
    takes an equal slice, so the split has to divide that count instead.

    With ``waves_k > 1`` the fprop pass preloads its whole weight slice into
    registers and keeps ``KH`` accumulator slots per (Q-subtile, M-tile) on
    top. Past :data:`_MFMA_PRELOAD_VGPR_BUDGET` the kernel sits at the
    512-VGPR ceiling and spills, and comgr's VGPR-to-AGPR spilling there has
    produced a kernel that silently computes the wrong dX (correct at -O1
    and with ``-amdgpu-spill-vgpr-to-agpr=0``). With 16-bit storage no spec
    under the budget spills, so the cut costs no kernel that runs out of
    registers cleanly. The fp32-storage estimate is conservative and also
    drops some binaries that would have compiled without spilling. Weights are counted at the problem's storage width, and with ``arch``
    given with their emulated-TF32 split (:func:`dgrad_frag_vgprs`); fp32
    storage gets the smaller :data:`_MFMA_PRELOAD_F32_VGPR_BUDGET`, and a
    block of more than four waves a share of it (:func:`_mfma_preload_budget`).

    The runtime-channel pipeline (knobs ``k_atoms`` / ``m_tiles``) has a
    narrower cut where a wave covers two Q subtiles (block_q 32): a
    verification of every preloading binary of its gfx950 grid, both dtypes,
    on the dense problem of its tile counts found wrong dX only there, on the
    binaries above :data:`_RTC_WIDE_Q_PRELOAD_VGPR_BUDGET` -- deterministic,
    whether or not the binary spills, and gone at -O1 for most of them, so a
    code generation fault rather than a wrong emission. The block_q 16 binary
    of the same tile counts was correct everywhere and serves the same
    problems.
    """
    if knobs["fold_k32"]:
        if problem.kpg % 32:
            return f"fold_k32 needs kpg % 32 == 0 (got kpg={problem.kpg})"
        n_atoms = problem.kpg // 32
    else:
        n_atoms = (problem.kpg + 15) // 16
    if n_atoms == 0 or n_atoms % knobs["waves_k"]:
        return f"{n_atoms} K-atoms do not split over waves_k={knobs['waves_k']}"
    if knobs["waves_k"] > 1:
        # The fprop pass runs on the transposed problem: it reduces over this
        # kpg and its M-tiles cover this cpg.
        n_m_tiles = (problem.cpg + 15) // 16
        frag_vgprs = dgrad_frag_vgprs(knobs["fold_k32"], problem.dtype, arch)
        weights = (
            problem.KH
            * problem.KW
            * (n_atoms // knobs["waves_k"])
            * n_m_tiles
            * frag_vgprs
        )
        q_subtiles = knobs["block_q"] // knobs.get("waves_q", 1) // 16
        accumulators = q_subtiles * n_m_tiles * problem.KH * 4
        budget = _mfma_preload_budget(problem.dtype, knobs)
        if weights + accumulators > budget:
            return (
                f"preloaded weights ({weights}) + accumulators ({accumulators}) "
                f"VGPRs > {budget}: the kernel would spill"
            )
        if "k_atoms" in knobs and q_subtiles > 1:
            vgprs = dgrad_rtc_vgprs(knobs, problem.KH, problem.KW, problem.dtype, arch)
            if vgprs > _RTC_WIDE_Q_PRELOAD_VGPR_BUDGET:
                return (
                    f"runtime-channel preload of {vgprs} VGPRs over "
                    f"{q_subtiles} Q subtiles > "
                    f"{_RTC_WIDE_Q_PRELOAD_VGPR_BUDGET}: wrong dX on gfx950 "
                    "(take block_q 16)"
                )
    return None


def direct_uses_coalesced_weights(knobs: dict) -> bool:
    """Does the MFMA dgrad's fprop pass read the reorganized weight layout?

    Only when K is split over waves or walked by the runtime K loop; otherwise
    it reads the plain transposed weights and the reorganize pass is skipped.
    """
    return knobs["waves_k"] > 1 or knobs["runtime_k_loop"]


def direct_dgrad_weight_transforms(
    knobs: dict, variant: str = "direct_grouped_dgrad_mfma"
) -> tuple[tuple[str, dict, str, str], ...]:
    """The weight transforms the MFMA dgrad ``variant`` runs before its fprop pass.

    ``(variant, knobs, source, destination)`` per kernel, in launch order, over
    the buffers ``w`` (the KYXC filter), ``ws_t`` and ``ws_coa`` (the scratch
    of :func:`direct_dgrad_workspaces`). The fprop pass reads the last
    destination.
    """
    transpose, reorganize = DIRECT_MFMA_HELPERS[variant]
    passes = [(transpose, {}, "w", "ws_t")]
    if direct_uses_coalesced_weights(knobs):
        passes.append((reorganize, {"fold_k32": knobs["fold_k32"]}, "ws_t", "ws_coa"))
    return tuple(passes)


def direct_dgrad_workspaces(problem, knobs: dict) -> dict[str, int]:
    """Scratch buffer -> bytes of the MFMA dgrad's weight transforms."""
    from kernels.common import conv_direct_grouped as dc

    workspaces = {"ws_t": dc.direct_dgrad_workspace_bytes(problem)}
    if direct_uses_coalesced_weights(knobs):
        workspaces["ws_coa"] = dc.direct_dgrad_coalesced_workspace_bytes(
            problem, fold_k32=knobs["fold_k32"]
        )
    return workspaces


def direct_wgrad_replicas(spec) -> int:
    """Scratch replicas a wgrad ``spec`` writes; 1 means it adds into dW itself."""
    return getattr(spec, "ws_replicas", 1)


def direct_wgrad_reduce_dims(variant: str, problem) -> tuple[int, int, int]:
    """``(wg_M, wg_N, groups)`` of a two-stage wgrad ``variant``'s scratch.

    One slab per replica is dW's own layout: KRSC rows of ``kpg`` by
    ``KH * KW * cpg`` per group, or ``C`` by ``KH * KW`` for the depthwise
    kernels, which index the channel as the row of a single group.
    """
    if variant in ("direct_depthwise_wgrad", "direct_depthwise_wgrad_wmma"):
        return problem.groups, problem.KH * problem.KW, 1
    return problem.kpg, problem.KH * problem.KW * problem.cpg, problem.groups


def direct_wgrad_reduce_spec(
    variant: str, problem, ws_replicas: int, dtype_d: str = "fp32"
):
    """The Stage 2 spec folding ``variant``'s scratch for ``problem`` into dW.

    The fold reads its extents from the kernargs, so its code depends on the
    replica count and ``dtype_d`` alone; the problem sets the launch grid (and
    the name of a fresh build). ``dtype_d`` defaults to fp32, every direct
    wgrad family's own two-stage output; an implicit-GEMM two-stage instance
    instead folds into its native fp16/bf16 dtype and passes it explicitly
    (also stated on the identity's ``dtype_d`` knob -- see
    :func:`kernels.conv.direct_aot_jobs.wgrad_reduce_identity` -- so two
    reduce binaries that read/write different dW widths never share a cache
    entry).
    """
    from kernels.common._conv_implicit_gemm_common import ConvProblem
    from kernels.common.conv_wgrad_workspace_reduce import WgradReduceSpec

    wg_m, wg_n, groups = direct_wgrad_reduce_dims(variant, problem)
    view = ConvProblem(
        N=1, Hi=1, Wi=1, C=wg_n * groups, K=wg_m * groups, Y=1, X=1, groups=groups
    )
    return WgradReduceSpec(
        problem=view,
        dtype_d=dtype_d,
        name="rocke_direct_wgrad_reduce",
        groups=groups,
        ws_replicas=ws_replicas,
    )


def direct_wgrad_workspaces(variant: str, spec) -> dict[str, int]:
    """Scratch buffer -> bytes of a two-stage wgrad ``spec`` (none at R == 1)."""
    replicas = direct_wgrad_replicas(spec)
    if replicas == 1:
        return {}
    wg_m, wg_n, groups = direct_wgrad_reduce_dims(variant, spec.problem)
    return {"ws_wgrad": 4 * groups * replicas * wg_m * wg_n}


def validate_direct_spec(variant: str, spec, arch: str) -> tuple[bool, str]:
    """``(ok, reason)`` for ``spec`` on ``arch``, from the kernel's own validator."""
    from kernels.common import conv_direct_grouped as dc
    from kernels.common import conv_direct_nongrouped as dn

    try:
        if variant in DIRECT_HALO_VARIANTS:
            return dn.is_valid_nongrouped_spec(spec, arch=arch)
        if (
            variant
            in ("direct_grouped", "direct_grouped_dgrad_fused") + DIRECT_MFMA_DGRAD
        ):
            spec.validate()
            return dc.is_valid_spec(spec, arch=arch)
        if variant == "direct_depthwise":
            return dc.is_valid_depthwise_spec(spec, arch=arch)
        if variant == DIRECT_FWD_SMALLC_WMMA:
            from kernels.common.conv_fwd_small_wmma import is_valid_fwd_smallc_spec

            return is_valid_fwd_smallc_spec(spec, arch=arch)
        if variant == DIRECT_FWD_SMALLC_MFMA:
            from kernels.common.conv_fwd_small_mfma import (
                is_valid_fwd_smallc_mfma_spec,
            )

            return is_valid_fwd_smallc_mfma_spec(spec, arch=arch)
        if variant == DIRECT_FWD_SMALLK_MFMA:
            from kernels.common.conv_fwd_small_mfma import (
                is_valid_fwd_smallk_mfma_spec,
            )

            return is_valid_fwd_smallk_mfma_spec(spec, arch=arch)
        if variant == DIRECT_FWD_PP_MFMA:
            from kernels.common.conv_direct_fwd_pp_mfma import (
                is_valid_fwd_pp_mfma_spec,
            )

            return is_valid_fwd_pp_mfma_spec(spec, arch=arch)
        if variant == DIRECT_FWD_SMALLK_WMMA:
            from kernels.common.conv_fwd_small_wmma import is_valid_fwd_smallk_spec

            return is_valid_fwd_smallk_spec(spec, arch=arch)
        if variant == DIRECT_DW_FWD_WMMA:
            from kernels.common.conv_direct_dw_fwd_wmma import is_valid_dw_fwd_wmma_spec

            return is_valid_dw_fwd_wmma_spec(spec, arch=arch)
        if variant == DIRECT_FWD_GSTREAM_WMMA:
            from kernels.common.conv_direct_fwd_gstream_wmma import (
                is_valid_fwd_gstream_spec,
            )

            return is_valid_fwd_gstream_spec(spec, arch=arch)
        if variant == DIRECT_FWD_TAPOUTER_WMMA:
            from kernels.common.conv_direct_fwd_tapouter_wmma import (
                is_valid_tapouter_spec,
            )

            return is_valid_tapouter_spec(spec, arch=arch)
        if variant in ("direct_depthwise_spatial", DIRECT_DEPTHWISE_SPATIAL_DGRAD):
            return dc.is_valid_depthwise_spatial_spec(spec, arch=arch)
        if variant in ("direct_depthwise_tiled", DIRECT_DEPTHWISE_TILED_DGRAD):
            return dc.is_valid_depthwise_tiled_spec(spec, arch=arch)
        if variant == "direct_depthwise_col":
            spec.validate()
            return dc.is_valid_depthwise_col_spec(spec, arch=arch)
        if variant == "direct_depthwise_dgrad":
            return dc.is_valid_depthwise_dgrad_stream_spec(spec, arch=arch)
        if variant in ("direct_depthwise_dgrad_win", DIRECT_DEPTHWISE_WIN_FWD):
            return dc.is_valid_depthwise_dgrad_win_spec(spec, arch=arch)
        if variant == "direct_grouped_dgrad":
            return dc.is_valid_dgrad_spec(spec, arch=arch)
        if variant == DIRECT_DGRAD_WMMA:
            from kernels.common.conv_direct_dgrad_wmma import is_valid_dgrad_wmma_spec

            return is_valid_dgrad_wmma_spec(spec, arch=arch)
        if variant == "direct_grouped_dgrad_4c":
            spec.validate()
            return dc.is_valid_spec_4c(spec, arch=arch)
        if variant == DIRECT_DGRAD_PP_MFMA:
            from kernels.common.conv_direct_dgrad_pp_mfma import (
                is_valid_dgrad_pp_mfma_spec,
            )

            return is_valid_dgrad_pp_mfma_spec(spec, arch=arch)
        if variant == DIRECT_DGRAD_PATCH_WMMA:
            from kernels.common.conv_dgrad_patch_wmma import is_valid_dgrad_patch_spec

            return is_valid_dgrad_patch_spec(spec, arch=arch)
        if variant == DIRECT_DGRAD_SMALLC_WMMA:
            from kernels.common.conv_dgrad_smallc_wmma import (
                is_valid_dgrad_smallc_spec,
            )

            return is_valid_dgrad_smallc_spec(spec, arch=arch)
        if variant == DIRECT_DGRAD_SMALLC_MFMA:
            from kernels.common.conv_dgrad_smallc_mfma import (
                is_valid_dgrad_smallc_mfma_spec,
            )

            return is_valid_dgrad_smallc_mfma_spec(spec, arch=arch)
        if variant == DIRECT_FWD_WMMA:
            from kernels.common.conv_direct_fwd_wmma import is_valid_fwd_wmma_spec

            return is_valid_fwd_wmma_spec(spec, arch=arch)
        if variant in ("direct_wgrad", "direct_wgrad_small_c", "direct_wgrad_small_k"):
            spec.validate()
            return dc.is_valid_wgrad_spec(spec, arch=arch)
        if variant == DIRECT_WGRAD_TILED:
            from kernels.common.conv_direct_wgrad_tiled import is_valid_wgrad_tiled_spec

            return is_valid_wgrad_tiled_spec(spec, arch=arch)
        if variant == "direct_wgrad_dw":
            from kernels.common.conv_direct_dw_wgrad import is_valid_dw_wgrad_lds_spec

            return is_valid_dw_wgrad_lds_spec(spec, arch=arch)
        if variant == "direct_wgrad_dw_cols":
            from kernels.common.conv_direct_dw_wgrad import is_valid_dw_wgrad_cols_spec

            return is_valid_dw_wgrad_cols_spec(spec, arch=arch)
        if variant == "direct_wgrad_gather":
            from kernels.common.conv_direct_wgrad_gather import (
                is_valid_wgrad_gather_spec,
            )

            return is_valid_wgrad_gather_spec(spec, arch=arch)
        if variant == "direct_wgrad_dw_mfma":
            from kernels.common.conv_direct_dw_wgrad_mfma import (
                is_valid_dw_wgrad_mfma_spec,
            )

            return is_valid_dw_wgrad_mfma_spec(spec, arch=arch)
        if variant == "direct_wgrad_grouped_mfma":
            from kernels.common.conv_direct_grouped_wgrad_mfma import (
                is_valid_grouped_wgrad_mfma_spec,
            )

            return is_valid_grouped_wgrad_mfma_spec(spec, arch=arch)
        if variant == "direct_wgrad_wmma":
            from kernels.common.conv_direct_wgrad_wmma import (
                is_valid_direct_wgrad_wmma_spec,
            )

            return is_valid_direct_wgrad_wmma_spec(spec, arch=arch)
        if variant == "direct_wgrad_grouped_wmma":
            from kernels.common.conv_direct_grouped_wgrad_wmma import (
                is_valid_grouped_wgrad_wmma_spec,
            )

            return is_valid_grouped_wgrad_wmma_spec(spec, arch=arch)
        if variant == "direct_depthwise_wgrad":
            spec.validate()
            return dc.is_valid_depthwise_wgrad_spec(spec, arch=arch)
        if variant == "direct_depthwise_wgrad_wmma":
            from kernels.common.conv_direct_dw_wgrad_wmma import (
                is_valid_dw_wgrad_wmma_spec,
            )

            return is_valid_dw_wgrad_wmma_spec(spec, arch=arch)
        if variant in _HELPERS or variant in (
            DIRECT_WGRAD_REDUCE,
            DIRECT_WGRAD_WS_REDUCE,
        ):
            return True, "ok"
        if variant == DIRECT_SPLIT_REDUCE:
            spec.validate()
            return True, "ok"
        if variant in (DIRECT_FWD_FLEX_MFMA, DIRECT_DGRAD_FLEX_MFMA):
            from kernels.common.conv_direct_fwd_flex_mfma import fwd_flex_mfma_reason

            why = fwd_flex_mfma_reason(spec, arch)
            return why is None, why or "ok"
        if variant == DIRECT_FWD_RR_MFMA:
            from kernels.common.conv_direct_fwd_rr_mfma import fwd_rr_mfma_reason

            why = fwd_rr_mfma_reason(spec, arch)
            return why is None, why or "ok"
        if variant == DIRECT_FWD_RR_WFMT:
            from kernels.common.conv_direct_fwd_rr_mfma import fwd_rr_wfmt_reason

            why = fwd_rr_wfmt_reason(spec, arch)
            return why is None, why or "ok"
        if variant == DIRECT_FWD_TAP1D_MFMA:
            from kernels.common.conv_direct_fwd_tap1d_mfma import fwd_tap1d_mfma_reason

            why = fwd_tap1d_mfma_reason(spec, arch)
            return why is None, why or "ok"
        if variant == DIRECT_FWD_ROWSTREAM_MFMA:
            from kernels.common.conv_direct_fwd_rowstream_mfma import (
                fwd_rowstream_mfma_reason,
            )

            why = fwd_rowstream_mfma_reason(spec, arch)
            return why is None, why or "ok"
        if variant in (DIRECT_NCHW_FWD, DIRECT_NCHW_DGRAD_FPROP):
            from kernels.common.conv_direct_nchw_fwd import (
                is_valid_direct_nchw_fwd_spec,
            )

            return is_valid_direct_nchw_fwd_spec(spec, arch=arch)
        if variant == DIRECT_NCHW_DGRAD:
            from kernels.common.conv_direct_nchw_dgrad import (
                is_valid_direct_nchw_dgrad_spec,
            )

            return is_valid_direct_nchw_dgrad_spec(spec, arch=arch)
        if variant == DIRECT_NCHW_WGRAD:
            from kernels.common.conv_direct_nchw_wgrad import (
                is_valid_direct_nchw_wgrad_spec,
            )

            return is_valid_direct_nchw_wgrad_spec(spec, arch=arch)
        if variant == DIRECT_NCHW_DW_FWD:
            from kernels.common.conv_direct_nchw_dw_fwd import (
                is_valid_direct_nchw_dw_fwd_spec,
            )

            return is_valid_direct_nchw_dw_fwd_spec(spec, arch=arch)
        if variant in (DIRECT_NCHW_DW_DGRAD, DIRECT_NCHW_DW_WGRAD):
            from kernels.common.conv_direct_nchw_dw_bwd import (
                is_valid_direct_nchw_dw_dgrad_spec,
                is_valid_direct_nchw_dw_wgrad_spec,
            )

            if variant == DIRECT_NCHW_DW_DGRAD:
                return is_valid_direct_nchw_dw_dgrad_spec(spec, arch=arch)
            return is_valid_direct_nchw_dw_wgrad_spec(spec, arch=arch)
        if variant in (
            DIRECT_NCHW_PATCH_FWD,
            DIRECT_NCHW_PATCH_DGRAD,
            DIRECT_NCHW_PATCH_WGRAD,
        ):
            from kernels.common import conv_direct_nchw_patch as dnp

            return {
                DIRECT_NCHW_PATCH_FWD: dnp.is_valid_direct_nchw_patch_fwd_spec,
                DIRECT_NCHW_PATCH_DGRAD: dnp.is_valid_direct_nchw_patch_dgrad_spec,
                DIRECT_NCHW_PATCH_WGRAD: dnp.is_valid_direct_nchw_patch_wgrad_spec,
            }[variant](spec, arch=arch)
    except ValueError as e:
        return False, str(e)
    raise ValueError(f"unknown direct conv variant {variant!r}")


def select_direct_kernel_builder(variant: str, spec, arch: str):
    """The ``KernelDef`` of ``variant`` for ``spec`` (validated by the caller).

    Named away from the ``build_*`` prefix on purpose: this is a dispatch
    helper over the real per-variant builders below, not a builder itself --
    ``test_builder_signature_contract.py`` scans every ``build_*`` top-level
    function for the ``(spec, arch)`` builder signature, and this one takes
    an extra ``variant``.
    """
    from kernels.common import conv_dgrad_patch_wmma as dpw
    from kernels.common import conv_dgrad_smallc_mfma as dsm
    from kernels.common import conv_dgrad_smallc_wmma as dsw
    from kernels.common import conv_direct_dgrad_pp_mfma as dpp
    from kernels.common import conv_direct_dgrad_wmma as dwm
    from kernels.common import conv_direct_dw_fwd_wmma as dfw
    from kernels.common import conv_direct_fwd_flex_mfma as ffx
    from kernels.common import conv_direct_fwd_tap1d_mfma as ft1d
    from kernels.common import conv_direct_fwd_rowstream_mfma as frs
    from kernels.common import conv_direct_fwd_gstream_wmma as fgs
    from kernels.common import conv_direct_fwd_pp_mfma as fpp
    from kernels.common import conv_direct_fwd_rr_mfma as frr
    from kernels.common import conv_direct_fwd_tapouter_wmma as ft
    from kernels.common import conv_direct_nchw_fwd as dnf
    from kernels.common import conv_direct_nchw_dgrad as dnd
    from kernels.common import conv_direct_nchw_wgrad as dnw
    from kernels.common import conv_direct_nchw_dw_fwd as dndw
    from kernels.common import conv_direct_nchw_dw_bwd as dndwb
    from kernels.common import conv_direct_nchw_patch as dnp
    from kernels.common import conv_direct_dw_wgrad as dw
    from kernels.common import conv_direct_dw_wgrad_mfma as dwmf
    from kernels.common import conv_direct_fwd_wmma as fw
    from kernels.common import conv_direct_grouped as dc
    from kernels.common import conv_direct_grouped_wgrad_mfma as gwm
    from kernels.common import conv_direct_grouped_wgrad_wmma as gww
    from kernels.common import conv_direct_wgrad_wmma as dww
    from kernels.common import conv_direct_dw_wgrad_wmma as dww_dw
    from kernels.common import conv_direct_nongrouped as dn
    from kernels.common import conv_direct_wgrad_gather as wg
    from kernels.common import conv_direct_wgrad_tiled as wt
    from kernels.common import conv_fwd_small_mfma as fsm
    from kernels.common import conv_fwd_small_wmma as fs
    from kernels.common.conv_wgrad_workspace_reduce import (
        build_conv_wgrad_workspace_reduce,
    )

    builders = {
        DIRECT_DGRAD_WMMA: dwm.build_direct_dgrad_wmma,
        DIRECT_DGRAD_PP_MFMA: dpp.build_dgrad_pp_mfma,
        DIRECT_DGRAD_PATCH_WMMA: dpw.build_dgrad_patch_wmma,
        DIRECT_DGRAD_SMALLC_WMMA: dsw.build_dgrad_smallc_wmma,
        DIRECT_DGRAD_SMALLC_MFMA: dsm.build_dgrad_smallc_mfma,
        DIRECT_FWD_WMMA: fw.build_direct_fwd_wmma,
        DIRECT_FWD_SMALLC_WMMA: fs.build_fwd_smallc_wmma,
        DIRECT_FWD_SMALLC_MFMA: fsm.build_fwd_smallc_mfma,
        DIRECT_FWD_SMALLK_MFMA: fsm.build_fwd_smallk_mfma,
        DIRECT_FWD_PP_MFMA: fpp.build_fwd_pp_mfma,
        DIRECT_FWD_SMALLK_WMMA: fs.build_fwd_smallk_wmma,
        DIRECT_DW_FWD_WMMA: dfw.build_dw_fwd_wmma,
        DIRECT_FWD_GSTREAM_WMMA: fgs.build_fwd_gstream_wmma,
        DIRECT_FWD_TAPOUTER_WMMA: ft.build_direct_fwd_tapouter_wmma,
        DIRECT_NCHW_FWD: dnf.build_direct_conv_nchw_fwd,
        DIRECT_NCHW_DGRAD_FPROP: dnf.build_direct_conv_nchw_fwd,
        DIRECT_NCHW_DGRAD: dnd.build_direct_conv_nchw_dgrad,
        DIRECT_NCHW_WGRAD: dnw.build_direct_conv_nchw_wgrad,
        DIRECT_NCHW_DW_FWD: dndw.build_direct_conv_nchw_dw_fwd,
        DIRECT_NCHW_DW_DGRAD: dndwb.build_direct_conv_nchw_dw_dgrad,
        DIRECT_NCHW_DW_WGRAD: dndwb.build_direct_conv_nchw_dw_wgrad,
        DIRECT_NCHW_PATCH_FWD: dnp.build_direct_conv_nchw_patch_fwd,
        DIRECT_NCHW_PATCH_DGRAD: dnp.build_direct_conv_nchw_patch_dgrad,
        DIRECT_NCHW_PATCH_WGRAD: dnp.build_direct_conv_nchw_patch_wgrad,
        DIRECT_WGRAD_TILED: wt.build_direct_wgrad_tiled,
        "direct_wgrad_dw": dw.build_dw_wgrad_lds,
        "direct_wgrad_dw_cols": dw.build_dw_wgrad_cols,
        "direct_wgrad_gather": wg.build_wgrad_gather,
        "direct_wgrad_dw_mfma": dwmf.build_dw_wgrad_mfma,
        "direct_wgrad_grouped_mfma": gwm.build_grouped_wgrad_mfma,
        "direct_wgrad_grouped_wmma": gww.build_grouped_wgrad_wmma,
        "direct_wgrad_wmma": dww.build_direct_wgrad_wmma,
        DIRECT_WGRAD_FOLD: dw.build_dw_wgrad_fold,
        DIRECT_WGRAD_SLAB_FOLD: wt.build_wgrad_slab_fold,
        "direct_grouped": dc.build_direct_conv,
        "direct_nongrouped": dn.build_direct_conv_nongrouped,
        DIRECT_GROUPED_HALO: dn.build_direct_conv_nongrouped,
        "direct_grouped_dgrad_mfma": dc.build_direct_conv,
        "direct_dgrad_mfma_rtc": dc.build_direct_conv,
        "direct_depthwise": dc.build_direct_depthwise,
        "direct_depthwise_spatial": dc.build_direct_depthwise_spatial,
        DIRECT_DEPTHWISE_SPATIAL_DGRAD: dc.build_direct_depthwise_spatial,
        "direct_depthwise_tiled": dc.build_direct_depthwise_tiled,
        DIRECT_DEPTHWISE_TILED_DGRAD: dc.build_direct_depthwise_tiled,
        "direct_depthwise_col": dc.build_direct_depthwise_col,
        "direct_depthwise_dgrad": dc.build_direct_depthwise_dgrad_streaming,
        "direct_depthwise_dgrad_win": dc.build_direct_depthwise_dgrad_windowed,
        DIRECT_DEPTHWISE_WIN_FWD: dc.build_direct_depthwise_dgrad_windowed,
        "direct_grouped_dgrad": dc.build_direct_conv_dgrad,
        "direct_grouped_dgrad_4c": dc.build_direct_conv_4c,
        "direct_grouped_dgrad_fused": dc.build_direct_conv,
        "direct_wgrad": dc.build_direct_conv_wgrad,
        "direct_wgrad_small_c": dc.build_direct_conv_wgrad,
        "direct_wgrad_small_k": dc.build_direct_conv_wgrad,
        "direct_depthwise_wgrad": dc.build_direct_depthwise_wgrad,
        "direct_depthwise_wgrad_wmma": dww_dw.build_dw_wgrad_wmma,
        DIRECT_WGRAD_REDUCE: build_conv_wgrad_workspace_reduce,
        DIRECT_WGRAD_WS_REDUCE: build_conv_wgrad_workspace_reduce,
        DIRECT_DGRAD_TRANSPOSE: dc.build_direct_transpose_weights_dgrad,
        DIRECT_DGRAD_REORGANIZE: dc.build_direct_reorganize_weights,
        DIRECT_DGRAD_TRANSPOSE_RTC: dc.build_direct_transpose_weights_dgrad,
        DIRECT_DGRAD_REORGANIZE_RTC: dc.build_direct_reorganize_weights,
        DIRECT_SPLIT_REDUCE: dn.build_direct_conv_split_reduce,
        DIRECT_FWD_FLEX_MFMA: ffx.build_fwd_flex_mfma,
        DIRECT_DGRAD_FLEX_MFMA: ffx.build_fwd_flex_mfma,
        DIRECT_FWD_RR_MFMA: frr.build_fwd_rr_mfma,
        DIRECT_FWD_RR_WFMT: frr.build_fwd_rr_wfmt,
        DIRECT_FWD_TAP1D_MFMA: ft1d.build_fwd_tap1d_mfma,
        DIRECT_FWD_ROWSTREAM_MFMA: frs.build_fwd_rowstream_mfma,
    }
    return builders[variant](spec, arch=arch)


def direct_entry_wave_reason(
    variant: str, identity_wave_size: int, meta: dict, knobs: dict
) -> str | None:
    """Why a cached binary of ``variant``/``knobs`` cannot launch at its
    identity's wave size, or ``None`` when it can.

    The launch geometry of a kernel whose spec takes the target's wave size
    (:func:`direct_spec_takes_target_wave`) follows the spec's ``wave_size``
    (block size, channels per block), so it has to be the one the binary was
    built with. The build records it as ``spec_wave_size``; an entry without
    it predates the record and is taken as built at the wave64 spec default,
    whatever wave size its identity says (so a wave32 entry is rebuilt).
    """
    if not direct_spec_takes_target_wave(variant, knobs):
        return None
    built = meta.get("spec_wave_size", 64)
    if built != identity_wave_size:
        return (
            f"cache entry was built at wave_size {built}, its identity says "
            f"{identity_wave_size} (rebuild the cache with --compile-all)"
        )
    return None


def direct_spec_for_problem(
    variant: str, problem, knobs: dict, arch: str, wave_size: int = 64
) -> tuple[object | None, str]:
    """``(spec, "ok")`` when a binary of ``variant``/``knobs`` serves ``problem``.

    The capability match
    (:func:`kernels.conv.kernel_identity.identity_supports_problem`)
    is necessary but not sufficient: tuning knobs have shape rules of their
    own (groups divisible by block_groups, a persistent grid's cell budget,
    ...). The spec is rebuilt on the real problem and run through the kernel's
    own validator, so a binary is only offered where a fresh build would accept
    the shape too. The returned spec is the one its launch geometry comes from.
    ``wave_size`` is the binary's (its identity's). Returns ``(None, why)``
    otherwise.
    """
    if getattr(problem, "pad_w", -1) < -1:
        return None, f"pad_w must be -1 (PAD) or at least 0 (got {problem.pad_w})"
    if (
        getattr(problem, "PAD_W", problem.PAD) != problem.PAD
        and variant not in PER_AXIS_PAD_VARIANTS
    ):
        return None, (
            f"one padding for both axes (only {', '.join(PER_AXIS_PAD_VARIANTS)} "
            "take a column padding of their own)"
        )
    if variant in DIRECT_MFMA_DGRAD:
        why = direct_mfma_knobs_reason(problem, knobs, arch)
        if why:
            return None, why
    if variant == "direct_wgrad_dw_cols" and knobs["channels"] != problem.groups:
        return None, (
            f"binary bakes C={knobs['channels']}, problem has C={problem.groups}"
        )
    spec = make_direct_spec(variant, problem, knobs, wave_size)
    ok, why = validate_direct_spec(variant, spec, arch)
    if not ok:
        return None, why
    if variant == "direct_wgrad":
        # As the JIT sweep: no C tile wider than the problem's channels, so no
        # wave stages and multiplies only channels the epilogue then drops.
        c_tiles = -(-problem.cpg // spec.wave_tile_c)
        if spec.waves_c > c_tiles:
            return None, (
                f"waves_c={spec.waves_c} exceeds the {c_tiles} channel tile(s) "
                f"of cpg={problem.cpg}"
            )
    if variant in DIRECT_HALO_VARIANTS:
        # A binary serves every width, but only the widths a sweep for this
        # shape would try are offered, so no binary spends MFMA work past the
        # image edge when one that does not exists.
        from kernels.common.conv_direct_nongrouped import tile_w_candidates

        widths = tile_w_candidates(problem.Wo, spec.atom_tile)
        if spec.tile_w not in widths:
            return None, (
                f"tile_w={spec.tile_w} does not fit Wo={problem.Wo} "
                f"(widths tried for it: {widths})"
            )
    if variant == DIRECT_DGRAD_WMMA:
        # A binary serves every extent and channel count, but is only offered
        # where at least half of its padded tile grid is real work.
        from kernels.common.conv_direct_dgrad_wmma import dgrad_wmma_tile_efficiency

        eff = dgrad_wmma_tile_efficiency(spec)
        if eff < 0.5:
            return None, f"tile efficiency {eff:.2f} < 0.5 on this shape"
    if variant == DIRECT_DGRAD_PP_MFMA:
        from kernels.common.conv_direct_dgrad_pp_mfma import (
            dgrad_pp_mfma_tile_efficiency,
        )

        eff = dgrad_pp_mfma_tile_efficiency(spec)
        if eff < 0.5:
            return None, f"tile efficiency {eff:.2f} < 0.5 on this shape"
    if variant == DIRECT_DGRAD_PATCH_WMMA:
        from kernels.common.conv_dgrad_patch_wmma import dgrad_patch_tile_efficiency

        eff = dgrad_patch_tile_efficiency(spec)
        if eff < 0.5:
            return None, f"tile efficiency {eff:.2f} < 0.5 on this shape"
    if variant == DIRECT_DGRAD_SMALLC_WMMA:
        from kernels.common.conv_dgrad_smallc_wmma import dgrad_smallc_tile_efficiency

        eff = dgrad_smallc_tile_efficiency(spec)
        if eff < 0.5:
            return None, f"tile efficiency {eff:.2f} < 0.5 on this shape"
    if variant == DIRECT_DGRAD_SMALLC_MFMA:
        from kernels.common.conv_dgrad_smallc_mfma import (
            dgrad_smallc_mfma_tile_efficiency,
        )

        eff = dgrad_smallc_mfma_tile_efficiency(spec)
        if eff < 0.5:
            return None, f"tile efficiency {eff:.2f} < 0.5 on this shape"
    if variant == DIRECT_FWD_WMMA:
        # A binary serves every extent and channel count, but is only offered
        # where at least half of its padded tile grid is real work.
        from kernels.common.conv_direct_fwd_wmma import fwd_wmma_tile_efficiency

        eff = fwd_wmma_tile_efficiency(spec)
        if eff < 0.5:
            return None, f"tile efficiency {eff:.2f} < 0.5 on this shape"
    if variant == DIRECT_FWD_GSTREAM_WMMA:
        # As direct_fwd_wmma: only where half of the padded pixel grid is real.
        from kernels.common.conv_direct_fwd_gstream_wmma import (
            fwd_gstream_tile_efficiency,
        )

        eff = fwd_gstream_tile_efficiency(spec)
        if eff < 0.5:
            return None, f"tile efficiency {eff:.2f} < 0.5 on this shape"
    if variant == DIRECT_FWD_TAPOUTER_WMMA:
        from kernels.common.conv_direct_fwd_tapouter_wmma import (
            tapouter_tile_efficiency,
        )

        eff = tapouter_tile_efficiency(spec)
        if eff < 0.5:
            return None, f"tile efficiency {eff:.2f} < 0.5 on this shape"
    if variant == DIRECT_GROUPED_HALO and spec.tile_k > spec.merged_k:
        return None, (
            f"tile_k={spec.tile_k} exceeds the {spec.merged_k} output channels "
            f"of a merged block"
        )
    if variant in (DIRECT_FWD_SMALLC_WMMA, DIRECT_FWD_SMALLK_WMMA):
        # A binary serves every extent, but is only offered where at least
        # half of its padded tile grid is real work, and (small C) where its
        # output-channel block is not mostly past K.
        from kernels.common import conv_fwd_small_wmma as fs

        eff = (
            fs.fwd_smallc_tile_efficiency(spec)
            if variant == DIRECT_FWD_SMALLC_WMMA
            else fs.fwd_smallk_tile_efficiency(spec)
        )
        if eff < 0.5:
            return None, f"tile efficiency {eff:.2f} < 0.5 on this shape"
        if variant == DIRECT_FWD_SMALLC_WMMA and spec.block_k > 2 * problem.kpg:
            return None, (
                f"block_k={spec.block_k} is over twice the {problem.kpg} output "
                f"channels"
            )
    if variant == DIRECT_FWD_PP_MFMA:
        from kernels.common.conv_direct_fwd_pp_mfma import fwd_pp_mfma_tile_efficiency

        eff = fwd_pp_mfma_tile_efficiency(spec)
        if eff < 0.5:
            return None, f"tile efficiency {eff:.2f} < 0.5 on this shape"
    if variant == DIRECT_FWD_SMALLK_MFMA:
        from kernels.common.conv_fwd_small_mfma import fwd_smallk_mfma_tile_efficiency

        eff = fwd_smallk_mfma_tile_efficiency(spec)
        if eff < 0.5:
            return None, f"tile efficiency {eff:.2f} < 0.5 on this shape"
    if variant == DIRECT_FWD_SMALLC_MFMA:
        # As for the WMMA form: offered where at least half of the padded tile
        # grid is real work and the output-channel block is not mostly past K.
        from kernels.common.conv_fwd_small_mfma import fwd_smallc_mfma_tile_efficiency

        eff = fwd_smallc_mfma_tile_efficiency(spec)
        if eff < 0.5:
            return None, f"tile efficiency {eff:.2f} < 0.5 on this shape"
        if spec.block_k > 2 * problem.kpg:
            return None, (
                f"block_k={spec.block_k} is over twice the {problem.kpg} output "
                f"channels"
            )
    return spec, "ok"


def direct_wgrad_fold_knobs(variant: str, KH: int, KW: int, cpg: int) -> dict:
    """Knobs of the fold a partial-slot wgrad ``variant`` runs after its pass.

    ``taps`` is the dW extent per output channel: ``KH * KW`` for depthwise,
    ``KH * KW * cpg`` for the dense gather, the grouped MFMA and the native-NCHW
    patch kernels (cpg baked).
    """
    if variant not in DIRECT_WGRAD_FOLDED:
        raise ValueError(f"{variant!r} does not fold partial slots")
    per_channel = variant in (
        "direct_wgrad_gather",
        "direct_wgrad_grouped_mfma",
        "direct_wgrad_grouped_wmma",
        DIRECT_NCHW_PATCH_WGRAD,
    )
    taps = KH * KW * (cpg if per_channel else 1)
    if variant == "direct_wgrad_grouped_wmma":
        # Few outputs over hundreds of partitions: narrower, deeper blocks.
        return {"taps": taps, "cols": 32, "slices": 32, "unroll": 8}
    return {"taps": taps}
