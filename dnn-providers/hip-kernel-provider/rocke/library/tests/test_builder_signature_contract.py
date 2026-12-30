# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Structural guard for the builder-signature contract (see rocke/AGENTS.md
# "Hard rules" and platform/dsl_docs/development/extending.md 3.6):
#
#     a builder takes the spec and the arch, and nothing else
#
# Concretely: every `build_*` defined under `library/kernels/` must accept
# `arch`, and must accept no parameter other than `spec` and `arch`. An
# arch-specific knob belongs in the spec dataclass -- as a field on an
# arch-specific subclass if it only applies to one arch -- never as a third
# builder parameter.
#
# Why this is worth a test rather than a convention:
#
# A builder that grows an extra parameter still works perfectly for everyone
# calling it by hand. It only breaks the machinery that has to describe a
# kernel WITHOUT calling it -- the descriptor format, and the packager that
# hydrates a spec from that descriptor. Those live downstream, so the failure
# surfaces as "this arch needs its own file format", months later, far from the
# commit that caused it. `gfx942`'s `build_attention_dense(spec, tuning, *,
# arch)` is exactly that story. This test moves the failure to authoring time,
# in rocke's own CI, on the commit that introduces it.
#
# The walk is over SUBMODULES, not over the top-level `kernels` namespace, on
# purpose: re-exporting a builder in `kernels/__init__.py` is optional, so a
# namespace-only walk would let a new builder in a new file escape the contract
# simply by not being re-exported.
#
# There is no allowlist. Every builder under `library/kernels/` satisfies the
# contract today, including the arch-neutral `attention_unified` ones: a builder
# that ignores `arch` still takes it, so a descriptor can name a target without
# calling the builder.
#
# The second half of this file guards the OTHER way a descriptor breaks. Holding
# the signature fixed is only half the contract: the descriptor stores the spec's
# fields, and the packager hydrates the spec back out of them --
# `Gfx942AttentionDenseSpec(**fields_from_the_file)`. A descriptor written today
# lists only the fields that existed the day it was written, so a spec field
# added later without a default makes that call raise `TypeError: missing
# required argument` for every descriptor already in the wild. `REQUIRED_FIELDS`
# freezes the set that is allowed to be mandatory -- the problem shape -- so a
# new tuning knob has to arrive defaulted. Python's own "non-default argument
# follows default argument" error is no substitute: it catches a non-defaulted
# field appended after the defaulted ones, not one inserted before them.

from __future__ import annotations

import dataclasses
import importlib
import inspect
import pkgutil
import typing

import kernels
import pytest

from .contracts.builder_surface import (
    UPDATE_COMMAND,
    load_snapshot,
    required_spec_fields,
)

ALLOWED_PARAMS = {"spec", "arch"}

# Fields a spec is allowed to demand at construction time, frozen per class.
#
# These are problem-shape fields: a descriptor cannot omit them, because without
# them there is no kernel to describe. Everything else must carry a default, so
# that a descriptor written before the field existed still hydrates.
#
# Adding a required field here is not a rubber stamp -- it invalidates every
# descriptor and AOT pack already produced for that spec. Prefer a default. A
# default of `None` meaning "resolve through the shipping policy" is the strongest
# form: a descriptor that omits the field then auto-tracks whatever ships, rather
# than freezing the value that happened to be the default the day it was written.
#
# The specs of the builders pinned in contracts/builder_surface.json are not
# listed here: that snapshot already records which of their fields are required,
# and `_snapshot_required_fields` reads the frozen set from it.
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    # The additive-bias conversion kernel: its one field defaults.
    "kernels.common._attention_bias_convert.BiasConvertSpec": (),
    "kernels.common._fmha_common.FmhaCommonSpec": ("shape",),
    "kernels.common._fmha_common.FmhaShape": (
        "head_size",
        "num_kv_heads",
        "num_query_heads",
    ),
    # Layout-general attention backward: only the head size is problem shape.
    "kernels.common.attention_bwd.AttnBwdSpec": ("head_size",),
    "kernels.common.attention_bwd_aux.AttnBwdAuxSpec": ("head_size",),
    "kernels.common.attention_bwd_dq.AttnBwdDqSpec": ("head_size",),
    # Dense backward split dQ kernel: the dense problem shape (batch is a
    # runtime kernarg); its dQ tuning rides in the defaulted ``dq`` field.
    "kernels.common.attention_dense_bwd_dq.AttentionDenseBwdDqSpec": (
        "head_size",
        "num_kv_heads",
        "num_query_heads",
        "seqlen_kv",
        "seqlen_q",
    ),
    "kernels.common.attention_bwd_unified.AttnBwdUnifiedSpec": ("head_size",),
    "kernels.common.attention_unified.UnifiedAttention2DSpec": ("problem",),
    "kernels.common.attention_unified.UnifiedAttention3DSpec": ("problem",),
    "kernels.common.attention_unified.UnifiedAttentionProblem": (
        "block_size",
        "dtype",
        "head_size",
        "max_seqlen_k",
        "max_seqlen_q",
        "num_kv_heads",
        "num_query_heads",
        "num_seqs",
        "total_q",
    ),
    "kernels.common.attention_unified.UnifiedAttentionReduceSpec": (
        "num_segments",
        "problem",
    ),
    "kernels.common.fmha_appendkv.FmhaAppendKvSpec": ("batch", "common"),
    "kernels.common.fmha_bwd.FmhaBwdSpec": ("common", "seqlen_k", "seqlen_q"),
    "kernels.common.fmha_fwd_fp8.FmhaFwdFp8Spec": ("common",),
    "kernels.common.fmha_head_grouping.FmhaFwdHeadGroupingSpec": (
        "common",
        "seqlen_k",
        "seqlen_q",
    ),
    "kernels.common.fmha_mfma.FmhaMfmaSpec": ("common", "seqlen_k", "seqlen_q"),
    "kernels.common.fmha_paged_prefill.FmhaFwdPagedPrefillSpec": (
        "batch",
        "common",
        "max_blocks_per_seq",
        "page_block_size",
    ),
    "kernels.common.fmha_splitkv_decode.FmhaFwdSplitKvDecodeSpec": (
        "batch",
        "common",
        "num_segments",
    ),
    "kernels.common.fmha_varlen.FmhaFwdVarlenSpec": (
        "batch",
        "common",
        "max_seqlen_k",
        "max_seqlen_q",
    ),
    "kernels.common.sage_attention.SageAttentionSpec": (
        "common",
        "k_scale",
        "q_scale",
        "quant_mode",
        "seqlen_k",
        "seqlen_q",
    ),
    "kernels.common.sparse_attention.JengaSparseSpec": (
        "common",
        "seqlen_k",
        "seqlen_q",
    ),
    "kernels.common.sparse_attention.VsaSparseSpec": ("common", "seqlen_k", "seqlen_q"),
    # The lightning indexer's problem shape: how many query rows, how many keys,
    # and how many index heads. These size the grid and the score matrix, so a
    # descriptor cannot omit them. `index_head_dim` and everything else default.
    # `IndexerTileSpec` (the nested `tile` struct) demands nothing -- every knob
    # carries a default.
    "kernels.common.lightning_indexer.IndexerSpec": (
        "n_index_heads",
        "seqlen_k",
        "seqlen_q",
    ),
    "kernels.common.lightning_indexer.IndexerTileSpec": (),
    # DSA top-k's problem shape: the two score-matrix dimensions and how many
    # positions to select. These size the grid, the row stride and the output,
    # so a descriptor cannot omit them. They are all runtime kernel arguments
    # too, which is why one binary serves every shape, but a descriptor still
    # has to state the problem it describes. `TopkTileSpec` (the nested `tile`
    # struct) demands nothing -- every knob carries a default.
    "kernels.common.dsa_topk.TopkSpec": (
        "k",
        "seqlen_k",
        "seqlen_q",
    ),
    "kernels.common.dsa_topk.TopkTileSpec": (),
    "kernels.gfx1250.attention_tiled_2d.UnifiedAttention2DTiledSpec": (
        "block_size",
        "dtype",
        "has_softcap",
        "head_size",
        "num_kv_heads",
        "num_query_heads",
        "sliding_window",
        "use_sinks",
    ),
    "kernels.gfx1250.attention_tiled_3d.UnifiedAttention3DTiledSpec": (
        "block_size",
        "dtype",
        "has_softcap",
        "head_size",
        "num_kv_heads",
        "num_query_heads",
        "num_segments",
        "sliding_window",
        "use_sinks",
    ),
    "kernels.gfx1250.attention_tiled_3d.UnifiedAttentionReduceTiledSpec": (
        "dtype",
        "head_size",
        "num_kv_heads",
        "num_query_heads",
        "num_segments",
    ),
    "kernels.gfx1250.wmma_attention_fwd.WmmaAttentionFwdSpec": (
        "head_size",
        "num_query_heads",
    ),
    # Dense attention backward: the problem shape (batch is a runtime kernarg).
    "kernels.gfx942.attention_dense_bwd.Gfx942AttentionDenseBwdSpec": (
        "head_size",
        "num_kv_heads",
        "num_query_heads",
        "seqlen_kv",
        "seqlen_q",
    ),
    "kernels.gfx942.attention_tiled_3d.UnifiedAttentionReduceTiledSpec": (
        "dtype",
        "head_size",
        "num_kv_heads",
        "num_query_heads",
        "num_segments",
    ),
    # The KDA chunkwise specs demand nothing: every field, problem shape included,
    # carries a default, so a descriptor may omit any of them. `KdaTileSpec` is the
    # nested tiling struct reached through the `tile` field of the other three.
    "kernels.gfx942.kda_chunkwise.KdaChunkFusedSpec": (),
    "kernels.gfx942.kda_chunkwise.KdaChunkPrepSpec": (),
    "kernels.gfx942.kda_chunkwise.KdaChunkScanSpec": (),
    "kernels.gfx942.kda_chunkwise.KdaTileSpec": (),
    "kernels.gfx950.attention_dense_bwd.Gfx950AttentionDenseBwdSpec": (
        "head_size",
        "num_kv_heads",
        "num_query_heads",
        "seqlen_kv",
        "seqlen_q",
    ),
    "kernels.gfx950.attention_tiled_3d.UnifiedAttentionReduceTiledSpec": (
        "dtype",
        "head_size",
        "num_kv_heads",
        "num_query_heads",
        "num_segments",
    ),
    "kernels.gfx950.gdn_decode.GdnDecodeSpec": (),
    # gfx950's KDA specs carry extra fusion / split knobs over gfx942's, all
    # defaulted, so the required set is empty on this arch too.
    "kernels.gfx950.kda_chunkwise.KdaChunkFusedSpec": (),
    "kernels.gfx950.kda_chunkwise.KdaChunkPrepSpec": (),
    "kernels.gfx950.kda_chunkwise.KdaChunkScanSpec": (),
    "kernels.gfx950.kda_chunkwise.KdaTileSpec": (),
    "kernels.mla.mla_prefill_gfx942.MlaPrefillSpec": ("num_heads",),
    # Reached through a spec field, so a descriptor has to express it too.
    "rocke.helpers.qk_scale.QkScaleSpec": ("layout",),
    # Convolution specs (migrated from platform to library in AICK-5627).
    # Required fields are the problem shape; everything else carries a default.
    "kernels.common._conv_implicit_gemm_common.ConvProblem": (
        "C",
        "Hi",
        "K",
        "N",
        "Wi",
        "X",
        "Y",
    ),
    "kernels.common._conv_implicit_gemm_common.ConvDataSpec": (),
    "kernels.common._conv_implicit_gemm_common.ConvAccumulatorEpilogue": (),
    "kernels.common.conv_implicit_gemm.ImplicitGemmConvSpec": ("problem",),
    "kernels.common.conv_implicit_gemm_wgrad.WgradConvSpec": ("problem",),
    "kernels.common.conv_wgrad_workspace_reduce.WgradReduceSpec": ("problem",),
    "kernels.common.conv_fwd_split_k_reduce.FwdSplitKReduceSpec": (),
    "kernels.common.conv_implicit_gemm_dgrad.DgradConvSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectConvProblem": (
        "H",
        "N",
        "W",
        "cpg",
        "groups",
        "kpg",
    ),
    "kernels.common.conv_direct_grouped.DirectConv4cSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectConv8cSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectConv16cSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectConv32cSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectDepthwiseSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectDepthwiseColSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectDepthwiseSpatialSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectDepthwiseTiledSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectConvSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectConvDgradSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectDepthwiseDgradSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectDepthwiseDgradStreamSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectDepthwiseDgradWindowedSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectTransposeWeightsDgradSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectReorganizeWeightsSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectCoalescedWeightsDgradSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectMfmaDgradSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectConvWgradSpec": ("problem",),
    "kernels.common.conv_direct_grouped.DirectDepthwiseWgradSpec": ("problem",),
    "kernels.common.conv_direct_nongrouped.DirectNongroupedConvSpec": ("problem",),
    "kernels.common.conv_direct_nchw_fwd.DirectNchwFwdSpec": ("problem",),
    "kernels.common.conv_direct_nchw_dgrad.DirectNchwDgradSpec": ("problem",),
    "kernels.common.conv_direct_nchw_wgrad.DirectNchwWgradSpec": ("problem",),
    "kernels.common.conv_direct_nchw_phase.ScatterSpec": (),
    "kernels.common.conv_direct_nchw_phase.SubsampleSpec": (),
    "kernels.common.conv_direct_nchw_stem_wgrad.StemGatherSpec": (),
    "kernels.common.conv_direct_nchw_stem_wgrad.StemPhaseSplitSpec": (),
    "kernels.common.conv_dgrad_patch_wmma.DgradPatchWmmaSpec": ("problem",),
    "kernels.common.conv_dgrad_smallc_wmma.DgradSmallcWmmaSpec": ("problem",),
    "kernels.common.conv_dgrad_smallc_mfma.DgradSmallcMfmaSpec": ("problem",),
    "kernels.common.conv_direct_dgrad_wmma.DirectDgradWmmaSpec": ("problem",),
    "kernels.common.conv_direct_dgrad_pp_mfma.DgradPpMfmaSpec": ("problem",),
    "kernels.common.conv_direct_fwd_wmma.DirectFwdWmmaSpec": ("problem",),
    "kernels.common.conv_fwd_small_wmma.FwdSmallcWmmaSpec": ("problem",),
    "kernels.common.conv_fwd_small_wmma.FwdSmallkWmmaSpec": ("problem",),
    "kernels.common.conv_fwd_small_mfma.FwdSmallcMfmaSpec": ("problem",),
    "kernels.common.conv_fwd_small_mfma.FwdSmallkMfmaSpec": ("problem",),
    "kernels.common.conv_direct_fwd_flex_mfma.FwdFlexMfmaSpec": ("problem",),
    "kernels.common.conv_direct_fwd_pp_mfma.FwdPpMfmaSpec": ("problem",),
    "kernels.common.conv_direct_fwd_rr_mfma.FwdRrMfmaSpec": ("problem",),
    "kernels.common.conv_direct_fwd_rr_mfma.FwdRrWfmtSpec": ("problem",),
    "kernels.common.conv_direct_fwd_rowstream_mfma.FwdRowstreamMfmaSpec": ("problem",),
    "kernels.common.conv_direct_fwd_tap1d_mfma.FwdTap1dMfmaSpec": ("problem",),
    "kernels.common.conv_direct_dw_fwd_wmma.DwFwdWmmaSpec": ("problem",),
    "kernels.common.conv_direct_nchw_dw_fwd.DirectNchwDwFwdSpec": ("problem",),
    "kernels.common.conv_direct_nchw_dw_bwd.DirectNchwDwDgradSpec": ("problem",),
    "kernels.common.conv_direct_nchw_dw_bwd.DirectNchwDwWgradSpec": ("problem",),
    "kernels.common.conv_direct_nchw_phase.SubsampleSpec": (),
    "kernels.common.conv_direct_nchw_phase.ScatterSpec": (),
    "kernels.common.conv_direct_nchw_patch.DirectNchwPatchFwdSpec": ("problem",),
    "kernels.common.conv_direct_nchw_patch.DirectNchwPatchDgradSpec": ("problem",),
    "kernels.common.conv_direct_nchw_patch.DirectNchwPatchWgradSpec": ("problem",),
    "kernels.common.conv_direct_fwd_gstream_wmma.FwdGstreamWmmaSpec": ("problem",),
    "kernels.common.conv_direct_fwd_tapouter_wmma.DirectFwdTapOuterSpec": ("problem",),
    "kernels.common.conv_direct_wgrad_tiled.DirectWgradTiledSpec": ("problem",),
    "kernels.common.conv_direct_wgrad_tiled.WgradSlabFoldSpec": (),
    "kernels.common.conv_direct_dw_wgrad.DwWgradLdsSpec": ("problem",),
    "kernels.common.conv_direct_dw_wgrad_mfma.DwWgradMfmaSpec": ("problem",),
    "kernels.common.conv_direct_dw_wgrad.DwWgradColsSpec": ("problem",),
    # The dW extent per output channel the fold sums partial slots over.
    "kernels.common.conv_direct_dw_wgrad.DwWgradFoldSpec": ("taps",),
    "kernels.common.conv_direct_wgrad_gather.WgradGatherSpec": ("problem",),
    "kernels.common.conv_direct_nongrouped.DirectSplitReduceSpec": (),
    "kernels.common.conv_direct_grouped_wgrad_mfma.GroupedWgradMfmaSpec": ("problem",),
    "kernels.common.conv_direct_grouped_wgrad_wmma.GroupedWgradWmmaSpec": ("problem",),
    "kernels.common.conv_direct_wgrad_wmma.DirectWgradWmmaSpec": ("problem",),
    "kernels.common.conv_direct_dw_wgrad_wmma.DwWgradWmmaSpec": ("problem",),
    "kernels.common.deep_fused_conv_pool.FusedConvPoolProblem": ("conv",),
    "kernels.common.deep_fused_conv_pool.DeepFusedConvPoolSpec": ("problem",),
    "kernels.common.img2col.Img2ColSpec": ("problem",),
    "kernels.gfx1151.deep_fused_conv_pool.Gfx1151DeepFusedConvPoolSpec": ("problem",),
    # Winograd forward (gfx1250)
    "kernels.common.conv_winograd_fwd.WinogradFwdSpec": ("problem",),
    "kernels.common.conv_winograd_gemm_wmma.WinogradGemmReduceSpec": (),
    "kernels.common.conv_winograd_gemm_wmma.WinogradGemmWmmaSpec": (),
    # Winograd forward: shape-generic (AOT) transforms, every field defaulted
    "kernels.common.conv_winograd_fwd_rt.RtFilterSpec": (),
    "kernels.common.conv_winograd_fwd_rt.RtInputSpec": (),
    "kernels.common.conv_winograd_fwd_rt.RtOutputSpec": (),
    "kernels.common.conv_winograd_fwd_rt.RtPrescaleSpec": (),
    # Winograd forward: merged transform launch
    "kernels.common.conv_winograd_fwd.WinogradMergedSpec": ("fwd",),
    # Generalized Winograd forward
    "kernels.common.conv_winograd_gen.WinoAxis": ("m", "r"),
    "kernels.common.conv_winograd_gen.WinogradGenSpec": ("ax_x", "ax_y", "problem"),
    # Fused 1-D Winograd forward
    "kernels.common.conv_winograd_fused_1d_wmma.FusedWino1DSpec": ("ax", "problem"),
    # Deterministic dgrad box reduction: the stage-1 tile and warp layout it
    # reads its partial slabs in. They describe the binary it pairs with, so no
    # default could be right.
    "kernels.conv.conv_dgrad_box_det.DgradBoxDetReduceSpec": (
        "tile_m",
        "tile_n",
        "warp_m",
        "warp_n",
    ),
    # The dgrad halo zero-fill: extents are kernel arguments, every field defaulted.
    "kernels.conv.conv_dgrad_interior.DgradHaloZeroSpec": (),
    # 3-D Winograd F(2x2x2, 3x3x3) (gfx942): the input extents and channels.
    "kernels.conv.conv_winograd3d.Winograd3dSpec": ("C", "Di", "Hi", "K", "Wi"),
    "kernels.conv.conv_winograd3d.WinogradXSpec": ("C", "Di", "Hi", "K", "Wi"),
    "kernels.conv.conv_winograd3d.WinogradYxSpec": ("C", "Di", "Hi", "K", "Wi"),
    # Its auxiliary launches (relayouts, weight transforms, split-K reduction,
    # pad copy): the extents and channels they are specialised for.
    "kernels.conv.conv_winograd3d.KsReduceSpec": ("ks", "nel"),
    "kernels.conv.conv_winograd3d.PadCopyKernelSpec": ("C", "D", "H", "W"),
    "kernels.conv.conv_winograd3d.XToC8LdsSpec": ("C", "D", "H", "W"),
    "kernels.conv.conv_winograd3d.XToC8RangeSpec": ("C", "D", "H", "W"),
    "kernels.conv.conv_winograd3d.XToC8Spec": ("C", "D", "H", "W"),
    "kernels.conv.conv_winograd3d.XWeightTransformSpec": ("C", "K"),
    "kernels.conv.conv_winograd3d.YxAuxSpec": ("C", "D", "H", "K", "W"),
    "kernels.conv.conv_winograd3d.YxWeightTransformSpec": ("C", "K"),
    "kernels.conv.conv_winograd3d.YxWeightTransformV2Spec": ("C", "K"),
    "kernels.conv.conv_winograd3d.YxWeightTransformV3Spec": ("C", "K"),
}


def _discover():
    """Return ({qualname: signature}, [import errors]) for kernels' builders.

    A function is attributed to the module that DEFINES it (`__module__`), so a
    builder re-exported through several packages is still checked exactly once.
    """
    builders = {}
    errors = []
    for info in pkgutil.walk_packages(kernels.__path__, kernels.__name__ + "."):
        try:
            mod = importlib.import_module(info.name)
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            errors.append(f"  {info.name}: {type(exc).__name__}: {exc}")
            continue
        for name, obj in vars(mod).items():
            if not name.startswith("build_"):
                continue
            if not inspect.isfunction(obj) or obj.__module__ != mod.__name__:
                continue
            builders[f"{mod.__name__}.{name}"] = inspect.signature(obj)
    return builders, errors


def _discover_specs():
    """Return {qualname: class} for every spec class a descriptor has to express.

    Roots are the `spec` annotations of the discovered builders; from there the
    walk follows dataclass-typed fields, because a nested spec (`FmhaCommonSpec`
    under `common`, `UnifiedAttentionProblem` under `problem`) is just as much a
    thing the descriptor stores and the packager hydrates.

    Annotations are resolved with `get_type_hints` rather than read raw: most
    modules use `from __future__ import annotations`, so `f.type` is a string,
    and the same string (`"UnifiedAttention2DTiledSpec"`) names a DIFFERENT class
    per arch. Resolving against the owning module is what keeps those distinct.

    Names starting with `_` are skipped: those are internal resolved-config
    structs (`_ResolvedTiled3D` and friends) built by the builder after it has
    the spec. No descriptor ever names one, so their fields are not a
    compatibility surface.
    """
    builders, _ = _discover()
    pending = []
    for qualname in builders:
        mod_name, _, fn_name = qualname.rpartition(".")
        fn = getattr(importlib.import_module(mod_name), fn_name)
        spec_cls = typing.get_type_hints(fn).get("spec")
        if dataclasses.is_dataclass(spec_cls):
            pending.append(spec_cls)

    found = {}
    while pending:
        cls = pending.pop()
        if cls.__qualname__.startswith("_"):
            continue
        key = f"{cls.__module__}.{cls.__qualname__}"
        if key in found:
            continue
        found[key] = cls
        hints = typing.get_type_hints(cls)
        for field in dataclasses.fields(cls):
            nested = hints.get(field.name)
            if isinstance(nested, type) and dataclasses.is_dataclass(nested):
                pending.append(nested)
    return found


def _snapshot_required_fields() -> dict[str, tuple[str, ...]]:
    """The required-field set of every spec the builder-surface snapshot pins."""
    return required_spec_fields(load_snapshot())


def _frozen_required_fields(found_specs) -> dict[str, tuple[str, ...]]:
    """The frozen required-field set of each spec: from the snapshot for the
    specs it pins among ``found_specs``, from :data:`REQUIRED_FIELDS` for the rest.
    """
    pinned = {
        spec: required
        for spec, required in _snapshot_required_fields().items()
        if spec in found_specs
    }
    return {**REQUIRED_FIELDS, **pinned}


def _required_fields(cls) -> tuple[str, ...]:
    return tuple(
        sorted(
            f.name
            for f in dataclasses.fields(cls)
            if f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING
        )
    )


def test_every_kernels_submodule_imports() -> None:
    """A submodule that fails to import silently shrinks this guard's coverage.

    Without this, an ImportError anywhere under `kernels/` would quietly remove
    that file's builders from the contract check and the suite would stay green.
    """
    _, errors = _discover()
    assert not errors, "kernels submodules failed to import:\n" + "\n".join(errors)


def test_builders_were_discovered() -> None:
    """Guard against the walk silently finding nothing (bad path, renamed pkg)."""
    builders, _ = _discover()
    assert builders, "no build_* functions found under kernels/ -- walk is broken"


def test_builders_take_only_spec_and_arch() -> None:
    """Every builder's parameters are a subset of {spec, arch}, and include arch.

    `arch` may be positional-or-keyword or keyword-only, and may carry a default;
    what is forbidden is a THIRD parameter, because that is the thing a kernel
    descriptor cannot express. Passing `arch` keyword-only is preferred for new
    builders but is not enforced here -- most of the tree predates that style and
    the ordering has never been the bug.
    """
    builders, _ = _discover()

    violations = []
    for qualname, sig in sorted(builders.items()):
        params = set(sig.parameters)
        extra = sorted(params - ALLOWED_PARAMS)
        problems = []
        if extra:
            problems.append(f"extra parameter(s) {extra} -- move them into the spec")
        if "arch" not in params:
            problems.append("no 'arch' parameter")
        if problems:
            violations.append(f"  {qualname}{sig}\n      {'; '.join(problems)}")

    assert not violations, (
        "builder(s) break the (spec, arch) contract.\n"
        "A builder takes the spec and the arch and nothing else; an arch-specific\n"
        "knob is a field on an arch-specific spec subclass, not a third parameter.\n"
        "A builder whose body is arch-neutral still takes `arch` -- validate it and\n"
        "ignore it; the uniform shape is what a kernel descriptor depends on.\n"
        + "\n".join(violations)
    )


def test_spec_is_the_first_parameter() -> None:
    """The spec is positional-first everywhere, so `build_x(spec)` always reads."""
    builders, _ = _discover()
    wrong = [
        f"  {q}{s}"
        for q, s in sorted(builders.items())
        if s.parameters and next(iter(s.parameters)) != "spec"
    ]
    assert not wrong, "builder(s) whose first parameter is not 'spec':\n" + "\n".join(
        wrong
    )


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_dense_builders_share_one_signature(arch: str) -> None:
    """The case that motivated this guard: dense must not diverge by arch again.

    gfx942 and gfx950 `build_attention_dense` must be interchangeable in shape.
    The specs stay different in CONTENT -- gfx942's is a subclass carrying extra
    fields -- but the call shape must not differ, or a descriptor format has to
    branch on arch.
    """
    mod = importlib.import_module(f"kernels.{arch}.attention_dense")
    sig = inspect.signature(mod.build_attention_dense)
    assert list(sig.parameters) == ["spec", "arch"], (
        f"kernels.{arch}.attention_dense.build_attention_dense{sig} must be "
        f"(spec, *, arch)"
    )
    assert (
        sig.parameters["arch"].kind is inspect.Parameter.KEYWORD_ONLY
    ), f"'arch' must be keyword-only on the dense builders, got {sig}"


def test_specs_were_discovered() -> None:
    """Guard against the annotation walk silently finding nothing."""
    specs = _discover_specs()
    assert specs, "no spec classes reached from builder annotations -- walk is broken"


def test_required_fields_leave_snapshot_specs_to_the_snapshot() -> None:
    """A spec the builder-surface snapshot pins has one frozen required set."""
    duplicated = sorted(set(REQUIRED_FIELDS) & set(_snapshot_required_fields()))
    assert not duplicated, (
        "REQUIRED_FIELDS lists spec(s) whose required fields the builder-surface "
        f"snapshot already pins; remove them from REQUIRED_FIELDS: {duplicated}"
    )


def test_every_spec_class_is_listed() -> None:
    """A new spec class has to declare its required set, not inherit silence."""
    found = set(_discover_specs())
    listed = set(_frozen_required_fields(found))
    assert found == listed, (
        "REQUIRED_FIELDS is out of sync with the specs reachable from builders.\n"
        f"  not listed: {sorted(found - listed)}\n"
        f"  listed but gone: {sorted(listed - found)}\n"
        "Add the new spec with its required (non-defaulted) fields, keeping that\n"
        "set to the problem shape."
    )


def test_spec_required_fields_are_frozen() -> None:
    """New spec fields must be defaulted, so old descriptors still hydrate.

    The descriptor stores a spec's fields and the packager hydrates the spec back
    out of them. A descriptor written today lists only today's fields, so adding
    a field WITHOUT a default turns every existing descriptor into a `TypeError:
    missing required argument`.

    Python only catches part of this by accident: a dataclass rejects a
    non-defaulted field declared AFTER a defaulted one, so appending a required
    field to a spec whose tail is defaulted fails at import. Inserting one before
    the defaulted block is perfectly legal Python -- and breaks every descriptor
    in the wild. This test does not depend on field order.
    """
    specs = _discover_specs()
    frozen = _frozen_required_fields(specs)
    drift = []
    for qualname, cls in sorted(specs.items()):
        expected = frozen.get(qualname)
        if expected is None:
            continue  # reported by test_every_spec_class_is_listed
        actual = _required_fields(cls)
        if actual == expected:
            continue
        added = sorted(set(actual) - set(expected))
        removed = sorted(set(expected) - set(actual))
        detail = []
        if added:
            detail.append(f"newly required {added}")
        if removed:
            detail.append(f"no longer required {removed}")
        drift.append(f"  {qualname}: {'; '.join(detail)}")

    assert not drift, (
        "spec required-field set(s) changed.\n"
        "A field with no default cannot be omitted, so every kernel descriptor and\n"
        "AOT pack written before it existed now fails to hydrate the spec. Give the\n"
        "field a default -- the currently-shipped value, or `None` where a policy\n"
        "function resolves it, which lets an old descriptor auto-track what ships.\n"
        "If the field genuinely belongs to the problem shape, update REQUIRED_FIELDS\n"
        "in this file (for a spec the builder-surface snapshot pins, refresh it with\n"
        f"`{UPDATE_COMMAND}`) and say in the PR that existing descriptors are\n"
        "invalidated.\n" + "\n".join(drift)
    )
