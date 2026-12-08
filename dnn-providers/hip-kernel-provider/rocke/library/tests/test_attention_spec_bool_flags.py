# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Every flag of the public attention problems and specs below is refused unless it is a bool.

A caller that builds a spec directly bypasses the dispatch request's checks, so
each spec refuses a non-bool flag itself: ``bool("false")`` is True, and ``1``
hashes like ``True``, so a coerced flag would select a different valid kernel
instead of failing. The flags are read from each class's annotations
(``rocke.helpers.spec.annotated_bool_fields``), so the cases below cover every
flag, including one added later. The C++ entries' refusal of the flags they
read is in ``test_attention_tiled_cpp_entry_guards.py`` and
``test_attention_dense_gfx950_binding.py``.
"""

from __future__ import annotations

import dataclasses

import pytest
from rocke.helpers.qk_scale import QkScaleSpec
from rocke.helpers.spec import annotated_bool_fields
from rocke.tests.bool_flags import bool_flag_refusal

from dispatch.attention.common import AttentionSpec, AttentionTuningSpec
from dispatch.sdpa.common import SdpaTensor
from kernels.common._fmha_common import FmhaCommonSpec, FmhaShape
from kernels.common.attention_bwd import AttnBwdSpec
from kernels.common.attention_bwd_aux import AttnBwdAuxSpec
from kernels.common.attention_bwd_dq import AttnBwdDqSpec
from kernels.common.attention_bwd_unified import AttnBwdUnifiedSpec
from kernels.common.attention_dense_bwd_dq import AttentionDenseBwdDqSpec
from kernels.common.attention_dense_bwd_spec import AttentionDenseBwdSpec
from kernels.common.attention_unified import UnifiedAttentionProblem
from kernels.common.fmha_bwd import FmhaBwdSpec
from kernels.common.fmha_fwd_fp8 import FmhaFwdFp8Spec
from kernels.common.fmha_mfma import FmhaMfmaSpec
from kernels.common.fmha_paged_prefill import FmhaFwdPagedPrefillSpec
from kernels.common.fmha_splitkv_decode import FmhaFwdSplitKvDecodeSpec
from kernels.common.sage_attention import SageAttentionSpec
from kernels.common.sparse_attention import VsaSparseSpec
from kernels.gfx942 import attention_tiled_2d as gfx942_tiled_2d
from kernels.gfx942 import attention_tiled_3d as gfx942_tiled_3d
from kernels.gfx942.attention_dense import Gfx942AttentionDenseSpec
from kernels.gfx942.attention_dense_bwd import Gfx942AttentionDenseBwdSpec
from kernels.gfx950 import attention_tiled_2d as gfx950_tiled_2d
from kernels.gfx950 import attention_tiled_3d as gfx950_tiled_3d
from kernels.gfx950.attention_dense import Gfx950AttentionDenseSpec
from kernels.gfx950.attention_dense_bwd import Gfx950AttentionDenseBwdSpec
from kernels.gfx1151.wmma_fmha_decode import WmmaFmhaDecodeSpec
from kernels.gfx1151.wmma_fmha_fwd_v2 import WmmaFmhaFwdV2Spec
from kernels.gfx1250 import attention_tiled_2d as gfx1250_tiled_2d
from kernels.gfx1250 import attention_tiled_3d as gfx1250_tiled_3d
from kernels.mla.mla_prefill_gfx942 import MlaPrefillSpec

_SHAPE = FmhaShape(head_size=64, num_query_heads=8, num_kv_heads=8)
_COMMON = FmhaCommonSpec(shape=_SHAPE, dtype="f16")
_QK_SCALE = QkScaleSpec(
    layout="per_block", scale_block=16, stride_batch=128, stride_head=8, stride_block=1
)
_DENSE = {
    "batch": 1,
    "seqlen_q": 256,
    "seqlen_kv": 256,
    "num_query_heads": 8,
    "num_kv_heads": 8,
    "head_size": 128,
}
_DENSE_BWD = {key: value for key, value in _DENSE.items() if key != "batch"}
_TILED = {
    "head_size": 128,
    "block_size": 16,
    "num_query_heads": 8,
    "num_kv_heads": 8,
    "dtype": "bf16",
    "use_sinks": False,
    "sliding_window": 0,
    "has_softcap": False,
}
_REDUCE = {"head_size": 128, "num_query_heads": 8, "num_kv_heads": 8, "dtype": "bf16"}
# The gfx1250 tiled kernels: one head size, page size and GQA-8.
_TILED_GFX1250 = {**_TILED, "head_size": 64, "block_size": 32, "num_query_heads": 64}

# One valid instance of each public attention problem / spec / request with a
# bool flag, built with its real constructor: the public attention dataclasses
# of kernels/ and dispatch/ that a caller builds directly (internal geometry and
# capability records are not listed).
_VALID = {
    "UnifiedAttentionProblem": lambda: UnifiedAttentionProblem(
        total_q=16,
        num_seqs=1,
        num_query_heads=8,
        num_kv_heads=8,
        head_size=128,
        block_size=16,
        max_seqlen_q=16,
        max_seqlen_k=16,
        dtype="bf16",
    ),
    "gfx942 UnifiedAttention2DTiledSpec": lambda: (
        gfx942_tiled_2d.UnifiedAttention2DTiledSpec(**_TILED)
    ),
    "gfx942 UnifiedAttention3DTiledSpec": lambda: (
        gfx942_tiled_3d.UnifiedAttention3DTiledSpec(**_TILED, num_segments=4)
    ),
    "gfx942 UnifiedAttentionReduceTiledSpec": lambda: (
        gfx942_tiled_3d.UnifiedAttentionReduceTiledSpec(**_REDUCE, num_segments=4)
    ),
    "gfx950 UnifiedAttention2DTiledSpec": lambda: (
        gfx950_tiled_2d.UnifiedAttention2DTiledSpec(**_TILED)
    ),
    "gfx950 UnifiedAttention3DTiledSpec": lambda: (
        gfx950_tiled_3d.UnifiedAttention3DTiledSpec(**_TILED, num_segments=4)
    ),
    "gfx950 UnifiedAttentionReduceTiledSpec": lambda: (
        gfx950_tiled_3d.UnifiedAttentionReduceTiledSpec(**_REDUCE, num_segments=4)
    ),
    "gfx1250 UnifiedAttention2DTiledSpec": lambda: (
        gfx1250_tiled_2d.UnifiedAttention2DTiledSpec(**_TILED_GFX1250)
    ),
    "gfx1250 UnifiedAttention3DTiledSpec": lambda: (
        gfx1250_tiled_3d.UnifiedAttention3DTiledSpec(**_TILED_GFX1250, num_segments=4)
    ),
    "Gfx942AttentionDenseSpec": lambda: Gfx942AttentionDenseSpec(**_DENSE),
    "Gfx950AttentionDenseSpec": lambda: Gfx950AttentionDenseSpec(**_DENSE),
    "AttentionDenseBwdSpec": lambda: AttentionDenseBwdSpec(**_DENSE_BWD),
    "Gfx942AttentionDenseBwdSpec": lambda: Gfx942AttentionDenseBwdSpec(**_DENSE_BWD),
    "Gfx950AttentionDenseBwdSpec": lambda: Gfx950AttentionDenseBwdSpec(**_DENSE_BWD),
    "AttentionDenseBwdDqSpec": lambda: AttentionDenseBwdDqSpec(**_DENSE_BWD),
    "AttnBwdSpec": lambda: AttnBwdSpec(head_size=128),
    "AttnBwdDqSpec": lambda: AttnBwdDqSpec(head_size=128),
    "AttnBwdAuxSpec": lambda: AttnBwdAuxSpec(head_size=128),
    "AttnBwdUnifiedSpec": lambda: AttnBwdUnifiedSpec(head_size=128),
    "FmhaCommonSpec": lambda: _COMMON,
    "FmhaBwdSpec": lambda: FmhaBwdSpec(common=_COMMON, seqlen_q=128, seqlen_k=128),
    "FmhaFwdFp8Spec": lambda: FmhaFwdFp8Spec(common=_COMMON),
    "FmhaMfmaSpec": lambda: FmhaMfmaSpec(common=_COMMON, seqlen_q=128, seqlen_k=128),
    "FmhaFwdPagedPrefillSpec": lambda: FmhaFwdPagedPrefillSpec(
        common=_COMMON, page_block_size=16, max_blocks_per_seq=8, batch=1
    ),
    "FmhaFwdSplitKvDecodeSpec": lambda: FmhaFwdSplitKvDecodeSpec(
        common=_COMMON, batch=1, num_segments=4
    ),
    "SageAttentionSpec": lambda: SageAttentionSpec(
        common=_COMMON,
        quant_mode="i8_fp8_bf16",
        q_scale=_QK_SCALE,
        k_scale=_QK_SCALE,
        seqlen_q=128,
        seqlen_k=128,
    ),
    "VsaSparseSpec": lambda: VsaSparseSpec(common=_COMMON, seqlen_q=128, seqlen_k=128),
    "WmmaFmhaDecodeSpec": lambda: WmmaFmhaDecodeSpec(head_size=128),
    "WmmaFmhaFwdV2Spec": lambda: WmmaFmhaFwdV2Spec(),
    "MlaPrefillSpec": lambda: MlaPrefillSpec(num_heads=16),
    "AttentionSpec": lambda: AttentionSpec(
        path="2d",
        head_size=128,
        block_size=16,
        dtype="bf16",
        num_query_heads=8,
        num_kv_heads=8,
    ),
    "AttentionTuningSpec": lambda: AttentionTuningSpec(
        path="2d",
        arch="gfx950",
        builder_kind="tiled_2d",
        compile_backend="llvm",
        candidate_name="candidate",
        tuning_id="tuning",
        kernel_spec=None,
    ),
    "SdpaTensor": lambda: SdpaTensor(dtype="bf16", dims=(1, 8), strides=(8, 1)),
}


def _flag_cases(optional: bool):
    cases = []
    for name, make in _VALID.items():
        flags, optional_flags = annotated_bool_fields(type(make()))
        for flag in optional_flags if optional else flags:
            cases.append(pytest.param(make, flag, id=f"{name}.{flag}"))
    return cases


@pytest.mark.parametrize("make", _VALID.values(), ids=_VALID.keys())
def test_every_spec_has_a_flag_and_its_valid_instance_builds(make):
    flags, optional_flags = annotated_bool_fields(type(make()))
    assert flags or optional_flags


@pytest.mark.parametrize(("make", "flag"), _flag_cases(optional=False))
@pytest.mark.parametrize("bad", ["false", 1, None])
def test_each_flag_refuses_a_non_bool(make, flag, bad):
    valid = make()
    with pytest.raises(ValueError) as caught:
        dataclasses.replace(valid, **{flag: bad})
    assert str(caught.value) == bool_flag_refusal(flag, bad, what=type(valid).__name__)


@pytest.mark.parametrize(("make", "flag"), _flag_cases(optional=True))
@pytest.mark.parametrize("bad", ["false", 1])
def test_each_optional_flag_refuses_a_value_other_than_bool_or_none(make, flag, bad):
    valid = make()
    with pytest.raises(ValueError) as caught:
        dataclasses.replace(valid, **{flag: bad})
    assert str(caught.value) == bool_flag_refusal(
        flag, bad, what=type(valid).__name__, allow_none=True
    )
