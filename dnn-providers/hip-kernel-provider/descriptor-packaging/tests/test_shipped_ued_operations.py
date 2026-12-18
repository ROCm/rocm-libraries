# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Census of the shipped UEDs' `operations` and `operations_match` tags (RFC 0028 § 6,
§ 7.1 "Census & measurement").

The expected set is every `*.ued.json` under the shipped descriptor root, found at
collection time, never a fixed count. Each carries `operations` at UED 1.2, every opcode
is in the RFC 0028 § 2.3 vocabulary, and each engine carries the tag its `graph_match`
and applicability code serve. A wrong or missing tag stops the engine from ever being
selected for the graphs it omits (RFC 0028 § 7.2), so an engine with no row in
ENGINE_OPERATIONS fails here rather than shipping with an unchecked tag. Each engine's
`operations_match` (absent reads as `any`) is pinned the same way: `only` withholds the
engine from every graph holding a node outside its tag.

`fixtures/shipped_ued_identities.json` holds the id and name of every shipped UED as they
were before the tags were added; tagging moves neither.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hkp_pack.descriptors import _OPERATIONS

pytestmark = pytest.mark.quick

SHIPPED_ROOT = (
    Path(__file__).resolve().parents[2]
    / "src/engines/kernel_ingestor_engine/descriptors"
)
IDENTITIES = (
    Path(__file__).resolve().parent / "fixtures" / "shipped_ued_identities.json"
)

#: RFC 0028 § 2.3, the opcodes of the mapping table, in alphabetical order.
RFC_VOCABULARY = (
    "batchnorm",
    "batchnorm_bwd",
    "batchnorm_inference",
    "batchnorm_inference_variance_ext",
    "block_scale_dequantize",
    "block_scale_quantize",
    "convolution",
    "convolution_bwd_data",
    "convolution_bwd_filter",
    "custom_op",
    "gdn",
    "kda",
    "layernorm",
    "layernorm_bwd",
    "matmul",
    "moe_grouped_matmul",
    "moe_grouped_matmul_bwd",
    "pointwise",
    "reduction",
    "resample",
    "resample_bwd",
    "rmsnorm",
    "rmsnorm_bwd",
    "sdpa",
    "sdpa_bwd",
)

#: The tag of each shipped engine, checked against the node type its `graph_match`
#: anchors on (the families of a fused epilogue are not tagged, RFC 0028 § 2.1).
#: `BatchnormInference` serves both batchnorm-inference arms. The helper engines serve
#: no graph; each is tagged with the family it serves, so that only such a graph
#: completes it: the two FlyDSL helpers `sdpa`, the gfx1250 backward pitch-copy helper
#: `sdpa_bwd` (decision D-HELPER).
ENGINE_OPERATIONS = {
    "hipkernel:flydsl_rmsnorm": ["rmsnorm"],
    "hipkernel:flydsl_rmsnorm_bwd": ["rmsnorm_bwd"],
    "hipkernel:flydsl_sdpa_aiw": ["sdpa"],
    "hipkernel:flydsl_sdpa_bwd_decode": ["sdpa_bwd"],
    "hipkernel:flydsl_sdpa_bwd_direct": ["sdpa_bwd"],
    "hipkernel:flydsl_sdpa_bwd_merged": ["sdpa_bwd"],
    "hipkernel:flydsl_sdpa_bwd_selective": ["sdpa_bwd"],
    "hipkernel:flydsl_sdpa_bwd_split": ["sdpa_bwd"],
    "hipkernel:flydsl_sdpa_cdna": ["sdpa"],
    "hipkernel:flydsl_sdpa_cdna_decode": ["sdpa"],
    "hipkernel:flydsl_sdpa_cdna_dualwave": ["sdpa"],
    "hipkernel:flydsl_sdpa_dropout_mask": ["sdpa"],
    "hipkernel:flydsl_sdpa_gfx1250": ["sdpa"],
    "hipkernel:flydsl_sdpa_gfx1250_prefill": ["sdpa"],
    "hipkernel:flydsl_sdpa_head_pad": ["sdpa"],
    "hipkernel:flydsl_sdpa_rdna": ["sdpa"],
    "hipkernel:flydsl_sdpa_rdna_decode": ["sdpa"],
    "hipkernel:BatchnormBackward": ["batchnorm_bwd"],
    "hipkernel:BatchnormInference": [
        "batchnorm_inference",
        "batchnorm_inference_variance_ext",
    ],
    "hipkernel:BatchnormTraining": ["batchnorm"],
    "hipkernel:LayernormBwd": ["layernorm_bwd"],
    "hipkernel:LayernormFwd": ["layernorm"],
    "hipkernel:ResampleBwd": ["resample_bwd"],
    "hipkernel:ResampleFwd": ["resample"],
    "hipkernel:RmsNormBwd": ["rmsnorm_bwd"],
    "hipkernel:RmsNormFwd": ["rmsnorm"],
    "hipkernel:PRelu": ["pointwise", "reduction"],
    "hipkernel:StandalonePointwise": ["pointwise"],
    "hipkernel:AttentionGeneralBwd": ["sdpa_bwd"],
    "hipkernel:Gfx1151WmmaAttention": ["sdpa"],
    "hipkernel:Gfx1151WmmaAttentionDecode": ["sdpa"],
    "hipkernel:Gfx1250ConvDgradAot": ["convolution_bwd_data"],
    "hipkernel:gfx1250_bwd_pitch_copy": ["sdpa_bwd"],
    "hipkernel:gfx1250_sdpa_grouped_bwd": ["sdpa_bwd"],
    "hipkernel:gfx1250_sdpa_split_kv": ["sdpa"],
    "hipkernel:Gfx942AttentionDense": ["sdpa"],
    "hipkernel:Gfx942AttentionUnified2D": ["sdpa"],
    "hipkernel:Gfx942AttentionUnified3d": ["sdpa"],
    "hipkernel:Gfx950AttentionDense": ["sdpa"],
    "hipkernel:Gfx950AttentionUnified2D": ["sdpa"],
    "hipkernel:Gfx950AttentionUnified3D": ["sdpa"],
    "hipkernel:Gfx950ConvDgradAot": ["convolution_bwd_data"],
    "hipkernel:Gfx950ConvFwdAot": ["convolution"],
}

#: The engines whose `operations_match` is `only`; every other shipped engine reads as
#: `any`. A graph holding a family outside the tag never completes one (RFC 0028 § 6):
#: `StandalonePointwise` serves only all-pointwise graphs, `PRelu` declines any node
#: that is neither pointwise nor a reduction, and the RMSNorm and convolution engines'
#: native graph_match declines any graph whose nodeCount() is not 1.
ENGINE_OPERATIONS_MATCH_ONLY = frozenset(
    {
        "hipkernel:StandalonePointwise",
        "hipkernel:PRelu",
        "hipkernel:flydsl_rmsnorm",
        "hipkernel:flydsl_rmsnorm_bwd",
        "hipkernel:Gfx950ConvFwdAot",
        "hipkernel:Gfx950ConvDgradAot",
        "hipkernel:Gfx1250ConvDgradAot",
    }
)


def _operations_match(ued: dict) -> str:
    return ued.get("operations_match", "any")


def _shipped_ueds() -> list:
    return sorted(
        path.relative_to(SHIPPED_ROOT).as_posix()
        for path in SHIPPED_ROOT.rglob("*.ued.json")
    )


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_shipped_root_holds_engines():
    """Every check below is per file: an empty or moved root would pass them all."""
    assert _shipped_ueds(), f"no *.ued.json under {SHIPPED_ROOT}"


def test_the_rfc_vocabulary_is_the_packers():
    """The embedded RFC table and the packer copy (itself pinned to the SDK table in
    test_hkp_pack_operations.py) name the same opcodes."""
    assert sorted(RFC_VOCABULARY) == sorted(_OPERATIONS)
    assert len(set(RFC_VOCABULARY)) == len(RFC_VOCABULARY)


@pytest.mark.parametrize("rel_path", _shipped_ueds())
def test_every_shipped_ued_carries_its_operations_at_1_2(rel_path):
    ued = _read(SHIPPED_ROOT / rel_path)

    assert ued["version"] == "1.2", "a tagged UED is UED 1.2 (RFC 0028 § 2.2)"
    assert "operations" in ued
    unknown = [op for op in ued["operations"] if op not in RFC_VOCABULARY]
    assert not unknown, f"opcodes outside RFC 0028 § 2.3: {unknown}"
    assert ued["name"] in ENGINE_OPERATIONS, (
        f"{ued['name']} has no reviewed tag; check its graph_match and applicability "
        "code and add it to ENGINE_OPERATIONS"
    )
    assert ued["operations"] == ENGINE_OPERATIONS[ued["name"]]
    expected_match = "only" if ued["name"] in ENGINE_OPERATIONS_MATCH_ONLY else "any"
    assert _operations_match(ued) == expected_match


def test_only_mode_is_the_reviewed_set():
    """The per-file check above reads a missing row as `any`; this pins the `only` set
    itself to the shipped engines that declare it."""
    only_engines = {
        ued["name"]
        for ued in (_read(SHIPPED_ROOT / rel) for rel in _shipped_ueds())
        if _operations_match(ued) == "only"
    }
    assert only_engines == ENGINE_OPERATIONS_MATCH_ONLY
    assert ENGINE_OPERATIONS_MATCH_ONLY <= set(ENGINE_OPERATIONS)


def test_tagging_moved_no_engine_id_or_name():
    recorded = _read(IDENTITIES)["engines"]
    shipped = set(_shipped_ueds())

    missing = sorted(set(recorded) - shipped)
    assert not missing, f"recorded UEDs no longer shipped: {missing}"
    for rel_path, identity in recorded.items():
        ued = _read(SHIPPED_ROOT / rel_path)
        assert {"id": ued["id"], "name": ued["name"]} == identity, rel_path


def test_every_reviewed_tag_names_a_shipped_engine():
    """A row whose engine is gone, or misspelled, would never be checked."""
    names = {_read(SHIPPED_ROOT / rel)["name"] for rel in _shipped_ueds()}
    assert sorted(set(ENGINE_OPERATIONS) - names) == []
