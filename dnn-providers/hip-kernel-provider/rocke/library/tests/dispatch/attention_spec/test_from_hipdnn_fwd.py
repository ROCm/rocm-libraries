# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``spec_from_hipdnn`` / ``spec_from_sdpa_request``: hipDNN SDPA forward -> spec.

Graphs come from the forward SDPA translation's own builder, so both
translations read the same input.
"""

from __future__ import annotations

import json

import pytest

from dispatch.attention import dispatch_attention
from dispatch.attention.common import attention_problem, unified_kernel_name
from dispatch.attention_spec import Bias, Mask, Strides, load_spec
from dispatch.attention_spec.explain import explain_fwd, explain_hipdnn_fwd
from dispatch.attention_spec.from_hipdnn import (
    spec_from_hipdnn,
    spec_from_hipdnn_graph,
    spec_from_sdpa_request,
)
from dispatch.sdpa import from_hipdnn_graph
from dispatch.sdpa.bind_shared import to_attention_request
from dispatch.sdpa.bind_unified import sdpa_unified_candidates
from tests.sdpa import hipdnn_assets, test_sdpa_from_hipdnn as hipdnn_fixtures
from tests.sdpa.test_sdpa_from_hipdnn import B, D, H, S, _graph, _tensor


def _translate(graph=None, arch="gfx950", **kwargs):
    graph = graph if graph is not None else _graph(**kwargs)
    return spec_from_hipdnn_graph(graph, arch)


def _keys(unsupported):
    return [u.split(":")[0] for u in unsupported]


class TestMinimalNode:
    def test_fields(self):
        spec, unsupported = _translate()
        assert unsupported == ()
        assert spec.directions == ("fwd",)
        assert (spec.dtype, spec.batch, spec.heads.q, spec.heads.kv) == (
            "fp16",
            B,
            H,
            H,
        )
        assert (spec.seq_len.q, spec.seq_len.kv, spec.head_dim.qk, spec.head_dim.v) == (
            S,
            S,
            D,
            D,
        )
        assert (spec.layout, spec.mask, spec.fwd.lse) == ("bhsd", Mask(), False)
        assert spec.target.arch == "gfx950"

    def test_scale_is_always_explicit(self):
        spec, _ = _translate()
        assert spec.scale == 1.0
        assert _translate(attributes={"attn_scale_value": 0.125})[0].scale == 0.125

    def test_round_trips_through_json(self):
        spec, _ = _translate(
            attributes={"causal_mask_bottom_right": True, "left_bound": 4}
        )
        assert load_spec(json.loads(json.dumps(spec.to_json()))) == spec

    def test_node_form(self):
        graph = _graph()
        assert spec_from_hipdnn(
            graph["nodes"][0], graph["tensors"], "gfx950"
        ) == _translate(graph)

    def test_graph_needs_one_forward_node(self):
        graph = _graph()
        graph["nodes"].append(dict(graph["nodes"][0]))
        with pytest.raises(ValueError, match="found 2"):
            _translate(graph)


class TestMapping:
    @pytest.mark.parametrize(
        "attributes, mask",
        [
            ({"causal_mask": True}, Mask.causal("top_left")),
            ({"causal_mask_bottom_right": True}, Mask.causal()),
            (
                {
                    "left_bound": 3,
                    "right_bound": 0,
                    "diagonal_alignment": "BOTTOM_RIGHT",
                },
                Mask.sliding_window(3),
            ),
            (
                {"left_bound": 4, "right_bound": 2},
                Mask.sliding_window(4, 2, "top_left"),
            ),
        ],
    )
    def test_mask(self, attributes, mask):
        assert _translate(attributes=attributes)[0].mask == mask

    def test_window_reaches_the_request_unchanged(self):
        """hipDNN left_bound = L and the forward sliding_window = L keep L keys."""
        graph = _graph(attributes={"left_bound": 5, "right_bound": 0})
        spec, _ = _translate(graph)
        want = to_attention_request(from_hipdnn_graph(graph, "gfx950"))
        got = explain_fwd(spec)["request"]
        assert (
            got["sliding_window"],
            got["right_bound"],
            got["diagonal_alignment"],
        ) == (
            want.sliding_window,
            want.right_bound,
            want.diagonal_alignment,
        )

    def test_bshd_and_explicit_strides(self):
        graph = _graph()
        for t in graph["tensors"]:
            t["strides"] = [S * H * D, D, H * D, 1]
        assert _translate(graph)[0].layout == "bshd"
        graph["tensors"][3]["strides"] = [H * S * (D + 8), S * (D + 8), D + 8, 1]
        layout = _translate(graph)[0].layout
        assert isinstance(layout, Strides) and layout.o == (
            H * S * (D + 8),
            S * (D + 8),
            D + 8,
            1,
        )

    def test_lse_sinks_alibi(self):
        spec, unsupported = _translate(
            attributes={"generate_stats": True, "alibi_mask": True},
            inputs={"sink_token_tensor_uid": 10},
            outputs={"stats_tensor_uid": 11},
            tensors=[
                _tensor(10, (1, H, 1, 1), "float"),
                _tensor(11, (B, H, S, 1), "float"),
            ],
        )
        assert (spec.fwd.lse, spec.sinks, spec.alibi, unsupported) == (
            True,
            True,
            True,
            (),
        )

    def test_bias(self):
        spec, unsupported = _translate(
            inputs={"attn_mask_tensor_uid": 10},
            tensors=[_tensor(10, (1, H, S, S), "float")],
        )
        assert (spec.bias, unsupported) == (Bias("per_head", "fp32"), ())

    def test_dropout_probability(self):
        spec, unsupported = _translate(
            attributes={"dropout_probability": 0.1},
            inputs={"seed_tensor_uid": 10, "offset_tensor_uid": 11},
            tensors=[
                _tensor(10, (1, 1, 1, 1), "int64"),
                _tensor(11, (1, 1, 1, 1), "int64"),
            ],
        )
        assert (spec.dropout.p, unsupported) == (pytest.approx(0.1), ())
        # The spec holds it; no forward kernel implements it.
        assert explain_fwd(spec)["declines"] == [
            "dropout: NOT_YET_IMPLEMENTED: no forward kernel implements dropout"
        ]

    @pytest.mark.parametrize(
        "kwargs, key",
        [
            (
                {
                    "inputs": {"scale_tensor_uid": 10},
                    "tensors": [_tensor(10, (1, 1, 1, 1), "float")],
                },
                "scale_tensor",
            ),
            (
                {
                    "inputs": {"block_mask_tensor_uid": 10},
                    "tensors": [_tensor(10, (B, H, 1, 1), "uint8")],
                },
                "block_mask",
            ),
            ({"attributes": {"padding_mask": True}}, "seq_len"),
            (
                {
                    "inputs": {"seq_len_q_tensor_uid": 10},
                    "tensors": [_tensor(10, (B, 1, 1, 1), "int32")],
                },
                "seq_len",
            ),
            (
                {
                    "outputs": {"max_tensor_uid": 10},
                    "tensors": [_tensor(10, (B, H, S, 1), "float")],
                },
                "max / sum_exp",
            ),
            (
                {
                    "attributes": {"generate_stats": True},
                    "outputs": {"stats_tensor_uid": 10},
                    "tensors": [_tensor(10, (B, H, S, 1), "half")],
                },
                "stats",
            ),
            (
                {
                    "attributes": {"generate_stats": True},
                    "outputs": {"stats_tensor_uid": 10},
                    # BSHD-ordered LSE: [B, H, S, 1] dims, S outer to H.
                    "tensors": [
                        _tensor(10, (B, H, S, 1), "float", strides=[S * H, 1, H, 1])
                    ],
                },
                "stats",
            ),
            ({"attributes": {"implementation": "UNIFIED"}}, "implementation"),
            ({"attributes": {"mma_core_mode": "half"}}, "mma_core_mode"),
        ],
    )
    def test_fields_the_spec_cannot_hold_are_listed_not_dropped(self, kwargs, key):
        assert key in _keys(_translate(**kwargs)[1])

    def test_ragged(self):
        graph = _graph(tensors=[_tensor(10, (B + 1, 1, 1, 1), "int32")])
        graph["tensors"][0]["ragged_offset_tensor_uid"] = 10
        assert _keys(_translate(graph)[1]) == ["q"]

    def test_dtype_a_spec_cannot_hold(self):
        graph = _graph()
        for t in graph["tensors"]:
            t["data_type"] = "float"
        with pytest.raises(NotImplementedError, match="q: dtype fp32"):
            _translate(graph)

    def test_unsupported_list_declines_in_explain(self):
        spec, unsupported = _translate(attributes={"padding_mask": True})
        info = explain_fwd(spec, unsupported=unsupported)
        assert info["supported"] is False
        assert info["reason"].startswith("not representable as a spec: seq_len")

    def test_explain_hipdnn_fwd_passes_the_list_on(self):
        graph = _graph(attributes={"padding_mask": True})
        spec, unsupported = _translate(graph)
        info = explain_hipdnn_fwd(graph, "gfx950")
        assert info.pop("spec") == spec.to_json()
        assert info == explain_fwd(spec, unsupported=unsupported)
        assert info["supported"] is False
        assert info["unsupported"] == list(unsupported)

    @pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1250"])
    @pytest.mark.parametrize(
        "data_type,dtype", [("half", "fp16"), ("bfloat16", "bf16")]
    )
    def test_explain_hipdnn_bias_matches_binding_conversion(
        self, monkeypatch, arch, data_type, dtype
    ):
        monkeypatch.setattr(hipdnn_fixtures, "D", 128)
        monkeypatch.setattr(hipdnn_fixtures, "S", 64)
        graph = _graph(
            attributes={"causal_mask_bottom_right": True},
            inputs={"attn_mask_tensor_uid": 10},
            tensors=[_tensor(10, (1, H, 64, 64), data_type)],
        )
        for tensor in graph["tensors"]:
            tensor["data_type"] = data_type
        sdpa = from_hipdnn_graph(graph, arch)
        spec, unsupported = spec_from_sdpa_request(sdpa)
        assert unsupported == ()
        assert spec.bias == Bias("per_head", dtype)

        info = explain_hipdnn_fwd(graph, arch, num_cus=256)
        candidates = sdpa_unified_candidates(sdpa)
        assert info["supported"] == bool(candidates), info["reason"]
        assert info["request"]["attn_bias_dtype"] == "f32"
        assert info["spec"] == spec.to_json()
        assert info["notes"] == [
            f"bias: hipDNN's SDPA binding converts {dtype} to fp32 before "
            "launch; request.attn_bias_dtype describes the converted buffer"
        ]
        if arch == "gfx950":
            assert info["supported"], info["reason"]
            want = dispatch_attention(to_attention_request(sdpa))
            assert info["selected"]["candidate"] == want.candidate.name
            assert info["selected"]["kernel"] == unified_kernel_name(
                attention_problem(want.request), "auto", arch
            )
        direct = explain_fwd(spec)
        assert direct["request"]["attn_bias_dtype"] == "q"
        assert not direct["supported"]
        assert "notes" not in direct

    @pytest.mark.parametrize(
        "data_type,dtype", [("half", "fp16"), ("bfloat16", "bf16")]
    )
    def test_rdna_hipdnn_bias_keeps_input_dtype(self, monkeypatch, data_type, dtype):
        monkeypatch.setattr(hipdnn_fixtures, "D", 128)
        monkeypatch.setattr(hipdnn_fixtures, "S", 64)
        graph = _graph(
            inputs={"attn_mask_tensor_uid": 10},
            tensors=[_tensor(10, (1, H, 64, 64), data_type)],
        )
        for tensor in graph["tensors"]:
            tensor["data_type"] = data_type
        info = explain_hipdnn_fwd(graph, "gfx1151")
        spec, unsupported = spec_from_hipdnn_graph(graph, "gfx1151")
        assert unsupported == ()
        assert spec.bias.dtype == dtype
        assert info["request"]["attn_bias_dtype"] == "q"
        assert info["spec"] == spec.to_json()
        assert not any("converts" in note for note in info.get("notes", ()))

    def test_explain_hipdnn_fwd_notes_the_rdna_engine_kernel(self):
        """On RDNA the shipped hipDNN engines run a catalog object, not the
        kernel rocKE's Python route names; the result says so. The band arches
        get no note when the binding needs no bias conversion."""
        from dispatch.attention_spec.explain import RDNA_HIPDNN_KERNEL_NOTE

        graph = _graph()
        rdna = explain_hipdnn_fwd(graph, "gfx1151")
        assert rdna["supported"], rdna["reason"]
        assert rdna["notes"] == [RDNA_HIPDNN_KERNEL_NOTE]
        assert "notes" not in explain_hipdnn_fwd(graph, "gfx950")


# --- golden regression ---------------------------------------------------------------

_GRAPHS = hipdnn_assets.sdpa_fwd_golden_graphs()
_BUNDLES = hipdnn_assets.golden_bundle_root()


@pytest.mark.skipif(not _GRAPHS, reason=hipdnn_assets.SKIP_REASON)
@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_golden_regression(arch):
    """Against rocKE's Python ``dispatch.sdpa`` route for hipDNN graphs (not
    the C++ ingestor packs shipped hipDNN graphs run): every forward golden the
    spec can hold is supported through the hipDNN explanation exactly when that route's
    unified gate (``sdpa_unified_candidates``, which checks the band the kernels
    compute) admits it, and then selects the same candidate and path and names
    the kernel of the ``auto`` launch ``sdpa_unified_bind`` runs
    (``unified_kernel_name(..., "auto")``, whose path
    ``tests/dispatch/attention/test_auto_launch_path.py`` ties to the runner's
    own choice). The rest list
    why and are declined; that includes goldens only an opt-in dense kernel
    serves (e.g. gfx942 full attention: its unified kernels are bottom-right
    causal only), which a spec reaches through an ``expert`` pin."""
    same = 0
    for path in _GRAPHS:
        graph = json.loads(path.read_text())
        try:
            sdpa = from_hipdnn_graph(graph, arch)
        except ValueError:
            continue  # hipDNN's frontend would not build it either
        try:
            _, unsupported = spec_from_sdpa_request(sdpa)
        except NotImplementedError:
            continue  # FP8 Q / K / V: not a spec dtype
        info = explain_hipdnn_fwd(graph, arch)
        assert json.loads(json.dumps(info)) == info
        name = str(path.relative_to(_BUNDLES))
        if unsupported or not sdpa_unified_candidates(sdpa):
            assert info["supported"] is False, name
            assert info["reason"], name  # declined with a reason, never silently
            continue
        assert info["supported"], (name, info["reason"])
        want = dispatch_attention(to_attention_request(sdpa))
        got = info["selected"]
        assert (got["candidate"], got["path"]) == (
            want.candidate.name,
            getattr(want.spec, "path", ""),
        ), name
        assert got["kernel"] == unified_kernel_name(
            attention_problem(want.request), "auto", arch
        ), name
        same += 1
    # Exact, so a golden that stops matching fails here. gfx942 matches fewer:
    # its full-attention goldens go to the dense kernels. When a golden is
    # added or removed, or a routing change is intended, update the count.
    assert same == {"gfx942": 12, "gfx950": 27}[arch], same
