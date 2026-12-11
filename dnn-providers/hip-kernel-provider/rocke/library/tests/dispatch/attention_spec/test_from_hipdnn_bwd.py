# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``spec_from_hipdnn_bwd``: hipDNN ``SdpaBackwardAttributes`` JSON -> spec.

Graphs are built in the shape ``SdpaBackwardAttributes.hpp`` writes: a node with
``inputs`` / ``outputs`` / ``parameters`` maps and a ``tensors`` list.
"""

from __future__ import annotations

import copy
import json
import re

import pytest

from dispatch.attention_spec import Bias, Mask, Strides, load_spec
from dispatch.attention_spec.explain import explain_bwd, explain_hipdnn_bwd
from dispatch.attention_spec.from_hipdnn import (
    BWD_INPUT_KEYS,
    BWD_NODE_KEYS,
    BWD_OUTPUT_KEYS,
    BWD_PARAMETER_KEYS,
    spec_from_hipdnn_bwd,
    spec_from_hipdnn_bwd_graph,
)
from dispatch.attention_spec.tailor_bwd import tailor_bwd
from tests.sdpa import hipdnn_assets

B, HQ, HKV, SQ, SKV, D = 2, 4, 2, 8, 12, 64

# uid: (name, dims) of the required tensors, in BHSD.
_REQUIRED = {
    0: ("q", (B, HQ, SQ, D)),
    1: ("k", (B, HKV, SKV, D)),
    2: ("v", (B, HKV, SKV, D)),
    3: ("o", (B, HQ, SQ, D)),
    4: ("do", (B, HQ, SQ, D)),
    5: ("stats", (B, HQ, SQ, 1)),
    6: ("dq", (B, HQ, SQ, D)),
    7: ("dk", (B, HKV, SKV, D)),
    8: ("dv", (B, HKV, SKV, D)),
}
_INPUTS = ("q", "k", "v", "o", "do", "stats")


def _row_major(dims):
    strides, acc = [], 1
    for d in reversed(dims):
        strides.append(acc)
        acc *= d
    return list(reversed(strides))


def _tensor(uid, dims, data_type="half", strides=None, **extra):
    entry = {
        "uid": uid,
        "name": f"t{uid}",
        "data_type": data_type,
        "dims": list(dims),
        "strides": list(strides) if strides is not None else _row_major(dims),
        "virtual": False,
    }
    entry.update(extra)
    return entry


def _graph(parameters=None, inputs=None, outputs=None, tensors=()):
    """A one-node backward graph in BHSD; extra uids reference ``tensors`` (uids >= 10)."""
    node = {
        "type": "SdpaBackwardAttributes",
        "name": "SdpaBwd_0",
        "compute_data_type": "float",
        "inputs": {
            f"{n}_tensor_uid": u for u, (n, _) in _REQUIRED.items() if n in _INPUTS
        },
        "outputs": {
            f"{n}_tensor_uid": u for u, (n, _) in _REQUIRED.items() if n not in _INPUTS
        },
        "parameters": {
            "alibi_mask": False,
            "padding_mask": False,
            "causal_mask": False,
            "causal_mask_bottom_right": False,
            "dropout_probability": None,
            "attn_scale_value": 0.125,
            "left_bound": None,
            "right_bound": None,
            "diagonal_alignment": "TOP_LEFT",
        },
    }
    for key in BWD_INPUT_KEYS - set(node["inputs"]):
        node["inputs"][key] = None
    for key in BWD_OUTPUT_KEYS - set(node["outputs"]):
        node["outputs"][key] = None
    node["inputs"].update(inputs or {})
    node["outputs"].update(outputs or {})
    node["parameters"].update(parameters or {})
    all_tensors = [
        _tensor(u, dims, "float" if n == "stats" else "half")
        for u, (n, dims) in _REQUIRED.items()
    ]
    all_tensors.extend(tensors)
    return {"nodes": [node], "tensors": all_tensors}


def _translate(graph=None, **kwargs):
    graph = graph if graph is not None else _graph(**kwargs)
    return spec_from_hipdnn_bwd_graph(graph, "gfx950")


def _retensor(graph, uid, **fields):
    for t in graph["tensors"]:
        if t["uid"] == uid:
            t.update(fields)
    return graph


class TestMinimalNode:
    def test_fields(self):
        spec, unsupported = _translate()
        assert unsupported == ()
        assert spec.directions == ("bwd",)
        assert (spec.dtype, spec.batch, spec.heads.q, spec.heads.kv) == (
            "fp16",
            B,
            HQ,
            HKV,
        )
        assert (spec.seq_len.q, spec.seq_len.kv, spec.head_dim.qk, spec.head_dim.v) == (
            SQ,
            SKV,
            D,
            D,
        )
        assert spec.layout == "bhsd"
        assert spec.scale == 0.125
        assert spec.mask == Mask()
        assert spec.target.arch == "gfx950"
        assert (spec.bwd.deterministic, spec.bwd.dbias) == (False, False)

    def test_spec_round_trips_through_json(self):
        spec, _ = _translate()
        assert load_spec(json.loads(json.dumps(spec.to_json()))) == spec

    def test_uid_mapping_is_accepted(self):
        graph = _graph()
        table = {t["uid"]: t for t in graph["tensors"]}
        assert spec_from_hipdnn_bwd(graph["nodes"][0], table, "gfx950") == _translate()

    def test_scale_is_always_explicit(self):
        """hipDNN's default scale is 1.0, the spec's is 1/sqrt(d)."""
        spec, _ = _translate(parameters={"attn_scale_value": None})
        assert spec.scale == 1.0
        assert spec.to_json()["scale"] == 1.0

    def test_absent_keys_read_as_null(self):
        graph = _graph()
        node = graph["nodes"][0]
        for group in ("inputs", "outputs", "parameters"):
            node[group] = {
                k: v for k, v in node[group].items() if v is not None and v is not False
            }
        assert _translate(graph) == _translate()


class TestLayout:
    def _with_layout(self, perm_strides):
        graph = _graph()
        for uid, (_, dims) in _REQUIRED.items():
            if dims[-1] != 1:
                _retensor(graph, uid, strides=perm_strides(dims))
        return graph

    def test_bshd(self):
        def bshd(dims):
            b, h, s, d = dims
            return [s * h * d, d, h * d, 1]

        spec, unsupported = _translate(self._with_layout(bshd))
        assert (spec.layout, unsupported) == ("bshd", ())

    def test_other_strides_are_explicit(self):
        def padded(dims):
            b, h, s, d = dims
            return [h * s * (d + 8), s * (d + 8), d + 8, 1]

        spec, unsupported = _translate(self._with_layout(padded))
        assert isinstance(spec.layout, Strides)
        assert spec.layout.q == tuple(padded(_REQUIRED[0][1]))
        assert unsupported == ()

    def test_strides_survive_tailoring(self):
        def padded(dims):
            b, h, s, d = dims
            return [h * s * (d + 8), s * (d + 8), d + 8, 1]

        spec, _ = _translate(self._with_layout(padded))
        p = tailor_bwd(spec).problem
        assert p.tensor_strides("dk") == tuple(padded(_REQUIRED[7][1]))
        assert p.tensor_strides("do") == tuple(padded(_REQUIRED[4][1]))

    def test_gradient_with_its_own_layout_is_unsupported(self):
        graph = _retensor(_graph(), 6, strides=[SQ * HQ * D, D, HQ * D, 1])
        _, unsupported = _translate(graph)
        assert len(unsupported) == 1 and unsupported[0].startswith(
            "dq_tensor_uid: strides"
        )


class TestMask:
    @pytest.mark.parametrize(
        "parameters, mask",
        [
            ({}, Mask()),
            ({"causal_mask": True}, Mask.causal("top_left")),
            ({"causal_mask_bottom_right": True}, Mask.causal()),
            ({"right_bound": 0, "diagonal_alignment": "BOTTOM_RIGHT"}, Mask.causal()),
            (
                {
                    "left_bound": 3,
                    "right_bound": 0,
                    "diagonal_alignment": "BOTTOM_RIGHT",
                },
                Mask.sliding_window(3),
            ),
            (
                {"left_bound": 3, "causal_mask_bottom_right": True},
                Mask.sliding_window(3),
            ),
            (
                {"left_bound": 4, "right_bound": 2},
                Mask.sliding_window(4, 2, "top_left"),
            ),
            ({"left_bound": 4}, Mask.sliding_window(4, None, "top_left")),
            ({"left_bound": -1, "right_bound": -1}, Mask()),
        ],
    )
    def test_resolves_like_hipdnn(self, parameters, mask):
        spec, _ = _translate(parameters=parameters)
        assert spec.mask == mask

    def test_left_bound_reaches_the_request_as_a_flash_attention_window(self):
        """hipDNN ``left_bound = L`` keeps L keys; the backward request keeps W + 1."""
        spec, _ = _translate(parameters={"left_bound": 5, "right_bound": 0})
        p = tailor_bwd(spec).problem
        assert (p.left_bound, p.right_bound, p.bottom_right) == (4, 0, False)

    @pytest.mark.parametrize(
        "parameters, match",
        [
            (
                {"causal_mask": True, "causal_mask_bottom_right": True},
                "mutually exclusive",
            ),
            ({"left_bound": 0}, "left_bound"),
            ({"right_bound": -2}, "right_bound"),
            ({"diagonal_alignment": "CENTER"}, "diagonal_alignment"),
            ({"causal_mask": 1}, "expected a bool"),
        ],
    )
    def test_rejects_what_hipdnn_rejects(self, parameters, match):
        with pytest.raises(ValueError, match=match):
            _translate(parameters=parameters)


class TestScale:
    def test_constant_scale_tensor_folds(self):
        spec, unsupported = _translate(
            parameters={"attn_scale_value": None},
            inputs={"scale_tensor_uid": 10},
            tensors=[_tensor(10, (1, 1, 1, 1), "float", value=0.25)],
        )
        assert (spec.scale, unsupported) == (0.25, ())

    @pytest.mark.parametrize(
        "extra", [{}, {"value": 0.25, "is_runtime_pass_by_value": True}]
    )
    def test_run_time_scale_tensor_is_unsupported(self, extra):
        _, unsupported = _translate(
            parameters={"attn_scale_value": None},
            inputs={"scale_tensor_uid": 10},
            tensors=[_tensor(10, (1, 1, 1, 1), "float", **extra)],
        )
        assert [u.split(":")[0] for u in unsupported] == ["scale_tensor_uid"]

    def test_tensor_and_value_are_exclusive(self):
        with pytest.raises(ValueError, match="cannot both be set"):
            _translate(
                inputs={"scale_tensor_uid": 10},
                tensors=[_tensor(10, (1, 1, 1, 1), "float")],
            )


class TestBias:
    @pytest.mark.parametrize(
        "dims, broadcast",
        [
            ((B, HQ, SQ, SKV), "full"),
            ((B, 1, SQ, SKV), "per_batch"),
            ((1, HQ, SQ, SKV), "per_head"),
            ((1, 1, SQ, SKV), "shared"),
        ],
    )
    def test_broadcast(self, dims, broadcast):
        spec, unsupported = _translate(
            inputs={"attn_mask_tensor_uid": 10},
            outputs={"dbias_tensor_uid": 11},
            tensors=[_tensor(10, dims, "float"), _tensor(11, dims, "float")],
        )
        assert spec.bias == Bias(broadcast, "fp32")
        assert spec.bwd.dbias is True
        assert unsupported == ()

    def test_bias_in_the_io_dtype(self):
        spec, _ = _translate(
            inputs={"attn_mask_tensor_uid": 10}, tensors=[_tensor(10, (B, HQ, SQ, SKV))]
        )
        assert (spec.bias.dtype, spec.bwd.dbias) == ("fp16", False)

    @pytest.mark.parametrize(
        "dims, data_type",
        [
            ((B, HQ, SQ, 1), "float"),
            ((3, HQ, SQ, SKV), "float"),
            ((B, HQ, SQ, SKV), "bfloat16"),
            # Neither 1 nor HQ heads: not per_batch.
            ((B, 2, SQ, SKV), "float"),
            # Rank 3.
            ((B, SQ, SKV), "float"),
        ],
    )
    def test_shapes_and_dtypes_the_spec_cannot_hold(self, dims, data_type):
        spec, unsupported = _translate(
            inputs={"attn_mask_tensor_uid": 10}, tensors=[_tensor(10, dims, data_type)]
        )
        assert spec.bias is None
        assert [u.split(":")[0] for u in unsupported] == ["attn_mask_tensor_uid"]

    @pytest.mark.parametrize(
        "strides",
        [
            # A broadcast view: full dims, zero batch and head strides.
            [0, 0, SKV, 1],
            # Padded rows.
            [HQ * SQ * (SKV + 4), SQ * (SKV + 4), SKV + 4, 1],
        ],
    )
    def test_bias_that_is_not_packed(self, strides):
        spec, unsupported = _translate(
            inputs={"attn_mask_tensor_uid": 10},
            outputs={"dbias_tensor_uid": 11},
            tensors=[
                _tensor(10, (B, HQ, SQ, SKV), "float", strides=strides),
                _tensor(11, (B, HQ, SQ, SKV), "float"),
            ],
        )
        assert (spec.bias, spec.bwd.dbias) == (None, False)
        assert [u.split(":")[0] for u in unsupported] == ["attn_mask_tensor_uid"]

    def test_a_size_one_dim_may_have_any_stride(self):
        spec, unsupported = _translate(
            inputs={"attn_mask_tensor_uid": 10},
            tensors=[_tensor(10, (1, 1, SQ, SKV), "float", strides=[0, 7, SKV, 1])],
        )
        assert (spec.bias, unsupported) == (Bias("shared", "fp32"), ())

    @pytest.mark.parametrize(
        "dbias, field",
        [
            (_tensor(11, (1, 1, SQ, SKV), "float"), "dims"),
            (_tensor(11, (B, HQ, SQ, SKV), "half"), "dtype"),
            (
                _tensor(
                    11,
                    (B, HQ, SQ, SKV),
                    "float",
                    strides=[HQ * SQ * (SKV + 4), SQ * (SKV + 4), SKV + 4, 1],
                ),
                "strides",
            ),
        ],
    )
    def test_dbias_in_another_layout_is_unsupported(self, dbias, field):
        spec, unsupported = _translate(
            inputs={"attn_mask_tensor_uid": 10},
            outputs={"dbias_tensor_uid": 11},
            tensors=[_tensor(10, (B, HQ, SQ, SKV), "float"), dbias],
        )
        assert spec.bias == Bias("full", "fp32")
        assert spec.bwd.dbias is False
        assert len(unsupported) == 1
        assert unsupported[0].startswith(f"dbias_tensor_uid: {field} ")

    def test_dbias_without_bias(self):
        spec, unsupported = _translate(
            outputs={"dbias_tensor_uid": 11},
            tensors=[_tensor(11, (B, HQ, SQ, SKV), "float")],
        )
        assert spec.bwd.dbias is False
        assert [u.split(":")[0] for u in unsupported] == ["dbias_tensor_uid"]


class TestOtherFields:
    def test_dropout_probability(self):
        spec, unsupported = _translate(
            parameters={"dropout_probability": 0.1},
            inputs={"seed_tensor_uid": 10, "offset_tensor_uid": 11},
            tensors=[
                _tensor(10, (1, 1, 1, 1), "int64"),
                _tensor(11, (1, 1, 1, 1), "int64"),
            ],
        )
        assert (spec.dropout.p, unsupported) == (pytest.approx(0.1), ())

    @pytest.mark.parametrize("probability", [None, 0.0])
    def test_zero_probability_is_no_dropout(self, probability):
        spec, _ = _translate(parameters={"dropout_probability": probability})
        assert spec.dropout is None

    @pytest.mark.parametrize(
        "group, key, parameters",
        [
            ("inputs", "dropout_mask_tensor_uid", {"dropout_probability": 0.1}),
            ("inputs", "dropout_scale_tensor_uid", {"dropout_probability": 0.1}),
            ("inputs", "dropout_scale_inv_tensor_uid", {"dropout_probability": 0.1}),
            ("inputs", "seed_tensor_uid", {}),
            ("outputs", "rng_dump_tensor_uid", {}),
            ("inputs", "seq_len_q_tensor_uid", {}),
            ("inputs", "seq_len_kv_tensor_uid", {}),
            ("outputs", "dsink_token_tensor_uid", {}),
        ],
    )
    def test_fields_the_spec_cannot_hold_are_listed_not_dropped(
        self, group, key, parameters
    ):
        """Uid 0 is valid: the check is on null, not on truthiness."""
        graph = _graph(
            parameters=parameters, tensors=[_tensor(10, (B, 1, 1, 1), "int32")]
        )
        graph["nodes"][0][group][key] = 10
        _, unsupported = _translate(graph)
        assert key in [u.split(":")[0] for u in unsupported]

    def test_padding_mask_is_unsupported(self):
        _, unsupported = _translate(parameters={"padding_mask": True})
        assert [u.split(":")[0] for u in unsupported] == ["padding_mask"]

    def test_sinks_alibi_deterministic(self):
        spec, unsupported = _translate(
            parameters={"alibi_mask": True, "is_deterministic_algorithm": True},
            inputs={"sink_token_tensor_uid": 10},
            outputs={"dsink_token_tensor_uid": 11},
            tensors=[
                _tensor(10, (1, HQ, 1, 1), "float"),
                _tensor(11, (1, HQ, 1, 1), "float"),
            ],
        )
        assert (spec.sinks, spec.alibi, spec.bwd.deterministic, unsupported) == (
            True,
            True,
            True,
            (),
        )

    def test_workspace_hints_are_derived_not_read(self):
        """max_total_seq_len_q/kv bound packed token spans; tailoring derives them."""
        spec, unsupported = _translate(
            parameters={"max_total_seq_len_q": 99, "max_total_seq_len_kv": 99}
        )
        assert (spec, unsupported) == _translate()

    def test_ragged_tokens_are_unsupported(self):
        graph = _graph(tensors=[_tensor(10, (B + 1, 1, 1, 1), "int32")])
        _retensor(graph, 0, ragged_offset_tensor_uid=10)
        _, unsupported = _translate(graph)
        assert [u.split(":")[0] for u in unsupported] == ["q_tensor_uid"]

    def test_v_heads_differ_from_k_heads(self):
        graph = _graph()
        for uid in (2, 8):
            _retensor(
                graph, uid, dims=[B, 1, SKV, D], strides=_row_major((B, 1, SKV, D))
            )
        _, unsupported = _translate(graph)
        assert [u.split(":")[0] for u in unsupported] == ["v_tensor_uid"]

    def test_mixed_dtypes_and_compute_type(self):
        graph = _retensor(_graph(), 6, data_type="float")
        graph["nodes"][0]["compute_data_type"] = "half"
        _, unsupported = _translate(graph)
        assert [u.split(":")[0] for u in unsupported] == [
            "dq_tensor_uid",
            "compute_data_type",
        ]

    def test_lse_must_be_packed_fp32(self):
        graph = _retensor(_graph(), 5, strides=[HQ * SQ, 1, HQ, 1], data_type="half")
        _, unsupported = _translate(graph)
        assert [u.split(":")[0] for u in unsupported] == [
            "stats_tensor_uid",
            "stats_tensor_uid",
        ]

    def test_bf16(self):
        graph = _graph()
        for t in graph["tensors"]:
            if t["data_type"] == "half":
                t["data_type"] = "bfloat16"
        assert _translate(graph)[0].dtype == "bf16"

    def test_dtype_a_spec_cannot_hold(self):
        graph = _graph()
        for t in graph["tensors"]:
            t["data_type"] = "float"
        with pytest.raises(NotImplementedError, match="q_tensor_uid: dtype fp32"):
            _translate(graph)


class TestExplainHipdnn:
    def test_matches_explain_of_the_translated_spec(self):
        graph = _graph()
        spec, unsupported = _translate(graph)
        info = explain_hipdnn_bwd(graph, "gfx950")
        assert info.pop("spec") == spec.to_json()
        assert info == explain_bwd(spec, unsupported=unsupported)

    def test_a_field_the_spec_cannot_hold_is_a_decline(self):
        """``explain_bwd(spec)`` alone would call this node supported."""
        graph = _graph(parameters={"padding_mask": True})
        spec, _ = _translate(graph)
        assert explain_bwd(spec)["supported"] is True
        info = explain_hipdnn_bwd(graph, "gfx950")
        assert info["supported"] is False
        assert info["unsupported"][0].startswith("padding_mask: ")
        assert json.loads(json.dumps(info)) == info


def _drop(group, key):
    def edit(g):
        del g["nodes"][0][group][key]

    return edit


def _set(group, key, value):
    def edit(g):
        g["nodes"][0][group][key] = value

    return edit


class TestMalformed:
    @pytest.mark.parametrize(
        "edit, match",
        [
            (_set("type", None, None), None),
            (_drop("inputs", "stats_tensor_uid"), "missing required stats_tensor_uid"),
            (_drop("outputs", "dk_tensor_uid"), "missing required dk_tensor_uid"),
            (_set("inputs", "k_tensor_uid", 99), "uid 99, which is not in the graph"),
            (
                lambda g: _retensor(g, 3, dims=[B, HQ, SQ, D + 1]),
                re.escape("o_tensor_uid: dims"),
            ),
            (
                lambda g: _retensor(g, 5, dims=[B, HQ, SQ], strides=[HQ * SQ, SQ, 1]),
                "expected 4 dims",
            ),
        ],
    )
    def test_rejected(self, edit, match):
        graph = _graph()
        if match is None:
            graph["nodes"][0]["type"] = "SdpaAttributes"
            with pytest.raises(
                ValueError, match="expected one SdpaBackwardAttributes node"
            ):
                _translate(graph)
            with pytest.raises(
                ValueError, match="expected an SdpaBackwardAttributes node"
            ):
                spec_from_hipdnn_bwd(graph["nodes"][0], graph["tensors"], "gfx950")
            return
        edit(graph)
        with pytest.raises(ValueError, match=match):
            _translate(graph)

    @pytest.mark.parametrize(
        "edit",
        [
            lambda g: g["nodes"][0].update(attributes={}),
            lambda g: g["nodes"][0]["inputs"].update(page_table_k_tensor_uid=None),
            lambda g: g["nodes"][0]["outputs"].update(o_tensor_uid=None),
            lambda g: g["nodes"][0]["parameters"].update(generate_stats=True),
            lambda g: g["tensors"][0].update(layout="bshd"),
        ],
    )
    def test_unknown_keys_are_rejected_not_dropped(self, edit):
        graph = _graph()
        edit(graph)
        with pytest.raises(ValueError, match="keys hipDNN does not write"):
            _translate(graph)

    def test_graph_with_two_backward_nodes(self):
        graph = _graph()
        graph["nodes"].append(copy.deepcopy(graph["nodes"][0]))
        with pytest.raises(ValueError, match="found 2"):
            _translate(graph)


# --- the hipDNN sources ----------------------------------------------------------

_HELPER = hipdnn_assets.sdpa_bwd_json_helper()
_TEMPLATES = hipdnn_assets.sdpa_bwd_graph_templates()
_GRAPHS = hipdnn_assets.sdpa_bwd_golden_graphs()
_BUNDLES = hipdnn_assets.golden_bundle_root()


def test_hipdnn_assets_are_present_when_required(request):
    if not request.config.getoption("--rocke-require-hipdnn-assets"):
        pytest.skip("--rocke-require-hipdnn-assets not given")
    assert _HELPER is not None, hipdnn_assets.SKIP_REASON
    assert _TEMPLATES, hipdnn_assets.SKIP_REASON
    assert _GRAPHS, hipdnn_assets.SKIP_REASON


@pytest.mark.skipif(_HELPER is None, reason=hipdnn_assets.SKIP_REASON)
def test_key_sets_match_the_json_helper():
    """``SdpaBackwardAttributes.hpp``'s ``to_json`` writes exactly these keys."""
    source = _HELPER.read_text()
    to_json = source[
        source.index("to_json") : source.index("namespace hipdnn_flatbuffers_sdk::json")
    ]
    written = {
        group: set(re.findall(rf'\b{group}\["(\w+)"\]', to_json))
        for group in ("inputs", "outputs", "params")
    }
    assert written["inputs"] == BWD_INPUT_KEYS
    assert written["outputs"] == BWD_OUTPUT_KEYS
    assert written["params"] == BWD_PARAMETER_KEYS
    assert set(re.findall(r'sdpaJson\["(\w+)"\]', to_json)) == {
        "inputs",
        "outputs",
        "parameters",
    }
    assert {"inputs", "outputs", "parameters"} < BWD_NODE_KEYS


@pytest.mark.skipif(not _TEMPLATES, reason=hipdnn_assets.SKIP_REASON)
@pytest.mark.parametrize("path", _TEMPLATES, ids=lambda p: str(p.relative_to(_BUNDLES)))
def test_graph_templates_use_known_keys(path):
    for node in json.loads(path.read_text())["nodes"]:
        if node["type"] != "SdpaBackwardAttributes":
            continue
        assert set(node) <= BWD_NODE_KEYS
        assert set(node["inputs"]) <= BWD_INPUT_KEYS
        assert set(node["outputs"]) <= BWD_OUTPUT_KEYS
        assert set(node["parameters"]) <= BWD_PARAMETER_KEYS


@pytest.mark.skipif(not _GRAPHS, reason=hipdnn_assets.SKIP_REASON)
@pytest.mark.parametrize("path", _GRAPHS, ids=lambda p: str(p.relative_to(_BUNDLES)))
@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_golden_bundle_graphs_translate_and_explain(path, arch):
    """Every backward golden becomes a spec, and explain gives a route or a decline."""
    spec, unsupported = spec_from_hipdnn_bwd_graph(json.loads(path.read_text()), arch)
    assert load_spec(json.loads(json.dumps(spec.to_json()))) == spec
    info = explain_bwd(spec, unsupported=unsupported)
    assert json.loads(json.dumps(info)) == info
    if info["supported"]:
        assert info["selected"]["candidate"].endswith(arch)
    else:
        assert info["reason"]
        assert bool(unsupported) == info["reason"].startswith("not representable")
