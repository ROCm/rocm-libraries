# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``from_hipdnn``: hipDNN flatbuffer JSON -> ``SdpaRequest``.

Graphs are built in the shape hipDNN's JSON helpers and golden generator write:
a node with ``inputs`` / ``outputs`` / ``attributes`` and a ``tensors`` list.
"""

from __future__ import annotations

import json
import re

import pytest
from rocke.tests.bool_flags import bool_flag_refusal

from dispatch.sdpa import SdpaRequest, from_hipdnn, from_hipdnn_graph
from tests.sdpa import hipdnn_assets

B, H, S, D = 2, 4, 8, 16

_INPUT_UIDS = (
    "attn_mask_tensor_uid",
    "scale_tensor_uid",
    "seq_len_q_tensor_uid",
    "seq_len_kv_tensor_uid",
    "seed_tensor_uid",
    "offset_tensor_uid",
    "dropout_mask_tensor_uid",
    "dropout_scale_tensor_uid",
    "page_table_k_tensor_uid",
    "page_table_v_tensor_uid",
    "block_mask_tensor_uid",
    "sink_token_tensor_uid",
    "cu_seq_len_q_tensor_uid",
    "cu_seq_len_kv_tensor_uid",
    "descale_q_tensor_uid",
    "descale_k_tensor_uid",
    "descale_v_tensor_uid",
    "descale_s_tensor_uid",
    "scale_s_tensor_uid",
    "scale_o_tensor_uid",
)
_OUTPUT_UIDS = (
    "stats_tensor_uid",
    "max_tensor_uid",
    "sum_exp_tensor_uid",
    "rng_dump_tensor_uid",
    "amax_s_tensor_uid",
    "amax_o_tensor_uid",
)


def _tensor(uid, dims, data_type="half", **extra):
    strides, acc = [], 1
    for d in reversed(dims):
        strides.append(acc)
        acc *= d
    entry = {
        "uid": uid,
        "name": f"t{uid}",
        "data_type": data_type,
        "dims": list(dims),
        "strides": list(reversed(strides)),
        "virtual": False,
    }
    entry.update(extra)
    return entry


def _graph(attributes=None, inputs=None, outputs=None, tensors=()):
    """A one-node SDPA graph; extra uids reference ``tensors`` (uids >= 10)."""
    node = {
        "type": "SdpaAttributes",
        "name": "",
        "compute_data_type": "float",
        "inputs": {"q_tensor_uid": 0, "k_tensor_uid": 1, "v_tensor_uid": 2},
        "outputs": {"o_tensor_uid": 3},
        "attributes": {
            "generate_stats": None,
            "alibi_mask": False,
            "padding_mask": False,
            "causal_mask": False,
            "causal_mask_bottom_right": False,
            "dropout_probability": None,
            "attn_scale_value": None,
            "left_bound": None,
            "right_bound": None,
            "max_seq_len_kv": None,
            "diagonal_alignment": "TOP_LEFT",
            "mma_core_mode": "unset",
            "implementation": "AUTO",
        },
    }
    node["inputs"].update({key: None for key in _INPUT_UIDS})
    node["outputs"].update({key: None for key in _OUTPUT_UIDS})
    node["inputs"].update(inputs or {})
    node["outputs"].update(outputs or {})
    node["attributes"].update(attributes or {})
    primaries = [_tensor(uid, (B, H, S, D)) for uid in range(4)]
    return {"nodes": [node], "tensors": primaries + list(tensors)}


def _request(**kwargs) -> SdpaRequest:
    return from_hipdnn_graph(_graph(**kwargs), "gfx950")


def test_minimal_node():
    req = _request()
    assert req.q.dims == (B, H, S, D) and req.q.dtype == "fp16"
    assert (req.scale_source, req.scale) == ("default", 1.0)
    assert (req.diagonal, req.left_bound, req.right_bound) == ("top_left", -1, -1)
    assert req.compute_dtype == "fp32"
    assert req.features() == {"layout_bhsd"}


def test_from_hipdnn_accepts_a_uid_mapping():
    graph = _graph()
    tensors = {t["uid"]: t for t in graph["tensors"]}
    assert from_hipdnn(graph["nodes"][0], tensors, "gfx950") == _request()


# --- mask resolution: the deprecated flags merge with the stored bounds ----------
# Expected values are what hipDNN's resolvers return: ``extractDiagonalBandParams``
# (test_sdk PlanUtils.hpp) and ``resolveDiagonalBand`` (asm SDPA engine).


@pytest.mark.parametrize(
    "attributes, band",
    [
        ({}, ("top_left", -1, -1)),
        ({"right_bound": 0}, ("top_left", -1, 0)),
        ({"left_bound": 3}, ("top_left", 3, -1)),
        (
            {"left_bound": 3, "right_bound": 0, "diagonal_alignment": "BOTTOM_RIGHT"},
            ("bottom_right", 3, 0),
        ),
        # A deprecated flag alone is causal.
        ({"causal_mask": True}, ("top_left", -1, 0)),
        ({"causal_mask_bottom_right": True}, ("bottom_right", -1, 0)),
        # causal_mask keeps the stored alignment; the bottom-right flag forces it.
        (
            {"causal_mask": True, "diagonal_alignment": "BOTTOM_RIGHT"},
            ("bottom_right", -1, 0),
        ),
        (
            {"causal_mask_bottom_right": True, "diagonal_alignment": "TOP_LEFT"},
            ("bottom_right", -1, 0),
        ),
        # The stored bounds apply on top of the flag: a sliding window, not causal.
        ({"causal_mask_bottom_right": True, "left_bound": 3}, ("bottom_right", 3, 0)),
        ({"causal_mask": True, "left_bound": 3}, ("top_left", 3, 0)),
        (
            {
                "causal_mask": True,
                "left_bound": 5,
                "right_bound": 2,
                "diagonal_alignment": "BOTTOM_RIGHT",
            },
            ("bottom_right", 5, 2),
        ),
        (
            {"causal_mask_bottom_right": True, "left_bound": 5, "right_bound": 2},
            ("bottom_right", 5, 2),
        ),
        # An unset right bound (-1) does not override the flag's right bound of 0.
        ({"causal_mask": True, "right_bound": -1}, ("top_left", -1, 0)),
    ],
)
def test_mask_merges_deprecated_flags_like_hipdnn(attributes, band):
    req = _request(attributes=attributes)
    assert (req.diagonal, req.left_bound, req.right_bound) == band


@pytest.mark.parametrize(
    "attributes",
    [
        {"left_bound": -4, "right_bound": -9},
        {"left_bound": -2},
        {"right_bound": -2},
        # The flag's right bound of 0 must not mask an invalid stored bound.
        {"causal_mask": True, "right_bound": -5},
        {"causal_mask_bottom_right": True, "left_bound": -3},
        # SdpaFwdNode rejects left_bound = 0 (SEM-005): a provider's L - 1
        # would turn it into the unbounded -1.
        {"left_bound": 0},
        {"causal_mask": True, "left_bound": 0},
    ],
)
def test_bounds_outside_hipdnn_domain_are_rejected(attributes):
    with pytest.raises(
        ValueError, match=r"left_bound must be -1 \(unbounded\) or >= 1"
    ):
        _request(attributes=attributes)


@pytest.mark.parametrize(
    "attributes",
    [
        # int() would read -1.75 as the unbounded -1.
        {"left_bound": -1.75},
        {"left_bound": 2.5},
        {"right_bound": "0"},
        {"causal_mask": True, "left_bound": 3.0},
    ],
)
def test_non_integer_bounds_are_rejected(attributes):
    with pytest.raises(ValueError, match="must be an integer"):
        _request(attributes=attributes)


def test_flag_with_a_stored_left_bound_is_a_window_not_causal():
    """The merged band is a sliding window, so a causal-only kernel must decline it."""
    req = _request(attributes={"causal_mask_bottom_right": True, "left_bound": 3})
    assert req.features() >= {"window"} and "causal_tl" not in req.features()


def test_both_deprecated_causal_flags_are_rejected():
    with pytest.raises(ValueError, match="mutually exclusive"):
        _request(attributes={"causal_mask": True, "causal_mask_bottom_right": True})


@pytest.mark.parametrize(
    "attribute",
    [
        "alibi_mask",
        "padding_mask",
        "causal_mask",
        "causal_mask_bottom_right",
        "generate_stats",
    ],
)
@pytest.mark.parametrize("value", ["false", 0, 1])
def test_non_boolean_flags_are_rejected(attribute, value):
    """``bool("false")`` is true, so coercing would flip the flag."""
    message = bool_flag_refusal(
        attribute, value, what="hipDNN SDPA node", allow_none=True
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        _request(attributes={attribute: value})


# --- scale: exactly one source ---------------------------------------------------


def test_scale_value():
    req = _request(attributes={"attn_scale_value": 0.125})
    assert (req.scale_source, req.scale) == ("value", 0.125)


def test_scale_value_one_is_the_default_scale():
    """hipDNN reads an unset scale as 1.0, so a baked 1.0 is the same request."""
    baked = _request(attributes={"attn_scale_value": 1.0})
    assert (baked.scale_source, baked.scale) == ("default", 1.0)
    assert baked == _request() and baked.normalized() == _request().normalized()


@pytest.mark.parametrize("probability", [None, 0.0, 0])
def test_zero_dropout_probability_is_no_dropout(probability):
    """SdpaRequest drops a dropout group whose probability is unset or zero and
    that names no tensor, as the asm SDPA engine gates on "unset or zero"."""
    req = _request(attributes={"dropout_probability": probability})
    assert req.dropout is None and "dropout" not in req.features()
    assert req == _request()


@pytest.mark.parametrize("probability", [0.0, 0])
def test_zero_probability_with_seed_and_offset_is_no_dropout(probability):
    """hipDNN's references compute probability 0 without a mask, dropout scale
    or rng_dump as the graph without dropout fields (``isSdpaZeroProbabilityDropout``):
    seed and offset are not read, so the request is the no-dropout one."""
    rng = [_tensor(10, (1,), "int64"), _tensor(11, (1,), "int64")]
    req = _request(
        attributes={"dropout_probability": probability},
        inputs={"seed_tensor_uid": 10, "offset_tensor_uid": 11},
        tensors=rng,
    )
    assert req.dropout is None and "dropout" not in req.features()
    assert req == _request()


@pytest.mark.parametrize(
    "inputs",
    [
        {"seed_tensor_uid": 10, "offset_tensor_uid": 11},
        {"seed_tensor_uid": 10},
        {"offset_tensor_uid": 11},
    ],
)
def test_seed_or_offset_without_a_probability_stays_a_dropout_request(inputs):
    """hipDNN declines a seed or offset named without a probability
    (SdpaSemanticsRegister SEM-015), so the request keeps it for the gates."""
    rng = [_tensor(10, (1,), "int64"), _tensor(11, (1,), "int64")]
    req = _request(inputs=inputs, tensors=rng)
    assert req.dropout is not None and req.dropout.probability is None
    assert "dropout" in req.features()


@pytest.mark.parametrize(
    "where, key, dims, feature",
    [
        ("inputs", "dropout_mask_tensor_uid", (B, H, S, S), "dropout_mask"),
        ("inputs", "dropout_scale_tensor_uid", (1,), "dropout_scale"),
        ("outputs", "rng_dump_tensor_uid", (B, H, S, S), "rng_dump"),
    ],
)
def test_zero_probability_with_a_mask_scale_or_dump_is_still_dropout(
    where, key, dims, feature
):
    """A mask, scale or dump keeps the group a dropout request at p = 0, so
    admission still decides whether a kernel serves it."""
    req = _request(
        attributes={"dropout_probability": 0.0},
        tensors=[_tensor(10, dims, "float")],
        **{where: {key: 10}},
    )
    assert req.dropout is not None
    assert {"dropout", feature} <= req.features()


def test_scale_tensor():
    req = _request(
        inputs={"scale_tensor_uid": 10}, tensors=[_tensor(10, (1,), "float")]
    )
    assert req.scale_source == "tensor" and req.scale_tensor.dims == (1,)
    assert "scale_tensor" in req.features()


def test_compile_time_constant_scale_tensor_folds_to_value():
    """A stored value that is not runtime pass-by-value never changes: bake it."""
    scale = _tensor(10, (1,), "float", value_type="Float32Value", value=0.5)
    req = _request(inputs={"scale_tensor_uid": 10}, tensors=[scale])
    assert (req.scale_source, req.scale, req.scale_tensor) == ("value", 0.5, None)


@pytest.mark.parametrize(
    "edit, match",
    [
        ({"dims": [2], "strides": [1]}, "volume 1"),
        ({"data_type": "fp12"}, "data_type"),
        ({"stride_order": [0]}, "hipDNN does not write"),
    ],
)
def test_constant_scale_tensor_is_validated_before_folding(edit, match):
    """Folding a value must not skip the checks the tensor would have had."""
    scale = _tensor(10, (1,), "float", value_type="Float32Value", value=0.5)
    scale.update(edit)
    with pytest.raises(ValueError, match=match):
        _request(inputs={"scale_tensor_uid": 10}, tensors=[scale])


def test_runtime_by_value_scale_tensor_is_not_baked():
    """The caller supplies a runtime scalar per call, so its stored value must not
    be frozen into the request or split the cache key."""

    def request(value):
        scale = _tensor(
            10,
            (1,),
            "float",
            is_runtime_pass_by_value=True,
            value_type="Float32Value",
            value=value,
        )
        return _request(inputs={"scale_tensor_uid": 10}, tensors=[scale])

    first, second = request(0.25), request(0.5)
    assert first.scale_source == "tensor" and first.scale_tensor.by_value
    assert "scale_tensor" in first.features()
    assert first == second and first.normalized() == second.normalized()


def test_non_boolean_pass_by_value_is_rejected():
    """A truthy ``"false"`` would keep a compile-time constant scale unfolded."""
    scale = _tensor(10, (1,), "float", is_runtime_pass_by_value="false", value=0.5)
    message = bool_flag_refusal(
        "is_runtime_pass_by_value",
        "false",
        what="hipDNN tensor uid 10",
        allow_none=True,
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        _request(inputs={"scale_tensor_uid": 10}, tensors=[scale])


def test_scale_tensor_and_value_are_exclusive():
    with pytest.raises(ValueError, match="cannot both be set"):
        _request(
            attributes={"attn_scale_value": 0.5},
            inputs={"scale_tensor_uid": 10},
            tensors=[_tensor(10, (1,), "float")],
        )


# --- every other field lands somewhere ---------------------------------------------


def test_stats_needs_generate_stats_and_a_tensor():
    lse = [_tensor(10, (B, H, S, 1), "float")]
    # The hipDNN frontend never writes a stats uid without generate_stats.
    with pytest.raises(ValueError, match="generate_stats"):
        _request(outputs={"stats_tensor_uid": 10}, tensors=lse)
    req = _request(
        attributes={"generate_stats": True},
        outputs={"stats_tensor_uid": 10},
        tensors=lse,
    )
    assert req.stats.dims == (B, H, S, 1) and "lse" in req.features()
    # And the reverse: asking for stats without a tensor must not drop the LSE
    # request, or a kernel that writes no LSE would be admitted.
    with pytest.raises(ValueError, match="stats_tensor_uid is not set"):
        _request(attributes={"generate_stats": True})


@pytest.mark.parametrize(
    "kwargs, feature",
    [
        ({"attributes": {"alibi_mask": True}}, "alibi"),
        ({"attributes": {"padding_mask": True}}, "padded"),
        ({"inputs": {"seq_len_q_tensor_uid": 11}}, "padded"),
        ({"inputs": {"attn_mask_tensor_uid": 10}}, "bias"),
        ({"inputs": {"block_mask_tensor_uid": 10}}, "block_mask"),
        ({"inputs": {"sink_token_tensor_uid": 12}}, "sinks"),
        ({"attributes": {"dropout_probability": 0.1}}, "dropout"),
        ({"inputs": {"dropout_mask_tensor_uid": 10}}, "dropout_mask"),
        ({"outputs": {"rng_dump_tensor_uid": 10}}, "rng_dump"),
        ({"inputs": {"descale_q_tensor_uid": 10}}, "fp8"),
        ({"inputs": {"scale_o_tensor_uid": 10}}, "fp8_s_o"),
        ({"outputs": {"amax_s_tensor_uid": 10}}, "fp8_s_o"),
        ({"outputs": {"max_tensor_uid": 10}}, "max_sum_exp"),
        ({"outputs": {"sum_exp_tensor_uid": 10}}, "max_sum_exp"),
        ({"attributes": {"mma_core_mode": "float"}}, "mma_core_mode"),
        ({"attributes": {"implementation": "UNIFIED"}}, "implementation_hint"),
    ],
)
def test_field_reaches_features(kwargs, feature):
    extra = [
        _tensor(10, (1, 1, S, S), "float"),
        _tensor(11, (B, 1, 1, 1), "int32"),
        _tensor(12, (1, H, 1, 1), "float"),
    ]
    req = _request(tensors=extra, **kwargs)
    assert feature in req.features()


def _ragged_graph(offset_dtype="int32"):
    graph = _graph(tensors=[_tensor(10, (B + 1, 1, 1, 1), offset_dtype)])
    for t in graph["tensors"][:4]:
        t["data_type"] = "BFLOAT16"  # flatc spells enums in upper case
        t["strides"] = [S * H * D, D, H * D, 1]
        t["ragged_offset_tensor_uid"] = 10
        t["ragged_offset_multiplier"] = H * D
    graph["nodes"][0]["compute_data_type"] = "half"
    return graph


def test_ragged_and_dtypes_map():
    req = from_hipdnn_graph(_ragged_graph(), "gfx950")
    assert req.q.dtype == "bf16" and req.compute_dtype == "fp16"
    assert req.q.ragged and req.q.ragged_offset_multiplier == H * D
    assert req.q.ragged_offset.dtype == "int32"
    assert req.q.ragged_offset.dims == (B + 1, 1, 1, 1)
    assert {"ragged", "layout_bshd", "compute_dtype"} <= req.features()


def test_ragged_offset_dtype_reaches_the_request():
    """hipDNN accepts int32 and int64 offsets; a kernel must know which it loads."""
    narrow = from_hipdnn_graph(_ragged_graph("int32"), "gfx950")
    wide = from_hipdnn_graph(_ragged_graph("int64"), "gfx950")
    assert wide.q.ragged_offset.dtype == "int64"
    assert wide != narrow and wide.normalized() != narrow.normalized()


def test_ragged_offset_uid_is_not_part_of_the_identity():
    graph = _ragged_graph()
    graph["tensors"][-1]["uid"] = 42
    for t in graph["tensors"][:4]:
        t["ragged_offset_tensor_uid"] = 42
    assert from_hipdnn_graph(graph, "gfx950") == from_hipdnn_graph(
        _ragged_graph(), "gfx950"
    )


@pytest.mark.parametrize(
    "graph_edit, match",
    [
        (
            lambda g: g["tensors"][0].update(ragged_offset_tensor_uid=99),
            "ragged offset uid 99, which is not in the graph",
        ),
        (
            lambda g: g["tensors"][-1].update(ragged_offset_tensor_uid=10),
            "is itself ragged",
        ),
        (lambda g: g["tensors"][-1].update(data_type="float"), "ragged_offset dtype"),
        (lambda g: g["tensors"][-1].update(dims=[B, 1, 1, 1]), "B \\+ 1"),
    ],
)
def test_invalid_ragged_offsets_are_rejected(graph_edit, match):
    graph = _ragged_graph()
    graph_edit(graph)
    with pytest.raises(ValueError, match=match):
        from_hipdnn_graph(graph, "gfx950")


@pytest.mark.parametrize(
    "graph_edit, match",
    [
        (lambda g: g["nodes"][0].update(type="MatmulAttributes"), "SdpaAttributes"),
        (lambda g: g["nodes"][0].pop("type"), "missing its 'type'"),
        (lambda g: g["nodes"][0]["inputs"].update(q_tensor_uid=None), "missing"),
        (lambda g: g["nodes"][0]["inputs"].update(seed_tensor_uid=99), "uid 99"),
        (lambda g: g["tensors"][0].update(data_type="fp12"), "data_type"),
        (lambda g: g["tensors"][1].update(dims=[B, H, S, 2 * D]), "head dim"),
    ],
)
def test_malformed_graphs_are_rejected(graph_edit, match):
    graph = _graph()
    graph_edit(graph)
    with pytest.raises(ValueError, match=match):
        from_hipdnn_graph(graph, "gfx950")


@pytest.mark.parametrize(
    "graph_edit",
    [
        pytest.param(lambda g: g["nodes"][0].update(sdpa_version=2), id="node"),
        pytest.param(
            lambda g: g["nodes"][0]["inputs"].update(rope_tensor_uid=None), id="input"
        ),
        pytest.param(
            lambda g: g["nodes"][0]["outputs"].update(lse_tensor_uid=None), id="output"
        ),
        pytest.param(
            lambda g: g["nodes"][0]["attributes"].update(softcap=30.0), id="attribute"
        ),
        pytest.param(
            lambda g: g["nodes"][0]["attributes"].update(causal_mask_botom_right=True),
            id="misspelt_attribute",
        ),
        pytest.param(lambda g: g["tensors"][0].update(stride_order=[0]), id="tensor"),
    ],
)
def test_unknown_keys_are_rejected_not_dropped(graph_edit):
    """A key from_hipdnn does not read must fail, not leave the request unchanged."""
    graph = _graph()
    graph_edit(graph)
    with pytest.raises(ValueError, match="hipDNN does not write"):
        from_hipdnn_graph(graph, "gfx950")


_SDPA_GRAPH_TEMPLATE = hipdnn_assets.sdpa_graph_template()


def test_hipdnn_assets_are_present_when_required(request):
    """The installed CTest entry asks for the hipDNN copy it installed; without it
    the template and golden-graph tests below would skip and the lane still pass."""
    if not request.config.getoption("--rocke-require-hipdnn-assets"):
        pytest.skip("--rocke-require-hipdnn-assets not given")
    assert _SDPA_GRAPH_TEMPLATE is not None, hipdnn_assets.SKIP_REASON
    assert hipdnn_assets.sdpa_fwd_golden_graphs(), hipdnn_assets.SKIP_REASON


def test_installed_hipdnn_assets_imply_require_flag(request):
    """The converse: an installed tree that carries the hipDNN copy must run with
    ``--rocke-require-hipdnn-assets``, or a later broken copy would skip the tests
    below instead of failing. ``platform/tests/test_engine_linkage.py`` checks the
    CMake wiring both ways, but no CI lane runs that file; this is the in-lane half.
    A source checkout has no copy, so it skips."""
    if not hipdnn_assets.installed_copy_present():
        pytest.skip("not an installed tree: no hipdnn/ copy")
    assert request.config.getoption(
        "--rocke-require-hipdnn-assets"
    ), "the hipDNN copy is installed but --rocke-require-hipdnn-assets was not given"


@pytest.mark.skipif(_SDPA_GRAPH_TEMPLATE is None, reason=hipdnn_assets.SKIP_REASON)
def test_key_sets_match_the_ingestor_sdpa_graph_template():
    """The ingestor's SDPA graph template carries every key hipDNN writes."""
    from dispatch.sdpa import hipdnn

    node = json.loads(_SDPA_GRAPH_TEMPLATE.read_text())["nodes"][0]
    assert set(node) == hipdnn._NODE_KEYS
    assert set(node["inputs"]) == hipdnn._INPUT_KEYS
    assert set(node["outputs"]) == hipdnn._OUTPUT_KEYS
    assert set(node["attributes"]) == hipdnn._ATTRIBUTE_KEYS


# --- the checked-in hipDNN golden bundles ------------------------------------------

_BUNDLES = hipdnn_assets.golden_bundle_root()


@pytest.mark.parametrize("paged_sides", [("k",), ("v",), ("k", "v")])
@pytest.mark.parametrize("max_seq_len_kv", [None, 2 * S])
def test_paged_containers_are_not_compared_with_the_batch(paged_sides, max_seq_len_kv):
    """A paged K or V is [num_blocks, H, block_size, D]: its dims 0 and 2 are not
    the batch and key length, so SdpaFwdNode skips those checks per paged side
    (hipDNN's paged golden graphs have num_blocks != B)."""
    block, blocks_per_seq = S // 2, 4
    container = (B * blocks_per_seq + 3, H, block, D)
    tensors = [
        _tensor(10, (B, 1, 1, 1), "int32"),
        _tensor(11, (B, 1, 1, 1), "int32"),
        _tensor(12, (B, 1, blocks_per_seq, 1), "int32"),
        _tensor(13, (B, 1, blocks_per_seq, 1), "int32"),
    ]
    graph = _graph(
        attributes={"max_seq_len_kv": max_seq_len_kv},
        inputs={
            "seq_len_q_tensor_uid": 10,
            "seq_len_kv_tensor_uid": 11,
            **{f"page_table_{side}_tensor_uid": 12 + i for i, side in enumerate("kv")},
        },
        tensors=tensors,
    )
    for side in "kv":
        if side not in paged_sides:
            graph["nodes"][0]["inputs"][f"page_table_{side}_tensor_uid"] = None
    for uid, side in ((1, "k"), (2, "v")):
        if side in paged_sides:
            graph["tensors"][uid] = _tensor(uid, container)
    req = from_hipdnn_graph(graph, "gfx950")
    assert (req.paged_k, req.paged_v) == ("k" in paged_sides, "v" in paged_sides)
    assert req.batch == B and req.s_kv == 2 * S
    assert "paged" in req.features()
    assert SdpaRequest.from_normalized(json.loads(json.dumps(req.normalized()))) == req


@pytest.mark.parametrize(
    "table_dims, max_seq_len_kv, match",
    [
        ((B + 1, 1, 4, 1), None, r"dims \[B, 1, max_blocks_per_seq, 1\]"),
        ((B, 1, 4), None, r"dims \[B, 1, max_blocks_per_seq, 1\]"),
        ((B, 1, 3, 1), 2 * S, r"ceil\(max_seq_len_kv / block_size\) = 4"),
        ((B, 1, 4, 1), 0, "max_seq_len_kv must be positive"),
    ],
)
def test_page_table_shape_is_validated_like_hipdnn(table_dims, max_seq_len_kv, match):
    graph = _graph(
        attributes={"max_seq_len_kv": max_seq_len_kv},
        inputs={
            "seq_len_q_tensor_uid": 10,
            "seq_len_kv_tensor_uid": 11,
            "page_table_k_tensor_uid": 12,
        },
        tensors=[
            _tensor(10, (B, 1, 1, 1), "int32"),
            _tensor(11, (B, 1, 1, 1), "int32"),
            _tensor(12, table_dims, "int32"),
        ],
    )
    graph["tensors"][1] = _tensor(1, (9, H, S // 2, D))
    with pytest.raises(ValueError, match=match):
        from_hipdnn_graph(graph, "gfx950")


@pytest.mark.parametrize(
    "inputs, attributes, tensors, match",
    [
        # max_seq_len_kv without a page table.
        ({}, {"max_seq_len_kv": 2 * S}, [], "max_seq_len_kv is only valid with paged"),
        # Paging without both seq-lens.
        (
            {"page_table_k_tensor_uid": 12, "seq_len_q_tensor_uid": 10},
            {},
            [_tensor(10, (B, 1, 1, 1), "int32"), _tensor(12, (B, 1, 4, 1), "int32")],
            "paged K/V needs seq_len_q and seq_len_kv",
        ),
        # seq_len_* is INT32 [B, 1, 1, 1].
        (
            {"seq_len_q_tensor_uid": 10},
            {},
            [_tensor(10, (1, 1, S, S), "int32")],
            r"seq_len_q must have dims \[B, 1, 1, 1\]",
        ),
        (
            {"seq_len_kv_tensor_uid": 10},
            {},
            [_tensor(10, (B, 1, 1, 1), "int64")],
            "seq_len_kv must be int32",
        ),
        # sink_token is FLOAT [1, H_q, 1, 1].
        (
            {"sink_token_tensor_uid": 10},
            {},
            [_tensor(10, (1, 1, S, S), "float")],
            r"sink_token must have dims \[1, H_q, 1, 1\]",
        ),
        (
            {"sink_token_tensor_uid": 10},
            {},
            [_tensor(10, (1, H, 1, 1), "half")],
            "sink_token must be fp32",
        ),
    ],
)
def test_frontend_operand_rules_match_sdpa_fwd_node(inputs, attributes, tensors, match):
    """SdpaFwdNode::pre_validate_node's paging, seq-len and sink rules: a graph
    hipDNN rejects must not become a request."""
    graph = _graph(attributes=attributes, inputs=inputs, tensors=tensors)
    if "page_table_k_tensor_uid" in inputs:
        graph["tensors"][1] = _tensor(1, (9, H, S // 2, D))
    with pytest.raises(ValueError, match=match):
        from_hipdnn_graph(graph, "gfx950")


@pytest.mark.parametrize("key", ["cu_seq_len_q_tensor_uid", "cu_seq_len_kv_tensor_uid"])
@pytest.mark.parametrize("uid", [0, 10])
def test_cumulative_sequence_lengths_are_declined_not_dropped(key, uid):
    """hipDNN's writer emits both cu_seq_len keys on every node: null is a plain
    request, a set uid must fail because SdpaRequest cannot honor it. Uid 0 is a
    valid uid, so the check is on null, not on truthiness."""
    assert _request().q.dims == (B, H, S, D)
    graph = _graph(
        inputs={key: uid},
        tensors=[_tensor(10, (B, 1, 1, 1), "int32")],
    )
    with pytest.raises(NotImplementedError, match=re.escape(key)):
        from_hipdnn_graph(graph, "gfx950")


_GRAPHS = hipdnn_assets.sdpa_fwd_golden_graphs()


# Older RuntimeScale bundles whose seq_len_q / seq_len_kv are [B + 1], not the
# [B, 1, 1, 1] SdpaFwdNode::pre_validate_node now requires: hipDNN's frontend would
# not build them, so neither does from_hipdnn. Drop an entry once hipDNN regenerates
# the bundle; the test below fails when a listed graph starts translating.
_FRONTEND_REJECTED_GOLDENS = {
    "comprehensive/SdpaFwdRuntimeScale/bhsd/bf16/hd128_causal_group/Small/Small.json",
    "full/SdpaFwdRuntimeScale/bhsd/bf16/hd128_nomask_group/Small/Small.json",
    "quick/SdpaFwdRuntimeScale/bhsd/fp8/hd128_causal_group/Small/Small.json",
}


@pytest.mark.skipif(not _GRAPHS, reason=hipdnn_assets.SKIP_REASON)
@pytest.mark.parametrize("path", _GRAPHS, ids=lambda p: str(p.relative_to(_BUNDLES)))
def test_golden_bundle_graphs_translate(path):
    graph = json.loads(path.read_text())
    if path.relative_to(_BUNDLES).as_posix() in _FRONTEND_REJECTED_GOLDENS:
        with pytest.raises(
            ValueError, match=r"seq_len_q must have dims \[B, 1, 1, 1\]"
        ):
            from_hipdnn_graph(graph, "gfx950")
        return
    req = from_hipdnn_graph(graph, "gfx950")
    assert SdpaRequest.from_normalized(json.loads(json.dumps(req.normalized()))) == req
    node = graph["nodes"][0]
    assert ("lse" in req.features()) == bool(node["attributes"]["generate_stats"])
    assert ("padded" in req.features()) == (
        node["inputs"]["seq_len_q_tensor_uid"] is not None
    )
