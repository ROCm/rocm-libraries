# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Derived features, as the runtime evaluates them, on hand-worked graphs: every direction,
1-D, 2-D and 3-D alike, and batchnorm."""
import argparse
import math

import pandas as pd
import pytest

from uhd_gen import physics
from uhd_gen.features import evaluate_feature_rows, signature_references
from uhd_gen.generate import _feature_signature, feature_recipe
from uhd_gen.physics import ABSENT, derived_features

_BN_INFERENCE_FLOPS = "graph.flops_by_type.BatchnormInferenceAttributes"


def _tensor(row: dict, role: str, dims: list[int]) -> None:
    for index, dim in enumerate(dims):
        row[f"graph.nodes[0].{role}.dims[{index}]"] = dim


def _conv(x_role, w_role, y_role, x, w, y, stride=1) -> dict:
    row = {
        "graph.nodes[0].stride[0]": stride,
        "graph.nodes[0].dilation[0]": 1,
        _BN_INFERENCE_FLOPS: 0,
    }
    for role, dims in ((x_role, x), (w_role, w), (y_role, y)):
        _tensor(row, role, dims)
    return row


def _frame() -> pd.DataFrame:
    batchnorm = {_BN_INFERENCE_FLOPS: 1e6}
    _tensor(batchnorm, "x", [4, 64, 28, 28])
    _tensor(batchnorm, "y", [4, 64, 28, 28])
    return pd.DataFrame(
        [
            # Forward, two groups of 32 input channels, 3x3 same.
            _conv("x", "w", "y", [2, 64, 56, 56], [128, 32, 3, 3], [2, 128, 56, 56]),
            # Backward-weights, depthwise 5x5 stride 2.
            _conv("x", "dw", "dy", [8, 32, 28, 28], [32, 1, 5, 5], [8, 32, 14, 14], 2),
            # Backward-data, 3-D 3x3x3.
            _conv(
                "dx",
                "w",
                "dy",
                [1, 16, 8, 16, 16],
                [32, 16, 3, 3, 3],
                [1, 32, 8, 16, 16],
            ),
            batchnorm,
        ]
    )


def test_derived_features_are_the_hand_worked_values(evaluator):
    """A convolution's implicit-GEMM view differs by direction: forward is (N*out, K/g, C/g*filter),
    backward-data (N*in, C/g, K/g*filter), backward-weights (K/g, C/g*filter, N*out). A
    feature of an operation the graph is not reads ABSENT rather than failing."""
    frame = _frame()
    features = derived_features(frame)
    _, rows = evaluate_feature_rows(frame, list(features.values()), None, evaluator)
    got = [dict(zip(features, row)) for row in rows]

    forward, weights, data, batchnorm = got
    assert {
        k: forward[k]
        for k in (
            "conv.gemm_m",
            "conv.gemm_n",
            "conv.gemm_k",
            "conv.groups",
            "conv.tiles_128",
        )
    } == {
        "conv.gemm_m": 2 * 56 * 56,
        "conv.gemm_n": 64,
        "conv.gemm_k": 32 * 9,
        "conv.groups": 2,
        "conv.tiles_128": 2 * 49 * 1,
    }
    assert forward["conv.cin_alignment"] == 5 and forward["conv.cout_alignment"] == 6
    assert forward["conv.3x3_unit_stride"] == 1 and forward["conv.depthwise"] == 0
    assert math.isclose(forward["conv.gemm_mn_over_k"], 6272 * 64 / 288)

    assert (weights["conv.gemm_m"], weights["conv.gemm_n"], weights["conv.gemm_k"]) == (
        1,
        25,
        8 * 14 * 14,
    )
    assert weights["conv.depthwise"] == 1 and weights["conv.groups"] == 32
    assert weights["conv.3x3_unit_stride"] == 0

    assert (data["conv.gemm_m"], data["conv.gemm_n"], data["conv.gemm_k"]) == (
        8 * 16 * 16,
        16,
        32 * 27,
    )
    assert data["conv.filter_elems"] == 27 and data["conv.in_spatial"] == 2048

    assert batchnorm["batchnorm.channels"] == 64
    assert batchnorm["batchnorm.reduction_length"] == 4 * 28 * 28
    families = {
        "conv": (forward, weights, data),
        "batchnorm": (batchnorm,),
    }
    for family, rows in families.items():
        others = [
            row for name, group in families.items() if name != family for row in group
        ]
        assert all(
            row[k] == ABSENT
            for row in others
            for k in features
            if k.startswith(family + ".")
        ), family


@pytest.mark.parametrize(
    "rows, families",
    [
        (slice(0, 3), {"conv"}),
        (slice(3, 4), {"batchnorm"}),
        (slice(0, 4), {"conv", "batchnorm"}),
    ],
)
def test_a_proposed_recipe_adds_the_families_its_corpus_holds(rows, families):
    frame = _frame().iloc[rows].reset_index(drop=True)
    frame["graph.flops"] = 1e9
    signature, _ = feature_recipe(frame, set(frame.columns), None, None, [], [])
    added = {
        name.split(".")[0]
        for name, expression in derived_features(_frame()).items()
        if expression in signature
    }
    assert added == families


def test_an_authored_recipe_gets_no_derived_features():
    frame = _frame()
    authored = ["$graph.nodes[0].x.dims[0]"]
    signature, _ = feature_recipe(frame, set(frame.columns), authored, None, [], [])
    assert signature == authored


def _batchnorm_row(x: list[int]) -> dict:
    row = {_BN_INFERENCE_FLOPS: 1e6}
    _tensor(row, "x", x)
    _tensor(row, "y", x)
    return row


#: Corpora as one engine collects them: every graph of the operations and ranks it serves.
_CORPORA = {
    "conv_fwd_2d": [
        _conv("x", "w", "y", [2, 64, 56, 56], [128, 32, 3, 3], [2, 128, 56, 56]),
        _conv("x", "w", "y", [4, 16, 14, 14], [16, 16, 1, 1], [4, 16, 14, 14]),
    ],
    "conv_fwd_2d_and_3d": [
        _conv("x", "w", "y", [2, 64, 56, 56], [128, 32, 3, 3], [2, 128, 56, 56]),
        _conv("x", "w", "y", [1, 16, 8, 16, 16], [32, 16, 3, 3, 3], [1, 32, 8, 16, 16]),
    ],
    "conv_bwd_data_2d": [
        _conv("dx", "w", "dy", [2, 64, 28, 28], [128, 64, 3, 3], [2, 128, 28, 28]),
        _conv("dx", "w", "dy", [8, 32, 14, 14], [32, 1, 5, 5], [8, 32, 7, 7], 2),
    ],
    "batchnorm_2d": [_batchnorm_row([4, 64, 28, 28]), _batchnorm_row([8, 32, 14, 14])],
}


def _written(frame: pd.DataFrame) -> dict:
    """The families the frame holds, as written and guarded: before specialization."""
    written = {}
    for holds, family in physics._FAMILIES:
        if holds(frame):
            guard, features = family()
            for name, expression in features.items():
                written[name] = {"if": [guard, expression, ABSENT]}
    return written


@pytest.mark.parametrize("corpus", sorted(_CORPORA))
def test_a_derived_feature_reads_only_what_the_corpus_publishes_and_keeps_its_value(
    evaluator, corpus
):
    """A 2-D forward engine publishes no `dx` and no `dims[4]`; the families still serve
    it, read only through its own fields, with the values the written expressions give.
    Only a feature that reads one value on every graph of the corpus is left out.
    """
    frame = pd.DataFrame(_CORPORA[corpus])
    written = _written(frame)
    specialized = derived_features(frame)
    assert specialized and set(specialized) <= set(written)
    assert {ref[1:] for ref in signature_references(list(specialized.values()))} <= set(
        frame.columns
    )
    _, before = evaluate_feature_rows(
        frame, [written[name] for name in specialized], None, evaluator
    )
    _, after = evaluate_feature_rows(frame, list(specialized.values()), None, evaluator)
    assert after == before
    dropped = [name for name in written if name not in specialized]
    if dropped:
        _, rows = evaluate_feature_rows(
            frame, [written[name] for name in dropped], None, evaluator
        )
        assert all(len({row[i] for row in rows}) == 1 for i in range(len(dropped)))


def test_a_corpus_with_three_d_graphs_keeps_the_depth_and_a_two_d_one_reads_none(
    evaluator,
):
    def references(corpus):
        frame = pd.DataFrame(_CORPORA[corpus])
        features = derived_features(frame)
        return frame, features, signature_references(list(features.values()))

    _, _, flat = references("conv_fwd_2d")
    backward = (".dx.", ".dw.", ".dy.")
    assert [
        ref for ref in flat if "dims[4]" in ref or any(role in ref for role in backward)
    ] == []
    frame, features, mixed = references("conv_fwd_2d_and_3d")
    assert "$graph.nodes[0].x.dims[4]" in mixed
    _, rows = evaluate_feature_rows(
        frame, [features["conv.in_spatial"]], None, evaluator
    )
    assert [row[0] for row in rows] == [56 * 56, 8 * 16 * 16]


def test_generate_accepts_the_proposed_recipe_of_a_two_d_forward_convolution(evaluator):
    """generate refuses a recipe reading a field the engine does not publish; the derived
    convolution features of a 2-D forward corpus no longer read one."""
    frame = pd.DataFrame(_CORPORA["conv_fwd_2d"])
    args = argparse.Namespace(
        dim_tile=[], feature_signature=None, features=None, feature_evaluator=evaluator
    )
    signature, _, _ = _feature_signature(
        args, frame, set(frame.columns), None, [], False
    )
    for expression in derived_features(frame).values():
        assert expression in signature


_X = "$graph.nodes[0].x.dims[0]"
_GONE = "$graph.nodes[0].dx.dims[0]"


@pytest.mark.parametrize(
    "written, specialized",
    [
        ({"value_or_default": [_GONE, 7]}, 7),
        (
            {"value_or_default": [_X, {"value_or_default": [_GONE, 1]}]},
            {"value_or_default": [_X, 1]},
        ),
        ({"present": [_X, _GONE]}, False),
        ({"not_present": [_X, _GONE]}, {"not_present": [_X]}),
        ({"not_present": [_GONE]}, True),
        (
            {"if": [{"present": [_GONE]}, 1, {"present": [_X]}, _X, 0]},
            {"if": [{"present": [_X]}, _X, 0]},
        ),
        ({"if": [{"not_present": [_GONE]}, _X, 0]}, _X),
        ({"if": [{"present": [_X]}, _X]}, {"if": [{"present": [_X]}, _X]}),
        ({"if": [{"present": [_GONE]}, _X]}, physics._MISSING),
        (
            {"if": [{"present": [_X]}, {"value_or_default": [_GONE, ABSENT]}, ABSENT]},
            ABSENT,
        ),
        (
            {"if": [{">": [_X, 1]}, ABSENT, ABSENT]},
            {"if": [{">": [_X, 1]}, ABSENT, ABSENT]},
        ),
        ({"or": [{"present": [_X]}, {"present": [_GONE]}]}, {"present": [_X]}),
        ({"and": [{"present": [_X]}, {"present": [_GONE]}]}, False),
        ({"*": [_X, _GONE]}, physics._MISSING),
        ({"value_or_default": [_X, _GONE]}, physics._MISSING),
    ],
)
def test_specialization_drops_only_what_no_published_graph_reaches(
    written, specialized
):
    published = {_X[1:]}
    assert physics._specialize(written, published) == specialized


def _params(row: dict, **arrays) -> dict:
    for name, values in arrays.items():
        for index, value in enumerate(values):
            row[f"graph.nodes[0].{name}[{index}]"] = value
    return row


def _forward(spatial_in, spatial_out, filt, stride, n=2, c=8, k=16) -> dict:
    rank = len(spatial_in)
    row = {}
    _tensor(row, "x", [n, c, *spatial_in])
    _tensor(row, "w", [k, c, *filt])
    _tensor(row, "y", [n, k, *spatial_out])
    return _params(
        row,
        stride=stride,
        dilation=[1] * rank,
        pre_padding=[0] * rank,
        post_padding=[0] * rank,
    )


def _evaluate(frame, evaluator):
    features = derived_features(frame)
    _, rows = evaluate_feature_rows(frame, list(features.values()), None, evaluator)
    return [dict(zip(features, row)) for row in rows]


def test_a_2d_and_a_3d_convolution_read_their_own_axes(evaluator):
    """dims[3] is W on a 2-D graph and H on a 3-D one; the derived axes are not."""
    frame = pd.DataFrame(
        [
            _forward([10, 12], [5, 6], [3, 3], [2, 2]),
            _forward([4, 10, 12], [2, 5, 6], [3, 3, 3], [2, 2, 2]),
        ]
    )
    flat, deep = _evaluate(frame, evaluator)

    assert (flat["conv.in_d"], flat["conv.in_h"], flat["conv.in_w"]) == (1, 10, 12)
    assert (deep["conv.in_d"], deep["conv.in_h"], deep["conv.in_w"]) == (4, 10, 12)
    assert (flat["conv.stride_d"], flat["conv.stride_h"], flat["conv.stride_w"]) == (
        1,
        2,
        2,
    )
    assert (deep["conv.stride_d"], deep["conv.stride_h"], deep["conv.stride_w"]) == (
        2,
        2,
        2,
    )
    assert (flat["conv.spatial_rank"], deep["conv.spatial_rank"]) == (2, 3)
    # Forward implicit GEMM: M = N * output spatial, N = K / groups, K = C/groups * filter.
    assert (flat["conv.gemm_m"], flat["conv.gemm_n"], flat["conv.gemm_k"]) == (
        60,
        16,
        72,
    )
    assert (deep["conv.gemm_m"], deep["conv.gemm_n"], deep["conv.gemm_k"]) == (
        120,
        16,
        216,
    )
    assert flat["conv.3x3_unit_stride"] == deep["conv.3x3_unit_stride"] == 0


def test_a_3d_filter_is_not_a_3x3_one(evaluator):
    """A 3x3x3 filter's dims[2] and dims[3] are 3 too; only a depth-1 3x3 counts."""
    frame = pd.DataFrame(
        [
            _forward([10, 12], [10, 12], [3, 3], [1, 1]),
            _forward([4, 10, 12], [4, 10, 12], [3, 3, 3], [1, 1, 1]),
        ]
    )
    flat, deep = _evaluate(frame, evaluator)
    assert (flat["conv.3x3_unit_stride"], deep["conv.3x3_unit_stride"]) == (1, 0)


def test_a_1d_convolution_beside_2d_and_3d_ones_reads_its_width_as_the_innermost_axis(
    evaluator,
):
    """A 1-D graph ([N, C, W]) has no dims[3]: its height and depth read 1, so no size is 0
    and no ratio divides by a missing extent, which would leave the row unresolved and
    refuse the whole recipe."""
    frame = pd.DataFrame(
        [
            _forward([1000], [996], [5], [1]),
            _forward([10, 12], [5, 6], [3, 3], [2, 2]),
            _forward([4, 10, 12], [2, 5, 6], [3, 3, 3], [2, 2, 2]),
        ]
    )
    line, flat, deep = _evaluate(frame, evaluator)
    assert (line["conv.in_d"], line["conv.in_h"], line["conv.in_w"]) == (1, 1, 1000)
    assert (line["conv.filter_t"], line["conv.filter_r"], line["conv.filter_s"]) == (
        1,
        1,
        5,
    )
    assert (line["conv.stride_d"], line["conv.stride_h"], line["conv.stride_w"]) == (
        1,
        1,
        1,
    )
    assert (
        line["conv.spatial_rank"],
        flat["conv.spatial_rank"],
        deep["conv.spatial_rank"],
    ) == (1, 2, 3)
    assert (line["conv.gemm_m"], line["conv.gemm_n"], line["conv.gemm_k"]) == (
        2 * 996,
        16,
        8 * 5,
    )
    assert math.isclose(line["conv.gemm_mn_over_k"], 2 * 996 * 16 / 40)
    assert (flat["conv.in_h"], flat["conv.in_w"]) == (10, 12)


def test_a_1d_convolution_resolves_in_every_direction(evaluator):
    row_data = {}
    _tensor(row_data, "dx", [4, 32, 1000])
    _tensor(row_data, "w", [64, 32, 5])
    _tensor(row_data, "dy", [4, 64, 996])
    row_weights = {}
    _tensor(row_weights, "x", [4, 32, 1000])
    _tensor(row_weights, "dw", [64, 32, 5])
    _tensor(row_weights, "dy", [4, 64, 996])
    for row in (row_data, row_weights):
        _params(row, stride=[1], dilation=[1], pre_padding=[0], post_padding=[0])
    data, weights = _evaluate(pd.DataFrame([row_data, row_weights]), evaluator)
    assert (data["conv.gemm_m"], data["conv.gemm_n"], data["conv.gemm_k"]) == (
        4 * 1000,
        32,
        64 * 5,
    )
    assert (weights["conv.gemm_m"], weights["conv.gemm_n"], weights["conv.gemm_k"]) == (
        64,
        32 * 5,
        4 * 996,
    )


def test_a_batchnorm_of_any_rank_reduces_over_every_axis_but_the_channel(evaluator):
    """[N, C] and [N, C, L] batchnorms have no dims[3]: a missing spatial axis reads 1."""
    rows = []
    for dims in ([32, 64], [8, 64, 100], [4, 64, 28, 28], [2, 64, 4, 28, 28]):
        row = {_BN_INFERENCE_FLOPS: 1e6}
        _tensor(row, "x", dims)
        _tensor(row, "y", dims)
        rows.append(row)
    values = _evaluate(pd.DataFrame(rows), evaluator)
    assert [v["batchnorm.reduction_length"] for v in values] == [
        32,
        8 * 100,
        4 * 28 * 28,
        2 * 4 * 28 * 28,
    ]
    assert {v["batchnorm.channels"] for v in values} == {64}


def test_backward_weights_reads_only_names_its_graphs_publish(evaluator):
    """An engine serving one direction never publishes another direction's tensors, so a
    reference to one would make the engine's recipe unpublishable."""
    row = {}
    _tensor(row, "x", [2, 8, 10, 12])
    _tensor(row, "dw", [16, 8, 3, 3])
    _tensor(row, "dy", [2, 16, 10, 12])
    _params(
        row, stride=[1, 1], dilation=[1, 1], pre_padding=[1, 1], post_padding=[1, 1]
    )
    frame = pd.DataFrame([row])
    referenced = {
        ref[1:] for ref in signature_references(list(derived_features(frame).values()))
    }
    assert referenced <= set(frame.columns)

    (values,) = _evaluate(frame, evaluator)
    # Backward weights: M = K / groups, N = C/groups * filter, K = N * output spatial.
    assert (values["conv.gemm_m"], values["conv.gemm_n"], values["conv.gemm_k"]) == (
        16,
        72,
        240,
    )
    assert values["conv.3x3_unit_stride"] == 1
    # A 2-D-only corpus has no depth to learn from.
    assert "conv.in_d" not in values


def test_a_graph_of_another_operation_reads_absent(evaluator):
    conv = _forward([10, 12], [10, 12], [1, 1], [1, 1])
    other = {"graph.flops": 1e9, "graph.nodes[0].x.dims[0]": 4}
    rows = _evaluate(pd.DataFrame([conv, other]), evaluator)
    assert rows[0]["conv.pointwise"] == 1
    assert set(rows[1].values()) == {ABSENT}


def test_no_recognised_operation_no_derived_features():
    frame = pd.DataFrame([{"graph.nodes[0].q.dims[0]": 1, "graph.flops": 1e9}])
    assert derived_features(frame) == {}
