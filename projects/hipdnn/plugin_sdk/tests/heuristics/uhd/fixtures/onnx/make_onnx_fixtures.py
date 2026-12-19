#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Writes the ONNX models the `onnx` UHD adapter tests load (TestOnnxAdapter.cpp and the
ONNX cases in TestUhdAdapters.cpp and TestUhdKernelHeuristic.cpp).

Every model but the deliberately broken ones is one ai.onnx.ml TreeEnsemble with a single
split: feature 0 <= 96 scores 1.0, otherwise 9.0, so tile_m 64 scores 1 and tile_m 128
scores 9. The output is deterministic (no timestamps, fixed seed), so rerunning this script
reproduces the checked-in bytes.

Usage: python3 make_onnx_fixtures.py [output_dir]   (needs the `onnx` package; with
`onnxruntime` installed it also checks every model it expects to load scores as listed in
expected_scores.json)
"""

import json
import random
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper

# FeatureExtractor::computeHash of ["$kernel.tile_m", "$attention.seqlen"], the signature
# the C++ tests use.
SIGNATURE_HASH = "sha256:dc383749ddf2600c"
SPLIT = 96.0
LEAVES = (1.0, 9.0)
PROBE_ROWS = [[64.0, 0.0], [128.0, 0.0], [96.0, 5.0], [97.0, -1.0]]

GOOD_PROPS = {
    "hipdnn.uhd.features_hash": SIGNATURE_HASH,
    "hipdnn.uhd.metric": "tflops",
    "hipdnn.uhd.trained_archs": "gfx942",
    "hipdnn.uhd.format": "1",
}


def tree_node(inputs, output, elem_type=TensorProto.DOUBLE, n_targets=1):
    """One tree splitting feature 0 at SPLIT; with two targets the leaves write one each."""
    return helper.make_node(
        "TreeEnsemble",
        inputs,
        [output],
        domain="ai.onnx.ml",
        aggregate_function=1,  # SUM
        post_transform=0,  # NONE
        n_targets=n_targets,
        tree_roots=[0],
        nodes_featureids=[0],
        nodes_modes=helper.make_tensor(
            "modes", TensorProto.UINT8, [1], [0]
        ),  # BRANCH_LEQ
        nodes_splits=helper.make_tensor("splits", elem_type, [1], [SPLIT]),
        nodes_truenodeids=[0],
        nodes_trueleafs=[1],
        nodes_falsenodeids=[1],
        nodes_falseleafs=[1],
        leaf_targetids=[0, n_targets - 1],
        leaf_weights=helper.make_tensor("weights", elem_type, [2], list(LEAVES)),
    )


def model(nodes, inputs, outputs, props, initializers=()):
    graph = helper.make_graph(
        nodes, "hipdnn_uhd_fixture", inputs, outputs, list(initializers)
    )
    result = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 21),
            helper.make_opsetid("ai.onnx.ml", 5),
        ],
        producer_name="hipdnn make_onnx_fixtures.py",
        producer_version="1",
    )
    result.ir_version = 10
    if props:
        helper.set_model_props(result, props)
    onnx.checker.check_model(result, full_check=True)
    return result


def tensor(name, elem_type, shape):
    return helper.make_tensor_value_info(name, elem_type, shape)


def standard(props, width=2, batch="N", elem_type=TensorProto.DOUBLE):
    return model(
        [tree_node(["X"], "Y", elem_type)],
        [tensor("X", elem_type, [batch, width])],
        [tensor("Y", elem_type, [batch, 1])],
        props,
    )


def with_props(**changes):
    props = dict(GOOD_PROPS)
    for key, value in changes.items():
        full = "hipdnn.uhd." + key
        if value is None:
            props.pop(full)
        else:
            props[full] = value
    return props


def build_models():
    double = TensorProto.DOUBLE
    models = {
        "good.onnx": standard(GOOD_PROPS),
        "good_test_hash.onnx": standard(with_props(features_hash="sha256:test")),
        "float_io.onnx": standard(GOOD_PROPS, elem_type=TensorProto.FLOAT),
        # Several architectures, with spaces around them and an empty entry between two commas.
        "multi_arch.onnx": standard(
            with_props(trained_archs=" gfx90a , gfx942 ,, gfx1100 ")
        ),
        # Metadata for the 2-feature signature, but the graph takes 3 features.
        "wrong_width.onnx": standard(GOOD_PROPS, width=3),
        "fixed_batch.onnx": standard(GOOD_PROPS, batch=1),
        "fixed_output_batch.onnx": model(
            [tree_node(["X"], "Y")],
            [tensor("X", double, ["N", 2])],
            [tensor("Y", double, [1, 1])],
            GOOD_PROPS,
        ),
        "missing_features_hash.onnx": standard(with_props(features_hash=None)),
        "wrong_features_hash.onnx": standard(
            with_props(features_hash="sha256:0123456789abcdef")
        ),
        "wrong_metric.onnx": standard(with_props(metric="time")),
        "bad_format.onnx": standard(with_props(format="2")),
        "no_format.onnx": standard(with_props(format=None)),
    }
    # A second input added to the score: one input is the contract.
    models["two_inputs.onnx"] = model(
        [tree_node(["X"], "T"), helper.make_node("Add", ["T", "Z"], ["Y"])],
        [tensor("X", double, ["N", 2]), tensor("Z", double, ["N", 1])],
        [tensor("Y", double, ["N", 1])],
        GOOD_PROPS,
    )
    # Two scores per row: one is the contract.
    models["two_output_columns.onnx"] = model(
        [tree_node(["X"], "Y", n_targets=2)],
        [tensor("X", double, ["N", 2])],
        [tensor("Y", double, ["N", 2])],
        GOOD_PROPS,
    )
    # [N, 2, 1] flattened inside the graph: the input must be [N, F].
    models["rank3_input.onnx"] = model(
        [helper.make_node("Reshape", ["X", "shape"], ["X2"]), tree_node(["X2"], "Y")],
        [tensor("X", double, ["N", 2, 1])],
        [tensor("Y", double, ["N", 1])],
        GOOD_PROPS,
        [helper.make_tensor("shape", TensorProto.INT64, [2], [-1, 2])],
    )
    # Integer features cast inside the graph: the input must be float or double.
    models["int64_input.onnx"] = model(
        [helper.make_node("Cast", ["X"], ["X2"], to=double), tree_node(["X2"], "Y")],
        [tensor("X", TensorProto.INT64, ["N", 2])],
        [tensor("Y", double, ["N", 1])],
        GOOD_PROPS,
    )
    return models


def check_with_runtime(out, expected):
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed; skipping the score check")
        return
    for name, scores in expected["models"].items():
        session = ort.InferenceSession(
            str(out / name), providers=["CPUExecutionProvider"]
        )
        dtype = np.float32 if name == "float_io.onnx" else np.float64
        got = session.run(None, {"X": np.array(expected["rows"], dtype=dtype)})[0]
        if got.ravel().astype(np.float64).tolist() != scores:
            raise SystemExit(
                f"{name}: scored {got.ravel().tolist()}, expected {scores}"
            )


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    out.mkdir(parents=True, exist_ok=True)
    models = build_models()
    for name, proto in models.items():
        (out / name).write_bytes(proto.SerializeToString(deterministic=True))

    good = (out / "good.onnx").read_bytes()
    (out / "truncated.onnx").write_bytes(good[: len(good) // 2])
    rng = random.Random(20261130)
    (out / "garbage.onnx").write_bytes(bytes(rng.randrange(256) for _ in range(512)))

    scores = [LEAVES[0] if row[0] <= SPLIT else LEAVES[1] for row in PROBE_ROWS]
    expected = {
        "rows": PROBE_ROWS,
        "models": {
            name: scores
            for name in (
                "good.onnx",
                "good_test_hash.onnx",
                "float_io.onnx",
                "multi_arch.onnx",
            )
        },
    }
    (out / "expected_scores.json").write_text(json.dumps(expected, indent=2) + "\n")
    check_with_runtime(out, expected)
    print(f"wrote {len(models) + 3} files to {out}")


if __name__ == "__main__":
    main()
