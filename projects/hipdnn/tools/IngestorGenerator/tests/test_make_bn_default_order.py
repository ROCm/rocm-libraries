# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for tools/make_bn_default_order.py (no compile, no GPU)."""

import os
import random
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import launch_surface  # noqa: E402
import make_bn_aot_config as _cfg  # noqa: E402
import make_bn_default_order as tool  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_HEADER = (
    _REPO
    / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/packs"
    / "BatchnormAotOrderModel.hpp"
)


@pytest.fixture(scope="module", autouse=True)
def _rocke_on_path():
    before = list(sys.path)
    old = os.environ.get("ROCKE_LLVM_FLAVOR")
    _cfg._bind_rocke(_ROCKE)
    os.environ["ROCKE_LLVM_FLAVOR"] = "llvm22"
    yield
    sys.path[:] = before
    if old is None:
        os.environ.pop("ROCKE_LLVM_FLAVOR", None)
    else:
        os.environ["ROCKE_LLVM_FLAVOR"] = old


@pytest.fixture(scope="module", params=_cfg.OPS)
def op(request):
    return request.param


def test_the_committed_header_is_what_the_tool_writes():
    assert _HEADER.read_text(encoding="utf-8") == tool.render("gfx950")


def test_the_flat_arrays_evaluate_as_the_model_does(op):
    """The evaluation the native pack runs over the flattened arrays (absolute child indices,
    roots) equals rocKE's evaluation of the model file."""
    import dispatch.batchnorm_default_order as order

    model = order.load_model("gfx950", op)
    flat = tool._flatten(model)
    assert len(flat["roots"]) == len(model["trees"])
    rng = random.Random(op)
    for _ in range(200):
        x = [
            rng.choice((0, 1, 2, 3, 7, 64, 100, 1000, 10**6, 10**9))
            for _ in order.FEATURES
        ]
        total = flat["base"]
        for root in flat["roots"]:
            node = root
            while flat["feature"][node] >= 0:
                go_left = x[flat["feature"][node]] <= flat["threshold"][node]
                node = flat["left"][node] if go_left else flat["right"][node]
            total += flat["value"][node]
        assert total == order.order_prediction(model, x)


def test_the_model_thresholds_are_integers(op):
    import dispatch.batchnorm_default_order as order

    for tree in order.load_model("gfx950", op)["trees"]:
        assert all(type(t) is int for t in tree["threshold"])
