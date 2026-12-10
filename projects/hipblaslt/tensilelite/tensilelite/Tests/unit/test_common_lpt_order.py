# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Unit tests for worksteal-aware LPT test ordering in Tests/common/config_helpers.py."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from config_helpers import (  # noqa: E402
    estimateConfigWeight,
    estimateConfigWeightFromDoc,
    orderItemsForScheduling,
)

pytestmark = pytest.mark.unit


def _item(name: str, weight: float):
    return SimpleNamespace(nodeid=name, weight=weight)


def test_estimate_config_weight_sums_groups_and_sqrt_fork_products():
    doc = {
        "BenchmarkProblems": [
            [
                {"OperationType": "GEMM"},
                {
                    "ForkParameters": [
                        {"PrefetchGlobalRead": [1, 2]},
                        {"MatrixInstruction": [[16, 16, 16, 1], [32, 32, 8, 1]]},
                        {"SingleVal": [1]},
                    ],
                    "BenchmarkForkParameters": [
                        {"WorkGroupMapping": [1, 4, 8, 16]},
                    ],
                },
            ],
            [
                {"OperationType": "GEMM"},
                {"ForkParameters": [{"DepthU": [16, 32, 64, 128]}]},
            ],
        ]
    }
    # Group 1: fork = 2 * 2 * 4 = 16 -> 2 + 4 = 6; Group 2: fork = 4 -> 2 + 2 = 4.
    assert estimateConfigWeightFromDoc(doc) == pytest.approx(10.0)


def test_estimate_config_weight_reads_yaml_and_handles_missing_file(tmp_path):
    cfg = tmp_path / "sample.yaml"
    cfg.write_text(
        "BenchmarkProblems:\n"
        "  - - {OperationType: GEMM}\n"
        "    - ForkParameters:\n"
        "        - DepthU: [16, 32, 64, 128]\n"
    )
    assert estimateConfigWeight(cfg) == pytest.approx(2.0 + math.sqrt(4))
    assert estimateConfigWeight(tmp_path / "does_not_exist.yaml") == 0.0


def test_order_items_worksteal_places_heaviest_at_front_of_each_worker_slice():
    # 127 items on 4 workers: xdist worksteal cuts [0:31], [31:63], [63:95], [95:127].
    items = [_item(f"test_{i:03d}", float(i)) for i in range(1, 128)]
    ordered = orderItemsForScheduling(items, lambda x: x.weight, numWorkers=4, dist="worksteal")
    assert len(ordered) == 127
    assert {x.nodeid for x in ordered} == {x.nodeid for x in items}

    slices = [ordered[0:31], ordered[31:63], ordered[63:95], ordered[95:127]]
    # Top 4 heaviest tests land at index 0 of the 4 worker slices.
    heads = [s[0].weight for s in slices]
    assert sorted(heads, reverse=True) == [127.0, 126.0, 125.0, 124.0]
    # Every worker slice is sorted descending (lightest items at back for stealing).
    for s in slices:
        weights = [x.weight for x in s]
        assert weights == sorted(weights, reverse=True)


def test_order_items_load_uses_plain_descending_and_deterministic_tiebreak():
    items = [_item("b", 5.0), _item("a", 5.0), _item("c", 10.0), _item("d", 1.0)]
    ordered = orderItemsForScheduling(items, lambda x: x.weight, numWorkers=4, dist="load")
    assert [x.nodeid for x in ordered] == ["c", "a", "b", "d"]


def test_order_items_single_worker_falls_back_to_descending():
    items = [_item("low", 1.0), _item("high", 20.0), _item("mid", 5.0)]
    ordered = orderItemsForScheduling(items, lambda x: x.weight, numWorkers=1, dist="worksteal")
    assert [x.nodeid for x in ordered] == ["high", "mid", "low"]


def test_xdist_dist_mode_recovers_worksteal_on_worker():
    import importlib.util

    conftest_path = Path(__file__).resolve().parents[1] / "common" / "conftest.py"
    spec = importlib.util.spec_from_file_location("common_conftest_test", conftest_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # xdist resets config.option.dist to "no" on worker processes; mainargv keeps the real flag.
    fake_cfg_eq = SimpleNamespace(
        getoption=lambda name, default=None: "no",
        workerinput={"workercount": 4, "mainargv": ["pytest", "-n", "4", "--dist=worksteal"]},
        invocation_params=SimpleNamespace(args=()),
    )
    assert mod._xdist_worker_count(fake_cfg_eq) == 4
    assert mod._xdist_dist_mode(fake_cfg_eq) == "worksteal"

    fake_cfg_sp = SimpleNamespace(
        getoption=lambda name, default=None: "no",
        workerinput={"workercount": 4, "mainargv": ["pytest", "-n", "4", "--dist", "worksteal"]},
        invocation_params=SimpleNamespace(args=()),
    )
    assert mod._xdist_dist_mode(fake_cfg_sp) == "worksteal"
