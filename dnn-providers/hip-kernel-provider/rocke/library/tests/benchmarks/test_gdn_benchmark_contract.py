# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

_SOURCE = Path(__file__).resolve().parents[2] / "benchmarks/gfx950/gdn/benchmark_gdn_decode.py"
_SPEC = importlib.util.spec_from_file_location("gdn_benchmark", _SOURCE)
assert _SPEC and _SPEC.loader
module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(module)


def test_json_writer_rejects_nan(tmp_path):
    with pytest.raises(ValueError):
        module._write_jsonl(tmp_path / "bad.jsonl", [{"value": float("nan")}])


def test_summary_rejects_missing_candidate_arms(tmp_path):
    for run in range(5):
        path = tmp_path / f"run-{run}"
        path.mkdir()
        rows = []
        for arm, arm_id in (("prechange_auto", "old"), ("postchange_auto", "new")):
            for round_index in range(12):
                rows.append({"batch": 1, "arm": arm, "arm_id": arm_id, "run": run, "round": round_index, "direction": "forward" if round_index % 2 == 0 else "reverse", "order_index": 0, "graph_launches": 64, "per_launch_us": 1.0})
        path.joinpath("raw-device-samples.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(RuntimeError, match="incomplete arm counts"):
        module._summarize(tmp_path, 5, (1,))


def test_main_refuses_before_gpu_or_output(monkeypatch, tmp_path):
    monkeypatch.delenv("GDN_ENVIRONMENT_JSON", raising=False)
    monkeypatch.setenv("AICK2294_APPROVED_IMPLEMENTATION_REVISION", "a" * 40)
    monkeypatch.setitem(
        sys.modules,
        "benchmarks.gfx950.gdn.environment_guard",
        SimpleNamespace(
            validate_environment=lambda: (_ for _ in ()).throw(
                RuntimeError("GDN_ENVIRONMENT_JSON is required")
            )
        ),
    )
    output = tmp_path / "results"

    with pytest.raises(RuntimeError, match="GDN_ENVIRONMENT_JSON is required"):
        module.main(["--correctness-only", "--output-dir", str(output)])

    assert not output.exists()
