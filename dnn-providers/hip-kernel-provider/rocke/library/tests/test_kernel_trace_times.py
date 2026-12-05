# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# benchmarks.common.kernel_trace_times: argument parsing, the attribution of
# trace kernels to marker ranges, and the rewrite of result rows. CPU-only:
# the traces are synthetic.

from __future__ import annotations

import json

import pytest
from benchmarks.common import kernel_trace_times as ktt

P = ktt.TRACE_PREFIX


def test_prefix_matches_the_runtime_marker():
    kernel_timing = pytest.importorskip("rocke.runtime.kernel_timing")
    assert kernel_timing.TRACE_PREFIX == ktt.TRACE_PREFIX


def test_parse_wrapped_command_takes_its_results_file():
    a = ktt.parse_args(
        ["--", "python", "sweep.py", "--timing", "kernels", "--results", "r.jsonl"]
    )
    assert a.cmd == [
        "python",
        "sweep.py",
        "--timing",
        "kernels",
        "--results",
        "r.jsonl",
    ]
    assert str(a.results) == "r.jsonl"
    assert a.apply is None and a.trace_dir is None


def test_parse_accepts_the_equals_forms():
    a = ktt.parse_args(["--", "s.py", "--timing=kernels", "--results=x.jsonl"])
    assert str(a.results) == "x.jsonl"


def test_parse_refuses_a_sweep_not_timed_by_kernels():
    with pytest.raises(SystemExit):
        ktt.parse_args(["--", "s.py", "--timing", "staged", "--results", "r.jsonl"])


def test_parse_needs_a_command_or_a_trace():
    with pytest.raises(SystemExit):
        ktt.parse_args([])
    with pytest.raises(SystemExit):
        ktt.parse_args(["--apply", "d"])  # and a results file
    a = ktt.parse_args(["--apply", "d", "--results", "r.jsonl"])
    assert str(a.apply) == "d" and a.cmd == []


def test_call_sums_attribute_kernels_to_their_range():
    ranges = [
        (P + "case|a", 100, 200),
        (P + "case|a", 300, 400),
        ("other", 0, 1000),
        (P + "case|b", 500, 600),
    ]
    kernels = [
        (110, 120),  # a, call 1
        (130, 150),  # a, call 1
        (190, 210),  # ends after the range: not counted
        (310, 330),  # a, call 2
        (450, 460),  # between ranges
    ]
    out = ktt.call_sums(ranges, kernels)
    assert out == {"case|a": [30 / 1e6, 20 / 1e6]}  # b held no kernel


def test_apply_rewrites_only_kernels_rows_it_has_a_time_for():
    rows = [
        {"timing": "kernels", "key": "k1", "kernel": "a", "ms": 0.01, "tflops": 1.0},
        {"timing": "staged", "key": "k1", "kernel": "a", "ms": 0.01},
        {"timing": "kernels", "key": "k2", "kernel": "b", "ms": 0.02},
    ]
    n = ktt.apply(rows, {"k1|a": 0.005})
    assert n == 1
    assert rows[0]["ms"] == 0.005 and rows[0]["ms_events"] == 0.01
    assert rows[0]["tflops"] == 2.0 and rows[0]["kernel_trace"] == "rocprofv3"
    assert rows[1]["ms"] == 0.01 and "kernel_trace" not in rows[1]
    assert rows[2]["ms"] == 0.02


def test_trace_medians_and_rewrite_from_a_trace_dir(tmp_path):
    d = tmp_path / "trace"
    d.mkdir()
    (d / "123_marker_api_trace.csv").write_text(
        '"Domain","Function","Process_Id","Thread_Id","Correlation_Id",'
        '"Start_Timestamp","End_Timestamp"\n'
        f'"M","{P}key|lab",1,1,1,1000,2000\n'
        f'"M","{P}key|lab",1,1,2,3000,4000\n'
        f'"M","{P}key|lab",1,1,3,5000,6000\n'
    )
    (d / "123_kernel_trace.csv").write_text(
        '"Kind","Kernel_Name","Start_Timestamp","End_Timestamp"\n'
        '"K","fill",1100,1200\n"K","conv",1300,1500\n'
        '"K","fill",3100,3200\n"K","conv",3300,3600\n'
        '"K","fill",5100,5200\n"K","conv",5300,5400\n'
    )
    assert ktt.trace_medians(d) == {"key|lab": 300 / 1e6}
    res = tmp_path / "r.jsonl"
    res.write_text(
        json.dumps({"timing": "kernels", "key": "key", "kernel": "lab", "ms": 0.001})
        + "\n"
    )
    assert ktt.main(["--apply", str(d), "--results", str(res)]) == 0
    row = json.loads(res.read_text())
    assert row["ms"] == 0.0003 and row["ms_events"] == 0.001
