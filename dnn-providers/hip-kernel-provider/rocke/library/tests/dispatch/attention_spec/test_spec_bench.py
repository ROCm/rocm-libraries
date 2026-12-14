# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The spec benchmark harness (``benchmarks/common/attention_spec_bench``), no GPU.

``run()`` is replaced by a stand-in where a row needs a launch; the isolated
child is exercised on a spec the dispatcher declines, which needs no device.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import types
from pathlib import Path

import pytest

from benchmarks.common import attention_spec_bench as B
from benchmarks.common.attention_baselines import BaselineResult, load_baselines
from dispatch.attention_spec.run import DirectionRun
from dispatch.attention_spec.spec import SpecError, load_spec

EXAMPLES = (
    Path(__file__).resolve().parents[3] / "dispatch" / "attention_spec" / "examples"
)
_BASE = {
    "schema_version": 1, "dtype": "bf16", "batch": 1, "heads": {"q": 1},
    "seq_len": {"q": 4, "kv": 6}, "head_dim": 1, "fwd": {},
}  # fmt: skip
_OPTS = B.Options(arch="gfx950", num_cus=256, iters=2, warmup=1, batches=3)


def _job(direction="fwd", **body):
    return B.Job("x", load_spec({**_BASE, **body}), direction)


# ------------------------------------------------------------------- jobs


def test_iter_jobs_filters(tmp_path):
    path = tmp_path / "list.json"
    path.write_text(json.dumps({
        "schema": "rocke_attention_specs/v1",
        "defaults": {k: v for k, v in _BASE.items() if k != "fwd"},
        "specs": [
            {"id": "a", "fwd": {}, "bwd": {}, "labels": {"suite": "s"}},
            {"id": "b", "fwd": {}},
        ],
    }))  # fmt: skip
    files = [str(path)]
    assert [(j.spec.id, j.direction) for j in B.iter_jobs(files)] == [
        ("a", "fwd"), ("a", "bwd"), ("b", "fwd"),
    ]  # fmt: skip
    assert len(B.iter_jobs(files, direction="bwd")) == 1
    assert [j.spec.id for j in B.iter_jobs(files, ids=["b"])] == ["b"]
    assert {j.spec.id for j in B.iter_jobs(files, labels={"suite": "s"})} == {"a"}


# ------------------------------------------------------------------ metrics


@pytest.mark.parametrize(
    "mask, pairs",
    [
        ("none", 24),
        ("causal", 18),  # bottom-right: rows see 3, 4, 5, 6 keys
        ({"type": "causal", "align": "top_left"}, 10),
        ({"type": "sliding_window", "left": 2, "right": 0}, 8),
        ({"type": "sliding_window", "left": 2, "right": 1, "align": "top_left"}, 11),
        ({"type": "sliding_window", "left": None, "right": 1, "align": "top_left"}, 14),
    ],
)
def test_flops_count_the_attended_pairs(mask, pairs):
    spec = load_spec({**_BASE, "mask": mask})
    assert B.attention_flops(spec, "fwd") == 4 * pairs


def test_flops_varlen_heads_and_backward():
    body = {**_BASE, "heads": {"q": 2}, "head_dim": {"qk": 3, "v": 1}, "mask": "none"}
    body.pop("batch"), body.pop("seq_len")
    spec = load_spec({**body, "varlen": {"seq_lens_q": [2, 3]}, "bwd": {}})
    assert B.attention_flops(spec, "fwd") == 2 * 2 * (3 + 1) * (4 + 9)
    assert B.attention_flops(spec, "bwd") == 2.5 * B.attention_flops(spec, "fwd")


def test_spread_and_geomean():
    assert B._spread_pct([100.0, 10.0, 11.0, 12.0]) == pytest.approx(2 / 11 * 100)
    assert B._spread_pct([]) is None
    assert B.geomean([2.0, 8.0, None, -1.0]) == pytest.approx(4.0)
    assert B.geomean([]) is None


# -------------------------------------------------------------- bench_one


def _fake_run(passed=True, us=10.0):
    def run(spec, **kw):
        (direction,) = kw["directions"]
        return {
            direction: DirectionRun(
                direction=direction, candidate="cand", algorithm="alg", path="2d",
                kernels=("k1",), us=us, max_abs={"out": 0.01}, tolerance=0.03,
                passed=passed, samples_us=(50.0, 10.0, 11.0),
                mean_err={"out": 0.001}, rms_err={"out": 0.002}, tuning_id="t1",
            )
        }  # fmt: skip

    return run


def test_ok_row(monkeypatch):
    import dispatch.attention_spec.run as R

    monkeypatch.setattr(R, "run", _fake_run())
    row = B.bench_one(_job(), _OPTS)
    assert row["status"] == "ok" and row["detail"] is None
    assert (row["candidate"], row["kernel_name"], row["path"]) == ("cand", "k1", "2d")
    assert row["tuning_id"] == "t1"
    assert row["tflops"] == pytest.approx(4 * 24 / 10.0 / 1e6)  # no mask: 24 pairs
    assert row["spread_pct"] == pytest.approx(1 / 10.5 * 100)  # first batch dropped
    assert (row["max_abs"], row["mean_err"], row["rms_err"]) == (0.01, 0.001, 0.002)
    assert row["target"] == {"arch": "gfx950", "num_cus": 256}
    assert len(row["spec_identity"]) == 64 and "fwd" in row["spec"]
    json.dumps(row)


def test_mismatch_is_an_error_row(monkeypatch):
    import dispatch.attention_spec.run as R

    monkeypatch.setattr(R, "run", _fake_run(passed=False))
    row = B.bench_one(_job(), _OPTS)
    assert (row["status"], row["detail"]) == ("error", "mismatch")


@pytest.mark.parametrize(
    "exc, status, detail",
    [
        (SpecError("fwd", "declined"), "na", "declined"),
        (NotImplementedError("alibi"), "na", "not_implemented"),
        (RuntimeError("boom"), "error", "exception"),
    ],
)
def test_failures(monkeypatch, exc, status, detail):
    import dispatch.attention_spec.run as R

    def run(spec, **kw):
        raise exc

    monkeypatch.setattr(R, "run", run)
    row = B.bench_one(_job(), _OPTS)
    assert (row["status"], row["detail"]) == (status, detail)


# -------------------------------------------------------------- baselines


class _Fake:
    def __init__(self, name, us=20.0, ok=True, fail=False):
        self.name, self._us, self._ok, self._fail = name, us, ok, fail

    def supports(self, spec, direction, arch):
        return (self._ok, "" if self._ok else "no bwd")

    def run(self, spec, direction, **kw):
        if self._fail:
            raise RuntimeError("baseline broke")
        return BaselineResult(status="ok", us=self._us, samples_us=(30.0, 20.0, 20.0))


@pytest.fixture
def fake_baselines(monkeypatch):
    module = types.ModuleType("fake_attention_baselines")
    module.FAST = _Fake("fast", us=5.0)
    module.ALL = lambda: [
        _Fake("slow"),
        _Fake("none", ok=False),
        _Fake("bad", fail=True),
    ]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module.__name__


def test_baseline_lanes(monkeypatch, fake_baselines):
    import dispatch.attention_spec.run as R

    monkeypatch.setattr(R, "run", _fake_run(us=10.0))
    opts = B.Options(**{**_OPTS.__dict__, "baselines": (
        f"{fake_baselines}:FAST", f"{fake_baselines}:ALL")})  # fmt: skip
    lanes = B.bench_one(_job(), opts)["baselines"]
    assert lanes["fast"]["speedup"] == pytest.approx(0.5)
    assert lanes["slow"]["speedup"] == pytest.approx(2.0)
    assert lanes["slow"]["tflops"] == pytest.approx(4 * 24 / 20.0 / 1e6)
    assert (lanes["none"]["status"], lanes["none"]["reason"]) == ("na", "no bwd")
    assert lanes["bad"]["status"] == "error" and "broke" in lanes["bad"]["reason"]


def test_load_baselines_rejects_bad_paths(fake_baselines):
    with pytest.raises(ValueError, match="module:attr"):
        load_baselines(["nocolon"])
    with pytest.raises(ValueError, match="duplicate"):
        load_baselines([f"{fake_baselines}:FAST", f"{fake_baselines}:FAST"])
    with pytest.raises(ValueError, match="status"):
        BaselineResult(status="mismatch")


# ---------------------------------------------------------------- summary


def _row(name, us, status="ok", lane=None, direction="fwd"):
    row = {"name": name, "direction": direction, "status": status, "detail": None,
           "us": us, "tflops": 100.0 / us if us else None, "baselines": {}}  # fmt: skip
    if lane:
        row["baselines"]["b"] = {"speedup": lane}
    return row


def test_summary_takes_the_best_configuration_per_spec():
    rows = [
        _row("a", 10.0, lane=2.0), _row("a", 5.0, lane=4.0), _row("b", 20.0, lane=1.0),
        {**_row("c", None, status="na"), "detail": "declined"},
    ]  # fmt: skip
    report = B.summary(rows)
    assert report["counts"] == {"ok": 3, "na/declined": 1}
    assert report["specs_timed"] == 2
    assert report["geomean_speedup"]["b"] == pytest.approx(2.0)
    assert report["geomean_tflops"] == pytest.approx(math.sqrt(20.0 * 5.0))


# ------------------------------------------------------------- isolation


def test_isolated_child_returns_the_row(monkeypatch):
    """A declined spec runs to an ``na`` row in a real child with no device."""
    job = B.Job("x", load_spec({**_BASE, "dropout": {"p": 0.1}}), "fwd")
    row = B._run_isolated(job, _OPTS, gpu="3", timeout=300)
    assert (row["status"], row["detail"], row["gpu"]) == ("na", "declined", "3")
    assert "dropout" in row["reason"]


def test_timeout_and_crash_rows(monkeypatch):
    job = _job()

    def timeout(*a, **k):
        raise subprocess.TimeoutExpired(cmd="x", timeout=1)

    monkeypatch.setattr(subprocess, "run", timeout)
    assert B._run_isolated(job, _OPTS, None, 1)["detail"] == "timeout"

    def crash(*a, **k):
        return subprocess.CompletedProcess(a, -11, stdout="noise", stderr="Segfault")

    monkeypatch.setattr(subprocess, "run", crash)
    row = B._run_isolated(job, _OPTS, None, 1)
    assert (row["status"], row["detail"]) == ("error", "crash")
    assert "Segfault" in row["reason"]


def test_run_jobs_spreads_over_gpus_and_writes_jsonl(monkeypatch, tmp_path):
    seen = []

    def fake_isolated(job, opts, gpu, timeout):
        seen.append(gpu)
        return {**_row(job.name, 1.0), "gpu": gpu}

    monkeypatch.setattr(B, "_run_isolated", fake_isolated)
    jobs = [B.Job(f"j{i}", load_spec(_BASE), "fwd") for i in range(6)]
    with open(tmp_path / "rows.jsonl", "w") as sink:
        rows = B.run_jobs(jobs, _OPTS, gpus=["0", "1"], sink=sink)
    assert [r["name"] for r in rows] == [f"j{i}" for i in range(6)]
    assert set(seen) == {"0", "1"}
    assert len((tmp_path / "rows.jsonl").read_text().splitlines()) == 6
    assert B._gpu_ids("3") == ["0", "1", "2"] and B._gpu_ids("4,6") == ["4", "6"]


# ------------------------------------------------------------------ sweep


def test_sweep_pins_select_their_configuration():
    from dispatch.attention_spec.explain import explain

    spec = load_spec(EXAMPLES / "bwd_dense.json")
    pinned = B.sweep_pins(B.Job("x", spec, "bwd"), arch="gfx950", num_cus=256)
    assert len(pinned) >= 2
    for job in pinned:
        selected = explain(job.run_spec(), arch="gfx950", num_cus=256)["bwd"]
        assert selected["selected"]["candidate"] == job.offered


def test_forward_sweep_pins_carry_tuning_knobs():
    from dispatch.attention_spec.explain import explain

    spec = load_spec(EXAMPLES / "decode_paged.json")
    pinned = B.sweep_pins(
        B.Job("x", spec, "fwd"), arch="gfx950", num_cus=256,
        candidate_prefix="attention_gfx950_u2d",
    )  # fmt: skip
    tuned = [j for j in pinned if "tuning_id" in (j.pins or {})]
    assert tuned, "expected tuned unified configurations"
    job = tuned[0]
    selected = explain(job.run_spec(), arch="gfx950", num_cus=256)["fwd"]["selected"]
    assert selected["kernel_id"]["tuning_id"] == job.pins["tuning_id"]


# -------------------------------------------------------------------- CLI


def test_list_only(capsys):
    files = [str(EXAMPLES / "train_step.json")]
    assert B.main([*files, "--list-only", "--arch", "gfx950", "--num-cus", "256"]) == 0
    out = capsys.readouterr().out
    assert "2 runs, 2 served" in out
    assert B.main([*files, "--list-only", "--json", "--arch", "gfx950",
                   "--direction", "bwd"]) == 0  # fmt: skip
    (row,) = json.loads(capsys.readouterr().out)
    assert row["direction"] == "bwd" and row["supported"]


def test_cli_rows_exit_status(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(B, "_run_isolated", lambda job, o, g, t: _row(job.name, 2.0))
    out = tmp_path / "rows.jsonl"
    files = [str(EXAMPLES / "train_step.json")]
    assert B.main([*files, "--arch", "gfx950", "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 2
    monkeypatch.setattr(
        B, "_run_isolated", lambda job, o, g, t: _row(job.name, None, status="error")
    )
    assert B.main([*files, "--arch", "gfx950"]) == 1
