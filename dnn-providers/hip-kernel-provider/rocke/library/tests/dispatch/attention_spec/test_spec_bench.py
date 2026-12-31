# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The spec benchmark harness (``benchmarks/common/attention_spec_bench``), no GPU.

``run()`` is replaced by a stand-in where a row needs a launch; the isolated
child is exercised on a spec the dispatcher declines, which needs no device.
Baselines registered only in ``sys.modules`` run in this process
(``in_process_baselines``); the process split itself is tested with a
baseline module on disk, which a child process can import.
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
import types

import pytest
from pathlib import Path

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
    assert B.spec_attention_flops(spec, "fwd") == 4 * pairs


def test_flops_varlen_heads_and_backward():
    body = {**_BASE, "heads": {"q": 2}, "head_dim": {"qk": 3, "v": 1}, "mask": "none"}
    body.pop("batch"), body.pop("seq_len")
    spec = load_spec({**body, "varlen": {"seq_lens_q": [2, 3]}, "bwd": {}})
    assert B.spec_attention_flops(spec, "fwd") == 2 * 2 * (3 + 1) * (4 + 9)
    assert B.spec_attention_flops(spec, "bwd") == 2 * 2 * (3 * 3 + 2 * 1) * (4 + 9)
    sq_spec = load_spec({**_BASE, "head_dim": 4, "bwd": {}})
    assert B.spec_attention_flops(sq_spec, "bwd") == 2.5 * B.spec_attention_flops(
        sq_spec, "fwd"
    )


def test_time_reduction_discards_first_batch_when_multiple(monkeypatch):
    """Unit test for ``run._time``: cold first batch discarded for odd/even
    kept counts; ``batches=1`` keeps the single batch."""
    import rocke.runtime as RT
    from dispatch.attention_spec.run import _time

    for raw_ms, want_us in (
        ([0.500, 0.010, 0.011], 10.5),  # 2 kept (even): median of 10, 11
        ([0.500, 0.012, 0.010, 0.011], 11.0),  # 3 kept (odd): median of 10, 11, 12
        ([0.042], 42.0),  # batches=1: nothing discarded
    ):
        it = iter(raw_ms)
        monkeypatch.setattr(RT, "time_launches", lambda *a, **kw: next(it))
        us, samples = _time(lambda: None, iters=5, warmup=1, batches=len(raw_ms))
        assert us == pytest.approx(want_us)
        assert samples == pytest.approx(tuple(x * 1000.0 for x in raw_ms))


def test_spread_and_geomean():
    assert B._spread_pct([100.0, 10.0, 11.0, 12.0]) == pytest.approx(2 / 11 * 100)
    assert B._spread_pct([]) is None
    assert B.geomean([2.0, 8.0, None, -1.0]) == pytest.approx(4.0)
    assert B.geomean([]) is None


# -------------------------------------------------------------- bench_one


def _fake_run(passed=True, us=10.5, samples=(50.0, 10.0, 11.0), seen_kw=None):
    def run(spec, **kw):
        if seen_kw is not None:
            seen_kw.append(kw)
        (direction,) = kw["directions"]
        return {
            direction: DirectionRun(
                direction=direction,
                candidate="cand",
                algorithm="alg",
                path="2d",
                kernels=("k1",),
                us=us,
                max_abs={"out": 0.01},
                tolerance={"out": 0.03},
                passed=passed,
                samples_us=samples,
                mean_err={"out": 0.001},
                rms_err={"out": 0.002},
                tuning_id="t1",
                problems=() if passed else ("out: max_abs 0.05 > 0.03",),
            )
        }

    return run


def test_ok_row(monkeypatch):
    import dispatch.attention_spec.run as R

    monkeypatch.setattr(R, "run", _fake_run())
    row = B.bench_one(_job(), _OPTS)
    assert row["status"] == "ok" and row["detail"] is None
    assert (row["candidate"], row["kernel_name"], row["path"]) == ("cand", "k1", "2d")
    assert row["tuning_id"] == "t1"
    assert row["mode"] == "prod" and row["checked"] is False
    assert row["flops_model"] == B.FWD_FLOPS_MODEL
    assert row["tflops"] == pytest.approx(4 * 24 / 10.5 / 1e6)  # no mask: 24 pairs
    assert row["spread_pct"] == pytest.approx(1 / 10.5 * 100)  # first batch dropped
    assert (row["max_abs"], row["mean_err"], row["rms_err"]) == (0.01, 0.001, 0.002)
    assert row["errors"]["tolerance"] == {"out": 0.03}
    assert row["errors"]["problems"] == []
    assert row["target"] == {"arch": "gfx950", "num_cus": 256}
    assert len(row["spec_identity"]) == 64 and "fwd" in row["spec"]
    json.dumps(row)

    # Spec's own expert pins are recorded on prod rows when job.pins is None.
    pinned_spec = load_spec(
        {
            **_BASE,
            "expert": {
                "algorithm": "attention_dense_grid",
                "spec_id": "gfx950_dense_grid",
            },
        }
    )
    prow = B.bench_one(B.Job("p", pinned_spec, "fwd"), _OPTS)
    assert prow["pins"] == {
        "algorithm": "attention_dense_grid",
        "spec_id": "gfx950_dense_grid",
    }


def test_mismatch_is_an_error_row(monkeypatch):
    import dispatch.attention_spec.run as R

    monkeypatch.setattr(R, "run", _fake_run(passed=False))
    row = B.bench_one(_job(), _OPTS)
    assert (row["status"], row["detail"]) == ("error", "mismatch")
    assert "out: max_abs 0.05 > 0.03" in row["reason"]
    assert row["errors"]["problems"] == ["out: max_abs 0.05 > 0.03"]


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
        self.last_kw = kw
        if self._fail:
            raise RuntimeError("baseline broke")
        return BaselineResult(status="ok", us=self._us, samples_us=(30.0, 20.0, 20.0))


@pytest.fixture
def in_process_baselines(monkeypatch):
    """Run a row's baselines in this process instead of a child process, so
    baselines registered only in ``sys.modules`` load."""

    def run_here(job, opts, row, *, gpu, timeout):
        return B.bench_baselines(
            job, opts, arch=row["target"]["arch"], rocke_us=row["us"]
        )

    monkeypatch.setattr(B, "_run_baselines", run_here)


@pytest.fixture
def fake_baselines(monkeypatch, in_process_baselines):
    module = types.ModuleType("fake_attention_baselines")
    module.FAST = _Fake("fast", us=5.0)
    module.ALL = lambda: [
        _Fake("slow"),
        _Fake("none", ok=False),
        _Fake("bad", fail=True),
    ]
    module.NOT_A_BASELINE = 123
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module.__name__


def test_baseline_lanes_and_shared_seed(monkeypatch, fake_baselines):
    import dispatch.attention_spec.run as R

    seen_kw: list[dict] = []
    monkeypatch.setattr(R, "run", _fake_run(us=10.0, seen_kw=seen_kw))
    opts = B.Options(
        **{
            **_OPTS.__dict__,
            "baselines": (f"{fake_baselines}:FAST", f"{fake_baselines}:ALL"),
        }
    )
    job = _job(inputs={"seed": 77})
    lanes = B.bench_one(job, opts)["baselines"]
    assert lanes["fast"]["speedup"] == pytest.approx(0.5)
    assert lanes["slow"]["speedup"] == pytest.approx(2.0)
    assert lanes["slow"]["tflops"] == pytest.approx(4 * 24 / 20.0 / 1e6)
    assert (lanes["none"]["status"], lanes["none"]["reason"]) == ("na", "no bwd")
    assert lanes["bad"]["status"] == "error" and "broke" in lanes["bad"]["reason"]
    # Both rocKE and the baseline receive the spec's inputs.seed when --seed is unset.
    assert seen_kw[-1]["seed"] == 77
    assert sys.modules[fake_baselines].FAST.last_kw["seed"] == 77


def _baseline_opts(fake_baselines):
    return B.Options(**{**_OPTS.__dict__, "baselines": (f"{fake_baselines}:FAST",)})


def test_baselines_get_the_rocke_lanes_inputs(monkeypatch, fake_baselines):
    import dispatch.attention_spec.run as R
    import numpy as np

    monkeypatch.setattr(R, "run", _fake_run(us=10.0))
    job = _job(inputs={"seed": 5}, sinks=True)
    B.bench_one(job, _baseline_opts(fake_baselines))
    got = sys.modules[fake_baselines].FAST.last_kw["inputs"]
    want = R.baseline_inputs(job.spec, "fwd", arch="gfx950", num_cus=256, seed=5)
    assert isinstance(got, R.BaselineInputs) and got.seed == 5
    assert set(got.arrays) == {"q", "k", "v", "sinks"}
    for name in got.arrays:
        np.testing.assert_array_equal(got.arrays[name], want.arrays[name])
    assert got.band == want.band and got.scale == want.scale


class _SetupFake(_Fake):
    def __init__(self, name, events, fail=False):
        super().__init__(name)
        self._events, self._setup_fails = events, fail

    def setup(self):
        self._events.append(f"setup {self.name}")
        if self._setup_fails:
            raise RuntimeError("no device")


def test_the_rocke_lane_never_loads_a_baseline(monkeypatch, in_process_baselines):
    """``bench_rocke`` sets up and runs no baseline; ``bench_baselines`` calls
    every ``setup()`` before any baseline runs, and reports a failed one."""
    import dispatch.attention_spec.run as R

    events: list[str] = []
    module = types.ModuleType("setup_fake_baselines")
    module.ALL = [_SetupFake("first", events), _SetupFake("broken", events, fail=True)]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    fake = _fake_run(us=10.0)

    def run(spec, **kw):
        events.append("rocke")
        return fake(spec, **kw)

    monkeypatch.setattr(R, "run", run)
    opts = B.Options(**{**_OPTS.__dict__, "baselines": (f"{module.__name__}:ALL",)})
    row = B.bench_rocke(_job(), opts)
    assert events == ["rocke"] and row["baselines"] == {}
    events.clear()
    lanes = B.bench_baselines(_job(), opts, arch="gfx950", rocke_us=10.0)
    assert events == ["setup first", "setup broken"]
    assert lanes["first"]["status"] == "ok"
    broken = lanes["broken"]
    assert (
        broken["status"] == "error"
        and broken["reason"] == "setup: RuntimeError: no device"
    )
    # A row that runs no baselines (a sweep's later configurations) sets none up.
    events.clear()
    B.bench_one(dataclasses.replace(_job(), run_baselines=False), opts)
    assert events == ["rocke"]


_PID_BASELINE = """
import os, sys
from pathlib import Path
from benchmarks.common.attention_baselines import BaselineResult

LOG = Path(__file__).with_name("events.log")
with LOG.open("a") as fh:
    fh.write(f"import {os.getpid()}\\n")


class _Pid:
    name = "pid"

    def setup(self):
        with LOG.open("a") as fh:
            fh.write(f"setup {os.getpid()}\\n")

    def supports(self, spec, direction, arch):
        return True, ""

    def run(self, spec, direction, **kw):
        assert kw["inputs"].arrays["q"].shape
        return BaselineResult(status="ok", us=20.0, kernel_name=str(os.getpid()))


PID = _Pid()
"""


@pytest.fixture
def pid_baseline(tmp_path, monkeypatch):
    """A baseline module on disk (``pid_baseline:PID``) that logs the process
    that imports it and reports the process it ran in as its kernel name."""
    (tmp_path / "pid_baseline.py").write_text(_PID_BASELINE)
    monkeypatch.syspath_prepend(str(tmp_path))  # children inherit sys.path
    opts = B.Options(**{**_OPTS.__dict__, "baselines": ("pid_baseline:PID",)})
    return opts, tmp_path / "events.log"


def test_baselines_run_in_their_own_process(monkeypatch, pid_baseline):
    """The rocKE lane runs here (``bench_one``); the baseline is imported, set
    up and run in another process, on the rocKE lane's inputs."""
    import os

    import dispatch.attention_spec.run as R

    monkeypatch.setattr(R, "run", _fake_run(us=10.0))
    opts, log = pid_baseline
    row = B.bench_one(_job(inputs={"seed": 3}), opts)
    lane = row["baselines"]["pid"]
    assert lane["status"] == "ok" and lane["speedup"] == pytest.approx(2.0)
    child = lane["kernel_name"]
    assert child != str(os.getpid())
    assert log.read_text().split() == ["import", child, "setup", child]
    assert "pid_baseline" not in sys.modules


def test_the_isolated_rocke_child_imports_no_baseline(monkeypatch, pid_baseline):
    """An isolated row runs two children: only the baselines one imports the
    baseline module (the rocKE child would otherwise bind torch's runtime)."""
    opts, log = pid_baseline
    job = B.Job("x", load_spec({**_BASE, "dropout": {"p": 0.1}}), "fwd")
    row = B._run_isolated(job, opts, gpu=None, timeout=300)
    assert (row["status"], row["detail"]) == ("na", "declined")
    lane = row["baselines"]["pid"]
    assert lane["status"] == "ok" and lane["speedup"] is None
    child = lane["kernel_name"]
    assert log.read_text().split() == ["import", child, "setup", child]


def test_a_failed_baselines_process_fails_each_lane(monkeypatch):
    """A baselines process that crashes or times out gives every baseline an
    ``error`` lane, keyed by the loaded names (else by the import paths)."""
    calls = []

    def fake_child(payload, gpu, timeout):
        lane = json.loads(payload)["lane"]
        calls.append((lane, gpu, timeout))
        if lane == "rocke":
            return {**_row("x", 10.0), "target": {"arch": "gfx950"}}, None
        return None, ("crash", "exit -11: Segfault")

    monkeypatch.setattr(B, "_run_child", fake_child)
    opts = B.Options(
        **{**_OPTS.__dict__, "baselines": ("m:ALL",), "baseline_names": ("a", "b")}
    )
    row = B._run_isolated(_job(), opts, gpu="1", timeout=30)
    assert calls == [("rocke", "1", 30), ("baselines", "1", 30)]
    assert set(row["baselines"]) == {"a", "b"}
    for lane in row["baselines"].values():
        assert lane["status"] == "error"
        assert lane["reason"] == "baselines crash: exit -11: Segfault"
    unnamed = B.Options(**{**_OPTS.__dict__, "baselines": ("m:ALL",)})
    assert set(B._run_isolated(_job(), unnamed, None, 30)["baselines"]) == {"m:ALL"}


def test_baselines_run_when_the_rocke_lane_fails(monkeypatch, fake_baselines):
    import dispatch.attention_spec.run as R

    def broken(spec, **kw):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(R, "run", broken)
    row = B.bench_one(_job(), _baseline_opts(fake_baselines))
    assert (row["status"], row["detail"]) == ("error", "exception")
    lane = row["baselines"]["fast"]
    assert lane["status"] == "ok" and lane["us"] == 5.0 and lane["speedup"] is None


def test_a_sweep_runs_baselines_once_per_spec(monkeypatch, fake_baselines):
    import dispatch.attention_spec.run as R

    monkeypatch.setattr(R, "run", _fake_run(us=10.0))
    spec = load_spec(EXAMPLES / "bwd_dense.json")
    jobs = B._expand_sweep(
        [B.Job("x", spec, "bwd")], arch="gfx950", num_cus=256,
        sweep_level="production", tuning_sample=0, seed=0, candidate_prefix="",
    )  # fmt: skip
    assert len(jobs) >= 2
    assert [j.run_baselines for j in jobs] == [True] + [False] * (len(jobs) - 1)
    rows = [B.bench_one(j, _baseline_opts(fake_baselines)) for j in jobs[:2]]
    assert rows[0]["baselines"] and not rows[1]["baselines"]
    payload = json.loads(B._child_payload(jobs[1], _OPTS))
    assert payload["run_baselines"] is False


def test_summary_shares_a_specs_lanes_with_its_fastest_configuration():
    rows = [
        {**_row("a", 10.0), "baselines": {"b": {"us": 20.0, "speedup": 2.0}}},
        _row("a", 4.0),  # the fastest configuration ran no baseline
    ]
    report = B.summary(rows)
    assert report["geomean_speedup"]["b"] == pytest.approx(5.0)
    assert report["wins"]["b"] == {"wins": 1, "losses": 0, "compared": 1}


def test_baselines_path_goes_on_the_import_path(monkeypatch, tmp_path):
    """``--baselines-path`` reaches the child that loads the baselines (this
    process imports none) and their names key the lanes of a failed process."""
    (tmp_path / "pid_baseline.py").write_text(_PID_BASELINE)
    seen = {}

    def fake_run_jobs(jobs, o, **k):
        seen["names"] = o.baseline_names
        return [_row(j.name, 1.0) for j in jobs]

    monkeypatch.setattr(B, "run_jobs", fake_run_jobs)
    monkeypatch.setattr(sys, "path", list(sys.path))
    f = str(EXAMPLES / "train_step.json")
    argv = [f, "--arch", "gfx950", "--baseline", "pid_baseline:PID"]
    assert B.main([*argv, "--baselines-path", str(tmp_path)]) == 0
    assert str(tmp_path) in sys.path
    assert seen["names"] == ("pid",)
    assert "pid_baseline" not in sys.modules
    assert B.BASELINES_PATH.name == "scripts"


def test_a_baseline_that_does_not_load_fails_fast(tmp_path, capsys):
    f = str(EXAMPLES / "train_step.json")
    for bad in ("no_such_baseline_module:X", "nocolon"):
        assert B.main([f, "--arch", "gfx950", "--baseline", bad]) == 2
        assert "error: --baseline:" in capsys.readouterr().err


@pytest.mark.skipif(
    not B.BASELINES_PATH.is_dir(),
    reason="the provider scripts/ tree is not installed beside the library",
)
def test_default_baselines_path_holds_the_package():
    assert (B.BASELINES_PATH / "attention_baselines" / "__init__.py").is_file()


def test_load_baselines_rejects_bad_paths(fake_baselines):
    for bad in ("nocolon", ":FAST", f"{fake_baselines}:"):
        with pytest.raises(ValueError, match="module:attr"):
            load_baselines([bad])
    with pytest.raises(TypeError, match="not a baseline"):
        load_baselines([f"{fake_baselines}:NOT_A_BASELINE"])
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
        {**_row("a", 10.0, lane=2.0), "checked": True, "is_shipped": True},
        {**_row("a", 5.0, lane=4.0), "checked": True, "is_shipped": False},
        {**_row("a", 1.0, lane=9.0), "checked": False, "is_shipped": False},
        {**_row("b", 20.0, lane=1.0), "checked": True, "is_shipped": True},
        {**_row("c", None, status="na"), "detail": "declined"},
    ]
    report = B.summary(rows, unconverted=[{"item": "u1", "reason": "qq_bias"}])
    assert report["counts"] == {"ok": 4, "na/declined": 1}
    assert report["specs_timed"] == 2
    # Unchecked 1.0us row does not beat checked 5.0us row.
    assert report["geomean_speedup"]["b"] == pytest.approx(2.0)
    assert report["geomean_tflops"] == pytest.approx(math.sqrt(20.0 * 5.0))
    assert report["shipped_geomean_tflops"] == pytest.approx(math.sqrt(10.0 * 5.0))
    assert report["best_over_shipped"] == pytest.approx(math.sqrt(2.0))
    assert report["unconverted"] == [{"item": "u1", "reason": "qq_bias"}]


# ------------------------------------------------------------- isolation


def test_isolated_child_returns_the_row(monkeypatch):
    """A declined spec runs to an ``na`` row in a real child with no device,
    even when invoked from ``library/tests`` where ``tests/dispatch`` exists."""
    job = B.Job("x", load_spec({**_BASE, "dropout": {"p": 0.1}}), "fwd")
    monkeypatch.chdir(B.LIBRARY_ROOT / "tests")
    row = B._run_isolated(job, _OPTS, gpu="3", timeout=300)
    assert (row["status"], row["detail"], row["gpu"]) == ("na", "declined", "3")
    assert "dropout" in row["reason"] or "found none" in row["reason"]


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
    assert B.parse_gpu_ids("3") == ["0", "1", "2"] and B.parse_gpu_ids("4,6") == [
        "4",
        "6",
    ]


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


@pytest.mark.parametrize(
    "options",
    [
        ["--mode", "sweep", "--limit", "2"],
        [
            "--set",
            "expert.algorithm=attention_dense_grid",
            "--set",
            "expert.spec_id=gfx950_dense_grid",
            "--knob",
            "waves_per_eu=3",
        ],
    ],
    ids=["sweep", "knob"],
)
def test_training_forward_pins_are_served_with_lse(capsys, options):
    argv = [
        str(EXAMPLES / "train_step.json"),
        "--arch",
        "gfx950",
        "--num-cus",
        "256",
        "--direction",
        "fwd",
        "--list-only",
        "--json",
    ]
    assert B.main([*argv, *options]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows
    for row in rows:
        assert row["supported"], row.get("reason")
        assert row["direction"] == "fwd"
        assert "_lse" in row["kernel"]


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


def test_empty_sweep_emits_declined_row(tmp_path, capsys):
    """A spec dispatch offers no configuration for in sweep mode still emits
    an ``na/declined`` row rather than silently vanishing."""
    path = tmp_path / "softcap.json"
    path.write_text(json.dumps({**_BASE, "softcap": 30.0}))
    out = tmp_path / "rows.jsonl"
    rc = B.main(
        [
            str(path),
            "--arch",
            "gfx950",
            "--mode",
            "sweep",
            "--no-isolate",
            "--out",
            str(out),
        ]
    )
    assert rc == B.EXIT_NOTHING_TIMED  # every row declined: nothing was timed
    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert (row["status"], row["detail"]) == ("na", "declined")
    assert "no configuration offered" in row["reason"]


def test_cli_rejects_invalid_and_ignored_options(tmp_path, capsys):
    f = str(EXAMPLES / "train_step.json")
    for bad_argv in (
        [],
        [f, "--label", "missing_equals"],
        [f, "--no-isolate", "--gpus", "2"],
        [f, "--no-isolate", "--timeout", "10"],
        [f, "--mode", "prod", "--sweep-level", "full"],
        [f, "--mode", "prod", "--tuning-sample", "2"],
        [f, "--mode", "prod", "--candidate-prefix", "foo"],
        [f, "--mode", "sweep", "--direction", "bwd", "--sweep-level", "full"],
        [f, "--mode", "sweep", "--direction", "bwd", "--tuning-sample", "2"],
        [
            str(EXAMPLES / "bwd_dense.json"),
            "--arch",
            "gfx950",
            "--mode",
            "sweep",
            "--sweep-level",
            "full",
        ],
    ):
        with pytest.raises(SystemExit) as ex:
            B.main(bad_argv)
        assert ex.value.code == 2, bad_argv

    # Mixed fwd+bwd sweep with forward-only flags warns on stderr about bwd jobs.
    assert (
        B.main(
            [
                f,
                "--arch",
                "gfx950",
                "--mode",
                "sweep",
                "--tuning-sample",
                "1",
                "--list-only",
            ]
        )
        == 0
    )
    assert "forward sweeps only" in capsys.readouterr().err
    # Zero selected jobs fails unless --allow-empty is given.
    assert B.main([f, "--arch", "gfx950", "--id", "does-not-exist", "--list-only"]) == 2
    assert (
        B.main(
            [
                f,
                "--arch",
                "gfx950",
                "--id",
                "does-not-exist",
                "--list-only",
                "--allow-empty",
            ]
        )
        == 0
    )


def test_list_only_prints_na_reason_and_unconverted(tmp_path, capsys):
    specs = B.LIBRARY_ROOT / "benchmarks" / "specs" / "gfx1151_sdpa.json"
    assert B.main([str(specs), "--arch", "gfx950", "--list-only"]) == 0
    out = capsys.readouterr().out
    assert "unconverted in meta.unconverted" in out
    assert "[na]" in out and ":" in out


def test_sweep_defaults_check_on(monkeypatch):
    seen: list[B.Options] = []

    def fake_run(jobs, opts, **kw):
        seen.append(opts)
        return [_row(j.name, 2.0) for j in jobs]

    monkeypatch.setattr(B, "run_jobs", fake_run)
    f = str(EXAMPLES / "bwd_dense.json")
    assert B.main([f, "--arch", "gfx950", "--mode", "sweep"]) == 0
    assert seen[-1].check is True and seen[-1].mode == "sweep"
    assert B.main([f, "--arch", "gfx950", "--mode", "sweep", "--no-check"]) == 0
    assert seen[-1].check is False


# ------------------------------------------------------- legacy-script parity


def _list_file(tmp_path, n=5):
    path = tmp_path / "list.json"
    path.write_text(json.dumps({
        "schema": "rocke_attention_specs/v1",
        "defaults": {k: v for k, v in _BASE.items() if k != "fwd"},
        "specs": [{"id": f"s{i}", "fwd": {}, "labels": {"suite": "ab"[i % 2]}}
                  for i in range(n)],
    }))  # fmt: skip
    return str(path)


def test_stride_keeps_every_nth_selected_spec(tmp_path):
    f = _list_file(tmp_path)
    assert [j.spec.id for j in B.iter_jobs([f], stride=2)] == ["s0", "s2", "s4"]
    # The stride counts the specs the filters keep, not the file's.
    picked = B.iter_jobs([f], labels={"suite": "a"}, stride=2)
    assert [j.spec.id for j in picked] == ["s0", "s4"]
    with pytest.raises(ValueError):
        B.iter_jobs([f], stride=0)


def test_num_cus_list_runs_each_spec_at_every_value(tmp_path):
    f = _list_file(tmp_path, n=2)
    jobs = B.iter_jobs([f], num_cus=[64, 128])
    assert [(j.spec.id, j.num_cus) for j in jobs] == [
        ("s0", 64), ("s0", 128), ("s1", 64), ("s1", 128),
    ]  # fmt: skip
    # One value is the options' num_cus, not a per-job one.
    assert {j.num_cus for j in B.iter_jobs([f], num_cus=[64])} == {None}
    assert B._job_options(jobs[1], _OPTS).num_cus == 128
    assert B._job_options(B.Job("x", jobs[0].spec, "fwd"), _OPTS) is _OPTS


def test_num_cus_reaches_run_and_the_row(monkeypatch):
    seen: list = []
    monkeypatch.setattr("dispatch.attention_spec.run.run", _fake_run(seen_kw=seen))
    job = B.Job("x", load_spec(_BASE), "fwd", num_cus=96)
    row = B.bench_one(job, _OPTS)
    assert seen[-1]["num_cus"] == 96
    assert row["target"]["num_cus"] == 96 and row["num_cus_swept"] is True
    assert "cus=96" in B._row_text(row)
    payload = json.loads(B._child_payload(job, _OPTS))
    assert payload["num_cus"] == 96


def test_summary_names_each_specs_fastest_num_cus():
    def row(name, cus, us):
        return {**_row(name, us), "num_cus_swept": True,
                "target": {"arch": "gfx950", "num_cus": cus}}  # fmt: skip

    report = B.summary([row("a", 64, 4.0), row("a", 128, 2.0), row("b", 64, 1.0),
                        row("b", 128, 5.0)])  # fmt: skip
    assert report["specs_timed"] == 2
    assert report["best_num_cus"] == {"a/fwd": 128, "b/fwd": 64}
    assert report["geomean_tflops"] == pytest.approx(math.sqrt(50.0 * 100.0))
    assert report["geomean_tflops_by_num_cus"] == {
        "128": pytest.approx(math.sqrt(50.0 * 20.0)),
        "64": pytest.approx(math.sqrt(25.0 * 100.0)),
    }
    assert "best_num_cus" not in B.summary([_row("a", 1.0)])


def test_summary_groups_and_counts_baseline_wins():
    def row(name, suite, speedup):
        return {**_row(name, 1.0, lane=speedup), "labels": {"suite": suite}}

    rows = [row("a", "x", 2.0), row("b", "x", 0.5), row("c", "y", 4.0)]
    report = B.summary(rows, group_by=["suite"])
    assert report["wins"]["b"] == {"wins": 2, "losses": 1, "compared": 3}
    assert set(report["groups"]) == {"suite=x", "suite=y"}
    x = report["groups"]["suite=x"]
    assert x["specs_timed"] == 2 and x["geomean_speedup"]["b"] == pytest.approx(1.0)
    assert x["wins"]["b"] == {"wins": 1, "losses": 1, "compared": 2}
    assert "groups" not in B.summary(rows)


def test_overrides_set_spec_fields_and_revalidate():
    spec = load_spec(_BASE)
    out = B.apply_overrides(spec, {"dtype": "fp16", "mask.type": "causal",
                                   "expert.knobs.bn": 64})  # fmt: skip
    assert out.dtype == "fp16" and out.mask.type == "causal"
    assert out.expert is not None and dict(out.expert.knobs) == {"bn": 64}
    assert B.apply_overrides(spec, {}) is spec
    with pytest.raises(SpecError):
        B.apply_overrides(spec, {"dtype": "int3"})


def test_overrides_leave_a_request_document_unchanged():
    """A mixed list still runs: a Form B request has no spec JSON to edit."""
    from dispatch.attention_spec.inputs import load_input

    doc = load_input(EXAMPLES / "request_decode_paged.json")
    assert B.apply_overrides(doc, {"dtype": "fp16"}) is doc


def test_cli_set_knob_stride_and_num_cus(monkeypatch, tmp_path):
    seen: list = []

    def fake_run(jobs, opts, **kw):
        seen.append((jobs, opts))
        return [{**_row(j.name, 2.0), "labels": dict(j.spec.labels or {})}
                for j in jobs]  # fmt: skip

    monkeypatch.setattr(B, "run_jobs", fake_run)
    f = _list_file(tmp_path)
    argv = [f, "--arch", "gfx950", "--stride", "2", "--num-cus", "64,128",
            "--set", "dtype=fp16", "--knob", "bn=64"]  # fmt: skip
    assert B.main(argv) == 0
    jobs, opts = seen[-1]
    assert opts.num_cus is None
    assert [(j.spec.id, j.num_cus) for j in jobs] == [
        (s, c) for s in ("s0", "s2", "s4") for c in (64, 128)
    ]
    assert {j.spec.dtype for j in jobs} == {"fp16"}
    assert {json.dumps(j.spec.expert.knobs) for j in jobs} == {'{"bn": 64}'}
    assert B.main([f, "--arch", "gfx950", "--num-cus", "96"]) == 0
    assert seen[-1][1].num_cus == 96 and {j.num_cus for j in seen[-1][0]} == {None}


def test_cli_rejects_bad_parity_flags(tmp_path):
    f = _list_file(tmp_path)
    for bad in (
        ["--num-cus", "64,x"], ["--num-cus", "0"], ["--stride", "0"],
        ["--set", "noequals"], ["--set", "a..b=1"], ["--knob", "=1"],
        ["--sweep-limit", "2"], ["--tuning-id-prefix", "t"],
        ["--mode", "sweep", "--knob", "bn=64"],
        ["--mode", "sweep", "--direction", "bwd", "--tuning-id-prefix", "t"],
    ):  # fmt: skip
        with pytest.raises(SystemExit) as ex:
            B.main([f, "--arch", "gfx950", *bad])
        assert ex.value.code == 2, bad
    # An override that makes a spec invalid fails before any launch.
    assert B.main([f, "--arch", "gfx950", "--set", "dtype=int3", "--list-only"]) == 2


def test_csv_has_a_line_per_row_with_labels_and_lanes(tmp_path):
    rows = [
        {**_row("a", 2.0, lane=1.5), "labels": {"suite": "x"},
         "target": {"arch": "gfx950", "num_cus": 256}},
        {**_row("b", None, status="na"), "detail": "declined", "labels": {}},
    ]  # fmt: skip
    B.write_csv(rows, tmp_path / "r.csv")
    import csv

    lines = list(csv.DictReader(open(tmp_path / "r.csv")))
    assert [r["name"] for r in lines] == ["a", "b"]
    assert lines[0]["num_cus"] == "256" and lines[0]["label.suite"] == "x"
    assert lines[0]["b.speedup"] == "1.5" and lines[1]["b.speedup"] == ""
    assert lines[1]["detail"] == "declined"


def test_cli_writes_csv_and_exits_3_when_nothing_was_timed(monkeypatch, tmp_path):
    f = _list_file(tmp_path, n=2)
    monkeypatch.setattr(
        B, "run_jobs",
        lambda jobs, o, **k: [{**_row(j.name, None, status="na"),
                               "detail": "declined"} for j in jobs],
    )  # fmt: skip
    out = tmp_path / "r.csv"
    assert B.main([f, "--arch", "gfx950", "--csv", str(out)]) == B.EXIT_NOTHING_TIMED
    assert len(out.read_text().splitlines()) == 3


def test_sweep_limit_and_tuning_id_prefix_reach_dispatch(monkeypatch):
    import dispatch.attention as A

    seen: dict = {}
    real = A.iter_dispatch_attention_all

    def spy(req, **kw):
        seen.update(kw)
        return real(req, **kw)

    monkeypatch.setattr(A, "iter_dispatch_attention_all", spy)
    spec = load_spec(EXAMPLES / "decode_paged.json")
    job = B.Job("x", spec, "fwd")
    every = B.sweep_pins(job, arch="gfx950", num_cus=256)
    assert len(every) > 2
    two = B.sweep_pins(job, arch="gfx950", num_cus=256, limit=2)
    assert [j.pins for j in two] == [j.pins for j in every[:2]]
    B.sweep_pins(job, arch="gfx950", num_cus=256, tuning_id_prefix="zz-none")
    assert seen["tuning_id_prefix"] == "zz-none"
    bwd = B.Job("x", load_spec(EXAMPLES / "bwd_dense.json"), "bwd")
    assert len(B.sweep_pins(bwd, arch="gfx950", num_cus=256, limit=1)) == 1


def test_sweep_tuning_sample_defaults_to_256(monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(B, "_expand_sweep", lambda jobs, **kw: seen.update(kw) or jobs)
    monkeypatch.setattr(
        B, "run_jobs", lambda jobs, o, **k: [_row(j.name, 1.0) for j in jobs]
    )
    f = str(EXAMPLES / "decode_paged.json")
    assert B.main([f, "--arch", "gfx950", "--mode", "sweep"]) == 0
    assert seen["tuning_sample"] == B.SWEEP_TUNING_SAMPLE
    assert B.main([f, "--arch", "gfx950", "--mode", "sweep", "--tuning-sample", "4",
                   "--sweep-limit", "3", "--tuning-id-prefix", "t"]) == 0  # fmt: skip
    assert (seen["tuning_sample"], seen["limit"], seen["tuning_id_prefix"]) == (
        4,
        3,
        "t",
    )


def test_a_check_only_run_that_passes_exits_0(monkeypatch, tmp_path):
    """``--iters 0`` times nothing by request: passing rows are not exit 3."""
    f = _list_file(tmp_path, n=2)
    monkeypatch.setattr(
        B, "run_jobs", lambda jobs, o, **k: [_row(j.name, None) for j in jobs]
    )
    assert B.main([f, "--arch", "gfx950", "--iters", "0"]) == 0
    assert B.main([f, "--arch", "gfx950"]) == B.EXIT_NOTHING_TIMED


def test_timing_graph_reaches_the_jobs_and_rows(monkeypatch, tmp_path):
    seen: list = []

    def fake_run(jobs, opts, **kw):
        seen.append(opts)
        return [_row(j.name, 1.0) for j in jobs]

    monkeypatch.setattr(B, "run_jobs", fake_run)
    f = _list_file(tmp_path, n=1)
    assert B.main([f, "--arch", "gfx950", "--timing", "graph"]) == 0
    assert seen[-1].timing == "graph"
    assert B.Options().timing == "events"
    with pytest.raises(SystemExit):
        B.main([f, "--arch", "gfx950", "--timing", "hip"])
