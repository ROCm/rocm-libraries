# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only grouped driver tests: real search, worker, codecs and runner.

Only compilation and the ctypes launch are simulated. A built file contains
the kernel name it reports. Worker stdin/stdout run in-process so we can
inspect the buffers that would cross the C ABI without a GPU or ROCm.
"""

import contextlib
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

GEMM = Path(__file__).resolve().parents[2] / "tile_engine" / "ops" / "gemm"
sys.path.insert(0, str(GEMM))

import grouped_gemm_full_benchmark as driver  # noqa: E402
import run_one_grouped_gemm_kernel as worker  # noqa: E402
import gemm_utils  # noqa: E402
import adaptive_search  # noqa: E402

P = {"groups": [[3, 16, 32], [7, 16, 16]]}
Q = {"groups": P["groups"][::-1]}  # same FLOPs, different ordered problem


def _json(path, data):
    path.write_text(json.dumps(data))
    return str(path)


def _sweep(tmp_path, streamk=False, wide=False, dtype="bf16"):
    """A small slice of the shipped gfx1250 sweeps, including all reductions."""
    name = f"gfx1250_{'streamk_' if streamk else ''}{dtype}.json"
    config = json.loads((GEMM / "grouped_gemm" / "configs" / name).read_text())
    for field, axis in config["tile_config"].items():
        if field != "tile_m" or not wide:
            axis["values"] = axis["values"][:1]
    traits = config["trait_config"]
    traits["pipeline"]["values"] = ["mem", "compv3", "compv4"] if wide else ["mem"]
    traits["epilogue"]["values"] = ["cshuffle"]
    for d in "mnk":
        traits[f"pad_{d}"]["values"] = [True]
    return _json(tmp_path / name, config)


@pytest.fixture
def bench(tmp_path, monkeypatch):
    sim = SimpleNamespace(
        builds=[], payloads=[], launches=[], time=lambda *args: (0, 1.0)
    )
    monkeypatch.setattr(adaptive_search, "HOST_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(adaptive_search, "host_memory", lambda: 1 << 40)
    monkeypatch.setattr(driver.gfb, "get_build_dir", lambda: tmp_path)
    monkeypatch.delenv(gemm_utils.STREAMK_BUDGET_ENV, raising=False)

    def build(configs, *, max_workers, build_timeout=None, **kwargs):
        sim.builds.append(([c.name for c in configs], max_workers, build_timeout))
        paths = []
        for c in configs:
            path = tmp_path / f"{c.name}.so"
            path.write_text(c.name)
            paths.append(path)
        return paths

    def library(path):
        name = Path(path).read_text()

        def launch(a, b, c, ms, ns, ks):
            budget = os.getenv(gemm_utils.STREAMK_BUDGET_ENV)
            sim.launches.append((name, budget, a[0].dtype, c[0].dtype))
            for ai, bi, ci in zip(a, b, c):  # packed RCR inputs, typed C
                ci[:] = ai.astype(np.float32) @ bi.T.astype(np.float32)
            return sim.time(name, budget, ms, c)

        return SimpleNamespace(
            initialize=lambda: True, kernel_names=[name], run_grouped=launch
        )

    def run(argv, *, input, timeout, **kwargs):
        sim.payloads.append((json.loads(input), timeout))
        output = io.StringIO()
        with monkeypatch.context() as patch, contextlib.redirect_stdout(output):
            patch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(input.encode())))
            worker.main()
        return subprocess.CompletedProcess(argv, 0, output.getvalue(), "")

    def main(*argv, problems=(P,), dtype="fp16"):
        path = _json(tmp_path / "problems.json", {"problems": problems})
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "grouped_gemm_full_benchmark.py",
                *map(str, argv),
                "--problems",
                path,
                "--arch",
                "gfx1250",
                "--dtype",
                dtype,
                "--workers",
                "3",
            ],
        )
        return driver.main()

    sim.main = main
    monkeypatch.setattr(driver.gfb, "setup_multiple_gemm_dispatchers", build)
    monkeypatch.setattr(gemm_utils, "GemmDispatcherLib", library)
    monkeypatch.setattr(
        driver,
        "subprocess",
        SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired),
    )
    return sim


def _search(tmp_path, **overrides):
    settings = {
        "schema_version": 1,
        "strategy": "exhaustive",
        "trials_per_problem": 2,
        "batch_per_problem": 1,
        "new_builds_per_run": 2,
        "build_timeout_s": 37,
        "confirm": {"finalists": 2, "fresh_calls": 2},
        "host_cache": {"dir": str(tmp_path)},
        **overrides,
    }
    return [
        "--search-config",
        _json(tmp_path / "search.json", settings),
        "--search-output-dir",
        tmp_path / "run",
    ]


def test_adaptive_verified_search_on_whole_lists_and_winner_replay(tmp_path, bench):
    sweep = _sweep(tmp_path, wide=True)
    args = _search(
        tmp_path,
        strategy="tpe",
        trials_per_problem=6,
        batch_per_problem=2,
        new_builds_per_run=6,
        warm_start={"cover": "pipeline"},
    )

    def time(name, budget, ms, c):
        best = "_mem_" if ms[0] == 3 else "_compv4_"
        return 0, 1.0 if best in name else 2.0

    bench.time = time
    assert bench.main(sweep, *args, "--kernel-timeout", "9", problems=[P, Q, P]) == 0
    out = tmp_path / "run"
    run = json.loads((out / "run.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    winners = json.loads((out / "winners.json").read_text())
    key1, key2 = "3x16x32;7x16x16", "7x16x16;3x16x32"
    assert set(winners) == {key1, key2}
    assert "_mem_" in winners[key1][0] and "_compv4_" in winners[key2][0]
    assert summary["budget"]["trials_charged"] == {key1: 6, key2: 6}
    assert summary["budget"]["confirm_calls"] == 8
    built = [name for names, _, _ in bench.builds for name in names]
    assert len(built) == len(set(built)) == summary["budget"]["builds_charged"]
    assert len(built) <= 6 < run["problems"][key1]["eligible"]
    assert all(workers == 3 and limit == 37 for _, workers, limit in bench.builds)
    for problem in run["problems"].values():
        assert set(problem["warm_cover"]) == {"mem", "compv3", "compv4"}
    assert len(bench.payloads) == 12 + 8
    for payload, timeout in bench.payloads:
        assert payload["verify"] and timeout == 10  # plus the rounded-up host allowance
        (item,) = payload["items"]
        assert item["problem"] in (P, Q) and item["arch"] == "gfx1250"
        assert Path(item["so_path"]).parent == out / "artifacts"

    bench.builds.clear()
    csv_path = tmp_path / "replay.csv"
    assert (
        bench.main(
            sweep,
            "--pairs",
            out / "winners.json",
            "--verify",
            "--csv",
            csv_path,
            problems=[P, Q],
        )
        == 0
    )
    assert set(bench.builds[0][0]) == {winners[key1][0], winners[key2][0]}
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert [r["problem"] for r in rows] == [key1, key2]
    assert all(r["verified"] == "True" and r["group_count"] == "2" for r in rows)
    assert float(rows[0]["total_flops"]) == sum(
        2 * m * n * k for m, n, k in P["groups"]
    )


@pytest.mark.parametrize("dtype", ["bf16", "fp8"])
def test_mixed_sweep_encodes_real_inputs_and_scopes_budgets(dtype, tmp_path, bench):
    ml = pytest.importorskip("ml_dtypes")
    plain = _sweep(tmp_path, dtype=dtype)
    sk = _sweep(tmp_path, streamk=True, dtype=dtype)
    csv_path = tmp_path / "bench.csv"
    assert (
        bench.main(
            plain,
            sk,
            sk,
            "--budget-pct",
            "50,100",
            "--verify",
            "--csv",
            csv_path,
            dtype=dtype,
        )
        == 0
    )
    assert len(bench.builds[0][0]) == 4  # regular and atomic / linear / tree
    assert len(bench.launches) == 7
    assert {budget for _, budget, _, _ in bench.launches} == {None, "100", "50"}
    assert gemm_utils.STREAMK_BUDGET_ENV not in os.environ
    for _, _, a, c in bench.launches:
        assert a == np.dtype(ml.float8_e4m3fn if dtype == "fp8" else ml.bfloat16)
        assert c == np.dtype(np.float16 if dtype == "fp8" else ml.bfloat16)
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len({r["kernel"] for r in rows}) == 7
    assert all(r["verified"] == "True" and float(r["max_rel"]) < 0.02 for r in rows)


@pytest.mark.parametrize("fail_confirmation", [False, True])
def test_one_build_for_budget_variants_confirmed_with_fresh_outputs(
    tmp_path,
    bench,
    fail_confirmation,
):
    def time(name, budget, ms, c):
        if budget == "50" and fail_confirmation and len(bench.launches) > 2:
            c[-1] *= -1  # finite and nonzero; only numerical verification rejects it
        return 0, 0.5 if budget == "50" else 1.0

    bench.time = time
    assert (
        bench.main(
            _sweep(tmp_path, streamk=True),
            "--budget-pct",
            "100,50",
            "--reduction-strategy",
            "tree",
            *_search(tmp_path),
        )
        == 0
    )
    assert len(bench.builds) == 1
    (name,) = bench.builds[0][0]
    assert name.endswith("_tree")
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    winner = summary["winners"][driver.problem_key(P)]
    assert winner["kernel"] == (name if fail_confirmation else name + "@budget50")
    assert winner["calls_ms"] == ([1.0, 1.0] if fail_confirmation else [0.5, 0.5])


@pytest.mark.parametrize(
    "status,ms,why",
    [
        (-3, 0.1, "unsupported"),
        (-1, 0.1, "status -1"),
        (0, 0.0, "latency"),
        (0, np.nan, "latency"),
    ],
)
def test_no_winner_on_invalid_launch_or_latency(status, ms, why, tmp_path, bench):
    bench.time = lambda *args: (status, ms)
    assert bench.main(_sweep(tmp_path), *_search(tmp_path)) == 1
    out = tmp_path / "run"
    assert json.loads((out / "winners.json").read_text()) == {}
    assert why in (out / "trials.jsonl").read_text()
    assert len(bench.launches) == 1


def test_plain_sweep_is_opt_in_and_verify_rejects_one_wrong_group(tmp_path, bench):
    def wrong(name, budget, ms, outputs):
        outputs[-1] *= -1  # finite and nonzero, but incorrect
        return 0, 0.1

    bench.time = wrong
    path = tmp_path / "results.csv"
    args = [_sweep(tmp_path), "--csv", path]
    assert bench.main(*args) == 0
    with path.open() as f:
        (row,) = csv.DictReader(f)
    assert not row["verified"]
    assert bench.main(*args, "--verify") == 1
    with path.open() as f:
        assert not list(csv.DictReader(f))


def test_incompatible_second_group_prevents_build(tmp_path, bench):
    # The native RCR kernel needs a vector-aligned K in *both* groups.
    bad = {"groups": [P["groups"][0], [7, 16, 7]]}
    assert bench.main(_sweep(tmp_path), *_search(tmp_path), problems=[bad]) == 1
    assert not bench.builds
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert driver.problem_key(bad) in summary["unresolved"]


@pytest.mark.parametrize("failure", ["timeout", "duplicate", "unverified"])
def test_bad_worker_reports_never_become_evidence(
    failure, tmp_path, bench, monkeypatch
):
    run = driver.subprocess.run

    def inject(argv, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        proc = run(argv, **kwargs)
        if failure == "duplicate":
            proc.stdout *= 2
        else:
            row = json.loads(proc.stdout)
            del row["verified"]
            proc.stdout = json.dumps(row)
        return proc

    monkeypatch.setattr(driver.subprocess, "run", inject)
    assert bench.main(_sweep(tmp_path), *_search(tmp_path)) == 1
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert not summary["winners"] and summary["budget"]["confirm_calls"] == 0
    assert sum(summary["counts"]["failed_by_status"].values()) == 1


@pytest.mark.parametrize(
    "bad",
    [
        None,
        np.ones((1, 2)),
        np.zeros((2, 2)),
        np.full((2, 2), np.nan),
        np.full((2, 2), np.inf),
    ],
)
def test_each_group_requires_an_exact_shape_and_finite_nonzero_output(bad):
    outputs = [np.ones((1, 1)), bad]
    with pytest.raises(ValueError, match="group 1"):
        worker._check_groups([(1, 1, 1), (2, 2, 1)], outputs, {}, False, 0.02)


def test_small_group_uses_its_own_reference_peak_and_no_missing_groups():
    groups = [(1, 1, 1), (1, 1, 1)]
    data = {"ref0": np.array([[1000]], np.float32), "ref1": np.ones((1, 1), np.float32)}
    got = [data["ref0"], np.array([[1.0199]])]
    assert worker._check_groups(groups, got, data, True, 0.02)["verified"]
    got[1][0, 0] = 1.0201
    check = worker._check_groups(groups, got, data, True, 0.02)
    assert not check["verified"] and check["worst_group"] == 1
    with pytest.raises(ValueError, match="expected 2 group outputs"):
        worker._check_groups(groups, got[:1], data, True, 0.02)


def test_reject_invalid_problems_and_incomplete_search_before_build(tmp_path, bench):
    sweep = _sweep(tmp_path)
    for problems in (
        [],
        [{"groups": []}],
        [{"groups": [[1, 2, 0]]}],
        [{"groups": [[True, 2, 3]]}],
    ):
        with pytest.raises(SystemExit, match="2"):
            bench.main(sweep, problems=problems)
    with pytest.raises(SystemExit, match="2"):
        bench.main(sweep, "--search-output-dir", tmp_path / "out")
    assert not bench.builds
