# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The re-timing driver (geko.optim.retime.driver)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

import geko.library as library
from geko.bench import log as bench_log
from geko.optim.retime import RETIME_COLUMNS, build, driver, retime_winners, timing
from tests.optim_retime.helpers import (
    BIAS_PROBLEM,
    DEFAULT_PAIR,
    FIXTURE,
    load_fixture,
    read_key,
    seed_library,
)

LOGIC_NAME = FIXTURE.name.replace(
    "retime_subtile_winner_1001", "gfx950_Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_UserArgs"
)


# Problem-type changes, expected scaleA and swizzled-A flag of the MX scale and swizzle layouts.
MODES = {
    "plain_1001": ({}, 1001, False),
    "plain_1020": ({"MXBlockFreeA": 32}, 1020, False),
    "swizzled_1001": ({"SwizzleTensorA": True}, 1001, True),
    "swizzled_1020": ({"MXBlockFreeA": 32, "SwizzleTensorA": True}, 1020, True),
}


def _place_logic(
    tmp_path: Path,
    problem_changes: dict | None = None,
    direct_store: bool = False,
    plain_launch: bool = False,
) -> tuple[Path, Path]:
    """Copy the real GA output into a completed-build layout, optionally with a direct-store or PlainLaunch winner."""
    optim_dir = tmp_path / "optimizations"
    optim_dir.mkdir()
    (optim_dir / "F8_TN_0.yaml").write_text("MatrixInstruction: [16, 16, 16, 1]\n")
    logic_dir = optim_dir / "build_F8_TN_0" / "3_LibraryLogic"
    lib = load_fixture()
    lib.problem.update(problem_changes or {})
    lib.solutions[0]["DirectStoreEpilogue"] = direct_store or plain_launch
    if plain_launch:
        lib.solutions[0]["PlainLaunch"] = True
    lib.dump(logic_dir, name=LOGIC_NAME)
    return optim_dir, logic_dir / LOGIC_NAME


def _default_factor(pair: tuple, direct_store: bool, bias: bool) -> float:
    return 0.95 if pair == ("DataParallel", 4) else 1.0


class _FakeBench:
    """hipblaslt-bench stand-in: DataParallel / XCC 4 is 5% faster, with small per-round jitter.

    ``factor(pair, direct_store, bias)`` scales the 100 us base time of a row;
    ``solution_factor(solution, pair, bias, beta)`` replaces it if given.
    """

    def __init__(
        self, crash_pair: tuple | None = None, factor=_default_factor, solution_factor=None
    ) -> None:
        self.factor = factor
        self.solution_factor = solution_factor
        self.calls: list[tuple[str, list[dict]]] = []
        self.icache_rotate: dict[str, int] = {}
        self.crash_pair = crash_pair
        self._seen: dict = {}

    @staticmethod
    def _logic(lib_dir: Path) -> library.Library:
        (path,) = (Path(lib_dir).parent / "logic").glob("*.yaml")
        return library.load_library(path)

    def _direct_store(self, lib_dir: Path) -> dict[int, bool]:
        return {
            s["SolutionIndex"]: bool(s.get("DirectStoreEpilogue"))
            for s in self._logic(lib_dir).solutions
        }

    def _solutions(self, lib_dir: Path) -> dict[int, dict]:
        return {s["SolutionIndex"]: s for s in self._logic(lib_dir).solutions}

    def _pairs(self, lib_dir: Path) -> dict[int, tuple]:
        lib = self._logic(lib_dir)
        return {
            s["SolutionIndex"]: (
                read_key(s, lib, "TileProcessingStrategy"),
                read_key(s, lib, "WorkGroupMappingXCC"),
            )
            for s in lib.solutions
        }

    def __call__(
        self,
        hipblaslt_path,
        bench_file,
        output_file,
        custom_lib_dir=None,
        devices=None,
        cache=False,
        icache_rotate=0,
    ):
        self.icache_rotate[Path(bench_file).name] = icache_rotate
        rows = yaml.safe_load(Path(bench_file).read_text())
        self.calls.append((Path(bench_file).name, rows))
        pairs, direct_store = self._pairs(custom_lib_dir), self._direct_store(custom_lib_dir)
        solutions = self._solutions(custom_lib_dir)
        if self.crash_pair and any(pairs[r["solution_index"]] == self.crash_pair for r in rows):
            raise ValueError("hipblaslt-bench failed to run")
        verify = "verify" in Path(bench_file).name
        out = []
        for row in rows:
            index = row["solution_index"]
            pair, bias = pairs[index], bool(row.get("bias_vector"))
            beta = float(row.get("beta", 0.0))
            key = (row["M"], row["N"], index, bias, beta)
            self._seen[key] = self._seen.get(key, 0) + 1
            if self.solution_factor:
                factor = self.solution_factor(solutions[index], pair, bias, beta)
            else:
                factor = self.factor(pair, direct_store[index], bias)
            us = 100.0 * factor * (1 + 0.002 * (self._seen[key] % 3))
            record = {
                "m": row["M"],
                "n": row["N"],
                "batch_count": row["batch_count"],
                "k": row["K"],
                "bias_vector": int(bias),
                "beta": beta,
                "hipblaslt-Gflops": 1e6 / us,
                "hipblaslt-GB/s": 1.0,
                "us": us,
                "solutionIdx": str(index),
                "solution": f"sol_{pair[0]}_{pair[1]}",
                "kernel": f"kern_{pair[0]}_{pair[1]}",
            }
            if verify:
                record.update(norm_error=0.001, atol="passed", rtol="passed")
            out.append(record)
        return pd.DataFrame(out)


@pytest.fixture
def fake_tcl(fake_policy, monkeypatch: pytest.MonkeyPatch) -> list:
    calls = []
    monkeypatch.setattr(build, "run_captured_command", lambda cmd: calls.append(cmd) or (0, "ok\n"))
    return calls


def _run(
    optim_dir: Path, bench: _FakeBench, monkeypatch: pytest.MonkeyPatch, **kwargs
) -> pd.DataFrame:
    monkeypatch.setattr(timing.bench, "run", bench)
    return retime_winners("/hip", optim_dir, devices=[0], **kwargs)


@pytest.mark.parametrize("mode", list(MODES))
def test_retime_winners_switches_to_the_faster_variant(
    mode: str, fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    changes, scale_a, swizzled = MODES[mode]
    optim_dir, logic = _place_logic(tmp_path, changes)
    bench = _FakeBench()
    report = _run(optim_dir, bench, monkeypatch, report_path=tmp_path / "retime.csv")

    by_name = {name: rows for name, rows in bench.calls}
    assert sorted(by_name) == [
        "retime_bench_r0.yaml",
        "retime_bench_r1.yaml",
        "retime_bench_r2.yaml",
        "retime_verify.yaml",
    ]
    timing = [row for name, rows in bench.calls if name != "retime_verify.yaml" for row in rows]
    verify = by_name["retime_verify.yaml"]
    assert len(timing) == 3 * 10 and len(verify) == 10
    for row in timing + verify:
        assert row["algo_method"] == 2 and "solution_index" in row
        assert row["scaleA"] == scale_a
        assert ("swizzle_a" in row) is swizzled
    assert all(bench.icache_rotate[name] == 16 for name in by_name if name != "retime_verify.yaml")
    for row in timing:
        assert row["rotating"] == 512 and not row.get("flush")
        assert all(key in row for key in bench_log.ADAPTIVE_ROW_KEYS)
    assert sorted({r["solution_index"] for r in timing[:10]}) == list(range(10))

    lib = library.load_library(logic)
    sol = lib.solutions[lib.sizes[0][1][0]]
    assert (
        read_key(sol, lib, "TileProcessingStrategy"),
        read_key(sol, lib, "WorkGroupMappingXCC"),
    ) == ("DataParallel", 4)
    assert "CustomKernel" not in sol

    assert list(report.columns) == list(RETIME_COLUMNS)
    assert len(report) == 10
    assert report["chosen"].sum() == 1 and report["ga_winner"].sum() == 1
    chosen = report[report["chosen"]].iloc[0]
    assert (chosen["strategy"], chosen["xcc"], chosen["decision"]) == (
        "DataParallel",
        4,
        "switched",
    )
    ga = report[report["ga_winner"]].iloc[0]
    assert (ga["strategy"], ga["xcc"]) == DEFAULT_PAIR
    assert set(report["status"]) == {"timed"}
    assert (report["error"] < 0.03).all()
    assert (tmp_path / "retime.csv").is_file()
    assert list(pd.read_csv(tmp_path / "retime.csv").columns) == list(RETIME_COLUMNS)
    assert len(list((optim_dir / "build_F8_TN_0" / "retime").glob("*/retime.csv"))) == 1
    assert len(report["rounds_us"].iloc[0].split(";")) == 3


def test_a_second_run_does_not_retime_again(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, logic = _place_logic(tmp_path)
    first_bench = _FakeBench()
    first = _run(optim_dir, first_bench, monkeypatch)
    written = logic.read_text()

    second_bench = _FakeBench()
    second = _run(optim_dir, second_bench, monkeypatch)
    assert second_bench.calls == []
    assert logic.read_text() == written
    pd.testing.assert_frame_equal(first, second)


def test_a_crashing_variant_is_recorded_and_the_rest_are_retimed(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, logic = _place_logic(tmp_path)
    report = _run(optim_dir, _FakeBench(crash_pair=("StreamK", 2)), monkeypatch)
    crashed = report[(report["strategy"] == "StreamK") & (report["xcc"] == 2)].iloc[0]
    assert crashed["status"] == "crashed"
    assert (report["status"] == "timed").sum() == 9
    chosen = report[report["chosen"]].iloc[0]
    assert (chosen["strategy"], chosen["xcc"]) == ("DataParallel", 4)


def test_a_variant_rejected_by_tensilelite_is_dropped(
    fake_policy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, _ = _place_logic(tmp_path)
    calls = []

    def _tcl(cmd):
        calls.append(cmd)
        if len(calls) > 1:
            return 0, "ok\n"
        (path,) = Path(cmd[-3]).glob("*.yaml")
        lib = library.load_library(path)
        victim = next(
            s
            for s in lib.solutions
            if s.get("WorkGroupMappingXCC") == 8 and s["TileProcessingStrategy"] == "StreamK"
        )
        return 1, f"reject: not buildable\nSolutionIndex: {victim['SolutionIndex']} (or x)\n"

    monkeypatch.setattr(build, "run_captured_command", _tcl)
    report = _run(optim_dir, _FakeBench(), monkeypatch)
    dropped = report[report["status"] == "dropped"]
    assert len(report) == 10 and len(dropped) == 1
    row = dropped.iloc[0]
    assert (row["strategy"], row["xcc"], row["reason"]) == (
        "StreamK",
        8,
        "rejected by TensileLite: not buildable",
    )


def test_a_build_failure_keeps_the_logic_and_records_an_error(
    fake_policy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, logic = _place_logic(tmp_path)
    original = logic.read_text()
    monkeypatch.setattr(build, "run_captured_command", lambda cmd: (1, "kaboom\n"))
    bench = _FakeBench()
    report = _run(optim_dir, bench, monkeypatch)
    assert logic.read_text() == original
    assert bench.calls == []
    assert list(report["status"]) == ["error"]
    assert "kaboom" in report["reason"].iloc[0]
    assert not list((optim_dir / "build_F8_TN_0" / "retime").glob("*/retime.csv"))


def test_a_hand_written_winner_is_skipped(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, logic = _place_logic(tmp_path)
    lib = library.load_library(logic)
    lib.solutions[0]["CustomKernel"] = {"name": "handwritten"}
    lib.dump(logic.parent, name=logic.name)
    original = logic.read_text()
    bench = _FakeBench()
    report = _run(optim_dir, bench, monkeypatch)
    assert bench.calls == [] and fake_tcl == []
    assert logic.read_text() == original
    assert list(report["status"]) == ["skipped"]
    assert report["reason"].iloc[0] == "not a generated subtile solution"
    assert report["m"].iloc[0] == 1152


def _bias_slower_factor(pair: tuple, direct_store: bool, bias: bool) -> float:
    """DataParallel / XCC 4 wins the plain launch, but every direct-store kernel is 3% slower with a bias."""
    if bias:
        return 1.03 if direct_store else 1.0
    return _default_factor(pair, direct_store, bias)


def test_a_direct_store_winner_is_timed_on_the_bias_launch(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, _ = _place_logic(tmp_path, BIAS_PROBLEM, direct_store=True)
    bench = _FakeBench()
    report = _run(optim_dir, bench, monkeypatch)

    by_name = {name: rows for name, rows in bench.calls}
    timing = by_name["retime_bench_r0.yaml"]
    plain = [row for row in timing if "bias_vector" not in row]
    bias = [row for row in timing if "bias_vector" in row]
    # Five DataParallel variants and the sibling; the StreamK variants are dropped.
    assert len(plain) == len(bias) == 6 and len(by_name["retime_verify.yaml"]) == 6
    for row in bias:
        assert row["bias_vector"] is True and row["scaleAlpha_vector"] is True
        assert row["bias_type"] == row["d_type"] == "bf16_r"
    assert not any("bias_vector" in row for row in by_name["retime_verify.yaml"])

    assert list(report.columns) == list(RETIME_COLUMNS)
    timed = report[report["status"] == "timed"]
    assert len(timed) == 6 and timed["us_bias"].notna().all()
    assert report["direct_store_sibling"].sum() == 1
    chosen = report[report["chosen"]].iloc[0]
    assert (chosen["strategy"], chosen["xcc"], chosen["direct_store_sibling"]) == (
        "DataParallel",
        4,
        False,
    )
    assert (chosen["decision"], chosen["decision_bias"]) == ("switched", "kept")


def test_a_direct_store_winner_slower_with_a_bias_gives_the_sibling(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, logic = _place_logic(tmp_path, BIAS_PROBLEM, direct_store=True)
    report = _run(optim_dir, _FakeBench(factor=_bias_slower_factor), monkeypatch)

    chosen = report[report["chosen"]].iloc[0]
    assert chosen["direct_store_sibling"] and (chosen["strategy"], chosen["xcc"]) == DEFAULT_PAIR
    assert (chosen["decision"], chosen["decision_bias"]) == (
        "switched_direct_store_off",
        "bias_slower",
    )
    lib = library.load_library(logic)
    written = lib.solutions[lib.sizes[0][1][0]]
    assert written["SolutionIndex"] == 1 and written["DirectStoreEpilogue"] is False
    assert (
        read_key(written, lib, "TileProcessingStrategy"),
        read_key(written, lib, "WorkGroupMappingXCC"),
    ) == DEFAULT_PAIR
    assert lib.solutions[0]["DirectStoreEpilogue"] is True


def test_a_direct_store_winner_without_a_bias_problem_is_judged_on_the_beta_launch(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, logic = _place_logic(tmp_path, direct_store=True)
    bench = _FakeBench(factor=_bias_slower_factor)
    report = _run(optim_dir, bench, monkeypatch)

    assert not any("bias_vector" in row for _, rows in bench.calls for row in rows)
    timing_rows = dict(bench.calls)["retime_bench_r0.yaml"]
    assert sorted(row["beta"] for row in timing_rows) == [0.0] * 6 + [1.0] * 6
    assert report["us_bias"].isna().all()
    assert report[report["status"] == "timed"]["us_beta"].notna().all()
    chosen = report[report["chosen"]].iloc[0]
    assert (chosen["strategy"], chosen["xcc"], chosen["decision_beta"]) == (
        "DataParallel",
        4,
        "kept",
    )
    assert pd.isna(chosen["decision_bias"])
    lib = library.load_library(logic)
    assert lib.solutions[lib.sizes[0][1][0]]["DirectStoreEpilogue"] is True


def test_a_non_plain_problem_without_a_bias_is_judged_on_the_plain_launch_alone(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, _ = _place_logic(tmp_path, {"UseScaleAlphaVec": 1}, direct_store=True)
    bench = _FakeBench()
    report = _run(optim_dir, bench, monkeypatch)
    assert not any(
        row.get("beta") or "bias_vector" in row for _, rows in bench.calls for row in rows
    )
    assert report["us_beta"].isna().all() and report["us_bias"].isna().all()
    chosen = report[report["chosen"]].iloc[0]
    assert pd.isna(chosen["decision_beta"]) and chosen["decision_bias"] == "kept"
    assert (chosen["strategy"], chosen["xcc"]) == ("DataParallel", 4)


def test_bias_rows_without_the_bias_vector_column_are_an_error(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, logic = _place_logic(tmp_path, BIAS_PROBLEM, direct_store=True)
    original = logic.read_text()
    bench = _FakeBench()

    def without_column(*args, **kwargs) -> pd.DataFrame:
        return bench(*args, **kwargs).drop(columns="bias_vector")

    report = _run(optim_dir, without_column, monkeypatch)
    assert logic.read_text() == original
    assert list(report["status"]) == ["error"]
    assert "bias_vector" in report["reason"].iloc[0]


def _seed_factor(plain_launch: float, plain_launch_off: float = 1.0, dse_only: float = 1.0):
    """A PlainLaunch kernel is scaled by ``plain_launch``, a direct-store-only one by ``dse_only``."""

    def factor(solution: dict, pair: tuple, bias: bool, beta: float) -> float:
        if solution.get("PlainLaunch"):
            return plain_launch
        return dse_only if solution.get("DirectStoreEpilogue") else plain_launch_off

    return factor


def _run_with_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bench: _FakeBench,
    problem_changes: dict | None = None,
) -> tuple[pd.DataFrame, Path]:
    optim_dir, logic = _place_logic(tmp_path, problem_changes)
    seed_dir = tmp_path / "seed"
    seed_library().dump(seed_dir, name="seed_lib.yaml")
    return _run(optim_dir, bench, monkeypatch, seed_logic=seed_dir), logic


def test_a_faster_seed_replaces_the_ga_winner(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bench = _FakeBench(solution_factor=_seed_factor(plain_launch=0.9))
    report, logic = _run_with_seed(tmp_path, monkeypatch, bench)

    # Ten GA variants and, of the seed group, five DataParallel variants and the two siblings.
    timing_rows = dict(bench.calls)["retime_bench_r0.yaml"]
    assert len(timing_rows) == 2 * (10 + 5 + 2)
    assert sum(row["beta"] == 1.0 for row in timing_rows) == 17
    assert len(report) == 10 + 10 + 2
    assert report["seed"].sum() == 12 and report["plain_launch_sibling"].sum() == 1
    assert report["direct_store_sibling"].sum() == 1 and report["ga_winner"].sum() == 1

    chosen = report[report["chosen"]].iloc[0]
    assert chosen["seed"] and not chosen["plain_launch_sibling"]
    assert not chosen["direct_store_sibling"]
    assert (chosen["decision"], chosen["decision_beta"], chosen["decision_plain_launch"]) == (
        "switched",
        "kept",
        "kept",
    )
    assert pd.isna(chosen["decision_bias"])
    assert report[report["status"] == "timed"]["us_beta"].notna().all()

    lib = library.load_library(logic)
    written = lib.solutions[lib.sizes[0][1][0]]
    assert len(lib.solutions) == 2 and written["SolutionIndex"] == 1
    assert written["PlainLaunch"] is True and written["DirectStoreEpilogue"] is True
    assert "PlainLaunch" not in lib.solutions[0]


def test_a_slower_plain_launch_gives_the_plain_launch_off_sibling_of_the_seed(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bench = _FakeBench(solution_factor=_seed_factor(plain_launch=0.95, dse_only=0.9))
    report, logic = _run_with_seed(tmp_path, monkeypatch, bench)

    chosen = report[report["chosen"]].iloc[0]
    assert chosen["seed"] and chosen["plain_launch_sibling"]
    assert (chosen["decision"], chosen["decision_plain_launch"]) == (
        "switched_plain_launch_off",
        "plain_launch_slower",
    )
    written = library.load_library(logic).solutions[-1]
    assert written["PlainLaunch"] is False and written["DirectStoreEpilogue"] is True


def test_a_beta_slower_seed_gives_the_direct_store_off_sibling(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def factor(solution: dict, pair: tuple, bias: bool, beta: float) -> float:
        if solution.get("DirectStoreEpilogue"):
            return 0.9 if not beta else 1.05
        return 1.0

    report, logic = _run_with_seed(tmp_path, monkeypatch, _FakeBench(solution_factor=factor))
    chosen = report[report["chosen"]].iloc[0]
    assert chosen["seed"] and chosen["direct_store_sibling"]
    assert (chosen["decision"], chosen["decision_beta"]) == (
        "switched_direct_store_off",
        "beta_slower",
    )
    assert pd.isna(chosen["decision_plain_launch"])
    written = library.load_library(logic).solutions[-1]
    assert written["DirectStoreEpilogue"] is False and written.get("PlainLaunch") is False


def test_a_seed_that_does_not_gain_keeps_the_ga_winner(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bench = _FakeBench(solution_factor=_seed_factor(plain_launch=1.0))
    report, logic = _run_with_seed(tmp_path, monkeypatch, bench)
    chosen = report[report["chosen"]].iloc[0]
    assert chosen["ga_winner"] and chosen["decision"] == "kept"
    assert len(library.load_library(logic).solutions) == 1


def test_a_run_without_seed_logic_adds_no_seed_rows(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, _ = _place_logic(tmp_path, {})
    report = _run(optim_dir, _FakeBench(), monkeypatch)
    assert len(report) == 10 and not report["seed"].any()
    assert not report["plain_launch_sibling"].any()


def test_seeds_with_a_bias_problem_give_an_error_row(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bench = _FakeBench()
    report, logic = _run_with_seed(tmp_path, monkeypatch, bench, BIAS_PROBLEM)
    assert list(report["status"]) == ["error"] and "plain problems" in report["reason"].iloc[0]
    assert bench.calls == [] and len(library.load_library(logic).solutions) == 1


def test_a_plain_launch_ga_winner_is_judged_against_its_siblings(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, _ = _place_logic(tmp_path, plain_launch=True)
    bench = _FakeBench(
        solution_factor=_seed_factor(plain_launch=0.9, plain_launch_off=1.0, dse_only=0.95)
    )
    report = _run(optim_dir, bench, monkeypatch)

    assert report["plain_launch_sibling"].sum() == 1 and report["direct_store_sibling"].sum() == 1
    assert not report["seed"].any()
    chosen = report[report["chosen"]].iloc[0]
    assert (chosen["strategy"], chosen["xcc"], chosen["decision"]) == ("DataParallel", 1, "kept")
    assert (chosen["decision_beta"], chosen["decision_plain_launch"]) == ("kept", "kept")
    assert chosen["ga_winner"]


def test_a_cached_result_warns_when_seeds_are_given(
    caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    build_dir = tmp_path / "build_x"
    work_dir = build_dir / "retime" / "lib"
    work_dir.mkdir(parents=True)
    pd.DataFrame(columns=RETIME_COLUMNS).to_csv(work_dir / "retime.csv", index=False)
    yaml_path = build_dir / "3_LibraryLogic" / "lib.yaml"
    with caplog.at_level("INFO", logger="GEKO"):
        driver._retime_file(driver._Context(Path("/hip"), 0, 0.03, 3, 1.02), build_dir, yaml_path)
    assert "without regard to the current seed" not in caplog.text
    ctx = driver._Context(Path("/hip"), 0, 0.03, 3, 1.02, [seed_library()])
    with caplog.at_level("INFO", logger="GEKO"):
        driver._retime_file(ctx, build_dir, yaml_path)
    assert "without regard to the current seed logic" in caplog.text
    assert "retime.csv" in caplog.text
