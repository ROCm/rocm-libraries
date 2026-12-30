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
from geko.optim.retime import RETIME_COLUMNS, build, retime_winners, timing
from tests.optim_retime.helpers import DEFAULT_PAIR, FIXTURE, load_fixture, read_key

LOGIC_NAME = FIXTURE.name.replace(
    "retime_subtile_winner_1001", "gfx950_Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_UserArgs"
)


def _place_logic(tmp_path: Path) -> tuple[Path, Path]:
    """Copy the real GA output into a completed-build layout."""
    optim_dir = tmp_path / "optimizations"
    optim_dir.mkdir()
    (optim_dir / "F8_TN_0.yaml").write_text("MatrixInstruction: [16, 16, 16, 1]\n")
    logic_dir = optim_dir / "build_F8_TN_0" / "3_LibraryLogic"
    lib = load_fixture()
    lib.dump(logic_dir, name=LOGIC_NAME)
    return optim_dir, logic_dir / LOGIC_NAME


class _FakeBench:
    """hipblaslt-bench stand-in: DataParallel / XCC 4 is 5% faster, with small per-round jitter."""

    def __init__(self, crash_pair: tuple | None = None) -> None:
        self.calls: list[tuple[str, list[dict]]] = []
        self.icache_rotate: dict[str, int] = {}
        self.crash_pair = crash_pair
        self._seen: dict = {}

    def _pairs(self, lib_dir: Path) -> dict[int, tuple]:
        (path,) = (Path(lib_dir).parent / "logic").glob("*.yaml")
        lib = library.load_library(path)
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
        pairs = self._pairs(custom_lib_dir)
        if self.crash_pair and any(pairs[r["solution_index"]] == self.crash_pair for r in rows):
            raise ValueError("hipblaslt-bench failed to run")
        verify = "verify" in Path(bench_file).name
        out = []
        for row in rows:
            index = row["solution_index"]
            pair = pairs[index]
            key = (row["M"], row["N"], index)
            self._seen[key] = self._seen.get(key, 0) + 1
            us = (
                100.0
                * (0.95 if pair == ("DataParallel", 4) else 1.0)
                * (1 + 0.002 * (self._seen[key] % 3))
            )
            record = {
                "m": row["M"],
                "n": row["N"],
                "batch_count": row["batch_count"],
                "k": row["K"],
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


def test_retime_winners_switches_to_the_faster_variant(
    fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, logic = _place_logic(tmp_path)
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
        assert row["scaleA"] == 1001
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
