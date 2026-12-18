# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The final strategy / XCC re-timing pass (geko.optim.retime)."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import yaml

import geko.library as library
from geko import pipeline
from geko.bench import log as bench_log
from geko.config_generator.constants import CONFIG_DEFAULTS_BY_ARCH, LIST_FORWARDED_KEYS
from geko.config_generator.load_input_config import apply_input_config_defaults
from geko.optim import retime
from geko.optim.retime import (
    RETIME_COLUMNS,
    RETIME_MIN_GAIN,
    RETIME_VARIANTS,
    Measurement,
    RetimeBuildError,
    Variant,
)
from geko.schemas import RunState
from tests.uid_codec import install_codec

FIXTURE = Path(__file__).parent / "test_data" / "retime_subtile_winner_1001.yaml"
DEFAULT_PAIR = ("DataParallel", 1)

# Keys the execution policy or the naming legitimately changes between variants.
POLICY_KEYS = {
    "AssignedDerivedParameters",
    "AssignedProblemIndependentDerivedParameters",
    "InternalSupportParams",
    "WorkAssignment",
    "PersistentXCCMapping",
    "_PersistentLoop",
    "DebugStreamK",
    "TileProcessingStrategy",
    "WorkGroupMappingXCC",
    "CustomKernel",
    "SolutionNameMin",
    "KernelNameMin",
    "SolutionUID",
}


def _load() -> library.Library:
    return library.load_library(FIXTURE)


def _fake_normalize(config: dict, explicit_keys=None, regenerate: bool = True) -> dict:
    """Mimic the selector recipe and the two legality rules the tests rely on."""
    out = dict(config)
    out["_PersistentLoop"] = out.get("TileProcessingStrategy") == "StreamK"
    if explicit_keys is None:
        return out
    if out.get("TileProcessingStrategy") == "DataParallel" and out.get("WorkAssignment", "StaticGrid") != "StaticGrid":
        raise ValueError("DataParallel supports WorkAssignment=StaticGrid only")
    if out.get("WorkGroupMappingXCC") == -1 and out.get("PersistentXCCMapping", 0) != 0:
        raise ValueError("Cannot use auto WGMXCC with SKXCC.")
    return out


@pytest.fixture
def fake_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retime, "_policy_tools", lambda: (_fake_normalize, ValueError))


def _pairs(variants: list[Variant]) -> list[tuple]:
    return [(v.strategy, v.xcc) for v in variants]


# ---------------------------------------------------------------------------
# make_variants / is_retimable
# ---------------------------------------------------------------------------


def _check_variants(solution: dict, variants: list[Variant]) -> None:
    assert _pairs(variants) == list(RETIME_VARIANTS)
    assert [v.baseline for v in variants] == [pair == DEFAULT_PAIR for pair in RETIME_VARIANTS]
    for variant in variants:
        if variant.baseline:
            assert variant.state == solution
            assert "CustomKernel" in variant.state
            continue
        if variant.state is None:
            continue
        state = variant.state
        for key in ("CustomKernel", "SolutionNameMin", "KernelNameMin", "SolutionUID"):
            assert key not in state
        assert state["TileProcessingStrategy"] == variant.strategy
        assert state["WorkGroupMappingXCC"] == variant.xcc
        differing = {k for k in set(state) | set(solution) if state.get(k, "<absent>") != solution.get(k, "<absent>")}
        unexpected = {k for k in differing - POLICY_KEYS if not k.startswith("StreamK")}
        assert not unexpected


def test_variants_with_a_fake_policy(fake_policy) -> None:
    lib = _load()
    solution = copy.deepcopy(lib.solutions[0])
    before = copy.deepcopy(solution)
    variants = retime.make_variants(solution, lib.default_solution)
    assert solution == before
    _check_variants(solution, variants)
    assert all(v.state is not None for v in variants)


def test_variants_with_the_real_policy(tensilelite_sys_path) -> None:
    lib = _load()
    solution = copy.deepcopy(lib.solutions[0])
    variants = retime.make_variants(solution, lib.default_solution)
    _check_variants(solution, variants)
    assert all(v.state is not None for v in variants)
    assert solution == lib.solutions[0]


def test_illegal_pairs_are_dropped_with_a_reason(fake_policy) -> None:
    lib = _load()
    solution = copy.deepcopy(lib.solutions[0])
    solution["WorkAssignment"] = "Hybrid"
    variants = retime.make_variants(solution, lib.default_solution)
    dropped = {(v.strategy, v.xcc) for v in variants if v.state is None}
    assert dropped == {("DataParallel", x) for x in (-1, 2, 4, 8)}
    assert all("StaticGrid" in v.reason and v.reason.startswith("rejected by TensileLite") for v in variants if v.state is None)
    assert [v for v in variants if v.baseline][0].state is not None


def test_illegal_pairs_are_dropped_by_the_real_policy(tensilelite_sys_path) -> None:
    lib = _load()
    streamk = next(v for v in retime.make_variants(lib.solutions[0], lib.default_solution) if v.strategy == "StreamK" and v.xcc == 1)
    winner = copy.deepcopy(streamk.state)
    winner["WorkAssignment"] = "Hybrid"
    variants = retime.make_variants(winner, lib.default_solution)
    assert [v.baseline for v in variants] == [pair == ("StreamK", 1) for pair in RETIME_VARIANTS]
    dropped = [v for v in variants if v.state is None]
    assert {v.strategy for v in dropped} == {"DataParallel"}
    assert dropped and all("StaticGrid" in v.reason for v in dropped)


def test_a_baseline_outside_the_table_is_appended(fake_policy) -> None:
    lib = _load()
    solution = copy.deepcopy(lib.solutions[0])
    solution["WorkGroupMappingXCC"] = 16
    variants = retime.make_variants(solution, lib.default_solution)
    assert len(variants) == len(RETIME_VARIANTS) + 1
    assert _pairs(variants)[-1] == ("DataParallel", 16)
    assert [v.baseline for v in variants] == [False] * len(RETIME_VARIANTS) + [True]
    assert variants[-1].state == solution


def test_is_retimable() -> None:
    solution = _load().solutions[0]
    assert retime.is_retimable(solution)
    handwritten = {**solution, "CustomKernel": {"name": "k"}}
    assert not retime.is_retimable(handwritten)
    assert not retime.is_retimable({**solution, "CustomKernelName": "k"})
    assert not retime.is_retimable({**solution, "UseSubtileImpl": False})


# ---------------------------------------------------------------------------
# choose_variant
# ---------------------------------------------------------------------------


def _measurements(us: dict[tuple, float | None], baseline_status: str = "timed") -> list[Measurement]:
    """One measurement per RETIME_VARIANTS entry; None means the variant has no usable timing."""
    out = []
    for pair in RETIME_VARIANTS:
        variant = Variant(*pair, state={}, baseline=pair == DEFAULT_PAIR)
        value = us.get(pair)
        status = "no_solution" if value is None else "timed"
        if variant.baseline and baseline_status != "timed":
            status = baseline_status
        out.append(Measurement(variant, status, us=value))
    return out


def _pick(us: dict[tuple, float | None], **kwargs) -> tuple[tuple, str]:
    chosen, decision = retime.choose_variant(_measurements(us, **kwargs), RETIME_MIN_GAIN)
    return (chosen.variant.strategy, chosen.variant.xcc), decision


def test_the_gain_threshold_is_inclusive() -> None:
    assert _pick({DEFAULT_PAIR: 102.0, ("DataParallel", 4): 100.0}) == (("DataParallel", 4), "switched")
    assert _pick({DEFAULT_PAIR: 101.9, ("DataParallel", 4): 100.0}) == (DEFAULT_PAIR, "kept")


def test_the_fastest_qualifying_variant_wins() -> None:
    us = {DEFAULT_PAIR: 100.0, ("DataParallel", 2): 96.0, ("StreamK", 4): 90.0, ("DataParallel", 8): 99.9}
    assert _pick(us) == (("StreamK", 4), "switched")


def test_ties_go_to_the_baseline_then_to_the_earlier_entry() -> None:
    assert _pick({DEFAULT_PAIR: 100.0, ("DataParallel", 4): 100.0}) == (DEFAULT_PAIR, "kept")
    chosen = retime.choose_variant(_measurements({DEFAULT_PAIR: 100.0, ("DataParallel", 4): 100.0}), 1.0)[0]
    assert chosen.variant.baseline
    assert _pick({DEFAULT_PAIR: 100.0, ("StreamK", 2): 90.0, ("DataParallel", 8): 90.0}) == (("StreamK", 2), "switched")


@pytest.mark.parametrize("status", ["failed_validation", "crashed", "no_solution"])
def test_an_unusable_baseline_gives_the_fastest_valid_variant(status: str) -> None:
    us = {DEFAULT_PAIR: 100.0, ("StreamK", 1): 120.0, ("DataParallel", 2): 110.0}
    assert _pick(us, baseline_status=status) == (("DataParallel", 2), "switched_baseline_unusable")


def test_nothing_usable_keeps_the_ga_winner() -> None:
    assert _pick({}, baseline_status="crashed") == (DEFAULT_PAIR, "kept_nothing_usable")


def test_variants_that_did_not_time_and_validate_are_never_chosen() -> None:
    measurements = _measurements({DEFAULT_PAIR: 100.0, ("StreamK", 1): 50.0, ("DataParallel", 2): 60.0})
    by_pair = {(m.variant.strategy, m.variant.xcc): m for m in measurements}
    by_pair[("StreamK", 1)].status = "failed_validation"
    by_pair[("DataParallel", 2)].status = "crashed"
    assert retime.choose_variant(measurements, RETIME_MIN_GAIN)[1] == "kept"


# ---------------------------------------------------------------------------
# parse_tcl_rejection / build_variant_library
# ---------------------------------------------------------------------------

TCL_OUTPUT = (
    "Generating kernels\n"
    "reject: Cannot use auto WGMXCC with SKXCC.\n"
    '    \x1b[31mreject\x1b[0m\x1b[1;31m(state, printRejectionReason, "Cannot use auto WGMXCC with SKXCC.")\x1b[0m\n'
    "\x1b[1;35mException\x1b[0m: \x1b[35m!! Warning: Any rejection of a LibraryLogic is not expected, please check."
    "         SolutionIndex: 2 (or SolutionName/ProblemType: Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_UserArgs)\x1b[0m\n"
)


def test_parse_tcl_rejection() -> None:
    assert retime.parse_tcl_rejection(TCL_OUTPUT) == (2, "Cannot use auto WGMXCC with SKXCC.")


def test_parse_tcl_rejection_without_an_index() -> None:
    assert retime.parse_tcl_rejection("boom\n") == (None, "unknown")
    assert retime.parse_tcl_rejection("reject: nope\n") == (None, "nope")


def _groups(lib: library.Library) -> dict[int, list[Variant]]:
    return {0: retime.make_variants(lib.solutions[0], lib.default_solution)}


def _written_indices(work_dir: Path) -> list[int]:
    (path,) = (work_dir / "logic").glob("*.yaml")
    return [s["SolutionIndex"] for s in yaml.safe_load(path.read_text())["Solutions"]]


def test_build_variant_library_drops_a_rejected_variant_and_retries(
    fake_policy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lib = _load()
    groups = _groups(lib)
    variants = groups[0]
    calls = []

    def _tcl(cmd):
        calls.append(len(_written_indices(tmp_path)))
        if len(calls) == 1:
            victim = next(v for v in variants if (v.strategy, v.xcc) == ("StreamK", 2))
            return 1, f"reject: no good\nSolutionIndex: {victim.index} (or x)\n"
        return 0, "ok\n"

    monkeypatch.setattr(retime, "run_captured_command", _tcl)
    out = retime.build_variant_library("/hip", lambda: retime._aux_library(lib, groups), variants, tmp_path)

    assert out == tmp_path / "lib"
    assert calls == [10, 9]
    assert _written_indices(tmp_path) == list(range(9))
    rejected = next(v for v in variants if (v.strategy, v.xcc) == ("StreamK", 2))
    assert rejected.state is None and rejected.reason == "rejected by TensileLite: no good"
    assert (tmp_path / "tcl.log").read_text() == "ok\n"


def test_build_variant_library_raises_on_an_unparsable_failure(
    fake_policy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lib = _load()
    groups = _groups(lib)
    monkeypatch.setattr(retime, "run_captured_command", lambda cmd: (1, "segfault\n"))
    with pytest.raises(RetimeBuildError, match="segfault"):
        retime.build_variant_library("/hip", lambda: retime._aux_library(lib, groups), groups[0], tmp_path)


def test_build_variant_library_raises_when_the_baseline_is_rejected(
    fake_policy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lib = _load()
    groups = _groups(lib)
    baseline = next(v for v in groups[0] if v.baseline)

    def _tcl(cmd):
        return 1, f"reject: bad\nSolutionIndex: {baseline.index}\n"

    monkeypatch.setattr(retime, "run_captured_command", _tcl)
    with pytest.raises(RetimeBuildError):
        retime.build_variant_library("/hip", lambda: retime._aux_library(lib, groups), groups[0], tmp_path)


def test_aux_library_puts_the_baseline_first_and_trims_the_dims(fake_policy) -> None:
    lib = _load()
    groups = _groups(lib)
    aux = retime._aux_library(lib, groups)
    assert [s["SolutionIndex"] for s in aux.solutions] == list(range(10))
    assert aux.solutions[0] == groups[0][6].state | {"SolutionIndex": 0}
    assert groups[0][6].index == 0
    assert aux.sizes == [[[1152, 64, 1, 5120], [0, 91651.2]]]
    assert len(lib.solutions) == 1 and len(lib.sizes[0][0]) == 8


# ---------------------------------------------------------------------------
# apply_choice
# ---------------------------------------------------------------------------


def _variant_measurement(pair: tuple, lib: library.Library | None = None) -> Measurement:
    lib = lib or _load()
    variants = retime.make_variants(lib.solutions[0], lib.default_solution)
    variant = next(v for v in variants if (v.strategy, v.xcc) == pair)
    return Measurement(
        variant, "timed", us=90.0, gflops=123456.0, solution_name=f"SOL_{pair[0]}_{pair[1]}", kernel_name="KERN"
    )


def _read(sol: dict, lib: library.Library, key: str):
    return sol.get(key, lib.default_solution[key])


def test_apply_choice_appends_the_chosen_solution(fake_policy, tmp_path: Path) -> None:
    lib = _load()
    chosen = _variant_measurement(("DataParallel", 4), lib)
    assert retime.apply_choice(lib, 0, chosen, 0)

    assert len(lib.solutions) == 2
    index = lib.sizes[0][1][0]
    sol = lib.solutions[index]
    assert index == sol["SolutionIndex"] == 1
    assert sol["WorkGroupMappingXCC"] == 4 and sol["TileProcessingStrategy"] == "DataParallel"
    assert lib.sizes[0][1][1] == 123456.0
    assert (sol["SolutionNameMin"], sol["KernelNameMin"]) == ("SOL_DataParallel_4", "KERN")
    assert "CustomKernel" not in sol and "SolutionUID" not in sol
    assert sol["AssignedDerivedParameters"] is False
    assert sol["AssignedProblemIndependentDerivedParameters"] is False
    assert lib.sizes[0][0] == [1152, 64, 1, 5120, 1152, 1152, 5120, 5120]

    lib.dump(tmp_path, name="x.yaml")
    reloaded = library.load_library(tmp_path / "x.yaml")
    sol = reloaded.solutions[reloaded.sizes[0][1][0]]
    assert (_read(sol, reloaded, "TileProcessingStrategy"), _read(sol, reloaded, "WorkGroupMappingXCC")) == (
        "DataParallel",
        4,
    )


def test_apply_choice_omits_the_default_xcc(fake_policy) -> None:
    lib = _load()
    chosen = _variant_measurement(("StreamK", 1), lib)
    retime.apply_choice(lib, 0, chosen, 0)
    sol = lib.solutions[lib.sizes[0][1][0]]
    assert "WorkGroupMappingXCC" not in sol
    assert _read(sol, lib, "WorkGroupMappingXCC") == 1
    assert sol["TileProcessingStrategy"] == "StreamK"


def test_apply_choice_keeps_an_auto_xcc(fake_policy) -> None:
    lib = _load()
    retime.apply_choice(lib, 0, _variant_measurement(("StreamK", -1), lib), 0)
    sol = lib.solutions[lib.sizes[0][1][0]]
    assert (sol["TileProcessingStrategy"], sol["WorkGroupMappingXCC"]) == ("StreamK", -1)


def test_default_valued_keys_the_winner_omitted_are_dropped() -> None:
    default = {"TileProcessingStrategy": "None", "WorkGroupMappingXCC": 1, "X": 5, "Y": 6}
    state = {"TileProcessingStrategy": "None", "WorkGroupMappingXCC": 1, "X": 5, "Y": 7, "Z": 1}
    assert retime._default_dropped(state, {"X": 4}, default) == {"X": 5, "Y": 7, "Z": 1}


def test_a_kept_baseline_leaves_the_library_unchanged(fake_policy) -> None:
    lib = _load()
    before = copy.deepcopy(lib.data)
    assert not retime.apply_choice(lib, 0, _variant_measurement(DEFAULT_PAIR, lib), 0)
    assert lib.data == before


def test_sizes_sharing_a_winner_and_a_choice_share_one_solution(fake_policy) -> None:
    lib = _load()
    lib.sizes.append([[2304, 64, 1, 5120], [0, 1.0]])
    chosen = _variant_measurement(("DataParallel", 4), lib)
    appended: dict = {}
    assert retime.apply_choice(lib, 0, chosen, 0, appended)
    assert retime.apply_choice(lib, 1, chosen, 0, appended)
    assert len(lib.solutions) == 2
    assert lib.sizes[0][1][0] == lib.sizes[1][1][0] == 1


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

MODES = {
    "plain_1001": ({}, 1001, False),
    "plain_1020": ({"MXBlockFreeA": 32}, 1020, False),
    "swizzled_1001": ({"SwizzleTensorA": True}, 1001, True),
    "swizzled_1020": ({"MXBlockFreeA": 32, "SwizzleTensorA": True}, 1020, True),
}
LOGIC_NAME = FIXTURE.name.replace("retime_subtile_winner_1001", "gfx950_Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_UserArgs")
_SIZE = (1152, 64, 1, 5120)


def _place_logic(tmp_path: Path, problem_changes: dict) -> tuple[Path, Path]:
    """Copy the real GA output into a completed-build layout.

    The solution-level logic is the same for the four MX / swizzle modes, so the other modes are
    derived by changing the library's ProblemType.
    """
    optim_dir = tmp_path / "optimizations"
    optim_dir.mkdir()
    (optim_dir / "F8_TN_0.yaml").write_text("MatrixInstruction: [16, 16, 16, 1]\n")
    logic_dir = optim_dir / "build_F8_TN_0" / "3_LibraryLogic"
    lib = _load()
    lib.problem.update(problem_changes)
    lib.dump(logic_dir, name=LOGIC_NAME)
    return optim_dir, logic_dir / LOGIC_NAME


class _FakeBench:
    """hipblaslt-bench stand-in: DataParallel / XCC 4 is 5% faster, with small per-round jitter."""

    def __init__(self, crash_pair: tuple | None = None) -> None:
        self.calls: list[tuple[str, list[dict]]] = []
        self.crash_pair = crash_pair
        self._seen: dict = {}

    def _pairs(self, lib_dir: Path) -> dict[int, tuple]:
        (path,) = (Path(lib_dir).parent / "logic").glob("*.yaml")
        lib = library.load_library(path)
        return {
            s["SolutionIndex"]: (_read(s, lib, "TileProcessingStrategy"), _read(s, lib, "WorkGroupMappingXCC"))
            for s in lib.solutions
        }

    def __call__(self, hipblaslt_path, bench_file, output_file, custom_lib_dir=None, devices=None, cache=False):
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
            us = 100.0 * (0.95 if pair == ("DataParallel", 4) else 1.0) * (1 + 0.002 * (self._seen[key] % 3))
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
    monkeypatch.setattr(retime, "run_captured_command", lambda cmd: calls.append(cmd) or (0, "ok\n"))
    return calls


def _run(optim_dir: Path, bench: _FakeBench, monkeypatch: pytest.MonkeyPatch, **kwargs) -> pd.DataFrame:
    monkeypatch.setattr(retime.bench, "run", bench)
    return retime.retime_winners("/hip", optim_dir, devices=[0], **kwargs)


@pytest.mark.parametrize("mode", list(MODES))
def test_retime_winners_switches_to_the_faster_variant(
    mode: str, fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    changes, scale_a, swizzled = MODES[mode]
    optim_dir, logic = _place_logic(tmp_path, changes)
    bench = _FakeBench()
    report = _run(optim_dir, bench, monkeypatch, report_path=tmp_path / "retime.csv")

    by_name = {name: rows for name, rows in bench.calls}
    assert sorted(by_name) == ["retime_bench_r0.yaml", "retime_bench_r1.yaml", "retime_bench_r2.yaml", "retime_verify.yaml"]
    timing = [row for name, rows in bench.calls if name != "retime_verify.yaml" for row in rows]
    verify = by_name["retime_verify.yaml"]
    assert len(timing) == 3 * 10 and len(verify) == 10
    for row in timing + verify:
        assert row["algo_method"] == 2 and "solution_index" in row
        assert row["scaleA"] == scale_a
        assert ("swizzle_a" in row) is swizzled
    for row in timing:
        assert row["rotating"] == 512 and row["flush"]
        assert all(key in row for key in bench_log.ADAPTIVE_ROW_KEYS)
    assert sorted({r["solution_index"] for r in timing[:10]}) == list(range(10))

    lib = library.load_library(logic)
    sol = lib.solutions[lib.sizes[0][1][0]]
    assert (_read(sol, lib, "TileProcessingStrategy"), _read(sol, lib, "WorkGroupMappingXCC")) == ("DataParallel", 4)
    assert "CustomKernel" not in sol

    assert list(report.columns) == list(RETIME_COLUMNS)
    assert len(report) == 10
    assert report["chosen"].sum() == 1 and report["ga_winner"].sum() == 1
    chosen = report[report["chosen"]].iloc[0]
    assert (chosen["strategy"], chosen["xcc"], chosen["decision"]) == ("DataParallel", 4, "switched")
    ga = report[report["ga_winner"]].iloc[0]
    assert (ga["strategy"], ga["xcc"]) == DEFAULT_PAIR
    assert set(report["status"]) == {"timed"}
    assert (report["error"] < 0.03).all()
    assert (tmp_path / "retime.csv").is_file()
    assert list(pd.read_csv(tmp_path / "retime.csv").columns) == list(RETIME_COLUMNS)
    assert len(list((optim_dir / "build_F8_TN_0" / "retime").glob("*/retime.csv"))) == 1
    assert len(report["rounds_us"].iloc[0].split(";")) == 3


def test_a_second_run_does_not_retime_again(fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    optim_dir, logic = _place_logic(tmp_path, {})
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
    optim_dir, logic = _place_logic(tmp_path, {})
    report = _run(optim_dir, _FakeBench(crash_pair=("StreamK", 2)), monkeypatch)
    crashed = report[(report["strategy"] == "StreamK") & (report["xcc"] == 2)].iloc[0]
    assert crashed["status"] == "crashed"
    assert (report["status"] == "timed").sum() == 9
    chosen = report[report["chosen"]].iloc[0]
    assert (chosen["strategy"], chosen["xcc"]) == ("DataParallel", 4)


def test_a_variant_rejected_by_tensilelite_is_dropped(
    fake_policy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, _ = _place_logic(tmp_path, {})
    calls = []

    def _tcl(cmd):
        calls.append(cmd)
        if len(calls) > 1:
            return 0, "ok\n"
        (path,) = Path(cmd[-3]).glob("*.yaml")
        lib = library.load_library(path)
        victim = next(s for s in lib.solutions if s.get("WorkGroupMappingXCC") == 8 and s["TileProcessingStrategy"] == "StreamK")
        return 1, f"reject: not buildable\nSolutionIndex: {victim['SolutionIndex']} (or x)\n"

    monkeypatch.setattr(retime, "run_captured_command", _tcl)
    report = _run(optim_dir, _FakeBench(), monkeypatch)
    dropped = report[report["status"] == "dropped"]
    assert len(report) == 10 and len(dropped) == 1
    row = dropped.iloc[0]
    assert (row["strategy"], row["xcc"], row["reason"]) == ("StreamK", 8, "rejected by TensileLite: not buildable")


def test_a_build_failure_keeps_the_logic_and_records_an_error(
    fake_policy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    optim_dir, logic = _place_logic(tmp_path, {})
    original = logic.read_text()
    monkeypatch.setattr(retime, "run_captured_command", lambda cmd: (1, "kaboom\n"))
    bench = _FakeBench()
    report = _run(optim_dir, bench, monkeypatch)
    assert logic.read_text() == original
    assert bench.calls == []
    assert list(report["status"]) == ["error"]
    assert "kaboom" in report["reason"].iloc[0]
    assert not list((optim_dir / "build_F8_TN_0" / "retime").glob("*/retime.csv"))


def test_a_hand_written_winner_is_skipped(fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    optim_dir, logic = _place_logic(tmp_path, {})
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


def test_min_gain_and_rounds_are_resolved_at_call_time(fake_tcl, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    optim_dir, logic = _place_logic(tmp_path, {})
    monkeypatch.setattr(retime, "RETIME_MIN_GAIN", 2.0)
    monkeypatch.setattr(retime, "RETIME_ROUNDS", 1)
    bench = _FakeBench()
    report = _run(optim_dir, bench, monkeypatch)
    assert [name for name, _ in bench.calls] == ["retime_bench_r0.yaml", "retime_verify.yaml"]
    assert report["decision"].dropna().tolist() == ["kept"]
    assert report[report["chosen"]].iloc[0]["ga_winner"]


# ---------------------------------------------------------------------------
# Pipeline and config
# ---------------------------------------------------------------------------


def _configure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: dict) -> RunState:
    hip = tmp_path / "hip"
    hip.mkdir()
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")
    monkeypatch.setattr(pipeline.bench.log, "summarize", lambda *_a, **_k: (pd.DataFrame(), pd.DataFrame([{"M": 16}])))
    monkeypatch.setattr(pipeline, "gemm_configs_from_gemm_dataframe", lambda _df: [MagicMock()])
    monkeypatch.setattr(pipeline.optim, "configure", lambda *_a, **_k: config)
    pipeline.run_configure(str(hip), str(workload), devices=[0], workdir=str(tmp_path / "w"))
    return RunState.load(tmp_path / "w" / "run_state.json")


@pytest.mark.parametrize(
    "config, expected",
    [
        ({"search_space": "subtile", "FINAL_RETIME": True}, True),
        ({"search_space": "subtile"}, True),
        ({"search_space": "subtile", "FINAL_RETIME": False}, False),
        ({"search_space": "generic", "FINAL_RETIME": True}, False),
        ({}, False),
    ],
)
def test_run_configure_stores_retime_in_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: dict, expected: bool
) -> None:
    assert _configure(monkeypatch, tmp_path, config).retime is expected


def test_run_state_without_retime_loads_as_false(tmp_path: Path) -> None:
    path = tmp_path / "run_state.json"
    path.write_text('{"input_sha256": "x", "input_path": "p", "created_at": "t", "last_modified": "t", "configured": true}')
    assert RunState.load(path).retime is False


def _optimize(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, retime_on: bool) -> tuple[MagicMock, list]:
    hip = tmp_path / "hip"
    hip.mkdir()
    workdir = tmp_path / "w"
    (workdir / "optimizations").mkdir(parents=True)
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")
    state = RunState.create(workload)
    state.configured = True
    state.retime = retime_on
    state.dump(workdir / "run_state.json")

    order: list[str] = []
    retimer = MagicMock(side_effect=lambda *_a, **_k: order.append("retime"))
    monkeypatch.setattr(pipeline.optim.utils, "check_progress", MagicMock(side_effect=[(1, 1, 0), (1, 1, 0)]))
    monkeypatch.setattr(pipeline.optim, "run", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline.optim, "retime_winners", retimer)
    monkeypatch.setattr(pipeline.optim, "process_duplicates", lambda *_a, **_k: order.append("duplicates"))

    class _FakeLibs(list):
        def dump(self, out_dir):
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "lib.yaml").write_text("x\n")

    monkeypatch.setattr(pipeline.library, "merge_solutions", lambda *_a, **_k: _FakeLibs())
    monkeypatch.setattr(
        pipeline.optim,
        "analyze",
        lambda *_a, **_k: (pd.DataFrame([{"d": 1}]), pd.DataFrame([{"d": 1, "winner": "reference", "lib": "lib.yaml"}])),
    )
    monkeypatch.setattr(pipeline.library, "from_dataframe", lambda *_a, **_k: _FakeLibs())
    monkeypatch.setattr(pipeline.library, "from_full_dataframe", lambda *_a, **_k: _FakeLibs())
    install_codec(monkeypatch)
    pipeline.run_optimize(str(hip), workdir=str(workdir), devices=[0], err_thr=0.07)
    return retimer, order


def test_run_optimize_retimes_before_processing_duplicates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    retimer, order = _optimize(monkeypatch, tmp_path, True)
    assert order == ["retime", "duplicates"]
    retimer.assert_called_once()
    kwargs = retimer.call_args.kwargs
    assert kwargs["err_thr"] == 0.07
    assert kwargs["report_path"] == tmp_path / "w" / "retime.csv"


def test_run_optimize_skips_the_retime_when_the_state_is_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    retimer, order = _optimize(monkeypatch, tmp_path, False)
    assert order == ["duplicates"]
    retimer.assert_not_called()


def test_final_retime_is_a_forwarded_boolean_key() -> None:
    assert "FINAL_RETIME" in LIST_FORWARDED_KEYS
    config = {"ARCH": "gfx950"}
    apply_input_config_defaults(config)
    assert config["FINAL_RETIME"] is True
    assert CONFIG_DEFAULTS_BY_ARCH["gfx950"]["FINAL_RETIME"] is True


def test_final_retime_rejects_a_non_boolean() -> None:
    with pytest.raises(ValueError, match="FINAL_RETIME"):
        apply_input_config_defaults({"ARCH": "gfx950", "FINAL_RETIME": "yes"})


# ---------------------------------------------------------------------------
# DirectStoreEpilogue winners
# ---------------------------------------------------------------------------

DSE_REASON = "rejected by TensileLite: DirectStoreEpilogue needs TileProcessingStrategy None or DataParallel"


def _direct_store_solution(lib: library.Library) -> dict:
    solution = copy.deepcopy(lib.solutions[0])
    solution["DirectStoreEpilogue"] = True
    return solution


def _check_direct_store_variants(solution: dict, variants: list[Variant]) -> None:
    assert _pairs(variants) == list(RETIME_VARIANTS)
    streamk = [v for v in variants if v.strategy == "StreamK"]
    assert streamk
    for variant in streamk:
        assert variant.state is None and variant.baseline is False
        assert variant.reason == DSE_REASON
    for variant in variants:
        if variant.strategy == "StreamK":
            continue
        assert variant.state is not None and variant.reason == ""
        assert variant.state["DirectStoreEpilogue"] is True
    baseline = next(v for v in variants if v.baseline)
    assert (baseline.strategy, baseline.xcc) == DEFAULT_PAIR
    assert baseline.state == solution


def test_streamk_variants_of_a_direct_store_winner_are_dropped_with_a_fake_policy(fake_policy) -> None:
    lib = _load()
    solution = _direct_store_solution(lib)
    before = copy.deepcopy(solution)
    _check_direct_store_variants(solution, retime.make_variants(solution, lib.default_solution))
    assert solution == before


def test_streamk_variants_of_a_direct_store_winner_are_dropped_with_the_real_policy(tensilelite_sys_path) -> None:
    lib = _load()
    solution = _direct_store_solution(lib)
    _check_direct_store_variants(solution, retime.make_variants(solution, lib.default_solution))


def test_a_winner_without_direct_store_keeps_its_streamk_variants(fake_policy) -> None:
    lib = _load()
    variants = retime.make_variants(lib.solutions[0], lib.default_solution)
    assert all(v.state is not None for v in variants)


def test_a_switched_direct_store_winner_keeps_the_parameter(fake_policy) -> None:
    lib = _load()
    lib.solutions[0] = _direct_store_solution(lib)
    chosen = _variant_measurement(("DataParallel", 2), lib)
    assert retime.apply_choice(lib, 0, chosen, 0)
    written = lib.solutions[lib.sizes[0][1][0]]
    assert written["DirectStoreEpilogue"] is True
    assert (written["TileProcessingStrategy"], written["WorkGroupMappingXCC"]) == ("DataParallel", 2)
    assert lib.solutions[0]["DirectStoreEpilogue"] is True


def test_a_direct_store_winner_is_still_retimable() -> None:
    assert retime.is_retimable(_direct_store_solution(_load()))


# ---------------------------------------------------------------------------
# DirectToVgprA winners
# ---------------------------------------------------------------------------


def _direct_to_vgpr_a_solution(lib: library.Library) -> dict:
    solution = copy.deepcopy(lib.solutions[0])
    solution["DirectToVgprA"] = True
    return solution


def test_every_variant_of_a_direct_to_vgpr_a_winner_keeps_the_parameter(fake_policy) -> None:
    lib = _load()
    solution = _direct_to_vgpr_a_solution(lib)
    before = copy.deepcopy(solution)
    variants = retime.make_variants(solution, lib.default_solution)
    assert _pairs(variants) == list(RETIME_VARIANTS)
    # TensileLite, not the re-time pass, decides which strategies a direct-to-VGPR A kernel accepts.
    assert all(v.state is not None and v.reason == "" for v in variants)
    assert all(v.state["DirectToVgprA"] is True for v in variants)
    assert next(v for v in variants if v.baseline).state == solution
    assert solution == before


def test_a_direct_to_vgpr_a_winner_keeps_the_parameter_with_the_real_policy(tensilelite_sys_path) -> None:
    lib = _load()
    variants = retime.make_variants(_direct_to_vgpr_a_solution(lib), lib.default_solution)
    usable = [v for v in variants if v.state is not None]
    assert usable
    assert all(v.state["DirectToVgprA"] is True for v in usable)


def test_a_switched_direct_to_vgpr_a_winner_keeps_the_parameter(fake_policy) -> None:
    lib = _load()
    lib.solutions[0] = _direct_to_vgpr_a_solution(lib)
    chosen = _variant_measurement(("DataParallel", 2), lib)
    assert retime.apply_choice(lib, 0, chosen, 0)
    written = lib.solutions[lib.sizes[0][1][0]]
    assert written["DirectToVgprA"] is True
    assert (written["TileProcessingStrategy"], written["WorkGroupMappingXCC"]) == ("DataParallel", 2)


def test_a_direct_to_vgpr_a_winner_is_still_retimable() -> None:
    assert retime.is_retimable(_direct_to_vgpr_a_solution(_load()))
