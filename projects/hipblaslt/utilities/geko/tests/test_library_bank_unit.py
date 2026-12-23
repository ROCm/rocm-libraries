# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from geko.constants import GEMM_FIELDS
from geko.library import _bank
from geko.search import SEARCH_PROFILES


class _FakeLib:
    def __init__(self, solutions, sizes, bench_file: Path):
        self.solutions = solutions
        self.sizes = sizes
        self._bench_file = bench_file
        self.create_kwargs: dict = {}

    def create_bench_input(self, _cluster_dir, **kwargs):
        self.create_kwargs = kwargs
        return (self._bench_file, None)


def _bench_rows() -> list[dict]:
    base = {
        "transA": "N",
        "transB": "N",
        "batch_count": 1,
        "a_type": "f16_r",
        "b_type": "f16_r",
        "c_type": "f16_r",
        "d_type": "f16_r",
        "compute_type": "c_f32_r",
        "scaleA": 1,
        "scaleB": 1,
    }
    rows = []
    for m in (16, 32):
        for sol, gflops in (("0u1", 100.0), ("0u2", 81.0)):
            rows.append(
                {
                    **base,
                    "m": m,
                    "n": m,
                    "k": m,
                    "solutionUid": sol,
                    "hipblaslt-Gflops": gflops,
                }
            )
    return rows


def test_cluster_solutions_groups_and_reindexes(tmp_path: Path) -> None:
    solutions = [
        {"MacroTile0": 64, "MacroTile1": 64, "DepthU": 16, "UseSgprForGRO": True},
        {"MacroTile0": 64, "MacroTile1": 64, "DepthU": 16, "UseSgprForGRO": True},
        {"MacroTile0": 128, "MacroTile1": 64, "DepthU": 16, "UseSgprForGRO": False},
    ]
    sizes = [
        [[16, 16, 1, 16], [0, 0.0]],
        [[32, 32, 1, 32], [1, 0.0]],
    ]
    lib = _FakeLib(solutions, sizes, tmp_path / "bench.yaml")

    out = _bank.cluster_solutions(lib, other_keys=["UseSgprForGRO"])
    assert len(out) == 1
    key = (64, 64, 16, 1)
    assert key in out
    assert len(out[key]["solutions"]) == 2
    assert out[key]["solutions"][0]["SolutionIndex"] == 0
    assert out[key]["solutions"][1]["SolutionIndex"] == 1
    assert out[key]["sizes"][0][1][0] == 0
    assert out[key]["sizes"][1][1][0] == 1


def test_solve_set_cover_paths() -> None:
    assert _bank.solve_set_cover({1, 2}, [(0, {1})]) is None
    cover = _bank.solve_set_cover({1, 2, 3}, [(0, {1, 2}), (1, {3}), (2, {2, 3})])
    assert set(cover) == {0, 1}


def test_scale_tol_keeps_or_increases_with_cap() -> None:
    assert _bank._scale_tol(3e9, 0.02) == pytest.approx(0.02)
    scaled = _bank._scale_tol(2e8, 0.02)
    assert scaled >= 0.02
    assert scaled <= 0.05


def test_min_assignment_benchmarks_with_fast_adaptive_profile_and_flush(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n", encoding="utf-8")
    lib = _FakeLib(
        solutions=[
            {
                "SolutionIndex": 0,
                "SolutionUID": "0u1",
                "MacroTile0": 64,
                "MacroTile1": 64,
                "DepthU": 16,
            },
            {
                "SolutionIndex": 1,
                "SolutionUID": "0u2",
                "MacroTile0": 64,
                "MacroTile1": 64,
                "DepthU": 16,
            },
        ],
        sizes=[[[16, 16, 1, 16], [0, 0.0]], [[32, 32, 1, 32], [1, 0.0]]],
        bench_file=bench_file,
    )
    update_kwargs: dict = {}
    dumped: dict = {}

    def _update(data, **kwargs):
        update_kwargs.update(kwargs)
        return (data,)

    monkeypatch.setattr(
        _bank.bench.log,
        "parse",
        lambda _p: [
            {"M": 16, "N": 16, "K": 16, "batch_count": 1},
            {"M": 32, "N": 32, "K": 32, "batch_count": 1},
        ],
    )
    monkeypatch.setattr(_bank.bench.log, "update", _update)
    monkeypatch.setattr(_bank.bench.log, "dump", lambda rows, *_a, **_k: dumped.update(rows=rows))
    monkeypatch.setattr(
        _bank.bench.utils,
        "parse_benchmark_output",
        lambda _p: (_ for _ in ()).throw(FileNotFoundError()),
    )
    monkeypatch.setattr(_bank.bench, "run", lambda *_a, **_k: pd.DataFrame(_bench_rows()))

    _bank.min_assigment(
        hipblaslt_path=tmp_path,
        lib=lib,
        cluster_dir=tmp_path,
        custom_lib_dir=tmp_path,
        devices=[0],
    )

    assert update_kwargs["flush"] is True
    expected = _bank.bench.log.adaptive_fields(**SEARCH_PROFILES["fast"])
    assert len(dumped["rows"]) == 2
    for row in dumped["rows"]:
        assert row["algo_method"] == 0
        assert row["requested_solution_num"] == -1
        for key, value in expected.items():
            assert row[key] == value


def test_min_assignment_falls_back_to_bench_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n", encoding="utf-8")
    lib = _FakeLib(
        solutions=[
            {
                "SolutionIndex": 0,
                "SolutionUID": "0u1",
                "MacroTile0": 64,
                "MacroTile1": 64,
                "DepthU": 16,
            },
            {
                "SolutionIndex": 1,
                "SolutionUID": "0u2",
                "MacroTile0": 64,
                "MacroTile1": 64,
                "DepthU": 16,
            },
        ],
        sizes=[[[16, 16, 1, 16], [0, 0.0]]],
        bench_file=bench_file,
    )
    monkeypatch.setattr(_bank.bench.log, "parse", lambda _p: [{"M": 16, "N": 16, "K": 16, "batch_count": 1}])
    monkeypatch.setattr(_bank.bench.log, "update", lambda data, **_k: (data,))
    monkeypatch.setattr(_bank.bench.log, "dump", lambda *_a, **_k: None)
    monkeypatch.setattr(
        _bank.bench.utils,
        "parse_benchmark_output",
        lambda _p: (_ for _ in ()).throw(FileNotFoundError()),
    )

    called = {"run": 0}

    def _run(*_a, **_k):
        called["run"] += 1
        return pd.DataFrame(
            [
                {
                    **{k: v for k, v in _bench_rows()[0].items() if k in GEMM_FIELDS},
                    "m": 16,
                    "n": 16,
                    "k": 16,
                    "batch_count": 1,
                    "solutionUid": "0u1",
                    "hipblaslt-Gflops": 100.0,
                }
            ]
        )

    monkeypatch.setattr(_bank.bench, "run", _run)
    new_sols, new_sizes = _bank.min_assigment(
        hipblaslt_path=tmp_path,
        lib=lib,
        cluster_dir=tmp_path,
        custom_lib_dir=tmp_path,
        devices=[0],
    )
    assert called["run"] == 1
    assert len(new_sols) == 1
    assert len(new_sizes) == 1


def _stamped_solutions(uids: tuple = ("0u1", "0u2")) -> list[dict]:
    """Cluster solutions that record the given SolutionUIDs.

    Args:
        uids: UID of each solution; None leaves it out.

    Returns:
        Solution dicts with ``SolutionIndex`` 0, 1, ...

    Raises:
        None.
    """
    solutions = []
    for i, uid in enumerate(uids):
        solution = {"SolutionIndex": i, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 16}
        if uid is not None:
            solution["SolutionUID"] = uid
        solutions.append(solution)
    return solutions


def _patch_bench_for_min_assignment(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Stub the bench calls ``min_assigment`` makes.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        Dict whose ``run`` entry lists, per ``bench.run`` call, whether the
        earlier latency log and its chunks were still there.

    Raises:
        None.
    """
    calls = {"run": []}

    def _run(_hip, _bench_file, log_file, **_k) -> pd.DataFrame:
        log_file = Path(log_file)
        calls["run"].append(log_file.exists() or (log_file.parent / "latency_chunks").exists())
        return pd.DataFrame(_bench_rows())

    monkeypatch.setattr(_bank.bench.log, "parse", lambda _p: [{"M": 16, "N": 16, "K": 16, "batch_count": 1}])
    monkeypatch.setattr(_bank.bench.log, "update", lambda data, **_k: (data,))
    monkeypatch.setattr(_bank.bench.log, "dump", lambda *_a, **_k: None)
    monkeypatch.setattr(_bank.bench, "run", _run)
    return calls


def test_min_assignment_benchmarks_again_instead_of_reading_an_earlier_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An earlier latency log, even one naming this cluster's UIDs, is not reused.

    It may time an earlier build of other cluster logic, such as a replaced
    solution at the same local index.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the log is read, or the bench runs while it is there.
    """
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n", encoding="utf-8")
    (tmp_path / "latency.out").write_text("an earlier run\n", encoding="utf-8")
    (tmp_path / "latency_chunks").mkdir()
    lib = _FakeLib(_stamped_solutions(), [[[16, 16, 1, 16], [0, 0.0]]], bench_file)
    calls = _patch_bench_for_min_assignment(monkeypatch)
    monkeypatch.setattr(
        _bank.bench.utils,
        "parse_benchmark_output",
        lambda _p: pytest.fail("min_assigment read an earlier latency log"),
    )

    new_sols, new_sizes = _bank.min_assigment(
        hipblaslt_path=tmp_path, lib=lib, cluster_dir=tmp_path, custom_lib_dir=tmp_path, devices=[0]
    )

    assert calls["run"] == [False]
    assert [s["SolutionUID"] for s in new_sols] == ["0u1"]
    assert [size[1][0] for size in new_sizes] == [0, 0]


def test_min_assignment_infeasible_returns_original(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An infeasible set cover keeps copies of the cluster's solutions and sizes.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the result is not an unpruned copy.
    """
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n", encoding="utf-8")
    sols = _stamped_solutions(("0u1",))
    sizes = [[[16, 16, 1, 16], [0, 0.0]]]
    lib = _FakeLib(solutions=sols, sizes=sizes, bench_file=bench_file)
    _patch_bench_for_min_assignment(monkeypatch)
    monkeypatch.setattr(_bank.bench, "run", lambda *_a, **_k: pd.DataFrame(_bench_rows()[:1]))
    monkeypatch.setattr(_bank, "solve_set_cover", lambda *_a, **_k: None)

    out_sols, out_sizes = _bank.min_assigment(
        hipblaslt_path=tmp_path,
        lib=lib,
        cluster_dir=tmp_path,
        custom_lib_dir=tmp_path,
        devices=[0],
    )
    assert out_sols == sols
    assert out_sizes == sizes
    assert out_sols is not sols
    assert out_sizes is not sizes


def test_min_assignment_rejects_solutions_without_uid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A cluster solution without ``SolutionUID`` is an error before any benchmark.

    ``prune_library`` gives every solution a UID, so one without is a caller error.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` names the solution, or the bench ran.
    """
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n", encoding="utf-8")
    lib = _FakeLib(_stamped_solutions(("0u1", None)), [[[16, 16, 1, 16], [0, 0.0]]], bench_file)
    calls = _patch_bench_for_min_assignment(monkeypatch)

    with pytest.raises(ValueError, match=r"SolutionIndex \[1\] record no SolutionUID"):
        _bank.min_assigment(
            hipblaslt_path=tmp_path, lib=lib, cluster_dir=tmp_path, custom_lib_dir=tmp_path, devices=[0]
        )
    assert calls["run"] == []


def test_min_assignment_rejects_a_uid_the_cluster_does_not_have(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A reported UID that no cluster solution records is an error, not a KeyError.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` names the UID.
    """
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n", encoding="utf-8")
    lib = _FakeLib(_stamped_solutions(("0u2",)), [[[16, 16, 1, 16], [0, 0.0]]], bench_file)
    _patch_bench_for_min_assignment(monkeypatch)

    with pytest.raises(ValueError, match="reported SolutionUIDs"):
        _bank.min_assigment(
            hipblaslt_path=tmp_path, lib=lib, cluster_dir=tmp_path, custom_lib_dir=tmp_path, devices=[0]
        )
