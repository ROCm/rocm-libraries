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


def test_min_assignment_uses_cached_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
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
        sizes=[
            [[16, 16, 1, 16], [0, 0.0]],
            [[32, 32, 1, 32], [1, 0.0]],
        ],
        bench_file=bench_file,
    )

    bench_data = [
        {
            "M": 16,
            "N": 16,
            "K": 16,
            "batch_count": 1,
        },
        {
            "M": 32,
            "N": 32,
            "K": 32,
            "batch_count": 1,
        },
    ]
    monkeypatch.setattr(_bank.bench.log, "parse", lambda _p: bench_data)
    monkeypatch.setattr(_bank.bench.log, "update", lambda data, **_k: (data,))
    monkeypatch.setattr(_bank.bench.log, "dump", lambda *_a, **_k: None)
    monkeypatch.setattr(
        _bank.bench.utils,
        "parse_benchmark_output",
        lambda _p: pd.DataFrame(_bench_rows()),
    )

    called = {"run": False}

    def _no_run(*_a, **_k):
        called["run"] = True
        return pd.DataFrame(_bench_rows())

    monkeypatch.setattr(_bank.bench, "run", _no_run)

    new_sols, new_sizes = _bank.min_assigment(
        hipblaslt_path=tmp_path,
        lib=lib,
        cluster_dir=tmp_path,
        custom_lib_dir=tmp_path,
        devices=[0],
        tol=0.2,
        scale_tol=False,
    )
    assert called["run"] is False
    assert len(new_sols) == 1
    assert len(new_sizes) == 2
    assert all(s[1][0] == 0 for s in new_sizes)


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


def test_min_assignment_infeasible_returns_original(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n", encoding="utf-8")
    sols = [
        {
            "SolutionIndex": 0,
            "SolutionUID": "0u1",
            "MacroTile0": 64,
            "MacroTile1": 64,
            "DepthU": 16,
        }
    ]
    sizes = [[[16, 16, 1, 16], [0, 0.0]]]
    lib = _FakeLib(solutions=sols, sizes=sizes, bench_file=bench_file)

    monkeypatch.setattr(_bank.bench.log, "parse", lambda _p: [{"M": 16, "N": 16, "K": 16, "batch_count": 1}])
    monkeypatch.setattr(_bank.bench.log, "update", lambda data, **_k: (data,))
    monkeypatch.setattr(_bank.bench.log, "dump", lambda *_a, **_k: None)
    monkeypatch.setattr(_bank.bench.utils, "parse_benchmark_output", lambda _p: pd.DataFrame(_bench_rows()[:1]))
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


def _patch_bench_for_min_assignment(
    monkeypatch: pytest.MonkeyPatch, cached: pd.DataFrame | None
) -> dict:
    """Stub the bench calls ``min_assigment`` makes.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        cached: DataFrame returned for the cached ``latency.out``, or None for a miss.

    Returns:
        Counter dict whose ``run`` entry counts ``bench.run`` calls.

    Raises:
        None.
    """
    calls = {"run": 0}

    def _cached(_path: Path) -> pd.DataFrame:
        if cached is None:
            raise FileNotFoundError()
        return cached

    def _run(*_a, **_k) -> pd.DataFrame:
        calls["run"] += 1
        return pd.DataFrame(_bench_rows())

    monkeypatch.setattr(_bank.bench.log, "parse", lambda _p: [{"M": 16, "N": 16, "K": 16, "batch_count": 1}])
    monkeypatch.setattr(_bank.bench.log, "update", lambda data, **_k: (data,))
    monkeypatch.setattr(_bank.bench.log, "dump", lambda *_a, **_k: None)
    monkeypatch.setattr(_bank.bench.utils, "parse_benchmark_output", _cached)
    monkeypatch.setattr(_bank.bench, "run", _run)
    return calls


def test_min_assignment_rejects_solutions_without_uid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Solutions without ``SolutionUID`` and a build without a MatchTable cannot be matched.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` names the missing UID.
    """
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n", encoding="utf-8")
    lib = _FakeLib(
        solutions=[{"SolutionIndex": 0, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 16}],
        sizes=[[[16, 16, 1, 16], [0, 0.0]]],
        bench_file=bench_file,
    )
    _patch_bench_for_min_assignment(monkeypatch, cached=None)

    with pytest.raises(ValueError, match="records no SolutionUIDs and its build has no"):
        _bank.min_assigment(
            hipblaslt_path=tmp_path,
            lib=lib,
            cluster_dir=tmp_path,
            custom_lib_dir=tmp_path,
            devices=[0],
        )


def test_min_assignment_reruns_when_cached_output_has_no_uid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cached bench output without a ``solutionUid`` column is regenerated.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If bench is not rerun.
    """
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
    one_size = [row for row in _bench_rows() if row["m"] == 16]  # matches the single bench size
    stale = pd.DataFrame(one_size).drop(columns=["solutionUid"])
    calls = _patch_bench_for_min_assignment(monkeypatch, cached=stale)

    _bank.min_assigment(
        hipblaslt_path=tmp_path,
        lib=lib,
        cluster_dir=tmp_path,
        custom_lib_dir=tmp_path,
        devices=[0],
    )

    assert calls["run"] == 1


def _uidless_solutions() -> list[dict]:
    """Two cluster solutions from logic that records no SolutionUID.

    Args:
        None.

    Returns:
        Solution dicts with ``SolutionIndex`` 0 and 1.

    Raises:
        None.
    """
    return [
        {"SolutionIndex": i, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 16} for i in (0, 1)
    ]


def test_min_assignment_resolves_build_assigned_uids_through_the_match_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """UIDs TensileCreateLibrary drew for UID-less logic resolve through the cluster build's table.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the kept solution is not the one the table names.
    """
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n", encoding="utf-8")
    build = tmp_path / "build"
    build.mkdir()
    # 0u1 is the faster solution in _bench_rows, and the table puts it at index 1.
    (build / "MatchTable.yaml").write_text(
        "0u1: [lib/a.yaml, 1, gfx950]\n0u2: [lib/a.yaml, 0, gfx950]\n", encoding="utf-8"
    )
    lib = _FakeLib(
        solutions=_uidless_solutions(),
        sizes=[[[16, 16, 1, 16], [0, 0.0]]],
        bench_file=bench_file,
    )
    _patch_bench_for_min_assignment(monkeypatch, cached=None)

    new_sols, new_sizes = _bank.min_assigment(
        hipblaslt_path=tmp_path, lib=lib, cluster_dir=tmp_path, custom_lib_dir=build, devices=[0]
    )

    assert len(new_sols) == 1
    assert "SolutionUID" not in new_sols[0]
    assert new_sols[0]["SolutionIndex"] == 0  # renumbered from 1
    assert [size[1][0] for size in new_sizes] == [0, 0]


def test_min_assignment_rejects_a_uid_the_cluster_does_not_have(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A reported UID the MatchTable maps to no cluster solution is an error, not a KeyError.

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
    build = tmp_path / "build"
    build.mkdir()
    (build / "MatchTable.yaml").write_text("0u2: [lib/a.yaml, 0, gfx950]\n", encoding="utf-8")
    lib = _FakeLib(
        solutions=_uidless_solutions(),
        sizes=[[[16, 16, 1, 16], [0, 0.0]]],
        bench_file=bench_file,
    )
    _patch_bench_for_min_assignment(monkeypatch, cached=None)

    with pytest.raises(ValueError, match="reported SolutionUIDs"):
        _bank.min_assigment(
            hipblaslt_path=tmp_path, lib=lib, cluster_dir=tmp_path, custom_lib_dir=build, devices=[0]
        )


def test_min_assignment_rejects_a_cluster_where_only_some_solutions_have_a_uid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A mix of solutions with and without ``SolutionUID`` is an error.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` names the missing positions.
    """
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n", encoding="utf-8")
    solutions = _uidless_solutions()
    solutions[0]["SolutionUID"] = "0u1"
    lib = _FakeLib(solutions=solutions, sizes=[[[16, 16, 1, 16], [0, 0.0]]], bench_file=bench_file)
    _patch_bench_for_min_assignment(monkeypatch, cached=None)

    with pytest.raises(ValueError, match=r"without a SolutionUID \(positions \[1\]\)"):
        _bank.min_assigment(
            hipblaslt_path=tmp_path, lib=lib, cluster_dir=tmp_path, custom_lib_dir=tmp_path, devices=[0]
        )
