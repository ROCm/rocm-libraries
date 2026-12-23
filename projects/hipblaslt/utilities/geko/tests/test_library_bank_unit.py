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
        for sol, gflops in ((0, 100.0), (1, 81.0)):
            rows.append(
                {
                    **base,
                    "m": m,
                    "n": m,
                    "k": m,
                    "solutionIdx": sol,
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


@pytest.mark.parametrize("cache", ["complete", "retry_file", "wrong_size", "truncated"])
def test_min_assignment_uses_only_complete_cached_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cache: str
) -> None:
    bench_file = tmp_path / "bench.yaml"
    lib = _FakeLib(
        solutions=[
            {"SolutionIndex": 0, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 16},
            {"SolutionIndex": 1, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 16},
        ],
        sizes=[
            [[16, 16, 1, 16], [0, 0.0]],
            [[32, 32, 1, 32], [1, 0.0]],
        ],
        bench_file=bench_file,
    )

    log_file = tmp_path / "latency.out"
    rows = pd.DataFrame(_bench_rows())[list(GEMM_FIELDS)].drop_duplicates()
    inputs = rows.rename(columns={"m": "M", "n": "N", "k": "K"})
    _bank.bench.log.dump(inputs.to_dict(orient="records"), bench_file)
    if cache == "wrong_size":
        rows.loc[rows["m"] == 32, "m"] = 64
    if cache == "retry_file":
        _bank.bench.incomplete_file(log_file).write_text("[]\n")

    # Every cache has two parseable GEMM groups, even the incomplete ones.
    with log_file.open("w") as output:
        for row in rows.to_dict(orient="records"):
            supported = 2 if cache == "truncated" else 1
            print(f"Is supported {supported} / Total solutions: 2", file=output)
            print(f"[0]:{','.join(row)},hipblaslt-Gflops,hipblaslt-GB/s,us", file=output)
            print(f"{','.join(map(str, row.values()))},100,1,1", file=output)
            print("--Solution index: 0", file=output)

    called = {"run": False}

    def _run(*_a, **kwargs):
        assert kwargs["cache"] is False
        called["run"] = True
        _bank.bench.incomplete_file(log_file).unlink(missing_ok=True)
        return pd.DataFrame(_bench_rows())

    monkeypatch.setattr(_bank.bench, "run", _run)

    new_sols, new_sizes = _bank.min_assigment(
        hipblaslt_path=tmp_path,
        lib=lib,
        cluster_dir=tmp_path,
        custom_lib_dir=tmp_path,
        devices=[0],
        tol=0.2,
        scale_tol=False,
    )
    assert called["run"] == (cache != "complete")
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
            {"SolutionIndex": 0, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 16},
            {"SolutionIndex": 1, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 16},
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
            {"SolutionIndex": 0, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 16},
            {"SolutionIndex": 1, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 16},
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
                    "solutionIdx": 0,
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


def test_min_assignment_refuses_to_prune_on_an_incomplete_benchmark(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n", encoding="utf-8")
    lib = _FakeLib(
        solutions=[
            {"SolutionIndex": 0, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 16},
            {"SolutionIndex": 1, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 16},
        ],
        sizes=[[[16, 16, 1, 16], [0, 0.0]], [[32, 32, 1, 32], [1, 0.0]]],
        bench_file=bench_file,
    )
    monkeypatch.setattr(
        _bank.bench.log,
        "parse",
        lambda _p: [
            {"M": 16, "N": 16, "K": 16, "batch_count": 1},
            {"M": 32, "N": 32, "K": 32, "batch_count": 1},
        ],
    )
    monkeypatch.setattr(_bank.bench.log, "update", lambda data, **_k: (data,))
    monkeypatch.setattr(_bank.bench.log, "dump", lambda *_a, **_k: None)
    monkeypatch.setattr(
        _bank.bench.utils,
        "parse_benchmark_output",
        lambda _p: (_ for _ in ()).throw(FileNotFoundError()),
    )

    def _run(_hip, _bench_file, log_file, **_k):
        # What bench.run leaves behind when one device hung: results for one
        # size only, and the other size saved for a retry.
        _bank.bench.incomplete_file(log_file).write_text("[]\n")
        return pd.DataFrame(_bench_rows()[:1])

    monkeypatch.setattr(_bank.bench, "run", _run)

    with pytest.raises(RuntimeError, match="is incomplete"):
        _bank.min_assigment(
            hipblaslt_path=tmp_path,
            lib=lib,
            cluster_dir=tmp_path,
            custom_lib_dir=tmp_path,
            devices=[0, 1],
        )


def test_min_assignment_infeasible_returns_original(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n", encoding="utf-8")
    sols = [{"SolutionIndex": 0, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 16}]
    sizes = [[[16, 16, 1, 16], [0, 0.0]]]
    lib = _FakeLib(solutions=sols, sizes=sizes, bench_file=bench_file)

    monkeypatch.setattr(_bank.bench.log, "parse", lambda _p: [{"M": 16, "N": 16, "K": 16, "batch_count": 1}])
    monkeypatch.setattr(_bank.bench.log, "update", lambda data, **_k: (data,))
    monkeypatch.setattr(_bank.bench.log, "dump", lambda *_a, **_k: None)
    monkeypatch.setattr(_bank.bench.log, "verify_output", lambda *_a: True)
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
