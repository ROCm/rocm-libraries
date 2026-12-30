# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Timing and validation of the built variants with hipblaslt-bench."""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

from geko import bench
from geko.library import Library
from geko.optim.retime.variants import Variant

logger = logging.getLogger("GEKO")

RETIME_ROUNDS = 3
_FAILED_ERROR = 1e6
# Matches the tuning bench policy of rotating the instruction cache instead of flushing the GPU cache.
_ICACHE_ROTATE = 16


TIMED = "timed"
DROPPED = "dropped"
FAILED_VALIDATION = "failed_validation"
NO_SOLUTION = "no_solution"
CRASHED = "crashed"


@dataclass
class Measurement:
    """Timing and validation of one variant at one size."""

    variant: Variant
    status: str
    us: float | None = None
    gflops: float | None = None
    error: float | None = None
    solution_name: str = ""
    kernel_name: str = ""
    reason: str = ""
    rounds_us: tuple[float, ...] = ()


@dataclass
class TimingContext:
    hipblaslt_path: Path
    device: int
    err_thr: float
    rounds: int


_Key = tuple[int, int, int, int, int]


# The bench log rows use upper-case M/N/K; the bench result frame uses lower-case m/n/k.
def _row_key(row: dict) -> _Key:
    return (
        int(row["M"]),
        int(row["N"]),
        int(row["batch_count"]),
        int(row["K"]),
        int(row["solution_index"]),
    )


def _result_key(row: pd.Series) -> _Key:
    return (
        int(row["m"]),
        int(row["n"]),
        int(row["batch_count"]),
        int(row["k"]),
        int(row["solutionIdx"]),
    )


def _bench_rows(ctx: TimingContext, rows: list[dict], path: Path, lib_dir: Path) -> pd.DataFrame:
    bench.log.dump(rows, path)
    return bench.run(
        ctx.hipblaslt_path,
        path,
        path.with_suffix(".out"),
        custom_lib_dir=lib_dir,
        devices=[ctx.device],
        cache=False,
        icache_rotate=_ICACHE_ROTATE,
    )


def _run_rows(
    ctx: TimingContext, rows: list[dict], path: Path, lib_dir: Path
) -> tuple[pd.DataFrame, set[_Key]]:
    """Run all rows at once; if the bench fails, run each (size, variant) alone and record the crashes."""
    try:
        return _bench_rows(ctx, rows, path, lib_dir), set()
    except ValueError as exc:
        logger.warning(f"re-timing bench failed ({exc}); running every variant alone")
    by_key: dict[_Key, list[dict]] = {}
    for row in rows:
        by_key.setdefault(_row_key(row), []).append(row)
    frames, crashed = [], set()
    for number, (key, key_rows) in enumerate(by_key.items()):
        try:
            frames.append(
                _bench_rows(
                    ctx, key_rows, path.with_name(f"{path.stem}_solo{number}.yaml"), lib_dir
                )
            )
        except ValueError:
            crashed.add(key)
    results = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return results, crashed


def _expand_rows(rows: list[dict], size_variants: Sequence[Sequence[Variant]]) -> list[dict]:
    """One row per size and kept variant, selecting the variant's solution by index."""
    return [
        {**row, "algo_method": 2, "solution_index": variant.index}
        for row, variants in zip(rows, size_variants)
        for variant in variants
    ]


def _group_by_key(results: pd.DataFrame) -> dict[_Key, pd.DataFrame]:
    rows: dict[_Key, list[pd.Series]] = {}
    for _, row in results.iterrows():
        rows.setdefault(_result_key(row), []).append(row)
    return {key: pd.DataFrame(key_rows) for key, key_rows in rows.items()}


def _validation_error(row: pd.Series) -> float:
    if row["atol"] == "failed" or row["rtol"] == "failed":
        return _FAILED_ERROR
    return float(row["norm_error"]) / float(row["batch_count"])


def _measure(
    ctx: TimingContext,
    variant: Variant,
    key: _Key,
    timing: dict[_Key, pd.DataFrame],
    verify: dict[_Key, pd.DataFrame],
    crashed: set[_Key],
) -> Measurement:
    if key in crashed:
        return Measurement(variant, CRASHED, reason="hipblaslt-bench failed on this variant")
    if key not in timing:
        return Measurement(variant, NO_SOLUTION, reason="hipblaslt-bench found no solution")
    rows = timing[key]
    rounds_us = tuple(float(us) for us in rows["us"])
    measurement = Measurement(
        variant,
        TIMED,
        us=statistics.median(rounds_us),
        gflops=float(rows["hipblaslt-Gflops"].median()),
        solution_name=str(rows["solution"].iloc[0]) if "solution" in rows else "",
        kernel_name=str(rows["kernel"].iloc[0]) if "kernel" in rows else "",
        rounds_us=rounds_us,
    )
    if key not in verify:
        measurement.status, measurement.reason = NO_SOLUTION, "no verification result"
        return measurement
    measurement.error = _validation_error(verify[key].iloc[0])
    if not measurement.error < ctx.err_thr:
        measurement.status = FAILED_VALIDATION
        measurement.reason = f"validation error {measurement.error:.3g} >= {ctx.err_thr}"
    return measurement


def time_variants(
    ctx: TimingContext,
    aux: Library,
    size_variants: Sequence[Sequence[Variant]],
    lib_dir: Path,
    work_dir: Path,
) -> list[dict[int, Measurement]]:
    """Time and validate every kept variant of every aux size; one dict (by variant index) per size."""
    bench_file, verify_file = aux.create_bench_input(work_dir / "bench", verify=True)
    size_rows = bench.log.read(bench_file)
    bench_dir = work_dir / "bench"
    # One bench run per round: hipblaslt-bench drops identical rows of one file, so rounds cannot
    # share a file. Every run times all variants, which keeps the variants interleaved across rounds.
    timing_frames, crashed = [], set()
    for number in range(ctx.rounds):
        rows = _expand_rows(size_rows, size_variants)
        frame, round_crashed = _run_rows(
            ctx, rows, bench_dir / f"retime_bench_r{number}.yaml", lib_dir
        )
        timing_frames.append(frame)
        crashed |= round_crashed
    timing_results = pd.concat(timing_frames, ignore_index=True)
    verify_rows = _expand_rows(bench.log.read(verify_file), size_variants)
    verify_results, verify_crashed = _run_rows(
        ctx, verify_rows, bench_dir / "retime_verify.yaml", lib_dir
    )
    crashed |= verify_crashed
    timing, verify = _group_by_key(timing_results), _group_by_key(verify_results)

    measured = []
    for row, variants in zip(size_rows, size_variants):
        measured.append(
            {
                v.index: _measure(
                    ctx, v, _row_key({**row, "solution_index": v.index}), timing, verify, crashed
                )
                for v in variants
            }
        )
    return measured
