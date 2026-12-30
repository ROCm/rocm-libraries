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

# The launches that gate a direct-store or PlainLaunch choice besides the plain one, the Measurement
# field that holds each one's time, and the column hipblaslt-bench echoes to tell its rows apart.
GATE_BIAS, GATE_BETA = "bias", "beta"
GATE_FIELDS = {GATE_BIAS: "us_bias", GATE_BETA: "us_beta"}
_GATE_COLUMNS = {GATE_BIAS: "bias_vector", GATE_BETA: "beta"}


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
    us_bias: float | None = None
    us_beta: float | None = None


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


def _is_gate_row(row: dict) -> bool:
    return bool(row.get("bias_vector")) or bool(row.get("beta"))


def _run_rows(
    ctx: TimingContext, rows: list[dict], path: Path, lib_dir: Path
) -> tuple[pd.DataFrame, set[_Key]]:
    """Run all rows at once; if the bench fails, run each (size, variant, launch) alone and record the crashes.

    A crashed gate launch only leaves its gate timing missing; the plain timing of the variant survives.
    """
    try:
        return _bench_rows(ctx, rows, path, lib_dir), set()
    except ValueError as exc:
        logger.warning(f"re-timing bench failed ({exc}); running every variant alone")
    by_key: dict[tuple[_Key, bool], list[dict]] = {}
    for row in rows:
        by_key.setdefault((_row_key(row), _is_gate_row(row)), []).append(row)
    frames, crashed = [], set()
    for number, ((key, gated), key_rows) in enumerate(by_key.items()):
        try:
            frames.append(
                _bench_rows(
                    ctx, key_rows, path.with_name(f"{path.stem}_solo{number}.yaml"), lib_dir
                )
            )
        except ValueError:
            if gated:
                logger.warning(f"re-timing gate launch of variant {key} crashed")
                continue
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


def _is_plain_problem(problem: dict) -> bool:
    """Whether the problem has no epilogue inputs: no bias, scale vector, scale A/B or activation."""
    return not (
        problem.get("UseBias")
        or problem.get("UseScaleAlphaVec")
        or problem.get("UseScaleAB")
        or problem.get("Activation")
        or str(problem.get("ActivationType", "none")) != "none"
    )


def gate_launch(problem: dict) -> str | None:
    """The launch that gates a direct-store choice: the bias launch the GA tuned for, a beta 1 launch for a
    plain problem, else none (the plain launch alone decides)."""
    if problem.get("UseBias"):
        return GATE_BIAS
    return GATE_BETA if _is_plain_problem(problem) else None


def _bias_row(row: dict, problem: dict) -> dict:
    """The row as the bias launch the GA tuned for: a D-typed bias vector, plus the scaleAlpha vector
    if the problem has one."""
    extra = {"bias_vector": True, "bias_type": row["d_type"]}
    if problem.get("UseScaleAlphaVec"):
        extra["scaleAlpha_vector"] = True
    return {**row, **extra}


def _gate_row(row: dict, problem: dict, gate: str) -> dict:
    if gate == GATE_BIAS:
        return _bias_row(row, problem)
    # The rows of a plain problem have beta 0, and hipblaslt-bench drops identical rows of one file.
    if row.get("beta"):
        raise ValueError(f"cannot time a beta 1 launch of a size row that has beta {row['beta']}")
    return {**row, "beta": 1.0}


def _gate_launches(
    rows: list[dict], size_variants: Sequence[Sequence[Variant]], problem: dict, gate: str | None
) -> tuple[list[dict], list[Sequence[Variant]]]:
    """Gate-launch rows, with their variants, of the sizes that have a sibling variant."""
    if gate is None:
        return [], []
    pairs = [
        (_gate_row(row, problem, gate), variants)
        for row, variants in zip(rows, size_variants)
        if any(v.is_sibling for v in variants)
    ]
    return [row for row, _ in pairs], [variants for _, variants in pairs]


def _split_gate(results: pd.DataFrame, gate: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split bench results into plain and gate launches by the column hipblaslt-bench echoes.

    Raises:
        ValueError: If gate rows were run but the results lack the column, as they would merge into
            the plain timings.
    """
    if gate is None or results.empty:
        return results, results.iloc[0:0]
    column = _GATE_COLUMNS[gate]
    if column not in results:
        raise ValueError(
            f"hipblaslt-bench output has no '{column}' column to tell the gate launch rows apart"
        )
    gated = pd.to_numeric(results[column]).astype(bool)
    return results[~gated], results[gated]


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
    gate = gate_launch(aux.problem)
    gate_rows, gate_variants = _gate_launches(size_rows, size_variants, aux.problem, gate)
    timing_frames, crashed = [], set()
    for number in range(ctx.rounds):
        rows = _expand_rows(size_rows, size_variants) + _expand_rows(gate_rows, gate_variants)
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
    plain_results, gate_results = _split_gate(timing_results, gate if gate_rows else None)
    timing, gate_timing = _group_by_key(plain_results), _group_by_key(gate_results)
    verify = _group_by_key(verify_results)

    measured = []
    for row, variants in zip(size_rows, size_variants):
        by_index = {}
        for v in variants:
            key = _row_key({**row, "solution_index": v.index})
            by_index[v.index] = _measure(ctx, v, key, timing, verify, crashed)
            if key in gate_timing:
                us_gate = statistics.median(float(us) for us in gate_timing[key]["us"])
                setattr(by_index[v.index], GATE_FIELDS[gate], us_gate)
        measured.append(by_index)
    return measured
