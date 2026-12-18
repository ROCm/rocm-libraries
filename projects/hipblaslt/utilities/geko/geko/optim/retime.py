# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Final strategy / XCC re-timing of the tuned gfx950 subtile winners.

After the Ductile GA picked one winner per problem (``3_LibraryLogic``), each
winner is re-timed at every (TileProcessingStrategy, WorkGroupMappingXCC) pair
of ``RETIME_VARIANTS``, every other parameter unchanged, and the fastest one is
written back into the logic.

Selection rule, per (logic file, size): the GA winner is the baseline, measured
from its original solution. A variant replaces it only if
``baseline_us / variant_us >= RETIME_MIN_GAIN``, where each ``us`` is the median
over ``RETIME_ROUNDS`` interleaved timing rounds. Among qualifying variants the
fastest wins; exact ties go to the baseline, then to the earlier entry of
``RETIME_VARIANTS``. Only variants that timed and validated are candidates. If
the baseline itself is unusable (no timing, crashed or failed validation) the
fastest valid variant wins without the gain test; if nothing is usable the GA
winner is kept.

The variants are timed with hipblaslt-bench on one library built by
TensileCreateLibrary from all variants (geko's own ranking metric), not with a
TensileLite client job, because a winner only exists as a library-logic solution.

A winner with DirectStoreEpilogue is only re-timed at the DataParallel pairs: TensileLite rejects the
parameter with StreamK, so those variants are dropped (reason recorded) and the parameter is kept.

A winner with DirectToVgprA keeps it in every variant: the variants are copies of the winner that only change the
strategy and XCC, and TensileLite decides whether each is accepted.
"""

from __future__ import annotations

import copy
import logging
import re
import shutil
import statistics
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Sequence

import pandas as pd

import geko.library as library
from geko import bench
from geko.concurrency.runner import Runner, Worker
from geko.config_generator.fork_params.hw_profiles.gfx950.optimization_param import (
    SUBTILE_TILE_PROCESSING_STRATEGIES,
    SUBTILE_WORK_GROUP_MAPPING_XCC,
)
from geko.library import Library, operations
from geko.optim.utils import get_build_state, list_optimization_configs
from geko.utils import run_captured_command

__all__ = ["retime_winners", "RETIME_VARIANTS", "RETIME_MIN_GAIN", "RETIME_ROUNDS", "RETIME_COLUMNS"]

logger = logging.getLogger("GEKO")

RETIME_VARIANTS = tuple(
    (strategy, xcc) for strategy in SUBTILE_TILE_PROCESSING_STRATEGIES for xcc in SUBTILE_WORK_GROUP_MAPPING_XCC
)
# Adaptive timing targets 0.5% relative error and the max over up to 9 competitors inflates
# the apparent gain by about one sigma, so the margin sits below geko's 3% up_thr.
RETIME_MIN_GAIN = 1.02
RETIME_ROUNDS = 3
RETIME_COLUMNS = (
    "build",
    "lib",
    "m",
    "n",
    "batch_count",
    "k",
    "strategy",
    "xcc",
    "solution_index",
    "ga_winner",
    "status",
    "reason",
    "us",
    "rounds_us",
    "gflops",
    "error",
    "ratio_vs_ga",
    "chosen",
    "decision",
)

# Keys that name the old strategy and kernel; TensileLite regenerates them.
_STALE_KEYS = ("SolutionNameMin", "KernelNameMin", "SolutionUID")
_FAILED_ERROR = 1e6
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_SOLUTION_INDEX = re.compile(r"SolutionIndex:\s*(\d+)")
_REJECT_LINE = re.compile(r"^reject:\s*(.+)$", re.MULTILINE)
_TIMED, _DROPPED, _FAILED_VALIDATION, _NO_SOLUTION, _CRASHED = (
    "timed",
    "dropped",
    "failed_validation",
    "no_solution",
    "crashed",
)


class RetimeBuildError(RuntimeError):
    """The variant library could not be built."""


@dataclass
class Variant:
    """One (strategy, XCC) variant of a winner; ``state is None`` means dropped."""

    strategy: str
    xcc: int
    state: dict | None
    baseline: bool = False
    reason: str = ""
    index: int = -1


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
class _Context:
    hipblaslt_path: Path
    device: int
    err_thr: float
    min_gain: float
    rounds: int


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------


def _policy_tools() -> tuple[Callable[..., dict], type]:
    """Return TensileLite's execution-policy normalizer and the error type it raises."""
    try:
        from tensilelite.ExecutionPolicy import normalize_execution_policy
    except ImportError as exc:
        raise ImportError(
            "re-timing needs the tensilelite package; install it or pass the correct path to hipBLASLt. "
            f"Error: {exc}"
        ) from exc
    return normalize_execution_policy, ValueError


def _apply_policy(solution: dict, strategy: str, xcc: int) -> dict:
    """Change the selector pair the way TensileLite's ExperimentalLibrary does."""
    normalize, _ = _policy_tools()
    normalized = normalize(copy.deepcopy(solution), regenerate=False)
    normalized.pop("_PersistentLoop", None)
    normalized.update({"TileProcessingStrategy": strategy, "WorkGroupMappingXCC": xcc})
    normalized = normalize(normalized, explicit_keys={"TileProcessingStrategy", "WorkGroupMappingXCC"})
    normalized["AssignedDerivedParameters"] = False
    normalized["AssignedProblemIndependentDerivedParameters"] = False
    return normalized


def _drop_stale_keys(state: dict) -> None:
    """Remove what pins the variant to the winner's kernel; a pinned CustomKernel makes TensileCreateLibrary
    dedup every variant into the winner's kernel."""
    for key in _STALE_KEYS:
        state.pop(key, None)
    custom = state.get("CustomKernel")
    if isinstance(custom, dict) and custom.get("generated"):
        del state["CustomKernel"]


def is_retimable(solution: dict) -> bool:
    """Whether the solution is a generated subtile solution (hand-written kernels are left alone)."""
    custom = solution.get("CustomKernel")
    if custom and not (isinstance(custom, dict) and custom.get("generated")):
        return False
    if solution.get("CustomKernelName"):
        return False
    return bool(solution.get("UseSubtileImpl"))


def _selector_pair(solution: dict, default_solution: dict) -> tuple[Any, Any]:
    return tuple(
        solution.get(key, default_solution.get(key)) for key in ("TileProcessingStrategy", "WorkGroupMappingXCC")
    )


def _make_variant(solution: dict, strategy: str, xcc: int, baseline_pair: tuple[Any, Any]) -> Variant:
    if (strategy, xcc) == baseline_pair:
        return Variant(strategy, xcc, copy.deepcopy(solution), baseline=True)
    # Mirrors TL's check, so the library build does not need a retry for each StreamK variant.
    if strategy == "StreamK" and solution.get("DirectStoreEpilogue"):
        reason = "rejected by TensileLite: DirectStoreEpilogue needs TileProcessingStrategy None or DataParallel"
        return Variant(strategy, xcc, None, reason=reason)
    _, policy_error = _policy_tools()
    try:
        state = _apply_policy(solution, strategy, xcc)
    except policy_error as exc:
        return Variant(strategy, xcc, None, reason=f"rejected by TensileLite execution policy: {exc}")
    _drop_stale_keys(state)
    return Variant(strategy, xcc, state)


def make_variants(solution: dict, default_solution: dict) -> list[Variant]:
    """Build one variant per entry of RETIME_VARIANTS, in order, without mutating the solution.

    The GA winner's own pair is the baseline and carries the original solution. A baseline pair
    outside RETIME_VARIANTS is appended so the winner is always measured.
    """
    baseline_pair = _selector_pair(solution, default_solution)
    variants = [_make_variant(solution, strategy, xcc, baseline_pair) for strategy, xcc in RETIME_VARIANTS]
    if not any(v.baseline for v in variants):
        variants.append(Variant(*baseline_pair, copy.deepcopy(solution), baseline=True))
    return variants


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def choose_variant(measurements: Sequence[Measurement], min_gain: float) -> tuple[Measurement, str]:
    """Apply the selection rule described in the module docstring.

    Returns:
        The chosen measurement and one of "kept", "switched", "switched_baseline_unusable",
        "kept_nothing_usable".
    """
    baseline = next(m for m in measurements if m.variant.baseline)
    usable = [(m.us, position, m) for position, m in enumerate(measurements) if m.status == _TIMED and m.us]
    if baseline.status != _TIMED or not baseline.us:
        if not usable:
            return baseline, "kept_nothing_usable"
        return min(usable, key=lambda item: item[:2])[2], "switched_baseline_unusable"

    qualifying = [
        item
        for item in usable
        if not item[2].variant.baseline and item[0] < baseline.us and baseline.us / item[0] >= min_gain
    ]
    if not qualifying:
        return baseline, "kept"
    return min(qualifying, key=lambda item: item[:2])[2], "switched"


# ---------------------------------------------------------------------------
# Library build
# ---------------------------------------------------------------------------


def parse_tcl_rejection(output: str) -> tuple[int | None, str]:
    """Extract the rejected SolutionIndex and the reason from TensileCreateLibrary output."""
    text = _ANSI.sub("", output)
    indices = _SOLUTION_INDEX.findall(text)
    reasons = _REJECT_LINE.findall(text)
    reason = reasons[-1].strip() if reasons else "unknown"
    if not indices:
        return None, reason
    return int(indices[-1]), reason


def _tail(output: str, lines: int = 20) -> str:
    return "\n".join(_ANSI.sub("", output).splitlines()[-lines:])


def _find_rejected(variants: Sequence[Variant], index: int | None) -> Variant | None:
    if index is None:
        return None
    return next((v for v in variants if v.index == index and not v.baseline and v.state is not None), None)


def build_variant_library(
    hipblaslt_path: str | Path,
    aux_builder: Callable[[], Library],
    variants: Sequence[Variant],
    work_dir: str | Path,
) -> Path:
    """Build the variant library, dropping the variants TensileCreateLibrary rejects.

    TensileCreateLibrary aborts on the first rejected solution, so each rejection costs one retry;
    ``aux_builder`` is called again each round and reassigns the solution indices.

    Raises:
        RetimeBuildError: If the failure is not a rejection of a non-baseline variant.
    """
    work_dir = Path(work_dir)
    logic_dir, lib_dir = work_dir / "logic", work_dir / "lib"
    output = ""
    for _ in range(len(variants) + 1):
        aux = aux_builder()
        aux.dump(logic_dir, name=aux.name)
        shutil.rmtree(lib_dir, ignore_errors=True)
        returncode, output = run_captured_command(operations.create_command(hipblaslt_path, logic_dir, lib_dir))
        (work_dir / "tcl.log").write_text(output)
        if returncode == 0:
            return lib_dir
        index, reason = parse_tcl_rejection(output)
        rejected = _find_rejected(variants, index)
        if rejected is None:
            raise RetimeBuildError(f"TensileCreateLibrary failed:\n{_tail(output)}")
        rejected.state, rejected.index = None, -1
        rejected.reason = f"rejected by TensileLite: {reason}"
    raise RetimeBuildError(f"TensileCreateLibrary kept rejecting variants:\n{_tail(output)}")


def _winner_index(size: list) -> int:
    return int(size[1][0])


def _aux_library(lib: Library, groups: dict[int, list[Variant]]) -> Library:
    """Library with every kept variant of every grouped winner, baseline first, and one row per size.

    Only sizes whose winner is in ``groups`` are kept, with 4-dim ExactLogic rows like the merged
    libraries. Reassigns ``Variant.index`` to the position in the new solution list.
    """
    data = copy.deepcopy(lib.data)
    solutions: list[dict] = []
    baseline_index: dict[int, int] = {}
    for winner in sorted(groups):
        kept = [v for v in groups[winner] if v.state is not None]
        for variant in sorted(kept, key=lambda v: not v.baseline):
            variant.index = len(solutions)
            solutions.append(copy.deepcopy(variant.state))
            solutions[-1]["SolutionIndex"] = variant.index
            if variant.baseline:
                baseline_index[winner] = variant.index
    data["Solutions"] = solutions
    data["ExactLogic"] = [
        [list(size[0][:4]), [baseline_index[_winner_index(size)], size[1][1]]]
        for size in lib.sizes
        if _winner_index(size) in groups
    ]
    return Library(data, lib.name)


# ---------------------------------------------------------------------------
# Timing and validation
# ---------------------------------------------------------------------------

_Key = tuple[int, int, int, int, int]


def _row_key(row: dict) -> _Key:
    return (int(row["M"]), int(row["N"]), int(row["batch_count"]), int(row["K"]), int(row["solution_index"]))


def _result_key(row: pd.Series) -> _Key:
    return (int(row["m"]), int(row["n"]), int(row["batch_count"]), int(row["k"]), int(row["solutionIdx"]))


def _bench_rows(
    ctx: _Context, rows: list[dict], path: Path, lib_dir: Path
) -> pd.DataFrame:
    bench.log.dump(rows, path)
    return bench.run(
        ctx.hipblaslt_path, path, path.with_suffix(".out"), custom_lib_dir=lib_dir, devices=[ctx.device], cache=False
    )


def _run_rows(ctx: _Context, rows: list[dict], path: Path, lib_dir: Path) -> tuple[pd.DataFrame, set[_Key]]:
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
            frames.append(_bench_rows(ctx, key_rows, path.with_name(f"{path.stem}_solo{number}.yaml"), lib_dir))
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
    ctx: _Context,
    variant: Variant,
    key: _Key,
    timing: dict[_Key, pd.DataFrame],
    verify: dict[_Key, pd.DataFrame],
    crashed: set[_Key],
) -> Measurement:
    if key in crashed:
        return Measurement(variant, _CRASHED, reason="hipblaslt-bench failed on this variant")
    if key not in timing:
        return Measurement(variant, _NO_SOLUTION, reason="hipblaslt-bench found no solution")
    rows = timing[key]
    rounds_us = tuple(float(us) for us in rows["us"])
    measurement = Measurement(
        variant,
        _TIMED,
        us=statistics.median(rounds_us),
        gflops=float(rows["hipblaslt-Gflops"].median()),
        solution_name=str(rows["solution"].iloc[0]) if "solution" in rows else "",
        kernel_name=str(rows["kernel"].iloc[0]) if "kernel" in rows else "",
        rounds_us=rounds_us,
    )
    if key not in verify:
        measurement.status, measurement.reason = _NO_SOLUTION, "no verification result"
        return measurement
    measurement.error = _validation_error(verify[key].iloc[0])
    if not measurement.error < ctx.err_thr:
        measurement.status = _FAILED_VALIDATION
        measurement.reason = f"validation error {measurement.error:.3g} >= {ctx.err_thr}"
    return measurement


def _time_variants(
    ctx: _Context, aux: Library, size_variants: Sequence[Sequence[Variant]], lib_dir: Path, work_dir: Path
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
        frame, round_crashed = _run_rows(ctx, rows, bench_dir / f"retime_bench_r{number}.yaml", lib_dir)
        timing_frames.append(frame)
        crashed |= round_crashed
    timing_results = pd.concat(timing_frames, ignore_index=True)
    verify_rows = _expand_rows(bench.log.read(verify_file), size_variants)
    verify_results, verify_crashed = _run_rows(ctx, verify_rows, bench_dir / "retime_verify.yaml", lib_dir)
    crashed |= verify_crashed
    timing, verify = _group_by_key(timing_results), _group_by_key(verify_results)

    measured = []
    for row, variants in zip(size_rows, size_variants):
        measured.append(
            {
                v.index: _measure(ctx, v, _row_key({**row, "solution_index": v.index}), timing, verify, crashed)
                for v in variants
            }
        )
    return measured


# ---------------------------------------------------------------------------
# Write-back
# ---------------------------------------------------------------------------


def _default_dropped(state: dict, original: dict, default_solution: dict) -> dict:
    """Drop keys the winner omitted whose value equals the library default, the way TensileLite writes logic."""
    return {
        key: value
        for key, value in state.items()
        if key in original or key not in default_solution or default_solution[key] != value
    }


def _written_solution(chosen: Measurement, original: dict, default_solution: dict) -> dict:
    state = _default_dropped(copy.deepcopy(chosen.variant.state), original, default_solution)
    # The bench prints TensileLite's authoritative names; never keep the old strategy's.
    if chosen.solution_name:
        state["SolutionNameMin"] = chosen.solution_name
    if chosen.kernel_name:
        state["KernelNameMin"] = chosen.kernel_name
    return state


def apply_choice(
    lib: Library,
    size_position: int,
    chosen: Measurement,
    baseline_solution_index: int,
    appended: dict[tuple, int] | None = None,
) -> bool:
    """Point a size at the chosen variant, appending its solution once per winner and pair.

    Args:
        lib: Library to edit in place.
        size_position: Position of the size in ``lib.sizes``.
        chosen: The chosen measurement.
        baseline_solution_index: SolutionIndex of the GA winner.
        appended: Variants already appended, keyed by (winner index, strategy, xcc); share it across
            the sizes of one library.

    Returns:
        Whether the library changed.
    """
    if chosen.variant.baseline:
        return False
    appended = {} if appended is None else appended
    key = (baseline_solution_index, chosen.variant.strategy, chosen.variant.xcc)
    if key not in appended:
        original = next(s for s in lib.solutions if s["SolutionIndex"] == baseline_solution_index)
        state = _written_solution(chosen, original, lib.default_solution or {})
        state["SolutionIndex"] = len(lib.solutions)
        lib.solutions.append(state)
        appended[key] = state["SolutionIndex"]
    size = lib.sizes[size_position]
    size[1][0] = appended[key]
    size[1][1] = chosen.gflops
    return True


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _ratio(baseline: Measurement, measurement: Measurement) -> float | None:
    if baseline.us is None or measurement.us is None:
        return None
    return baseline.us / measurement.us


def _report_row(build: str, lib_name: str, dims: Sequence[int | None], **fields: Any) -> dict:
    row = dict.fromkeys(RETIME_COLUMNS)
    row.update(build=build, lib=lib_name, m=dims[0], n=dims[1], batch_count=dims[2], k=dims[3])
    row.update(fields)
    return row


def _skip_row(build: str, lib_name: str, dims: Sequence[int | None], status: str, reason: str) -> dict:
    return _report_row(build, lib_name, dims, status=status, reason=reason, ga_winner=False, chosen=False)


def _size_rows(
    build: str,
    lib_name: str,
    dims: Sequence[int],
    measurements: Sequence[Measurement],
    chosen: Measurement,
    decision: str,
) -> list[dict]:
    baseline = next(m for m in measurements if m.variant.baseline)
    rows = []
    for m in measurements:
        is_chosen = m is chosen
        rows.append(
            _report_row(
                build,
                lib_name,
                dims,
                strategy=m.variant.strategy,
                xcc=m.variant.xcc,
                solution_index=m.variant.index if m.variant.state is not None else None,
                ga_winner=m.variant.baseline,
                status=m.status,
                reason=m.reason,
                us=m.us,
                rounds_us=";".join(f"{us:.4f}" for us in m.rounds_us),
                gflops=m.gflops,
                error=m.error,
                ratio_vs_ga=_ratio(baseline, m),
                chosen=is_chosen,
                decision=decision if is_chosen else "",
            )
        )
    return rows


def _pair_name(variant: Variant) -> str:
    return f"{variant.strategy}/XCC {variant.xcc}"


def _decision_text(measurements: Sequence[Measurement], chosen: Measurement, decision: str, min_gain: float) -> str:
    baseline = next(m for m in measurements if m.variant.baseline)
    if decision == "switched":
        return f"switched to {_pair_name(chosen.variant)} ({_ratio(baseline, chosen):.3f}x)"
    if decision == "switched_baseline_unusable":
        return f"switched to {_pair_name(chosen.variant)} (baseline {baseline.status})"
    if decision == "kept_nothing_usable":
        return f"kept {_pair_name(baseline.variant)} (nothing usable)"
    others = [m for m in measurements if m.status == _TIMED and not m.variant.baseline]
    if not others or baseline.status != _TIMED:
        return f"kept {_pair_name(baseline.variant)} (no other variant timed)"
    best = min(others, key=lambda m: m.us)
    return f"kept {_pair_name(baseline.variant)} (best {_pair_name(best.variant)} at {_ratio(baseline, best):.3f}x < {min_gain})"


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _unsupported_reason(lib: Library) -> str:
    if lib.format != "dict":
        return "list-format library is not supported"
    if not lib.sizes:
        return "library has no sizes"
    return ""


def _retimable_groups(lib: Library) -> dict[int, list[Variant]]:
    """Variants of every distinct winner that is a generated subtile solution."""
    by_index = {int(s["SolutionIndex"]): s for s in lib.solutions}
    winners = sorted({_winner_index(size) for size in lib.sizes})
    return {
        winner: make_variants(by_index[winner], lib.default_solution or {})
        for winner in winners
        if winner in by_index and is_retimable(by_index[winner])
    }


def _persist(work_dir: Path, rows: list[dict]) -> pd.DataFrame:
    """Write the per-file report and read it back so a fresh run and a skipped re-run return equal frames."""
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "retime.csv"
    pd.DataFrame(rows, columns=RETIME_COLUMNS).to_csv(path, index=False)
    return pd.read_csv(path)


def _retime_library(ctx: _Context, build_dir: Path, yaml_path: Path, work_dir: Path, lib: Library) -> list[dict]:
    build, lib_name = build_dir.name, yaml_path.name
    groups = _retimable_groups(lib)
    rows = [
        _skip_row(build, lib_name, size[0][:4], "skipped", "not a generated subtile solution")
        for size in lib.sizes
        if _winner_index(size) not in groups
    ]
    if not groups:
        return rows

    positions = [p for p, size in enumerate(lib.sizes) if _winner_index(size) in groups]
    all_variants = [v for variants in groups.values() for v in variants]
    lib_dir = build_variant_library(ctx.hipblaslt_path, lambda: _aux_library(lib, groups), all_variants, work_dir)
    aux = _aux_library(lib, groups)
    kept_per_size = [
        [v for v in groups[_winner_index(lib.sizes[p])] if v.state is not None] for p in positions
    ]
    measured = _time_variants(ctx, aux, kept_per_size, lib_dir, work_dir)

    appended: dict[tuple, int] = {}
    changed = 0
    for position, by_index in zip(positions, measured):
        size = lib.sizes[position]
        winner = _winner_index(size)
        measurements = [
            by_index[v.index] if v.state is not None else Measurement(v, _DROPPED, reason=v.reason)
            for v in groups[winner]
        ]
        chosen, decision = choose_variant(measurements, ctx.min_gain)
        dims = size[0][:4]
        logger.info(f"retime {'x'.join(str(d) for d in dims)}: {_decision_text(measurements, chosen, decision, ctx.min_gain)}")
        rows += _size_rows(build, lib_name, dims, measurements, chosen, decision)
        changed += apply_choice(lib, position, chosen, winner, appended)
    if changed:
        lib.dump(yaml_path.parent, name=yaml_path.name)
    n_dropped = sum(v.state is None for v in all_variants)
    logger.info(
        f"retime '{lib_name}': {len(positions)} size(s), {changed} switched, {n_dropped} dropped variant(s)"
    )
    return rows


def _retime_file(ctx: _Context, build_dir: Path, yaml_path: Path) -> pd.DataFrame:
    work_dir = build_dir / "retime" / yaml_path.stem
    report = work_dir / "retime.csv"
    if report.is_file():
        logger.info(f"retime '{yaml_path.name}': already re-timed, using '{report}'")
        return pd.read_csv(report)
    lib = library.load_library(yaml_path)
    unsupported = _unsupported_reason(lib)
    if unsupported:
        logger.info(f"retime '{yaml_path.name}': skipped, {unsupported}")
        return _persist(work_dir, [_skip_row(build_dir.name, yaml_path.name, [None] * 4, "skipped", unsupported)])
    return _persist(work_dir, _retime_library(ctx, build_dir, yaml_path, work_dir, lib))


def _completed_logic_files(input_dir: Path) -> list[tuple[Path, Path]]:
    jobs = []
    for config_path in list_optimization_configs(input_dir):
        build_dir = input_dir / f"build_{Path(config_path).stem}"
        if get_build_state(build_dir) != "completed":
            continue
        jobs += [(build_dir, path) for path in sorted((build_dir / "3_LibraryLogic").glob("*.yaml"))]
    return jobs


def retime_winners(
    hipblaslt_path: str | Path,
    input_dir: str | Path,
    devices: Sequence[int] | None = None,
    err_thr: float = 0.03,
    min_gain: float | None = None,
    rounds: int | None = None,
    report_path: str | Path | None = None,
) -> pd.DataFrame:
    """Re-time every tuned winner at all strategy / XCC pairs and write the fastest back into the logic.

    See the module docstring for the selection rule. Runs on the ``3_LibraryLogic`` files of the
    completed configs, never fails the tune (a file that cannot be re-timed keeps its logic and gets
    an "error" row), and skips files whose ``build_*/retime/<file>/retime.csv`` already exists.

    Args:
        hipblaslt_path: hipBLASLt checkout root.
        input_dir: Optimizations directory that contains the ``build_*`` outputs.
        devices: GPU ids forwarded to hipblaslt-bench.
        err_thr: Maximum validation error of a candidate variant.
        min_gain: Gain a variant needs over the GA winner; None uses RETIME_MIN_GAIN.
        rounds: Interleaved timing rounds; None uses RETIME_ROUNDS.
        report_path: Where to write the report CSV, if given.

    Returns:
        One row per (logic file, size, variant), plus skip rows, with the columns RETIME_COLUMNS.
    """
    input_dir = Path(input_dir)
    min_gain = RETIME_MIN_GAIN if min_gain is None else min_gain
    rounds = RETIME_ROUNDS if rounds is None else rounds
    frames: list[pd.DataFrame] = []
    lock = Lock()

    class RetimeWorker(Worker[tuple[Path, Path]]):
        """Re-time the winners of one logic file."""

        def setup(self) -> None:
            self.build_dir, self.yaml_path = self.item

        def run(self) -> bool:
            ctx = _Context(Path(hipblaslt_path), self.device, err_thr, min_gain, rounds)
            try:
                frame = _retime_file(ctx, self.build_dir, self.yaml_path)
            except Exception as exc:
                logger.warning(f"retime '{self.yaml_path.name}': keeping the GA winners, {exc}")
                frame = pd.DataFrame(
                    [_skip_row(self.build_dir.name, self.yaml_path.name, [None] * 4, "error", str(exc))],
                    columns=RETIME_COLUMNS,
                )
            with lock:
                frames.append(frame)
            return True

        def teardown(self) -> None:
            pass

    jobs = _completed_logic_files(input_dir)
    runner = Runner(items=jobs, worker_impl=RetimeWorker, devices=list(devices) if devices else [0], n_slots=1)
    runner(input_dir / "retime_runner")

    report = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=RETIME_COLUMNS)
    report = report.sort_values(["build", "lib"], kind="stable", ignore_index=True)
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(report_path, index=False)
    return report
