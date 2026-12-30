# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Re-time the tuned winners of every completed logic file and write the fastest variants back.

After the Ductile GA picked one winner per problem (``3_LibraryLogic``), each
winner is re-timed at every (TileProcessingStrategy, WorkGroupMappingXCC) pair
of ``RETIME_VARIANTS``, every other parameter unchanged, and the choice is
written back into the logic (selection rule: see ``decision``).

The variants are timed with hipblaslt-bench on one library built by
TensileCreateLibrary from all variants (geko's own ranking metric), not with a
TensileLite client job, because a winner only exists as a library-logic solution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Sequence

import pandas as pd

import geko.library as library
from geko.concurrency.runner import Runner, Worker
from geko.library import Library
from geko.optim.retime.build import aux_library, build_variant_library
from geko.optim.retime.decision import (
    RETIME_BIAS_MAX_LOSS,
    RETIME_MIN_GAIN,
    apply_choice,
    choose_direct_store,
    choose_variant,
)
from geko.optim.retime.report import (
    RETIME_COLUMNS,
    decision_text,
    persist,
    size_rows,
    skip_row,
)
from geko.optim.retime.timing import (
    DROPPED,
    RETIME_ROUNDS,
    Measurement,
    TimingContext,
    has_bias_launch,
    time_variants,
)
from geko.optim.retime.variants import (
    Variant,
    is_retimable,
    make_variants,
    winner_index,
)
from geko.optim.utils import get_build_state, list_optimization_configs

logger = logging.getLogger("GEKO")

# Dimensions of a report row that has no size.
_NO_DIMS = (None,) * 4


@dataclass
class _Context(TimingContext):
    min_gain: float


def _unsupported_reason(lib: Library) -> str:
    if lib.format != "dict":
        return "list-format library is not supported"
    if not lib.sizes:
        return "library has no sizes"
    return ""


def _retimable_groups(lib: Library) -> dict[int, list[Variant]]:
    """Variants of every distinct winner that is a generated subtile solution."""
    by_index = {int(s["SolutionIndex"]): s for s in lib.solutions}
    winners = sorted({winner_index(size) for size in lib.sizes})
    return {
        winner: make_variants(by_index[winner], lib.default_solution or {})
        for winner in winners
        if winner in by_index and is_retimable(by_index[winner])
    }


def _decide_sizes(
    ctx: _Context,
    build: str,
    lib_name: str,
    lib: Library,
    groups: dict[int, list[Variant]],
    positions: list[int],
    measured: list[dict[int, Measurement]],
) -> tuple[list[dict], int]:
    """Choose a variant per measured size and apply it to ``lib``; return the report rows and the switch count."""
    rows: list[dict] = []
    bias = has_bias_launch(lib.problem)
    appended: dict[tuple, int] = {}
    changed = 0
    for position, by_index in zip(positions, measured):
        size = lib.sizes[position]
        winner = winner_index(size)
        measurements = [
            by_index[v.index] if v.state is not None else Measurement(v, DROPPED, reason=v.reason)
            for v in groups[winner]
        ]
        chosen, decision = choose_variant(measurements, ctx.min_gain)
        final, decision_bias = choose_direct_store(
            measurements, chosen, ctx.min_gain, RETIME_BIAS_MAX_LOSS, bias
        )
        if final is not chosen:
            chosen, decision = final, "switched_direct_store_off"
        dims = size[0][:4]
        text = decision_text(measurements, chosen, decision, ctx.min_gain)
        if decision_bias:
            text += f" (direct store: {decision_bias})"
        logger.info(f"retime {'x'.join(str(d) for d in dims)}: {text}")
        rows += size_rows(build, lib_name, dims, measurements, chosen, (decision, decision_bias))
        changed += apply_choice(lib, position, chosen, winner, appended)
    return rows, changed


def _retime_library(
    ctx: _Context, build_dir: Path, yaml_path: Path, work_dir: Path, lib: Library
) -> list[dict]:
    build, lib_name = build_dir.name, yaml_path.name
    groups = _retimable_groups(lib)
    rows = [
        skip_row(build, lib_name, size[0][:4], "skipped", "not a generated subtile solution")
        for size in lib.sizes
        if winner_index(size) not in groups
    ]
    if not groups:
        return rows

    positions = [p for p, size in enumerate(lib.sizes) if winner_index(size) in groups]
    all_variants = [v for variants in groups.values() for v in variants]
    lib_dir = build_variant_library(
        ctx.hipblaslt_path, lambda: aux_library(lib, groups), all_variants, work_dir
    )
    aux = aux_library(lib, groups)
    kept_per_size = [
        [v for v in groups[winner_index(lib.sizes[p])] if v.state is not None] for p in positions
    ]
    measured = time_variants(ctx, aux, kept_per_size, lib_dir, work_dir)

    decided, changed = _decide_sizes(
        ctx, build_dir.name, lib_name, lib, groups, positions, measured
    )
    rows += decided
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
        return persist(
            work_dir, [skip_row(build_dir.name, yaml_path.name, _NO_DIMS, "skipped", unsupported)]
        )
    return persist(work_dir, _retime_library(ctx, build_dir, yaml_path, work_dir, lib))


def _completed_logic_files(input_dir: Path) -> list[tuple[Path, Path]]:
    jobs = []
    for config_path in list_optimization_configs(input_dir):
        build_dir = input_dir / f"build_{Path(config_path).stem}"
        if get_build_state(build_dir) != "completed":
            continue
        jobs += [
            (build_dir, path) for path in sorted((build_dir / "3_LibraryLogic").glob("*.yaml"))
        ]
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
            ctx = _Context(Path(hipblaslt_path), self.device, err_thr, rounds, min_gain)
            try:
                frame = _retime_file(ctx, self.build_dir, self.yaml_path)
            except Exception as exc:
                logger.warning(f"retime '{self.yaml_path.name}': keeping the GA winners, {exc}")
                frame = pd.DataFrame(
                    [
                        skip_row(
                            self.build_dir.name, self.yaml_path.name, _NO_DIMS, "error", str(exc)
                        )
                    ],
                    columns=RETIME_COLUMNS,
                )
            with lock:
                frames.append(frame)
            return True

        def teardown(self) -> None:
            pass

    jobs = _completed_logic_files(input_dir)
    runner = Runner(
        items=jobs, worker_impl=RetimeWorker, devices=list(devices) if devices else [0], n_slots=1
    )
    runner(input_dir / "retime_runner")

    report = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=RETIME_COLUMNS)
    )
    report = report.sort_values(["build", "lib"], kind="stable", ignore_index=True)
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(report_path, index=False)
    return report
