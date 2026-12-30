# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Re-time the tuned winners of every completed logic file and write the fastest variants back.

After the Ductile GA picked one winner per problem (``3_LibraryLogic``), each
winner is re-timed at every (TileProcessingStrategy, WorkGroupMappingXCC) pair
of ``RETIME_VARIANTS``, every other parameter unchanged, and the choice is
written back into the logic (selection rule: see ``decision``). With ``seed_logic`` the
shipped solutions of the same sizes also compete as candidates (see ``seeds``).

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
from geko.library import Library, operations
from geko.optim.retime.build import aux_library, build_variant_library
from geko.optim.retime.decision import RETIME_MIN_GAIN, apply_choice, decide
from geko.optim.retime.report import (
    RETIME_COLUMNS,
    decision_log,
    decision_text,
    persist,
    size_rows,
    skip_row,
)
from geko.optim.retime.seeds import seed_groups
from geko.optim.retime.timing import (
    DROPPED,
    RETIME_ROUNDS,
    Measurement,
    TimingContext,
    gate_launch,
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
    seed_libs: Sequence[Library] = ()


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
    size_variants: list[list[Variant]],
    positions: list[int],
    measured: list[dict[int, Measurement]],
) -> tuple[list[dict], int]:
    """Choose a variant per measured size and apply it to ``lib``; return the report rows and the switch count."""
    rows: list[dict] = []
    gate = gate_launch(lib.problem)
    appended: dict[tuple, int] = {}
    changed = 0
    for position, variants, by_index in zip(positions, size_variants, measured):
        size = lib.sizes[position]
        measurements = [
            by_index[v.index] if v.state is not None else Measurement(v, DROPPED, reason=v.reason)
            for v in variants
        ]
        chosen, decisions = decide(measurements, ctx.min_gain, gate)
        dims = size[0][:4]
        text = decision_text(measurements, chosen, decisions.main, ctx.min_gain)
        logger.info(f"retime {'x'.join(str(d) for d in dims)}: {text}{decision_log(decisions)}")
        rows += size_rows(build, lib_name, dims, measurements, chosen, decisions)
        changed += apply_choice(lib, position, chosen, winner_index(size), appended)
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
    seeds, seeds_by_position = seed_groups(lib, positions, ctx.seed_libs)
    all_variants = [v for variants in (*groups.values(), *seeds.values()) for v in variants]
    lib_dir = build_variant_library(
        ctx.hipblaslt_path, lambda: aux_library(lib, groups, seeds), all_variants, work_dir
    )
    aux = aux_library(lib, groups, seeds)
    size_variants = [
        groups[winner_index(lib.sizes[p])]
        + [v for group in seeds_by_position.get(p, []) for v in seeds[group]]
        for p in positions
    ]
    kept_variants = [[v for v in variants if v.state is not None] for variants in size_variants]
    measured = time_variants(ctx, aux, kept_variants, lib_dir, work_dir)

    decided, changed = _decide_sizes(
        ctx, build_dir.name, lib_name, lib, size_variants, positions, measured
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
        if ctx.seed_libs:
            logger.warning(
                f"retime '{yaml_path.name}': the cached result was produced without regard to the current seed "
                f"logic; delete '{report}' to re-time with seeds"
            )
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
    seed_logic: str | Path | None = None,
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
        seed_logic: Directory of shipped logic files whose solutions of the same sizes compete as
            PlainLaunch seed candidates (plain problems only); None adds no seeds.

    Returns:
        One row per (logic file, size, variant), plus skip rows, with the columns RETIME_COLUMNS.
    """
    input_dir = Path(input_dir)
    min_gain = RETIME_MIN_GAIN if min_gain is None else min_gain
    rounds = RETIME_ROUNDS if rounds is None else rounds
    seed_libs = list(operations.load_collection(seed_logic)) if seed_logic is not None else []
    frames: list[pd.DataFrame] = []
    lock = Lock()

    class RetimeWorker(Worker[tuple[Path, Path]]):
        """Re-time the winners of one logic file."""

        def setup(self) -> None:
            self.build_dir, self.yaml_path = self.item

        def run(self) -> bool:
            ctx = _Context(Path(hipblaslt_path), self.device, err_thr, rounds, min_gain, seed_libs)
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
