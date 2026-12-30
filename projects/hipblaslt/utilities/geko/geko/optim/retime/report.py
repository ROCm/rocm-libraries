# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rows of the per-file and per-run re-timing reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from geko.optim.retime.decision import Decisions, baseline
from geko.optim.retime.timing import TIMED, Measurement
from geko.optim.retime.variants import Variant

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
    "direct_store_sibling",
    "plain_launch_sibling",
    "seed",
    "status",
    "reason",
    "us",
    "rounds_us",
    "us_bias",
    "us_beta",
    "gflops",
    "error",
    "ratio_vs_ga",
    "chosen",
    "decision",
    "decision_bias",
    "decision_beta",
    "decision_plain_launch",
    "decision_seed_beta",
)


def ratio(base: Measurement, measurement: Measurement) -> float | None:
    """Speed-up of a variant over the GA winner, or None if either has no timing."""
    if base.us is None or measurement.us is None:
        return None
    return base.us / measurement.us


def _pair_name(variant: Variant) -> str:
    suffix = ""
    if variant.sibling:
        suffix = " without DirectStoreEpilogue"
    if variant.plain_launch_sibling:
        suffix = " without PlainLaunch"
    if variant.seed:
        suffix += f" (seed {variant.group})"
    return f"{variant.strategy}/XCC {variant.xcc}{suffix}"


def decision_text(
    measurements: Sequence[Measurement], chosen: Measurement, decision: str, min_gain: float
) -> str:
    """One-line log text of a size decision."""
    base = baseline(measurements)
    if decision == "switched":
        return f"switched to {_pair_name(chosen.variant)} ({ratio(base, chosen):.3f}x)"
    if decision in ("switched_direct_store_off", "switched_plain_launch_off"):
        return f"switched to {_pair_name(chosen.variant)}"
    if decision == "switched_seed_beta":
        return f"switched to {_pair_name(chosen.variant)} (beta 1 launch faster than the tuned kernel's)"
    if decision == "switched_baseline_unusable":
        return f"switched to {_pair_name(chosen.variant)} (baseline {base.status})"
    if decision == "kept_nothing_usable":
        return f"kept {_pair_name(base.variant)} (nothing usable)"
    others = [
        m
        for m in measurements
        if m.status == TIMED and not m.variant.baseline and not m.variant.is_sibling
    ]
    if not others or base.status != TIMED:
        return f"kept {_pair_name(base.variant)} (no other variant timed)"
    best = min(others, key=lambda m: m.us)
    return f"kept {_pair_name(base.variant)} (best {_pair_name(best.variant)} at {ratio(base, best):.3f}x < {min_gain})"


def decision_log(decisions: Decisions) -> str:
    """The notes of the sibling and seed decisions that applied, for the log line of a size."""
    notes = [
        f"{name}: {value}"
        for name, value in (
            ("direct store", decisions.bias or decisions.beta),
            ("plain launch", decisions.plain_launch),
            ("seed beta", decisions.seed_beta),
        )
        if value
    ]
    return f" ({', '.join(notes)})" if notes else ""


def _report_row(build: str, lib_name: str, dims: Sequence[int | None], **fields: Any) -> dict:
    """A report row with every column present."""
    row = dict.fromkeys(RETIME_COLUMNS)
    row.update(build=build, lib=lib_name, m=dims[0], n=dims[1], batch_count=dims[2], k=dims[3])
    row.update(fields)
    return row


def skip_row(
    build: str, lib_name: str, dims: Sequence[int | None], status: str, reason: str
) -> dict:
    """A row for a file or size that is not re-timed."""
    return _report_row(
        build, lib_name, dims, status=status, reason=reason, ga_winner=False, chosen=False
    )


def size_rows(
    build: str,
    lib_name: str,
    dims: Sequence[int],
    measurements: Sequence[Measurement],
    chosen: Measurement,
    decisions: Decisions,
) -> list[dict]:
    """One row per variant of a size, with the chosen one marked and its decision outcomes."""
    base = baseline(measurements)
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
                direct_store_sibling=m.variant.sibling,
                plain_launch_sibling=m.variant.plain_launch_sibling,
                seed=m.variant.seed,
                status=m.status,
                reason=m.reason,
                us=m.us,
                rounds_us=";".join(f"{us:.4f}" for us in m.rounds_us),
                us_bias=m.us_bias,
                us_beta=m.us_beta,
                gflops=m.gflops,
                error=m.error,
                ratio_vs_ga=ratio(base, m),
                chosen=is_chosen,
                decision=decisions.main if is_chosen else "",
                decision_bias=decisions.bias if is_chosen else "",
                decision_beta=decisions.beta if is_chosen else "",
                decision_plain_launch=decisions.plain_launch if is_chosen else "",
                decision_seed_beta=decisions.seed_beta if is_chosen else "",
            )
        )
    return rows


def persist(work_dir: Path, rows: list[dict]) -> pd.DataFrame:
    """Write the per-file report and read it back so a fresh run and a skipped re-run return equal frames."""
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "retime.csv"
    pd.DataFrame(rows, columns=RETIME_COLUMNS).to_csv(path, index=False)
    return pd.read_csv(path)
