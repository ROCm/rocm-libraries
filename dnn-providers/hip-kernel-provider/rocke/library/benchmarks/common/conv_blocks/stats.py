# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Ratios, spread and verdicts of the conv block benchmarks.

Pure Python, importable on a host without a device. The arithmetic is that of
:mod:`benchmarks.common.attention_ab_stats` (per-round ratios of arms measured
in a mirrored order, the median, a bootstrap interval of the median, the noise
band of a control arm); this module only adds the two-sided verdict a block
comparison needs and the comparison of two finished runs.

Every constant is a method constant; no measured number lives here.

Terms:

- *ratio to ceiling* of a block: ``t_ceiling / t_block`` per round, so 1.0
  means the block runs at its ceiling and 0.5 at half of it. Higher is better.
- *base ratio* of a changed arm: ``t_head / t_base`` per round. Below 1.0 the
  head is faster.
- *spread*: the interquartile range of the per-round ratios over their median.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from benchmarks.common.attention_ab_stats import (
    BAND_FLOOR,
    CI_HIGH,
    CI_LOW,
    MIN_ROUNDS,
    NOISY_P95,
    bootstrap_medians,
    median,
    paired_ratios,
    percentile,
)

__all__ = [
    "BOOTSTRAP_DRAWS",
    "VERDICTS",
    "ab_verdict",
    "diff_rows",
    "diff_verdict",
    "ratio_summary",
    "row_key",
]

BOOTSTRAP_DRAWS = 2000
VERDICTS = ("faster", "slower", "within noise", "too noisy")


def ratio_summary(
    measurements: Iterable[Mapping[str, Any]],
    arm: str,
    ref: str,
    *,
    seed: int = 0,
) -> dict[str, Any] | None:
    """Median of the per-round ``t_arm / t_ref``, its 95% interval and the
    spread, or ``None`` when no round measured both arms."""
    ratios = paired_ratios(measurements, arm, ref)
    if not ratios:
        return None
    med = median(ratios)
    pool = bootstrap_medians(ratios, BOOTSTRAP_DRAWS, random.Random(seed))
    iqr = percentile(ratios, 75) - percentile(ratios, 25)
    return {
        "median": med,
        "lo": percentile(pool, CI_LOW),
        "hi": percentile(pool, CI_HIGH),
        "spread": iqr / med,
        "rounds": len(ratios),
    }


def ab_verdict(
    change: Mapping[str, Any] | None, control: Mapping[str, Any] | None
) -> tuple[str, float | None]:
    """Verdict of a changed arm against its base, and the noise band used.

    ``change`` and ``control`` are :func:`ratio_summary` results of
    ``t_head / t_base`` and of ``t_control / t_base``, the control being the
    base's own code loaded a second time. The band is how far the control's
    interval reaches from 1.0, never below :data:`BAND_FLOOR`: what two loads
    of one binary differ by in this run. The head is ``faster`` (``slower``)
    when the whole interval of its ratio lies below ``1 - band`` (above
    ``1 + band``). A ratio whose median lies inside the band is ``within
    noise`` when the band is at most :data:`NOISY_P95`, and ``too noisy`` when
    it is wider: the run could not have shown a change of the size the method
    resolves. A median outside the band whose interval still reaches into it
    is ``too noisy`` too: the run measured a change larger than the noise but
    could not confirm it. Fewer than :data:`MIN_ROUNDS` paired rounds are
    always ``too noisy``.
    """
    if change is None or control is None:
        return "too noisy", None
    band = max(BAND_FLOOR, *(abs(control[k] - 1.0) for k in ("median", "lo", "hi")))
    if min(change["rounds"], control["rounds"]) < MIN_ROUNDS:
        return "too noisy", band
    if change["hi"] < 1.0 - band:
        return "faster", band
    if change["lo"] > 1.0 + band:
        return "slower", band
    if band > NOISY_P95 or abs(change["median"] - 1.0) > band:
        return "too noisy", band
    return "within noise", band


def diff_verdict(
    base: Mapping[str, Any] | None, head: Mapping[str, Any] | None
) -> tuple[str, float | None]:
    """Verdict for one block of two separate runs, and ``head / base`` of
    the median ratios to ceiling.

    Each run normalised its block by its own ceiling in its own process, so
    the two medians are comparable although the runs were not interleaved.
    The head is ``faster`` when its whole interval lies above the base's by
    more than :data:`BAND_FLOOR`, ``slower`` in the mirrored case. When the
    intervals do not separate, a run whose own interval is wider than
    :data:`NOISY_P95` (or has fewer than :data:`MIN_ROUNDS` rounds) cannot
    show a difference of that size: ``too noisy``; so is a change of the
    medians larger than :data:`BAND_FLOOR` that the intervals cannot confirm.
    """
    if base is None or head is None:
        return "too noisy", None
    change = head["median"] / base["median"]
    if head["lo"] > base["hi"] * (1.0 + BAND_FLOOR):
        return "faster", change
    if head["hi"] < base["lo"] * (1.0 - BAND_FLOOR):
        return "slower", change
    for run in (base, head):
        width = (run["hi"] - run["lo"]) / run["median"]
        if width > NOISY_P95 or run["rounds"] < MIN_ROUNDS:
            return "too noisy", change
    if abs(change - 1.0) > BAND_FLOOR:
        return "too noisy", change
    return "within noise", change


def row_key(row: Mapping[str, Any]) -> tuple[str, str]:
    """What identifies a result row across runs: the block and its config."""
    return str(row["block"]), str(row["label"])


def _same_code(base: Mapping[str, Any], head: Mapping[str, Any]) -> bool | None:
    """Whether both runs measured the same block IR, when both recorded it."""
    hashes = [
        (run.get("arms") or {}).get("block", {}).get("ir_sha256")
        for run in (base, head)
    ]
    if None in hashes:
        return None
    return hashes[0] == hashes[1]


def diff_rows(
    base_rows: Sequence[Mapping[str, Any]], head_rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Compare two runs row by row (head order, then rows only the base has).

    A row missing from one run, or not ``ok`` in it, is reported with that
    status and no verdict: an unmeasured block is never "within noise".
    """
    base_by_key = {row_key(r): r for r in base_rows}
    head_keys = {row_key(r) for r in head_rows}
    out = []
    for row in head_rows:
        key = row_key(row)
        other = base_by_key.get(key)
        entry: dict[str, Any] = {"block": key[0], "label": key[1]}
        if other is None:
            entry["verdict"] = "only in head"
        elif other.get("status") != "ok" or row.get("status") != "ok":
            entry["verdict"] = (
                f"not compared (base {other.get('status')}, head {row.get('status')})"
            )
        else:
            verdict, change = diff_verdict(
                other.get("ratio_to_ceiling"), row.get("ratio_to_ceiling")
            )
            entry.update(
                verdict=verdict,
                change=change,
                base=other.get("ratio_to_ceiling"),
                head=row.get("ratio_to_ceiling"),
                same_code=_same_code(other, row),
            )
        out.append(entry)
    for row in base_rows:
        key = row_key(row)
        if key not in head_keys:
            out.append({"block": key[0], "label": key[1], "verdict": "only in base"})
    return out
