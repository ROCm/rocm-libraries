# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Hardware counters of one conv instance (kernel health layer B).

Runs the instance's launcher (:mod:`.launch`) under the perf harness
(:func:`rocke.benchmark.perf.harness.profile`: ``rocprofv3`` with counter
groups generated for the arch, the derived diagnostics computed from them)
``repeats`` times and reduces every diagnostic to a median and a spread, so a
comparison can tell a change from run-to-run noise. The launcher's numeric
check runs first, in a process of its own; nothing is measured for an
instance that computes the wrong result.

Only the instance's own kernel is selected from the profiled dispatches (its
symbol), and the launcher's warmup dispatches are dropped. A plan with helper
kernels (a dgrad weight transform, a wgrad split-K reduce) launches them too,
but they are not in these numbers.

The numbers are this machine's, at this compiler: they are written to the
output directory and printed, never committed.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from benchmarks.common.conv_health import launch

SCHEMA = "rocke.conv_health.counters/v1"

#: The diagnostics a counters report carries: ``(name, section, kind)``.
#: ``rate`` values are ratios of two counters (compared by their difference);
#: ``count`` values are totals (compared by their ratio).
DIAGNOSTICS: tuple[tuple[str, str, str], ...] = (
    ("lds_bank_conflict_rate", "derived", "rate"),
    ("l2_hit_rate", "derived", "rate"),
    ("busy_fraction", "derived", "rate"),
    ("valu_utilization", "derived", "rate"),
    ("matrix_share", "derived", "rate"),
    ("wait_cycles", "counters", "count"),
    ("lds_insts", "counters", "count"),
    ("busy_cycles", "counters", "count"),
)
KIND = {name: kind for name, _, kind in DIAGNOSTICS}

#: Bank-conflict rate bands for a single report (no comparison).
CONFLICT_BANDS = ((0.0, "none"), (0.02, "low"))


def conflict_scale() -> str:
    """What the bands of :func:`conflict_band` mean, as a report prints them."""
    upper = CONFLICT_BANDS[1][0]
    return (
        "scale of the LDS bank-conflict rate (bank-conflict cycles per active "
        f"LDS cycle): none 0, low up to {upper:.0%}, notable above {upper:.0%}"
    )


def conflict_band(rate: float | None) -> str:
    """``none`` / ``low`` / ``notable`` for an LDS bank-conflict rate."""
    if rate is None:
        return "unknown"
    band = "notable"
    for upper, name in reversed(CONFLICT_BANDS):
        if rate <= upper:
            band = name
    return band


def diagnostics_of(record: Mapping[str, Any]) -> dict[str, float]:
    """The :data:`DIAGNOSTICS` one measurement record carries."""
    out = {}
    for name, section, _ in DIAGNOSTICS:
        value = (record.get(section) or {}).get(name)
        if isinstance(value, (int, float)):
            out[name] = float(value)
    return out


def summarize(samples: Sequence[Mapping[str, float]]) -> dict[str, dict]:
    """Per diagnostic: ``median``, ``spread`` (peak-to-peak, absolute) and
    ``rel_spread`` (peak-to-peak over the median, ``None`` at a zero median)
    over the repeats that carry it."""
    out = {}
    for name, _, kind in DIAGNOSTICS:
        vals = [s[name] for s in samples if name in s]
        if not vals:
            continue
        med = statistics.median(vals)
        spread = max(vals) - min(vals)
        out[name] = {
            "kind": kind,
            "median": med,
            "spread": spread,
            "rel_spread": spread / abs(med) if med else None,
            "n": len(vals),
        }
    return out


def setup(
    instance_id: str,
    *,
    iters: int = 10,
    warmup: int = 3,
    shape: str | None = None,
    tree=None,
) -> dict:
    """Verify ``instance_id`` and describe what will be launched. Returns the
    start of a counters report; ``verify.passed`` False means stop here."""
    if launch.profiler() is None:
        # Without it the perf harness fails later on a missing timing line.
        raise RuntimeError("hardware counters need rocprofv3 on PATH")
    checked = launch.verify(instance_id, tree=tree)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "instance": instance_id,
        "verify": checked,
    }
    if not checked.get("passed"):
        return report
    info = launch.describe_instance(instance_id, tree=tree, shape=shape)
    report.update(
        launch=info,
        iters=iters,
        warmup=warmup,
        shape_arg=shape or _shape_arg(info),
    )
    return report


def sample(
    report: Mapping[str, Any], *, arch: str = "gfx950", tree=None, warn=None
) -> dict:
    """Profile the launcher of a :func:`setup` report once; the measurement record."""
    from rocke.benchmark.perf import harness

    info = report["launch"]
    cmd = launch.launch_command(
        report["instance"],
        iters=report["iters"],
        warmup=report["warmup"],
        shape=report["shape_arg"],
    )
    return harness.profile(
        cmd,
        arch,
        match=info["kernel_symbol"],
        label=report["instance"],
        op=f"conv_{info['direction']}",
        shape=info["shape"],
        warmup=report["warmup"],
        env=launch.launcher_env(tree),
        warn=warn,
    )


def finish(report: dict, records: Sequence[Mapping[str, Any]]) -> dict:
    """Reduce the records of the repeats into the report's diagnostics."""
    report["repeats"] = len(records)
    report["samples"] = [diagnostics_of(r) for r in records]
    report["diagnostics"] = summarize(report["samples"])
    report["resources"] = records[-1].get("resources") if records else None
    report["records"] = list(records)
    return report


def measure(
    instance_id: str,
    *,
    repeats: int = 3,
    iters: int = 10,
    warmup: int = 3,
    shape: str | None = None,
    arch: str = "gfx950",
    tree=None,
    warn=None,
) -> dict:
    """Verify, then profile ``instance_id`` ``repeats`` times. Returns the
    counters report (see :data:`SCHEMA`); ``verify.passed`` False means
    nothing was profiled."""
    report = setup(instance_id, iters=iters, warmup=warmup, shape=shape, tree=tree)
    if not report["verify"].get("passed"):
        return report
    records = [sample(report, arch=arch, tree=tree, warn=warn) for _ in range(repeats)]
    return finish(report, records)


def _shape_arg(info: Mapping[str, Any]) -> str:
    """The launcher's ``--shape`` of the shape ``describe`` chose, so every
    repeat (and a base revision) launches exactly that shape."""
    return ",".join(f"{k}={v}" for k, v in info["shape"].items())


def format_report(report: Mapping[str, Any], scale: bool = True) -> str:
    """Plain-text table of a counters report (printed locally only); with
    ``scale``, the line saying what its bank-conflict band means (a caller
    printing two reports prints it once)."""
    lines = [f"counters: {report['instance']}"]
    v = report.get("verify") or {}
    lines.append(
        f"  verify: {'PASS' if v.get('passed') else 'FAIL'}"
        f" ({v.get('shape', '?')}, {v.get('judged', 'error')} "
        f"{v.get('error', '?')})" + (f" -- {v['why']}" if v.get("why") else "")
    )
    if "diagnostics" not in report:
        return "\n".join(lines)
    info = report["launch"]
    lines.append(f"  kernel: {info['kernel_symbol']}")
    lines.append(f"  shape:  {info['shape']}")
    lines.append(f"  repeats: {report['repeats']}")
    lines.append(f"  {'diagnostic':26s} {'median':>14s} {'spread':>10s}")
    for name, d in report["diagnostics"].items():
        rel = "-" if d["rel_spread"] is None else f"{100 * d['rel_spread']:.1f}%"
        lines.append(f"  {name:26s} {d['median']:14.4g} {rel:>10s}")
    rate = (report["diagnostics"].get("lds_bank_conflict_rate") or {}).get("median")
    lines.append(f"  LDS bank conflicts: {conflict_band(rate)}")
    if scale:
        lines.append(f"  ({conflict_scale()})")
    return "\n".join(lines)
