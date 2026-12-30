# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The ``run`` and ``diff`` commands of the conv block benchmarks.

``run`` exports the block kernels of this tree (and, with ``--base``, the
blocks of another revision built by the same block code), then per block and
config: binds every arm to one set of device buffers, sizes the repetition
count, verifies that each arm's time is its loop, checks every arm
numerically, times the arms in mirrored rounds, checks them again, and
reduces the rounds to ratios. A row whose arm fails a check carries no ratio.

Measured times are printed and written to the output directory only. What
may leave the machine is a ratio: to the ceiling, or to the base.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import stats
from .block_kernels import BLOCKS
from .config import BlockConfig, geometry
from .export import (
    base_worktree,
    export_arms,
    export_from_tree,
    rocke_root_of,
    tree_identity,
)

__all__ = ["RESULT", "format_diff", "format_rows", "load_result", "run", "run_diff"]

RESULT = "conv_blocks.json"
TIMING_METHOD = "block: rocke.runtime.time_launches, mean of back-to-back launches"


def _entry(manifest: Mapping[str, Any], block: str, label: str, role: str):
    for e in manifest["entries"]:
        if (e["block"], e["label"], e["role"]) == (block, label, role):
            return e
    return None


def _arm(label: str, entry: Mapping[str, Any], root: Path, tree: Mapping[str, Any]):
    from .harness import Arm

    return Arm(
        label=label,
        kind=entry["kind"],
        kernel_name=entry["kernel_name"],
        hsaco=(root / entry["hsaco"]).read_bytes(),
        signature=tuple(entry["signature"]),
        ir_sha256=entry["ir_sha256"],
        tree=tree.get("head"),
    )


# Rounds of the short race between the variants of a ceiling, and the share
# of ``sample_ms`` one of its samples fills: enough to rank variants that
# differ by more than the noise, small next to the measurement that follows.
PICK_ROUNDS = 1
PICK_SAMPLE_SHARE = 0.25


def _ceilings(manifest: Mapping[str, Any], block: str, label: str) -> list:
    """Every ceiling entry of ``block`` on ``label``, one per variant."""
    return [
        e
        for e in manifest["entries"]
        if (e["block"], e["label"], e["role"]) == (block, label, "ceiling")
    ]


def _fastest_ceiling(
    block: str,
    geo: Any,
    block_arm: Any,
    candidates: Sequence[Mapping[str, Any]],
    head: tuple[Mapping[str, Any], Path],
    *,
    target_ms: float,
    sample_ms: float,
    seed: int,
) -> tuple[Mapping[str, Any], dict[str, Any]]:
    """The variant of a ceiling that runs fastest against the block, and the
    race: each variant's checked result and median time over the block's.

    Variants whose numeric check fails never win. The block is in the race
    so every variant is ranked by its paired ratio to the same arm."""
    from .harness import Bench

    manifest, root = head
    arms = [block_arm] + [
        _arm(e["variant"], e, root, manifest["tree"]) for e in candidates
    ]
    bench = Bench(block, geo, arms, seed=seed)
    try:
        bench.calibrate(block_arm, target_ms)
        checks = {a.label: bench.check(a)["pass"] for a in arms[1:]}
        meas = bench.measure(PICK_ROUNDS, sample_ms * PICK_SAMPLE_SHARE)
    finally:
        bench.close()
    race = {}
    for arm in arms[1:]:
        summary = stats.ratio_summary(meas, arm.label, "block", seed=seed)
        race[arm.label] = {
            "check": checks[arm.label],
            "over_block": None if summary is None else summary["median"],
        }
    ranked = sorted(
        (r["over_block"], tag)
        for tag, r in race.items()
        if r["check"] and r["over_block"] is not None
    )
    best = ranked[0][1] if ranked else candidates[0]["variant"]
    return next(e for e in candidates if e["variant"] == best), race


def _run_row(
    block: str,
    config: BlockConfig,
    arch: str,
    head: tuple[Mapping[str, Any], Path],
    base: tuple[Mapping[str, Any], Path] | None,
    *,
    rounds: int,
    target_ms: float,
    sample_ms: float,
    seed: int,
) -> dict[str, Any]:
    """Check and time one block on one config; see the module docstring."""
    from .harness import Bench

    row: dict[str, Any] = {
        "block": block,
        "label": config.label,
        "config": config.to_json(),
        "ceiling": BLOCKS[block].ceiling_name,
    }
    head_manifest, head_dir = head
    ceilings = _ceilings(head_manifest, block, config.label)
    usable = [e for e in ceilings if e["status"] == "ok"]
    entries = {
        "block": _entry(head_manifest, block, config.label, "block"),
        "ceiling": (usable or ceilings or [None])[0],
    }
    if base is not None:
        entries["base"] = _entry(base[0], block, config.label, "block")
    for label, entry in entries.items():
        if entry is None or entry["status"] != "ok":
            status = "missing" if entry is None else entry["status"]
            reason = "" if entry is None else entry.get("reason", "")
            row.update(status=status, reason=f"{label} arm: {reason}")
            return row

    block_arm = _arm("block", entries["block"], head_dir, head_manifest["tree"])
    if len(usable) > 1:
        # The ceiling is the fastest of its variants on this config.
        try:
            entries["ceiling"], row["ceiling_race"] = _fastest_ceiling(
                block,
                geometry(config, arch),
                block_arm,
                usable,
                head,
                target_ms=target_ms,
                sample_ms=sample_ms,
                seed=seed,
            )
        except Exception as exc:  # noqa: BLE001 - one row's failure is recorded
            row.update(status="error", reason=f"ceiling race: {exc}")
            return row
        row["ceiling_variant"] = entries["ceiling"]["variant"]
    arms = [
        block_arm,
        _arm("ceiling", entries["ceiling"], head_dir, head_manifest["tree"]),
    ]
    if base is not None:
        # The control is the base's code object loaded a second time.
        arms.append(_arm("base", entries["base"], base[1], base[0]["tree"]))
        arms.append(_arm("control", entries["base"], base[1], base[0]["tree"]))
    row["arms"] = {
        a.label: {"kernel": a.kernel_name, "ir_sha256": a.ir_sha256, "tree": a.tree}
        for a in arms
    }

    bench = Bench(block, geometry(config, arch), arms, seed=seed)
    try:
        workload = bench.calibrate(arms[0], target_ms)
        row["workload"] = workload.to_json()
        loop = {a.label: bench.loop_share(a) for a in arms}
        pre = {a.label: bench.check(a) for a in arms}
        row.update(loop_share=loop, check_pre=pre)
        if not all(c["pass"] for c in pre.values()):
            row["status"] = "check_failed"
            return row
        if not all(s["pass"] for s in loop.values()):
            row["status"] = "not_loop_bound"
            return row
        row["measurements"] = bench.measure(rounds, sample_ms)
        row["check_post"] = {a.label: bench.check(a) for a in arms}
        if not all(c["pass"] for c in row["check_post"].values()):
            row["status"] = "check_failed"
            return row
    except Exception as exc:  # noqa: BLE001 - one row's failure is recorded, not fatal
        row.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        return row
    finally:
        bench.close()

    row["status"] = "ok"
    row["ratio_to_ceiling"] = stats.ratio_summary(
        row["measurements"], "ceiling", "block", seed=seed
    )
    if base is not None:
        change = stats.ratio_summary(row["measurements"], "block", "base", seed=seed)
        control = stats.ratio_summary(row["measurements"], "control", "base", seed=seed)
        verdict, band = stats.ab_verdict(change, control)
        row.update(
            base_ratio=change,
            control_ratio=control,
            noise_band=band,
            verdict=verdict,
            same_code=arms[0].ir_sha256 == arms[2].ir_sha256,
        )
    return row


def run(
    *,
    arch: str,
    configs: Sequence[BlockConfig],
    blocks: Sequence[str],
    out_dir: Path,
    base_ref: str | None = None,
    base_tree: Path | None = None,
    rounds: int = stats.MIN_ROUNDS,
    target_ms: float = 2.0,
    sample_ms: float = 20.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Run ``blocks`` on ``configs`` and write the result under ``out_dir``."""
    from rocke.runtime.hip_module import get_device_arch

    device_arch = get_device_arch()
    if device_arch != arch:
        raise SystemExit(
            f"conv blocks for {arch} need a {arch} device; this one is {device_arch}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    head_dir = out_dir / "head"
    head = (export_arms(configs, blocks, arch, head_dir), head_dir)

    base = None
    base_dir = out_dir / "base"
    if base_ref is not None:
        with base_worktree(base_ref) as tree:
            base = (export_from_tree(tree, configs, blocks, arch, base_dir), base_dir)
        base[0]["ref"] = base_ref
    elif base_tree is not None:
        root = rocke_root_of(base_tree)
        base = (export_from_tree(root, configs, blocks, arch, base_dir), base_dir)

    rows = []
    for config in configs:
        for block in blocks:
            row = _run_row(
                block,
                config,
                arch,
                head,
                base,
                rounds=rounds,
                target_ms=target_ms,
                sample_ms=sample_ms,
                seed=seed,
            )
            rows.append(row)
            print(format_rows([row], header=len(rows) == 1), flush=True)
    result = {
        "tool": "conv_blocks",
        "arch": arch,
        "tree": tree_identity(rocke_root_of()),
        "base": None if base is None else {"ref": base_ref, **base[0]["tree"]},
        "timing": {
            "method": TIMING_METHOD,
            "rounds": rounds,
            "target_ms": target_ms,
            "sample_ms": sample_ms,
        },
        "rows": rows,
    }
    (out_dir / RESULT).write_text(json.dumps(result, indent=1) + "\n")
    return result


# ---------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------


def _ratio(summary: Mapping[str, Any] | None) -> str:
    if summary is None:
        return "-"
    return f"{summary['median']:.3f} [{summary['lo']:.3f}, {summary['hi']:.3f}]"


def format_rows(rows: Sequence[Mapping[str, Any]], header: bool = True) -> str:
    """The run table: block, config, ratio to ceiling with its interval,
    spread, and (with a base) the ratio to the base with the verdict."""
    lines = []
    if header:
        lines.append(
            f"{'block':15s} {'ratio to ceiling [95%]':24s} {'spread':>7s}  "
            f"{'head/base time [95%]':24s} {'verdict':13s} config"
        )
    for row in rows:
        if row.get("status") != "ok":
            detail = f"{row.get('status')}: {row.get('reason', '')}".strip(": ")
            lines.append(f"{row['block']:15s} {detail[:70]:70s} {row['label']}")
            continue
        r = row["ratio_to_ceiling"]
        base = _ratio(row.get("base_ratio")) if "base_ratio" in row else "-"
        verdict = row.get("verdict", "-")
        if row.get("same_code"):
            verdict += " (same IR)"
        variant = f" ({row['ceiling_variant']})" if row.get("ceiling_variant") else ""
        lines.append(
            f"{row['block']:15s} {_ratio(r):24s} {100 * r['spread']:6.2f}%  "
            f"{base:24s} {verdict:13s} {row['label']}{variant}"
        )
    return "\n".join(lines)


def load_result(path: Path) -> dict[str, Any]:
    """Read a run's result from its output directory (or the file itself)."""
    file = path / RESULT if path.is_dir() else path
    return json.loads(file.read_text())


def format_diff(entries: Sequence[Mapping[str, Any]]) -> str:
    """The diff table: per block the two ratios to ceiling and the verdict."""
    header = (
        f"{'block':15s} {'base ratio [95%]':24s} {'head ratio [95%]':24s} "
        f"{'head/base':>9s}  {'verdict':13s} config"
    )
    lines = [header]
    for e in entries:
        change = f"{e['change']:.3f}" if e.get("change") is not None else "-"
        verdict = e["verdict"]
        if e.get("same_code"):
            verdict += " (same IR)"
        lines.append(
            f"{e['block']:15s} {_ratio(e.get('base')):24s} {_ratio(e.get('head')):24s} "
            f"{change:>9s}  {verdict:13s} {e['label']}"
        )
    return "\n".join(lines)


def run_diff(base_dir: Path, head_dir: Path) -> int:
    """Compare two finished runs. Exit code 0 when every block is faster or
    within noise, 3 when the only other verdict is ``too noisy``, 1 when a
    block got slower or could not be compared, 2 on runs of different archs."""
    base, head = load_result(base_dir), load_result(head_dir)
    if base["arch"] != head["arch"]:
        print(
            f"runs are of different archs: {base['arch']} and {head['arch']}",
            file=sys.stderr,
        )
        return 2
    entries = stats.diff_rows(base["rows"], head["rows"])
    print(format_diff(entries))
    verdicts = {e["verdict"] for e in entries}
    if verdicts <= {"faster", "within noise"}:
        return 0
    return 3 if verdicts <= {"faster", "within noise", "too noisy"} else 1
