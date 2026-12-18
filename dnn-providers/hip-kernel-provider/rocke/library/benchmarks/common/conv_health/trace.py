# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Where one conv instance spends its cycles, by phase (kernel health layer C).

Captures an instruction trace (``rocprofv3 --att``) of the instance's own
kernel with the existing capture tool
(``dsl_docs/optimization/utilities/tools/wavescope/capture_wavescope_trace.py``:
decoder preflight, ``ROCKE_DEBUG_LOC=1`` so instructions map to the Python
that emitted them, and the inlining call stack recovered into
``inline_frames.json``), reads each decoded dispatch's per-instruction
listing (``code.json``), classifies the instructions into phases
(:mod:`.phases`, from the same listing) and folds the cycles and stall cycles
by phase:

* ``cycle_share``: the share of the traced cycles (``Latency``, which
  includes stalls) charged to each phase;
* ``stall_share``: the share of the traced cycles each phase spent stalled
  (``Stall``); ``load-wait`` is the part of the load phase's stalls spent in
  ``s_waitcnt``;
* the top stall sites, each with its instruction, phase, share of all stall
  cycles, and the Python lines that emitted it: the innermost one, and the
  closest one in the kernel library's own code (the helper's caller), from
  the inline frames.

What a trace is and is not (repeated in every report):

* it covers the waves of one compute unit, over a few dispatches, and the
  tracing itself slows the waves down: read shares, never absolute times;
* loads are asynchronous: a load instruction issues quickly and its cost
  shows up later as stall cycles at the wait that consumes it, so slow
  memory reads as a high load-wait share, not as cycles on the loads;
* the ``Latency`` and ``Stall`` columns are totals over every execution
  of an instruction (all waves, all loop iterations), not averages;
* phases do not add up to the kernel's time when they overlap (a wave
  waits while another computes); the shares say where the traced waves
  were, not what would get faster.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.common.conv_health import launch
from benchmarks.common.conv_health import phases as ph

SCHEMA = "rocke.conv_health.phases/v1"

CAVEATS = (
    (
        "A trace covers the waves of one compute unit over a few dispatches and "
        "slows them down: read shares, not absolute times."
    ),
    (
        "Loads are asynchronous: their cost appears as stall cycles at the wait "
        "that consumes them (load-wait), not on the load instructions."
    ),
    (
        "Cycle and stall columns are totals over every execution of an "
        "instruction, not averages."
    ),
    (
        "Phases overlap across waves; the shares say where the traced waves were, "
        "not what would get faster (confirm with a whole-kernel A/B)."
    ),
)

#: Column order of a ``code.json`` row (``header`` in the file says the same).
_COL = {
    "isa": 0,
    "source": 3,
    "codeobj": 4,
    "addr": 5,
    "hit": 6,
    "cycles": 7,
    "stall": 8,
}

#: Wave-state names of the decoder's per-wave timeline (state % 5).
_WAVE_STATES = ("empty", "idle", "exec", "wait", "stall")

TOP_SITES = 8


# --------------------------------------------------------------------------- capture


def capture_tool() -> Path:
    """The ATT capture wrapper of the platform's profiling utilities."""
    from rocke.assets import dsl_docs_dir

    return (
        dsl_docs_dir()
        / "optimization"
        / "utilities"
        / "tools"
        / "wavescope"
        / "capture_wavescope_trace.py"
    )


def find_decoder() -> Path | None:
    """The directory of ``librocprof-trace-decoder.so``:
    ``ROCPROF_TRACE_DECODER_LIB``, the ROCm install, or a ROCm Python SDK
    package on this interpreter's path."""
    name = "librocprof-trace-decoder.so"
    override = os.environ.get("ROCPROF_TRACE_DECODER_LIB")
    cands = [Path(override)] if override else []
    for root in (os.environ.get("ROCM_PATH"), os.environ.get("ROCM_HOME"), "/opt/rocm"):
        if root:
            cands.append(Path(root) / "lib")
    import importlib.util

    for pkg in ("_rocm_sdk_devel", "_rocm_sdk_core"):
        spec = importlib.util.find_spec(pkg)
        if spec is not None and spec.submodule_search_locations:
            cands += [Path(p) / "lib" for p in spec.submodule_search_locations]
    for c in cands:
        if c.is_file():
            return c.parent
        if (c / name).is_file():
            return c
    return None


def capture(
    instance_id: str,
    out_dir: Path,
    *,
    kernel_symbol: str,
    shape: str | None = None,
    iters: int = 5,
    warmup: int = 1,
    iteration_range: str = "[1-6]",
    tree=None,
) -> list[Path]:
    """Trace the instance's kernel; return the decoded dispatch folders."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = {}
    decoder = find_decoder()
    if decoder is not None:
        extra["ROCPROF_TRACE_DECODER_LIB"] = str(decoder)
    cmd = [
        sys.executable,
        str(capture_tool()),
        "--output-dir",
        str(out_dir),
        "--kernel-regex",
        "^" + re.escape(kernel_symbol) + "$",
        "--iteration-range",
        iteration_range,
        "--",
        *launch.launch_command(instance_id, iters=iters, warmup=warmup, shape=shape),
    ]
    proc = subprocess.run(
        cmd,
        check=False,
        env=launch.launcher_env(tree, **extra),
        cwd=launch.library_root(tree),
        capture_output=True,
        text=True,
    )
    (out_dir / "capture.log").write_text(proc.stdout + proc.stderr)
    dispatches = sorted(
        out_dir.glob("capture-*/ui_output_*_dispatch_*"), key=_dispatch_number
    )
    if proc.returncode != 0 or not dispatches:
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-8:])
        raise RuntimeError(f"trace capture failed (exit {proc.returncode}):\n{tail}")
    return [d for d in dispatches if (d / "code.json").is_file()]


# --------------------------------------------------------------------------- reading


def read_listing(dispatch: Path) -> list[list]:
    """The rows of a decoded dispatch's ``code.json``."""
    return json.loads((Path(dispatch) / "code.json").read_text())["code"]


def read_wave_states(dispatch: Path) -> dict[str, int]:
    """Cycles of the traced waves in each state (``exec``, ``wait``, ``stall``, ...)."""
    totals = dict.fromkeys(_WAVE_STATES, 0)
    for wf in Path(dispatch).glob("se*_sm*_sl*_wv*.json"):
        for state, duration in json.loads(wf.read_text())["wave"]["timeline"]:
            totals[_WAVE_STATES[state % 5]] += duration
    return totals


def read_inline_frames(dispatch: Path) -> dict[int, list[tuple[str, int, str]]]:
    """Address -> inlining call stack ``[(file, line, function), ...]``,
    outermost first, from ``inline_frames.json`` (empty when absent)."""
    path = Path(dispatch) / "inline_frames.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    funcs, files = data.get("functions", []), data.get("files", [])
    out = {}
    for key, stack in (data.get("stacks") or {}).items():
        addr = int(key.rsplit(":", 1)[1])
        out[addr] = [
            (files[f] if f >= 0 else "", line, funcs[fn]) for fn, f, line, _ in stack
        ]
    return out


def short_path(path: str) -> str:
    """A source path relative to the ``rocke`` tree (no checkout location)."""
    path = path.replace("\\", "/")
    for marker in ("/library/", "/platform/python/"):
        if marker in path:
            return path[path.index(marker) + 1 :]
    return Path(path).name if path else ""


def _kernel_line(stack: Sequence[tuple[str, int, str]], innermost: str) -> str:
    """The closest call site in the kernel library's own code
    (``library/kernels``): the line of the kernel that called the helper
    which emitted the instruction, or the instruction's own line when the
    kernel code emitted it directly."""
    if "/library/kernels/" in innermost.replace("\\", "/"):
        path, _, line = innermost.rpartition(":")
        return f"{short_path(path)}:{line}"
    for file, line, _ in reversed(stack):
        if "/library/kernels/" in file.replace("\\", "/"):
            return f"{short_path(file)}:{line}"
    return ""


# --------------------------------------------------------------------------- folding


def fold(
    rows: Iterable[Sequence],
    phase_map: ph.PhaseMap | None = None,
    frames: Mapping[int, list] | None = None,
    *,
    top: int = TOP_SITES,
) -> dict:
    """Fold one dispatch's listing by phase.

    ``rows`` are ``code.json`` rows; ``phase_map`` defaults to classifying
    the listing itself. Returns shares (never absolute cycles): per phase
    ``cycle_share`` and ``stall_share`` (of all traced cycles),
    ``stall_split`` (of all stall cycles), the load-wait share, and the
    ``top`` stall sites.
    """
    rows = [
        r for r in rows if r[_COL["isa"]] and not str(r[_COL["isa"]]).startswith(";")
    ]
    if phase_map is None:
        phase_map = ph.classify_instructions(
            ph.parse_listing((r[_COL["addr"]], r[_COL["isa"]]) for r in rows)
        )
    by_addr = phase_map.by_address()
    frames = frames or {}
    cycles: Counter = Counter()
    stalls: Counter = Counter()
    load_wait = 0
    unclassified = 0
    sites = []
    for r in rows:
        addr = int(r[_COL["addr"]])
        c = by_addr.get(addr)
        cyc, stl = float(r[_COL["cycles"]] or 0), float(r[_COL["stall"]] or 0)
        if c is None:
            unclassified += cyc
            continue
        cycles[c.phase] += cyc
        stalls[c.phase] += stl
        if c.phase == ph.LOAD and c.kind == "wait":
            load_wait += stl
        if stl:
            source = str(r[_COL["source"]] or "")
            sites.append(
                {
                    "addr": addr,
                    "instruction": str(r[_COL["isa"]]).strip(),
                    "phase": c.phase,
                    "kind": c.kind,
                    "rule": c.rule,
                    "sure": c.sure,
                    "source": short_path(source),
                    "kernel_line": _kernel_line(frames.get(addr, []), source),
                    "stall": stl,
                }
            )
    total = sum(cycles.values()) + unclassified
    total_stall = sum(stalls.values())
    sites.sort(key=lambda s: -s["stall"])
    for s in sites:
        s["stall_share"] = s.pop("stall") / total_stall if total_stall else 0.0
    mapped = sum(1 for r in rows if r[_COL["source"]])
    return {
        "cycle_share": {p: cycles[p] / total if total else 0.0 for p in ph.PHASES},
        "stall_share": {p: stalls[p] / total if total else 0.0 for p in ph.PHASES},
        "stall_split": {
            p: stalls[p] / total_stall if total_stall else 0.0 for p in ph.PHASES
        },
        "stall_of_cycles": total_stall / total if total else 0.0,
        "load_wait_share": load_wait / total if total else 0.0,
        "unclassified_share": unclassified / total if total else 0.0,
        "source_mapped": mapped / len(rows) if rows else 0.0,
        "static": phase_map.summary(),
        "top_sites": sites[:top],
    }


def site_key(site: Mapping[str, Any]) -> str:
    """What identifies a stall site across two builds (addresses move): its
    phase, opcode and the kernel line that emitted it when known."""
    opcode = site["instruction"].split(" ", 1)[0]
    where = site.get("kernel_line") or site.get("source") or "?"
    return f"{site['phase']}: {opcode} at {where}"


def combine(folds: Sequence[Mapping[str, Any]]) -> dict:
    """Median and spread (peak-to-peak) of each share over the traced
    dispatches, and the stall sites of the median dispatch."""
    out: dict[str, Any] = {"dispatches": len(folds)}
    for section in ("cycle_share", "stall_share", "stall_split"):
        out[section] = {}
        for p in ph.PHASES:
            vals = [f[section][p] for f in folds]
            out[section][p] = {
                "median": statistics.median(vals),
                "spread": max(vals) - min(vals),
            }
    for key in ("load_wait_share", "stall_of_cycles", "source_mapped"):
        vals = [f[key] for f in folds]
        out[key] = {"median": statistics.median(vals), "spread": max(vals) - min(vals)}
    # Sites: summed share over dispatches, keyed across them.
    merged: dict[str, dict] = {}
    shares: dict[str, list] = defaultdict(list)
    for f in folds:
        for s in f["top_sites"]:
            k = site_key(s)
            merged.setdefault(k, dict(s))
            shares[k].append(s["stall_share"])
    for k, s in merged.items():
        s["stall_share"] = sum(shares[k]) / len(folds)
        s["key"] = k
    out["top_sites"] = sorted(merged.values(), key=lambda s: -s["stall_share"])[
        :TOP_SITES
    ]
    out["static"] = folds[0]["static"] if folds else None
    return out


def _dispatch_number(path: Path) -> int:
    return int(Path(path).name.rsplit("_", 1)[1])


#: Traced dispatches dropped from the front: the first launch runs on cold
#: caches and with its code freshly loaded, and its shares differ from the
#: rest by more than the warm launches differ among themselves.
COLD_DISPATCHES = 1


def analyze(dispatches: Sequence[Path]) -> dict:
    """Fold every decoded dispatch folder but the cold first one(s) and
    combine them."""
    dispatches = sorted(dispatches, key=_dispatch_number)
    dropped = COLD_DISPATCHES if len(dispatches) > COLD_DISPATCHES + 1 else 0
    dispatches = dispatches[dropped:]
    folds = []
    states = Counter()
    for d in dispatches:
        folds.append(fold(read_listing(d), frames=read_inline_frames(d)))
        states.update(read_wave_states(d))
    combined = combine(folds)
    total = sum(states.values()) or 1
    combined["wave_states"] = {k: v / total for k, v in states.items()}
    combined["per_dispatch"] = folds
    combined["cold_dispatches_dropped"] = dropped
    return combined


def measure(
    instance_id: str,
    out_dir: Path,
    *,
    shape: str | None = None,
    tree=None,
) -> dict:
    """Verify, trace and fold one instance. Returns the phases report (see
    :data:`SCHEMA`); ``verify.passed`` False means nothing was traced."""
    if shutil.which("rocprofv3") is None or find_decoder() is None:
        raise RuntimeError(
            "an instruction trace needs rocprofv3 on PATH and the trace decoder "
            "(librocprof-trace-decoder.so): set ROCPROF_TRACE_DECODER_LIB to "
            "its directory"
        )
    checked = launch.verify(instance_id, tree=tree)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "instance": instance_id,
        "verify": checked,
        "caveats": list(CAVEATS),
    }
    if not checked.get("passed"):
        return report
    info = launch.describe_instance(instance_id, tree=tree, shape=shape)
    shape = shape or ",".join(f"{k}={v}" for k, v in info["shape"].items())
    report["launch"] = info
    dispatches = capture(
        instance_id,
        Path(out_dir) / "trace",
        kernel_symbol=info["kernel_symbol"],
        shape=shape,
        tree=tree,
    )
    report["trace_dirs"] = [str(d) for d in dispatches]
    report.update(analyze(dispatches))
    return report


def format_report(report: Mapping[str, Any]) -> str:
    """Plain-text summary of a phases report: shares only."""
    lines = [f"phases: {report['instance']}"]
    v = report.get("verify") or {}
    lines.append(
        f"  verify: {'PASS' if v.get('passed') else 'FAIL'} {v.get('why', '')}"
    )
    if "cycle_share" not in report:
        return "\n".join(lines)
    lines.append(
        f"  dispatches traced: {report['dispatches']}, source-mapped "
        f"{100 * report['source_mapped']['median']:.0f}% of instructions"
    )
    lines.append(f"  {'phase':14s} {'cycles':>8s} {'stalled':>8s} {'of stalls':>10s}")
    for p in ph.PHASES:
        c = report["cycle_share"][p]["median"]
        s = report["stall_share"][p]["median"]
        sp = report["stall_split"][p]["median"]
        lines.append(f"  {p:14s} {100 * c:7.1f}% {100 * s:7.1f}% {100 * sp:9.1f}%")
    lines.append(
        f"  load-wait share {100 * report['load_wait_share']['median']:.1f}% of cycles; "
        f"stalled {100 * report['stall_of_cycles']['median']:.1f}% of cycles"
    )
    ws = report.get("wave_states") or {}
    lines.append(
        "  wave states: " + "  ".join(f"{k} {100 * v:.1f}%" for k, v in ws.items() if v)
    )
    lines.append("  top stall sites (share of all stall cycles):")
    for s in report["top_sites"]:
        where = s.get("kernel_line") or ""
        src = s.get("source") or ""
        lines.append(
            f"    {100 * s['stall_share']:5.1f}%  {s['phase']:13s} {s['instruction'][:48]:48s}"
            f"  {src}" + (f"  <- {where}" if where and where != src else "")
        )
    lines.append("  caveats:")
    lines += [f"    - {c}" for c in report["caveats"]]
    return "\n".join(lines)
