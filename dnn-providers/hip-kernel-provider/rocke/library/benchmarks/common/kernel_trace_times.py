# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Replace a ``--timing kernels`` sweep's times with kernel-trace sums.

``--timing kernels`` measures, in process, the sum of the GPU durations of
every kernel and fill one call launches (see
:mod:`rocke.runtime.kernel_timing`). Those durations come from HIP events,
which put a small fixed cost on every launch -- and a larger one on a fill,
which has no event-carrying launch. A kernel trace has neither: it reads each
dispatch's own begin and end timestamps, and it is how MIOpen's kernels are
timed in a like-for-like comparison. This tool runs a sweep under
``rocprofv3 --kernel-trace --marker-trace`` and rewrites its result rows with
the trace's numbers::

    python -m benchmarks.common.kernel_trace_times -- \\
        python -m benchmarks.common.benchmark_implicit_gemm_conv \\
            --run-from-cache CACHE --fast-rank --timing kernels \\
            --miopen-file cases.txt --results rows.jsonl

Every timed call of a ``kernels`` sweep is a ROCTx range named after its case
key and kernel label; a call's time is the sum of the durations of the kernels
that ran inside its range (the sweep drains before closing it), and a row's
time is the median over its calls. The in-process number is kept in the row as
``ms_events``; ``kernel_trace`` says the trace replaced it. Only the
``--fast-rank`` path names its timed calls, so run the sweep with it; a row
the trace has no time for keeps its in-process number. ``--apply DIR``
re-reads an existing trace directory instead of running anything.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple

#: Must match :data:`rocke.runtime.kernel_timing.TRACE_PREFIX` (not imported:
#: this module only parses files and must not load the HIP runtime).
TRACE_PREFIX = "rocke-kt|"


def call_sums(
    ranges: Sequence[Tuple[str, int, int]],
    kernels: Sequence[Tuple[int, int]],
) -> Dict[str, List[float]]:
    """Per tag, the summed kernel durations (ms) of each of its ranges.

    ``ranges`` are ``(name, start_ns, end_ns)`` marker ranges, ``kernels``
    ``(start_ns, end_ns)`` dispatches of the same process. A kernel belongs
    to a range when it starts and ends inside it. Ranges whose name lacks
    :data:`TRACE_PREFIX`, and ranges that hold no kernel, are skipped.
    """
    ks = sorted(kernels)
    starts = [k[0] for k in ks]
    out: Dict[str, List[float]] = defaultdict(list)
    for name, rs, re_ in ranges:
        if not name.startswith(TRACE_PREFIX):
            continue
        total = 0
        n = 0
        for ks_, ke in ks[bisect.bisect_left(starts, rs) :]:
            if ks_ > re_:
                break
            if ke <= re_:
                total += ke - ks_
                n += 1
        if n:
            out[name[len(TRACE_PREFIX) :]].append(total / 1e6)
    return dict(out)


def _read_csv(path: Path) -> List[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def trace_medians(trace_dir: Path) -> Dict[str, float]:
    """Median call time per tag over every process traced under ``trace_dir``.

    rocprofv3 writes one ``<prefix>_marker_api_trace.csv`` and one
    ``<prefix>_kernel_trace.csv`` per process; they are paired by prefix.
    """
    samples: Dict[str, List[float]] = defaultdict(list)
    for marker in sorted(trace_dir.rglob("*_marker_api_trace.csv")):
        prefix = marker.name[: -len("_marker_api_trace.csv")]
        kfile = marker.with_name(prefix + "_kernel_trace.csv")
        if not kfile.exists():
            continue
        ranges = [
            (r["Function"], int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
            for r in _read_csv(marker)
        ]
        kernels = [
            (int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
            for r in _read_csv(kfile)
        ]
        for tag, v in call_sums(ranges, kernels).items():
            samples[tag].extend(v)
    return {tag: median(v) for tag, v in samples.items() if v}


def apply(rows: List[dict], medians: Dict[str, float]) -> int:
    """Rewrite the ``kernels`` rows of ``rows`` in place; return how many."""
    n = 0
    for row in rows:
        if row.get("timing") != "kernels" or not row.get("ms"):
            continue
        ms = medians.get(f"{row.get('key', '')}|{row.get('kernel', '')}")
        if ms is None or ms <= 0:
            continue
        scale = float(row["ms"]) / ms
        row["ms_events"] = row["ms"]
        row["ms"] = round(ms, 6)
        for field in ("tflops", "gbps"):
            if row.get(field):
                row[field] = round(float(row[field]) * scale, 3)
        row["kernel_trace"] = "rocprofv3"
        n += 1
    return n


def rewrite_results(path: Path, medians: Dict[str, float]) -> Tuple[int, int]:
    """Apply ``medians`` to the results file at ``path``; (rewritten, rows)."""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    n = apply(rows, medians)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return n, len(rows)


def results_path(cmd: Sequence[str]) -> Optional[Path]:
    """The ``--results`` file of the wrapped command, if it names one."""
    for i, a in enumerate(cmd):
        if a == "--results" and i + 1 < len(cmd):
            return Path(cmd[i + 1])
        if a.startswith("--results="):
            return Path(a.split("=", 1)[1])
    return None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        usage="%(prog)s [options] -- <sweep command ... --timing kernels "
        "--results FILE>",
    )
    p.add_argument(
        "--trace-dir",
        type=Path,
        default=None,
        help="keep the rocprofv3 output here (default: a temporary directory, "
        "removed afterwards)",
    )
    p.add_argument(
        "--apply",
        type=Path,
        default=None,
        metavar="DIR",
        help="do not run anything: rewrite --results FILE from the trace "
        "already in DIR",
    )
    p.add_argument(
        "--results",
        type=Path,
        default=None,
        help="the results file to rewrite (default: the wrapped command's "
        "--results)",
    )
    p.add_argument(
        "--rocprofv3",
        default=None,
        help="rocprofv3 executable (default: the one on PATH)",
    )
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    args = p.parse_args(argv)
    if args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    if args.results is None and args.cmd:
        args.results = results_path(args.cmd)
    if args.apply is None and not args.cmd:
        p.error("give the sweep command after --, or --apply DIR")
    if args.results is None:
        p.error("no results file: pass --results or give the sweep --results")
    if args.cmd and not any(a == "kernels" or a.endswith("=kernels") for a in args.cmd):
        p.error("the wrapped sweep must run with --timing kernels")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.apply is not None:
        trace_dir = args.apply
        cleanup = False
    else:
        prof = args.rocprofv3 or shutil.which("rocprofv3")
        if not prof:
            print("error: rocprofv3 not found", file=sys.stderr)
            return 2
        cleanup = args.trace_dir is None
        trace_dir = args.trace_dir or Path(tempfile.mkdtemp(prefix="rocke-kt-"))
        trace_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            prof,
            "--kernel-trace",
            "--marker-trace",
            "--output-format",
            "csv",
            "-d",
            str(trace_dir),
            "-o",
            "%pid%",
            "--",
            *args.cmd,
        ]
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"error: the traced sweep exited {rc}", file=sys.stderr)
            return rc
    try:
        medians = trace_medians(trace_dir)
        n, total = rewrite_results(args.results, medians)
    finally:
        if cleanup:
            shutil.rmtree(trace_dir, ignore_errors=True)
    print(
        f"kernel trace: {len(medians)} timed candidate(s); rewrote {n} of "
        f"{total} row(s) in {args.results}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
