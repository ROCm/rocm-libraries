#!/usr/bin/env python
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Pre-warm ``norm_kernel_cache.py``'s on-disk cache across many CPU workers, no GPU.

Companion to ``run_norm_shards.py``: that runner's 8-way GPU-pinned shards
each compile their own cases' candidates inline, which serializes CPU-bound
compile time behind however many GPUs the box has. For most batchnorm2d/
layernorm2d shapes (a few dozen candidates) that is fine; for batchnorm2d's
``n_groups > 1`` masked tail on large-C shapes (candidate counts into the
hundreds, see ``norm_kernel_cache.py``'s module docstring) it starves compile
of every core beyond the GPU count. This script runs ``--compile-only
--cache-dir DIR`` for every in-scope case in a MIOpenDriver file, across as
many parallel subprocesses as the box has cores -- compilation needs no GPU,
so it is not bound by device count. Run it once per case file before
``run_norm_shards.py -- --cache-dir DIR ...`` so the GPU-pinned pass hits a
warm cache (a near-instant unpickle, see ``compile_candidate_cached``)
instead of compiling inline.

Usage (from ``library/``)::

    python benchmarks/common/norm_compile_all.py \\
        --miopen-file ~/bnorm_infer.txt --family bnorm \\
        --cache-dir /scratch/norm_cache --arch gfx950 --workers 64
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from benchmarks.common.parse_norm_miopen import ParsedCase, parse_file

_HERE = Path(__file__).resolve().parent


def compile_one(case: ParsedCase, *, arch: str, cache_dir: str, timeout: int) -> tuple:
    argv = [
        sys.executable,
        str(case.script(_HERE)),
        *case.argv(arch=arch),
        "--compile-only",
        "--cache-dir",
        cache_dir,
    ]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return (case, 1, "timeout")
    tail = "\n".join(proc.stderr.splitlines()[-10:]) if proc.returncode else ""
    return (case, proc.returncode, tail)


# --------------------------------------------------------------------- #
# --dynamic: compile once per (dtype[, mode]), not once per case
# --------------------------------------------------------------------- #
#
# A dynamic (AOT-generic) candidate's compiled kernel admits any runtime
# shape, so the *candidate set itself* to compile for a given
# (family, dtype[, mode]) is independent of which specific case asked for
# it. Rather than spawn one subprocess per case and let most of them hit a
# warm cache, this dedupes down to one ``--dynamic --compile-only``
# subprocess per distinct (dtype[, mode]) pair up front -- each one sweeps
# every dynamic candidate for that pair, so the shared --cache-dir ends up
# covering every case in the file regardless of its individual N/C/H/W (or
# rows/cols).
#
# The shape passed to that one subprocess is a REAL case's shape (the first
# one seen for that (dtype, mode) pair), not an invented placeholder: a
# dynamic candidate's *admission* (``is_valid_spec``'s dynamic branch, the
# dispatcher's ``admits()``) still runs against whatever shape is passed,
# and an invented shape that happens to be rejected by some arch/dtype
# combination silently under-compiles the set while this script still
# reports "covers all N case(s)". Any real in-scope case's shape is
# admissible by construction (parse_norm_miopen.py already restricted the
# file to shapes these families serve), so using one is never less correct
# than a placeholder and is always representative of real traffic.


def dynamic_dtype_modes(cases: list) -> list:
    """One representative :class:`ParsedCase` per distinct ``(dtype, mode)``
    pair across *cases* (``mode`` is ``None`` for ``lnorm``, which has no
    training/inference axis), first-seen order."""
    seen: dict = {}
    for case in cases:
        mode = case.mode if case.family == "bnorm" else None
        seen.setdefault((case.dtype, mode), case)
    return sorted(seen.items(), key=lambda kv: (kv[0][0], kv[0][1] or ""))


def compile_dynamic_one(
    key: tuple, case: ParsedCase, *, arch: str, cache_dir: str, timeout: int
) -> tuple:
    argv = [
        sys.executable,
        str(case.script(_HERE)),
        *case.argv(arch=arch),
        "--dynamic",
        "--compile-only",
        "--cache-dir",
        cache_dir,
    ]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return (key, 1, "timeout")
    tail = "\n".join(proc.stderr.splitlines()[-10:]) if proc.returncode else ""
    return (key, proc.returncode, tail)


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--miopen-file", required=True, dest="miopen_file", metavar="FILE")
    ap.add_argument("--family", choices=("bnorm", "lnorm"), required=True)
    ap.add_argument("--cache-dir", required=True, dest="cache_dir", metavar="DIR")
    ap.add_argument("--arch", default="gfx950")
    ap.add_argument(
        "--workers",
        type=int,
        default=64,
        help="parallel compile-only subprocesses (CPU-bound, no GPU needed)",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=1800,
        metavar="SECONDS",
        help="per-case wall clock budget (default 30 min)",
    )
    dyn = ap.add_mutually_exclusive_group()
    dyn.add_argument(
        "--dynamic",
        dest="dynamic",
        action="store_true",
        default=True,
        help="compile the AOT-generic (dynamic=True) candidate set once per "
        "distinct (dtype[, mode]) pair in the file (default) instead of once "
        "per case -- every case then hits the same cached tuning-config "
        "artifacts regardless of its N/C/H/W (or rows/cols); see the module "
        "docstring",
    )
    dyn.add_argument(
        "--static",
        dest="dynamic",
        action="store_false",
        help="compile the shape-specialized candidate set once per case "
        "instead -- the old default, kept for comparison/debugging",
    )
    return ap


def main(argv=None) -> int:
    args = make_parser().parse_args(argv)
    cases, skips = parse_file(args.miopen_file, args.family)
    total = sum(skips.values()) + len(cases)
    print(f"{args.miopen_file}: {len(cases)}/{total} line(s) in scope", flush=True)
    for reason, n in sorted(skips.items(), key=lambda kv: -kv[1]):
        print(f"  skipped {n}: {reason}", flush=True)
    if not cases:
        print("error: no in-scope cases", file=sys.stderr)
        return 2

    started = time.monotonic()

    if args.dynamic:
        dtype_modes = dynamic_dtype_modes(cases)
        print(
            f"--dynamic: {len(cases)} case(s) collapse to {len(dtype_modes)} "
            f"(dtype[, mode]) pair(s) to compile",
            flush=True,
        )
        done = 0
        failed = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    compile_dynamic_one,
                    key,
                    rep_case,
                    arch=args.arch,
                    cache_dir=args.cache_dir,
                    timeout=args.timeout,
                )
                for key, rep_case in dtype_modes
            ]
            for fut in as_completed(futures):
                key, rc, tail = fut.result()
                done += 1
                if rc != 0:
                    failed.append((key, tail))
                    print(
                        f"[{done}/{len(dtype_modes)}] FAIL rc={rc} {args.family}/{key}\n{tail}",
                        flush=True,
                    )
                else:
                    elapsed = time.monotonic() - started
                    print(
                        f"[{done}/{len(dtype_modes)}] compiled {key} "
                        f"({elapsed / 60:.1f} min elapsed)",
                        flush=True,
                    )

        print(
            f"\n{len(dtype_modes) - len(failed)}/{len(dtype_modes)} (dtype[, mode]) "
            f"pair(s) cached in {(time.monotonic() - started) / 60:.1f} min "
            f"-- covers all {len(cases)} case(s)",
            flush=True,
        )
        if failed:
            print(
                f"{len(failed)} pair(s) failed to compile -- see FAIL lines above",
                file=sys.stderr,
            )
            return 1
        return 0

    done = 0
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                compile_one,
                case,
                arch=args.arch,
                cache_dir=args.cache_dir,
                timeout=args.timeout,
            )
            for case in cases
        ]
        for fut in as_completed(futures):
            case, rc, tail = fut.result()
            done += 1
            if rc != 0:
                failed.append((case, tail))
                print(
                    f"[{done}/{len(cases)}] FAIL rc={rc} {case.family}/{case.dtype}/"
                    f"{case.mode}/{dict(case.dims)}\n{tail}",
                    flush=True,
                )
            elif done % 10 == 0 or done == len(cases):
                elapsed = time.monotonic() - started
                print(
                    f"[{done}/{len(cases)}] compiled ({elapsed / 60:.1f} min elapsed)",
                    flush=True,
                )

    print(
        f"\n{len(cases) - len(failed)}/{len(cases)} case(s) cached in "
        f"{(time.monotonic() - started) / 60:.1f} min",
        flush=True,
    )
    if failed:
        print(
            f"{len(failed)} case(s) failed to compile -- see FAIL lines above",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
