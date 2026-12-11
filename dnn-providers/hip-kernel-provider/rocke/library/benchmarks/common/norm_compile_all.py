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
# --dynamic: compile the union of admitted dynamic candidates, not per case
# --------------------------------------------------------------------- #
#
# A dynamic (AOT-generic) candidate's compiled kernel serves any runtime shape
# it admits, so a case does not need its own compile: the shared --cache-dir
# only has to hold every dynamic candidate SOME case in the file admits. Which
# candidates a case admits does depend on its shape, though -- batchnorm2d's
# channels_per_block / n_groups candidates need C / N to divide evenly, so an
# N=1, C=3 case admits far fewer than an N=8, C=64 one. One representative
# case per (dtype[, mode]) therefore under-compiles.
#
# dynamic_cover() asks the dispatcher, in process, which dynamic candidates
# each case admits, takes the union per (dtype[, mode]), and picks a small set
# of REAL cases (greedy set cover, first-seen order on ties) whose admitted
# sets together cover that union. One ``--dynamic --compile-only`` subprocess
# runs per chosen case; each compiles every dynamic candidate its shape
# admits, so the cache ends up holding the whole union.


def _admitted_dynamic(case: ParsedCase, arch: str) -> frozenset:
    """Names of the dynamic candidates the dispatcher admits for *case*."""
    from benchmarks.common.norm_sweep_space import (
        batchnorm_dynamic_combos,
        norm_dynamic_combos,
    )

    d = case.dims_dict
    if case.family == "bnorm":
        combos = batchnorm_dynamic_combos(
            n=d["n"],
            c=d["c"],
            h=d["h"],
            w=d["w"],
            dtype=case.dtype,
            arch=arch,
            training=case.mode == "training",
        )
    elif case.mode == "backward":
        from rocke.dispatch.families.norm import (
            NormRequest,
            dynamic_norm_bwd_candidates,
        )

        req = NormRequest(
            rows=d["rows"],
            cols=d["cols"],
            arch=arch,
            kind="layernorm",
            dtype=case.dtype,
        )
        return frozenset(
            c.name for c in dynamic_norm_bwd_candidates() if c.admits(req)[0]
        )
    else:
        combos = norm_dynamic_combos(
            rows=d["rows"],
            cols=d["cols"],
            dtype=case.dtype,
            arch=arch,
            kind="layernorm",
        )
    return frozenset(cand.name for cand, _spec in combos)


def dynamic_cover(cases: list, *, arch: str, admitted=_admitted_dynamic) -> list:
    """``[(key, case, new_names)]``: per ``(dtype, mode)`` key (``mode`` is
    training/inference for ``bnorm``, forward/backward for ``lnorm`` -- the
    layernorm backward is a different candidate set), real cases whose admitted dynamic candidates
    together cover the union every case with that key admits. ``new_names``
    are the candidates a chosen case adds to the cover. Keys come out sorted;
    a key whose cases admit no dynamic candidate contributes nothing."""
    by_key: dict = {}
    for case in cases:
        by_key.setdefault((case.dtype, case.mode), []).append(case)
    out = []
    for key in sorted(by_key, key=lambda k: (k[0], k[1] or "")):
        sets = [(case, admitted(case, arch)) for case in by_key[key]]
        union = frozenset().union(*(names for _case, names in sets))
        covered: set = set()
        while covered != union:
            case, names = max(sets, key=lambda cs: len(cs[1] - covered))
            out.append((key, case, names - covered))
            covered |= names
    return out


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
        help="compile the union of AOT-generic (dynamic=True) candidates the "
        "file's cases admit (default), through a few real cases that cover it, "
        "instead of once per case -- every case then hits cached artifacts "
        "regardless of its N/C/H/W (or rows/cols); see dynamic_cover",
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
        plan = dynamic_cover(cases, arch=args.arch)
        n_names = sum(len(names) for _key, _case, names in plan)
        print(
            f"--dynamic: {len(cases)} case(s) admit {n_names} distinct dynamic "
            f"candidate(s); {len(plan)} case(s) cover them",
            flush=True,
        )
        done = 0
        failed = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    compile_dynamic_one,
                    (key, dict(case.dims)),
                    case,
                    arch=args.arch,
                    cache_dir=args.cache_dir,
                    timeout=args.timeout,
                )
                for key, case, _names in plan
            ]
            for fut in as_completed(futures):
                key, rc, tail = fut.result()
                done += 1
                if rc != 0:
                    failed.append((key, tail))
                    print(
                        f"[{done}/{len(plan)}] FAIL rc={rc} {args.family}/{key}\n{tail}",
                        flush=True,
                    )
                else:
                    elapsed = time.monotonic() - started
                    print(
                        f"[{done}/{len(plan)}] compiled {key} "
                        f"({elapsed / 60:.1f} min elapsed)",
                        flush=True,
                    )

        print(
            f"\n{len(plan) - len(failed)}/{len(plan)} covering case(s) compiled in "
            f"{(time.monotonic() - started) / 60:.1f} min",
            flush=True,
        )
        if failed:
            print(
                f"{len(failed)} covering case(s) failed to compile, so the cache "
                "lacks some admitted candidates -- see FAIL lines above",
                file=sys.stderr,
            )
            return 1
        print(f"cache holds every dynamic candidate the {len(cases)} case(s) admit")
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
