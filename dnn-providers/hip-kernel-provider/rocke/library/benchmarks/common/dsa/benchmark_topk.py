#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""DSA top-k selection sweep (long-context axis, and the radix tile knobs).

Sparsity is a long-context feature: below seqlen_k = k there is nothing to
select and the shape takes the dense fallback, so this harness sweeps seqlen_k
well past k, where the selected set is a small fraction of the context and the
selection is doing real work.

Two axes matter here and they pull against each other. seqlen_k sets how much
score data each pass streams, and the radix tile sets how many passes there
are: ``bits_per_pass`` 8 is four passes over 256 bins, 4 is eight passes over
16 bins. The standalone form reads the score row once per radix pass plus once
more to compact, so pass count is the lever with the most leverage on traffic,
and it is the thing this sweep exists to price.

Torch-free by construction: the score matrix and the selection oracle come from
``builders/common/dsa`` (numpy), the kernel is compiled through
``rocke.helpers.compile``, and timing goes through the same ``run_manifest``
path the cluster CLI uses, so the bench and the manifest lane cannot drift.

Compliance: this prints timings; it never writes measured performance numbers
into the repo. Send numbers to the protected performance record, not to a file.

Verification against the numpy oracle is ON by default (pass ``--no-verify`` to
time without checking). The gate is an exact index-set match, not a tolerance,
so a row reading ``ok`` means the selection was bit-for-bit the reference's.
Each config is timed ``--reps`` times and the median plus min-max spread is
reported. The specs timed are exactly what ``dispatch_dsa_topk`` ships, not a
hand-built spec.

Run (needs a gfx942 or gfx950 device; ``--arch`` defaults to that device)::

    PYTHONPATH=library:platform/python \\
      python library/benchmarks/common/dsa/benchmark_topk.py

    ... --seqlen-k 4096,16384,65536 --k 2048 --bits-per-pass 4,8 --reps 5
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_RK = os.path.abspath(os.path.join(_HERE, "../../../.."))
for _p in (os.path.join(_RK, "platform", "python"), os.path.join(_RK, "library")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rocke.helpers.compile import compile_kernel  # noqa: E402

from benchmarks.common.dsa.bench_common import (  # noqa: E402
    ARCH_CHOICES,
    add_arch_argument,
    ints,
    resolve_arch,
)
from rocke.run_manifest import run_manifest  # noqa: E402

from builders.common.dsa.topk_manifest import make_dsa_topk_manifest  # noqa: E402
from dispatch.dsa import TopkRequest, topk_sweep_space  # noqa: E402
from kernels.common.dsa_topk import (  # noqa: E402
    build_dsa_topk,
    dsa_topk_signature,
)


def _measure(spec, arch, q_pos_base, verify, reps, ties):
    """Compile the dispatched ``spec`` and time it ``reps`` times.

    Returns ``(median_ms, spread_ms, gbps, verify_str)``. A single timed mean
    can be noisy on an auto-clocking part, so the kernel is launched ``reps``
    times and the median is reported with the min-max spread. Correctness is
    deterministic, so verification runs once (the first rep) and the rest are
    pure timing.
    """
    artifact = compile_kernel(build_dsa_topk(spec, arch=arch), arch=arch)
    manifest = make_dsa_topk_manifest(
        artifact=artifact,
        spec=spec,
        args_signature=dsa_topk_signature(spec),
        q_pos_base=q_pos_base,
        default_shape=(spec.seqlen_q, spec.seqlen_k, spec.k),
        ties=ties,
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        man_path = tmp / "topk.manifest.json"
        hsaco_path = tmp / f"{spec.kernel_name()}.hsaco"
        man_path.write_text(json.dumps(manifest))
        hsaco_path.write_bytes(artifact.hsaco)
        stats = []
        bad = None
        for i in range(int(reps)):
            s = run_manifest(
                man_path, hsaco_path, shape=None, verify=(verify and i == 0)
            )
            stats.append(s)
            if verify and i == 0:
                bad = (s.bad_count, s.total)
    ms_list = sorted(st.ms for st in stats)
    median_ms = statistics.median(ms_list)
    spread = ms_list[-1] - ms_list[0]
    med_stat = min(stats, key=lambda st: abs(st.ms - median_ms))
    if not verify:
        vstr = "unverified"
    elif bad and bad[0]:
        vstr = f"BAD {bad[0]}/{bad[1]}"
    else:
        vstr = "ok"
    return median_ms, spread, med_stat.gbps, vstr


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seqlen-q", type=int, default=16)
    ap.add_argument("--seqlen-k", default="4096,16384,65536")
    ap.add_argument(
        "--k",
        default="2048",
        help="selection size; the models ship 2048. A shape with seqlen_k <= k "
        "is the dense fallback and is skipped rather than timed",
    )
    ap.add_argument(
        "--bits-per-pass",
        default="8",
        help="radix digit width; 8 is four passes over 256 bins, 4 is eight "
        "passes over 16 bins. Pass count drives the score-row traffic",
    )
    ap.add_argument("--block-size", type=int, default=256)
    add_arch_argument(ap)
    ap.add_argument(
        "--q-pos-base",
        type=int,
        default=None,
        help="causal base; default = seqlen_k - seqlen_q, so queries sit at the "
        "cache tail like a real long-context step (q_pos_base=0 leaves almost "
        "every row with fewer than k candidates and times the short-row path)",
    )
    ap.add_argument(
        "--ties",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="quantise the scores so many keys collide at the threshold, which "
        "exercises the tie budget; off by default, where ties are vanishingly "
        "unlikely and the selection is the clean case",
    )
    ap.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="grade the selected indices against the numpy oracle (default on, "
        "exact match); --no-verify times without checking and labels the row "
        "'unverified'",
    )
    ap.add_argument(
        "--reps",
        type=int,
        default=3,
        help="timed invocations per config; the median and min-max spread are "
        "reported so a single noisy mean cannot mislead",
    )
    ns = ap.parse_args(argv)
    resolve_arch(ap, ns)
    # Rejected, not coerced. _measure ran max(reps, 1), so --reps 0 timed one
    # iteration while the header printed reps=0.
    if ns.reps < 1:
        ap.error(f"--reps must be at least 1, got {ns.reps}")
    if ns.arch not in ARCH_CHOICES:
        # argparse checks an explicit --arch against choices, but the device
        # probe fills it in unchecked, so a part rocKE does not serve would
        # otherwise reach compile_kernel as a build target.
        ap.error(
            f"this benchmark serves {ARCH_CHOICES}, but the device reports "
            f"{ns.arch!r}; pass --arch explicitly to cross-compile"
        )

    qpb = "seqlen_k-seqlen_q" if ns.q_pos_base is None else str(ns.q_pos_base)
    print(
        f"# dsa top-k sweep ({ns.arch}), seqlen_q={ns.seqlen_q}, "
        f"block_size={ns.block_size}, q_pos_base={qpb}, "
        f"ties={int(ns.ties)}, reps={ns.reps}"
    )
    # model_GB/s is MODELLED, not measured: valid_elems * 4 * (passes + 1) plus
    # the output, divided by med_ms (see topk_manifest). No counter is read, so
    # it says what the algorithm should move, not what the memory system saw. It
    # scales with the pass count, so it is comparable down a column and never
    # across bits values. Compare bits settings on med_ms.
    #
    # q_pos_base is in the header because it changes the timed work: it sets how
    # much of each row is causally valid, and the default puts the queries at the
    # cache tail rather than at the start.
    print(
        "# bits  seqlen_k  k      passes  med_ms     spread_ms  model_GB/s "
        "q_pos_base valid   verify"
    )
    for bits in ints(ns.bits_per_pass):
        for k in ints(ns.k):
            for sk in ints(ns.seqlen_k):
                req = TopkRequest(
                    seqlen_q=ns.seqlen_q,
                    seqlen_k=sk,
                    k=k,
                    arch=ns.arch,
                    block_size=ns.block_size,
                    bits_per_pass=bits,
                )
                # Time exactly the spec dispatch ships for this request. A shape
                # the candidate refuses (seqlen_k <= k is the dense fallback, or
                # a tile the validator rejects) yields nothing and is reported
                # as a skip rather than silently timing something else.
                shipped = topk_sweep_space(req)
                if not shipped:
                    why = (
                        "dense fallback"
                        if sk <= k
                        else "dispatch ships no candidate for this tile"
                    )
                    print(f"  {bits:<5} {sk:<9} {k:<6} -       (skip: {why})")
                    continue
                (spec,) = shipped
                qpb = (
                    ns.q_pos_base
                    if ns.q_pos_base is not None
                    else max(sk - ns.seqlen_q, 0)
                )
                med_ms, spread, gbps, vstr = _measure(
                    spec, ns.arch, qpb, ns.verify, ns.reps, ns.ties
                )
                # q_pos_base and the valid fraction are per row, not per run:
                # the default is seqlen_k - seqlen_q, so it changes down the
                # seqlen_k column, and at seqlen_q == seqlen_k it is 0, where
                # about half the rows are short-row select-all work rather than
                # the selection the docstring says to time. Printing it is what
                # lets a reader see which rows are comparable.
                valid = sum(
                    min(sk, max(0, qpb + q + 1)) for q in range(ns.seqlen_q)
                ) / float(ns.seqlen_q * sk)
                print(
                    f"  {bits:<5} {sk:<9} {k:<6} {32 // bits:<7} "
                    f"{med_ms:<10.4g} {spread:<10.4g} {gbps:<9.4g} "
                    f"{qpb:<10} {valid:<7.3f} {vstr}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
