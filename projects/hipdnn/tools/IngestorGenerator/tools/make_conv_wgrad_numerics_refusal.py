#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Write the gfx950 wgrad engine's numerics refusal table from validation sweeps.

Output: ``packs/ConvWgradNumericsRefusalIds.inc`` (``ConvWgradNumericsRefusal.hpp``), one
``{"problem key", "kernel id"},`` row per refused pair, sorted.

Input: the validation sweeps, as tab-separated files with a header line and one row per
measured (problem, kernel) pair:

``problem``
    the engine's key of the matched problem,
    ``n,c,k,hi,wi,y,x,strideH,strideW,padH,padW,dilationH,dilationW,groups,dtype``. A graph
    whose filter covers its whole unpadded NCHW image is keyed as the 1x1 problem the engine
    runs it as. ``*`` for both paddings refuses the pair at every padding.
``kernel``
    the kernel id.
``verdict``
    ``passed`` or anything else: the pair's dW against a float64 reference on the validation
    input (``dnn-benchmark --sweep-knobs --validate pytorch``: atol 1e-5, rtol 1e-3 for fp16
    and 1.6e-2 for bf16).
``tolerance_ratio``
    the largest |error| / tolerance over dW's elements; empty when not measured.
``k8_accuracy``
    the second check, on inputs centered on zero: ``pass`` when every dW element is within
    half an ulp of its dtype plus k * 2^-24 * S of the float64 reference, for k = 8 and S the
    sum of the magnitudes of the element's terms (fp32 accumulation error); empty when not
    run.

A pair is refused when any of its rows

* did not pass, or has no ratio,
* passed with a ratio of at least ``--margin`` (default 0.90: under 10 % margin), or
* ran the k = 8 check and failed it,

and its kernel is one the bundle ships: ids of kernels the catalog does not hold (a sweep of
a larger catalog) are counted and left out, so the same sweeps serve every reduction of that
catalog. A kernel whose dtype is not the problem's is an error. The report also lists the
shipped main kernels no sweep measured, and the problems whose every measured shipped kernel
is refused.

    python tools/make_conv_wgrad_numerics_refusal.py \
        --bundle "$DESC"/rocKE/gfx950_conv_wgrad_aot \
        --sweep corpus_sweep.tsv --sweep any_padding.tsv \
        --out "$PACKS"/ConvWgradNumericsRefusalIds.inc

The sweeps run on the GPU, outside this repository, and are not committed: a full one holds
every candidate the engine offers on every wgrad problem of the corpus with the table
emptied (a refused pair is not offered, so a sweep through a filled table only adds rows).
``--check`` compares instead of writing. The bundle's packs are DVC content (``dvc pull``).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

COLUMNS = ("problem", "kernel", "verdict", "tolerance_ratio", "k8_accuracy")
MARGIN = 0.90
DTYPES = ("fp16", "bf16")
HELPER_FAMILY = 2

HEADER = """\
// {{"problem key", "kernel id"}} pairs refused by conv_wgrad_numerics_refusal
// (ConvWgradNumericsRefusal.hpp), each followed by a comma. Written by IngestorGenerator's
// tools/make_conv_wgrad_numerics_refusal.py from validation sweeps: the shipped kernels that
// miss the 16-bit tolerance on the problem, pass it with under {slack} % margin (margin
// {margin:.2f}), or fail the k = 8 accuracy check, on the validation input. A key with "*" paddings
// refuses its kernel at every padding of the problem. Do not edit by hand.
"""


class SweepError(ValueError):
    """An input the table cannot be written from."""


def shipped_kernels(bundle):
    """``{kernel id: (dtype, is a main kernel)}`` of every kernel descriptor of the bundle's
    packs. A main kernel is one the engine offers as a candidate, not a helper another
    kernel's plan launches (kernel_family 2 with a helper's direct_variant; the native NCHW
    kernels state family 2 with variant "none")."""
    kernels = {}
    for path in sorted(Path(bundle).glob("artifacts/*.kdp.json")):
        for kernel in json.loads(path.read_text())["kernelDescriptors"]:
            metadata = kernel.get("metadata", {})
            kernels[kernel["id"]] = (
                metadata.get("dtype"),
                metadata.get("kernel_family") != HELPER_FAMILY
                or metadata.get("direct_variant") == "none",
            )
    if not kernels:
        raise SweepError(f"{bundle}: no artifacts/*.kdp.json (dvc pull the bundle)")
    return kernels


def problem_dtype(problem):
    """The dtype a problem key ends in, once its fields are checked."""
    *fields, dtype = problem.split(",")
    paddings = fields[9:11]
    numbers = fields[:9] + fields[11:]
    if (
        len(fields) != 14
        or dtype not in DTYPES
        or not all(f.isdigit() for f in numbers)
        or not (paddings == ["*", "*"] or all(p.isdigit() for p in paddings))
    ):
        raise SweepError(f"malformed problem key {problem!r}")
    return dtype


def read_sweep(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise SweepError(f"{path}: columns {reader.fieldnames}, not {COLUMNS}")
        yield from reader


def is_refused(row, margin):
    """Whether a measured pair's row fails the rules of the module docstring."""
    if row["verdict"] != "passed" or not row["tolerance_ratio"]:
        return True
    # A NaN ratio compares false both ways: refuse unless it is measured below the margin.
    if not float(row["tolerance_ratio"]) < margin:
        return True
    return row["k8_accuracy"] not in ("", "pass")


def refusals(rows, kernels, margin=MARGIN):
    """``(refused pairs, measured {problem: kernels}, ids no pack ships)`` of the sweeps'
    rows."""
    refused, measured, unshipped = set(), defaultdict(set), set()
    for row in rows:
        problem, kernel = row["problem"], row["kernel"]
        dtype = problem_dtype(problem)
        if kernel not in kernels:
            unshipped.add(kernel)
            continue
        if kernels[kernel][0] != dtype:
            raise SweepError(f"{problem}: {kernel} is a {kernels[kernel][0]} kernel")
        measured[problem].add(kernel)
        if is_refused(row, margin):
            refused.add((problem, kernel))
    return refused, measured, unshipped


def any_padding(problem):
    """The key that stands for a problem at every padding."""
    fields = problem.split(",")
    return ",".join(fields[:9] + ["*", "*"] + fields[11:])


def render(refused, margin=MARGIN):
    """The table's text. A row the pair's any-padding row covers is left out."""
    refused = {
        (p, k) for p, k in refused if "*" in p or (any_padding(p), k) not in refused
    }
    text = HEADER.format(margin=margin, slack=round(100 * (1 - margin)))
    return text + "".join(f'{{"{p}", "{k}"}},\n' for p, k in sorted(refused))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--sweep", required=True, action="append", type=Path)
    ap.add_argument("--margin", type=float, default=MARGIN)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    kernels = shipped_kernels(args.bundle)
    try:
        refused, measured, unshipped = refusals(
            (row for path in args.sweep for row in read_sweep(path)),
            kernels,
            args.margin,
        )
    except SweepError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    by_problem = defaultdict(set)
    for problem, kernel in refused:
        by_problem[problem].add(kernel)
    for problem, kernels_measured in measured.items():
        by_problem[problem] |= kernels_measured & by_problem.get(
            any_padding(problem), set()
        )
    seen = set().union(*measured.values()) if measured else set()
    unmeasured = sorted(k for k, (_, m) in kernels.items() if m and k not in seen)
    emptied = sorted(p for p, ks in measured.items() if ks == by_problem[p])
    print(
        f"{len(refused)} refused pairs on {len(set(p for p, _ in refused))} of {len(measured)} problems; "
        f"{len(unshipped)} measured kernels are not shipped"
    )
    print(f"{len(unmeasured)} shipped kernels were measured on no problem")
    for kernel in unmeasured:
        print(f"  not measured: {kernel}")
    for problem in emptied:
        if "*" not in problem:
            print(f"every measured kernel is refused on {problem}")
    text = render(refused, args.margin)
    if args.check:
        same = args.out.read_text() == text
        print(f"{args.out.name} is {'current' if same else 'STALE'}")
        return 0 if same else 1
    args.out.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
