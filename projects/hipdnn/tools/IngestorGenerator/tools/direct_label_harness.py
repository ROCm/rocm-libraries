#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Python half of the generic label geometry harness.

Proves ``packs/ConvDirectLabelGeometry.hpp`` equal to rocKE's own launch plan for every
(graph, label instance) pair: accept or decline, grid, block and kernargs. The engine may
decline a pair rocKE takes only where the engine is knowingly conservative (reported as
``conservative``): an operand past its masked-access bound (record ``B``), or a dgrad
tap1d label on a problem of more than one row (record ``C``: the engine serves the 1-D
problem only); every other difference is a mismatch, and ``compare`` exits 1 on one.

    python direct_label_harness.py emit --direction fwd [--graphs <dir> --graph-map <tsv>] \\
        [--synth] --kdp <bundle>/artifacts/<bundle>_label_fp16.kdp.json --cases cases.tsv \\
        --records py.tsv
    direct_label_harness < cases.tsv > cpp.tsv   (direct_label_harness.cpp, built alone;
                                                   the direction is the cases file's first line)
    python direct_label_harness.py compare py.tsv cpp.tsv

rocKE's record: ``identity_supports_problem`` then ``plan_for`` (the forward problem of
the graph; for ``direct_dgrad_pp_mfma`` the dgrad problem, whose plan is a forward launch
over the transposed problem). Graphs of either layout (packed NCHW or NHWC strides).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import conv_label_harness_common as _h

MAX_TENSOR_BYTES = 0x7F000000


def label_record(identity, problem, rocke, dgrad=False) -> str:
    DirectConvProblem, identity_supports_problem, plan_for = rocke
    n, c, k, h, w, kh, kw, sh, sw, ph, pw, dh, dw, g, dt = problem
    if h == 1 and kh == 1 and ph == 0:
        sh = sw  # the engine's rule: one input row, the row stride is moot
    if sh != sw or dt != identity.dtype_a or c % g or k % g:
        return "D"
    p = DirectConvProblem(
        N=n,
        H=h,
        W=w,
        groups=g,
        cpg=c // g,
        kpg=k // g,
        KH=kh,
        KW=kw,
        PAD=ph,
        stride=sh,
        dtype=dt,
        dil_h=dh,
        dil_w=dw,
        pad_w=pw if pw != ph else -1,
    )
    if p.Ho < 1 or p.Wo < 1:
        return "D"
    if dgrad and identity.direction == "direct_fwd":
        # the stride-1 dgrad as a forward over dY (dgrad_via_fwd_plans / _rr_dg_plan):
        # the forward plan of the transposed problem, dense only
        from kernels.common.conv_direct_grouped import dgrad_4c_transposed_problem

        if sh != 1 or g != 1:
            return "D"
        p = dgrad_4c_transposed_problem(p)
        if p.PAD < 0 or p.pad_w < -1 or p.Ho < 1 or p.Wo < 1:
            return "D"
    ok, _ = identity_supports_problem(identity, p, llvm_flavor=identity.llvm_flavor)
    if not ok:
        return "D"

    class _Cache:
        @staticmethod
        def entry_meta(_identity):
            return {"kernel_name": "k"}

        @staticmethod
        def hsaco_path(_identity):
            return Path("k")

    try:
        plan, _ = plan_for(
            _Cache(), identity, Path("k"), {"kernel_name": "k"}, p, "gfx950"
        )
    except Exception as exc:  # noqa: BLE001 - a crash in rocKE's plan is a decline here
        return f"D(exc {type(exc).__name__})"
    if plan is None:
        return "D"
    wfmt = ""
    steps = list(plan.steps)
    if (
        len(steps) == 2
        and steps[0].conv_args is None
        and set(plan.workspaces) == {"ws_wf"}
    ):
        f = steps.pop(0)
        wfmt = (
            "|W:"
            + ",".join(str(int(v)) for v in f.grid)
            + f":{f.block[0]}:"
            + ",".join(str(int(v)) for _, v in f.scalars)
            + f"|{plan.workspaces['ws_wf']}"
        )
    elif len(steps) != 1 or plan.workspaces:
        return "X(multi-step plan)"
    st = steps[0]
    vals = list(st.conv_args.to_launch_values(1, 2, 3, 4, 5, 6).values())[6:20]
    big = (
        max(2 * n * h * w * c, 2 * n * p.Ho * p.Wo * k, 2 * k * kh * kw * (c // g))
        > MAX_TENSOR_BYTES
    )
    rec = (
        "A|"
        + ",".join(str(int(v)) for v in st.grid)
        + f"|{st.block[0]}|"
        + ",".join(str(int(v)) for v in vals)
        + wfmt
    )
    if big:
        return "B" + rec[1:]
    if dgrad and identity.algorithm == "direct_fwd_tap1d_mfma" and h != 1:
        # rocKE folds the rows of a 1-row filter; the engine serves dX of one row only.
        return "C" + rec[1:]
    return rec


def emit(args) -> int:
    sys.path[:0] = [
        str(args.rocke_root / "platform/python"),
        str(args.rocke_root / "library"),
    ]
    from benchmarks.common.direct_kernel_sweep import plan_for
    from kernels.common.conv_direct_grouped import DirectConvProblem
    from kernels.conv.kernel_identity import KernelIdentity, identity_supports_problem

    rocke = (DirectConvProblem, identity_supports_problem, plan_for)
    keep = None
    if args.graph_map:
        keep = set()
        for line in Path(args.graph_map).read_text().splitlines()[1:]:
            cols = line.split("\t")
            if cols[1] == args.direction and cols[3] in ("fp16", "bf16"):
                keep.add(cols[0])
    files = _h.graph_files(args.graphs)
    problems = []
    for f in files:
        if keep is not None and os.path.basename(f) not in keep:
            continue
        prob = _h.any_layout_graph_problem(
            json.loads(Path(f).read_text()), args.direction
        )
        if prob is None:
            continue
        problems.append((os.path.basename(f), prob))
        if args.perturb:
            for i, q in enumerate(_h.perturbations(prob)):
                problems.append((f"{os.path.basename(f)}~{i}", q))
    labels = []
    for path in args.kdp:
        for kernel in json.loads(Path(path).read_text())["kernelDescriptors"]:
            labels.append(kernel["metadata"]["instance_id"])
    identities = [KernelIdentity.from_label(label) for label in labels]
    pairs = [
        (name, prob, label, ident)
        for name, prob in problems
        for label, ident in zip(labels, identities)
    ]
    if args.synth:
        for label, ident in zip(labels, identities):
            for i, prob in enumerate(_h.synthetic_problems(ident)):
                pairs.append((f"synth~{i}", prob, label, ident))
    pairs = pairs[:: args.every]
    accepted = 0
    with open(args.cases, "w") as cases, open(args.records, "w") as records:
        cases.write(_h.CASES_HEADER.format(direction=args.direction))
        for name, prob, label, ident in pairs:
            cases.write(f"{name}\t{' '.join(str(v) for v in prob)}\t{label}\n")
            rec = label_record(ident, prob, rocke, args.direction == "dgrad")
            accepted += rec[0] in "ABC"
            records.write(f"{name}\t{label}\t{rec}\n")
    print(
        f"problems {len(problems)} labels {len(labels)} pairs {len(pairs)} accepted {accepted}"
    )
    return 0


def compare(args) -> int:
    def read(path):
        out = {}
        for line in Path(path).read_text().splitlines():
            name, label, rec = line.split("\t")
            out[(name, label)] = rec
        return out

    py, cpp = read(args.python), read(args.cpp)
    keys = sorted(set(py) | set(cpp))
    bad, conservative = [], 0
    for key in keys:
        a, b = py.get(key, ""), cpp.get(key, "")
        if a[:1] in ("B", "C") and b == "D":
            conservative += 1
            continue
        if a.startswith("D") and b == "D":
            continue
        if a[:1] in ("B", "C"):
            a = "A" + a[1:]
        if a != b:
            bad.append((key, a, b))
    accepted = sum(1 for k in keys if py.get(k, "")[:1] in ("A", "B", "C"))
    print(
        f"pairs {len(keys)} python-accepted {accepted} conservative {conservative} mismatches {len(bad)}"
    )
    for key, a, b in bad[: args.show]:
        print(f"{key[0]} {key[1]}\n  py : {a}\n  cpp: {b}")
    return 1 if bad else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emit")
    e.add_argument("--rocke-root", type=Path, default=_h.DEFAULT_ROCKE_ROOT)
    e.add_argument("--direction", choices=sorted(_h.NODE_TYPE), required=True)
    e.add_argument("--graphs", action="append", default=[])
    e.add_argument("--graph-map", default=None)
    e.add_argument("--kdp", action="append", required=True)
    e.add_argument("--cases", required=True)
    e.add_argument("--records", required=True)
    e.add_argument("--perturb", action="store_true")
    e.add_argument("--synth", action="store_true")
    e.add_argument(
        "--every",
        type=int,
        default=1,
        help="keep every N-th (graph or synthetic problem, label) pair (a quicker sample)",
    )
    c = sub.add_parser("compare")
    c.add_argument("python")
    c.add_argument("cpp")
    c.add_argument("--show", type=int, default=20)
    args = parser.parse_args(argv)
    return emit(args) if args.cmd == "emit" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
