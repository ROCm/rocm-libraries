#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Python half of the flex geometry harness.

Proves ``packs/ConvFlexGeometry.hpp`` equal to rocKE's own launch plan for every
(graph, flex catalog entry) pair: accept or decline, grid, block, kernargs, the
split-C fold and its workspace. The graph readers, perturbations and synthetic
problems are ``conv_label_harness_common.py``'s:

    python nchw_flex_harness.py --direction {fwd|dgrad} [--graphs <dir> --graph-map <tsv>] \\
        [--synth] --kdp <bundle>/artifacts/<bundle>_nchw_flex_fp16.kdp.json --cases cases.tsv \\
        --records py.tsv
    nchw_flex_harness < cases.tsv > cpp.tsv     (nchw_flex_harness.cpp, built alone; the
                                                 direction is the cases file's first line)
    python direct_label_harness.py compare py.tsv cpp.tsv

rocKE's records: forward ``plan_for`` after ``identity_supports_problem``; dgrad
``plan_for`` of ``direct_dgrad_flex_mfma`` (``_dgrad_flex_plan``) or, for a
forward kernel with ``wt``, the forward plan of ``dgrad_4c_transposed_problem``
(``dgrad_via_fwd_plans``). A split-C dgrad plan carries the fold last (the ``ds``
form's ``ws_split`` workspace); only the engine's prep-flip form (a merged prep
launch) declines split-C.

The "rocKE reference" side is rocKE's plans plus the engine's own policy, which rocKE
does not decide: the dgrad engine's stride-1 / non-empty-output restriction for a
forward kernel run as a dgrad, its tiled-only runtime-channel transpose (channel counts
of 8s) and its refusal of a negative transposed pad are written into ``flex_record``
below (declines ``D``), so the harness checks the C++ against that policy, not only
against rocKE. A change to the engine's policy changes this file with it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import conv_label_harness_common as _h


def _fmt(values) -> str:
    return ",".join(str(int(v)) for v in values)


def flex_record(direction, identity, problem, rocke) -> str:
    DirectConvProblem, identity_supports_problem, plan_for, _ = rocke
    from kernels.common import conv_direct_grouped as dc
    from kernels.conv.direct_variants import (
        DIRECT_DGRAD_TRANSPOSE_RTC,
        make_direct_spec,
    )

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
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    abi = "fwd"
    pre = []
    if direction == "dgrad":
        if identity.algorithm == "direct_dgrad_flex_mfma":
            abi = "dgrad"
        else:
            # Engine policy (not rocKE's): stride 1 and a non-empty output only.
            if sh != 1 or p.Ho < 1 or p.Wo < 1:
                return "D"
            if not knobs.get("wt"):
                # dgrad_via_fwd_plans: the runtime-channel transpose first, tiled on
                # channel counts of 8s (the engine ships no untiled one)
                # (engine policy: rocKE has an untiled one too)
                if p.cpg % 8 or p.kpg % 8:
                    return "D"
                tspec = make_direct_spec(
                    DIRECT_DGRAD_TRANSPOSE_RTC, p, {"tiled": True}, 64
                )
                grid, block = dc.direct_launch_geometry(tspec)
                pre = [("T", grid, block[0], (p.cpg, p.kpg))]
                ws_t = dc.direct_dgrad_workspace_bytes(p)
            p = dc.dgrad_4c_transposed_problem(p)
            # Engine policy: a negative transposed pad is declined.
            if p.PAD < 0 or p.pad_w < -1:
                return "D"
    elif knobs.get("wt"):
        return "D"
    if p.Ho < 1 or p.Wo < 1:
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

    plan, _ = plan_for(_Cache(), identity, Path("k"), {"kernel_name": "k"}, p, "gfx950")
    if plan is None:
        return "D"
    ws = dict(plan.workspaces)
    if pre:
        ws["ws_t"] = ws_t
    steps = list(pre)
    convs = 0
    for st in plan.steps:
        if st.conv_args is None:
            steps.append(("T", st.grid, st.block[0], tuple(v for _, v in st.scalars)))
        else:
            vals = list(st.conv_args.to_launch_values(1, 2, 3, 4, 5, 6).values())[6:20]
            steps.append(("C" if convs == 0 else "R", st.grid, st.block[0], vals))
            convs += 1
    if set(ws) - {"ws_split", "ws_t"}:
        return f"X(unexpected workspaces {sorted(ws)})"
    fields = [
        "A",
        abi,
        ";".join(f"{kd}:{_fmt(gr)}:{bl}:{_fmt(v)}" for kd, gr, bl, v in steps),
        str(ws.get("ws_split", 0)),
        str(ws.get("ws_t", 0)),
    ]
    return "|".join(fields)


def emit(args) -> int:
    sys.path[:0] = [
        str(args.rocke_root / "platform/python"),
        str(args.rocke_root / "library"),
    ]
    from benchmarks.common.direct_kernel_sweep import plan_for
    from kernels.common.conv_direct_grouped import DirectConvProblem
    from kernels.conv.direct_variants import direct_spec_for_problem
    from kernels.conv.kernel_identity import KernelIdentity, identity_supports_problem

    rocke = (
        DirectConvProblem,
        identity_supports_problem,
        plan_for,
        direct_spec_for_problem,
    )
    files = _h.graph_files(args.graphs)
    keep = None
    if args.graph_map:
        keep = set()
        for line in Path(args.graph_map).read_text().splitlines()[1:]:
            cols = line.split("\t")
            if (
                cols[1] == args.direction
                and cols[2] == "nchw"
                and cols[3] in ("fp16", "bf16")
            ):
                keep.add(cols[0])
    reader = (
        _h.dgrad_graph_problem
        if args.direction == "dgrad"
        else (lambda graph: _h.graph_problem(graph, "fwd"))
    )
    problems = []
    for f in files:
        if keep is not None and os.path.basename(f) not in keep:
            continue
        prob = reader(json.loads(Path(f).read_text()))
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
        import dataclasses

        for label, ident in zip(labels, identities):
            shape = ident
            if args.direction == "dgrad" and ident.algorithm == "direct_fwd_flex_mfma":
                # the caps are the transposed problem's: padding dil (K - 1) - PAD
                shape = dataclasses.replace(
                    ident,
                    pad_h=ident.dilation_h * (ident.filter_h - 1) - ident.pad_h,
                    pad_w=ident.dilation_w * (ident.filter_w - 1) - ident.pad_w,
                )
            for i, prob in enumerate(_h.synthetic_problems(shape)):
                pairs.append((f"synth~{i}", prob, label, ident))
    pairs = pairs[:: args.every]
    accepted = 0
    with open(args.cases, "w") as cases, open(args.records, "w") as records:
        cases.write(_h.CASES_HEADER.format(direction=args.direction))
        for name, prob, label, ident in pairs:
            cases.write(f"{name}\t{' '.join(str(v) for v in prob)}\t{label}\n")
            rec = flex_record(args.direction, ident, prob, rocke)
            accepted += rec.startswith("A")
            records.write(f"{name}\t{label}\t{rec}\n")
    print(
        f"problems {len(problems)} labels {len(labels)} pairs {len(pairs)} accepted {accepted}"
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rocke-root", type=Path, default=_h.DEFAULT_ROCKE_ROOT)
    parser.add_argument("--direction", choices=("fwd", "dgrad"), required=True)
    parser.add_argument("--graphs", action="append", default=[])
    parser.add_argument("--graph-map", default=None)
    parser.add_argument("--kdp", action="append", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--records", required=True)
    parser.add_argument("--perturb", action="store_true")
    parser.add_argument("--synth", action="store_true")
    parser.add_argument(
        "--every",
        type=int,
        default=1,
        help="keep every N-th (graph or synthetic problem, label) pair (a quicker sample)",
    )
    return emit(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
