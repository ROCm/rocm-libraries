#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Python half of the generic label geometry harness.

Proves ``packs/ConvDirectLabelGeometry.hpp`` equal to rocKE's own launch plan for every
(graph, label instance) pair: accept or decline, grid, block and kernargs. The engine may
decline a pair rocKE takes only for an operand past its masked-access bound (reported as
``conservative``); every other difference is a mismatch.

    python direct_label_harness.py emit --direction fwd --graphs <dir> --graph-map <tsv> \\
        --kdp <bundle>/artifacts/<bundle>_label_fp16.kdp.json --cases cases.tsv --records py.tsv
    direct_label_harness fwd < cases.tsv > cpp.tsv   (direct_label_harness.cpp, built alone)
    python direct_label_harness.py compare py.tsv cpp.tsv

rocKE's record: ``identity_supports_problem`` then ``plan_for`` (the forward problem of
the graph; for ``direct_dgrad_pp_mfma`` the dgrad problem, whose plan is a forward launch
over the transposed problem). Graphs of either layout (packed NCHW or NHWC strides).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import conv_label_harness_common as _h

NODE_TYPE = {"fwd": "ConvolutionFwdAttributes", "dgrad": "ConvolutionBwdAttributes"}
MAX_TENSOR_BYTES = 0x7F000000


def _packed(t) -> bool:
    d, s = t["dims"], t["strides"]
    if len(d) != 4:
        return False
    nchw = [d[1] * d[2] * d[3], d[2] * d[3], d[3], 1]
    nhwc = [d[1] * d[2] * d[3], 1, d[3] * d[1], d[1]]
    return s in (nchw, nhwc)


def graph_problem(graph: dict, direction: str):
    """(N, C, K, H, W, KH, KW, sH, sW, pH, pW, dH, dW, G, dtype) of a 16-bit 2-D graph
    (the forward problem; dgrad: dX's extents), or None."""
    nodes = graph.get("nodes", [])
    if len(nodes) != 1 or nodes[0].get("type") != _h.NODE_TYPE[direction]:
        return None
    node = nodes[0]
    tensors = {t["uid"]: t for t in graph["tensors"]}
    if direction == "fwd":
        x = tensors[node["inputs"]["x_tensor_uid"]]
        y = tensors[node["outputs"]["y_tensor_uid"]]
    else:
        y = tensors[node["inputs"]["dy_tensor_uid"]]
        x = tensors[node["outputs"]["dx_tensor_uid"]]
    w = tensors[node["inputs"]["w_tensor_uid"]]
    if any(t["data_type"] not in ("half", "bfloat16") for t in (x, w, y)):
        return None
    if not (_packed(x) and _packed(w) and _packed(y)):
        return None
    par = node["parameters"]
    if par["pre_padding"] != par["post_padding"] or len(par["stride"]) != 2:
        return None
    n, c, h, wi = x["dims"]
    k, cpg, kh, kw = w["dims"]
    if c % cpg:
        return None
    dtype = "fp16" if x["data_type"] == "half" else "bf16"
    return (
        n,
        c,
        k,
        h,
        wi,
        kh,
        kw,
        *par["stride"],
        *par["pre_padding"],
        *par["dilation"],
        c // cpg,
        dtype,
    )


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
    return ("B" + rec[1:]) if big else rec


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
    files = []
    for g in args.graphs:
        files += (
            sorted(glob.glob(os.path.join(g, "*.json"))) if os.path.isdir(g) else [g]
        )
    problems = []
    for f in files:
        if keep is not None and os.path.basename(f) not in keep:
            continue
        prob = graph_problem(json.loads(Path(f).read_text()), args.direction)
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
    accepted = 0
    with open(args.cases, "w") as cases, open(args.records, "w") as records:
        for name, prob, label, ident in pairs:
            cases.write(f"{name}\t{' '.join(str(v) for v in prob)}\t{label}\n")
            rec = label_record(ident, prob, rocke, args.direction == "dgrad")
            accepted += rec[0] in "AB"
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
        if a.startswith("B") and b == "D":
            conservative += 1
            continue
        if a.startswith("D") and b == "D":
            continue
        if a.startswith("B"):
            a = "A" + a[1:]
        if a != b:
            bad.append((key, a, b))
    accepted = sum(1 for k in keys if py.get(k, "")[:1] in ("A", "B"))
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
    e.add_argument("--direction", choices=sorted(NODE_TYPE), default="fwd")
    e.add_argument("--graphs", action="append", required=True)
    e.add_argument("--graph-map", default=None)
    e.add_argument("--kdp", action="append", required=True)
    e.add_argument("--cases", required=True)
    e.add_argument("--records", required=True)
    e.add_argument("--perturb", action="store_true")
    e.add_argument("--synth", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("python")
    c.add_argument("cpp")
    c.add_argument("--show", type=int, default=20)
    args = parser.parse_args(argv)
    return emit(args) if args.cmd == "emit" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
