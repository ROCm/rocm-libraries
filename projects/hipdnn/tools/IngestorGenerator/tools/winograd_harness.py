#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Python-vs-C++ harness of the Winograd instances of the gfx950 conv AOT engines.

``emit`` writes the cases (graph problem x pipeline label) and the Python records
(``winograd_plan`` of ``builders/common/convolution_winograd_aot.py``); the C++ half
(``winograd_harness.cpp``, built on ``packs/ConvWinogradGeometry.hpp``) reads the cases
on stdin and writes its records; ``compare`` diffs them::

    python winograd_harness.py emit --graphs <graphs-kept> --direction fwd \\
        --labels labels.txt --cases cases.tsv --records py.tsv [--perturb] [--synth N]
    ./winograd_harness < cases.tsv > cpp.tsv
    python winograd_harness.py compare py.tsv cpp.tsv

A record is ``D`` (declined) or ``A`` + chunks, workspace layout and every launch (grid,
block, each kernel argument's value or buffer + offset).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from pathlib import Path

DEFAULT_ROCKE_ROOT = (
    Path(__file__).resolve().parents[5] / "dnn-providers" / "hip-kernel-provider" / "rocke"
)
NODE = {"fwd": ("ConvolutionFwdAttributes", "x_tensor_uid", "y_tensor_uid"),
        "dgrad": ("ConvolutionBwdAttributes", "dx_tensor_uid", "dy_tensor_uid")}  # fmt: skip
BUFS = {"x": "X", "w": "W", "y": "Y", "U": "U", "V": "V", "M": "M", "e": "E"}


def _layout(t):
    d, s = t["dims"], t["strides"]
    if len(d) != 4:
        return None
    n, c, h, w = d
    if s == [c * h * w, h * w, w, 1]:
        return "nchw"
    if s == [h * w * c, 1, w * c, c]:
        return "nhwc"
    return None


def graph_problem(graph: dict, direction: str):
    """(N, C, K, H, W, KH, KW, sH, sW, pH, pW, dH, dW, G, dtype, nchw) in forward terms
    (dgrad: X = dX); nchw: the pipeline's input (X, or dY for dgrad) is NCHW. None when the
    graph is not a packed 2-D 16-bit conv."""
    nodes = graph.get("nodes", [])
    typ, xin, yout = NODE[direction]
    if len(nodes) != 1 or nodes[0].get("type") != typ:
        return None
    node = nodes[0]
    tensors = {t["uid"]: t for t in graph["tensors"]}
    if direction == "fwd":
        x = tensors[node["inputs"]["x_tensor_uid"]]
        y = tensors[node["outputs"]["y_tensor_uid"]]
    else:
        x = tensors[node["outputs"]["dx_tensor_uid"]]
        y = tensors[node["inputs"]["dy_tensor_uid"]]
    w = tensors[node["inputs"]["w_tensor_uid"]]
    if any(t["data_type"] not in ("half", "bfloat16") for t in (x, w, y)):
        return None
    if None in (_layout(x), _layout(w), _layout(y)):
        return None
    par = node["parameters"]
    if par["pre_padding"] != par["post_padding"] or len(par["stride"]) != 2:
        return None
    n, c, h, wi = x["dims"]
    k, cpg, kh, kw = w["dims"]
    if c % cpg:
        return None
    dtype = "fp16" if x["data_type"] == "half" else "bf16"
    return (n, c, k, h, wi, kh, kw, *par["stride"], *par["pre_padding"], *par["dilation"],
            c // cpg, dtype, int(_layout(x if direction == "fwd" else y) == "nchw"))  # fmt: skip


def perturbations(p):
    n, c, k, h, w, kh, kw, sh, sw, ph, pw, dh, dw, g, dt, xn = p
    out = []
    for dn, dc, dk, dhh, dww in ((0, 0, 0, 0, 1), (0, 0, 0, 0, 3), (0, 0, 0, 1, 7),
                                 (0, 4, 0, 0, 0), (0, 8, 16, 0, 0), (0, 0, 1, 0, 0),
                                 (n * 7, 0, 0, 0, 0), (n * 63, 0, 0, 0, 0)):  # fmt: skip
        out.append((n + dn, c + dc, k + dk, h + dhh, w + dww, kh, kw, sh, sw, ph, pw, dh, dw,
                    g, dt, xn))  # fmt: skip
    out.append((n, c, k, h, w, kh, kw, sh, sw, ph, pw, dh, dw, g, dt, 1 - xn))
    return out


def synthetic_problems(rng, count, dtype):
    out = []
    for _ in range(count):
        g = rng.choice((1, 1, 1, 2, 4))
        cpg = rng.choice((1, 3, 8, 16, 24, 64, 96, 256, 512, 1024))
        kpg = rng.choice((1, 4, 8, 32, 64, 128, 512, 2048))
        d = rng.choice((1, 1, 1, 2, 3, 6, 12, 24))
        p = rng.choice((0, 1, d, 2 * d, rng.randrange(0, 3 * d + 1)))
        n = rng.choice((1, 2, 3, 4, 8, 16, 32, 128, 256))
        h = rng.choice((1, 2, 3, 5, 7, 8, 13, 16, 32, 56, 65, 128, 224))
        w = rng.choice((1, 2, 3, 5, 7, 8, 13, 16, 32, 56, 65, 128, 224))
        out.append((n, g * cpg, g * kpg, h, w, 3, 3, 1, 1, p, p, d, d, g, dtype,
                    rng.choice((0, 1))))  # fmt: skip
    return out


def record(WA, label, prob, direction):
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    n, c, k, h, w, kh, kw, sh, sw, ph, pw, dh, dw, g, dt, xn = prob
    try:
        lab = WA.parse_label(label)
        if lab.io != dt or (WA.stage_spec(lab.k2).nchw and not xn):
            return "D"
        problem = ConvProblem(N=n, Hi=h, Wi=w, C=c, K=k, Y=kh, X=kw, sH=sh, sW=sw, pH=ph,
                              pW=pw, dH=dh, dW=dw, groups=g)  # fmt: skip
        if problem.Ho <= 0 or problem.Wo <= 0:
            return "D"
        pl = WA.winograd_plan(label, problem, direction, bool(WA.stage_spec(lab.k2).nchw))
    except (ValueError, ZeroDivisionError):
        return "D"
    ws = ",".join(f"{k}:{o}:{b}" for k, (o, b) in pl["workspace"].items())
    parts = [f"A c={pl['chunks']} ws={ws} wsb={pl['ws_bytes']} xc={pl['x_chunk']} yc={pl['y_chunk']}"]
    for launch, chunk, grid, block, args in pl["steps"]:
        a = []
        for nm, v in args:
            a.append(f"{nm}=*{BUFS[v[1]]}+{v[2]}" if isinstance(v, tuple) else f"{nm}={v}")
        parts.append(f"{launch}@{chunk}:{grid[0]},{grid[1]},{grid[2]}:{block}:{'|'.join(a)}")
    return " ".join(parts)


def synthetic_labels(WA, rng, count):
    """Random valid pipelines over the AOT grid's binaries (both I/O dtypes, both K1
    readers, every K2 form)."""
    from benchmarks.common.benchmark_winograd_conv import k3_configs, k3_label
    from kernels.common import conv_winograd_fwd_rt as W

    specs = list(WA._stage_specs().values())
    out = set()
    tries = 0
    while len(out) < count and tries < count * 50:
        tries += 1
        io = rng.choice(("fp16", "bf16"))
        mh, mw = rng.choice(W.AOT_TILES)
        op, ps = W.pipeline_dtypes((mh, mw), io)
        if op == "bf16" and rng.random() < 0.5:
            op = "fp16"
        of = lambda st: [s for s in specs if s.stage == st and s.io_dtype == io  # noqa: E731
                         and (st == "K2a" or ((s.mh, s.mw) == (mh, mw) and s.operand_dtype == op))]
        k1 = rng.choice(of("K1"))
        k2 = rng.choice([s for s in of("K2") if s.prescale == ps] or [None])
        k4 = rng.choice([s for s in of("K4") if s.prescale == ps] or [None])
        if k2 is None or k4 is None:
            continue
        k2a = ""
        if ps and not k2.fused:
            k2a = f"-k2a={rng.choice(of('K2a')).kernel_name()}"
        cfg = rng.choice(k3_configs("gfx950"))
        va = rng.choice((1, 2, 4, 8))
        vc = 1 if cfg[7] == "default" else rng.choice((1, 2, 4, 8))
        k3 = f"wino_rt_k3i_{op}_{k3_label(cfg)}_va{va}_vc{vc}"
        label = (f"winograd-{io}-F{mh}x{mw}-op={op}-ps={int(ps)}-k1={k1.kernel_name()}{k2a}"
                 f"-k2={k2.kernel_name()}-k3=implicit:{k3}-k4={k4.kernel_name()}")  # fmt: skip
        if WA.label_reason(label) is None:
            out.add(label)
    return sorted(out)


def emit(args) -> int:
    sys.path[:0] = [str(args.rocke_root / "platform/python"), str(args.rocke_root / "library")]
    from builders.common import convolution_winograd_aot as WA

    labels = []
    for path in args.labels or []:
        for line in Path(path).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                labels.append(WA.strip_label(line.split("\t")[0].split()[0]))
    rng = random.Random(args.seed)
    if args.synth_labels:
        labels += synthetic_labels(WA, rng, args.synth_labels)
    labels = list(dict.fromkeys(labels))
    problems = []
    for g in args.graphs or []:
        files = sorted(glob.glob(os.path.join(g, "*.json"))) if os.path.isdir(g) else [g]
        for f in files:
            prob = graph_problem(json.loads(Path(f).read_text()), args.direction)
            if prob is None or prob[5:9] != (3, 3, 1, 1):
                continue
            problems.append((os.path.basename(f), prob))
            if args.perturb:
                for i, q in enumerate(perturbations(prob)):
                    problems.append((f"{os.path.basename(f)}~{i}", q))
    for dt in ("fp16", "bf16"):
        for i, q in enumerate(synthetic_problems(rng, args.synth, dt)):
            problems.append((f"synth{dt}~{i}", q))
    accepted = n = bad = 0
    if args.cpp:
        # Streaming: the C++ half runs beside, one case at a time, nothing stored.
        import subprocess

        proc = subprocess.Popen([args.cpp], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True, bufsize=1)  # fmt: skip
        for name, prob in problems:
            for label in labels:
                if WA.parse_label(label).io != prob[14]:
                    continue
                n += 1
                proc.stdin.write(f"{name}\t{args.direction}\t{' '.join(map(str, prob))}\t{label}\n")
                proc.stdin.flush()
                got = proc.stdout.readline().rstrip("\n").split("\t", 2)[2]
                rec = record(WA, label, prob, args.direction)
                accepted += rec.startswith("A")
                if rec != got:
                    bad += 1
                    if bad <= args.show:
                        print(f"MISMATCH {name} {label}\n  py : {rec[:1500]}\n  cpp: {got[:1500]}")
        proc.stdin.close()
        proc.wait()
        print(f"problems {len(problems)} labels {len(labels)} pairs {n} accepted {accepted} "
              f"mismatches {bad}")  # fmt: skip
        return 1 if bad else 0
    with open(args.cases, "w") as cases, open(args.records, "w") as records:
        for name, prob in problems:
            for label in labels:
                if WA.parse_label(label).io != prob[14]:
                    continue
                n += 1
                cases.write(f"{name}\t{args.direction}\t{' '.join(map(str, prob))}\t{label}\n")
                rec = record(WA, label, prob, args.direction)
                accepted += rec.startswith("A")
                records.write(f"{name}\t{label}\t{rec}\n")
    print(f"problems {len(problems)} labels {len(labels)} pairs {n} accepted {accepted}")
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
    bad = [(k, py.get(k), cpp.get(k)) for k in keys if py.get(k) != cpp.get(k)]
    accepted = sum(1 for k in keys if py.get(k, "").startswith("A"))
    print(f"pairs {len(keys)} python-accepted {accepted} mismatches {len(bad)}")
    for key, a, b in bad[: args.show]:
        print(f"{key[0]} {key[1]}\n  py : {a}\n  cpp: {b}")
    return 1 if bad else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emit")
    e.add_argument("--rocke-root", type=Path, default=DEFAULT_ROCKE_ROOT)
    e.add_argument("--direction", choices=sorted(NODE), default="fwd")
    e.add_argument("--graphs", action="append")
    e.add_argument("--labels", action="append")
    e.add_argument("--synth-labels", type=int, default=0)
    e.add_argument("--synth", type=int, default=0)
    e.add_argument("--seed", type=int, default=1)
    e.add_argument("--perturb", action="store_true")
    e.add_argument("--cases", default=None)
    e.add_argument("--records", default=None)
    e.add_argument("--cpp", default=None, help="the C++ harness binary: compare streaming")
    e.add_argument("--show", type=int, default=5)
    c = sub.add_parser("compare")
    c.add_argument("python")
    c.add_argument("cpp")
    c.add_argument("--show", type=int, default=5)
    args = parser.parse_args(argv)
    return emit(args) if args.cmd == "emit" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
