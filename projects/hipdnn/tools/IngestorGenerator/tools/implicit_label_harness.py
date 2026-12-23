#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Python side of implicit_label_harness.cpp: the label-carried split-K and patch forward
launches against rocKE's own launch code, over (problem, label) pairs.

  emit --kdp <ig fwd KDP> [--kdp ...] [--problems <tsv: n c k hi wi y x sH sW pH pW dH dW
       groups>] [--perturb] [--synth] [--every N] --cases cases.txt --records py.txt
       [--rocke <rocke dir>]
  implicit_label_harness < cases.txt > cpp.txt    (implicit_label_harness.cpp, built alone)
  compare py.txt cpp.txt

--synth adds synthetic problems (synthetic_problems: batches, channel counts on and off
the vector widths, groups, filters, strides, paddings, dilations and extents).

rocKE reference: identity_supports_problem on the launched problem (the width-folded one for
a patch label, as _launch_problem folds it; split-K and every other label as the engine
launches it, unfolded), _grid_for, ConvArgs.to_launch_values (split-K: split_k, ws_ptr,
ws_bytes), the Stage 2 workspace and grid (fwd_split_k_workspace_nbytes,
fwd_split_k_reduce_grid at vec 4). The engine also bounds the grid (65535) and the
24-bit reduction, as rocKE's launch does.
"""
import argparse
import json
import sys
from pathlib import Path

#: rocKE in this checkout (tools/ -> repository root -> dnn-providers).
DEFAULT_ROCKE_ROOT = (
    Path(__file__).resolve().parents[5]
    / "dnn-providers"
    / "hip-kernel-provider"
    / "rocke"
)


def synthetic_problems():
    """(n c k hi wi y x sH sW pH pW dH dW groups) around the forward ig labels' rules:
    the vector widths (C, K % 8 and % 4), groups, the patch fold (1xX filters, stride
    1), split-K's reduction (M * K), and the grid bounds."""
    out = []
    filters = (
        (1, 1, 1, 1, 0, 0, 1, 1),
        (3, 3, 1, 1, 1, 1, 1, 1),
        (3, 3, 2, 2, 1, 1, 1, 1),
        (1, 3, 1, 1, 0, 1, 1, 1),
        (1, 7, 1, 1, 0, 3, 1, 1),
        (3, 3, 1, 1, 2, 2, 2, 2),
        (7, 7, 2, 2, 3, 3, 1, 1),
    )
    for n in (1, 3, 32):
        for hi, wi in ((7, 7), (14, 15), (56, 56), (1, 1604)):
            for y, x, sh, sw, ph, pw, dh, dw in filters:
                for g in (1, 2):
                    for cpg, kpg in ((8, 16), (12, 24), (64, 64), (68, 96), (256, 128)):
                        out.append(
                            [
                                n,
                                g * cpg,
                                g * kpg,
                                hi,
                                wi,
                                y,
                                x,
                                sh,
                                sw,
                                ph,
                                pw,
                                dh,
                                dw,
                                g,
                            ]
                        )
    return out


def load_rocke(rk):
    sys.path[:0] = [f"{rk}/library", f"{rk}/platform/python"]


def problems(path, perturb):
    out = []
    for line in open(path):
        v = [int(x) for x in line.split()]
        if len(v) != 14:
            continue
        out.append(v)
        if perturb:
            n, c, k, hi, wi, y, x, sh, sw, ph, pw, dh, dw, g = v
            out += [
                [n * 3, c, k, hi, wi + 1, y, x, sh, sw, ph, pw, dh, dw, g],
                [n, c + 4 * g, k, hi, wi, y, x, sh, sw, ph, pw, dh, dw, g],
                [n, c, k + 8 * g, hi + 3, wi, y, x, sh, sw, ph, pw, dh, dw, g],
                [1, c, k, hi, wi, y, x, sh, sw, ph, pw, dh, dw, g],
            ]
    return out


def emit(a):
    load_rocke(a.rocke)
    from kernels.conv.kernel_identity import KernelIdentity, identity_supports_problem
    from kernels.common._conv_implicit_gemm_common import ConvProblem
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_implicit_gemm_dgrad import fold_width
    from kernels.common.conv_fwd_split_k_reduce import (
        FwdSplitKReduceSpec,
        fwd_split_k_reduce_grid,
    )
    from benchmarks.common.benchmark_implicit_gemm_conv import _grid_for

    kernels = []
    for f in a.kdp:
        for k in json.load(open(f))["kernelDescriptors"]:
            m = k["metadata"]
            ident = KernelIdentity.from_label(m["instance_id"])
            if ident.split_k <= 1 and not ident.patch:
                continue  # launches exactly as its base (his code, his golden tests)
            kernels.append((m, ident, int(m.get("split_c", 1))))
    probs = problems(a.problems, a.perturb) if a.problems else []
    if a.synth:
        probs += synthetic_problems()
    cases = open(a.cases, "w")
    recs = open(a.records, "w")
    n = 0
    for pi, v in enumerate(probs):
        nn, c, kk, hi, wi, y, x, sh, sw, ph, pw, dh, dw, g = v
        if c % g or kk % g:
            continue
        p = ConvProblem(
            N=nn,
            Hi=hi,
            Wi=wi,
            C=c,
            K=kk,
            Y=y,
            X=x,
            sH=sh,
            sW=sw,
            pH=ph,
            pW=pw,
            dH=dh,
            dW=dw,
            groups=g,
        )
        for ki, (m, ident, degree) in enumerate(kernels):
            if (pi * len(kernels) + ki) % a.every:
                continue
            tag = f"p{pi}k{ki}"
            cases.write(
                " ".join(
                    map(
                        str,
                        [
                            tag,
                            m["tile_m"],
                            m["tile_n"],
                            m["tile_k"],
                            m["warp_m"],
                            m["warp_n"],
                            m["vector_size_a"],
                            m["vector_size_b"],
                            m["vector_size_c"],
                            m["grouped"],
                            degree,
                            int(ident.patch),
                        ]
                        + v,
                    )
                )
                + "\n"
            )
            recs.write(
                record(
                    tag,
                    p,
                    ident,
                    degree,
                    ConvArgs,
                    identity_supports_problem,
                    fold_width,
                    _grid_for,
                    FwdSplitKReduceSpec,
                    fwd_split_k_reduce_grid,
                )
                + "\n"
            )
            n += 1
    print("cases", n, "kernels", len(kernels), "problems", len(probs))
    cases.close()
    recs.close()
    return 0


def record(
    tag, p, ident, degree, ConvArgs, supports, fold_width, grid_for, RSpec, rgrid
):
    try:
        lp = fold_width(p) if ident.patch else p
        if ident.patch and (lp.X != 1):
            return f"{tag} 0"
        ok, _ = supports(ident, lp, llvm_flavor=ident.llvm_flavor)
        if not ok:
            return f"{tag} 0"
        gx, gy, gz = grid_for("fwd", lp, ident, degree if degree > 1 else None)
        if gx > 65535 or gy > 65535 or gz > 65535:
            return f"{tag} 0"
        args = ConvArgs.from_problem(
            lp, tile_m=ident.tile_m, tile_n=ident.tile_n, tile_k=ident.tile_k
        )
        out = [tag, 1, gx, gy, gz, ident.warp_m * ident.warp_n * 64]
        if degree > 1:
            elems = args.gemm_m * p.K
            ws = 4 * degree * elems
            if elems % 4 or ws > 2**31 - 1:
                return f"{tag} 0"
            # The engine refuses a degree that leaves a trailing K slice empty: ks as
            # ConvArgs._split_values rounds it (K_gemm over the degree, up to tile_k).
            ks = -(-args.gemm_k // (ident.tile_k * degree)) * ident.tile_k
            if (degree - 1) * ks >= args.gemm_k:
                return f"{tag} 0"
            vals = args.to_launch_values(
                0, 0, 0, 0, 0, 0, split_k=degree, ws_ptr=0, ws_bytes=ws
            )
        else:
            vals = args.to_launch_values(0, 0, 0, 0, 0, 0)
        names = [n for n, _ in args.arg_names(two_stage=degree > 1)]
        body = [
            n for n in names[6:] if n not in ("ws_ptr", "ws_bytes", "ks", "ks_count")
        ]
        out += [vals[n] for n in body]
        if degree > 1:
            out += [
                vals["ks"],
                vals["ks_count"],
                elems,
                ws,
                rgrid(RSpec(dtype_d="fp16", vec=4, degree=degree), elems)[0],
                256,
            ]
        return " ".join(map(str, out))
    except (ValueError, ZeroDivisionError):
        return f"{tag} 0"


def compare(a):
    py = dict(l.split(" ", 1) for l in open(a.py).read().splitlines())
    cc = dict(l.split(" ", 1) for l in open(a.cpp).read().splitlines())
    bad = [t for t in py if py[t] != cc.get(t)]
    acc = sum(v.startswith("1") for v in py.values())
    print(f"pairs {len(py)} accepted {acc} mismatches {len(bad)}")
    for t in bad[:10]:
        print(t, "\n py ", py[t][:300], "\n cpp", cc.get(t, "")[:300])
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emit")
    e.add_argument("--kdp", action="append", required=True)
    e.add_argument("--problems", default=None)
    e.add_argument("--perturb", action="store_true")
    e.add_argument("--synth", action="store_true")
    e.add_argument(
        "--every",
        type=int,
        default=1,
        help="keep every N-th (problem, label) pair (a quicker sample)",
    )
    e.add_argument("--cases", required=True)
    e.add_argument("--records", required=True)
    e.add_argument("--rocke", type=Path, default=DEFAULT_ROCKE_ROOT)
    c = sub.add_parser("compare")
    c.add_argument("py")
    c.add_argument("cpp")
    a = ap.parse_args(argv)
    if a.cmd == "emit" and not (a.problems or a.synth):
        ap.error("emit needs --problems or --synth")
    return emit(a) if a.cmd == "emit" else compare(a)


if __name__ == "__main__":
    sys.exit(main())
