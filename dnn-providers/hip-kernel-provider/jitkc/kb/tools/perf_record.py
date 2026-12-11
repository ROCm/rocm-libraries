#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Append one performance measurement to a JSON-lines results file, or show a file.

  perf_record.py add results.jsonl --kernel gemm_wmma_lds --knobs '{"bm":128,"bn":128}' \
      --shape M=4096,N=4096,K=4096 --time-ms 7.97 --flops 2*M*N*K \
      --baseline hipblaslt=6.10 --target gfx1151 --method "hipEvent, 3 warmup, 10 iters, under the GPU lock" \
      [--key <artifact key>] [--note "..."] [--hypothesis "..."] [--verdict keep|revert|pending]

  perf_record.py show results.jsonl [--kernel NAME] [--last N]

--flops / --bytes are expressions over the --shape names (integers, + - * / // and parentheses);
the record gets tflops or gbps from them. --knobs also accepts k=v,k=v. --baseline name=time_ms may be
repeated; each baseline gets speedup = baseline_time / time (above 1 means faster than the baseline).
Fields that were not measured are absent, never zero.
"""
import argparse
import ast
import datetime
import json
import operator
import os
import socket
import subprocess
import sys

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def eval_expr(text, names):
    """Evaluates an arithmetic expression over shape names; no other Python is accepted."""

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in names:
                raise ValueError("unknown shape name '%s' in '%s'" % (n.id, text))
            return names[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression '%s'" % text)

    return ev(ast.parse(text, mode="eval"))


def parse_kv(text):
    """'a=1,b=f16' -> {'a': 1, 'b': 'f16'}; JSON objects pass through."""
    if not text:
        return {}
    text = text.strip()
    if text.startswith("{"):
        return json.loads(text)
    out = {}
    for item in text.split(","):
        k, _, v = item.partition("=")
        v = v.strip()
        try:
            out[k.strip()] = int(v)
        except ValueError:
            try:
                out[k.strip()] = float(v)
            except ValueError:
                out[k.strip()] = {"true": True, "false": False}.get(v, v)
    return out


def git_sha():
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.check_output(
            ["git", "-C", here, "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def cmd_add(a):
    shape = parse_kv(a.shape)
    rec = {
        "schema": "jitkc.perf/v0",
        "when": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "kernel": a.kernel,
        "knobs": parse_kv(a.knobs),
        "shape": shape,
        "time_ms": a.time_ms,
    }
    for k in ("target", "key", "method", "note", "hypothesis", "verdict", "dtype"):
        if getattr(a, k):
            rec[k] = getattr(a, k)
    sha = git_sha()
    if sha:
        rec["git"] = sha
    if a.flops:
        rec["flops"] = eval_expr(a.flops, shape)
        rec["tflops"] = round(rec["flops"] / (a.time_ms * 1e-3) / 1e12, 4)
    if a.bytes:
        rec["bytes"] = eval_expr(a.bytes, shape)
        rec["gbps"] = round(rec["bytes"] / (a.time_ms * 1e-3) / 1e9, 2)
    if a.baseline:
        rec["baselines"] = {}
        for b in a.baseline:
            name, _, t = b.partition("=")
            t = float(t)
            rec["baselines"][name] = {"time_ms": t, "speedup": round(t / a.time_ms, 4)}
    with open(a.file, "a", newline="\n") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    print(json.dumps(rec, indent=2, sort_keys=True))
    return 0


def cmd_show(a):
    rows = []
    with open(a.file) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                if not a.kernel or r.get("kernel") == a.kernel:
                    rows.append(r)
    for r in rows[-a.last :]:
        perf = (
            ("%.2f TFLOP/s" % r["tflops"])
            if "tflops" in r
            else ("%.1f GB/s" % r["gbps"]) if "gbps" in r else ""
        )
        base = " ".join(
            "%s x%.2f" % (n, b["speedup"]) for n, b in r.get("baselines", {}).items()
        )
        knobs = ",".join("%s=%s" % kv for kv in sorted(r.get("knobs", {}).items()))
        shape = ",".join("%s=%s" % kv for kv in r.get("shape", {}).items())
        print(
            "%s  %-18s %-10s %9.4f ms  %-16s %-24s %s  [%s] %s"
            % (
                r["when"][:16],
                r["kernel"],
                r.get("target", ""),
                r["time_ms"],
                perf,
                base,
                shape,
                knobs,
                r.get("verdict", ""),
            )
        )
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add")
    p.add_argument("file")
    p.add_argument("--kernel", required=True)
    p.add_argument("--knobs", default="")
    p.add_argument(
        "--shape", default="", help="M=4096,N=4096 (names usable in --flops/--bytes)"
    )
    p.add_argument(
        "--time-ms", type=float, required=True, help="median kernel time per launch"
    )
    p.add_argument("--flops", help="expression, e.g. 2*M*N*K")
    p.add_argument("--bytes", help="expression, e.g. 2*(M*K+N*K+M*N)")
    p.add_argument("--baseline", action="append", help="name=time_ms (repeatable)")
    p.add_argument("--target")
    p.add_argument("--dtype")
    p.add_argument("--key", help="artifact content key from jitkc")
    p.add_argument("--method", help="how the time was measured")
    p.add_argument("--hypothesis")
    p.add_argument("--verdict", choices=["keep", "revert", "pending", "baseline"])
    p.add_argument("--note")
    p.set_defaults(fn=cmd_add)
    s = sub.add_parser("show")
    s.add_argument("file")
    s.add_argument("--kernel")
    s.add_argument("--last", type=int, default=20)
    s.set_defaults(fn=cmd_show)
    a = ap.parse_args()
    try:
        return a.fn(a)
    except (ValueError, OSError, json.JSONDecodeError) as e:
        print("perf_record: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
