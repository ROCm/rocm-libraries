# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Command line of `jitkc-tools run` (tools/jitkc-tools run ...). JSON record on stdout; progress on stderr.

Exit codes: 0 ok; 1 the check failed; 2 rejected before the GPU (validation or compile); 3 GPU / HIP error.
"""
import argparse
import json
import os
import sys

from . import lock as lockmod, ops as opsmod, runner


def _json_arg(s, what):
    if s is None:
        return {}
    if s.startswith("@"):
        s = open(s[1:]).read()
    try:
        v = json.loads(s)
    except json.JSONDecodeError as e:
        raise SystemExit("jitkc-tools run: --%s is not JSON: %s" % (what, e))
    if not isinstance(v, dict):
        raise SystemExit("jitkc-tools run: --%s must be a JSON object" % what)
    return v


def _kv(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def perf_record(rec):
    """The timed part of a run record in perf_record.py's jitkc.perf/v0 shape (one schema for both tools)."""
    import datetime
    import socket

    t = rec["time"]
    c = t["candidate"]
    out = {
        "schema": "jitkc.perf/v0",
        "when": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "kernel": rec.get("kernel"),
        "knobs": rec.get("knobs"),
        "shape": rec.get("problem"),
        "time_ms": round(c["median_us"] / 1e3, 6),
        "target": rec.get("target"),
        "key": rec.get("key"),
        "method": "jitkc-tools run: %s timer, %s rounds alternating, %s reps, warm %s ms, batch %s; median of round medians"
        % (
            t["protocol"]["timer"],
            t["protocol"]["rounds"],
            t["protocol"]["reps"],
            t["protocol"]["warm_ms"],
            t["protocol"]["batch"],
        ),
        "verdict": "pending",
        "correct": rec.get("ok"),
        "source": "jitkc.run/v0",
    }
    if "tflop_per_s" in c:
        out["tflops"] = c["tflop_per_s"]
    if "gb_per_s" in c:
        out["gbps"] = c["gb_per_s"]
    if "reference" in t:
        ref_ms = t["reference"]["median_us"] / 1e3
        out["baselines"] = {
            "variant %s"
            % json.dumps(rec.get("oracle", {}).get("reference_knobs")): {
                "time_ms": round(ref_ms, 6),
                "speedup": t.get("speedup_vs_reference"),
            }
        }
    return out


def parser():
    p = argparse.ArgumentParser(
        prog="jitkc-tools run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("descriptor", help="<kernel>.jitkcd.json")
    p.add_argument("--target", default=os.environ.get("JITKC_TARGET", "gfx1151"))
    p.add_argument(
        "--build",
        default=os.environ.get("JITKC_BUILD"),
        help="jitkc build dir (libjitkc.so)",
    )
    p.add_argument(
        "--knobs", help="JSON object (or @file); unset knobs take descriptor defaults"
    )
    p.add_argument(
        "--knob", action="append", metavar="K=V", help="one knob (repeatable)"
    )
    p.add_argument(
        "--problem",
        help="JSON object (or @file) of the operation's roles; unset ones take its smoke problem or derive. "
        "A kernel param name sets that argument directly",
    )
    p.add_argument(
        "--param", action="append", metavar="P=V", help="one runtime param (repeatable)"
    )
    p.add_argument("--fusion", help="fusion request JSON (jitkc.fusion/v0) or @file")
    p.add_argument(
        "--check",
        default="auto",
        help="auto | cpu | torch | variant:'{knob overrides}' | artifact:PREFIX (jitkc compile -o PREFIX) | none",
    )
    p.add_argument(
        "--exact",
        action="store_true",
        help="variant/artifact: require bit-identical outputs",
    )
    p.add_argument(
        "--baseline-bound",
        type=float,
        default=0.0,
        help="variant/artifact: known error bound B of the reference object; ErrorBudget(T, B) then certifies T",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--tensors",
        help="ad-hoc shapes for a kernel without an operation: JSON {param: 'expr, expr'}",
    )
    p.add_argument(
        "--derive",
        help="ad-hoc derived params for a kernel without an operation: JSON {param: expr}",
    )
    p.add_argument(
        "--op",
        help="kernel without an operation: tolerance class of every output (kb/policy/tolerances.json)",
    )
    p.add_argument(
        "--time",
        action="store_true",
        help="time the candidate (and the reference variant), interleaved",
    )
    p.add_argument("--timing", choices=["events", "staged"], default="events")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--warm-ms", type=float, default=30.0)
    p.add_argument("--sample-ms", type=float, default=10.0)
    p.add_argument("--idle-ms", type=float, default=0.0)
    p.add_argument("--max-batch", type=int, default=4096)
    p.add_argument(
        "--time-budget-s",
        type=float,
        default=15.0,
        help="stop adding rounds past this (GPU lock etiquette)",
    )
    p.add_argument(
        "--validate-only",
        action="store_true",
        help="stop after validation (no compile, no GPU)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="stop after compile and launch binding (no GPU)",
    )
    p.add_argument(
        "--no-lock",
        action="store_true",
        help="do not take the GPU lock (small correctness runs only)",
    )
    p.add_argument("--lock-path", default=lockmod.DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--max-bytes", type=int, default=2 << 30)
    p.add_argument("--emit-isa", action="store_true")
    p.add_argument(
        "--repro", metavar="DIR", help="write a reproducer directory on failure"
    )
    p.add_argument("--repro-always", action="store_true")
    p.add_argument(
        "--record",
        metavar="FILE.jsonl",
        help="append a timed run as a jitkc.perf/v0 record (kb/tools/perf_record.py show)",
    )
    p.add_argument(
        "--list-ops",
        action="store_true",
        help="print the operation library and the descriptors under the given roots jitkc-tools run can check",
    )
    p.add_argument("--pretty", action="store_true")
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--list-ops" in argv:
        roots = [
            x for x in argv[argv.index("--list-ops") + 1 :] if not x.startswith("-")
        ]
        print(
            json.dumps(
                {
                    "operations": opsmod.library(),
                    "runnable": opsmod.runnable_under(roots),
                }
            )
        )
        return 0
    a = parser().parse_args(argv)
    a.knobs = dict(_json_arg(a.knobs, "knobs"), **_kv(a.knob))
    a.problem = dict(_json_arg(a.problem, "problem"), **_kv(a.param))
    a.fusion = _json_arg(a.fusion, "fusion") or None
    a.tensors = _json_arg(a.tensors, "tensors")
    a.derive = _json_arg(a.derive, "derive")
    code, rec = runner.run(a)
    if a.record and rec.get("time"):
        with open(a.record, "a", newline="\n") as f:
            f.write(json.dumps(perf_record(rec)) + "\n")
    print(json.dumps(rec, indent=1 if a.pretty else None, sort_keys=False))
    if rec.get("error"):
        e = rec["error"]
        print(
            "jitkc-tools run: %s failed at %s/%s: %s"
            % (rec.get("kernel", a.descriptor), e["phase"], e["stage"], e["message"]),
            file=sys.stderr,
        )
    return code
