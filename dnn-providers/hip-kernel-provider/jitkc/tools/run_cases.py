#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Runs `jitkc-tools run` cases for a kernel tree: a list of GPU runs, or a dry run of every kernel jitkc-tools run can check.

  run_cases.py BUILD CASES.json --target T          gpu: every case in CASES.json, checked against its reference
  run_cases.py BUILD --dry-run ROOT... [--targets gfx1151,gfx942]
                                                    nogpu: every descriptor under the ROOTs that names an operation
                                                    (or has a <name>.run.py beside it) validates, compiles and
                                                    binds on one of the targets

BUILD is a jitkc build directory or an install prefix. CASES.json is a list of
  {"what": "<label>", "desc": "<descriptor, relative to CASES.json>", "args": ["--knobs", "{...}", ...],
   "wmma_layout": ["gfx11", ...]}
and each case must pass (`jitkc-tools run` exit 0 and "ok"). A case with "wmma_layout" (an RDNA WMMA kernel) runs only on
a target with WMMA in one of those layouts (target.wmma_layout) and is SKIP elsewhere. `jitkc-tools run` takes the GPU
lock itself, after validation and compile.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
JITKC_TOOLS = os.path.join(HERE, "jitkc-tools")
sys.path.insert(0, HERE)


def jitkc_tools_run(build, *args, timeout=900):
    cmd = [sys.executable, JITKC_TOOLS, "run", "--build", build] + list(args)
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    try:
        rec = json.loads(r.stdout)
    except json.JSONDecodeError:
        rec = {"_stdout": r.stdout[-800:], "_stderr": r.stderr[-800:]}
    return r.returncode, rec, time.monotonic() - t0


def target_facts(build, target):
    from jitkc_run import capi

    api = capi.Api(build)
    try:
        return api.target_facts(target) or {}
    finally:
        api.close()


def gpu(build, cases_file, target):
    fails = 0
    base = os.path.dirname(os.path.abspath(cases_file))
    facts = None
    for c in json.load(open(cases_file)):
        if "wmma_layout" in c:
            if facts is None:
                facts = target_facts(build, target)
            if not (
                facts.get("has_wmma") and facts.get("wmma_layout") in c["wmma_layout"]
            ):
                print(
                    "SKIP %s: RDNA WMMA kernel (wmma_layout %s); target %s"
                    % (c["what"], " or ".join(c["wmma_layout"]), target)
                )
                continue
        code, rec, dt = jitkc_tools_run(
            build, "--target", target, os.path.join(base, c["desc"]), *c.get("args", [])
        )
        outs = rec.get("check", {}).get("outputs", {})
        summary = ", ".join(
            "%s %.2e/%s"
            % (
                n,
                o.get("max_err", -1),
                (
                    ("%.2e" % o["budget"]["limit"])
                    if "budget" in o
                    else "bits=%s" % o.get("bit_diffs")
                ),
            )
            for n, o in outs.items()
        )
        t = rec.get("time", {}).get("candidate")
        extra = (
            " | %.1f us, %s TFLOP/s" % (t["median_us"], t.get("tflop_per_s"))
            if t
            else ""
        )
        ok = code == 0 and rec.get("ok")
        fails += not ok
        print(
            "%s %s: %s%s (%.1f s, lock wait %s s) %s"
            % (
                "PASS" if ok else "FAIL",
                c["what"],
                summary,
                extra,
                dt,
                rec.get("gpu_lock", {}).get("wait_s"),
                "" if ok else json.dumps(rec.get("error")),
            )
        )
    return fails


def dry_run(build, roots, targets):
    from jitkc_run import ops

    fails = 0
    for desc in ops.runnable_under(roots):
        name = os.path.basename(desc)[: -len(".jitkcd.json")]
        tried = []
        for t in targets:
            code, rec, dt = jitkc_tools_run(
                build, "--target", t, desc, "--dry-run", timeout=300
            )
            if code == 0 and rec.get("phase") == "compiled":
                print("PASS dry run %s on %s (%.1f s)" % (name, t, dt))
                break
            tried.append("%s: %s" % (t, json.dumps(rec.get("error"))[:300]))
        else:
            fails += 1
            print("FAIL dry run %s: %s" % (name, "; ".join(tried)))
    return fails


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("build")
    ap.add_argument("cases", nargs="?")
    ap.add_argument("--target", default="gfx1151")
    ap.add_argument("--dry-run", nargs="+", metavar="ROOT")
    ap.add_argument(
        "--targets",
        default="gfx1151,gfx942",
        help="--dry-run: targets to try, in order",
    )
    a = ap.parse_args()
    build = os.path.abspath(a.build)
    if a.dry_run:
        fails = dry_run(
            build, [os.path.abspath(r) for r in a.dry_run], a.targets.split(",")
        )
    elif a.cases:
        fails = gpu(build, a.cases, a.target)
    else:
        ap.error("CASES.json or --dry-run ROOT... is required")
    print("%d failures" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
