#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Runs `jitkc-tools run` cases for a kernel tree: a list of GPU runs, or a dry run of every kernel jitkc-tools run can check.

  run_cases.py BUILD CASES... --target T            gpu: every case of every CASES, checked against its reference
  run_cases.py BUILD --dry-run ROOT... [--targets gfx1151,gfx942]
                                                    nogpu: every descriptor under the ROOTs that names an operation
                                                    (or has a <name>.run.py beside it) validates, compiles and
                                                    binds on every target, or declines it

BUILD is a jitkc build directory or an install prefix. Each CASES is a cases file or a directory; a directory stands for
every per-kernel cases file (<name>.cases.json, beside <name>.jitkcd.json) under it, in path order. A cases file is a
list of
  {"what": "<label>", "desc": "<descriptor, relative to the cases file>", "args": ["--knobs", "{...}", ...],
   "wmma_layout": ["gfx11", ...], "target": {"<fact>": <value or [values]>, ...}}
where a per-kernel file may leave out "desc" (its own descriptor). Each case must pass (`jitkc-tools run` exit 0 and
"ok"). A case with "wmma_layout" (an RDNA WMMA kernel) runs only on a target with WMMA in one of those layouts
(target.wmma_layout) and is SKIP elsewhere. A case with "target" runs only on a target whose facts (the descriptor's
target.* names, e.g. has_mfma, wave_size) equal each given value (or one of a list), and is SKIP elsewhere: a knob
vector the descriptor's constraints allow only on some targets. `jitkc-tools run` takes the GPU lock itself, after
validation and compile. A target jitkc does not know fails the run, and so does a run in which no case ran (none
given, or every one SKIP).

The dry run compiles every descriptor for every target. A decline (the C API status "unsupported": constraints or
the generator's jitkc.require) is n/a; any other failure fails, and so do a descriptor that compiles on none of the
targets and a root with no descriptor to run.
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
    """The target's facts; None for a target jitkc does not know."""
    from jitkc_run import capi

    api = capi.Api(build)
    try:
        return api.target_facts(target)
    finally:
        api.close()


CASES_SUFFIX = ".cases.json"


def cases_files(args):
    """The cases files the CASES arguments name: a file as given, a directory as its per-kernel cases files."""
    files = []
    for a in args:
        if not os.path.isdir(a):
            files.append(os.path.abspath(a))
            continue
        for d, dirs, names in os.walk(os.path.abspath(a)):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            files += [
                os.path.join(d, n) for n in sorted(names) if n.endswith(CASES_SUFFIX)
            ]
    return files


def load_cases(cases_file):
    """The cases of one file, each with "desc" resolved to a path (a per-kernel file's default: its descriptor)."""
    base = os.path.dirname(os.path.abspath(cases_file))
    name = os.path.basename(cases_file)
    own = (
        name[: -len(CASES_SUFFIX)] + ".jitkcd.json"
        if name.endswith(CASES_SUFFIX)
        else None
    )
    cases = []
    for c in json.load(open(cases_file, encoding="utf-8")):
        desc = c.get("desc", own)
        if desc is None:
            raise ValueError('%s: case %r has no "desc"' % (cases_file, c.get("what")))
        cases.append(dict(c, desc=os.path.join(base, desc)))
    return cases


def gpu(build, cases_args, target):
    fails = ran = 0
    facts = target_facts(build, target)
    if facts is None:
        print("FAIL: unknown target %r (not in jitkc's target table)" % target)
        return 1
    cases = [c for f in cases_files(cases_args) for c in load_cases(f)]
    for c in cases:
        if "wmma_layout" in c:
            if not (
                facts.get("has_wmma") and facts.get("wmma_layout") in c["wmma_layout"]
            ):
                print(
                    "SKIP %s: RDNA WMMA kernel (wmma_layout %s); target %s"
                    % (c["what"], " or ".join(c["wmma_layout"]), target)
                )
                continue
        if "target" in c:
            miss = [
                "%s=%s" % (k, facts.get(k))
                for k, v in sorted(c["target"].items())
                if facts.get(k) not in (v if isinstance(v, list) else [v])
            ]
            if miss:
                print(
                    "SKIP %s: needs %s; target %s has %s"
                    % (
                        c["what"],
                        json.dumps(c["target"], sort_keys=True),
                        target,
                        ", ".join(miss),
                    )
                )
                continue
        code, rec, dt = jitkc_tools_run(
            build, "--target", target, c["desc"], *c.get("args", [])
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
        ran += 1
        print(
            "%s %s: %s%s (%.1f s, lock wait %s s) %s"
            % (
                "PASS" if ok else "FAIL",
                c["what"],
                summary,
                extra,
                dt,
                rec.get("gpu_lock", {}).get("wait_s"),
                # A run that died before writing its record (a traceback) has no "error": show its stderr.
                (
                    ""
                    if ok
                    else json.dumps(rec.get("error") or rec.get("_stderr", "")[-300:])
                ),
            )
        )
    if ran == 0:
        print("FAIL: no case ran (%d cases, all SKIP or none given)" % len(cases))
        fails += 1
    return fails


def dry_run(build, roots, targets):
    from jitkc_run import ops

    fails = 0
    descs = ops.runnable_under(roots)
    if not descs:
        print("FAIL dry run: no descriptor to run under %s" % " ".join(roots))
        return 1
    for desc in descs:
        name = os.path.basename(desc)[: -len(".jitkcd.json")]
        passed = 0
        for t in targets:
            code, rec, dt = jitkc_tools_run(
                build, "--target", t, desc, "--dry-run", timeout=300
            )
            err = rec.get("error") or {}
            if code == 0 and rec.get("phase") == "compiled":
                passed += 1
                print("PASS dry run %s on %s (%.1f s)" % (name, t, dt))
            elif err.get("status") == "unsupported":
                print(
                    "n/a  dry run %s on %s: declined (%s)"
                    % (name, t, err.get("message", "")[:200])
                )
            else:
                fails += 1
                print(
                    "FAIL dry run %s on %s: %s"
                    % (name, t, json.dumps(err or rec.get("_stderr", ""))[:300])
                )
        if passed == 0:
            fails += 1
            print("FAIL dry run %s: compiles on none of %s" % (name, ",".join(targets)))
    return fails


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("build")
    ap.add_argument("cases", nargs="*")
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
        ap.error("CASES... or --dry-run ROOT... is required")
    print("%d failures" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
