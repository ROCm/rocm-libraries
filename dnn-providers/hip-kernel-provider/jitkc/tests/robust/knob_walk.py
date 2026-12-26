#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The knob-space walk (src/desc/knob_space.h) behind `jitkc enumerate` and `jitkc hipdnn`. CPU only.

- kw (768 points; constraints on a let, an enum, a bool, a target fact, implications and a ternary decided before
  every knob they read is bound, a division by zero): enumerate lists exactly the brute-force
  valid points, in index order (the first knob fastest), with the same space and rejected counts, on a wave64 and a
  wave32 target, in full and stopped at --limit; hipdnn with a hipdnn.catalog filter ships exactly the filtered
  valid points in index order and counts outside_catalog as the points outside every entry.
- kw_big (10^12 points): a target where no point is valid finishes at once; on a valid target the first points come
  at once; a walk that must visit too much stops at its budget with a structured diagnostic (flag and environment).
- kw_huge (10^20 points, past 2^64; written at run time): hipdnn with a hipdnn.catalog filter ships the filtered
  points in index order, ordered by their digits, with outside_catalog null; without a filter it is refused; its
  budget diagnostic names a space of more than 2^64 points.

  python3 tests/robust/knob_walk.py <build-dir>
"""
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools"))
import jitkc_ctypes  # noqa: E402

KW = os.path.join(HERE, "knob_walk", "kw.jitkcd.json")
BIG = os.path.join(HERE, "knob_walk", "kw_big.jitkcd.json")
WAVE = {"gfx942": 64, "gfx1151": 32}


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    cli = jitkc_ctypes.jitkc_path(os.path.abspath(sys.argv[1]))
    bad = 0

    def check(what, ok, detail=""):
        nonlocal bad
        bad += not ok
        print(
            "%-64s %s%s"
            % (what, "PASS" if ok else "FAIL", "" if ok else "  " + str(detail)[:800])
        )

    def run(*args, env=None):
        p = subprocess.run(
            [cli] + list(args),
            capture_output=True,
            text=True,
            timeout=600,
            env=dict(os.environ, **(env or {})),
        )
        try:
            return p.returncode, json.loads(p.stdout), p.stderr
        except ValueError:
            return p.returncode, {}, p.stdout + p.stderr

    knobs = [
        (k["name"], k["values"] if "values" in k else [False, True])
        for k in json.load(open(KW))["knobs"]
    ]
    names = [n for n, _ in knobs]
    # Index order: the first knob varies fastest.
    points = [
        dict(zip(names, reversed(c)))
        for c in itertools.product(*[v for _, v in reversed(knobs)])
    ]

    def valid(p, t):
        return (
            (WAVE[t] == 64 or p["e"] <= 64)
            and (p["a"] * p["b"]) % 3 != 1
            and (p["c"] != "z" or p["d"])
            and p["a"] <= 6
            and (p["a"] <= 4 or p["a"] * p["b"] >= 6)
            and (p["e"] >= 32 if p["c"] == "x" else p["b"] != 2)
            and (p["b"] == 0 or p["b"] != 1)
        )  # e / 0 fails to evaluate: the point is invalid

    for t in WAVE:
        want = [p for p in points if valid(p, t)]
        rc, j, err = run("enumerate", KW, "--target", t)
        check(
            "kw enumerate %s: every valid point, in index order" % t,
            rc == 0
            and j.get("variants") == want
            and j.get("space") == len(points)
            and j.get("rejected") == len(points) - len(want),
            (rc, err, len(j.get("variants", [])), len(want)),
        )
        rc, j, err = run("enumerate", KW, "--target", t, "--limit", "7")
        last = points.index(want[6])
        check(
            "kw enumerate %s --limit 7: the first 7, rejected up to the 7th" % t,
            rc == 0
            and j.get("variants") == want[:7]
            and j.get("rejected") == last + 1 - 7,
            (rc, err, j),
        )

    catalog = json.load(open(KW))["hipdnn"]["catalog"]

    def admitted(p):
        return any(
            all(p[n] in (v if isinstance(v, list) else [v]) for n, v in e.items())
            for e in catalog
        )

    out = tempfile.mkdtemp(prefix="jitkc-kw-")
    try:
        rc, j, err = run("hipdnn", KW, "-o", out, "--arch", "gfx942,gfx1151")
        want = [p for p in points if admitted(p) and any(valid(p, t) for t in WAVE)]
        kdp = json.load(open(os.path.join(out, "kw.kdp.json"))) if rc == 0 else {}
        got = [
            {n: u["metadata"][n] for n in names}
            for u in kdp.get("kernelDescriptors", [])
        ]
        check(
            "kw hipdnn with a catalog filter: the filtered valid points, in index order",
            rc == 0 and got == want,
            (rc, err, len(got), len(want)),
        )
        check(
            "kw hipdnn: outside_catalog counts the points outside every entry",
            j.get("outside_catalog") == sum(1 for p in points if not admitted(p)),
            j.get("outside_catalog"),
        )
        rc, j, err = run(
            "hipdnn", KW, "-o", out, "--arch", "gfx942,gfx1151", "--walk-budget", "10"
        )
        check(
            "kw hipdnn --walk-budget 10: the budget diagnostic",
            rc == 1
            and j.get("stage") == "knob space"
            and "budget of 10 visited nodes" in j.get("diagnostic", "")
            and j.get("visited") == 10
            and j.get("space") == len(points),
            (rc, j, err),
        )
    finally:
        shutil.rmtree(out, ignore_errors=True)

    # kw_huge: 20 knobs of 10 values. The entries are listed out of index order (the last knob is the most
    # significant), and one leaves k0 to a list.
    huge = tempfile.mkdtemp(prefix="jitkc-kw-huge-")
    try:
        hn = ["k%d" % i for i in range(20)]
        zero = {n: 0 for n in hn}
        entries = [
            dict(zero, k19=1),
            dict(zero, k0=[3, 5]),
            {n: 2 for n in hn},
        ]
        want = [
            dict(zero, k0=3),
            dict(zero, k0=5),
            dict(zero, k19=1),
            {n: 2 for n in hn},
        ]
        desc = {
            "schema": "jitkc.descriptor/v0",
            "name": "kw_huge",
            "kernel": "kw_huge.jitkc",
            "doc": "Knob-space walk test: 10^20 points, past 2^64.",
            "params": [{"name": "x", "type": "ptr<f32,global>"}],
            "knobs": [
                {"name": n, "type": "int", "values": list(range(10)), "default": 0}
                for n in hn
            ],
            "constraints": ["target.has_mfma"],
            "launch": {"workgroup": [64], "grid": ["1"]},
            "hipdnn": {
                "engine": "test:kw_huge",
                "doc": "Test-only symbols: exercises jitkc hipdnn; no hipDNN engine uses this kernel.",
                "symbols": {
                    "graph_match": "test.kw_huge.graph_match",
                    "kernel_match": "test.kw_huge.kernel_match",
                    "score": "test.kw_huge.score",
                    "dispatch": "test.kw_huge.dispatch",
                },
                "catalog": entries,
            },
        }
        kernel = open(os.path.join(HERE, "knob_walk", "kw_big.jitkc")).read()
        with open(os.path.join(huge, "kw_huge.jitkc"), "w", newline="\n") as f:
            f.write(kernel.replace("kernel: kw_big", "kernel: kw_huge"))
        hd = os.path.join(huge, "kw_huge.jitkcd.json")
        with open(hd, "w", newline="\n") as f:
            json.dump(desc, f)
        out = os.path.join(huge, "out")
        t0 = time.time()
        rc, j, err = run("hipdnn", hd, "-o", out, "--arch", "gfx942,gfx1151")
        dt = time.time() - t0
        kdp = json.load(open(os.path.join(out, "kw_huge.kdp.json"))) if rc == 0 else {}
        got = [
            {n: u["metadata"][n] for n in hn} for u in kdp.get("kernelDescriptors", [])
        ]
        check(
            "kw_huge hipdnn (10^20 points) with a catalog filter: index order",
            rc == 0 and got == want and dt < 10,
            (rc, err, got, dt),
        )
        check(
            "kw_huge hipdnn: outside_catalog is null past 2^64",
            rc == 0 and "outside_catalog" in j and j["outside_catalog"] is None,
            j,
        )
        rc, j, err = run(
            "hipdnn", hd, "-o", out, "--arch", "gfx942", "--walk-budget", "5"
        )
        check(
            "kw_huge hipdnn --walk-budget 5: the budget diagnostic, space null",
            rc == 1
            and j.get("stage") == "knob space"
            and "more than 2^64 points" in j.get("diagnostic", "")
            and "space" in j
            and j["space"] is None,
            (rc, j, err),
        )
        del desc["hipdnn"]["catalog"]
        with open(hd, "w", newline="\n") as f:
            json.dump(desc, f)
        rc, j, err = run("hipdnn", hd, "-o", out, "--arch", "gfx942")
        check(
            "kw_huge hipdnn without a catalog filter: refused",
            rc == 1 and "add a hipdnn.catalog filter" in j.get("diagnostic", ""),
            (rc, j, err),
        )
    finally:
        shutil.rmtree(huge, ignore_errors=True)

    t0 = time.time()
    rc, j, err = run("enumerate", BIG, "--target", "gfx1151", "--limit", "400")
    dt = time.time() - t0
    check(
        "kw_big enumerate gfx1151 (no valid point in 10^12): at once",
        rc == 0
        and j.get("variants") == []
        and j.get("space") == 10**12
        and j.get("rejected") == 10**12
        and dt < 10,
        (rc, err, j, dt),
    )
    rc, j, err = run("enumerate", BIG, "--target", "gfx942", "--limit", "3")
    first = [dict({"k%d" % i: 0 for i in range(12)}, k0=9, k1=m) for m in range(3)]
    check(
        "kw_big enumerate gfx942 --limit 3: the first three, at once",
        rc == 0 and j.get("variants") == first and j.get("rejected") == 30 - 3,
        (rc, err, j),
    )
    for label, args, env in (
        ("flag", ["--walk-budget", "5000"], None),
        ("environment", [], {"JITKC_KNOB_WALK_BUDGET": "5000"}),
    ):
        rc, j, err = run(
            "enumerate",
            BIG,
            "--target",
            "gfx942",
            "--limit",
            "1000000000",
            *args,
            env=env
        )
        d = j.get("diagnostic", "")
        check(
            "kw_big enumerate at a 5000-node budget (%s): structured diagnostic"
            % label,
            rc == 1
            and j.get("stage") == "knob space"
            and j.get("visited") == 5000
            and j.get("space") == 10**12
            and all(
                s in d
                for s in (
                    "'kw_big'",
                    "gfx942",
                    "'jitkc enumerate'",
                    "5000 visited nodes",
                    "1000000000000 points",
                    "kb/policy/memory.md",
                )
            ),
            (rc, j, err),
        )
    p = subprocess.run(
        [cli, "enumerate", BIG, "--target", "gfx942", "--walk-budget", "lots"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    check(
        "a malformed --walk-budget is refused",
        p.returncode == 2 and "not a number" in p.stderr,
        p.stderr,
    )
    print("%d failure(s)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
