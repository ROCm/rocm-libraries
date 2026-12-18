#!/usr/bin/env python3
"""Four-way comparison for run_xval.sh.

usage: xval_compare.py <xval/MT dir> <shapes, e.g. 2x8,3x5,7x2>

For every shape, each of devbuf / rtbuf / devgdb / rtgdb must pass the count
and hardware-shape checks of compare.py, and all four must hold the same
records: same (M, N, GSU, WorkGroup0/1/2, WaveIdx) keys with the same
mask0/mask1/mask2 and ttmp6.
"""
import json
import os
import sys

from compare import check_count, check_hw, key, load

METHODS = ("devbuf", "rtbuf", "devgdb", "rtgdb")


def main():
    d, shapes = sys.argv[1], sys.argv[2].split(",")
    meta = json.load(open(os.path.join(d, "branch", "meta.json")))
    s = meta["summary"]
    waves = s["threads"] // s["wavefront"]
    expected = set()
    for ln in open(os.path.join(d, "problems.txt")):
        if ln.strip():
            M, N, K, g = map(int, ln.split(","))
            expected.add((M, N, g))

    fails = 0
    out = ["| ClusterDim | " + " | ".join("%s records" % m for m in METHODS) + " | checks | 4-way equal |",
           "|---|" + "---|" * len(METHODS) + "---|---|"]
    for cd in shapes:
        cx, cy = map(int, cd.split("x"))
        data, errs = {}, []
        for m in METHODS:
            p = os.path.join(d, "csv", "%s_cd%s.csv" % (m, cd))
            if not os.path.isfile(p):
                errs.append("%s: missing" % m)
                continue
            rows = load(p)
            # ttmp6 bits 23:0 are the cluster fields; the debugger's trap handler uses the
            # upper bits, so they differ between the rocgdb and debug-buffer methods.
            data[m] = {key(r): (r["mask0"], r["mask1"], r["mask2"], r["ttmp6"] & 0xffffff) for r in rows}
            for e in (check_count(rows, waves, expected), check_hw(rows, cx, cy)):
                if e:
                    errs.append("%s: %s" % (m, e))
        equal = len(data) == len(METHODS)
        if equal:
            ref = data[METHODS[0]]
            for m in METHODS[1:]:
                diff = [k for k in ref.keys() | data[m].keys() if ref.get(k) != data[m].get(k)]
                if diff:
                    equal = False
                    k = sorted(diff)[0]
                    errs.append("%s vs %s: %d keys differ, first %s: %s vs %s" % (
                        METHODS[0], m, len(diff), k, ref.get(k), data[m].get(k)))
        out.append("| %s | %s | %s | %s |" % (
            cd, " | ".join(str(len(data.get(m, {}))) for m in METHODS),
            "ok" if not errs else "FAIL", "yes" if equal and not errs else "NO"))
        for e in errs:
            print("FAIL %s %s" % (cd, e))
        fails += bool(errs)
    print("\n".join(out))
    print("\nRESULT: %s" % ("PASS" if fails == 0 else "FAIL (%d shapes)" % fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
