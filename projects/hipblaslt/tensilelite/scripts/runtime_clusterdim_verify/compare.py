#!/usr/bin/env python3
"""Compare the GPU-dumped multicast masks of static and runtime kernels.

For every MT directory under work/ and every ClusterDim shape it reads
  csv/static_cd{X}x{Y}.csv   static kernel ClusterDim [X, Y], launched as X x Y
  csv/runtime_cd{X}x{Y}.csv  runtime kernel ClusterDim [-1, -1], launched as X x Y
and checks:
  count    each problem has exactly gridX * gridY * batch * waves records, no
           duplicate (M, N, GSU, WorkGroup0/1/2, WaveIdx) key, and WorkGroup2
           covers 0 .. batch-1 (batch column, 1 when absent)
  hw       ttmp6 nwg_x/nwg_y equal X/Y and ttmp6 wg_x/wg_y equal
           WorkGroup0 % X / WorkGroup1 % Y (the launch really ran as X x Y)
  match    static and runtime records have the same keys and the same
           mask0/mask1/mask2 for every key    <-- the pass/fail criterion
The "ref" column only reports agreement with a Python model of the reduced
masks; it is informational and does not affect PASS/FAIL.
"""
import csv
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))


def bfm(n):
    return (1 << (n & 31)) - 1 & 0xffffffff


def ref_masks(row, mt0, mt1, cx, cy, combined, sparse=0):
    M, N, gsu = row["M"], row["N"], row["GSU"]
    wg0, wg1 = row["wg0"], row["wg1"]
    wgx, wgy = wg0 % cx, wg1 % cy
    tilesM = -(-M // mt0)
    tilesN = -(-N // mt1) * gsu
    validX = min((tilesM - (wg0 - wgx)) & 0xffffffff, cx)
    validY = min((tilesN - (wg1 - wgy)) & 0xffffffff, cy)
    maskB0 = bfm(validX)
    pattern = 0
    for r in range(16):
        if r * cx < 32:
            pattern |= 1 << (r * cx)
    maskA0 = pattern & bfm(validY * cx)
    a = (maskA0 << wgx) & 0xffff
    b = (maskB0 << (wgy * cx)) & 0xffff
    # the TDM metadata mask follows the sparse operand
    meta = {1: a, 2: b}.get(sparse)
    if combined:
        return (b if row["wave"] & 1 else a, 0xffffffff, 0xffffffff if meta is None else meta)
    return (a, b, meta)


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: int(v, 0) for k, v in r.items()})
    return rows


def key(r):
    return (r["M"], r["N"], r["GSU"], r["wg0"], r["wg1"], r["wg2"], r["wave"])


def check_count(rows, waves, expectedProblems):
    problems = defaultdict(list)
    for r in rows:
        problems[(r["M"], r["N"], r["GSU"])].append(r)
    missing = expectedProblems - set(problems)
    if missing:
        return "%d of %d problems have no records, e.g. %s" % (
            len(missing), len(expectedProblems), sorted(missing)[0])
    for p, rs in problems.items():
        batch = rs[0].get("batch", 1)
        want = rs[0]["gridX"] * rs[0]["gridY"] * batch * waves
        if len(rs) != want or len({key(r) for r in rs}) != want:
            return "problem %s: %d records (%d unique), expected %d" % (
                p, len(rs), len({key(r) for r in rs}), want)
        if {r["wg2"] for r in rs} != set(range(batch)):
            return "problem %s: WorkGroup2 %s, batch %d" % (p, sorted({r["wg2"] for r in rs}), batch)
    return None


def check_hw(rows, cx, cy):
    for r in rows:
        t = r["ttmp6"]
        wgx, wgy = t & 0xf, (t >> 4) & 0xf
        nx, ny = ((t >> 12) & 0xf) + 1, ((t >> 16) & 0xf) + 1
        if (nx, ny) != (cx, cy) or wgx != r["wg0"] % cx or wgy != r["wg1"] % cy:
            return "key %s ttmp6=0x%x -> nwg %dx%d wg (%d,%d)" % (key(r), t, nx, ny, wgx, wgy)
    return None


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "work")
    total_fail = 0
    lines = ["| MT config | MT | ClusterDim | problems | records | count | hw | static==runtime | ref | reduced-mask records |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name in sorted(os.listdir(work)):
        d = os.path.join(work, name)
        metaPath = os.path.join(d, "meta.json")
        if not (os.path.isfile(metaPath) and os.path.isfile(os.path.join(d, "problems.txt"))):
            continue
        meta = json.load(open(metaPath))
        s = meta["summary"]
        mt0, mt1 = s["MT0"], s["MT1"]
        waves = s["threads"] // s["wavefront"]
        sparse = s.get("Sparse", 0)
        expectedProblems = set()
        with open(os.path.join(d, "problems.txt")) as f:
            for ln in f:
                if ln.strip():
                    M, N, K, gsu = map(int, ln.split(","))
                    expectedProblems.add((M, N, gsu))
        for cd, info in sorted(meta["static"].items(), key=lambda kv: kv[1]["shape"]):
            cx, cy = info["shape"]
            sp = os.path.join(d, "csv", "static_%s.csv" % cd)
            rp = os.path.join(d, "csv", "runtime_%s.csv" % cd)
            if not (os.path.isfile(sp) and os.path.isfile(rp)):
                lines.append("| %s | %dx%d | %s | - | - | MISSING | | | | |" % (name, mt0, mt1, cd))
                total_fail += 1
                continue
            st, rt = load(sp), load(rp)
            combined = all(r["mask1"] == 0xffffffff for r in rt)
            errs = []
            for tag, rows in (("static", st), ("runtime", rt)):
                e = check_count(rows, waves, expectedProblems)
                if e:
                    errs.append("%s count: %s" % (tag, e))
                e = check_hw(rows, cx, cy)
                if e:
                    errs.append("%s hw: %s" % (tag, e))
            sm = {key(r): (r["mask0"], r["mask1"], r["mask2"]) for r in st}
            rm = {key(r): (r["mask0"], r["mask1"], r["mask2"]) for r in rt}
            diff = [k for k in sm.keys() | rm.keys() if sm.get(k) != rm.get(k)]
            if diff:
                k = sorted(diff)[0]
                errs.append("static!=runtime on %d keys, first %s: static %s runtime %s" % (
                    len(diff), k, sm.get(k), rm.get(k)))
            refBad = 0
            reduced = 0
            for r in rt:
                ref = ref_masks(r, mt0, mt1, cx, cy, combined, sparse)
                got = (r["mask0"], r["mask1"], r["mask2"])
                if any(x is not None and x != y for x, y in zip(ref, got)):
                    refBad += 1
                full = ref_masks(dict(r, M=1 << 30, N=1 << 30), mt0, mt1, cx, cy, combined, sparse)
                if got[:2] != full[:2]:
                    reduced += 1
            nprob = len({(r["M"], r["N"], r["GSU"]) for r in st})
            ok = lambda bad: "ok" if not bad else "FAIL"
            countBad = any("count" in e for e in errs)
            hwBad = any(" hw:" in e for e in errs)
            lines.append("| %s | %dx%d | %dx%d | %d | %d | %s | %s | %s | %s | %d |" % (
                name, mt0, mt1, cx, cy, nprob, len(st), ok(countBad), ok(hwBad),
                ok(diff), "ok" if not refBad else "%d off" % refBad, reduced))
            if errs:
                total_fail += 1
                for e in errs:
                    print("FAIL %s %s: %s" % (name, cd, e))
    print("\n".join(lines))
    print("\nRESULT: %s (%d failing MT/ClusterDim pairs)" % ("PASS" if total_fail == 0 else "FAIL", total_fail))
    return 1 if total_fail else 0


if __name__ == "__main__":
    sys.exit(main())
