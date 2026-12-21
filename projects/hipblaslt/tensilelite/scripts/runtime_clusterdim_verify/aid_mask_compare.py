#!/usr/bin/env python3
"""Compare the multicast masks after ClusterAIDRemap of static and runtime kernels.

For every MT directory under aid_mask_work/ and every ClusterDim shape it reads
  csv/static_cd{X}x{Y}.csv   develop static ClusterDim [X, Y], launched as X x Y
  csv/runtime_cd{X}x{Y}.csv  runtime ClusterDim [-1, -1], launched as X x Y
(instrument_aid.py --masks records at label_TDMInitA) and checks:
  count    each (problem, WGM) has ceil(M/MT0) * ceil(N/MT1) * GSU * batch * waves
           records (padded workgroups exit before the dump), no duplicate key
  hw       ttmp6 nwg_x/nwg_y equal X/Y; with GSU 1, ttmp6 wg_x/wg_y also equal
           WorkGroup0 % X / WorkGroup1 % Y (the remap keeps the peer position)
  tiles    every WorkGroup0/1 after the remap is a real tile, GSUSumIdx < GSU,
           WorkGroup2 < batch
  match    static and runtime records have the same keys and the same
           mask0/mask1/mask2 for every key    <-- the pass/fail criterion
The key is the remapped WorkGroup0/1 plus GSUSumIdx and WorkGroup2, so it does not depend on
the XCC each cluster ran on. As in compare.py, "ref" only reports agreement with
the Python model of the reduced masks at the remapped position; it covers the
GSU 1 records, since with GSU > 1 the remap is skipped and the prologue masks
follow the hardware WorkGroup1, which the record no longer holds.
"""
import json
import os
import sys
from collections import defaultdict

from compare import load, ref_masks


def key(r):
    return (r["M"], r["N"], r["GSU"], r["WGM"], r["wg0"], r["wg1"], r["gsuIdx"], r["wave"], r.get("wg2", 0))


def tiles(r, mt0, mt1):
    return -(-r["M"] // mt0), -(-r["N"] // mt1)


def check_hw(rows, cx, cy):
    for r in rows:
        t = r["ttmp6"]
        wgx, wgy = t & 0xf, (t >> 4) & 0xf
        nx, ny = ((t >> 12) & 0xf) + 1, ((t >> 16) & 0xf) + 1
        if (nx, ny) != (cx, cy) or (r["GSU"] == 1 and (wgx, wgy) != (r["wg0"] % cx, r["wg1"] % cy)):
            return "key %s ttmp6=0x%x -> nwg %dx%d wg (%d,%d)" % (key(r), t, nx, ny, wgx, wgy)
    return None


def check_count(rows, mt0, mt1, waves, expectedProblems):
    problems = defaultdict(list)
    for r in rows:
        problems[(r["M"], r["N"], r["GSU"], r["WGM"])].append(r)
    missing = expectedProblems - set(problems)
    if missing:
        return "%d of %d problems have no records, e.g. %s" % (
            len(missing), len(expectedProblems), sorted(missing)[0])
    for p, rs in problems.items():
        tm, tn = tiles(rs[0], mt0, mt1)
        want = tm * tn * rs[0]["GSU"] * rs[0].get("batch", 1) * waves
        if len(rs) != want or len({key(r) for r in rs}) != want:
            return "problem %s: %d records (%d unique), expected %d" % (
                p, len(rs), len({key(r) for r in rs}), want)
    return None


def check_tiles(rows, mt0, mt1):
    for r in rows:
        tm, tn = tiles(r, mt0, mt1)
        batch = r.get("batch", 1)
        if r["wg0"] >= tm or r["wg1"] >= tn or r["gsuIdx"] >= r["GSU"] or r.get("wg2", 0) >= batch:
            return "key %s is outside the %dx%d tiles x GSU %d x batch %d" % (key(r), tm, tn, r["GSU"], batch)
    return None


def main():
    work = sys.argv[1]
    total_fail = 0
    lines = ["| MT config | MT | ClusterDim | remap | problems | records | count | hw | tiles"
             " | static==runtime | ref (GSU 1) | reduced-mask records (GSU 1) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in sorted(os.listdir(work)):
        d = os.path.join(work, name)
        if not os.path.isfile(os.path.join(d, "co", "static.list")):
            continue
        s = json.load(open(os.path.join(d, "meta.json")))["summary"]
        mt0, mt1 = s["MT0"], s["MT1"]
        waves = s["threads"] // s["wavefront"]
        shapes = []
        for ln in open(os.path.join(d, "co", "static.list")):
            cd, *_, remap = ln.split()
            x, y = map(int, cd[2:].split("x"))
            shapes.append(((x, y), cd, remap))
        for (cx, cy), cd, remap in sorted(shapes):
            expectedProblems = set()
            for ln in open(os.path.join(d, "problems_%s.txt" % cd)):
                M, N, _K, gsu, wgm = map(int, ln.split(","))
                expectedProblems.add((M, N, gsu, wgm))
            sp = os.path.join(d, "csv", "static_%s.csv" % cd)
            rp = os.path.join(d, "csv", "runtime_%s.csv" % cd)
            if not (os.path.isfile(sp) and os.path.isfile(rp)):
                lines.append("| %s | %dx%d | %s | %s | - | - | MISSING | | | | | |" % (name, mt0, mt1, cd, remap))
                total_fail += 1
                continue
            st, rt = load(sp), load(rp)
            combined = all(r["mask1"] == 0xffffffff for r in rt)
            errs = []
            for tag, rows in (("static", st), ("runtime", rt)):
                for what, e in (("count", check_count(rows, mt0, mt1, waves, expectedProblems)),
                                ("hw", check_hw(rows, cx, cy)),
                                ("tiles", check_tiles(rows, mt0, mt1))):
                    if e:
                        errs.append("%s %s: %s" % (tag, what, e))
            sm = {key(r): (r["mask0"], r["mask1"], r["mask2"]) for r in st}
            rm = {key(r): (r["mask0"], r["mask1"], r["mask2"]) for r in rt}
            diff = [k for k in sm.keys() | rm.keys() if sm.get(k) != rm.get(k)]
            if diff:
                k = sorted(diff)[0]
                errs.append("static!=runtime on %d keys, first %s: static %s runtime %s" % (
                    len(diff), k, sm.get(k), rm.get(k)))
            refBad = reduced = 0
            for r in (r for r in rt if r["GSU"] == 1):
                ref = ref_masks(r, mt0, mt1, cx, cy, combined)
                got = (r["mask0"], r["mask1"], r["mask2"])
                if any(x is not None and x != y for x, y in zip(ref, got)):
                    refBad += 1
                full = ref_masks(dict(r, M=1 << 30, N=1 << 30), mt0, mt1, cx, cy, combined)
                if got[:2] != full[:2]:
                    reduced += 1
            nprob = len({(r["M"], r["N"], r["GSU"], r["WGM"]) for r in st})
            lines.append("| %s | %dx%d | %dx%d | %s | %d | %d | %s | %s | %s | %s | %s | %d |" % (
                name, mt0, mt1, cx, cy, remap, nprob, len(st),
                "FAIL" if any("count:" in e for e in errs) else "ok",
                "FAIL" if any(" hw:" in e for e in errs) else "ok",
                "FAIL" if any("tiles:" in e for e in errs) else "ok",
                "ok" if not diff else "FAIL", "ok" if not refBad else "%d off" % refBad, reduced))
            if errs:
                total_fail += 1
                for e in errs:
                    print("FAIL %s %s: %s" % (name, cd, e))
    print("\n".join(lines))
    print("\nRESULT: %s (%d failing MT/ClusterDim pairs)" % ("PASS" if total_fail == 0 else "FAIL", total_fail))
    return 1 if total_fail else 0


if __name__ == "__main__":
    sys.exit(main())
