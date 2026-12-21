#!/usr/bin/env python3
"""Four-way comparison for run_aid_xval.sh.

usage: aid_xval_compare.py <aid_xval/MT dir> <shapes, e.g. 2x8,4x4,3x5>
(the dir holds meta.json, problems_cd{X}x{Y}.txt and csv/{method}_cd{X}x{Y}.csv)

For every shape, each of devbuf / rtbuf / devgdb / rtgdb must pass the count,
hw, waves and reference-model checks of aid_compare.py. Every pair of methods
must then agree on WorkGroup0/1 after the remap for each (problem, WGM,
workgroup, wave) whose cluster ran on the same XCC in both launches, or that
skipped the remap in both (the rocgdb methods read the XCC only on the remap
path). A (problem, WGM, workgroup, wave) may be missing from one method only when
its cluster ran on different XCCs in the two launches: with a padded grid the
XCC decides which hardware workgroups the remap sends to padding, where they exit.
"""
import itertools
import json
import os
import sys
from collections import defaultdict

from aid_compare import check, hw_coords, key, load, ref_remap, xcc_of

METHODS = ("devbuf", "rtbuf", "devgdb", "rtgdb")
NO_XCC = 0xffffffff


def cluster_of(k, cs, ck):  # key -> (problem, WGM, hardware cluster, WorkGroup2)
    return k[:4] + (k[4] // cs, k[5] // ck, k[7])


def on_other_xcc(xa, xb):  # XCC sets of one cluster in two launches
    return len(xa) == len(xb) == 1 and None not in xa | xb and xa != xb


def main():
    d, shapes = sys.argv[1], sys.argv[2].split(",")
    s = json.load(open(os.path.join(d, "meta.json")))["summary"]
    mt0, mt1, waves = s["MT0"], s["MT1"], s["threads"] // s["wavefront"]

    fails = 0
    out = ["| ClusterDim | " + " | ".join("%s records" % m for m in METHODS)
           + " | checks + ref | pairs compared (min) | 4-way equal |",
           "|---|" + "---|" * len(METHODS) + "---|---|---|"]
    for cd in shapes:
        cs, ck = map(int, cd.split("x"))
        problems = set()
        for ln in open(os.path.join(d, "problems_cd%s.txt" % cd)):
            M, N, _K, gsu, wgm = map(int, ln.split(","))
            problems.add((M, N, gsu, wgm))
        data, xccs, counts, errs = {}, {}, {}, []
        for m in METHODS:
            p = os.path.join(d, "csv", "%s_cd%s.csv" % (m, cd))
            if not os.path.isfile(p):
                errs.append("%s: missing" % m)
                continue
            rows = load(p)
            counts[m] = len(rows)
            e, _refBad, _permBad, _remapped = check(rows, mt0, mt1, cs, ck, waves, problems)
            errs += ["%s %s" % (m, x) for x in e]
            for r in rows:
                # XCC 0 and 7 give different cluster slots, so only a skipped remap keeps both
                lo, hi = (ref_remap(dict(r, aidmsg=a), mt0, mt1, cs, ck) for a in (0, 7 << 16))
                skipped = lo is None or lo == hi == hw_coords(r)[0]
                if r["aidmsg"] == NO_XCC and not skipped:
                    errs.append("%s: no XCC read on a remapped workgroup %s" % (m, key(r)))
                    break
            data[m] = {key(r): (None if r["aidmsg"] == NO_XCC else xcc_of(r),
                                r["wg0"], r["wg1"]) for r in rows}
            xccs[m] = defaultdict(set)
            for k, v in data[m].items():
                xccs[m][cluster_of(k, cs, ck)].add(v[0])
        compared = []
        if len(data) == len(METHODS):
            for a, b in itertools.combinations(METHODS, 2):
                odd = sorted(k for k in data[a].keys() ^ data[b].keys()
                             if not on_other_xcc(xccs[a].get(cluster_of(k, cs, ck), set()),
                                                 xccs[b].get(cluster_of(k, cs, ck), set())))
                if odd:
                    errs.append("%s vs %s: %d keys in one launch only, cluster on the same XCC, first %s"
                                % (a, b, len(odd), odd[0]))
                n = bad = 0
                for k in data[a].keys() & data[b].keys():
                    va, vb = data[a][k], data[b][k]
                    xa, xb = va[0], vb[0]
                    if xa is not None and xb is not None and xa != xb:
                        continue
                    n += 1
                    if va[1:] != vb[1:]:
                        bad += 1
                        first = first if bad > 1 else (k, va, vb)
                compared.append(n)
                if bad:
                    errs.append("%s vs %s: %d of %d compared keys differ, first %s" % (a, b, bad, n, first))
        out.append("| %s | %s | %s | %s | %s |" % (
            cd, " | ".join(str(counts.get(m, 0)) for m in METHODS),
            "ok" if not errs else "FAIL", min(compared) if compared else 0,
            "yes" if not errs and compared else "NO"))
        for e in errs[:8]:
            print("FAIL %s %s" % (cd, e))
        fails += bool(errs)
    print("\n".join(out))
    print("\nRESULT: %s" % ("PASS" if fails == 0 else "FAIL (%d shapes)" % fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
