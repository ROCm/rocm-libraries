#!/usr/bin/env python3
"""Compare ClusterAIDRemap results dumped on the GPU (instrument_aid.py records).

  aid_compare.py WORKDIR

For every MT config directory and cluster shape, develop static_cd{X}x{Y} and
branch runtime records are checked:

  count    every problem has ceil(M/MT0) * ceil(N/MT1) * GSU * batch * waves
           records, one per (WorkGroup before remap, WorkGroup2, wave)
  hw       ttmp6 reports the launched cluster shape
  waves    all waves of a workgroup end with the same WorkGroup0/1
  ref      WorkGroup0/1 after the remap equal the reference model below (GSU 1)
  perm     per problem and WorkGroup2 the surviving workgroups end on every real
           tile exactly once (padded workgroups exit at their remapped position)
  s==r     static and runtime agree on every (problem, WGM, workgroup, wave)
           whose cluster ran on the same XCC in both launches

The reference model follows ClusterAIDRemap instruction by instruction, with
the partition's XCC / AID counts the host passes (RCD_NUM_XCC, RCD_NUM_AID;
default 8 and 2). The remap is applied only when ClusterAIDMapping is on, Cs
and Ck are powers of 2 and GSU == 1; otherwise the workgroup keeps its hardware
coordinates.
"""
import csv
import json
import os
import sys
from collections import defaultdict


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: int(v, 0) for k, v in r.items()})
    return rows


def ceil_div(a, b):
    return -(-a // b)


def hw_coords(r):
    t6, t7, t9 = r["ttmp6"], r["ttmp7"], r["ttmp9"]
    cs, ck = ((t6 >> 12) & 0xF) + 1, ((t6 >> 16) & 0xF) + 1
    return (t9 * cs + (t6 & 0xF), (t7 & 0xFFFF) * ck + ((t6 >> 4) & 0xF)), (cs, ck)


NUM_XCC = int(os.environ.get("RCD_NUM_XCC", 8))
NUM_AID = int(os.environ.get("RCD_NUM_AID", 2))


def xcc_of(r):
    return (r["aidmsg"] >> 16) & 0xF


def ref_remap(r, mt0, mt1, cs, ck, X=NUM_XCC, naid=NUM_AID):
    """WorkGroup0/1 after ClusterAIDRemap, or None when not modeled (GSU != 1).
    The result may lie outside the tile grid: that work-group exits in the remap."""
    (wg0, wg1), _ = hw_coords(r)
    if r["GSU"] != 1:
        return None
    pow2 = lambda v: v & (v - 1) == 0
    if not (pow2(cs) and pow2(ck)):
        return wg0, wg1
    nwg0, nwg1 = ceil_div(r["M"], mt0), ceil_div(r["N"], mt1)
    Cx, Cy = ceil_div(nwg0, cs), ceil_div(nwg1, ck)
    Nc = Cx * Cy
    cx, cy = wg0 // cs, wg1 // ck
    px, py = wg0 % cs, wg1 % ck
    c = cx + Cx * cy
    if naid == 2:
        P = (X + 1) // 2
        xcc = xcc_of(r)
        s = (xcc - c) % X
        f = lambda n: (n // X) * P + min(n % X, P)
        A, B = f(s + c) - f(s), f(s + Nc) - f(s)
        l = B + c - A if xcc >= P else A
    else:
        l, B = c, Nc

    splitM = not (nwg0 * mt0 <= nwg1 * mt1)
    wgm = r["WGM"]
    H = abs(wgm)
    if H <= 1:
        if splitM:
            ncx, ncy = l // Cy, l % Cy
        else:
            ncy, ncx = l // Cx, l % Cx
    else:
        F, S, sS = (Cy, Cx, 1) if splitM else (Cx, Cy, 0)
        q0 = B // F
        D, Eq = q0 * F, q0 + (1 if B % F else 0)
        E = Eq * F
        if l < D:
            W, off, j = q0, 0, l
        elif l >= E:
            W, off, j = S - Eq, Eq, l - E
        else:
            W, off, j = 1, q0, l - D
        t = (0 if wgm > 0 else 1) ^ sS
        Lp, Lq = (W, F) if t == 0 else (F, W)
        R = H * Lq
        b, rr = j // R, j % R
        bH = b * H
        h = min(H, Lp - bH)
        q, p = rr // h, rr % h + bH
        splitc, other = (p, q) if t == 0 else (q, p)
        splitc += off
        if sS == 0:
            ncy, ncx = splitc, other
        else:
            ncx, ncy = splitc, other
    return ncx * cs + px, ncy * ck + py


def key(r):
    (wg0, wg1), _ = hw_coords(r)
    return (r["M"], r["N"], r["GSU"], r["WGM"], wg0, wg1, r["wave"], r["wg2"])


def check(rows, mt0, mt1, cs, ck, waves, problems):
    errs = []
    byProb = defaultdict(list)
    for r in rows:
        byProb[(r["M"], r["N"], r["GSU"], r["WGM"])].append(r)
    missing = problems - set(byProb)
    if missing:
        errs.append("count: %d problems without records, e.g. %s" % (len(missing), sorted(missing)[0]))
    refBad = permBad = remapped = 0
    firstRef = None
    for p, rs in byProb.items():
        M, N, gsu, _ = p
        tx, ty = ceil_div(M, mt0), ceil_div(N, mt1)
        batch = rs[0].get("batch", 1)
        want = tx * ty * gsu * batch * waves
        if len(rs) != want or len({key(r) for r in rs}) != want:
            errs.append("count: problem %s has %d records (%d unique), expected %d"
                        % (p, len(rs), len({key(r) for r in rs}), want))
        if {r["wg2"] for r in rs} != set(range(batch)):
            errs.append("count: problem %s has WorkGroup2 %s, batch %d"
                        % (p, sorted({r["wg2"] for r in rs}), batch))
        perWG = defaultdict(dict)  # WorkGroup2 -> {WorkGroup before remap: after}
        for r in rs:
            orig, shape = hw_coords(r)
            if shape != (cs, ck):
                errs.append("hw: ttmp6 shape %s, launched %dx%d" % (shape, cs, ck))
                break
            out = (r["wg0"], r["wg1"])
            z = perWG[r["wg2"]]
            if z.setdefault(orig, out) != out:
                errs.append("waves: workgroup %s ends at %s and %s" % (orig, z[orig], out))
            want = ref_remap(r, mt0, mt1, cs, ck)
            if want is not None and want != out:
                refBad += 1
                firstRef = firstRef or (p, orig, r["wg2"], r["wave"], hex(r["aidmsg"]), out, want)
        if gsu == 1:
            tiles = [(x, y) for x in range(tx) for y in range(ty)]
            for z in perWG.values():
                remapped += sum(1 for o, n in z.items() if o != n)
                if sorted(z.values()) != tiles:
                    permBad += 1
    if refBad:
        errs.append("ref: %d records differ, first %s" % (refBad, firstRef))
    return errs, refBad, permBad, remapped


def main():
    work = sys.argv[1]
    lines = ["| MT config | ClusterDim | remap code (static) | problems | records | count/hw/waves | ref | perm | static==runtime (same XCC) | remapped WGs |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    fails = 0
    for name in sorted(os.listdir(work)):
        d = os.path.join(work, name)
        if not os.path.isfile(os.path.join(d, "problems.txt")):
            continue
        s = json.load(open(os.path.join(d, "meta.json")))["summary"]
        mt0, mt1, waves = s["MT0"], s["MT1"], s["threads"] // s["wavefront"]
        remapFlags = {}
        for ln in open(os.path.join(d, "co", "static.list")):
            cd, _k, _a, _o, remap = ln.split()
            remapFlags[cd] = remap
        for cd in sorted(remapFlags, key=lambda c: tuple(map(int, c[2:].split("x")))):
            cs, ck = map(int, cd[2:].split("x"))
            problems = set()
            for ln in open(os.path.join(d, "problems_%s.txt" % cd)):
                M, N, _K, gsu, wgm = map(int, ln.split(","))
                problems.add((M, N, gsu, wgm))
            sp, rp = (os.path.join(d, "csv", "%s_%s.csv" % (k, cd)) for k in ("static", "runtime"))
            if not (os.path.isfile(sp) and os.path.isfile(rp)):
                lines.append("| %s | %s | %s | | | MISSING | | | | |" % (name, cd, remapFlags[cd]))
                fails += 1
                continue
            st, rt = load(sp), load(rp)
            errs, refs, perms, rem = [], [], [], []
            for tag, rows in (("static", st), ("runtime", rt)):
                e, refBad, permBad, remapped = check(rows, mt0, mt1, cs, ck, waves, problems)
                errs += ["%s %s" % (tag, x) for x in e]
                refs.append(refBad)
                perms.append(permBad)
                rem.append(remapped)
            sm = {key(r): (xcc_of(r), r["wg0"], r["wg1"]) for r in st}
            rm = {key(r): (xcc_of(r), r["wg0"], r["wg1"]) for r in rt}
            same = [k for k in sm.keys() & rm.keys() if sm[k][0] == rm[k][0]]
            diff = [k for k in same if sm[k] != rm[k]]
            if sm.keys() != rm.keys():
                errs.append("static and runtime have different record keys")
            if diff:
                errs.append("static!=runtime on %d keys, first %s: %s vs %s"
                            % (len(diff), sorted(diff)[0], sm[sorted(diff)[0]], rm[sorted(diff)[0]]))
            ok = lambda bad: "ok" if not bad else "FAIL"
            cntBad = any(x.split(" ", 1)[1].startswith(("count", "hw", "waves")) for x in errs if " " in x)
            lines.append("| %s | %s | %s | %d | %d | %s | %s | %s | %s (%d/%d) | %d / %d |" % (
                name, cd, remapFlags[cd], len(problems), len(st), ok(cntBad), ok(sum(refs)),
                "ok" if not sum(perms) else "%d/%d not perm" % tuple(perms), ok(diff),
                len(same), len(sm), rem[0], rem[1]))
            if errs:
                fails += 1
                for x in errs[:6]:
                    print("FAIL %s %s: %s" % (name, cd, x))
    print("\n".join(lines))
    print("\nRESULT: %s (%d failing MT/ClusterDim pairs)" % ("PASS" if not fails else "FAIL", fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
