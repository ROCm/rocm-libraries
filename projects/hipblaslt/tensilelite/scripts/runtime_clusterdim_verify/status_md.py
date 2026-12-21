#!/usr/bin/env python3
"""Write what the GPU verification has covered so far, to resume it later.

  status_md.py WORKDIR OUT.md

For each stage (multicast four-way cross-check and full sweep, AID four-way
cross-check and full sweep) lists the (MT, ClusterDim) pairs with results and
the ones still missing, and runs the stage's compare script on the results
that exist. A csv the interrupted run was still writing shows up as a count
failure in its compare output; rerun that pair.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def shapes_of(d):
    lst = os.path.join(d, "co", "static.list")
    if not os.path.isfile(lst):
        return []
    return [ln.split()[0][2:] for ln in open(lst) if ln.strip()]


def compare(script, *args):
    p = subprocess.run([sys.executable, os.path.join(HERE, script), *args],
                       capture_output=True, text=True)
    return (p.stdout + p.stderr).strip()


def sweep(work, files, script):
    out, missing = [], []
    if not os.path.isdir(work):
        return ["not started"], missing
    done = total = 0
    for name in sorted(os.listdir(work)):
        d = os.path.join(work, name)
        sh = shapes_of(d)
        if not sh:
            continue
        have = [s for s in sh if all(os.path.isfile(os.path.join(d, "csv", f % s)) for f in files)]
        lack = [s for s in sh if s not in have]
        done += len(have)
        total += len(sh)
        out.append("- %s: %d / %d ClusterDims with results" % (name, len(have), len(sh)))
        if lack:
            missing.append("%s: %s" % (name, ",".join(lack)))
    out.insert(0, "%d / %d (MT, ClusterDim) pairs with results" % (done, total))
    if done:
        out += ["", "compare on the existing results (MISSING = not run yet):", "",
                compare(script, work)]
    return out, missing


def xval(base, script, methods, default_shapes):
    out, missing = [], []
    if not os.path.isdir(base):
        return ["not started"], missing
    for name in sorted(os.listdir(base)):
        d = os.path.join(base, name)
        have = [s for s in default_shapes
                if all(os.path.isfile(os.path.join(d, "csv", "%s_cd%s.csv" % (m, s))) for m in methods)]
        lack = [s for s in default_shapes if s not in have]
        out.append("- %s: shapes done %s, missing %s" % (name, have or "-", lack or "-"))
        if lack:
            missing.append("%s: %s" % (name, ",".join(lack)))
        if have:
            out += ["", compare(script, d, ",".join(have))]
    return out, missing


def main():
    work, dst = sys.argv[1], sys.argv[2]
    m4 = ("devbuf", "rtbuf", "devgdb", "rtgdb")
    stages = [
        ("multicast mask: four-way cross-check (run_xval.sh)",
         xval(os.path.join(work, "xval"), "xval_compare.py", m4, ["2x8", "3x5", "7x2"])),
        ("multicast mask: full sweep (run_all.sh)",
         sweep(os.path.join(work, "work"), ("static_cd%s.csv", "runtime_cd%s.csv"), "compare.py")),
        ("AID remap: four-way cross-check (run_aid_xval.sh)",
         xval(os.path.join(work, "aid_xval"), "aid_xval_compare.py", m4, ["2x8", "4x4", "3x5"])),
        ("AID remap: full sweep (run_aid.sh)",
         sweep(os.path.join(work, "aid_work"), ("static_cd%s.csv", "runtime_cd%s.csv"), "aid_compare.py")),
    ]
    lines = ["# runtime ClusterDim GPU verification status", "",
             "work dir: `%s`" % work, ""]
    allMissing = []
    for title, (body, missing) in stages:
        lines += ["## " + title, ""] + body + [""]
        allMissing += ["- %s: %s" % (title, m) for m in missing]
    lines += ["## not verified yet", ""] + (allMissing or ["- none"]) + [""]
    lines += ["## resume", "",
              "```",
              "export DEVELOP_TL=<develop worktree>/projects/hipblaslt/tensilelite RCD_WORKDIR=%s" % work,
              "./run_verify.sh GPU       # multicast: cross-check, then full sweep",
              "./run_all.sh --gpu GPU --only NAME --shapes 2x8,4x4   # only the missing pairs",
              "./run_aid_verify.sh GPU   # AID: cross-check, then full sweep",
              "```", ""]
    open(dst, "w").write("\n".join(lines))
    print("wrote", dst)


if __name__ == "__main__":
    main()
