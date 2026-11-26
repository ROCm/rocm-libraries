#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""loopcount.py <assembly dir or files>: instruction counts of the main K loop (label_LoopBeginL..label_LoopEndL)
of TensileLite kernels, by class, per loop iteration of one wave."""
import glob, os, re, sys

CLASSES = [("wmma", r"v_wmma"), ("dsload", r"ds_load"), ("dsstore", r"ds_store"), ("bufload", r"buffer_load"),
           ("bufstore", r"buffer_store"), ("waitcnt", r"s_waitcnt"), ("barrier", r"s_barrier"), ("branch", r"s_cbranch|s_branch"),
           ("salu", r"s_"), ("valu", r"v_")]


def count(path):
    src = open(path).read()
    name = re.search(r"\.amdhsa_kernel (\S+)", src).group(1)
    m = re.search(r"^label_LoopBeginL:\n(.*?)^label_LoopEndL:", src, re.S | re.M)
    if not m:
        return name, None
    c = {k: 0 for k, _ in CLASSES}
    for line in m.group(1).splitlines():
        line = re.sub(r"//.*|/\*.*?\*/", "", line).strip()
        if not line or line.startswith(("/*", ".", "label_")) or line.endswith(":"):
            continue
        for k, pat in CLASSES:
            if re.match(pat, line):
                c[k] += 1
                break
        else:
            c.setdefault("other", 0); c["other"] += 1
    return name, c


def info(name):
    g = lambda p, d=None: (re.search(p, name).group(1) if re.search(p, name) else d)
    mt = re.search(r"_MT(\d+)x(\d+)x(\d+)_", name)
    return dict(mt0=int(mt.group(1)), mt1=int(mt.group(2)), du=int(mt.group(3)), miwt=g(r"_MIWT(\d+_\d+)"), wg=g(r"_WG(\d+_\d+)_1"),
                pgr=g(r"_PGR(\d)"), plr=g(r"_PLR(\d)"), clr=g(r"_CLR(\d)"), sia=g(r"_SIA(\d)"), lds1=g(r"_LDSB(\d)"))


if __name__ == "__main__":
    files = []
    for a in sys.argv[1:]:
        files += sorted(glob.glob(os.path.join(a, "*.s"))) if os.path.isdir(a) else [a]
    print(f"{'MT':>12} {'MIWT':>5} {'WG':>5} PGR PLR | wmma dsld dsst bufl wait salu valu barr | other/wmma  ceiling(1 cyc each)")
    for f in files:
        name, c = count(f)
        if not c:
            continue
        i = info(name)
        other = sum(v for k, v in c.items() if k != "wmma")
        print(f"{i['mt0']}x{i['mt1']}x{i['du']:<4} {i['miwt']:>5} {i['wg']:>5}  {i['pgr']}   {i['plr']}  | {c['wmma']:4d} {c['dsload']:4d} {c['dsstore']:4d} "
              f"{c['bufload']:4d} {c['waitcnt']:4d} {c['salu']:4d} {c['valu']:4d} {c['barrier']:4d} | {other / c['wmma']:6.2f}     {32 * c['wmma'] / (32 * c['wmma'] + other) * 100:5.1f}%")
