#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""att_report.py <campaign> [substr]: summary of the rocprofv3 advanced thread trace returned by pin_runner --att.
code.json rows: ISA, _, LineNumber, Source, Codeobj, Vaddr, Hit, Latency, Stall, Idle (cycles summed over the traced waves)."""
import base64, csv, glob, gzip, json, re, sys, collections
csv.field_size_limit(1 << 30)
CLASSES = [("wmma", r"v_wmma"), ("ds_load", r"ds_load"), ("ds_store", r"ds_store"), ("buffer_load", r"buffer_load"),
           ("buffer_store", r"buffer_store"), ("waitcnt", r"s_waitcnt"), ("barrier", r"s_barrier"), ("branch/call", r"s_cbranch|s_branch|s_swappc|s_call"),
           ("s_load", r"s_load"), ("scalar", r"s_"), ("vector", r"v_")]
def cls(isa):
    for k, p in CLASSES:
        if re.match(p, isa): return k
    return "other"
for f in glob.glob(f"/scratch/rogarcia/fleet/{sys.argv[1]}/master/results/*/*/*/A.csv"):
    for r in csv.DictReader(open(f)):
        if not r.get("att") or (len(sys.argv) > 2 and sys.argv[2] not in r["solution"]): continue
        d = json.loads(gzip.decompress(base64.b64decode(r["att"])))
        code = [c for c in d["code"] if not str(c[0]).startswith(";")]
        tot = collections.defaultdict(lambda: [0, 0, 0, 0, 0]); alllat = sum(c[7] for c in code) or 1
        # regions: main loop = instructions with the highest hit counts (>= half of the WMMA hit count)
        wh = max((c[6] for c in code if c[0].startswith("v_wmma")), default=0)
        for c in code:
            region = "loop" if wh and c[6] >= wh * 0.5 else "rest"
            t = tot[(region, cls(c[0]))]; t[0] += 1; t[1] += c[6]; t[2] += c[7]; t[3] += c[8]; t[4] += c[9]
        mt = re.search(r"_MT(\d+x\d+x\d+)_", r["solution"]).group(1)
        print(f"== MT{mt} on {r['M']}x{r['N']}x{r['K']}: {r['us']} us; {len(code)} instructions traced, total latency {alllat} cycles, WMMA hit count {wh}")
        print(f"   {'region':5s} {'class':13s} {'insts':>6s} {'hits':>10s} {'latency':>11s} {'%':>6s} {'stall':>10s} {'lat/hit':>8s}")
        for (region, k), t in sorted(tot.items(), key=lambda x: -x[1][2]):
            if t[2] / alllat < 0.002: continue
            print(f"   {region:5s} {k:13s} {t[0]:6d} {t[1]:10d} {t[2]:11d} {t[2]/alllat*100:6.1f} {t[3]:10d} {t[2]/max(t[1],1):8.1f}")
        if "-top" in sys.argv:
            for c in sorted(code, key=lambda c: -c[7])[:25]:
                print(f"      {c[7]:9d} lat {c[8]:8d} stall {c[6]:7d} hit  {c[0][:90]}")
