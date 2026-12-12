# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Usage: python -I -B sweep2.py <rocke_root> <golden_json> <out_json> <fams_file> <threads> [flavor]
# The golden is the differential one (schema 2: its `ll` holds one section per LLVM flavor). The sweep checks one
# flavor, the emitters pinned to it: FLAVOR, else ROCKE_LLVM_FLAVOR, else llvm20.
import hashlib, json, os, pathlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

sys.stdout.reconfigure(encoding="utf-8")
root, gold, outp, famsf, nthreads = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    sys.argv[4],
    int(sys.argv[5]),
)
flavor = (
    (sys.argv[6] if len(sys.argv) > 6 else "")
    or os.environ.get("ROCKE_LLVM_FLAVOR")
    or "llvm20"
)
doc = json.load(open(gold, encoding="utf-8"))
if doc.get("schema") != 2:
    sys.exit(f"{gold}: schema {doc.get('schema')!r}, this sweep reads schema 2")
section = doc.get("aliases", {}).get(flavor, flavor)
if section not in doc["ll"]:
    sys.exit(f"{gold}: no ll section for {flavor}")
g = doc["ll"][section]
env = dict(os.environ, ROCKE_LLVM_FLAVOR=flavor)
here = pathlib.Path(__file__).parent
jobs = []
for line in open(famsf, encoding="utf-8").read().split():
    fam, src = line.split("=", 1)
    for idx in sorted(g.get(fam, {}), key=int):
        jobs.append((fam, pathlib.Path(src), idx))


def run(j):
    fam, src, idx = j
    p = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(here / "run_emit_wrap.py"),
            root,
            str(src / f"{fam}_emit.py"),
            idx,
        ],
        capture_output=True,
        cwd=str(here),
        env=env,
    )
    out = p.stdout.replace(b"\r\n", b"\n")
    return fam, idx, p.returncode, hashlib.sha256(out).hexdigest()


res = {}
with ThreadPoolExecutor(nthreads) as ex:
    for fam, idx, rc, sha in ex.map(run, jobs):
        res.setdefault(fam, {})[idx] = {
            "rc": rc,
            "sha": sha,
            "match": g[fam].get(idx) == sha,
        }
json.dump(res, open(outp, "w", encoding="utf-8"), indent=1)
tot = sum(len(d) for d in res.values())
m = sum(v["match"] for d in res.values() for v in d.values())
print(
    flavor,
    "configs",
    tot,
    "match",
    m,
    "rc!=0",
    sum(v["rc"] != 0 for d in res.values() for v in d.values()),
)
