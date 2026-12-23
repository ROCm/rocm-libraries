#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Stage one training data set from several enriched sources (the shipping retrain's first step).

- Sources are given in preference order (exhaustive > list, icache > flush, the served pool > an old pool, newest
  first). A source is one dir, or a group of dirs (NAME=@listfile or NAME=DIRS.json) that counts as one source: its
  dirs merge inside stage05 as one data set.
- Each GEMM key (M, N, K, batch, types, context) is kept from the first source that has it, so no GEMM mixes sources.
- Per source: a sampling weight w (a deterministic hash of the GEMM key keeps a fraction w) and a working-set floor
  in MiB (A + B + C + D at the config's types) below which its GEMMs are dropped.
- Every row of a GEMM in the config's held-out union (ship.held_out + audit.held_out, lib/held_out.py) is dropped.

A member dir whose GEMMs all survive is symlinked, others are rewritten; rewritten dirs take kernels.json /
enrich_summary.json from --kernels-from unless the member has its own. Writes MERGE_MANIFEST.json and DIRS.json
(the --enriched-csv-dir list, in order).

usage: ship_merge.py OUT_DIR --config CFG --kernels-from DIR --src NAME=DIR|@LIST|LIST.json[:w=0.5][:minmib=64] ...
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import shutil
import sys
from collections import Counter

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lib import ship as shiplib  # noqa: E402
from lib.shapes import bytes_per_element  # noqa: E402

GK = ("m", "n", "k", "batch_count", "transA", "transB", "a_type", "b_type", "c_type", "d_type", "compute_type",
      "cu_budget", "schedule", "uniform_summation_order", "workspace_bytes", "context")


def gkey(r):
    return tuple(str(r.get(c, "") or "") for c in GK)


def keys_of(d):
    g = os.path.join(d, "gemms.tsv")
    out = set()
    if os.path.isfile(g):
        for r in csv.DictReader(open(g), delimiter="\t"):
            out.add(gkey(r))
        return out
    for p in sorted(glob.glob(os.path.join(d, "chunk_*.csv"))):
        for r in csv.DictReader(open(p)):
            out.add(gkey(r))
    return out


def members_of(spec):
    if spec.startswith("@"):
        return [l.strip() for l in open(spec[1:]) if l.strip()]
    if spec.endswith(".json"):
        return [str(x) for x in json.load(open(spec))]
    return [spec]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--config", required=True)
    ap.add_argument("--kernels-from", required=True)
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--seed", default="merge", help="salt of the sampling hash (:w=)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)) or {}
    ho, ho_record = shiplib.held_out_union(cfg)
    hb = cfg.get("hipblaslt") or {}
    bpe = [bytes_per_element(hb.get(t)) for t in ("a_type", "b_type", "c_type", "d_type")]

    def frac(key):
        h = hashlib.sha256((a.seed + "|" + "|".join(key)).encode()).digest()
        return int.from_bytes(h[:8], "little") / float(1 << 64)

    def mib(key):
        m, n, k, b = (int(key[i] or 1) for i in range(4))
        return (m * k * bpe[0] + k * n * bpe[1] + m * n * (bpe[2] + bpe[3])) * b / float(1024 * 1024)

    os.makedirs(a.out, exist_ok=True)
    taken, manifest, out_dirs = set(), [], []
    for s in a.src:
        name, rest = s.split("=", 1)
        parts = rest.split(":")
        opt = dict(p.split("=") for p in parts[1:])
        w, minmib = float(opt.get("w", 1)), float(opt.get("minmib", 0))
        members = members_of(parts[0])
        mkeys = {d: keys_of(d) for d in members}
        keys = set().union(*mkeys.values()) if mkeys else set()
        st = Counter(gemms_in=len(keys), member_dirs=len(members))
        keep = set()
        for key in keys:
            if tuple(int(key[i] or 1) for i in range(4)) in ho:
                st["gemms_heldout"] += 1
                continue
            if key in taken:
                st["gemms_dup_higher_pref"] += 1
                continue
            if minmib > 0 and mib(key) < minmib:
                st["gemms_below_minmib"] += 1
                continue
            if w < 1 and frac(key) >= w:
                st["gemms_sampled_out"] += 1
                continue
            keep.add(key)
        taken |= keep
        names = []
        for mi, d in enumerate(members):
            nm = name if len(members) == 1 else f"{name}__{mi:04d}"
            dst = os.path.join(a.out, nm)
            if os.path.islink(dst):
                os.remove(dst)
            elif os.path.isdir(dst):
                shutil.rmtree(dst)
            mk = mkeys[d]
            kk = keep & mk
            if not kk:
                st["members_empty"] += 1
                continue
            if kk == mk:
                os.symlink(os.path.abspath(d), dst)
                st["members_symlinked"] += 1
            else:
                os.makedirs(dst)
                n_chunk, rows_in, wr, fo = 0, 0, None, None
                for p in sorted(glob.glob(os.path.join(d, "chunk_*.csv"))):
                    with open(p, newline="") as f:
                        rd = csv.DictReader(f)
                        for r in rd:
                            if gkey(r) not in kk:
                                st["rows_dropped"] += 1
                                continue
                            if wr is None or rows_in >= 10000:
                                if fo:
                                    fo.close()
                                fo = open(os.path.join(dst, f"chunk_{n_chunk:04d}.csv"), "w", newline="")
                                n_chunk += 1
                                wr = csv.DictWriter(fo, fieldnames=rd.fieldnames)
                                wr.writeheader()
                                rows_in = 0
                            wr.writerow(r)
                            rows_in += 1
                            st["rows_out"] += 1
                if fo:
                    fo.close()
                for f in ("kernels.json", "enrich_summary.json"):
                    srcf = os.path.join(d, f) if os.path.isfile(os.path.join(d, f)) else os.path.join(a.kernels_from, f)
                    shutil.copy(srcf, os.path.join(dst, f))
                st["members_rewritten"] += 1
            names.append(nm)
            out_dirs.append(dst)
        st["gemms_out"] = len(keep)
        manifest.append(dict(name=name, members=names, w=w, minmib=minmib, **st))
        print(name, dict(st), flush=True)
    json.dump({"sources": manifest, "held_out": ho_record, "total_gemms": len(taken)},
              open(os.path.join(a.out, "MERGE_MANIFEST.json"), "w"), indent=1)
    json.dump(out_dirs, open(os.path.join(a.out, "DIRS.json"), "w"), indent=0)
    print("total GEMMs", len(taken), "held-out union", ho_record["n_gemms"], ho_record["gemms_sha256"][:16])


if __name__ == "__main__":
    main()
