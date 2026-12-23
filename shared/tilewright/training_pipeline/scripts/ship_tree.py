#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The fixed split tree of a shipping retrain (stage05 --current-round-dir TREE), pruned to the training data.

  geo      : the deterministic pre-split: in every base cell the open-ended axes (Large M / Large N > 512, LargeK
             K > 512) are cut at fixed points up to depth 2: depth 1 on the first open axis in the order M, N, K at
             4096; depth 2 on the next open axis at 4096, or, with a single open axis, the same axis at 2048 (lo child)
             / 16384 (hi child).
  file     : the rules of a splits.json (--splits FILE, e.g. a label run's pre-split tree), pruned the same way.

Pruning: a split is kept only if each child holds at least --min-gemms training GEMMs (distinct GEMM keys incl. context);
otherwise the node stays a leaf (bottom-up), so no leaf is empty and every leaf can be trained.

usage: ship_tree.py {geo|file} TREE_DIR --min-gemms N --data DIRS.json|DIR [DIR ...] [--splits FILE]
"""
import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lib import grid  # noqa: E402
from lib import subcells as sc  # noqa: E402

OPEN = {"M": lambda b: b.split("|")[0] == "Large", "N": lambda b: b.split("|")[1] == "Large",
        "K": lambda b: b.split("|")[2] == "LargeK"}


def geo_rules():
    rules = {}
    for b in grid.all_cell_labels():
        axes = [a for a in ("M", "N", "K") if OPEN[a](b)]
        if not axes:
            continue
        a1 = axes[0]
        r = sc.SplitRule(b, a1, 4096, sc.make_subcell_label(b, a1, "<=", 4096), sc.make_subcell_label(b, a1, ">", 4096), "geo")
        rules[b] = r
        for child, side in ((r.lo_label, "lo"), (r.hi_label, "hi")):
            if len(axes) > 1:
                a2, t2 = axes[1], 4096
            else:
                a2, t2 = a1, (2048 if side == "lo" else 16384)
            rules[child] = sc.SplitRule(child, a2, t2, sc.make_subcell_label(child, a2, "<=", t2),
                                        sc.make_subcell_label(child, a2, ">", t2), "geo")
    return rules


def file_rules(path):
    tree = sc.load_split_tree([], str(Path(path).parent.parent)) if Path(path).name == "splits.json" else None
    if tree is None:
        raise SystemExit(f"{path}: give a <dir>/stage04b/splits.json")
    return dict(tree)


def gemm_shapes(dirs):
    keys = set()
    for d in dirs:
        g = os.path.join(d, "gemms.tsv")
        if os.path.isfile(g):
            for r in csv.DictReader(open(g), delimiter="\t"):
                keys.add((int(r["m"]), int(r["n"]), int(r["k"]), int(r["batch_count"] or 1), r["cu_budget"], r["schedule"],
                          r["context"]))
            continue
        for p in sorted(glob.glob(os.path.join(d, "chunk_*.csv"))):
            for r in csv.DictReader(open(p)):
                keys.add((int(r["m"]), int(r["n"]), int(r["k"]), int(r["batch_count"] or 1), r.get("cu_budget", ""),
                          r.get("schedule", ""), r.get("context", "")))
    return [k[:4] for k in keys]


def prune(rules, shapes, min_g):
    count = {}
    for m, n, k, b in shapes:
        lab = grid.cell_key(m, n, k, b)
        count[lab] = count.get(lab, 0) + 1
        while lab in rules:
            r = rules[lab]
            v = {"M": m, "N": n, "K": k, "B": b}[r.axis]
            lab = r.lo_label if v <= r.threshold else r.hi_label
            count[lab] = count.get(lab, 0) + 1
    kept = dict(rules)
    changed = True
    while changed:
        changed = False
        for p in sorted(kept, key=lambda x: -x.count("#")):
            r = kept[p]
            if r.lo_label in kept or r.hi_label in kept:
                continue
            if count.get(r.lo_label, 0) < min_g or count.get(r.hi_label, 0) < min_g:
                del kept[p]
                changed = True
    return kept, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("geo", "file"))
    ap.add_argument("tree_dir")
    ap.add_argument("--min-gemms", type=int, default=48)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--splits", default=None)
    a = ap.parse_args()
    dirs = json.load(open(a.data[0])) if len(a.data) == 1 and a.data[0].endswith(".json") else a.data
    rules = geo_rules() if a.kind == "geo" else file_rules(a.splits)
    shapes = gemm_shapes(dirs)
    kept, count = prune(rules, shapes, a.min_gemms)
    leaves = set()
    for m, n, k, b in shapes:
        lab = grid.cell_key(m, n, k, b)
        while lab in kept:
            r = kept[lab]
            v = {"M": m, "N": n, "K": k, "B": b}[r.axis]
            lab = r.lo_label if v <= r.threshold else r.hi_label
        leaves.add(lab)
    sc.write_splits_json(Path(a.tree_dir) / "stage04b" / "splits.json", 0, kept.values())
    json.dump({"kind": a.kind, "min_gemms": a.min_gemms, "rules_full": len(rules), "rules_kept": len(kept),
               "gemms": len(shapes), "populated_leaves": len(leaves), "node_counts": count},
              open(os.path.join(a.tree_dir, "tree_info.json"), "w"), indent=1)
    print(f"{a.kind}: rules {len(rules)} -> kept {len(kept)} (min {a.min_gemms} GEMMs per child); GEMM keys {len(shapes)}; "
          f"populated leaves {len(leaves)}")


if __name__ == "__main__":
    main()
