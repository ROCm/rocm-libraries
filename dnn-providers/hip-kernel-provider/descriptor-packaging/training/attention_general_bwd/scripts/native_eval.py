# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Score a trained main-slot ranker against the engine's native pick on its held-out problems.

The native pick is the general-family candidate whose tuning_key_id and head_pack_on equal
the graph-bound `attention_general_bwd.main.*` tokens (what the native main_score ranks
first). A dense row carries key 0 and no head pack too, so the family tells them apart.
Reports the ticket's bars: geomean vs oracle, shapes >10% slower than oracle, shapes slower
than the pick.

usage: native_eval.py <train dir> [target column, default robustMeanMs]
<train dir> is a train.py --work directory (its merged.csv and out/model/eval_report.json).
"""
import collections
import csv
import json
import math
import pathlib
import sys

work = pathlib.Path(sys.argv[1])
target = sys.argv[2] if len(sys.argv) > 2 else "robustMeanMs"
rows = collections.defaultdict(list)
for r in csv.DictReader(open(work / "merged.csv")):
    rows[r["benchmark"]].append(r)
report = json.load(open(work / "out/model/eval_report.json"))


def is_pick(r):
    return (
        r["kernel.main.tuning_key_id"] == r["attention_general_bwd.main.tuning_key"]
        and r["kernel.main.head_pack_on"] == r["attention_general_bwd.main.head_pack"]
        and r.get("kernel.main.family_id", "0") in ("0", "")
    )


def geomean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


out = []
for p in report["per_problem"]:
    rs = rows[p["key"][0]]
    native = float(next(r for r in rs if is_pick(r))[target])
    out.append(
        {
            "problem": rs[0]["problem"],
            "n": len(rs),
            "native": native,
            "model": p["picked_value"],
            "oracle": p["oracle_value"],
            "dtype": rs[0].get("graph.nodes[0].q.data_type"),
            "causal": rs[0].get("graph.nodes[0].causal_mask"),
        }
    )
model_vs_native = [o["native"] / o["model"] for o in out]
oracle_vs_native = [o["native"] / o["oracle"] for o in out]
model_vs_oracle = [o["model"] / o["oracle"] for o in out]
print(f"held-out multi-candidate problems: {len(out)}")
print(
    f"geomean speedup over native pick: model {geomean(model_vs_native):.3f}, "
    f"oracle {geomean(oracle_vs_native):.3f} "
    f"(model captures {math.log(geomean(model_vs_native)) / math.log(geomean(oracle_vs_native)):.0%} of the log headroom)"
)
print(f"model geomean vs oracle: {geomean(model_vs_oracle):.4f} (bar: within 1.05)")
print(
    f"shapes >10% slower than oracle: {sum(x > 1.10 for x in model_vs_oracle)} (bar: 0)"
)
print(
    f"shapes slower than native pick: >0%: {sum(x < 1 for x in model_vs_native)}, "
    f">2%: {sum(x < 1 / 1.02 for x in model_vs_native)}, >5%: {sum(x < 1 / 1.05 for x in model_vs_native)} (bar: 0)"
)
print(
    f"shapes faster than native pick by >2%: {sum(x > 1.02 for x in model_vs_native)}"
)
bad = sorted(
    (o for o in out if o["model"] > o["native"] * 1.02),
    key=lambda o: o["native"] / o["model"],
)
for o in bad[:8]:
    print(
        f"  regression x{o['model'] / o['native']:.2f}: native {o['native']:.4f} ms, model "
        f"{o['model']:.4f}, oracle {o['oracle']:.4f}, n={o['n']} {o['problem'][:100]}"
    )
