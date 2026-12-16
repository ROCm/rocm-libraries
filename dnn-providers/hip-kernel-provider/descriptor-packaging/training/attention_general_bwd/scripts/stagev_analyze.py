# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Stage V result for a main-slot ranker: paired runtime times (hipdnn_bench --collect-immediate,
no tuning) of every held-out graph with the native tree and the model tree, two rounds each.

A graph's time per tree is the smaller of its two rounds (robust to one noisy round). Reports
how often the runtime's main-slot choice was decided by the model, the geomean speedup of the
model tree over the native tree, and the graphs the model tree runs >2% / >5% / >10% slower
(the ticket's "at least as fast as the rule defaults on every held-out shape").

usage: stagev_analyze.py <stage V dir>
"""
import json
import math
import pathlib
import re
import sys

d = pathlib.Path(sys.argv[1])


def times(tree):
    best = {}
    for rnd in (1, 2):
        for line in open(d / f"{tree}_{rnd}.jsonl"):
            row = json.loads(line)
            t = row.get("avg_time_ms")
            if t is None:
                continue
            g = row["graph_path"]
            best[g] = min(best.get(g, math.inf), float(t))
    return best


native, model = times("native"), times("model")
decided = re.findall(
    r"slot 'main' decided_by=(\w+) metric=time", (d / "model_1.log").read_text()
)
common = sorted(set(native) & set(model))
ratio = {g: native[g] / model[g] for g in common}
geo = math.exp(sum(math.log(x) for x in ratio.values()) / len(ratio))
print(f"graphs timed: native {len(native)}, model {len(model)}, paired {len(common)}")
print(
    f"model tree main-slot decisions: {dict((k, decided.count(k)) for k in set(decided))}"
)
print(f"geomean speedup model vs native: {geo:.3f}")
for bar in (1.02, 1.05, 1.10):
    print(
        f"  model slower by >{(bar - 1) * 100:.0f}%: {sum(x < 1 / bar for x in ratio.values())}"
        f"   faster by >{(bar - 1) * 100:.0f}%: {sum(x > bar for x in ratio.values())}"
    )
for g, x in sorted(ratio.items(), key=lambda kv: kv[1])[:6]:
    print(
        f"  slowest x{1 / x:.3f}: native {native[g]:.4f} ms model {model[g]:.4f} ms "
        f"{pathlib.Path(g).name[:100]}"
    )
