# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""List the held-out graphs of a trained main-slot ranker.

uhd_gen holds out whole problems (graphs), assigned by a seeded SHA-256 of the problem key, so
the split is reproducible from (dataset, seed, eval fraction) alone. This writes the held-out
set of a train.py run as a TSV: `benchmark` (the graph's content key, the dataset's problem key),
`problem` (the graph file name), `candidates` (measured candidates of the graph) and `scored`
(1 when the graph has more than one candidate, the ones the held-out metrics and Stage V use).

usage: heldout_ids.py <train dir> > heldout_<arch>.tsv
"""

import collections
import csv
import json
import pathlib
import sys

work = pathlib.Path(sys.argv[1])
rows = collections.defaultdict(list)
for r in csv.DictReader(open(work / "merged.csv")):
    rows[r["benchmark"]].append(r["problem"])
report = json.loads((work / "out/model/eval_report.json").read_text())
keys = sorted(k[0] for k in report["split"]["eval_problem_keys"])
scored = {p["key"][0] for p in report["per_problem"]}
print("benchmark\tproblem\tcandidates\tscored")
for k in keys:
    problems = rows[k]
    print(f"{k}\t{problems[0]}\t{len(problems)}\t{int(k in scored)}")
