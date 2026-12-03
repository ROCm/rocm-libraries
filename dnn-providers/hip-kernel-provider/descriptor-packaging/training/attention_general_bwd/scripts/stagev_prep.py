# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Stage V preparation for a main-slot ranker (the hipdnn-uhd skill's validate_l2.py has no slot
option).

Builds two scratch descriptor roots from the packed production root of a hipDNN build: `native`
(as built: the main slot ranks with the engine's own pick first) and `model` (the trained
model promoted into the main slot for <arch>), checks the model tree's main slot, and writes the
held-out graph list (the model's eval problems with more than one candidate) for
`hipdnn_bench --collect-immediate --graph-list` (see stagev.sh).

usage: stagev_prep.py <arch> <train dir> <out dir> --build DIR [--python PY] <graph dir>...
<train dir> is a train.py --work directory. Each <graph dir> holds graphs/<problem>.fb, as
produced by sweep.sh (<sweep dir>/corpus) or unpacked from the tracked census sets.
"""

import argparse
import collections
import csv
import json
import pathlib
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[6]
TOOLS = REPO / "projects/hipdnn/tools"
ENGINE = "hipkernel:AttentionGeneralBwd"

ap = argparse.ArgumentParser()
ap.add_argument("arch")
ap.add_argument("work")
ap.add_argument("out")
ap.add_argument("graph_dirs", nargs="+")
ap.add_argument("--build", required=True, help="hipDNN build tree")
ap.add_argument(
    "--python", default=sys.executable, help="interpreter with uhd_gen's requirements"
)
args = ap.parse_args()

arch = args.arch
work = pathlib.Path(args.work).resolve()
out = pathlib.Path(args.out).resolve()
graph_dirs = [pathlib.Path(d).resolve() for d in args.graph_dirs]
build = pathlib.Path(args.build).resolve()
packed = build / "lib/hipdnn_plugins/engines/arch_content/hip-kernel-provider"

if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)

# One arch subtree only: every arch subtree carries the same UED id, and promoting into one
# copy alone would leave two different documents under one id (the loader drops the engine).
for name in ("native", "model"):
    shutil.copytree(packed / arch, out / name / arch, symlinks=True)
engine_dir = out / "model" / arch / "rocKE/attention_general_bwd"
subprocess.run(
    [
        args.python,
        "-m",
        "uhd_gen",
        "promote",
        "--model-dir",
        str(work / "out/model"),
        "--descriptor-tree",
        str(engine_dir),
        "--engine",
        ENGINE,
        "--role",
        "sort_kernel_catalog",
        "--arch",
        arch,
        "--corpus",
        str(work / "out/corpus.json"),
        "--feature-evaluator",
        str(build / "bin/hipdnn_uhd_features"),
    ],
    cwd=TOOLS,
    check=True,
)
ued = json.loads((engine_dir / "attention_general_bwd.ued.json").read_text())
main = next(s for s in ued["slots"] if s["name"] == "main")
print("model tree main slot sort_kernel_catalog:", main["sort_kernel_catalog"])

rows = collections.defaultdict(list)
for r in csv.DictReader(open(work / "merged.csv")):
    rows[r["benchmark"]].append(r)
report = json.loads((work / "out/model/eval_report.json").read_text())
graphs = []
for p in report["per_problem"]:
    problem = rows[p["key"][0]][0]["problem"]
    found = [
        d / "graphs" / problem for d in graph_dirs if (d / "graphs" / problem).is_file()
    ]
    if not found:
        raise SystemExit(f"no graph file for {problem}")
    graphs.append(str(found[0]))
(out / "graphs.txt").write_text("\n".join(graphs) + "\n")
print(f"{len(graphs)} held-out multi-candidate graphs -> {out / 'graphs.txt'}")
