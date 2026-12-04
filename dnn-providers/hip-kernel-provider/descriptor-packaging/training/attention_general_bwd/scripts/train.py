# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Store hipdnn_bench --sweep timings as a uhd_gen dataset and train the main-slot ranker of
hipkernel:AttentionGeneralBwd with a held-out split.

The input is either a merged sweep CSV (--merged; the labeled CSVs are not tracked) or the sweep
directories it was merged from (--sweeps, one `sweep.sh` output per set). The merge keeps dense
graphs only, one sweep per benchmark, and exists because `uhd_gen dataset add --csv` fails on
several CSVs whose `numerically_valid` column mixes True and Unknown across files (per-file
dtype inference).

Training is CPU only (about a minute per arch): run it on a compute node with
OMP_NUM_THREADS set to its core count, not on a login host.

usage: train.py <name> <arch> --work DIR --build DIR (--merged CSV | --sweeps DIR...)
                [--python PY] [--eval-fraction F] [--seed S] [--extra-features F...]
                [--target COLUMN] [--adapter A]

Writes <work>/{merged.csv, store/, out/, generate.log}; the model is <work>/out/model.
<name> becomes the dataset's selector revision and label, so it identifies the run.
The shipped runs used (the sweep sets are listed in README.md):
  v2_gfx942 gfx942 --extra-features attention_general_bwd.main.mask_class
      attention_general_bwd.main.main_block_n attention_general_bwd.main.tuning_key
      graph.nodes[0].q.numel graph.nodes[0].k.numel
  v3_gfx950 gfx950 --extra-features attention_general_bwd.main.mask_class
"""

import argparse
import csv
import glob
import os
import pathlib
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[6]
_HKP = REPO / "dnn-providers/hip-kernel-provider"
sys.path[:0] = [str(_HKP / "rocke/platform/python"), str(_HKP / "rocke/library")]
os.environ.setdefault("ROCKE_BACKEND", "python")
from dispatch.attention_bwd import hipdnn as H  # noqa: E402

TOOLS = REPO / "projects/hipdnn/tools"
DESCRIPTORS = (
    REPO
    / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors"
)
ENGINE = "hipkernel:AttentionGeneralBwd"
ENGINE_ID = "718960643932946954"
COLLECTED_AT = "2026-11-19T02:00:00Z"
N = "graph.nodes[0]"
FEATURES = [
    f"{N}.q.dims[0]",
    f"{N}.q.dims[1]",
    f"{N}.q.dims[2]",
    f"{N}.q.dims[3]",
    f"{N}.k.dims[1]",
    f"{N}.k.dims[2]",
    f"{N}.q.data_type",
    f"{N}.causal_mask",
    f"{N}.causal_mask_bottom_right",
    *(f"kernel.{knob}" for knob in H.MAIN_KNOBS),
]


def merge(sweeps, out_csv):
    header, seen_cols, rows, benchmarks = [], set(), [], set()
    skipped = {"thd": 0, "dup": 0, "empty": 0}
    for d in sweeps:
        for p in sorted(glob.glob(os.path.join(d, "sweep_*.csv"))):
            with open(p, newline="") as f:
                r = csv.DictReader(f)
                got = [x for x in r if x.get("avgTimeMs")]
                fields = r.fieldnames or []
            if not got:
                skipped["empty"] += 1
                continue
            if any(x.get(f"{N}.q.ragged_offset_multiplier") for x in got) or any(
                c.endswith("ragged_offset_multiplier") and got[0].get(c) for c in fields
            ):
                skipped["thd"] += 1
                continue
            if got[0]["benchmark"] in benchmarks:
                skipped["dup"] += 1
                continue
            benchmarks.add(got[0]["benchmark"])
            for c in fields:
                if c not in seen_cols:
                    seen_cols.add(c)
                    header.append(c)
            rows.extend(got)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"merged {len(benchmarks)} graphs, {len(rows)} rows; skipped {skipped}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("arch")
    ap.add_argument("--work", required=True, help="output directory; must not exist")
    ap.add_argument(
        "--build", required=True, help="hipDNN build tree (bin/hipdnn_uhd_features)"
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--merged", help="merged sweep CSV")
    src.add_argument("--sweeps", nargs="+", help="sweep.sh output directories")
    ap.add_argument(
        "--python",
        default=sys.executable,
        help="interpreter with uhd_gen's requirements",
    )
    ap.add_argument("--eval-fraction", default="0.25")
    ap.add_argument("--seed", default="20261118")
    ap.add_argument("--extra-features", nargs="*", default=[])
    ap.add_argument("--target", default="robustMeanMs")
    ap.add_argument("--adapter", default="tree_data")
    a = ap.parse_args()
    work = pathlib.Path(a.work).resolve()
    if work.exists():
        sys.exit(f"{work} exists; give a new --work directory")
    work.mkdir(parents=True)
    merged = work / "merged.csv"
    if a.merged:
        shutil.copyfile(a.merged, merged)
    else:
        merge(a.sweeps, merged)

    def run(args, log):
        subprocess.run(
            [a.python, "-m"] + args,
            cwd=TOOLS,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )

    with open(work / "generate.log", "w") as log:
        run(
            [
                "uhd_gen.dataset",
                "add",
                "--into",
                str(work / "store"),
                "--csv",
                str(merged),
                "--engine",
                ENGINE,
                "--engine-id",
                ENGINE_ID,
                "--arch",
                a.arch,
                "--selector-revision",
                a.name,
                "--collected-at",
                COLLECTED_AT,
                "--label",
                a.name,
            ],
            log,
        )
        run(
            [
                "uhd_gen",
                "generate",
                "--dataset",
                str(work / "store"),
                "--slot",
                "main",
                "--no-promote",
                "--adapter",
                a.adapter,
                "--target",
                a.target,
                "--objective",
                "min",
                "--eval-fraction",
                a.eval_fraction,
                "--seed",
                a.seed,
                "--features",
                *FEATURES,
                *a.extra_features,
                "--descriptor-tree",
                str(DESCRIPTORS),
                "--engine",
                ENGINE,
                "--arch",
                a.arch,
                "--feature-evaluator",
                str(pathlib.Path(a.build) / "bin/hipdnn_uhd_features"),
                "--output-dir",
                str(work / "out"),
            ],
            log,
        )
    print(f"trained: {work / 'out' / 'model'}")


if __name__ == "__main__":
    sys.exit(main())
