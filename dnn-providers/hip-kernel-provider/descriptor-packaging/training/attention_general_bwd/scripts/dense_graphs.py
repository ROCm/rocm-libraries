# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""SdpaBackward graphs that reach the dense rows of the AttentionGeneralBwd catalog.

A dense kernel is one exact shape and band, so the census and generated sets reach it
only by chance. For every dense catalog row of <arch>: the row's own shape and band at
each batch of --batches, kept when the engine offers that row beside its own pick on the
arch's full device (admission follows the batch) and Q holds at most --max-elems
elements. Every graph kept has at least two main candidates, the engine's general pick
and the dense row. Writes SDK-dialect graph JSON, which hipdnn_bench reads as is
(convert it with graph_json_to_fb.cpp for a graphs/*.fb set), and an index.

usage: dense_graphs.py <arch> <out dir> [--batches 1,2,4] [--max-elems N]
"""

import argparse
import collections
import dataclasses
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[6]
HKP = REPO / "dnn-providers/hip-kernel-provider"
ROCKE = HKP / "rocke"
sys.path[:0] = [str(ROCKE / "platform/python"), str(ROCKE / "library")]

from dispatch.attention_bwd import hipdnn as H  # noqa: E402
from dispatch.attention_bwd import hipdnn_catalog as C  # noqa: E402

sys.path.insert(0, str(HKP / "descriptor-packaging/tools"))
import general_bwd_corpus as GC  # noqa: E402
import general_bwd_gpu_cases as G  # noqa: E402
from general_bwd_constants import FULL_CUS  # noqa: E402

BATCHES = (1, 2, 4, 8, 16, 32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=sorted(FULL_CUS))
    ap.add_argument("out")
    ap.add_argument("--batches", default=",".join(map(str, BATCHES)))
    ap.add_argument("--max-elems", type=int, default=1 << 28)
    args = ap.parse_args()
    batches = [int(b) for b in args.batches.split(",")]
    out = pathlib.Path(args.out)
    (out / "json").mkdir(parents=True, exist_ok=True)
    index, verdicts, unreached = [], collections.Counter(), []
    for i, row in enumerate(C.catalog_rows(args.arch)):
        if row.family != H.DENSE_FAMILY:
            continue
        base = G.case_of(row.representative)
        if base is None:
            raise SystemExit(f"{args.arch}: dense row {i} has no suite layout")
        kept = 0
        for b in batches:
            case = dataclasses.replace(base, b=b)
            if case.b * case.h_q * case.s_q * case.d > args.max_elems:
                verdicts["too_big"] += 1
                continue
            plan = G.dense_candidate(case, args.arch)
            if plan is None or G._row_index(args.arch, plan) != i:
                verdicts["not_offered"] += 1
                continue
            graph = GC.normalize(G.case_graph(case))
            back = H.from_hipdnn_graph(graph, num_cus=FULL_CUS[args.arch])
            if H.engine_dense_verdict(back, args.arch)[2] is None:
                verdicts["roundtrip_declined"] += 1
                continue
            verdicts["OK"] += 1
            kept += 1
            name = f"d{i:03d}_{G.dense_kernel_name(row)}_b{b}"
            name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
            (out / "json" / f"{name}.json").write_text(
                json.dumps(graph), encoding="utf-8"
            )
            index.append(
                {
                    "name": name,
                    "row": i,
                    "kernel": G.dense_kernel_name(row),
                    "batch": b,
                }
            )
        if not kept:
            unreached.append(i)
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(len(index), "graphs; verdicts", dict(verdicts))
    if unreached:
        print("dense rows no graph reaches:", unreached)


if __name__ == "__main__":
    main()
