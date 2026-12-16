"""AICK-2733 Step 0, CPU stage: build and compile every variant, write static_step0.csv.

Run from this directory with PYTHONPATH=<rocke>/platform/python:<rocke>/library and
ROCKE_BACKEND=python ROCKE_LLVM_FLAVOR=llvm22 ROCKE_COMGR_LIB=<torch lib>/libamd_comgr.so.
"""

from __future__ import annotations

import csv
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import common as C

HERE = Path(__file__).resolve().parent
ROCKE = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else HERE.parents[1] / "dnn-providers/hip-kernel-provider/rocke"
)
sys.path.insert(
    0, str(ROCKE / "platform/dsl_docs/optimization/utilities/tools/dsl_probes")
)
from probe_occupancy import parse_hsaco_notes  # noqa: E402
from rocke.helpers.compile import compile_kernel  # noqa: E402


def one(row):
    if row["status"] != "ok":
        return row
    t0 = time.time()
    try:
        ts = C.build_ts(8192, row["kind"], row["spec_id"], row["knobs"], row["layout"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            art = compile_kernel(ts.build(), arch="gfx950")
    except Exception as e:  # noqa: BLE001
        return {
            **row,
            "status": "build_fail",
            "reason": f"{type(e).__name__}: {e}"[:400],
        }
    n = parse_hsaco_notes(art.hsaco)
    return {
        **row,
        "vgpr": n.get("vgpr_count"),
        "agpr": n.get("agpr_count"),
        "sgpr": n.get("sgpr_count"),
        "vgpr_spill": n.get("vgpr_spill_count"),
        "sgpr_spill": n.get("sgpr_spill_count"),
        "lds": n.get("lds_size"),
        "scratch": n.get("private_segment_fixed_size"),
        "compile_s": round(time.time() - t0, 1),
    }


def main():
    rows = C.all_variants(8192)
    print(
        f"variants: {len(rows)} ok={sum(r['status'] == 'ok' for r in rows)}", flush=True
    )
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(one, rows))
    cols = [
        "stage",
        "label",
        "kind",
        "spec_id",
        "layout",
        "kernel_name",
        "status",
        "reason",
        "vgpr",
        "agpr",
        "sgpr",
        "vgpr_spill",
        "sgpr_spill",
        "lds",
        "scratch",
        "compile_s",
    ]
    with open(HERE / "static_step0.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(res)
    for r in res:
        print(
            r["status"],
            r["label"],
            r.get("vgpr"),
            r.get("vgpr_spill"),
            r.get("lds"),
            r.get("reason", "")[:160],
        )


if __name__ == "__main__":
    main()
