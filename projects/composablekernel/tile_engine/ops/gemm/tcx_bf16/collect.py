#!/usr/bin/env python3
"""Best verified BF16 time per TCX shape id -> OUT_DIR/tcx_bf16_best.csv.

rcr/rrr: the --repeat-top re-timings of the search winners (median of the ok launches),
falling back to the recheck CSV's single verified timing. Batched: the fastest verified kernel
of the full sweep. Shapes without a verified result get an empty time and a note.
usage: collect.py OUT_DIR
"""
import csv
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(path):
    return list(csv.DictReader(open(path))) if path.is_file() and path.stat().st_size else []


def truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "pass", "ok")


def main():
    out = Path(sys.argv[1])
    best = {}  # (group, batch, M, N, K) -> (us, kernel, how)

    def offer(key, us, kernel, how):
        if us > 0 and (key not in best or us < best[key][0]):
            best[key] = (us, kernel, how)

    for g in ("rcr", "rrr"):
        verified = {(r["kernel"], r["M"], r["N"], r["K"]): r
                    for r in rows(out / f"recheck_{g}.csv") if truthy(r.get("verified"))}
        reps = {}
        for r in rows(out / f"recheck_{g}.repeats.csv"):
            if truthy(r.get("ok")) and r.get("latency_ms"):
                reps.setdefault((r["kernel"], r["M"], r["N"], r["K"]), []).append(
                    float(r["latency_ms"]))
        for k, r in verified.items():
            key = (g, "1", r["M"], r["N"], r["K"])
            if k in reps:
                offer(key, 1e3 * statistics.median(reps[k]), r["kernel"],
                      f"median of {len(reps[k])} re-timings")
            elif r.get("latency_ms"):
                offer(key, 1e3 * float(r["latency_ms"]), r["kernel"], "single timing")
    for r in rows(out / "batched_rrr.csv"):
        if truthy(r.get("verified")) and r.get("latency_ms"):
            key = ("rrr_batched", r.get("batch_count") or r.get("batch") or "?",
                   r["M"], r["N"], r["K"])
            offer(key, 1e3 * float(r["latency_ms"]), r["kernel"], "full sweep, one timing")

    fields = ["id", "group", "batch", "M", "N", "K", "calls_per_fwd", "operator",
              "bf16_us", "tflops", "kernel", "how"]
    n = 0
    with open(out / "tcx_bf16_best.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for s in csv.DictReader(open(HERE / "shapes.csv")):
            key = (s["group"], s["batch"] if s["group"] == "rrr_batched" else "1",
                   s["M"], s["N"], s["K"])
            row = dict(s, bf16_us="", tflops="", kernel="", how="no verified result")
            if key in best:
                us, kern, how = best[key]
                flop = 2.0 * int(s["batch"]) * int(s["M"]) * int(s["N"]) * int(s["K"])
                row.update(bf16_us=f"{us:.2f}", tflops=f"{flop / us / 1e6:.1f}", kernel=kern,
                           how=how)
                n += 1
            w.writerow(row)
    print(f"collect: {n} of 86 shapes have a verified time -> {out / 'tcx_bf16_best.csv'}")


if __name__ == "__main__":
    main()
