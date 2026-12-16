"""AICK-2733: turn the Step-0 raw records into step0_summary.md and apply the decision rules R0-R3.

python summarize.py step0_raw.jsonl flydsl042_raw.jsonl > step0_summary.md
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
P_LABEL = "u2d_transposed32_nw4_mw32_t2xb:P"


def tf(S, ms):
    return 4 * 128 * 128 * S * (S + 1) / 2 / (ms * 1e-3) / 1e12


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def finals(rs, S):
    g, bad = defaultdict(list), defaultdict(int)
    kind = {}
    for r in rs:
        if r.get("stage") == f"finals{S}":
            kind[r["label"]] = r.get("kind")
            if r.get("ok"):
                g[r["label"]].append(r["ms"])
            else:
                bad[r["label"]] += 1
    return g, bad, kind


def main():
    main_rs, fly42 = load(sys.argv[1]), load(sys.argv[2])
    static = {r["label"]: r for r in csv.DictReader(open(HERE / "static_step0.csv"))}
    env = next(r for r in main_rs if r.get("stage") == "env")
    scr = [r for r in main_rs if r.get("stage") in ("screen", "S0-c")]
    print("# AICK-2733 Step-0 summary\n")
    print(
        "Provenance: gfx950, %d CUs, one process per run on one node, interleaved rotated rounds, "
        "every timed launch gated against an fp32 reference (max_abs <= 4e-2, rel_l2 <= 1e-2). "
        "Compiler: torch-bundled COMGR, LLVM %s, ROCKE_LLVM_FLAVOR=%s, ROCKE_BACKEND=%s. Raw records: "
        "step0_raw.jsonl, flydsl042_raw.jsonl.\n"
        % (
            env["cu"],
            env["compiler"]["comgr"].split("llvm_version=(")[1].split(",")[0],
            env["compiler"]["ROCKE_LLVM_FLAVOR"],
            env["compiler"]["ROCKE_BACKEND"],
        )
    )
    by_stage = defaultdict(lambda: [0, 0])
    for r in scr:
        by_stage[r.get("src", r["stage"])][0] += 1
        by_stage[r.get("src", r["stage"])][1] += int(not r.get("ok"))
    print(
        "Screened (S=8192, warmup 3, 10 iterations): "
        + ", ".join(
            f"{k}: {n} ({f} gate failures)" for k, (n, f) in sorted(by_stage.items())
        )
    )
    refused = [r for r in static.values() if r["status"] != "ok"]
    spilling = [
        r
        for r in static.values()
        if r["status"] == "ok" and r["vgpr_spill"] not in ("0", "")
    ]
    print(
        f"; refused at spec build: {len(refused)}; statically spilling: {len(spilling)}.\n"
    )
    for r in refused:
        print(f"- refused `{r['label']}`: {r['reason'][:220]}")
    print()
    res = {}
    for S, rounds in ((8192, 7), (4096, 5)):
        g, bad, kind = finals(main_rs, S)
        g42, _, _ = finals(fly42, S)
        if "FlyDSL" in g42:
            g["FlyDSL 0.4.2 (separate process)"] = g42["FlyDSL"]
            kind["FlyDSL 0.4.2 (separate process)"] = "flydsl"
        print(
            f"## Finals at S = {S} ({rounds} rounds, warmup 10, 50 iterations per measurement)\n"
        )
        print(
            "| arm | kind | median TF/s | spread | min ms | max ms | x P | VGPR spill |"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|")
        pmed = st.median(g[P_LABEL])
        rows = sorted(g.items(), key=lambda x: st.median(x[1]))
        for lab, ms in rows:
            m = st.median(ms)
            sp = (
                static.get(lab, {}).get("vgpr_spill", "n/a")
                if kind.get(lab) in ("2d", "dense")
                else "-"
            )
            name = "FlyDSL 0.3.0" if lab == "FlyDSL" else lab
            print(
                f"| `{name}` | {kind.get(lab)} | {tf(S, m):.1f} | {(max(ms) - min(ms)) / m:.3f} | "
                f"{min(ms):.3f} | {max(ms):.3f} | {pmed / m:.2f} | {sp or 'n/a'} |"
            )
        for lab, n in bad.items():
            print(f"| `{lab}` | DISQUALIFIED: {n} failed rounds | | | | | | |")
        print()
        res[S] = (g, kind)
    g, kind = res[8192]
    med = {k: st.median(v) for k, v in g.items()}
    two_d = {k: v for k, v in med.items() if kind.get(k) == "2d"}
    c2d_lab = min(two_d, key=two_d.get)
    dense_c = {
        k: v for k, v in med.items() if kind.get(k) == "dense" and "/paged" not in k
    }
    cdc_lab = min(dense_c, key=dense_c.get)
    cdp = min(v for k, v in med.items() if "/paged" in k)
    F = tf(8192, med["FlyDSL"])
    F42 = tf(8192, med["FlyDSL 0.4.2 (separate process)"])
    C2D, CDc, CDp = tf(8192, two_d[c2d_lab]), tf(8192, dense_c[cdc_lab]), tf(8192, cdp)
    P = tf(8192, med[P_LABEL])
    print("## Decision rules (plan section 5.2, applied mechanically at S = 8192)\n")
    r0 = two_d[c2d_lab] <= med[P_LABEL] / 1.03 and max(g[c2d_lab]) < min(g[P_LABEL])
    print(
        f"- R0 (2D lever win): C2D = {C2D:.1f} TF/s (`{c2d_lab}`) vs P = {P:.1f}: "
        f"{'YES' if r0 else 'no'} (median ratio {C2D / P:.2f}, C2D max ms {max(g[c2d_lab]):.3f} < P min ms "
        f"{min(g[P_LABEL]):.3f})."
    )
    best_dense = max(CDc, CDp)
    vehicle = (
        "dense"
        if best_dense >= 1.25 * C2D
        else ("2D" if C2D >= best_dense else "tie, both")
    )
    print(
        f"- R1 (vehicle): CDc = {CDc:.1f} (`{cdc_lab}`), CDp = {CDp:.1f} (paged dense grid), "
        f"1.25 x C2D = {1.25 * C2D:.1f} -> vehicle = {vehicle}."
    )
    best = max(C2D, CDc, CDp)
    r2 = best < 0.90 * F
    print(
        f"- R2 (structural gap survives Step 0): best = {best:.1f} vs 0.90 x F = {0.9 * F:.1f} "
        f"(F = FlyDSL 0.3.0 measured in the same process, {F:.1f}; FlyDSL 0.4.2 in a separate process "
        f"on the same node: {F42:.1f}) -> {'YES' if r2 else 'NO'}."
    )
    print(
        f"- R3 (measure the prototype): {'yes' if r2 and vehicle != '2D' else 'skip: no structural gap survives Step 0 at the pinned point'}."
    )


if __name__ == "__main__":
    main()
