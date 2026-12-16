"""AICK-2733 Step 0, GPU stage: screening, S0-c geometry pass, comparators, interleaved finals.

Every timed arm is numerically gated against an fp32 reference on the same launch's output.
Records are printed as ``RESULT {json}`` lines; the caller tees stdout into step0_raw.log.

  python step0_sweep.py                       # screen at S=8192, S0-c, finals at 8192 and 4096
  python step0_sweep.py --finals-from raw.log # skip screening, rank from an earlier log
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import common as C

HERE = Path(__file__).resolve().parent


def bench_module():
    import os

    rocke = Path(os.environ["ROCKE_ROOT"])
    sys.path.insert(0, str(rocke / "library/benchmarks/gfx950/attention/prefill"))
    import benchmark_prefill2d_live as B  # noqa: E402

    return B


def ua_shape(S):
    import os

    rocke = Path(os.environ["ROCKE_ROOT"])
    sys.path.insert(
        0,
        str(rocke / "platform/dsl_docs/optimization/utilities/tools/stage1_benchmark"),
    )
    sys.path.insert(0, str(HERE))  # staged copy on nodes without the NFS home
    from _ua_shape_utils import UAShape

    return UAShape.from_record(C.shape_record(S), "aick2733", 0)


def run_arm(data, ref, arm, warmup, iters):
    """Time one arm, then gate the output of the last timed launch. Returns a record."""
    import torch

    S = data["S"]
    rec = {"S": S, "label": arm["label"], "kind": arm["kind"]}
    try:
        if arm["kind"] in ("2d", "dense"):
            ts = C.build_ts(S, arm["kind"], arm["spec_id"], arm["knobs"], arm["layout"])
            rec["kernel_name"] = ts.kernel_name()
            fn, out = C.launcher(data, arm["kind"], ts, arm["layout"])
            fn()
            torch.cuda.synchronize()
            ms = C.time_ms(fn, warmup, iters)
            torch.cuda.synchronize()
        elif arm["kind"] == "aotriton":
            B = bench_module()
            out, ms = B._run_aoTriton_live(
                ua_shape(S), data, 0, False, warmup=warmup, iters=iters
            )
        elif arm["kind"] == "flydsl":
            B = bench_module()
            ok, why = B._flydsl_supported(ua_shape(S))
            if not ok:
                raise NotImplementedError(why)
            out, ms = B._run_flydsl_live(ua_shape(S), data, warmup=warmup, iters=iters)
        else:
            raise ValueError(arm["kind"])
    except Exception as e:  # noqa: BLE001
        return {
            **rec,
            "ok": False,
            "error": f"{type(e).__name__}: {e}"[:600],
            "tb": traceback.format_exc()[-1500:],
        }
    ok, mx, rel = C.gate(out, ref)
    return {
        **rec,
        "ok": ok,
        "ms": ms,
        "tflops": C.tflops(S, ms),
        "max_abs": mx,
        "rel_l2": rel,
    }


def arm_of(row):
    return {k: row[k] for k in ("label", "kind", "spec_id", "knobs", "layout")}


def s0c(top_knobsets, screened_names):
    out = []
    wpes = (None, 1, 2, 3, 4)
    tiles = ("t1xb", "t2xb", "t4xb")
    for kn in top_knobsets:
        for t in tiles:
            for w in wpes:
                k2 = C._without(kn, "waves_per_eu")
                if w is not None:
                    k2["waves_per_eu"] = w
                out.append(
                    ("2d", f"gfx950_u2d_transposed32_nw4_mw32_{t}_llvm", k2, "auto")
                )
        out.append(("2d", "gfx950_u2d_transposed32_nw2_mw32_t2xb_llvm", kn, "auto"))
    rows = []
    for kind, sid, kn, layout in out:
        try:
            ts = C.build_ts(8192, kind, sid, kn, layout)
        except Exception:  # noqa: BLE001
            continue
        ident = C.identity(ts, layout)
        if ident in screened_names:
            continue
        screened_names.add(ident)
        rows.append(
            {
                "stage": "S0-c",
                "label": C.label(kind, sid, kn, layout),
                "kind": kind,
                "spec_id": sid,
                "knobs": kn,
                "layout": layout,
                "status": "ok",
            }
        )
    return rows


def finals(arms, S, rounds, t_end):
    import gc

    import torch

    data = C.make_data(S)
    ref = C.reference(data)
    C.emit({"stage": "ref_done", "S": S})
    k = len(arms)
    for r in range(rounds):
        if time.time() > t_end:
            C.emit({"stage": f"finals{S}", "truncated_at_round": r})
            break
        order = [arms[(r + i) % k] for i in range(k)]
        for arm in order:
            rec = run_arm(data, ref, arm, 10, 50)
            C.emit({"stage": f"finals{S}", "round": r, **rec})
    del data, ref
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finals-from", type=Path)
    ap.add_argument("--screen-minutes", type=float, default=30)
    ap.add_argument("--finals-minutes", type=float, default=20)
    ap.add_argument("--no-4096", action="store_true")
    ap.add_argument(
        "--keep", default="", help="'|'-separated label substrings: finals arms to keep"
    )
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument(
        "--smoke",
        type=int,
        default=0,
        help="run 2D P, dense, paged dense, AOTriton, FlyDSL once at this S",
    )
    a = ap.parse_args()
    import torch

    C.emit(
        {
            "stage": "env",
            "compiler": C.compiler_info(),
            "device": torch.cuda.get_device_name(0),
            "cu": torch.cuda.get_device_properties(0).multi_processor_count,
        }
    )
    assert (
        C.spec_2d(8192, C.P_ID, C.P).kernel_name() == C.prod_2d(8192).kernel_name()
    ), "E2 broken"
    if a.smoke:
        data = C.make_data(a.smoke)
        ref = C.reference(data)
        for arm in (
            {
                "label": "P",
                "kind": "2d",
                "spec_id": C.P_ID,
                "knobs": C.P,
                "layout": "auto",
            },
            {
                "label": "persist",
                "kind": "dense",
                "spec_id": "gfx950_dense_persist",
                "knobs": {},
                "layout": "dense",
            },
            {
                "label": "grid/paged",
                "kind": "dense",
                "spec_id": "gfx950_dense_grid",
                "knobs": {},
                "layout": "paged",
            },
            {
                "label": "AOTriton",
                "kind": "aotriton",
                "spec_id": "",
                "knobs": {},
                "layout": "",
            },
            {
                "label": "FlyDSL",
                "kind": "flydsl",
                "spec_id": "",
                "knobs": {},
                "layout": "",
            },
        ):
            C.emit({"stage": "smoke", **run_arm(data, ref, arm, 2, 5)})
        return

    if a.finals_from:
        screened = [
            json.loads(l[7:])
            for l in a.finals_from.read_text().splitlines()
            if l.startswith("RESULT ")
        ]
        screened = [r for r in screened if r.get("stage") in ("screen", "S0-c")]
    else:
        data = C.make_data(8192)
        ref = C.reference(data)
        C.emit({"stage": "ref_done", "S": 8192})
        t_end = time.time() + a.screen_minutes * 60
        rows = [r for r in C.all_variants(8192) if r["status"] == "ok"]
        names = {r["ident"] for r in rows}
        screened = []
        for row in rows:
            if time.time() > t_end:
                C.emit({"stage": "screen", "truncated": row["label"]})
                break
            rec = {
                "stage": "screen",
                "src": row["stage"],
                **arm_of(row),
                **run_arm(data, ref, arm_of(row), 3, 10),
            }
            C.emit(rec)
            screened.append(rec)
        ok2d = sorted(
            (r for r in screened if r["kind"] == "2d" and r["ok"]),
            key=lambda r: r["ms"],
        )
        top = []
        for r in ok2d:
            if r["spec_id"] == C.P_ID and r["knobs"] not in top:
                top.append(r["knobs"])
            if len(top) == 3:
                break
        for row in s0c(top, names):
            if time.time() > t_end + 600:
                C.emit({"stage": "S0-c", "truncated": row["label"]})
                break
            rec = {
                "stage": "S0-c",
                "src": "S0-c",
                **arm_of(row),
                **run_arm(data, ref, arm_of(row), 3, 10),
            }
            C.emit(rec)
            screened.append(rec)
        del data, ref
        torch.cuda.empty_cache()

    ok = [r for r in screened if r.get("ok")]
    C.emit(
        {
            "stage": "screen_failed",
            "labels": [r["label"] for r in screened if not r.get("ok")],
        }
    )
    ok2d = sorted((r for r in ok if r["kind"] == "2d"), key=lambda r: r["ms"])
    okd = sorted((r for r in ok if r["kind"] == "dense"), key=lambda r: r["ms"])
    p_label = C.label("2d", C.P_ID, C.P, "auto")
    arms, seen = [], set()

    def add(r):
        if r["label"] not in seen:
            seen.add(r["label"])
            arms.append(arm_of(r))

    for r in ok2d:
        if r["label"] == p_label:
            add(r)
    for r in ok2d[:6]:
        add(r)
    d256 = C.d256_knobs()
    for r in ok2d:
        if r["spec_id"] == C.P_ID and r["knobs"] == d256:
            add(r)  # D256 constellation row (informational)
    for r in okd[:3]:
        add(r)
    for r in okd:
        if (
            r["label"].startswith("dense_persist_widedma:default")
            or "/paged" in r["label"]
        ):
            add(r)
    arms += [
        {
            "label": "AOTriton",
            "kind": "aotriton",
            "spec_id": "",
            "knobs": {},
            "layout": "",
        },
        {"label": "FlyDSL", "kind": "flydsl", "spec_id": "", "knobs": {}, "layout": ""},
    ]
    if a.keep:
        arms = [x for x in arms if any(k in x["label"] for k in a.keep.split("|"))]
    C.emit({"stage": "finalists", "arms": [x["label"] for x in arms]})
    finals(arms, 8192, a.rounds, time.time() + a.finals_minutes * 60)
    if not a.no_4096:
        finals(
            arms, 4096, max(3, a.rounds - 2), time.time() + a.finals_minutes * 60 / 2
        )


if __name__ == "__main__":
    main()
