#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Multi-shape, multi-variant paired timing over `jitkc-tools run` (the planned `jitkc-tools sweep`, smallest form).

  jitkc_sweep.py SPEC.json [--build DIR] [--out FILE.jsonl] [--only SHAPE,...] [--variants V,...] [--repeat N]
               [--baseline DESC] [--descriptor DESC]
               [--extra 'jitkc-tools run args']

SPEC:
  {"descriptor": "<candidate .jitkcd.json>",          # the tree under test
   "baseline":   "<baseline .jitkcd.json>",           # optional: another tree's copy (default: the candidate's)
   "target": "gfx950",
   "base_knobs": {...},                             # knobs every baseline compile gets (beside the shape's)
   "shapes":   [{"name": "...", "problem": {...op roles...}, "knobs": {...}, "base_knobs": {...},
                 "cand_knobs": {...}}],                # cand_knobs: the candidates' own per-shape knobs
   "variants": {"name": {"knobs": {...}}}}          # knob overrides on top of the shape's knobs

For each shape the baseline object is compiled once (`jitkc compile` of the baseline descriptor with the shape's
knobs, then its base_knobs) and every variant runs as
`jitkc-tools run <candidate> --check artifact:<baseline> --time`: the same seeded inputs, a differential check against
the baseline object, and candidate/baseline launches interleaved in one process (paired rounds). --repeat runs
each pair N times in separate processes, so the spread covers process-to-process clock state too.

One JSON line per (shape, variant, repeat): the paired speedup (baseline time / candidate time, median of the
rounds' ratios), both medians, the round spread, the differential max error and the candidate's resources, and
the effective TFLOP/s from the visible (query, key) pairs (causal and window masks counted, unlike the
operation's dense flops formula).
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jitkc_ctypes  # noqa: E402


def visible_pairs(p):
    """Visible (query, key) pairs per (batch, head) under the sdpa_fwd mask rules."""
    sq, sk = p["seqlen_q"], p["seqlen_kv"]
    if not p.get("causal"):
        return sq * sk
    off = sk - sq if p.get("bottom_right") else 0
    wl, wr = p.get("window_left", -1), p.get("window_right", 0)
    tot = 0
    for i in range(sq):
        d = i + off
        hi = sk - 1 if wr < 0 else min(sk - 1, d + wr)
        lo = 0 if wl < 0 else max(0, d - wl)
        tot += max(0, hi - lo + 1)
    return tot


def eff_flops(p):
    dqk = p["head_dim_qk"]
    dv = p.get("head_dim_v", dqk)
    return 2.0 * p["batch"] * p["heads_q"] * visible_pairs(p) * (dqk + dv)


def compile_base(build, desc, target, knobs, prefix):
    if os.path.exists(prefix + ".co") and os.path.exists(prefix + ".json"):
        return None
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    r = subprocess.run(
        [
            jitkc_ctypes.jitkc_path(build),
            "compile",
            desc,
            "--target",
            target,
            "--knobs",
            json.dumps(knobs),
            "-o",
            prefix,
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return r.stdout[-2000:] + r.stderr[-2000:]
    return None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("spec")
    ap.add_argument("--build", default=os.environ.get("JITKC_BUILD"))
    ap.add_argument("--out", default="-")
    ap.add_argument("--only", default="")
    ap.add_argument("--variants", default="")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument(
        "--artifacts",
        default=None,
        help="directory for baseline objects (default: beside --out)",
    )
    ap.add_argument(
        "--baseline", default=None, help="baseline descriptor (overrides the spec's)"
    )
    ap.add_argument(
        "--descriptor",
        default=None,
        help="candidate descriptor (overrides the spec's; e.g. another tree's copy for both sides)",
    )
    ap.add_argument(
        "--extra", default="", help="extra `jitkc-tools run` arguments, one string"
    )
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    sdir = os.path.dirname(os.path.abspath(a.spec))

    def rel(pth):
        return pth if os.path.isabs(pth) else os.path.join(sdir, pth)

    cand = a.descriptor or rel(spec["descriptor"])
    base = a.baseline or rel(spec.get("baseline", spec["descriptor"]))
    target = spec.get("target", "gfx950")
    only = set(x for x in a.only.split(",") if x)
    vsel = [x for x in a.variants.split(",") if x] or list(spec["variants"])
    art = a.artifacts or os.path.join(
        os.path.dirname(os.path.abspath(a.out if a.out != "-" else a.spec)),
        "base_objects",
    )
    out = sys.stdout if a.out == "-" else open(a.out, "a", newline="\n")
    for sh in spec["shapes"]:
        if only and sh["name"] not in only:
            continue
        bk = dict(sh.get("knobs", {}), **spec.get("base_knobs", {}))
        bk.update(sh.get("base_knobs", {}))
        prefix = os.path.join(art, sh["name"])
        err = compile_base(a.build, base, target, bk, prefix)
        if err:
            out.write(
                json.dumps(
                    {"shape": sh["name"], "error": "baseline compile", "detail": err}
                )
                + "\n"
            )
            out.flush()
            continue
        fl = eff_flops(sh["problem"])
        for vn in vsel:
            vk = dict(sh.get("knobs", {}), **sh.get("cand_knobs", {}))
            vk.update(spec["variants"][vn].get("knobs", {}))
            for rep in range(a.repeat):
                cmd = [
                    sys.executable,
                    os.path.join(HERE, "jitkc-tools"),
                    "run",
                    cand,
                    "--target",
                    target,
                    "--build",
                    a.build,
                    "--knobs",
                    json.dumps(vk),
                    "--problem",
                    json.dumps(sh["problem"]),
                    "--check",
                    "artifact:" + prefix,
                    "--time",
                    "--max-bytes",
                    str(16 << 30),
                ] + a.extra.split()
                r = subprocess.run(cmd, capture_output=True, text=True)
                rec = {
                    "shape": sh["name"],
                    "variant": vn,
                    "rep": rep,
                    "knobs": vk,
                    "base_knobs": bk,
                }
                try:
                    j = json.loads(r.stdout.strip().splitlines()[-1])
                except Exception:
                    rec.update(
                        error="no record", rc=r.returncode, stderr=r.stderr[-1500:]
                    )
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                    continue
                if j.get("error"):
                    rec.update(error=j["error"], rc=r.returncode)
                t = j.get("time") or {}
                if t:
                    c, b = t["candidate"], t["reference"]
                    rec.update(
                        speedup=t.get("speedup_vs_reference"),
                        cand_us=c["median_us"],
                        base_us=b["median_us"],
                        cand_rounds=c["rounds_us"],
                        base_rounds=b["rounds_us"],
                        cand_tflops=round(fl / (c["median_us"] * 1e6), 1),
                        base_tflops=round(fl / (b["median_us"] * 1e6), 1),
                    )
                chk = (j.get("check") or {}).get("outputs") or {}
                rec["check"] = {
                    k: {
                        "max_err": v.get("max_err"),
                        "ok": v.get("ok"),
                        "nonfinite": v.get("nonfinite"),
                    }
                    for k, v in chk.items()
                }
                rec["ok"] = j.get("ok")
                rec["resources"] = j.get("resources")
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(
                    "%-28s %-14s rep%d speedup=%s cand=%s base=%s TF=%s ok=%s %s"
                    % (
                        sh["name"],
                        vn,
                        rep,
                        rec.get("speedup"),
                        rec.get("cand_us"),
                        rec.get("base_us"),
                        rec.get("cand_tflops"),
                        rec.get("ok"),
                        rec.get("error", ""),
                    ),
                    file=sys.stderr,
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
