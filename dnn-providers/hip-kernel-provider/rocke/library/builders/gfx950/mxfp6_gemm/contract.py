# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Runtime-contract acceptance tool for the MXFP6 tile library (notes/runtime-contract.md): the correctness matrix
of one runtime code object and the 1 % speed gate against today's specialized kernels, as ``libbench`` manifests run
on the fast measurement path (``fastpath.py``), plus the acceptance report.

Correctness matrix (``matrix``), one config (tile x family x the runtime spec), both formats by default, verify only
(integer set bit-exact, Gaussian set within the scaled-MFMA tolerance, every launch deterministic, A-vs-A twin
bitwise):

* ``k``     -- every K that is a multiple of 32 from 32 up to ``k_small_max`` (every residue mod 128 U, tails 32 / 64
  / 96 included) and large K (``k_large``, each with tails 0 / 32 / 64 / 96);
* ``mn``    -- M / N edges: 1, 15, 16, 17, tile - 1, tile, tile + 1 and a multi-tile edge (am: M % 16 != 0 included);
* ``batch`` -- batch > 1 with distinct data per entry (n_src = 3) and a many-entries / few-tokens case;
* ``epi``   -- every epilogue mode: alpha (power of two, negative, general), beta with a separate C and with C = D
  (alias), bias bf16 / f32, each activation, combinations; against the float64 reference with hipBLASLt's order
  ``D = act(alpha A B^T + beta C + bias)`` (bias over N), bit-exact on the integer set where every fp32 step is
  exact (``fastpath.epi_exact``);
* ``sk``    -- runtime stream-K splits 1..s on a few-tiles / long-K problem (and with K tails / edges).

Problems the kernel refuses at plan time (``runtime_problem_ok`` / ``validate_spec``) are contract gaps, listed in
the report. Must-fail mutants (``--mutants``: the kernel's mutant names for the new paths, plus the library's
standard set) must fail on at least one case of the matrix (``mutants_any``).

Speed gate (``gate``): the runtime config timed against the specialized kernel (``against``: spec base ``dispatch`` =
what the library ships per problem today) in the same process, interleaved with the twin (fast path, adaptive
CI-stopped batches), on the S / G / record / decode problems, both formats. Pass: runtime / specialized >= 1 -
``threshold`` (median, paired by round) with the twin gate met.

Usage (local, CPU only)::

    python -m builders.gfx950.mxfp6_gemm.contract matrix --tile 256x256x256 --family ak \
        --spec '{"rt_tail": "loop"}' --mutants rt_wrongcount,rt_skiptail --out m.json
    python -m builders.gfx950.mxfp6_gemm.contract gate --tile 256x256x256 --family ak --spec '{...}' --out g.json
    python -m builders.gfx950.mxfp6_gemm.contract report --run <run dir> [--md report.md]

then ``tiles/jobs/contract_run.sh <runname> <manifest.json>`` (stage, one short 1-GPU job, report).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Sequence

#: activations of the contract (fastpath reference names) and their default arguments (act_arg0, act_arg1)
ACTIVATIONS = {"relu": (0.0, 0.0), "gelu": (0.0, 0.0), "silu": (0.0, 0.0), "sigmoid": (0.0, 0.0), "tanh": (0.0, 0.0),
               "clamp": (-2.0, 3.0), "leakyrelu": (0.5, 0.0), "clippedrelu": (3.0, 0.0), "abs": (0.0, 0.0)}
#: the MXFP4 kernels' set (hipBLASLt's hipblaslt_all forward list: none + these five; clamp = max(a0, min(y, a1)));
#: tanh / leakyrelu / clippedrelu / abs are Tensile-only (--acts all adds them)
DEFAULT_ACTS = ("relu", "gelu", "sigmoid", "silu", "clamp")
#: the kernel's new-path must-fail mutants (runtime K tail, runtime epilogue): the matrix default
DEFAULT_MUTANTS = ("rt_rem", "rt_skiptail", "rt_noloop", "epi_nobeta", "epi_bias1", "epi_actswap")


def _tile(t: str):
    mt0, mt1, du = (int(x) for x in t.split("x"))
    return mt0, mt1, du


def _p(set_: str, b: int, m: int, n: int, k: int, **extra) -> dict:
    d = {"set": set_, "batch": b, "m": m, "n": n, "k": k, "rotate": 1}
    d.update({k_: v for k_, v in extra.items() if v})
    return d


def epi_modes(acts: Sequence[str]) -> List[dict]:
    """The epilogue cases: (label, epi dict)."""
    out = [
        ("alpha_p2", {"alpha": 0.5}), ("alpha_neg", {"alpha": -2.0}), ("alpha_gen", {"alpha": 0.3}),
        ("beta1_sep", {"beta": 1.0, "c": "sep"}), ("betaneg2_sep", {"beta": -2.0, "c": "sep"}),
        ("betahalf_sep", {"beta": 0.5, "c": "sep"}),
        ("beta1_alias", {"beta": 1.0, "c": "alias"}), ("beta075_alias", {"beta": 0.75, "c": "alias"}),
        ("bias_bf16", {"bias": True, "bias_type": "bf16"}), ("bias_f32", {"bias": True, "bias_type": "f32"}),
        ("bias_m_f32", {"bias": True, "bias_type": "f32", "bias_dim": "m"}),
    ]
    for a in acts:
        a0, a1 = ACTIVATIONS[a]
        out.append((f"act_{a}", {"act": a, "act_arg0": a0, "act_arg1": a1}))
        # alpha 2^-5 brings y to O(1), where the activations differ (gelu vs silu: |y| ~ 1)
        out.append((f"act_{a}_unit", {"act": a, "act_arg0": a0, "act_arg1": a1, "alpha": 2.0 ** -5}))
    out += [
        ("all_exact", {"alpha": 2.0, "beta": 1.0, "c": "alias", "bias": True, "bias_type": "f32", "act": "relu"}),
        ("all_gelu", {"alpha": 0.5, "beta": 0.75, "c": "sep", "bias": True, "bias_type": "bf16", "act": "gelu",
                      "act_arg0": 0.0, "act_arg1": 0.0}),
    ]
    return [{"label": lb, **e} for lb, e in out]


def matrix_problems(tile: str, family: str, kquant: int = 1, k_small_max: Optional[int] = None,
                    k_large: Sequence[int] = (16384, 65536), splits: int = 0, acts: Sequence[str] = DEFAULT_ACTS,
                    axes: Sequence[str] = ("k", "mn", "batch", "epi", "sk")) -> List[dict]:
    """The explicit problems (libbench ``problems`` entries; the set name is the case label) of the matrix."""
    mt0, mt1, du = _tile(tile)
    U = max(1, int(kquant))
    out: List[dict] = []
    # the K / batch / epi / sk axes use edges every object must take (M a multiple of 16: the am family's
    # M-contiguous A needs it unless it masks M % 16; N odd) so each axis tests its own feature; the mn axis has the
    # hard edges (M, N < tile, M % 16 != 0)
    m_e, n_e = 2 * mt0 + 16, 2 * mt1 + 9
    if "k" in axes:
        kmax = k_small_max or 128 * (2 * U + 3)
        for k in range(32, kmax + 1, 32):
            out.append(_p(f"k{k}", 1, mt0 + 16, 2 * mt1, k))
        for kl in k_large:
            for t in (0, 32, 64, 96):
                out.append(_p(f"kL{kl + t}", 1, mt0 + 16, mt1 + 3, kl + t))
    if "mn" in axes:
        k = 2048 + 96
        ms = sorted({1, 15, 16, 17, mt0 - 1, mt0, mt0 + 1, 3 * mt0 + 37} - {0})
        ns = sorted({1, 15, 16, 17, mt1 - 1, mt1, mt1 + 1, 3 * mt1 + 29} - {0})
        if family == "am":  # M-contiguous A: M % 16 != 0 everywhere in the masked last tile
            ms = sorted(set(ms) | {mt0 + 7, 2 * mt0 + 3, 33})
        for m in ms:
            out.append(_p(f"m{m}", 1, m, n_e, k))
        for n in ns:
            out.append(_p(f"n{n}", 1, m_e, n, k))
    if "batch" in axes:
        out += [_p("b3", 3, mt0 + 16, mt1 + 3, 1024 + 32), _p("b5", 5, 2 * mt0, mt1, 2048),
                _p("b64m16", 64, 16, 2 * mt1 + 5, 1024 + 64), _p("b64m7", 64, 7, 2 * mt1 + 5, 1024 + 64)]
    if "epi" in axes:
        for e in epi_modes(acts):
            lb = e.pop("label")
            out.append(_p(f"epi_{lb}", 2, m_e, n_e, 2048 + 64, epi=e))
    if "sk" in axes and splits > 0:
        for s in range(1, splits + 1):
            out.append(_p(f"sk{s}", 1, 2 * mt0, 3 * mt1, 8192 + 96, sk={"split": s}))
            out.append(_p(f"sk{s}_edge", 2, mt0 + 16, 2 * mt1 + 9, 4096 + 32, sk={"split": s}))
    return out


def _kquant(tile: str, family: str, fmt: str, spec: dict, base: str) -> int:
    """K tiles per runtime-K step of the config (``rt_kquant``), 1 when the kernel has no such notion."""
    try:
        from builders.gfx950.mxfp6_gemm import libbench as LB
        from builders.gfx950.mxfp6_gemm import libtiles as T

        g = LB._kmod()
        if not hasattr(g, "rt_kquant"):
            return 1
        t = T.Tile.parse(tile)
        p = T.Problem("X", t.name, 1, t.tile_m, t.tile_n, 8192)
        from dataclasses import replace

        over = LB.cell_spec(t, family, fmt, p, spec, base)
        return int(g.rt_kquant(replace(g.Mxfp6GemmSpec(), **over)))
    except Exception:  # noqa: BLE001 -- the K sweep then covers every residue mod 128 (U = 1) up to its default max
        return 1


def matrix_manifest(a) -> dict:
    spec = json.loads(a.spec or "{}")
    fmts = a.formats.split(",")
    U = a.kquant or _kquant(a.tile, a.family, fmts[0], spec, a.base)
    acts = tuple(ACTIVATIONS) if a.acts == "all" else tuple(x for x in a.acts.split(",") if x)
    probs = matrix_problems(a.tile, a.family, U, a.k_small_max, tuple(int(x) for x in a.k_large.split(",") if x),
                            a.splits, acts, tuple(a.axes.split(",")))
    cfg = {"id": a.id or f"t{a.tile}_{a.family}~rt", "tile": a.tile, "family": a.family, "spec": spec, "base": a.base,
           "problems": probs}
    if a.levers:
        cfg["levers"] = a.levers
    if a.via:
        cfg["via"] = a.via
    return {"name": a.name or f"contract-matrix {cfg['id']}", "formats": fmts, "configs": [cfg],
            "verify_dists": a.dists.split(","), "time_dists": [], "mutants": True, "mutants_any": True,
            "extra_mutants": [x for x in (a.mutants or "").split(",") if x], "twin": True, "ceiling_probe": False,
            "n_src": 3, "fast": True, "contract": {"kind": "matrix", "kquant": U, "acts": list(acts),
                                                    "splits": a.splits}}


def matrix_all(a) -> int:
    """Group manifests covering every runtime object of the library: library.configs() x families x formats, regime S
    plus regime G wherever ``runtime_spec(..., regime="G")`` differs from S (for either format). Configs are dealt
    round-robin into ``groups`` manifests (one short 1-GPU job each: tiles/contract/run_all.sh)."""
    from dataclasses import asdict

    from kernels.gfx950.mxfp6_gemm import library as LBK

    fmts = a.formats.split(",")
    acts = tuple(ACTIVATIONS) if a.acts == "all" else tuple(x for x in a.acts.split(",") if x)
    spec0 = json.loads(a.spec or "{}")
    cfgs, skipped = [], []
    for (mt0, mt1, du) in LBK.configs():
        tile = f"{mt0}x{mt1}x{du}"
        for fam in LBK.FAMILIES:
            if hasattr(LBK, "runtime_objects") and all(
                    dict(LBK.runtime_objects(mt0, mt1, du, fam, f, "S")).keys() == {"specialized"} for f in fmts):
                # RUNTIME_EXCLUDE: no runtime object (it spills at every knob): this config ships its specialized
                # kernels -- reported as fallback-to-specialized, not tested by the runtime matrix
                skipped.append({"tile": tile, "family": fam, "why": "fallback-to-specialized (RUNTIME_EXCLUDE)"})
                continue
            regimes = ["S"]
            try:
                if "G" in a.regimes.split(","):
                    for f in fmts:
                        s_ = asdict(LBK.runtime_spec(mt0, mt1, du, fam, f, **spec0))
                        g_ = asdict(LBK.runtime_spec(mt0, mt1, du, fam, f, regime="G", **spec0))
                        if s_ != g_:
                            regimes.append("G")
                            break
            except ValueError as e:
                skipped.append({"tile": tile, "family": fam, "why": str(e)[:300]})
                continue
            plain = [dict(LBK.runtime_objects(mt0, mt1, du, fam, f, "G")).get("plain") for f in fmts]                 if hasattr(LBK, "runtime_objects") else []
            plain = [x for x in plain if x is not None]
            if plain:
                # G-plain objects serve only epi == 0 with M >= tile_m and N >= tile_n of the plain object
                # (runtime_select falls back to the general object otherwise): the matrix is scoped to that domain
                tm, tn = max(x.tile_m for x in plain), max(x.tile_n for x in plain)
                pp = [q for q in matrix_problems(tile, fam, 1, a.k_small_max,
                                                 tuple(int(x) for x in a.k_large.split(",") if x), 0, acts,
                                                 tuple(x for x in a.axes.split(",") if x not in ("epi", "sk")))
                      if q["m"] >= tm and q["n"] >= tn]
                pp += [_p(f"k{k}", 1, tm + 16 if tm + 16 >= tm else tm, tn + 9, k) for k in (2048 + 32, 4096 + 96)]
                cfgs.append({"id": f"t{tile}_{fam}~plainG", "tile": tile, "family": fam, "base": "runtime_plain",
                             "spec": {"regime": "G"}, "problems": pp})
            for r in regimes:
                try:
                    from kernels.gfx950.mxfp6_gemm import gemm as G_

                    U = int(G_.rt_kquant(LBK.runtime_spec(mt0, mt1, du, fam, fmts[0], regime=r, **spec0)))
                except Exception:  # noqa: BLE001
                    U = 1
                cfgs.append({"id": f"t{tile}_{fam}~rt{r}", "tile": tile, "family": fam, "base": "runtime",
                             "spec": {**spec0, "regime": r},
                             "problems": matrix_problems(tile, fam, U, a.k_small_max,
                                                         tuple(int(x) for x in a.k_large.split(",") if x), a.splits,
                                                         acts, tuple(a.axes.split(",")))})
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = max(1, a.groups)
    for gi in range(n):
        part = cfgs[gi::n]
        if not part:
            continue
        man = {"name": f"contract-matrix-all g{gi}", "formats": fmts, "configs": part,
               "verify_dists": a.dists.split(","), "time_dists": [], "mutants": True, "mutants_any": True,
               "extra_mutants": [x for x in (a.mutants or "").split(",") if x], "twin": True, "ceiling_probe": False,
               "n_src": 3, "fast": True, "mutant_quota": a.mutant_quota,
               "contract": {"kind": "matrix", "acts": list(acts), "splits": a.splits, "group": gi, "groups": n}}
        (out / f"g{gi}.json").write_text(json.dumps(man, indent=1))
    (out / "skipped.json").write_text(json.dumps(skipped, indent=1))
    ncell = sum(len(c["problems"]) for c in cfgs) * len(fmts)
    print(f"matrix-all: {len(cfgs)} configs ({sum(1 for c in cfgs if c['id'].endswith('~rtG'))} regime G) x "
          f"{len(fmts)} formats = {ncell} cells in {n} groups -> {out}; skipped {len(skipped)}")
    return 0


#: the gate's extra problem sets: the record shape and decode shapes (S / G come from libtiles per tile)
RECORD = [{"set": "record", "batch": 1, "m": 4096, "n": 4096, "k": 65536}]
DECODE = [{"set": "decode", "batch": 1, "m": 64, "n": 7168, "k": 4096},
          {"set": "decode", "batch": 1, "m": 128, "n": 12096, "k": 5120},
          {"set": "decode", "batch": 1, "m": 16, "n": 4096, "k": 7168}]


def gate_problems(tile: str, sets: Sequence[str]) -> List[dict]:
    from builders.gfx950.mxfp6_gemm import libtiles as T

    t = T.Tile.parse(tile)
    out = []
    for p in T.problems(t):
        if p.set in sets:
            out.append({"set": p.set, "batch": p.batch, "m": p.m, "n": p.n, "k": p.k, "rotate": p.rotate})
    if "record" in sets:
        out += [dict(x) for x in RECORD]
    if "decode" in sets:
        out += [dict(x) for x in DECODE]
    for x in out:
        if "rotate" not in x:
            in_b = x["batch"] * (x["m"] + x["n"]) * x["k"] * 0.78125
            x["rotate"] = max(1, -(-2 * T.MALL_BYTES // int(in_b)))
    return out


def gate_all(a) -> int:
    """Group manifests of the speed gate over every runtime object: regime S on S / record / decode (and G when the G
    object equals S), regime G on G where it differs; against the specialized kernel (``--against``)."""
    from dataclasses import asdict

    from kernels.gfx950.mxfp6_gemm import library as LBK

    fmts = a.formats.split(",")
    spec0 = json.loads(a.spec or "{}")
    against = json.loads(a.against)
    sets = a.sets.split(",")
    cfgs = []
    for (mt0, mt1, du) in LBK.configs():
        tile = f"{mt0}x{mt1}x{du}"
        for fam in LBK.FAMILIES:
            try:
                g_differs = any(asdict(LBK.runtime_spec(mt0, mt1, du, fam, f, **spec0))
                                != asdict(LBK.runtime_spec(mt0, mt1, du, fam, f, regime="G", **spec0)) for f in fmts)
            except ValueError:
                continue
            s_sets = [x for x in sets if x != "G" or not g_differs]
            plan = [("S", s_sets)] + ([("G", ["G"])] if g_differs and "G" in sets else [])
            if "G" in sets and hasattr(LBK, "runtime_objects") and any(
                    dict(LBK.runtime_objects(mt0, mt1, du, fam, f, "G")).get("plain") is not None for f in fmts):
                plan = plan + [("plainG", ["G"])]
            for r, ss in plan:
                if r == "plainG":
                    cfgs.append({"id": f"t{tile}_{fam}~plainG", "tile": tile, "family": fam, "base": "runtime_plain",
                                 "spec": {"regime": "G"}, "problems": gate_problems(tile, ss), "against": against})
                    continue
                if ss:
                    cfgs.append({"id": f"t{tile}_{fam}~rt{r}", "tile": tile, "family": fam, "base": "runtime",
                                 "spec": {**spec0, "regime": r}, "problems": gate_problems(tile, ss),
                                 "against": against})
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = max(1, a.groups)
    for gi in range(n):
        part = cfgs[gi::n]
        if part:
            man = {"name": f"contract-gate-all g{gi}", "formats": fmts, "configs": part, "verify_dists": ["int"],
                   "time_dists": ["gauss"], "mutants": False, "twin": True, "ceiling_probe": False, "n_src": 3,
                   "fast": True, "fast_budget_ms": a.budget_ms, "cold_rounds": 3,
                   "contract": {"kind": "gate", "threshold": a.threshold, "group": gi, "groups": n}}
            (out / f"g{gi}.json").write_text(json.dumps(man, indent=1))
    print(f"gate-all: {len(cfgs)} configs x {len(fmts)} formats = "
          f"{sum(len(c['problems']) for c in cfgs) * len(fmts)} cells in {n} groups -> {out}")
    return 0


def gate_manifest(a) -> dict:
    spec = json.loads(a.spec or "{}")
    against = json.loads(a.against or '{"base": "dispatch"}')
    cfg = {"id": a.id or f"t{a.tile}_{a.family}~rt", "tile": a.tile, "family": a.family, "spec": spec, "base": a.base,
           "problems": gate_problems(a.tile, a.sets.split(",")), "against": against}
    if a.levers:
        cfg["levers"] = a.levers
    return {"name": a.name or f"contract-gate {cfg['id']}", "formats": a.formats.split(","), "configs": [cfg],
            "verify_dists": ["int"], "time_dists": ["gauss"], "mutants": False, "twin": True, "ceiling_probe": False,
            "n_src": 3, "fast": True, "fast_budget_ms": a.budget_ms, "cold_rounds": 3,
            "contract": {"kind": "gate", "threshold": a.threshold}}


# ------------------------------------------------------------------ report


def _axis(set_: str) -> str:
    for pre, ax in (("kL", "k"), ("k", "k"), ("m", "mn"), ("n", "mn"), ("b", "batch"), ("epi_", "epi"), ("sk", "sk")):
        if set_.startswith(pre):
            return ax
    return set_


def report(run: Path) -> dict:
    """Acceptance report of a contract run (matrix or gate): per axis / case verdicts, refused cases (contract
    gaps), errors, per-mutant verdicts (must fail on >= 1 case), gate ratios."""
    pl = json.loads((run / "plan.json").read_text())
    man = pl["manifest"]
    kind = (man.get("contract") or {}).get("kind") or ("gate" if man.get("time_dists") else "matrix")
    from builders.gfx950.mxfp6_gemm.libbench import Ledger, _sha

    st = Ledger.state(run)
    errs = {}
    for e in Ledger.events(run):
        if e.get("status") in ("error", "build_missing") and str(e.get("item", "")).startswith("cell:"):
            errs[e["item"][5:]] = e.get("error") or e.get("status")
    cases, mut = [], defaultdict(lambda: {"failed_on": 0, "passed_on": 0, "n/a": 0})
    omut = defaultdict(lambda: {"failed_on": 0, "passed_on": 0, "n/a": 0})
    builds = pl.get("builds", {})
    failed_builds = {b for b, v in builds.items() if st.get(f"build:{b}") in ("failed", "error")}
    spills = {}  # contract: spill-free (the candidate objects)
    for e in Ledger.events(run):
        it = str(e.get("item", ""))
        if e.get("status") == "spills" and it.startswith("build:") and builds.get(it[6:], {}).get("role") == "cand":
            nt = e.get("notes") or {}
            spills[it[6:]] = {"vgpr_spill": nt.get("vgpr_spill_count"), "sgpr_spill": nt.get("sgpr_spill_count"),
                              "vgpr": nt.get("vgpr_count"), "scratch": nt.get("private_segment_fixed_size")}
    for c in pl["cells"]:
        cid = c["id"]
        p = c["problem"]
        rec = {"cell": cid, "fmt": c["fmt"], "case": p["set"], "axis": _axis(p["set"]),
               "shape": f"{p['batch']}x{p['m']}x{p['n']}x{p['k']}", "epi": p.get("epi"), "sk": p.get("sk")}
        f = run / "cells" / f"{_sha(cid)}.json"
        if f.exists():
            r = json.loads(f.read_text())
            v = r.get("verify") or {}
            rec["ok"] = bool(v.get("ok"))
            rec["dists"] = {d: {k: x.get(k) for k in ("pass", "bad", "exact", "worst_err_over_tol", "zero_sign", "deterministic",
                                                       "twin_bitwise")} for d, x in (v.get("dists") or {}).items()}
            for mname, mv in (v.get("mutants") or {}).items():
                key = "n/a" if mv.get("not_applicable") else ("failed_on" if mv.get("failed_as_required")
                                                              else "passed_on")
                mut[mname][key] += 1
                omut[(f"{c['config']}|{c['fmt']}", mname)][key] += 1
            t = r.get("timing") or {}
            if kind == "gate":
                ob = t.get("of_base_warm") or {}
                rec.update(ratio=ob.get("median"), lo=ob.get("lo"), hi=ob.get("hi"),
                           cand_tflops=t.get("cand_warm_tflops"), base_tflops=t.get("base_warm_tflops"),
                           twin_gate=t.get("twin_gate"))
        elif c["build"] in spills and not f.exists():
            rec["ok"], rec["error"] = None, f"not run; candidate spills {spills[c['build']]}"
        elif c["build"] in failed_builds:
            rec["ok"], rec["error"] = False, "build failed"
        elif cid in errs:  # a GPU fault / HANG / error of the cell itself: a failure
            rec["ok"], rec["error"] = False, errs[cid]
            if "HANG" in str(errs[cid]):
                rec["hang"] = True
        else:
            rec["ok"], rec["error"] = None, "not run"
        cases.append(rec)
    refused = [x for x in pl.get("refused", []) if "no plain variant" not in str(x.get("why", ""))]
    out = {"run": str(run), "kind": kind, "cases": cases, "refused": refused, "spills": spills,
           "mutants": {k: {**v, "verdict": "ok" if v["failed_on"] else "NEVER FAILED"} for k, v in mut.items()}}
    by_axis = defaultdict(lambda: {"pass": 0, "fail": 0, "missing": 0, "refused": 0})
    for x in cases:
        by_axis[x["axis"]]["pass" if x["ok"] else ("missing" if x["ok"] is None else "fail")] += 1
    for x in refused:
        cs = str(x.get("cell", "")).split("|")
        by_axis[_axis(cs[2].split(":")[0]) if len(cs) == 3 else "config"]["refused"] += 1
    out["by_axis"] = dict(by_axis)
    # per code object (config x format): the acceptance unit of the contract
    objs = defaultdict(lambda: {"pass": 0, "fail": 0, "missing": 0, "refused": 0, "spills": False,
                                "mutants_never_failed": [], "hang": 0, "fault": 0, "collateral": 0, "cause": []})
    cand_of = {f"{c['config']}|{c['fmt']}": c["build"] for c in pl["cells"]}
    for x in cases:
        o = x["cell"].rsplit("|", 1)[0]
        objs[o]["pass" if x["ok"] else ("missing" if x["ok"] is None else "fail")] += 1
        err = str(x.get("error", ""))
        if "(object " in err:  # skipped after the object's earlier hangs / faults: collateral, not a verdict
            objs[o]["collateral"] += 1
        elif x.get("hang"):
            objs[o]["hang"] += 1
            objs[o]["cause"].append(f"HANG {x['case']}")
        elif "fault" in err.lower():
            objs[o]["fault"] += 1
            objs[o]["cause"].append(f"FAULT {x['case']}")
    for x in refused:
        cs = str(x.get("cell", "")).split("|")
        if len(cs) == 3:
            objs[f"{cs[0]}|{cs[1]}"]["refused"] += 1
    for (o, mname), v in omut.items():
        if not v["failed_on"] and v["passed_on"]:
            objs[o]["mutants_never_failed"].append(mname)
    for o, b in cand_of.items():
        objs[o]["spills"] = b in spills
    for o, v in objs.items():
        v["accepted"] = (not v["fail"] and not v["missing"] and not v["refused"] and not v["spills"]
                         and not v["mutants_never_failed"])
    out["by_object"] = dict(objs)
    if kind == "gate":
        thr = float((man.get("contract") or {}).get("threshold", 0.01))
        g = [x for x in cases if x.get("ratio") is not None]
        loss = [x for x in g if x["ratio"] < 1 - thr or x.get("twin_gate") is False]
        out["gate"] = {"threshold": thr, "n": len(g), "losses": [x["cell"] for x in loss],
                       "pass": bool(g) and not loss and all(x.get("ok") for x in cases)}
    else:
        want = [f"mut_{x}" for x in man.get("extra_mutants") or []]
        na = pl.get("mutants_refused") or {}  # requested mutants the kernel refuses for this object (not applicable)
        out["mutants_not_applicable"] = {f"mut_{k}": v for k, v in na.items() if f"mut_{k}" not in mut}
        out["mutants_missing"] = [x for x in want if x not in mut and x not in out["mutants_not_applicable"]]
        out["accepted"] = (all(x["ok"] for x in cases) and not refused and not out["mutants_missing"] and not spills
                           and all(v["failed_on"] for v in mut.values()))
    return out


def report_md(rep: dict) -> str:
    L = [f"# Runtime contract {rep['kind']}: {rep['run']}", ""]
    for b, v in (rep.get("spills") or {}).items():
        L.append(f"- **candidate object {b} spills** (contract: spill-free): {v}")
    L.append("| axis | pass | fail | missing | refused |")
    L.append("|---|---:|---:|---:|---:|")
    for ax, v in sorted(rep["by_axis"].items()):
        L.append(f"| {ax} | {v['pass']} | {v['fail']} | {v['missing']} | {v['refused']} |")
    if rep.get("by_object") and len(rep["by_object"]) > 1:
        acc = sum(1 for v in rep["by_object"].values() if v["accepted"])
        L += ["", f"Objects accepted: {acc} / {len(rep['by_object'])}", "",
              "| object | pass | fail | HANG | fault | skipped after hang/fault | cause cells | missing | refused | spills | "
              "mutants never failed |", "|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|"]
        for o, v in sorted(rep["by_object"].items()):
            if not v["accepted"]:
                L.append(f"| {o} | {v['pass']} | {v['fail']} | {v.get('hang', 0)} | {v.get('fault', 0)} | "
                         f"{v.get('collateral', 0)} | {', '.join(v.get('cause', [])[:4])} | {v['missing']} | "
                         f"{v['refused']} | {v['spills']} | {','.join(v['mutants_never_failed'])} |")
    if rep["kind"] == "matrix":
        miss = rep.get("mutants_missing") or []
        for k, v in (rep.get("mutants_not_applicable") or {}).items():
            L.append(f"- {k}: not applicable to this object ({v})")
        L += ["", f"Accepted: {rep['accepted']}" + (f" (requested mutants never run: {miss})" if miss else ""), "",
              "| mutant | failed on | passed on | n/a | verdict |",
              "|---|---:|---:|---:|---|"]
        for k, v in sorted(rep["mutants"].items()):
            L.append(f"| {k} | {v['failed_on']} | {v['passed_on']} | {v['n/a']} | {v['verdict']} |")
    else:
        g = rep["gate"]
        L += ["", f"Gate (runtime / specialized >= {1 - g['threshold']:.3f}, twin-gated): pass={g['pass']} "
                  f"({g['n']} cells, {len(g['losses'])} losses)", "",
              "| cell | ratio | CI | twin gate |", "|---|---:|---|---|"]
        for x in rep["cases"]:
            if x.get("ratio") is not None:
                L.append(f"| {x['cell']} | {x['ratio']:.4f} | [{x['lo']:.4f}, {x['hi']:.4f}] | {x.get('twin_gate')} |")
    bad = [x for x in rep["cases"] if not x["ok"]]
    if bad:
        L += ["", "## Failing / missing cases", ""]
        for x in bad[:200]:
            why = x.get("error") or {d: v for d, v in (x.get("dists") or {}).items() if not (v.get("pass")
                                                                                             and v.get("deterministic"))}
            L.append(f"- {x['cell']} ({x['axis']}): {json.dumps(why, default=str)[:300]}")
    if rep["refused"]:
        L += ["", "## Refused at plan time (contract gaps)", ""]
        for x in rep["refused"][:200]:
            L.append(f"- {x.get('cell', x.get('config'))}: {x.get('why')}")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("matrix", "gate"):
        s = sub.add_parser(nm)
        s.add_argument("--tile", required=True)
        s.add_argument("--family", default="ak")
        s.add_argument("--formats", default="e2m3,e3m2")
        s.add_argument("--spec", default='{"epilogue": "runtime"}', help="spec overrides of the runtime config (JSON)")
        s.add_argument("--base", default="runtime",
                       help="libbench spec base of the runtime config (runtime = library.runtime_spec)")
        s.add_argument("--levers", default=None)
        s.add_argument("--id", default=None)
        s.add_argument("--name", default=None)
        s.add_argument("--out", required=True)
    m = sub.choices["matrix"]
    m.add_argument("--axes", default="k,mn,batch,epi,sk")
    m.add_argument("--acts", default=",".join(DEFAULT_ACTS), help="activations (comma list) or 'all'")
    m.add_argument("--splits", type=int, default=0, help="runtime stream-K splits 1..s (0: no sk cases)")
    m.add_argument("--kquant", type=int, default=0, help="K tiles per runtime step U (0: from the kernel)")
    m.add_argument("--k-small-max", type=int, default=0)
    m.add_argument("--k-large", default="16384,65536")
    m.add_argument("--dists", default="int,gauss")
    m.add_argument("--mutants", default=",".join(DEFAULT_MUTANTS),
                   help="the kernel's must-fail mutants of the new paths (comma list; '' for none)")
    m.add_argument("--via", default="", help="am: transpose | plan (the transpose pre-pass path)")
    g = sub.choices["gate"]
    g.add_argument("--against", default='{"base": "dispatch"}', help="the specialized kernel (Config.against JSON)")
    g.add_argument("--sets", default="S,G,record,decode")
    g.add_argument("--threshold", type=float, default=0.01)
    g.add_argument("--budget-ms", type=float, default=300.0)
    ma = sub.add_parser("matrix-all", help="group manifests of every runtime object of the library (S + distinct G)")
    ma.add_argument("--out-dir", required=True)
    ma.add_argument("--groups", type=int, default=8)
    ma.add_argument("--formats", default="e2m3,e3m2")
    ma.add_argument("--regimes", default="S,G")
    ma.add_argument("--spec", default='{"epilogue": "runtime"}')
    ma.add_argument("--axes", default="k,mn,batch,epi")
    ma.add_argument("--acts", default=",".join(DEFAULT_ACTS))
    ma.add_argument("--splits", type=int, default=0)
    ma.add_argument("--k-small-max", type=int, default=2048)
    ma.add_argument("--k-large", default="16384,65536")
    ma.add_argument("--dists", default="int,gauss")
    ma.add_argument("--mutants", default=",".join(DEFAULT_MUTANTS))
    ma.add_argument("--mutant-quota", type=int, default=3, help="stop a mutant after it failed on this many cells")
    ga = sub.add_parser("gate-all", help="group manifests of the speed gate over every runtime object")
    ga.add_argument("--out-dir", required=True)
    ga.add_argument("--groups", type=int, default=8)
    ga.add_argument("--formats", default="e2m3,e3m2")
    ga.add_argument("--spec", default='{"epilogue": "runtime"}')
    ga.add_argument("--against", default='{"base": "dispatch"}')
    ga.add_argument("--sets", default="S,G,record,decode")
    ga.add_argument("--threshold", type=float, default=0.01)
    ga.add_argument("--budget-ms", type=float, default=300.0)
    r = sub.add_parser("report")
    r.add_argument("--run", required=True)
    r.add_argument("--json", default=None)
    r.add_argument("--md", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "matrix-all":
        return matrix_all(a)
    if a.cmd == "gate-all":
        return gate_all(a)
    if a.cmd in ("matrix", "gate"):
        if a.cmd == "matrix":
            a.k_small_max = a.k_small_max or None
        man = matrix_manifest(a) if a.cmd == "matrix" else gate_manifest(a)
        Path(a.out).write_text(json.dumps(man, indent=1))
        n = len(man["configs"][0]["problems"]) * len(man["formats"])
        print(f"{a.cmd} manifest {a.out}: {n} cells ({len(man['configs'][0]['problems'])} cases x "
              f"{len(man['formats'])} formats)")
        return 0
    rep = report(Path(a.run))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1, default=str))
    md = report_md(rep)
    if a.md:
        Path(a.md).write_text(md)
    print(md)
    ok = rep.get("accepted") if rep["kind"] == "matrix" else rep["gate"]["pass"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
