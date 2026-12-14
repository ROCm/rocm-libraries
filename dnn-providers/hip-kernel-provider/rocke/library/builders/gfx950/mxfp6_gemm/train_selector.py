#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Train / evaluate the learned MXFP6 tile-library selector (``kernels.gfx950.mxfp6_gemm.selector_lgbm``). CPU only.

``python -m builders.gfx950.mxfp6_gemm.train_selector <cmd> --root <mxfp6-gemm-roofline dir>``:

* ``ingest`` -- every verified, timed arm of the tile-library lanes into one JSONL dataset (``--out``): libbench cells
  (scoreboard runs, MoE lane, the library baseline runs, the stream-K lane's libbench runs), the stream-K lane's
  skbench arms, the large/square + small/tall/wide searches' confirmations
  (tilesearch / tsm), the am lane's cells (native am, transpose + ak), the tilek bench kernels. Per arm: the problem
  (batch, M, N, K, format, the request's family), the config, the path (native / transpose / c0c1), the full
  ``Mxfp6GemmSpec`` fields, the direct-compiler levers, a code-object id and the time per launch. Timing contract:
  GPU-bound (prequeue ``gpu_ms``) first, else warm steady state; warm times under the plain Python launcher are
  dropped below ``--plain-floor-us`` (its per-launch host floor bounds them) and prepared-launcher times below
  ``--prepared-floor-us``. Arms are deduplicated by (code-object id, levers, format, problem, path): the median.
* ``train`` -- features (``selector_lgbm.feature_dict``), leave-problem-out cross validation (problems grouped
  into folds: every arm of a held-out problem is held out), per-class decision margins fitted on the
  out-of-fold predictions, the evaluation against the hand models (``library`` SB-3 / ``predict_seconds``,
  ``AM_MODEL`` + ``AM_PLAN_MEASURED``, ``splitk.predict_us``, and the composite ``select_candidates`` order), then
  the final model on every arm: ``<out>/mxfp6_gemm_gfx950.model.txt`` + ``.meta.json`` (sidecar: feature order,
  vocabularies, margins, neighbour levers) + ``report.json``.

Needs ``lightgbm`` (training only; the selector walks the text model without it). Absolute figures stay in the
report (operator record); the sidecar carries ratios / log-ratios only.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

MODULE = "builders.gfx950.mxfp6_gemm.train_selector"


def say(*a) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _mods():
    from kernels.gfx950.mxfp6_gemm import gemm as G
    from kernels.gfx950.mxfp6_gemm import library as L
    from kernels.gfx950.mxfp6_gemm import selector_lgbm as SEL
    from kernels.gfx950.mxfp6_gemm import splitk as SK

    return G, L, SEL, SK


# ===================================================================================================== ingest
PSEUDO = ("backend", "rust_levers", "lay")
LEVER_PREFIX = "rl_"


def _flop(b: int, m: int, n: int, k: int) -> float:
    return 2.0 * b * m * n * k


def _t_from_tf(tf: float, b: int, m: int, n: int, k: int) -> Optional[float]:
    if not tf or tf <= 0 or not math.isfinite(tf):
        return None
    return _flop(b, m, n, k) / (tf * 1e12)


def _cfg(s: str) -> Optional[Tuple[int, int, int]]:
    m = re.match(r"^(\d+)x(\d+)(?:x(\d+))?", str(s))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3) or 256)


def apply_lay(fields: Dict[str, Any], lay: str) -> Dict[str, Any]:
    """libsearch.apply_lay on a field dict (wave layout bundle ``<wm>x<wn><p|j>[v]``)."""
    m = re.fullmatch(r"(\d+)x(\d+)([pj])(v?)", lay)
    if not m:
        return fields
    wm, wn, fr, v = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
    prev_frag = fields.get("frag_mode", "jit")
    fields.update(waves_m=wm, waves_n=wn, frag_mode="jit" if fr == "j" else "prefetch", acc_agpr=wm * wn <= 4,
                  acc_vgpr_spill=bool(v))
    if v:
        fields.update(acc_pin=False, persist_overlap=False)
    if fr == "j":
        fields["acq_slot"] = -1
    elif int(fields.get("acq_slot", -1)) < 0 and prev_frag == "jit":
        fields["acq_slot"] = 0
    return fields


def levers_apply(over: Mapping[str, Any], base: str) -> str:
    """tune.levers_of: the base lever set with every ``rl_<lever>`` switch applied."""
    out = [x for x in str(over.get("rust_levers", base) or "").replace("+", ",").split(",") if x]
    for k, v in over.items():
        if k.startswith(LEVER_PREFIX):
            nm = k[len(LEVER_PREFIX):]
            if v and nm not in out:
                out.append(nm)
            elif not v and nm in out:
                out.remove(nm)
    return ",".join(out)


def full_fields(G, over: Mapping[str, Any]) -> Dict[str, Any]:
    """Every spec field: the spec defaults with ``over``'s spec fields on top (unknown / pseudo keys dropped), the
    layout bundle applied."""
    names = {f.name for f in dataclasses.fields(G.Mxfp6GemmSpec)}
    d = dataclasses.asdict(G.Mxfp6GemmSpec())
    for k, v in over.items():
        if k in names:
            d[k] = v
    if over.get("lay"):
        apply_lay(d, str(over["lay"]))
    return d


class Rec(dict):
    """One timed arm: src, run, group, batch / m / n / k, fmt, family (the request's), path, cfg, fields (spec),
    levers, code, t_s, contract (gpu / prepared / plain), arm."""


def _keep_time(t: float, contract: str, a) -> bool:
    us = t * 1e6
    if contract == "gpu":
        return True
    if contract == "prepared":
        return us >= a.prepared_floor_us
    return us >= a.plain_floor_us


def ingest_libbench_cells(root: Path, a, G, L, out: List[Rec], stats: collections.Counter) -> None:
    srcs = (("scoreboard", "tiles/scoreboard/runs/*/cells/*.json"), ("moe", "moe/results/**/cells/*.json"),
            ("libruns", "tiles/runs/*/cells/*.json"), ("sklib", "sk/runs/*/cells/*.json"))
    files = [(src, f) for src, pat in srcs for f in sorted(glob.glob(str(root / pat), recursive=True))]
    for src, f in files:
        try:
            d = json.load(open(f))
            c = d["cell"]
        except (ValueError, KeyError, OSError):
            stats[f"{src}:unreadable"] += 1
            continue
        if not (d.get("verify") or {}).get("ok"):
            stats[f"{src}:unverified"] += 1
            continue
        tm = d.get("timing")
        if not isinstance(tm, dict) or "cand_warm_tflops" not in tm:
            stats[f"{src}:not_timed_cell"] += 1  # (verify-only / contract cells)
            continue
        if tm.get("twin_gate") is False:
            stats[f"{src}:twin_gate"] += 1
            continue
        p = c.get("problem") or {}
        b, m, n, k = (int(p.get(x, 0) or 0) for x in ("batch", "m", "n", "k"))
        t = _t_from_tf(tm.get("cand_warm_tflops"), b, m, n, k)
        if t is None:
            stats[f"{src}:untimed"] += 1
            continue
        contract = tm.get("launcher") or "plain"
        if not _keep_time(t, contract, a):
            stats[f"{src}:launcher_floor"] += 1
            continue
        fam = c.get("family", "ak")
        pre = c.get("pre")
        path = "native" if not pre else ("c0c1" if pre.get("store") == "c0c1" else "transpose")
        fields = full_fields(G, c.get("spec") or {})
        build = d.get("build") or {}
        lev = ",".join(x for x in (c.get("levers") or "", fields.get("dlevers") or "") if x)
        code = (build.get("ir_sha256") or build.get("name") or "") + "|" + str(build.get("rust_levers", lev))
        cfg = _cfg(c.get("tile", ""))
        run = os.path.normpath(f).split(os.sep)[-3]
        out.append(Rec(src=src, run=run, group=f"{src}:{run}:{d.get('job')}:{d.get('bdf')}", batch=b, m=m, n=n, k=k,
                       fmt=c.get("fmt", "e2m3"), family=fam, path=path, cfg=cfg, fields=fields,
                       levers=build.get("rust_levers", lev) or lev, code=code, t_s=t, contract=contract,
                       arm=c.get("config", ""), set=p.get("set", "")))
        stats[f"{src}:kept"] += 1


def ingest_sk(root: Path, a, G, L, out: List[Rec], stats: collections.Counter) -> None:
    for f in sorted(glob.glob(str(root / "sk/runs/*/ours_*.jsonl"))):
        run = os.path.basename(os.path.dirname(f))
        for line in open(f):
            try:
                r = json.loads(line)
                case = r["case"]
            except (ValueError, KeyError):
                stats["sk:unreadable"] += 1
                continue
            if r.get("skipped"):
                continue
            b = int(case.get("batch", 1) or 1)
            m, n, k = int(case["m"]), int(case["n"]), int(case["k"])
            tim = r.get("timing") or {}
            launcher = case.get("launcher") or tim.get("launcher") or "plain"
            for arm, v in (r.get("arms") or {}).items():
                if "~" in arm:
                    continue
                if not v.get("ok"):
                    stats["sk:unverified"] += 1
                    continue
                ta = tim.get(arm) or {}
                if ta.get("gpu_ms"):
                    t, contract = float(ta["gpu_ms"]) * 1e-3, "gpu"
                else:
                    t, contract = _t_from_tf(ta.get("warm_tflops"), b, m, n, k), launcher
                if t is None:
                    stats["sk:untimed"] += 1
                    continue
                if not _keep_time(t, contract, a):
                    stats["sk:launcher_floor"] += 1
                    continue
                fields = full_fields(G, v.get("spec") or {})
                fam = case.get("fam", "ak")
                if fam == "am" and fields.get("a_layout") != "mcontig":
                    stats["sk:am_not_native"] += 1  # (no transpose timing in the arm)
                    continue
                name = (v.get("build") or {}).get("name", "")
                lev = ",".join(x for x in (L.LEVERS, fields.get("dlevers") or "") if x)
                out.append(Rec(src="sk", run=run, group=f"sk:{run}:{r.get('job')}:{r.get('bdf')}", batch=b, m=m,
                               n=n, k=k, fmt=case.get("fmt", "e2m3"), family=fam, path="native",
                               cfg=_cfg(case.get("tile", "")), fields=fields, levers=lev, code=name + "|" + lev,
                               t_s=t, contract=contract, arm=f"{case.get('id')}:{arm}", set=case.get("class", "")))
                stats["sk:kept"] += 1


def ingest_confirm(root: Path, a, G, L, out: List[Rec], stats: collections.Counter) -> None:
    files = sorted(glob.glob(str(root / "tilesearch/results/*/*/confirm.json")))
    files += sorted(glob.glob(str(root / "tsm/results/*/*/confirm.json")))
    for f in files:
        src = "tilesearch" if "tilesearch" in f else "tsm"
        try:
            d = json.load(open(f))
        except (ValueError, OSError):
            stats[f"{src}:unreadable"] += 1
            continue
        pr = d.get("problem") or []
        if len(pr) < 4:
            continue
        b, m, n, k = (int(x) for x in pr[:4])
        rows = {r["arm"]: r for r in d.get("rows") or [] if "arm" in r}
        env = d.get("env") or {}
        run = os.path.normpath(f).split(os.sep)[-3]
        for arm, v in (d.get("arms") or {}).items():
            if arm.endswith("_tw") or "compile" not in v:
                continue
            if not (v.get("compile") or {}).get("ok") or not (v.get("verify") or {}).get("ok"):
                stats[f"{src}:unverified"] += 1
                continue
            row = rows.get(arm)
            t = _t_from_tf((row or {}).get("warm_tf"), b, m, n, k)
            if t is None:
                stats[f"{src}:untimed"] += 1
                continue
            if not _keep_time(t, "plain", a):
                stats[f"{src}:launcher_floor"] += 1
                continue
            over = v.get("over") or {}
            fields = full_fields(G, over)
            lev = levers_apply(over, L.LEVERS)
            lev = ",".join(x for x in dict.fromkeys(lev.split(",") + str(fields.get("dlevers") or "").split(",")) if x)
            name = (v.get("compile") or {}).get("name", "")
            out.append(Rec(src=src, run=run, group=f"{src}:{run}:{env.get('SLURM_JOB_ID')}:{d.get('gpu')}", batch=b,
                           m=m, n=n, k=k, fmt=d.get("fmt", "e2m3"), family=d.get("family", "ak"), path="native",
                           cfg=_cfg(d.get("tile", "")), fields=fields, levers=lev, code=name + "|" + lev, t_s=t,
                           contract="plain", arm=f"{os.path.basename(os.path.dirname(f))}:{arm}", set="search"))
            stats[f"{src}:kept"] += 1


def ingest_amlane(root: Path, a, G, L, out: List[Rec], stats: collections.Counter) -> None:
    for f in sorted(glob.glob(str(root / "amlane/results/*/cells/*.json"))):
        try:
            d = json.load(open(f))
            c = d["cell"]
        except (ValueError, KeyError, OSError):
            stats["amlane:unreadable"] += 1
            continue
        v = d.get("verify") or {}
        if not v.get("ok"):
            stats["amlane:unverified"] += 1
            continue
        b, m, n, k = (int(x) for x in c["problem"][:4])
        tim = d.get("timing") or {}
        checks = v.get("checks") or {}
        run = os.path.normpath(f).split(os.sep)[-3]
        builds = d.get("builds") or {}
        trs = c.get("tr") or d.get("tr_specs") or []
        for arm in ("am", "ak", "trak0", "trak1"):
            ms = tim.get(f"{arm}_warm_ms")
            if not ms:
                continue
            bkey = "am" if arm == "am" else "ak"
            if any(kk.split(":")[0] == bkey and not vv.get("pass", True) for kk, vv in checks.items()):
                stats["amlane:unverified"] += 1
                continue
            t = float(ms) * 1e-3
            if not _keep_time(t, "plain", a):
                stats["amlane:launcher_floor"] += 1
                continue
            spec = d.get("spec_am") if arm == "am" else d.get("spec_ak")
            if not spec:
                continue
            fields = full_fields(G, spec)
            if arm == "ak":
                if fields.get("a_layout") not in ("canonical",):
                    stats["amlane:ak_c0c1_alone"] += 1  # (the c0c1-A ak kernel alone serves no request)
                    continue
                fam, path = "ak", "native"
            elif arm == "am":
                fam, path = "am", "native"
            else:
                i = int(arm[-1])
                tr = d.get("tr_specs") or trs
                st = (tr[i] if i < len(tr) else (tr[0] if tr else {})).get("store", "")
                fam, path = "am", ("c0c1" if st == "c0c1" else "transpose")
            bd = builds.get(bkey) or {}
            lev = bd.get("rust_levers") or ",".join(x for x in (L.LEVERS, fields.get("dlevers") or "") if x)
            out.append(Rec(src="amlane", run=run, group=f"amlane:{run}:{d.get('job')}:{d.get('bdf')}", batch=b, m=m,
                           n=n, k=k, fmt=c.get("fmt", "e2m3"), family=fam, path=path, cfg=_cfg(c.get("tile", "")),
                           fields=fields, levers=lev, code=(bd.get("ir_sha256") or bd.get("name", "")) + "|" + lev
                           + ("|" + path if path != "native" else ""), t_s=t, contract="plain",
                           arm=f"{c.get('id')}:{arm}", set=str(c.get("id", "")).split("_")[-2:-1][0]
                           if "_" in str(c.get("id", "")) else ""))
            stats["amlane:kept"] += 1


_TK_NAME = re.compile(r"^(\d+)x(\d+)x(\d+)_(ak|am)_(e2m3|e3m2)(_l2m)?$")


def ingest_tilek(root: Path, a, G, L, out: List[Rec], stats: collections.Counter) -> None:
    """tilek bench kernels: first-build family defaults (``family_spec`` of their day) whose spec the bench recorded
    only in summary (tile, waves, stages, depth_u, unroll, occupancy). Rebuilt as today's ``family_spec`` of the
    config with those fields on top (``ring`` stage, or line2m for ``_l2m``): an approximation (``approx``)."""
    for f in sorted(glob.glob(str(root / "tilek/results/*/tk_bench.json"))):
        try:
            t = json.load(open(f))
        except (ValueError, OSError):
            continue
        run = os.path.basename(os.path.dirname(f))
        for name, v in (t.get("kernels") or {}).items():
            mm = _TK_NAME.match(name)
            if not mm:
                stats["tilek:diag_arm"] += 1
                continue
            if not v.get("ok") or not v.get("time"):
                stats["tilek:untimed"] += 1
                continue
            ver = v.get("verify") or {}
            if not ver or not all(x.get("pass") for x in ver.values() if isinstance(x, dict)):
                stats["tilek:unverified"] += 1
                continue
            mt0, mt1, du, fam, fmt, l2m = int(mm.group(1)), int(mm.group(2)), int(mm.group(3)), mm.group(4), \
                mm.group(5), bool(mm.group(6))
            b, m, n, k = (int(x) for x in v["problem"][:4])
            ms = ((v.get("time") or {}).get("gauss") or {}).get("warm_ms")
            if not ms:
                continue
            tt = float(ms) * 1e-3
            if not _keep_time(tt, "plain", a):
                continue
            try:
                base = L.family_spec(mt0, mt1, du, fam, fmt, k_target=k, ring="line2m" if l2m else "stage")
            except (ValueError, TypeError):
                stats["tilek:no_rebuild"] += 1
                continue
            fields = dataclasses.asdict(base)
            sp = v.get("spec") or {}
            try:
                tm_, tn_ = (int(x) for x in str(sp.get("tile", "")).split("x"))
                fields.update(tile_m=tm_, tile_n=tn_)
                wm, wn = (int(x) for x in str(sp.get("waves", "")).split("x"))
                fields.update(waves_m=wm, waves_n=wn)
            except ValueError:
                pass
            for kk in ("stages", "depth_u", "unroll", "occupancy"):
                if kk in sp:
                    fields[kk] = int(sp[kk])
            lev = t.get("levers") or L.LEVERS
            out.append(Rec(src="tilek", run=run, group=f"tilek:{run}:{(t.get('env') or {}).get('SLURM_JOB_ID')}:"
                           f"{t.get('bdf')}", batch=b, m=m, n=n, k=k, fmt=fmt, family=fam, path="native",
                           cfg=(mt0, mt1, du), fields=fields, levers=lev, code=f"tilek:{run}:{name}|{lev}", t_s=tt,
                           contract="plain", arm=f"{run}:{name}", set="S", approx=True))
            stats["tilek:kept"] += 1


def dedupe(recs: Sequence[Rec]) -> List[Rec]:
    """One record per (code-object id, format, problem, request family, path): the median time; ``nmeas`` = the
    measurements merged, ``groups`` / ``srcs`` the groups / sources they came from."""
    by: Dict[Tuple, List[Rec]] = collections.defaultdict(list)
    for r in recs:
        by[(r["code"], r["fmt"], r["batch"], r["m"], r["n"], r["k"], r["family"], r["path"])].append(r)
    out = []
    for _key, rs in by.items():
        ts = sorted(r["t_s"] for r in rs)
        med = ts[len(ts) // 2] if len(ts) % 2 else math.sqrt(ts[len(ts) // 2 - 1] * ts[len(ts) // 2])
        best = dict(rs[0])
        best.update(t_s=med, nmeas=len(rs), groups=sorted({r["group"] for r in rs}), srcs=sorted({r["src"] for r in rs}))
        out.append(Rec(best))
    return out


def cmd_ingest(a) -> int:
    G, L, SEL, SK = _mods()
    root = Path(a.root)
    recs: List[Rec] = []
    st: collections.Counter = collections.Counter()
    for fn in (ingest_libbench_cells, ingest_sk, ingest_confirm, ingest_amlane, ingest_tilek):
        n0 = len(recs)
        fn(root, a, G, L, recs, st)
        say(f"{fn.__name__}: {len(recs) - n0} arms")
    recs = [r for r in recs if r["cfg"] and r["batch"] >= 1 and r["m"] >= 1 and r["n"] >= 1 and r["k"] >= 1]
    dd = dedupe(recs)
    say(f"{len(recs)} timed verified arms -> {len(dd)} unique (code, problem, path)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for r in dd:
            fh.write(json.dumps(r, default=list) + "\n")
    with open(str(a.out) + ".stats.json", "w") as fh:
        json.dump({"raw": len(recs), "unique": len(dd), "counts": dict(st),
                   "by_src": dict(collections.Counter(s for r in dd for s in r["srcs"]))}, fh, indent=1)
    say(json.dumps(dict(st), indent=None))
    return 0


# ===================================================================================================== features
def load_dataset(path: str) -> List[Rec]:
    out = []
    for line in open(path):
        r = Rec(json.loads(line))
        r["cfg"] = tuple(r["cfg"])
        out.append(r)
    return out


def spec_of(G, fields: Mapping[str, Any]):
    names = {f.name for f in dataclasses.fields(G.Mxfp6GemmSpec)}
    return G.Mxfp6GemmSpec(**{k: v for k, v in fields.items() if k in names})


def flat_for(G, SEL, r: Rec) -> Dict[str, Any]:
    spec = spec_of(G, r["fields"])
    return SEL.flat_of(spec, r["m"], r["n"], r["k"], r["batch"], r["path"], levers=r.get("levers") or "")


def build_vocab(recs: Sequence[Rec]) -> Dict[str, List[str]]:
    v: Dict[str, set] = collections.defaultdict(set)
    for r in recs:
        for k, x in r["fields"].items():
            if isinstance(x, str):
                v[k].add(x)
    return {k: sorted(s) for k, s in v.items()}


def lever_names(recs: Sequence[Rec], min_frac: float = 0.005) -> List[str]:
    c: collections.Counter = collections.Counter()
    for r in recs:
        for x in set(str(r.get("levers") or "").split(",")):
            if x:
                c[x] += 1
    n = max(1, len(recs))
    return sorted(x for x, v in c.items() if min_frac * n <= v <= (1 - min_frac) * n)


def featurize(recs: Sequence[Rec], vocab, levers, names: Optional[List[str]] = None):
    G, L, SEL, SK = _mods()
    rows = []
    for r in recs:
        flat = flat_for(G, SEL, r)
        rows.append(SEL.feature_dict(r["fmt"], r["family"], r["batch"], r["m"], r["n"], r["k"], r["cfg"], r["path"],
                                     flat, vocab=vocab, levers=levers))
    if names is None:
        keys = list(rows[0].keys())
        for d in rows[1:]:
            for x in d:
                if x not in keys:
                    keys.append(x)
        # drop constant features (they carry nothing; the sidecar fixes the rest)
        names = [x for x in keys if len({round(float(d.get(x, -1.0)), 9) for d in rows}) > 1]
    X = [[float(d.get(x, -1.0)) for x in names] for d in rows]
    return X, names


def target(r: Rec) -> float:
    G, L, SEL, SK = _mods()
    return math.log(r["t_s"]) - math.log(SEL.roof_seconds(r["fmt"], r["batch"], r["m"], r["n"], r["k"]))


# ===================================================================================================== hand models
#: spec fields ignored when matching an arm to today's library kernel (reference shape, levers, compiler)
MATCH_IGNORE = ("m", "n", "k", "dlevers", "required_compiler", "batch", "probe", "mutant")
_LIB_CACHE: Dict[Tuple, Any] = {}


def library_view(b: int, m: int, n: int, k: int, family: str, fmt: str) -> Dict[Tuple[int, int, int], Dict[str, Any]]:
    """Today's library on a problem, per config it ranks (``library._select_ranked``): the composite score
    (``select_candidates``' order: SB-3 ``predict_seconds``, or ``splitk.predict_us`` when every candidate is routed to
    split-K units), ``predict_seconds`` (SB-3 alone), ``predict_us`` of the dispatch kernel, the AM rule's path and
    its predicted transpose speed, and the kernel spec of each path."""
    key = (b, m, n, k, family, fmt)
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    G, L, SEL, SK = _mods()
    out: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    try:
        ranked = L._select_ranked(m, n, k, b, family, fmt, tuple(L.LIBRARY))
    except Exception:  # noqa: BLE001
        ranked = ()
    for score, cfg, spec in ranked:
        e: Dict[str, Any] = {"lib": float(score)}
        try:
            e["sb3"] = float(L.predict_seconds(*cfg, family, m, n, k, b))
        except Exception:  # noqa: BLE001
            e["sb3"] = math.nan
        try:
            s = SK.plan(spec, m, n, k, b)["s"] if spec.splitk != "none" else 1
            e["sk"] = SK.predict_us(spec, m, n, k, b, s) * 1e-6
        except Exception:  # noqa: BLE001
            e["sk"] = math.nan
        specs = {"native": spec}
        if family == "am":
            try:
                path, pred = L._am_auto(*cfg, fmt, m, n, k, b, {})
            except Exception:  # noqa: BLE001
                path, pred = "native", None
            e["am_path"], e["am_pred"] = path, pred
            try:
                pl = L.am_plan(*cfg, fmt, m, n, k, b, path="transpose")
                tp = "c0c1" if getattr(pl.transpose, "store", "") == "c0c1" else "transpose"
                specs[tp] = pl.gemm
                e["tr_path"] = tp
            except Exception:  # noqa: BLE001
                pass
            try:
                specs["native"] = L.dispatch(*cfg, "am", fmt, m, n, b, k_target=k)
            except Exception:  # noqa: BLE001
                specs.pop("native", None)
        e["specs"] = {p: dataclasses.asdict(s) for p, s in specs.items()}
        out[tuple(cfg)] = e
    _LIB_CACHE[key] = out
    return out


def _lib_sha() -> str:
    import hashlib

    G, L, SEL, SK = _mods()
    h = hashlib.sha256()
    for mod in (G, L, SK):
        h.update(Path(mod.__file__).read_bytes())
    return h.hexdigest()[:16]


def _lib_cache_load(path: str) -> None:
    """Reuse library views computed on the same library / gemm / splitk sources (``--lib-cache``)."""
    import pickle

    if not path or not os.path.isfile(path):
        return
    try:
        d = pickle.load(open(path, "rb"))
    except Exception:  # noqa: BLE001 - a stale / broken cache is recomputed
        return
    if d.get("sha") == _lib_sha():
        _LIB_CACHE.update(d.get("views", {}))


def _lib_cache_save(path: str) -> None:
    import pickle

    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        pickle.dump({"sha": _lib_sha(), "views": _LIB_CACHE}, open(path, "wb"))


def lib_distance(r: Rec, lv: Mapping[Tuple[int, int, int], Mapping[str, Any]]) -> int:
    """Spec fields in which an arm differs from today's library kernel of its config and path (10**6: none)."""
    e = lv.get(tuple(r["cfg"]))
    if not e:
        return 10 ** 6
    p = r["path"]
    s = e["specs"].get(p) or (e["specs"].get("transpose") if p == "c0c1" else None) \
        or (e["specs"].get("c0c1") if p == "transpose" else None)
    if s is None:
        return 10 ** 6
    return sum(1 for kk, v in s.items() if kk not in MATCH_IGNORE and r["fields"].get(kk) != v)


# ===================================================================================================== evaluation
def problem_key(r: Rec) -> Tuple:
    return (r["batch"], r["m"], r["n"], r["k"])


def eval_key(r: Rec) -> Tuple:
    """A selection problem: the problem, its format and the request's family."""
    return (r["batch"], r["m"], r["n"], r["k"], r["fmt"], r["family"])


def folds_of(recs: Sequence[Rec], nfold: int, seed: int) -> List[int]:
    import random

    keys = sorted({problem_key(r) for r in recs})
    rng = random.Random(seed)
    rng.shuffle(keys)
    f = {kk: i % nfold for i, kk in enumerate(keys)}
    return [f[problem_key(r)] for r in recs]


LGB_PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=15, min_data_in_leaf=8,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                  num_threads=2, seed=7, deterministic=True, force_row_wise=True)


def fit(X, y, names, trees: int, params=None, seed: int = 7):
    import lightgbm as lgb
    import numpy as np

    p = dict(LGB_PARAMS, **(params or {}))
    p["seed"] = seed
    ds = lgb.Dataset(np.asarray(X, dtype=np.float64), label=np.asarray(y, dtype=np.float64), feature_name=list(names),
                     free_raw_data=False)
    return lgb.train(p, ds, num_boost_round=trees)


def geo(xs: Sequence[float]) -> float:
    xs = [x for x in xs if x > 0 and math.isfinite(x)]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else math.nan


def expected_q(idx: Sequence[int], score: Sequence[float], q: Mapping[int, float], rel_tie: float = 1e-6):
    """oracle / picked of the arm with the lowest score; tied scores (a hand model that cannot tell the arms apart)
    give the mean over the tied arms. None: no finite score."""
    c = [(score[i], i) for i in idx if score[i] is not None and math.isfinite(score[i])]
    if not c:
        return None, None
    lo = min(c)[0]
    tied = [i for s, i in c if s <= lo + abs(lo) * rel_tie]
    return sum(q[i] for i in tied) / len(tied), tied[0]


class Views:
    """The selection problems of the evaluation, in four views (each a list of index groups into the records):

    * ``configs``: one representative arm per (config, path) -- the arm closest to today's library kernel of that
      config and path (fewest differing spec fields) -- the choice ``select_candidates`` / ``select_plan`` make;
    * ``am_path``: per (problem, config) with a native am and a transpose-path representative: the AM rule's choice;
    * ``split``: per (problem, family, config) arms that differ in their split-K / unit structure (``splitk``,
      ``sk_split``, ``m_mask``, ``sk_*``): ``splitk.predict_us``' choice;
    * ``arms``: every measured arm of the problem (knob variants included): the model vs the library kernel's
      representative (what the library runs today).
    """

    def __init__(self, recs: Sequence[Rec]):
        G, L, SEL, SK = _mods()
        self.recs = recs
        by: Dict[Tuple, List[int]] = collections.defaultdict(list)
        for i, r in enumerate(recs):
            by[eval_key(r)].append(i)
        self.by = by
        self.lv: Dict[Tuple, Dict] = {}
        self.dist: List[int] = [10 ** 6] * len(recs)
        for key, idx in by.items():
            b, m, n, k, fmt, fam = key
            lv = library_view(b, m, n, k, fam, fmt)
            self.lv[key] = lv
            for i in idx:
                self.dist[i] = lib_distance(recs[i], lv)
        self.configs: List[Tuple[Tuple, List[int]]] = []
        self.am_path: List[Tuple[Tuple, List[int]]] = []
        self.split: List[Tuple[Tuple, List[int]]] = []
        self.arms: List[Tuple[Tuple, List[int]]] = []
        for key, idx in by.items():
            if len(idx) >= 2:
                self.arms.append((key, list(idx)))
            rep: Dict[Tuple, int] = {}
            for i in idx:
                r = recs[i]
                kk = (tuple(r["cfg"]), r["path"])
                if kk not in rep or self.dist[i] < self.dist[rep[kk]]:
                    rep[kk] = i
            reps = list(rep.values())
            if len(reps) >= 2:
                self.configs.append((key, reps))
            if key[5] == "am":
                bycfg: Dict[Tuple, List[int]] = collections.defaultdict(list)
                for i in reps:
                    bycfg[tuple(recs[i]["cfg"])].append(i)
                for cfg, ii in bycfg.items():
                    if any(recs[i]["path"] == "native" for i in ii) and any(recs[i]["path"] != "native" for i in ii):
                        self.am_path.append((key + (cfg,), ii))
            bycfg2: Dict[Tuple, Dict[Tuple, int]] = collections.defaultdict(dict)
            for i in idx:
                r = recs[i]
                if r["path"] != "native":
                    continue
                f = r["fields"]
                sk = (f.get("splitk"), f.get("sk_split"), f.get("m_mask"), f.get("sk_hybrid"), f.get("sk_fix"),
                      f.get("sk_static"), f.get("sk_map"), f.get("tile_m"), f.get("tile_n"))
                cur = bycfg2[tuple(r["cfg"])].get(sk)
                if cur is None or self.dist[i] < self.dist[cur]:
                    bycfg2[tuple(r["cfg"])][sk] = i
            for cfg, d in bycfg2.items():
                ii = list(d.values())
                if len(ii) >= 2 and any(recs[i]["fields"].get("splitk", "none") != "none" for i in ii):
                    self.split.append((key + (cfg,), ii))


def _cls(key) -> str:
    G, L, SEL, SK = _mods()
    return SEL.problem_class(key[0], key[1], key[2], key[3])


def eval_views(V: Views, oof: Sequence[float], margins: Optional[Mapping[str, float]] = None,
               bags: Sequence[Sequence[float]] = (), guard_min_gain: float = 0.0):
    """Per view and class: n, geo-mean, median and worst of oracle / picked time for every selector of the view.
    ``bags``: out-of-fold predictions of the guard bags (``model+margin+guard``: a switch also needs every bag to
    predict a gain above ``guard_min_gain``)."""
    recs = V.recs
    res: Dict[str, Dict[str, Dict[str, List[float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    detail: List[Dict[str, Any]] = []

    def add(view, key, picks):
        cls = _cls(key)
        fam = key[5]
        row = {"view": view, "key": list(key), "cls": cls}
        for nm, q in picks.items():
            if q is None:
                continue
            for c in (cls, "all", f"fam:{fam}"):
                res[view][c][nm].append(q)
            row[nm] = q
        detail.append(row)

    for key, idx in V.configs:
        lv = V.lv[key]
        tb = min(recs[i]["t_s"] for i in idx)
        q = {i: tb / recs[i]["t_s"] for i in idx}

        def hand(name):
            sc = []
            for i in idx:
                e = lv.get(tuple(recs[i]["cfg"]))
                if e is None:
                    sc.append(math.nan)
                    continue
                p = recs[i]["path"]
                if key[5] == "am" and name == "lib":
                    want = e.get("am_path", "native")
                    ok = (p == "native") if want == "native" else (p != "native")
                    sc.append(e[name] if ok else math.nan)
                else:
                    sc.append(e.get(name, math.nan))
            return sc

        picks: Dict[str, Optional[float]] = {}
        oo = [oof[i] for i in idx]
        loc = list(range(len(idx)))
        ql = {j: q[idx[j]] for j in loc}
        picks["model"], pm = expected_q(loc, oo, ql)
        for nm in ("lib", "sb3", "sk"):
            picks[nm], pj = expected_q(loc, hand(nm), ql)
            if nm == "lib":
                plib = pj
        if pm is not None and plib is not None:
            mg = (margins or {}).get(_cls(key), 0.0)
            gain = oo[plib] - oo[pm]
            picks["model+margin"] = ql[pm] if gain > mg else ql[plib]
            if bags:
                bg = min(bb[idx[plib]] - bb[idx[pm]] for bb in bags)
                picks["model+margin+guard"] = ql[pm] if (gain > mg and bg > guard_min_gain) else ql[plib]
        add("configs", key, picks)

    for key, idx in V.am_path:
        e = V.lv[key[:6]].get(key[6], {})
        tb = min(recs[i]["t_s"] for i in idx)
        q = {j: tb / recs[i]["t_s"] for j, i in enumerate(idx)}
        loc = list(range(len(idx)))
        oo = [oof[i] for i in idx]
        want = e.get("am_path")
        rule = [0.0 if ((recs[i]["path"] == "native") == (want == "native")) else 1.0 for i in idx] if want else \
            [math.nan] * len(idx)
        add("am_path", key, {"model": expected_q(loc, oo, q)[0], "am_rule": expected_q(loc, rule, q)[0]})

    G, L, SEL, SK = _mods()
    for key, idx in V.split:
        b, m, n, k = key[:4]
        tb = min(recs[i]["t_s"] for i in idx)
        q = {j: tb / recs[i]["t_s"] for j, i in enumerate(idx)}
        loc = list(range(len(idx)))
        oo = [oof[i] for i in idx]
        sk = []
        for i in idx:
            try:
                sp = spec_of(G, recs[i]["fields"])
                s = SK.plan(sp, m, n, k, b)["s"] if sp.splitk != "none" else 1
                sk.append(SK.predict_us(sp, m, n, k, b, s))
            except Exception:  # noqa: BLE001
                sk.append(math.nan)
        add("split", key, {"model": expected_q(loc, oo, q)[0], "predict_us": expected_q(loc, sk, q)[0]})

    for key, idx in V.arms:
        tb = min(recs[i]["t_s"] for i in idx)
        q = {j: tb / recs[i]["t_s"] for j, i in enumerate(idx)}
        loc = list(range(len(idx)))
        oo = [oof[i] for i in idx]
        # the library's own kernel: the configs-view lib pick's representative (closest arm to today's kernel)
        dist = [float(V.dist[i]) for i in idx]
        lv = V.lv[key]
        libsc = []
        for i in idx:
            e = lv.get(tuple(recs[i]["cfg"]))
            libsc.append(e["lib"] if e else math.nan)
        best_lib = min((s for s in libsc if math.isfinite(s)), default=None)
        if best_lib is not None:
            cand = [j for j in loc if math.isfinite(libsc[j]) and libsc[j] <= best_lib * (1 + 1e-9)]
            dmin = min(dist[j] for j in cand)
            ship = [j for j in cand if dist[j] == dmin]
            q_lib = sum(q[j] for j in ship) / len(ship)
        else:
            q_lib = None
        add("arms", key, {"model": expected_q(loc, oo, q)[0], "library_kernel": q_lib})

    summary: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for view, d in res.items():
        summary[view] = {}
        for c, dd in d.items():
            summary[view][c] = {nm: {"n": len(v), "geo": geo(v), "worst": min(v), "median": sorted(v)[len(v) // 2]}
                                for nm, v in dd.items()}
    return summary, detail


def fit_margins(V: Views, oof: Sequence[float], grid=(0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 9.0)):
    """Per class: the margin over the library pick (configs view) that maximises the geo-mean of oracle / picked
    time on the out-of-fold predictions (ties: the larger margin, closer to the library)."""
    recs = V.recs
    per: Dict[str, List[Tuple[float, float, float]]] = collections.defaultdict(list)
    for key, idx in V.configs:
        lv = V.lv[key]
        tb = min(recs[i]["t_s"] for i in idx)
        sc = []
        for i in idx:
            e = lv.get(tuple(recs[i]["cfg"]))
            if e is None:
                sc.append(math.nan)
                continue
            p = recs[i]["path"]
            if key[5] == "am":
                want = e.get("am_path", "native")
                ok = (p == "native") if want == "native" else (p != "native")
                sc.append(e["lib"] if ok else math.nan)
            else:
                sc.append(e["lib"])
        c = [(s, j) for j, s in enumerate(sc) if math.isfinite(s)]
        if not c:
            continue
        jl = min(c)[1]
        jm = min(range(len(idx)), key=lambda j: oof[idx[j]])
        per[_cls(key)].append((oof[idx[jl]] - oof[idx[jm]], tb / recs[idx[jm]]["t_s"], tb / recs[idx[jl]]["t_s"]))
    out = {}
    for cls, v in per.items():
        best = None
        for mg in grid:
            g = geo([qm if gain > mg else ql for gain, qm, ql in v])
            if best is None or g > best[0] + 1e-9 or (abs(g - best[0]) <= 1e-9 and mg > best[1]):
                best = (g, mg)
        out[cls] = best[1]
    return out


def _fmt_summary(summ) -> List[str]:
    lines = []
    for view in ("configs", "am_path", "split", "arms"):
        for c in ("all", "decode", "G", "S", "D1", "fam:ak", "fam:am"):
            d = summ.get(view, {}).get(c)
            if not d:
                continue
            lines.append(f"{view:8s} {c:7s} " + "  ".join(
                f"{nm}={v['geo']:.3f}/{v['worst']:.3f}(n={v['n']})" for nm, v in d.items()))
    return lines


def bootstrap_rows(recs: Sequence[Rec], rows: Sequence[int], seed: int) -> List[int]:
    """A bootstrap resample of ``rows`` by problem (every arm of a drawn problem, once per draw)."""
    import random

    by: Dict[Tuple, List[int]] = collections.defaultdict(list)
    for i in rows:
        by[problem_key(recs[i])].append(i)
    keys = sorted(by)
    rng = random.Random(seed)
    out: List[int] = []
    for _ in range(len(keys)):
        out.extend(by[keys[rng.randrange(len(keys))]])
    return out


def cmd_train(a) -> int:
    import numpy as np

    G, L, SEL, SK = _mods()
    recs = load_dataset(a.data)
    if a.no_tilek:
        recs = [r for r in recs if r["src"] != "tilek"]
    lib = set(L.LIBRARY)
    if not a.all_cfgs:
        recs = [r for r in recs if r["cfg"] and tuple(r["cfg"]) in lib]
    say(f"{len(recs)} arms, {len({problem_key(r) for r in recs})} problems, "
        f"{len({eval_key(r) for r in recs})} selection problems")
    vocab = build_vocab(recs)
    levers = lever_names(recs)
    X, names = featurize(recs, vocab, levers)
    y = [target(r) for r in recs]
    say(f"{len(names)} features")
    _lib_cache_load(a.lib_cache)
    V = Views(recs)
    _lib_cache_save(a.lib_cache)
    say(f"views: configs {len(V.configs)}, am_path {len(V.am_path)}, split {len(V.split)}, arms {len(V.arms)}")
    Xa, ya = np.asarray(X), np.asarray(y)
    oofs = []
    bag_oof: List[List[float]] = [[math.nan] * len(recs) for _ in range(a.bags)]
    for rep in range(a.repeats):
        fold = folds_of(recs, a.folds, a.seed + rep)
        oof = [math.nan] * len(recs)
        for f in range(a.folds):
            tr = [i for i in range(len(recs)) if fold[i] != f]
            te = [i for i in range(len(recs)) if fold[i] == f]
            mdl = fit(Xa[tr], ya[tr], names, a.trees, params=json.loads(a.params or "{}"), seed=a.seed)
            for i, v in zip(te, mdl.predict(Xa[te])):
                oof[i] = float(v)
            if rep == 0:
                for bi in range(a.bags):
                    tb_ = bootstrap_rows(recs, tr, a.seed * 1000 + 17 * f + bi)
                    bm = fit(Xa[tb_], ya[tb_], names, a.trees, params=json.loads(a.params or "{}"), seed=a.seed + bi + 1)
                    for i, v in zip(te, bm.predict(Xa[te])):
                        bag_oof[bi][i] = float(v)
        oofs.append(oof)
        say(f"repeat {rep}: {a.folds}-fold leave-problem-out done")
    oof = oofs[0]
    rmse = math.sqrt(sum((o - t) ** 2 for o, t in zip(oof, y)) / len(y))
    margins = fit_margins(V, oof)
    margins = {c: max(v, SEL.SELECTOR_MIN_MARGIN) for c, v in margins.items()}
    summ, detail = eval_views(V, oof, margins, bag_oof, a.guard_min_gain)
    rep_summ = [eval_views(V, o, margins)[0] for o in oofs[1:]]
    say(f"out-of-fold rmse (log time) {rmse:.4f}; margins {margins}")
    for line in _fmt_summary(summ):
        say(line)
    final = fit(Xa, ya, names, a.trees, params=json.loads(a.params or "{}"), seed=a.seed)
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    stem = outd / SEL.MODEL_STEM
    final.save_model(str(stem.with_suffix(".model.txt")))
    bag_names = []
    for bi in range(a.bags):
        tb_ = bootstrap_rows(recs, list(range(len(recs))), a.seed * 1000 + 7919 + bi)
        bm = fit(Xa[tb_], ya[tb_], names, a.trees, params=json.loads(a.params or "{}"), seed=a.seed + bi + 1)
        nm = f"{SEL.MODEL_STEM}.bag{bi}.model.txt"
        bm.save_model(str(outd / nm))
        bag_names.append(nm)
    ens = SEL.TreeEnsemble.from_text(stem.with_suffix(".model.txt").read_text())
    nchk = min(1000, len(X))
    lg = final.predict(Xa[:nchk])
    wk = ens.predict([list(x) for x in X[:nchk]])
    maxdiff = float(max(abs(u - v) for u, v in zip(lg, wk)))
    say(f"walker vs LightGBM max |diff| {maxdiff:.3g}")
    import lightgbm

    meta = {
        "arch": "gfx950",
        "feature_version": SEL.FEATURE_VERSION,
        "analytic_fingerprint": SEL.analytic_fingerprint(),
        "default_on": False,
        "default_on_reason": "not yet validated on the GPU (opt-in: ROCKE_MXFP6_SELECTOR=1)",
        "features": names,
        "vocab": vocab,
        "levers": levers,
        "margins": {**{c: round(v, 4) for c, v in margins.items()}, "default": SEL.SELECTOR_DEFAULT_MARGIN,
                    **{"origin:" + o: v for o, v in SEL.ORIGIN_MARGIN.items()}},
        "min_margin": SEL.SELECTOR_MIN_MARGIN,
        "neighbour_levers": [x for x in a.neighbour_levers.split(",") if x],
        "guard": {"bags": bag_names, "enabled": bool(bag_names) and not a.guard_off, "min_gain": a.guard_min_gain,
                  "basis": "bootstrap resamples of the training problems; a switch away from the rule pick needs every "
                           "bag to predict a gain above min_gain (log time)"},
        "target": "ln(t) - ln(roof_seconds)",
        "train": {"arms": len(recs), "problems": len({problem_key(r) for r in recs}),
                  "selection_problems": len({eval_key(r) for r in recs}), "trees": a.trees,
                  "lightgbm": lightgbm.__version__, "params": {**LGB_PARAMS, **json.loads(a.params or "{}")},
                  "sources": dict(collections.Counter(r["src"] for r in recs)), "folds": a.folds,
                  "oof_rmse_log": round(rmse, 4), "walker_max_abs_diff": maxdiff},
        "eval_geo_oracle_over_pick": {view: {c: {nm: round(v["geo"], 4) for nm, v in d.items()}
                                             for c, d in vv.items() if c in ("all", "decode", "G", "S", "D1")}
                                      for view, vv in summ.items()},
    }
    stem.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    rep = Path(a.report) if a.report else outd / "report.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps({"summary": summ, "repeat_summaries": rep_summ, "margins": margins, "rmse": rmse,
                               "detail": detail, "names": names,
                               "importance": dict(zip(names, map(float, final.feature_importance("gain"))))},
                              indent=1, default=str))
    (rep.parent / "oof.json").write_text(json.dumps({"oof": oofs, "y": y}))
    say(f"wrote {stem}.model.txt / .meta.json, report {rep}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog=MODULE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--plain-floor-us", type=float, default=40.0,
                   help="plain-launcher warm times below this are host-bound (per-launch floor ~11-14 us): dropped")
    p.add_argument("--prepared-floor-us", type=float, default=15.0,
                   help="prepared-launcher warm times below this (host ~3.5-4.7 us per call) are dropped")
    p = sub.add_parser("train")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--report", default="")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3, help="cross-validation repeats (fold assignments by seed)")
    p.add_argument("--trees", type=int, default=600)
    p.add_argument("--params", default="", help="JSON LightGBM parameter overrides")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--detail", type=int, default=100000)
    p.add_argument("--no-tilek", action="store_true")
    p.add_argument("--lib-cache", default="", help="pickle of the library views (keyed by the library sources' sha)")
    p.add_argument("--all-cfgs", action="store_true", help="keep arms of configs outside library.LIBRARY")
    p.add_argument("--neighbour-levers", default="")
    p.add_argument("--bags", type=int, default=0, help="guard bags (bootstrap over problems)")
    p.add_argument("--guard-min-gain", type=float, default=0.0)
    p.add_argument("--guard-off", action="store_true", help="ship the bags with the guard disabled")
    a = ap.parse_args(argv)
    return {"ingest": cmd_ingest, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
