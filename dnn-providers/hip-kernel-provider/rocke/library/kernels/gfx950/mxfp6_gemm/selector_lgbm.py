# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Learned plan selection for the gfx950 MXFP6 GEMM tile library (opt-in; default off).

A port of rocKE's learned GEMM selector (``rocke.dispatch.gemm.selector``: a LightGBM model of
``log(time / roofline)`` over problem + kernel features, walked without a LightGBM run-time dependency, with
per-class decision margins) to the MXFP6 tile library:

* **candidates** (:func:`candidates`): every library config whose ``dispatch`` kernel runs the problem (the set
  ``library.select_candidates`` ranks), for ``am`` both implementations (the native am kernel and the transpose +
  ak path, canonical or c0c1 A image), plus one-step knob variants of the best bases over the levers the sidecar
  names (``neighbour_levers``; each variant passes ``validate_spec`` and ``runtime_problem_ok``).
* **features** (:func:`feature_dict`): the problem (batch, M, N, K, alignment, regime, format, family, the MXFP6
  roofline: power-capped MFMA ceiling and HBM read roof), the config / work-group tile, the grid (waves, last-wave
  fill, tile fill, K iterations, split units), the analytic split-K unit model, the path, and every
  ``Mxfp6GemmSpec`` field (``sp_<field>``; strings coded by the sidecar's vocabulary) and direct-compiler lever
  (``lv_<name>``). Pure Python.
* **model**: a LightGBM text model walked by :class:`TreeEnsemble` (the walker of the GEMM selector), with a JSON
  sidecar that fixes the feature order, the string vocabularies, the neighbour levers and the per-class margins.
* **decision** (:func:`select_plan`): the predicted-fastest candidate replaces ``library.select_plan``'s pick only
  when its predicted gain (log time) exceeds the margin of the problem's class (``margins`` in the sidecar; generated
  variants need the larger ``origin:neighbour`` margin), every guard bag (bootstrap models over the training
  problems, ``guard`` in the sidecar) predicts a gain too, and the class is enabled (``enabled_classes``, default
  all: the per-class roll-out after GPU validation); otherwise, and whenever no model is shipped, the rule pick
  stands.

``ROCKE_MXFP6_SELECTOR`` = ``1`` turns the selector on (default: the sidecar's ``default_on``, which ships false
until the model is validated on the GPU); ``0`` turns it off. ``ROCKE_MXFP6_SELECTOR_MODEL_DIR`` points at another
model directory. ``library.select_plan`` itself is unchanged: this module is the opt-in entry point
(:func:`select_plan` falls back to it).
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

FEATURE_VERSION = "mx6-v1"
SELECTOR_ENV = "ROCKE_MXFP6_SELECTOR"
MODEL_DIR_ENV = "ROCKE_MXFP6_SELECTOR_MODEL_DIR"
MODEL_DIR = Path(__file__).with_name("selector_models")
MODEL_STEM = "mxfp6_gemm_gfx950"
SELECTOR_DEFAULT_ON = False
#: margin when the sidecar names none (log-time units)
SELECTOR_DEFAULT_MARGIN = 0.03
#: floor of every class margin: single-GPU timing noise of the training arms (log-time units)
SELECTOR_MIN_MARGIN = 0.02
#: neighbour variants are generated around this many best-predicted bases (0 = every base)
NEIGHBOUR_BASES = 4
#: extra margin to replace the rule pick with a generated (``neighbour``) variant: the variants extrapolate from the
#: measured knob values, so a switch to one needs a clearly larger predicted gain (the sidecar's
#: ``margins["origin:neighbour"]`` overrides it)
ORIGIN_MARGIN = {"library": 0.0, "neighbour": 0.05}

# --------------------------------------------------------------------------------------------- machine constants
# Datasheet constants of the MI355X (no measured performance in the repository): CUs, the nominal HBM3E rate and the
# nominal 16x16x128 f8f6f4 MFMA rate (``library.MFMA_PEAK_TFS``). The roofline features scale them by fractions
# (the measured power-capped MFMA ceiling and HBM read roof over the nominal rates, notes/tile-library.md "Ceilings"
# and G9); they only set the compute : memory balance of a feature and the target normaliser -- the model learns the
# rest.
N_CU = 256
HBM_NOMINAL_BPS = 8.0e12
HBM_FRAC = 0.896
MFMA_CAP_FRAC = {"e2m3": 0.579, "e3m2": 0.577}
#: bytes per MXFP6 element incl. its E8M0 scale (6 bits + 8 bits per 32)
ELEM_BYTES = 0.75 + 1.0 / 32
#: C element bytes (bf16)
C_BYTES = 2


def _mfma_peak_flops() -> float:
    from .library import MFMA_PEAK_TFS

    return MFMA_PEAK_TFS * 1e12


def _ln(x: float) -> float:
    return math.log(max(float(x), 1e-30))


def roofline_seconds(fmt: str, batch: int, m: int, n: int, k: int) -> Tuple[float, float]:
    """(compute, memory) roofline seconds of a problem: FLOPs at the power-capped MFMA ceiling, compulsory bytes (A, B
    codes + scales, C bf16) at the HBM read roof."""
    flops = 2.0 * batch * m * n * k
    tc = flops / (MFMA_CAP_FRAC.get(fmt, MFMA_CAP_FRAC["e2m3"]) * _mfma_peak_flops())
    by = batch * ((m + n) * k * ELEM_BYTES + C_BYTES * m * n)
    tm = by / (HBM_FRAC * HBM_NOMINAL_BPS)
    return tc, tm


def roof_seconds(fmt: str, batch: int, m: int, n: int, k: int) -> float:
    """The regression target's normaliser: max of the two roofs."""
    return max(roofline_seconds(fmt, batch, m, n, k))


# --------------------------------------------------------------------------------------------- problem classes
CLASSES = ("decode", "G", "S", "D1")


def problem_class(batch: int, m: int, n: int, k: int) -> str:
    """Decision class of a problem (the key of the sidecar's ``margins``): ``decode`` (M <= 32 tokens), ``G``
    (batched, M <= 256 tokens per entry: the expert / grouped regime), ``S`` (batched, larger M), ``D1`` (one entry,
    M > 32)."""
    if m <= 32:
        return "decode"
    if batch >= 2:
        return "G" if m <= 256 else "S"
    return "D1"


# --------------------------------------------------------------------------------------------- candidate records
PATHS = ("native", "transpose", "c0c1")


@dataclass(frozen=True)
class Candidate:
    """One way to run a problem: library config ``cfg`` (MT0, MT1, DepthU), ``path`` (native: the family's kernel;
    transpose / c0c1: am via the transpose kernel (canonical / c0c1 A image) and the ak kernel ``spec``), the GEMM
    kernel ``spec`` (its split-K plan included), the ``origin`` (``library`` / ``neighbour:<lever>``)."""

    cfg: Tuple[int, int, int]
    family: str
    path: str
    spec: Any
    origin: str = "library"
    plan: Any = None  # library.AmPlan of the path (am), else None

    @property
    def key(self) -> str:
        return candidate_key(self.cfg, self.family, self.path, self.spec)


def spec_fields(spec: Any) -> Dict[str, Any]:
    return dataclasses.asdict(spec)


def candidate_key(cfg, family: str, path: str, spec: Any) -> str:
    """Identity of a candidate: config, family, path and the spec's non-default fields (sorted)."""
    from .gemm import Mxfp6GemmSpec

    d = spec_fields(spec)
    dflt = dataclasses.asdict(Mxfp6GemmSpec())
    nd = ",".join(f"{k}={v}" for k, v in sorted(d.items()) if k not in ("m", "n", "k") and dflt.get(k) != v)
    return f"{cfg[0]}x{cfg[1]}x{cfg[2]}|{family}|{path}|{nd}"


# --------------------------------------------------------------------------------------------- features
#: spec fields that are not features (the reference shape, probes, mutants, the compiler requirement)
NOT_FEATURE_FIELDS = ("m", "n", "k", "probe", "mutant", "required_compiler", "dlevers", "batch")

PROBLEM_FEATURES: Tuple[str, ...] = (
    "p_ln_b", "p_ln_m", "p_ln_n", "p_ln_k", "p_ln_bm", "p_ln_mn", "p_ln_flop",
    "p_m_a16", "p_m_a32", "p_m_a64", "p_m_a128", "p_m_a256",
    "p_n_a128", "p_n_a256", "p_k_a128", "p_k_a256", "p_k_a512",
    "p_e3m2", "p_am",
    "p_ln_tcomp", "p_ln_tmem", "p_ln_roof", "p_comp_share",
    "p_reg_decode", "p_reg_g", "p_reg_s", "p_reg_d1",
)

DERIVED_FEATURES: Tuple[str, ...] = (
    "d_mt0", "d_mt1", "d_du", "d_tm", "d_tn", "d_g0", "d_g1", "d_tm_over_m", "d_tn_over_n",
    "d_wm", "d_wn", "d_nwave", "d_fm", "d_fn", "d_acc", "d_lds_kb", "d_occ", "d_occ_eff",
    "d_tiles_m", "d_tiles_n", "d_ln_tiles", "d_split", "d_ln_units", "d_waves", "d_last_fill", "d_wave_eff",
    "d_fill_m", "d_fill_n", "d_fill", "d_ln_kiters", "d_ktail", "d_kdu_tail", "d_ai",
    "d_ln_tq", "d_ln_tq_over_roof", "d_ln_tmem_over_roof", "d_ln_sk_us", "d_ln_sk_over_roof",
    "d_route_sk", "d_route_g", "d_route_persist", "d_mask",
    "d_path", "d_ln_tr", "d_tr_share",
)


def _enc(v: Any, vocab: Optional[Sequence[str]] = None) -> float:
    """Numeric code of a field value: bool 0 / 1, numbers as is, strings by ``vocab`` (-1: unknown)."""
    if v is None:
        return -1.0
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        if vocab is not None:
            try:
                return float(list(vocab).index(v))
            except ValueError:
                return -1.0
        return -1.0
    return -1.0


def levers_of(spec_or_flat: Any) -> Tuple[str, ...]:
    s = spec_or_flat.get("dlevers", "") if isinstance(spec_or_flat, Mapping) else getattr(spec_or_flat, "dlevers", "")
    return tuple(x for x in str(s or "").split(",") if x)


def _problem(fmt: str, family: str, batch: int, m: int, n: int, k: int) -> Dict[str, float]:
    tc, tm = roofline_seconds(fmt, batch, m, n, k)
    cls = problem_class(batch, m, n, k)
    return {
        "p_ln_b": _ln(batch), "p_ln_m": _ln(m), "p_ln_n": _ln(n), "p_ln_k": _ln(k), "p_ln_bm": _ln(batch * m),
        "p_ln_mn": _ln(m * n), "p_ln_flop": _ln(2.0 * batch * m * n * k),
        "p_m_a16": float(m % 16 == 0), "p_m_a32": float(m % 32 == 0), "p_m_a64": float(m % 64 == 0),
        "p_m_a128": float(m % 128 == 0), "p_m_a256": float(m % 256 == 0),
        "p_n_a128": float(n % 128 == 0), "p_n_a256": float(n % 256 == 0),
        "p_k_a128": float(k % 128 == 0), "p_k_a256": float(k % 256 == 0), "p_k_a512": float(k % 512 == 0),
        "p_e3m2": float(fmt == "e3m2"), "p_am": float(family == "am"),
        "p_ln_tcomp": _ln(tc), "p_ln_tmem": _ln(tm), "p_ln_roof": _ln(max(tc, tm)), "p_comp_share": tc / (tc + tm),
        "p_reg_decode": float(cls == "decode"), "p_reg_g": float(cls == "G"), "p_reg_s": float(cls == "S"),
        "p_reg_d1": float(cls == "D1"),
    }


def _get(flat: Mapping[str, Any], name: str, default: Any) -> Any:
    v = flat.get(name, default)
    return default if v is None else v


def _derived(fmt: str, family: str, batch: int, m: int, n: int, k: int, cfg: Sequence[int], path: str,
             flat: Mapping[str, Any]) -> Dict[str, float]:
    tm = int(_get(flat, "tile_m", 256))
    tn = int(_get(flat, "tile_n", 256))
    wm = int(_get(flat, "waves_m", 2))
    wn = int(_get(flat, "waves_n", 2))
    occ = max(1, int(_get(flat, "occupancy", 1)))
    stages = int(_get(flat, "stages", 3))
    mt0, mt1, du = (int(x) for x in cfg)
    nw = wm * wn
    fm, fn = tm / (16.0 * wm), tn / (16.0 * wn)
    acc = tm / wm * tn / wn / 64.0
    lds = float(_get(flat, "_lds_bytes", 0.0))
    occ_eff = max(1, min(occ if occ > 1 else 16, int((160 * 1024) // max(1.0, lds)))) if lds > 0 else occ
    splitk = _get(flat, "splitk", "none")
    s = max(1, int(_get(flat, "sk_split", 1))) if splitk != "none" else 1
    edge = bool(_get(flat, "edge_tiles", False)) or bool(_get(flat, "m_mask", False))
    tiles_m = -(-m // tm)
    tiles_n = -(-n // tn)
    tiles = batch * tiles_m * tiles_n
    units = tiles * s
    slots = N_CU * occ
    waves = -(-units // slots)
    last = units - (waves - 1) * slots
    fill_m = m / (tiles_m * tm)
    fill_n = n / (tiles_n * tn)
    kt = -(-k // 128)
    c = max(1, kt // s)
    # wave-quantised compute time: whole waves of units, each unit c K tiles of its MFMAs at the per-CU share of the
    # capped MFMA ceiling (occupancy units share a CU)
    peak = MFMA_CAP_FRAC.get(fmt, MFMA_CAP_FRAC["e2m3"]) * _mfma_peak_flops()
    per_cu = peak / N_CU
    q = min(occ, -(-min(units, slots) // N_CU))
    t_unit = c * 2.0 * tm * tn * 128 * q / per_cu
    tq = waves * t_unit
    tc, tmem = roofline_seconds(fmt, batch, m, n, k)
    roof = max(tc, tmem)
    # padded-tile memory: A and B panels each tile row / column reads, the weight stream re-read per token tile row
    by = batch * (tiles_m * tm * k * ELEM_BYTES * (1 if tiles_n else 0) + tiles_n * tn * k * ELEM_BYTES * 1.0
                  + C_BYTES * m * n) + (units * tm * tn * 8 if s > 1 else 0)
    t_mem_tiles = by / (HBM_FRAC * HBM_NOMINAL_BPS)
    sk_us = float(_get(flat, "_sk_us", 0.0))
    tr_s = float(_get(flat, "_tr_s", 0.0))
    sched = _get(flat, "schedule", "dp")
    return {
        "d_mt0": float(mt0), "d_mt1": float(mt1), "d_du": float(du), "d_tm": float(tm), "d_tn": float(tn),
        "d_g0": tn / max(1, mt0), "d_g1": tm / max(1, mt1), "d_tm_over_m": tm / max(1, m), "d_tn_over_n": tn / max(1, n),
        "d_wm": float(wm), "d_wn": float(wn), "d_nwave": float(nw), "d_fm": fm, "d_fn": fn, "d_acc": acc,
        "d_lds_kb": lds / 1024.0, "d_occ": float(occ), "d_occ_eff": float(occ_eff),
        "d_tiles_m": float(tiles_m), "d_tiles_n": float(tiles_n), "d_ln_tiles": _ln(tiles), "d_split": float(s),
        "d_ln_units": _ln(units), "d_waves": float(waves), "d_last_fill": last / slots,
        "d_wave_eff": units / (waves * slots), "d_fill_m": fill_m, "d_fill_n": fill_n, "d_fill": fill_m * fill_n,
        "d_ln_kiters": _ln(c), "d_ktail": float(k % 128 != 0), "d_kdu_tail": float(k % du != 0),
        "d_ai": 2.0 * tm * tn / ((tm + tn) * ELEM_BYTES),
        "d_ln_tq": _ln(tq), "d_ln_tq_over_roof": _ln(tq) - _ln(roof), "d_ln_tmem_over_roof": _ln(t_mem_tiles) - _ln(roof),
        "d_ln_sk_us": _ln(sk_us * 1e-6) if sk_us > 0 else 0.0,
        "d_ln_sk_over_roof": (_ln(sk_us * 1e-6) - _ln(roof)) if sk_us > 0 else 0.0,
        "d_route_sk": float(splitk != "none"), "d_route_g": float(bool(_get(flat, "edge_tiles", False)) and m < 2 * tm),
        "d_route_persist": float(sched == "persistent"), "d_mask": float(edge),
        "d_path": float(PATHS.index(path)) if path in PATHS else -1.0,
        "d_ln_tr": _ln(tr_s) if tr_s > 0 else 0.0, "d_tr_share": tr_s / (tr_s + roof) if tr_s > 0 else 0.0,
    }


def feature_dict(fmt: str, family: str, batch: int, m: int, n: int, k: int, cfg: Sequence[int], path: str,
                 flat: Mapping[str, Any], *, vocab: Mapping[str, Sequence[str]] = (), levers: Sequence[str] = (),
                 spec_fields_: Optional[Sequence[str]] = None) -> Dict[str, float]:
    """Every feature of a candidate: problem (``p_*``), derived (``d_*``), spec fields (``sp_<field>``, strings by
    ``vocab[field]``) and levers (``lv_<name>``). ``flat``: the spec's fields plus the analytic extras ``_lds_bytes``,
    ``_sk_us`` (``splitk.predict_us`` of the plan) and ``_tr_s`` (transpose seconds of the path)."""
    d = _problem(fmt, family, batch, m, n, k)
    d.update(_derived(fmt, family, batch, m, n, k, cfg, path, flat))
    vocab = dict(vocab or {})
    names = spec_fields_ if spec_fields_ is not None else [x for x in flat if not x.startswith("_")]
    for f in names:
        if f in NOT_FEATURE_FIELDS:
            continue
        d["sp_" + f] = _enc(flat.get(f), vocab.get(f))
    have = set(levers_of(flat))
    for lv in levers:
        d["lv_" + lv] = float(lv in have)
    d["lv_count"] = float(len(have))
    return d


def feature_vector(names: Sequence[str], fmt: str, family: str, batch: int, m: int, n: int, k: int,
                   cfg: Sequence[int], path: str, flat: Mapping[str, Any], *,
                   vocab: Mapping[str, Sequence[str]] = ()) -> List[float]:
    """Features in ``names`` order (the sidecar's): ``sp_*`` / ``lv_*`` names select the spec fields / levers;
    absent spec fields read as -1."""
    sp = [x[3:] for x in names if x.startswith("sp_")]
    lv = [x[3:] for x in names if x.startswith("lv_") and x != "lv_count"]
    d = feature_dict(fmt, family, batch, m, n, k, cfg, path, flat, vocab=vocab, levers=lv, spec_fields_=sp)
    return [float(d.get(x, -1.0)) for x in names]


def flat_of(spec: Any, m: int, n: int, k: int, batch: int, path: str = "native", levers: Optional[str] = None
            ) -> Dict[str, Any]:
    """The feature input of a GEMM spec on a problem: its fields plus the analytic extras (LDS bytes, the split-K
    unit model's time of its plan, the transpose kernel's model time on the transpose paths). ``levers``: the
    direct-compiler levers the kernel is built with (default: the library's ``LEVERS`` plus the spec's own
    ``dlevers``, as the library builds it)."""
    from . import splitk as SK
    from .gemm import lds_bytes
    from .library import LEVERS

    flat = spec_fields(spec)
    if levers is None:
        levers = ",".join(dict.fromkeys(x for x in (LEVERS + "," + str(spec.dlevers or "")).split(",") if x))
    flat["dlevers"] = levers
    try:
        flat["_lds_bytes"] = float(lds_bytes(spec))
    except Exception:  # noqa: BLE001 - a feature only; unknown -> 0
        flat["_lds_bytes"] = 0.0
    try:
        s = SK.plan(spec, m, n, k, batch)["s"] if spec.splitk != "none" else 1
        flat["_sk_us"] = float(SK.predict_us(spec, m, n, k, batch, s))
    except Exception:  # noqa: BLE001
        flat["_sk_us"] = 0.0
    if path in ("transpose", "c0c1"):
        from .library import am_transpose_seconds

        flat["_tr_s"] = float(am_transpose_seconds(m, k, batch))
    return flat


# --------------------------------------------------------------------------------------------- LightGBM walker
@dataclass
class _Tree:
    split_feature: List[int]
    threshold: List[float]
    decision_type: List[int]
    left: List[int]
    right: List[int]
    leaf_value: List[float]
    num_leaves: int


class TreeEnsemble:
    """Numerical-split LightGBM text model (``rocke.dispatch.gemm.selector.TreeEnsemble``: the subset the rocKE
    selector models use -- numerical splits, the zero-as-missing rule, no categorical splits)."""

    def __init__(self, trees: List[_Tree], feature_names: List[str]):
        self.trees = trees
        self.feature_names = feature_names

    @classmethod
    def from_text(cls, text: str) -> "TreeEnsemble":
        trees: List[_Tree] = []
        names: List[str] = []
        cur: Dict[str, str] = {}

        def flush():
            if not cur:
                return
            nl = int(cur.get("num_leaves", "1"))

            def ints(k):
                return [int(x) for x in cur.get(k, "").split()]

            def flts(k):
                return [float(x) for x in cur.get(k, "").split()]

            if nl > 1 and any(d & 1 for d in ints("decision_type")):
                raise ValueError("categorical splits are not supported")
            trees.append(_Tree(ints("split_feature"), flts("threshold"), ints("decision_type"), ints("left_child"),
                               ints("right_child"), flts("leaf_value"), nl))
            cur.clear()

        in_tree = False
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("feature_names=") and not names:
                names = line.split("=", 1)[1].split()
            elif line.startswith("Tree="):
                flush()
                in_tree = True
                cur["_"] = "1"
            elif line.startswith("end of trees"):
                flush()
                break
            elif in_tree and "=" in line:
                k, _, v = line.partition("=")
                cur[k] = v
        flush()
        if not trees:
            raise ValueError("model has no trees")
        return cls(trees, names)

    def predict_one(self, x: Sequence[float]) -> float:
        s = 0.0
        for t in self.trees:
            if t.num_leaves <= 1:
                s += t.leaf_value[0] if t.leaf_value else 0.0
                continue
            n = 0
            sf, th, dt, lc, rc = t.split_feature, t.threshold, t.decision_type, t.left, t.right
            while n >= 0:
                v = x[sf[n]]
                d = dt[n]
                missing = (d >> 2) & 3
                if missing == 1 and abs(v) <= 1e-35:
                    n = lc[n] if (d & 2) else rc[n]
                elif v <= th[n]:
                    n = lc[n]
                else:
                    n = rc[n]
            s += t.leaf_value[~n]
        return s

    def predict(self, xs: Sequence[Sequence[float]]) -> List[float]:
        """Scores of every row: vectorised with NumPy when importable (same arithmetic as :meth:`predict_one`)."""
        if len(xs) < 4:
            return [self.predict_one(x) for x in xs]
        try:
            import numpy as np
        except ImportError:  # pragma: no cover - numpy is optional
            return [self.predict_one(x) for x in xs]
        X = np.asarray(xs, dtype=np.float64)
        rows = np.arange(X.shape[0])
        total = np.zeros(X.shape[0], dtype=np.float64)
        for t in self._np_trees(np):
            if t is None:
                continue
            if isinstance(t, float):
                total += t
                continue
            sf, th, dl, mz, lc, rc, lv = t
            node = np.zeros(X.shape[0], dtype=np.int64)
            active = node >= 0
            while active.any():
                idx = np.nonzero(active)[0]
                nd = node[idx]
                v = X[rows[idx], sf[nd]]
                zero = mz[nd] & (np.abs(v) <= 1e-35)
                go_left = np.where(zero, dl[nd], v <= th[nd])
                node[idx] = np.where(go_left, lc[nd], rc[nd])
                active = node >= 0
            total += lv[~node]
        return total.tolist()

    def _np_trees(self, np):
        cache = getattr(self, "_np_cache", None)
        if cache is not None:
            return cache
        out = []
        for t in self.trees:
            if t.num_leaves <= 1:
                out.append(float(t.leaf_value[0]) if t.leaf_value else None)
                continue
            dt = np.asarray(t.decision_type, dtype=np.int64)
            out.append((np.asarray(t.split_feature, dtype=np.int64), np.asarray(t.threshold, dtype=np.float64),
                        (dt & 2) != 0, ((dt >> 2) & 3) == 1, np.asarray(t.left, dtype=np.int64),
                        np.asarray(t.right, dtype=np.int64), np.asarray(t.leaf_value, dtype=np.float64)))
        self._np_cache = out
        return out


# --------------------------------------------------------------------------------------------- model
@dataclass
class SelectorModel:
    ensemble: TreeEnsemble
    meta: Dict[str, Any]
    bags: Tuple[TreeEnsemble, ...] = ()

    @property
    def features(self) -> List[str]:
        return list(self.meta["features"])

    @property
    def vocab(self) -> Dict[str, List[str]]:
        return dict(self.meta.get("vocab", {}))

    def margin_for(self, cls: str) -> float:
        m = self.meta.get("margins", {})
        fitted = float(m.get(cls, m.get("default", SELECTOR_DEFAULT_MARGIN)))
        return max(fitted, float(self.meta.get("min_margin", SELECTOR_MIN_MARGIN)))

    def origin_margin(self, origin: str) -> float:
        """Margin for replacing the rule pick with a candidate of this origin (``library`` / ``neighbour``)."""
        o = origin.split(":", 1)[0]
        m = self.meta.get("margins", {})
        return float(m.get("origin:" + o, ORIGIN_MARGIN.get(o, 0.0)))

    def rows(self, fmt: str, family: str, batch: int, m: int, n: int, k: int,
             cands: Sequence[Tuple[Sequence[int], str, Mapping[str, Any]]]) -> List[List[float]]:
        names, vocab = self.features, self.vocab
        return [feature_vector(names, fmt, family, batch, m, n, k, cfg, path, flat, vocab=vocab)
                for cfg, path, flat in cands]

    def score_rows(self, xs: Sequence[Sequence[float]]) -> List[float]:
        return self.ensemble.predict(xs)

    @property
    def guard_enabled(self) -> bool:
        """The uncertainty guard: the sidecar ships bootstrap bags (``guard.bags``) and enables them."""
        return bool(self.bags) and bool(self.meta.get("guard", {}).get("enabled", True))

    @property
    def guard_min_gain(self) -> float:
        return float(self.meta.get("guard", {}).get("min_gain", 0.0))


#: hand-model constants the analytic features read (``splitk.predict_us``' calibration, the transpose model, the
#: MFMA peak, the library's lever set): a model is only valid with the values it was trained on. The sidecar records
#: their fingerprint; on a mismatch the model is not loaded (the library's own selection runs) unless
#: ``ROCKE_MXFP6_SELECTOR_ALLOW_DRIFT=1``.
ANALYTIC_SK = ("SEL_LAT_US", "SEL_RCU_MIN", "SEL_RCU_MAX", "SEL_HBM", "SEL_CU_FLOPS", "SEL_UNIT_US", "SEL_FIX_US",
               "SEL_FIX_TAG_US")
ANALYTIC_LIB = ("AM_TR_HBM_FRAC", "SB3_HBM_BPS", "SB3_LAUNCH_S", "MFMA_PEAK_TFS", "LEVERS")
DRIFT_ENV = "ROCKE_MXFP6_SELECTOR_ALLOW_DRIFT"
#: why the last load returned no model ("" when it loaded)
LOAD_STATUS = {"reason": ""}


def analytic_fingerprint() -> str:
    """Fingerprint of the hand-model constants the features depend on (:data:`ANALYTIC_SK`, :data:`ANALYTIC_LIB`)."""
    import hashlib

    from . import library as L
    from . import splitk as SK

    vals = [(n, repr(getattr(SK, n, None))) for n in ANALYTIC_SK] + [(n, repr(getattr(L, n, None))) for n in ANALYTIC_LIB]
    return hashlib.sha256(repr(vals).encode()).hexdigest()[:16]


def _model_dir() -> Path:
    env = os.environ.get(MODEL_DIR_ENV, "").strip()
    return Path(env) if env else MODEL_DIR


@lru_cache(maxsize=None)
def _load_cached(model_dir: str) -> Optional[SelectorModel]:
    base = Path(model_dir) / MODEL_STEM
    txt, meta = base.with_suffix(".model.txt"), base.with_suffix(".meta.json")
    if not (txt.is_file() and meta.is_file()):
        return None
    m = json.loads(meta.read_text())
    if m.get("feature_version") != FEATURE_VERSION or m.get("arch") != "gfx950":
        LOAD_STATUS["reason"] = f"feature version {m.get('feature_version')} / arch {m.get('arch')} not served"
        return None
    fp = m.get("analytic_fingerprint")
    if fp and fp != analytic_fingerprint() and os.environ.get(DRIFT_ENV, "").strip() not in ("1", "on", "true", "yes"):
        LOAD_STATUS["reason"] = (f"hand-model constants changed since training (fingerprint {fp} != "
                                 f"{analytic_fingerprint()}): retrain, or set {DRIFT_ENV}=1")
        return None
    ens = TreeEnsemble.from_text(txt.read_text())
    if ens.feature_names and ens.feature_names != list(m["features"]):
        raise ValueError(f"{txt}: feature names disagree with the sidecar")
    bags = []
    for nm in m.get("guard", {}).get("bags", ()):
        bp = Path(model_dir) / nm
        if not bp.is_file():
            raise ValueError(f"{bp}: bag named by the sidecar is missing")
        bags.append(TreeEnsemble.from_text(bp.read_text()))
    LOAD_STATUS["reason"] = ""
    return SelectorModel(ensemble=ens, meta=m, bags=tuple(bags))


def load_model() -> Optional[SelectorModel]:
    """The shipped model (or ``ROCKE_MXFP6_SELECTOR_MODEL_DIR``'s), None when there is none."""
    return _load_cached(str(_model_dir()))


def selector_enabled() -> bool:
    """``ROCKE_MXFP6_SELECTOR`` (0 / 1) if set; else the sidecar's ``default_on``; else :data:`SELECTOR_DEFAULT_ON`."""
    v = os.environ.get(SELECTOR_ENV, "").strip().lower()
    if v in ("0", "off", "false", "no"):
        return False
    if v in ("1", "on", "true", "yes"):
        return True
    m = load_model()
    if m is not None:
        return bool(m.meta.get("default_on", SELECTOR_DEFAULT_ON))
    return SELECTOR_DEFAULT_ON


# --------------------------------------------------------------------------------------------- candidates
#: one-step knob variants of a base ("neighbour" source); the sidecar's ``neighbour_levers`` narrows them (only
#: levers the training data covers are offered)
NEIGHBOUR_LEVERS: Tuple[Tuple[str, Tuple[Any, ...]], ...] = (
    ("sk_split", (1, 2, 3, 4, 6, 8, 16)),
    ("schedule", ("dp", "persistent")),
    ("epi_lds", (False, True)),
    ("b_aux", (-1, 2)),
    ("sk_map", ("grouped", "magic")),
)


def _library_candidates(m: int, n: int, k: int, batch: int, family: str, fmt: str,
                        configs: Optional[Sequence[Tuple[int, int, int]]] = None) -> List[Candidate]:
    """Every library config whose kernel runs the problem (``library._select_ranked``'s set, unranked), am: native
    and the transpose path of each config."""
    from . import library as L

    out: List[Candidate] = []
    ranked = L._select_ranked(m, n, k, batch, family, fmt, tuple(configs or L.LIBRARY))
    for _t, cfg, spec in ranked:
        if family != "am":
            out.append(Candidate(tuple(cfg), family, "native", spec, "library", L.AmPlan("native", spec)))
            continue
        for path in ("native", "transpose"):
            try:
                pl = L.am_plan(*cfg, fmt, m, n, k, batch, path=path)
            except ValueError:
                continue
            p = path if pl.path == "native" else ("c0c1" if getattr(pl.transpose, "store", "") == "c0c1" else "transpose")
            out.append(Candidate(tuple(cfg), family, p, pl.gemm, "library", pl))
    return out


def _variant_ok(spec: Any, m: int, n: int, k: int, batch: int) -> bool:
    from .gemm import runtime_problem_ok, validate_spec
    from .library import launch_k

    try:
        return bool(validate_spec(spec)[0]) and bool(runtime_problem_ok(spec, m, n, launch_k(spec, k), batch)[0])
    except Exception:  # noqa: BLE001 - a refused variant is simply not offered
        return False


def _neighbours(c: Candidate, levers: Sequence[Tuple[str, Tuple[Any, ...]]], m: int, n: int, k: int,
                batch: int) -> Iterable[Candidate]:
    for name, values in levers:
        if not hasattr(c.spec, name):
            continue
        if name.startswith("sk_") and c.spec.splitk == "none":
            continue
        if name == "schedule" and c.spec.splitk != "none":  # (split-K units keep their own unit map)
            continue
        for v in values:
            if getattr(c.spec, name) == v:
                continue
            try:
                s = replace(c.spec, **{name: v})
            except (TypeError, ValueError):
                continue
            if _variant_ok(s, m, n, k, batch):
                yield Candidate(c.cfg, c.family, c.path, s, f"neighbour:{name}", None)


def candidates(m: int, n: int, k: int, batch: int = 1, family: str = "ak", fmt: str = "e2m3", *,
               model: Optional[SelectorModel] = None, configs=None, neighbours: bool = True) -> List[Candidate]:
    """The ranked set: the library candidates and (``neighbours``) the sidecar levers' one-step variants of every
    library candidate (the model ranks the bases first when :data:`NEIGHBOUR_BASES` > 0)."""
    base = _library_candidates(m, n, k, batch, family, fmt, configs)
    out = list(base)
    if not neighbours or model is None:
        return out
    names = set(model.meta.get("neighbour_levers", ()))
    levers = [lv for lv in NEIGHBOUR_LEVERS if lv[0] in names]
    if not levers:
        return out
    seeds = base
    if NEIGHBOUR_BASES and len(base) > NEIGHBOUR_BASES:
        sc = _score(model, base, m, n, k, batch, family, fmt)
        seeds = [base[i] for i in sorted(range(len(base)), key=lambda i: sc[i])[:NEIGHBOUR_BASES]]
    seen = {c.key for c in out}
    for c in seeds:
        for v in _neighbours(c, levers, m, n, k, batch):
            if v.key not in seen:
                seen.add(v.key)
                out.append(v)
    return out


def _score(model: SelectorModel, cands: Sequence[Candidate], m: int, n: int, k: int, batch: int, family: str,
           fmt: str) -> List[float]:
    rows = model.rows(fmt, family, batch, m, n, k,
                      [(c.cfg, c.path, flat_of(c.spec, m, n, k, batch, c.path)) for c in cands])
    return model.score_rows(rows)


# --------------------------------------------------------------------------------------------- decision
@dataclass(frozen=True)
class Decision:
    pick: Candidate
    predicted: float  # model output of the pick (log time / roofline)
    rule_pick: Optional[Candidate]
    rule_predicted: Optional[float]
    ranked: Tuple[Tuple[float, Candidate], ...] = field(default=())
    cls: str = ""
    margin: float = 0.0
    reason: str = ""


def rank(m: int, n: int, k: int, batch: int = 1, family: str = "ak", fmt: str = "e2m3", *,
         model: Optional[SelectorModel] = None, configs=None, neighbours: bool = True
         ) -> List[Tuple[float, Candidate]]:
    """Every candidate with its predicted score (log time / roofline), best (lowest) first."""
    model = model if model is not None else load_model()
    if model is None:
        return []
    cands = candidates(m, n, k, batch, family, fmt, model=model, configs=configs, neighbours=neighbours)
    if not cands:
        return []
    sc = _score(model, cands, m, n, k, batch, family, fmt)
    order = sorted(range(len(cands)), key=lambda i: (sc[i], i))
    return [(sc[i], cands[i]) for i in order]


def _rule_candidate(m: int, n: int, k: int, batch: int, family: str, fmt: str, configs=None) -> Optional[Candidate]:
    from . import library as L

    try:
        cfg, plan = L.select_plan(m, n, k, batch, family, fmt, configs)
    except ValueError:
        return None
    p = "native" if plan.path == "native" else ("c0c1" if getattr(plan.transpose, "store", "") == "c0c1"
                                                else "transpose")
    return Candidate(tuple(cfg), family, p, plan.gemm, "rule", plan)


def decide(m: int, n: int, k: int, batch: int = 1, family: str = "ak", fmt: str = "e2m3", *,
           model: Optional[SelectorModel] = None, configs=None, neighbours: bool = True) -> Optional[Decision]:
    """The selector's decision (None: no model, or no candidate). The rule pick (``library.select_plan``) is kept
    unless the best candidate's predicted gain exceeds the class margin."""
    model = model if model is not None else load_model()
    if model is None:
        return None
    ranked = rank(m, n, k, batch, family, fmt, model=model, configs=configs, neighbours=neighbours)
    rule = _rule_candidate(m, n, k, batch, family, fmt, configs)
    if not ranked:
        return None
    best_s, best = ranked[0]
    cls = problem_class(batch, m, n, k)
    margin = max(model.margin_for(cls), model.origin_margin(best.origin))
    if rule is None:
        return Decision(best, best_s, None, None, tuple(ranked), cls, margin, "no rule pick")
    rs = next((s for s, c in ranked if c.key == rule.key), None)
    if rs is None:
        rs = _score(model, [rule], m, n, k, batch, family, fmt)[0]
    on = model.meta.get("enabled_classes")
    if on is not None and cls not in on:
        return Decision(rule, rs, rule, rs, tuple(ranked), cls, margin, f"keep rule pick (class {cls} not enabled)")
    if best.key == rule.key or rs - best_s <= margin:
        return Decision(rule, rs, rule, rs, tuple(ranked), cls, margin,
                        f"keep rule pick (class {cls}, gain {rs - best_s:.4f} <= margin {margin})")
    if model.guard_enabled:
        xs = model.rows(fmt, family, batch, m, n, k, [(c.cfg, c.path, flat_of(c.spec, m, n, k, batch, c.path))
                                                      for c in (rule, best)])
        gains = [b_[0] - b_[1] for b_ in (bag.predict(xs) for bag in model.bags)]
        if min(gains) <= model.guard_min_gain:
            return Decision(rule, rs, rule, rs, tuple(ranked), cls, margin,
                            f"keep rule pick (guard: bag gains {', '.join(f'{g:.4f}' for g in gains)}; predicted "
                            f"gain {rs - best_s:.4f} > margin {margin} ({cls}))")
    return Decision(best, best_s, rule, rs, tuple(ranked), cls, margin,
                    f"predicted gain {rs - best_s:.4f} > margin {margin} ({cls})")


def plan_of(c: Candidate, m: int, n: int, k: int, batch: int, fmt: str):
    """The ``library.AmPlan`` that runs candidate ``c``."""
    from . import library as L

    if c.plan is not None and c.plan.gemm is c.spec:
        return c.plan
    if c.path == "native":
        return L.AmPlan("native", c.spec)
    base = L.am_plan(*c.cfg, fmt, m, n, k, batch, path="transpose")
    return L.AmPlan("transpose", c.spec, base.transpose, base.chunk, base.predicted)


_DECISIONS: Dict[Tuple, Optional[Decision]] = {}
_DECISIONS_MAX = 4096


def decide_cached(m: int, n: int, k: int, batch: int = 1, family: str = "ak", fmt: str = "e2m3",
                  configs=None) -> Optional[Decision]:
    """:func:`decide` cached per problem (and model directory)."""
    key = (m, n, k, batch, family, fmt, tuple(configs) if configs else None, str(_model_dir()))
    if key not in _DECISIONS:
        if len(_DECISIONS) >= _DECISIONS_MAX:
            _DECISIONS.clear()
        _DECISIONS[key] = decide(m, n, k, batch, family, fmt, configs=configs)
    return _DECISIONS[key]


def select_plan(m: int, n: int, k: int, batch: int = 1, family: str = "ak", fmt: str = "e2m3", configs=None):
    """``library.select_plan`` with the learned selector in front when it is enabled (``ROCKE_MXFP6_SELECTOR``) and
    a model is shipped: (config, plan). Falls back to ``library.select_plan`` otherwise."""
    from . import library as L

    if selector_enabled():
        d = decide_cached(m, n, k, batch, family, fmt, configs=configs)
        if d is not None:
            return d.pick.cfg, plan_of(d.pick, m, n, k, batch, fmt)
    return L.select_plan(m, n, k, batch, family, fmt, configs)


def clear_cache() -> None:
    _load_cached.cache_clear()
    _DECISIONS.clear()
