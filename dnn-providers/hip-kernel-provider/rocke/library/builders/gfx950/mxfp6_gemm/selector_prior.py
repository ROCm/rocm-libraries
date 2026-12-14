# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The learned MXFP6 selector as a surrogate prior of rocKE's search engine (``rocke.dispatch.tuning.search``).

A search over one library config's knob space (``space.Mxfp6Space`` / ``libsearch.LibSpace``: decoded configs are
spec overrides on the base, plus the pseudo knobs ``lay`` (wave layout bundle) and ``rl_<lever>`` (direct-compiler
lever switches)) can rank candidates before it spends a compile or a GPU slot: :class:`SelectorPrior` predicts each
config's time on the search problem with the selector model (``selector_lgbm``: ``log(time / roofline)`` walked
without LightGBM). It satisfies the engine's ``Prior`` protocol (``predict(configs) -> times``, lower is better,
``nan`` for configs it cannot build), so it plugs into ``tune(..., prior=...)``, ``make_strategy`` (TPE / GP + EI
take a prior), ``surrogate.prior_ranked`` (pre-screen a pool) and ``PriorScale`` (``scale = "log"``: predictions are
times, compared as log ratios).

Design and the migration of the tile lanes onto the engine: notes/selector-port.md (project notes).
"""

from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["SelectorPrior", "config_fields"]

LEVER_PREFIX = "rl_"
PSEUDO = ("backend", "rust_levers", "lay")


def _apply_lay(fields: Dict[str, Any], lay: str) -> Dict[str, Any]:
    """``libsearch.apply_lay`` on a field dict."""
    m = re.fullmatch(r"(\d+)x(\d+)([pj])(v?)", lay)
    if not m:
        raise ValueError(f"bad layout bundle {lay!r}")
    wm, wn, fr, v = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
    prev = fields.get("frag_mode", "jit")
    fields.update(waves_m=wm, waves_n=wn, frag_mode="jit" if fr == "j" else "prefetch", acc_agpr=wm * wn <= 4,
                  acc_vgpr_spill=bool(v))
    if v:
        fields.update(acc_pin=False, persist_overlap=False)
    if fr == "j":
        fields["acq_slot"] = -1
    elif int(fields.get("acq_slot", -1)) < 0 and prev == "jit":
        fields["acq_slot"] = 0
    return fields


def config_fields(base: Any, config: Mapping[str, Any], base_levers: str) -> Tuple[Dict[str, Any], str]:
    """(every spec field, the lever set) of a search config: ``base`` (a spec) with the config's spec overrides, its
    layout bundle and its lever switches (``tune.levers_of`` semantics: switches on top of ``base_levers``)."""
    fields = dataclasses.asdict(base)
    for k, v in config.items():
        if k in fields and k not in PSEUDO:
            fields[k] = v
    if config.get("lay"):
        _apply_lay(fields, str(config["lay"]))
    lev = [x for x in str(config.get("rust_levers", base_levers) or "").replace("+", ",").split(",") if x]
    for k, v in config.items():
        if k.startswith(LEVER_PREFIX):
            nm = k[len(LEVER_PREFIX):]
            if v and nm not in lev:
                lev.append(nm)
            elif not v and nm in lev:
                lev.remove(nm)
    for x in str(fields.get("dlevers") or "").split(","):
        if x and x not in lev:
            lev.append(x)
    return fields, ",".join(lev)


class SelectorPrior:
    """Predicted seconds of search configs on one problem (the engine's ``Prior``).

    ``problem`` = (batch, M, N, K); ``cfg`` = the library config (MT0, MT1, DepthU); ``family`` the request's
    (``ak`` / ``am``); ``path`` the implementation (``native`` / ``transpose`` / ``c0c1``); ``base`` the spec the
    search's overrides apply to; ``base_levers`` the lever set the search's ``rl_*`` switches apply to (default: the
    library's ``LEVERS``). ``model``: a ``selector_lgbm.SelectorModel`` (default: the shipped one, loaded whether or
    not the selector is switched on). A config whose spec does not construct predicts ``nan`` (no opinion)."""

    scale = "log"

    def __init__(self, problem: Sequence[int], cfg: Sequence[int], family: str, fmt: str, base: Any, *,
                 path: str = "native", base_levers: Optional[str] = None, model: Any = None):
        from kernels.gfx950.mxfp6_gemm import library as L
        from kernels.gfx950.mxfp6_gemm import selector_lgbm as SEL

        self.problem = tuple(int(x) for x in problem)
        self.cfg = tuple(int(x) for x in cfg)
        self.family, self.fmt, self.path, self.base = family, fmt, path, base
        self.base_levers = L.LEVERS if base_levers is None else base_levers
        self.model = model if model is not None else SEL.load_model()
        if self.model is None:
            raise ValueError(f"no selector model ({SEL.LOAD_STATUS['reason'] or 'none shipped'})")
        b, m, n, k = self.problem
        self._roof = SEL.roof_seconds(fmt, b, m, n, k)

    def _row(self, config: Mapping[str, Any]) -> Optional[List[float]]:
        from kernels.gfx950.mxfp6_gemm import gemm as G
        from kernels.gfx950.mxfp6_gemm import selector_lgbm as SEL

        fields, lev = config_fields(self.base, config, self.base_levers)
        try:
            names = {f.name for f in dataclasses.fields(G.Mxfp6GemmSpec)}
            spec = G.Mxfp6GemmSpec(**{k: v for k, v in fields.items() if k in names})
        except (TypeError, ValueError):
            return None
        b, m, n, k = self.problem
        flat = SEL.flat_of(spec, m, n, k, b, self.path, levers=lev)
        return SEL.feature_vector(self.model.features, self.fmt, self.family, b, m, n, k, self.cfg, self.path, flat,
                                  vocab=self.model.vocab)

    def log_ratio(self, configs: Sequence[Mapping[str, Any]]) -> List[float]:
        """The model output (log of time over the problem's roofline) per config (``nan``: not constructible)."""
        rows = [self._row(c) for c in configs]
        ok = [r for r in rows if r is not None]
        sc = iter(self.model.score_rows(ok) if ok else [])
        return [next(sc) if r is not None else math.nan for r in rows]

    def predict(self, configs: Sequence[Mapping[str, Any]]) -> List[float]:
        return [self._roof * math.exp(v) if math.isfinite(v) else math.nan for v in self.log_ratio(configs)]
