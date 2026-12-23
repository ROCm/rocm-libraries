# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Regime caps of the sampled GEMM space and the per-cell sampler that draws inside them.

Both come from a caps file (TW_SHAPE_CAPS=<path>; unset, nothing here is used): the caps and the kernel groups of
the pool (MT_M, MT_N, DepthU, cluster dims, occupancy, argument layout, asserted M / N multiples, kernels).

A shape is inside the caps when
    max(M, N) <= both_large_max_dim    when min(M, N) > both_large_min (both large); in the transition band
                                       (band_short_max set) the long side may reach band_long_max while the
                                       short side is at most band_short_max (`in_band`)
    M <= m_cap(N), N <= n_cap(M)       otherwise (skinny): the last partial wave of every kernel the shape leaves
                                       competitive is at most eps of its time
    M * N * B <= mn_cap
    B <= b_cap(M, N)                   batch_cap_mode waves: the same wave rule for batches of small matrices;
                                       hard: b_cap_hard (the wave rule's largest value, one-tile matrices) for every
                                       M, N (the run's batched filter bounds the rest)
    K <= k_cap(M, N, B)                k_steady (the fixed per-tile cost is at most eps), or, where a competing kernel
                                       splits K (fewer tiles than CUs), its largest split x k_steady (split_mode
                                       per_part: every part of K reaches the steady state) or split_margin x
                                       min_chunk x its largest split x DepthU (saturation: the host's split stops
                                       growing at min_chunk iterations per part)
A kernel competes at (M, N) when its tile fill is at least compete_fill x the best fill.

`synthesize` draws one cell's shapes: strata over log2(M*N) (the wave coordinate of every kernel, shifted by its
tile area and occupancy), log2(M / N) (aspect) and the position of log2 K between the cell's K floor and the shape's
K cap (the iteration coordinate of every DepthU), log-uniform inside each stratum; M, N and K are then moved onto a
tile-size multiple, one past or one short of it, or left where they fell (tails), and B is a power of two or not.
From the candidates each stratum keeps its share, chosen greedily for the (kernel group, edge-case bucket) pairs the
cell has not covered yet (`buckets`). The output is in pick order, round robin over the strata, so any prefix of it
is stratified.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

ShapeTuple = Tuple[int, int, int, int]
ENV = "TW_SHAPE_CAPS"

# Edge-case families and their bucket counts (`buckets`).
FAMILIES = (
    ("tail_m", 6),      # M < MT_M | M % MT_M == 0 | tail in (0, 1/4], (1/4, 1/2], (1/2, 3/4], (3/4, 1) of MT_M
    ("tail_n", 6),
    ("waves", 9),       # tiles / wave slots: < 1/16, < 1/4, < 1, < 2, < 4, < 8, < 16, < rounds_sat, >= rounds_sat
    ("wave_fill", 4),   # last wave (>= 1 wave): full, <= 1/3, <= 2/3, < 1
    ("cluster", 16),    # (tM mod Cm, tN mod Cn) of a clustered kernel
    ("k_iters", 10),    # K < DU, I = 1, 2, 3, 4-7, 8-15, 16-31, 32-63, 64 to k_steady / DU, beyond
    ("k_tail", 5),      # K % DU: 0, (0, 1/4], (1/4, 1/2], (1/2, 3/4], (3/4, 1) of DU
    ("split", 9),       # fewer tiles than CUs: (tree only | parallel possible) x (I < 8, tree-limited,
                        # parallel-limited, saturated at min_chunk x F_max), or no split at all
    ("split_parity", 2),  # clustered kernel, tree-limited split: I even / odd (equal K chunks per block)
    ("batch", 7),       # B 1, 2-3, 4-15, 16-63, 64-255, 256-1023, >= 1024
    ("k_align", 4),     # K odd, 2 mod 4 (4 B rows), 4 mod 8 (8 B rows), 0 mod 8
    ("mn_align", 4),    # (M % 8 == 0, N % 8 == 0)
)
N_FAM = len(FAMILIES)
NB_MAX = max(nb for _, nb in FAMILIES)
WEIGHTS = np.array([1.0 / nb for _, nb in FAMILIES])
_TREE_FRACS = np.array([16, 12, 8, 6, 4, 3, 2, 1])


def _cdiv(a, b):
    return -(-a // b)


class Caps:
    def __init__(self, doc: Dict[str, Any], path: Optional[str] = None, sha256: Optional[str] = None) -> None:
        self.doc = doc
        self.path = path
        self.sha256 = sha256
        self.eps = float(doc["eps"])
        self.rounds_sat = int(doc["rounds_sat"])
        self.min_chunk = int(doc["min_chunk"])
        self.split_margin = int(doc["split_margin"])
        self.compete = float(doc["compete_fill"])
        self.n_cu = int(doc["n_cu"])
        # The tree split takes the largest factor of _TREE_FRACS whose tiles still fit the CUs.
        self.tree_edges = self.n_cu // _TREE_FRACS[:-1]
        self.flag_elements = int(doc.get("flag_elements", 2048))
        self.mn_cap = int(doc["mn_cap"])
        self.both_min = int(doc.get("both_large_min", 0))
        self.both_max = int(doc.get("both_large_max_dim", 0))
        self.band_short = int(doc.get("band_short_max", 0))
        self.band_long = int(doc.get("band_long_max", 0))
        self.band_share = float(doc.get("band_share", 0.0))
        self.split_mode = str(doc.get("split_mode", "saturation"))
        self.batch_mode = str(doc.get("batch_cap_mode", "waves"))
        self.k_steady = int(doc["k_steady"])
        self.k_cap_hard = int(doc["k_cap_hard"])
        self.m_cap_hard = int(doc["m_cap_hard"])
        self.b_cap_hard = int(doc["b_cap_hard"])
        self.mt_m_values = [int(v) for v in doc["mt_m_values"]]
        self.mt_n_values = [int(v) for v in doc["mt_n_values"]]
        self.du_values = [int(v) for v in doc["du_values"]]
        g = np.array(doc["kernel_groups"], dtype=np.int64)
        cols = doc["group_columns"]
        self.groups = g
        for i, c in enumerate(cols):
            setattr(self, "g_" + c, g[:, i])
        self.g_c = self.g_cm * self.g_cn
        self.g_area = self.g_mt_m * self.g_mt_n
        self.g_isat = np.maximum(1, self.k_steady // self.g_du)
        self.n_groups = len(g)
        # A shape off every kernel's asserted multiples matches no kernel of the pool.
        self.m_mult = max(1, int(doc.get("m_mult", 1) or 1))
        self.n_mult = max(1, int(doc.get("n_mult", 1) or 1))
        self.k_mult = max(1, int(doc.get("k_mult", 1) or 1))

    @classmethod
    def load(cls, path: str) -> "Caps":
        raw = Path(path).read_bytes()
        return cls(json.loads(raw), str(path), hashlib.sha256(raw).hexdigest())

    def record(self) -> Dict[str, Any]:
        rec = {"path": self.path, "sha256": self.sha256, "version": self.doc.get("version"),
               "mn_cap": self.mn_cap, "k_steady": self.k_steady, "k_cap_hard": self.k_cap_hard,
               "m_cap_hard": self.m_cap_hard, "b_cap_hard": self.b_cap_hard, "eps": self.eps}
        if self.band_short:
            rec.update(band_short_max=self.band_short, band_long_max=self.band_long, band_share=self.band_share)
        return rec

    # ── the host's split factor at saturation, every group, a batch of shapes ────────────────────────────────
    def fmax(self, tM: np.ndarray, tN: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Split factor TensileLite's Stream-K launch gives at saturation (many divisible K iterations), for the
        pool's kernels (static non-atomic Stream-K with per-tile extra iterations, uniform summation order on, ample
        workspace): lib/hipblaslt_launch.py in closed form; 1 = no split."""
        T = tM * tN * b
        tree = _TREE_FRACS[np.searchsorted(self.tree_edges, T, side="left")]
        Ts = np.maximum(T, 1)
        nonc = np.where(T <= 64, self.n_cu // Ts, tree)
        c = self.g_c
        blocks = _cdiv(tM, self.g_cm) * _cdiv(tN, self.g_cn) * b
        pmax = np.minimum(self.n_cu * self.g_occ, self.flag_elements) // c
        par = np.minimum(self.n_cu // Ts, pmax // blocks)
        gtree = np.minimum(np.maximum((T * tree) // c, blocks), pmax)
        ftree = np.where(tree >= 2, gtree // blocks, 1)
        clus = np.where((T <= 64) & (par >= 2), par, np.where(ftree >= 2, ftree, 1))
        F = np.where(self.g_layout == 0, nonc, clus)
        return np.where(T >= self.n_cu, 1, np.maximum(F, 1))

    def _tiles(self, m, n):
        m = np.asarray(m, dtype=np.int64)[..., None]
        n = np.asarray(n, dtype=np.int64)[..., None]
        return m, n, _cdiv(m, self.g_mt_m), _cdiv(n, self.g_mt_n)

    def _competing(self, m, n, tM, tN):
        fill = (m * n) / (tM * self.g_mt_m * tN * self.g_mt_n)
        return fill >= self.compete * fill.max(axis=-1, keepdims=True)

    def k_caps(self, m, n, b) -> np.ndarray:
        m, n, tM, tN = self._tiles(m, n)
        b = np.asarray(b, dtype=np.int64)[..., None]
        comp = self._competing(m, n, tM, tN)
        F = self.fmax(tM, tN, b)
        T = tM * tN * b
        if self.split_mode == "per_part":
            per = F * self.k_steady
        else:
            per = self.split_margin * self.min_chunk * F * self.g_du
        ks = np.where(comp & (T < self.n_cu) & (F >= 2), per, 0)
        return np.maximum(self.k_steady, ks.max(axis=-1))

    @lru_cache(maxsize=1 << 18)
    def k_cap(self, m: int, n: int, b: int = 1) -> int:
        return int(self.k_caps([m], [n], [b])[0])

    @lru_cache(maxsize=1 << 16)
    def m_cap(self, n: int) -> int:
        """M where every kernel competing at a skinny N has rounds_sat rounds."""
        tN = _cdiv(n, self.g_mt_n)
        fill = n / (tN * self.g_mt_n)
        comp = fill >= self.compete * fill.max()
        m = _cdiv(self.rounds_sat * self.n_cu * self.g_occ, tN) * self.g_mt_m
        return int(min(self.m_cap_hard, m[comp].max()))

    @lru_cache(maxsize=1 << 16)
    def n_cap(self, m: int) -> int:
        tM = _cdiv(m, self.g_mt_m)
        fill = m / (tM * self.g_mt_m)
        comp = fill >= self.compete * fill.max()
        nn = _cdiv(self.rounds_sat * self.n_cu * self.g_occ, tM) * self.g_mt_n
        return int(min(self.m_cap_hard, nn[comp].max()))

    @lru_cache(maxsize=1 << 18)
    def b_cap(self, m: int, n: int) -> int:
        if self.batch_mode == "hard":
            return self.b_cap_hard
        mm, nn, tM, tN = self._tiles([m], [n])
        comp = self._competing(mm, nn, tM, tN)[0]
        bb = _cdiv(self.rounds_sat * self.n_cu * self.g_occ, (tM * tN)[0])
        return int(min(self.b_cap_hard, bb[comp].max()))

    def in_band(self, m: int, n: int) -> bool:
        """Inside the transition band of the both-large cap: both sides above both_large_min, the short one at
        most band_short_max and the long one at most band_long_max."""
        return bool(self.band_short) and self.both_min < min(m, n) <= self.band_short and max(m, n) <= self.band_long

    def band_boxes(
        self, box: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]
    ) -> List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]]:
        """The parts of `box` ((M lo, hi), (N lo, hi), (K lo, hi)) in the transition band beyond the both-large
        cap: M short (in (both_large_min, band_short_max]) and N long (in (both_large_max_dim, band_long_max]),
        then the other way round; none without a band."""
        if not (self.band_short and self.both_max):
            return []
        (mlo, mhi), (nlo, nhi), kk = box
        s_lo, s_hi = self.both_min + 1, self.band_short
        l_lo, l_hi = self.both_max + 1, min(self.band_long, self.m_cap_hard)
        out = []
        for (a_lo, a_hi), (b_lo, b_hi), m_short in (((mlo, mhi), (nlo, nhi), True), ((nlo, nhi), (mlo, mhi), False)):
            short, long_ = (max(a_lo, s_lo), min(a_hi, s_hi)), (max(b_lo, l_lo), min(b_hi, l_hi))
            if short[0] <= short[1] and long_[0] <= long_[1]:
                out.append((short, long_, kk) if m_short else (long_, short, kk))
        return out

    def within(self, m: int, n: int, k: int, b: int = 1) -> bool:
        if m % self.m_mult or n % self.n_mult or k % self.k_mult:
            return False
        if m * n * b > self.mn_cap:
            return False
        if self.both_max and min(m, n) > self.both_min:
            if max(m, n) > self.both_max and not self.in_band(m, n):
                return False
        elif m > self.m_cap(n) or n > self.n_cap(m):
            return False
        if b > 1 and b > self.b_cap(m, n):
            return False
        return k <= self.k_cap(m, n, b)

    # ── edge-case buckets ────────────────────────────────────────────────────────────────────────────────────
    def buckets(self, shapes: Sequence[ShapeTuple]) -> np.ndarray:
        """int8 (shapes, groups, families): the bucket of every family (FAMILIES) a shape hits for every kernel
        group, -1 where the family does not apply or the group's kernels do not take the shape (asserted M / N
        multiples)."""
        a = np.asarray(shapes, dtype=np.int64).reshape(-1, 4)
        m, n, k, b = (a[:, i:i + 1] for i in range(4))
        G = self
        tM, tN = _cdiv(m, G.g_mt_m), _cdiv(n, G.g_mt_n)
        T = tM * tN * b
        out = np.full((len(a), G.n_groups, N_FAM), -1, dtype=np.int8)

        def tail(v, mt):
            r = v % mt
            return np.where(v < mt, 0, np.where(r == 0, 1, 1 + np.minimum(4, _cdiv(4 * r, mt))))

        out[..., 0] = tail(m, G.g_mt_m)
        out[..., 1] = tail(n, G.g_mt_n)
        c = G.g_c
        blocks = _cdiv(tM, G.g_cm) * _cdiv(tN, G.g_cn) * b
        slots = np.maximum(1, (G.n_cu * G.g_occ) // c)
        W = np.where(c == 1, T / (G.n_cu * G.g_occ), blocks / slots)
        edges = np.array([1 / 16, 1 / 4, 1, 2, 4, 8, 16, G.rounds_sat])
        out[..., 2] = np.searchsorted(edges, W, side="right")
        frac = W - np.floor(W)
        fill = np.where(frac == 0, 0, np.where(frac <= 1 / 3, 1, np.where(frac <= 2 / 3, 2, 3)))
        out[..., 3] = np.where(W >= 1, fill, -1)
        cl = (tM % G.g_cm) * G.g_cn + (tN % G.g_cn)
        out[..., 4] = np.where(c > 1, cl, -1)
        I = _cdiv(k, G.g_du)
        ki = np.select([k < G.g_du, I == 1, I == 2, I == 3, I < 8, I < 16, I < 32, I < 64, I < G.g_isat],
                       [0, 1, 2, 3, 4, 5, 6, 7, 8], 9)
        out[..., 5] = ki
        r = k % G.g_du
        out[..., 6] = np.where(r == 0, 0, 1 + np.minimum(3, (4 * r - 1) // G.g_du))
        F = G.fmax(tM, tN, b)
        par = T <= 64
        state = np.where(I < G.min_chunk, 0, np.where(I >= G.min_chunk * F, 3, np.where(par & (I >= 64), 2, 1)))
        sp = np.where(F >= 2, par * 4 + state, 8)
        out[..., 7] = np.where(T < G.n_cu, sp, -1)
        out[..., 8] = np.where((T < G.n_cu) & (F >= 2) & (state == 1) & (c > 1), I % 2, -1)
        bb = np.select([b == 1, b < 4, b < 16, b < 64, b < 256, b < 1024], [0, 1, 2, 3, 4, 5], 6)
        out[..., 9] = np.broadcast_to(bb, T.shape)
        ka = np.where(k % 2 == 1, 0, np.where(k % 4 == 2, 1, np.where(k % 8 == 4, 2, 3)))
        out[..., 10] = np.broadcast_to(ka, T.shape)
        out[..., 11] = np.broadcast_to((m % 8 == 0) * 2 + (n % 8 == 0), T.shape)
        ok = (m % G.g_m_mult == 0) & (n % G.g_n_mult == 0)
        out[~ok] = -1
        return out

    # ── the per-cell sampler ─────────────────────────────────────────────────────────────────────────────────
    def synthesize(
        self,
        box: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
        batched: bool,
        n: int,
        rng: random.Random,
        accepts,
        n_strata: int = 1,
        excluded: Optional[Set[ShapeTuple]] = None,
        oversample: int = 4,
        batched_max_dim: Optional[int] = None,
        band: bool = False,
    ) -> List[ShapeTuple]:
        """Up to `n` distinct shapes in `box` ((M lo, hi), (N lo, hi), (K lo, hi)), B 1 or (`batched`) in
        [2, b_cap], each accepted by `accepts(m, n, k, b)` (the run's filter, caps included) and none in
        `excluded`; in pick order (module docstring). `batched_max_dim` bounds M, N and K of a batched draw, as
        the filter does. With `band`, `box` is a part of the transition band (`band_boxes`) and is not clipped
        to both_large_max_dim."""
        if n <= 0:
            return []
        (mlo, mhi), (nlo, nhi), (klo, khi) = box
        mhi, nhi = min(mhi, self.m_cap_hard), min(nhi, self.m_cap_hard)
        khi = min(khi, self.k_cap_hard)
        if batched and batched_max_dim:
            mhi, nhi, khi = min(mhi, batched_max_dim), min(nhi, batched_max_dim), min(khi, batched_max_dim)
        if self.both_max and mlo > self.both_min and nlo > self.both_min and not band:
            mhi, nhi = min(mhi, self.both_max), min(nhi, self.both_max)
        if mlo > mhi or nlo > nhi or klo > khi:
            return []
        excluded = excluded or set()
        lm0, lm1, ln0, ln1 = math.log2(mlo), math.log2(mhi), math.log2(nlo), math.log2(nhi)
        u0, u1 = lm0 + ln0, min(lm1 + ln1, math.log2(self.mn_cap))
        a0, a1 = lm0 - ln1, lm1 - ln0
        if u0 > u1:
            return []
        s = max(1, int(n_strata))

        def cut(lo, hi, i):
            return lo + (hi - lo) * i / s, lo + (hi - lo) * (i + 1) / s

        boxes = [(cut(u0, u1, i), cut(a0, a1, j), cut(0.0, 1.0, kk)) for i in range(s) for j in range(s) for kk in range(s)]
        quotas = _split_evenly(n, len(boxes), rng)
        seen: Set[ShapeTuple] = set()
        cands: List[List[ShapeTuple]] = [[] for _ in boxes]
        for bi, ((ua, ub), (aa, ab), (wa, wb)) in enumerate(boxes):
            want = max(8, oversample * quotas[bi]) if quotas[bi] > 0 else oversample
            tries = 0
            while len(cands[bi]) < want and tries < 60 * want:
                tries += 1
                u, a = rng.uniform(ua, ub), rng.uniform(aa, ab)
                M = int(round(2.0 ** ((u + a) / 2)))
                N = int(round(2.0 ** ((u - a) / 2)))
                if not (mlo <= M <= mhi and nlo <= N <= nhi):
                    continue
                M = _dither(M, mlo, mhi, self.mt_m_values, rng)
                N = _dither(N, nlo, nhi, self.mt_n_values, rng)
                M, N = _snap(M, mlo, mhi, self.m_mult), _snap(N, nlo, nhi, self.n_mult)
                if M is None or N is None:
                    continue
                B = 1
                if batched:
                    bcap = min(self.b_cap(M, N), self.mn_cap // (M * N))
                    if bcap < 2:
                        continue
                    B = int(round(2.0 ** rng.uniform(1.0, math.log2(bcap))))
                    if rng.random() < 0.5:
                        B = 1 << int(round(math.log2(B)))
                    B = max(2, min(B, bcap))
                kc = min(khi, self.k_cap(M, N, B))
                if kc < klo:
                    continue
                w = rng.uniform(wa, wb)
                K = int(round(2.0 ** (math.log2(klo) + w * (math.log2(kc) - math.log2(klo)))))
                K = _dither(K, klo, kc, self.du_values if K >= 64 else [2, 4, 8, 16, 32], rng)
                K = _snap(K, klo, kc, self.k_mult)
                if K is None:
                    continue
                shape = (M, N, K, B)
                if shape in seen or shape in excluded or not accepts(M, N, K, B):
                    continue
                seen.add(shape)
                cands[bi].append(shape)
        return self._select(cands, quotas, n)

    def _select(self, cands: List[List[ShapeTuple]], quotas: List[int], n: int) -> List[ShapeTuple]:
        """Lazy greedy over the strata, round robin: each pick is the candidate of its stratum that hits the most
        (group, family, bucket) keys the cell has not covered yet, families weighted 1 / buckets."""
        flat = [(bi, s) for bi, cs in enumerate(cands) for s in cs]
        if not flat:
            return []
        bk = self.buckets([s for _, s in flat]).astype(np.int16)
        covered = np.zeros((self.n_groups, N_FAM, NB_MAX), dtype=bool)
        gi = np.arange(self.n_groups)[:, None]
        fi = np.arange(N_FAM)[None, :]

        def gain(j):
            idx = bk[j]
            cov = covered[gi, fi, np.maximum(idx, 0)]
            return float((((~cov) & (idx >= 0)) * WEIGHTS).sum())

        valid0 = bk >= 0
        g0 = (valid0 * WEIGHTS).sum(axis=(1, 2))
        heaps: List[List[Tuple[float, int]]] = [[] for _ in cands]
        for j, (bi, _) in enumerate(flat):
            heaps[bi].append((-g0[j], j))
        for h in heaps:
            heapq.heapify(h)
        left = [q for q in quotas]
        # a stratum without candidates hands its share to the others, in order
        spare = sum(q for q, h in zip(left, heaps) if not h)
        left = [q if h else 0 for q, h in zip(left, heaps)]
        out: List[ShapeTuple] = []
        while len(out) < n:
            progressed = False
            for bi in range(len(heaps)):
                if len(out) >= n:
                    break
                h = heaps[bi]
                if not h:
                    spare += left[bi]
                    left[bi] = 0
                    continue
                if left[bi] <= 0:
                    if spare <= 0:
                        continue
                    spare -= 1
                    left[bi] += 1
                while True:
                    negg, j = heapq.heappop(h)
                    g = gain(j)
                    if not h or g >= -h[0][0] - 1e-12:
                        break
                    heapq.heappush(h, (-g, j))
                idx = bk[j]
                v = idx >= 0
                covered[np.nonzero(v)[0], np.nonzero(v)[1], idx[v]] = True
                out.append(flat[j][1])
                left[bi] -= 1
                progressed = True
            if not progressed:
                break
        return out


def _split_evenly(total: int, n_parts: int, rng: random.Random) -> List[int]:
    base, extra = divmod(total, n_parts)
    quotas = [base] * n_parts
    for i in rng.sample(range(n_parts), extra):
        quotas[i] += 1
    return quotas


def _dither(v: int, lo: int, hi: int, sizes: Sequence[int], rng: random.Random) -> int:
    """`v` moved onto a multiple of one of `sizes` (30 %), one past such a multiple (10 %), one short of one (5 %),
    or left where it fell (55 %: every tail of every tile size equally likely); `v` when the move leaves [lo, hi]."""
    r = rng.random()
    if r >= 0.45:
        return v
    fit = [t for t in sizes if t <= max(v, 1)] or [sizes[0]]
    t = rng.choice(fit)
    q = max(1, int(round(v / t)))
    w = q * t if r < 0.30 else (q * t + 1 if r < 0.40 else q * t - 1)
    return w if lo <= w <= hi else v


def _snap(v: int, lo: int, hi: int, q: int) -> Optional[int]:
    """`v` moved to the nearest multiple of `q` inside [lo, hi]; None when [lo, hi] holds none."""
    if q <= 1:
        return v
    a, z = -(-lo // q) * q, (hi // q) * q
    if a > z:
        return None
    return max(a, min(z, int(round(v / q)) * q))


_CAPS: Optional[Caps] = None
_LOADED = False
EXCLUDED: Set[ShapeTuple] = set()


def active() -> Optional[Caps]:
    """The caps of TW_SHAPE_CAPS, loaded once; None when the variable is unset or empty."""
    global _CAPS, _LOADED
    if not _LOADED:
        p = os.environ.get(ENV, "").strip()
        _CAPS = Caps.load(p) if p else None
        _LOADED = True
    return _CAPS


def set_excluded(shapes: Iterable[ShapeTuple]) -> None:
    """The held-out GEMMs no draw may produce (stage01 sets them before it samples)."""
    EXCLUDED.clear()
    EXCLUDED.update(tuple(int(v) for v in s) for s in shapes)
