# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`rocke.tiling.epilogue`: simulate a whole workgroup through `DirectStore` and `LdsStagedStore` and
check where every accumulator element lands in C. CPU only.

The simulator runs each thread's operations with plain integers. It records LDS writes, LDS reads
and global stores with the barrier segment they belong to, then replays the segments in order:
all writes of a segment, then all reads. A guard (`scf_if`) whose condition is false drops the
operations inside it.
"""

from __future__ import annotations

import contextlib

import pytest

from rocke.core.ir import F16
from rocke.tiling.epilogue import AccLayout, DirectStore, LdsStagedStore, Wave
from rocke.tiling.grid import WaveGrid


class Sim:
    def __init__(self, thread):
        self.thread, self.segment, self.mask = thread, 0, []
        self.events = []

    # integer ops
    def const_i32(self, v):
        return int(v)

    def add(self, a, b):
        return a + b

    def mul(self, a, b):
        return a * b

    def div(self, a, b):
        return a // b

    def mod(self, a, b):
        return a % b

    def cmp_lt(self, a, b):
        return a < b

    def cmp_ge(self, a, b):
        return a >= b

    @contextlib.contextmanager
    def scf_if(self, cond):
        self.mask.append(bool(cond))
        yield
        self.mask.pop()

    def _live(self):
        return all(self.mask)

    # data ops
    def vec_cast_f32_to(self, v, dtype):
        return v

    def sync_lds_only(self):
        self.segment += 1

    def smem_store_vN(self, lds, idx, v, n):
        if self._live():
            self.events.append(("w", self.segment, idx[0], list(v[:n])))

    def smem_load_vN(self, lds, idx, dtype, n):
        ref = ("r", self.thread, len(self.events))
        if self._live():
            self.events.append(("r", self.segment, idx, n, ref))
        return ref

    def global_store_vN(self, ptr, idx, v, n, align):
        if self._live():
            self.events.append(("g", self.segment, idx, v, n))


def run(epi, M, N, tile_m, tile_n, waves, m_macro, n_macro):
    wg = WaveGrid(*waves)
    warp_m, warp_n = tile_m // waves[0], tile_n // waves[1]
    acc = epi.acc
    sims = []
    for t in range(wg.threads):
        b = Sim(t)
        _w, lane, wm, wn = wg.coords(t)
        r16, g = acc.lane_coords(b, lane)
        res = [
            [(t, i, e) for e in range(acc.per_lane)]
            for i in range(acc.m_sub * acc.n_sub)
        ]
        w = Wave(wm, wn, warp_m, warp_n, r16, g)
        if isinstance(epi, LdsStagedStore):
            epi.emit(b, "C", "lds", res, m_macro, n_macro, t, w)
        else:
            epi.emit(b, "C", res, m_macro, n_macro, w)
        sims.append(b)
    lds, reads, C = {}, {}, {}
    segments = max(s.segment for s in sims) + 1
    for seg in range(segments):
        for s in sims:
            for ev in s.events:
                if ev[0] == "w" and ev[1] == seg:
                    for k, val in enumerate(ev[3]):
                        lds[ev[2] + k] = val
        for s in sims:
            for ev in s.events:
                if ev[0] == "r" and ev[1] == seg:
                    reads[ev[4]] = [lds.get(ev[2] + k) for k in range(ev[3])]
        for s in sims:
            for ev in s.events:
                if ev[0] == "g" and ev[1] == seg:
                    vals = reads[ev[3]] if isinstance(ev[3], tuple) else ev[3]
                    for k in range(ev[4]):
                        C.setdefault(ev[2] + k, []).append(vals[k])
    return C, wg, warp_m, warp_n


def expected(M, N, wg, warp_m, warp_n, acc, m_macro, n_macro):
    """Element `(thread, acc index, e)` -> C index `n * M + m`, for the elements inside C."""
    out = {}
    for t in range(wg.threads):
        _w, lane, wm, wn = wg.coords(t)
        for mi in range(acc.m_sub):
            for nj in range(acc.n_sub):
                for e in range(acc.per_lane):
                    m = m_macro + wm * warp_m + mi * 16 + 4 * (lane // 16) + e
                    n = n_macro + wn * warp_n + nj * 16 + lane % 16
                    if m < M and n < N:
                        out[n * M + m] = (t, mi * acc.n_sub + nj, e)
    return out


CASES = [
    # M, N, tile_m, tile_n, waves, origin (m, n), lds_elems (sets the pass count)
    (256, 256, 128, 128, (2, 2), (0, 0), 1 << 15),  # one pass
    (256, 256, 128, 128, (2, 2), (128, 128), 16384),  # two passes
    (512, 512, 256, 256, (4, 2), (256, 0), 32768),  # three passes
    (208, 144, 128, 128, (2, 2), (128, 128), 16384),  # ragged M and N
    (208, 144, 128, 128, (2, 2), (0, 0), 16384),  # interior tile of a ragged problem
    (208, 144, 128, 128, (2, 2), (128, 0), 32768),  # ragged M only, one pass
]


@pytest.mark.parametrize("mover", ["lds", "direct"])
@pytest.mark.parametrize("M,N,tile_m,tile_n,waves,origin,lds_elems", CASES)
def test_every_c_element_gets_its_accumulator_once(
    mover, M, N, tile_m, tile_n, waves, origin, lds_elems
):
    acc = AccLayout(tile_m // waves[0] // 16, tile_n // waves[1] // 16)
    ragged = bool(M % tile_m or N % tile_n)
    threads = waves[0] * waves[1] * 64
    if mover == "lds":
        epi = LdsStagedStore(acc, M, N, F16, ragged, tile_m, tile_n, lds_elems, threads)
    else:
        epi = DirectStore(acc, M, N, F16, ragged)
    C, wg, warp_m, warp_n = run(epi, M, N, tile_m, tile_n, waves, *origin)
    want = expected(M, N, wg, warp_m, warp_n, acc, *origin)
    assert all(0 <= idx < M * N for idx in C), "a store outside C"
    assert {
        idx: len(v) for idx, v in C.items() if len(v) != 1
    } == {}, "an element stored twice"
    assert {idx: v[0] for idx, v in C.items()} == want


def test_the_movers_refuse_partial_atoms():
    acc = AccLayout(4, 4)
    with pytest.raises(ValueError, match="multiples of 16"):
        DirectStore(acc, 200, 144, F16, True)
    with pytest.raises(ValueError, match="multiples of 16"):
        LdsStagedStore(acc, 208, 150, F16, True, 128, 128, 16384, 256)


def test_guard_conditions_nest_like_the_hand_written_kernels():
    """A callable condition is emitted inside the `scf_if` of the one before it (the K32 and K64
    controls nest `n < N` inside `m < M`); the compare order changes the branch code LLVM emits.
    """
    from rocke.tiling.epilogue import _guarded

    log = []

    class B:
        @contextlib.contextmanager
        def scf_if(self, cond):
            log.append(("if", cond))
            yield
            log.append("end")

    def cond(name):
        def make():
            log.append(name)
            return name

        return make

    _guarded(B(), [cond("m"), cond("n")], lambda: log.append("body"))
    assert log == ["m", ("if", "m"), "n", ("if", "n"), "body", "end", "end"]
