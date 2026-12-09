# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""F8 (attention-forward) atoms, step 3: `RowReduce`, `Elementwise`, `OnlineSoftmax`, `AccToOperand`,
`CausalMask`. CPU only.

`Wave` is a numeric builder for one wave: each value is an array of 64 lanes, and `warp_shuffle_xor`
moves data between lanes. The tests put a score matrix `S[key, query]` into the accumulator layout,
run the atoms, and compare with a direct NumPy computation.
"""

from __future__ import annotations

import numpy as np
import pytest

from rocke.core.ir import F16, F32
from rocke.tiling.copy import _k_swap23_int
from rocke.tiling.epilogue import AccLayout, Elementwise
from rocke.tiling.mma_atom import AccToOperand, MmaAtom
from rocke.tiling.predicate import CausalMask
from rocke.tiling.reduce import RowReduce
from rocke.tiling.softmax import OnlineSoftmax

LANES = np.arange(64)


class Wave:
    """One wave of 64 lanes. A value is a NumPy array of 64 entries (or a list for a vector)."""

    def const_i32(self, v):
        return np.full(64, int(v), dtype=np.int64)

    def const_f32(self, v):
        return np.full(64, v, dtype=np.float32)

    def _i(self, a):
        return np.broadcast_to(np.asarray(a, dtype=np.int64), (64,))

    def add(self, a, b):
        return self._i(a) + self._i(b)

    def sub(self, a, b):
        return self._i(a) - self._i(b)

    def mul(self, a, b):
        return self._i(a) * self._i(b)

    def div(self, a, b):
        return self._i(a) // self._i(b)

    def mod(self, a, b):
        return self._i(a) % self._i(b)

    def cmp_le(self, a, b):
        return self._i(a) <= self._i(b)

    def cmp_ne(self, a, b):
        return self._i(a) != self._i(b)

    def fcmp(self, pred, a, b):
        return {"ole": np.less_equal, "ogt": np.greater}[pred](a, b)

    def select(self, c, a, b):
        return np.where(c, a, b)

    def fmax(self, a, b):
        return np.maximum(a, b).astype(np.float32)

    def fadd(self, a, b):
        return (np.float32(1) * a + b).astype(np.float32)

    def fsub(self, a, b):
        return (np.float32(1) * a - b).astype(np.float32)

    def fmul(self, a, b):
        return (np.float32(1) * a * b).astype(np.float32)

    def fma(self, a, b, c):
        return (np.float64(a) * b + c).astype(np.float32)

    def fneg(self, a):
        return -a

    def exp2(self, a):
        return np.exp2(a).astype(np.float32)

    exp2_fast = exp2

    def rcp(self, a):
        return (np.float32(1) / a).astype(np.float32)

    def wave_all(self, a):
        return np.full(64, int(np.all(a)), dtype=np.int64)

    def warp_shuffle_xor(self, v, mask):
        return v[LANES ^ mask]

    def vec_extract(self, v, i):
        return v[i]

    def vec_pack(self, elems, _t):
        return list(elems)

    def cast_f32_to(self, v, _t):
        return v.astype(np.float16)


def _acc32(target):
    k = 8 if target == "gfx942" else 16
    return AccLayout.for_atom(MmaAtom(target, F16, F16, F32, (32, 32, k), (32, 32)))


def _row32(lane, i):
    """The control row formula (`_mfma_32x32_c_row`); the column is `lane % 32`."""
    return (i // 4) * 8 + (lane // 32) * 4 + i % 4


def _load(acc, S, tiles):
    """`S[key, query]` (keys = tiles * 32, queries = 32) as `regs[t][r]` lane arrays, placed with the
    control formula (not with the atom's encoding)."""
    assert acc.atom == 32
    out = []
    for t in range(tiles):
        regs = []
        for r in range(acc.regs):
            v = np.zeros(64, dtype=np.float32)
            for lane in range(64):
                v[lane] = S[t * 32 + _row32(lane, r), lane % 32]
            regs.append(v)
        out.append(regs)
    return out


TARGETS = ["gfx942", "gfx950"]


# -- RowReduce --------------------------------------------------------------------------------------
def test_row_reduce_stages_from_the_layout():
    acc32 = _acc32("gfx950")
    acc16 = AccLayout.for_atom(MmaAtom("gfx950", F16, F16, F32, (16, 16, 32), (16, 16)))
    assert RowReduce(acc32, "max").stages == (32,)
    assert RowReduce(acc16, "sum", keep="row").stages == (1, 2, 4, 8)
    assert RowReduce(acc16, "sum", keep="col").stages == (16, 32)


@pytest.mark.parametrize("combine", ["max", "sum"])
def test_row_reduce_values(combine):
    acc = _acc32("gfx950")
    rng = np.random.default_rng(1)
    S = rng.integers(-8, 8, size=(64, 32)).astype(np.float32)
    regs = _load(acc, S, 2)
    flat = [v for t in regs for v in t]
    init = -1e30 if combine == "max" else 0.0
    got = RowReduce(acc, combine)(Wave(), flat, Wave().const_f32(init))
    want = S.max(axis=0) if combine == "max" else S.sum(axis=0)
    assert np.array_equal(got, want[LANES % 32])


def test_row_reduce_sum_keeps_the_fold_order():
    """Float data: the in-lane sum runs in the given order, then one xor-32 add (the control order)."""
    acc = _acc32("gfx942")
    rng = np.random.default_rng(4)
    S = (rng.normal(size=(64, 32)) * 1e3).astype(np.float32)
    flat = [v for t in _load(acc, S, 2) for v in t]
    got = RowReduce(acc, "sum")(Wave(), flat, Wave().const_f32(0.0))
    for lane in range(64):
        x = np.float32(0.0)
        for v in flat:
            x = np.float32(x + v[lane])
        y = np.float32(0.0)
        for v in flat:
            y = np.float32(y + v[lane ^ 32])
        assert got[lane] == np.float32(x + y)
    rev = RowReduce(acc, "sum")(Wave(), flat[::-1], Wave().const_f32(0.0))
    assert not np.array_equal(rev, got)  # the data is order-sensitive


# -- OnlineSoftmax ----------------------------------------------------------------------------------
@pytest.mark.parametrize("target", TARGETS)
def test_online_softmax_score_form(target):
    acc = _acc32(target)
    sm = OnlineSoftmax(acc)
    b = Wave()
    rng = np.random.default_rng(2)
    S = rng.normal(size=(64, 32)).astype(np.float32)
    m_i = rng.normal(size=32).astype(np.float32)[LANES % 32]
    m_new, alpha, skip = sm.step(b, _load(acc, S, 2), m_i, b.const_f32(-1e30))
    want_m = np.maximum(m_i, S.max(axis=0)[LANES % 32])
    assert skip is None
    assert np.array_equal(m_new, want_m)
    assert np.allclose(alpha, np.exp2(m_i - want_m))
    p = sm.prob(b, _load(acc, S, 2)[1][5], m_new=m_new)
    keys = 32 + _row32(LANES, 5)
    assert np.allclose(p, np.exp2(S[keys, LANES % 32] - want_m))
    assert np.all(p <= 1.0)


def test_online_softmax_max_form_and_lazy():
    acc = _acc32("gfx950")
    with pytest.raises(ValueError, match="scale_positive"):
        OnlineSoftmax(acc, scale_at="max")
    with pytest.raises(ValueError, match="fit f16"):
        OnlineSoftmax(acc, lazy=16.0)
    sm = OnlineSoftmax(acc, scale_at="max", lazy=8.0, scale_positive=True)
    b = Wave()
    S = np.zeros((64, 32), dtype=np.float32)
    S[:, 0] = (
        100.0  # query 0 moves its max by 50 (scale 0.5); the other queries keep it
    )
    scale = b.const_f32(0.5)
    m_i = b.const_f32(0.0)
    m_new, alpha, skip = sm.step(b, _load(acc, S, 2), m_i, b.const_f32(-1e30), scale)
    q = LANES % 32
    assert np.array_equal(m_new, np.where(q == 0, 50.0, 0.0))
    assert np.array_equal(
        alpha, np.where(q == 0, np.exp2(-50.0), 1.0).astype(np.float32)
    )
    assert not skip.any()  # one row moved: the wave rescales
    _m, alpha2, skip2 = sm.step(b, _load(acc, S, 2), m_new, b.const_f32(-1e30), scale)
    assert skip2.all() and np.all(alpha2 == 1.0)
    neg = sm.neg_max(b, m_new)
    p = sm.prob(b, _load(acc, S, 2)[0][0], scale=scale, neg_m=neg)
    assert np.all(p == 1.0)


def test_online_softmax_rescale_finish():
    acc = _acc32("gfx942")
    sm = OnlineSoftmax(acc)
    b = Wave()
    o = [[np.full(64, float(r), dtype=np.float32) for r in range(16)]]
    out = sm.rescale(b, o, b.const_f32(0.5))
    assert [float(v[0]) for v in out[0]] == [r * 0.5 for r in range(16)]
    assert np.array_equal(
        sm.update_l(b, b.const_f32(2.0), b.const_f32(0.5), b.const_f32(3.0)),
        b.const_f32(4.0),
    )
    assert np.array_equal(sm.finish(b, b.const_f32(4.0)), b.const_f32(0.25))
    assert np.array_equal(sm.finish(b, b.const_f32(0.0), safe=True), b.const_f32(1.0))


def test_elementwise_passes_the_register_index():
    b = Wave()
    vec = [np.full(64, 1.0, dtype=np.float32) for _ in range(4)]
    out = Elementwise(lambda b, x, r: b.fmul(x, b.const_f32(float(r))))
    assert [float(v[0]) for v in out.apply(b, vec, 4)] == [0.0, 1.0, 2.0, 3.0]


# -- AccToOperand -----------------------------------------------------------------------------------
def test_acc_to_operand_gfx942_plan_is_the_control_map():
    """gfx942 control: operand `kk` element `j` = score tile `kk // 4`, register `(kk % 4) * 4 + j`."""
    acc = _acc32("gfx942")
    pv = MmaAtom("gfx942", F16, F16, F32, (32, 32, 8), (32, 32))
    plan = AccToOperand(acc, pv, tiles=2).plan
    assert plan == tuple(
        tuple((kk // 4, (kk % 4) * 4 + j) for j in range(4)) for kk in range(8)
    )


def test_acc_to_operand_gfx950_plan_is_the_control_map():
    """gfx950 control (`relayout_p`): element `kk` of step `s` = key `s*16 + (kk//4)*8 + kk%4` of the
    lane's half: tile `key // 32`, register `(key % 32 // 8) * 4 + key % 4`."""
    acc = _acc32("gfx950")
    pv = MmaAtom("gfx950", F16, F16, F32, (32, 32, 16), (32, 32))
    plan = AccToOperand(acc, pv, tiles=2, k_perm=_k_swap23_int).plan
    want = []
    for s in range(4):
        regs = []
        for kk in range(8):
            key = s * 16 + (kk // 4) * 8 + kk % 4
            regs.append((key // 32, (key % 32 // 8) * 4 + key % 4))
        want.append(tuple(regs))
    assert plan == tuple(want)


def test_acc_to_operand_gfx950_without_the_k_perm_is_cross_lane():
    acc = _acc32("gfx950")
    pv = MmaAtom("gfx950", F16, F16, F32, (32, 32, 16), (32, 32))
    with pytest.raises(ValueError, match="cross-lane"):
        AccToOperand(acc, pv, tiles=2)


@pytest.mark.parametrize("target", TARGETS)
def test_acc_to_operand_values(target):
    """Each operand element holds `P[key, query]` of the B layout key (after `k_perm`)."""
    from rocke.tiling.register_mapper import RegisterMapper

    acc = _acc32(target)
    k = 8 if target == "gfx942" else 16
    perm = None if target == "gfx942" else _k_swap23_int
    pv = MmaAtom(target, F16, F16, F32, (32, 32, k), (32, 32))
    rng = np.random.default_rng(3)
    P = rng.integers(0, 64, size=(64, 32)).astype(np.float32)
    ops = AccToOperand(acc, pv, tiles=2, k_perm=perm)(Wave(), _load(acc, P, 2), F16)
    del RegisterMapper
    for s, op in enumerate(ops):
        for e, v in enumerate(op):
            for lane in range(64):
                h = lane // 32
                if target == "gfx942":  # control: key = kk*8 + lane_h*4 + j
                    key = s * 8 + h * 4 + e
                else:  # control relayout_p + pv32_v_load_paired: key = s*16 + (e//4)*8 + lane_h*4 + e%4
                    key = s * 16 + (e // 4) * 8 + h * 4 + e % 4
                assert v[lane] == P[key, lane % 32]


# -- CausalMask -------------------------------------------------------------------------------------
@pytest.mark.parametrize("offset", [0, 5])
def test_causal_mask(offset):
    acc = _acc32("gfx942")
    b = Wave()
    S = np.ones((64, 32), dtype=np.float32)
    regs = _load(acc, S, 2)
    tile, query0 = 3, 3 * 64 + 16  # keys 192..255, queries 208..239
    CausalMask(acc, 64).apply(
        b,
        regs,
        acc.lane_parts(b, LANES),
        b.const_i32(tile),
        b.const_i32(query0),
        b.const_f32(-1e30),
        offset,
    )
    for t in range(2):
        for r in range(16):
            for lane in range(64):
                key, query = tile * 64 + t * 32 + _row32(lane, r), query0 + lane % 32
                want = 1.0 if key <= query + offset else -1e30
                assert regs[t][r][lane] == np.float32(want)
