# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Lane-model algebra of the backward layout layer (`rdna_layout_gfx11`) for the three ABIs: `v16` (gfx11 WMMA), `v8` (gfx12 WMMA), `mfma16` (gfx90a /
gfx942 `v_mfma_f32_16x16x16`).

The layer is index algebra on plain integers, so numpy arrays of lane ids drive it exactly as the kernels' FlyDSL values do. Each ABI is modelled by an
independent description of its matrix instruction (which (row, k) an operand element is, which (row, col) an accumulator element is) and a `shuffle_xor(16)`
exchange; the dK/dV (`Q_ROWS`) and dQ (`KV_ROWS`) dataflows are then run through the layer's functions on 32 or 64 simulated lanes and compared with dense numpy
matmuls. This validates the algebra against the *assumed* instruction semantics (the gfx90a one is also checked on hardware by the lane-map probe); it does not
run a kernel and does not validate gfx12 on hardware.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.quick

np = pytest.importorskip("numpy")

FLYDSL = Path(__file__).resolve().parents[1]
RDNA = FLYDSL / "kernels_src" / "kernels" / "attention_bwd_rdna"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, RDNA / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


L = _load("rdna_layout_gfx11_under_test", "rdna_layout_gfx11.py")
TDKDV = _load("fmha_tuning_bwd_dkdv_gfx11_under_test", "fmha_tuning_bwd_dkdv_gfx11.py")
TDQ = _load("fmha_tuning_bwd_dq_gfx11_under_test", "fmha_tuning_bwd_dq_gfx11.py")

ABIS = (L.ABI_V16, L.ABI_V8, L.ABI_MFMA16)


# ---- the instruction models: where an operand / accumulator element of lane `l` sits in the 16x16x16 matmul -----------------------------------------------
def _a_pos(abi, l, e):
    """(m, k) of operand element `e` of lane `l` (A: row m, contraction index k)."""
    if abi == L.ABI_V16:
        return l % 16, e  # lanes 16-31 duplicate lanes 0-15
    if abi == L.ABI_V8:
        return l % 16, 8 * (l // 16) + e
    return l % 16, 4 * (l // 16) + e


def _c_pos(abi, l, r):
    """(row, col) of accumulator element `r` of lane `l`."""
    if abi == L.ABI_V16:
        return 2 * r + l // 16, l % 16
    if abi == L.ABI_V8:
        return 8 * (l // 16) + r, l % 16
    return 4 * (l // 16) + r, l % 16


class Wave:
    """A wave of `L.warp_size(abi)` lanes executing the ABI's 16x16x16 matrix instruction on per-lane element lists (each element an array over lanes)."""

    def __init__(self, abi):
        self.abi = abi
        self.n = L.warp_size(abi)
        self.lane = np.arange(self.n)
        self.l16 = L.lane_col(self.lane)
        self.kl = L.lane_half(self.lane)
        self.kl_is_zero = self.kl == 0
        self.ow = L.op_width(abi)
        self.acc = L.acc_elems(abi)

    def exchange(self, v):
        """`shuffle_xor(16)`: lane `l` receives lane `l ^ 16`'s value."""
        return v[self.lane ^ 16]

    def zeros(self):
        return [np.zeros(self.n) for _ in range(self.acc)]

    def mma(self, a_ops, b_ops, c):
        """`c + A B` for the operands the lanes hold. A duplicate element (gfx11 lanes 16-31) must carry the same value as its twin."""
        A = np.full((16, 16), np.nan)
        B = np.full((16, 16), np.nan)
        assert len(a_ops) == len(b_ops) == self.ow
        for e in range(self.ow):
            for l in range(self.n):
                m, k = _a_pos(self.abi, l, e)
                for M, (i, j), v in (
                    (A, (m, k), a_ops[e][l]),
                    (B, (k, l % 16), b_ops[e][l]),
                ):
                    assert (
                        np.isnan(M[i, j]) or M[i, j] == v
                    ), f"lane {l} element {e} disagrees with its twin at {(i, j)}"
                    M[i, j] = v
        assert (
            not np.isnan(A).any() and not np.isnan(B).any()
        ), "an operand leaves a matrix position unset"
        D = A @ B
        out = [np.array(x, dtype=np.float64) for x in c]
        for r in range(self.acc):
            for l in range(self.n):
                i, j = _c_pos(self.abi, l, r)
                out[r][l] += D[i, j]
        return out

    def operand(self, source, row, k_origin):
        """The operand of every lane read from a dense `source[row][k]` at `k_origin` (the lane's `op_origin` plus `op_width` consecutive k)."""
        k0 = L.op_origin(k_origin, self.kl, self.abi)
        return [source[row, k0 + t] for t in range(self.ow)]


rng = np.random.default_rng(7)


def _stage(dense, stride):
    """Row-major flat LDS array of `dense` with the row pitch `stride` (pad columns hold a sentinel that must never be read)."""
    rows, cols = dense.shape
    flat = np.full(rows * stride, 1e9)
    for r in range(rows):
        flat[r * stride : r * stride + cols] = dense[r]
    return flat


def _store_rows(w, acc_tiles, hd, kv_or_q_count):
    """The epilogue: `acc_to_rows8` then the lane's `len(rows)` contiguous head-dim elements at `rows8_origin`: returns got[col][d] over the lane column."""
    got = np.full((kv_or_q_count, hd), np.nan)
    for dc, tile in enumerate(acc_tiles):
        rows = L.acc_to_rows8(list(tile), w.exchange, w.kl_is_zero, w.abi)
        origin = L.rows8_origin(w.kl, w.abi)
        for j, v in enumerate(rows):
            for l in range(w.n):
                d = 16 * dc + int(origin[l]) + j
                assert (
                    np.isnan(got[w.l16[l], d]) or got[w.l16[l], d] == v[l]
                ), "two lanes store one element differently"
                got[w.l16[l], d] = v[l]
    assert not np.isnan(got).any(), "the epilogue leaves head-dim elements unstored"
    return got


# ---- dK/dV: orientation Q_ROWS (rows = q, cols = kv) -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("abi", ABIS)
@pytest.mark.parametrize("hd", (16, 32, 64, 128))
@pytest.mark.parametrize("block_q", (16, 32))
def test_dkdv_q_rows_dataflow_equals_dense(abi, hd, block_q):
    w = Wave(abi)
    Q = rng.standard_normal((block_q, hd))
    K = rng.standard_normal((16, hd))
    dO = rng.standard_normal((block_q, hd))
    V = rng.standard_normal((16, hd))
    lse = rng.standard_normal(block_q)
    delta = rng.standard_normal(block_q)
    qs = hd + 4  # row-major LDS pitch
    ts = block_q + 4  # transposed (tile) LDS pitch
    qrm, dorm = _stage(Q, qs), _stage(dO, qs)
    qtr, dotr = _stage(Q.T.copy(), ts), _stage(dO.T.copy(), ts)
    dK = [[np.zeros(w.n) for _ in range(w.acc)] for _ in range(hd // 16)]
    dV = [[np.zeros(w.n) for _ in range(w.acc)] for _ in range(hd // 16)]
    P_full = np.zeros((block_q, 16))
    dS_full = np.zeros((block_q, 16))
    for q0 in range(0, block_q, 16):
        s_acc, dp_acc = w.zeros(), w.zeros()
        for ks in range(hd // 16):
            # A = Q / dO rows (lane row = q0 + l16, K contiguous from the lane's origin); B = K / V packs (lane column = kv l16)
            for src, dst_name in ((qrm, "s"), (dorm, "dp")):
                a = [
                    src[
                        np.asarray(
                            L.lds_rowmajor_operand(
                                0, qs, q0 + w.l16, 16 * ks, w.kl, abi
                            )
                        ).astype(int)
                        + t
                    ]
                    for t in range(w.ow)
                ]
                b = w.operand(K if dst_name == "s" else V, w.l16, 16 * ks)
                if dst_name == "s":
                    s_acc = w.mma(a, b, s_acc)
                else:
                    dp_acc = w.mma(a, b, dp_acc)
        # element r of a lane: q row acc_row, kv column l16; LSE / Delta are per element
        P, dS = [], []
        for r in range(w.acc):
            q, kv = L.acc_q_kv(L.Q_ROWS, r, w.lane, q0, 0, abi)
            assert np.array_equal(q, L.acc_q(L.Q_ROWS, r, w.lane, q0, abi))
            assert np.array_equal(
                kv, L.acc_kv(L.Q_ROWS, r, w.lane, 0, abi)
            ) and np.array_equal(kv, w.l16)
            p = np.exp(s_acc[r] - lse[q])
            P.append(p)
            dS.append(p * (dp_acc[r] - delta[q]))
            P_full[q, kv] = p
            dS_full[q, kv] = p * (dp_acc[r] - delta[q])
        # B operand = P / dS (K = q rows) through the layer's exchange; A = Q^T / dO^T (K = q), tile and derived sources
        b_dS = L.acc_to_operand(dS, w.exchange, w.kl_is_zero, abi)
        b_P = L.acc_to_operand(P, w.exchange, w.kl_is_zero, abi)
        assert len(b_dS) == w.ow
        for dc in range(hd // 16):
            col = 16 * dc + w.l16
            derived = [
                qrm[np.asarray(o).astype(int)]
                for o in L.lds_transposed_operand(0, qs, col, q0, w.kl, abi)
            ]  # strided read out of the row-major tile
            derived_do = [
                dorm[np.asarray(o).astype(int)]
                for o in L.lds_transposed_operand(0, qs, col, q0, w.kl, abi)
            ]
            tile = [
                qtr[
                    np.asarray(
                        L.lds_rowmajor_operand(0, ts, col, q0, w.kl, abi)
                    ).astype(int)
                    + t
                ]
                for t in range(w.ow)
            ]
            tile_do = [
                dotr[
                    np.asarray(
                        L.lds_rowmajor_operand(0, ts, col, q0, w.kl, abi)
                    ).astype(int)
                    + t
                ]
                for t in range(w.ow)
            ]
            for x, y in zip(derived, tile):
                assert np.array_equal(
                    x, y
                )  # `derived` and `tile` transposed sources agree
            for x, y in zip(derived_do, tile_do):
                assert np.array_equal(x, y)
            dK[dc] = w.mma(tile, b_dS, dK[dc])
            dV[dc] = w.mma(tile_do, b_P, dV[dc])
    S_ref = Q @ K.T
    P_ref = np.exp(S_ref - lse[:, None])
    dS_ref = P_ref * (dO @ V.T - delta[:, None])
    assert np.allclose(P_full, P_ref) and np.allclose(dS_full, dS_ref)
    assert np.allclose(_store_rows(w, dK, hd, 16), dS_ref.T @ Q)
    assert np.allclose(_store_rows(w, dV, hd, 16), P_ref.T @ dO)


# ---- dQ: orientation KV_ROWS (rows = kv, cols = q) -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("abi", ABIS)
@pytest.mark.parametrize("hd", (16, 32, 64, 128))
@pytest.mark.parametrize("block_n", (16, 32))
def test_dq_kv_rows_dataflow_equals_dense(abi, hd, block_n):
    w = Wave(abi)
    Qt = rng.standard_normal((16, hd))
    dOt = rng.standard_normal((16, hd))
    Kt = rng.standard_normal((block_n, hd))
    Vt = rng.standard_normal((block_n, hd))
    lse = rng.standard_normal(16)
    delta = rng.standard_normal(16)
    ks_ = hd + 4
    krm, vrm = _stage(Kt, ks_), _stage(Vt, ks_)
    nacc = block_n // 16
    s_acc = [w.zeros() for _ in range(nacc)]
    dp_acc = [w.zeros() for _ in range(nacc)]
    for ks in range(hd // 16):
        q_op = w.operand(
            Qt, w.l16, 16 * ks
        )  # B = Q^T / dO^T packs (lane column = q l16)
        do_op = w.operand(dOt, w.l16, 16 * ks)
        for a_idx in range(nacc):
            for src, acc, pack in ((krm, s_acc, q_op), (vrm, dp_acc, do_op)):
                a = [
                    src[
                        np.asarray(
                            L.lds_rowmajor_operand(
                                0, ks_, w.l16 + 16 * a_idx, 16 * ks, w.kl, abi
                            )
                        ).astype(int)
                        + t
                    ]
                    for t in range(w.ow)
                ]
                acc[a_idx] = w.mma(a, pack, acc[a_idx])
    dQ = [[np.zeros(w.n) for _ in range(w.acc)] for _ in range(hd // 16)]
    dS_got = np.zeros((block_n, 16))
    for a_idx in range(nacc):
        dS = []
        for r in range(w.acc):
            kv = 16 * a_idx + L.acc_row(r, w.kl, abi)
            # the kernel's mask / bias column form: acc_row(r, 0) plus klane * acc_klane_step
            assert np.array_equal(
                kv, 16 * a_idx + L.acc_row(r, 0, abi) + w.kl * L.acc_klane_step(abi)
            )
            assert np.array_equal(kv, L.acc_kv(L.KV_ROWS, r, w.lane, 16 * a_idx, abi))
            q = L.acc_q(L.KV_ROWS, r, w.lane, 0, abi)
            assert np.array_equal(q, w.l16)
            ds = np.exp(s_acc[a_idx][r] - lse[w.l16]) * (
                dp_acc[a_idx][r] - delta[w.l16]
            )  # LSE / Delta per lane (q column)
            dS.append(ds)
            dS_got[kv, w.l16] = ds
        b_dS = L.acc_to_operand(dS, w.exchange, w.kl_is_zero, abi)
        for dc in range(hd // 16):
            a = [
                krm[np.asarray(o).astype(int)]
                for o in L.lds_transposed_operand(
                    0, ks_, 16 * dc + w.l16, 16 * a_idx, w.kl, abi
                )
            ]
            dQ[dc] = w.mma(a, b_dS, dQ[dc])
    S_ref = Kt @ Qt.T
    dS_ref = np.exp(S_ref - lse[None, :]) * (Vt @ dOt.T - delta[None, :])
    assert np.allclose(dS_got, dS_ref)
    assert np.allclose(_store_rows(w, dQ, hd, 16), dS_ref.T @ Kt)


# ---- dropout counters ----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("abi", ABIS)
def test_dropout_kv_rows_call_matches_the_philox_slot_of_each_kv(abi):
    """KV_ROWS tile at kv0 (a multiple of 16): element r of lane (q = l16, klane) is kv = kv0 + acc_row; the Philox call serving it is counter group kv // 4,
    slot kv % 4. The kernel evaluates `dropout_kv_rows_call` at klane 0 and 1, takes the group as `g0 + klane (g1 - g0)` and a slot that differs as a klane
    select (only klane 0 / 1 exist on a wave32; MFMA16 has klane 0..3 and one slot per element).
    """
    w = Wave(abi)
    for kv0 in (0, 16, 48):
        for r in range(w.acc):
            g0, s0 = L.dropout_kv_rows_call(r, 0, abi)
            g1, s1 = L.dropout_kv_rows_call(r, 1, abi)
            for kl in range(int(w.kl.max()) + 1):
                group = g0 + kl * (g1 - g0)
                slot = s0 if (s0 == s1 or kl == 0) else s1
                kv = kv0 + L.acc_row(r, kl, abi)
                assert kv0 // 4 + group == kv // 4 and slot == kv % 4, (abi, kv0, r, kl)


@pytest.mark.parametrize("abi", ABIS)
def test_dropout_counter_slot_is_kv_mod_4(abi):
    """Q_ROWS tile: every element of a lane is the lane's column kv0 + l16, so all elements share the slot kv % 4 and differ in the q row (one counter each)."""
    w = Wave(abi)
    for r in range(w.acc):
        q, kv = L.acc_q_kv(L.Q_ROWS, r, w.lane, 0, 16, abi)
        counter, slot = L.dropout_counter(0, 5, q, kv)
        assert np.array_equal(slot, kv % 4) and np.array_equal(counter, q * 5 + kv // 4)


# ---- the ABI table -------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "arch, abi, warp, acc, width",
    [
        ("gfx11-generic", "v16", 32, 8, 16),
        ("gfx1100", "v16", 32, 8, 16),
        ("gfx12-generic", "v8", 32, 8, 8),
        ("gfx1201", "v8", 32, 8, 8),
        ("gfx90a", "mfma16", 64, 4, 4),
        ("gfx942", "mfma16", 64, 4, 4),
    ],
)
def test_abi_for_and_widths(arch, abi, warp, acc, width):
    got = L.abi_for(arch)
    assert got == abi
    assert (L.warp_size(got), L.acc_elems(got), L.op_width(got)) == (warp, acc, width)
    assert (
        L.read_width(got) * L.read_count(got) == width
    )  # an operand is whole reads of 16 B (8 elements) or 8 B (MFMA16)
    assert L.read_width(got) == min(width, 8)


@pytest.mark.parametrize("arch", ("gfx950", "gfx1030", "gfx908", ""))
def test_abi_for_refuses_an_arch_without_a_backward_layout(arch):
    with pytest.raises(ValueError):
        L.abi_for(arch)


@pytest.mark.parametrize("abi", ABIS)
def test_accumulator_row_formulas_agree(abi):
    w = Wave(abi)
    for r in range(w.acc):
        for kl in range(int(w.kl.max()) + 1):
            assert (
                L.acc_row(r, kl, abi)
                == L.acc_row_base(kl, abi) + L.acc_row_step(abi) * r
            )
            assert (
                L.acc_row(r, kl, abi) == _c_pos(abi, 16 * kl, r)[0]
            )  # the instruction model's row of that element
    assert sorted(
        {
            L.acc_row(r, kl, abi)
            for r in range(w.acc)
            for kl in range(int(w.kl.max()) + 1)
        }
    ) == list(range(16))


@pytest.mark.parametrize("abi", ABIS)
def test_operand_origin_matches_the_instruction_model(abi):
    for kl in range(2 if abi != L.ABI_MFMA16 else 4):
        for t in range(L.op_width(abi)):
            assert L.op_origin(0, kl, abi) + t == _a_pos(abi, 16 * kl, t)[1]
    assert (
        L.op_origin(16, 1, L.ABI_V16) == 16
    )  # gfx11: both lane halves hold all 16 K values from the step origin


# ---- the tuning constants that depend on the layer -----------------------------------------------------------------------------------------------------
def test_team_exchange_slot_is_lanes_times_accumulator_elements_on_every_abi():
    assert (
        {L.warp_size(a) * L.acc_elems(a) for a in ABIS} == {TDKDV.PDS_SLOT_F32} == {256}
    )
    assert {L.warp_size(a) * L.acc_elems(a) for a in ABIS} == {TDQ.RED_LANE_F32}


@pytest.mark.parametrize("arch", ("gfx90a", "gfx942"))
def test_mfma16_dq_block_is_waves_times_sixty_four(arch):
    k = TDQ.bwd_dq_knobs(arch, "f16", 128, "plain", 0, 1, 128, 128)
    assert k.legal, k.why
    assert k.block_size == k.num_waves * 64
    g11 = TDQ.bwd_dq_knobs("gfx11-generic", "f16", 128, "plain", 0, 1, 128, 128)
    assert g11.block_size == g11.num_waves * 32


def test_mfma16_and_gfx12_ladders_reach_512_and_gfx11_does_not():
    for arch in ("gfx90a", "gfx942", "gfx12-generic"):
        assert TDQ.bwd_dq_knobs(arch, "f16", 512, "plain", 0, 1, 512, 512).legal
    for arch in ("gfx90a", "gfx942"):
        assert TDKDV.bwd_dkdv_knobs(arch, "f16", 512, "plain", 0, 1, 512, 512).legal
    # gfx12 resolves a 512 dK/dV record; the gfx12 row carries `transposed_source=derived`, so the unpinned record is legal (a `tile` transposed source does not fit LDS).
    default = TDKDV.bwd_dkdv_knobs("gfx12-generic", "f16", 512, "plain", 0, 1, 512, 512)
    assert default.legal and default.transposed_source == "derived"
    assert TDKDV.bwd_dkdv_knobs(
        "gfx12-generic",
        "f16",
        512,
        "plain",
        0,
        1,
        512,
        512,
        transposed_source="derived",
    ).legal
    assert not TDQ.bwd_dq_knobs(
        "gfx11-generic", "f16", 512, "plain", 0, 1, 512, 512
    ).legal
    with pytest.raises(ValueError):
        TDKDV.bwd_dkdv_knobs("gfx11-generic", "f16", 512, "plain", 0, 1, 512, 512)


# The resolved wide-rung schedules of the shipped rows (dK/dV: split, shards, waves, block_q after the LDS walk-down; dQ: shards, waves, block_n).
B1_WIDE_DKDV = {
    320: (True, 1, 16, 16),
    384: (True, 1, 16, 16),
    448: (True, 2, 24, 16),
    512: (True, 4, 16, 16),
}
B1_WIDE_DQ = {320: (4, 8, 16), 384: (4, 8, 16), 448: (4, 8, 16), 512: (4, 12, 16)}


def test_the_wide_rungs_are_legal_on_gfx12_only_and_the_other_ladders_do_not_move():
    wide = (320, 384, 448, 512)
    assert (
        TDKDV.LADDER == TDQ.LADDER == (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256)
    )
    assert TDKDV.GFX12_LADDER == TDQ.GFX12_LADDER == TDKDV.LADDER + wide
    # CDNA9 dQ keeps its literal ladder: it does not follow the extended generic one.
    assert TDQ.MFMA16_LADDER == (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 512)
    for tile in wide:
        k = TDKDV.bwd_dkdv_knobs(
            "gfx12-generic",
            "f16",
            tile,
            "plain",
            0,
            1,
            tile,
            tile,
            transposed_source="derived",
        )
        assert k.legal, (tile, k.illegal_reason)
        assert (k.split_head_dim, k.contraction_shards, k.num_waves, k.block_q) == (
            B1_WIDE_DKDV[tile]
        )
        q = TDQ.bwd_dq_knobs("gfx12-generic", "f16", tile, "plain", 0, 1, tile, tile)
        assert q.legal, (tile, q.why)
        assert (q.contraction_shards, q.num_waves, q.block_n) == B1_WIDE_DQ[tile]
        with pytest.raises(ValueError):
            TDKDV.bwd_dkdv_knobs(
                "gfx11-generic", "f16", tile, "plain", 0, 1, tile, tile
            )
        assert not TDQ.bwd_dq_knobs(
            "gfx11-generic", "f16", tile, "plain", 0, 1, tile, tile
        ).legal
    # The pinned wide dK/dV keys spell `transposed_source=derived` (the `tile` copy of Q^T / dO^T does not fit 64 KiB at 512); a dQ 512 key may still pin 8 shards.
    d512 = TDKDV.bwd_dkdv_knobs(
        "gfx12-generic",
        "f16",
        512,
        "plain",
        0,
        1,
        512,
        512,
        transposed_source="derived",
    )
    assert d512.legal and d512.lds_bytes <= TDKDV.LDS_LIMIT
    # the row is 4 shards x 12 waves; an 8-shard pin needs a wave count of its own
    q512 = TDQ.bwd_dq_knobs("gfx12-generic", "f16", 512, "plain", 0, 1, 512, 512)
    assert q512.legal and q512.slice == 128 and q512.num_waves == 12
    q512_8 = TDQ.bwd_dq_knobs(
        "gfx12-generic",
        "f16",
        512,
        "plain",
        0,
        1,
        512,
        512,
        contraction_shards=8,
        num_waves=8,
    )
    assert q512_8.legal and q512_8.slice == 64 and q512_8.num_waves % 8 == 0


@pytest.mark.parametrize("tile", (48, 64, 80, 96, 128, 256))
def test_the_gfx12_exact_rungs_resolve_the_schedule_of_their_padded_twin(tile):
    """An exact key (``padded`` 0) spells nothing beyond its padded twin, so both resolve the same dK/dV and dQ schedule at the six rungs."""
    for cls in ("plain", "causal", "bias"):
        exact_k = TDKDV.bwd_dkdv_knobs(
            "gfx12-generic", "f16", tile, cls, 0, 0, tile, tile
        )
        padded_k = TDKDV.bwd_dkdv_knobs(
            "gfx12-generic", "f16", tile, cls, 0, 1, tile, tile
        )
        exact_q = TDQ.bwd_dq_knobs("gfx12-generic", "f16", tile, cls, 0, 0, tile, tile)
        padded_q = TDQ.bwd_dq_knobs("gfx12-generic", "f16", tile, cls, 0, 1, tile, tile)
        assert exact_k.legal and exact_q.legal, (tile, cls, exact_q.why)
        assert not exact_k.padded_head and padded_k.padded_head
        assert exact_k == dataclasses.replace(padded_k, padded_head=False)
        assert exact_q == padded_q


@pytest.mark.parametrize("tile", (48, 64, 80, 96, 128, 256))
def test_v8_dataflow_equals_dense_at_the_exact_rungs(tile):
    """The V8 (gfx12 WMMA) dK/dV and dQ dataflow with a head dim equal to its rung (no padded tail), at the six exact rungs, against dense numpy."""
    test_dkdv_q_rows_dataflow_equals_dense(L.ABI_V8, tile, 16)
    test_dq_kv_rows_dataflow_equals_dense(L.ABI_V8, tile, 16)


def _b1_gfx12_combos():
    """The distinct (kernel, per-wave head-dim width, block) combinations the shipped gfx12 rows resolve to, exact and padded keys alike.

    dK/dV: the columns one wave holds are ``hd / contraction_shards`` when the head dim is split (team of ``2 * C`` waves), else ``hd``;
    dQ: ``slice = tile / contraction_shards``.
    """
    dk, dq = set(), set()
    for tile in TDKDV.GFX12_LADDER:
        for padded in (0, 1):
            for cls in ("plain", "causal", "bias"):
                k = TDKDV.bwd_dkdv_knobs(
                    "gfx12-generic", "f16", tile, cls, 0, padded, tile, tile
                )
                q = TDQ.bwd_dq_knobs(
                    "gfx12-generic", "f16", tile, cls, 0, padded, tile, tile
                )
                assert k.legal and q.legal, (tile, cls, padded)
                dk.add((tile // k.contraction_shards, k.block_q))
                dq.add((q.slice, q.block_n))
    return sorted(dk), sorted(dq)


_B1_DKDV_COMBOS, _B1_DQ_COMBOS = _b1_gfx12_combos()


@pytest.mark.parametrize("width,block_q", _B1_DKDV_COMBOS)
def test_v8_dkdv_dataflow_equals_dense_at_every_gfx12_policy_row(width, block_q):
    """The V8 dK/dV dataflow at each (per-wave column width, block_q) the shipped gfx12 rows resolve to (unsplit kv128/256, split C1/C2, the wide rungs)."""
    test_dkdv_q_rows_dataflow_equals_dense(L.ABI_V8, width, block_q)


@pytest.mark.parametrize("width,block_n", _B1_DQ_COMBOS)
def test_v8_dq_dataflow_equals_dense_at_every_gfx12_policy_row(width, block_n):
    """The V8 dQ dataflow at each (slice width, block_n) the shipped gfx12 rows resolve to (C1 with block_n 32 at hd >= 128, C2/C4 slices, the 12-wave 512 row)."""
    test_dq_kv_rows_dataflow_equals_dense(L.ABI_V8, width, block_n)


def test_the_dq_scheduler_field_is_optional_validated_and_reaches_the_knob_record(
    monkeypatch,
):
    """The fourth field of a gfx12 dQ policy row is the LLVM scheduler of the build. Absent it is empty; an unknown value raises; the
    dK/dV values (and ``max-memory-clause``) are accepted, ``default`` reads as unset.
    """
    assert TDQ.SCHED_STRATEGIES == ("max-memory-clause", *TDKDV.SCHED_STRATEGIES)
    # only the dQ 384 row carries a non-empty scheduler; dQ 32 carries kt_lds_layout="staged"
    assert {t for t, row in TDQ.POLICY_GFX12.items() if len(row) > 3 and row[3]} == {
        384
    }
    assert TDQ.POLICY_GFX12[384][3] == "max-memory-clause"
    assert (
        TDQ.bwd_dq_knobs(
            "gfx12-generic", "f16", 32, "plain", 0, 1, 32, 32
        ).kt_lds_layout
        == "staged"
    )
    for arch in ("gfx11-generic", "gfx12-generic", "gfx942", "gfx90a"):
        assert (
            TDQ.bwd_dq_knobs(arch, "f16", 128, "plain", 0, 1, 128, 128).sched_strategy
            == ""
        )
    for arch in ("gfx942", "gfx90a"):
        assert (
            TDQ.bwd_dq_knobs(arch, "f16", 64, "plain", 0, 1, 64, 64).kt_lds_layout
            == "staged"
        )
        for tile in (128, 256):
            assert (
                TDQ.bwd_dq_knobs(
                    arch, "f16", tile, "plain", 0, 1, tile, tile
                ).kt_lds_layout
                == "scalar"
            )
    for arch in ("gfx11-generic", "gfx12-generic"):
        for tile in (64, 128, 256):
            assert (
                TDQ.bwd_dq_knobs(
                    arch, "f16", tile, "plain", 0, 1, tile, tile
                ).kt_lds_layout
                == "scalar"
            )
    for value in TDQ.SCHED_STRATEGIES:
        monkeypatch.setitem(TDQ.POLICY_GFX12, 512, (4, 8, 16, value))
        k = TDQ.bwd_dq_knobs("gfx12-generic", "f16", 512, "plain", 0, 1, 512, 512)
        assert k.legal and k.sched_strategy == ("" if value == "default" else value)
        # the other rungs and arches do not carry it; the 384 row ships `max-memory-clause`
        assert (
            TDQ.bwd_dq_knobs(
                "gfx12-generic", "f16", 384, "plain", 0, 1, 384, 384
            ).sched_strategy
            == "max-memory-clause"
        )
        assert (
            TDQ.bwd_dq_knobs(
                "gfx12-generic", "f16", 320, "plain", 0, 1, 320, 320
            ).sched_strategy
            == ""
        )
        assert (
            TDQ.bwd_dq_knobs(
                "gfx11-generic", "f16", 128, "plain", 0, 1, 128, 128
            ).sched_strategy
            == ""
        )
    monkeypatch.setitem(TDQ.POLICY_GFX12, 512, (4, 8, 16, "max-memory-clauze"))
    with pytest.raises(ValueError, match="sched_strategy"):
        TDQ.bwd_dq_knobs("gfx12-generic", "f16", 512, "plain", 0, 1, 512, 512)
    with pytest.raises(
        TypeError
    ):  # a pin spelling is not offered: the field lives in the policy row
        TDQ.bwd_dq_knobs(
            "gfx12-generic",
            "f16",
            512,
            "plain",
            0,
            1,
            512,
            512,
            sched_strategy="max-ilp",
        )


def test_mfma16_hd512_dkdv_default_fits_64k_and_the_transposed_tile_copy_does_not():
    k = TDKDV.bwd_dkdv_knobs("gfx90a", "f16", 512, "plain", 0, 1, 512, 512)
    assert k.legal, k.illegal_reason
    assert (
        k.lds_bytes <= TDKDV.LDS_LIMIT
        and k.block_kv > 0
        and k.num_waves % k.team_waves == 0
    )
    tile = TDKDV.bwd_dkdv_knobs(
        "gfx90a",
        "f16",
        512,
        "plain",
        0,
        1,
        512,
        512,
        transposed_source="tile",
        block_q=16,
    )
    assert not tile.legal and tile.lds_bytes > TDKDV.LDS_LIMIT


def test_grid_order_defaults_follow_the_arch_and_refuse_unknown_values():
    default = {
        a: TDKDV.bwd_dkdv_knobs(a, "f16", 128, "plain", 0, 1, 128, 128).grid_order
        for a in ("gfx90a", "gfx942", "gfx11-generic", "gfx12-generic")
    }
    assert default == {
        "gfx90a": "kv_fastest",
        "gfx942": "head_fastest",
        "gfx11-generic": "kv_fastest",
        "gfx12-generic": "kv_fastest",
    }
    pinned = TDKDV.bwd_dkdv_knobs(
        "gfx90a", "f16", 128, "plain", 0, 1, 128, 128, grid_order="head_fastest"
    )
    assert pinned.grid_order == "head_fastest"
    with pytest.raises(ValueError):
        TDKDV.bwd_dkdv_knobs(
            "gfx90a", "f16", 128, "plain", 0, 1, 128, 128, grid_order="sideways"
        )


# ---- the fp32 CDNA family: arch-keyed DMA width, LDS cap, half-head tiles; exact fp32 refused on gfx90a -----------------------------------------------------
def _fp32_modules():
    pytest.importorskip("flydsl")
    sys.path.insert(0, str(FLYDSL / "kernels_src"))
    from kernels.attention_bwd_cdna import fmha_f32_common_gfx950 as common
    from kernels.attention_bwd_cdna import fmha_tuning_bwd_dkdv_f32_gfx950 as tdk
    from kernels.attention_bwd_cdna import fmha_tuning_bwd_dq_f32_gfx950 as tdq

    return common, tdk, tdq


def test_fp32_family_traits_follow_the_arch():
    common, _, _ = _fp32_modules()
    for arch, dma, cap, halves in (
        ("gfx950", 16, 163840, 1),
        ("gfx942", 4, 65536, 2),
        ("gfx90a", 4, 65536, 2),
    ):
        fam = common.Family("dq", 512, 16, "ds", 4, arch)
        assert (fam.dma_bytes, fam.lds_limit, fam.halves) == (dma, cap, halves)
        assert common.Family("dq", 256, 16, "ds", 4, arch).halves == halves
        assert common.Family("dq", 128, 16, "ds", 4, arch).halves == halves
        assert common.Family("dq", 64, 16, "ds", 4, arch).halves == 1
    with pytest.raises(TypeError):
        common.Family("dq", 512, 16, "ds", 4)  # the arch is never defaulted
    with pytest.raises(ValueError):
        common.Family("dq", 512, 16, "ds", 4, "gfx1100")


@pytest.mark.parametrize("kind", ("dkdv", "dq"))
def test_fp32_exact_head_is_refused_on_gfx90a_only(kind):
    _, tdk, tdq = _fp32_modules()
    mod = tdk if kind == "dkdv" else tdq
    meta_cls = tdk.BwdDkDvInputMetadata if kind == "dkdv" else tdq.FmhaInputMetadata
    knobs = getattr(mod, f"bwd_{kind}_knobs")
    meta = meta_cls(num_heads=1, head_dim=128)
    with pytest.raises(ValueError, match="exact-head"):
        knobs("gfx90a", block_dmodel=128, padded_head=False).resolve(meta)
    for arch in ("gfx942", "gfx950"):
        assert (
            knobs(arch, block_dmodel=128, padded_head=False).resolve(meta).family().arch
            == arch
        )
    padded = meta_cls(num_heads=1, head_dim=100)
    assert knobs("gfx90a", block_dmodel=128).resolve(padded).padded_head


# ---- LSE / Delta, mask, bias and dB index maps: the layer's (q, kv) of each accumulator element against the instruction model ------------------------------
ORIENTS = (L.Q_ROWS, L.KV_ROWS)


def _model_q_kv(w, orient, r, q0, kv0):
    """(q, kv) of element `r` of every lane from the instruction model alone (`_c_pos`): rows are q on `Q_ROWS`, kv on `KV_ROWS`."""
    row = np.array([_c_pos(w.abi, l, r)[0] for l in range(w.n)])
    col = np.array([_c_pos(w.abi, l, r)[1] for l in range(w.n)])
    return (q0 + row, kv0 + col) if orient == L.Q_ROWS else (q0 + col, kv0 + row)


def _tile_of(w, orient, q0, kv0, per_element):
    """The 16 x 16 tile (rows are the orientation's rows) of `per_element(r, q, kv)` evaluated for every lane and element at the layer's indices,
    stored at the instruction model's accumulator position; every position must be written once.
    """
    tile = np.full((16, 16), np.nan)
    for r in range(w.acc):
        q, kv = L.acc_q_kv(orient, r, w.lane, q0, kv0, w.abi)
        vals = per_element(r, q, kv)
        for l in range(w.n):
            row, col = _c_pos(w.abi, l, r)
            assert np.isnan(tile[row, col]) or tile[row, col] == vals[l]
            tile[row, col] = vals[l]
    assert not np.isnan(tile).any()
    return tile


@pytest.mark.parametrize("abi", ABIS)
@pytest.mark.parametrize("orient", ORIENTS)
def test_lse_and_delta_rows_are_the_q_index_of_the_instruction_model(abi, orient):
    """LSE and Delta are read at `acc_q`: per element on `Q_ROWS` (the accumulator row), one per lane on `KV_ROWS` (its column); `acc_kv` is the other index."""
    w = Wave(abi)
    for q0, kv0 in ((0, 0), (16, 48), (96, 32)):
        for r in range(w.acc):
            q, kv = _model_q_kv(w, orient, r, q0, kv0)
            assert np.array_equal(L.acc_q(orient, r, w.lane, q0, abi), q)
            assert np.array_equal(L.acc_kv(orient, r, w.lane, kv0, abi), kv)
            lq, lkv = L.acc_q_kv(orient, r, w.lane, q0, kv0, abi)
            assert np.array_equal(lq, q) and np.array_equal(lkv, kv)
    # With `lse` and `delta` vectors over q the per-element read gives the dense `lse[q] x ones` and `delta[q] x ones` tiles.
    lse = rng.standard_normal(128)
    delta = rng.standard_normal(128)
    for read in (lse, delta):
        got = _tile_of(w, orient, 16, 48, lambda r, q, kv: read[q])
        qs = (
            (16 + np.arange(16)[:, None] + 0 * np.arange(16)[None, :])
            if orient == L.Q_ROWS
            else (16 + 0 * np.arange(16)[:, None] + np.arange(16)[None, :])
        )
        assert np.array_equal(got, read[qs])


def _visible_reference(kind, q, kv, sq, sk, wl, wr):
    off = sk - sq if kind in ("br", "winbr") else 0
    if kind in ("tl", "br"):
        return (kv <= q + off) & (kv < sk)
    return (q + off - wl <= kv) & (kv <= q + off + wr) & (kv < sk)


@pytest.mark.parametrize("abi", ABIS)
@pytest.mark.parametrize("orient", ORIENTS)
@pytest.mark.parametrize(
    "kind,wl,wr", (("tl", 0, 0), ("br", 0, 0), ("win", 3, 5), ("winbr", 4, 2))
)
@pytest.mark.parametrize("sq,sk", ((70, 90), (90, 70), (48, 48)))
def test_causal_and_window_visibility_at_every_accumulator_element(
    abi, orient, kind, wl, wr, sq, sk
):
    """The per-row `(first, span)` window of `kv_window` evaluated at the layer's (q, kv) of each element equals the dense causal / sliding-window mask."""
    w = Wave(abi)
    for q0 in range(0, sq + 16, 16):
        for kv0 in range(0, sk + 16, 16):

            def visible(r, q, kv):
                first, span = L.kv_window(
                    q, sq, sk, kind, wl, wr, np.maximum, np.minimum
                )
                return L.kv_visible(kv, first, span)

            got = _tile_of(w, orient, q0, kv0, visible)
            rows = np.arange(16)[:, None] + 0 * np.arange(16)[None, :]
            cols = np.arange(16)[None, :] + 0 * np.arange(16)[:, None]
            q, kv = (
                (q0 + rows, kv0 + cols)
                if orient == L.Q_ROWS
                else (q0 + cols, kv0 + rows)
            )
            assert np.array_equal(
                got.astype(bool), _visible_reference(kind, q, kv, sq, sk, wl, wr)
            )


@pytest.mark.parametrize("abi", ABIS)
@pytest.mark.parametrize("orient", ORIENTS)
@pytest.mark.parametrize("row_broadcast", (False, True))
def test_bias_read_and_db_write_offsets_cover_the_dense_tile(
    abi, orient, row_broadcast
):
    """The bias entry read by each element is the dense bias at its (q, kv); a full-shape dB written at `bias_offset` lands every dS element at its
    own (q, kv) exactly once (a row-broadcast bias has q stride 0 and returns no dB)."""
    w = Wave(abi)
    sq, sk, pitch = 64, 72, 80
    bias = rng.standard_normal((sq, sk))
    plane = np.zeros(sq * pitch)
    for i in range(sq):
        plane[i * pitch : i * pitch + sk] = bias[i]
    stride_q = 0 if row_broadcast else pitch
    for q0, kv0 in ((0, 0), (16, 48), (48, 16)):
        read = _tile_of(
            w,
            orient,
            q0,
            kv0,
            lambda r, q, kv: plane[L.bias_offset(q, kv, stride_q, 1)],
        )
        for l in range(w.n):
            for r in range(w.acc):
                row, col = _c_pos(abi, l, r)
                q, kv = (
                    (q0 + row, kv0 + col)
                    if orient == L.Q_ROWS
                    else (q0 + col, kv0 + row)
                )
                assert read[row, col] == bias[0 if row_broadcast else q, kv]
        if row_broadcast:
            continue
        ds = rng.standard_normal((16, 16))  # dS in the orientation's tile coordinates
        db = np.full(sq * pitch, np.nan)
        for r in range(w.acc):
            q, kv = L.acc_q_kv(orient, r, w.lane, q0, kv0, abi)
            for l in range(w.n):
                row, col = _c_pos(abi, l, r)
                off = int(L.bias_offset(q[l], kv[l], pitch, 1))
                assert np.isnan(db[off]), "two elements write one dB entry"
                db[off] = ds[row, col]
        assert int(np.isfinite(db).sum()) == 256
        for q in range(16):
            for kv in range(16):
                qq, kk = (
                    (q0 + q, kv0 + kv) if orient == L.Q_ROWS else (q0 + kv, kv0 + q)
                )
                assert db[qq * pitch + kk] == ds[q, kv]
