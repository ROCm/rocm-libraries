# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU tests of the record8 knobs of the gfx950 MXFP6 GEMM (the hipBLASLt comboAS3W_natural ports): the in-tile operand
order ``c0c1p48``, the merged end-of-tile acquire ``acq_last``, the t4 store ``epi_t4``, the ``store_sc1`` cache bit and
the read stream ``read_unit`` / ``read_order``. Every knob is default-off: the IR of a spec without them is unchanged."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pytest
from kernels.gfx950.mxfp6_gemm import gemm as G
from kernels.gfx950.mxfp6_gemm import layout as L
from kernels.gfx950.mxfp6_gemm import record as R

V6_IR_SHA256 = "73efbae792f28e66cd2662f1f92eba148137ae9ebc2d752256a48613592c1c2b"
#: the v7 mixed package's IR (record_spec('mixed_x22', 'e2m3'); the object rebuilds byte-identically)
MIXED_X22_IR_SHA256 = "23d983b021a9d90401a92924b4d81e71bfa90409e42b4fbf37a2f21c53cd5407"


def _sha(spec) -> str:
    return hashlib.sha256(G.build_ir_text(spec).encode()).hexdigest()


def test_defaults_keep_the_v6_and_v7_mixed_ir():
    assert _sha(G.preset("best_v6")) == V6_IR_SHA256
    assert _sha(R.record_spec("full_v6", "e2m3")) == V6_IR_SHA256
    assert _sha(R.record_spec("mixed_x22", "e2m3")) == MIXED_X22_IR_SHA256


def test_record8_knobs_default_off_and_listed():
    d = G.Mxfp6GemmSpec()
    for k, off in (("acq_last", False), ("epi_t4", False), ("store_sc1", False), ("read_unit", "frag"),
                   ("read_order", "first_use")):
        assert getattr(d, k) == off and G.KNOBS[k][0] == off
    assert "c0c1p48" in G.KNOBS["operand_layout"] and "c0c1p48" in G.OPERAND_LAYOUTS


# ------------------------------------------------------------------ c0c1p48: the hipBLASLt in-tile order

def test_c0c1p48_pack_matches_the_hipblaslt_formula():
    """Row r, K group kg of a 256-row x 128-K tile at 3072 (r / 32) + 768 kg + 48 (r % 16) + 24 ((r / 16) % 2)."""
    rows, k = 512, 256
    rng = np.random.default_rng(3)
    op = L.Operand(rows, k, rng.integers(0, 256, (rows, k * 6 // 8), dtype=np.uint8),
                   np.zeros((rows, k // 32), np.uint8), "e2m3")
    img = L.pack_operand(op, "c0c1p48", 256)
    assert img.size == rows * k * 6 // 8
    nt = k // 128
    for br in range(rows // 256):
        for s in range(nt):
            base = (br * nt + s) * 24576
            for r in range(256):
                for kg in range(4):
                    off = base + 3072 * (r // 32) + 768 * kg + 48 * (r % 16) + 24 * ((r // 16) % 2)
                    src = op.codes[256 * br + r, 96 * s + 24 * kg: 96 * s + 24 * kg + 24]
                    assert img[off:off + 24].tobytes() == src.tobytes()
    # the same bytes as c0c1p (a permutation within each tile), different from it
    p = L.pack_operand(op, "c0c1p", 256)
    assert sorted(p.tobytes()) == sorted(img.tobytes()) and p.tobytes() != img.tobytes()


def test_c0c1p48_reads_conflict_free():
    from rocke.analysis.lds import LdsAccess, predict_lds_conflicts

    for piece in range(3):  # lane l reads 16 B at 48 l + 16 piece
        acc = tuple(LdsAccess(l, l, 3072 + 48 * l + 16 * piece, 16) for l in range(64))
        res = predict_lds_conflicts(target="gfx950", opcode="ds_read_b128", wave_size=64, accesses=acc)
        assert res.summary.conflict_group_count == 0


def test_c0c1p48_validation_and_ir():
    s = R.record_spec("full_v6", "e2m3", operand_layout="c0c1p48")
    assert G.validate_spec(s)[0]
    ir = G.build_ir_text(s)
    assert ir != G.build_ir_text(R.record_spec("full_v6", "e2m3", operand_layout="c0c1p"))
    assert G.validate_spec(R.record_spec("mixed_x22", "e2m3", operand_layout="c0c1p48"))[0]  # B in the order
    assert not G.validate_spec(replace(s, atom="32x32x64"))[0]
    assert not G.validate_spec(replace(s, b_direct=True))[0]
    assert G.validate_spec(replace(s, mutant="p48_plane"))[0]
    assert not G.validate_spec(R.record_spec("full_v6", "e2m3", mutant="p48_plane"))[0]


# ------------------------------------------------------------------ acq_last

def test_acq_last_validation():
    ok = R.record_spec("full_v6", "e2m3", acq_slot=-1, acq_last=True)
    assert G.validate_spec(ok)[0]
    assert not G.validate_spec(R.record_spec("full_v6", "e2m3", acq_last=True))[0]  # acq_slot 0
    assert not G.validate_spec(replace(ok, frag_mode="jit", read_lead=4))[0]
    assert not G.validate_spec(replace(ok, read_every=4, read_delay=8))[0]  # reads past slot n - 2
    assert G.validate_spec(replace(ok, mutant="race_acqlast"))[0]
    assert not G.validate_spec(R.record_spec("full_v6", "e2m3", mutant="race_acqlast"))[0]
    assert G.validate_spec(R.record_spec("mixed_x22", "e2m3", acq_slot=-1, acq_last=True))[0]


@pytest.mark.parametrize("preset", ["full_v6", "mixed_x22"])
def test_acq_last_keeps_the_vmcnt_model(preset):
    """The merged wait sits after every VM issue of the previous tile (none after its last MFMA here): the same counts as
    the acquire at the tile's top."""
    base = G._Builder(R.record_spec(preset, "e2m3", acq_slot=-1))
    last = G._Builder(R.record_spec(preset, "e2m3", acq_slot=-1, acq_last=True))
    assert base._acquire_counts() == last._acquire_counts()


def test_acq_last_ir_one_wait_per_tile():
    """Loop body (12 tiles): 12 explicit waits, each before the tile's last MFMA, one barrier at each tile's top."""
    t_off = G.build_ir_text(R.record_spec("full_v6", "e2m3", acq_slot=-1))
    t_on = G.build_ir_text(R.record_spec("full_v6", "e2m3", acq_slot=-1, acq_last=True))
    n_w = lambda t: t.count("tile.s_waitcnt")  # noqa: E731
    n_b = lambda t: t.count("tile.s_barrier")  # noqa: E731
    assert n_b(t_on) == n_b(t_off)
    assert n_w(t_on) < n_w(t_off)  # tile_lgkm0's end-of-tile waits merged
    body = t_on[t_on.index("scf.for"):]
    body = body[:body.index("scf.yield")]
    assert body.count("tile.s_waitcnt") == 12 and body.count("tile.s_barrier") == 12


# ------------------------------------------------------------------ epi_t4 (+ store_sc1)

def _t4_model(fm=8, fn=8, T=16):
    """Host model of epi_t4 on one wave: every lane's 4 consecutive columns of each atom (swap_ab), the two
    v_permlane16_swap per atom pair (odd 16-lane rows of the first operand <-> even rows of the second), the dwordx4
    store at rr ldc + 32 (g % 2) + 16 (g / 2) + 64 p: returns the bytes written per (row, column) element."""
    ldc = 2 * 4096
    seen = {}
    for mi in range(fm):
        for p in range(fn // 2):
            # lane l of atom ni holds C[mi T + l % 16][ni T + 4 (l / 16) + (0..3)] -> dwords d0 (cols 0-1), d1 (2-3)
            def d(ni, l, w):
                r, c0 = mi * T + l % 16, ni * T + 4 * (l // 16) + 2 * w
                return ((r, c0), (r, c0 + 1))
            regs = {}
            for l in range(64):
                for w in range(2):
                    regs[("h0", w, l)] = d(2 * p, l, w)
                    regs[("h1", w, l)] = d(2 * p + 1, l, w)
            out = {}
            for w in range(2):
                x = {l: regs[("h0", w, l)] for l in range(64)}
                y = {l: regs[("h1", w, l)] for l in range(64)}
                nx, ny = dict(x), dict(y)
                for l in range(64):
                    if (l // 16) % 2 == 1:  # odd row of x <-> even row of y (lane l - 16)
                        nx[l], ny[l - 16] = y[l - 16], x[l]
                out[w] = (nx, ny)
            for l in range(64):
                rr, g = l % 16, l // 16
                words = [out[0][0][l], out[1][0][l], out[0][1][l], out[1][1][l]]  # x0 x1 y0 y1
                off = (mi * T + rr) * ldc + 32 * (g % 2) + 16 * (g // 2) + 64 * p
                for j, (e0, e1) in enumerate(words):
                    for h, e in enumerate((e0, e1)):
                        a = off + 4 * j + 2 * h
                        assert a not in seen
                        seen[a] = e
    return seen, ldc


def test_epi_t4_store_model_writes_every_element_once_in_place():
    seen, ldc = _t4_model()
    assert len(seen) == 8 * 16 * 8 * 16
    for a, (r, c) in seen.items():
        assert a == r * ldc + 2 * c


def test_epi_t4_validation_and_ir():
    s = R.record_spec("full_v6", "e2m3", swap_ab=True, epi_t4=True)
    assert G.validate_spec(s)[0]
    ir = G.build_ir_text(s)
    assert ir.count("tile.permlane16_swap") == 2 * 8 * 4  # two per atom pair, 8 x 4 pairs per wave
    assert not G.validate_spec(R.record_spec("full_v6", "e2m3", epi_t4=True))[0]  # swap_ab False
    assert G.validate_spec(replace(s, epi_inter=True))[0]
    assert G.validate_spec(replace(s, mutant="t4_swap"))[0]
    sc = G.build_ir_text(replace(s, store_sc1=True))
    assert "cachepolicy = i:16" in sc and "cachepolicy = i:16" not in ir
    assert G.validate_spec(R.record_spec("full_v6", "e2m3", store_sc1=True))[0]
    assert G.validate_spec(R.record_spec("mixed_x22", "e2m3", store_sc1=True))[0]
    assert not G.validate_spec(R.record_spec("full_v6", "e2m3", store_sc1=True, epi_lds=True))[0]


# ------------------------------------------------------------------ read stream

def test_read_units_counts_and_alternation():
    s = R.record_spec("full_v6", "e2m3", operand_layout="c0c1p48", read_unit="piece", read_order="ab",
                      read_every=2, read_delay=3, acq_slot=-1, acq_last=True)
    assert G.validate_spec(s)[0]
    pl = G.plan(s)
    assert len(pl.read_slots) == 24 and max(pl.read_slots) <= pl.n_mfma - 2
    assert len(G._Builder(s)._frag_keys_in_order()) == 16
    # mixed (line ring A first): piece reads of B only, the A fragments whole
    m = R.record_spec("mixed_x22", "e2m3", operand_layout="c0c1p48", read_unit="piece")
    assert G.validate_spec(m)[0] and len(G.plan(m).read_slots) == 8 + 12
    assert not G.validate_spec(R.record_spec("mixed_x22", "e2m3", read_order="ab"))[0]
    ir_ab = G.build_ir_text(s)
    assert ir_ab != G.build_ir_text(replace(s, read_order="first_use"))


def test_record8_mutants_listed_and_refused_without_their_knob():
    for mu in G.R8_MUTANTS:
        assert mu in G.R8_MUTANTS
        assert not G.validate_spec(R.record_spec("full_v6", "e2m3", mutant=mu))[0]


# ------------------------------------------------------------------ kload_perm (USO-safe form of the K pair swap)

@pytest.mark.parametrize("perm,par", [("opswap", "hb"), ("rev", "checker"), ("opswap", "xcd"), ("rev", "aid"),
                                      ("opswap", "all"), ("half", "checker"), ("d4", "diag4")])
def test_kload_perm_two_copies_same_vmcnt_model(perm, par):
    """The permuted refill of a tile targets that tile only: the vmcnt model is unchanged; the IR has a second K loop."""
    s = R.record_spec("full_v6", "e2m3", kload_perm=perm, kload_parity=par)
    assert G.validate_spec(s)[0]
    ir = G.build_ir_text(s)
    extra = 3 if perm == "d4" else 1  # one more K-loop copy per permuted class
    assert ir.count("scf.for") == G.build_ir_text(R.record_spec("full_v6", "e2m3")).count("scf.for") + extra
    assert G._Builder(s)._acquire_counts() == G._Builder(R.record_spec("full_v6", "e2m3"))._acquire_counts()


def test_kload_perm_validation():
    assert G.validate_spec(R.record_spec("full_v6", "e2m3", kload_perm="skew", kload_skew=16))[0]
    assert not G.validate_spec(R.record_spec("full_v6", "e2m3", kload_perm="skew"))[0]
    assert not G.validate_spec(R.record_spec("full_v6", "e2m3", kload_skew=16))[0]
    assert not G.validate_spec(R.record_spec("full_v6", "e2m3", kload_parity="xcd"))[0]
    assert not G.validate_spec(R.record_spec("mixed_x22", "e2m3", kload_perm="opswap"))[0]  # A in a line ring
    assert G.validate_spec(R.record_spec("mixed_x22", "e2m3", kload_perm="rev"))[0]
    assert G.validate_spec(R.record_spec("full_v6", "e2m3", kload_perm="opswap", acq_slot=-1, acq_last=True))[0]
    assert G.validate_spec(R.record_spec("full_v6", "e2m3", kload_perm="rev", mutant="kperm_drop"))[0]
    assert not G.validate_spec(R.record_spec("full_v6", "e2m3", mutant="kperm_drop"))[0]


def test_kload_parity_hb_is_a_checkerboard_of_each_xcd_block():
    """hipBLASLt's q on the 4x8 XCD block map: (loc row + loc column) & 1 -- every tile's 4 neighbours differ."""
    s = R.record_spec("full_v6", "e2m3")
    q = {}
    for wg in range(256):
        q[G.tile_of_wg(s, wg)] = (((wg >> 6) & 3) + ((wg >> 3) & 7)) & 1
    for (r, c), v in q.items():
        assert v == (r + c) % 2 or v == 1 - (r + c) % 2
        for dr, dc in ((0, 1), (1, 0)):
            if (r + dr, c + dc) in q and r % 4 + dr < 4 and c % 8 + dc < 8:  # inside one XCD block
                assert q[(r + dr, c + dc)] != v


def test_kload_d4_needs_diag4():
    assert not G.validate_spec(R.record_spec("full_v6", "e2m3", kload_perm="d4"))[0]
    assert not G.validate_spec(R.record_spec("full_v6", "e2m3", kload_perm="opswap", kload_parity="diag4"))[0]
    assert G.validate_spec(R.record_spec("full_v6", "e2m3", kload_perm="d4", kload_parity="diag4", mutant="kperm_drop"))[0]
    assert not G.validate_spec(R.record_spec("mixed_x22", "e2m3", kload_perm="half"))[0]


# ------------------------------------------------------------------ aid_place (phase 2: the AID-placed layout)

def _aid_kernel_offset(X, m_set, tile_row, n, s, w, q, nk):
    """The byte offset the kernel's DTL q of wave w reads for K step s (gemm.py aid_place address math)."""
    blk = ((tile_row & 7) if X == "A" else n) * nk + s
    h = (m_set ^ (blk >> 5) ^ (blk >> 12)) & 1
    return blk * 65536 + h * 8192 + w * 16384 + (q // 3) * 4096 + (q % 3) * 1024


@pytest.mark.parametrize("c", [0, 1])
def test_aid_place_kernel_addresses_read_the_dense_tile_bytes(c):
    """Every DTL chunk the kernel reads (any c) holds the dense image's chunk of its tile: A from its row set's half,
    B from the half of the CTA's row set (both halves equal)."""
    rows, k = 4096, 128 * 70  # 70 K steps: crosses the b21 flip of the block index (bit 5)
    nk = k // 128
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, rows * k * 6 // 8, dtype=np.uint8)
    pa = L.place_operand(img, "A", rows, k)
    pb = L.place_operand(img, "B", rows, k)
    dense = img.reshape(rows // 256, nk, 24576)
    for tm0 in (0, 3, 8, 13):
        m = tm0 ^ (8 * c)  # the CTA's tile row after the aidc remap
        for s in (0, 31, 32, 69):
            for w in range(4):
                for q in range(6):
                    oa = _aid_kernel_offset("A", m >> 3, m, 0, s, w, q, nk)
                    want = dense[m, s, 6144 * w + 1024 * q: 6144 * w + 1024 * (q + 1)]
                    assert pa[oa:oa + 1024].tobytes() == want.tobytes()
                    n = (tm0 * 5) % 16
                    ob = _aid_kernel_offset("B", m >> 3, m, n, s, w, q, nk)
                    wb = dense[n, s, 6144 * w + 1024 * q: 6144 * w + 1024 * (q + 1)]
                    assert pb[ob:ob + 1024].tobytes() == wb.tobytes()
    nod = L.place_operand(img, "B", rows, k, nodup=True)
    assert not np.array_equal(nod, pb)


def test_aid_place_scales_b_both_halves():
    k = 128 * 80
    nk = k // 128
    sc = np.arange(nk * 16 * 1024, dtype=np.uint32).astype(np.uint8)
    p = L.place_scales_b(sc, 4096, k).reshape(nk, 2, 2, 8, 1024)
    d = sc.reshape(nk, 16, 1024)
    for s in (0, 63, 64, 79):
        for n in range(16):
            for h in (0, 1):
                assert p[s, n >> 3, h, n & 7].tobytes() == d[s, n].tobytes()


def test_aid_place_spec_validation_and_ir():
    s = R.record_spec("full_v8", "e2m3", aid_place=True)
    assert G.validate_spec(s)[0]
    ir = G.build_ir_text(s)
    assert "%aidc" in ir
    assert G.build_ir_text(R.record_spec("full_v8", "e2m3")) != ir
    assert not G.validate_spec(R.record_spec("mixed_v8", "e2m3", aid_place=True))[0]
    for mu in ("aid_halfA", "aid_ctrack"):
        assert G.validate_spec(replace(s, mutant=mu))[0]
        assert not G.validate_spec(R.record_spec("full_v8", "e2m3", mutant=mu))[0]
    assert G._Builder(s)._acquire_counts() == G._Builder(R.record_spec("full_v8", "e2m3"))._acquire_counts()


def test_v8_presets_are_the_measured_arms():
    for nm in ("full_v8", "mixed_v8"):
        for fmt in ("e2m3", "e3m2"):
            assert G.validate_spec(R.record_spec(nm, fmt))[0]
    assert R.RECORD_LEVERS["full_v8"].endswith(",accearly") and R.RECORD_V8[("mixed", "e3m2")] == "mixed_v8"


@pytest.mark.parametrize("nk", [64, 512, 4096])
def test_aid_addr_fast_equals_generic(nk):
    """aid_addr fast (hoisted half bit) computes the generic per-tile offsets for every tile, row set and block base
    (operands: (tile << 16) | (((tile << 8) & 8192) ^ hx); scale B: (tile << 15) + sc0 + (((tile << 7) & 8192) ^ sx))."""
    for X, bases in (("A", range(8)), ("B", range(16))):
        for r in bases:
            blk0 = r * nk
            for st in (0, 1):
                hx = ((st ^ ((blk0 >> 12) & 1)) << 13)
                for t in list(range(0, nk, max(1, nk // 97))) + [nk - 1]:
                    blk = blk0 + t
                    h = (st ^ (blk >> 5) ^ (blk >> 12)) & 1
                    assert (t * 65536 + h * 8192) == ((t << 16) | (((t << 8) & 8192) ^ hx))
    for n in range(16):
        sc0 = ((n >> 3) << 14) + ((n & 7) << 10)
        for st in (0, 1):
            for t in range(0, nk, max(1, nk // 61)):
                gofs = t * 32768 + (n >> 3) * 16384
                hs = (st ^ (gofs >> 21) ^ (gofs >> 28)) & 1
                assert gofs + hs * 8192 + (n & 7) * 1024 == ((t << 15) | sc0) + (((t << 7) & 8192) ^ (st << 13))


def test_aid_addr_knob():
    s = R.record_spec("full_v8", "e2m3", aid_place=True)
    assert s.aid_addr == "fast" and G.validate_spec(replace(s, aid_addr="generic"))[0]
    assert G.build_ir_text(replace(s, aid_addr="generic")) != G.build_ir_text(s)


def _ps_offset(X, st, m, n, s, w, q, nk, phase=0):
    """gemm aid_addr pageskip: the byte offset DTL q of wave w reads for K step s (kernel address math)."""
    blk0 = ((m & 7) if X == "A" else n) * nk
    q0 = blk0 >> 5
    pg = 2 * q0 + (((q0 >> 6) & 1) ^ phase)
    return (pg << 21) + st * 8192 + ((s + (s & -32)) << 16) + w * 16384 + (q // 3) * 4096 + (q % 3) * 1024


@pytest.mark.parametrize("phase", [0, 1])
def test_aid_pageskip_reads_dense_bytes_and_is_near(phase):
    """pageskip: every chunk the kernel reads holds the dense chunk of its tile, and lies in a page of b21 ^ b28 =
    phase, so its die c ^ b13 ^ b21 ^ b28 is the reading group's (phase 0) for either c."""
    rows, k = 4096, 128 * 512
    nk = k // 128
    rng = np.random.default_rng(9)
    img = rng.integers(0, 256, rows * k * 6 // 8, dtype=np.uint8)
    pa = L.place_operand(img, "A", rows, k, pageskip=True, phase=phase)
    pb = L.place_operand(img, "B", rows, k, pageskip=True, phase=phase)
    assert pa.size == 2 * 256 << 20 and pb.size == 2 * 512 << 20
    dense = img.reshape(rows // 256, nk, 24576)
    for c in (0, 1):
        for g in (0, 1):
            for m in (8 * (g ^ c), 8 * (g ^ c) + 5, 8 * (g ^ c) + 7):
                st = m >> 3
                for s in (0, 31, 32, 63, 64, 300, 511):
                    for w in (0, 3):
                        for q in (0, 4):
                            oa = _ps_offset("A", st, m, 0, s, w, q, nk, phase)
                            want = dense[m, s, 6144 * w + 1024 * q: 6144 * w + 1024 * (q + 1)]
                            assert pa[oa:oa + 1024].tobytes() == want.tobytes()
                            n = (m * 7 + s) % 16
                            ob = _ps_offset("B", st, m, n, s, w, q, nk, phase)
                            assert pb[ob:ob + 1024].tobytes() == dense[n, s, 6144 * w + 1024 * q:
                                                                       6144 * w + 1024 * (q + 1)].tobytes()
                            for o in (oa, ob):
                                die = (c ^ (o >> 13) ^ (o >> 21) ^ (o >> 28)) & 1
                                assert die == (g ^ phase)


def test_aid_pageskip_scales_b():
    k = 128 * 512
    nk = k // 128
    sc = np.random.default_rng(3).integers(0, 256, nk * 16 * 1024, dtype=np.uint8)
    for phase in (0, 1):
        p = L.place_scales_b(sc, 4096, k, pageskip=True, phase=phase)
        d = sc.reshape(nk, 16, 1024)
        for st in (0, 1):
            for n in (0, 7, 8, 15):
                psc = (phase << 21) + (st << 13) + ((n >> 3) << 14) + ((n & 7) << 10)
                for s in (0, 63, 64, 200, 511):
                    o = ((s + (s & -64)) << 15) + psc
                    assert p[o:o + 1024].tobytes() == d[s, n].tobytes()
                    assert ((o >> 21) ^ (o >> 28)) & 1 == phase


def test_aid_pageskip_spec():
    s = R.record_spec("full_v8", "e2m3", aid_place=True, aid_addr="pageskip")
    assert G.validate_spec(s)[0] and G.validate_spec(replace(s, aid_pphase=1))[0]
    assert not G.validate_spec(R.record_spec("full_v8", "e2m3", aid_place=True, aid_pphase=1))[0]
    assert G.validate_spec(replace(s, aid_bsrc="h0"))[0]
    for mu in ("aid_halfA", "aid_ctrack"):
        assert G.validate_spec(replace(s, mutant=mu))[0]
    assert len({G.build_ir_text(replace(s, aid_pphase=p)) for p in (0, 1)}) == 2


@pytest.mark.parametrize("rot", [1, 4, 16])
def test_aid_pageskip_rot_reads_dense_bytes(rot):
    """aid_rot: step s of row r at slot (s + rot r) mod nK; the kernel's rotated offset reads the dense chunk and stays
    near (phase 0)."""
    rows, k = 4096, 128 * 512
    nk = k // 128
    rng = np.random.default_rng(11)
    img = rng.integers(0, 256, rows * k * 6 // 8, dtype=np.uint8)
    pa = L.place_operand(img, "A", rows, k, pageskip=True, rot=rot)
    pb = L.place_operand(img, "B", rows, k, pageskip=True, rot=rot)
    dense = img.reshape(rows // 256, nk, 24576)
    for c in (0, 1):
        for g in (0, 1):
            for m in (8 * (g ^ c) + 1, 8 * (g ^ c) + 6):
                st = m >> 3
                for s in (0, 31, 500, 511):
                    for w, q in ((0, 0), (3, 5)):
                        for X, r in (("A", m & 7), ("B", (m * 3 + s) % 16)):
                            blk0 = r * nk
                            q0 = blk0 >> 5
                            pg = 2 * q0 + ((q0 >> 6) & 1)
                            tr = (s + rot * r) & (nk - 1)
                            o = (pg << 21) + st * 8192 + ((tr + (tr & -32)) << 16) + w * 16384 + (q // 3) * 4096 + (q % 3) * 1024
                            src = pa if X == "A" else pb
                            row = m if X == "A" else r
                            assert src[o:o + 1024].tobytes() == dense[row, s, 6144 * w + 1024 * q: 6144 * w + 1024 * (q + 1)].tobytes()
                            assert ((c ^ (o >> 13) ^ (o >> 21) ^ (o >> 28)) & 1) == g
    s_ = R.record_spec("full_v8", "e2m3", aid_place=True, aid_addr="pageskip", aid_rot=rot)
    assert G.validate_spec(s_)[0] and "%aidc" in G.build_ir_text(s_)
    assert not G.validate_spec(R.record_spec("full_v8", "e2m3", aid_place=True, aid_rot=rot))[0]


def test_aid_page24_rotating_base_reads_dense_bytes_and_is_near():
    """aid_addr page24 + dtl_rot: the loop-carried base (row base, then +64 KiB per step, +4 MiB - 23 x 64 KiB after
    slot 23) reads every step's dense chunk and stays near (b21 ^ b28 = phase 0 on every page used)."""
    rows, k = 4096, 128 * 512
    nk = k // 128
    rng = np.random.default_rng(21)
    img = rng.integers(0, 256, rows * k * 6 // 8, dtype=np.uint8)
    dense = img.reshape(rows // 256, nk, 24576)
    for X in ("A", "B"):
        pl = L.place_operand(img, X, rows, k, page24=True)
        for c in (0, 1):
            for g in (0, 1):
                m = 8 * (g ^ c) + 5
                st = m >> 3
                r = (m & 7) if X == "A" else (m * 3) % 16
                q0 = 32 * r
                base = (2 * q0 + ((q0 >> 6) & 1)) * (2 << 20) + st * 8192
                for t in range(nk):
                    if t in (0, 1, 23, 24, 25, 47, 48, 300, nk - 1):
                        row = m if X == "A" else r
                        for w, q in ((0, 0), (2, 4), (3, 5)):
                            o = base + w * 16384 + (q // 3) * 4096 + (q % 3) * 1024
                            assert pl[o:o + 1024].tobytes() == dense[row, t, 6144 * w + 1024 * q:
                                                                       6144 * w + 1024 * (q + 1)].tobytes()
                            assert ((c ^ (o >> 13) ^ (o >> 21) ^ (o >> 28)) & 1) == g
                    base += 65536 if (t + 1) % 24 else (4 << 20) - 23 * 65536
    sc = rng.integers(0, 256, nk * 16 * 1024, dtype=np.uint8)
    psb = L.place_scales_b(sc, 4096, k, page24=True)
    d = sc.reshape(nk, 16, 1024)
    for st in (0, 1):
        for n in (0, 9, 15):
            b_ = st * 8192 + (n >> 3) * 16384 + (n & 7) * 1024
            for t in range(nk):
                if t in (0, 23, 24, 47, 511):
                    assert psb[b_:b_ + 1024].tobytes() == d[t, n].tobytes()
                    assert ((b_ >> 21) ^ (b_ >> 28)) & 1 == 0
                b_ += 32768 if (t + 1) % 24 else (4 << 20) - 23 * 32768
    s_ = R.record_spec("full_v8", "e2m3", aid_place=True, aid_addr="page24", dtl_soff0=True, dtl_rot=True, unroll=8)
    assert G.validate_spec(s_)[0]
    assert not G.validate_spec(replace(s_, unroll=4))[0] and not G.validate_spec(replace(s_, dtl_rot=False))[0]
    assert G.validate_spec(R.record_spec("full_v8", "e2m3", dtl_soff0=True, dtl_rot=True))[0]


def test_store_nrec_exact_reaches_every_c_store_path():
    """audit F8 / N1: with store_nrec "exact" the C store descriptor's num_records is M x N x 2 on every epilogue path
    the v8 presets use (t4 + epi_inter), the placed and the plain package kernels; "big" keeps 0x7ffffff0 (the v6 IR)."""
    exact = str(4096 * 4096 * 2)
    for name in ("full_v8p", "full_v8r"):
        for fmt in ("e2m3", "e3m2"):
            s = R.record_spec(name, fmt)
            assert s.store_nrec == "exact"
            ir = G.build_ir_text(s)
            assert exact in ir, (name, fmt)
            assert exact not in G.build_ir_text(replace(s, store_nrec="big")), (name, fmt)
    for s in (R.record_spec("full_v6", "e2m3", swap_ab=True, epi_t4=True, store_nrec="exact"),
              R.record_spec("full_v6", "e2m3", swap_ab=True, epi_t4=True, epi_inter=True, store_nrec="exact"),
              R.record_spec("full_v6", "e2m3", store_nrec="exact")):
        assert exact in G.build_ir_text(s)
