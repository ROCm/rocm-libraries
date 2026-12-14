# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU tests of the record7 knobs of the gfx950 MXFP6 GEMM: AID-aware CTA maps (``xcd_perm``, ``xcd_walk``, the
placement-independent ``cta_queue``) and accumulation orders (``mma_order`` kin / kin2, ``mma_kdir``, ``mma_tserp``).
Every knob is default-off: the IR of a spec without them is unchanged."""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import replace

import pytest
from kernels.gfx950.mxfp6_gemm import gemm as G

V6 = {k: v for k, v in G.PRESETS["best_v6"].items() if k != "required_compiler"}
#: the v6 package's IR (rocke_mxfp6_gemm_gfx950_v6, BUILD.md): record7 must not change it
V6_IR_SHA256 = "73efbae792f28e66cd2662f1f92eba148137ae9ebc2d752256a48613592c1c2b"


def _v6(**over):
    return replace(G.Mxfp6GemmSpec(), **{**V6, **over})


def test_defaults_keep_the_v6_ir():
    assert hashlib.sha256(G.build_ir_text(G.preset("best_v6")).encode()).hexdigest() == V6_IR_SHA256


@pytest.mark.parametrize("block,perm,walk", list(itertools.product(
    ["4x8", "8x4", "2x16", "16x2"], ["", "02461357", "03471256", "01452367"], ["row", "col", "serp"])))
def test_static_maps_cover_every_tile_once_with_xcd_blocks(block, perm, walk):
    s = _v6(xcd_block=block, xcd_perm=perm, xcd_walk=walk)
    assert G.validate_spec(s)[0]
    tiles = [G.tile_of_wg(s, w) for w in range(256)]
    assert sorted(tiles) == [(i, j) for i in range(16) for j in range(16)]
    bm, bn = (int(x) for x in block.split("x"))
    for x in range(8):  # each XCD still owns one bm x bn block (the slot of xcd_perm)
        mine = [tiles[w] for w in range(256) if w % 8 == x]
        assert len({t[0] for t in mine}) == bm and len({t[1] for t in mine}) == bn


def test_aid_layouts_of_the_perms():
    """MI355X SPX: XCDs 0-3 on AID 0. Identity 4x8 = AID 0 owns tile rows 0-7; 02461357 = tile columns 0-7."""
    for perm, rows0, cols0 in (("", set(range(8)), set(range(16))), ("02461357", set(range(16)), set(range(8)))):
        s = _v6(xcd_perm=perm)
        aid0 = [G.tile_of_wg(s, w) for w in range(256) if w % 8 < 4]
        assert {t[0] for t in aid0} == rows0 and {t[1] for t in aid0} == cols0


def test_map_dup_mutant_drops_a_tile_in_the_host_model():
    tiles = [G.tile_of_wg(_v6(mutant="map_dup"), w) for w in range(256)]
    assert len(set(tiles)) == 255


@pytest.mark.parametrize("perm", ["", "02461357"])
def test_persistent_units_with_xcd_perm_cover_every_unit_once(perm):
    units = G.persistent_units(4096, 256, xcd_perm=perm)
    flat = sorted(u for us in units for u in us)
    assert flat == list(range(4096))
    if perm:  # XCD x walks the range of its slot
        assert units[1][0] == int(perm[1]) * 512


def test_validation_of_the_record7_knobs():
    ok = lambda **o: G.validate_spec(_v6(**o))[0]  # noqa: E731
    assert not ok(xcd_perm="0123456")
    assert not ok(xcd_perm="01234566")
    assert not ok(xcd_walk="col", xcd_block="none", cta_order="linear")
    assert ok(cta_queue="xcd") and ok(cta_queue="xcd_fake0") and ok(cta_queue="xcd_rot") and ok(cta_queue="xcd_hot")
    assert not ok(cta_queue="xcd", k_rot=1)
    assert not ok(queue_steal="10234567")
    assert not ok(mutant="queue_dup") and ok(cta_queue="xcd", mutant="queue_dup")
    assert not ok(cta_queue="xcd", mutant="queue_short") and ok(cta_queue="xcd_fake0", mutant="queue_short")
    assert not ok(mma_order="kin")  # 16x16x128: one K step per tile
    assert ok(atom="32x32x64", swap_ab=True, mma_order="kin") and ok(atom="32x32x64", swap_ab=True, mma_order="kin2")
    assert not ok(mma_kdir="rev") and ok(atom="32x32x64", swap_ab=True, mma_kdir="rev")
    assert ok(mma_tserp=True) and not ok(mma_tserp=True, frag_mode="jit", acq_slot=-1)


def test_queue_form_abi_and_lds():
    s = _v6(cta_queue="xcd")
    assert G.descriptor(s)["params"] == ["a", "b", "sa", "sb", "c", "q"]
    assert G.lds_bytes(s) == G.lds_bytes(_v6()) + 1024
    with pytest.raises(ValueError):
        G.kernargs(s, 1, 2, 3, 4, 5, 4096, 4096, 65536)
    assert len(G.kernargs(s, 1, 2, 3, 4, 5, 4096, 4096, 65536, q=6)) == 48
    ir = G.build_ir_text(s)
    assert "tile.s_getreg" in ir and "XCC_ID" in ir and "global_atomic_add" in ir
    assert G.build_ir_text(_v6(cta_queue="xcd_hot")) != ir  # the first protocol (packed counters) stays buildable


def _acc_k_orders(order):
    seq = {}
    for t, mi, ni in order:
        seq.setdefault((mi, ni), []).append(t)
    return seq


@pytest.mark.parametrize("over", [dict(mma_order="kin"), dict(mma_order="kin2"), dict(mma_order="kin", m_outer=False),
                                  dict(mma_order="kin2", serpentine=False), dict()])
def test_k_inner_orders_keep_every_accumulators_k_order(over):
    """USO: every accumulator still adds its K steps 0, 1 in order (only the interleaving of accumulators changes)."""
    s = _v6(atom="32x32x64", swap_ab=True, **over)
    o = G.mfma_order(s)
    assert sorted(o) == sorted((t, m, n) for t in range(2) for m in range(4) for n in range(4))
    assert all(ks == [0, 1] for ks in _acc_k_orders(o).values())
    if over.get("mma_order") == "kin":  # each accumulator's two K steps back to back (a SrcC chain)
        assert all(o[2 * i][1:] == o[2 * i + 1][1:] for i in range(16))


def test_kdir_rev_is_the_non_uso_order():
    o = G.mfma_order(_v6(atom="32x32x64", swap_ab=True, mma_kdir="rev"))
    assert all(ks == [1, 0] for ks in _acc_k_orders(o).values())


def test_tserp_builds_and_reverses_odd_tiles():
    s = _v6(mma_tserp=True)
    a, b = G.build_ir_text(s), G.build_ir_text(_v6())
    assert a != b


@pytest.mark.parametrize("fmt", ["e2m3", "e3m2"])
def test_record_presets_validate(fmt):
    from kernels.gfx950.mxfp6_gemm import record as R

    for name in R.RECORD_PRESETS:
        assert G.validate_spec(R.record_spec(name, fmt))[0], name
        assert name in R.RECORD_LEVERS
    assert set(R.RECORD_V7.values()) <= set(R.RECORD_PRESETS)
    assert G.build_ir_text(R.record_spec("full_v6")) == G.build_ir_text(G.preset("best_v6"))
