# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU tests of the shape-specialized MXFP6 GEMM presets (kernels/gfx950/mxfp6_gemm/shapes.py) and the epilogue knobs
they use (``epi_pack``, ``epi_db``): every preset validates and builds in both formats, the knobs are default-off
(the IR of a spec that leaves them at their defaults is unchanged), and the new paths keep the store ABI."""

from dataclasses import replace

import pytest

from kernels.gfx950.mxfp6_gemm import gemm as G
from kernels.gfx950.mxfp6_gemm import shapes as S
from rocke.core.ir_serialize import serialize


@pytest.mark.parametrize("key", sorted(S.SHAPE_PRESETS))
@pytest.mark.parametrize("fmt", ["e2m3", "e3m2"])
def test_preset_validates(key, fmt):
    var, m, n, k = key
    sp = S.shape_spec(var, m, n, k, fmt)
    ok, why = G.validate_spec(sp)
    assert ok, why
    assert sp.required_compiler == "rust" and sp.dlevers == S.shape_levers(var, m, n, k)
    assert G.grid_of(sp)[0][0] == (m // 256) * (n // 256)
    assert ("_Acanonical" in G.kernel_name(sp)) == (var == "mixed")
    assert f"_{m}x{n}x{k}_" in G.kernel_name(sp)


def test_presets_cover_every_shape_and_variant():
    assert {(v, *s) for v in S.VARIANTS for s in S.SHAPES} == set(S.SHAPE_PRESETS)
    names = {G.kernel_name(S.shape_spec(*key)) for key in S.SHAPE_PRESETS}
    assert len(names) == len(S.SHAPE_PRESETS)


def _ir(spec):
    return serialize(G.build_mxfp6_gemm(spec))


def test_epilogue_knobs_default_off():
    base = G.preset("best_v6", m=4096, n=4096, k=2048, epi_lds=True, store_nt=True)
    explicit = replace(base, epi_pack="dpp", epi_db=False)
    assert G.kernel_name(base) == G.kernel_name(explicit)
    assert _ir(base) == _ir(explicit)


@pytest.mark.parametrize("over", [{"epi_pack": "perm"}, {"epi_db": True}, {"epi_pack": "perm", "epi_db": True},
                                  {"epi_pack": "perm", "epi_lds": False}])
def test_epilogue_knobs_build(over):
    sp = replace(G.preset("best_v6", m=4096, n=4096, k=2048, epi_lds=True, store_nt=True), **over)
    ok, why = G.validate_spec(sp)
    assert ok, why
    txt = _ir(sp)
    assert G.kernel_name(sp) != G.kernel_name(G.preset("best_v6", m=4096, n=4096, k=2048, epi_lds=True, store_nt=True))
    if over.get("epi_pack") == "perm":
        assert "perm_b32" in txt
    assert G.descriptor(sp)["params"] == G.descriptor(G.preset("best_v6", m=4096, n=4096, k=2048))["params"]


def test_epilogue_knobs_refused_where_not_built():
    assert not G.validate_spec(G.preset("best_v6", m=4096, n=4096, k=2048, epi_db=True))[0]  # needs epi_lds
    assert not G.validate_spec(G.preset("best_v6", m=4096, n=4096, k=2048, swap_ab=True, epi_pack="perm"))[0]
    assert not G.validate_spec(G.preset("best_v6", m=4096, n=4096, k=2048, epi_pack="xor"))[0]


# ---- shapes lane v2: static persistent schedule, persist_overlap + epi_lds, cta_order wgm, light-library scale rings


def test_static_persistent_schedule():
    for var in S.VARIANTS:
        sp = replace(S.shape_spec(var, 32768, 4096, 2048), schedule="persistent")
        ok, why = G.validate_spec(sp)
        assert ok, why
        assert G.grid_of(sp) == ((256, 1, 1), (256, 1, 1))
        assert G.descriptor(sp)["params"] == ["a", "b", "sa", "sb", "c"]  # no runtime arguments
        _ir(sp)
    # a static persistent build needs a grouped / linear map (the xcd_block orders are built for one dp grid)
    assert not G.validate_spec(G.preset("best_v6", m=4096, n=4096, k=2048, schedule="persistent"))[0]
    units = G.persistent_units(2048, 256)
    assert sorted(u for us in units for u in us) == list(range(2048)) and {len(us) for us in units} == {8}


def test_persist_overlap_with_epi_lds_needs_a_free_stage():
    jit = replace(S.shape_spec("v6", 32768, 4096, 2048), schedule="persistent", persist_overlap=True)
    assert jit.frag_mode == "jit" and jit.epi_lds
    ok, why = G.validate_spec(jit)
    assert ok, why
    assert G.epi_overlap_fits(jit)
    _ir(jit)
    # prefetch fragments: the prologue fills every stage, so no buffer is free for the staging region
    pre = replace(S.shape_spec("v6", 32768, 4096, 6144), schedule="persistent", persist_overlap=True)
    assert pre.frag_mode == "prefetch" and not G.epi_overlap_fits(pre) and not G.validate_spec(pre)[0]
    assert G.validate_spec(replace(pre, epi_lds=False))[0]


def test_cta_order_wgm_is_the_mxfp4_walk():
    for m, n in ((32768, 4096), (4096, 4096)):
        gm, gn = m // 256, n // 256
        tiles = [G._wgm_tile(w, gm, gn, 16, 2) for w in range(gm * gn)]
        assert len(set(tiles)) == gm * gn
        for w, (tm, tn) in enumerate(tiles):  # closed form of the hipBLASLt kernarg WGM 16 / WGMXCC 2 / 256 CUs
            c, x, q = w // 256, w % 8, (w % 256) // 8
            assert (tm, tn) == (16 * c + (4 * q + x // 2) % 16, 8 * (x % 2) + q // 4)
    for wgm, xcc in ((8, 1), (4, 4), (16, 8), (32, 2)):
        sp = replace(S.shape_spec("v6", 32768, 4096, 2048), cta_order="wgm", group_m=wgm, wgmxcc=xcc)
        assert G.validate_spec(sp)[0]
        assert len({G.tile_of_wg(sp, w) for w in range(2048)}) == 2048
    sp = replace(S.shape_spec("v6", 4096, 4096, 2048), cta_order="wgm", xcd_block="none", group_m=16)
    assert G.validate_spec(sp)[0]
    _ir(sp)
    assert not G.validate_spec(replace(sp, wgmxcc=3))[0]
    assert not G.validate_spec(replace(S.shape_spec("v6", 4096, 4096, 2048), wgmxcc=4))[0]  # wgm only
    # default-off: the field at its default changes nothing
    base = S.shape_spec("v6", 4096, 4096, 2048)
    assert G.kernel_name(replace(base, wgmxcc=2)) == G.kernel_name(base)


@pytest.mark.parametrize("key", [k for k in sorted(S.SHAPE_PRESETS) if k[0] == "mixed"])
def test_a_scale_ring_under_light_library_fields(key):
    var, m, n, k = key
    sp = replace(S.shape_spec(var, m, n, k), a_scale_src="ring")
    ok, why = G.validate_spec(sp)
    assert ok, why
    _ir(sp)
    # the ring operand has no per-tile scale DTL in the (library-mode) refill count
    assert G._library_mode(sp)  # (every mixed preset uses a light library field: CTA order / kernarg preload)
    assert G._n_dtl(sp) == G._n_dtl(S.shape_spec(var, m, n, k)) - -(-(G.scale_img_bytes(sp, "A") // 256) // 4)
    # heavier library fields keep the scale rings refused
    assert not G.validate_spec(replace(sp, runtime_shape=True, cta_order="grouped", xcd_block="none"))[0]


def test_stamps_probe_on_the_presets():
    for key in S.SHAPE_PRESETS:
        sp = replace(S.shape_spec(*key), probe="stamps")
        ok, why = G.validate_spec(sp)
        assert ok, (key, why)


@pytest.mark.parametrize("key", sorted(S.SHAPE_PRESETS))
def test_epi_inter_builds_and_moves_the_stores_into_the_last_tile(key):
    base = replace(S.shape_spec(*key), epi_db=False)
    sp = replace(base, epi_inter=True)
    ok, why = G.validate_spec(sp)
    assert ok, why
    lines = _ir(sp).splitlines()
    mf = [i for i, ln in enumerate(lines) if "mfma" in ln]
    st = [i for i, ln in enumerate(lines) if "buffer_store" in ln]
    fm = sp.tile_m // sp.waves_m // 16
    assert len(st) == 4 * fm  # one dwordx4 per 4 staged rows of every 16-row block
    assert sum(i < mf[-1] for i in st) == 4 * (fm - 2)  # every block but the last two stores before the last MFMA
    assert G.descriptor(sp)["params"] == G.descriptor(base)["params"]


def test_epi_inter_default_off_and_refusals():
    base = S.shape_spec("v6", 4096, 4096, 2048)
    assert G.kernel_name(replace(base, epi_inter=False, epi_lag=2)) == G.kernel_name(base)
    assert _ir(replace(base, epi_inter=False)) == _ir(base)
    assert not G.validate_spec(replace(base, epi_lag=4))[0]  # epi_lag only with epi_inter
    assert not G.validate_spec(replace(base, epi_inter=True, epi_lds=True, epi_db=True))[0]
    assert not G.validate_spec(replace(base, epi_inter=True, m_outer=False))[0]  # jit needs the rows order
    assert G.validate_spec(replace(S.shape_spec("mixed", 4096, 4096, 2048), epi_inter=True))[0]  # prefetch: reordered


@pytest.mark.parametrize("key", sorted(S.SHAPE_PRESETS))
def test_epi_span2_merges_the_last_two_tiles(key):
    base = replace(S.shape_spec(*key), epi_db=False, frag_mode="prefetch", acq_slot=0, read_every=3, read_delay=4)
    sp = replace(base, epi_inter=True, epi_span=2)
    ok, why = G.validate_spec(sp)
    assert ok, why
    lines = _ir(sp).splitlines()
    mf = [i for i, ln in enumerate(lines) if "mfma" in ln]
    st = [i for i, ln in enumerate(lines) if "buffer_store" in ln]
    fm = sp.tile_m // sp.waves_m // 16
    assert len(mf) == len([ln for ln in _ir(base).splitlines() if "mfma" in ln])  # no MFMA added / lost
    assert sum(i < mf[-1] for i in st) == 4 * (fm - 1)  # only the last block's stores follow the last MFMA
    assert not G.validate_spec(replace(sp, frag_mode="jit", acq_slot=-1))[0]
    assert not G.validate_spec(replace(base, epi_span=2))[0]


@pytest.mark.parametrize("k", [2048, 6144])
@pytest.mark.parametrize("over", [{}, {"epi_lds": False}, {"frag_mode": "prefetch", "acq_slot": 0, "read_every": 3,
                                                           "read_delay": 4}])
def test_seamless_persistent(k, over):
    base = S.shape_spec("v6", 32768, 4096, k)
    sp = replace(base, schedule="persistent", seamless=True, epi_inter=True, epi_db=False, stages=2, **over)
    ok, why = G.validate_spec(sp)
    assert ok, why
    lines = _ir(sp).splitlines()
    # one unit body of K / 128 tiles in the loop (+ nothing else): the MFMAs of one tile range, its stores
    assert sum("mfma" in ln for ln in lines) - 1 == (k // 128) * 64
    assert sum("buffer_store" in ln for ln in lines) == (32 if sp.epi_lds else 128)
    assert G.grid_of(sp) == ((256, 1, 1), (256, 1, 1))
    assert G.descriptor(sp)["params"] == ["a", "b", "sa", "sb", "c"]


def test_seamless_refusals():
    base = replace(S.shape_spec("v6", 32768, 4096, 2048), schedule="persistent", epi_inter=True, epi_db=False)
    assert not G.validate_spec(replace(base, seamless=True))[0]  # stages 3 does not divide 16 K tiles
    assert G.validate_spec(replace(base, seamless=True, stages=2))[0]
    assert not G.validate_spec(replace(base, seamless=True, stages=2, epi_inter=False))[0]
    assert not G.validate_spec(replace(base, seamless=True, stages=2, schedule="dp"))[0]
    assert not G.validate_spec(replace(S.shape_spec("mixed", 32768, 4096, 2048), schedule="persistent", seamless=True,
                                       epi_inter=True, stages=2, canon_ring="stage"))[0]  # canonical stage ring: no


@pytest.mark.parametrize("k", [2048, 6144])
def test_seamless_mixed_line_ring(k):
    base = S.shape_spec("mixed", 32768, 4096, k)
    sp = replace(base, schedule="persistent", seamless=True, epi_inter=True, epi_db=False, stages=2)
    ok, why = G.validate_spec(sp)
    assert ok, why
    lines = _ir(sp).splitlines()
    assert sum("mfma" in ln for ln in lines) - 1 == (k // 128) * 64
    assert sum("buffer_store" in ln for ln in lines) == 32
    assert not G.validate_spec(replace(sp, canon_rsrc_once=True))[0]


@pytest.mark.parametrize("var", ["v6", "mixed"])
def test_seam_defer(var):
    base = replace(S.shape_spec(var, 32768, 4096, 2048), schedule="persistent", seamless=True, epi_inter=True,
                   epi_db=False, stages=2)
    sp = replace(base, seam_defer=True)
    ok, why = G.validate_spec(sp)
    assert ok, why
    assert G._Builder(sp)._seam_defer_blocks() == (6, 7)
    lines = _ir(sp).splitlines()
    # blocks 0-5 in the last tile, blocks 6-7 in the next unit's tile 0 (guarded) and once more after the loop
    assert sum("buffer_store" in ln for ln in lines) == 24 + 8 + 8
    assert not G.validate_spec(replace(S.shape_spec(var, 32768, 4096, 2048), seam_defer=True))[0]


def test_seamless_exact_vmcnt_and_pair_staging():
    sp = replace(S.shape_spec("v6", 32768, 4096, 6144), schedule="persistent", seamless=True, epi_inter=True,
                 epi_db=False, epi_stage="pair")  # 3 stages: 48 K tiles, the pair staging fits next to them
    ok, why = G.validate_spec(sp)
    assert ok, why
    b1 = G._Builder(sp)
    b1.build()
    u0, steady = b1._seam_sim(0)
    # the steady counts see the previous unit's epilogue stores after the fills the first acquires need
    assert steady[0] > steady[5] and min(steady) > 0
    for d in range(64):
        u0, steady = b1._seam_sim(d)
        if all(a >= c for a, c in zip(u0, steady)):
            break
    assert 0 < d < 64
    txt = _ir(sp)
    assert txt.count("buffer_store") == 32
    # dp epi_inter with pair staging (stage buffer region) builds too
    dp = replace(S.shape_spec("v6", 4096, 4096, 2048), epi_inter=True, epi_stage="pair")
    assert G.validate_spec(dp)[0]
    assert _ir(dp).count("buffer_store") == 32
    assert not G.validate_spec(replace(dp, epi_lds=False))[0]


@pytest.mark.parametrize("key", sorted(S.SHAPE_PRESETS_V2))
@pytest.mark.parametrize("fmt", ["e2m3", "e3m2"])
def test_v2_presets(key, fmt):
    var, m, n, k = key
    sp = S.shape_spec(var, m, n, k, fmt, version=2)
    ok, why = G.validate_spec(sp)
    assert ok, why
    assert "zeroagpr" in S.shape_levers(var, m, n, k, version=2)
    assert S.shape_spec("full-preshuffled" if var == "v6" else var, m, n, k, fmt, version=2) == sp
    _ir(sp)
    # v1 presets are unchanged by the v2 table
    assert S.shape_spec(var, m, n, k, fmt) != sp


@pytest.mark.parametrize("key", sorted(S.SHAPE_PRESETS_V2))
def test_race_mutants(key):
    """Must-fail controls of the race checks: one acquire barrier dropped / the epi_inter staging on the live stage;
    validation only (no preset carries a mutant), the shipped build unchanged."""
    var, m, n, k = key
    sp = S.shape_spec(var, m, n, k, "e2m3", version=2)
    assert sp.mutant == "none"
    nob = replace(sp, mutant="race_nobar")
    assert G.validate_spec(nob)[0]
    assert _ir(nob).count("s_barrier") == _ir(sp).count("s_barrier") - 1
    live = replace(sp, mutant="race_epistage")
    assert G.validate_spec(live)[0] == (sp.epi_inter and sp.epi_lds and not sp.seamless)
    if sp.epi_inter:
        assert _ir(live) != _ir(sp)
    assert not G.validate_spec(replace(sp, epi_inter=False, epi_span=1, mutant="race_epistage"))[0]
