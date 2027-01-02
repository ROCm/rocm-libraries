# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Kernel catalog of the native hipDNN backward engine (CPU only).

* the distinct binaries per arch and stage;
* one row per (class, tuned-table key), each kernel set built by its
  builder's support predicate;
* every row's representative request, through its hipDNN graph, plans to
  the row's kernels;
* no XCD remap knob reaches a catalog spec; every pack stays within the
  per-arch kernel budget.
"""

from __future__ import annotations

import collections
import dataclasses

import pytest

from dispatch.attention_bwd import hipdnn as _hipdnn
from dispatch.attention_bwd import hipdnn_catalog as _catalog_mod
from dispatch.attention_bwd.dense_tuning import dense_spec_legality
from dispatch.attention_bwd.hipdnn import (
    DENSE_FAMILY,
    DENSE_SPEC_FIELDS,
    DENSE_SHAPE_FIELDS,
    DENSE_SHAPE_WILDCARD,
    ENGINE_ARCHS,
    GENERAL_FAMILY,
    dense_band_fields,
    engine_dense_table,
    engine_dense_verdict,
    engine_verdict,
    from_hipdnn_graph,
    main_fields,
    prep_fields,
    to_hipdnn_graph,
    tuned_keys,
)
from dispatch.attention_bwd.hipdnn_catalog import (
    CLASS_FIELDS,
    catalog_rows,
    default_block_n,
    dense_declines,
    dense_rows,
    prep_rows,
    row_key,
)
from kernels.common.attention_bwd import supports_attn_bwd_main
from kernels.common.attention_bwd_aux import (
    supports_attn_bwd_convert,
    supports_attn_bwd_prep,
)
from kernels.common.attention_bwd_dq import supports_attn_bwd_dq
from kernels.common.attention_bwd_plan import _dense_key

# Distinct code objects per stage (the class defaults are exhaustive; the
# tuned rows cover every table key over its representative requests).
_BINARIES = {
    "gfx942": {"prep": 24, "main": 200, "convert": 24, "dq": 0},
    "gfx950": {"prep": 25, "main": 213, "convert": 26, "dq": 2},
}
_AOT_BUDGET_PER_PACK = 1000


def _binaries(arch):
    """Distinct code objects of the general rows, by stage. The dense rows are
    counted on their own (:data:`_BINARIES` is the general catalog's shape)."""
    out = collections.defaultdict(set)
    for r in catalog_rows(arch):
        if r.family != GENERAL_FAMILY:
            continue
        out["prep"].add(r.kernels["prep"])
        out["main"].add(r.kernels["main"])
        if r.dq_spec is not None:
            out["dq"].add(r.kernels["dq"])
        else:
            out["convert"].add(r.kernels["dq"])
        if r.dkv_mode == "atomic":
            out["convert"].add(r.kernels["convert_dk"])
    return out


@pytest.mark.parametrize("arch", ENGINE_ARCHS)
def test_distinct_binaries(arch):
    got = {k: len(v) for k, v in _binaries(arch).items()}
    assert {k: got.get(k, 0) for k in _BINARIES[arch]} == _BINARIES[arch]
    assert {p.kernel for p in prep_rows(arch)} == _binaries(arch)["prep"]


@pytest.mark.parametrize("arch", ENGINE_ARCHS)
def test_rows_are_unique_and_ordered(arch):
    rows = catalog_rows(arch)
    keys = [row_key(r) for r in rows]
    assert len(keys) == len(set(keys))
    assert catalog_rows(arch) == rows
    ids = {i for i, _k, _s in tuned_keys(arch)} | {0}
    for r in rows:
        assert r.arch == arch and r.tuning_key_id in ids
        stem = "dense" if r.family == DENSE_FAMILY else "main"
        want = f"{stem}_splitdq_" if r.dq_mode == "split" else f"{stem}_"
        assert r.pack == want + arch
        assert r.kernels["convert_dk"] == r.kernels["convert_dv"]
        assert (r.dq_spec is None) == (r.dq_mode == "atomic")
    preps = prep_rows(arch)
    assert len({p.kernel for p in preps}) == len(preps)
    assert all(p.pack == f"prep_{arch}" for p in preps)


@pytest.mark.parametrize("arch", ENGINE_ARCHS)
def test_every_kernel_passes_its_support_predicate(arch):
    for r in catalog_rows(arch):
        checks = [
            ("prep", supports_attn_bwd_prep(r.prep_spec, arch=arch)),
            ("convert", supports_attn_bwd_convert(r.convert_spec, arch=arch)),
        ]
        if r.family == DENSE_FAMILY:
            # the dense family's legality verdict, the analogue of the
            # general builders' support predicates
            legality = dense_spec_legality(r.main_spec, arch)
            assert legality == "legal", (r.kernels["main"], legality)
        else:
            checks.append(("main", supports_attn_bwd_main(r.main_spec, arch=arch)))
        for name, ok in checks:
            assert ok == (True, ""), (name, r.kernels, ok)
        if r.dq_spec is not None:
            assert supports_attn_bwd_dq(r.dq_spec, arch=arch) == (True, "")


def test_support_predicates_refuse_what_the_builders_refuse():
    from kernels.common.attention_bwd import AttnBwdSpec
    from kernels.common.attention_bwd_aux import AttnBwdAuxSpec

    bad = AttnBwdSpec(head_size=64, block_m=64, block_n=64, waves=1)
    ok, why = supports_attn_bwd_main(bad, arch="gfx942")
    assert not ok and "waves=1" in why
    assert (
        supports_attn_bwd_prep(AttnBwdAuxSpec(head_size=64), arch="gfx90x")[0] is False
    )
    vec4 = AttnBwdAuxSpec(head_size=64, convert_vec=4)
    assert supports_attn_bwd_prep(vec4, arch="gfx942")[0] is False
    assert supports_attn_bwd_convert(vec4, arch="gfx942") == (True, "")
    wl = AttnBwdAuxSpec(head_size=64, seq_mode="thd", worklist=True)
    assert supports_attn_bwd_prep(wl, arch="gfx950") == (True, "")
    assert supports_attn_bwd_convert(wl, arch="gfx950")[0] is False
    odd = AttnBwdAuxSpec(head_size=64, rows_per_cta=3)
    assert supports_attn_bwd_prep(odd, arch="gfx942")[0] is False


@pytest.mark.parametrize("arch", ENGINE_ARCHS)
def test_every_representative_plans_its_row_through_its_graph(arch):
    for r in catalog_rows(arch):
        rep = r.representative
        # A dense row is the engine's dense candidate, not its own pick, so it
        # answers through engine_dense_verdict and carries its main kernel on
        # the plan's "dense" stage (the slot maps that to the main launch).
        dense = r.family == DENSE_FAMILY
        verdict = engine_dense_verdict if dense else engine_verdict
        main_stage = "dense" if dense else "main"
        for req in (
            rep,
            from_hipdnn_graph(to_hipdnn_graph(rep), num_cus=rep.num_cus),
        ):
            code, detail, plan = verdict(req, arch)
            assert code == "OK", (r.kernels, detail)
            steps = {s.stage: s.kernel for s in plan.launches}
            assert steps[main_stage] == r.kernels["main"]
            assert steps["prep"] == r.kernels["prep"]
            mf = main_fields(plan)
            assert tuple(mf[f] for f in CLASS_FIELDS) == r.class_key
            assert mf["tuning_key"] == r.tuning_key_str
            assert mf == r.main_kmd
    for p in prep_rows(arch):
        _c, _d, plan = engine_verdict(p.representative, arch)
        assert prep_fields(plan) == dict(p.fields)


@pytest.mark.parametrize("arch", ENGINE_ARCHS)
def test_no_xcd_knob_and_constant_layouts(arch):
    rows = catalog_rows(arch)
    for r in rows:
        assert not r.main_spec.xcd_remap
        assert "xcd_chunk" not in r.tuned_knobs and "dq_xcd_chunk" not in r.tuned_knobs
        if r.dq_spec is not None:
            assert not r.dq_spec.xcd_remap
    assert len({r.prep_spec.ws_layout for r in rows}) == 1
    assert len({r.prep_spec.kv_target for r in rows}) == 1
    assert len({r.main_spec.ws_layout for r in rows}) == 1


@pytest.mark.parametrize("arch", ENGINE_ARCHS)
def test_packs_within_the_kernel_budget(arch):
    per_pack = collections.Counter(r.pack for r in catalog_rows(arch))
    per_pack[f"prep_{arch}"] = len(prep_rows(arch))
    assert all(n <= _AOT_BUDGET_PER_PACK for n in per_pack.values()), per_pack
    assert (f"main_splitdq_{arch}" in per_pack) is (arch == "gfx950")


def test_default_block_n_is_the_default_geometry():
    """Key id 0 names the default geometry of the general family. A dense row has
    no general tuned key either (so it also reports id 0), and its tile is the
    one its own dense table entry states, not the general default."""
    table = engine_dense_table()
    general = dense = 0
    for r in catalog_rows("gfx942"):
        if r.tuning_key_id != 0:
            continue
        if r.family == GENERAL_FAMILY:
            general += 1
            assert r.main_block_n == default_block_n(
                "gfx942", r.head_size, r.dtype, r.stage_vec, r.seq_mode
            )
        else:
            dense += 1
            entry = table[("gfx942", _dense_key(r.representative))]
            assert r.main_block_n == entry["block_n"]
    assert general
    assert dense == len(dense_rows("gfx942"))


# --------------------------------------------------------------------------- dense rows
# The shipped tuned dense table changes with every measurement campaign, so the
# properties of the dense path that need a particular entry (one beside a tuned
# general pick, two bands of one shape) are exercised against an injected
# table. `test_dense_keys_are_rows_or_recorded_declines` is what holds the
# shipped table and the catalog to each other.

_DENSE_KEY = (
    "gfx950",
    (4096, 4096, 64, 8, 128, "bf16", "bshd", "causal_tl", (-1, 0, False)),
)
_DENSE_CODES = (
    "DENSE_PERSISTENT",
    "DENSE_SPLIT_DQ",
    "DENSE_INELIGIBLE",
    "DENSE_UNTUNED",
    "DENSE_UNPLANNABLE",
    "DENSE_PREP",
    "DENSE_WORKSPACE",
)


@pytest.fixture
def admissible_dense_table(monkeypatch):
    """One tuned dense entry the engine admits: the shipped gfx950 causal_tl
    entry without its `g_split`, so its dK / dV mode and workspace are the
    engine's own pick's."""
    from dispatch.attention_bwd import gfx950_tuning

    knobs = {
        k: v for k, v in gfx950_tuning.DENSE_TUNED[_DENSE_KEY].items() if k != "g_split"
    }
    table = {_DENSE_KEY: knobs}
    for mod in (_hipdnn, _catalog_mod):
        monkeypatch.setattr(mod, "engine_dense_table", lambda: table, raising=True)
    monkeypatch.setattr(
        _hipdnn, "_engine_dense_policy", _hipdnn._engine_dense_policy.__wrapped__
    )
    _catalog_mod._catalog.cache_clear()
    yield table
    _catalog_mod._catalog.cache_clear()


@pytest.mark.parametrize("arch", ENGINE_ARCHS)
def test_dense_keys_are_rows_or_recorded_declines(arch):
    """Every tuned dense key is either a catalog row or carries a reason, never
    both, and each row is one key's. The keys are compared themselves: a row's
    shape key leaves out the head size and the dtype (they are class fields), so
    two keys that differ only there share one."""
    keys = {k for (a, k) in engine_dense_table() if a == arch}
    rows = dense_rows(arch)
    served = {_dense_key(r.representative) for r in rows}
    declined = dense_declines(arch)
    assert len(served) == len(rows)
    assert served.isdisjoint(declined)
    assert served | set(declined) == keys
    for key, why in declined.items():
        assert why.split(":")[0] in _DENSE_CODES, (key, why)


def _served_and_keyed(arch):
    """Plan every dense row of ``arch`` over batches and device sizes and hold each
    plan's published fields to the row's. Returns how many requests a dense row
    served, and how many of those sat beside a tuned general pick."""
    served = keyed = 0
    for row in dense_rows(arch):
        for b in (1, 2, 8, 64):
            for num_cus in (None, 80, 256, 304):
                req = dataclasses.replace(row.representative, b=b, num_cus=num_cus)
                code, _detail, plan = engine_dense_verdict(req, arch)
                if code != "OK":
                    continue
                served += 1
                assert main_fields(plan) == row.main_kmd, (row.kernels["main"], b)
                general = engine_verdict(req, arch)[2]
                keyed += bool(main_fields(general)["tuning_key"])
    return served, keyed


@pytest.mark.parametrize("arch", ENGINE_ARCHS)
def test_a_dense_row_publishes_the_same_fields_for_every_request(arch):
    """One dense kernel is one catalog row, so the fields its plan publishes cannot
    follow the batch or the device size."""
    served, _keyed = _served_and_keyed(arch)
    assert served >= len(dense_rows(arch))


def test_a_dense_row_beside_a_tuned_general_pick_reports_no_tuning_key(monkeypatch):
    """The general tuning class follows the batch and the device size (the fill
    bucket), and a dense plan carries that class without reading the general tuned
    table: it must not report the entry the class happens to name.

    The shipped table does not exercise this. A dense key is kept only where it
    is the fastest candidate at every batch, and the keys that sat beside a
    tuned general pick did not pass that, so the case is held with an injected
    entry in a class the general tuned table covers (gfx950, d128, bf16, no
    mask, MHA, square)."""
    from dispatch.attention_bwd import gfx950_tuning

    knobs = {
        k: v for k, v in gfx950_tuning.DENSE_TUNED[_DENSE_KEY].items() if k != "g_split"
    }
    arch = _DENSE_KEY[0]
    key = (arch, (1024, 1024, 16, 16, 128, "bf16", "bshd", "none", (-1, -1, False)))
    table = {key: knobs}
    for mod in (_hipdnn, _catalog_mod):
        monkeypatch.setattr(mod, "engine_dense_table", lambda: table, raising=True)
    monkeypatch.setattr(
        _hipdnn, "_engine_dense_policy", _hipdnn._engine_dense_policy.__wrapped__
    )
    _catalog_mod._catalog.cache_clear()
    try:
        assert dense_declines(arch) == {}
        served, keyed = _served_and_keyed(arch)
        assert served
        assert keyed, "no request of the injected key has a tuned general pick"
    finally:
        _catalog_mod._catalog.cache_clear()


@pytest.mark.parametrize("arch", ENGINE_ARCHS)
def test_general_rows_carry_the_wildcard_shape(arch):
    for r in catalog_rows(arch):
        if r.family == GENERAL_FAMILY:
            assert r.shape == DENSE_SHAPE_WILDCARD
            assert r.main_kmd["family"] == GENERAL_FAMILY


def test_an_admissible_entry_becomes_a_dense_row(admissible_dense_table):
    rows = dense_rows("gfx950")
    assert dense_declines("gfx950") == {}
    assert len(rows) == 1
    (row,) = rows
    _arch, key = _DENSE_KEY
    s_q, s_kv, h_q, h_k, d, dtype, layout, _mask, band = key
    assert row.family == DENSE_FAMILY
    assert row.pack == "dense_gfx950"
    assert row.shape == {
        "dense_seqlen_q": s_q,
        "dense_seqlen_kv": s_kv,
        "dense_num_query_heads": h_q,
        "dense_num_kv_heads": h_k,
        "dense_layout": layout,
        # the band is compile-time too, so it is part of the pinned shape
        **dense_band_fields(band),
    }
    assert row.dtype == dtype and row.head_size == d
    # the shape is in the kernel's own name: one code object per shape
    assert f"sq{s_q}_sk{s_kv}_hq{h_q}_hk{h_k}" in row.kernels["main"]
    assert row.main_kmd["family"] == DENSE_FAMILY


def test_a_dense_entry_that_splits_dq_is_declined_by_name(admissible_dense_table):
    """The engine has no dense split-dQ launch, so a dense entry tuned with
    ``dq_mode = "split"`` is declined with a code of its own, whatever the
    engine's own pick does with dQ, and the catalog gets no row for it.

    The same entry without the split is admitted (the fixture), so the split is
    the only thing the decline can be about."""
    from dispatch.attention_bwd.hipdnn import DENSE_SPLIT_DQ, engine_dense_verdict

    (row,) = dense_rows("gfx950")
    req = row.representative
    assert engine_dense_verdict(req, "gfx950")[0] == "OK"

    admissible_dense_table[_DENSE_KEY]["dq_mode"] = "split"
    _catalog_mod._catalog.cache_clear()
    code, detail, plan = engine_dense_verdict(req, "gfx950")
    assert (code, plan) == (DENSE_SPLIT_DQ, None), (code, detail)
    assert dense_rows("gfx950") == []
    (why,) = dense_declines("gfx950").values()
    assert why.startswith(f"{DENSE_SPLIT_DQ}:"), why


def test_two_bands_of_one_shape_are_two_rows(monkeypatch):
    """A band is compile-time in the dense family, so two bands over one shape
    are two code objects and must be two rows the matcher can tell apart.

    They agree on every class field (`mask_class` says `band` for both) and on
    every pinned length and head count, so the band fields are the only thing
    separating them. Without those fields both keys claim one row identity and
    the catalog cannot say which kernel serves a request.
    """
    from dispatch.attention_bwd import gfx950_tuning

    knobs = {
        k: v for k, v in gfx950_tuning.DENSE_TUNED[_DENSE_KEY].items() if k != "g_split"
    }
    arch, key = _DENSE_KEY
    tl_band, br_band = (-1, 0, False), (-1, 0, True)
    assert key[7:] == ("causal_tl", tl_band)
    br_key = (arch, key[:7] + ("causal_br", br_band))
    table = {_DENSE_KEY: knobs, br_key: dict(knobs)}
    for mod in (_hipdnn, _catalog_mod):
        monkeypatch.setattr(mod, "engine_dense_table", lambda: table, raising=True)
    monkeypatch.setattr(
        _hipdnn, "_engine_dense_policy", _hipdnn._engine_dense_policy.__wrapped__
    )
    _catalog_mod._catalog.cache_clear()
    try:
        rows = dense_rows(arch)
        assert dense_declines(arch) == {}
        assert len(rows) == 2, "a band collapsed two dense kernels into one row"
        by_band = {r.shape["dense_band_br"]: r for r in rows}
        assert set(by_band) == {1, 2}, "the two bands are not distinguishable"
        tl, br = by_band[1], by_band[2]
        assert tl.shape_key != br.shape_key
        # distinct code objects, and the band is in each name
        assert tl.kernels["main"] != br.kernels["main"]
        assert "causaltl" in tl.kernels["main"] and "causalbr" in br.kernels["main"]
        # they agree on everything else, so only the band separates them
        assert tl.class_key == br.class_key
        for f in DENSE_SPEC_FIELDS:
            assert tl.shape[f] == br.shape[f]
        assert tl.shape["dense_band_left"] == br.shape["dense_band_left"]
    finally:
        _catalog_mod._catalog.cache_clear()


def test_a_dense_row_shares_the_general_pick_s_prep_and_workspace(
    admissible_dense_table,
):
    """The rule the shared prep slot and shared workspace impose."""
    from dispatch.attention_bwd.hipdnn import dense_admissible, engine_dense_verdict

    (row,) = dense_rows("gfx950")
    req = row.representative
    _c, _d, general = engine_verdict(req, "gfx950")
    code, detail, dense = engine_dense_verdict(req, "gfx950")
    assert (code, detail) == ("OK", "")
    assert dense_admissible(general, dense) == ("OK", "")
    assert general.workspace_bytes == dense.workspace_bytes
    assert dict(general.workspace_layout) == dict(dense.workspace_layout)
    prep = [s for s in dense.launches if s.stage == "prep"]
    assert [s.kernel for s in prep] == [row.kernels["prep"]]


def test_a_dense_row_keeps_the_class_of_the_general_pick(admissible_dense_table):
    """A dense kernel is ranked against the general ones of its own class, so
    every pinned class field has to agree with the engine's own pick."""
    from dispatch.attention_bwd.hipdnn import MAIN_PINNED_FIELDS

    (row,) = dense_rows("gfx950")
    _c, _d, general = engine_verdict(row.representative, "gfx950")
    want = main_fields(general)
    got = row.main_kmd
    for field in MAIN_PINNED_FIELDS:
        assert got[field] == want[field], field
    assert got["family"] != want["family"]
    assert all(want[f] == DENSE_SHAPE_WILDCARD[f] for f in DENSE_SHAPE_FIELDS)
