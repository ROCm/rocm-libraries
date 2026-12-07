# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Performance knobs of the gfx950 GDN/KDA decode emitter, without a GPU.

Covers the ``spec -> IR`` contract of the twelve knobs (ALGORITHM.md §4.10):

* the validator rejects every non-bool flag, every unknown hint, every
  out-of-range ``waves_per_eu`` and every unknown ``row_loads``, and each
  dependency rule;
* a tile knob that is inert on a tile (its ``*_applies`` predicate is False)
  emits the knob-off kernel under the knob-off name, and one that applies
  changes both, so the name stays a faithful cache key; ``row_loads`` changes
  both exactly where it forces the order auto does not choose;
* names stay injective across knob combinations;
* the hints, ``waves_per_eu`` and ``dpp_reduce`` change the IR in the way
  their docs claim.

The numerics of every knob-on path are covered on a gfx950 device by
``test_gdn_decode_knobs_gfx950_numeric.py``; the knob-off IR is pinned by the
golden test. Lowering needs no device and no comgr.
"""

from __future__ import annotations

import dataclasses as dc
import itertools
import re

import pytest
from rocke.tests.bool_flags import bool_flag_reason

from kernels.gfx950.gdn_decode import (
    ROW_LOADS,
    STATE_HINTS,
    GdnDecodeSpec,
    auto_late_row_inputs,
    build_gdn_decode,
    dpp_reduce_applies,
    interleave_cols_applies,
    is_valid_spec,
    late_row_inputs,
    row_loads_applies,
    row_loads_overrides,
    state_saddr_applies,
    stream_rows_applies,
    xcd_remap_applies,
)

ARCH = "gfx950"

BOOL_KNOBS = (
    "dpp_reduce",
    "xcd_remap",
    "stream_rows",
    "interleave_cols",
    "conv_once",
    "norm_gate_once",
    "out_lds",
    "state_saddr",
)
# One workgroup per head, Hk == Hv: the tile every fused mode accepts.
_FUSED = dict(
    num_k_heads=16, num_v_heads=16, num_warps=4, warp_threads_k=16, blocks_per_v_dim=1
)
# One wave with fuse_conv: the only tile where row_loads applies.
_ONE_WAVE = dict(_FUSED, num_warps=1, warp_threads_k=8, fuse_conv=True)


def _spec(**kw) -> GdnDecodeSpec:
    return dc.replace(GdnDecodeSpec(), **kw)


def _lower(spec: GdnDecodeSpec) -> str:
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

    return _lower_kernel_to_llvm_python(
        build_gdn_decode(spec, arch=ARCH), arch=ARCH, llvm_flavor="llvm20"
    )


def _lower_modulo_name(spec: GdnDecodeSpec) -> str:
    """The spec's IR with its kernel name replaced by ``K``."""
    return _lower(spec).replace(spec.kernel_name(), "K")


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize("field", BOOL_KNOBS)
@pytest.mark.parametrize("value", ["false", "True", 1, 0, None])
def test_non_bool_flag_is_rejected(field, value):
    # A truthy string must not select the knob-on kernel, nor 0 the knob-off
    # one; every dependency is met so only the type can fail.
    knobs = {"conv_once": True, field: value}
    spec = _spec(**_FUSED, fuse_conv=True, fuse_out_norm=True, **knobs)
    ok, why = is_valid_spec(spec, arch=ARCH)
    assert not ok
    assert why == bool_flag_reason(field, value)


@pytest.mark.parametrize("field", BOOL_KNOBS)
@pytest.mark.parametrize("value", ["false", "True", 1, 0, None])
def test_launcher_cache_hit_does_not_bypass_flag_validation(field, value, monkeypatch):
    # A malformed flag shares its kernel name with the valid spec it imitates
    # ("false" and 1 with the knob on, 0 and None with it off). Warm the cache
    # under both names: ``launcher_for`` must still raise, never hand back the
    # cached launcher.
    from builders.gfx950.gdn import gdn_decode as builder

    def spec_for(flag):
        # f32 state: ``interleave_cols`` is inert (and unnamed) with a 2-byte one.
        deps = {"conv_once": True, field: flag}
        return _spec(
            **_FUSED, state_dtype="f32", fuse_conv=True, fuse_out_norm=True, **deps
        )

    cached = object()
    cache = {(spec_for(flag).kernel_name(), ARCH): cached for flag in (True, False)}
    assert len(cache) == 2  # the knob changes the name, so both keys are distinct
    monkeypatch.setattr(builder, "_LAUNCHER_CACHE", cache)

    with pytest.raises(ValueError, match=re.escape(bool_flag_reason(field, value))):
        builder.launcher_for(spec_for(value), arch=ARCH)
    # the valid specs keep hitting the cache
    assert builder.launcher_for(spec_for(True), arch=ARCH) is cached
    assert builder.launcher_for(spec_for(False), arch=ARCH) is cached


@pytest.mark.parametrize("field", ["state_load_hint", "state_store_hint"])
@pytest.mark.parametrize("value", ["nontemporal", "STREAMING", "", None, True])
def test_unknown_state_hint_is_rejected(field, value):
    ok, why = is_valid_spec(_spec(**{field: value}), arch=ARCH)
    assert not ok
    assert field in why and "must be one of" in why


@pytest.mark.parametrize("field", ["state_load_hint", "state_store_hint"])
@pytest.mark.parametrize("value", STATE_HINTS)
def test_every_state_hint_is_accepted(field, value):
    for simple in (False, True):
        ok, why = is_valid_spec(_spec(simple=simple, **{field: value}), arch=ARCH)
        assert ok, why


@pytest.mark.parametrize("value", [-1, 9, True, False, 4.0, "4", None])
def test_invalid_waves_per_eu_is_rejected(value):
    ok, why = is_valid_spec(_spec(waves_per_eu=value), arch=ARCH)
    assert not ok
    assert "waves_per_eu" in why


@pytest.mark.parametrize("value", range(9))
def test_waves_per_eu_range_is_accepted(value):
    ok, why = is_valid_spec(_spec(waves_per_eu=value), arch=ARCH)
    assert ok, why


@pytest.mark.parametrize(
    "fused, knobs, reason",
    [
        # conv_once has no conv to compute once
        (dict(fuse_out_norm=True), dict(conv_once=True), "conv_once requires"),
        (dict(), dict(conv_once=True), "conv_once requires"),
        # norm_gate_once reads the norm's out_gate / norm_weight; its
        # products live in conv_once's LDS block (an emitter coupling)
        (
            dict(fuse_conv=True, fuse_out_norm=True),
            dict(norm_gate_once=True),
            "NOT_YET_IMPLEMENTED: norm_gate_once requires conv_once",
        ),
        (
            dict(fuse_out_norm=True),
            dict(norm_gate_once=True),
            "NOT_YET_IMPLEMENTED: norm_gate_once requires conv_once",
        ),
        (
            dict(fuse_conv=True),
            dict(conv_once=True, norm_gate_once=True),
            "norm_gate_once requires fuse_out_norm",
        ),
        # out_lds reorganizes the fused norm's epilogue
        (dict(fuse_conv=True), dict(out_lds=True), "out_lds requires"),
        (dict(), dict(out_lds=True), "out_lds requires"),
    ],
    ids=[
        "conv_once_rn_only",
        "conv_once_unfused",
        "norm_gate_once_without_conv_once",
        "norm_gate_once_rn_only",
        "norm_gate_once_without_norm",
        "out_lds_cv_only",
        "out_lds_unfused",
    ],
)
def test_knob_dependency_is_enforced(fused, knobs, reason):
    ok, why = is_valid_spec(_spec(**_FUSED, **fused, **knobs), arch=ARCH)
    assert not ok
    assert reason in why


@pytest.mark.parametrize(
    "fused, knobs",
    [
        (dict(fuse_conv=True), dict(conv_once=True)),
        (dict(fuse_conv=True, fuse_out_norm=True), dict(conv_once=True)),
        (
            dict(fuse_conv=True, fuse_out_norm=True),
            dict(conv_once=True, norm_gate_once=True),
        ),
        (dict(fuse_out_norm=True), dict(out_lds=True)),
        (
            dict(fuse_conv=True, fuse_out_norm=True),
            dict(conv_once=True, norm_gate_once=True, out_lds=True),
        ),
    ],
)
def test_fused_knob_with_its_dependencies_is_accepted(fused, knobs):
    for gate in ("gdn", "kda"):
        ok, why = is_valid_spec(
            _spec(**_FUSED, gate_kind=gate, **fused, **knobs), arch=ARCH
        )
        assert ok, why


# ------------------------------------------------- applies predicates / names

# (knob, spec with the knob off, predicate, expected predicate value). The
# tile knobs are legal everywhere; where the predicate is False they are inert.
_TILE_CASES = [
    (
        "dpp_reduce",
        _spec(warp_threads_k=4, blocks_per_v_dim=4),
        dpp_reduce_applies,
        False,
    ),
    (
        "dpp_reduce",
        _spec(warp_threads_k=8, num_warps=4, blocks_per_v_dim=4),
        dpp_reduce_applies,
        True,
    ),
    ("dpp_reduce", _spec(), dpp_reduce_applies, True),
    ("dpp_reduce", _spec(simple=True), dpp_reduce_applies, False),
    ("xcd_remap", _spec(), xcd_remap_applies, True),
    ("xcd_remap", _spec(simple=True), xcd_remap_applies, False),
    # (2, 16, 8): 8 value lanes over a 16-row tile -> 2 rows per lane
    ("stream_rows", _spec(), stream_rows_applies, True),
    # (2, 16, 16): 8 value lanes over an 8-row tile -> 1 row per lane
    ("stream_rows", _spec(blocks_per_v_dim=16), stream_rows_applies, False),
    ("stream_rows", _spec(simple=True), stream_rows_applies, False),
    ("interleave_cols", _spec(state_dtype="f32"), interleave_cols_applies, True),
    (
        "interleave_cols",
        _spec(state_dtype="f32", warp_threads_k=2, num_warps=1, blocks_per_v_dim=4),
        interleave_cols_applies,
        True,
    ),
    (
        "interleave_cols",
        _spec(state_dtype="f32", warp_threads_k=1, num_warps=1, blocks_per_v_dim=2),
        interleave_cols_applies,
        False,
    ),
    ("interleave_cols", _spec(), interleave_cols_applies, False),
    (
        "interleave_cols",
        _spec(state_dtype="f32", simple=True),
        interleave_cols_applies,
        False,
    ),
    (
        "interleave_cols",
        _spec(**_FUSED, gate_kind="kda", state_dtype="f32", fuse_conv=True),
        interleave_cols_applies,
        True,
    ),
    (
        "stream_rows",
        _spec(**_FUSED, gate_kind="kda", fuse_conv=True, fuse_out_norm=True),
        stream_rows_applies,
        True,
    ),
    ("state_saddr", _spec(), state_saddr_applies, True),
    ("state_saddr", _spec(simple=True), state_saddr_applies, False),
    (
        "state_saddr",
        _spec(**_FUSED, gate_kind="kda", state_dtype="f32", fuse_conv=True),
        state_saddr_applies,
        True,
    ),
    (
        "state_saddr",
        _spec(state_dtype="f32", interleave_cols=True),
        state_saddr_applies,
        True,
    ),
]


@pytest.mark.parametrize(
    "knob, off, applies, expected",
    _TILE_CASES,
    ids=[f"{c[0]}-{c[1].kernel_name()}" for c in _TILE_CASES],
)
def test_tile_knob_name_and_ir_follow_its_predicate(knob, off, applies, expected):
    on = dc.replace(off, **{knob: True})
    assert is_valid_spec(on, arch=ARCH)[0], is_valid_spec(on, arch=ARCH)[1]
    assert applies(on) is expected
    assert getattr(on, f"{knob}_on") is expected
    # The name is inside the IR, so compare the IR with it normalized out: a
    # predicate that admits the knob while the emitter adds nothing fails.
    same_ir = _lower_modulo_name(on) == _lower_modulo_name(off)
    same_name = on.kernel_name() == off.kernel_name()
    # Inert: the knob-off kernel under the knob-off name (one cache entry for
    # one kernel). Applied: a new kernel under a new name.
    assert same_ir is (not expected), (knob, on.kernel_name())
    assert same_name is (not expected), (knob, on.kernel_name())


def _knob_variants():
    """Every knob alone where it applies, and the fused combinations."""
    plain = _spec()
    f32 = _spec(state_dtype="f32")
    fused = _spec(**_FUSED, fuse_conv=True, fuse_out_norm=True)
    rn = _spec(**_FUSED, fuse_out_norm=True)
    out = {
        "plain": plain,
        "f32": f32,
        "fused": fused,
        "rn": rn,
        "lh": dc.replace(plain, state_load_hint="streaming"),
        "sh": dc.replace(plain, state_store_hint="streaming"),
        "lh_sh": dc.replace(
            plain, state_load_hint="streaming", state_store_hint="streaming"
        ),
        "wpe1": dc.replace(plain, waves_per_eu=1),
        "wpe4": dc.replace(plain, waves_per_eu=4),
        "dppr": dc.replace(plain, dpp_reduce=True),
        "xcd": dc.replace(plain, xcd_remap=True),
        "sr": dc.replace(plain, stream_rows=True),
        "ic": dc.replace(f32, interleave_cols=True),
        "co": dc.replace(fused, conv_once=True),
        "co_ngo": dc.replace(fused, conv_once=True, norm_gate_once=True),
        "olds": dc.replace(fused, out_lds=True),
        "rn_olds": dc.replace(rn, out_lds=True),
        "co_olds": dc.replace(fused, conv_once=True, out_lds=True),
        "co_ngo_olds": dc.replace(
            fused, conv_once=True, norm_gate_once=True, out_lds=True
        ),
        "simple_lh": _spec(simple=True, state_load_hint="streaming"),
        "simple_wpe": _spec(simple=True, waves_per_eu=2),
        "w1": _spec(**_ONE_WAVE, fuse_out_norm=True),
        "w1_rlf": _spec(**_ONE_WAVE, fuse_out_norm=True, row_loads="first"),
        "w1_co": _spec(**_ONE_WAVE, fuse_out_norm=True, conv_once=True),
        "w1_co_rll": _spec(
            **_ONE_WAVE, fuse_out_norm=True, conv_once=True, row_loads="late"
        ),
        "sa": dc.replace(plain, state_saddr=True),
    }
    tile = ("dpp_reduce", "xcd_remap", "stream_rows", "state_saddr")
    for r in range(2, len(tile) + 1):
        for combo in itertools.combinations(tile, r):
            out["+".join(combo)] = dc.replace(plain, **{k: True for k in combo})
    return out


def test_knob_names_are_injective():
    names = {}
    for label, spec in _knob_variants().items():
        assert is_valid_spec(spec, arch=ARCH)[0], (label, is_valid_spec(spec)[1])
        name = spec.kernel_name()
        assert name not in names, (
            f"{label!r} collides with {names.get(name)!r} on {name!r}; two "
            "different kernels would share one cache entry"
        )
        names[name] = label


# ------------------------------------------------------------ emitted effect


def _nontemporal(ir: str, op: str) -> int:
    return sum(
        1 for line in ir.splitlines() if f" {op} " in line and "!nontemporal" in line
    )


@pytest.mark.parametrize("simple", [False, True])
@pytest.mark.parametrize("state_dtype", ["bf16", "f32"])
def test_state_hints_mark_only_their_own_accesses(simple, state_dtype):
    base = _spec(simple=simple, state_dtype=state_dtype)
    off = _lower(base)
    assert _nontemporal(off, "load") == 0 and _nontemporal(off, "store") == 0
    loads = _lower(dc.replace(base, state_load_hint="streaming"))
    stores = _lower(dc.replace(base, state_store_hint="streaming"))
    # A swapped or dropped hint fails here: each knob reaches only its side.
    assert _nontemporal(loads, "load") > 0 and _nontemporal(loads, "store") == 0
    assert _nontemporal(stores, "store") > 0 and _nontemporal(stores, "load") == 0


@pytest.mark.parametrize("simple", [False, True])
def test_waves_per_eu_sets_the_occupancy_floor(simple):
    assert "amdgpu-waves-per-eu" not in _lower(_spec(simple=simple))
    ir = _lower(_spec(simple=simple, waves_per_eu=4))
    assert '"amdgpu-waves-per-eu"="4,8"' in ir


@pytest.mark.parametrize(
    "wtk, dk, swizzles_left", [(8, 128, False), (16, 128, False), (32, 256, True)]
)
def test_dpp_reduce_replaces_the_xor4_and_xor8_swizzles(wtk, dk, swizzles_left):
    # WTK 8 / 16 reduce over offsets up to 4 / 8, all of which move to DPP;
    # WTK 32 (legal from head_k_dim 256) keeps ds_swizzle for its xor 16.
    base = _spec(warp_threads_k=wtk, head_k_dim=dk, num_warps=1, blocks_per_v_dim=2)
    assert is_valid_spec(base, arch=ARCH)[0]
    assert "ds.swizzle" in _lower(base)
    assert ("ds.swizzle" in _lower(dc.replace(base, dpp_reduce=True))) is swizzles_left


# ---------------------------------------------------------------- row_loads


class _Str(str):
    pass


@pytest.mark.parametrize(
    "value", ["early", "AUTO", "First", "late ", "", None, True, 1, _Str("late")]
)
def test_unknown_row_loads_is_rejected(value):
    # Refused on every spec, the ones it would not change included, and named
    # apart from every legal order: the name keys the launcher cache, which is
    # read before the validator.
    for spec in (_spec(row_loads=value), _spec(**_ONE_WAVE, row_loads=value)):
        ok, why = is_valid_spec(spec, arch=ARCH)
        assert not ok
        assert "row_loads must be one of" in why
        legal = {dc.replace(spec, row_loads=o).kernel_name() for o in ROW_LOADS}
        assert spec.kernel_name() not in legal


_W1 = dict(_ONE_WAVE, fuse_out_norm=True)
# case -> (spec at row_loads="auto", row_loads applies, auto loads late)
_ROW_LOADS_CASES = {
    "plain": (_spec(), False, False),
    "simple": (_spec(simple=True), False, False),
    "w4_cv_rn": (_spec(**_FUSED, fuse_conv=True, fuse_out_norm=True), False, False),
    "w1_rn": (_spec(**dict(_W1, fuse_conv=False)), False, False),
    "w1k8_cv_rn": (_spec(**_W1), True, True),
    "w1k8_cv_rn_co": (_spec(**_W1, conv_once=True), True, False),
    "w1k4_cv_co_kda_f32": (
        _spec(
            **dict(_ONE_WAVE, warp_threads_k=4),
            conv_once=True,
            gate_kind="kda",
            state_dtype="f32",
        ),
        True,
        False,
    ),
    # Any waves_per_eu floor keeps the late order. Under a floor of 4 one wave
    # cannot hold its state loaded first (dispatch declines it), so the
    # case takes a floor of 1.
    "w1k8_cv_rn_co_wpe1": (_spec(**_W1, conv_once=True, waves_per_eu=1), True, True),
    "w1k16_cv_rn_co": (
        _spec(**dict(_W1, warp_threads_k=16), conv_once=True),
        True,
        True,
    ),
    "w1k8_cv_rn_co_d64": (
        _spec(**_W1, conv_once=True, head_k_dim=64, head_v_dim=64),
        True,
        True,
    ),
}


@pytest.mark.parametrize("order", ["first", "late"])
@pytest.mark.parametrize("case", sorted(_ROW_LOADS_CASES))
def test_row_loads_name_and_ir_follow_its_predicate(case, order):
    auto, applies, auto_late = _ROW_LOADS_CASES[case]
    forced = dc.replace(auto, row_loads=order)
    assert is_valid_spec(forced, arch=ARCH)[0], is_valid_spec(forced, arch=ARCH)[1]
    assert row_loads_applies(forced) is applies
    assert auto_late_row_inputs(forced) is auto_late
    late = order == "late" if applies else auto_late
    assert late_row_inputs(forced) is late
    changes = applies and late is not auto_late
    assert row_loads_overrides(forced) is changes
    # Inert, or forced to auto's own order: auto's kernel under auto's name.
    # Forced to the other order: a new kernel under a new name.
    assert (_lower(forced) == _lower(auto)) is (not changes), forced.kernel_name()
    assert (forced.kernel_name() == auto.kernel_name()) is (not changes)
    token = {"first": "_rlf", "late": "_rll"}[order]
    assert forced.kernel_name().endswith(token) is changes


# ---------------------------------------------------------------- state_saddr


def test_state_saddr_defaults_off_and_is_inert_on_simple():
    base = _spec()
    assert base.state_saddr is False
    assert base.state_saddr_on is False
    assert "_sa" not in base.kernel_name()

    simple_off = _spec(simple=True)
    simple_on = _spec(simple=True, state_saddr=True)
    assert not state_saddr_applies(simple_on)
    assert not simple_on.state_saddr_on
    assert simple_on.kernel_name() == simple_off.kernel_name()
    assert _lower(simple_on) == _lower(simple_off)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(),
        dict(state_dtype="f32", interleave_cols=True),
        dict(
            **_FUSED,
            gate_kind="kda",
            state_dtype="f32",
            fuse_conv=True,
            fuse_out_norm=True,
            conv_once=True,
            out_lds=True,
            stream_rows=True,
        ),
    ],
    ids=["plain_bf16_bpv8", "plain_f32_interleaved", "fused_kda_f32_bpv1"],
)
def test_state_saddr_codegen_splits_uniform_base_and_zext_lane_offset(overrides):
    # Use streaming state hints so every state load and store is uniquely
    # tagged with !nontemporal and countable in lowered LLVM IR.
    off = _spec(state_load_hint="streaming", state_store_hint="streaming", **overrides)
    on = dc.replace(off, state_saddr=True)
    assert on.state_saddr_on
    assert "_sa" in on.kernel_name()
    assert on.kernel_name() != off.kernel_name()

    ir_off = _lower(off)
    ir_on = _lower(on)
    assert _lower_modulo_name(on) != _lower_modulo_name(off)
    # Every state load and store is preserved one-for-one.
    assert _nontemporal(ir_on, "load") == _nontemporal(ir_off, "load") > 0
    assert _nontemporal(ir_on, "store") == _nontemporal(ir_off, "store") > 0
    # state_saddr zero-extends the 32-bit uniform head/tile offset and per-lane
    # byte offset to i64 and advances %state via byte-offset GEPs (with element
    # index 0 at the access) instead of per-row element indices.
    assert ir_on.count("zext i32 ") == ir_off.count("zext i32 ") + 2
    assert ir_on.count("getelementptr inbounds i8, ptr addrspace(1)") > ir_off.count(
        "getelementptr inbounds i8, ptr addrspace(1)"
    )
    elem_ty = "float" if on.state_dtype == "f32" else "bfloat"
    zero_idx_pat = f"getelementptr inbounds {elem_ty}, ptr addrspace(1) %gptr_"
    assert sum(
        1
        for line in ir_on.splitlines()
        if zero_idx_pat in line and line.endswith(", i32 0")
    ) == _nontemporal(ir_on, "load") + _nontemporal(ir_on, "store")
    assert (
        sum(
            1
            for line in ir_off.splitlines()
            if zero_idx_pat in line and line.endswith(", i32 0")
        )
        == 0
    )
