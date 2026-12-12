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
    # state_saddr widens the uniform head/tile coordinates to i64 before
    # byte scaling (1 zext for hv_i, +1 for tile_v_start when BPV > 1), plus
    # 1 zext for the 32-bit per-lane byte offset, advancing %state via byte
    # GEPs with element index 0 at the access.
    extra_zext = 2 + int(on.blocks_per_v_dim > 1)
    assert ir_on.count("zext i32 ") == ir_off.count("zext i32 ") + extra_zext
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


def _eval_state_byte_offsets(
    spec: GdnDecodeSpec,
    *,
    bidx: int,
    tid: int,
    read_pool: int,
    write_pool: int,
) -> tuple[list[int], list[int]]:
    """Evaluate every `%state` global load/store byte offset in ``spec``'s IR.

    Models 32-bit wrapping on ``i32`` arithmetic and 64-bit arithmetic on
    ``i64`` so any accidental ``i32`` overflow in state address calculations
    surfaces as a wrong byte offset.
    """
    kernel = build_gdn_decode(spec, arch=ARCH)
    elem_bytes = {"f16": 2, "bf16": 2, "f32": 4}[spec.state_dtype]
    i32_mask = (1 << 32) - 1
    i64_mask = (1 << 64) - 1

    def _signed32(v: int) -> int:
        v &= i32_mask
        return v - (1 << 32) if v & (1 << 31) else v

    def _wrap(v: int, ty_str: str) -> int:
        return v & (i64_mask if ty_str == "i64" else i32_mask)

    # Map SSA value name -> int (for integer values) or ("state", byte_offset)
    # for pointers derived from the ``%state`` kernel parameter.
    env: dict[str, object] = {"%state": ("state", 0)}
    loads: list[int] = []
    stores: list[int] = []

    def _walk(ops) -> None:
        for op in ops:
            name = op.name
            if name == "gpu.thread_id" and op.attrs.get("axis") == "x":
                env[op.result.name] = tid & i32_mask
            elif name == "gpu.block_id" and op.attrs.get("axis") == "x":
                env[op.result.name] = bidx & i32_mask
            elif name == "arith.constant" and op.attrs.get("ity") in ("i32", "i64"):
                env[op.result.name] = _wrap(int(op.attrs["value"]), op.attrs["ity"])
            elif name == "memref.global_load_typed" and op.operands:
                base_name = op.operands[0].name
                if base_name == "%read_indices":
                    env[op.result.name] = read_pool & i32_mask
                elif base_name == "%write_indices":
                    env[op.result.name] = write_pool & i32_mask
            elif name in (
                "arith.add",
                "arith.sub",
                "arith.mul",
                "arith.div",
                "arith.rem",
                "arith.mod",
            ):
                lhs = env.get(op.operands[0].name)
                rhs = env.get(op.operands[1].name)
                if isinstance(lhs, int) and isinstance(rhs, int):
                    ty = str(op.result.type)
                    if name == "arith.add":
                        val = lhs + rhs
                    elif name == "arith.sub":
                        val = lhs - rhs
                    elif name == "arith.mul":
                        val = lhs * rhs
                    elif name == "arith.div":
                        a, b_val = (
                            (_signed32(lhs), _signed32(rhs))
                            if ty == "i32"
                            else (lhs, rhs)
                        )
                        val = int(a / b_val)
                    else:
                        a, b_val = (
                            (_signed32(lhs), _signed32(rhs))
                            if ty == "i32"
                            else (lhs, rhs)
                        )
                        val = a - int(a / b_val) * b_val
                    env[op.result.name] = _wrap(val, ty)
            elif name == "arith.zext":
                src = env.get(op.operands[0].name)
                if isinstance(src, int):
                    env[op.result.name] = src & i32_mask
            elif name == "arith.sext":
                src = env.get(op.operands[0].name)
                if isinstance(src, int):
                    env[op.result.name] = _signed32(src) & i64_mask
            elif name == "tile.global_ptr_add":
                base = env.get(op.operands[0].name)
                off = env.get(op.operands[1].name)
                if (
                    isinstance(base, tuple)
                    and base[0] == "state"
                    and isinstance(off, int)
                ):
                    env[op.result.name] = ("state", base[1] + off)
            elif name in ("memref.global_load_vN", "memref.global_store_vN"):
                base = env.get(op.operands[0].name)
                idx = env.get(op.operands[1].name)
                if (
                    isinstance(base, tuple)
                    and base[0] == "state"
                    and isinstance(idx, int)
                ):
                    byte_off = base[1] + _signed32(idx) * elem_bytes
                    (loads if name == "memref.global_load_vN" else stores).append(
                        byte_off
                    )
            for reg in op.regions:
                _walk(reg.ops)

    _walk(kernel.body.ops)
    return loads, stores


@pytest.mark.parametrize(
    "overrides",
    [
        dict(),
        dict(state_dtype="f32", interleave_cols=True),
        dict(
            head_k_dim=256,
            head_v_dim=128,
            num_warps=2,
            warp_threads_k=16,
            blocks_per_v_dim=4,
            state_dtype="f32",
            interleave_cols=True,
        ),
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
        dict(
            **{**_FUSED, "warp_threads_k": 8},
            gate_kind="kda",
            state_dtype="f32",
            fuse_conv=True,
            fuse_out_norm=True,
            interleave_cols=True,
            conv_once=True,
            out_lds=True,
            stream_rows=True,
        ),
    ],
    ids=[
        "plain_bf16_bpv8",
        "plain_f32_interleaved_bpv8",
        "multi_k_chunk_f32_bpv4",
        "fused_kda_f32_w4k16_bpv1",
        "fused_kda_f32_w4k8_bpv1",
    ],
)
def test_state_saddr_byte_offsets_match_knob_off(overrides):
    off = _spec(**overrides)
    on = dc.replace(off, state_saddr=True)
    assert is_valid_spec(on, arch=ARCH)[0]
    bpv = on.blocks_per_v_dim
    hv = on.num_v_heads
    bs = on.num_warps * on.wave_size
    coords = [
        (0, 0, 0, 0),
        (bpv - 1, bs - 1, 3, 7),
        ((hv - 1) * bpv + bpv - 1, min(bs - 1, 77), 11, 5),
        (hv * bpv + (hv // 2) * bpv + (bpv // 2), bs // 2 + 3, 2, 19),
    ]
    for bidx, tid, read_pool, write_pool in coords:
        loads_off, stores_off = _eval_state_byte_offsets(
            off, bidx=bidx, tid=tid, read_pool=read_pool, write_pool=write_pool
        )
        loads_on, stores_on = _eval_state_byte_offsets(
            on, bidx=bidx, tid=tid, read_pool=read_pool, write_pool=write_pool
        )
        assert loads_on and loads_on == loads_off
        assert stores_on and stores_on == stores_off


@pytest.mark.parametrize(
    "bpv",
    [1, 8],
    ids=["bpv1", "bpv8"],
)
def test_state_saddr_uniform_offset_scales_in_i64(bpv):
    # Large head count whose per-slot state exceeds 4 GiB:
    # HV=32768, DV=256, DK=256, f32 => HV*DV*DK = 2^31 elems, 2^33 bytes.
    # Any i32 head/tile product or i32 byte multiply before zext would wrap.
    spec = _spec(
        num_k_heads=16384,
        num_v_heads=32768,
        head_k_dim=256,
        head_v_dim=256,
        num_warps=2,
        warp_threads_k=16,
        blocks_per_v_dim=bpv,
        state_dtype="f32",
        state_saddr=True,
    )
    assert is_valid_spec(spec, arch=ARCH)[0]
    kernel = build_gdn_decode(spec, arch=ARCH)

    # Structural IR check: locate the uniform offset added to the state slot
    # pointer and verify every multiply/add in its SSA def tree runs in i64
    # (no i32 multiply feeding zext).
    defs: dict[str, object] = {}
    state_ptrs: dict[str, object] = {}

    def _collect(ops) -> None:
        for op in ops:
            if len(op.results) == 1:
                defs[op.result.name] = op
            if op.name == "tile.global_ptr_add":
                state_ptrs[op.result.name] = op
            for reg in op.regions:
                _collect(reg.ops)

    _collect(kernel.body.ops)
    slot_ptrs = {
        name for name, op in state_ptrs.items() if op.operands[0].name == "%state"
    }
    assert slot_ptrs
    uni_offsets = [
        op.operands[1] for op in state_ptrs.values() if op.operands[0].name in slot_ptrs
    ]
    assert len(uni_offsets) == 2  # read slot base and write slot base

    def _assert_i64_scaled(val) -> None:
        op = defs[val.name]
        assert str(val.type) == "i64"
        if op.name == "arith.zext":
            src = defs.get(op.operands[0].name)
            assert (
                src is None
                or src.name != "arith.mul"
                or (
                    # tile_v_start = (bidx % BPV) * TILE_V is a small row index
                    # (< DV), never a byte or head-stride product.
                    src.operands[1].name in defs
                    and defs[src.operands[1].name].attrs.get("value")
                    == spec.head_v_dim // bpv
                )
            )
            return
        if op.name == "arith.constant":
            assert op.attrs.get("ity") == "i64"
            return
        assert op.name in ("arith.mul", "arith.add"), op.name
        for operand in op.operands:
            _assert_i64_scaled(operand)

    for off_val in uni_offsets:
        assert defs[off_val.name].name in ("arith.mul", "arith.add")
        _assert_i64_scaled(off_val)

    # Boundary arithmetic check: evaluate at the last value head (hv = 32767),
    # where hv * DV * DK * 4 exceeds 2^32 (and 2^31).
    hv = spec.num_v_heads - 1
    tile_v_idx = bpv - 1
    bidx = hv * bpv + tile_v_idx
    tid = 77
    read_pool, write_pool = 1, 2
    loads, stores = _eval_state_byte_offsets(
        spec, bidx=bidx, tid=tid, read_pool=read_pool, write_pool=write_pool
    )
    eb = 4
    slot_bytes = spec.num_v_heads * spec.head_v_dim * spec.head_k_dim * eb
    wtk = spec.warp_threads_k
    wtv = spec.wave_size // wtk
    wgroup_v = spec.num_warps * wtv
    tile_v_start = tile_v_idx * (spec.head_v_dim // bpv)
    wid, w_tid = tid // spec.wave_size, tid % spec.wave_size
    gv_start = wid * wtv + (w_tid // wtk)
    warp_k_start = (w_tid % wtk) * 8
    warp_tile_k = wtk * 8
    expected_in_slot = [
        (
            hv * spec.head_v_dim * spec.head_k_dim
            + (tile_v_start + gv_start + vi * wgroup_v) * spec.head_k_dim
            + (warp_k_start + ki * warp_tile_k)
        )
        * eb
        for vi in range(spec.rows_per_lane)
        for ki in range(spec.head_k_dim // warp_tile_k)
    ]
    assert loads == [read_pool * slot_bytes + o for o in expected_in_slot]
    assert stores == [write_pool * slot_bytes + o for o in expected_in_slot]
    assert min(expected_in_slot) > (1 << 32)
