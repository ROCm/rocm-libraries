# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-device numerics of every performance knob (ALGORITHM.md §4.10).

Each knob in ``KNOBS`` is switched on alone, on every tile of every class it
applies to: gate kind (gdn / kda) x plain / fused x state dtype (bf16 / f32),
at the default heads (DK = DV = 128). A plain class runs every registered tile
(``CONFIGURED_TILES``) and the reference path; a fused class runs every BPV=1
tile of the same warp and K-lane counts. A knob is skipped on a tile where its
``*_applies`` predicate is False or the validator rejects the spec: there it
emits the knob-off kernel, which the host test ``test_gdn_decode_knobs.py``
pins byte for byte. Every knob in ``KNOBS`` also runs at DK = DV = 64 and 256,
and ``out_lds`` at DV = 256 and 512 and with two store rounds. ``row_loads``,
which only applies to single-wave ``fuse_conv`` tiles, has its own tests: each
forced order on every such BPV=1 tile at DK = DV = 128, and on a set of them at
DK = DV = 64 and with an f16 state; at DK = DV = 256, where dispatch
declines every forced order (the state does not fit one wave's registers), the
single-wave kernels it admits run against the reference. All twelve knobs also
run at once.

The sweeps above use bf16 I/O. f16 I/O runs every knob with a bf16 and an
f32 state on the default tile, the reference path and the fused (4,16,1) tile
in every fusion mode the knob accepts; an f16 state runs the same specs
against the fp32 reference only (see ``test_knob_with_f16_state``).

``check`` scores the output, the written recurrent state, the written conv
state, and every untouched pool page against the fp32 reference, so a knob
that misplaces, drops or races a write fails. The knobs documented as running
the same floating-point operations are also compared bit for bit with the
knob-off kernel on identical inputs (an f16 output with out_lds, or with
conv_once under the per-lane norm, within one f16 ulp, see ``_assert_bitwise``).

Needs a real gfx950; marked ``gpu`` and skipped elsewhere.
"""

from __future__ import annotations

import dataclasses as dc
from itertools import product

import numpy as np
import pytest
from rocke.core.dtypes import dtype_info
from rocke.numeric import storage
from rocke.tests.gpu import probe_device_arch
from rocke.tests.lanes import arch_skip_reason

from ._gdn_row_loads import (
    FUSED_HEADS,
    row_loads_auto,
    row_loads_forced,
    row_loads_variants,
)

ARCH = "gfx950"

pytestmark = pytest.mark.gpu

requires_gfx950 = pytest.mark.skipif(
    probe_device_arch()[0] != ARCH,
    reason=arch_skip_reason(("gfx950",), f"needs a {ARCH} device"),
)

# knob -> the spec overrides that switch it on (norm_gate_once needs conv_once)
KNOBS = {
    "state_load_hint": dict(state_load_hint="streaming"),
    "state_store_hint": dict(state_store_hint="streaming"),
    "dpp_reduce": dict(dpp_reduce=True),
    "xcd_remap": dict(xcd_remap=True),
    "stream_rows": dict(stream_rows=True),
    "interleave_cols": dict(interleave_cols=True),
    "conv_once": dict(conv_once=True),
    "norm_gate_once": dict(conv_once=True, norm_gate_once=True),
    "out_lds": dict(out_lds=True),
    "state_saddr": dict(state_saddr=True),
    "waves_per_eu": dict(waves_per_eu=4),
}


def _plain_tiles():
    """Every registered tile, then the reference path."""
    from dispatch.gdn.gfx950 import CONFIGURED_TILES

    tiles = [
        dict(num_warps=nw, warp_threads_k=wtk, blocks_per_v_dim=bpv)
        for nw, wtk, bpv in CONFIGURED_TILES
    ]
    return tiles + [dict(simple=True)]


def _fused_tiles():
    """Every BPV=1 tile of the registered warp and K-lane counts."""
    from dispatch.gdn.gfx950 import NUM_WARPS, WARP_THREADS_K

    return [
        dict(num_warps=nw, warp_threads_k=wtk, blocks_per_v_dim=1)
        for nw, wtk in product(NUM_WARPS, WARP_THREADS_K)
    ]


def _applies(spec, knob) -> bool:
    from kernels.gfx950 import gdn_decode as g

    pred = {
        "dpp_reduce": g.dpp_reduce_applies,
        "xcd_remap": g.xcd_remap_applies,
        "stream_rows": g.stream_rows_applies,
        "interleave_cols": g.interleave_cols_applies,
        "state_saddr": g.state_saddr_applies,
    }.get(knob)
    return pred is None or pred(spec)


def _knob_specs(knob, gate, fused, state_dtype):
    """Every legal knob-on spec of one class where the knob changes code."""
    from dispatch.gdn.rules import is_dispatchable_spec
    from kernels.gfx950.gdn_decode import GdnDecodeSpec

    base = dict(gate_kind=gate, state_dtype=state_dtype, **KNOBS[knob])
    if fused:
        heads = FUSED_HEADS
        tiles = _fused_tiles()
        # conv only, norm only, both: each fused knob runs on every mode it
        # accepts.
        modes = [(True, False), (False, True), (True, True)]
    else:
        heads = {}
        tiles = _plain_tiles()
        modes = [(False, False)]
    specs = []
    for tile, (conv, norm) in product(tiles, modes):
        spec = dc.replace(
            GdnDecodeSpec(),
            **heads,
            **base,
            **tile,
            fuse_conv=conv,
            fuse_out_norm=norm,
        )
        if is_dispatchable_spec(spec, arch=ARCH)[0] and _applies(spec, knob):
            specs.append(spec)
    return specs


def _assert_exact(spec, batch):
    from builders.gfx950.gdn.gdn_decode import check

    verdict = check(spec, batch)
    assert verdict.passed, (spec.kernel_name(), batch, verdict)


@requires_gfx950
@pytest.mark.parametrize("knob", sorted(KNOBS))
@pytest.mark.parametrize("gate", ["gdn", "kda"])
@pytest.mark.parametrize("fused", [False, True], ids=["plain", "fused"])
@pytest.mark.parametrize("state_dtype", ["bf16", "f32"])
def test_knob_on_every_tile_it_applies_to(knob, gate, fused, state_dtype):
    specs = _knob_specs(knob, gate, fused, state_dtype)
    if not specs:
        # Only the fused-only knobs on a plain class and interleave_cols on a
        # 2-byte state have no tile to change.
        assert (not fused and knob in ("conv_once", "norm_gate_once", "out_lds")) or (
            knob == "interleave_cols" and state_dtype != "f32"
        ), (knob, gate, fused, state_dtype)
        pytest.skip(f"{knob} changes no code in this class")
    for spec in specs:
        _assert_exact(spec, 3)


@requires_gfx950
@pytest.mark.parametrize("fused", [False, True], ids=["plain", "fused"])
@pytest.mark.parametrize("batch", [1, 2, 3, 4, 13, 16])
def test_xcd_remap_on_a_grid_that_is_not_a_multiple_of_8(fused, batch):
    """Five heads at BPV=1: grids of 5, 10, 15, 20, 65 and 80 workgroups.
    The remap must be a bijection, or a head is computed twice and another
    never. At 10, 20 and 65 (npid % 8 in 1..6, npid > 8) some XCDs get one
    workgroup fewer, so the remap's short-XCD correction is nonzero there;
    at 5, 15 and 80 it is always 0."""
    from dispatch.gdn.rules import is_dispatchable_spec
    from kernels.gfx950.gdn_decode import GdnDecodeSpec

    spec = dc.replace(
        GdnDecodeSpec(),
        num_k_heads=5,
        num_v_heads=5,
        num_warps=2,
        warp_threads_k=16,
        blocks_per_v_dim=1,
        fuse_conv=fused,
        fuse_out_norm=fused,
        xcd_remap=True,
    )
    assert is_dispatchable_spec(spec, arch=ARCH)[0], is_dispatchable_spec(
        spec, arch=ARCH
    )[1]
    _assert_exact(spec, batch)


@requires_gfx950
@pytest.mark.parametrize("gate", ["gdn", "kda"])
@pytest.mark.parametrize("state_dtype", ["bf16", "f32"])
def test_every_knob_together(gate, state_dtype):
    """All twelve knobs on at once, at the fused (4,16,1) and (1,16,1) tiles
    (``row_loads`` forces ``"first"``, the order auto does not choose there;
    it changes code only on the one-wave tile). The one wave's state, loaded
    first, does not fit the registers of a waves_per_eu=4 wave
    (dispatch declines it), so its floor is 1."""
    from kernels.gfx950.gdn_decode import GdnDecodeSpec

    for nw in (1, 4):
        knobs = {"row_loads": "first"}
        for kw in KNOBS.values():
            knobs.update(kw)
        if nw == 1:
            knobs["waves_per_eu"] = 1
        spec = dc.replace(
            GdnDecodeSpec(),
            num_k_heads=16,
            num_v_heads=16,
            gate_kind=gate,
            state_dtype=state_dtype,
            num_warps=nw,
            warp_threads_k=16,
            blocks_per_v_dim=1,
            fuse_conv=True,
            fuse_out_norm=True,
            **knobs,
        )
        for batch in (1, 16):
            _assert_exact(spec, batch)


# The knobs ALGORITHM.md §4.10 says run the same floating-point operations on
# the same values. The fp32 tolerance above cannot tell a reordered sum from
# the original, so these are compared to the knob-off kernel bit for bit.
_BITWISE_KNOBS = [
    "state_load_hint",
    "state_store_hint",
    "dpp_reduce",
    "xcd_remap",
    "stream_rows",
    "conv_once",
    "out_lds",
    "state_saddr",
    "waves_per_eu",
]


def _f16_ulps(x, y):
    """Elementwise distance in ulps (units in the last place) of two 16-bit
    float arrays, through their bit patterns mapped to ordered integers."""

    def ordered(t):
        i = t.view(np.int16).astype(np.int32)
        return np.where(i < 0, -32768 - i, i)

    return np.abs(ordered(x) - ordered(y))


def _assert_bitwise(spec, knob):
    """``spec`` and its knob-off twin give identical output, state and conv
    state on identical inputs. Exception: with f16 output, ``out`` may differ
    by one f16 ulp under out_lds, or under conv_once with the per-lane norm
    (fuse_out_norm). The
    compiler may fold the last multiply and the f32 -> f16 conversion into one
    v_fma_mixlo_f16 (one rounding) in one kernel and round twice in the other:
    out_lds rounds twice where the knob-off path folds (seen in the ROCm 7.13
    code object), and with the norm the LLVM 24 compiler folds every out
    element of the knob-off kernel and none of the conv_once one, where LLVM
    20 folds both (seen in the code objects; not pinned by a test).

    Blind spot: with f16 output, a bug in those kernels that moves ``out`` by
    at most one ulp passes here. The bf16-output comparisons run the same IR
    bit for bit and are the guard for that."""
    out_ulps = int(
        spec.dtype == "f16"
        and (knob == "out_lds" or (knob == "conv_once" and spec.fuse_out_norm))
    )
    _assert_same_bits(_knob_off(spec, knob), spec, out_ulps=out_ulps)


def _knob_off(spec, knob):
    """``spec`` with ``knob`` back at its default."""
    default = spec.__class__()
    return dc.replace(spec, **{k: getattr(default, k) for k in KNOBS[knob]})


def _has_knob_off_twin(spec, knob) -> bool:
    """Whether dispatch admits ``spec`` with ``knob`` off, the twin
    ``_assert_bitwise`` compares it with. On one wave, stream_rows can fit a
    state that the knob-off kernel, loading every row first, cannot."""
    from dispatch.gdn.rules import is_dispatchable_spec

    return is_dispatchable_spec(_knob_off(spec, knob), arch=ARCH)[0]


def _assert_same_bits(off, spec, *, batch=3, out_ulps=0, state_ulps=0):
    """``off`` and ``spec`` give identical output, state and conv state on
    identical inputs, except that ``out`` may differ by up to ``out_ulps`` and
    the state by up to ``state_ulps`` f16 ulps per element."""
    from builders.gfx950.gdn.gdn_decode import (
        input_dtypes,
        launcher_for,
        make_inputs,
        run_values,
    )

    inp = make_inputs(off, batch)
    arms = [run_values(s, inp, launcher_for(s), batch) for s in (off, spec)]
    dtypes = dict(input_dtypes(spec), out=dtype_info(spec.dtype).name)
    allowed_ulps = {"out": out_ulps, "state": state_ulps}
    for key in ("out", "state") + (("conv_state",) if spec.fuse_conv else ()):
        a, b = arms[0][key], arms[1][key]
        if allowed_ulps.get(key):
            ulps = int(_f16_ulps(a, b).max())
            assert ulps <= allowed_ulps[key], (spec.kernel_name(), key, ulps)
        else:
            # Equal values (+0 == -0, NaN never equal), as the knob-off kernel
            # is the reference here.
            values_a = storage.decode(a, dtypes[key])
            values_b = storage.decode(b, dtypes[key])
            assert np.array_equal(values_a, values_b), (spec.kernel_name(), key)


@requires_gfx950
@pytest.mark.parametrize("knob", _BITWISE_KNOBS)
@pytest.mark.parametrize("gate", ["gdn", "kda"])
@pytest.mark.parametrize("state_dtype", ["bf16", "f32"])
def test_knob_output_is_bitwise_the_knob_off_output(knob, gate, state_dtype):
    specs = [
        s
        for fused in (False, True)
        for s in _knob_specs(knob, gate, fused, state_dtype)
        if _has_knob_off_twin(s, knob)
    ]
    assert specs, (knob, gate, state_dtype)
    for spec in specs:
        _assert_bitwise(spec, knob)


@requires_gfx950
@pytest.mark.parametrize("gate", ["gdn", "kda"])
@pytest.mark.parametrize("num_warps", [1, 2, 4])
@pytest.mark.parametrize("fuse_out_norm", [False, True], ids=["cv", "cv_rn"])
def test_conv_once_in_place_slots(gate, num_warps, fuse_out_norm):
    """read slot == write slot: conv_once shifts each channel's taps from the
    thread that read them, with no barrier, so the in-place shift must stay
    exact with any number of waves. The pool keeps its ``batch + 1`` spare
    pages, which ``check`` compares too, so a write that lands on a spare page
    fails.

    Blind spot: read slot == write slot, so a write misplaced onto the read slot
    passes here. test_knob_on_every_tile_it_applies_to (disjoint read and write
    slots) is the guard for that."""
    from builders.gfx950.gdn.gdn_decode import check
    from kernels.gfx950.gdn_decode import GdnDecodeSpec

    spec = dc.replace(
        GdnDecodeSpec(),
        num_k_heads=16,
        num_v_heads=16,
        gate_kind=gate,
        num_warps=num_warps,
        warp_threads_k=16,
        blocks_per_v_dim=1,
        fuse_conv=True,
        fuse_out_norm=fuse_out_norm,
        conv_once=True,
        norm_gate_once=fuse_out_norm,
    )
    verdict = check(spec, 8, disjoint_writes=False)
    assert verdict.passed, (spec.kernel_name(), verdict)


# (plain tile, fused tile) per head dim DK = DV: both have more than one state
# row per lane and WTK >= 8, so every tile-dependent knob changes code.
_HEAD_DIM_TILES = {
    64: ((2, 8, 2), (2, 8, 1)),
    256: ((2, 16, 8), (8, 16, 1)),
}


@requires_gfx950
@pytest.mark.parametrize("knob", sorted(KNOBS))
@pytest.mark.parametrize("head_dim", sorted(_HEAD_DIM_TILES))
@pytest.mark.parametrize("gate", ["gdn", "kda"])
@pytest.mark.parametrize("state_dtype", ["bf16", "f32"])
def test_knob_at_other_head_dims(knob, head_dim, gate, state_dtype):
    """Every knob at DK = DV = 64 and 256, warp-tiled and in every fused
    mode it accepts; the bit-for-bit knobs also against the knob-off kernel."""
    from dispatch.gdn.rules import is_dispatchable_spec
    from kernels.gfx950.gdn_decode import GdnDecodeSpec

    (pw, pk, pb), (fw, fk, fb) = _HEAD_DIM_TILES[head_dim]
    base = dc.replace(
        GdnDecodeSpec(),
        head_k_dim=head_dim,
        head_v_dim=head_dim,
        gate_kind=gate,
        state_dtype=state_dtype,
        **KNOBS[knob],
    )
    cands = [dc.replace(base, num_warps=pw, warp_threads_k=pk, blocks_per_v_dim=pb)] + [
        dc.replace(
            base,
            **FUSED_HEADS,
            num_warps=fw,
            warp_threads_k=fk,
            blocks_per_v_dim=fb,
            fuse_conv=conv,
            fuse_out_norm=norm,
        )
        for conv, norm in ((True, False), (False, True), (True, True))
    ]
    specs = [
        s for s in cands if is_dispatchable_spec(s, arch=ARCH)[0] and _applies(s, knob)
    ]
    assert specs or (knob == "interleave_cols" and state_dtype != "f32")
    for spec in specs:
        _assert_exact(spec, 3)
        if knob in _BITWISE_KNOBS and _has_knob_off_twin(spec, knob):
            _assert_bitwise(spec, knob)


# out_lds row groups wider than the DK = DV = 128 tiles' 2 rows per storing
# lane: 4 rows (DV = 256), 8 rows (DV = 512), and DV / 8 = 72 storing lanes on
# a 64-lane workgroup, so the second store round is partly guarded off.
_WIDE_OUT_LDS = {
    "dv256": dict(num_k_heads=16, num_v_heads=16, head_v_dim=256, num_warps=8),
    "dv512": dict(num_k_heads=16, num_v_heads=16, head_v_dim=512, num_warps=16),
    "2rounds": dict(
        num_k_heads=4,
        num_v_heads=4,
        head_k_dim=8,
        head_v_dim=576,
        num_warps=1,
        warp_threads_k=1,
    ),
}


@requires_gfx950
@pytest.mark.parametrize("case", sorted(_WIDE_OUT_LDS))
@pytest.mark.parametrize(
    "mode",
    [
        dict(fuse_out_norm=True),
        dict(fuse_conv=True, fuse_out_norm=True),
        dict(fuse_conv=True, fuse_out_norm=True, conv_once=True, norm_gate_once=True),
    ],
    ids=["rn", "cv_rn", "cv_rn_ngo"],
)
@pytest.mark.parametrize("gate", ["gdn", "kda"])
@pytest.mark.parametrize("state_dtype", ["bf16", "f32"])
def test_out_lds_wide_row_groups(case, mode, gate, state_dtype):
    from dispatch.gdn.rules import is_dispatchable_spec
    from kernels.gfx950.gdn_decode import GdnDecodeSpec

    spec = dc.replace(
        GdnDecodeSpec(),
        gate_kind=gate,
        state_dtype=state_dtype,
        blocks_per_v_dim=1,
        out_lds=True,
        **{"warp_threads_k": 16, **_WIDE_OUT_LDS[case]},
        **mode,
    )
    assert is_dispatchable_spec(spec, arch=ARCH)[0], is_dispatchable_spec(
        spec, arch=ARCH
    )[1]
    for batch in (1, 3):
        _assert_exact(spec, batch)
    _assert_bitwise(spec, "out_lds")


def _f16_io_specs(knob, gate, state_dtype):
    """Knob-on specs with f16 I/O where the knob changes code: the default
    tile, the reference path, and the fused (4,16,1) tile in every fusion
    mode the knob accepts."""
    from dispatch.gdn.rules import is_dispatchable_spec
    from kernels.gfx950.gdn_decode import GdnDecodeSpec

    base = dc.replace(
        GdnDecodeSpec(),
        dtype="f16",
        gate_kind=gate,
        state_dtype=state_dtype,
        **KNOBS[knob],
    )
    cands = [base, dc.replace(base, simple=True)] + [
        dc.replace(
            base,
            **FUSED_HEADS,
            num_warps=4,
            warp_threads_k=16,
            blocks_per_v_dim=1,
            fuse_conv=conv,
            fuse_out_norm=norm,
        )
        for conv, norm in ((True, False), (False, True), (True, True))
    ]
    specs = [
        s for s in cands if is_dispatchable_spec(s, arch=ARCH)[0] and _applies(s, knob)
    ]
    assert specs, (knob, gate, state_dtype)
    return specs


# interleave_cols changes code only with an f32 state, so it is left out of
# the 2-byte-state cases rather than skipped there.
_F16_IO_CASES = [
    (knob, state_dtype)
    for knob in sorted(KNOBS)
    for state_dtype in ("bf16", "f32")
    if knob != "interleave_cols" or state_dtype == "f32"
]


@requires_gfx950
@pytest.mark.parametrize("knob, state_dtype", _F16_IO_CASES)
@pytest.mark.parametrize("gate", ["gdn", "kda"])
def test_knob_with_f16_io(knob, state_dtype, gate):
    """f16 I/O is an admitted dtype, and the knobs add f16-sensitive loads and
    stores (conv_once's per-channel taps, out_lds's packed stores, the
    interleave_cols runs): each knob against the fp32 reference, and the
    bit-for-bit knobs also against the knob-off kernel (an f16 ``out`` within
    one ulp where ``_assert_bitwise`` allows it)."""
    for spec in _f16_io_specs(knob, gate, state_dtype):
        _assert_exact(spec, 3)
        if knob in _BITWISE_KNOBS and _has_knob_off_twin(spec, knob):
            _assert_bitwise(spec, knob)


@requires_gfx950
@pytest.mark.parametrize("knob", sorted(set(KNOBS) - {"interleave_cols"}))
@pytest.mark.parametrize("gate", ["gdn", "kda"])
def test_knob_with_f16_state(knob, gate):
    """An f16 state with f16 I/O, against the fp32 reference only. Bit
    identity with the knob-off kernel is not claimed for an f16 state: it
    has not been established that both round the state the same way.
    (interleave_cols needs an f32 state.)"""
    for spec in _f16_io_specs(knob, gate, "f16"):
        _assert_exact(spec, 3)


def _row_loads_pair(gate, state_dtype, head_dim, dtype, wtk, norm, variant):
    """(``row_loads_auto``, the same spec forced to the order auto does not
    choose); None where dispatch declines either of them."""
    return _row_loads_pair_of(
        row_loads_auto(gate, state_dtype, head_dim, dtype, wtk, norm, variant)
    )


def _row_loads_pair_of(auto):
    """(``auto``, ``auto`` forced to the order it does not choose); None where
    dispatch declines either of them."""
    from dispatch.gdn.rules import is_dispatchable_spec

    if not is_dispatchable_spec(auto, arch=ARCH)[0]:
        return None
    forced = row_loads_forced(auto)
    if not is_dispatchable_spec(forced, arch=ARCH)[0]:
        return None
    return auto, forced


def _row_loads_pairs(gate, state_dtype, head_dim=128, dtype="bf16", wtks=None):
    """Every valid ``_row_loads_pair`` on the single-wave BPV=1 fused tiles (or
    those with ``wtks`` K lanes), with the norm off and on, in each variant."""
    if wtks is None:
        wtks = [t["warp_threads_k"] for t in _fused_tiles() if t["num_warps"] == 1]
    for wtk in wtks:
        for norm, variant in product((False, True), row_loads_variants(state_dtype)):
            pair = _row_loads_pair(
                gate, state_dtype, head_dim, dtype, wtk, norm, variant
            )
            if pair is not None:
                yield pair


def _assert_row_loads_pair(auto, forced):
    """The forced order against the fp32 reference, and bit for bit against
    the auto order; an f16 state under the per-lane norm within one f16 ulp
    (``test_row_loads_at_other_head_dims_and_an_f16_state`` says why)."""
    _assert_exact(forced, 3)
    ulps = 1 if (forced.state_dtype == "f16" and forced.fuse_out_norm) else 0
    _assert_same_bits(auto, forced, state_ulps=ulps)


# Pairs per (gate, state dtype) at DK = DV = 128: WTK 1, 2, 4, 8 and 16 (32
# needs DK >= 256) x two fused modes x the variants dispatch admits.
# conv_once_wpe4 is refused on every tile (its state, loaded ahead of the math,
# does not fit the 128 registers a waves_per_eu=4 wave has), and with KDA and an
# f32 state so is every variant at WTK 1 (test_gdn_decode_spec.py).
_SINGLE_WAVE_PAIRS = {
    ("gdn", "bf16"): 5 * 2 * 3,
    ("gdn", "f32"): 5 * 2 * 3,
    ("kda", "bf16"): 5 * 2 * 3,
    ("kda", "f32"): 4 * 2 * 3,
}


@requires_gfx950
@pytest.mark.parametrize("gate", ["gdn", "kda"])
@pytest.mark.parametrize("state_dtype", ["bf16", "f32"])
def test_row_loads_on_every_single_wave_fused_tile(gate, state_dtype):
    """Each forced row_loads order against the fp32 reference, and bit for
    bit against the auto order it replaces: it moves loads and, without
    conv_once, the v conv + SiLU that consumes them, not the set of
    operations (ALGORITHM.md §4.3)."""
    pairs = list(_row_loads_pairs(gate, state_dtype))
    assert len(pairs) == _SINGLE_WAVE_PAIRS[gate, state_dtype], len(pairs)
    for auto, forced in pairs:
        _assert_row_loads_pair(auto, forced)


@dc.dataclass(frozen=True)
class _RowLoadsCase:
    """A set of row_loads pairs: DK = DV, the I/O and state dtypes, the K lanes
    of the single-wave tiles run, the number of pairs that makes per gate, and
    the forced orders that change code there."""

    head_dim: int
    dtype: str
    state_dtype: str
    wtks: tuple[int, ...]
    pairs_per_gate: int
    orders: frozenset[str]


# Auto loads late everywhere but at DK = DV = 128 with conv_once at WTK 4 / 8,
# so only the f16 case, at DK = DV = 128, forces "late" too. Each case runs two
# K lane counts x two fused modes x four variants less the conv_once_wpe4 pairs
# dispatch declines: at WTK 1 for DK = DV = 64, at both K lane counts for
# the f16 case. No pair exists at DK = DV = 256: one wave cannot hold its
# state there unless it streams the rows in auto's late order, so the forced
# order is refused (test_one_wave_streams_rows_at_dk256 runs what remains).
_FIRST = frozenset({"first"})
_ROW_LOADS_OTHER = {
    "dk64": _RowLoadsCase(64, "bf16", "bf16", (1, 8), 2 * 2 * 4 - 2, _FIRST),
    "dk64_stf32": _RowLoadsCase(64, "bf16", "f32", (1, 8), 2 * 2 * 4 - 2, _FIRST),
    "f16": _RowLoadsCase(
        128, "f16", "f16", (4, 16), 2 * 2 * 4 - 4, frozenset({"first", "late"})
    ),
}


@requires_gfx950
@pytest.mark.parametrize("case", sorted(_ROW_LOADS_OTHER))
@pytest.mark.parametrize("gate", ["gdn", "kda"])
def test_row_loads_at_other_head_dims_and_an_f16_state(case, gate):
    """The forced orders the walk lists at DK = DV = 64 and with an f16
    state, on a set of single-wave fused tiles: against the fp32 reference and
    bit for bit against the auto order. With an f16 state the output and conv
    state are bit for bit. With the per-lane norm (fuse_out_norm) the compiler
    also folds the final f32 -> f16 rounding of a state element into its FMA
    (v_fma_mix) for a different set of elements in each order (seen in the ISA
    with the ROCm 7.1.0 comgr), so there the state may differ by one f16 ulp;
    without the norm an f16 state has no v_fma_mix in either order and the same
    number of v_pk_fma_f32 and v_cvt_pk_f16_f32 (the state-rounding
    instructions), so the state is compared bit for bit."""
    row_loads = _ROW_LOADS_OTHER[case]
    pairs = list(
        _row_loads_pairs(
            gate,
            row_loads.state_dtype,
            row_loads.head_dim,
            row_loads.dtype,
            row_loads.wtks,
        )
    )
    assert len(pairs) == row_loads.pairs_per_gate, len(pairs)
    assert {forced.row_loads for _auto, forced in pairs} == row_loads.orders
    for auto, forced in pairs:
        _assert_row_loads_pair(auto, forced)


@requires_gfx950
@pytest.mark.parametrize("gate", ["gdn", "kda"])
@pytest.mark.parametrize("state_dtype", ["bf16", "f32"])
def test_one_wave_streams_rows_at_dk256(gate, state_dtype):
    """The single-wave fuse_conv kernels dispatch admits at DK = DV =
    256, against the fp32 reference: auto with stream_rows, which loads each
    row's state late and holds one row at a time, alone and with the other
    register-heavy knobs (the ``heavy`` variant), at WTK 8, 16 and 32 (the
    xor-16 stage of the in-group sum), the norm off and on. The stream_rows-only
    kernels at WTK 32 are the gdn_decode golden's DK = DV = 256 cases."""
    from dispatch.gdn.rules import is_dispatchable_spec

    for wtk, norm in product((8, 16, 32), (False, True)):
        plain = row_loads_auto(gate, state_dtype, 256, "bf16", wtk, norm, "plain")
        heavy = row_loads_auto(gate, state_dtype, 256, "bf16", wtk, norm, "heavy")
        for spec in (dc.replace(plain, stream_rows=True), heavy):
            ok, why = is_dispatchable_spec(spec, arch=ARCH)
            assert ok, why
            _assert_exact(spec, 3)


@requires_gfx950
@pytest.mark.parametrize("gate", ["gdn", "kda"])
@pytest.mark.parametrize("state_dtype", ["bf16", "f32"])
def test_row_loads_first_under_a_waves_per_eu_floor(gate, state_dtype):
    """Under a waves_per_eu floor auto keeps the late order even where
    conv_once would load first (DK = DV = 128, WTK 4 and 8): the forced first
    order there, at the floor of 1 that fits one wave, against the fp32
    reference and bit for bit against auto, the norm off and on. The KDA f32
    pair at WTK 8 with the norm is the gdn_decode golden's floor case."""
    for wtk, norm in product((4, 8), (False, True)):
        auto = dc.replace(
            row_loads_auto(gate, state_dtype, 128, "bf16", wtk, norm, "conv_once"),
            waves_per_eu=1,
        )
        pair = _row_loads_pair_of(auto)
        assert pair is not None, auto.kernel_name()
        assert pair[1].row_loads == "first", pair[1].kernel_name()
        _assert_row_loads_pair(*pair)


@requires_gfx950
def test_a_mistyped_row_loads_is_refused_after_auto_launched():
    """The launcher cache is keyed on the kernel name and read before the
    validator: a malformed ``row_loads`` must not find auto's launcher."""
    from builders.gfx950.gdn.gdn_decode import launcher_for

    auto, _forced = next(_row_loads_pairs("kda", "f32", wtks=(4,)))
    launcher_for(auto)
    for value in ("LATE", "late ", None, 1):
        with pytest.raises(ValueError, match="row_loads must be one of"):
            launcher_for(dc.replace(auto, row_loads=value))
