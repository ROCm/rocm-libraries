# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""F8 step 6: `SyncLedger.wait_keeping`, the bare barrier, `LagRing`, `MmaStream`, `MmaOperandTrReader32`,
`AsyncLdsRowCopy.slot_offset`, and the gfx950 kernel `atom_attn_fwd_gfx950` (level A). CPU only.
"""

from __future__ import annotations

import pytest

from rocke.core.ir import F16
from rocke.tiling.copy import AsyncLdsRowCopy, MmaOperandTrReader32
from rocke.tiling.lds_tile import make_lds_tile
from rocke.tiling.pipeline import LagRing, MmaStream
from rocke.tiling.sync import Counter, SyncLedger, WaitError
from rocke.tests.helpers.tiling.test_f8_movers import Lane


class Rec(Lane):
    """A builder that records the wait and barrier calls and the transpose reads."""

    def __init__(self):
        super().__init__()
        self.log = []

    def s_waitcnt(self, **kw):
        self.log.append(("wait", kw))

    def s_barrier_bare(self):
        self.log.append(("barrier_bare",))

    def sync_lds_only(self):
        self.log.append(("barrier_lds",))

    def zext(self, v, _t):
        return v

    def const_i64(self, v):
        return v

    def ds_read_tr16_b64(self, buf, *idx, dtype=None):
        return ("tr", idx)

    def vec_concat(self, a, b):
        return (a, b)


# -- SyncLedger ---------------------------------------------------------------------------------------
def test_wait_keeping_proves_the_wait():
    led = SyncLedger("gfx950")
    k = led.issue(Counter.VM, 8, ring="K")
    led.issue(Counter.VM, 8, ring="V")
    b = Rec()
    assert led.wait_keeping(b, Counter.VM, 2, k) == {Counter.VM: 2}
    assert b.log == [("wait", {"vmcnt": 2})]
    # The wait cut the V group: 2 of its 8 operations are still in flight.
    assert [(t.ring, t.ops) for t in led.pending(Counter.VM)] == [("V", 2)]


def test_wait_keeping_refuses_a_weak_wait():
    led = SyncLedger("gfx950")
    k = led.issue(Counter.VM, 8, ring="K")
    led.issue(Counter.VM, 8, ring="V")
    with pytest.raises(WaitError, match="at most 8"):
        led.wait_keeping(Rec(), Counter.VM, 9, k)
    assert led.wait_keeping(Rec(), Counter.VM, 8, k) == {
        Counter.VM: 8
    }  # the exact value is allowed


def test_wait_keeping_emits_nothing_for_a_group_not_in_flight():
    led = SyncLedger("gfx950")
    k = led.issue(Counter.VM, 8)
    led.drain(Rec(), Counter.VM)
    b = Rec()
    assert led.wait_keeping(b, Counter.VM, 2, k) == {} and b.log == []


def test_bare_barrier_drains_nothing():
    led = SyncLedger("gfx950")
    led.issue(Counter.VM, 4)
    b = Rec()
    led.barrier(b, "bare")
    assert b.log == [("barrier_bare",)] and led.pending(Counter.VM)
    with pytest.raises(ValueError, match="bare"):
        led.barrier(b, "other")


# -- LagRing ----------------------------------------------------------------------------------------
def _ring(keep=2):
    return LagRing(
        SyncLedger("gfx950"), (("K", 8), ("V", 8)), need="K", slots=2, keep=keep
    )


def test_lag_ring_slots():
    r, b = _ring(), Lane()
    assert [r.slots_of(b, j) for j in range(4)] == [
        (0, 1, 1),
        (1, 0, 0),
        (0, 1, 1),
        (1, 0, 0),
    ]
    assert r.slot_of(b, 5, 1) == 0


def test_lag_ring_frame_emits_the_control_waits():
    r, b = _ring(), Rec()
    loads = []
    r.prologue(b, 0, lambda slot, tile: loads.append((slot, tile)))
    assert loads == [(0, 0), (1, 1)]
    drain = (
        "wait",
        {"vmcnt": 0, "lgkmcnt": -1},
    )  # `SyncLedger.drain`: vmcnt(0), lgkmcnt untouched
    assert b.log == [drain, ("barrier_bare",)]
    b.log.clear()
    with r.loop():
        r.top(b)
        r.bottom(b, 1, 0, lambda slot, tile: loads.append((slot, tile)))
    assert b.log == [("wait", {"vmcnt": 2}), ("barrier_bare",), ("barrier_bare",)]
    assert loads[-1] == (0, 2)
    b.log.clear()
    assert r.finish(b, 5) == 0  # (5 + 1) % 2
    assert b.log == [drain, ("barrier_bare",)]


def test_lag_ring_steady_state_is_what_the_hardware_holds():
    """At the top of a trip: 2 operations of the V group of the tile before (left by the wait that kept 2),
    then the whole next tile."""
    r = _ring(keep=2)
    assert r.steady_state() == [
        (Counter.VM, 2, "V"),
        (Counter.VM, 8, "K"),
        (Counter.VM, 8, "V"),
    ]
    assert _ring(keep=0).steady_state() == [(Counter.VM, 8, "K"), (Counter.VM, 8, "V")]


def test_lag_ring_refuses_a_keep_that_reads_stale_k():
    r = _ring(keep=9)
    with pytest.raises(WaitError, match="at most 8"):
        with r.loop():
            r.top(Rec())


def test_lag_ring_loop_must_be_a_steady_state():
    r, b = _ring(), Rec()
    with pytest.raises(WaitError, match="steady state"):
        with r.loop():
            r.top(
                b
            )  # no load at the bottom: the next trip finds fewer groups in flight


# -- MmaStream --------------------------------------------------------------------------------------
def test_mma_stream_order():
    log = []
    steps = [lambda i=i: log.append(("mma", i)) for i in range(3)]
    side = [lambda i=i: log.append(("exp", i)) for i in range(7)]
    MmaStream(2).run(steps, side)
    assert log == [
        ("mma", 0),
        ("exp", 0),
        ("exp", 1),
        ("mma", 1),
        ("exp", 2),
        ("exp", 3),
        ("mma", 2),
        ("exp", 4),
        ("exp", 5),
        ("exp", 6),
    ]
    assert MmaStream.per_step_for(16, 32) == 2 and MmaStream.per_step_for(3, 7) == 3


# -- movers and readers -------------------------------------------------------------------------------
def test_slot_offset():
    mover = AsyncLdsRowCopy(
        make_lds_tile(64, 128, F16, pad=8), waves=8, target="gfx950"
    )
    assert (
        mover.slot_offset(Rec(), 1) == 64 * 136 * 2
    )  # the K slot of the control: 17408 bytes


def test_tr_reader_lane_map_is_the_control_formula():
    """`pv32_v_load_paired`: row = 16 k + 4 h + (m / 4) % 4 (+ 8), col = 32 n + 16 (m / 16) + 4 (m % 4)."""
    reader = MmaOperandTrReader32(make_lds_tile(64, 128, F16, pad=32), "gfx950")
    b = Rec()
    for h in range(2):
        for m in range(32):
            for n in range(4):
                for k in range(4):
                    (_t0, i0), (_t1, i1) = reader.read(b, "V", 1, h, m, n, k)
                    row = 16 * k + 4 * h + (m // 4) % 4
                    col = 32 * n + 16 * (m // 16) + 4 * (m % 4)
                    assert i0 == (1, row, col) and i1 == (1, row + 8, col)


def test_tr_reader_refuses_a_swizzled_tile():
    from rocke.tiling.lds_tile import RowXor

    with pytest.raises(ValueError, match="unswizzled"):
        MmaOperandTrReader32(
            make_lds_tile(64, 64, F16, row_xor=RowXor(15, 2)), "gfx950"
        )


# -- the kernel -------------------------------------------------------------------------------------
@pytest.mark.parametrize("causal", [False, True])
def test_gfx950_kernel_abi_and_grid(causal):
    from rocke.kernels.attention.atom_attn_fwd_gfx950 import build_atom_attn_fwd_gfx950

    kern, grid = build_atom_attn_fwd_gfx950(
        2, 1024, 2048, 8, 2, arch="gfx950", causal=causal
    )
    assert [p.name for p in kern.params] == [
        "q_ptr",
        "k_ptr",
        "v_ptr",
        "o_ptr",
        "scale",
        "batch",
        "seqlen_q",
        "seqlen_kv",
        "num_query_heads",
        "num_kv_heads",
    ]
    assert tuple(grid) == ((2, 8, 4) if causal else (4, 8, 2))


def test_gfx950_kernel_refuses_gfx942():
    from rocke.kernels.attention.atom_attn_fwd_gfx950 import build_atom_attn_fwd_gfx950

    with pytest.raises(NotImplementedError):
        build_atom_attn_fwd_gfx950(1, 256, 64, 1, 1, arch="gfx942")
