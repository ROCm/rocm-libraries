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
def test_mma_stream_hints():
    """Level B stream: fence and priority before, a template after each step with the population of the step,
    the priority back to 0 at `finish`."""
    from rocke.tiling.scheduling import InstrClass

    class B(Rec):
        def sched_barrier(self, mask):
            self.log.append(("sched_barrier", mask))

        def s_setprio(self, level):
            self.log.append(("setprio", level))

        def sched_group_barrier(self, mask, count, group):
            self.log.append(("group", mask, count, group))

    groups = (
        (InstrClass.DS_READ, 2),
        (InstrClass.MFMA, 1),
        (InstrClass.VALU, None),
        (InstrClass.TRANS, None),
    )
    b = B()
    stream = MmaStream(2, groups, True, 1)
    steps = [lambda i=i: b.log.append(("mma", i)) for i in range(2)]
    side = [
        lambda i=i: b.log.append(("exp", i)) for i in range(3)
    ]  # step 0 gets 2, step 1 gets 1
    stream.run(b, steps, side, setup=lambda: b.log.append(("setup",)))
    stream.finish(b)
    template = lambda n: [
        ("group", 0x100, 2, 0),
        ("group", 0x8, 1, 0),
        ("group", 0x2, n, 0),
        ("group", 0x400, n, 0),
    ]
    assert b.log == (
        [
            ("sched_barrier", 0),
            ("setprio", 1),
            ("setup",),
            ("mma", 0),
            ("exp", 0),
            ("exp", 1),
        ]
        + template(2)
        + [("mma", 1), ("exp", 2)]
        + template(1)
        + [("setprio", 0)]
    )
    # A step with no side work still names one VALU and one TRANS.
    b2 = B()
    MmaStream(1, groups[2:]).run(b2, [lambda: None], [])
    assert b2.log == [("group", 0x2, 1, 0), ("group", 0x400, 1, 0)]


def test_mma_stream_order():
    log = []
    steps = [lambda i=i: log.append(("mma", i)) for i in range(3)]
    side = [lambda i=i: log.append(("exp", i)) for i in range(7)]
    MmaStream(2).run(Rec(), steps, side)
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


def test_tr_reader_lane_map_is_the_control_helper():
    """The control helper `pv32_v_load_paired` (helpers/attention.py) is the oracle: same indices for every
    lane, dim tile and key step."""
    from rocke.helpers.attention import pv32_v_load_paired

    reader = MmaOperandTrReader32(make_lds_tile(64, 128, F16, pad=32), "gfx950")
    b = Rec()
    for h in range(2):
        for m in range(32):
            for n in range(4):
                for k in range(4):
                    got = reader.read(b, "V", 1, h, m, n, k)
                    want = pv32_v_load_paired(
                        b,
                        V_lds="V",
                        v_buf=1,
                        n=n,
                        k=k,
                        lane_half32=h,
                        lane_col32=m,
                        dtype=F16,
                    )
                    assert got == want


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


def test_softmax_add_sum():
    from rocke.core.ir import F32
    from rocke.tiling.epilogue import AccLayout
    from rocke.tiling.mma_atom import MmaAtom
    from rocke.tiling.softmax import OnlineSoftmax

    acc = AccLayout.for_atom(MmaAtom("gfx950", F16, F16, F32, (32, 32, 16), (32, 32)))

    class B(Lane):
        def fadd(self, a, b):
            return ("fadd", a, b)

    assert OnlineSoftmax(acc, lazy=8.0).add_sum(B(), "l", "t") == ("fadd", "l", "t")


@pytest.mark.parametrize("causal", [False, True])
def test_gfx950_level_b_kernel(causal):
    """Level B has the lazy-rescale votes, the scheduling hints (4 per PV step), the fence and the priority;
    the causal kernel has two KV loops (diagonal split), so twice the hints and votes of the loop. Level A has
    none of them."""
    import re

    from rocke.core.lower_llvm import lower_kernel_to_llvm
    from rocke.kernels.attention.atom_attn_fwd_gfx950 import (
        LEVEL_A,
        LEVEL_B,
        build_atom_attn_fwd_gfx950,
    )

    def calls(text, name):
        return len(re.findall(r"call [^\n]*@llvm\.amdgcn\." + name + r"\b", text))

    texts = {}
    for name, level in (("A", LEVEL_A), ("B", LEVEL_B)):
        kern, grid = build_atom_attn_fwd_gfx950(
            1, 1024, 1024, 16, 16, arch="gfx950", causal=causal, placement=level
        )
        texts[name] = lower_kernel_to_llvm(kern, arch="gfx950")
        assert tuple(grid) == ((1, 16, 4) if causal else (4, 16, 1))
    loops = 2 if causal else 1
    a, b_ = texts["A"], texts["B"]
    assert (
        calls(a, "sched\\.group\\.barrier")
        == calls(a, "ballot")
        == calls(a, "s\\.setprio")
        == 0
    )
    assert (
        calls(b_, "sched\\.group\\.barrier") == 16 * 4 * loops
    )  # 16 PV steps, 4 hints each, per loop
    assert calls(b_, "ballot") == 1 + loops  # the prologue vote and one vote per loop
    assert calls(b_, "s\\.setprio") == 2 * loops  # up to 1, back to 0, per loop
    assert calls(b_, "sched\\.barrier") == loops  # the fence of each loop


def test_wait_keeping_does_not_lose_a_cut_group():
    """A token kept from `issue` stays valid after a wait cut its group: waiting for it still emits."""
    led = SyncLedger("gfx950")
    k = led.issue(Counter.VM, 8, ring="K")
    v = led.issue(Counter.VM, 8, ring="V")
    led.wait_keeping(Rec(), Counter.VM, 2, k)
    b = Rec()
    assert led.wait(b, v) == {Counter.VM: 0} and b.log == [
        ("wait", {"vmcnt": 0, "lgkmcnt": -1})
    ]


def test_wait_keeping_input_checks():
    led = SyncLedger("gfx950")
    k = led.issue(Counter.VM, 8)
    lg = led.issue(Counter.LGKM, 4)
    with pytest.raises(WaitError, match="at least 0"):
        led.wait_keeping(Rec(), Counter.VM, -1, k)
    with pytest.raises(WaitError, match="counter lgkmcnt"):
        led.wait_keeping(Rec(), Counter.VM, 0, lg)
    big = SyncLedger("gfx950")
    t = big.issue(Counter.VM, 200)
    big.issue(Counter.VM, 100)
    assert big.wait_keeping(Rec(), Counter.VM, 100, t) == {
        Counter.VM: 63
    }  # the counter width
    assert big.clamps == [(Counter.VM, 100, 63)]


def test_loop_entry_must_cover_what_is_in_flight():
    led = SyncLedger("gfx950")
    led.issue(Counter.VM, 8, ring="K")
    led.issue(Counter.VM, 8, ring="V")
    with pytest.raises(WaitError, match="entry must cover"):
        with led.loop(entry=[(Counter.VM, 8, "K")]):
            pass
    other = SyncLedger("gfx950")
    other.issue(Counter.LGKM, 2)
    with pytest.raises(WaitError, match="omits groups"):
        with other.loop(entry=[(Counter.VM, 8, "K")]):
            pass
