# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`rocke.tiling.sync`: waits derived from tokens, the steady-state check, and the audit of the
hand-written `vmcnt` waits of the gfx950 LDS-DMA kernels. CPU only (builds IR, no compile).
"""

from __future__ import annotations

import pytest

from rocke.tiling.sync import (
    Counter,
    SyncLedger,
    WaitError,
    audit_ring_waits,
    barrier,
    counter_limits,
    fence,
    priority,
)


class Recorder:
    """Records the sync ops a builder receives."""

    def __init__(self):
        self.ops = []

    def s_waitcnt(self, *, vmcnt=-1, lgkmcnt=-1, expcnt=-1):
        self.ops.append(("s_waitcnt", vmcnt, lgkmcnt))

    def sync_lds_only(self):
        self.ops.append(("sync_lds_only",))

    def sync(self):
        self.ops.append(("sync",))

    def sched_barrier(self, mask):
        self.ops.append(("sched_barrier", mask))

    def s_setprio(self, level):
        self.ops.append(("s_setprio", level))


def ring_pipeline(stages: int, per_slab: int, trips: int = 1):
    """The LDS-DMA ring of `build_dma_gemm`: `stages - 1` slabs in the prologue, then per trip
    wait for the oldest slab and issue the next one. Returns the emitted waits."""
    led, b = SyncLedger("gfx950"), Recorder()
    for _ in range(stages - 1):
        led.issue(Counter.VM, per_slab, ring="slab")
    for _ in range(trips):
        with led.loop():
            led.wait(b, led.oldest("slab"))
            led.issue(Counter.VM, per_slab, ring="slab")
    led.drain(b, Counter.VM)
    return b.ops


@pytest.mark.parametrize("stages", [2, 3, 4])
@pytest.mark.parametrize("per_slab", [4, 6, 8, 16, 32])
def test_ring_waits_equal_the_hand_written_values(stages, per_slab):
    # tiling_gemm_general.build_dma_gemm and tiling_gemm_general_f8.build_dma_gemm_f8:
    # loop top `s_waitcnt(vmcnt=(stages - 2) * dma_per_slab)`, after the loop `s_waitcnt(vmcnt=0)`.
    # Above 63 the encoder clamps the hand-written value to 63 (a stronger wait); the ledger clamps too.
    ops = ring_pipeline(stages, per_slab)
    assert ops == [
        ("s_waitcnt", min(63, (stages - 2) * per_slab), -1),
        ("s_waitcnt", 0, -1),
    ]


def test_a_short_prologue_is_not_a_steady_state():
    led = SyncLedger("gfx950")
    led.issue(Counter.VM, 4, ring="slab")  # 1 slab where stages = 3 needs 2
    with pytest.raises(WaitError, match="steady state"):
        with led.loop():
            led.wait(Recorder(), led.oldest("slab"))
            led.issue(Counter.VM, 4, ring="slab")
            led.issue(Counter.VM, 4, ring="slab")


def test_the_wait_is_checked_against_the_counter_width():
    assert counter_limits("gfx942") == {Counter.VM: 63, Counter.LGKM: 15}
    led = SyncLedger("gfx942")
    first = led.issue(Counter.VM, 1)
    newer = led.issue(Counter.VM, 64)
    assert led.derived_counts(first) == {Counter.VM: 64}
    assert led.wait_counts(first) == {Counter.VM: 63}
    assert led.wait(Recorder(), first) == {Counter.VM: 63}
    assert led.clamps == [(Counter.VM, 64, 63)]
    # One op of the newer group completed too, the rest may be in flight: the group stays pending.
    assert led.pending(Counter.VM) == [newer]


def test_a_clamped_ring_stays_a_steady_state_and_never_waits_too_little():
    # stages = 4, 32 ops per slab: the loop wait needs vmcnt(64). Simulate completion in order.
    led = SyncLedger("gfx950")
    issued = []  # ops of each slab in issue order
    for _ in range(3):
        led.issue(Counter.VM, 32, ring="slab")
        issued.append(32)
    with led.loop():
        token = led.oldest("slab")
        before = sum(issued)
        value = led.wait(Recorder(), token)[Counter.VM]
        # The awaited slab is the oldest: it is complete when at most `value` ops stay in flight,
        # and the ops after it are 64 >= 63.
        assert value == 63 and before - value >= 32
        led.issue(Counter.VM, 32, ring="slab")
    assert led.clamps == [(Counter.VM, 64, 63)]


def test_the_split_wait_model_is_refused():
    with pytest.raises(WaitError, match="legacy"):
        SyncLedger("gfx1250")


def test_counters_are_independent():
    led, b = SyncLedger("gfx942"), Recorder()
    vm = led.issue(Counter.VM, 2)
    lds = led.issue(Counter.LGKM, 3)
    led.issue(Counter.VM, 5)
    led.issue(Counter.LGKM, 1)
    assert led.wait(b, vm, lds) == {Counter.VM: 5, Counter.LGKM: 1}
    assert b.ops == [("s_waitcnt", 5, 1)]


def test_a_completed_group_needs_no_wait():
    led, b = SyncLedger("gfx942"), Recorder()
    t = led.issue(Counter.VM, 2)
    led.wait(b, t)
    assert led.wait(b, t) == {}
    assert b.ops == [("s_waitcnt", 0, -1)]


def test_an_out_of_order_group_forces_a_full_drain():
    led = SyncLedger("gfx942")
    lds = led.issue(Counter.LGKM, 2)
    led.issue(Counter.LGKM, 1, ordered=False)  # a scalar load
    assert led.wait_counts(lds) == {Counter.LGKM: 0}


def test_barrier_retires_lds_groups_only():
    led, b = SyncLedger("gfx942"), Recorder()
    led.issue(Counter.LGKM, 2)
    vm = led.issue(Counter.VM, 2)
    led.barrier(b)
    assert led.pending(Counter.LGKM) == []
    assert led.pending(Counter.VM) == [vm]
    assert b.ops == [("sync_lds_only",)]


def test_free_functions_emit_one_op_each():
    b = Recorder()
    barrier(b)
    barrier(b, "all")
    fence(b)
    priority(b, 1)
    assert b.ops == [
        ("sync_lds_only",),
        ("sync",),
        ("sched_barrier", 0),
        ("s_setprio", 1),
    ]
    with pytest.raises(ValueError):
        barrier(b, "vm")
    with pytest.raises(ValueError):
        priority(b, 4)


# -- the audit on the hand-written kernels --------------------------------------------------------
@pytest.mark.parametrize("K", [128, 256, 1024])
@pytest.mark.parametrize("stages", [2, 3, 4])
def test_audit_agrees_with_the_f8_kernel(K, stages):
    from rocke.helpers.tiling.kernels.tiling_gemm_general_f8 import build_dma_gemm_f8

    kernel, _ = build_dma_gemm_f8(
        256, 256, K, arch="gfx950", tile_m=64, tile_n=64, stages=stages, dma_waves=2
    )
    (finding,) = audit_ring_waits(kernel)
    assert finding.ok, finding


@pytest.mark.parametrize("K", [256, 1024])
@pytest.mark.parametrize("stages", [2, 3, 4])
def test_audit_agrees_with_the_f16_kernel(K, stages):
    from rocke.helpers.tiling.kernels.tiling_gemm_general import build_dma_gemm

    kernel, _ = build_dma_gemm(
        256, 256, K, arch="gfx950", tile_m=64, tile_n=64, stages=stages
    )
    (finding,) = audit_ring_waits(kernel)
    assert finding.ok, finding


@pytest.mark.parametrize("K,stages", [(64, 3), (64, 4), (128, 4)])
def test_audit_finds_the_short_prologue_of_the_f16_kernel(K, stages):
    # build_dma_gemm issues min(stages - 1, K / tile_k) slabs. With fewer K slabs than stages - 1 the
    # first trip waits for vmcnt((stages - 2) * per_slab), which does not cover slab 0.
    # build_dma_gemm_f8 always issues stages - 1 slabs and has no such case.
    from rocke.helpers.tiling.kernels.tiling_gemm_general import build_dma_gemm

    kernel, _ = build_dma_gemm(
        256, 256, K, arch="gfx950", tile_m=64, tile_n=64, stages=stages
    )
    (finding,) = audit_ring_waits(kernel)
    assert not finding.ok
    assert finding.written > finding.derived


# The other DMA variants of build_dma_gemm. Before the fix the audit gave derived > written for
# `plr` and build_plr3_gemm: it ignored the vmcnt(N > 0) wait of the prologue and treated one trip as
# one group.
DMA_VARIANTS = {
    "default_s3": dict(stages=3),
    "plr": dict(plr=True),
    "dma_waves_s3": dict(dma_waves=2, stages=3),
    "pingpong": dict(pingpong=True, waves_m=4, waves_n=2),
    "pingpong_s3": dict(pingpong=True, waves_m=4, waves_n=2, stages=3),
    "peel": dict(peel=True),
    "dma_spread_s3": dict(dma_spread=0.5, stages=3),
}


@pytest.mark.parametrize("name", sorted(DMA_VARIANTS))
def test_audit_agrees_with_every_dma_variant(name):
    from rocke.helpers.tiling.kernels.tiling_gemm_general import build_dma_gemm

    cfg = dict(tile_m=128, tile_n=128, waves_m=2, waves_n=2)
    cfg.update(DMA_VARIANTS[name])
    kernel, _ = build_dma_gemm(1024, 1024, 1024, arch="gfx950", **cfg)
    findings = audit_ring_waits(kernel)
    assert findings and all(f.ok for f in findings), findings


def test_audit_checks_two_waits_per_trip():
    from rocke.helpers.tiling.kernels.tiling_gemm_general import build_plr3_gemm

    kernel, _ = build_plr3_gemm(1024, 1024, 1024, arch="gfx950")
    findings = audit_ring_waits(kernel)
    assert len(findings) == 2 and all(f.ok for f in findings), findings


def test_audit_does_not_guess_a_wait_it_cannot_check():
    from rocke.helpers.tiling.kernels.tiling_gemm_general import build_dma_gemm

    kernel, _ = build_dma_gemm(
        1024,
        1024,
        1024,
        arch="gfx950",
        tile_m=192,
        tile_n=128,
        waves_m=4,
        waves_n=1,
        dma_waves=2,
        warp_m_dma=32,
    )
    findings = audit_ring_waits(kernel)
    assert [f.checked for f in findings] == [True, False]
    assert findings[0].ok
    assert "no DMA" in findings[1].note
