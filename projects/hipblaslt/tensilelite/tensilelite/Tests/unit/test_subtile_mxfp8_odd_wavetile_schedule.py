# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Which schedule a dual-period MXFP8 subtile main loop gets (gfx950, DepthU 128, PGR2).

An even MIWaveTile in both dimensions is scheduled half-disjoint.  An odd
MIWaveTile in either dimension keeps upstream's uniform-epoch cohort schedule,
the one the odd-MIWaveTile kernels were built with before the half-disjoint
schedule existed.  LogicalScheduler.halfDisjointLdsForWaveTile is the one place
that decides it.

These tests pin:
  * the decision itself, and that Kernel.mainLoop builds every schedule
    candidate with it;
  * that no half-disjoint scheduling runs on an odd kernel, and that the
    half-disjoint-only barrier check is not applied to it while the per-tile
    LDS checks are;
  * that an odd kernel's preloop, main-loop bodies and exit bodies are, by
    digest, the ones the odd-MIWaveTile branch emitted (934d1e2e1c3).
"""

import hashlib

import pytest

from subtile_mxfp8_odd_test_helpers import emit as _emit, solve as _solve

pytestmark = pytest.mark.unit


_ODD_M5_2W = [16, 16, 128, 1, 1, 5, 4, 2, 2]   # MT160x128 "modtile" on M
_ODD_N5_2W = [16, 16, 128, 1, 1, 4, 5, 2, 2]   # MT128x160 "modtile" on N
_BOTH_ODD = [16, 16, 128, 1, 1, 3, 3, 1, 1]    # MT48x48   "perm" on M and N, one partition
_ODD_M13 = [16, 16, 128, 1, 1, 13, 4, 1, 2]    # MT208x128 "perm" on M, read in two pieces
_EVEN = [16, 16, 128, 1, 1, 8, 4, 2, 4]        # MT256x256 (even control)

_LOOP_REGIONS = ("PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1",
                 "NGLL_C0", "NLL_C0", "NGLL_C1", "NLL_C1")

# sha256 prefix of each region's instructions (comments and blank lines
# dropped) as the odd-MIWaveTile branch 934d1e2e1c3 emits them, i.e. with
# upstream's schedule.  A pin that moves means an odd kernel no longer gets
# that loop: re-derive it from that tree and say so, or fix the regression.
_UPSTREAM_ODD_LOOP_DIGESTS = {
    "5x4": {
        "PRELOOP": "4a64364690bc", "MAINLOOP_C0": "9cf82dcf7cf0",
        "MAINLOOP_C1": "16c3d499c264", "NGLL_C0": "ccee4d17b0f2",
        "NLL_C0": "e1b9fb94c0ad", "NGLL_C1": "67e384ec0fe9",
        "NLL_C1": "e5a8cbd91278"},
    "4x5": {
        "PRELOOP": "ab13dcbac900", "MAINLOOP_C0": "b2a54bbef78b",
        "MAINLOOP_C1": "0dc1daadf085", "NGLL_C0": "5c4bf9080bff",
        "NLL_C0": "b8d449bc62ed", "NGLL_C1": "1a84c9bdf349",
        "NLL_C1": "dfa4e97311de"},
    "3x3": {
        "PRELOOP": "3ebad94044f2", "MAINLOOP_C0": "fb88593354ca",
        "MAINLOOP_C1": "eb83e911e61d", "NGLL_C0": "115b384a4fb6",
        "NLL_C0": "75942ad42ad4", "NGLL_C1": "7a58072ec67b",
        "NLL_C1": "18b8a007f3db"},
    "13x4": {
        "PRELOOP": "54e115512cfd", "MAINLOOP_C0": "109c269af04f",
        "MAINLOOP_C1": "5d5bc8850843", "NGLL_C0": "447c1daf8dae",
        "NLL_C0": "035b74507de9", "NGLL_C1": "d25fb1421fcf",
        "NLL_C1": "f017f2fff141"},
}

_ODD_KERNELS = {"5x4": _ODD_M5_2W, "4x5": _ODD_N5_2W, "3x3": _BOTH_ODD, "13x4": _ODD_M13}


def _region_digests(src):
    lines = src.splitlines()
    digests = {}
    for name in _LOOP_REGIONS:
        start = lines.index("/* %s start */" % name)
        end = lines.index("/* %s end */" % name, start)
        code = [ln.split("//")[0].strip() for ln in lines[start + 1:end]]
        code = [c for c in code if c and not c.startswith("/*")]
        digests[name] = hashlib.sha256("\n".join(code).encode()).hexdigest()[:12]
    return digests


def _emit_recording(gfx950_iim, assembler, mi):
    """Emit a kernel, recording what scheduled and checked its main loop.

    Returns the assembly and a dict: the halfDisjointLds of every schedule
    candidate, the halfDisjoint value each _emitLoop call saw, and the number
    of calls of the half scheduler and of each main-loop LDS check."""
    from tensilelite.Components.Subtile import (
        InstructionScheduler, LogicalScheduler as ls, ScheduleChecks)
    seen = {"candidates": [], "emitLoop": [], "halves": 0,
            "overwrites": 0, "reads": 0, "barriers": 0}
    build = ls.LogicalScheduler.build
    emitLoop = ls.LogicalScheduler._emitLoop
    scheduleHalf = InstructionScheduler.instructionScheduleHalf

    def recordBuild(self, *args, **kwargs):
        if self.config.uniformPgrEpoch:
            seen["candidates"].append(self.config.halfDisjointLds)
        return build(self, *args, **kwargs)

    def recordEmitLoop(self, *args, **kwargs):
        seen["emitLoop"].append(self.halfDisjoint)
        return emitLoop(self, *args, **kwargs)

    def recordHalf(*args, **kwargs):
        seen["halves"] += 1
        return scheduleHalf(*args, **kwargs)

    def counting(key, check):
        def counted(*args, **kwargs):
            seen[key] += 1
            return check(*args, **kwargs)
        return counted

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ls.LogicalScheduler, "build", recordBuild)
        mp.setattr(ls.LogicalScheduler, "_emitLoop", recordEmitLoop)
        mp.setattr(InstructionScheduler, "instructionScheduleHalf", recordHalf)
        for key, name in (("overwrites", "checkMainLoopLdsOverwrites"),
                          ("reads", "checkMainLoopLdsReads"),
                          ("barriers", "checkBarriersFollowLocalReadDrain")):
            mp.setattr(ScheduleChecks, name, counting(key, getattr(ScheduleChecks, name)))
        src = _emit(gfx950_iim, assembler, mi)
    return src, seen


@pytest.fixture(scope="module", params=sorted(_ODD_KERNELS))
def odd_kernel(request, gp_gfx950, gfx950_iim, assembler):
    return (request.param,) + _emit_recording(gfx950_iim, assembler, _ODD_KERNELS[request.param])


@pytest.mark.parametrize("miWaveTile, expected", [
    ((8, 4), True), ((6, 6), True), ((2, 14), True),
    ((5, 4), False), ((4, 5), False), ((3, 3), False), ((1, 4), False), ((8, 9), False),
])
def test_odd_wave_tile_decides_the_schedule(miWaveTile, expected):
    from tensilelite.Components.Subtile.LogicalScheduler import halfDisjointLdsForWaveTile
    assert halfDisjointLdsForWaveTile(miWaveTile) is expected
    assert halfDisjointLdsForWaveTile(list(miWaveTile)) is expected


def test_odd_kernel_is_not_scheduled_half_disjoint(odd_kernel):
    """Every schedule candidate of an odd kernel asks for upstream's schedule,
    no body is half-disjoint and the half scheduler never runs."""
    _name, _src, seen = odd_kernel
    assert seen["candidates"] and not any(seen["candidates"])
    assert seen["emitLoop"] and not any(seen["emitLoop"])
    assert seen["halves"] == 0


def test_odd_kernel_runs_the_lds_checks_but_not_the_barrier_rule(odd_kernel):
    """The per-tile LDS overwrite and read checks hold on upstream's schedule
    too and run on an odd kernel.  "No local read in flight at a barrier" is a
    rule of the half-disjoint schedule only: upstream's loop reads across its
    barriers, so that check must not run on it."""
    _name, _src, seen = odd_kernel
    assert seen["overwrites"] > 0 and seen["reads"] > 0
    assert seen["barriers"] == 0


def test_odd_kernel_emits_the_upstream_loop(odd_kernel):
    """The preloop, both main-loop bodies and the four exit bodies of an odd
    kernel are the odd-MIWaveTile branch's, instruction for instruction."""
    name, src, _seen = odd_kernel
    assert _region_digests(src) == _UPSTREAM_ODD_LOOP_DIGESTS[name]


def test_even_kernel_is_scheduled_half_disjoint(gp_gfx950, gfx950_iim, assembler):
    """The even control: half-disjoint candidates and bodies, the half
    scheduler runs, and the barrier rule is checked."""
    _src, seen = _emit_recording(gfx950_iim, assembler, _EVEN)
    assert seen["candidates"] and all(seen["candidates"])
    assert any(seen["emitLoop"])
    assert seen["halves"] > 0
    assert seen["overwrites"] > 0 and seen["reads"] > 0 and seen["barriers"] > 0


@pytest.mark.parametrize("mi", [_BOTH_ODD, [16, 16, 128, 1, 1, 5, 5, 2, 2]])
def test_odd_tile_is_exempt_from_the_half_disjoint_partition_requirement(
        gp_gfx950, gfx950_iim, assembler, mi):
    """The scheduler's partition rule does not split an odd dimension, so a
    kernel odd in both dimensions has one partition.  "At least two
    partitions" came with the half-disjoint schedule; upstream's schedule
    builds these kernels and they stay valid."""
    sol = _solve(gfx950_iim, assembler, mi)
    assert sol.get("Valid")
    assert sol.get("_DualPeriodMXFP8")
