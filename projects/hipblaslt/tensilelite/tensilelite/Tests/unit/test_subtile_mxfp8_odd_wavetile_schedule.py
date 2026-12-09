# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Which kernel an odd-MIWaveTile MXFP8 subtile solution gets (gfx950, DepthU 128, PGR2).

Common.Utilities.halfDisjointLdsForWaveTile is the one place that decides it:
even in both dimensions is the half-disjoint kernel, odd in either is the
uniform-epoch kernel from before the half-disjoint schedule (#15157), which is
the kernel the odd-MIWaveTile scale schemes ("perm" / "modtile") were built and
verified with.  test_dual_period_mxfp8_emit.py forces that side on even-tile
kernels; here the kernels are real odd-tile ones.

These tests pin:
  * that Kernel.mainLoop builds every schedule candidate of an odd kernel with
    that decision, that no half-disjoint scheduling runs on it, and that it has
    none of the half-disjoint-only pieces (MT comment tags, the tail loop's
    scale wait-state pad);
  * which build-time checks run on it;
  * that an odd kernel is, by digest, the kernel the odd-MIWaveTile work emits
    on a tree without the half-disjoint schedule;
  * that the half-disjoint schedule's two-partition requirement does not
    reject a tile that is odd in both dimensions.
"""

import hashlib
import re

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

_ODD_KERNELS = {
    "5x4": dict(mi=_ODD_M5_2W),
    "4x5": dict(mi=_ODD_N5_2W),
    "3x3": dict(mi=_BOTH_ODD),
    "13x4": dict(mi=_ODD_M13),
    "5x4-streamk": dict(mi=_ODD_M5_2W, StreamK=3),
}

# sha256 prefix of the whole kernel's instructions and labels (comments, blank
# lines and spacing dropped) as the odd-MIWaveTile work emits them on a tree
# that has subtile LocalSplitU (#17006) but not the half-disjoint schedule
# (#15157): 0dc576dd7fc with the two later odd-tile fixes (the scale-load
# check and the fix-up wait state).  A pin that moves means an odd kernel is
# no longer that kernel: either a develop change moved it (re-derive and say
# which), or the odd side picked up a half-disjoint piece.
_ODD_KERNEL_DIGESTS = {
    "5x4": "78ef54b974316d1f",
    "4x5": "4ea58743248899e7",
    "3x3": "6847c78904023d2b",
    "13x4": "969c4f9ce1ba1188",
    "5x4-streamk": "117a9f1a0d422770",
}

# The same for each loop region, so that a moved kernel pin says where.
_ODD_LOOP_DIGESTS = {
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
        "PRELOOP": "3ebad94044f2", "MAINLOOP_C0": "1c632640756e",
        "MAINLOOP_C1": "eb83e911e61d", "NGLL_C0": "115b384a4fb6",
        "NLL_C0": "55cca9304f96", "NGLL_C1": "9e26e0417790",
        "NLL_C1": "18b8a007f3db"},
    "13x4": {
        "PRELOOP": "54e115512cfd", "MAINLOOP_C0": "109c269af04f",
        "MAINLOOP_C1": "5d5bc8850843", "NGLL_C0": "447c1daf8dae",
        "NLL_C0": "035b74507de9", "NGLL_C1": "d25fb1421fcf",
        "NLL_C1": "f017f2fff141"},
    "5x4-streamk": {
        "PRELOOP": "1fa7e791443d", "MAINLOOP_C0": "e2b951344748",
        "MAINLOOP_C1": "85cf7fd27c6f", "NGLL_C0": "1c7f208e65ad",
        "NLL_C0": "a19658fc2727", "NGLL_C1": "87822fde7bc5",
        "NLL_C1": "e3806e27850c"},
}

_TAIL_SCALE_PAD = "VALU scale write -> MFMA scale read"
_MT_TAG = re.compile(r"// S?[AB] MT=n")


def _kernel_digest(src):
    code = []
    for line in re.sub(r"/\*.*?\*/", "", src, flags=re.S).splitlines():
        line = " ".join(line.split("//")[0].split())
        if line:
            code.append(line)
    return hashlib.sha256("\n".join(code).encode()).hexdigest()[:16]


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


def _emit_recording(gfx950_iim, assembler, mi, **over):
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
        src = _emit(gfx950_iim, assembler, mi, **over)
    return src, seen


@pytest.fixture(scope="module", params=sorted(_ODD_KERNELS))
def odd_kernel(request, gp_gfx950, gfx950_iim, assembler):
    kernel = dict(_ODD_KERNELS[request.param])
    return (request.param,) + _emit_recording(gfx950_iim, assembler, kernel.pop("mi"), **kernel)


@pytest.mark.parametrize("miWaveTile, expected", [
    ((8, 4), True), ((6, 6), True), ((2, 14), True),
    ((5, 4), False), ((4, 5), False), ((3, 3), False), ((1, 4), False), ((8, 9), False),
])
def test_wave_tile_parity_decides_the_kernel(miWaveTile, expected):
    from tensilelite.Common.Utilities import halfDisjointLdsForWaveTile
    assert halfDisjointLdsForWaveTile(miWaveTile) is expected
    assert halfDisjointLdsForWaveTile(list(miWaveTile)) is expected


def test_the_decision_has_one_definition():
    """Every module that uses the decision holds Common.Utilities' function."""
    import sys
    import tensilelite.KernelWriterAssembly  # noqa: F401  (first: import order)
    from tensilelite.Common import Utilities
    holders = [module for name, module in list(sys.modules.items())
               if name.startswith("tensilelite.")
               and hasattr(module, "halfDisjointLdsForWaveTile")]
    assert len(holders) >= 5
    assert all(module.halfDisjointLdsForWaveTile is Utilities.halfDisjointLdsForWaveTile
               for module in holders)


def test_odd_kernel_is_not_scheduled_half_disjoint(odd_kernel):
    """Every schedule candidate of an odd kernel asks for the uniform-epoch
    schedule, no body is half-disjoint and the half scheduler never runs."""
    _name, _src, seen = odd_kernel
    assert seen["candidates"] and not any(seen["candidates"])
    assert seen["emitLoop"] and not any(seen["emitLoop"])
    assert seen["halves"] == 0


def test_odd_kernel_has_no_half_disjoint_only_piece(odd_kernel):
    """No MT-tagged read or load comment and no scale wait-state pad in the
    tail loop: both came with the half-disjoint kernel."""
    _name, src, _seen = odd_kernel
    assert not _MT_TAG.search(src)
    assert _TAIL_SCALE_PAD not in src


def test_odd_kernel_runs_the_lds_checks_but_not_the_barrier_rule(odd_kernel):
    """The per-tile LDS overwrite and read checks hold on the uniform-epoch
    schedule too and run on an odd kernel.  "No local read in flight at a
    barrier" is a rule of the half-disjoint schedule only."""
    _name, _src, seen = odd_kernel
    assert seen["overwrites"] > 0 and seen["reads"] > 0
    assert seen["barriers"] == 0


def test_odd_kernel_is_the_pre_15157_odd_kernel(odd_kernel):
    """An odd kernel is the one the odd-MIWaveTile work emits without the
    half-disjoint schedule: every instruction and label, loop, tail and
    stores included."""
    name, src, _seen = odd_kernel
    assert _region_digests(src) == _ODD_LOOP_DIGESTS[name]
    assert _kernel_digest(src) == _ODD_KERNEL_DIGESTS[name]


def test_even_kernel_is_scheduled_half_disjoint(gp_gfx950, gfx950_iim, assembler):
    """The even control: half-disjoint candidates and bodies, the half
    scheduler runs, the barrier rule is checked, and the kernel has the
    half-disjoint-only pieces."""
    src, seen = _emit_recording(gfx950_iim, assembler, _EVEN)
    assert seen["candidates"] and all(seen["candidates"])
    assert any(seen["emitLoop"])
    assert seen["halves"] > 0
    assert seen["overwrites"] > 0 and seen["reads"] > 0 and seen["barriers"] > 0
    assert _MT_TAG.search(src)
    assert _TAIL_SCALE_PAD in src


@pytest.mark.parametrize("mi", [_BOTH_ODD, [16, 16, 128, 1, 1, 5, 5, 2, 2]])
def test_odd_tile_is_exempt_from_the_half_disjoint_partition_requirement(
        gp_gfx950, gfx950_iim, assembler, mi):
    """The scheduler's partition rule does not split an odd dimension, so a
    kernel odd in both dimensions has one partition.  "At least two
    partitions" came with the half-disjoint schedule; the uniform-epoch
    schedule builds these kernels and they stay valid and dual-period."""
    sol = _solve(gfx950_iim, assembler, mi)
    assert sol.get("Valid")
    assert sol.get("_DualPeriodMXFP8")
