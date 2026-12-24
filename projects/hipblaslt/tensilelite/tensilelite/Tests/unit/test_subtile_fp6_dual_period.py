# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 MXFP6 subtile kernels on the dual-period path.

With both operands pre-shuffled, MT256x256 in 2x2 waves at DepthU 128 PGR2
runs the MXFP8 dual-period loop.  A K step of an operand is 16 tiles, 24
whole 1 KB chunks, copied as two atoms, one per partition half of the wave's
8 tiles, each 3 loads a wave with no overlap.
"""

import re

import pytest

from subtile_fp6_test_helpers import emit, solve

pytestmark = pytest.mark.unit

_MT256 = [16, 16, 128, 1, 1, 8, 8, 2, 2]
_SS = {"SwizzleTensorA": True, "SwizzleTensorB": True}


@pytest.mark.parametrize("mi,problem,depth_u,pgr,dual", [
    (_MT256, _SS, 128, 2, True),
    (_MT256, {"SwizzleTensorA": True}, 128, 2, False),  # canonical B
    (_MT256, {"SwizzleTensorB": True}, 128, 2, False),  # canonical A
    (_MT256, {}, 128, 2, False),
    ([16, 16, 128, 1, 1, 4, 4, 2, 2], _SS, 128, 2, False),  # MT128x128
    ([16, 16, 128, 1, 1, 8, 4, 2, 2], _SS, 128, 2, False),  # MT256x128
    ([16, 16, 128, 1, 1, 8, 4, 2, 4], _SS, 128, 2, False),  # MT256x256 in 2x4 waves
    (_MT256, _SS, 128, 1, False),
], ids=["both", "STA", "STB", "canonical", "MT128", "MT256x128", "8waves", "pgr1"])
def test_depth_u_128_needs_the_dual_period_path(gp_gfx950, gfx950_iim, assembler, mi, problem, depth_u, pgr, dual):
    # Off the dual-period path an fp6 DepthU is a multiple of 256, so DepthU 128
    # is rejected rather than built.
    sol = solve(gfx950_iim, assembler, mi, depth_u, problem, PrefetchGlobalRead=pgr)
    assert bool(sol.get("Valid")) is dual
    assert bool(sol.get("_DualPeriodMXFP8")) is dual


def _loopLoads(src, tc):
    """(LDS byte offset from LocalWriteBase, barriers before it) of tc's loads in the main loop."""
    loop = src[src.index("label_LoopBeginL:"):src.index("restart mainloop")]
    m0, barriers, loads = None, 0, []
    for l in loop.splitlines():
        if l.startswith("s_barrier"):
            barriers += 1
        m = re.search(r"s_add_u32 m0, s\[sgprLocalWriteBaseAddr(\w+)\], (-?\d+)", l)
        if m:
            m0 = (m.group(1), int(m.group(2)))
            continue
        m = re.search(r"buffer_load_dwordx4 .*Srd%s.* offset:(\d+) lds" % tc, l)
        if m:
            assert m0[0] == tc, l
            loads.append((m0[1] + int(m.group(1)), barriers))
    return loads


@pytest.mark.parametrize("plr", [0, 1])
def test_k_step_copies_as_two_half_atoms(gp_gfx950, gfx950_iim, assembler, plr):
    src = emit(gfx950_iim, assembler, _MT256, 128, _SS, PrefetchGlobalRead=2, PrefetchLocalRead=plr)
    for tc in "AB":
        assert "%s: wave's first chunk" % tc in src
        loads = _loopLoads(src, tc)
        # Two data iterations per 256-K scale epoch, each one K step of 6 loads a
        # wave: chunks 0, 2, 4 past the wave's first, then 6, 8, 10, each half
        # after its own barrier.
        assert [d for d, _ in loads] == [1024 * c for c in (0, 2, 4, 6, 8, 10)] * 2
        for i in range(0, 12, 3):
            assert loads[i][1] == loads[i + 1][1] == loads[i + 2][1]
        assert loads[2][1] < loads[3][1]
    # The wave's first chunk is 12 (w >> 1) + (w & 1), so the four waves' 6
    # loads copy each of a K step's 24 chunks once.
    chunks = [12 * (w >> 1) + (w & 1) + c for w in range(4) for c in (0, 2, 4, 6, 8, 10)]
    assert sorted(chunks) == list(range(24))
