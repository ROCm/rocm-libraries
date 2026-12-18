# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A PrefetchGlobalRead 3 subtile tile that does not fit the VGPR budget is dropped, not fatal.

PGR 3 supports one scheduler partition only, so a tile that overflows the budget must be reported as an
unschedulable kernel (error -2) like PLR 0/2/3 rather than trip the scheduler's one-partition assertion,
which getSourceFileString does not catch.  No PGR 3 kernel overflows the budget naturally on gfx950 (three LDS
buffers cap the tile first), so the overflow is faked in the scheduler's register estimate.
"""

import pytest

from subtile_mxfp8_odd_test_helpers import solve
from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler

pytestmark = pytest.mark.unit

_MT16X16 = [16, 16, 128, 1, 1, 1, 1, 1, 1]
_MT64X64 = [16, 16, 128, 1, 1, 4, 4, 1, 1]


def _pgr3(gfx950_iim, assembler, mi, depth_u):
    return solve(gfx950_iim, assembler, mi, depth_u, PrefetchLocalRead=1, PrefetchGlobalRead=3,
                 WorkGroup=[16, 4, 1], LocalReadVectorWidth=16)


def _generate(assembler, sol):
    import shutil

    import rocisa
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.Toolchain.Validators import validateToolchain
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions, processKernelSource

    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")
    (kernel,) = generateKernelObjectsFromSolutions([sol])
    ri = rocisa.rocIsa.getInstance()
    ri.init(tuple(kernel["ISA"]), shutil.which(cxx))
    ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
    kernel["BaseName"] = "pgr3_unfit_probe"
    kwa = KernelWriterAssembly(assembler, DebugConfig())
    res = processKernelSource(kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
    return res, kwa


def test_a_pgr3_tile_that_overflows_the_budget_is_not_repartitioned(gp_gfx950, gfx950_iim, assembler, monkeypatch):
    sol = _pgr3(gfx950_iim, assembler, _MT64X64, 256)
    assert sol["Valid"]
    original = LogicalScheduler.getNumVgpr
    monkeypatch.setattr(LogicalScheduler, "getNumVgpr",
                        lambda self, *args, **kwargs: original(self, *args, **kwargs) + 1000)
    res, kwa = _generate(assembler, sol)
    # Only the full tile is tried; it is kept although it does not fit, and the overflow is reported later.
    assert res.err in (0, -2)
    assert kwa.states.subtilePartition == (4, 4)
    assert len(kwa.states.subtilePartitionsPassedOver) == 1


def test_an_ordinary_pgr3_tile_still_generates(gp_gfx950, gfx950_iim, assembler):
    sol = _pgr3(gfx950_iim, assembler, _MT16X16, 1024)
    assert sol["Valid"]
    res, kwa = _generate(assembler, sol)
    assert res.err == 0
    assert kwa.states.subtilePartition == (1, 1)
