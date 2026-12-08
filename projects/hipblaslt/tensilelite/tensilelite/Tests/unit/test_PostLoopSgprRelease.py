# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The post-loop SGPR releases check in every allocation the code after them does not use.

When checkOutAligned grows the pool, the alignment gap in front of the new
allocation gets that allocation's tag but stays Available. The releases used to
judge each tag run by its first entry, so an allocation behind such a gap stayed
allocated.
"""

from types import SimpleNamespace

import pytest

from rocisa.enum import RegisterType
from rocisa.register import RegisterPool

from tensilelite.KernelWriterAssembly import KernelWriterAssembly

pytestmark = pytest.mark.unit


class _Writer(KernelWriterAssembly):
    """Only what the releases touch: the SGPR pool, its names and the kept tags."""

    def __init__(self, nonPostLoopSgpr=()):
        self.states = SimpleNamespace(nonPostLoopSgpr=list(nonPostLoopSgpr),
                                      rapDeferSgprUndef=False)
        self.sgprPool = RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=False)
        self.sgprs = {}

    def checkOut(self, tag, size, align=1):
        self.sgprs[tag] = self.sgprPool.checkOutAligned(size, align, tag, False)
        return self.sgprs[tag]


def _gapped_writer(nonPostLoopSgpr=()):
    """s[0:5) Kernarg, then tdmAGroup1 at s8 behind an Available gap s[5:8) tagged tdmAGroup1."""
    writer = _Writer(nonPostLoopSgpr)
    writer.checkOut("Kernarg", 5)
    assert writer.checkOut("tdmAGroup1", 8, align=4) == 8
    gap = writer.sgprPool.getPool()[5]
    assert (gap.tag, gap.status) == ("tdmAGroup1", RegisterPool.Status.Available)
    return writer


def _undefs(module):
    return [line.split(",")[0].split()[-1] for line in str(module).splitlines() if "UNDEF" in line]


def _in_use(writer):
    return {reg.tag for reg in writer.sgprPool.getPool() if reg.status == RegisterPool.Status.InUse}


@pytest.mark.parametrize("emit", [True, False])
def test_post_loop_release_checks_in_an_allocation_behind_an_alignment_gap(emit):
    writer = _gapped_writer()
    module = writer.releasePostLoopSgprs([], emit=emit)
    assert _undefs(module) == (["sgprKernarg", "sgprtdmAGroup1"] if emit else [])
    assert _in_use(writer) == set()


@pytest.mark.parametrize("nonPostLoop,kept", [(["Kernarg"], []), ([], ["Kernarg"])])
def test_post_loop_release_keeps_store_path_sgprs(nonPostLoop, kept):
    writer = _gapped_writer(nonPostLoop)
    assert _undefs(writer.releasePostLoopSgprs(kept)) == ["sgprtdmAGroup1"]
    assert _in_use(writer) == {"Kernarg"}


def test_tail_load_release_checks_in_an_allocation_behind_an_alignment_gap():
    writer = _Writer(nonPostLoopSgpr=["StridesA"])
    writer.checkOut("Kernarg", 4)
    writer.checkOut("StridesA", 1)
    assert writer.checkOut("ShadowLimitA", 2, align=2) == 6
    assert writer.sgprPool.getPool()[5].status == RegisterPool.Status.Available
    module = writer.releaseTailLoadSgprs(["StridesA", "ShadowLimitA", "AddressA"])
    assert _undefs(module) == ["sgprShadowLimitA"]
    assert _in_use(writer) == {"Kernarg", "StridesA"}
