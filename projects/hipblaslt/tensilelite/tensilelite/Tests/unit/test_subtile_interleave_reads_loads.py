# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""InstructionScheduler._interleaveReadsAndLoads: a split slot's ds_reads
interleaved with its early buffer_loads, each with the setup before it."""

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _gfx950_rocisa(gfx950_iim):
    import rocisa
    rocisa.rocIsa.getInstance().setKernel((9, 5, 0), 64)


def _instructions():
    """Builders keyed by the first letter of a name: r ds_read, s m0 setup,
    l buffer_load, t other ALU, w waitcnt."""
    from rocisa.container import DSModifiers, MUBUFModifiers, mgpr, sgpr, vgpr
    from rocisa.instruction import BufferLoadB32, DSLoadB32, SAddU32, SMovB32, SWaitCnt
    return {
        "r": lambda i: DSLoadB32(dst=vgpr(i), src=vgpr(20), ds=DSModifiers(offset=4 * i), comment=""),
        "s": lambda i: SMovB32(dst=mgpr(0), src=sgpr(30 + i), comment=""),
        "l": lambda i: BufferLoadB32(dst=vgpr(40 + i), vaddr=vgpr(21), saddr=sgpr(4, 4), soffset=0,
                                     mubuf=MUBUFModifiers(offen=True, lds=True), comment=""),
        "t": lambda i: SAddU32(dst=sgpr(50 + i), src0=sgpr(50 + i), src1=1, comment=""),
        "w": lambda i: SWaitCnt(dscnt=-1, vlcnt=0, vscnt=-1, comment=""),
    }


def _path(names):
    build = _instructions()
    insts = {name: build[name[0]](int(name[1:])) for name in names}
    return [(mid, insts[name]) for mid, name in enumerate(names)], insts


def _names(items, insts):
    return [next(name for name, inst in insts.items() if inst is item) for _mid, item in items]


@pytest.mark.parametrize("path, expected", [
    # Two units over four reads: one after r0, one after r2.
    ("t0 r0 r1 r2 r3 s0 l0 s1 l1 w0 t1",
     "t0 r0 s0 l0 r1 r2 s1 l1 r3 w0 t1"),
    # What follows the last load stays at the end of the section.
    ("r0 r1 s0 l0 s1 l1 t0 w0",
     "r0 s0 l0 r1 s1 l1 t0 w0"),
    # Three units over two reads; a read between units joins the reads.
    ("r0 s0 l0 r1 l1 s2 l2",
     "r0 s0 l0 l1 r1 s2 l2"),
], ids=["spread", "tail", "dense"])
def test_interleave_spreads_units_evenly_and_keeps_both_orders(path, expected):
    from tensilelite.Components.Subtile.InstructionScheduler import _interleaveReadsAndLoads
    items, insts = _path(path.split())
    assert _names(_interleaveReadsAndLoads(items), insts) == expected.split()


@pytest.mark.parametrize("path", [
    "t0 s0 l0 s1 l1",
    "r0 r1 s0 l0 t0",
    "r0 r1 s0 l0 w0 s1 l1",
    "r0 s0 r1 l0 s1 l1",
], ids=["no-read", "one-unit", "unit-past-wait", "read-in-unit"])
def test_interleave_declines(path):
    from tensilelite.Components.Subtile.InstructionScheduler import _interleaveReadsAndLoads
    items, _insts = _path(path.split())
    assert _interleaveReadsAndLoads(items) is None
