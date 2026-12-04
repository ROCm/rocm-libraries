# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The persistent tile decode divides without EXEC writes.

The emitted code is checked by what it must contain and what it must never
contain: udiv32 keeps a wait state ahead of its v_readfirstlane and both
remainder corrections, the tile decode and the branch-free WGM remap write no
EXEC and do not branch, and DefaultWGM writes no EXEC.
"""

import re
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from rocisa.enum import RegisterType
from rocisa.register import RegisterPool
from tensilelite.Components.TileDecode import udiv32, wgmRemap, wgmSetupParts
from tensilelite.Components.TileProcessingStrategy import DataParallel
from tensilelite.Components.WorkGroupMappingAlgos import DefaultWGM

pytestmark = pytest.mark.unit


def _ops(module):
    lines = (line.split("//", 1)[0].strip() for line in str(module).splitlines())
    return [line for line in lines if line and not line.endswith(":")]


def _writes_exec(line):
    return "exec" in line.partition(" ")[2].split(",")[0]


def _assert_exec_free(lines):
    """No EXEC write, branch, memory access or wait."""
    for line in lines:
        assert not _writes_exec(line), line
        assert not line.startswith(("s_cbranch", "s_branch", "s_setpc", "s_load", "buffer_",
                                    "global_", "ds_", "s_wait")), line


def test_udiv32_waits_before_its_readfirstlane_and_corrects_twice():
    lines = _ops(udiv32("WorkGroup2", 12, 10, 11, 40, 13))
    _assert_exec_free(lines)
    ops = [line.split()[0] for line in lines]
    # gfx942/gfx950 need one wait state between a VALU write and a v_readfirstlane of that VGPR.
    cvt = ops.index("v_cvt_u32_f32")
    vgpr = lines[cvt].split()[1].rstrip(",")
    read = next(i for i, line in enumerate(lines) if line.startswith("v_readfirstlane_b32")
                and line.split(",")[-1].strip() == vgpr)
    assert read > cvt + 1
    # two corrections, each r -= d and q += 1 when r >= d
    assert ops[-6:] == ["s_sub_u32", "s_cselect_b32", "s_subb_u32"] * 2


class _Writer:
    def __init__(self):
        self.labels = SimpleNamespace(getNameInc=lambda name: name + "_0")
        self.vgprPool = RegisterPool(0, RegisterType.Vgpr, defaultPreventOverflow=False)
        self.sgprPool = RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=False)
        self.sgprPool.add(60, 40, "test")
        self.states = SimpleNamespace(WGMTransformLevels=-1)

    @contextmanager
    def allocTmpSgprList(self, nums, alignments=None, tag=""):
        idx = [self.sgprPool.checkOut(n, tag) for n in nums]
        yield [SimpleNamespace(idx=i, size=n) for i, n in zip(idx, nums)]
        for i in idx:
            self.sgprPool.checkIn(i)


def _kernel(isa=(12, 5, 0)):
    return {"TileProcessingStrategy": "DataParallel",
            "WorkAssignment": "StaticGrid", "WorkGroupMappingXCC": -1, "ClusterDim": [1, 1],
            "WavefrontSize": 32, "SpaceFillingAlgo": [], "PrefetchAcrossPersistent": 0, "ISA": isa}


@pytest.mark.parametrize("emit, branch_free", [
    (lambda writer: DataParallel().tileIndexToWorkGroup(writer, _kernel(), 64), True),
    (lambda writer: DefaultWGM(writer, _kernel(), "WGM"), False),
], ids=["tile-index", "default-wgm"])
def test_persistent_decode_writes_no_exec(emit, branch_free):
    lines = _ops(emit(_Writer()))
    assert not [line for line in lines if _writes_exec(line)]
    if branch_free:
        _assert_exec_free(lines)


@pytest.mark.parametrize("isa", [(9, 4, 2), (9, 5, 0)], ids=["gfx942", "gfx950"])
def test_persistent_decode_keeps_the_rocisa_divide_off_gfx1250(isa):
    """udiv32 is validated on gfx1250 only: other targets keep the rocisa divide,
    which corrects its quotient under EXEC, in the tile decode and in DefaultWGM."""
    decode = _ops(DataParallel().tileIndexToWorkGroup(_Writer(), _kernel(isa), 64))
    wgm = _ops(DefaultWGM(_Writer(), _kernel(isa), "WGM"))
    for lines in (decode, wgm):
        assert any("exec" in line for line in lines)
        assert not any(line.startswith("s_subb_u32") for line in lines)


def test_branch_free_wgm_is_salu_and_writes_the_tile_last():
    regs = (70, 71, 72, 73, 74, 75, 76)
    setup = sum((_ops(part) for part in wgmSetupParts({"WorkGroupMappingXCC": -1}, "WGM", regs, 40)), [])
    remap = _ops(wgmRemap({"WorkGroupMappingXCC": -1}, "WGM", "PapNextWorkGroup0", "PapNextWorkGroup1",
                          regs[:6], (80, 81, 82, 83, 84)))
    _assert_exec_free(setup + remap)
    # Both reciprocals are tile-invariant setup; the remap is SALU only.
    assert sum(line.startswith("v_rcp_iflag_f32") for line in setup) == 2
    assert not [line for line in remap if line.startswith("v_")]
    assert all(line == "s_bitcmp1_b32 s[sgprWGM], 9" for line in setup + remap if line.startswith("s_bitcmp1"))
    # wg0/wg1 are written once each, last, under |WGM| > 1: |WGM| <= 1 keeps them.
    writes = [i for i, line in enumerate(remap) if re.match(r"\S+ s\[sgprPapNextWorkGroup[01]\],", line)]
    assert writes == [len(remap) - 2, len(remap) - 1] and remap[-3] == "s_cmp_gt_u32 s70, 1"


class _ClusterWriter(_Writer):
    @contextmanager
    def allocTmpSgpr(self, num, alignment=None, tag=""):
        with self.allocTmpSgprList([num], tag=tag) as (tmp,):
            yield tmp


@pytest.mark.parametrize("dst, execFree", [
    (("WorkGroup0", "WorkGroup1", "WorkGroup2", "PersistentPhantomTile"), False),
    (("PapNextWorkGroup0", "PapNextWorkGroup1", "PapNextWorkGroup2", "PapNextPersistentPhantomTile"), True),
    (("WorkGroup0", "WorkGroup1", "WorkGroup2", "PersistentPhantomTile"), True),
    (("PapNextWorkGroup0", "PapNextWorkGroup1", "PapNextWorkGroup2", "PapNextPersistentPhantomTile"), False),
], ids=["head", "record", "in-place-exec-free", "record-rocisa"])
def test_cluster_decode_divide_is_chosen_by_the_caller_not_the_destination(dst, execFree):
    """The record decode asks for udiv32; the head and StreamK keep the rocisa divide."""
    from tensilelite.Components.ClusterTileMapping import ClusterTileMapping
    kernel = dict(_kernel(), ClusterDim=[2, 2], ProblemType={"NumIndicesC": 2, "NumIndicesFree": 2})
    lines = _ops(ClusterTileMapping.materialize(_ClusterWriter(), kernel, 40, dst=dst, execFree=execFree))
    assert any(_writes_exec(line) for line in lines) != execFree
    assert any(line.startswith("s_subb_u32") for line in lines) == execFree


def test_cluster_record_decode_is_exec_free():
    """DataParallel.decodeTileInto, the cluster record decode, is the leaf-safe one."""
    kernel = dict(_kernel(), ClusterDim=[2, 2], ProblemType={"NumIndicesC": 2, "NumIndicesFree": 2})
    dst = ("PapNextWorkGroup0", "PapNextWorkGroup1", "PapNextWorkGroup2", "PapNextPersistentPhantomTile")
    _assert_exec_free(_ops(DataParallel().decodeTileInto(_ClusterWriter(), kernel, 40, dst)))
