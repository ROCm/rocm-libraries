# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The persistent tile decode divides without EXEC writes.

A model of TileDecode.udiv32 is checked against exact division, including a
reciprocal one ulp off either way (the v_rcp_iflag_f32 accuracy). The emitted
code is checked by its opcode sequence and by what it must never contain. The
branch-free WGM remap of the PAP decode leaf is SALU only and writes the tile last.
"""

import math
import re
import random
import struct
from contextlib import contextmanager
from fractions import Fraction
from types import SimpleNamespace

import pytest

from rocisa.enum import RegisterType
from rocisa.register import RegisterPool
from tensilelite.Components.TileDecode import udiv32, wgmRemap, wgmSetupParts
from tensilelite.Components.TileProcessingStrategy import DataParallel
from tensilelite.Components.WorkGroupMappingAlgos import DefaultWGM

pytestmark = pytest.mark.unit

M32 = 0xFFFFFFFF


def _f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def _rcp(d, ulp):
    """An f32 reciprocal of d: rounded (ulp 0), or the nearest float at or below/above 1/d."""
    rounded = _f32(1.0 / _f32(float(d)))
    exact = Fraction(1, int(_f32(float(d))))
    if ulp == 0 or (Fraction(rounded) - exact) * ulp >= 0:
        return rounded
    bits = struct.unpack("I", struct.pack("f", rounded))[0] + ulp
    return struct.unpack("f", struct.pack("I", bits))[0]


def udiv32_model(n, d, ulp):
    """udiv32 step by step: VALU estimate, SALU Newton step, two corrections."""
    scale = struct.unpack("f", struct.pack("I", 0x4F7FFFFE))[0]
    est = _f32(scale * _rcp(d, ulp))
    z = M32 if est >= 2.0**32 else int(est)
    z = (z + ((z * ((((-d) & M32) * z) & M32)) >> 32)) & M32
    q = (n * z) >> 32
    r = (n - q * d) & M32
    for _ in range(2):
        if r >= d:
            q, r = q + 1, r - d
    return q, r


_DIVISORS = sorted(set(range(1, 4097)) | {0x7FFFFFFF, 0x80000001, M32 - 1, M32} |
                   {(1 << k) + o for k in range(12, 32) for o in (-1, 0, 1)})


@pytest.mark.parametrize("ulp", [-1, 0, 1])
def test_udiv32_model_is_exact(ulp):
    rng = random.Random(ulp)
    for d in _DIVISORS:
        for n in {0, d - 1, d, (d + 1) & M32, M32, M32 - d, rng.randrange(1 << 32)}:
            assert udiv32_model(n, d, ulp) == divmod(n, d), (n, d, ulp)


def _ops(module):
    lines = (line.split("//", 1)[0].strip() for line in str(module).splitlines())
    return [line for line in lines if line and not line.endswith(":")]


def _writes_exec(line):
    return "exec" in line.partition(" ")[2].split(",")[0]


def _assert_exec_free(lines):
    """No EXEC write, branch, memory access or wait."""
    for line in lines:
        op = line.partition(" ")[0]
        assert not _writes_exec(line), line
        assert not op.startswith(("s_cbranch", "s_branch", "s_setpc", "s_load", "buffer_",
                                  "global_", "ds_", "s_wait")), line


def test_udiv32_emits_the_modelled_sequence():
    lines = _ops(udiv32("WorkGroup2", 12, 10, 11, 40, 13))
    assert [line.split()[0] for line in lines] == [
        "v_cvt_f32_u32", "v_rcp_iflag_f32", "v_mov_b32", "v_mul_f32", "v_cvt_u32_f32",
        "s_mul_i32", "v_readfirstlane_b32", "s_mul_i32", "s_mul_hi_u32", "s_add_u32",
        "s_mul_hi_u32", "s_mul_i32", "s_sub_u32"] + ["s_sub_u32", "s_cselect_b32", "s_subb_u32"] * 2
    _assert_exec_free(lines)
    assert lines[2] == "v_mov_b32 v41, 0x4f7ffffe"
    assert lines[10] == "s_mul_hi_u32 s[sgprWorkGroup2], s10, s12"
    assert lines[-3:] == ["s_sub_u32 s13, s12, s11", "s_cselect_b32 s12, s12, s13",
                          "s_subb_u32 s[sgprWorkGroup2], s[sgprWorkGroup2], -1"]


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


def _kernel(persistent=True):
    return {"TileProcessingStrategy": "DataParallel" if persistent else "None",
            "WorkAssignment": "StaticGrid", "WorkGroupMappingXCC": -1, "ClusterDim": [1, 1], "ClusterAIDMapping": 0,
            "WavefrontSize": 32, "SpaceFillingAlgo": [], "PrefetchAcrossPersistent": 0}


def test_tile_index_to_workgroup_is_exec_free():
    writer = _Writer()
    lines = _ops(DataParallel().tileIndexToWorkGroup(writer, _kernel(), 64))
    _assert_exec_free(lines)
    assert sum(line.startswith("v_rcp_iflag_f32") for line in lines) == 2
    assert writer.vgprPool.size() == 2 and writer.sgprPool.size() == 100


def test_persistent_default_wgm_is_exec_free():
    lines = _ops(DefaultWGM(_Writer(), _kernel(), "WGM"))
    assert not any("exec" in line for line in lines)
    assert sum(line.startswith("v_rcp_iflag_f32") for line in lines) == 6  # 3 divides, 2 signs


def test_nonpersistent_default_wgm_keeps_the_rocisa_divide():
    assert any("exec" in line for line in _ops(DefaultWGM(_Writer(), _kernel(False), "WGM")))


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
