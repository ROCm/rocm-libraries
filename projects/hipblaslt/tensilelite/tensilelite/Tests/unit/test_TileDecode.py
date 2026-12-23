# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The persistent tile decode divides without EXEC writes.

A model of TileDecode.udiv32 is checked against exact division, including a
reciprocal one ulp off either way (the v_rcp_iflag_f32 accuracy). The emitted
code is checked by its opcode sequence and by what it must never contain.
"""

import math
import random
import struct
from contextlib import contextmanager
from fractions import Fraction
from types import SimpleNamespace

import pytest

from rocisa.container import sgpr
from rocisa.enum import RegisterType
from rocisa.register import RegisterPool
from tensilelite.Components.TileDecode import udiv32, udiv32Reciprocal, udiv32WithReciprocal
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


def _assert_exec_free(lines):
    """No EXEC write, branch, memory access or wait."""
    for line in lines:
        op, _, args = line.partition(" ")
        assert "exec" not in args.split(",")[0], line
        assert not op.startswith(("s_cbranch", "s_branch", "s_setpc", "s_load", "buffer_",
                                  "global_", "ds_", "s_wait")), line


def test_udiv32_emits_the_modelled_sequence():
    lines = _ops(udiv32("WorkGroup2", 12, 10, 11, 40, 13))
    assert [line.split()[0] for line in lines] == [
        "v_cvt_f32_u32", "v_rcp_iflag_f32", "v_mov_b32", "v_mul_f32", "v_cvt_u32_f32",
        "s_sub_u32", "v_readfirstlane_b32", "s_mul_i32", "s_mul_hi_u32", "s_add_u32",
        "s_mul_hi_u32", "s_mul_i32", "s_sub_u32"] + ["s_sub_u32", "s_cselect_b32", "s_subb_u32"] * 2
    _assert_exec_free(lines)
    assert lines[2] == "v_mov_b32 v41, 0x4f7ffffe"
    assert lines[10] == "s_mul_hi_u32 s[sgprWorkGroup2], s10, s12"
    assert lines[-3:] == ["s_sub_u32 s13, s12, s11", "s_cselect_b32 s12, s12, s13",
                          "s_subb_u32 s[sgprWorkGroup2], s[sgprWorkGroup2], -1"]


# udiv32 text before it was split into udiv32Reciprocal + udiv32WithReciprocal (b0a963ee1f0).
_UDIV32_TEXT = [
    "v_cvt_f32_u32 {v0}, {d} // {tag}f32(d)",
    "v_rcp_iflag_f32 {v0}, {v0} // {tag}1/d",
    "v_mov_b32 {v1}, 0x4f7ffffe // 2^32 - 512",
    "v_mul_f32 {v0}, {v1}, {v0} // {tag}2^32/d estimate",
    "v_cvt_u32_f32 {v0}, {v0} // {tag}z = u32(2^32/d)",
    "s_sub_u32 {q}, 0, {d} // {tag}-d",
    "v_readfirstlane_b32 {r}, {v0} // {tag}z",
    "s_mul_i32 {q}, {q}, {r} // {tag}-d*z",
    "s_mul_hi_u32 {q}, {r}, {q} // {tag}mulhi(z, -d*z)",
    "s_add_u32 {r}, {r}, {q} // {tag}z += mulhi(z, -d*z)",
    "s_mul_hi_u32 {q}, {n}, {r} // {tag}q = mulhi(n, z)",
    "s_mul_i32 {r}, {q}, {d} // {tag}q*d",
    "s_sub_u32 {r}, {n}, {r} // {tag}r = n - q*d",
] + [
    "s_sub_u32 {t}, {r}, {d} // {tag}r - d, SCC = r < d",
    "s_cselect_b32 {r}, {r}, {t} // {tag}r >= d: r -= d",
    "s_subb_u32 {q}, {q}, -1 // {tag}r >= d: q += 1",
] * 2


@pytest.mark.parametrize("args", [
    ("WorkGroup2", 62, 60, 61, 3, "WorkGroup1", "TileID // nWG0*nWG1"),
    ("WorkGroup1", "WorkGroup0", 62, "NumWorkGroups0", 3, 60, "TileID // nWG0"),
    ("WorkGroup2", 12, 10, 11, 40, 13, ""),
    ("Q", "R", "N", "D", 0, "T", "registers"),
])
def test_udiv32_text_is_unchanged_by_the_split(args):
    """udiv32 = udiv32Reciprocal + udiv32WithReciprocal emits the pre-split text with comments."""
    q, r, n, d, v, t, comment = args
    regs = [sgpr(a) if comment == "registers" else a for a in (q, r, n, d, t)]
    text = str(udiv32(*regs[:4], v, regs[4], comment=comment))
    names = dict(zip("qrndt", (str(sgpr(a)) for a in (q, r, n, d, t))),
                 v0="v%d" % v, v1="v%d" % (v + 1), tag=(comment + ": ") if comment else "")
    assert [" ".join(line.split()) for line in text.splitlines()] == [
        line.format(**names) for line in _UDIV32_TEXT]


def test_udiv32_split_aliasing_is_checked():
    with pytest.raises(AssertionError):
        udiv32Reciprocal(10, 10, 0, 11)  # z is d
    with pytest.raises(AssertionError):
        udiv32WithReciprocal(12, 13, 10, 11, 12, 14)  # z is q
    with pytest.raises(AssertionError):
        udiv32WithReciprocal(12, 13, 10, 11, "Z", 13)  # r is sTmp
    udiv32WithReciprocal(12, 13, 10, 11, 13, 14)  # z may be r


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
            "WorkAssignment": "StaticGrid", "WorkGroupMappingXCC": -1, "ClusterDim": [1, 1],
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
