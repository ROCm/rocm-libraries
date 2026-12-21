# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The prologue/epilogue math functions compute what the kernels compute today.

A1..A13 name the findings of the prologue/epilogue survey (table A). Each rocisa math function
expands to today's sequence on a target that does not go through StinkyTofu (gfx950 here) and
to StinkyTofu's short sequence on gfx1250. Both expansions run through asm_interpreter on wide
input sets: today's must equal exact math for every input, the short one exact math and today's
inside its range, and a second test runs a counter-example outside the range. Identities
without a function (A3, A6, A11, A12, A13) compare u32 models of both sides. The UInt32 constant
divides must be exact on gfx1250 for every tested numerator and divisor; on gfx950 they are
today's magic divide, exact only below its limit, which one test records. No GPU.
"""

import functools
import random
import re
import shutil
import struct
import types
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Mapping

import pytest

from asm_interpreter import Program
from rocisa import rocIsa
from rocisa.asmpass import rocIsaPass, rocIsaPassOption
from rocisa.code import KernelBody, Module, RegSet
from rocisa.container import ContinuousRegister, sgpr, vgpr
from rocisa.enum import RegisterType
from rocisa.functions import (isStinkyTofuTarget, scalarEvenSplitCount, scalarEvenSplitStart,
                              scalarHigh16, scalarStaticCeilDivideUInt31,
                              scalarStaticCeilDivideUInt32, scalarStaticDivideAndRemainder,
                              scalarStaticDivideUInt32, scalarStaticEvenSplitCount,
                              scalarStaticIsEdgeTileFromOffsetUInt31, scalarStaticIsEdgeTileUInt31,
                              scalarStaticPaddedOffset, scalarStaticQueueSelect,
                              scalarStaticRemainderUInt32, scalarUInt32DivideAndRemainder,
                              scalarUInt24DivideAndRemainder, vectorStaticAlignDown,
                              vectorStaticDivide)
from rocisa.instruction import (SAddCU32, SAddU32, SAndB32, SCMovB32, SCSelectB32, SCmpGtU32,
                                SCmpLtU32, SLShiftLeftB32, SLShiftRightB32, SMovB32, SMovB64,
                                SMulI32, SSubU32, VAddU32, VLShiftRightB32, VMovB32, VMulLOU32)
from rocisa.register import RegisterPool
from rocisa.instruction import SAbsI32, SCmpGeI32, SCmpGtI32
from tensilelite.Common import clusterEnabled
from tensilelite.ExecutionPolicy import isPersistent
from tensilelite.Components.WorkGroupMappingAlgos import (WGM_RECIPROCALS, ClusterAIDRemap,
                                                          DefaultWGM, clusterRemapEnabled, decodeWGM,
                                                          hoistsWGMReciprocals, persistentClusterAIDRemap,
                                                          wgmReciprocalSgprs, wgmReciprocals)
from tensilelite.Common import log2
from tensilelite.Common.MxScaleLayout import mxSegmentSplit
from tensilelite.Components import TDMSplit as _tdm_split
from tensilelite.Components.TileDecode import udiv32, udiv32Reciprocal, udiv32WithReciprocal
from rocisa.functions import scalarStaticIsEdgeTileUInt32
from tensilelite.KernelWriterAssembly import KernelWriterAssembly, _tdmPadDivideTmp
from tensilelite.Lowering.lds_geometry import seg_component_fold
from rocisa.code import Label
from rocisa.instruction import SCBranchSCC1, SCmpEQU32, SCmpGeU32
from rocisa.instruction import SBranch, SCBranchSCC0, SEndpgm, SLShiftRightB64, SSubBU32
from tensilelite.Common import INDEX_CHARS
from tensilelite.Common.DataType import DataType
from tensilelite.Components.GL2Prefetch import GSUC_BIT, GL2PrefetchLoad
from tensilelite.Components.TensorDataMover import TensorDataMoverLoad
from tensilelite.SolutionStructs import isPackedIndex

pytestmark = pytest.mark.unit

M32 = 0xFFFFFFFF


def add(a, b):
    return (a + b) & M32


def sub(a, b):
    return (a - b) & M32


def mul(a, b):
    """s_mul_i32 / v_mul_lo_u32: the low 32 bits."""
    return (a * b) & M32


def mul_hi(a, b):
    """s_mul_hi_u32 / v_mul_hi_u32: the high 32 bits."""
    return (a * b) >> 32


def shl(a, k):
    return (a << k) & M32


def i32(x):
    """A u32 constant as the signed int the functions take."""
    return x - (1 << 32) if x > 0x7FFFFFFF else x


_EDGES = sorted({0, 1, 0x7FFFFFFF, 0x80000000, M32 - 1, M32} |
                {((1 << k) + o) & M32 for k in range(32) for o in (-1, 0, 1)})
_RNG = random.Random(20261217)
_RANDOM = [_RNG.getrandbits(32) for _ in range(3000)]
_U32 = _EDGES + _RANDOM


# The functions, emitted once per target and parameter set. Registers are named where the
# function takes a register, so the interpreter keys are sQ, sN, ... (s[sgprQ] -> sQ);
# ContinuousRegister scratch starts at s40.
OLD, NEW = (9, 5, 0), (12, 5, 0)  # today's sequence / StinkyTofu's
TARGETS = [OLD, NEW]
S, V = sgpr, vgpr
TMP = 40
_cached = functools.lru_cache(maxsize=None)


def _target(isa):
    """Make isa the current kernel ISA (conftest restores the previous one after each test)."""
    ri = rocIsa.getInstance()
    ri.init(isa, shutil.which("amdclang++") or "/usr/bin/amdclang++")
    ri.setKernel(isa, 64 if isa[0] == 9 else 32)
    assert isStinkyTofuTarget() == (isa == NEW), isa
    return ri


def has_scmpk():
    return bool(_target(OLD).getAsmCaps().get("HasSCMPK", 0))


@_cached
def _ceil_prog(isa, divisor):
    _target(isa)
    tmp = ContinuousRegister(TMP, 1 if divisor & (divisor - 1) == 0 else 2)
    return Program(scalarStaticCeilDivideUInt31(S("Q"), S("N"), divisor, tmp))


@_cached
def _div_u32_prog(isa, divisor, remainder=True, n="N"):
    _target(isa)
    return Program(scalarStaticDivideUInt32(S("Q"), S("R"), S(n), divisor,
                                            ContinuousRegister(TMP, 2), remainder))


@_cached
def _ceil_u32_prog(isa, divisor):
    _target(isa)
    return Program(scalarStaticCeilDivideUInt32(S("Q"), S("N"), divisor, S("R"),
                                                ContinuousRegister(TMP, 2)))


@_cached
def _edge_prog(isa, mt, from_offset=False):
    _target(isa)
    tmp = ContinuousRegister(TMP, 2 if mt & (mt - 1) == 0 else 4)
    if from_offset:
        return Program(scalarStaticIsEdgeTileFromOffsetUInt31(tmp, S("WgMt"), S("WG"), S("NWG"),
                                                              S("Size"), mt))
    return Program(scalarStaticIsEdgeTileUInt31(tmp, S("WG"), S("NWG"), S("Size"), mt))


@_cached
def _start_prog(isa, dst="Start"):
    _target(isa)
    return Program(scalarEvenSplitStart(S(dst), S("Q"), S("R"), S("G"), S("T")))


@_cached
def _count_prog(isa, dst="Count"):
    _target(isa)
    return Program(scalarEvenSplitCount(S(dst), S("Q"), S("R"), S("G"), S("T")))


_WOFFSET = "woffset = wId * (mt // numComp * du * bpe // dim1Divisor)"


@_cached
def _padded_prog(isa, s, log2b, p, c):
    _target(isa)
    return Program(scalarStaticPaddedOffset(S("O"), S("W"), s, 1 << log2b, p, i32(c), S("T"),
                                            _WOFFSET))


@_cached
def _padded_any_prog(isa, s, b, p, c):
    """Any pad block b; the divide pair is s40, s41."""
    _target(isa)
    return Program(scalarStaticPaddedOffset(S("O"), S("W"), s, b, p, i32(c), S("T"), _WOFFSET,
                                            ContinuousRegister(TMP, 2)))


@_cached
def _align_prog(isa, alignment):
    """(X / alignment) * alignment; today's sequence is one shift, a stride move and a multiply."""
    _target(isa)
    today = Module("today")
    today.add(VLShiftRightB32(dst=V("Y"), shiftHex=alignment.bit_length() - 1, src=V("X")))
    today.add(SMovB32(dst=S("T"), src=alignment))
    today.add(VMulLOU32(dst=V("Y"), src0=S("T"), src1=V("Y")))
    return Program(vectorStaticAlignDown(V("Y"), V("X"), alignment, alignment, today))


@_cached
def _recip_prog():
    return Program(udiv32Reciprocal(S("Z"), S("D"), 0, S("T")))


@_cached
def _div_prog():
    return Program(udiv32WithReciprocal(S("Q"), S("R"), S("N"), S("D"), S("Z"), S("T")))


@_cached
def _udiv32_prog():
    return Program(udiv32(S("Q"), S("R"), S("N"), S("D"), 0, S("T")))


def ceil_emitted(isa, n, k):
    return _ceil_prog(isa, 1 << k).run({"sN": n})["sQ"]


def ceil31_emitted(isa, n, d):
    return _ceil_prog(isa, d).run({"sN": n})["sQ"]


def div_u32_emitted(isa, n, d):
    out = _div_u32_prog(isa, d).run({"sN": n})
    return out["sQ"], out["sR"]


def ceil_u32_emitted(isa, n, d):
    return _ceil_u32_prog(isa, d).run({"sN": n})["sQ"]


def edge_emitted(isa, wg, size, mt, nwg=None):
    """nwg defaults to ceil(size / mt) as today's prologue computes it."""
    nwg = -(-size // mt) & M32 if nwg is None else nwg
    return _edge_prog(isa, mt).run({"sWG": wg, "sNWG": nwg, "sSize": size})["scc"] == 1


def edge_from_offset_emitted(isa, wg, size, mt, nwg=None):
    nwg = -(-size // mt) & M32 if nwg is None else nwg
    regs = {"sWgMt": mul(wg, mt), "sWG": wg, "sNWG": nwg, "sSize": size}
    return _edge_prog(isa, mt, True).run(regs)["scc"] == 1


def start_emitted(isa, q, r, g):
    return _start_prog(isa).run({"sQ": q, "sR": r, "sG": g})["sStart"]


def count_emitted(isa, q, r, g):
    return _count_prog(isa).run({"sQ": q, "sR": r, "sG": g})["sCount"]


def padded_emitted(isa, w, s, log2b, p, c):
    return _padded_prog(isa, s, log2b, p, c).run({"sW": w})["sO"]


def align_down_emitted(isa, x, alignment):
    return _align_prog(isa, alignment).run({"vX": x})["vY"]


# The udiv32 model of test_TileDecode.py, split into reciprocal and divide so one reciprocal
# can serve several numerators (A4). The older VALU divide with EXEC masking computes the same
# z, q and r.
_SCALE = struct.unpack("f", struct.pack("I", 0x4F7FFFFE))[0]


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


def _rcp_of_f32(ulp):
    """_rcp as v_rcp_iflag_f32 for the interpreter: its input is f32(d), an integer here."""
    def rcp(x):
        assert x == int(x) > 0, x
        return _rcp(int(x), ulp)
    return rcp


def recip(d, ulp=0):
    """z ~ 2^32/d: the f32 estimate, then one Newton step."""
    est = _f32(_SCALE * _rcp(d, ulp))
    z = M32 if est >= 2.0**32 else int(est)
    return add(z, mul_hi(z, mul(sub(0, d), z)))


def div_with(n, d, z):
    """n divmod d from a reciprocal z of d: mulhi, remainder, two corrections."""
    q = mul_hi(n, z)
    r = sub(n, mul(q, d))
    for _ in range(2):
        if r >= d:  # s_sub_u32 (SCC = borrow), s_cselect_b32, s_subb_u32 q, q, -1
            q, r = add(q, 1), sub(r, d)
    return q, r


def udiv32_model(n, d, ulp=0):
    return div_with(n, d, recip(d, ulp))


def recip_emitted(d, ulp=0):
    return _recip_prog().run({"sD": d}, rcp=_rcp_of_f32(ulp))["sZ"]


def div_with_emitted(n, d, z):
    out = _div_prog().run({"sN": n, "sD": d, "sZ": z})
    return out["sQ"], out["sR"]


def udiv32_emitted(n, d, ulp=0):
    out = _udiv32_prog().run({"sN": n, "sD": d}, rcp=_rcp_of_f32(ulp))
    return out["sQ"], out["sR"]


_DIVISORS = sorted(set(range(1, 4097)) | {0x7FFFFFFF, 0x80000001, M32 - 1, M32} |
                   {(1 << k) + o for k in range(12, 32) for o in (-1, 0, 1)})


def test_targets():
    """gfx1250 goes through StinkyTofu, gfx950 does not; the functions follow the current kernel."""
    _target(NEW)
    assert isStinkyTofuTarget()
    _target(OLD)
    assert not isStinkyTofuTarget()


def test_sequences_of_both_targets():
    """The opcodes of both expansions, so a change in size or shape fails here."""
    cmp = ["s_cmpk_gt_u32"] if has_scmpk() else ["s_mov_b32", "s_cmp_gt_u32"]
    magic = ["s_mul_hi_u32", "s_mul_i32", "s_lshr_b64", "s_mov_b32", "s_mul_i32", "s_sub_u32"]
    edge_tail = ["s_add_u32", "s_cmp_ge_u32", "s_cselect_b32"] + cmp
    pad = ["s_mul_i32", "s_lshr_b32", "s_mul_i32", "s_add_u32"]
    rem = ["s_mul_i32", "s_sub_u32"]
    wide = ["s_mul_hi_u32", "s_sub_u32", "s_lshr_b32", "s_add_u32", "s_lshr_b32"]  # 33-bit magic
    ceil_tail = ["s_mul_i32", "s_cmp_lt_u32", "s_addc_u32"]
    today_ceil = ["s_cmp_gt_u32", "s_addc_u32"]  # calculateWG: + (remainder > 0)
    today_ceil31 = ["s_mul_hi_u32", "s_mul_i32", "s_lshr_b64", "s_mul_i32", "s_cmp_lg_u32",
                    "s_addc_u32"]
    expect = {  # name: (gfx1250, gfx950)
        "ceil 16": (["s_add_u32", "s_lshr_b32"], ["s_lshr_b32", "s_and_b32", "s_addc_u32"]),
        "ceil 1": (["s_mov_b32"], ["s_lshr_b32", "s_and_b32", "s_addc_u32"]),
        "ceil 96": (["s_add_u32", "s_lshr_b32", "s_mul_hi_u32"], today_ceil31),
        "ceil 7": (["s_add_u32"] + wide, today_ceil31),
        "div 16": (["s_lshr_b32", "s_and_b32"], ["s_lshr_b32", "s_and_b32"]),
        "div 1": (["s_mov_b32", "s_and_b32"], ["s_lshr_b32", "s_and_b32"]),
        "div 96": (["s_lshr_b32", "s_mul_hi_u32"] + rem, magic),  # (n >> 5) / 3
        "div 3": (["s_mul_hi_u32", "s_lshr_b32"] + rem, magic),
        "div 14": (["s_lshr_b32", "s_mul_hi_u32", "s_lshr_b32"] + rem, magic),  # (n >> 1) / 7
        "div 7": (wide + rem, magic),
        "div 96 q": (["s_lshr_b32", "s_mul_hi_u32"], magic[:4]),
        "ceil32 16": (["s_lshr_b32", "s_and_b32", "s_addc_u32"],
                      ["s_lshr_b32", "s_and_b32"] + today_ceil),
        "ceil32 1": (["s_mov_b32"], ["s_lshr_b32", "s_and_b32"] + today_ceil),
        "ceil32 96": (["s_lshr_b32", "s_mul_hi_u32"] + ceil_tail, magic + today_ceil),
        "ceil32 320": (["s_lshr_b32", "s_mul_hi_u32"] + ceil_tail, magic + today_ceil),
        "ceil32 7": (wide + ceil_tail, magic + today_ceil),
        "edge 16": (["s_add_u32", "s_lshl_b32", "s_cmp_gt_u32"], ["s_and_b32"] + edge_tail),
        "edge 96": (["s_add_u32", "s_mul_i32", "s_cmp_gt_u32"], magic + edge_tail),
        "edge 1": (["s_add_u32", "s_cmp_gt_u32"], ["s_and_b32"] + edge_tail),
        "edge offset 16": (["s_add_u32", "s_cmp_gt_u32"], ["s_and_b32"] + edge_tail),
        "start": (["s_mul_i32", "s_min_u32", "s_add_u32"],
                  ["s_mul_i32", "s_add_u32", "s_add_u32", "s_mul_i32", "s_cmp_lt_u32",
                   "s_cselect_b32"]),
        "count": (["s_cmp_lt_u32", "s_addc_u32"], ["s_add_u32", "s_cmp_lt_u32", "s_cselect_b32"]),
        "count in place": (["s_cmp_lt_u32", "s_addc_u32"],
                           ["s_add_u32", "s_cmp_lt_u32", "s_cmov_b32"]),
        "padded fold": (["s_mul_i32"], pad + ["s_add_u32"]),
        "padded fold + c": (["s_mul_i32", "s_add_u32"], pad + ["s_add_u32"]),
        "padded general": (pad, pad + ["s_add_u32"]),
        "padded general + c": (pad + ["s_add_u32"], pad + ["s_add_u32"]),
        "no padding": (["s_mul_i32"], ["s_mul_i32", "s_add_u32"]),
        "no pad block": (["s_mul_i32"], ["s_mul_i32", "s_add_u32"]),
        "padded any fold": (["s_mul_i32"], ["s_mul_i32"] + magic[:4] + pad[2:] + ["s_add_u32"]),
        "padded any": (["s_mul_i32", "s_lshr_b32", "s_mul_hi_u32"] + pad[2:],
                       ["s_mul_i32"] + magic[:4] + pad[2:] + ["s_add_u32"]),
        "padded any wide": (["s_mul_i32"] + wide + pad[2:],
                            ["s_mul_i32"] + magic[:4] + pad[2:] + ["s_add_u32"]),
        "align down": (["v_and_b32"], ["v_lshrrev_b32", "s_mov_b32", "v_mul_lo_u32"]),
    }
    for isa, which in ((NEW, 0), (OLD, 1)):
        got = {
            "ceil 16": _ceil_prog(isa, 16), "ceil 1": _ceil_prog(isa, 1),
            "ceil 96": _ceil_prog(isa, 96), "ceil 7": _ceil_prog(isa, 7),
            "div 16": _div_u32_prog(isa, 16), "div 1": _div_u32_prog(isa, 1),
            "div 96": _div_u32_prog(isa, 96), "div 3": _div_u32_prog(isa, 3),
            "div 14": _div_u32_prog(isa, 14), "div 7": _div_u32_prog(isa, 7),
            "div 96 q": _div_u32_prog(isa, 96, False),
            "ceil32 16": _ceil_u32_prog(isa, 16), "ceil32 1": _ceil_u32_prog(isa, 1),
            "ceil32 96": _ceil_u32_prog(isa, 96), "ceil32 320": _ceil_u32_prog(isa, 320),
            "ceil32 7": _ceil_u32_prog(isa, 7),
            "edge 16": _edge_prog(isa, 16), "edge 96": _edge_prog(isa, 96),
            "edge 1": _edge_prog(isa, 1), "edge offset 16": _edge_prog(isa, 16, True),
            "start": _start_prog(isa), "count": _count_prog(isa),
            "count in place": _count_prog(isa, "Q"),
            "padded fold": _padded_prog(isa, 2048, 8, 16, 0),
            "padded fold + c": _padded_prog(isa, 2048, 8, 16, 4352),
            "padded general": _padded_prog(isa, 384, 8, 16, 0),
            "padded general + c": _padded_prog(isa, 384, 8, 16, 4352),
            "no padding": _padded_prog(isa, 384, 8, 0, 0),
            "no pad block": _padded_any_prog(isa, 384, 0, 16, 0),
            "padded any fold": _padded_any_prog(isa, 24576, 1536, 16, 0),
            "padded any": _padded_any_prog(isa, 1024, 1536, 16, 0),  # (o >> 9) / 3
            "padded any wide": _padded_any_prog(isa, 1000, 7, 16, 0),
            "align down": _align_prog(isa, 128),
        }
        for name, prog in got.items():
            assert prog.opcodes() == expect[name][which], (isa, name)
    assert len(_recip_prog()) == 10 and len(_div_prog()) == 9 and len(_udiv32_prog()) == 19


@pytest.mark.parametrize("isa", TARGETS)
def test_generation_time_checks(isa):
    """Conditions known at generation time are checked on every target, not put in the name."""
    _target(isa)
    tmp1, tmp2, tmp4 = (ContinuousRegister(TMP, n) for n in (1, 2, 4))
    for divisor in (0, -4):
        with pytest.raises(RuntimeError, match="must not be 0|negative"):
            scalarStaticCeilDivideUInt31(S("Q"), S("N"), divisor, tmp1)
    with pytest.raises(RuntimeError, match="must not be 0"):
        scalarStaticDivideUInt32(S("Q"), S("R"), S("N"), 0, tmp2, True)
    with pytest.raises(RuntimeError, match="must not be 0"):
        scalarStaticCeilDivideUInt32(S("Q"), S("N"), 0, S("R"), tmp2)
    with pytest.raises(TypeError):  # the UInt32 divisor is unsigned
        scalarStaticCeilDivideUInt32(S("Q"), S("N"), -4, S("R"), tmp2)
    today = Module("today")
    for divisor, multiplier in ((0, 0), (-128, -128), (3, 3), (96, 96), (128, 256), (256, 128)):
        # No mask: not a power of two, or the multiply does not undo the divide.
        assert vectorStaticAlignDown(V("Y"), V("X"), divisor, multiplier, today) is today
    for pad_block in (3, 96, 1536):  # also where S % B == 0: old targets divide anyway
        with pytest.raises(RuntimeError, match="divideTmpSgprRes"):
            scalarStaticPaddedOffset(S("O"), S("W"), 3072, pad_block, 16, 0, S("T"), _WOFFSET)
    for mt in (0, -16):
        with pytest.raises(RuntimeError, match="macroTile"):
            scalarStaticIsEdgeTileUInt31(tmp4, S("WG"), S("NWG"), S("Size"), mt)
        with pytest.raises(RuntimeError, match="macroTile"):
            scalarStaticIsEdgeTileFromOffsetUInt31(tmp4, S("WgMt"), S("WG"), S("NWG"), S("Size"), mt)
    # Aliasing that one of the two expansions cannot take, and scratch that is too small.
    bad = [
        lambda: scalarStaticCeilDivideUInt31(S("Q"), S("Q"), 16, tmp1),
        lambda: scalarStaticCeilDivideUInt31(S(TMP), S("N"), 16, tmp1),
        lambda: scalarStaticCeilDivideUInt31(S("Q"), S("N"), 96, tmp1),  # needs 2 SGPRs
        lambda: scalarStaticCeilDivideUInt31(S("Q"), S(TMP + 1), 96, tmp2),
        lambda: scalarStaticDivideUInt32(S("Q"), S("R"), S("N"), 16, tmp1, False),
        lambda: scalarStaticDivideUInt32(S("Q"), S("R"), S("Q"), 96, tmp2, True),  # q is n
        lambda: scalarStaticDivideUInt32(S("Q"), S("Q"), S("N"), 96, tmp2, True),  # r is q
        lambda: scalarStaticDivideUInt32(S(TMP + 1), S("R"), S("N"), 96, tmp2, False),
        lambda: scalarStaticDivideUInt32(S("Q"), S("R"), S(TMP), 16, tmp2, False),
        lambda: scalarStaticCeilDivideUInt32(S("Q"), S("Q"), 16, S("R"), tmp2),
        lambda: scalarStaticCeilDivideUInt32(S("Q"), S("N"), 16, S("Q"), tmp2),
        lambda: scalarStaticCeilDivideUInt32(S("Q"), S("N"), 96, S("N"), tmp2),
        lambda: scalarStaticCeilDivideUInt32(S("Q"), S("N"), 96, S("R"), tmp1),
        lambda: scalarStaticCeilDivideUInt32(S("Q"), S(TMP + 1), 96, S("R"), tmp2),
        lambda: scalarStaticCeilDivideUInt32(S(TMP), S("N"), 96, S("R"), tmp2),
        lambda: scalarStaticIsEdgeTileUInt31(tmp2, S(TMP + 1), S("NWG"), S("Size"), 16),
        lambda: scalarStaticIsEdgeTileUInt31(tmp2, S("WG"), S("NWG"), S(TMP), 16),
        lambda: scalarStaticIsEdgeTileUInt31(tmp1, S("WG"), S("NWG"), S("Size"), 16),
        lambda: scalarStaticIsEdgeTileUInt31(tmp2, S("WG"), S("NWG"), S("Size"), 96),
        lambda: scalarStaticPaddedOffset(S("O"), S("W"), 384, 256, 16, 0, S("O"), _WOFFSET),
        lambda: scalarStaticPaddedOffset(S("O"), S("W"), 384, 96, 16, 0, S("T"), _WOFFSET, tmp1),
        lambda: scalarStaticPaddedOffset(S(TMP + 1), S("W"), 384, 96, 16, 0, S("T"), _WOFFSET, tmp2),
        lambda: scalarStaticPaddedOffset(S("O"), S("W"), 384, 96, 16, 0, S(TMP), _WOFFSET, tmp2),
    ]
    bad += [lambda d=d, t=t: scalarEvenSplitStart(S(d), S("Q"), S("R"), S("G"), S(t))
            for d, t in (("R", "T"), ("G", "T"), ("Start", "Start"), ("Start", "Q"))]
    bad += [lambda t=t: scalarEvenSplitCount(S("Count"), S("Q"), S("R"), S("G"), S(t))
            for t in ("Q", "R", "G")]
    for i, make in enumerate(bad):
        with pytest.raises(RuntimeError):
            make()
            pytest.fail("accepted bad call %d" % i)


# A1, A9: ceil(n / 2^k) as emitted today in two forms; scalarStaticCeilDivideUInt31 is the
# first on gfx950 and the second on gfx1250.
def _ceil_shift(n, k):
    """s_lshr_b32 q, n, k ; s_and_b32 t, n, 2^k-1 ; SCC = t != 0 ; s_addc_u32 q, q, 0."""
    return add(n >> k, int(n & ((1 << k) - 1) != 0))


def _ceil_add(n, k):
    """s_add_u32 t, n, 2^k-1 ; s_lshr_b32 q, t, k."""
    return add(n, (1 << k) - 1) >> k


def _up_to(top, step):
    """_U32 values <= top, small values, and the band just under top."""
    return ([n for n in _U32 if n <= top] + list(range(4 * step + 2)) +
            list(range(top - 2 * step, top + 1)))


@pytest.mark.parametrize("log2du", range(13))
def test_a1_sites_share_one_numiter(log2du):
    """A1: tail-fold (K + DU-1) >> log2 DU equals the loop counter's form; precondition K <= 2^32 - DU."""
    # Every site then divides this N by the same GSU & 0xfff, so one divmod can serve them all.
    du = 1 << log2du
    for k in _up_to((1 << 32) - du, du):
        assert ceil_emitted(NEW, k, log2du) == ceil_emitted(OLD, k, log2du) == _ceil_shift(
            k, log2du) == -(-k // du), (k, du)


def test_a1_tail_fold_wraps_above_the_range():
    """A1 outside K <= 2^32 - DU: the tail fold wraps to 0, the loop counter gives 2^32 / DU."""
    for log2du in range(1, 13):
        for k in range((1 << 32) - (1 << log2du) + 1, 1 << 32):
            assert ceil_emitted(NEW, k, log2du) == _ceil_add(k, log2du) == 0
            assert ceil_emitted(OLD, k, log2du) == _ceil_shift(k, log2du) == 1 << (32 - log2du)
    assert ceil_emitted(NEW, 0xFFFFFF81, 7) == 0 and ceil_emitted(OLD, 0xFFFFFF81, 7) == 0x2000000


def test_ceil_divide_by_one():
    """Divisor 1 is a move on gfx1250 and today's three instructions on gfx950."""
    for n in _EDGES:
        assert ceil_emitted(NEW, n, 0) == ceil_emitted(OLD, n, 0) == n


# A2, A2b: the GSU split of N iterations; q, r = N divmod GSU, g = this WG's GSU index.
# scalarEvenSplitStart and scalarEvenSplitCount emit today's sequences on gfx950.
def _gsu_start_today(q, r, g):
    a = mul(q, g)  # s_mul_i32 a, q, g
    b = add(1, q)  # s_add_u32 b, 1, q
    a = add(a, r)  # s_add_u32 a, a, r
    b = mul(b, g)  # s_mul_i32 b, b, g
    return b if g < r else a  # s_cmp_lt_u32 g, r ; s_cselect_b32 b, b, a


def _gsu_iters_today(q, r, g):
    t = add(1, q)  # s_add_u32 t, 1, q
    return t if g < r else q  # s_cmp_lt_u32 g, r ; s_cmov_b32 q, t


def _check_gsu_split(n, gsu, gs):
    q, r = udiv32_model(n, gsu)
    for g in gs:
        start, iters = start_emitted(NEW, q, r, g), count_emitted(NEW, q, r, g)
        assert (start_emitted(OLD, q, r, g), count_emitted(OLD, q, r, g)) == (start, iters), (
            n, gsu, g)
        assert (_gsu_start_today(q, r, g), _gsu_iters_today(q, r, g)) == (start, iters), (n, gsu, g)
        assert (start, iters) == (q * g + min(g, r), q + (g < r)), (n, gsu, g)
        assert start_emitted(NEW, q, r, g + 1) == start + iters, (n, gsu, g)
    assert start_emitted(NEW, q, r, 0) == 0 and start_emitted(NEW, q, r, gsu) == n
    return q, r


def test_a2_gsu_split_exhaustive_small():
    """A2/A2b: start = q*g + min(g, r), iters = q + (g < r), chunks tile [0, N); no precondition."""
    for n in range(257):
        for gsu in range(1, 34):
            q, r = _check_gsu_split(n, gsu, range(gsu))
            assert sum(count_emitted(NEW, q, r, g) for g in range(gsu)) == n


def test_a2_gsu_split_large_n():
    """A2/A2b for N up to 2^32 - 1, GSU up to the 12-bit field and wider; no precondition."""
    for n in _U32:
        for gsu in (1, 2, 3, 7, 255, 4095, 0x10001, 0xFFFF, 0x7FFFFFFF, M32):
            r = n % gsu
            _check_gsu_split(n, gsu, [g for g in {0, 1, r - 1, r, r + 1, gsu - 1} if 0 <= g < gsu])
    # The unselected (q+1)*g may wrap and is still discarded: N = 2^32-1, G = 0x10001, g = 0x10000.
    assert mul(add(1, 0xFFFF), 0x10000) == 0 and _gsu_start_today(0xFFFF, 0, 0x10000) == 0xFFFF0000


@pytest.mark.parametrize("isa", TARGETS)
def test_a2_any_u32_operands(isa):
    """A2/A2b for arbitrary u32 q, r, g: both sides wrap mod 2^32 alike; no precondition."""
    rng = random.Random(2)
    small = (0, 1, 2, 0x7FFFFFFF, 0x80000000, M32 - 1, M32)
    triples = [(q, r, g) for q in small for r in small for g in small]
    triples += [(rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32)) for _ in range(3000)]
    for q, r, g in triples:
        regs = {"sQ": q, "sR": r, "sG": g}
        start, iters = (q * g + min(g, r)) & M32, (q + (g < r)) & M32
        assert start_emitted(isa, q, r, g) == _gsu_start_today(q, r, g) == start, (q, r, g)
        assert count_emitted(isa, q, r, g) == _gsu_iters_today(q, r, g) == iters, (q, r, g)
        # dst may be q; today's count is the in-place form.
        assert _start_prog(isa, "Q").run(regs)["sQ"] == start, (q, r, g)
        assert _count_prog(isa, "Q").run(regs)["sQ"] == iters, (q, r, g)


# A3: workgroup 1D -> 3D decode in the non-persistent prologue (mab_bbs.s 547-615).
def _decode_today(idx, nwg0, nwg1, gsu, ulp=0):
    d = mul(mul(nwg0, nwg1), gsu)
    wg2, _ = udiv32_model(idx, d, ulp)
    idx01 = sub(idx, mul(mul(mul(nwg1, nwg0), wg2), gsu))  # 3x s_mul_i32, s_sub_u32
    wg1, _ = udiv32_model(idx01, nwg0, ulp)
    return sub(idx01, mul(wg1, nwg0)), wg1, wg2  # s_mul_i32, s_sub_u32


def _decode_proposed(idx, nwg0, nwg1, gsu, ulp=0):
    wg2, idx01 = udiv32_model(idx, mul(mul(nwg0, nwg1), gsu), ulp)
    wg1, wg0 = udiv32_model(idx01, nwg0, ulp)
    return wg0, wg1, wg2


def _a3_grids():
    rng = random.Random(3)
    grids = [(1, 1, 1), (3, 5, 1), (7, 2, 3), (16, 16, 4), (1000, 3, 7), (4095, 4097, 4095),
             (0x10001, 0x10001, 1), (0x10000, 0x10001, 3), (0x80000001, 3, 1), (M32, M32, M32)]
    grids += [(rng.randrange(1, 1 << 10), rng.randrange(1, 1 << 10), rng.randrange(1, 64))
              for _ in range(200)]
    grids += [(rng.randrange(1, 1 << 16), rng.randrange(1, 1 << 16), rng.randrange(1, 4096))
              for _ in range(150)]
    grids += [(rng.randrange(1, 1 << 32), rng.randrange(1, 1 << 32), rng.randrange(1, 4096))
              for _ in range(100)]
    return [g for g in grids if mul(mul(*g[:2]), g[2])]


@pytest.mark.parametrize("ulp", [-1, 0, 1])
def test_a3_decode_uses_the_divide_remainders(ulp):
    """A3: idx01 = idx % d and wg0 = idx01 % nwg0 equal the multiply-back; precondition d != 0."""
    rng = random.Random(30 + ulp)
    grids = _a3_grids()
    wrapped = 0
    for nwg0, nwg1, gsu in grids:
        d = mul(mul(nwg0, nwg1), gsu)
        wrapped += nwg0 * nwg1 * gsu != d
        for idx in {0, 1, d - 1, d, add(d, 1), M32 - 1, M32, rng.randrange(d), rng.getrandbits(32)}:
            wg0, wg1, wg2 = _decode_proposed(idx, nwg0, nwg1, gsu, ulp)
            assert _decode_today(idx, nwg0, nwg1, gsu, ulp) == (wg0, wg1, wg2), (idx, nwg0, nwg1, gsu)
            assert wg2 * d + wg1 * nwg0 + wg0 == idx and wg0 < nwg0
    assert wrapped > 50 and len(grids) - wrapped > 50  # products that wrap and that do not


def test_a3_zero_divisor_agrees_too():
    """A3 outside d != 0: no counter-example, both sides give idx for any quotient the divide makes."""
    for nwg0, nwg1, gsu in [(0x10000, 0x10000, 1), (2, 0x80000000, 1), (0x1000, 0x1000, 0x100),
                            (0, 5, 3)]:
        assert mul(mul(nwg0, nwg1), gsu) == 0
        for idx in _EDGES:
            for z in (0, 1, 0x80000000, M32):  # whatever the f32 path makes of 1/0
                wg2, rem = div_with(idx, 0, z)
                assert sub(idx, mul(mul(mul(nwg1, nwg0), wg2), gsu)) == rem == idx
                if nwg0 == 0:
                    wg1, wg0 = div_with(idx, 0, z)
                    assert sub(idx, mul(wg1, nwg0)) == wg0
    # The divide by d == 0 does not fault: r = n - q*0 = n whatever z is.


# A4: per-tile WGM mapping, persistent kernels (sk.s 1329-1395, WGM < 0, W = abs(WGM)).
# The WGM > 1 branch (sk.s 1397-1464) is the same function with wg0/wg1 and nwg0/nwg1 swapped.
# Today runs the emitted udiv32 three times per tile; the proposal runs the emitted
# udiv32Reciprocal outside the persistent loop and udiv32WithReciprocal per tile.
def _wgm_today(wg0, wg1, nwg0, nwg1, w, ulp):
    block, r0 = udiv32_emitted(wg0, w, ulp)
    serial = add(mul(r0, nwg1), wg1)
    nfull, rem = udiv32_emitted(nwg0, w, ulp)
    rem = w if rem == 0 else rem  # s_cmp_eq_u32 ; s_cmov_b32
    div = rem if block >= nfull else w  # s_cmp_ge_u32 ; s_cselect_b32
    q3, r3 = udiv32_emitted(serial, div, ulp)
    return add(r3, mul(block, w)), q3  # new (wg0, wg1)


def _wgm_hoisted(nwg0, w, ulp):
    """Tile-invariant: reciprocal of W, nwg0 divmod W, reciprocal of the last block's width."""
    zw = recip_emitted(w, ulp)
    nfull, rem = div_with_emitted(nwg0, w, zw)
    rem = rem or w
    return zw, nfull, rem, recip_emitted(rem, ulp)


def _wgm_proposed(wg0, wg1, nwg1, w, hoisted):
    zw, nfull, rem, zrem = hoisted
    block, r0 = div_with_emitted(wg0, w, zw)
    serial = add(mul(r0, nwg1), wg1)
    q3, r3 = div_with_emitted(serial, rem, zrem) if block >= nfull else div_with_emitted(serial, w, zw)
    return add(r3, mul(block, w)), q3


@pytest.mark.parametrize("ulp", [-1, 0, 1])
def test_a4_reciprocal_serves_any_numerator(ulp):
    """A4(ii): one emitted reciprocal z of d divides every numerator exactly; no precondition (d != 0)."""
    rng = random.Random(40 + ulp)
    for d in _DIVISORS:
        z = recip_emitted(d, ulp)
        assert z == recip(d, ulp), (d, ulp)
        # mulhi(n, z) is then n // d minus 0..2 for every n < 2^32; the two corrections absorb it.
        assert 0 <= (1 << 32) - d * z < 3 * d, (d, z, ulp)
        for n in {0, d - 1, d, d + 1, 2 * d - 1, M32 - d, M32 - 1, M32, rng.getrandbits(32)}:
            if n <= M32:
                assert div_with_emitted(n, d, z) == divmod(n, d), (n, d, ulp)
    for d in _EDGES[1:]:
        z = recip_emitted(d, ulp)
        for n in _EDGES:
            assert div_with_emitted(n, d, z) == udiv32_emitted(n, d, ulp) == divmod(n, d), (n, d, ulp)


@pytest.mark.parametrize("ulp", [-1, 0, 1])
def test_a4_hoisted_wgm_mapping_matches_per_tile(ulp):
    """A4(i)+(iii): hoisted nwg0 divmod W and two reused reciprocals give today's map; no precondition."""
    partial = 0
    for w in (1, 2, 3, 4, 5, 8, 9):
        for nwg0 in (1, 2, 3, 5, 7, 8, 13, 16):
            hoisted = _wgm_hoisted(nwg0, w, ulp)  # once, before the persistent loop
            for nwg1 in (1, 3, 8):
                for wg0 in range(nwg0):
                    partial += wg0 // w >= nwg0 // w and nwg0 % w != 0
                    for wg1 in range(nwg1):
                        expect = _wgm_today(wg0, wg1, nwg0, nwg1, w, ulp)
                        assert _wgm_proposed(wg0, wg1, nwg1, w, hoisted) == expect, (
                            wg0, wg1, nwg0, nwg1, w)
    assert partial > 50  # the last, narrower block selects the second reciprocal
    rng = random.Random(41 + ulp)
    for i in range(600):
        w = (1, 32768)[i] if i < 2 else rng.randrange(1, 32769)  # abs of a negative 16-bit WGM
        if i < 400:
            nwg0, nwg1 = rng.randrange(1, 1 << 16), rng.randrange(1, 1 << 16)
            tiles = {(0, 0), (nwg0 - 1, nwg1 - 1), (rng.randrange(nwg0), rng.randrange(nwg1)),
                     ((nwg0 // w) * w % nwg0, rng.randrange(nwg1))}
        else:  # any u32 registers: the rewrite relies only on exact divides
            nwg0, nwg1 = rng.getrandbits(32), rng.getrandbits(32)
            tiles = {(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(3)}
        hoisted = _wgm_hoisted(nwg0, w, ulp)
        for wg0, wg1 in tiles:
            expect = _wgm_today(wg0, wg1, nwg0, nwg1, w, ulp)
            assert _wgm_proposed(wg0, wg1, nwg1, w, hoisted) == expect, (wg0, wg1, nwg0, nwg1, w)


# A6: dynamic queue index block, persistent StreamK (sk.s 920-939 and 955-956).
def _queue_block_today(wg_idx, items, grid, fetched, log2q):
    q = sub(wg_idx, shl(wg_idx >> log2q, log2q))  # default queue index
    offset = shl(q, 7)  # queues on separate cache lines
    n_items = items >> log2q
    n_items = add(n_items, int(q < sub(items, shl(n_items, log2q))))  # remainder tiles
    n_grid = grid >> log2q
    n_grid = add(n_grid, int(q < sub(grid, shl(n_grid, log2q))))  # remainder workgroups
    threshold = sub(add(n_items, n_grid), 1)  # queue reset
    return offset, threshold, add(shl(fetched, log2q), q)


def _queue_block_one_queue(items, grid, fetched):
    return 0, sub(add(items, grid), 1), fetched


def test_a6_low_bits_by_shifts_is_a_mask():
    """A6: x - ((x >> L) << L) == x & ((1 << L) - 1), the constant 0 for L == 0; no precondition."""
    for log2q in range(32):
        for x in _U32:
            assert sub(x, shl(x >> log2q, log2q)) == x & ((1 << log2q) - 1), (x, log2q)


def test_a6_one_queue_folds():
    """A6: L == 0 gives offset 0, threshold TotalItems + SKGrid - 1, item = fetched; precondition L == 0."""
    rng = random.Random(6)
    cases = [(0, 0, 0, 0), (M32, M32, M32, M32), (5, 0, 1, 9)]
    cases += [tuple(rng.choice(_EDGES) if rng.random() < 0.3 else rng.getrandbits(32) for _ in range(4))
              for _ in range(3000)]
    for wg_idx, items, grid, fetched in cases:
        assert (_queue_block_today(wg_idx, items, grid, fetched, 0) ==
                _queue_block_one_queue(items, grid, fetched))


def test_a6_fold_needs_one_queue():
    """A6 outside L == 0: L = 1, index 1, TotalItems 3, SKGrid 2 gives threshold 1, the fold says 4."""
    assert _queue_block_today(1, 3, 2, 5, 1) == (128, 1, 11)
    assert _queue_block_one_queue(3, 2, 5) == (0, 4, 5)


# A7: TDM LDS offset with padding (mab_bbs.s 1347-1351 and 1421-1425); w = WaveIdx >> 1.
# scalarStaticPaddedOffset is today's sequence on gfx950; on gfx1250 it folds when S % B == 0
# and is the general sequence otherwise.
_A7_REAL = [(2048, 8, 16, 0), (32768, 10, 16, 4352)]  # (S, log2 B, P, c)


def _lds_offset_today(w, s, log2b, p, c):
    o = mul(w, s)  # s_mul_i32 woffset, wId, S
    t = mul(o >> log2b, p)  # s_lshr_b32 numPadBlocks ; s_mul_i32 padBytes
    return add(add(o, t), c)  # s_add_u32 += padBytes ; s_add_u32 += ldsConstOffset


def _lds_offset_folded(w, s, log2b, p, c):
    return add(mul(w, s + (s >> log2b) * p), c)  # S + S/B*P is a generation-time constant


def _a7_ws(s):
    return set(range(1025)) | set(_EDGES) | {M32 // s}


def test_a7_padded_lds_offset_folds():
    """A7: w*S + (w*S >> log2 B)*P + c == w*(S + S/B*P) + c; precondition S % B == 0 and w*S < 2^32."""
    configs = list(_A7_REAL)
    configs += [(m << log2b, log2b, p, c) for log2b in (4, 8, 10) for m in (1, 2, 3, 5, 8, 128)
                for p in (0, 4, 16, 128) for c in (0, 4352, M32)]
    for s, log2b, p, c in configs:
        assert len(_padded_prog(NEW, s, log2b, p, c)) == 1 + (c != 0)
        for w in _a7_ws(s):
            today = padded_emitted(OLD, w, s, log2b, p, c)
            assert today == _lds_offset_today(w, s, log2b, p, c), (w, s, log2b, p, c)
            if w * s <= M32:
                assert padded_emitted(NEW, w, s, log2b, p, c) == today == (
                    w * s + (w * s >> log2b) * p + c) & M32, (w, s, log2b, p, c)


def test_a7_fold_differs_only_above_the_range():
    """A7 under S % B == 0 alone (any u32 w): the fold and today differ only where w*S >= 2^32."""
    for s, log2b, p, c in _A7_REAL:
        differ = [w for w in _U32
                  if padded_emitted(NEW, w, s, log2b, p, c) != padded_emitted(OLD, w, s, log2b, p, c)]
        assert differ and all(w * s > M32 for w in differ), (s, differ[:3])
    # S=2048, B=256, P=16, c=0, w=2^21: w*S = 2^32 wraps to 0 today; the fold gives 0x10000000.
    assert padded_emitted(OLD, 1 << 21, 2048, 8, 16, 0) == _lds_offset_today(1 << 21, 2048, 8, 16, 0) == 0
    assert padded_emitted(NEW, 1 << 21, 2048, 8, 16, 0) == _lds_offset_folded(
        1 << 21, 2048, 8, 16, 0) == 0x10000000


def test_a7_s_not_multiple_of_b_keeps_todays_sequence():
    """A7 outside S % B == 0 nothing folds: S=384, B=256, P=16, w=2 gives 816 on both targets."""
    for isa in TARGETS:
        assert padded_emitted(isa, 2, 384, 8, 16, 0) == _lds_offset_today(2, 384, 8, 16, 0) == 816
    assert _lds_offset_folded(2, 384, 8, 16, 0) == 800  # what folding anyway would give
    for s, log2b, p, c in [(384, 8, 16, 0), (384, 8, 16, 4352), (100, 4, 4, 7), (2112, 8, 16, M32),
                           (7, 1, 2, 0)]:
        assert s % (1 << log2b) and len(_padded_prog(NEW, s, log2b, p, c)) == 4 + (c != 0)
        for w in _U32:  # the general sequence on every target: exact for every u32 w
            assert padded_emitted(NEW, w, s, log2b, p, c) == padded_emitted(
                OLD, w, s, log2b, p, c) == _lds_offset_today(w, s, log2b, p, c), (w, s)


# Pad blocks that are not powers of two (iterate mode, e.g. six rows): today divides by the
# block with its 2^33 magic, gfx1250 folds when S % B == 0 and divides exactly otherwise.
_A7_ANY = [(24576, 1536, 16, 0), (49152, 3072, 16, 8448), (1024, 1536, 16, 0), (1000, 7, 16, 4352),
           (2048, 96, 8, 0), (384, 6 * 256, 16, 2176), (4097, 19, 4, 0), (6, 3, 2, M32)]


def test_a7_any_pad_block():
    """A7 for any pad block: gfx1250 equals exact math while w*S < 2^32 (one multiply when
    S % B == 0); gfx950 is today's sequence, exact where today's magic divide is proven."""
    for s, b, p, c in _A7_ANY:
        new, old = _padded_any_prog(NEW, s, b, p, c), _padded_any_prog(OLD, s, b, p, c)
        if s % b == 0:
            assert len(new) == 1 + (c != 0), (s, b)
        proven = 0
        for w in sorted(set(range(65)) | {M32 // s} | {w for w in _U32 if w * s <= M32}):
            o = w * s
            exact = (o + o // b * p + c) & M32
            assert new.run({"sW": w})["sO"] == exact, (w, s, b)
            today = add(add(o, mul(_divide_today(o, b)[0], p)), c)
            assert old.run({"sW": w})["sO"] == today, (w, s, b)
            if _today_proven(o, b):
                proven += 1
                assert today == exact, (w, s, b)
        assert proven > 65, (s, b)


# A8: local-read LSU offset (mab_bbs.s 499-502 and 509-512). vectorStaticAlignDown is the
# mask on gfx1250 and today's shift and multiply (the two shifts as one) on gfx950.
def _lsu_today(tid, a, b, stride):
    return mul(stride, (tid >> a) >> b)  # 2x v_lshrrev_b32 ; s_mov_b32 s, stride ; v_mul_lo_u32


def test_a8_lsu_offset_is_a_mask():
    """A8: ((tid >> a) >> b) * stride == tid & ~(stride - 1); precondition stride == 1 << (a + b)."""
    tids = list(range(1 << 11)) + _U32
    for a, b in [(5, 2)] + [(a, b) for a in range(7) for b in range(7)]:
        stride = 1 << (a + b)
        for tid in tids:
            assert align_down_emitted(NEW, tid, stride) == align_down_emitted(OLD, tid, stride) == (
                _lsu_today(tid, a, b, stride)) == tid & ~(stride - 1) & M32, (tid, a, b)


def test_a8_counterexample_other_stride():
    """A8 outside stride == 1 << (a + b): (a, b, stride) = (5, 2, 256), tid 128 gives 256, the mask 0."""
    assert _lsu_today(128, 5, 2, 256) == 256
    assert align_down_emitted(NEW, 128, 256) == align_down_emitted(OLD, 128, 256) == 0


@pytest.mark.parametrize("k", range(13))
def test_a9_ceil_by_add_and_shift(k):
    """A9: ceil(n / MT) == (n + MT - 1) >> k; precondition n <= 2^32 - MT."""
    mt = 1 << k
    for n in _up_to((1 << 32) - mt, mt):
        assert ceil_emitted(NEW, n, k) == ceil_emitted(OLD, n, k) == _ceil_shift(n, k) == (
            -(-n // mt)), (n, mt)


def test_a9_counterexample_at_the_top():
    """A9 outside n <= 2^32 - MT: every n above it wraps to 0; MT 16, n 0xFFFFFFF1 gives 0x10000000 vs 0."""
    for k in range(1, 13):
        for n in range((1 << 32) - (1 << k) + 1, 1 << 32):
            assert ceil_emitted(OLD, n, k) == _ceil_shift(n, k) == 1 << (32 - k)
            assert ceil_emitted(NEW, n, k) == 0
    assert ceil_emitted(OLD, 0xFFFFFFF1, 4) == 0x10000000 and ceil_emitted(NEW, 0xFFFFFFF1, 4) == 0


# A10: edge-tile test of every store block (mab_bbs.s 2309-2320); nwg from A9 (exact).
# scalarStaticIsEdgeTileUInt31 is today's test on gfx950 and (wg+1)*MT > size on gfx1250.
def _edge_today(wg, nwg, size, k):
    rem = size & ((1 << k) - 1)  # s_and_b32 rem, MT-1, size
    last = add(M32, nwg)  # s_add_u32 t, -1, nwg
    rem = rem if wg >= last else 0  # s_cmp_ge_u32 wg, t ; s_cselect_b32 rem, rem, 0
    return rem > 0  # s_mov_b32 z, 0 ; s_cmp_gt_u32 rem, z


def _check_edge(wg, size, mt, nwg):
    edge = wg == nwg - 1 and size % mt != 0
    for isa in TARGETS:
        assert edge_emitted(isa, wg, size, mt, nwg) == edge, (isa, wg, size, mt)
        assert edge_from_offset_emitted(isa, wg, size, mt, nwg) == edge, (isa, wg, size, mt)
    return edge


@pytest.mark.parametrize("k", range(11))
def test_a10_edge_tile_test(k):
    """A10: edge == (wg+1)*MT > size; precondition wg < nwg and nwg*MT < 2^32 (size <= 2^32 - MT)."""
    mt = 1 << k
    for size in list(range(300)) + _up_to((1 << 32) - mt, mt):
        nwg = _ceil_shift(size, k)
        for wg in range(nwg) if nwg <= 300 else {0, 1, nwg - 2, nwg - 1}:
            assert _check_edge(wg, size, mt, nwg) == _edge_today(wg, nwg, size, k), (wg, size, mt)


@pytest.mark.parametrize("mt", [3, 48, 96, 192, 272])
def test_a10_edge_tile_test_any_macro_tile(mt):
    """A10 for an MT that is not a power of two (s_mul_i32; today a magic remainder); same range."""
    for size in list(range(300)) + _up_to((1 << 32) - mt, mt):
        nwg = -(-size // mt)
        for wg in range(nwg) if nwg <= 100 else {0, 1, nwg - 2, nwg - 1}:
            _check_edge(wg, size, mt, nwg)


def test_a10_counterexample_nwg_mt_wraps():
    """A10 outside nwg*MT < 2^32: MT 16, size 0xFFFFFFF1, wg 0x0FFFFFFF is an edge; (wg+1)*MT wraps to 0."""
    for k in range(1, 11):
        for size in range((1 << 32) - (1 << k) + 1, 1 << 32):
            nwg = _ceil_shift(size, k)
            assert _edge_today(nwg - 1, nwg, size, k) and edge_emitted(OLD, nwg - 1, size, 1 << k, nwg)
            assert not edge_emitted(NEW, nwg - 1, size, 1 << k, nwg)
    assert _ceil_shift(0xFFFFFFF1, 4) == 0x10000000 and mul(0x10000000, 16) == 0


def test_a10_counterexample_wg_past_the_grid():
    """A10 outside wg < nwg: MT 16, size 32, nwg 2, wg 2 is no edge today; (wg+1)*MT > size says edge."""
    assert not _edge_today(2, 2, 32, 4) and not edge_emitted(OLD, 2, 32, 16)
    assert edge_emitted(NEW, 2, 32, 16) and edge_from_offset_emitted(NEW, 2, 32, 16)


def test_a11_staggeru_unpack():
    """A11: (x & 0xffff0000) >> 16 == x >> 16 for every high half of a u32; no precondition."""
    for x in [(h << 16) | lo for h in range(1 << 16) for lo in (0, 1, 0x7FFF, 0x8000, 0xFFFF)] + _U32:
        assert (x & 0xFFFF0000) >> 16 == x >> 16, x


def test_a12_shift_pairs():
    """A12: (x << 7) << 2 == x << 9 and ((tid & 31) >> 4) << 3 == (tid >> 1) & 8 in u32; no precondition."""
    for x in list(range(1 << 16)) + _U32:
        assert shl(shl(x, 7), 2) == shl(x, 9), x
        assert shl((x & 31) >> 4, 3) == (x >> 1) & 8, x


# A13: SRD num_records shift for gfx125x (mab_bbs.s 2156-2161); word 2 was just set to BufferOOB.
_BUFFER_OOB, _BUFFER_LIMIT = 0xFFFFF000, 0xFFFFFFFF  # .set values in the kernels


def _srd_shift_today(word2, word1):
    t = shl(word2 & 127, 25)  # s_and_b32 t, R, 127 ; s_lshl_b32 t, t, 25
    word1 = (word1 & 0x1FFFFFF) | t  # s_and_b32 R1, R1, 33554431 ; s_or_b32 R1, R1, t
    return word2 >> 7, word1  # s_lshr_b32 R, R, 7


def _srd_shift_folded(c, word1):
    hi, lo = shl(c & 127, 25), c >> 7  # generation-time constants
    return lo, (word1 & 0x1FFFFFF) | hi


def test_a13_srd_num_records_fold():
    """A13: the num_records shift folds when word 2 is a known constant C; no precondition on C."""
    for c in [_BUFFER_OOB, _BUFFER_LIMIT] + _EDGES + _RANDOM[:1000]:
        for word1 in _EDGES + _RANDOM[:20]:
            assert _srd_shift_today(c, word1) == _srd_shift_folded(c, word1), (c, word1)
    assert _srd_shift_folded(_BUFFER_OOB, M32) == (0x1FFFFE0, 0x1FFFFFF)  # OR term is 0 here


# The UInt32 constant divides, on 1..2048 and edge divisors up to 2^32 - 1; 0x8002A557 and
# 0xA9735A1D take the 33-bit magic with shift 64. gfx950 keeps today's magic divide
# (magic 2^33/d + 1, shift 33), exact only while n * (magic*d - 2^33) < 2^33.
_EDGE_DIVISORS = frozenset({(1 << k) + o for k in range(1, 32) for o in (-1, 1)} |
                           {m << k for m in (3, 5) for k in range(30)} |
                           {96, 160, 192, 320, 384, 768, 0x7FFFFFFF, 0x80000001, 0x8002A557,
                            0x9E3779B1, 0xA9735A1D, M32 - 4, M32})
_WIDE_DIVISORS = sorted(set(range(1, 2049)) | _EDGE_DIVISORS)
_INT_MAX = 0x7FFFFFFF


@_cached
def _divisors_and_numerators(top=M32):
    """(d, ns) for d <= top: k*d - 1, k*d, k*d + 1 near 0, 2^31 and 2^32 - 1, random values,
    and _EDGES plus more random values for an edge divisor."""
    rng = random.Random(32)
    out = []
    for d in _WIDE_DIVISORS:
        ns = {k * d + o for base in (0, 1 << 31, M32) for k in range(base // d - 1, base // d + 2)
              for o in (-1, 0, 1)}
        ns |= {rng.getrandbits(32) for _ in range(8)}
        if d in _EDGE_DIVISORS:
            ns |= set(_EDGES) | set(_RANDOM[:200])
        if d <= top:
            out.append((d, sorted(n for n in ns if 0 <= n <= M32)))
    return out


def _today_magic(d):
    return (1 << 33) // d + 1


def _divide_today(n, d):
    """scalarStaticDivideAndRemainder: q = (n * magic) >> 33 of the 64-bit product, r = n - q*d."""
    if d & (d - 1) == 0:
        return n >> (d.bit_length() - 1), n & (d - 1)
    q = (n * _today_magic(d)) >> 33
    return q, sub(n, mul(q, d))


def _ceil_today(n, d):
    """calculateWG: the divide, then s_cmp_gt_u32 r, 0 ; s_addc_u32 q, q, 0."""
    q, r = _divide_today(n, d)
    return add(q, int(r > 0))


def _ceil31_today(n, d):
    """scalarStaticCeilDivide: shift and carry for a power of two, else q + (q*d != n)."""
    if d & (d - 1) == 0:
        return _ceil_shift(n, d.bit_length() - 1)
    q = (n * _today_magic(d)) >> 33
    return add(q, int(mul(q, d) != n))


def _today_proven(n, d):
    """Today's magic is exact at n when n * (magic*d - 2^33) < 2^33, or d is a power of two."""
    return d & (d - 1) == 0 or n * (_today_magic(d) * d - (1 << 33)) < 1 << 33


def test_uint32_divides_exact_on_gfx1250():
    """UInt32 divide, remainder and ceil on gfx1250 equal exact math for every tested n and
    divisor up to 2^32 - 1; no precondition."""
    for d, ns in _divisors_and_numerators():
        for n in ns:
            assert div_u32_emitted(NEW, n, d) == divmod(n, d), (n, d)
            assert ceil_u32_emitted(NEW, n, d) == -(-n // d), (n, d)


def test_uint32_divides_on_gfx950_are_todays_sequence():
    """gfx950 keeps today's magic divide: its model for every n, exact math where it is proven."""
    proven = unproven = 0
    for d, ns in _divisors_and_numerators(_INT_MAX):
        for n in ns:
            qr, ceil = div_u32_emitted(OLD, n, d), ceil_u32_emitted(OLD, n, d)
            assert (qr, ceil) == (_divide_today(n, d), _ceil_today(n, d)), (n, d)
            if _today_proven(n, d):
                proven += 1
                assert (qr, ceil) == (divmod(n, d), -(-n // d)), (n, d)
            else:
                unproven += 1
    assert proven and unproven


def test_today_magic_divide_limit_d320():
    """Today's divide by 320 (magic 26843546, shift 33) is first wrong at n = 67,109,119 and stays
    so on gfx950: q 209716 for 209715, r 2^32 - 1 for 319, ceil 209717 for 209716. gfx1250 is exact."""
    d, n = 320, 67_109_119
    assert _today_magic(d) == 26_843_546 and divmod(n, d) == (209_715, 319)
    assert div_u32_emitted(OLD, n, d) == _divide_today(n, d) == (209_716, M32)
    assert ceil_u32_emitted(OLD, n, d) == _ceil_today(n, d) == 209_717
    assert div_u32_emitted(NEW, n, d) == (209_715, 319) and ceil_u32_emitted(NEW, n, d) == 209_716
    # The first: below it the remainder-319 numerators, where the error shows first, are right.
    assert all(_divide_today(m, d)[0] == m // d for m in range(319, n, d))
    assert div_u32_emitted(OLD, n - d, d) == divmod(n - d, d)


@pytest.mark.parametrize("isa", TARGETS)
def test_ceil_uint31_any_divisor(isa):
    """UInt31 ceil for any divisor: gfx1250 is exact while n + d - 1 < 2^32 (above, n + d - 1
    wraps); gfx950 is today's shift and carry or magic divide, exact where that is proven."""
    for d, ns in _divisors_and_numerators(_INT_MAX):
        for n in ns:
            got = ceil31_emitted(isa, n, d)
            if isa == NEW:
                assert got == (-(-n // d) if n + d - 1 <= M32 else add(n, d - 1) // d), (n, d)
            else:
                assert got == _ceil31_today(n, d), (n, d)
                if _today_proven(n, d):
                    assert got == -(-n // d), (n, d)


def test_ceil_uint31_counterexample_above_the_range():
    """UInt31 outside n <= 2^32 - d on gfx1250: d 96, n 2^32 - 95 wraps n + 95 to 0 and gives 0
    for 44739242; UInt32 gives 44739242. Same for d 7 (33-bit magic), n 2^32 - 6."""
    for d, n, ceil in ((96, (1 << 32) - 95, 44_739_242), (7, (1 << 32) - 6, 613_566_756)):
        assert -(-n // d) == ceil and add(n, d - 1) == 0
        assert ceil31_emitted(NEW, n, d) == 0 and ceil_u32_emitted(NEW, n, d) == ceil


@pytest.mark.parametrize("isa", TARGETS)
def test_uint32_quotient_in_place(isa):
    """Without the remainder q may be n on both targets."""
    for d in (1, 3, 7, 16, 96, 320, _INT_MAX):
        prog = _div_u32_prog(isa, d, False, "Q")
        for n in _EDGES:
            want = n // d if isa == NEW else _divide_today(n, d)[0]
            assert prog.run({"sQ": n})["sQ"] == want, (n, d)


def test_old_targets_take_divisors_below_2_31():
    """Today's divides take an int divisor: gfx950 refuses 2^31 and above, gfx1250 takes them."""
    for d in (1 << 31, 0x80000001, M32):
        _target(OLD)
        with pytest.raises(RuntimeError, match=r"below 2\^31"):
            scalarStaticDivideUInt32(S("Q"), S("R"), S("N"), d, ContinuousRegister(TMP, 2), True)
        with pytest.raises(RuntimeError, match=r"below 2\^31"):
            scalarStaticCeilDivideUInt32(S("Q"), S("N"), d, S("R"), ContinuousRegister(TMP, 2))
        assert div_u32_emitted(NEW, M32, d) == divmod(M32, d)


# KernelWriterAssembly.calculateWG: NumWorkGroups0/1 = ceil(SizesFree+0/1 / MacroTile0/1), with
# r and the tmp pair from the SGPR pool.
_WG = (("NumWorkGroups0", "SizesFree+0"), ("NumWorkGroups1", "SizesFree+1"))
_WG_R, _WG_TMP = 47, ContinuousRegister(TMP, 2)
_MACRO_TILES = [(16, 16), (32, 64), (256, 256), (1, 2), (96, 160), (192, 320), (48, 272),
                (384, 768), (3, 7)]
_OLD_ISAS = [(9, 0, 10), (9, 4, 2), (9, 5, 0), (11, 0, 0), (12, 0, 0), (12, 0, 1)]


def _wg_today(module, mts):
    """calculateWG before scalarStaticCeilDivideUInt32, verbatim."""
    for (q, n), mt in zip(_WG, mts):
        module.add(scalarStaticDivideAndRemainder(qReg=q, rReg=_WG_R, dReg=n, divisor=mt,
                                                  tmpSgprRes=_WG_TMP, doRemainder=1))
        module.add(SCmpGtU32(src0=sgpr(_WG_R), src1=0, comment="Check if remainder > 0"))
        module.add(SAddCU32(dst=sgpr(q), src0=sgpr(q), src1=0, comment="Increment if remainder > 0"))


def _wg_now(module, mts, attach=Module.appendModule):
    """calculateWG with scalarStaticCeilDivideUInt32, added with appendModule as it does."""
    for (q, n), mt in zip(_WG, mts):
        attach(module, scalarStaticCeilDivideUInt32(qReg=sgpr(q), nReg=sgpr(n), divisor=mt,
                                                    rReg=sgpr(_WG_R), tmpSgprRes=_WG_TMP))


@pytest.mark.parametrize("isa", _OLD_ISAS)
def test_calculate_wg_text_unchanged_on_old_targets(isa):
    """Targets without StinkyTofu: the workgroup counts print as calculateWG printed them, with
    the same items directly in the calculateWG module."""
    _target(isa)
    for mts in _MACRO_TILES:
        today, now = Module("Calculate Workgroup"), Module("Calculate Workgroup")
        _wg_today(today, mts)
        _wg_now(now, mts)
        assert str(now) == str(today), mts
        assert [type(i).__name__ for i in now.items()] == [type(i).__name__ for i in today.items()]


def _after_kernel_pass(isa, names, fill, name="site"):
    """fill(module) after RegSets for the named SGPRs, as text after the kernel pass that
    places s_delay_alu (per module, from the direct items)."""
    _target(isa)
    site = Module(name)
    for i, reg in enumerate(names):
        site.add(RegSet("s", "sgpr" + reg, 10 + 2 * i))
    fill(site)
    body = Module("body")
    body.add(site)
    kb = KernelBody("k")
    kb.setGprs(totalVgprs=64, totalAgprs=0, totalSgprs=64)
    kb.addBody(body)
    opt = rocIsaPassOption()
    opt.insertDelayAlu = True
    opt.getCycles = False
    rocIsaPass(kb, opt)
    return str(body)


def _wg_after_kernel_pass(isa, build):
    """calculateWG between an SALU write of r and an SALU read of the counts."""
    def fill(wg):
        wg.add(SMovB32(dst=sgpr(_WG_R), src=5))
        build(wg, (96, 160))
        wg.add(SMulI32(dst=sgpr(_WG_R), src0=sgpr("NumWorkGroups0"), src1=sgpr("NumWorkGroups1")))
    return _after_kernel_pass(isa, ("NumWorkGroups0", "NumWorkGroups1", "SizesFree"), fill,
                              "Calculate Workgroup")


@pytest.mark.parametrize("isa", [(9, 5, 0), (11, 0, 0), (12, 0, 0)])
def test_calculate_wg_delay_alu_unchanged(isa):
    """appendModule keeps calculateWG's nesting, so s_delay_alu lands where it did; adding the
    ceil as one module would move it on targets with s_delay_alu (gfx11, gfx120x)."""
    today = _wg_after_kernel_pass(isa, _wg_today)
    assert _wg_after_kernel_pass(isa, _wg_now) == today
    nested = _wg_after_kernel_pass(isa, functools.partial(_wg_now, attach=Module.add))
    has_delay = bool(_target(isa).getAsmCaps().get("s_delay_alu", 0))
    assert ("s_delay_alu" in today) == has_delay
    assert (nested != today) == has_delay


def test_calculate_wg_counts_on_gfx1250():
    """gfx1250: the workgroup counts are ceil(size / MT) for every tested u32 size."""
    _target(NEW)
    for mts in ((96, 160), (16, 7), (256, 320), (1, 3)):
        wg = Module("Calculate Workgroup")
        _wg_now(wg, mts)
        prog = Program(wg)
        for s0, s1 in zip(_U32, reversed(_U32)):
            out = prog.run({"s[sgprSizesFree+0]": s0, "s[sgprSizesFree+1]": s1})
            assert (out["sNumWorkGroups0"], out["sNumWorkGroups1"]) == (
                -(-s0 // mts[0]), -(-s1 // mts[1])), (s0, s1, mts)


def _item_types(module):
    """The types of the direct items and of the flattened items."""
    return ([type(i).__name__ for i in module.items()],
            [type(i).__name__ for i in module.flatitems()])


# A2, A2b sites: KernelWriterAssembly.calculateLoopNumIterOffsetGsu (start) and
# calculateLoopNumIterGsu with its twin GSUOn.calculateLoopNumIterGsu (count), called on a
# writer with what they use. *_today are the emitters before the switch, verbatim.
class _GsuWriter:
    gsuMaskHex = KernelWriterAssembly.gsuMaskHex
    calculateLoopNumIterGsu = KernelWriterAssembly.calculateLoopNumIterGsu
    calculateLoopNumIterOffsetGsu = KernelWriterAssembly.calculateLoopNumIterOffsetGsu

    def __init__(self):
        self.vgprPool = RegisterPool(0, RegisterType.Vgpr, defaultPreventOverflow=False,
                                     printRP=False)


def _gsu_kernel(isa):
    return {"WavefrontSize": 64 if isa[0] == 9 else 32, "ProblemType": {"UseScaleAlphaVec": 0}}


def _count_gsu_today(self, kernel, destName, tmpSgprRes: ContinuousRegister):
    module = Module("calculateLoopNumIterGsu")

    loopCounter = sgpr(destName)
    quotient = destName
    remainder = "GSUSumIdx+1" # numIterPerWgRemainder
    dividend = destName

    tmpVgpr = self.vgprPool.checkOut(2, tag="calculateLoopNumIterGsu_tmpVgpr")
    tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
    module.add(SAndB32(dst=sgpr(remainder), src0=sgpr("GSU"), src1=self.gsuMaskHex(kernel), comment="Restore GSU"))
    module.add(scalarUInt32DivideAndRemainder(quotient, dividend, remainder, remainder, tmpVgprRes, wavewidth=kernel["WavefrontSize"]))
    self.vgprPool.checkIn(tmpVgpr)

    # if gsuSumIdx < numIterPerWgRemainder
    module.add(SAddU32(dst=sgpr(tmpSgprRes.idx), src0=1, src1=loopCounter, comment="tmp<-numIterMyWg+1"))
    module.add(SCmpLtU32(src0=sgpr("GSUSumIdx"), src1=sgpr("GSUSumIdx+1"), comment="gsuSumIdx < numIterPerWgRemainder"))
    module.add(SCMovB32(dst=loopCounter, src=sgpr(tmpSgprRes.idx), comment="numIterMyWg++ if needed"))

    return module


def _start_gsu_today(self, kernel, destName, tmpSgprRes: ContinuousRegister):
    module = Module("calculateLoopNumIterOffsetGsu")

    loopCounter = sgpr(destName)
    quotient = destName
    remainder = "GSUSumIdx+1" # numIterPerWgRemainder
    dividend = destName

    tmpVgpr = self.vgprPool.checkOut(2, tag="calculateLoopNumIterOffsetGsu_tmpVgpr")
    tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
    module.add(SAndB32(dst=sgpr(remainder), src0=sgpr("GSU"), src1=self.gsuMaskHex(kernel), comment="Restore GSU"))
    module.add(scalarUInt32DivideAndRemainder(quotient, dividend, remainder, remainder, tmpVgprRes, wavewidth=kernel["WavefrontSize"]))
    self.vgprPool.checkIn(tmpVgpr)

    # calculate offset number of loop iterations for each wg
    stmp = tmpSgprRes.idx
    module.add(SMulI32(dst=sgpr(stmp+1), src0=loopCounter, src1=sgpr("GSUSumIdx"), comment="quotient*GSUSumIdx"))
    module.add(SAddU32(dst=sgpr(stmp+0), src0=1, src1=loopCounter, comment="quotient+1"))
    module.add(SAddU32(dst=sgpr(stmp+1), src0=sgpr(stmp+1), src1=sgpr("GSUSumIdx+1"), comment="quotient*GSUSumIdx+remainder"))
    module.add(SMulI32(dst=sgpr(stmp+0), src0=sgpr(stmp+0), src1=sgpr("GSUSumIdx"), comment="(quotient+1)*GSUSumIdx"))
    # if gsuSumIdx < numIterPerWgRemainder
    module.add(SCmpLtU32(src0=sgpr("GSUSumIdx"), src1=sgpr("GSUSumIdx+1"), comment="gsuSumIdx < numIterPerWgRemainder"))
    module.add(SCSelectB32(dst=sgpr(stmp+0), src0=sgpr(stmp+0), src1=sgpr(stmp+1), comment="(quotient+1)*GSUSumIdx if needed"))

    return module


def _count_gsu_on_today(self, writer, kernel, destName, tmpSgprRes: ContinuousRegister):
    module = Module("calculateLoopNumIterGsu")

    loopCounter = sgpr(destName)
    quotient = destName
    remainder = "GSUSumIdx+1" # numIterPerWgRemainder
    dividend = destName

    tmpVgpr = writer.vgprPool.checkOut(2, tag="GSUOn_calculateLoopNumIter_tmpVgpr")
    tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
    module.add(scalarUInt32DivideAndRemainder(quotient, dividend, "GSU", remainder, tmpVgprRes, wavewidth=kernel["WavefrontSize"]))
    writer.vgprPool.checkIn(tmpVgpr)

    # if gsuSumIdx < numIterPerWgRemainder
    module.add(SAddU32(dst=sgpr(tmpSgprRes.idx), src0=1, \
        src1=loopCounter, comment="tmp<-numIterMyWg+" ))
    module.add(SCmpLtU32(src0=sgpr("GSUSumIdx"), src1=sgpr("GSUSumIdx+1"), \
        comment="gsuSumIdx < numIterPerWgRemainder" ))
    module.add(SCMovB32(dst=loopCounter, src=sgpr(tmpSgprRes.idx), comment="numIterMyWg++ if needed"))

    return module


def _count_gsu_on(writer, *args):
    from tensilelite.Components.GSU import GSUOn  # not at the top: Components import in a cycle
    return GSUOn().calculateLoopNumIterGsu(writer, *args)


_GSU_SITES = {  # name: (now, today, items before the split), called as (writer, kernel, dest, tmp)
    "start": (_GsuWriter.calculateLoopNumIterOffsetGsu, _start_gsu_today, 2),
    "count": (_GsuWriter.calculateLoopNumIterGsu, _count_gsu_today, 2),
    "count GSUOn": (_count_gsu_on, lambda w, *a: _count_gsu_on_today(None, w, *a), 1),
}
# The loop counter by name (graIncrements, calculateLoopNumIter, computeLoadSrd) and as a
# scratch SGPR after the tmp pair (TensorDataMover's GSU iteration offset).
_GSU_DESTS = [("LoopCounterL", ContinuousRegister(TMP, 3)), (TMP + 2, ContinuousRegister(TMP, 2))]


@pytest.mark.parametrize("site", sorted(_GSU_SITES))
@pytest.mark.parametrize("isa", _OLD_ISAS)
def test_gsu_split_sites_text_unchanged_on_old_targets(isa, site):
    """Targets without StinkyTofu: the GSU start and count print as before, with the same items
    directly in the emitter's module."""
    _target(isa)
    now_fn, today_fn, _ = _GSU_SITES[site]
    for dest, tmp in _GSU_DESTS:
        now = now_fn(_GsuWriter(), _gsu_kernel(isa), dest, tmp)
        today = today_fn(_GsuWriter(), _gsu_kernel(isa), dest, tmp)
        assert str(now) == str(today), (site, dest)
        assert _item_types(now) == _item_types(today), (site, dest)


@pytest.mark.parametrize("site", sorted(_GSU_SITES))
@pytest.mark.parametrize("isa", [(9, 5, 0), (11, 0, 0), (12, 0, 0)])
def test_gsu_split_sites_delay_alu_unchanged(isa, site):
    """The GSU sites between their inputs and an SALU read of the result keep s_delay_alu."""
    def fill(emit):
        def f(mod):
            mod.add(SMovB32(dst=sgpr("GSUSumIdx"), src=3))
            mod.add(emit(_GsuWriter(), _gsu_kernel(isa), "LoopCounterL", ContinuousRegister(TMP, 3)))
            mod.add(SMulI32(dst=sgpr(TMP + 2), src0=sgpr(TMP), src1=sgpr("LoopCounterL")))
        return f
    names = ("GSUSumIdx", "GSU", "LoopCounterL")
    now_fn, today_fn, _ = _GSU_SITES[site]
    assert _after_kernel_pass(isa, names, fill(now_fn)) == _after_kernel_pass(isa, names,
                                                                             fill(today_fn))


def _gsu_split_inputs():
    """(q, r, g) of the kernels' splits, numIter divmod GSU with g < GSU, and any u32 triples."""
    rng = random.Random(222)
    out = []
    for n in _EDGES + _RANDOM[:200]:
        for gsu in (1, 2, 3, 7, 16, 255, 4095, 0x3FFF):
            q, r = divmod(n, gsu)
            out += [(q, r, g) for g in {0, 1, r - 1, r, r + 1, gsu - 1} if 0 <= g < gsu]
    return out + [(rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32))
                  for _ in range(1000)]


def test_gsu_split_sites_on_gfx1250():
    """gfx1250: after the divide, start = q*g + min(g, r) in 3 instructions and count =
    q + (g < r) in 2, exact for every tested u32 q, r, g; q, r, g are left as they were. The
    loop count divides with udiv32, which leaves q in its second tmp SGPR."""
    _target(NEW)
    inputs = _gsu_split_inputs()
    for site, (now_fn, _, skip) in _GSU_SITES.items():
        for dest, tmp in _GSU_DESTS:
            if site == "count" and tmp.size < 3:
                continue  # the loop count takes 3 tmp SGPRs here
            module = now_fn(_GsuWriter(), _gsu_kernel(NEW), dest, tmp)
            tail = Module("after the divide")
            for item in module.items()[skip:]:
                tail.add(item)
            prog = Program(tail)
            assert len(prog) == (3 if site == "start" else 2), site
            q_key = "s%d" % (tmp.idx + 1) if site == "count" else "s%s" % dest
            for q, r, g in inputs:
                out = prog.run({q_key: q, "s[sgprGSUSumIdx+1]": r, "sGSUSumIdx": g})
                assert (out["s[sgprGSUSumIdx+1]"], out["sGSUSumIdx"]) == (r, g)
                if site == "start":
                    assert (out["s%d" % tmp.idx], out[q_key]) == ((q * g + min(g, r)) & M32, q)
                else:
                    assert out["s%s" % dest] == (q + (g < r)) & M32, (site, q, r, g)


# A7 sites: the TDM descriptor's LDS address in KernelWriterAssembly.tdmWaveLdsAddr (A, B, MX
# scales and metadata of wave-separated descriptors) and in initTDMDescriptor.
class _TdmWriter:
    """tdmWaveLdsAddr's writer; logs the scratch it checks out."""
    tdmWaveLdsAddr = KernelWriterAssembly.tdmWaveLdsAddr

    def __init__(self):
        self.checkouts = []

    @contextmanager
    def allocTmpSgpr(self, num, alignment=None, tag=None):
        self.checkouts.append((num, alignment, tag))
        yield ContinuousRegister(TMP + 4, num)


def _tdm_wave_lds_addr_today(self, kernel, tc: str, numComp: int, pieceBytes: int, ldsConstOffset: int,
                             ldsBlockSizePerPad: int, ldsPadSize: int, offsetIdx: int, tmpIdx: int) -> Module:
    """Turn the TDM component id in SGPR `offsetIdx` into the LDS address of its piece."""
    mod = Module(f"TDM LDS address {tc}")
    dataBytes = pieceBytes
    _segOffAB = kernel["LDSSegInterleaveOffsets"] if kernel.get("LDSSegmentInterleave") in (1, 2) else {}
    # Active tensor only gets the component wave jump; the baseline tensor (aBaseline/bBaseline) is untouched.
    _segAB = bool(kernel.get("LDSSegmentInterleave") in (1, 2)) and (
        (tc == "A" and not _segOffAB.get("aBaseline", False)) or
        (tc == "B" and not _segOffAB.get("bBaseline", False)))
    _segPortSplit = _segAB and ((tc == "A" and _segOffAB.get("portSplitA", False)) or
                                (tc == "B" and _segOffAB.get("portSplitB", False)))
    # componentSplit: the wave base carries the component segment jump (wId * writeStrideBytes);
    # the per-vIdx split stays within the segment.
    _segComponentSplit = _segAB and _segOffAB.get("componentSplit", False) and _segOffAB.get("activeTC") == tc
    # Per operand: a split tensor gets the component displacement from its region walk, an
    # unsplit one needs it on the wave base -- and the reads look for it there either way.
    _segWaveJump = ((_segAB and _tdm_split.split_of(kernel, tc)[0] <= 1)
                    or _segPortSplit or _segComponentSplit)
    _segFootprint = _segWaveJump and kernel["LDSSegInterleaveOffsets"].get("footprintPacked", False)
    if _segWaveJump:
        dataBytes = kernel["LDSSegInterleaveOffsets"]["writeStrideBytes"]
    if mxSegmentSplit(kernel, tc):
        dataBytes = kernel["LDSSegInterleaveOffsets"]["mxsaStrideBytes"]
    # The interleaved layout has NumWaves // 2 components, so a tensor moved in more
    # pieces packs consecutive pieces into each component.
    piecesPerComp, pieceStride = 1, 0
    if _segFootprint:
      # `writeStrideBytes` steps between LDS COMPONENTS, so only a component index may scale it.
      piecesPerComp, pieceStride = seg_component_fold(
          numComp, kernel["NumWaves"] // 2, pieceBytes,
          kernel["LDSSegInterleaveOffsets"]["writeStrideBytes"])
      # The component jump is post-pad, so the within-component step must be too.
      if pieceStride and ldsBlockSizePerPad != 0 and ldsPadSize != 0:
        pieceStride += pieceStride // ldsBlockSizePerPad * ldsPadSize
    if piecesPerComp > 1:
      assert piecesPerComp & (piecesPerComp - 1) == 0, \
          "pieces per LDS component must be a power of two, got %d" % piecesPerComp
      mod.add(SAndB32(dst=sgpr(tmpIdx), src0=sgpr(offsetIdx), src1=piecesPerComp - 1,
                      comment="piece within its component"))
      mod.add(SMulI32(sgpr(tmpIdx), sgpr(tmpIdx), pieceStride, "pieceOffset = piece * padded piece bytes"))
      mod.add(SLShiftRightB32(sgpr(offsetIdx), int(log2(piecesPerComp)), sgpr(offsetIdx), "wId = component of the piece"))
    mod.add(SMulI32(sgpr(offsetIdx), sgpr(offsetIdx), dataBytes, f"woffset = wId * (mt // numComp * du * bpe // dim1Divisor)"))
    if piecesPerComp > 1:
      mod.add(SAddU32(sgpr(offsetIdx), sgpr(offsetIdx), sgpr(tmpIdx), "woffset += pieceOffset"))
    # footprintPacked: writeStrideBytes is the post-pad footprint fA+fB; A/B tiles are packed
    # exactly, so the component jump must NOT be re-padded (tile-internal pad is set below).
    if ldsBlockSizePerPad != 0 and ldsPadSize != 0 and not _segFootprint and not mxSegmentSplit(kernel, tc):
      if ldsBlockSizePerPad & (ldsBlockSizePerPad - 1) == 0:
        mod.add(SLShiftRightB32(sgpr(tmpIdx), int(log2(ldsBlockSizePerPad)), sgpr(offsetIdx), \
              f"numPadBlocks = woffset >> log2({ldsBlockSizePerPad=})"))
      else:
        # Padding intervals can be non-powers of two (e.g. six rows).
        with self.allocTmpSgpr(2, tag="tdmPaddingDivide") as divideTmp:
          mod.add(scalarStaticDivideAndRemainder(
              tmpIdx, -1, offsetIdx, ldsBlockSizePerPad, divideTmp, 0))
      mod.add(SMulI32(sgpr(tmpIdx), sgpr(tmpIdx), ldsPadSize, \
              f"padBytes = numPadBlocks * ({ldsPadSize=})"))
      mod.add(SAddU32(sgpr(offsetIdx), sgpr(offsetIdx), sgpr(tmpIdx), \
              "woffset += padBytes"))
    if kernel.get("LDSSegmentInterleave") in (1, 2) and _segOffAB.get("ldsBase" + tc) is not None:
        # A/B interleaved-or-shared base (e.g. ldsBaseB for [2,2]/[4,1], ldsBaseA for [1,4]),
        # or relocated MX scale base.
        ldsConstOffset = _segOffAB["ldsBase" + tc]
    mod.add(SAddU32(sgpr(offsetIdx), sgpr(offsetIdx), ldsConstOffset, "ldsOffset = woffset + ldsConstOffset"))
    return mod


_PLAIN = {"LDSSegmentInterleave": 0, "NumWaves": 4}
_SEG = {"LDSSegmentInterleave": 1, "NumWaves": 4,
        "LDSSegInterleaveOffsets": {"writeStrideBytes": 66048, "ldsBaseB": 4352}}
_SEG_PIECES = {"LDSSegmentInterleave": 1, "NumWaves": 4,
               "LDSSegInterleaveOffsets": {"writeStrideBytes": 8704, "footprintPacked": True,
                                           "ldsBaseA": 1024}}
_SEG_MXS = {"LDSSegmentInterleave": 1, "NumWaves": 4,
            "LDSSegInterleaveOffsets": {"mxsSplitA": True, "mxsaStrideBytes": 4096,
                                        "ldsBaseMXSA": 99328}}
_TDM_LDS_CASES = [  # (kernel, tc, numComp, pieceBytes, ldsConstOffset, padBlock, padSize)
    # (S, B, P, c) of generated gfx1250 kernels
    (_PLAIN, "A", 2, 2048, 0, 256, 16), (_PLAIN, "B", 2, 2048, 2176, 256, 32),
    (_PLAIN, "A", 2, 32768, 4352, 1024, 16), (_PLAIN, "B", 2, 12288, 6144, 512, 24),
    (_PLAIN, "A", 2, 1280, 0, 256, 8), (_PLAIN, "B", 2, 3072, 43520, 256, 16),
    (_PLAIN, "MXSA", 2, 384, 5312, 128, 16), (_PLAIN, "A", 2, 1024, 2176, 0, 0),
    (_PLAIN, "B", 2, 132096, 66048, 0, 0), (_PLAIN, "A", 4, 256, 576, 256, 64),
    # pad blocks that are not powers of two, a 0 block or pad, a replicated tile (0 bytes)
    (_PLAIN, "A", 2, 24576, 8448, 1536, 16), (_PLAIN, "B", 2, 1024, 0, 1536, 16),
    (_PLAIN, "A", 2, 1000, 7, 7, 16), (_PLAIN, "A", 2, 2048, 0, 96, 8),
    (_PLAIN, "A", 2, 2048, 0, 0, 16), (_PLAIN, "A", 2, 2048, 0, 256, 0),
    (_PLAIN, "A", 2, 0, 128, 256, 16),
    # LDSSegmentInterleave: component jump and base; footprint pieces (no pad); split MX scales
    (_SEG, "B", 2, 4096, 0, 256, 16), (_SEG_PIECES, "A", 4, 4096, 0, 256, 16),
    (_SEG_MXS, "MXSA", 2, 512, 99328, 256, 16),
    # mode 2 takes the same layout
    (dict(_SEG, LDSSegmentInterleave=2), "B", 2, 4096, 0, 256, 16),
    (dict(_SEG_PIECES, LDSSegmentInterleave=2), "A", 4, 4096, 0, 256, 16),
    (dict(_SEG_MXS, LDSSegmentInterleave=2), "MXSA", 2, 512, 99328, 256, 16),
]
_LDS_W, _LDS_T = 50, 51  # offsetIdx (component id in, address out), tmpIdx


def _tdm_lds_addr(writer, case, emit=None):
    return (emit or type(writer).tdmWaveLdsAddr)(writer, *case, _LDS_W, _LDS_T)


@pytest.mark.parametrize("isa", _OLD_ISAS)
def test_tdm_wave_lds_addr_text_unchanged_on_old_targets(isa):
    """Targets without StinkyTofu: tdmWaveLdsAddr prints as before, with the same direct items
    and the same scratch checked out."""
    _target(isa)
    for case in _TDM_LDS_CASES:
        today_w, now_w = _TdmWriter(), _TdmWriter()
        today = _tdm_lds_addr(today_w, case, _tdm_wave_lds_addr_today)
        now = _tdm_lds_addr(now_w, case)
        assert str(now) == str(today), case[1:]
        assert _item_types(now) == _item_types(today), case[1:]
        assert now_w.checkouts == today_w.checkouts, case[1:]


@pytest.mark.parametrize("isa", [(9, 5, 0), (11, 0, 0), (12, 0, 0)])
def test_tdm_wave_lds_addr_delay_alu_unchanged(isa):
    """tdmWaveLdsAddr between a write of the component id and a read of the address keeps
    s_delay_alu."""
    for case in _TDM_LDS_CASES:
        def fill(emit):
            def f(mod):
                mod.add(SMovB32(dst=sgpr(_LDS_W), src=1))
                mod.add(_tdm_lds_addr(_TdmWriter(), case, emit))
                mod.add(SMovB32(dst=sgpr(_LDS_T), src=sgpr(_LDS_W)))
            return f
        assert _after_kernel_pass(isa, (), fill(None)) == _after_kernel_pass(
            isa, (), fill(_tdm_wave_lds_addr_today)), case[1:]


def test_tdm_wave_lds_addr_on_gfx1250():
    """gfx1250: tdmWaveLdsAddr gives today's address for every component (below 2^23 bytes, where
    today's divide is exact) and the padded offset's math; a stride that is a multiple of the
    pad block takes one multiply, plus one add for a base."""
    for case in _TDM_LDS_CASES:
        kernel, tc, numComp, pieceBytes, c, b, p = case
        _target(NEW)
        new = Program(_tdm_lds_addr(_TdmWriter(), case))
        _target(OLD)
        old = Program(_tdm_lds_addr(_TdmWriter(), case, _tdm_wave_lds_addr_today))
        plain = kernel is _PLAIN
        if plain and (not (b and p) or pieceBytes % b == 0):
            assert len(new) == 1 + (c != 0), case[1:]
        for w in sorted(set(range(64)) | {((1 << 23) - 1) // max(pieceBytes, 1)}):
            got = new.run({"s%d" % _LDS_W: w})["s%d" % _LDS_W]
            assert got == old.run({"s%d" % _LDS_W: w})["s%d" % _LDS_W], (case[1:], w)
            if plain:
                o = w * pieceBytes
                assert got == o + (o // b * p if b and p else 0) + c, (case[1:], w)


def _descriptor_lds_offset_today(self, mod, waveSepMetadata, dataBytes, ldsBlockSizePerPad,
                                 ldsPadSize, ldsConstOffset, waveOffsetSgprIdx, tmpPadSgprIdx):
    """initTDMDescriptor's LDS offset before the switch, verbatim (after _emitTdmCompId)."""
    if waveSepMetadata:
      mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), dataBytes, f"woffset = wCompId * (mt // numComp * du * bpe // dim1Divisor)"))
    else:
      mod.add(SMulI32(sgpr(waveOffsetSgprIdx), sgpr("WaveIdx"), dataBytes, f"woffset = WaveIdx * (mt // numWaves * du * bpe // dim1Divisor)"))
    if ldsBlockSizePerPad != 0 and ldsPadSize != 0:
      if ldsBlockSizePerPad & (ldsBlockSizePerPad - 1) == 0:
        mod.add(SLShiftRightB32(sgpr(tmpPadSgprIdx), int(log2(ldsBlockSizePerPad)), sgpr(waveOffsetSgprIdx), \
              f"numPadBlocks = woffset >> log2({ldsBlockSizePerPad=})"))
      else:
        # Padding intervals can be non-powers of two (e.g. six rows).
        with self.allocTmpSgpr(2, tag="tdmPaddingDivide") as divideTmp:
          mod.add(scalarStaticDivideAndRemainder(
              tmpPadSgprIdx, -1, waveOffsetSgprIdx, ldsBlockSizePerPad, divideTmp, 0))
      mod.add(SMulI32(sgpr(tmpPadSgprIdx), sgpr(tmpPadSgprIdx), ldsPadSize, \
              f"padBytes = numPadBlocks * ({ldsPadSize=})"))
      mod.add(SAddU32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), sgpr(tmpPadSgprIdx), \
              "woffset += padBytes"))
    mod.add(SAddU32(sgpr(waveOffsetSgprIdx), sgpr(waveOffsetSgprIdx), ldsConstOffset, "ldsOffset = woffset + ldsConstOffset"))


def _descriptor_lds_offset_now(self, mod, waveSepMetadata, dataBytes, ldsBlockSizePerPad,
                               ldsPadSize, ldsConstOffset, waveOffsetSgprIdx, tmpPadSgprIdx):
    """initTDMDescriptor's call, as written there."""
    if waveSepMetadata:
      waveId, woffsetComment = sgpr(waveOffsetSgprIdx), "woffset = wCompId * (mt // numComp * du * bpe // dim1Divisor)"
    else:
      waveId, woffsetComment = sgpr("WaveIdx"), "woffset = WaveIdx * (mt // numWaves * du * bpe // dim1Divisor)"
    # Padding intervals can be non-powers of two (e.g. six rows).
    with _tdmPadDivideTmp(self, ldsBlockSizePerPad, ldsPadSize) as divideTmp:
      mod.appendModule(scalarStaticPaddedOffset(sgpr(waveOffsetSgprIdx), waveId, dataBytes, ldsBlockSizePerPad, ldsPadSize,
                                                ldsConstOffset, sgpr(tmpPadSgprIdx), woffsetComment, divideTmp))


# (S, B, P, c) of initTDMDescriptor in generated gfx1250 kernels, then other pad blocks.
_DESCRIPTOR_CASES = [(1024, 256, 16, 0), (1024, 256, 16, 1152), (16384, 1024, 16, 16640),
                     (4096, 1024, 16, 0), (1024, 0, 0, 1024), (2048, 0, 0, 0),
                     (24576, 1536, 16, 0), (1024, 1536, 16, 2176), (1000, 7, 16, 0), (2048, 0, 16, 64)]


@pytest.mark.parametrize("isa", _OLD_ISAS)
def test_descriptor_lds_offset_text_unchanged_on_old_targets(isa):
    """Targets without StinkyTofu: initTDMDescriptor's LDS offset (the call as written there)
    prints as before, with the same direct items and scratch."""
    _target(isa)
    for waveSep in (False, True):
        for case in _DESCRIPTOR_CASES:
            today_w, now_w = _TdmWriter(), _TdmWriter()
            today, now = Module("Init TDM Descriptor A"), Module("Init TDM Descriptor A")
            _descriptor_lds_offset_today(today_w, today, waveSep, *case, _LDS_W, _LDS_T)
            _descriptor_lds_offset_now(now_w, now, waveSep, *case, _LDS_W, _LDS_T)
            assert str(now) == str(today), (waveSep, case)
            assert _item_types(now) == _item_types(today), (waveSep, case)
            assert now_w.checkouts == today_w.checkouts, (waveSep, case)


_TDM_SINGLE_WAVE = Path(__file__).resolve().parents[1] / "common/gemm/gfx12/tdm_single_wave_gfx1250.yaml"


def test_descriptor_lds_offset_in_a_gfx1250_kernel():
    """initTDMDescriptor in an emitted gfx1250 kernel (one wave, A and B padded): each LDS offset
    is WaveIdx times the padded stride, plus the base when it is not 0."""
    from config_harness import derive_states, emit_kernels_from_config

    state = derive_states(_TDM_SINGLE_WAVE, arch="gfx1250", limit_solutions=1)[0]
    (_, source, err), = emit_kernels_from_config(_TDM_SINGLE_WAVE, limit=1, arch="gfx1250",
                                                 canonical=False)
    assert err == 0 and state["NumWaves"] == 1
    lines = [line.split("//")[0].replace(",", " ").split() for line in source.splitlines()]
    found = []
    for i, line in enumerate(source.splitlines()):
        ops = lines[i]
        if "// w * padded stride" in line and ops[2] == "s[sgprWaveIdx]":
            dst, c = ops[1], 0
            nxt = next(o for o in lines[i + 1:] if len(o) > 1 and o[1] == dst)
            if nxt[0] == "s_add_u32" and nxt[2] == dst:
                c = int(nxt[3], 0)
            found.append((int(ops[3], 0), c))
    expect = []
    for tc, mt in (("A", state["MacroTile0"]), ("B", state["MacroTile1"])):
        bpe = state["ProblemType"]["DataType%s" % tc].numBytes()
        s, b, p = int(mt * state["DepthU"] * bpe), state["LdsBlockSizePerPad%s" % tc], int(
            state["LdsPad%s" % tc] * bpe)
        assert b and p and s % b == 0, (tc, s, b, p)
        expect.append((s + s // b * p, state["LdsOffset%s" % tc]))
    assert sorted(found) == sorted(expect)


# scalarStaticIsEdgeTileUInt32: SCC = workgroup wg holds an edge tile of M or N, which may be any
# u32. Older targets print KernelWriterAssembly.checkIsEdge's remainder test, whose last compare
# (remCompare) comes from KernelWriterAssembly.getSCMPKInstruction.
_ZERO = 5  # the SGPR getSCMPKInstruction checks out for its 0 where s_cmpk is missing


class _SgprPool:
    """getSCMPKInstruction's SGPR pool: every check-out is _ZERO; the calls are logged."""

    def __init__(self):
        self.log = []

    def checkOut(self, n, tag="", preventOverflow=True):
        self.log.append(("out", n, tag, preventOverflow))
        return _ZERO

    def checkIn(self, idx):
        self.log.append(("in", idx))


class _Writer:
    """The part of a KernelWriterAssembly getSCMPKInstruction reads, for the current kernel ISA."""

    getSCMPKInstruction = KernelWriterAssembly.getSCMPKInstruction

    def __init__(self):
        self.states = types.SimpleNamespace(asmCaps=rocIsa.getInstance().getAsmCaps())
        self.sgprPool = _SgprPool()


@_cached
def _edge32_prog(isa, mt):
    _target(isa)
    remCompare = _Writer().getSCMPKInstruction("GTU32", TMP, 0, comment="rem > 0")
    return Program(scalarStaticIsEdgeTileUInt32(ContinuousRegister(TMP, 4), S("WG"), S("NWG"), S("Size"),
                                                mt, "wg0 >= nwg0-1 ?", remCompare))


def edge32_emitted(isa, wg, size, mt, nwg=None):
    """(SCC, registers); nwg defaults to ceil(size / mt)."""
    nwg = -(-size // mt) if nwg is None else nwg
    out = _edge32_prog(isa, mt).run({"sWG": wg, "sNWG": nwg & M32, "sSize": size})
    return out["scc"] == 1, out


def _edge32_today(wg, nwg, size, mt):
    """checkIsEdge today: rem = size % mt (today's divide), rem if wg >= nwg-1 else 0, rem > 0."""
    rem = _divide_today(size, mt)[1]
    return (rem if wg >= add(M32, nwg) else 0) > 0


_EDGE32_MTS = (1, 16, 96, 128, 256, 320, 3, 7, 48, 272)


def _edge32_inputs(mt, seed):
    """(size, nwg, wgs): 0, 1, MT-1, MT, MT+1, k*MT-1, k*MT, k*MT+1 near 0, 2^31 and 2^32 - 1,
    2^31 +- 1, 2^32 - MT, 2^32 - 1 and random sizes; wg in {0, 1, 2, nwg/2, nwg-2, nwg-1} and
    random below nwg."""
    rng = random.Random(seed * 1009 + mt)
    sizes = {0, 1, mt - 1, mt, mt + 1, _INT_MAX, 1 << 31, (1 << 31) + 1, (1 << 32) - mt, M32}
    for top in (2, 3, (1 << 31) // mt, M32 // mt):
        sizes |= {k * mt + o for k in (top - 1, top, top + 1) for o in (-1, 0, 1)}
    sizes |= {rng.getrandbits(32) for _ in range(40)}
    for size in sorted(s for s in sizes if 0 <= s <= M32):
        nwg = -(-size // mt)
        wgs = {0, 1, 2, nwg // 2, nwg - 2, nwg - 1} | {rng.randrange(nwg) for _ in range(3) if nwg}
        yield size, nwg, sorted(wg for wg in wgs if 0 <= wg < nwg)


def test_edge_tile_uint32_sequences():
    """gfx1250: 2^k is s_lshr_b32 + s_cmp_ge_u32 (1 is one compare), other MT s_mul_i32,
    s_sub_u32, s_cmp_lt_u32; gfx950 prints checkIsEdge's remainder test."""
    cmp = ["s_cmpk_gt_u32"] if has_scmpk() else ["s_mov_b32", "s_cmp_gt_u32"]
    tail = ["s_add_u32", "s_cmp_ge_u32", "s_cselect_b32"] + cmp
    magic = ["s_mul_hi_u32", "s_mul_i32", "s_lshr_b64", "s_mov_b32", "s_mul_i32", "s_sub_u32"]
    expect = {16: (["s_lshr_b32", "s_cmp_ge_u32"], ["s_and_b32"] + tail),
              1: (["s_cmp_ge_u32"], ["s_and_b32"] + tail),
              96: (["s_mul_i32", "s_sub_u32", "s_cmp_lt_u32"], magic + tail),
              320: (["s_mul_i32", "s_sub_u32", "s_cmp_lt_u32"], magic + tail)}
    for mt, (new, old) in expect.items():
        assert _edge32_prog(NEW, mt).opcodes() == new, mt
        assert _edge32_prog(OLD, mt).opcodes() == old, mt


def test_edge_tile_uint32_exact_on_gfx1250():
    """gfx1250 equals (wg+1)*MT > size for every tested u32 size and wg < nwg; a power of two
    for any wg, past the grid and at 2^32 - 1 too."""
    for mt in _EDGE32_MTS + (0x7FFFFFFF, 0x80000001, M32 - 4, 1 << 31):
        pow2 = mt & (mt - 1) == 0
        for size, nwg, wgs in _edge32_inputs(mt, 1):
            for wg in wgs + ([nwg, nwg + 1, M32] if pow2 else []):
                if wg > M32:
                    continue
                edge, out = edge32_emitted(NEW, wg, size, mt)
                assert edge == ((wg + 1) * mt > size), (wg, size, mt)
                assert (out["sWG"], out["sSize"]) == (wg, size)


def test_edge_tile_uint32_on_gfx950_is_todays_test():
    """gfx950 is checkIsEdge's test: its model for every input and, given ceil(size / MT) as nwg,
    exact for every u32 size. Today's magic remainder is wrong above its limit, but only rem != 0
    is read and that stays right: a wrong quotient is one too high and turns 0 < r < MT into
    r - MT, never 0, and a multiple of MT below 2^32 takes no wrong quotient."""
    wrong_rem = 0
    for mt in _EDGE32_MTS:
        for size, nwg, wgs in _edge32_inputs(mt, 2):
            for wg in wgs:
                edge, out = edge32_emitted(OLD, wg, size, mt)
                assert edge == _edge32_today(wg, nwg, size, mt) == ((wg + 1) * mt > size), (wg, size, mt)
                if wg == nwg - 1 and out["s%u" % TMP] != size % mt:
                    wrong_rem += 1
                    assert out["s%u" % TMP] == _divide_today(size, mt)[1] != 0, (size, mt)
    assert wrong_rem


def test_edge_tile_on_gfx950_with_todays_workgroup_count():
    """Today's limit on gfx950 is the workgroup count: MT 320, M = 67,109,119 (the last tile has
    319 rows). calculateWG's count is 209,717 for 209,716, so workgroup 209,715 holds the last
    tile and gfx950 takes it as no edge. gfx1250 reads no count and takes it as an edge."""
    mt, size, last = 320, 67_109_119, 209_715
    nwg_today = ceil_u32_emitted(OLD, size, mt)
    assert nwg_today == 209_717 and -(-size // mt) == last + 1
    edge, out = edge32_emitted(OLD, last, size, mt, nwg_today)
    assert not edge and out["s%u" % TMP] == 0
    assert edge32_emitted(OLD, last, size, mt)[0]  # with the exact count it is one
    assert edge32_emitted(NEW, last, size, mt, nwg_today)[0]


def test_edge_tile_uint31_wraps_where_uint32_does_not():
    """M = 2^32 - 15, MT 16: workgroup 2^28 - 1 holds one row. UInt31's (wg+1)*MT wraps to 0 and
    says no edge on gfx1250; UInt32 says edge on both targets."""
    size, wg = M32 - 14, (1 << 28) - 1
    assert -(-size // 16) == wg + 1
    assert not edge_emitted(NEW, wg, size, 16)
    assert edge32_emitted(NEW, wg, size, 16)[0] and edge32_emitted(OLD, wg, size, 16)[0]
    assert not edge32_emitted(NEW, wg - 1, size, 16)[0]


@pytest.mark.parametrize("isa", TARGETS)
def test_edge_tile_uint32_generation_time_checks(isa):
    """macroTile 0, scratch that is too small or holds an operand; today's int limit on gfx950."""
    _target(isa)
    rc = _Writer().getSCMPKInstruction("GTU32", TMP, 0, comment="rem > 0")
    tmp1, tmp2, tmp4 = (ContinuousRegister(TMP, n) for n in (1, 2, 4))

    def edge(tmp, mt, wg="WG", nwg="NWG", size="Size"):
        return scalarStaticIsEdgeTileUInt32(tmp, S(wg), S(nwg), S(size), mt, "c", rc)

    with pytest.raises(TypeError):  # unsigned
        edge(tmp4, -16)
    for make in (lambda: edge(tmp4, 0), lambda: edge(tmp1, 16), lambda: edge(tmp2, 96),
                 lambda: edge(tmp4, 16, wg=TMP), lambda: edge(tmp4, 96, nwg=TMP + 3),
                 lambda: edge(tmp4, 16, size=TMP + 1)):
        with pytest.raises(RuntimeError):
            make()
            pytest.fail("accepted a bad call")
    assert edge(tmp2, 16) is not None and edge(tmp4, 96) is not None
    if isa == OLD:
        with pytest.raises(RuntimeError, match=r"below 2\^31"):
            edge(tmp4, 1 << 31)
    else:
        assert edge(tmp4, 1 << 31) is not None and edge(tmp4, M32) is not None


# KernelWriterAssembly.checkIsEdge: with a macro-tile divisor scalarStaticIsEdgeTileUInt32;
# AdaptiveGemm's vector-width divisor keeps today's remainder test on every target.
class _Labels:
    def __init__(self):
        self.n = 0

    def getUniqueNamePrefix(self, prefix):
        self.n += 1
        return "%s_%u" % (prefix, self.n)


class _SiteWriter(_Writer):
    """What checkIsEdge reads of a KernelWriterAssembly."""

    sizeRef = KernelWriterAssembly.sizeRef
    longBranchScc1 = KernelWriterAssembly.longBranchScc1

    def __init__(self, forceEdgeStores=0):
        super().__init__()
        self.do = {"EdgeWrite": True}
        self.db = {"ForceEdgeStores": forceEdgeStores}
        self.labels = _Labels()


def _check_is_edge_today(self, kernel, tmpSgprInfo, isEdgeTarget, divisor, isSize1=False, isLongBranch=False, placeHolder=None):
    """KernelWriterAssembly.checkIsEdge before scalarStaticIsEdgeTileUInt32, verbatim."""
    assert(isinstance(isEdgeTarget, Label))
    isEdgeTargetLabel = isEdgeTarget.getLabelName()
    module = Module("checkIsEdge")
    dim = "N (isSize1)" if isSize1 else "M"
    module.addComment1("Edge/NonEdge store path check (%s): Size %% %d > 0 -> Edge store; else -> NonEdge store" % (dim, divisor))
    tmpS0  = tmpSgprInfo.idx
    tmpS1  = tmpS0 + 1
    tmpS23 = tmpS1 + 1

    wg0="WorkGroup0"
    wg1="WorkGroup1"

    sizeBoundary = [0,0]
    sizeBoundary[0] = \
        sgpr("PackedSize0") if len(kernel["PackedC0IndicesX"]) > 1 \
        else self.sizeRef(kernel["ProblemType"]["Index0"])
    sizeBoundary[1] = \
        sgpr("PackedSize1") if len(kernel["PackedC1IndicesX"]) > 1 \
        else self.sizeRef(kernel["ProblemType"]["Index1"])

    if isSize1 == False:
      # check edge0 ###
      # s23 = rem = Size0 % divisor
      #--
      module.add(scalarStaticDivideAndRemainder(tmpS1, tmpS0, sizeBoundary[0], divisor, \
        ContinuousRegister(tmpS23, 2), 2))
      # s23 = nwg0-1
      module.add(SAddU32(dst=sgpr(tmpS1), src0=hex(-1), src1=sgpr("NumWorkGroups0")))
      module.add(SCmpGeU32(src0=sgpr(wg0), src1=sgpr(tmpS1), comment="wg0 >= nwg0-1 ?"))
    else:
      # check edge1 ###
      # TODO-packed - this only needs to change to handle packing into C1 index
      # change would be similar to above - multiply by product of packed sizes in C1
      # --
      module.add(scalarStaticDivideAndRemainder(tmpS1, tmpS0, sizeBoundary[1], divisor, \
        ContinuousRegister(tmpS23, 2), 2))
      # s23 = nwg1-1
      module.add(SAddU32(dst=sgpr(tmpS1), src0=hex(-1), src1=sgpr("NumWorkGroups1")))
      module.add(SCmpGeU32(src0=sgpr(wg1), src1=sgpr(tmpS1), comment="wg1 >= nwg1-1"))

    # s01 now = myRem = wg < nwg-1 ? divisor : rem
    module.add(SCSelectB32(dst=sgpr(tmpS0), src0=sgpr(tmpS0), src1=0, comment="set rem"))

    # if myRem > 0 goto target
    if self.do["EdgeWrite"]:
      #module.add(SCmpKGtU32(src=sgpr(tmpS0), simm16=0, comment="rem > 0"))
      module.add(self.getSCMPKInstruction("GTU32", tmpS0, 0, comment="rem > 0"))
      if self.db["ForceEdgeStores"]:
        module.add(SCmpEQU32(src0=sgpr(tmpS0), src1=sgpr(tmpS0), comment="ForceEdgeStores!"))
      if placeHolder == None:
        if isLongBranch:
          module.add(self.longBranchScc1(isEdgeTarget, posNeg=1, tmpSgprInfo=tmpSgprInfo, comment="jump if edges required"))
        else:
          module.add(SCBranchSCC1(labelName=isEdgeTargetLabel, comment="jump if edges required"))
      else:
        placeHolderModule = Module(placeHolder)
        placeHolderModule.addComment1("jump if edges required")
        module.add(placeHolderModule)
    return module


def _edge_kernel(mt0, mt1, packed=False):
    return {"MacroTile0": mt0, "MacroTile1": mt1, "PackedC0IndicesX": [0, 2] if packed else [0],
            "PackedC1IndicesX": [1], "ProblemType": {"Index0": 0, "Index1": 1}}


# The callers: OptNLL (placeholder or long branch), the store paths (short or long branch) and
# AdaptiveGemm's dim-0 vector-width test.
_EDGE_SITE_MTS = [(16, 16), (256, 128), (1, 2), (96, 160), (192, 320), (48, 272), (384, 768), (3, 7)]
_EDGE_SITE_CALLS = [dict(isSize1=s, isLongBranch=lb, placeHolder=ph)
                    for s in (False, True) for lb in (False, True)
                    for ph in (None, "skipOptNLL_scc1_placeholder")]


def _edge_site_variants():
    """(kernel, divisor, call options, ForceEdgeStores) of every caller shape."""
    for mt0, mt1 in _EDGE_SITE_MTS:
        for packed in (False, True):
            kernel = _edge_kernel(mt0, mt1, packed)
            for force in (0, 1):
                for call in _EDGE_SITE_CALLS:
                    yield kernel, (mt1 if call["isSize1"] else mt0), call, force
            for vw in (1, 2, 4, 8):  # AdaptiveGemm, isSize1=False only
                if vw != mt0:
                    yield kernel, vw, dict(isLongBranch=False), 0


def _edge_site(check, kernel, divisor, call, force):
    w = _SiteWriter(force)
    module = check(w, kernel, ContinuousRegister(TMP, 4), Label("GW_Edge", ""), divisor, **call)
    return module, w


def _shape(module):
    return [(type(i).__name__, _shape(i) if isinstance(i, Module) else None) for i in module.items()]


@pytest.mark.parametrize("isa", _OLD_ISAS)
def test_check_is_edge_text_unchanged_on_old_targets(isa):
    """Targets without StinkyTofu: every checkIsEdge caller shape prints as before, with the same
    item nesting, the same SGPR pool calls and the same labels."""
    _target(isa)
    n = 0
    for kernel, divisor, call, force in _edge_site_variants():
        today, wt = _edge_site(_check_is_edge_today, kernel, divisor, call, force)
        now, wn = _edge_site(KernelWriterAssembly.checkIsEdge, kernel, divisor, call, force)
        assert str(now) == str(today), (kernel, divisor, call, force)
        assert _shape(now) == _shape(today), (kernel, divisor, call, force)
        assert (wn.sgprPool.log, wn.labels.n) == (wt.sgprPool.log, wt.labels.n)
        n += 1
    assert n == 318


def _edge_after_kernel_pass(isa, build):
    """checkIsEdge between SALU writes of the sizes and an SALU read of rem, after the kernel
    pass that places s_delay_alu (per module, from the direct items)."""
    _target(isa)
    names = ("SizeI", "SizeJ", "WorkGroup0", "WorkGroup1", "NumWorkGroups0", "NumWorkGroups1")
    body = Module("body")
    for i, name in enumerate(names):
        body.add(RegSet("s", "sgpr" + name, 10 + i))
    for name in names[:2]:
        body.add(SMovB32(dst=sgpr(name), src=5))
    for d, mt in ((0, 96), (1, 16)):
        body.add(build(kernel=_edge_kernel(96, 16), divisor=mt, isSize1=bool(d),
                       placeHolder="skipOptNLL_scc1_placeholder"))
        body.add(SMulI32(dst=sgpr(TMP), src0=sgpr(TMP), src1=sgpr(TMP)))
    kb = KernelBody("k")
    kb.setGprs(totalVgprs=64, totalAgprs=0, totalSgprs=64)
    kb.addBody(body)
    opt = rocIsaPassOption()
    opt.insertDelayAlu = True
    opt.getCycles = False
    rocIsaPass(kb, opt)
    return str(body)


def _edge_site_build(check):
    def build(kernel, divisor, **call):
        return _edge_site(check, kernel, divisor, call, 0)[0]
    return build


@pytest.mark.parametrize("isa", _OLD_ISAS)
def test_check_is_edge_delay_alu_unchanged(isa):
    """appendModule keeps checkIsEdge's nesting, so s_delay_alu (gfx11, gfx120x) lands where it did."""
    today = _edge_after_kernel_pass(isa, _edge_site_build(_check_is_edge_today))
    assert _edge_after_kernel_pass(isa, _edge_site_build(KernelWriterAssembly.checkIsEdge)) == today
    has_delay = bool(_target(isa).getAsmCaps().get("s_delay_alu", 0))
    assert ("s_delay_alu" in today) == has_delay


def _code(module):
    """The text without its /* */ comment lines, for the interpreter."""
    return "\n".join(line for line in str(module).splitlines() if not line.lstrip().startswith("/*"))


def _asm_opcodes(module):
    ops = []
    for line in _code(module).splitlines():
        line = line.split("//", 1)[0].strip()
        if line and not line.endswith(":"):
            ops.append(line.split()[0])
    return ops


def test_check_is_edge_on_gfx1250():
    """gfx1250: a macro-tile divisor takes the short test before today's branch, AdaptiveGemm's
    vector width prints as before, and the SGPR pool calls stay as they were."""
    _target(NEW)
    for kernel, divisor, call, force in _edge_site_variants():
        today, wt = _edge_site(_check_is_edge_today, kernel, divisor, call, force)
        now, wn = _edge_site(KernelWriterAssembly.checkIsEdge, kernel, divisor, call, force)
        assert (wn.sgprPool.log, wn.labels.n) == (wt.sgprPool.log, wt.labels.n)
        mt = kernel["MacroTile1" if call.get("isSize1") else "MacroTile0"]
        if divisor != mt:
            assert str(now) == str(today) and _shape(now) == _shape(today)
            continue
        test = (["s_cmp_ge_u32"] if mt == 1 else ["s_lshr_b32", "s_cmp_ge_u32"] if mt & (mt - 1) == 0
                else ["s_mul_i32", "s_sub_u32", "s_cmp_lt_u32"])
        prior = _asm_opcodes(today)  # ... s_cselect_b32, s_mov_b32 z 0, s_cmp_gt_u32, then the branch
        assert _asm_opcodes(now) == test + prior[prior.index("s_cselect_b32") + 3:], (mt, call)


@pytest.mark.parametrize("isa", TARGETS)
def test_check_is_edge_site_runs(isa):
    """The site as emitted (OptNLL's placeholder form, so no branch) leaves SCC = edge on both
    targets for M and N, sizes up to 2^32 - 1, and wg < nwg."""
    _target(isa)
    for mt0, mt1 in ((16, 256), (96, 320), (1, 3)):
        kernel = _edge_kernel(mt0, mt1)
        for d, mt in enumerate((mt0, mt1)):
            call = dict(isSize1=bool(d), placeHolder="skipOptNLL_scc1_placeholder")
            prog = Program(_code(_edge_site(KernelWriterAssembly.checkIsEdge, kernel, mt, call, 0)[0]))
            for size, nwg, wgs in _edge32_inputs(mt, 3 + d):
                for wg in wgs:
                    regs = {"sSize" + "IJ"[d]: size, "sWorkGroup%u" % d: wg,
                            "sNumWorkGroups%u" % d: nwg & M32}
                    assert (prog.run(regs)["scc"] == 1) == ((wg + 1) * mt > size), (isa, d, wg, size, mt)


# scalarHigh16, scalarStaticRemainderUInt32 and scalarStaticEvenSplitCount on both targets.
@pytest.mark.parametrize("isa", TARGETS)
def test_high16_remainder_split_count_both_expansions(isa):
    """x >> 16, n % 2^k and n / 2^k + (g < n % 2^k) on both targets for any u32 operands;
    gfx1250 is one instruction for each but the count over more than one group."""
    _target(isa)
    new = isa == NEW
    high = Program(scalarHigh16(S("D"), S("X"), "c"))
    in_place = Program(scalarHigh16(S("X"), S("X")))
    assert high.opcodes() == (["s_lshr_b32"] if new else ["s_and_b32", "s_lshr_b32"])
    for x in [(h << 16) | lo for h in (0, 1, 0x7FFF, 0x8000, 0xFFFF) for lo in (0, 1, 0xFFFF)] + _U32:
        out = high.run({"sX": x})
        assert (out["sD"], out["scc"]) == (x >> 16, int(x >> 16 != 0)), x
        assert in_place.run({"sX": x})["sX"] == x >> 16, x
    rng = random.Random(16)
    for k in (0, 1, 3, 7, 16, 31):
        n = 1 << k
        rem = Program(scalarStaticRemainderUInt32(S("D"), S("N"), n))
        count = Program(scalarStaticEvenSplitCount(S("D"), S("N"), S("G"), n, S("T")))
        assert rem.opcodes() == ((["s_mov_b32"] if k == 0 else ["s_and_b32"]) if new else
                                 ["s_lshr_b32", "s_lshl_b32", "s_sub_u32"])
        assert count.opcodes() == (
            (["s_mov_b32"] if k == 0 else ["s_lshr_b32", "s_and_b32", "s_cmp_lt_u32", "s_addc_u32"])
            if new else ["s_lshr_b32", "s_lshl_b32", "s_sub_u32", "s_cmp_lt_u32", "s_cselect_b32",
                         "s_add_u32"])
        for _ in range(2000):
            v, g = (rng.choice(_EDGES) if rng.random() < 0.3 else rng.getrandbits(32) for _ in range(2))
            assert rem.run({"sN": v})["sD"] == v % n, (v, n)
            assert count.run({"sN": v, "sG": g})["sD"] == v // n + (g < v % n), (v, g, n)


@pytest.mark.parametrize("isa", TARGETS)
def test_high16_remainder_split_count_generation_time_checks(isa):
    """Non-power-of-two divisors and aliasing that one of the expansions cannot take are refused."""
    _target(isa)
    bad = [lambda d=d: scalarStaticRemainderUInt32(S("Q"), S("N"), d) for d in (0, 3, 96)]
    bad += [lambda d=d: scalarStaticEvenSplitCount(S("D"), S("N"), S("G"), d, S("T")) for d in (0, 3, 96)]
    bad += [lambda: scalarStaticRemainderUInt32(S("N"), S("N"), 8),
            lambda: scalarStaticEvenSplitCount(S("N"), S("N"), S("G"), 1, S("T")),
            lambda: scalarStaticEvenSplitCount(S("G"), S("N"), S("G"), 8, S("T"))]
    bad += [lambda t=t: scalarStaticEvenSplitCount(S("D"), S("N"), S("G"), 8, S(t)) for t in ("D", "N", "G")]
    for i, make in enumerate(bad):
        with pytest.raises(RuntimeError):
            make()
            pytest.fail("accepted bad call %d" % i)
    with pytest.raises(TypeError):  # the divisor is unsigned
        scalarStaticRemainderUInt32(S("Q"), S("N"), -8)


# Switched call sites. Each *_today copies a site before its switch, *_now after it; targets
# without StinkyTofu must print the same text with the same module nesting, also after the
# kernel pass that places s_delay_alu (gfx11, gfx120x).
_DELAY_ISAS = [(9, 5, 0), (11, 0, 0), (12, 0, 0)]


def _check_old_targets(isa, today_fn, now_fn, params):
    _target(isa)
    for p in params:
        today, now = Module("site"), Module("site")
        today_fn(today, p)
        now_fn(now, p)
        assert str(now) == str(today), p
        assert _item_types(now) == _item_types(today), p


def _delay_pass_text(isa, frame, build):
    """build(module) between a write of its inputs and a read of its results, after the kernel
    pass that places s_delay_alu. frame: (register symbols, before(), after())."""
    names, before, after = frame
    _target(isa)
    site = Module("site")
    for i, (kind, name) in enumerate(names):
        site.add(RegSet(kind, ("vgpr" if kind == "v" else "sgpr") + name, 20 + i))
    for inst in before():
        site.add(inst)
    build(site)
    for inst in after():
        site.add(inst)
    body = Module("body")
    body.add(site)
    kb = KernelBody("k")
    kb.setGprs(totalVgprs=64, totalAgprs=0, totalSgprs=64)
    kb.addBody(body)
    opt = rocIsaPassOption()
    opt.insertDelayAlu = True
    opt.getCycles = False
    rocIsaPass(kb, opt)
    return str(body)


def _check_delay_alu(isa, frame, today_fn, now_fn, params):
    has_delay = bool(_target(isa).getAsmCaps().get("s_delay_alu", 0))
    todays = []
    for p in params:
        todays.append(_delay_pass_text(isa, frame, lambda m: today_fn(m, p)))
        assert _delay_pass_text(isa, frame, lambda m: now_fn(m, p)) == todays[-1], p
    assert any("s_delay_alu" in t for t in todays) == has_delay


# A8: lraFinalOffset's LSU offset. wave_id v5, tmpVgprRes v[6:7], the tmp SGPR s40. Cases:
# (WavefrontSize, numWavesPerLsu, lsuStride, umlds, MT, PAD); the stride is lsuStride with
# umlds, else (MT + PAD) * lsuStride. The mask applies when the stride is WavefrontSize *
# numWavesPerLsu, a power of two.
_LRA_WAVE, _LRA_TMPV = 5, ContinuousRegister(6, 2)
_LRA_CASES = [(32, 4, 128, True, 0, 0), (32, 1, 32, True, 0, 0), (64, 4, 256, True, 0, 0),
              (32, 1, 1, False, 32, 0), (64, 1, 16, False, 4, 0), (32, 2, 32, True, 0, 0),
              (32, 4, 32, False, 32, 0), (32, 4, 8, False, 17, 4), (32, 3, 96, True, 0, 0)]
_LRA_FRAME = ([("v", "Serial")], lambda: [VMovB32(dst=vgpr("Serial"), src=3)],
              lambda: [VAddU32(dst=vgpr(9), src0=vgpr(_LRA_WAVE), src1=vgpr(8))])


def _lra_stride(case):
    _, _, lsu_stride, umlds, mt, pad = case
    return lsu_stride if umlds else (mt + pad) * lsu_stride


def _lra_folds(case):
    d = case[0] * case[1]
    return _lra_stride(case) == d and d & (d - 1) == 0


def _lra_body(module, case, tile01=0):
    wf, nw, lsuStride, umlds, mtForLsu, LdsPad = case
    tmpSgpr, wave_id, tmpVgprRes = TMP, _LRA_WAVE, _LRA_TMPV
    module.add(vectorStaticDivide(wave_id, "Serial", wf, tmpVgprRes))
    module.add(vectorStaticDivide(wave_id, wave_id, nw, tmpVgprRes, comment="LSU offset: Get LSU wave_id"))
    if umlds == False:
        mtLabel = str(tile01)
        module.add(SMovB32(dst=sgpr(tmpSgpr), src=(mtForLsu + LdsPad)*lsuStride, \
          comment="LSU offset: stride = lsuStride(%u)*(MT%s(%u) + PAD%s(%u))" % (lsuStride, mtLabel, mtForLsu, mtLabel, LdsPad)))
    else:
        module.add(SMovB32(dst=sgpr(tmpSgpr), src=lsuStride, \
          comment="LSU offset: stride = lsuStride(%u) when umlds==True" % (lsuStride)))
    module.add(VMulLOU32(dst=vgpr(wave_id), src0=sgpr(tmpSgpr), src1=vgpr(wave_id), \
      comment="LSU offset: lsuoffset = wave_id*lsuStride*(MT%u+PAD)"%tile01))


def _lra_today(module, case):
    _lra_body(module, case)


def _lra_now(module, case):
    lsuOffset = Module("LSU offset")
    _lra_body(lsuOffset, case)
    module.appendModule(vectorStaticAlignDown(vgpr(_LRA_WAVE), vgpr("Serial"), case[0] * case[1],
                                              _lra_stride(case), lsuOffset))


@pytest.mark.parametrize("isa", _OLD_ISAS)
def test_a8_lra_lsu_offset_text_unchanged_on_old_targets(isa):
    _check_old_targets(isa, _lra_today, _lra_now, _LRA_CASES)


@pytest.mark.parametrize("isa", _DELAY_ISAS)
def test_a8_lra_lsu_offset_delay_alu_unchanged(isa):
    _check_delay_alu(isa, _LRA_FRAME, _lra_today, _lra_now, _LRA_CASES)


@pytest.mark.parametrize("isa", TARGETS)
def test_a8_lra_lsu_offset_both_targets(isa):
    """gfx1250: one v_and_b32 when the stride undoes the divide, today's sequence otherwise;
    gfx950: today's sequence. Both equal (Serial / (WavefrontSize*numWavesPerLsu)) * stride."""
    _target(isa)
    tids = list(range(4096)) + _U32
    for case in _LRA_CASES:
        today, now = Module("t"), Module("n")
        _lra_today(today, case)
        _lra_now(now, case)
        if isa == NEW and _lra_folds(case):
            assert Program(now).opcodes() == ["v_and_b32"], case
        else:
            assert str(now) == str(today), case
        if case[1] & (case[1] - 1):
            continue  # a magic divide; the interpreter has no v_mul_hi_u32
        prog, d, stride = Program(now), case[0] * case[1], _lra_stride(case)
        for tid in tids:
            assert prog.run({"vSerial": tid})["v5"] == mul(tid // d, stride), (case, tid)


# A11: the StaggerU restore; the packed arguments are in s41.
_STAGGERU_FRAME = ([("s", "StaggerU")], lambda: [SMovB32(dst=sgpr(41), src=5)],
                   lambda: [SAddU32(dst=sgpr(42), src0=sgpr("StaggerU"), src1=1)])


def _staggeru_today(module, _=None):
    sgprPackedArgs = 41
    module.add(SAndB32(dst=sgpr("StaggerU"), src0=sgpr(sgprPackedArgs), src1=hex(0xFFFF0000), comment="Restore StaggerU related vars"))
    module.add(SLShiftRightB32(dst=sgpr("StaggerU"), shiftHex=hex(16), src=sgpr("StaggerU")))


def _staggeru_now(module, _=None):
    sgprPackedArgs = 41
    module.appendModule(scalarHigh16(sgpr("StaggerU"), sgpr(sgprPackedArgs), "Restore StaggerU related vars"))


@pytest.mark.parametrize("isa", _OLD_ISAS)
def test_a11_staggeru_text_unchanged_on_old_targets(isa):
    _check_old_targets(isa, _staggeru_today, _staggeru_now, [None])


@pytest.mark.parametrize("isa", _DELAY_ISAS)
def test_a11_staggeru_delay_alu_unchanged(isa):
    _check_delay_alu(isa, _STAGGERU_FRAME, _staggeru_today, _staggeru_now, [None])


@pytest.mark.parametrize("isa", TARGETS)
def test_a11_staggeru_both_targets(isa):
    """StaggerU = packed >> 16 on both targets; gfx1250 is one s_lshr_b32."""
    _target(isa)
    site = Module("s")
    _staggeru_now(site)
    prog = Program(site)
    assert prog.opcodes() == (["s_lshr_b32"] if isa == NEW else ["s_and_b32", "s_lshr_b32"])
    for x in [(h << 16) | lo for h in range(0, 1 << 16, 257) for lo in (0, 1, 0xFFFF)] + _U32:
        assert prog.run({"s41": x})["sStaggerU"] == x >> 16, x


# A6: emitQueueIndex (count-preserving branch, a nested module) and the tiles and workgroups per
# queue of fetchAndBroadcast, with the SGPRs the pool hands out (queue s12, tiles s13, its
# remainder s16, then workgroups s16 and its remainder s17).
_RANK, _TOTAL, _GRID = "PersistentWorkGroupIndex", "TotalItems", "SKGrid"
_QUEUE_FRAME = ([("s", _RANK), ("s", _TOTAL), ("s", _GRID)], lambda: [SMovB32(dst=sgpr(_RANK), src=5)],
                lambda: [SAddU32(dst=sgpr(42), src0=sgpr(13), src1=sgpr(16))])


def _queue_today(module, log2q):
    sQueueIdx, wsLog2Queues = 12, log2q
    qi = Module("StreamK queue index")
    qi.add(SLShiftRightB32(dst=sgpr(sQueueIdx), src=sgpr(_RANK), shiftHex=wsLog2Queues))
    qi.add(SLShiftLeftB32(dst=sgpr(sQueueIdx), src=sgpr(sQueueIdx), shiftHex=wsLog2Queues))
    qi.add(SSubU32(dst=sgpr(sQueueIdx), src0=sgpr(_RANK), src1=sgpr(sQueueIdx),
                   comment="Default queue index"))
    module.add(qi)
    sTilesInQueue, sRemainder = 13, 16
    module.add(SLShiftRightB32(dst=sgpr(sTilesInQueue), src=sgpr(_TOTAL), shiftHex=wsLog2Queues))
    module.add(SLShiftLeftB32(dst=sgpr(sRemainder), src=sgpr(sTilesInQueue), shiftHex=wsLog2Queues))
    module.add(SSubU32(dst=sgpr(sRemainder), src0=sgpr(_TOTAL), src1=sgpr(sRemainder), comment="Remainder tiles"))
    module.add(SCmpLtU32(src0=sgpr(sQueueIdx), src1=sgpr(sRemainder), comment="Check if queue gets an extra tile"))
    module.add(SCSelectB32(dst=sgpr(sRemainder), src0=1, src1=0))
    module.add(SAddU32(dst=sgpr(sTilesInQueue), src0=sgpr(sTilesInQueue), src1=sgpr(sRemainder)))
    sWorkgroupsInQueue, sRemainder = 16, 17
    module.add(SLShiftRightB32(dst=sgpr(sWorkgroupsInQueue), src=sgpr(_GRID), shiftHex=wsLog2Queues))
    module.add(SLShiftLeftB32(dst=sgpr(sRemainder), src=sgpr(sWorkgroupsInQueue), shiftHex=wsLog2Queues))
    module.add(SSubU32(dst=sgpr(sRemainder), src0=sgpr(_GRID), src1=sgpr(sRemainder), comment="Remainder workgroups"))
    module.add(SCmpLtU32(src0=sgpr(sQueueIdx), src1=sgpr(sRemainder), comment="Check if queue gets an extra tile"))
    module.add(SCSelectB32(dst=sgpr(sRemainder), src0=1, src1=0))
    module.add(SAddU32(dst=sgpr(sWorkgroupsInQueue), src0=sgpr(sWorkgroupsInQueue), src1=sgpr(sRemainder)))


def _queue_now(module, log2q):
    sQueueIdx, wsLog2Queues = 12, log2q
    qi = Module("StreamK queue index")
    qi.appendModule(scalarStaticRemainderUInt32(sgpr(sQueueIdx), sgpr(_RANK),
                                                1 << wsLog2Queues, "Default queue index"))
    module.add(qi)
    sTilesInQueue, sRemainder = 13, 16
    module.appendModule(scalarStaticEvenSplitCount(sgpr(sTilesInQueue), sgpr(_TOTAL), sgpr(sQueueIdx),
                                                   1 << wsLog2Queues, sgpr(sRemainder), "Remainder tiles"))
    sWorkgroupsInQueue, sRemainder = 16, 17
    module.appendModule(scalarStaticEvenSplitCount(sgpr(sWorkgroupsInQueue), sgpr(_GRID), sgpr(sQueueIdx),
                                                   1 << wsLog2Queues, sgpr(sRemainder), "Remainder workgroups"))


@pytest.mark.parametrize("isa", _OLD_ISAS)
def test_a6_queue_text_unchanged_on_old_targets(isa):
    _check_old_targets(isa, _queue_today, _queue_now, [0, 1, 3])


@pytest.mark.parametrize("isa", _DELAY_ISAS)
def test_a6_queue_delay_alu_unchanged(isa):
    _check_delay_alu(isa, _QUEUE_FRAME, _queue_today, _queue_now, [0, 3])


@pytest.mark.parametrize("isa", TARGETS)
def test_a6_queue_both_targets(isa):
    """queue = rank % 2^L, tiles and workgroups = n / 2^L + (queue < n % 2^L) on both targets for
    any u32 rank, TotalItems and SKGrid; gfx1250 with one queue (L = 0) is three moves."""
    _target(isa)
    rng = random.Random(66)
    for log2q in (0, 1, 3, 31):
        site = Module("s")
        _queue_now(site, log2q)
        prog = Program(site)
        if isa == NEW and log2q == 0:
            assert prog.opcodes() == ["s_mov_b32"] * 3
        n = 1 << log2q
        for _ in range(3000):
            rank, total, grid = (rng.choice(_EDGES) if rng.random() < 0.3 else rng.getrandbits(32)
                                 for _ in range(3))
            out = prog.run({"s" + _RANK: rank, "s" + _TOTAL: total, "s" + _GRID: grid})
            q = rank % n
            assert (out["s12"], out["s13"], out["s16"]) == (
                q, total // n + (q < total % n), grid // n + (q < grid % n)), (rank, total, grid, n)


# A6b: the queue select of fetchAndBroadcast around its atomic, with the SGPRs the pool hands out
# (queue s12, address s[14:15], tiles s13 and its remainder s16, workgroups s16 and its remainder
# s17, the bound and the item s17). A move of the address stands for the atomic.
_ADDR = "AddressFlags"
_BASE = ("s[sgprAddressFlags+0]", "s[sgprAddressFlags+1]")
_SELECT_FRAME = ([("s", _RANK), ("s", _TOTAL), ("s", _GRID), ("s", _ADDR)],
                 lambda: [SMovB32(dst=sgpr(_RANK), src=5)],
                 lambda: [SAddU32(dst=sgpr(42), src0=sgpr(17), src1=1)])


def _fetch(address):
    fetch = Module("fetchNextWorkItem")
    fetch.add(SMovB64(dst=sgpr(40, 2), src=address, comment="the atomic"))
    return fetch


def _select_today(module, log2q):
    """fetchAndBroadcast before scalarStaticQueueSelect, verbatim."""
    sQueueIdx, wsLog2Queues, wsCacheLineLog2, sAddress = 12, log2q, 7, 14
    qi = Module("StreamK queue index")
    qi.appendModule(scalarStaticRemainderUInt32(sgpr(sQueueIdx), sgpr(_RANK),
                                                1 << wsLog2Queues, "Default queue index"))
    module.add(qi)
    module.add(SLShiftLeftB32(dst=sgpr(sAddress), src=sgpr(sQueueIdx), shiftHex=wsCacheLineLog2, comment="Stride queues to different cache lines"))
    module.add(SAddU32(dst=sgpr(sAddress+0), src0=sgpr(sAddress+0), src1=sgpr(_ADDR + "+0")))
    module.add(SAddCU32(dst=sgpr(sAddress+1), src0=0, src1=sgpr(_ADDR + "+1")))
    sTilesInQueue, sRemainder = 13, 16
    module.appendModule(scalarStaticEvenSplitCount(sgpr(sTilesInQueue), sgpr(_TOTAL), sgpr(sQueueIdx),
                                                   1 << wsLog2Queues, sgpr(sRemainder), "Remainder tiles"))
    sWorkgroupsInQueue, sRemainder = 16, 17
    module.appendModule(scalarStaticEvenSplitCount(sgpr(sWorkgroupsInQueue), sgpr(_GRID), sgpr(sQueueIdx),
                                                   1 << wsLog2Queues, sgpr(sRemainder), "Remainder workgroups"))
    sWorkItemIdx = 17
    module.add(SAddU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sTilesInQueue), src1=sgpr(sWorkgroupsInQueue), comment="Queue reset"))
    module.add(SSubU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sWorkItemIdx), src1=1))
    module.add(_fetch(sgpr(sAddress, 2)))
    module.add(SLShiftLeftB32(dst=sgpr(sWorkItemIdx), src=sgpr(sWorkItemIdx), shiftHex=wsLog2Queues))
    module.add(SAddU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sWorkItemIdx), src1=sgpr(sQueueIdx)))


def _select_parts(log2q):
    """fetchAndBroadcast's sequences around its atomic through scalarStaticQueueSelect."""
    sQueueIdx, wsLog2Queues, wsCacheLineLog2, sAddress = 12, log2q, 7, 14
    select = Module("StreamK queue select")
    qi = Module("StreamK queue index")
    qi.appendModule(scalarStaticRemainderUInt32(sgpr(sQueueIdx), sgpr(_RANK),
                                                1 << wsLog2Queues, "Default queue index"))
    select.add(qi)
    select.add(SLShiftLeftB32(dst=sgpr(sAddress), src=sgpr(sQueueIdx), shiftHex=wsCacheLineLog2, comment="Stride queues to different cache lines"))
    select.add(SAddU32(dst=sgpr(sAddress+0), src0=sgpr(sAddress+0), src1=sgpr(_ADDR + "+0")))
    select.add(SAddCU32(dst=sgpr(sAddress+1), src0=0, src1=sgpr(_ADDR + "+1")))
    sTilesInQueue, sRemainder = 13, 16
    select.appendModule(scalarStaticEvenSplitCount(sgpr(sTilesInQueue), sgpr(_TOTAL), sgpr(sQueueIdx),
                                                   1 << wsLog2Queues, sgpr(sRemainder), "Remainder tiles"))
    sWorkgroupsInQueue, sRemainder = 16, 17
    select.appendModule(scalarStaticEvenSplitCount(sgpr(sWorkgroupsInQueue), sgpr(_GRID), sgpr(sQueueIdx),
                                                   1 << wsLog2Queues, sgpr(sRemainder), "Remainder workgroups"))
    sWorkItemIdx = 17
    select.add(SAddU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sTilesInQueue), src1=sgpr(sWorkgroupsInQueue), comment="Queue reset"))
    select.add(SSubU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sWorkItemIdx), src1=1))
    item = Module("StreamK queue item")
    item.add(SLShiftLeftB32(dst=sgpr(sWorkItemIdx), src=sgpr(sWorkItemIdx), shiftHex=wsLog2Queues))
    item.add(SAddU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sWorkItemIdx), src1=sgpr(sQueueIdx)))
    return scalarStaticQueueSelect(select, sgpr(sAddress, 2), item, sgpr(_ADDR, 2), sgpr(sWorkItemIdx),
                                   sgpr(_TOTAL), sgpr(_GRID), 1 << wsLog2Queues)


def _select_now(module, log2q):
    select, address, item = _select_parts(log2q)
    module.appendModule(select)
    module.add(_fetch(address))
    module.appendModule(item)


@pytest.mark.parametrize("isa", _OLD_ISAS)
def test_a6b_queue_select_text_unchanged_on_old_targets(isa):
    _check_old_targets(isa, _select_today, _select_now, [0, 1, 3])


@pytest.mark.parametrize("isa", _DELAY_ISAS)
def test_a6b_queue_select_delay_alu_unchanged(isa):
    _check_delay_alu(isa, _SELECT_FRAME, _select_today, _select_now, [0, 3])


def test_a6b_queue_select_unchanged_on_gfx1250_with_more_queues():
    _check_old_targets(NEW, _select_today, _select_now, [1, 3])


@pytest.mark.parametrize("isa", TARGETS)
def test_a6b_queue_select_both_targets(isa):
    """The atomic reads base + (rank % n) * 128, the wrap bound is q's tiles + q's workgroups - 1
    and a fetched count c becomes item c * n + q, for n = 1, 2, 8 queues and any u32 rank,
    TotalItems, SKGrid, base and c. gfx1250 with one queue reads no queue index (the interpreter
    raises on an unset register) and the atomic reads the base."""
    _target(isa)
    rng = random.Random(68)
    for log2q in (0, 1, 3):
        select, address, item = _select_parts(log2q)
        sel, it, n = Program(select), Program(item), 1 << log2q
        folded = isa == NEW and n == 1
        assert str(address) == ("s[sgprAddressFlags:sgprAddressFlags+1]" if folded else "s[14:15]")
        for _ in range(3000):
            rank, total, grid, lo, hi, count = (rng.choice(_EDGES) if rng.random() < 0.3 else rng.getrandbits(32)
                                                for _ in range(6))
            out = sel.run({"s" + _RANK: rank, "s" + _TOTAL: total, "s" + _GRID: grid, _BASE[0]: lo, _BASE[1]: hi})
            q, base = rank % n, lo | hi << 32
            at = base if folded else out["s14"] | out["s15"] << 32
            assert at == (base + (q << 7)) % (1 << 64), (rank, base, n)
            assert out["s17"] == (total // n + (q < total % n) + grid // n + (q < grid % n) - 1) & M32, (
                rank, total, grid, n)
            out["s17"] = count
            assert it.run(out)["s17"] == (count * n + q) & M32, (rank, count, n)


def test_a6b_one_queue_gfx1250_is_the_bound_alone():
    """gfx1250, one queue: no queue index, address arithmetic, copy of TotalItems or SKGrid, or
    item arithmetic; the bound is the only register written."""
    _target(NEW)
    select, address, item = _select_parts(0)
    lines = [line.split("//")[0].strip() for line in str(select).splitlines()]
    assert [line for line in lines if line] == ["s_add_u32 s17, s[sgprTotalItems], s[sgprSKGrid]",
                                                "s_sub_u32 s17, s17, 1"]
    assert item.items() == [] and str(address) == "s[sgprAddressFlags:sgprAddressFlags+1]"
    regs = {"s" + _TOTAL: 5, "s" + _GRID: 3}
    assert Program(select).run(regs) == {**regs, "s17": 7, "scc": 0}


def test_a6b_queue_select_rejects_queue_counts():
    for isa in TARGETS:
        _target(isa)
        for queues in (0, 3, 6):
            with pytest.raises(RuntimeError, match="power of two"):
                scalarStaticQueueSelect(Module("s"), sgpr(14, 2), Module("i"), sgpr(_ADDR, 2), sgpr(17),
                                        sgpr(_TOTAL), sgpr(_GRID), queues)


class _Pool:
    """Hands out SGPRs in order, as the writer's pool does with free registers above."""
    def __init__(self, start):
        self.next = start

    def checkOut(self, n, *args, **kwargs):
        self.next += n
        return self.next - n

    def checkOutAligned(self, n, align, *args, **kwargs):
        self.next += -self.next % align
        return self.checkOut(n)

    def checkIn(self, *args, **kwargs):
        pass


@pytest.mark.parametrize("isa", TARGETS)
@pytest.mark.parametrize("numXCD", [1, 8])
@pytest.mark.parametrize("hasSAtomic", [False, True])
def test_a6b_fetch_site_reads_the_selected_address(isa, numXCD, hasSAtomic):
    """DynamicWorkQueue.fetchAndBroadcast: the atomic reads the address scalarStaticQueueSelect
    returns, and with one queue on gfx1250 no instruction selects a queue."""
    from rocisa.label import LabelManager
    from tensilelite.Components.WorkAssignment import DynamicWorkQueue
    _target(isa)
    kernel = {"TileProcessingStrategy": "StreamK", "WorkAssignment": "DynamicWorkQueue", "ISA": isa,
              "WorkQueueStealing": 0, "WorkGroupMappingXCC": 1, "PersistentXCCMapping": 0,
              "WavefrontSize": 32}
    caps = {"NumXCD": numXCD, "CacheLineBytes": 128, "WorkGroupIdFromTTM": isa[0] == 12,
            "RequiresXCntForVolatileVMEM": False, "EnableXnackReplay": False}
    writer = types.SimpleNamespace(
        sgprPool=_Pool(12), vgprPool=_Pool(0), labels=LabelManager(),
        states=types.SimpleNamespace(kernel=kernel, archCaps=caps, asmCaps={"HasSAtomic": hasSAtomic},
                                     laneSGPRCount=1, memTokenLdsBuffer0=0))
    module, item = DynamicWorkQueue().fetchAndBroadcast(writer, kernel)
    # The pool hands out the mailbox s12, s13, the queue s14, the address s[16:17], tiles and
    # workgroups with their remainders s18..s21, and the item s22.
    assert item == 22
    text = str(module)
    atomic = [line for line in text.splitlines() if line.split(" ")[0].endswith("atomic_inc_u32")
              or line.startswith("s_atomic_inc ")]
    assert len(atomic) == 1
    if isa == NEW and numXCD == 1:
        assert "s[sgprAddressFlags:sgprAddressFlags+1]" in atomic[0]
        assert "s_add_u32 s22, s[sgprTotalItems], s[sgprskGrid]" in text
        for gone in ("Stride queues", "n % 1", "count = n", "s_lshl_b32 s22, s22, 0", "s14", "s16"):
            assert gone not in text, gone
    else:
        assert "s[16:17]" in atomic[0] and "Stride queues to different cache lines" in text


# A13: KernelWriterAssembly.shiftSrd with just the writer state it reads.
class _SrdWriter:
    def __init__(self, version):
        import types
        from tensilelite.KernelWriterAssembly import KernelWriterAssembly as kwa
        self.states = types.SimpleNamespace(version=version)
        for name in ("shiftSrd", "shiftSrdByIdx", "_shiftSrdImpl"):
            setattr(self, name, getattr(kwa, name).__get__(self))

    def allocTmpSgpr(self, size, alignment=1, tag=""):
        import contextlib
        return contextlib.nullcontext(ContinuousRegister(TMP, size))


def test_a13_srd_shift_folds_a_known_buffer_oob():
    """gfx125x: with Srd+2 known to be BufferOOB (low 7 bits 0) the num_records shift is
    s_and_b32 + s_lshr_b32 and leaves Srd+1, Srd+2 and SCC as today's five instructions do."""
    from tensilelite.Common.Constants import BUFFER_OOB as oob
    w = _SrdWriter((12, 5, 0))
    assert oob == 0xFFFFF000
    folded, today = Program(w.shiftSrd("D", numRecords=oob)), Program(w.shiftSrd("D"))
    assert folded.opcodes() == ["s_and_b32", "s_lshr_b32"] and len(today) == 5
    for lo in _EDGES + _RANDOM:
        regs = {"s[sgprSrdD+1]": lo, "s[sgprSrdD+2]": oob}
        a, b = folded.run(regs), today.run(regs)
        assert (a["s[sgprSrdD+1]"], a["s[sgprSrdD+2]"], a["scc"]) == (
            b["s[sgprSrdD+1]"], b["s[sgprSrdD+2]"], b["scc"]) == (lo & 0x1FFFFFF, oob >> 7, 1), lo
    # Low bits not 0: today's sequence.
    assert str(w.shiftSrd("D", numRecords=0xFFFFFFFF)) == str(w.shiftSrd("D"))
    assert str(w.shiftSrdByIdx(8, numRecords=oob)) == str(w.shiftSrd("D", numRecords=oob)).replace(
        "s[sgprSrdD+1]", "s9").replace("s[sgprSrdD+2]", "s10")
    for isa in _OLD_ISAS:  # emitted for gfx125x only
        old = _SrdWriter(isa)
        assert str(old.shiftSrd("D", numRecords=oob)) == str(old.shiftSrd("D")) == ""


# A1 and A3 at their sites. On StinkyTofu targets GSUOn.graWorkGroup computes this workgroup's
# GSU split start once (GSUOn.splitStart, into GSUSumIdx+1), the address sites copy it and the
# loop count divides with udiv32.
# The non-persistent 1D -> 3D decode (remapWgSerial) divides with udiv32 and keeps the remainders.
# *_today are the emitters before those changes, verbatim (the KernelWriterAssembly ones with
# their two-space indent; GL2Prefetch and TensorDataMover take math.log2, here
# tensilelite.Common.log2: the same for the power-of-two DepthU used).


def _gra_work_group_today(self, writer, kernel):
    module = Module("GSU On graWorkGroup")

    gsuLabel    = Label(label=writer.labels.getNameInc("GSU"), comment="")
    gsuLabelEnd = Label(label=writer.labels.getNameInc("GSU_End"), comment="")
    with writer.allocTmpSgpr(1, tag="GSU On graWorkGroup_tmpSgprGSU") as tmpSgprGSU:
        module.add(SAndB32(dst=sgpr(tmpSgprGSU.idx), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="Restore GSU"))
        module.add(SCmpEQU32(src0=sgpr(tmpSgprGSU.idx), src1=1, comment="GSU == 1 ?"))
        module.add(SCBranchSCC1(labelName=gsuLabel.getLabelName(), comment="branch if GSU == 1"))

    if (kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel" or kernel["AdaptiveGemmGSUA"] == 1):
        extReadEpilogueLabeltmp    = Label(label=writer.labels.getNameInc("LoadExternalEpilogueStruct"), comment="")
        module.addComment0("Check if custom structure pointer is null")
        if kernel["ProblemType"]["SupportUserArgs"]:
            writer.cmpNamedArgTypeEq(module, 2, "ArgType == 2 ?")
            module.add(SCBranchSCC0(labelName=extReadEpilogueLabeltmp.getLabelName()))

            with writer.allocTmpSgpr(2,2, tag="GSU On graWorkGroup_tmpSgprD") as tmpSgprD:
                module.add(SMovB64(dst=sgpr(tmpSgprD.idx,2), src=sgpr("AddressD",2), comment="tmp=Output"))
                module.add(SMovB64(dst=sgpr("AddressD",2), src=sgpr("AddressTD",2), comment="D=Workspace"))
                module.add(SMovB64(dst=sgpr("AddressTD",2), src=sgpr(tmpSgprD.idx,2), comment="TD=Output"))
            module.add(extReadEpilogueLabeltmp)

    module.addComment("GSU-not-WGMapRR :nwg1 = (size%s + MT%s - 1) / MT%s;" \
        % (writer.states.tileChar1, writer.states.tileChar1, writer.states.tileChar1))

    tmpVgpr = writer.vgprPool.checkOut(2, tag="GSUOn_graWorkGroup_tmpVgpr")
    tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
    gsuwgmrrLabel    = Label(label=writer.labels.getNameInc("GSUWGMRR"), comment="")
    gsuwgmrrLabelEnd = Label(label=writer.labels.getNameInc("GSUWGMRR_End"), comment="")
    with writer.allocTmpSgpr(1, tag="GSU On graWorkGroup_tmpSgprInfo") as tmpSgprInfo:
        module.add(SAndB32(dst=sgpr(tmpSgprInfo.idx), src0=sgpr("GSU"), src1=hex(0x4000), comment="SCC = (GSUWGMRR == 1) ?"))
        module.add(SCBranchSCC1(labelName=gsuwgmrrLabel.getLabelName(), comment="branch if GSUWGMRR == 1"))
        # wg1       = wg1 / GSU
        # gsuSumIdx = wg1 % GSU
        module.add(SAndB32(dst=sgpr(tmpSgprInfo.idx), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="Restore GSU"))
        module.add(scalarUInt32DivideAndRemainder("WorkGroup1", "WorkGroup1", tmpSgprInfo.idx, "GSUSumIdx", tmpVgprRes, kernel["WavefrontSize"]))
        module.add(SBranch(gsuwgmrrLabelEnd.getLabelName()))
        module.add(gsuwgmrrLabel)
        # gsuSumIdx = wg1 / numWg1
        # wg1       = wg1 % numWg1
        module.add(scalarUInt32DivideAndRemainder("GSUSumIdx", "WorkGroup1", "NumWorkGroups1", "WorkGroup1", tmpVgprRes, kernel["WavefrontSize"]))
        module.add(gsuwgmrrLabelEnd)
    writer.vgprPool.checkIn(tmpVgpr)
    module.add(SMovB32(dst=sgpr("GSULog2BpeC"), src=log2(int(writer.states.bpr * kernel["ProblemType"]["DestDataType"].numRegisters()))))
    # bpeCexternal is the fp32 internal size for a staging workspace, but
    # stays at the BF16 dest size when the atomics target D directly.
    module.add(SMovB32(dst=sgpr("GSULog2BpeD"), src=log2(writer.states.bpeCexternal if writer.states.useAtomicPkAddBF16 else writer.states.bpeCinternal)))

    module.add(SBranch(gsuLabelEnd.getLabelName()))
    module.add(gsuLabel)
    module.add(SMovB64(dst=sgpr("GSUSumIdx", 2), src=0, comment="Set GSUSumIdx to 0"))
    module.add(SMovB32(dst=sgpr("GSULog2BpeC"), src=log2(writer.states.bpeCexternalGSU1)))
    module.add(SMovB32(dst=sgpr("GSULog2BpeD"), src=log2(writer.states.bpeCexternalGSU1)))
    module.add(gsuLabelEnd)

    return module


def _compute_load_srd_today(self, writer, kernel, tP, stmp, tileStart):
    module = Module("GSU On computeLoadSrd")

    tc = tP["tensorChar"]
    isgfx950 = kernel["ISA"][:2] == (9, 5)
    # MX scales in a swizzled layout (HostPreSwizzle / InMemorySwizzle)
    # use the per-tensor _DepthU{tc} sequencing because their effective
    # K stride differs from A/B; NoSwizzle MX scales share _DepthU with A/B.
    mxScaleFormat = kernel.get("MXScaleFormat", "NoSwizzle")
    isMxSwizzledScaleLayout = ("MXS" in tc) and mxScaleFormat in ("InMemorySwizzle", "HostPreSwizzle")
    depthU = kernel["DepthU"]
    depthUDiv = kernel["_DepthU%s"%tc] if isMxSwizzledScaleLayout else kernel["_DepthU"]
    # swizzle
    if (tP["isSwizzled"] and tc == 'A'):
        depthUDiv = kernel["DepthU"] * kernel["MatrixInstM"]
    elif (tP["isSwizzled"] and tc == 'B'):
        depthUDiv = kernel["DepthU"] * kernel["MatrixInstN"]

    gsuOffsetStr = "gsuOffset = DepthU*bpeGR*GSUSumIdx"
    divider = 1
    if kernel["ProblemType"]["Sparse"]:
        if (kernel["ProblemType"]["Sparse"] == 2 and tP["isB"]) or \
            (kernel["ProblemType"]["Sparse"] == 1 and tP["isA"]) :
            divider = 2
        elif tP["isM"]:
            divider = 8
        if divider != 1:
            depthUDiv = depthU // divider
            gsuOffsetStr = "gsuOffset = DepthU/%s*bpeGR*GSUSumIdx"%(divider)

    gsucLabel    = Label(label=writer.labels.getNameInc(f"GSUC_{tc}"), comment="")
    gsucLabelEnd = Label(label=writer.labels.getNameInc(f"GSUC_{tc}_End"), comment="")
    module.add(SAndB32(dst=sgpr(stmp), src0=sgpr("GSU"), src1=hex(0x8000), comment="SCC = (GSUC == 1) ?"))
    module.add(SCBranchSCC1(labelName=gsucLabel.getLabelName(), comment="branch if GSUC == 1"))
    gsuOffsetStr = "gsuOffset = DepthU*GSUSumIdx"
    module.addModuleAsFlatItems(writer.s_mul_u64_u32(sgpr(stmp+0), sgpr(stmp+1), depthUDiv, sgpr("GSUSumIdx"), comment=gsuOffsetStr))
    module.add(SBranch(gsucLabelEnd.getLabelName()))
    module.add(gsucLabel)
    gsuOffsetStr = "gsuOffset = DepthU*accumulatedNumOfLoopCounterL"
    loopCounterName = writer.loopCounterName(kernel, writer.states.unrollIdx)
    if kernel.get("_TailFolding", False) and not kernel["ReuseAcrossPersistent"]:
        # tail folding: GSU distributes ceil(K / DepthU) k-tiles (the partial one included)
        module.add(SAddU32(dst=sgpr(loopCounterName), src0=sgpr("SizesSum"), src1=depthU - 1, \
                           comment="TailFolding: SizesSum + DepthU - 1"))
        module.add(SLShiftRightB32(dst=sgpr(loopCounterName), src=sgpr(loopCounterName), shiftHex=log2(depthU), \
                                    comment="TailFolding: s[%s] = ceil(s[sgprSizesSum] / %s)"%(loopCounterName, depthU)))
    else:
        module.add(SLShiftRightB32(dst=sgpr(loopCounterName), src=sgpr("SizesSum"), shiftHex=log2(depthU), \
                                    comment="s[%s] = s[sgprSizesSum] / %s"%(loopCounterName, depthU)))
    tmpSgprInfo = ContinuousRegister(idx=stmp, size=2)
    module.add(writer.calculateLoopNumIterOffsetGsu(kernel, loopCounterName, tmpSgprInfo))
    module.addModuleAsFlatItems(writer.s_mul_u64_u32(sgpr(stmp+0), sgpr(stmp+1), sgpr(stmp+0), depthUDiv, comment=gsuOffsetStr))
    module.add(gsucLabelEnd)

    unrollSummation = [ i for i in tP["ia"] if i in kernel["ProblemType"]["IndicesSummation"] ]
    stride = writer.strideRef(tc, unrollSummation[-1])
    if tP["tlu"] and not writer.isConstUnitStride(stride):
        # non-transpose case, unroll is in perp dim and should be scaled by unroll Stride
        module.addModuleAsFlatItems(writer.s_mul_u64_u32(sgpr(stmp), sgpr(stmp+1), sgpr(stmp+0), \
            stride, comment="tlu=1, scaled unroll-offset by stride"))

    module.add(SAddU32(dst=sgpr(tileStart+0), src0=sgpr(tileStart+0), src1=sgpr(stmp+0), comment="accum GsuOffset term to tilestart"))
    module.add(SAddCU32(dst=sgpr(tileStart+1), src0=sgpr(tileStart+1), src1=sgpr(stmp+1), comment="accum GsuOffset term to tilestart"))

    return module


def _tdm_gsu_iter_offset_today(self, writer: "KernelWriterAssembly", kernel: Mapping, tc: str, dstSgpr: int | str) -> Module:
    """Index of the first unroll iteration owned by this GSU group.

    GSUC==0 interleaves the K chunks over the groups, so group g starts at
    chunk g.  GSUC==1 hands each group one contiguous K block, so group g
    starts after every iteration claimed by groups 0..g-1.  GlobalReadIncs
    (Components/GSU.graIncrements) switches its stride on the same bit, so
    this must agree with it or the group walks the wrong K range.

    Emitted as a branch to keep the GSUC==0 case free of the division.
    """
    mod = Module("TDM GSU iter offset")
    gsucLabel    = Label(writer.labels.getNameInc(f"TDM_GSUC_{tc}"), "")
    gsucLabelEnd = Label(writer.labels.getNameInc(f"TDM_GSUC_{tc}_End"), "")
    mod.add(SAndB32(sgpr(dstSgpr), sgpr("GSU"), hex(0x8000), "SCC = (GSUC == 1) ?"))
    mod.add(SCBranchSCC1(labelName=gsucLabel.getLabelName(), comment="branch if GSUC == 1"))
    mod.add(SMovB32(sgpr(dstSgpr), sgpr("GSUSumIdx"), "gsuIterOffset = GSUSumIdx"))
    mod.add(SBranch(gsucLabelEnd.getLabelName()))
    mod.add(gsucLabel)
    with writer.allocTmpSgpr(3, tag="TDM_gsuIterOffset") as tmpSgprRes:
        numIterSgpr = tmpSgprRes.idx + 2
        if kernel.get("_TailFolding", False) and not kernel["ReuseAcrossPersistent"]:
            # tail folding: GSU distributes ceil(K / DepthU) k-tiles (the partial one included)
            mod.add(SAddU32(dst=sgpr(numIterSgpr), src0=sgpr("SizesSum"), src1=kernel["DepthU"] - 1, \
                comment="TailFolding: SizesSum + DepthU - 1"))
            mod.add(SLShiftRightB32(dst=sgpr(numIterSgpr), src=sgpr(numIterSgpr), \
                shiftHex=int(log2(kernel["DepthU"])), \
                comment="TailFolding: numIterL = ceil(SizesSum / DepthU(%u))"%kernel["DepthU"]))
        else:
            mod.add(SLShiftRightB32(dst=sgpr(numIterSgpr), src=sgpr("SizesSum"), \
                shiftHex=int(log2(kernel["DepthU"])), \
                comment="numIterL = SizesSum / DepthU(%u)"%kernel["DepthU"]))
        mod.add(writer.calculateLoopNumIterOffsetGsu(kernel, numIterSgpr, \
            ContinuousRegister(idx=tmpSgprRes.idx, size=2)))
        mod.add(SMovB32(sgpr(dstSgpr), sgpr(tmpSgprRes.idx), \
            "gsuIterOffset = accumulatedNumOfLoopCounterL"))
    mod.add(gsucLabelEnd)
    return mod


def _gl2_gsu_iter_offset_today(self, writer: "KernelWriterAssembly", kernel: Mapping, \
                           dstSgprIdx: int, tmpSgprRes: ContinuousRegister) -> Module:
    """Unroll iteration at which this workgroup's GSU chunk starts.

    One unroll iteration is one DepthU step for every tensor, so the result is
    tensor independent and callers scale it by each tensor's own per-iteration
    byte increment. That keeps the chunk-layout math in one place instead of
    repeating it per tensor and per TLU/MX/metadata layout.

    Clobbers GSUSumIdx+1, which the GSU component also uses as scratch;
    computeLoadSrd and calculateLoopNumIterGsu both recompute it later.
    """
    mod = Module("gl2 prefetch GSU start iteration")
    depthU: int = kernel["DepthU"]
    gsucLabel = Label(writer.labels.getNameInc("GL2PrefetchGSUC"), "")
    gsucLabelEnd = Label(writer.labels.getNameInc("GL2PrefetchGSUC_End"), "")

    mod.addComment("gl2 prefetch GSU start iteration")
    mod.add(SAndB32(dst=sgpr(dstSgprIdx), src0=sgpr("GSU"), src1=hex(GSUC_BIT), \
        comment="SCC = (GSUC == 1) ?"))
    mod.add(SCBranchSCC1(labelName=gsucLabel.getLabelName(), comment="branch if GSUC == 1"))
    mod.add(SMovB32(dst=sgpr(dstSgprIdx), src=sgpr("GSUSumIdx"), \
        comment="interleaved chunks: startIter = GSUSumIdx"))
    mod.add(SBranch(gsucLabelEnd.getLabelName()))
    mod.add(gsucLabel)
    if kernel.get("_TailFolding", False) and not kernel["ReuseAcrossPersistent"]:
        # tail folding: GSU distributes ceil(K / DepthU) k-tiles (the partial one included)
        mod.add(SAddU32(dst=sgpr(dstSgprIdx), src0=sgpr("SizesSum"), src1=depthU - 1, \
            comment="TailFolding: SizesSum + DepthU - 1"))
        mod.add(SLShiftRightB32(dst=sgpr(dstSgprIdx), shiftHex=int(log2(depthU)), src=sgpr(dstSgprIdx), \
            comment="TailFolding: numIter = ceil(SizesSum / DepthU(%u))" % depthU))
    else:
        mod.add(SLShiftRightB32(dst=sgpr(dstSgprIdx), shiftHex=int(log2(depthU)), src=sgpr("SizesSum"), \
            comment="numIter = SizesSum / DepthU(%u)" % depthU))
    mod.add(writer.calculateLoopNumIterOffsetGsu(kernel, dstSgprIdx, tmpSgprRes))
    mod.add(SMovB32(dst=sgpr(dstSgprIdx), src=sgpr(tmpSgprRes.idx), \
        comment="contiguous chunks: startIter = accumulated iters of lower groups"))
    mod.add(gsucLabelEnd)
    return mod


def _compute_metadata_srd_today(self, kernel, tP, tc, indices):
  module = Module("computeMetaDataSrd")

  wroteTileStart = True
  with self.allocTmpSgpr(2 + 2 + 2, tag="computeMetaDataSrd_tmpSgprInfo") as tmpSgprInfo:
    stmp = tmpSgprInfo.idx
    gsuoffset = stmp
    tensorSize = stmp
    tileStart = stmp+2
    blockOffset = stmp+4
    actualBatchSize = stmp+5 #for broadcast
    actualBatchIndex = stmp+5 #for broadcast

    module.addModuleAsFlatItems(self.s_mul_u64_u32(sgpr(tileStart+0), sgpr(tileStart+1), sgpr(tP["wg"]), kernel[tP["mt"]], comment="WorkGroup[01] * MT"))

    unrollSummation = [ i for i in tP["ia"] if i in kernel["ProblemType"]["IndicesSummation"] ]
    module.addModuleAsFlatItems(self.s_mul_u64_u32(sgpr(tileStart), sgpr(tileStart+1), sgpr(tileStart+0), self.sizeRef(unrollSummation[-1]), \
                              comment="scaled tile-offset by Summation size"))

    depthU = kernel["DepthU"]
    gsucLabel    = Label(label=self.labels.getNameInc("GSUC_M"), comment="")
    gsucLabelEnd = Label(label=self.labels.getNameInc("GSUC_M_End"), comment="")
    module.add(SAndB32(dst=sgpr(tmpSgprInfo.idx), src0=sgpr("GSU"), src1=hex(0x8000), comment="SCC = (GSUC == 1) ?"))
    gsuOffsetStr = "gsuOffset = DepthU*GSUSumIdx"
    module.add(SCBranchSCC1(labelName=gsucLabel.getLabelName(), comment="branch if GSUC == 1"))
    module.addModuleAsFlatItems(self.s_mul_u64_u32(sgpr(stmp+0), sgpr(stmp+1), depthU, sgpr("GSUSumIdx"), comment=gsuOffsetStr))
    module.add(SBranch(gsucLabelEnd.getLabelName()))
    module.add(gsucLabel)
    gsuOffsetStr = "gsuOffset = DepthU*accumulatedNumOfLoopCounterL"
    loopCounterName = self.loopCounterName(kernel, self.states.unrollIdx)
    module.add(SLShiftRightB32(dst=sgpr(loopCounterName), src=sgpr("SizesSum"), shiftHex=log2(depthU), \
                                comment="s[%s] = s[sgprSizesSum] / %s"%(loopCounterName, depthU)))
    module.add(self.calculateLoopNumIterOffsetGsu(kernel, loopCounterName, tmpSgprInfo))
    module.addModuleAsFlatItems(self.s_mul_u64_u32(sgpr(stmp+0), sgpr(stmp+1), sgpr(stmp+0), depthU, comment=gsuOffsetStr))
    module.add(gsucLabelEnd)
    module.add(SAddU32(dst=sgpr(tileStart+0), src0=sgpr(tileStart+0), src1=sgpr(stmp+0), comment="accum GsuOffet term to tilestart"))
    module.add(SAddCU32(dst=sgpr(tileStart+1), src0=sgpr(tileStart+1), src1=sgpr(stmp+1), comment="accum GsuOffet term to tilestart"))

    sizeIndex = [ dim for dim in tP["ia"] ]
    assert(len(sizeIndex) >= 2)
    module.addModuleAsFlatItems(self.s_mul_u64_u32(sgpr(blockOffset), sgpr(blockOffset+1), self.sizeRef(sizeIndex[0]), self.sizeRef(sizeIndex[1]), \
                              comment="calculate metadata tensor size"))
    for dim in sizeIndex[2:]:
      module.add(SCmpEQU32(src0=sgpr("Stride%s%s"%(tc,self.states.indexChars[tP['ia'][dim]])), src1=0, comment="broadcast %s?"%tc))
      module.add(SCSelectB32(dst=sgpr(actualBatchSize), src0=hex(1) , src1=self.sizeRef(sizeIndex[dim]), comment="set batchSize as 1 for boardcast %s"%tc))
      module.addModuleAsFlatItems(self.s_mul_u64_u32(sgpr(tensorSize), sgpr(tensorSize+1), sgpr(blockOffset), sgpr(actualBatchSize), \
                              comment="calculate metadata tensor size"))
      module.add(SCSelectB32(dst=sgpr(actualBatchIndex), src0=0 , src1=sgpr("WorkGroup2"), comment="set batchIndex as 0 for boardcast %s"%tc))

    if self.states.use64bShadowLimit:
      limitTmp0 = "ShadowLimitMetadata"
      limitTmp1 = "ShadowLimitMetadata+1"
    else:
      limitTmp0 = stmp+0
      limitTmp1 = stmp+1

    module.add(SSubU32(sgpr(limitTmp0), sgpr(tensorSize), sgpr(tileStart+0), "sub tileStart"))
    module.add(SSubBU32(sgpr(limitTmp1), sgpr(tensorSize+1), sgpr(tileStart+1), "sub tileStart"))

    if self.states.use64bShadowLimit:
      module.add(SLShiftRightB64(sgpr(limitTmp0,2), hex(log2(8)), sgpr(limitTmp0,2), "Set limit to use bytes"))
      module.add(SCmpEQU32(sgpr(limitTmp1), 0, "are we within 2^32?"))
      module.add(SCSelectB32(sgpr("SrdMetadata+2"), sgpr(limitTmp0), "BufferLimit", "Move shadow to real if we are within 2^32"))
    else:
      module.add(SLShiftRightB32(sgpr("SrdMetadata+2"), hex(log2(8)), sgpr(limitTmp0), "Set limit to use bytes"))

    numDim = len(indices)
    wg=2
    for i in range(0, numDim):
      idx = indices[i]
      if not ( idx == kernel["ProblemType"]["Index0"] \
          or idx == kernel["ProblemType"]["Index1"] \
          or idx in kernel["ProblemType"]["IndicesSummation"] \
          or isPackedIndex(kernel, idx)):
        assert(wg==2)
        if not wroteTileStart:
          module.addModuleAsFlatItems(self.s_mul_u64_u32(sgpr(tileStart+0), sgpr(tileStart+1), sgpr(blockOffset), sgpr("WorkGroup2"), comment="block offset*WG"))
          wroteTileStart = True
        else:
          module.addModuleAsFlatItems(self.s_mul_u64_u32(sgpr(stmp+0), sgpr(stmp+1), sgpr(blockOffset), sgpr(actualBatchIndex), comment="block offset*WG"))
          module.add(SAddU32(sgpr(tileStart+0), sgpr(tileStart+0), sgpr(stmp+0), "accum wg term to tilestart"))
          module.add(SAddCU32(sgpr(tileStart+1), sgpr(tileStart+1), sgpr(stmp+1), "accum wg term to tilestart"))

    if wroteTileStart:
      module.add(SLShiftRightB64(sgpr(tileStart,2), hex(log2(8)), sgpr(tileStart,2), "Set limit to use bytes"))
      module.add(SAddU32(sgpr("SrdMetadata+0"), sgpr("AddressMetadata+0"), sgpr(tileStart+0), "SRD base = Address+ tileStart0"))
      module.add(SAddCU32(sgpr("SrdMetadata+1"), sgpr("AddressMetadata+1"), sgpr(tileStart+1), "SRD base = Address+ tileStart1"))
    else:
      module.add(SMovB64(sgpr("SrdMetadata+0", 2), sgpr("AddressMetadata+0", 2), "init SRD base address" ))

    module.add(SMovB32(sgpr("SrdMetadata+3"), "Srd127_96", "Set bits 127_96 in SRD"))
  return module


def _remap_wg_serial_today(self, kernel, earlyStop=True):
  module = Module("RemapWgSerial")
  ########
  # remap wg serial to wg0,wg1,wg2
  ########
  # FIXME: Here does not support UseBatch: False
  if "WorkGroup2" in self.sgprs:
    with self.allocTmpSgpr(2, tag="remapWgSerial_tmpSgpr") as tmpSgpr:
      module.addComment1("remap wg from 1D(idxWG012) to 3D(wg2,wg1,wg0)")
      module.addComment0("wg2 = idxWG012 * smallMagicNumber(1/(numWG0*numWG1))")
      tmpVgpr     = self.vgprPool.checkOut(2, tag="remapWgSerial_tmpVgpr")
      tmpVgprRes  = ContinuousRegister(tmpVgpr, 2)
      module.add(SMulI32(dst=sgpr(tmpSgpr.idx), src0=sgpr("NumWorkGroups0"), src1=sgpr("NumWorkGroups1")))
      if kernel["GlobalSplitU"] != 0:
        module.add(SAndB32(dst=sgpr(tmpSgpr.idx+1), src0=sgpr("GSU"), src1=self.gsuMaskHex(kernel), comment="Restore GSU"))
        module.add(SMulI32(dst=sgpr(tmpSgpr.idx), src0=sgpr(tmpSgpr.idx), src1=sgpr(tmpSgpr.idx+1)))
      module.add(scalarUInt32DivideAndRemainder(qReg=tmpSgpr.idx, dReg="WorkGroup0", divReg=tmpSgpr.idx, rReg=tmpSgpr.idx+1,\
                                      tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))
      module.add(SMovB32(dst=sgpr("WorkGroup2"), src=sgpr(tmpSgpr.idx)))

      # Convert 1D to 2D
      sgprWGM = "WGM"
      module.addComment0("idxWG01 = idxWG012 - wg2 * numWG0 * numWG1")
      module.add(SMulI32(dst=sgpr(tmpSgpr.idx), src0=sgpr("NumWorkGroups1"), src1=sgpr("NumWorkGroups0")))
      module.add(SMulI32(dst=sgpr(tmpSgpr.idx), src0=sgpr(tmpSgpr.idx), src1=sgpr("WorkGroup2")))
      if kernel["GlobalSplitU"] != 0:
        module.add(SMulI32(dst=sgpr(tmpSgpr.idx), src0=sgpr(tmpSgpr.idx), src1=sgpr(tmpSgpr.idx+1)))
      module.add(SSubU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(tmpSgpr.idx)))
      module.addComment0("wg1 = idxWG01 * smallMagicNumber(1/numWG0)")
      module.add(scalarUInt32DivideAndRemainder(qReg=tmpSgpr.idx, dReg="WorkGroup0", divReg="NumWorkGroups0", rReg=tmpSgpr.idx+1,\
                                      tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))
      self.vgprPool.checkIn(tmpVgpr)
      module.add(SMovB32(dst=sgpr("WorkGroup1"), src=sgpr(tmpSgpr.idx)))
      module.addComment0("wg0 = idxWG01 - wg1 * numWG0")
      module.add(SMulI32(dst=sgpr(tmpSgpr.idx), src0=sgpr("WorkGroup1"), src1=sgpr("NumWorkGroups0")))
      module.add(SSubU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(tmpSgpr.idx)))

    # early stop if wgIdx exceed wg needed
    if earlyStop:
      module.addComment1("Early stop if wg exceed")
      module.add(SCmpGeU32(src0=sgpr("WorkGroup2"), src1=sgpr("SizesFree+2")))
      label_EarlyStop = Label(self.labels.getNameInc("EarlyStop_if_wg_exceed"), "")
      label_nonEarlyStop = Label(self.labels.getNameInc("NoEarlyStop_wgExceed"), "")
      module.add(SCBranchSCC0(labelName=label_nonEarlyStop.getLabelName()))
      module.add(label_EarlyStop)
      module.add(SEndpgm())
      module.add(label_nonEarlyStop)
  return module


def _gsu_on():
    from tensilelite.Components.GSU import GSUOn  # not at the top: Components import in a cycle
    return GSUOn()


def _cur_isa():
    return tuple(rocIsa.getInstance().getKernel().isa)


def _site_kernel(isa, tf=False, gsu=2, problemType=None, **extra):
    """The kernel keys the GSU, TDM, GL2 and decode sites read."""
    kernel = {"ISA": isa, "WavefrontSize": 64 if isa[0] == 9 else 32, "GlobalSplitU": gsu,
              "DepthU": 64, "_DepthU": 64, "_DepthUMXSA": 2, "_TailFolding": tf,
              "ReuseAcrossPersistent": False, "_GlobalAccumulation": "MultipleBuffer",
              "AdaptiveGemmGSUA": 0, "MatrixInstM": 16, "MatrixInstN": 16, "MacroTile0": 64,
              "ProblemType": {"UseScaleAlphaVec": 0, "SupportUserArgs": True, "Sparse": 0,
                              "DestDataType": DataType("h"), "IndicesSummation": [3],
                              "IndicesFree": [0, 1], "Index0": 0, "Index1": 1}}
    kernel.update(extra)
    kernel["ProblemType"].update(problemType or {})
    return kernel


def _site_writer(kernel, use64bShadowLimit=False, constStride=False):
    """A writer for the current target with what those sites read; tmp SGPRs from s40."""
    from rocisa.label import LabelManager
    w = types.SimpleNamespace()
    w.vgprPool = RegisterPool(0, RegisterType.Vgpr, defaultPreventOverflow=False, printRP=False)
    w.sgprPool = RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=False, printRP=False)
    w.sgprPool.checkOut(TMP)
    w.labels = LabelManager()
    w.db = {"AssertOnSgprOverflow": True}
    w.sgprs = {"WorkGroup2": 2}
    w.states = types.SimpleNamespace(
        kernel=kernel, regCaps={"MaxSgpr": 106}, overflowedResources=0,
        asmCaps=rocIsa.getInstance().getAsmCaps(), unrollIdx=0, indexChars=INDEX_CHARS,
        use64bShadowLimit=use64bShadowLimit, bpr=4, bpeCexternal=4, useAtomicPkAddBF16=False,
        bpeCinternal=4, bpeCexternalGSU1=2, tileChar1="J")
    for name in ("allocTmpSgpr", "gsuMaskHex", "s_mul_u64_u32", "calculateLoopNumIterOffsetGsu",
                 "calculateLoopNumIterGsu", "cmpNamedArgTypeEq", "isConstUnitStride"):
        setattr(w, name, types.MethodType(getattr(KernelWriterAssembly, name), w))
    w.loopCounterName = lambda kernel, loopIdx: "LoopCounterL"
    w.strideRef = lambda tc, dim: ("constStride%s%s" % (tc, INDEX_CHARS[dim]) if constStride
                                   else sgpr("Stride%s%s" % (tc, INDEX_CHARS[dim])))
    w.sizeRef = lambda idx: sgpr("Size%s" % INDEX_CHARS[idx])
    return w


def _same_text(isa, emit_today, emit_now, cases):
    """Old targets: the same text and the same direct and flattened items."""
    _target(isa)
    for case in cases:
        today, now = emit_today(case), emit_now(case)
        assert str(now) == str(today), case
        assert _item_types(now) == _item_types(today), case


def _pass_text(isa, names, emit):
    """emit() between writes of the named SGPRs (4 apart from s64) and a read of s40, after the
    kernel pass that places s_delay_alu."""
    _target(isa)
    site = Module("site")
    for i, name in enumerate(names):
        site.add(RegSet("s", "sgpr" + name, 64 + 4 * i))
    for name in names:
        site.add(SMovB32(dst=sgpr(name), src=3))
    site.add(emit())
    site.add(SMulI32(dst=sgpr(TMP + 30), src0=sgpr(TMP), src1=sgpr(TMP + 1)))
    body = Module("body")
    body.add(site)
    kb = KernelBody("k")
    kb.setGprs(totalVgprs=64, totalAgprs=0, totalSgprs=128)
    kb.addBody(body)
    opt = rocIsaPassOption()
    opt.insertDelayAlu = True
    opt.getCycles = False
    rocIsaPass(kb, opt)
    return str(body)


def _same_after_pass(isa, names, emit_today, emit_now, cases):
    has_delay = bool(_target(isa).getAsmCaps().get("s_delay_alu", 0))
    texts = []
    for case in cases:
        texts.append(_pass_text(isa, names, lambda: emit_today(case)))
        assert _pass_text(isa, names, lambda: emit_now(case)) == texts[-1], case
    assert any("s_delay_alu" in t for t in texts) == has_delay


# GSUOn.graWorkGroup: (_GlobalAccumulation, AdaptiveGemmGSUA, SupportUserArgs, tail folding)
_GRA_CASES = [(acc, agsua, ua, tf) for acc in ("MultipleBuffer", "MultipleBufferSingleKernel")
              for agsua in (0, 1) for ua in (False, True) for tf in (False, True)]
_GRA_NAMES = ("GSU", "ArgType", "AddressD", "AddressTD", "WorkGroup1", "NumWorkGroups1",
              "GSULog2BpeC", "GSULog2BpeD", "SizesSum", "GSUSumIdx")


def _gra_case(case):
    acc, agsua, ua, tf = case
    kernel = _site_kernel(_cur_isa(), tf, _GlobalAccumulation=acc,
                          AdaptiveGemmGSUA=agsua, problemType={"SupportUserArgs": ua})
    return kernel, _site_writer(kernel)


def _gra_today(case):
    kernel, w = _gra_case(case)
    return _gra_work_group_today(None, w, kernel)


def _gra_now(case):
    kernel, w = _gra_case(case)
    return _gsu_on().graWorkGroup(w, kernel)


# GSUOn.computeLoadSrd: (tP, Sparse, MXScaleFormat, tail folding, constant unit stride); the
# expected depthUDiv. stmp s60:61 and tileStart s64:65 as the caller's tmp would be.
_SRD_TPS = {
    "A": ({"tensorChar": "A", "isSwizzled": False, "isA": True, "isB": False, "isM": False,
           "ia": [0, 3], "tlu": True}, 64),
    "B": ({"tensorChar": "B", "isSwizzled": False, "isA": False, "isB": True, "isM": False,
           "ia": [1, 3], "tlu": False}, 64),
    "A swizzled": ({"tensorChar": "A", "isSwizzled": True, "isA": True, "isB": False, "isM": False,
                    "ia": [0, 3], "tlu": False}, 64 * 16),
    "B swizzled": ({"tensorChar": "B", "isSwizzled": True, "isA": False, "isB": True, "isM": False,
                    "ia": [1, 3], "tlu": True}, 64 * 16),
    "MXSA": ({"tensorChar": "MXSA", "isSwizzled": False, "isA": False, "isB": False, "isM": False,
              "ia": [0, 3], "tlu": True}, None),
    "Metadata": ({"tensorChar": "Metadata", "isSwizzled": False, "isA": False, "isB": False,
                  "isM": True, "ia": [0, 3], "tlu": True}, 64 // 8),
}
_SRD_CASES = [c for tf in (False, True) for c in (
    ("A", 0, "NoSwizzle", tf, False), ("A", 0, "NoSwizzle", tf, True), ("B", 0, "NoSwizzle", tf, False),
    ("A swizzled", 0, "NoSwizzle", tf, False), ("B swizzled", 0, "NoSwizzle", tf, False),
    ("MXSA", 0, "HostPreSwizzle", tf, False), ("MXSA", 0, "NoSwizzle", tf, False),
    ("A", 1, "NoSwizzle", tf, False), ("Metadata", 1, "NoSwizzle", tf, False))]
_STMP, _TILE = TMP + 20, TMP + 24
_SRD_NAMES = ("GSU", "SizesSum", "LoopCounterL", "StrideAL", "StrideBL", "StrideMXSAL",
              "StrideMetadataL", "GSUSumIdx")


def _srd_case(case):
    name, sparse, mxfmt, tf, const = case
    kernel = _site_kernel(_cur_isa(), tf, MXScaleFormat=mxfmt,
                          problemType={"Sparse": sparse})
    return kernel, _site_writer(kernel, constStride=const), dict(_SRD_TPS[name][0])


def _srd_today(case):
    kernel, w, tP = _srd_case(case)
    return _compute_load_srd_today(None, w, kernel, tP, _STMP, _TILE)


def _srd_now(case):
    kernel, w, tP = _srd_case(case)
    return _gsu_on().computeLoadSrd(w, kernel, tP, _STMP, _TILE)


def _srd_factor(case):
    name, sparse, mxfmt = case[:3]
    if name == "A" and sparse:
        return 32
    if name == "MXSA":
        return 2 if mxfmt == "HostPreSwizzle" else 64
    return _SRD_TPS[name][1]


# TensorDataMover.gsuIterOffset (A, B, the shared tail-fold split, an MX scale) and
# GL2Prefetch.calculateGSUIterOffset: (tensor, tail folding); the result in s62.
_OFS_CASES = [(tc, tf) for tc in ("A", "B", "TF", "MXSA") for tf in (False, True)]
_OFS_NAMES = ("GSU", "SizesSum", "GSUSumIdx")


def _ofs_case(case):
    kernel = _site_kernel(_cur_isa(), case[1])
    return kernel, _site_writer(kernel)


def _tdm_today(case):
    kernel, w = _ofs_case(case)
    return _tdm_gsu_iter_offset_today(None, w, kernel, case[0], TMP + 22)


def _tdm_now(case):
    kernel, w = _ofs_case(case)
    return TensorDataMoverLoad().gsuIterOffset(w, kernel, case[0], TMP + 22)


def _gl2_today(case):
    kernel, w = _ofs_case(case)
    return _gl2_gsu_iter_offset_today(None, w, kernel, TMP + 22, ContinuousRegister(TMP + 23, 2))


def _gl2_now(case):
    kernel, w = _ofs_case(case)
    return GL2PrefetchLoad().calculateGSUIterOffset(w, kernel, TMP + 22, ContinuousRegister(TMP + 23, 2))


# KernelWriterAssembly.computeMetaDataSrd: (64-bit shadow limit, batched)
_META_CASES = [(limit64, batched) for limit64 in (False, True) for batched in (False, True)]
_META_NAMES = ("GSU", "SizesSum", "LoopCounterL", "WorkGroup0", "WorkGroup2", "SizeI", "SizeL",
               "SizeK", "StrideMetadataK", "ShadowLimitMetadata", "SrdMetadata", "AddressMetadata",
               "GSUSumIdx")


def _meta_case(case):
    limit64, batched = case
    kernel = _site_kernel(_cur_isa())
    w = _site_writer(kernel, use64bShadowLimit=limit64)
    indices = [0, 3, 2] if batched else [0, 3]
    tP = {"wg": "WorkGroup0", "mt": "MacroTile0", "ia": indices}
    return kernel, w, tP, indices


def _meta_today(case):
    kernel, w, tP, indices = _meta_case(case)
    return _compute_metadata_srd_today(w, kernel, tP, "Metadata", indices)


def _meta_now(case):
    kernel, w, tP, indices = _meta_case(case)
    return KernelWriterAssembly.computeMetaDataSrd(w, kernel, tP, "Metadata", indices)


# KernelWriterAssembly.remapWgSerial: (GlobalSplitU, earlyStop)
_REMAP_CASES = [(gsu, stop) for gsu in (0, 2, -1) for stop in (False, True)]
_REMAP_NAMES = ("GSU", "WorkGroup0", "WorkGroup1", "WorkGroup2", "NumWorkGroups0",
                "NumWorkGroups1", "SizesFree")


def _remap_case(case):
    kernel = _site_kernel(_cur_isa(), gsu=case[0])
    return kernel, _site_writer(kernel)


def _remap_today(case):
    kernel, w = _remap_case(case)
    return _remap_wg_serial_today(w, kernel, earlyStop=case[1])


def _remap_now(case):
    kernel, w = _remap_case(case)
    return KernelWriterAssembly.remapWgSerial(w, kernel, earlyStop=case[1])


_SITES_TODAY_NOW = {
    "graWorkGroup": (_gra_today, _gra_now, _GRA_CASES, _GRA_NAMES),
    "computeLoadSrd": (_srd_today, _srd_now, _SRD_CASES, _SRD_NAMES),
    "gsuIterOffset": (_tdm_today, _tdm_now, _OFS_CASES, _OFS_NAMES),
    "calculateGSUIterOffset": (_gl2_today, _gl2_now, _OFS_CASES, _OFS_NAMES),
    "computeMetaDataSrd": (_meta_today, _meta_now, _META_CASES, _META_NAMES),
    "remapWgSerial": (_remap_today, _remap_now, _REMAP_CASES, _REMAP_NAMES),
}


@pytest.mark.parametrize("site", sorted(_SITES_TODAY_NOW))
@pytest.mark.parametrize("isa", _OLD_ISAS)
def test_prologue_sites_text_unchanged_on_old_targets(isa, site):
    """Targets without StinkyTofu: every GSU split site and the 1D -> 3D decode print today's text
    with today's module nesting."""
    today, now, cases, _ = _SITES_TODAY_NOW[site]
    _same_text(isa, today, now, cases)


@pytest.mark.parametrize("site", sorted(_SITES_TODAY_NOW))
@pytest.mark.parametrize("isa", _DELAY_ISAS)
def test_prologue_sites_delay_alu_unchanged(isa, site):
    today, now, cases, names = _SITES_TODAY_NOW[site]
    _same_after_pass(isa, names, today, now, cases)


def _split_start_cases(gsus, ks):
    """(K, GSU, g): every g for small GSU, the edges around the remainder otherwise."""
    for gsu in gsus:
        for k in ks:
            gs = range(gsu) if gsu <= 8 else {0, 1, gsu // 2, gsu - 1}
            for g in gs:
                yield k, gsu, g


@pytest.mark.parametrize("tf,du", [(False, 1), (False, 64), (False, 96), (True, 16), (True, 128),
                                   (True, 256)])
def test_a1_split_start_on_gfx1250(tf, du):
    """GSUOn.splitStart: GSUSumIdx+1 = GSUC ? q*g + min(g, r) : g with q, r = numIter divmod
    (GSU & mask) and numIter = SizesSum / DU, rounded up with tail folding, exact for every u32 K.
    GSUWGMRR and the other flag bits are ignored; the inputs are left as they were."""
    _target(NEW)
    kernel = _site_kernel(NEW, tf, DepthU=du)
    w = _site_writer(kernel)
    prog = Program(_gsu_on().splitStart(w, kernel))
    mask = int(w.gsuMaskHex(kernel), 16)
    ks = _EDGES + _RANDOM[:40] + [M32 - i for i in range(du + 2)]
    for i, (k, gsu, g) in enumerate(_split_start_cases((1, 2, 3, 7, 8, 255, mask), ks)):
        n = -(-k // du) if tf else k // du
        q, r = divmod(n, gsu)
        for gsuc in (0, 1):
            regs = {"sGSU": gsu | gsuc << 15 | (i & 1) << 14, "sSizesSum": k, "sGSUSumIdx": g}
            out = prog.run(regs)
            assert out["s[sgprGSUSumIdx+1]"] == (q * g + min(g, r) if gsuc else g), (k, gsu, g, gsuc)
            assert all(out[key] == v for key, v in regs.items())


def test_a1_split_start_matches_todays_sites():
    """The shared start equals what each address site computed (its own (K + DU-1) >> log2 DU with
    tail folding, K >> log2 DU otherwise) for K <= 2^32 - DU; above, today's tail-fold sites wrap
    to numIter 0 and the shared start keeps the loop count's numIter, so the splits still tile it."""
    _target(NEW)
    for du in (16, 128):
        kernel = _site_kernel(NEW, True, DepthU=du)
        prog = Program(_gsu_on().splitStart(_site_writer(kernel), kernel))
        count = Program(_site_writer(kernel).calculateLoopNumIterGsu(kernel, "LoopCounterL",
                                                                     ContinuousRegister(TMP, 3)))
        log2du = du.bit_length() - 1
        for k in _up_to((1 << 32) - du, du) + [M32 - i for i in range(du - 1)]:
            n = _ceil_shift(k, log2du)
            for gsu in (1, 3, 7, 4095):
                q_site, r_site = divmod(_ceil_add(k, log2du), gsu)
                total = 0
                for g in sorted({0, 1, gsu - 1} & set(range(gsu))):
                    regs = {"sGSU": gsu | 0x8000, "sSizesSum": k, "sGSUSumIdx": g}
                    start = prog.run(regs)["s[sgprGSUSumIdx+1]"]
                    if k <= (1 << 32) - du:
                        assert start == q_site * g + min(g, r_site), (k, du, gsu, g)
                    else:
                        assert q_site == r_site == 0 and start == (n // gsu) * g + min(g, n % gsu)
                    iters = count.run({"sLoopCounterL": n, "sGSU": gsu | 0x8000,
                                       "sGSUSumIdx": g})["sLoopCounterL"]
                    if g == gsu - 1:
                        assert start + iters == n, (k, du, gsu)
                    total = start + iters
                assert total == n


def test_a1_loop_count_on_gfx1250():
    """calculateLoopNumIterGsu with udiv32: LoopCounterL = q + (g < r) and GSUSumIdx+1 = r (the
    tail loop's remainder) for every tested u32 numIter, GSU & mask in 1..4095 and g < GSU; no EXEC
    write."""
    _target(NEW)
    kernel = _site_kernel(NEW)
    w = _site_writer(kernel)
    module = w.calculateLoopNumIterGsu(kernel, "LoopCounterL", ContinuousRegister(TMP, 3))
    prog = Program(module)
    assert "exec" not in str(module) and len(prog) == 22
    for i, (n, gsu, g) in enumerate(_split_start_cases((1, 2, 3, 7, 255, 4095), _EDGES + _RANDOM[:60])):
        q, r = divmod(n, gsu)
        out = prog.run({"sLoopCounterL": n, "sGSU": gsu | (i & 3) << 14, "sGSUSumIdx": g})
        assert (out["sLoopCounterL"], out["s[sgprGSUSumIdx+1]"], out["sGSUSumIdx"]) == (
            q + (g < r), r, g), (n, gsu, g)


def test_a1_sites_copy_the_split_start_on_gfx1250():
    """gfx1250: the TDM and GL2 sites copy GSUSumIdx+1 in one s_mov_b32, computeLoadSrd and
    computeMetaDataSrd multiply it by their DepthU as today's two branches did, and graWorkGroup
    places splitStart last on its GSU > 1 path."""
    _target(NEW)
    for case in _OFS_CASES:
        for module in (_tdm_now(case), _gl2_now(case)):
            prog = Program(module)
            assert prog.opcodes() == ["s_mov_b32"] and "label" not in str(module), case
            assert prog.run({"s[sgprGSUSumIdx+1]": 77})["s%d" % (TMP + 22)] == 77
    rng = random.Random(41)
    for case in _SRD_CASES:
        prog = Program(_srd_now(case))
        assert "label" not in str(_srd_now(case))
        tlu, factor = _SRD_TPS[case[0]][0]["tlu"] and not case[4], _srd_factor(case)
        for _ in range(200):
            x, tile, stride = rng.getrandbits(32), rng.getrandbits(64), rng.getrandbits(32)
            regs = {"s[sgprGSUSumIdx+1]": x, "s%d" % _TILE: tile & M32, "s%d" % (_TILE + 1): tile >> 32}
            for tc in ("A", "B", "MXSA", "Metadata"):
                regs["sStride%sL" % tc] = stride
            out = prog.run(regs)
            off = x * factor
            if tlu:
                off = (off & M32) * stride
            got = out["s%d" % _TILE] | out["s%d" % (_TILE + 1)] << 32
            assert got == (tile + off) & ((1 << 64) - 1), case
    for case in _META_CASES:
        today = str(_meta_today(case))
        block = re.search(r"s_and_b32 s\d+, s\[sgprGSU\], 0x8000.*?label_GSUC_M_End:\n", today, re.S)
        mul = ("s_mul_hi_u32 s41, s[sgprGSUSumIdx+1], 64", "s_mul_i32 s40, s[sgprGSUSumIdx+1], 64")
        now = str(_meta_now(case))
        assert [l.split("//")[0].strip() for l in now.splitlines()] == [
            l.split("//")[0].strip() for l in
            (today[:block.start()] + "\n".join(mul) + "\n" + today[block.end():]).splitlines()]
    for case in _GRA_CASES:
        kernel, w = _gra_case(case)
        split = str(_gsu_on().splitStart(w, kernel))
        today = str(_gra_today(case))
        assert str(_gra_now(case)) == today.replace("s_branch label_GSU_End", split + "s_branch label_GSU_End")


@pytest.mark.parametrize("deferred", (False, True))
def test_a1_gl2_site_after_the_loop_count_on_gfx1250(deferred):
    """gfx1250: gl2PrefetchCalcAddr copies the split start in setupNewTile. Behind the first TDM
    load (deferGL2PrefetchCalcAddr) it runs after the loop count, which leaves its remainder in
    GSUSumIdx+1, so there it emits today's own start sequence."""
    _target(NEW)
    for tf in (False, True):
        kernel = _site_kernel(NEW, tf, problemType={"FusedA2A": ""})
        w = _site_writer(kernel)
        w.gl2PrefetchTpList = lambda kernel, tPA, tPB: []
        w.deferGL2PrefetchCalcAddr = lambda kernel: deferred
        now = KernelWriterAssembly.gl2PrefetchCalcAddr(w, kernel, None, None)
        ref = _site_writer(kernel)
        with ref.allocTmpSgpr(3, tag="gl2PrefetchCalcAddr_gsu") as tmp:
            args = (ref, kernel, tmp.idx, ContinuousRegister(tmp.idx + 1, 2))
            if deferred:
                want = _gl2_gsu_iter_offset_today(None, *args)
            else:
                want = GL2PrefetchLoad().calculateGSUIterOffset(*args)
                assert Program(want).opcodes() == ["s_mov_b32"]
                assert "s[sgprGSUSumIdx+1]" in str(want)
        assert [str(i) for i in now.flatitems()] == [str(i) for i in want.flatitems()], (deferred, tf)


@pytest.mark.parametrize("ulp", [-1, 0, 1])
def test_a3_decode_on_gfx1250(ulp):
    """remapWgSerial on gfx1250: two udiv32 whose remainders are idxWG01 and wg0, the same
    (wg0, wg1, wg2) as today's multiply-back for d = numWG0*numWG1*GSU != 0; no EXEC write."""
    _target(NEW)
    rng = random.Random(70 + ulp)
    for gsuArg in (0, 2):
        kernel = _site_kernel(NEW, gsu=gsuArg)
        w = _site_writer(kernel)
        module = KernelWriterAssembly.remapWgSerial(w, kernel, earlyStop=False)
        prog = Program(module)
        assert "exec" not in str(module) and len(prog) == (41 if gsuArg else 39)
        mask = int(w.gsuMaskHex(kernel), 16)
        for nwg0, nwg1, gsuIn in _a3_grids()[::3]:
            gsu = gsuIn & mask if gsuArg else 1  # the kernel reads GSU & mask, or no GSU
            d = mul(mul(nwg0, nwg1), gsu)
            if not d:
                continue
            for idx in {0, d - 1, d, rng.randrange(d), rng.getrandbits(32), M32}:
                out = prog.run({"sWorkGroup0": idx, "sNumWorkGroups0": nwg0, "sNumWorkGroups1": nwg1,
                                "sGSU": gsuIn | 0x8000}, rcp=_rcp_of_f32(ulp))
                assert (out["sWorkGroup0"], out["sWorkGroup1"], out["sWorkGroup2"]) == \
                    _decode_today(idx, nwg0, nwg1, gsu, ulp), (idx, nwg0, nwg1, gsu)


# A4 emitted: WorkGroupMappingAlgos.DefaultWGM per tile, with wgmReciprocals once before the
# persistent loop. _default_wgm_today is DefaultWGM before the hoist, verbatim: today's
# per-tile mapping (udiv32 three times on persistent kernels) and today's text everywhere.
def _default_wgm_today(writer, kernel, sgprWGM, wg0="WorkGroup0", wg1="WorkGroup1"):
    """Remap the tile coordinates in wg0/wg1 in place.

    ReuseAcrossPersistent passes scratch registers to learn which M-tile a tile
    it has not claimed yet will read; everyone else remaps WorkGroup0/1.
    """
    module = Module("graWGMCalc")
    module.addComment0("WGM Calculation")

    if clusterEnabled(kernel["ClusterDim"]):
      # The WG-unit WGM below never runs in a cluster kernel: the cluster remap already ordered the work-groups,
      # and only ClusterAIDRemap applies WGM, in cluster units, with tmpWGM (the decoded, signed WGM) as the band
      # height. So emit just that, and nothing when ClusterAIDRemap is off.
      if clusterRemapEnabled(kernel) or persistentClusterAIDRemap(kernel):
        tmpWGM = writer.sgprPool.checkOut(1, tag="DefaultWGM_tmpWGM")
        module.add(decodeWGM(kernel, tmpWGM, sgprWGM))
        module.add(ClusterAIDRemap(writer, kernel, tmpWGM, sgprWGM))
        writer.sgprPool.checkIn(tmpWGM)
      return module

    # We allocate a temp sgpr and keep sgpr[WGM] untouched.
    tmpWGM = writer.sgprPool.checkOut(1, tag="DefaultWGM_tmpWGM")
    module.add(decodeWGM(kernel, tmpWGM, sgprWGM))

    wgmLabel         = Label(label=writer.labels.getNameInc("WGM"), comment="")
    wgmLabelPositive = Label(label=writer.labels.getNameInc("WGMPositive"), comment="")

    module.add(SCmpGtI32(src0=sgpr(tmpWGM), src1=1, comment="WGM > 1 ?"))
    module.add(SCBranchSCC1(labelName=wgmLabelPositive.getLabelName(), comment="branch if WGM > 1"))
    # Persistent kernels decode a tile every iteration: use the EXEC-free divide
    # (TileDecode.udiv32), which also returns the remainder directly.
    exact = isPersistent(kernel)
    with writer.allocTmpSgprList(nums=[2,1,1], tag="DefaultWGM_tmpSgprInfoList") as tmpSgprInfoList:
        wgmDivisor = tmpSgprInfoList[0].idx
        wgmDivisor2 = tmpSgprInfoList[0].idx + 1
        blockId2 = tmpSgprInfoList[1].idx
        wgSerial2 = tmpSgprInfoList[2].idx
        wgmDivisorMagicNumber = tmpSgprInfoList[0].idx + 1
        wgmAbs = tmpWGM
        tmpVgpr = writer.vgprPool.checkOut(2, "udiv32") if exact else writer.vgprPool.checkOutAligned(4, 2, "div")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=4)

        # TODO: Unify this when sgpr is enough
        for wgmType in [True, False]: # Negative/Positive
            if wgmType:
                workgroupFirst = wg1
                workgroupSecond = wg0
                numWorkgroupsFirst = "NumWorkGroups1"
                numWorkgroupsSecond = "NumWorkGroups0"
            else:
                workgroupFirst = wg0
                workgroupSecond = wg1
                numWorkgroupsFirst = "NumWorkGroups0"
                numWorkgroupsSecond = "NumWorkGroups1"

            if not wgmType:
                module.add(wgmLabelPositive)
                module.add(SMovB32(dst=sgpr(wgmAbs), src=sgpr(tmpWGM), comment="WGM"))
            else:
                module.add(SCmpGeI32(src0=sgpr(tmpWGM), src1=0, comment="WGM >= 0 ?"))
                module.add(SCBranchSCC1(labelName=wgmLabel.getLabelName(), comment="branch if WGM >= 0"))
                module.add(SAbsI32(dst=sgpr(wgmAbs), src=sgpr(tmpWGM), comment="abs(WGM)"))
            if exact:
                # Scratch: the divisor pair is not live yet.
                module.add(udiv32(blockId2, wgSerial2, workgroupSecond, wgmAbs, tmpVgpr, wgmDivisor, comment="blockId = %s / WGM" % workgroupSecond))
            else:
                # note this overwrites blockId2+1
                module.add(scalarUInt24DivideAndRemainder(qReg=blockId2, dReg=workgroupSecond, divReg=wgmAbs, rReg=wgSerial2, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))
                module.add(SMulI32(dst=sgpr(wgSerial2), src0=sgpr(blockId2), src1=sgpr(wgmAbs), comment="quotient * non-magic divisor"))
                module.add(SSubU32(dst=sgpr(wgSerial2), src0=sgpr(workgroupSecond), src1=sgpr(wgSerial2), comment="%s=remainder"%workgroupSecond))
            module.add(SMulI32(dst=sgpr(wgSerial2), src0=sgpr(wgSerial2), src1=sgpr(numWorkgroupsFirst), comment="(wg1 %% WGM)*%s"%numWorkgroupsFirst))
            module.add(SAddU32(dst=sgpr(wgSerial2), src0=sgpr(wgSerial2), src1=sgpr(workgroupFirst), comment="wgSerial = wg0 + (wg1 %% WGM)*%s"%numWorkgroupsFirst))

            if exact:
                # Scratch: wgSerial already holds the first coordinate, which is rewritten below.
                module.add(udiv32(wgmDivisor, wgmDivisorMagicNumber, numWorkgroupsSecond, wgmAbs, tmpVgpr, workgroupFirst, comment="numFullBlocks = %s / WGM" % numWorkgroupsSecond))
            else:
                module.add(scalarUInt24DivideAndRemainder(qReg=wgmDivisor, dReg=numWorkgroupsSecond, divReg=wgmAbs, rReg=wgSerial2, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))
                module.add(SMulI32(dst=sgpr(wgmDivisor2), src0=sgpr(wgmAbs), src1=sgpr(wgmDivisor), comment="quotient * non-magic divisor"))
                module.add(SSubU32(dst=sgpr(wgmDivisorMagicNumber), src0=sgpr(numWorkgroupsSecond), src1=sgpr(wgmDivisor2), comment="%s=remainder"%numWorkgroupsSecond))
            module.add(SCmpEQU32(src0=sgpr(wgmDivisorMagicNumber), src1=0, comment="remainder == 0 ?"))
            module.add(SCMovB32(dst=sgpr(wgmDivisorMagicNumber), src=sgpr(wgmAbs), comment="remainder = WGM if remainder == 0"))

            module.add(SCmpGeU32(src0=sgpr(blockId2), src1=sgpr(wgmDivisor), comment="blockId >= numFullBlocks ?"))
            module.add(SCSelectB32(dst=sgpr(wgmDivisor), src0=sgpr(wgmDivisorMagicNumber), src1=sgpr(wgmAbs)))

            # For WGM >= 1
            # WorkGroup0 = wgSerial2 / wgmDivisor
            # WorkGroup1 = wgSerial2 - (wgmDivisor * WorkGroup0)
            if exact:
                # Scratch: the short-band size was folded into the divisor.
                module.add(udiv32(workgroupFirst, workgroupSecond, wgSerial2, wgmDivisor, tmpVgpr, wgmDivisorMagicNumber, comment="%s = wgSerial / divisor" % workgroupFirst))
            else:
                module.add(scalarUInt24DivideAndRemainder(qReg=workgroupFirst, dReg=wgSerial2, divReg=wgmDivisor, rReg=workgroupSecond, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
                module.add(SMulI32(dst=sgpr(workgroupSecond), src0=sgpr(workgroupFirst), src1=sgpr(wgmDivisor), comment="quotient * non-magic divisor"))
                module.add(SSubU32(dst=sgpr(workgroupSecond), src0=sgpr(wgSerial2), src1=sgpr(workgroupSecond), comment="%s=remainder"%workgroupSecond))
            module.add(SMulI32(dst=sgpr(blockId2), src0=sgpr(blockId2), src1=sgpr(wgmAbs), comment="blockId * WGM"))
            module.add(SAddU32(dst=sgpr(workgroupSecond), src0=sgpr(workgroupSecond), src1=sgpr(blockId2), comment="wg1 += blockId * WGM"))
            if wgmType:
                module.add(SBranch(wgmLabel.getLabelName()))

    module.add(wgmLabel)

    writer.sgprPool.checkIn(tmpWGM)
    tmpVgprRes = None
    writer.vgprPool.checkIn(tmpVgpr)

    return module


class _WgmWriter:
    """What DefaultWGM and wgmReciprocals read of the writer: labels, the register pools and
    the WGM reciprocals kept in SGPRs."""
    def __init__(self, start=60, kept=2):
        from rocisa.label import LabelManager
        self.wgmReciprocalSgprs = kept
        self.labels = LabelManager()
        self.vgprPool = RegisterPool(0, RegisterType.Vgpr, defaultPreventOverflow=False)
        self.sgprPool = RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=False)
        self.sgprPool.add(start, 40, "test")
        self.states = types.SimpleNamespace(WGMTransformLevels=-1)

    @contextmanager
    def allocTmpSgprList(self, nums, alignments=None, tag=""):
        idx = [self.sgprPool.checkOut(n, tag) for n in nums]
        yield [types.SimpleNamespace(idx=i, size=n) for i, n in zip(idx, nums)]
        for i in idx:
            self.sgprPool.checkIn(i)

    @contextmanager
    def allocTmpSgpr(self, num, alignment=None, tag=""):
        idx = self.sgprPool.checkOut(num, tag)
        yield types.SimpleNamespace(idx=idx, size=num)
        self.sgprPool.checkIn(idx)


def _wgm_kernel(strategy="StreamK", xcc=1, cluster=(1, 1), sfc=()):
    return {"TileProcessingStrategy": strategy, "WorkAssignment": "StaticGrid",
            "WorkGroupMappingXCC": xcc, "ClusterDim": list(cluster), "WavefrontSize": 32,
            "SpaceFillingAlgo": list(sfc), "PrefetchAcrossPersistent": 0}


def _wgm_field(wgm, xcc, high):
    """s[sgprWGM] holding wgm, with other bits set to high (the WGMXCC fields)."""
    if xcc == -1:
        return (wgm & 0x3FF) | (high << 10 & M32)
    return (wgm & 0xFFFF) | (high << 16 & M32)


def _wgm_ref(wg0, wg1, nwg0, nwg1, wgm):
    """DefaultWGM in exact math: bands of W = abs(WGM) along wg1 (WGM > 1) or wg0 (WGM < 0)."""
    if 0 <= wgm <= 1:
        return wg0, wg1
    first, second, nf, ns = (wg0, wg1, nwg0, nwg1) if wgm > 1 else (wg1, wg0, nwg1, nwg0)
    w = abs(wgm)
    block, r0 = divmod(second, w)
    serial = add(mul(r0, nf), first)
    nfull, rem = divmod(ns, w)
    div = (rem or w) if block >= nfull else w
    q, r = divmod(serial, div)
    first, second = q, add(r, mul(block, w))
    return (first, second) if wgm > 1 else (second, first)


@_cached
def _wgm_progs(xcc, wg0="WorkGroup0", wg1="WorkGroup1", kept=2):
    """(today's per-tile mapping, the setup, the per-tile mapping after it), as programs,
    with kept WGM reciprocals in SGPRs."""
    _target(NEW)
    kernel = _wgm_kernel(xcc=xcc)
    today = _default_wgm_today(_WgmWriter(), kernel, "WGM", wg0, wg1)
    w = _WgmWriter(kept=kept)
    return Program(today), Program(wgmReciprocals(w, kernel)), Program(DefaultWGM(w, kernel, "WGM", wg0, wg1))


def _wgm_both(xcc, wgm, high, nwg0, nwg1, tiles, ulp, kept=2):
    """Runs today's and the hoisted mapping on every tile; returns their (wg0, wg1) lists."""
    today, setup, now = _wgm_progs(xcc, kept=kept)
    rcp = _rcp_of_f32(ulp)
    regs = {"sWGM": _wgm_field(wgm, xcc, high), "sNumWorkGroups0": nwg0, "sNumWorkGroups1": nwg1}
    once = setup.run(regs, rcp=rcp)
    out = []
    for wg0, wg1 in tiles:
        a = today.run(dict(regs, sWorkGroup0=wg0, sWorkGroup1=wg1), rcp=rcp)
        b = now.run(dict(once, sWorkGroup0=wg0, sWorkGroup1=wg1), rcp=rcp)
        out.append(((a["sWorkGroup0"], a["sWorkGroup1"]), (b["sWorkGroup0"], b["sWorkGroup1"])))
    return out


@pytest.mark.parametrize("kept", [2, 1])
@pytest.mark.parametrize("ulp", [-1, 0, 1])
@pytest.mark.parametrize("xcc", [1, -1])
def test_a4_emitted_wgm_matches_today_small_grids(xcc, ulp, kept):
    """Setup once plus the hoisted per-tile mapping give today's (wg0, wg1) for every tile of
    small grids, both WGM signs, WGM 0 and 1, short and full last bands (n % W == 0), with both
    reciprocals kept and with WGMReciprocal alone."""
    rng = random.Random(42 + ulp + 3 * xcc)
    full = short = 0
    for wgm in list(range(-9, 10)) + [-40, 33]:
        for nwg0 in (1, 2, 3, 5, 7, 8, 13):
            for nwg1 in (1, 3, 8, 9):
                tiles = [(a, b) for a in range(nwg0) for b in range(nwg1)]
                ns = nwg1 if wgm > 1 else nwg0
                if abs(wgm) > 1:
                    full += ns % abs(wgm) == 0
                    short += ns % abs(wgm) != 0
                both = _wgm_both(xcc, wgm, rng.getrandbits(22), nwg0, nwg1, tiles, ulp, kept)
                for (a, b), t in zip(both, tiles):
                    assert a == b == _wgm_ref(t[0], t[1], nwg0, nwg1, wgm), (wgm, nwg0, nwg1, t)
    assert full > 20 and short > 100


@pytest.mark.parametrize("kept", [2, 1])
@pytest.mark.parametrize("ulp", [-1, 0, 1])
def test_a4_emitted_wgm_matches_today_large(ulp, kept):
    """W across the field (1..32768, 1..512 with WorkGroupMappingXCC == -1), large grids and any
    u32 grid, tiles at the edges of the last band and at random inside the grid."""
    rng = random.Random(50 + ulp)
    for i in range(300):
        xcc = -1 if i % 3 == 0 else 1
        top = 512 if xcc == -1 else 32768
        w = (1, 2, top, top - 1)[i % 4] if i < 8 else rng.randrange(1, top + 1)
        wgm = -w if i % 2 or w in (1, top) else w  # the field holds -top..top-1
        if i < 200:
            nwg0, nwg1 = rng.randrange(1, 1 << 16), rng.randrange(1, 1 << 16)
        else:
            nwg0, nwg1 = rng.randrange(1, 1 << 32), rng.randrange(1, 1 << 32)
        ns = nwg1 if wgm > 1 else nwg0
        last = (ns // w) * w
        edge = {s for s in (last, ns - 1, last - 1, last + w - 1) if 0 <= s < ns}
        tiles = {(0, 0), (nwg0 - 1, nwg1 - 1), (rng.randrange(nwg0), rng.randrange(nwg1))}
        tiles |= {((s, rng.randrange(nwg1)) if wgm < 0 else (rng.randrange(nwg0), s)) for s in edge}
        tiles = sorted(tiles)
        both = _wgm_both(xcc, wgm, rng.getrandbits(22), nwg0, nwg1, tiles, ulp, kept)
        for (a, b), t in zip(both, tiles):
            assert a == b == _wgm_ref(t[0], t[1], nwg0, nwg1, wgm), (xcc, wgm, nwg0, nwg1, t)


@pytest.mark.parametrize("kept", [2, 1])
def test_a4_emitted_wgm_scratch_coordinates(kept):
    """ReuseAcrossPersistent's peek remaps scratch SGPRs, not WorkGroup0/1."""
    today, setup, now = _wgm_progs(1, 90, 91, kept)
    for wgm in (-3, 4):
        regs = {"sWGM": wgm & 0xFFFF, "sNumWorkGroups0": 7, "sNumWorkGroups1": 10}
        once = setup.run(regs)
        for t in [(a, b) for a in range(7) for b in range(10)]:
            a = today.run(dict(regs, s90=t[0], s91=t[1]))
            b = now.run(dict(once, s90=t[0], s91=t[1]))
            assert (a["s90"], a["s91"]) == (b["s90"], b["s91"]) == _wgm_ref(t[0], t[1], 7, 10, wgm)


def test_a4_emitted_wgm_shape():
    """Per tile: no reciprocal, no VGPR, no EXEC write, 26 instructions a branch; once: two
    reciprocals, skipped for WGM 0 and 1, which then read neither reciprocal."""
    _target(NEW)
    kernel = _wgm_kernel()
    w = _WgmWriter()
    setup = wgmReciprocals(w, kernel)
    vgprs = w.vgprPool.size()
    per = DefaultWGM(w, kernel, "WGM")
    assert w.vgprPool.size() == vgprs
    lines = [l.split("//")[0].strip() for l in str(per).splitlines()]
    lines = [l for l in lines if l and not l.startswith("/*")]
    assert not [l for l in lines if l.startswith("v_") or "exec" in l]
    neg = lines[lines.index("s_abs_i32 s60, s60") + 1:lines.index("s_branch label_WGM")]
    pos = lines[lines.index("label_WGMPositive:") + 2:lines.index("label_WGM:")]
    assert len(neg) == len(pos) == 26
    assert str(setup).count("v_rcp_iflag_f32") == 2
    once = Program(setup)
    for wgm in (0, 1):
        regs = once.run({"sWGM": wgm, "sNumWorkGroups0": 5, "sNumWorkGroups1": 6})
        assert "sWGMReciprocal" not in regs and "sWGMLastBandReciprocal" not in regs
        out = Program(per).run(dict(regs, sWorkGroup0=3, sWorkGroup1=4))
        assert (out["sWorkGroup0"], out["sWorkGroup1"]) == (3, 4)


def _wgm_branch_lengths(per):
    """Instructions of DefaultWGM's two band branches (WGM < 0, WGM > 1). Not s_set_vgpr_msb,
    which gfx1250 prints before the first VALU after a VGPR bank change in print order."""
    lines = [l.split("//")[0].strip() for l in str(per).splitlines()]
    lines = [l for l in lines if l and not l.startswith(("/*", "s_set_vgpr_msb"))]
    neg = lines[lines.index("s_abs_i32 s60, s60") + 1:lines.index("s_branch label_WGM")]
    pos = lines[lines.index("label_WGMPositive:") + 2:lines.index("label_WGM:")]
    return lines, neg, pos


def test_a4_emitted_wgm_one_reciprocal_shape():
    """WGMReciprocal alone: once, one reciprocal, skipped for WGM 0 and 1; per tile 35
    instructions a branch, the band height's reciprocal made with the two VGPRs today's
    mapping checks out, WGMLastBandReciprocal neither set nor read."""
    _target(NEW)
    kernel = _wgm_kernel()
    w, wt = _WgmWriter(kept=1), _WgmWriter()
    setup = wgmReciprocals(w, kernel)
    per = DefaultWGM(w, kernel, "WGM")
    _default_wgm_today(wt, kernel, "WGM")
    assert (w.sgprPool.size(), w.vgprPool.size()) == (wt.sgprPool.size(), wt.vgprPool.size())
    assert w.vgprPool.size() == 2
    lines, neg, pos = _wgm_branch_lengths(per)
    assert len(neg) == len(pos) == 35
    assert [l for l in neg if l.startswith("v_rcp_iflag_f32")] and "exec" not in str(per)
    assert str(setup).count("v_rcp_iflag_f32") == 1 and str(per).count("v_rcp_iflag_f32") == 2
    assert "WGMLastBandReciprocal" not in str(setup) + str(per)
    once = Program(setup)
    for wgm in (0, 1):
        regs = once.run({"sWGM": wgm, "sNumWorkGroups0": 5, "sNumWorkGroups1": 6})
        assert "sWGMReciprocal" not in regs
        out = Program(per).run(dict(regs, sWorkGroup0=3, sWorkGroup1=4))
        assert (out["sWorkGroup0"], out["sWorkGroup1"]) == (3, 4)
    # Two SGPR temporaries once, and WGMReciprocal the only SGPR kept.
    written = set(once.run({"sWGM": 4, "sNumWorkGroups0": 5, "sNumWorkGroups1": 6})) - {"scc"}
    assert written == {"sWGM", "sNumWorkGroups0", "sNumWorkGroups1", "sWGMReciprocal", "s60", "s61", "v0", "v1"}


@pytest.mark.parametrize("xcc", [1, -1])
@pytest.mark.parametrize("strategy", ["StreamK", "DataParallel"])
def test_a4_no_reciprocal_kept_is_today(strategy, xcc):
    """With none kept a gfx1250 persistent kernel prints today's DefaultWGM (three udiv32, 65
    instructions a branch) and holds no WGM_RECIPROCALS."""
    _target(NEW)
    for wg in (("WorkGroup0", "WorkGroup1"), (54, 55)):
        today, now = Module("site"), Module("site")
        case = (strategy, xcc, wg)
        wt = _wgm_site(_default_wgm_today, case)(today)
        wn = _wgm_site(DefaultWGM, case, kept=0)(now)
        assert _text(now) == _text(today), case
        assert _item_types(now) == _item_types(today), case
        assert (wn.sgprPool.size(), wn.vgprPool.size()) == (wt.sgprPool.size(), wt.vgprPool.size())
    assert WGM_RECIPROCALS[:wgmReciprocalSgprs(_WgmWriter(kept=0), _wgm_kernel(strategy, xcc))] == ()
    _, neg, pos = _wgm_branch_lengths(DefaultWGM(_WgmWriter(kept=0), _wgm_kernel(strategy, xcc), "WGM"))
    assert len(neg) == len(pos) == 65


def test_a4_reciprocals_kept():
    """The writer's count on hoisting kernels, WGMLastBandReciprocal dropped first; none
    elsewhere whatever the writer asks for."""
    _target(NEW)
    kernel = _wgm_kernel()
    assert wgmReciprocalSgprs(types.SimpleNamespace(), kernel) == 2
    for kept, names in ((2, WGM_RECIPROCALS), (1, ("WGMReciprocal",)), (0, ())):
        assert WGM_RECIPROCALS[:wgmReciprocalSgprs(_WgmWriter(kept=kept), kernel)] == names
        assert wgmReciprocalSgprs(_WgmWriter(kept=kept), _wgm_kernel("None")) == 0
    _target(OLD)
    assert wgmReciprocalSgprs(_WgmWriter(), kernel) == 0


def test_a4_bands_need_the_tile_in_the_grid():
    """The band height is min(W, rows left from the band start): that needs wg < nwg along the
    bands, which every caller's tile decode gives (a remainder of nwg0 and of nwg0 * nwg1).
    Outside the grid today's and the hoisted mapping may differ."""
    today, setup, now = _wgm_progs(1)
    regs = {"sWGM": 4, "sNumWorkGroups0": 3, "sNumWorkGroups1": 8}  # two full bands
    once = setup.run(regs)
    a = today.run(dict(regs, sWorkGroup0=1, sWorkGroup1=9))
    b = now.run(dict(once, sWorkGroup0=1, sWorkGroup1=9))
    assert (a["sWorkGroup0"], a["sWorkGroup1"]) != (b["sWorkGroup0"], b["sWorkGroup1"])


def test_a4_hoist_targets():
    """Persistent kernels on gfx1250 without clusters or SpaceFillingAlgo; nothing elsewhere."""
    _target(NEW)
    assert hoistsWGMReciprocals(_wgm_kernel("StreamK"))
    assert hoistsWGMReciprocals(_wgm_kernel("DataParallel", xcc=-1))
    assert not hoistsWGMReciprocals(_wgm_kernel("None"))
    assert not hoistsWGMReciprocals(_wgm_kernel(cluster=(2, 1)))
    assert not hoistsWGMReciprocals(_wgm_kernel(sfc=["Hilbert"]))
    for isa in _OLD_ISAS:
        _target(isa)
        assert not hoistsWGMReciprocals(_wgm_kernel("StreamK"))
        assert not hoistsWGMReciprocals(_wgm_kernel("DataParallel"))


# Today's text: persistent (udiv32) and not (rocisa divide), WorkGroupMapping layouts, the
# coordinates of graWorkGroup and of the ReuseAcrossPersistent peek. SGPRs from s40, below the
# 64 the s_delay_alu pass is given.
_WGM_TEXT_CASES = [(s, x, wg) for s in ("None", "StreamK", "DataParallel") for x in (1, -1)
                   for wg in (("WorkGroup0", "WorkGroup1"), (54, 55))]


def _wgm_site(fn, case, kept=2):
    strategy, xcc, (wg0, wg1) = case
    def build(module):
        w = _WgmWriter(40, kept)
        module.add(fn(w, _wgm_kernel(strategy, xcc), "WGM", wg0, wg1))
        return w
    return build


def _text(module):
    """The text from a known VGPR bank state: gfx1250 prints s_set_vgpr_msb where it changes."""
    rocIsa.getInstance().setVgprMsb(-1)
    return str(module)


@pytest.mark.parametrize("isa", _OLD_ISAS + [NEW])
def test_a4_default_wgm_text_unchanged(isa):
    """Old targets print today's DefaultWGM for every kernel, gfx1250 for kernels that are not
    persistent: same text and nesting, and the same registers left in the pools."""
    _target(isa)
    for case in _WGM_TEXT_CASES:
        if isa == NEW and case[0] != "None":
            continue
        today, now = Module("site"), Module("site")
        wt, wn = _wgm_site(_default_wgm_today, case)(today), _wgm_site(DefaultWGM, case)(now)
        assert _text(now) == _text(today), case
        assert _item_types(now) == _item_types(today), case
        assert (wn.sgprPool.size(), wn.vgprPool.size()) == (wt.sgprPool.size(), wt.vgprPool.size())


_WGM_FRAME = ([("s", n) for n in ("WGM", "WorkGroup0", "WorkGroup1", "NumWorkGroups0", "NumWorkGroups1")],
              lambda: [SMovB32(dst=sgpr("WorkGroup0"), src=3), SMovB32(dst=sgpr("WorkGroup1"), src=4)],
              lambda: [SAddU32(dst=sgpr(10), src0=sgpr("WorkGroup0"), src1=sgpr("WorkGroup1"))])


@pytest.mark.parametrize("isa", _DELAY_ISAS)
def test_a4_default_wgm_delay_alu_unchanged(isa):
    _check_delay_alu(isa, _WGM_FRAME, lambda m, c: _wgm_site(_default_wgm_today, c)(m),
                     lambda m, c: _wgm_site(DefaultWGM, c)(m), _WGM_TEXT_CASES)
