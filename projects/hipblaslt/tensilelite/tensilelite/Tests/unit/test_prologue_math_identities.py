# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The prologue/epilogue math functions compute what the kernels compute today.

A1..A13 name the findings of the prologue/epilogue survey (table A). Each rocisa math function
expands to today's sequence on a target that does not go through StinkyTofu (gfx950 here) and
to StinkyTofu's short sequence on gfx1250. Both expansions run through asm_interpreter on wide
input sets: today's must equal exact math for every input, the short one exact math and today's
inside its range, and a second test runs a counter-example outside the range. Identities
without a function (A3, A6, A11, A12, A13) compare u32 models of both sides. No GPU.
"""

import functools
import random
import shutil
import struct
from fractions import Fraction

import pytest

from asm_interpreter import Program
from rocisa import rocIsa
from rocisa.container import ContinuousRegister, sgpr, vgpr
from rocisa.functions import (isStinkyTofuTarget, scalarEvenSplitCount, scalarEvenSplitStart,
                              scalarStaticCeilDivideUInt31, scalarStaticIsEdgeTileFromOffsetUInt31,
                              scalarStaticIsEdgeTileUInt31, scalarStaticPaddedOffset,
                              vectorStaticAlignDown)
from tensilelite.Components.TileDecode import udiv32, udiv32Reciprocal, udiv32WithReciprocal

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
    return Program(scalarStaticCeilDivideUInt31(S("Q"), S("N"), divisor, ContinuousRegister(TMP, 1)))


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


@_cached
def _padded_prog(isa, s, log2b, p, c):
    _target(isa)
    return Program(scalarStaticPaddedOffset(S("O"), S("W"), s, 1 << log2b, p, i32(c), S("T")))


@_cached
def _align_prog(isa, alignment):
    _target(isa)
    return Program(vectorStaticAlignDown(V("Y"), V("X"), alignment, S("T")))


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
    expect = {  # name: (gfx1250, gfx950)
        "ceil 16": (["s_add_u32", "s_lshr_b32"], ["s_lshr_b32", "s_and_b32", "s_addc_u32"]),
        "ceil 1": (["s_mov_b32"], ["s_lshr_b32", "s_and_b32", "s_addc_u32"]),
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
        "align down": (["v_and_b32"], ["v_lshrrev_b32", "s_mov_b32", "v_mul_lo_u32"]),
    }
    for isa, which in ((NEW, 0), (OLD, 1)):
        got = {
            "ceil 16": _ceil_prog(isa, 16), "ceil 1": _ceil_prog(isa, 1),
            "edge 16": _edge_prog(isa, 16), "edge 96": _edge_prog(isa, 96),
            "edge 1": _edge_prog(isa, 1), "edge offset 16": _edge_prog(isa, 16, True),
            "start": _start_prog(isa), "count": _count_prog(isa),
            "count in place": _count_prog(isa, "Q"),
            "padded fold": _padded_prog(isa, 2048, 8, 16, 0),
            "padded fold + c": _padded_prog(isa, 2048, 8, 16, 4352),
            "padded general": _padded_prog(isa, 384, 8, 16, 0),
            "padded general + c": _padded_prog(isa, 384, 8, 16, 4352),
            "no padding": _padded_prog(isa, 384, 8, 0, 0),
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
    for divisor in (0, -4, 3, 96):
        with pytest.raises(RuntimeError, match="power of two|negative"):
            scalarStaticCeilDivideUInt31(S("Q"), S("N"), divisor, tmp1)
    for alignment in (0, -128, 3, 96):
        with pytest.raises(RuntimeError, match="power of two|negative"):
            vectorStaticAlignDown(V("Y"), V("X"), alignment, S("T"))
    for pad_block in (0, 3, 96):
        with pytest.raises(RuntimeError, match="power of two"):
            scalarStaticPaddedOffset(S("O"), S("W"), 2048, pad_block, 16, 0, S("T"))
    for mt in (0, -16):
        with pytest.raises(RuntimeError, match="macroTile"):
            scalarStaticIsEdgeTileUInt31(tmp4, S("WG"), S("NWG"), S("Size"), mt)
        with pytest.raises(RuntimeError, match="macroTile"):
            scalarStaticIsEdgeTileFromOffsetUInt31(tmp4, S("WgMt"), S("WG"), S("NWG"), S("Size"), mt)
    # Aliasing that one of the two expansions cannot take, and scratch that is too small.
    bad = [
        lambda: scalarStaticCeilDivideUInt31(S("Q"), S("Q"), 16, tmp1),
        lambda: scalarStaticCeilDivideUInt31(S(TMP), S("N"), 16, tmp1),
        lambda: scalarStaticIsEdgeTileUInt31(tmp2, S(TMP + 1), S("NWG"), S("Size"), 16),
        lambda: scalarStaticIsEdgeTileUInt31(tmp2, S("WG"), S("NWG"), S(TMP), 16),
        lambda: scalarStaticIsEdgeTileUInt31(tmp1, S("WG"), S("NWG"), S("Size"), 16),
        lambda: scalarStaticIsEdgeTileUInt31(tmp2, S("WG"), S("NWG"), S("Size"), 96),
        lambda: scalarStaticPaddedOffset(S("O"), S("W"), 384, 256, 16, 0, S("O")),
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
