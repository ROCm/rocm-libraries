# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""EXEC-free building blocks for decoding a persistent tile index.

The rocisa dividers correct their quotient under a partial EXEC mask, so nothing
that needs every lane (a WMMA) can be scheduled into them, and each correction
costs two VALU-to-EXEC waits. udiv32 is an exact divide with its Newton step
and corrections on the SALU instead: it writes no EXEC, takes no branch and
touches no memory.
"""

from rocisa.code import Module
from rocisa.container import sgpr, vgpr
from rocisa.instruction import SAbsI32, SAddU32, SBitcmp1B32, SCmpEQU32, SCmpGeU32, SCmpGtU32, \
    SCSelectB32, SMulHIU32, SMulI32, SSubBU32, SSubU32, \
    VCvtF32toU32, VCvtU32toF32, VMovB32, VMulF32, VRcpIFlagF32, VReadfirstlaneB32

def execFreeDecode(kernel):
    """Whether the persistent tile decode and WGM divide with udiv32: persistent
    kernels on gfx1250, where it is validated. Other targets keep the rocisa divide."""
    from ..ExecutionPolicy import isPersistent
    return isPersistent(kernel) and tuple(kernel["ISA"][:2]) == (12, 5)


# 2^32 - 512 as f32: keeps the scaled 1-ulp reciprocal estimate below 2^32 / d.
RCP_SCALE = "0x4f7ffffe"


def _reg(r):
    return r if not isinstance(r, (int, str)) else sgpr(r)


def urcp32(z, d, vTmp, sTmp, comment="", literal=False):
    """z = the refined 2^32 / d estimate udivz needs: the half of a divide that
    depends on the divisor only, so it can be computed once and away from the
    dividend. A scaled f32 reciprocal, then one integer Newton step on the SALU.

    vTmp names two VGPRs, or one with literal=True: the scale then rides in
    v_mul_f32 as a literal, which needs the hardware to interlock the TRANS
    result (gfx1250 does). sTmp is scratch; z, d and sTmp must be distinct.
    """
    assert len({str(z), str(d), str(sTmp)}) == 3, "urcp32 needs distinct z, d and scratch"
    tag = (comment + ": ") if comment else ""
    module = Module("urcp32 %s" % comment)
    z, d, t = _reg(z), _reg(d), _reg(sTmp)
    v0 = vgpr(vTmp)
    module.add(VCvtU32toF32(dst=v0, src=d, comment=tag + "f32(d)"))
    module.add(VRcpIFlagF32(dst=v0, src=v0, comment=tag + "1/d"))
    if literal:
        module.add(VMulF32(dst=v0, src0=RCP_SCALE, src1=v0, comment=tag + "2^32/d estimate"))
    else:
        v1 = vgpr(vTmp + 1)
        module.add(VMovB32(dst=v1, src=RCP_SCALE, comment="2^32 - 512"))
        module.add(VMulF32(dst=v0, src0=v1, src1=v0, comment=tag + "2^32/d estimate"))
    module.add(VCvtF32toU32(dst=v0, src=v0, comment=tag + "z = u32(2^32/d)"))
    # gfx942 and gfx950 need one wait state between a VALU write and a
    # v_readfirstlane of that VGPR; the independent -d supplies it.
    module.add(SMulI32(dst=t, src0=d, src1=-1, comment=tag + "-d"))
    module.add(VReadfirstlaneB32(dst=z, src=v0, comment=tag + "z"))
    module.add(SMulI32(dst=t, src0=t, src1=z, comment=tag + "-d*z"))
    module.add(SMulHIU32(dst=t, src0=z, src1=t, comment=tag + "mulhi(z, -d*z)"))
    module.add(SAddU32(dst=z, src0=z, src1=t, comment=tag + "z += mulhi(z, -d*z)"))
    return module


def udivz(q, r, n, d, z, sTmp, comment=""):
    """q = n / d and r = n % d from z = urcp32(d): SALU only.

    q = mulhi(n, z), r = n - q*d, then two corrections, each s_sub
    (SCC = r < d), s_cselect r, s_subb q -= -1 + SCC: the quotient and the
    remainder are fixed with one SCC and no compare. q, r and sTmp must be
    distinct and differ from n and d; z may be r (read first, then dead) and
    sTmp may be n when the caller no longer needs it (written only after n's
    last read).
    """
    for a in (q, r):
        assert a not in (n, d), "udiv destinations must not alias its inputs"
    assert q != z and sTmp not in (d, z), "udiv scratch must not alias the divisor or reciprocal"
    assert len({str(q), str(r), str(sTmp)}) == 3, "udiv needs distinct q, r and scratch"
    tag = (comment + ": ") if comment else ""
    module = Module("udivz %s" % comment)
    q, r, n, d, z, t = _reg(q), _reg(r), _reg(n), _reg(d), _reg(z), _reg(sTmp)
    module.add(SMulHIU32(dst=q, src0=n, src1=z, comment=tag + "q = mulhi(n, z)"))
    module.add(SMulI32(dst=r, src0=q, src1=d, comment=tag + "q*d"))
    module.add(SSubU32(dst=r, src0=n, src1=r, comment=tag + "r = n - q*d"))
    for _ in range(2):
        module.add(SSubU32(dst=t, src0=r, src1=d, comment=tag + "r - d, SCC = r < d"))
        module.add(SCSelectB32(dst=r, src0=r, src1=t, comment=tag + "r >= d: r -= d"))
        module.add(SSubBU32(dst=q, src0=q, src1=-1, comment=tag + "r >= d: q += 1"))
    return module


def udiv32(q, r, n, d, vTmp, sTmp, comment=""):
    """q = n / d and r = n % d, exact for any 32-bit n and nonzero d.

    The LLVM AMDGPU udiv32 expansion with its corrections on the SALU: urcp32
    into r, then udivz. d = 0 gives a garbage result, never a trap. vTmp names
    two VGPRs, sTmp one SGPR. q, r and sTmp must be distinct and differ from n
    and d; sTmp may be n when the caller no longer needs n.
    """
    for a in (q, r):
        assert a not in (n, d), "udiv32 destinations must not alias its inputs"
    assert sTmp != d, "udiv32 scratch must not alias the divisor"
    assert len({str(q), str(r), str(sTmp)}) == 3, "udiv32 needs distinct q, r and scratch"
    module = Module("udiv32 %s" % comment)
    module.add(urcp32(r, d, vTmp, q, comment))
    module.add(udivz(q, r, n, d, r, sTmp, comment))
    return module


def wgmSignBitTest(kernel, sgprWGM):
    """SCC = (decoded WGM < 0), read straight from the packed runtime field."""
    bit = 9 if kernel["WorkGroupMappingXCC"] == -1 else 15
    return SBitcmp1B32(src0=sgpr(sgprWGM), src1=bit, comment="WGM < 0 ?")


def wgmSetupParts(kernel, sgprWGM, regs, vTmp):
    """The tile-invariant half of the branch-free WGM remap, in three parts.

    regs = (a, nFirst, nFull, last, za, zl, nSecond). Leaves a = |WGM|, nFirst =
    the first dimension's workgroup count, nFull = nSecond / a, last = the short
    band's height (a when the band is full) and the reciprocals za = urcp32(a)
    and zl = urcp32(last), so the remap's divides are SALU only. nSecond is
    scratch; vTmp names two VGPRs (one per reciprocal, literal scale).

    Returns (decode, band, lastReciprocal), to be emitted in that order: a caller
    may put other work between them, so that work's SCC writes are not queued
    behind the reciprocals' VALU latency (the scheduler keeps SCC writes in
    program order).
    """
    from .WorkGroupMappingAlgos import decodeWGM
    a, nFirst, nFull, last, za, zl, nSecond = regs
    decode = Module("WGM setup: decode")
    decode.add(decodeWGM(kernel, a, sgprWGM))
    decode.add(SAbsI32(dst=sgpr(a), src=sgpr(a), comment="a = |WGM|"))
    decode.add(wgmSignBitTest(kernel, sgprWGM))
    decode.add(SCSelectB32(dst=sgpr(nFirst), src0=sgpr("NumWorkGroups1"), src1=sgpr("NumWorkGroups0"), comment="nFirst"))
    decode.add(SCSelectB32(dst=sgpr(nSecond), src0=sgpr("NumWorkGroups0"), src1=sgpr("NumWorkGroups1"), comment="nSecond"))
    band = Module("WGM setup: band")
    band.add(urcp32(za, a, vTmp, last, comment="1/a", literal=True))
    band.add(udivz(nFull, last, nSecond, a, za, nSecond, comment="nFull = nSecond / a"))
    band.add(SCmpEQU32(src0=sgpr(last), src1=0, comment="full last band?"))
    band.add(SCSelectB32(dst=sgpr(last), src0=sgpr(a), src1=sgpr(last), comment="last band height"))
    lastReciprocal = Module("WGM setup: short band reciprocal")
    lastReciprocal.add(urcp32(zl, last, vTmp + 1, nSecond, comment="1/last", literal=True))
    return decode, band, lastReciprocal


def wgmRemap(kernel, sgprWGM, wg0, wg1, setup, regs):
    """DefaultWGM on (wg0, wg1) in place, with s_cselect instead of branches.

    setup = (a, nFirst, nFull, last, za, zl) from wgmSetupParts, consumed here; regs
    = (swap, blk, serial, zb, sDiv) scratch. SALU only. Matches DefaultWGM's
    positive and negative bodies, including the short last band. |WGM| <= 1
    keeps the coordinates: wg0/wg1 are written only by the last two selects,
    and a divide by a in {0, 1} yields a discarded value, never a trap.
    """
    a, nFirst, nFull, last, za, zl = setup
    swap, blk, serial, zb, sDiv = regs
    module = Module("WGM remap (branch-free)")
    module.add(wgmSignBitTest(kernel, sgprWGM))
    module.add(SCSelectB32(dst=sgpr(swap), src0=sgpr(wg0), src1=sgpr(wg1), comment="second"))
    module.add(udivz(blk, serial, swap, a, za, sDiv, comment="blk = second / a"))
    module.add(SMulI32(dst=sgpr(serial), src0=sgpr(serial), src1=sgpr(nFirst), comment="(second % a) * nFirst"))
    module.add(wgmSignBitTest(kernel, sgprWGM))
    module.add(SCSelectB32(dst=sgpr(swap), src0=sgpr(wg1), src1=sgpr(wg0), comment="first"))
    module.add(SAddU32(dst=sgpr(serial), src0=sgpr(serial), src1=sgpr(swap), comment="serial = first + (second % a) * nFirst"))
    module.add(SCmpGeU32(src0=sgpr(blk), src1=sgpr(nFull), comment="blk in the short band?"))
    module.add(SCSelectB32(dst=sgpr(nFull), src0=sgpr(last), src1=sgpr(a), comment="band height"))
    module.add(SCSelectB32(dst=sgpr(zb), src0=sgpr(zl), src1=sgpr(za), comment="1/band height"))
    module.add(SMulI32(dst=sgpr(blk), src0=sgpr(blk), src1=sgpr(a), comment="blk * a"))
    module.add(udivz(nFirst, last, serial, nFull, zb, sDiv, comment="q = serial / band height"))
    module.add(SAddU32(dst=sgpr(last), src0=sgpr(last), src1=sgpr(blk), comment="r = serial % band height + blk * a"))
    module.add(wgmSignBitTest(kernel, sgprWGM))
    module.add(SCSelectB32(dst=sgpr(swap), src0=sgpr(last), src1=sgpr(nFirst), comment="remapped wg0"))
    module.add(SCSelectB32(dst=sgpr(serial), src0=sgpr(nFirst), src1=sgpr(last), comment="remapped wg1"))
    module.add(SCmpGtU32(src0=sgpr(a), src1=1, comment="|WGM| > 1 ?"))
    module.add(SCSelectB32(dst=sgpr(wg0), src0=sgpr(swap), src1=sgpr(wg0), comment="wg0 after WGM"))
    module.add(SCSelectB32(dst=sgpr(wg1), src0=sgpr(serial), src1=sgpr(wg1), comment="wg1 after WGM"))
    return module


def tileReciprocals(z1, z2, d1, vTmp, sTmp):
    """z1 = urcp32(nWG0 * nWG1), z2 = urcp32(nWG0): the tile decode's divisors,
    hoisted so the decode itself is SALU only. d1 is scratch; vTmp names two VGPRs."""
    module = Module("tile decode reciprocals")
    module.add(SMulI32(dst=sgpr(d1), src0=sgpr("NumWorkGroups0"), src1=sgpr("NumWorkGroups1"), comment="tiles per batch"))
    module.add(urcp32(z1, d1, vTmp, sTmp, comment="1/(nWG0*nWG1)", literal=True))
    module.add(urcp32(z2, "NumWorkGroups0", vTmp + 1, d1, comment="1/nWG0", literal=True))
    return module
