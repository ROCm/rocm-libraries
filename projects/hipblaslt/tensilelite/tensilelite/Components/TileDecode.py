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
from rocisa.instruction import SAddU32, SCSelectB32, SMulHIU32, SMulI32, SSubBU32, SSubU32, \
    VCvtF32toU32, VCvtU32toF32, VMovB32, VMulF32, VRcpIFlagF32, VReadfirstlaneB32

# 2^32 - 512 as f32: keeps the scaled 1-ulp reciprocal estimate below 2^32 / d.
RCP_SCALE = "0x4f7ffffe"


def _reg(r):
    return r if not isinstance(r, (int, str)) else sgpr(r)


def _name(r):
    return str(_reg(r))


def _tag(comment):
    return (comment + ": ") if comment else ""


def udiv32Reciprocal(z, d, vTmp, sTmp, comment=""):
    """SGPR z = a reciprocal of d (about 2^32 / d) that udiv32WithReciprocal divides by exactly.

    A scaled f32 reciprocal on the VALU, then one integer Newton step on the SALU.
    vTmp names two VGPRs, sTmp one SGPR; both are clobbered. z, d and sTmp must
    be distinct.
    """
    assert len({_name(z), _name(d), _name(sTmp)}) == 3, "udiv32Reciprocal needs distinct z, d, sTmp"
    tag = _tag(comment)
    module = Module("udiv32Reciprocal %s" % comment)
    v0, v1 = vgpr(vTmp), vgpr(vTmp + 1)
    z, d, t = _reg(z), _reg(d), _reg(sTmp)
    module.add(VCvtU32toF32(dst=v0, src=d, comment=tag + "f32(d)"))
    module.add(VRcpIFlagF32(dst=v0, src=v0, comment=tag + "1/d"))
    module.add(VMovB32(dst=v1, src=RCP_SCALE, comment="2^32 - 512"))
    module.add(VMulF32(dst=v0, src0=v1, src1=v0, comment=tag + "2^32/d estimate"))
    module.add(VCvtF32toU32(dst=v0, src=v0, comment=tag + "z = u32(2^32/d)"))
    # gfx942 and gfx950 need one wait state between a VALU write and a
    # v_readfirstlane of that VGPR; the independent -d supplies it.
    module.add(SSubU32(dst=t, src0=0, src1=d, comment=tag + "-d"))
    module.add(VReadfirstlaneB32(dst=z, src=v0, comment=tag + "z"))
    module.add(SMulI32(dst=t, src0=t, src1=z, comment=tag + "-d*z"))
    module.add(SMulHIU32(dst=t, src0=z, src1=t, comment=tag + "mulhi(z, -d*z)"))
    module.add(SAddU32(dst=z, src0=z, src1=t, comment=tag + "z += mulhi(z, -d*z)"))
    return module


def udiv32WithReciprocal(q, r, n, d, z, sTmp, comment=""):
    """q = n / d and r = n % d from z = udiv32Reciprocal(d), exact for any 32-bit n.

    q = mulhi(n, z), r = n - q*d, then two corrections; each is s_sub (SCC = r < d),
    s_cselect r, s_subb q -= -1 + SCC, so one SCC fixes both and no compare is
    needed. sTmp names one SGPR. q, r and sTmp must be distinct from each other
    and from n and d. z may be r; otherwise z must not be q or sTmp and is kept.
    """
    q_, r_, n_, d_, z_, t_ = (_name(a) for a in (q, r, n, d, z, sTmp))
    assert not {q_, r_, t_} & {n_, d_}, "udiv32WithReciprocal: q, r, sTmp must not alias n or d"
    assert len({q_, r_, t_}) == 3, "udiv32WithReciprocal needs distinct q, r and sTmp"
    assert z_ not in (q_, t_), "udiv32WithReciprocal: z may alias r, not q or sTmp"
    tag = _tag(comment)
    module = Module("udiv32WithReciprocal %s" % comment)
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

    The LLVM AMDGPU udiv32 expansion: udiv32Reciprocal (a scaled f32 reciprocal,
    one integer Newton step) into r with q as its scratch, then
    udiv32WithReciprocal (two quotient corrections). d = 0 gives a garbage result,
    never a trap. vTmp names two VGPRs, sTmp one SGPR. q, r and sTmp must be
    distinct from each other and from n and d; r holds the reciprocal until the
    remainder replaces it.
    """
    for a in (q, r, sTmp):
        assert a not in (n, d), "udiv32 destinations and scratch must not alias its inputs"
    assert len({str(q), str(r), str(sTmp)}) == 3, "udiv32 needs distinct q, r and scratch"
    module = Module("udiv32 %s" % comment)
    module.addModuleAsFlatItems(udiv32Reciprocal(r, d, vTmp, q, comment))
    module.addModuleAsFlatItems(udiv32WithReciprocal(q, r, n, d, r, sTmp, comment))
    return module

