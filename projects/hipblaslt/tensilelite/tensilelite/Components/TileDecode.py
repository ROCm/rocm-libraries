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

def execFreeDecode(kernel):
    """Whether the persistent tile decode and WGM divide with udiv32: persistent
    kernels on gfx1250, where it is validated. Other targets keep the rocisa divide."""
    from ..ExecutionPolicy import isPersistent
    return isPersistent(kernel) and tuple(kernel["ISA"][:2]) == (12, 5)


# 2^32 - 512 as f32: keeps the scaled 1-ulp reciprocal estimate below 2^32 / d.
RCP_SCALE = "0x4f7ffffe"


def _reg(r):
    return r if not isinstance(r, (int, str)) else sgpr(r)


def udiv32(q, r, n, d, vTmp, sTmp, comment=""):
    """q = n / d and r = n % d, exact for any 32-bit n and nonzero d.

    The LLVM AMDGPU udiv32 expansion: a scaled f32 reciprocal, one integer
    Newton step, and two quotient corrections. Each correction is
    s_sub (SCC = r < d), s_cselect r, s_subb q -= -1 + SCC, so the quotient and the
    remainder are fixed with one SCC and no compare. d = 0 gives a garbage
    result, never a trap. vTmp names two VGPRs, sTmp one SGPR. q, r and sTmp
    must be distinct from each other and from n and d; r holds the reciprocal
    until the remainder replaces it.
    """
    for a in (q, r, sTmp):
        assert a not in (n, d), "udiv32 destinations and scratch must not alias its inputs"
    assert len({str(q), str(r), str(sTmp)}) == 3, "udiv32 needs distinct q, r and scratch"
    tag = (comment + ": ") if comment else ""
    module = Module("udiv32 %s" % comment)
    v0, v1 = vgpr(vTmp), vgpr(vTmp + 1)
    q, r, n, d, t = _reg(q), _reg(r), _reg(n), _reg(d), _reg(sTmp)
    module.add(VCvtU32toF32(dst=v0, src=d, comment=tag + "f32(d)"))
    module.add(VRcpIFlagF32(dst=v0, src=v0, comment=tag + "1/d"))
    module.add(VMovB32(dst=v1, src=RCP_SCALE, comment="2^32 - 512"))
    module.add(VMulF32(dst=v0, src0=v1, src1=v0, comment=tag + "2^32/d estimate"))
    module.add(VCvtF32toU32(dst=v0, src=v0, comment=tag + "z = u32(2^32/d)"))
    # gfx942 and gfx950 need one wait state between a VALU write and a
    # v_readfirstlane of that VGPR; the independent -d supplies it.
    module.add(SSubU32(dst=q, src0=0, src1=d, comment=tag + "-d"))
    module.add(VReadfirstlaneB32(dst=r, src=v0, comment=tag + "z"))
    module.add(SMulI32(dst=q, src0=q, src1=r, comment=tag + "-d*z"))
    module.add(SMulHIU32(dst=q, src0=r, src1=q, comment=tag + "mulhi(z, -d*z)"))
    module.add(SAddU32(dst=r, src0=r, src1=q, comment=tag + "z += mulhi(z, -d*z)"))
    module.add(SMulHIU32(dst=q, src0=n, src1=r, comment=tag + "q = mulhi(n, z)"))
    module.add(SMulI32(dst=r, src0=q, src1=d, comment=tag + "q*d"))
    module.add(SSubU32(dst=r, src0=n, src1=r, comment=tag + "r = n - q*d"))
    for _ in range(2):
        module.add(SSubU32(dst=t, src0=r, src1=d, comment=tag + "r - d, SCC = r < d"))
        module.add(SCSelectB32(dst=r, src0=r, src1=t, comment=tag + "r >= d: r -= d"))
        module.add(SSubBU32(dst=q, src0=q, src1=-1, comment=tag + "r >= d: q += 1"))
    return module

