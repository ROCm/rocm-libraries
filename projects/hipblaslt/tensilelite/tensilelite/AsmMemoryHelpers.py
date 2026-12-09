################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
# ies of the Software, and to permit persons to whom the Software is furnished
# to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
# PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
# CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
################################################################################

from rocisa import rocIsa
from rocisa.code import Module
from rocisa.container import DSModifiers, EXEC, MemTokenData, sgpr, vgpr
from rocisa.instruction import \
    DSStoreB8, DSStoreB16, DSStoreB32, DSStoreB64, DSStoreB128, \
    DSLoadU16, DSLoadB32, DSLoadB64, DSLoadB128, DSOrB32, SMovB32, SMovB64, SSchedulingFence, SWaitCnt, VMovB32

_BPS_TO_DS_STORE = {1: DSStoreB8, 2: DSStoreB16, 4: DSStoreB32, 8: DSStoreB64, 16: DSStoreB128}
_BPL_TO_DS_LOAD  = {2: DSLoadU16, 4: DSLoadB32, 8: DSLoadB64, 16: DSLoadB128}
# The byte widths dsStore takes: one DS store each, and 32 as two 16-byte stores.
DS_STORE_WIDTHS = frozenset(_BPS_TO_DS_STORE) | {32}

def dsStore(bps, dstAddr, src, ds, comment="", memToken=None):
    """Select and return a DSStore instruction by byte width (1/2/4/8/16/32).

    bps=32 (BF16 storeRemap with gwvw=16, fp32 with gwvw=8) has no native
    single-instruction store on this ISA. It is handled by Python-side
    splitting into two consecutive DSStoreB128 at offset / offset+16, using
    the lower / upper 4-dword halves of src.

    This split was introduced because rocisa's DSStoreB256 used to segfault
    in toString() when the source vgpr came in through `vgpr(intIdx, 8)` (the
    storeRemap path). That crash is fixed (see
    rocisa/test/test_instruction_render_copy.py), so DSStoreB256 is usable
    now. The split is kept because switching would change the emitted
    instructions (one composite store instead of two B128 stores, each with
    its own comment and mem token) and that has not been validated against
    generated kernels.
    Callers do `module.add(dsStore(...))`, which accepts either a single
    Instruction or a multi-instruction Module.
    """
    bps_int = int(bps)
    if bps_int == 32:
        srcLo = _halfWidthVgpr(src, shift=0)
        srcHi = _halfWidthVgpr(src, shift=4)
        dsLoOffset = ds.offset if ds is not None else 0
        dsHiOffset = dsLoOffset + 16
        dsLo = DSModifiers(offset=dsLoOffset)
        dsHi = DSModifiers(offset=dsHiOffset)
        instLo = DSStoreB128(dstAddr=dstAddr, src=srcLo, ds=dsLo,
                             comment=(comment + " (B256 lo)").strip())
        instHi = DSStoreB128(dstAddr=dstAddr, src=srcHi, ds=dsHi,
                             comment=(comment + " (B256 hi)").strip())
        if memToken is not None:
            instLo.setMemToken(memToken)
            instHi.setMemToken(memToken)
        mod = Module("dsStore_b256_split")
        mod.add(instLo)
        mod.add(instHi)
        return mod
    cls = _BPS_TO_DS_STORE.get(bps_int)
    assert cls, f"dsStore: unsupported bps={bps}"
    inst = cls(dstAddr=dstAddr, src=src, ds=ds, comment=comment)
    if memToken is not None:
        inst.setMemToken(memToken)
    return inst


def _halfWidthVgpr(src, shift):
    """Return a 4-dword (B128) vgpr whose start is shifted by `shift` dwords from
    `src`'s start. Used by dsStore() to split a B256 source into B128 halves.

    Works directly off the rocisa RegisterContainer fields (regIdx / regName)
    rather than parsing str(src). This avoids display-only artifacts of
    RegisterContainer.toString() that string parsing would trip on:
      - HasVgprMSB compensation suffix, e.g. "v[300-256:...]"
      - the "vgpr" prefix toString prepends to named registers, e.g.
        "v[vgprFoo+4:...]" (the stored regName.name is the bare "Foo"), which
        would double-prefix to "vgprvgprFoo" if fed back through vgpr().
    """
    regName = getattr(src, "regName", None)
    assert regName is not None or hasattr(src, "regIdx"), \
        f"_halfWidthVgpr: expected a rocisa RegisterContainer, got {type(src)!r}"
    if regName is not None:
        # Named register: bare base name + offset list (no display prefix).
        base = regName.name
        total = sum(regName.getOffsets()) + shift
        nameStr = base if total == 0 else f"{base}+{total}"
        return vgpr(nameStr, 4)
    # Numeric register: regIdx is the true (logical) index, no MSB artifact.
    return vgpr(int(src.regIdx) + shift, 4)

def dsLoad(bpl, dst, src, ds, comment="", memToken=None):
    """Select and return a DSLoad instruction by byte width (2/4/8/16)."""
    cls = _BPL_TO_DS_LOAD.get(int(bpl))
    assert cls, f"dsLoad: unsupported bpl={bpl}"
    inst = cls(dst=dst, src=src, ds=ds, comment=comment)
    if memToken is not None:
        inst.setMemToken(memToken)
    return inst

def _vgprOffset(base, n):
    """Compute base+n for vgpr offset, handling both str and int base."""
    if isinstance(base, str):
        return f"{base}+{int(n)}"
    return int(base + int(n))

def stinkyTofuSchedules(kernel):
    """Whether StinkyTofu reschedules the kernel. Only its pipeline consumes scheduling fences: elsewhere the
    instructions keep their emitted order, and a fence would reach the assembler. The subtile kernel body is emitted
    without that pipeline even with a StinkyTofu optimization level set."""
    return kernel.get("_StinkyTofuOptLevel") is not None and not kernel.get("UseSubtileImpl", False)

def ldsNoopAtomic(addrVgpr, zeroVgpr, saveExec, wavefrontSize, ldsAddr, memTokens, comment, fences):
    """The LDS no-op atomic: exactly six lanes OR 0 into one LDS dword.

    On ISA 12.5 (isLdsNoopAtomicIsa) s_wait_dscnt 0 alone does not order a DS store with a later tensor access of the
    same LDS bytes; this sequence followed by s_wait_dscnt 0 does, so the caller puts that wait before the tensor
    access. OR 0 leaves the dword as it is, so any dword of the kernel's LDS serves. memTokens names the LDS of that
    access, so the scheduler keeps the access after the OR. saveExec holds exec across the six lanes. For dword 0 one
    register can serve as both address and data (addrVgpr == zeroVgpr).

    StinkyTofu does not order exec writes against DS instructions, so where it schedules the kernel (fences, see
    stinkyTofuSchedules) scheduling fences keep every other DS store out of the six-lane window and the OR inside it.
    """
    assert zeroVgpr != addrVgpr or ldsAddr == 0, "one register is both address and data only for dword 0"
    mov = SMovB64 if wavefrontSize == 64 else SMovB32
    execSgprs = wavefrontSize // 32
    module = Module("LdsNoopAtomic")
    def fence(comment):
        if fences:
            module.add(SSchedulingFence(comment=comment))
    fence("no DS store into the six-lane window")
    module.add(mov(sgpr(saveExec, execSgprs), EXEC(), "save exec: %s" % comment))
    module.add(VMovB32(dst=vgpr(addrVgpr), src=hex(ldsAddr), comment="LDS dword of the no-op atomic"))
    if zeroVgpr != addrVgpr:
        module.add(VMovB32(dst=vgpr(zeroVgpr), src=0, comment="OR 0 leaves the dword as it is"))
    module.add(mov(EXEC(), hex(0x3f), "exactly six lanes"))
    fence("the OR after the six-lane exec")
    dsOr = DSOrB32(dstAddr=vgpr(addrVgpr), src=vgpr(zeroVgpr), comment="LDS no-op atomic after the DS stores")
    dsOr.setMemToken(MemTokenData(sorted(memTokens)))
    module.add(dsOr)
    fence("the OR before exec is restored")
    module.add(mov(EXEC(), sgpr(saveExec, execSgprs), "restore exec"))
    fence("nothing ahead of the exec restore")
    return module

def ldsMemTokens(states):
    """Every LDS memory token of the kernel, for a no-op atomic whose following tensor loads can write any LDS buffer."""
    tokens = set(range(states.numLDSBlk)) | {states.memTokenLdsBufferMeta, states.memTokenEpilogue}
    tokens.update(token for row in states.memTokenLdsSplit for token in row)
    if getattr(states, "dcpTokenGate", False):
        tokens.update(token for row in states.memTokenLdsDcp.values() for token in row)
    return tokens

def isLdsNoopAtomicIsa(kernel):
    """Whether the kernel's ISA takes the LDS no-op atomic (ldsNoopAtomic): ISA 12.5, the gfx125x targets. Every
    placement of the no-op atomic checks it: the TDM store and the TDM load of C of a TDMStoreInst kernel, and the
    placements of isTensorLoadNoopAtomic."""
    return bool(rocIsa.getInstance().getArchCaps()["NeedsLdsNoopAtomic"])

def isTensorLoadNoopAtomic(kernel):
    """Whether each wave runs the LDS no-op atomic ahead of tensor loads into LDS, before the persistent loop and at the
    persistent tile handoff: in a TDMStoreInst kernel on ISA 12.5 (isLdsNoopAtomicIsa) that loads A, B or the sparse
    metadata with tensor loads. With buffer loads the first tensor access of a tile is the TDM load of C or a TDM store,
    which have no-op atomics of their own."""
    return bool(kernel.get("TDMStoreInst") and isLdsNoopAtomicIsa(kernel) and (
        kernel.get("enableTDMA") or kernel.get("enableTDMB") or kernel.get("enableTDMMetadata")))

def tensorLoadNoopAtomic(writer, kernel, comment, wait=True):
    """The LDS no-op atomic ahead of tensor loads into LDS (isTensorLoadNoopAtomic). Before the persistent loop LDS can
    still hold DS stores of the work-group that ran before; at the tile handoff it can hold those of the tile that ends,
    on every path, including a tile that ends without a TDM store. The OR goes to LDS dword 0 and names every LDS memory
    token of the kernel, since the tensor loads that follow can write any LDS buffer. s_wait_dscnt 0 completes it: its
    own, or with wait=False the caller's next one."""
    module = Module("TensorLoadNoopAtomic")
    addr = writer.vgprPool.checkOut(1, "TensorLoadNoopAtomic")
    with writer.allocTmpSgpr(kernel["WavefrontSize"] // 32, tag="TensorLoadNoopAtomic exec") as saveExec:
        module.add(ldsNoopAtomic(addr, addr, saveExec.idx, kernel["WavefrontSize"], 0, ldsMemTokens(writer.states),
                                 comment, stinkyTofuSchedules(kernel)))
    writer.vgprPool.checkIn(addr)
    if wait:
        module.add(SWaitCnt(dscnt=0, comment="no-op atomic done before tensor loads write LDS"))
    return module
