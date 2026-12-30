# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Instruction predicates and register, counter and reorder analysis shared by
the subtile schedulers, their passes and their checks."""

from rocisa.code import Label, TextBlock
from rocisa.instruction import (
    BranchInstruction, SAddCU32, SSubBU32, SCSelectB32, SCSelectB64, SCBranchSCC0, SCBranchSCC1, SWaitCnt, SBarrier,
    MFMAInstruction, MXMFMAInstruction, LocalReadInstruction, LocalWriteInstruction,
    GlobalReadInstruction, GlobalWriteInstruction, CommonInstruction, SMemLoadInstruction,
)


def _registerIndex(register):
    """Return a concrete VGPR index, or None for a symbolic/non-VGPR operand."""
    if register is None or getattr(register, "regType", None) != "v":
        return None
    index = getattr(register, "regIdx", None)
    return index if isinstance(index, int) else None


_isDsRead = lambda x: isinstance(x, LocalReadInstruction)
_isMfma = lambda x: isinstance(x, (MFMAInstruction, MXMFMAInstruction))
_isBufferLoad = lambda x: isinstance(x, GlobalReadInstruction)
_isBufferStore = lambda x: isinstance(x, GlobalWriteInstruction)
# _isBufferLoad also holds the scalar loads, which lgkmcnt counts; only these are counted by vmcnt.
_isVmemLoad = lambda x: _isBufferLoad(x) and not isinstance(x, SMemLoadInstruction)
_isWaitCnt = lambda x: isinstance(x, SWaitCnt)
_isM0Update = lambda x: isinstance(x, CommonInstruction) and hasattr(x, 'dst') and hasattr(x.dst, 'regType') and x.dst.regType == 'm'
# Typed op detection (see SWaitCntEx.isWaitGr / SBarrier) rather than matching
# substrings in the instruction comment, which is brittle to comment edits.
_isWaitGr = lambda x: _isWaitCnt(x) and getattr(x, "isWaitGr", False)
_isBarrier = lambda x: isinstance(x, SBarrier)
_isDtlLoad = _isBufferLoad
_isVALU = lambda x: isinstance(x, CommonInstruction) \
    and not isinstance(x, (GlobalReadInstruction, LocalReadInstruction)) \
    and hasattr(x, 'dst') and hasattr(x.dst, 'regType') \
    and x.dst.regType == 'v'


def vgprIndicesOrNone(register):
    """Concrete VGPR indices one operand covers: empty for anything but a VGPR, None for a named VGPR (index unknown).

    A VGPR named by a holder (a register allocated later) is a named VGPR too, so it returns None as well.
    """
    span = _registerSpan(register)
    if span is None or span[0] != "v":
        return range(0)
    if not isinstance(span[1], int) or getattr(register, "regName", None) is not None:
        return None
    return range(span[1], span[1] + span[2])


def _instructionVgprs(inst):
    """VGPR indices an instruction reads or writes."""
    found = []
    for name in ("a", "b", "mxsa", "mxsb", "acc", "acc2", "dst"):
        found.append(getattr(inst, name, None))
    srcs = getattr(inst, "srcs", None)
    if srcs:
        found.extend(srcs)
    if isinstance(inst, LocalReadInstruction):
        found.extend(inst.getParams())
    indices = set()
    for register in found:
        indices.update(vgprIndicesOrNone(register) or ())
    return indices


def _dsReadDstAddr(inst):
    """Destination and address operands of a ds_read."""
    params = list(inst.getParams())
    dst = params[0] if params else None
    addr = params[1] if len(params) > 1 else None
    return dst, addr


def _registerSpan(register):
    """Return (kind, start, count) for one register operand.

    A negative regIdx is a named scalar such as sgprSrdA. Those names do
    not share an integer range, so identity is the name's text, with any
    lane offset kept as "+N".
    """
    if register is None or isinstance(register, (int, float)):
        return None
    kind = getattr(register, "regType", None)
    if kind not in ("s", "v", "m"):
        return None
    count = getattr(register, "regNum", 1) or 1
    count = int(count) if isinstance(count, int) else 1
    index = getattr(register, "regIdx", None)
    if isinstance(index, int) and index >= 0:
        return (kind, index, count)
    name = getattr(register, "holderName", None)
    if not (isinstance(name, str) and name):
        # regName is a RegName, not a str; str() is its name plus "+N".
        name = getattr(register, "regName", None)
        name = str(name) if name is not None else ""
    if not name:
        return None
    return (kind, name, count)


def _spansOverlap(left, right) -> bool:
    if left is None or right is None or left[0] != right[0]:
        return False
    if isinstance(left[1], int) and isinstance(right[1], int):
        return left[1] < right[1] + right[2] and right[1] < left[1] + left[2]
    if isinstance(left[1], str) and isinstance(right[1], str):
        if left[1] == right[1]:
            return True
        # sgprSrdA+1 is a lane of the sgprSrdA block the load reads.
        return (
            right[1].startswith(left[1] + "+")
            or left[1].startswith(right[1] + "+")
        )
    return False


def _instructionRegisterSpans(inst):
    """Yield destination and source spans for a placed instruction."""
    dst = _registerSpan(getattr(inst, "dst", None))
    if dst is not None:
        yield "dst", dst
    sources = getattr(inst, "srcs", None)
    if sources:
        for src in sources:
            span = _registerSpan(src)
            if span is not None:
                yield "src", span
        return
    getParams = getattr(inst, "getParams", None)
    if getParams is None:
        return
    for value in getParams():
        span = _registerSpan(value)
        if span is not None:
            yield "src", span


_SCC_NEUTRAL_PREFIXES = (
    "SMov", "SWait", "SBarrier", "SNop", "SSetPrio", "SCBranch", "SBranch",
    "SLoad", "SStore", "SEndpgm", "SSleep", "SSet", "SGet")


def _writesScc(inst) -> bool:
    name = type(inst).__name__
    return (name.startswith("S") and not isinstance(inst, TextBlock)
            and not name.startswith(_SCC_NEUTRAL_PREFIXES))


def readsSccCarry(inst) -> bool:
    """A scalar carry or conditional select: it consumes the SCC an earlier
    scalar op produced, so the pair must not be split."""
    return isinstance(inst, (SAddCU32, SSubBU32, SCSelectB32, SCSelectB64))


def _readsScc(inst) -> bool:
    return readsSccCarry(inst) or isinstance(inst, (SCBranchSCC0, SCBranchSCC1))


def _isScalarAlu(inst) -> bool:
    """Scalar ALU that does not touch LDS, VMEM, or a wait."""
    if (isinstance(inst, TextBlock) or _isMfma(inst) or _isVALU(inst)
            or _isDsRead(inst) or _isBufferLoad(inst) or _isBarrier(inst)
            or _isM0Update(inst) or _isWaitCnt(inst)):
        return False
    if isinstance(inst, (SMemLoadInstruction, LocalWriteInstruction)):
        return False
    return isinstance(inst, CommonInstruction)


def _isCodeModule(inst) -> bool:
    return hasattr(inst, "setItems") and hasattr(inst, "flatitems")


def _lgkmCount(wait):
    """The LDS/scalar-load count an s_waitcnt waits for, or None when it does not wait on it."""
    if getattr(wait, "waitAll", False):
        return 0
    if wait.dscnt < 0 and wait.kmcnt < 0:
        return None
    return (0 if wait.dscnt < 0 else wait.dscnt) + (0 if wait.kmcnt < 0 else wait.kmcnt)


def _isFullLgkmDrain(inst) -> bool:
    """Whether inst waits until no ds_read or scalar load is outstanding."""
    return isinstance(inst, SWaitCnt) and _lgkmCount(inst) == 0


def _isPartialLgkmWait(inst) -> bool:
    """Whether inst waits on ds_reads or scalar loads and lets some stay outstanding."""
    return (isinstance(inst, SWaitCnt) and not _isFullLgkmDrain(inst)
            and (inst.dscnt > 0 or inst.kmcnt > 0))


def _incrementsLgkm(inst) -> bool:
    return isinstance(inst, (LocalReadInstruction, LocalWriteInstruction, SMemLoadInstruction))


def _mayIncrementLgkm(inst) -> bool:
    """Whether inst may count against lgkmcnt, including raw text the scheduler cannot read."""
    if isinstance(inst, TextBlock):
        return not _isComment(inst)
    return _incrementsLgkm(inst) or type(inst).__name__.startswith(
        ("DS", "SMem", "SLoad", "SBufferLoad", "SStore", "SAtomic", "SSendMsg"))


def _isBranch(inst):
    """Whether inst is a branch instruction, conditional or not."""
    return isinstance(inst, BranchInstruction)


def _isControlFlow(inst) -> bool:
    return isinstance(inst, (Label, BranchInstruction))


def _bodyLeaves(module):
    """(container, instruction) for every leaf of a nested module, in order."""
    out = []
    for inst in module.items():
        if _isCodeModule(inst):
            out.extend(_bodyLeaves(inst))
        else:
            out.append((module, inst))
    return out


def _vmCount(wait):
    """The VMEM count an s_waitcnt waits for, or None when it does not wait on it.

    gfx9 counts loads and stores on one vmcnt, so the two halves add up.
    """
    if getattr(wait, "waitAll", False):
        return 0
    if wait.vlcnt < 0 and wait.vscnt < 0:
        return None
    return max(wait.vlcnt, 0) + max(wait.vscnt, 0)


def _isSmem(inst) -> bool:
    """A scalar memory instruction."""
    return isinstance(inst, SMemLoadInstruction) or type(inst).__name__.startswith(
        ("SLoad", "SBufferLoad", "SStore", "SAtomic"))


def _issuedCounts(inst):
    """(lgkm, VMEM) counts inst may add, (None, None) for raw text.

    A scalar load adds one per dword, at most two; a FLAT op adds to both.
    """
    if isinstance(inst, TextBlock):
        return (0, 0) if _isComment(inst) else (None, None)
    name = type(inst).__name__
    if _isSmem(inst):
        return 2, 0
    if name.startswith("Flat"):
        return 1, 1
    vm = isinstance(inst, (GlobalReadInstruction, GlobalWriteInstruction)) or name.startswith(
        ("Buffer", "TBuffer", "Global", "Scratch"))
    return int(_mayIncrementLgkm(inst)), int(vm)


def _lgkmInFlightAfter(bound, inst):
    """Upper bound on the lgkm ops in flight once inst has issued.

    ``bound`` is the bound ahead of inst, None when unknown. A wait for N
    leaves at most N in flight, whatever was known before, except N = 15:
    the counter saturates there, so that wait never waits and says nothing.
    Each op adds what it can (_issuedCounts); a label, a branch or raw text
    leaves the count unknown. The passes that drop a local-read wait for
    retiring nothing all decide from this one bound.
    """
    if _isWaitCnt(inst):
        count = _lgkmCount(inst)
        if count is None or count >= _MAX_LGKM_COUNT:
            return bound
        return count if bound is None else min(bound, count)
    if _isControlFlow(inst):
        return None
    issued = _issuedCounts(inst)[0]
    if issued is None or bound is None:
        return None
    return bound + issued


def _operandsVisible(inst) -> bool:
    """Whether dst and srcs name every operand, so no hidden VCC or SGPR."""
    sources = getattr(inst, "srcs", None)
    if sources is None:
        return False
    dst = getattr(inst, "dst", None)
    return len(inst.getParams()) == len(sources) + (dst is not None)


def _mayReorder(first, second, scc=True) -> bool:
    """Whether second may issue ahead of first.

    Register spans, SCC unless scc is False, and the m0 a direct-to-LDS
    load reads order them. An MFMA only touches VGPRs and accumulators.
    """
    for inst in (first, second):
        if (not (_isMfma(inst) or _isDsRead(inst) or _isBufferLoad(inst))
                and not _operandsVisible(inst)):
            return False
    if _isMfma(first) or _isMfma(second):
        return not (_instructionVgprs(first) & _instructionVgprs(second))
    if scc and (_writesScc(first) and (_writesScc(second) or _readsScc(second))
                or _readsScc(first) and _writesScc(second)):
        return False

    def spans(inst):
        if not (_isDsRead(inst) or _isBufferLoad(inst)):
            found = list(_instructionRegisterSpans(inst))
        else:
            params = list(inst.getParams())
            found = [("dst", _registerSpan(params[0]))] if params else []
            found += [("src", _registerSpan(p)) for p in params[1:]]
            if _isBufferLoad(inst):
                found.append(("src", ("m", 0, 1)))
        return [(role, span) for role, span in found if span is not None]

    left, right = spans(first), spans(second)
    for roleA, a in left:
        for roleB, b in right:
            if "dst" in (roleA, roleB) and _spansOverlap(a, b):
                return False
    return True


def _isComment(inst) -> bool:
    if not isinstance(inst, TextBlock):
        return False
    return all(not line or line.startswith(("/*", "//")) and (
        line.startswith("//") or line.endswith("*/"))
        for line in (raw.strip() for raw in str(inst).splitlines()))


_MAX_LGKM_COUNT = 15
# More lgkm ops than this may be in flight; lgkmcnt(15) never waits, so a wait
# that must retire one of them uses at most 14.
_MAX_LGKM_WAIT = _MAX_LGKM_COUNT - 1
