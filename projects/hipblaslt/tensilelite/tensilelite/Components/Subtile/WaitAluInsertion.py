# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

################################################################################
# Post-schedule s_wait_alu insertion for the LR offset-swap RAW hazard.
#
# In SCHED_MODE 2 the LR swap's v_xor -> ds_read RAW on the offset VGPR is no
# longer guarded by hardware.  A wait is only needed when the read is too close
# to the swap: if MIN_MMA_BEFORE_LR_READ WMMAs separate them the v_xor has
# already retired, otherwise we insert one SWaitAlu(va_vdst=0).
#
#
################################################################################

from rocisa.code import Module
from rocisa.container import RegisterContainer
from rocisa.instruction import (
    Instruction, LocalReadInstruction, MFMAInstruction, MXMFMAInstruction,
    SNop, SWaitAlu, SWaitCnt, VPermB32, VXorB32,
)

# Number of WMMAs that must issue between a swap XOR and its dependent ds_read
# for the v_xor latency to be fully hidden (no s_wait_alu required).
# Conversative value based on s_wait_alu latency.
MIN_MMA_BEFORE_LR_READ = 4

_isMMA = lambda x: isinstance(x, (MFMAInstruction, MXMFMAInstruction))


def _vgprIndices(container):
  """Concrete VGPR indices a register operand covers, or empty for non-VGPRs."""
  if not isinstance(container, RegisterContainer) or container.regType != 'v':
    return ()
  return range(container.regIdx, container.regIdx + container.regNum)


def setMatrixReuse(module, writer, kernel, matrix):
  """Enable the gfx1250 WMMA matrix reuse hint for *matrix* ('a' or 'b').

  No-op unless gfx1250 (HasWmmaArbStallBit).  Mutates instructions in place.
  """
  assert matrix in ('a', 'b'), f"matrix must be 'a' or 'b', got {matrix!r}"
  if not writer.states.archCaps.get("HasWmmaArbStallBit", False):
    return module

  operand = matrix.lower()          # 'a' or 'b'
  flag    = f"reuse{matrix.upper()}" # 'reuseA' or 'reuseB'

  mmas = [inst for inst in module.flatitems() if _isMMA(inst)]
  for prev, cur in zip(mmas, mmas[1:]):
    cur_op  = getattr(cur, operand)
    prev_op = getattr(prev, operand)
    if tuple(_vgprIndices(cur_op)) and _vgprIndices(cur_op) == _vgprIndices(prev_op):
      setattr(prev, flag, True)
  return module


def insertLRSwapRawWaitAlu(module, writer, kernel):
  """Guard the LR offset-swap -> ds_read RAW hazard.

  For each swap window, if fewer than MIN_MMA_BEFORE_LR_READ WMMAs separate the
  swap XORs from the first dependent ds_read, insert one SWaitAlu(va_vdst=0)
  before that read (which validates all pending swaps).  No-op unless SCHED_MODE
  2 (HasWmmaArbStallBit) is active.  Returns a rebuilt Module; the input is left
  untouched.
  """
  # gfx1250 only
  if not writer.states.archCaps.get("HasWmmaArbStallBit", False):
    return module

  dirty = set()       # offset VGPR indices written by a swap-XOR, not yet drained
  mmaSinceSwap = 0    # WMMAs issued since the first un-drained swap XOR
  result = Module(module.name)

  for inst in module.flatitems():
    # Producer: a swap-XOR writes an LR offset VGPR.
    if isinstance(inst, VXorB32):
      if not dirty:
        mmaSinceSwap = 0
      dirty.update(_vgprIndices(inst.dst))
      result.add(inst)
      continue

    if dirty and _isMMA(inst):
      mmaSinceSwap += 1

    # Consumer: a ds_read whose address source is a swapped offset VGPR.
    if dirty and isinstance(inst, LocalReadInstruction):
      # DSLoad.getParams() -> [dst, addrSrc]; the address source is index 1.
      params = inst.getParams()
      addr = params[1] if len(params) > 1 else None
      if any(idx in dirty for idx in _vgprIndices(addr)):
        if mmaSinceSwap < MIN_MMA_BEFORE_LR_READ:
          result.add(SWaitAlu(va_vdst=0, comment="wait for LR offset swap to complete"))
        dirty.clear()

    result.add(inst)

  return result


def insertLRSwapWarWaitAlu(module, writer, kernel):
  """Guard the ds_read -> LR offset-swap WAR hazard (gfx1250 SCHED_MODE 2).

  A ds_read reads an LR offset VGPR (address, tracked by VM_VSRC); the swap
  v_xor then overwrites it.  Without the hardware interlock the xor can race
  ahead of that read, so wait before it.  We emit one SWaitAlu(vm_vsrc=0) at
  the first xor whose offset still has an undrained read; the full drain
  covers the rest of the block.  No-op off SCHED_MODE 2.
  """
  if not writer.states.archCaps.get("HasWmmaArbStallBit", False):
    return module

  # VGPR indices with an in-flight ds_read address use, not yet drained.
  pending = set()
  result = Module(module.name)
  for inst in module.flatitems():
    # Producer: a ds_read puts its address VGPR's read in flight on VM_VSRC.
    if isinstance(inst, LocalReadInstruction):
      params = inst.getParams()
      addr = params[1] if len(params) > 1 else None
      pending.update(_vgprIndices(addr))
      result.add(inst)
      continue

    # Drain: s_wait_dscnt 0 retires all in-flight DS (LDS) source reads, so the
    # offset reads are guaranteed complete and can no longer be clobbered.
    if isinstance(inst, SWaitCnt) and inst.dscnt == 0:
      pending.clear()
      result.add(inst)
      continue

    # Consumer: a swap v_xor that overwrites an offset VGPR with a pending read
    # is the WAR.  Drain once (covers every pending offset), then clear.
    if isinstance(inst, VXorB32) and any(idx in pending for idx in _vgprIndices(inst.dst)):
      result.add(SWaitAlu(vm_vsrc=0,
                          comment="wait for LR offset read before swap (WAR)"))
      pending.clear()

    result.add(inst)
  return result


# A VALU write of a VGPR and an MFMA that reads it need this many other
# instructions in between on gfx950 (CDNA4 ISA 7.6, "VOP3P-Matrix Opcodes
# Required NOPs": non-DLops VALU write VGPR -> V_MFMA* read VGPR, 2 waits; there
# is no forwarding path).  Kernel.py's initC keeps the same distance.
VALU_WRITE_TO_MFMA_READ_SLOTS = 2

SCALE_FIX_MFMA_WAIT_COMMENT = "scale fix-up -> MFMA: VALU write to MFMA read distance"


def vgprPermRegisters(inst):
  """(dst, src0, src1, selector) vgpr indices of a v_perm_b32 whose operands are all vgprs, else None.

  The form of a scale fix-up (InstructionEmitter.emit_scale_fix).  A
  v_perm_b32 with a literal selector (the MX 2D splat) has no register there,
  and an sgpr selector (the packing of the classic local read) can carry the
  same index as a selector vgpr.
  """
  if not isinstance(inst, VPermB32):
    return None
  params = inst.getParams()
  if not all(isinstance(p, RegisterContainer) and p.regType == 'v' for p in params):
    return None
  return tuple(p.regIdx for p in params)


def scaleFixRegisters(inst, selectorVgprs):
  """(dst, src0, src1) vgpr indices of a scale fix-up, or None when inst is not one.

  A scale fix-up is a v_perm_b32 on vgprs (vgprPermRegisters) whose selector
  is one of selectorVgprs; a v_perm_b32 of other code is not.
  """
  operands = vgprPermRegisters(inst)
  if operands is None or operands[3] not in selectorVgprs:
    return None
  return operands[:3]


def _instructionSlots(inst):
  """Slots an instruction contributes to a VALU-write -> MFMA-read distance."""
  if isinstance(inst, SNop):
    return int(inst.getParams()[0]) + 1
  return 1


def insertScaleFixMfmaWait(module, selectorVgprs):
  """Keep a scale fix-up VALU_WRITE_TO_MFMA_READ_SLOTS instructions ahead of the MFMA that reads it.

  The fix-up of an odd-tile scale register (v_perm_b32 with a selector of
  selectorVgprs, InstructionEmitter.emit_scale_fix) is placed in front of the
  register's first consumer, which can be the very next instruction.  Walking
  the final order of one loop section, an MFMA whose scale operand was fixed
  fewer than the required number of instructions earlier gets one s_nop for
  the missing slots (s_nop K counts K+1).  The count carries across labels,
  which is right for the fall-through and harmless otherwise.

  Only fix-ups are tracked, so a section without one is returned as it is:
  kernels with even wave tiles are not touched.  The caller runs it for
  gfx950 only.  Returns a rebuilt Module when it inserts anything, else the
  input.
  """
  items = list(module.flatitems())
  def isFix(inst):
    return scaleFixRegisters(inst, selectorVgprs) is not None
  if not any(isFix(inst) for inst in items):
    return module

  since = {}          # fixed register -> instructions emitted since its fix-up
  inserted = 0
  result = Module(module.name)
  for inst in items:
    if not isinstance(inst, Instruction):
      result.add(inst)
      continue
    if isinstance(inst, MXMFMAInstruction) and inst.mxsa is not None and inst.mxsb is not None:
      gaps = [since[r] for r in (inst.mxsa.regIdx, inst.mxsb.regIdx) if r in since]
      if gaps:
        missing = VALU_WRITE_TO_MFMA_READ_SLOTS - min(gaps)
        result.add(SNop(waitState=missing - 1, comment=SCALE_FIX_MFMA_WAIT_COMMENT))
        inserted += 1
        since = {}    # every tracked fix-up is now far enough from what follows
    result.add(inst)
    slots = _instructionSlots(inst)
    since = {r: n + slots for r, n in since.items() if n + slots < VALU_WRITE_TO_MFMA_READ_SLOTS}
    if isFix(inst):
      since[scaleFixRegisters(inst, selectorVgprs)[0]] = 0
  return result if inserted else module
