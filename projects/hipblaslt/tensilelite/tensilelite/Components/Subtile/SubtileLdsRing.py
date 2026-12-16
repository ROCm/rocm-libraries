################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
################################################################################

"""Rotation of the subtile LDS staging ring.

The mainloop stages each prefetched K slice in its own LDS block and walks the
blocks in order.  At two blocks the walk is a single XOR against a precomputed
mask, which is why ``Solution.py`` rounds the block offset up to a power of two
at that depth.  Three or more blocks cannot use XOR -- the stride is a block
size, not a power-of-two-aligned bit -- so they carry a running base that is
incremented and wrapped.

Every LDS address the loop advances goes through here, so the write bases, the
scale write bases and the local-read offsets all stay on the same stage.
"""

from rocisa.code import Module
from rocisa.container import sgpr, vgpr
from rocisa.instruction import (
    SAddU32, SBfeU32, SCmpEQU32, SCmpGeU32, SCSelectB32, SMovB32, SMulI32,
    SSubU32, SXorB32, VAddU32, VXorB32,
)


def ldsRingDepth(kernel: dict) -> int:
  """Number of LDS stages the mainloop rotates through.

  Hand-built kernel dicts in the unit tests omit NumLdsBlk; they all describe
  the two-block layout that predates the ring.
  """
  return max(1, int(kernel.get("NumLdsBlk", 2)))


def ringSpan(writer, kernel) -> int:
  """Bytes from a stage's base to the same point one full revolution later."""
  return writer.ldsTotalSize * ldsRingDepth(kernel)


def initLdsRingSgpr(writer, module, base, tc, depth):
  """Build the per-tensor state ``advanceLdsRingSgpr`` consumes.

  At depth 2 that is the XOR mask between the two halves.  Deeper rings need
  only the exclusive upper bound: the wrap-back delta is a compile-time span,
  so the advance carries it as a literal rather than in a register.
  """
  swap = "Swap%s" % tc
  if depth <= 2:
    module.add(SAddU32(dst=sgpr(swap), src0=sgpr(base), src1=writer.ldsTotalSize, comment=""))
    module.add(SXorB32(dst=sgpr(swap), src0=sgpr(base), src1=sgpr(swap), comment=""))
    return
  module.add(SAddU32(dst=sgpr("RingWrap%s" % tc), src0=sgpr(base),
             src1=writer.ldsTotalSize * depth,
             comment="one past the last ring stage"))


def advanceLdsRingSgpr(writer, kernel, base, tc):
  """Step an SGPR LDS base to the next stage, wrapping at the top.

  Ordinarily that is one stage per load.  Under USO the write base carries the
  permutation instead: it moves by the same number of slices the SRD just
  moved, so a slice always lands in the copy its canonical index picks and the
  read side never learns that the loads were reordered.  Exactly
  which advance that is comes from the pointer update emitted just before
  it, through ``rlpNoteLdsStep``: the two must agree step for step.

  The advances are held reduced mod the depth, so they are forward moves and
  the wrap stays the one conditional subtract below.
  """
  module = Module()
  if ldsRingDepth(kernel) <= 2:
    module.add(SXorB32(dst=sgpr(base), src0=sgpr(base), src1=sgpr("Swap%s" % tc),
               comment=""))
    return module
  from .SubtileRlp import (rlpLdsFieldOperand, rlpPeriod, rlpTakeLdsStep,
                           rlpTensors, rlpUso)
  # A tensor loaded in canonical order stages in canonical order: the write
  # ring only carries the permutation for the tensors that take one.
  pick = None
  if rlpUso(kernel) and tc in rlpTensors(kernel):
    step, final = rlpTakeLdsStep(writer, tc)
    period = rlpPeriod(kernel)
    field = rlpLdsFieldOperand(step, period)
    pick = writer.sgprPool.checkOut(1, tag="rlpLdsStep_%s" % tc,
                                    preventOverflow=False)
    if final is not None:
      # Same test the SRD just made, on the same counter.  The two advances
      # differ only in which field of ``RlpLdsSteps`` they read, so the
      # select happens on the extract operand and one extract serves both.
      # The steady operand is moved in first because a select cannot carry
      # two literals, and ``s_mov_b32`` leaves SCC for the compare.
      module.add(SMovB32(dst=sgpr(pick), src=hex(field),
                 comment="%s: the steady step's field" % tc))
      module.add(SCmpEQU32(src0=sgpr("LoopCounterL"), src1=final,
                 comment="%s: advance that positions the last load?" % tc))
      module.add(SCSelectB32(dst=sgpr(pick),
                 src0=hex(rlpLdsFieldOperand(step, period, final=True)),
                 src1=sgpr(pick),
                 comment="%s: short final step, or the steady one" % tc))
      field = sgpr(pick)
    else:
      field = hex(field)
    module.add(SBfeU32(dst=sgpr(pick), src0=sgpr("RlpLdsSteps"), src1=field,
               comment="%s: stages this load's slice moves" % tc))
    module.add(SMulI32(dst=sgpr(pick), src0=sgpr(pick), src1=writer.ldsTotalSize,
               comment=""))
    inc, why = sgpr(pick), "ring stage of this load's slice"
  else:
    inc, why = writer.ldsTotalSize, "next ring stage"
  with writer.allocTmpSgpr(1) as tmpRes:
    tmp = tmpRes.idx
    module.add(SAddU32(dst=sgpr(base), src0=sgpr(base), src1=inc, comment=why))
    module.add(SSubU32(dst=sgpr(tmp), src0=sgpr(base), src1=ringSpan(writer, kernel),
               comment="candidate after wrap"))
    module.add(SCmpGeU32(src0=sgpr(base), src1=sgpr("RingWrap%s" % tc),
               comment="past the top?"))
    module.add(SCSelectB32(dst=sgpr(base), src0=sgpr(tmp), src1=sgpr(base), comment=""))
  if pick is not None:
    writer.sgprPool.checkIn(pick)
  return module


# Read-side rotation.
#
# Every local-read offset advances by the same amount each iteration, so the
# wrap decision is made once in scalar registers and all the vector offsets
# share it.  That keeps the per-offset cost at one VALU -- what the depth-2 XOR
# already cost -- however deep the ring is, and the scalar part is a fixed four
# instructions per iteration rather than four per offset.

def emitLrRingSwap(writer, kernel, tc, offsetVgprs, swapVgprs):
  """Step a tensor's local-read offsets to the next LDS ring stage.

  Both deltas are compile-time constants, so the stage counter only has to pick
  between them; ``s_mov`` does not write SCC, so the second select still reads
  the comparison above it.
  """
  module = Module()
  depth = ldsRingDepth(kernel)
  if depth <= 2:
    for off, swap in zip(offsetVgprs, swapVgprs):
      module.add(VXorB32(dst=vgpr(off), src0=vgpr(off), src1=vgpr(swap), comment=""))
    return module

  stage, delta = "LrStage%s" % tc, "LrDelta%s" % tc
  stride = writer.ldsTotalSize
  module.add(SAddU32(dst=sgpr(stage), src0=sgpr(stage), src1=1, comment="read ring stage"))
  module.add(SCmpGeU32(src0=sgpr(stage), src1=depth, comment="past the top?"))
  module.add(SCSelectB32(dst=sgpr(stage), src0=0, src1=sgpr(stage), comment=""))
  module.add(SMovB32(dst=sgpr(delta), src=stride, comment="step one stage"))
  module.add(SCSelectB32(dst=sgpr(delta), src0=hex((stride - stride * depth) & 0xFFFFFFFF),
             src1=sgpr(delta), comment="or wrap back to stage 0"))
  for off in offsetVgprs:
    module.add(VAddU32(dst=vgpr(off), src0=sgpr(delta), src1=vgpr(off), comment=""))
  return module


def initLrRingSgpr(writer, module, kernel, tc):
  """Zero a tensor's read-side stage counter.  No-op at depth 2 (XOR path)."""
  if ldsRingDepth(kernel) > 2:
    module.add(SMovB32(dst=sgpr("LrStage%s" % tc), src=0,
               comment="%s read ring starts at stage 0" % tc))
