# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Advancing the subtile LDS buffers.

Every operand (data A/B, MX scales A/B) keeps one LDS write base (an SGPR) and one set of LDS read
offsets (VGPRs).  Moving them on to the next of the kernel's NumLdsBlk buffers is emitted here and
nowhere else, so the buffer count has a single owner.

Two buffers are a toggle: XOR the base with a mask that holds the difference between the two buffer
addresses (``base ^ (base + ldsTotalSize)``).

Three buffers (PrefetchGlobalRead 3) are a rotation: each operand and direction keeps a phase SGPR
holding the byte offset of its current buffer from its first one (0, S, 2S for a buffer stride S), and the
write side moves its base by the change of the phase.  The read side keeps no scalar state: it keeps a copy of
every read offset at the first buffer and a scratch register next to it (the swap registers of the toggle,
twice as many) and advances an offset by S, or back by 2S from the last buffer, in vector registers.
"""

from rocisa.code import Module
from rocisa.instruction import (SAddU32, SCmpEQU32, SCSelectB32, SMovB32, SSubU32, SXorB32, VAddU32, VLShiftLeftB32, VMinI32,
                              VMovB32, VSubU32, VXorB32)
from rocisa.container import sgpr, vgpr

TOGGLED_LDS_BUFFERS = 2
ROTATED_LDS_BUFFERS = 3


def _numLdsBlk(kernel):
  return kernel["NumLdsBlk"]


def rotatesLdsBuffers(kernel):
  """Is the buffer advance a rotation through three buffers rather than a two-buffer toggle?"""
  return _numLdsBlk(kernel) == ROTATED_LDS_BUFFERS


def checkLdsBufferCount(kernel):
  """Refuse a buffer count that the emission cannot step through."""
  numLdsBlk = _numLdsBlk(kernel)
  assert numLdsBlk <= ROTATED_LDS_BUFFERS, \
      "subtile LDS buffers: %d buffers requested, only up to %d are supported" % (numLdsBlk, ROTATED_LDS_BUFFERS)


def _checkToggle(kernel):
  """Refuse the toggle emitters for a kernel that rotates through its buffers."""
  checkLdsBufferCount(kernel)
  assert not rotatesLdsBuffers(kernel), \
      "subtile LDS buffers: %d buffers cannot be toggled, use the buffer rotation" % _numLdsBlk(kernel)


def writePhaseName(tc):
  return "LdsWritePhase%s" % tc


def swapMaskName(tc):
  return "Swap%s" % tc


def lrSwapCount(kernel, numOffsets):
  """VGPRs an operand with numOffsets read offsets keeps beside them: a swap mask each, or a first-buffer copy and a scratch each."""
  return numOffsets * (2 if rotatesLdsBuffers(kernel) else 1)


def rotationSgprNames(tcs):
  """The SGPRs a rotating kernel keeps for operands tcs: a write phase each, where the toggle keeps a swap mask."""
  return [writePhaseName(tc) for tc in tcs]


def _rotatePhase(phase, bufferStride):
  """Move the phase SGPR to the next buffer, wrapping after the last one.  Leaves SCC set on a wrap."""
  module = Module()
  module.add(SAddU32(dst=sgpr(phase), src0=sgpr(phase), src1=bufferStride, comment="next buffer offset"))
  module.add(SCmpEQU32(src0=sgpr(phase), src1=bufferStride * ROTATED_LDS_BUFFERS, comment="past the last buffer?"))
  module.add(SCSelectB32(dst=sgpr(phase), src0=0, src1=sgpr(phase), comment="wrap to the first buffer"))
  return module


def advanceWriteBase(kernel, base, swapMask, comment=""):
  """Point an SGPR LDS write base (or TDM LDS address) at the other of its two buffers."""
  _checkToggle(kernel)
  return SXorB32(dst=sgpr(base), src0=sgpr(base), src1=sgpr(swapMask), comment=comment)


def advanceReadOffset(kernel, offset, swapMask, comment=""):
  """Point a VGPR LDS read offset at the other of its two buffers."""
  _checkToggle(kernel)
  return VXorB32(dst=vgpr(offset), src0=vgpr(offset), src1=vgpr(swapMask), comment=comment)


def advanceWriteBuffer(kernel, tc, bufferStride, comment=""):
  """Point operand tc's SGPR LDS write base at its next buffer.

  The two-buffer toggle XORs with the operand's swap mask (swapMaskName); the rotation uses bufferStride,
  the distance between two buffers, and its phase SGPR (writePhaseName).
  """
  base = "LocalWriteBaseAddr%s" % tc
  if not rotatesLdsBuffers(kernel):
    return advanceWriteBase(kernel, base, swapMaskName(tc), comment)
  phase = writePhaseName(tc)
  module = Module()
  module.add(SSubU32(dst=sgpr(base), src0=sgpr(base), src1=sgpr(phase), comment="leave the current buffer"))
  module.add(_rotatePhase(phase, bufferStride))
  module.add(SAddU32(dst=sgpr(base), src0=sgpr(base), src1=sgpr(phase), comment=comment or "enter the next buffer"))
  return module


def advanceReadBuffer(kernel, tc, offsets, spareRegs, bufferStride):
  """Point every VGPR LDS read offset of operand tc at its next buffer.

  spareRegs are the VGPRs kept beside the offsets (lrSwapCount of them).  The toggle uses one swap mask
  per offset.  The rotation uses a first-buffer copy per offset, then a scratch register per offset, and
  bufferStride, the distance between two buffers.
  """
  module = Module()
  if not rotatesLdsBuffers(kernel):
    for offset, swapMask in zip(offsets, spareRegs):
      module.add(advanceReadOffset(kernel, offset, swapMask))
    return module
  count = len(offsets)
  for offset, firstBuffer, scratch in zip(offsets, spareRegs[:count], spareRegs[count:]):
    # With rel the distance from the first buffer, the next one is min(rel + S, 4 * (2S - rel)) in signed
    # arithmetic: the second term is 0 on the last buffer and above the first term elsewhere.  Only
    # constants of a VOP2 instruction are used, as gfx9 has no literal operands in VOP3.
    module.add(VSubU32(dst=vgpr(scratch), src0=vgpr(firstBuffer), src1=vgpr(offset), comment="minus the distance from the first buffer"))
    module.add(VSubU32(dst=vgpr(offset), src0=bufferStride, src1=vgpr(scratch), comment="next buffer"))
    module.add(VAddU32(dst=vgpr(scratch), src0=2 * bufferStride, src1=vgpr(scratch), comment="distance to the last buffer"))
    module.add(VLShiftLeftB32(dst=vgpr(scratch), shiftHex=2, src=vgpr(scratch), comment="wrap candidate"))
    module.add(VMinI32(dst=vgpr(offset), src0=vgpr(offset), src1=vgpr(scratch), comment="wrap after the last buffer"))
    module.add(VAddU32(dst=vgpr(offset), src0=vgpr(offset), src1=vgpr(firstBuffer), comment="back to an address"))
  return module


def initWriteSwapMask(kernel, module, swapMask, base, ldsTotalSize, addComment="", xorComment=""):
  """Build the SGPR mask that toggles the write base between its two buffers."""
  _checkToggle(kernel)
  module.add(SAddU32(dst=sgpr(swapMask), src0=sgpr(base), src1=ldsTotalSize, comment=addComment))
  module.add(SXorB32(dst=sgpr(swapMask), src0=sgpr(base), src1=sgpr(swapMask), comment=xorComment))


def initReadSwapMask(kernel, module, swapMask, offset, ldsTotalSize, comment=""):
  """Build the VGPR mask that toggles a read offset between its two buffers.

  ldsTotalSize is the buffer stride as an operand: an SGPR or VGPR holding it, or the constant.
  """
  _checkToggle(kernel)
  module.add(VAddU32(dst=vgpr(swapMask), src0=vgpr(offset), src1=ldsTotalSize, comment=comment))
  module.add(VXorB32(dst=vgpr(swapMask), src0=vgpr(offset), src1=vgpr(swapMask), comment=comment))


def initWriteBuffer(kernel, module, tc, base, ldsTotalSize, addComment="", xorComment=""):
  """Set up operand tc's write base to advance through its buffers, starting at the first one.

  Only the toggle uses base and ldsTotalSize (the buffer stride), to build the operand's swap mask.
  """
  if not rotatesLdsBuffers(kernel):
    initWriteSwapMask(kernel, module, swapMaskName(tc), base, ldsTotalSize, addComment, xorComment)
    return
  checkLdsBufferCount(kernel)
  module.add(SMovB32(dst=sgpr(writePhaseName(tc)), src=0, comment="%s: write buffer 0" % tc))


def initReadBuffer(kernel, module, tc, offsets, spareRegs, ldsTotalSize, comment="", seedComment=None):
  """Set up operand tc's read offsets to advance through its buffers, starting at the first one.

  spareRegs are laid out as in advanceReadBuffer; the rotation only fills the first-buffer copies.
  A seedComment loads the buffer stride (a constant) into each swap mask first and uses that
  register as the stride operand, for a caller with no spare scalar register to hold it.
  """
  if rotatesLdsBuffers(kernel):
    checkLdsBufferCount(kernel)
    for offset, firstBuffer in zip(offsets, spareRegs):
      module.add(VMovB32(dst=vgpr(firstBuffer), src=vgpr(offset), comment="%s: read offset in buffer 0" % tc))
    return
  for offset, swapMask in zip(offsets, spareRegs):
    stride = ldsTotalSize
    if seedComment is not None:
      module.add(VMovB32(dst=vgpr(swapMask), src=hex(ldsTotalSize), comment=seedComment))
      stride = vgpr(swapMask)
    initReadSwapMask(kernel, module, swapMask, offset, stride, comment)
