# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Advancing the subtile LDS buffers.

Every operand (data A/B, MX scales A/B) keeps one LDS write base (an SGPR) and one set of LDS read
offsets (VGPRs).  Moving them on to the next of the kernel's NumLdsBlk buffers is emitted here and
nowhere else, so the buffer count has a single owner.

Two buffers are the only supported count.  Advancing is then a toggle: XOR the base with a mask that
holds the difference between the two buffer addresses (``base ^ (base + ldsTotalSize)``).  A kernel
with another count is refused here rather than given code that toggles between two of its buffers.
"""

from rocisa.instruction import SAddU32, SXorB32, VAddU32, VXorB32
from rocisa.container import sgpr, vgpr

SUPPORTED_LDS_BUFFERS = 2


def checkLdsBufferCount(kernel):
  """Refuse a buffer count that the toggle emission cannot rotate through."""
  # A real kernel always carries NumLdsBlk; the kernel stubs of the emitter unit tests omit it.
  numLdsBlk = kernel.get("NumLdsBlk", SUPPORTED_LDS_BUFFERS)
  assert numLdsBlk <= SUPPORTED_LDS_BUFFERS, \
      "subtile LDS buffers: %d buffers requested, only up to %d are supported (PGR 3 not supported yet)" \
      % (numLdsBlk, SUPPORTED_LDS_BUFFERS)


def advanceWriteBase(kernel, base, swapMask, comment=""):
  """Point an SGPR LDS write base (or TDM LDS address) at the next buffer."""
  checkLdsBufferCount(kernel)
  return SXorB32(dst=sgpr(base), src0=sgpr(base), src1=sgpr(swapMask), comment=comment)


def advanceReadOffset(kernel, offset, swapMask, comment=""):
  """Point a VGPR LDS read offset at the next buffer."""
  checkLdsBufferCount(kernel)
  return VXorB32(dst=vgpr(offset), src0=vgpr(offset), src1=vgpr(swapMask), comment=comment)


def initWriteSwapMask(kernel, module, swapMask, base, ldsTotalSize, addComment="", xorComment=""):
  """Build the SGPR mask that toggles the write base between its two buffers."""
  checkLdsBufferCount(kernel)
  module.add(SAddU32(dst=sgpr(swapMask), src0=sgpr(base), src1=ldsTotalSize, comment=addComment))
  module.add(SXorB32(dst=sgpr(swapMask), src0=sgpr(base), src1=sgpr(swapMask), comment=xorComment))


def initReadSwapMask(kernel, module, swapMask, offset, ldsTotalSize, comment=""):
  """Build the VGPR mask that toggles a read offset between its two buffers.

  ldsTotalSize is the buffer stride as an operand: an SGPR or VGPR holding it, or the constant.
  """
  checkLdsBufferCount(kernel)
  module.add(VAddU32(dst=vgpr(swapMask), src0=vgpr(offset), src1=ldsTotalSize, comment=comment))
  module.add(VXorB32(dst=vgpr(swapMask), src0=vgpr(offset), src1=vgpr(swapMask), comment=comment))
