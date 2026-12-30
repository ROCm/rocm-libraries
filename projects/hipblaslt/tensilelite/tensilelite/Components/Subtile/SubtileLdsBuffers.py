# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Advancing the subtile LDS buffers.

Every operand (data A/B, MX scales A/B) keeps one LDS write base (an SGPR) and one set of LDS read
offsets (VGPRs).  Moving them on to the other of the two buffers is emitted here and nowhere else, so the
buffer advance has a single owner.

The two buffers are a toggle: XOR the base with a mask that holds the difference between the two buffer
addresses (``base ^ (base + ldsTotalSize)``).
"""

from rocisa.code import Module
from rocisa.instruction import SAddU32, SXorB32, VAddU32, VXorB32
from rocisa.container import sgpr, vgpr


def swapMaskName(tc):
  return "Swap%s" % tc


def advanceWriteBase(base, swapMask, comment=""):
  """Point an SGPR LDS write base (or TDM LDS address) at the other of its two buffers."""
  return SXorB32(dst=sgpr(base), src0=sgpr(base), src1=sgpr(swapMask), comment=comment)


def advanceReadOffset(offset, swapMask, comment=""):
  """Point a VGPR LDS read offset at the other of its two buffers."""
  return VXorB32(dst=vgpr(offset), src0=vgpr(offset), src1=vgpr(swapMask), comment=comment)


def advanceReadOffsets(offsets, swapMasks):
  """Point every VGPR LDS read offset at the other of its two buffers, one swap mask per offset."""
  module = Module()
  for offset, swapMask in zip(offsets, swapMasks):
    module.add(advanceReadOffset(offset, swapMask))
  return module


def initWriteSwapMask(module, swapMask, base, ldsTotalSize, addComment="", xorComment=""):
  """Build the SGPR mask that toggles the write base between its two buffers."""
  module.add(SAddU32(dst=sgpr(swapMask), src0=sgpr(base), src1=ldsTotalSize, comment=addComment))
  module.add(SXorB32(dst=sgpr(swapMask), src0=sgpr(base), src1=sgpr(swapMask), comment=xorComment))


def initReadSwapMask(module, swapMask, offset, ldsTotalSize, comment=""):
  """Build the VGPR mask that toggles a read offset between its two buffers.

  ldsTotalSize is the buffer stride as an operand: an SGPR or VGPR holding it, or the constant.
  """
  module.add(VAddU32(dst=vgpr(swapMask), src0=vgpr(offset), src1=ldsTotalSize, comment=comment))
  module.add(VXorB32(dst=vgpr(swapMask), src0=vgpr(offset), src1=vgpr(swapMask), comment=comment))
