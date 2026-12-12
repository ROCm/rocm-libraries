# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Advancing the subtile LDS write and read addresses to the next buffer.

A double-buffered operand flips its addresses between the two buffers by XOR
with a precomputed swap mask.  A single-buffered operand (line planes, a K-step
ring) refills its one buffer in place, so its addresses stay put.
"""

from rocisa.code import Module
from rocisa.container import sgpr, vgpr
from rocisa.instruction import SXorB32, VXorB32


def _operandBuffers(writer, tc: str) -> int:
  """LDS buffers operand tc ('A', 'MXSA', ...) alternates between."""
  return getattr(writer, "ldsNumBuffers", {}).get(tc, 2)


def emitWriteBaseAdvance(writer, kernel, tc: str, base: str, swap: str) -> Module:
  """Flip operand tc's write base SGPR `base` to its other LDS buffer by XOR
  with `swap`.  An operand with one buffer stays put."""
  module = Module()
  if _operandBuffers(writer, tc) > 1:
    module.add(SXorB32(dst=sgpr(base), src0=sgpr(base), src1=sgpr(swap), comment=""))
  return module


def emitReadOffsetsAdvance(writer, kernel, offsets, swaps, tag: str) -> Module:
  """Flip operand tag's per-lane LDS read offset VGPRs to its other LDS buffer
  by XOR with `swaps`.  An operand with one buffer stays put."""
  module = Module()
  if _operandBuffers(writer, tag) > 1:
    for vOff, vSwap in zip(offsets, swaps):
      module.add(VXorB32(dst=vgpr(vOff), src0=vgpr(vOff), src1=vgpr(vSwap), comment=""))
  return module
