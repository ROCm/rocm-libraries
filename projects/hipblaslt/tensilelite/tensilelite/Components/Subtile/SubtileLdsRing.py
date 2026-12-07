# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Advancing the subtile LDS write and read addresses to the next buffer.

LDS holds kernel["NumLdsBlk"] copies of the per-buffer layout, ldsTotalSize
bytes apart.  With up to two, an address flips between them by XOR with a
precomputed swap mask.  With more, it steps forward a buffer and wraps from the
last back to the first: every write base and read offset starts inside buffer
0, so past the last buffer is at or above NumLdsBlk * ldsTotalSize, and
min_u32(a, a - NumLdsBlk * ldsTotalSize) is the wrapped address exactly then
(the difference underflows otherwise).

The instruction scheduler interleaves these sequences with other paths, so they
neither read SCC nor share a temporary: each address uses its own XOR-mask
register, idle with more than two buffers, as its scratch.
"""

from rocisa.code import Module
from rocisa.container import sgpr, vgpr
from rocisa.instruction import SAddU32, SMinU32, SSubU32, SXorB32, VAddU32, VMinU32, VXorB32


def numLdsBuffers(kernel) -> int:
  return int(kernel.get("NumLdsBlk", 2))


def _operandBuffers(writer, kernel, tc: str) -> int:
  """LDS buffers operand tc ('A', 'MXSA', ...) cycles through."""
  return getattr(writer, "ldsNumBuffers", {}).get(tc, numLdsBuffers(kernel))


def emitWriteBaseAdvance(writer, kernel, tc: str, base: str, swap: str) -> Module:
  """Advance operand tc's write base SGPR `base` to the next LDS buffer.

  `swap` is the base's XOR mask with up to two buffers, its scratch otherwise.
  An operand with one buffer stays put.
  """
  module = Module()
  n = _operandBuffers(writer, kernel, tc)
  if n == 1:
    return module
  if n <= 2:
    module.add(SXorB32(dst=sgpr(base), src0=sgpr(base), src1=sgpr(swap), comment=""))
    return module
  size = writer.ldsTotalSize
  module.add(SAddU32(dst=sgpr(base), src0=sgpr(base), src1=size, comment="%s: next LDS buffer" % base))
  module.add(SSubU32(dst=sgpr(swap), src0=sgpr(base), src1=n * size, comment="%s: wrapped" % base))
  module.add(SMinU32(dst=sgpr(base), src0=sgpr(base), src1=sgpr(swap), comment="%s: wrap past the last" % base))
  return module


def emitReadOffsetsAdvance(writer, kernel, offsets, swaps, tag: str) -> Module:
  """Advance operand tag's per-lane LDS read offset VGPRs to the next buffer.

  `swaps` are their XOR masks with up to two buffers, their scratch otherwise.
  An operand with one buffer stays put.
  """
  module = Module()
  n = _operandBuffers(writer, kernel, tag)
  if n == 1:
    return module
  if n <= 2:
    for vOff, vSwap in zip(offsets, swaps):
      module.add(VXorB32(dst=vgpr(vOff), src0=vgpr(vOff), src1=vgpr(vSwap), comment=""))
    return module
  size = writer.ldsTotalSize
  for vOff, vSwap in zip(offsets, swaps):
    module.add(VAddU32(dst=vgpr(vOff), src0=size, src1=vgpr(vOff), comment="%s: next LDS buffer" % tag))
    module.add(VAddU32(dst=vgpr(vSwap), src0=hex((-n * size) & 0xffffffff), src1=vgpr(vOff), comment="%s: wrapped" % tag))
    module.add(VMinU32(dst=vgpr(vOff), src0=vgpr(vOff), src1=vgpr(vSwap), comment="%s: wrap past the last" % tag))
  return module
