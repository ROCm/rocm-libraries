# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Calculate LoopModel register parameters and Valu-ring allocation."""

from typing import NamedTuple

from ...LoopModel import geometry as _geometry


class ValuAlloc(NamedTuple):
  """One operand's Valu allocation and the terms it is made of.

  ``perBuffer * va`` is the size; the rest is the same statement spelled out,
  for the IR dump and for anyone asking why the size is what it is.

  A RING MAY BE RAGGED, and then it occupies the SUM of its slots rather than the widest one
  times their count.  What a slot may never fall below is one FOLD -- `ring_slot_widths` holds
  that floor -- so a short last buffer is a real saving and not an under-allocation.  `perBuffer`
  is the block the writer addresses, `packed` what the ring actually occupies.
  """
  perBuffer: int    #: registers in one buffer -- the prefetch unit after VG
  va: int           #: VA, the buffer count
  puTiles: int      #: PU in instruction tiles, after a TDMSplit that cut it
  puRegs: int       #: PU in registers, before VG divides it
  vg: int           #: VG, the divisor of the unit
  packed: int = 0   #: the ragged ring's own size, 0 when `perBuffer * va` already states it

  @property
  def total(self) -> int:
    return self.packed or self.perBuffer * self.va


def _parentSide(kernel, tc) -> str:
  """The data tensor whose VgprGroup/VgprAlloc `tc` rides.

  A companion's letter normally names it (`MXSA` -> `A`); metadata's does not, because the
  PROBLEM decides which tensor is compressed.
  """
  if str(tc) == "Metadata":
    pt = kernel.get("ProblemType") or {}
    return "B" if int(pt.get("Sparse", 0) or 0) == 2 else "A"
  return "A" if str(tc).endswith("A") else "B"


def calculate(kernel):
  """Return the concrete per-operand PLR, CLR, VG and VA values.

  Reads ``QuantityTable.solution_dials`` off the order walk. Does not write
  ``kernel``. The caller (Solution) assigns the keys.
  """
  if not kernel.get("UseLoopModel"):
    return None
  from . import Order
  from ...LoopModel.quantities import QuantityTable
  return QuantityTable.solution_dials(kernel, Order.axes(kernel))


def operandValuPuVaVg(writer, kernel, tc, bpe, *, bpr, pack_a, pack_b) -> ValuAlloc:
  """Registers in one buffer, and the buffer count, for one UseLoopModel operand.

  The operand's final Valu size is ``perBuffer * va``, which is PU * VA / VG.
  Nothing else scales it.

  PU is the innermost of the operand's loop axes: KMN gives A=M and B=N,
  MKN gives A=K and B=N.  Its register count is that many instruction tiles.
  TDMSplit changes that PU first; VG then divides the resulting per-region PU
  exactly as stated by VgprGroupA/B. ``calculate`` stores PU, VG and VA before
  allocation.
  """
  side = _parentSide(kernel, tc)
  from .Theta import loopModelTheta
  theta, _depths = loopModelTheta(writer, kernel)
  # The unit the LAYOUT indexes; sizing the buffer from the narrower prefetch unit lets a read
  # overrun its slot (`verify_dataflow.check_unit_index_fits_its_buffer`).
  pu = _geometry.register_unit_tiles(theta, theta.op(str(tc)))
  vg = max(1, int(kernel["VgprGroup" + side]))
  iptName = "MIInputPerThread" + (tc if bpe is None else side)
  ipt = kernel[iptName]
  puRegs = (int(pu * ipt // bpr) if bpe is None
            else int(pu * ipt * bpe // bpr))
  if not _geometry.group_divides_unit(puRegs, vg):
    raise RuntimeError(
        "VgprGroup%s=%d does not divide %s's %d-register prefetch unit" % (side, vg, tc, puRegs))
  perBuffer = puRegs // vg

  operand = theta.op(str(tc))
  packed = 0
  if bpe is None:
    # A PU IS SEMANTIC, NOT A REGISTER COUNT.  What one costs depends on the coverage: a merged
    # read lands its whole fold in one slot, and a half-wave partner shares the register rather
    # than taking its own.  Take the terms from the layout that already states this, rather than
    # from `pu * ipt`, which counts tiles as if each cost a register of its own.
    widths = [width for group in operand.fragment.groups()
              for width in _geometry.ring_slot_widths(theta, operand, group, _depths)]
    frag = _geometry.frag_regs(theta, operand)
    perBuffer = max(1, max(widths) * frag)
    va = max(1, len(widths))
    packed = sum(max(1, width) * frag for width in widths)
  else:
    if operand.name in theta.rap_resident_operands():
      va = max(
          (_depths.register_buffers(str(tc), group)
           for group in operand.fragment.groups()),
          default=1,
      )
    else:
      va = int(kernel["VgprAlloc" + side])
  if va < 1:
    raise RuntimeError(
        "VgprAlloc%s must be calculated before register allocation" % side)

  direct = kernel.get("DirectToVgpr" + tc, kernel.get("DirectToVgpr" + side, False))
  packing = pack_a if side == "A" else pack_b
  if direct and not packing:
    return ValuAlloc(0, va, pu, puRegs, vg, packed)
  return ValuAlloc(perBuffer, va, pu, puRegs, vg, packed)


def loopModelRegBuffers(writer, kernel):
  """Per-operand ring depth -- that operand's stated VGPR buffer count.

  GIR and the `Valu*_X*` table read the same cached θ/S, so every slot GIR names has a matching
  symbol.  Register groups of one operand share the X axis, so that operand's depth is the max
  over its groups.  A, B, and the MX scales do not share a depth; the caller keeps one count
  per operand.
  """
  if not kernel.get("UseLoopModel", False):
    return {}
  from .Theta import loopModelTheta
  theta, S = loopModelTheta(writer, kernel)
  widths = {}
  for op in theta.operands:
    if op.trajectory.fragment_fill is None:
      continue
    widths[op.name] = max(
        (S.register_buffers(op.name, group) for group in op.fragment.groups()), default=1)
  return widths


def loopModelValuRegs(writer, kernel):
  """Physical VGPRs per tensorChar for the Valu rings GIR names.

  Each register group owns a compact block for every one of its W rotation slots.
  """
  if not kernel.get("UseLoopModel", False):
    return {}
  from .Theta import loopModelTheta
  theta, S = loopModelTheta(writer, kernel)
  out = {}
  for op in theta.operands:
    if op.trajectory.fragment_fill is None:
      continue
    out[op.name] = int(_geometry.operand_emitted_regs(theta, op, S))
  return out


def loopModelRegisterLayout(writer, kernel):
  """Compact per-group physical register offsets from the cached θ/S."""
  if not kernel.get("UseLoopModel", False):
    return {}
  from .Theta import loopModelTheta
  theta, S = loopModelTheta(writer, kernel)
  return _geometry.register_layout(theta, S)


def valuRegisterCounts(kernel, required):
  """The ``numVgprValu`` counts KernelWriter assigns for a UseLoopModel kernel.

  Returns None when the kernel is not UseLoopModel. Does not read or write a writer.
  """
  if not kernel.get("UseLoopModel", False):
    return None
  names = ["A", "B"]
  problem = kernel["ProblemType"]
  if problem["MXBlockA"]:
    names.append("MXSA")
  if problem["MXBlockB"]:
    names.append("MXSB")
  if problem.get("Sparse") and not kernel.get("DirectToVgprSparseMetadata"):
    names.append("Metadata")
  missing = [name for name in names if name not in required]
  if missing:
    raise RuntimeError("UseLoopModel has no Valu VGPR allocation for %s" % ", ".join(missing))
  counts = {}
  for name in names:
    count = int(required[name])
    if count < 1:
      raise RuntimeError("UseLoopModel derived invalid Valu VGPR count %d for %s" % (count, name))
    counts[name] = count
  return counts
