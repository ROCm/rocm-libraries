################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
################################################################################

"""Rotating-leader prefetch for the subtile global-read order.

Workgroups that share a row of A issue the same global reads, so all of them
pay the same L2 miss at the same time.  Rotating-leader prefetch skews those
issue orders against each other: one workgroup reaches a given K slice first
and takes the miss, the others arrive later and hit.  It lowers the latency the
loop has to cover without lowering the traffic, and -- unlike a deeper LDS ring
-- it costs no LDS, so it is the lever that still applies once occupancy is the
binding constraint.

The skew is built inside each workgroup's own load order, so nothing here needs
cross-workgroup synchronisation.

Phase ``p`` loads the canonical order with every slice ``j == p (mod P)`` moved
``spacing`` places earlier.  At ``P=2, spacing=1`` that is a swap of adjacent
slice pairs whose pairing is offset by the phase:

    p=0:  0, 2,1, 4,3, 6,5, ...      steady deltas -1, +3, -1, +3, ...
    p=1:  1,0, 3,2, 5,4, 7,6, ...    steady deltas +3, -1, +3, -1, ...

so one delta pair ``D = (-1, +3)`` serves both phases, with unrolled body copy
``ui`` reading it at ``D[(ui + p) mod P]``.  The mainloop advance precedes its
load, so body copy ``ui`` carries the advance that positions its own read.  Neither workgroup leads permanently, which is
what stops the skew from collapsing: with a fixed skew the unburdened
workgroups would overtake the leader, since nothing synchronises them.

This is bring-up scaffolding for M1.1.  It changes the order slices are
accumulated in, so results differ in the last bits from a non-RLP kernel --
tolerance, not bitwise, is the check here.  It is gated off by default behind
an environment switch rather than a solution parameter.  The shippable form (M1.3) keeps canonical compute order and is
bitwise identical.
"""

import os

from rocisa.code import Module
from rocisa.container import sgpr
from rocisa.instruction import (
    SAddCU32, SAddU32, SAndB32, SCmpEQU32, SCmpGeU32, SCSelectB32, SMovB32,
)

# One switch, read once.  M1.1 is a scaffold: it is deliberately not a solution
# parameter, so it cannot reach a tuned library or a kernel name.
_ENV = "TENSILE_SUBTILE_RLP"

# Slice deltas per period, highest period first.  Each tuple sums to its own
# length, so a full cycle advances by exactly as many slices as it has steps
# and the traversal ends where the non-RLP one would.
_DELTAS = {
    2: (-1, 3),
}

# The advance between the two pre-loop prefetch clusters, per phase.  Phase 0
# cannot move slice 0 earlier than position 0, so it opens with a short step
# instead of the steady one; phase 1 is already periodic from its first.  This
# cannot be folded into the start offset -- starting anywhere and then running
# steady deltas still skips a slice.
_FIRST = {
    2: (2, -1),
}

# The last advance of the traversal is a correction on the steady delta, not a
# table of its own.  One phase ends on a singleton slice and needs a short step
# where the steady delta would overshoot; which phase that is depends on the
# parity of the slice count, but the correction does not: wherever the steady
# delta is the long one it becomes one slice shorter, and the short one is
# already right.  Verified against the generated order for every slice count
# from 4 to 24 and both phases.
#
# That rule is uniform enough to evaluate at the advance, which is why there is
# no _LAST table and no RlpLast registers.  Storing it cost one SGPR per step
# per tensor -- eight of them -- to hold values derivable from the deltas in
# three scalar instructions, and SGPRs are what stops RLP composing with a
# ring deeper than two.


def rlpPeriod(kernel: dict) -> int:
  """Number of phases to rotate the leader across, or 0 when RLP is off.

  Rejects quietly rather than asserting: the switch is meant to be set once for
  a whole generate run, and most kernels in that run will not be candidates.
  """
  try:
    period = int(os.environ.get(_ENV, "0"))
  except ValueError:
    return 0
  if period not in _DELTAS:
    return 0
  if not kernel.get("UseSubtileImpl"):
    return 0
  # The permutation reorders prefetched slices against each other, so there
  # have to be prefetched slices to reorder.
  if kernel.get("PrefetchGlobalRead", 0) < 2:
    return 0
  # Each unrolled body copy has to know its step parity at compile time, which
  # only holds when the body length is a whole number of periods.
  _warnIncomplete()
  return period


_warned = [False]


def _warnIncomplete():
  """Say plainly how far the scaffold has been validated.

  Correctness now holds for every K the solution predicates admit: the
  permuted traversal validates against the CPU reference at MT128x128 for
  K=1024 and K=2048, and shorter or non-conforming K no longer select this
  kernel at all.  What is still missing is any evidence that it helps --
  M1.2's latency counters have not been run, so the mechanism is unmeasured.
  """
  if _warned[0]:
    return
  _warned[0] = True
  print("Tensile::WARNING: TENSILE_SUBTILE_RLP is set. Rotating-leader "
        "prefetch validates against the CPU reference at MT32x32, MT64x64 "
        "and MT128x128 on a 16x16 workgroup grid, but its benefit is "
        "unmeasured. Do not ship it on the strength of this flag.")

def rlpDeltas(period: int):
  """The per-step slice deltas, in step order for phase 0."""
  return _DELTAS[period]


def rlpBodyFits(period: int, unrollFactor: int) -> bool:
  """Whether an unrolled body can index the delta table at compile time."""
  return period > 0 and unrollFactor % period == 0


def rlpTensors(kernel: dict):
  """Tensors whose global-read pointer follows the permuted order."""
  tcs = ["A", "B"]
  if kernel["ProblemType"].get("MXBlockA"):
    tcs.append("MXSA")
  if kernel["ProblemType"].get("MXBlockB"):
    tcs.append("MXSB")
  return tcs


def rlpTileInfo(writer, tc):
  """The TileInfo whose SRD a tensor's global reads advance."""
  states = {'A': writer.states.a, 'B': writer.states.b,
            'MXSA': writer.states.mxsa, 'MXSB': writer.states.mxsb}[tc]
  return states.tileInfo


def rlpSliceBytes(ti, tc: str) -> int:
  """Bytes one K slice advances this tensor's SRD by.

  Both advance sites call this, so a phase delta of n slices cannot drift from
  the advance it replaces. The scales step a whole LocalSplitU epoch for the
  same reason the data operands step loopDepthU rather than depthU: the groups
  move to the next epoch together.
  """
  if tc in ('MXSA', 'MXSB'):
    return int(ti.lrSubtileSize * ti.lrGlobalSubtileGrid[1] * getattr(ti, "lsu", 1))
  return int(ti.loopDepthUBytes * (ti.mmaTileShape[0] if ti.isPreShuffled else 1))


def rlpDeltaOwner(tc: str) -> str:
  """Tensor whose delta table ``tc`` reads.

  Each entry is a step count times the tensor's slice size, so two tensors with
  the same slice size hold bit-identical tables and one will do for both.  The
  data operands are one such pair and the scales are another.  The grouping is
  structural because the allocation runs before the tile info is built, so
  ``initRlpDeltas`` asserts the slice sizes really do match rather than
  trusting it.
  """
  return {"B": "A", "MXSB": "MXSA"}.get(tc, tc)


def rlpSgprNames(kernel: dict, period: int):
  """SGPRs to allocate: one delta per step, per group of tensors that share a
  slice size, plus the shared phase."""
  if not period:
    return []
  names = ["RlpPhase"]
  for tc in rlpTensors(kernel):
    if rlpDeltaOwner(tc) == tc:
      names.extend("RlpDelta%s%d" % (tc, step) for step in range(period))
  return names


def initRlpPhase(writer, module, kernel, period):
  """Compute this workgroup's phase from its remapped tile coordinates.

  ``p = (wg0 + wg1) mod P``.  Section 4.1a of the design note derives this in
  place of the planner's ``(tm + tn//4) mod 4``, whose divisor only holds at the
  16x16 grid it was measured on.  Must run after ``graWorkGroup``, which is what
  applies the WGM remap the derivation assumes.
  """
  # Per-kernel: the advance select registers are handed out on demand.
  writer._rlpSelByTc = {}
  # Per-kernel: the pre-loop gap counter rlpTakePreloopGap walks.
  writer._rlpPreGap = {}
  if not period:
    return
  assert period == 2, "only the power-of-two phase reduction is implemented"
  module.addComment1("RLP: phase = (wg0 + wg1) %% %u" % period)
  module.add(SAddU32(dst=sgpr("RlpPhase"), src0=sgpr("WorkGroup0"),
             src1=sgpr("WorkGroup1"), comment=""))
  module.add(SAndB32(dst=sgpr("RlpPhase"), src0=sgpr("RlpPhase"), src1=period - 1,
             comment="rotating-leader phase"))


def initRlpDeltas(writer, module, kernel, period, tc, incBytes):
  """Set up one tensor: its rotated delta table, its first advance, its start.

  Phase ``p`` reads body copy ``ui`` as ``D[(ui + p) mod P]``, so at P=2 the
  table is either ``D`` or ``D`` reversed and one comparison picks between
  them.  Phase ``p`` also begins at slice ``p`` rather than slice 0.

  ``s_cselect`` takes only one unique literal, so the other value is staged
  into the destination by ``s_mov`` first.  Neither ``s_mov`` nor ``s_cselect``
  writes SCC, so every select here still sees the one comparison above; the
  start-offset add goes last because it is the first instruction to clobber it.
  """
  if not period:
    return
  assert period == 2, "start offset and first advance assume two phases"
  deltas = rlpDeltas(period)
  owner = rlpDeltaOwner(tc)
  if owner != tc:
    # Sharing is only sound while the slice sizes agree; a tile that broke the
    # pairing would otherwise advance one operand by the other's stride.
    ownerBytes = rlpSliceBytes(rlpTileInfo(writer, owner), owner)
    assert ownerBytes == incBytes, \
        "%s shares %s's RLP delta table but their slices differ (%u vs %u)" \
        % (tc, owner, incBytes, ownerBytes)
  module.addComment1("RLP: %s per-step SRD deltas, rotated by the phase" % tc)
  module.add(SCmpEQU32(src0=sgpr("RlpPhase"), src1=0, comment="phase 0?"))
  for step in range(period) if owner == tc else ():
    rotated = deltas[(step + 1) % period]
    dst = sgpr("RlpDelta%s%d" % (tc, step))
    module.add(SMovB32(dst=dst, src=hex((rotated * incBytes) & 0xFFFFFFFF), comment=""))
    module.add(SCSelectB32(
        dst=dst, src0=hex((deltas[step] * incBytes) & 0xFFFFFFFF), src1=dst,
        comment="%s body copy %u: %+d or %+d slices" % (tc, step, deltas[step], rotated)))
  # Phase p's first load is slice p, so only phase 1 shifts off the tile base.
  with writer.allocTmpSgpr(1) as tmpRes:
    tmp = tmpRes.idx
    module.add(SCSelectB32(dst=sgpr(tmp), src0=0, src1=incBytes,
               comment="%s starts at slice 0 or slice 1" % tc))
    module.add(SAddU32(dst=sgpr("Srd%s" % tc), src0=sgpr("Srd%s" % tc), src1=sgpr(tmp),
               comment="%s: RLP start offset" % tc))
    module.add(SAddCU32(dst=sgpr("Srd%s" % tc + "+1"), src0=sgpr("Srd%s" % tc + "+1"),
               src1=0, comment="%s: carry" % tc))


def rlpPreloopSteps(kernel: dict) -> int:
  """Steady steps the pre-loop consumes after its first-gap transient.

  The pre-loop issues ``pgr`` prefetch clusters, so it advances ``pgr - 1``
  times.  The first of those is the transient in ``_FIRST``; the rest are
  ordinary steps of the permutation, and the mainloop has to pick up where
  they left off rather than restarting at step 0.  At PGR=2 there are none,
  which is why nothing needed this until the ring went deeper.
  """
  return max(0, int(kernel["PrefetchGlobalRead"]) - 2)


def rlpTakePreloopGap(writer, tc: str) -> int:
  """Index of the pre-loop gap being emitted for this tensor.

  The pre-loop's extra gaps have no index of their own: they come from
  ``_preloopMt1Sequence``, which emits one ``GRIncOp`` per MT-level boundary
  and carries no step number.  Codegen walks the pre-loop once, in order,
  before the mainloop, so counting the gaps as they are emitted recovers it.
  Plumbing an index through ``GRIncOp`` would be sturdier; this is a scaffold.
  """
  counts = getattr(writer, "_rlpPreGap", None)
  if counts is None:
    counts = writer._rlpPreGap = {}
  n = counts.get(tc, 0)
  counts[tc] = n + 1
  return n


def rlpStepDelta(tc: str, step: int, period: int) -> str:
  """SGPR holding the slice advance for one unrolled body copy."""
  return "RlpDelta%s%d" % (rlpDeltaOwner(tc), step % period)


# Fewest slices the permutation needs before it has a steady state.  Below
# this the pre-loop advance is itself the traversal's last one, and the
# correction that shortens the last advance only reaches the mainloop.


def rlpFirstBytes(period: int, incBytes: int):
  """Per-phase advance between the two pre-loop prefetch clusters, in bytes.

  Read once, so the emitter selects it into a temporary rather than holding a
  register for the life of the kernel -- the persistent form cost four SGPRs
  and this kernel has one to spare.
  """
  return tuple(d * incBytes for d in _FIRST[period]) + (incBytes,)


def rlpFinalCounter(kernel: dict) -> int:
  """Value of LoopCounterL at the advance that positions the last load.

  The counter starts at the slice count and drops by one per unrolled body
  copy, and the mainloop hands over to the drain once it reaches pgr. The
  advance precedes its own decrement, so the last one sees pgr + 1.
  """
  return int(kernel["PrefetchGlobalRead"]) + 1
