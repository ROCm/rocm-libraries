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
accumulated in, so results differ in the last bits from a non-RLP kernel, and
it is gated off by default behind an environment switch rather than a solution
parameter.  The shippable form (M1.3) keeps canonical compute order and is
bitwise identical.
"""

import os

from rocisa.code import Module
from rocisa.container import sgpr
from rocisa.instruction import (
    SAddCU32, SAddU32, SAndB32, SCmpEQU32, SCSelectB32, SMovB32,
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
  """Say plainly that the traversal is complete everywhere but its last load.

  One phase carries a singleton slice at each end of its order -- phase 0 when
  the unroll count is even, phase 1 when it is odd -- and the loop runs a
  steady delta where that tail singleton needs a short one.  That phase
  therefore overshoots its final load by one slice and never reads the
  second-to-last.  The overshoot clamps to zero instead of faulting, so the
  kernel runs and quietly returns wrong results for the workgroups on that
  phase.  Everything before the final load is correct.
  """
  if _warned[0]:
    return
  _warned[0] = True
  print("Tensile::WARNING: TENSILE_SUBTILE_RLP is set. The rotating-leader "
        "prefetch scaffold is correct through the mainloop but its end-of-K "
        "correction is not implemented, so one of the two phases misses its "
        "second-to-last K slice and its results are WRONG. Assembly "
        "inspection only -- do not validate or benchmark.")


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


def rlpSgprNames(kernel: dict, period: int):
  """SGPRs to allocate: one delta per step, per tensor, plus the shared phase."""
  if not period:
    return []
  names = ["RlpPhase"]
  for tc in rlpTensors(kernel):
    names.extend("RlpDelta%s%d" % (tc, step) for step in range(period))
    names.append("RlpFirst%s" % tc)
  return names


def initRlpPhase(writer, module, kernel, period):
  """Compute this workgroup's phase from its remapped tile coordinates.

  ``p = (wg0 + wg1) mod P``.  Section 4.1a of the design note derives this in
  place of the planner's ``(tm + tn//4) mod 4``, whose divisor only holds at the
  16x16 grid it was measured on.  Must run after ``graWorkGroup``, which is what
  applies the WGM remap the derivation assumes.
  """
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

  ``s_cselect`` reads SCC without writing it, so every select here still sees
  the one comparison above; the start-offset add goes last because it is the
  first instruction that clobbers SCC.
  """
  if not period:
    return
  assert period == 2, "start offset and first advance assume two phases"
  deltas = rlpDeltas(period)
  first = _FIRST[period]
  module.addComment1("RLP: %s per-step SRD deltas, rotated by the phase" % tc)
  module.add(SCmpEQU32(src0=sgpr("RlpPhase"), src1=0, comment="phase 0?"))
  for step in range(period):
    rotated = deltas[(step + 1) % period]
    module.add(SCSelectB32(
        dst=sgpr("RlpDelta%s%d" % (tc, step)),
        src0=hex((deltas[step] * incBytes) & 0xFFFFFFFF),
        src1=hex((rotated * incBytes) & 0xFFFFFFFF),
        comment="%s body copy %u: %+d or %+d slices" % (tc, step, deltas[step], rotated)))
  module.add(SCSelectB32(
      dst=sgpr("RlpFirst%s" % tc),
      src0=hex((first[0] * incBytes) & 0xFFFFFFFF),
      src1=hex((first[1] * incBytes) & 0xFFFFFFFF),
      comment="%s pre-loop advance: %+d or %+d slices" % (tc, first[0], first[1])))
  # Phase p's first load is slice p, so only phase 1 shifts off the tile base.
  with writer.allocTmpSgpr(1) as tmpRes:
    tmp = tmpRes.idx
    module.add(SCSelectB32(dst=sgpr(tmp), src0=0, src1=incBytes,
               comment="%s starts at slice 0 or slice 1" % tc))
    module.add(SAddU32(dst=sgpr("Srd%s" % tc), src0=sgpr("Srd%s" % tc), src1=sgpr(tmp),
               comment="%s: RLP start offset" % tc))
    module.add(SAddCU32(dst=sgpr("Srd%s" % tc + "+1"), src0=sgpr("Srd%s" % tc + "+1"),
               src1=0, comment="%s: carry" % tc))


def rlpStepDelta(tc: str, step: int, period: int) -> str:
  """SGPR holding the slice advance for one unrolled body copy."""
  return "RlpDelta%s%d" % (tc, step % period)


def rlpFirstDelta(tc: str) -> str:
  """SGPR holding the advance between the two pre-loop prefetch clusters."""
  return "RlpFirst%s" % tc
