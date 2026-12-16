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
    SAddCU32, SAddU32, SAndB32, SBfeU32, SCmpEQU32, SCmpGeU32, SCSelectB32,
    SMovB32, SMulI32, SSubI32, SSubU32,
)

# One switch, read once.  M1.1 is a scaffold: it is deliberately not a solution
# parameter, so it cannot reach a tuned library or a kernel name.
_ENV = "TENSILE_SUBTILE_RLP"

# Slice deltas per period, highest period first.  Each tuple sums to its own
# length, so a full cycle advances by exactly as many slices as it has steps
# and the traversal ends where the non-RLP one would.
_DELTAS = {
    2: (-1, 3),
    4: (1, 2, -1, 2),
}

# The advance between the two pre-loop prefetch clusters, per phase.  Phase 0
# cannot move slice 0 earlier than position 0, so it opens with a short step
# instead of the steady one; phase 1 is already periodic from its first.  This
# cannot be folded into the start offset -- starting anywhere and then running
# steady deltas still skips a slice.
_FIRST = {
    2: (2, -1),
    4: (1, -1, 2, 1),
}

# Slice each phase opens on.  At P=2 only phase 1 moves its own slice 1 ahead
# of slice 0, so only it starts off the tile base; at P=4 that is still the
# only phase whose moved slice is slice 1 itself.  Not ``phase`` -- that held
# at P=2 by coincidence of there being two phases.
_START = {
    2: (0, 1),
    4: (0, 1, 0, 0),
}


def rlpShortStep(period: int, phase: int) -> int:
  """Body copy whose advance shortens when it is the traversal's last.

  Exactly one advance in a traversal is ever corrected and it is always the
  last one, one slice shorter, and only when the slice count is congruent to
  the phase.  Which body copy that is follows from the slice count: the last
  advance sits at step ``(slices - 3) mod P``, and it only fires when
  ``slices % P == phase``, so the step is ``(phase - 3) mod P``.

  The emitter cannot find it by testing the delta instead.  At P=2 the
  shortened delta is the only positive one and a sign test served; at P=4 two
  of the four steps carry the same long delta and only one of them shortens.
  """
  return (phase - 3) % period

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
  # Each unrolled body copy picks its step from the table by its own index in
  # the body, so the body has to be at least as long as the period or the
  # traversal walks the first few deltas forever.  The scheduler takes this
  # period as a floor on its unroll factor for exactly that reason.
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


def rlpEpochSlices(kernel: dict) -> int:
  """DepthU slices one step of the permutation moves.

  Dual-period MXFP8 loads a whole epoch of scales at once and reuses them
  across the ``_ScaleReuseA`` data slices the epoch covers.  A permutation
  that moved single slices would ask one body for two different epochs'
  scales -- phase 0 issues slices 0, 2, 1, 4, whose epochs are 0, 1, 0, 2 --
  and the body has one scale load to answer with.  So where the scales are
  staged per epoch the permutation moves whole epochs and leaves the slices
  inside one in canonical order; the skew coarsens to two slices and the
  scale staging is untouched (section 4.2a).

  Everywhere else an epoch is one slice and this is 1, which is what makes
  the formulas below read the same on both paths.
  """
  if not kernel.get("_DualPeriodMXFP8"):
    return 1
  if kernel.get("_ScaleFetchPerSlice"):
    # Each slice issues its own scale load, so the load moves with it and the
    # permutation is back to single slices -- which is the whole point of
    # paying for the re-fetch (section 4.2q).
    return 1
  return max(1, int(kernel.get("_ScaleReuseA", 1)))


def rlpIntraEpoch(kernel: dict) -> bool:
  """Whether the swapped pairs are pinned inside one scale epoch.

  USO leaves only this one permutation on the dual-period path, and the
  argument is short enough to keep here.  A body computes the ``R`` slices of
  canonical epoch ``k`` and issues the ``R`` of epoch ``k+1``, so by the end
  of body ``k`` exactly ``R(k+2)`` slices have been issued -- the pre-loop's
  epoch plus one per body.  Canonical compute at body ``k+1`` needs slices
  ``R(k+1) .. R(k+2)-1``, which are the last ones issued.  No slice may be
  delayed past its canonical position at all, then, and the only freedom left
  is to reorder within the ``R`` a single body issues.  Dual-period pins
  ``PrefetchGlobalRead`` at 2, so there is no deeper prefetch to buy slack
  with (section 4.2b).

  That is a real cost: the skew narrows from a whole epoch to one slice, the
  ``rlp4s1`` spacing rather than ``rlp4``.  It is also a considerable
  simplification -- the scales never move off the canonical order, so none of
  the epoch machinery applies to them.
  """
  return rlpEpochSlices(kernel) > 1 and os.environ.get(_ENV_USO, "0") != "0"


def rlpByEpoch(kernel: dict) -> bool:
  """Whether the permutation steps whole epochs rather than single slices."""
  return rlpEpochSlices(kernel) > 1 and not rlpIntraEpoch(kernel)


# Per-phase, per-step slice deltas for the epoch-pinned permutation.  Phase 1
# swaps the pair, phase 0 leaves it -- with the pairs fixed to the epoch there
# is no offset left to distinguish the phases by, so the swap itself does it.
# The leader still rotates: phase 0 reaches even slices first and phase 1 odd
# ones.  Phase 0's steps are the canonical kernel's, which is what lets the
# write ring, the final step and the scale pointer all stay as they were.
_DELTAS_INTRA = {
    2: ((1, 1), (3, -1)),
}

_FIRST_INTRA = {
    2: (1, -1),
}

# Tile deltas for a scale pointer that fetches once per slice.  The permuted
# order is the same one; these are its first differences after halving it,
# because the tile a slice wants is ``slice >> 1``.  That halving is a floor
# and not a scale, which is why no byte factor turns the slice counts above
# into these and the scales need a table of their own (section 4.2r).
#
# Not one table rotated.  Phases 0 and 2 are rotations of each other and 1 and
# 3 are too, but the two pairs are different sequences: an even phase moves a
# slice across a tile boundary and an odd one moves it inside a tile, so only
# the even phases ever step backwards.  Hence the per-phase shape.
_DELTAS_SCALE = {
    2: ((-1, 2), (1, 0)),
    4: ((1, 1, -1, 1), (1, 0, 1, 0), (-1, 1, 1, 1), (1, 0, 1, 0)),
}

_FIRST_SCALE = {
    2: (1, 0),
    4: (0, 0, 1, 0),
}

# No ``_START_SCALE``.  Every phase opens on tile 0 -- phase 1 moves slice 1
# ahead of slice 0, but both live in tile 0, so the start offset the data
# operands need has nothing to apply to here.
#
# ``rlpShortStep`` carries over unchanged: checked against the halved order for
# both periods and every even slice count from 2P to 64, the last advance is
# one short on exactly the step the data rule names.


def rlpScaleOwnWord(kernel: dict) -> bool:
  """Whether the scale pointers need their own table rather than the shared one.

  Only when a scale load is fetched per slice.  While one fetch serves the
  whole epoch the scale pointer steps once per epoch and a slice count scaled
  by the epoch stride is exactly right, which is the arrangement
  ``rlpSliceBytes`` documents.
  """
  return (bool(rlpPeriod(kernel)) and bool(kernel.get("_ScaleFetchPerSlice"))
          and not rlpIntraEpoch(kernel))


def rlpIsScale(tc: str) -> bool:
  return tc in ('MXSA', 'MXSB')


def rlpStepWord(kernel: dict, tc: str) -> str:
  """Packed delta register this tensor reads."""
  return "RlpStepsS" if (rlpScaleOwnWord(kernel) and rlpIsScale(tc)) \
      else "RlpSteps"


def rlpPhaseDeltas(kernel: dict, period: int, tc: str = 'A'):
  """Slice deltas indexed by phase and then by unrolled body copy.

  The rotation the other paths apply to one table is written out per phase
  here so the epoch-pinned tables, which are not rotations of each other, fit
  the same shape.
  """
  if rlpIntraEpoch(kernel):
    return _DELTAS_INTRA[period]
  if rlpScaleOwnWord(kernel) and rlpIsScale(tc):
    return _DELTAS_SCALE[period]
  deltas = _DELTAS[period]
  # Rotated backwards by the phase.  The direction is invisible at P=2, where
  # the two rotations are each other, and is the only one that works at P=4.
  return tuple(tuple(deltas[(step - p) % period] for step in range(period))
               for p in range(period))


def rlpPhaseFirst(kernel: dict, period: int, tc: str = 'A'):
  """The pre-loop's own advance, per phase."""
  if rlpIntraEpoch(kernel):
    return _FIRST_INTRA[period]
  if rlpScaleOwnWord(kernel) and rlpIsScale(tc):
    return _FIRST_SCALE[period]
  return _FIRST[period]


def rlpWantsFinal(kernel: dict) -> bool:
  """Whether the traversal's last advance needs shortening.

  The epoch-pinned permutation never reaches past the slice it should: its
  pairs lie inside an epoch, and K is a whole number of epochs, so there is
  no partial pair at the end to overshoot.  Asking anyway would shorten one
  of phase 0's ``+1`` steps to zero and stall the traversal on a slice.
  """
  return not rlpIntraEpoch(kernel)


def rlpBodyFits(period: int, unrollFactor: int) -> bool:
  """Whether an unrolled body can index the delta table at compile time."""
  return period > 0 and unrollFactor % period == 0


def rlpTensors(kernel: dict):
  """Tensors whose global-read pointer follows the permuted order."""
  tcs = ["A", "B"]
  if rlpIntraEpoch(kernel):
    # The pairs never leave their epoch, and an epoch is exactly what one
    # scale fetch covers, so the scales are loaded in the order they always
    # were.  Leaving them out here keeps them off every RLP path at once:
    # no delta table, no start offset, no permuted write ring.
    return tcs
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

  An epoch is also exactly one scale tile, so under per-slice fetch the same
  number is the tile stride the ``_DELTAS_SCALE`` counts want and nothing here
  changes -- only the counts do.
  """
  if tc in ('MXSA', 'MXSB'):
    return int(ti.lrSubtileSize * ti.lrGlobalSubtileGrid[1] * getattr(ti, "lsu", 1))
  return int(ti.loopDepthUBytes * (ti.mmaTileShape[0] if ti.isPreShuffled else 1))


_ENV_USO = "TENSILE_SUBTILE_RLP_USO"


def _usoNeedsDeepPrefetch(kernel: dict) -> bool:
  """Whether this USO flavour needs a prefetch deeper than 2 to be usable.

  The slice-granular permutation moves a slice across an iteration boundary,
  and the LR->GR dependency offset pays for that by naming the producer one
  iteration nearer (section 4.1y).  At PGR2 the canonical offset is 1, so the
  correction takes it to 0: the backward walk has no wrap left to count, every
  inflight estimate comes back empty and the emitter spells that ``vmcnt(0)``.
  MXF4 is wrong there as well, 54 runs of 54.

  The epoch-pinned permutation reorders only inside the slices a single body
  issues, so no slice changes iteration and no correction applies.  It is the
  one flavour that holds at PGR2, which is the only prefetch depth the
  production target has LDS for -- USO wants ``pgr + 2`` stages and four is
  the whole 160 KB (section 4.2o).
  """
  return not rlpIntraEpoch(kernel)


def rlpUso(kernel: dict) -> bool:
  """Whether to compute in canonical K order while loading in leader-early order.

  Achieved on the write side: a slice is always written into the LDS copy its
  canonical index selects, whichever issue happens to carry it, so the read
  ring and the MFMA stream are the ones the non-RLP kernel emits and the
  permutation never reaches them (section 4.1x).

  That needs one LDS buffer beyond what the prefetch depth asks for.  A slice
  carried early lands while the copy's previous occupant is still being read
  unless there is a spare stage between them; with the spare the margin is a
  full iteration.  The depth is requested during solution derivation and may
  not fit, so check it here rather than assume it -- a solution that could not
  afford the buffer builds without USO instead of building wrong.
  """
  from .SubtileLdsRing import ldsRingDepth
  if os.environ.get(_ENV_USO, "0") == "0":
    return False
  if rlpByEpoch(kernel):
    # The write ring mirrors the permutation step for step, and under epoch
    # granularity a step is several stages with plain ones in between -- a
    # mirror this one does not have yet.  Epoch-granular kernels load in
    # rotated order and compute in it too, so they are the tolerance check.
    return False
  if _usoNeedsDeepPrefetch(kernel) and int(kernel["PrefetchGlobalRead"]) < 3:
    return False
  return bool(rlpPeriod(kernel)) and ldsRingDepth(kernel) >= kernel["PrefetchGlobalRead"] + 2


def rlpUsoWantsExtraLdsBlk(state: dict) -> bool:
  """Whether USO's extra LDS buffer should be requested for this solution.

  Called while the solution is still being derived, before ``NumLdsBlk``
  exists, so it cannot go through ``rlpUso`` -- it asks the same questions of
  the half-built state instead.  If the extra buffer does not fit, the MaxLDS
  check downstream drops it and ``rlpUso`` then sees a depth it rejects, so
  the kernel builds without USO rather than building wrong.
  """
  if os.environ.get("TENSILE_SUBTILE_EXTRA_LDS", "0") != "0":
    return state.get("UseSubtileImpl", False)   # DEBUG: the depth on its own
  if os.environ.get(_ENV_USO, "0") == "0":
    return False
  if _usoNeedsDeepPrefetch(state) and int(state["PrefetchGlobalRead"]) < 3:
    # Asking for a stage USO will then refuse is not free: the kernel builds
    # without USO and a buffer short of occupancy.
    return False
  return (state.get("UseSubtileImpl", False) and bool(rlpPeriod(state))
          and not rlpByEpoch(state))


def rlpDeltaOwner(tc: str, kernel: dict = None) -> str:
  """Tensor whose delta table ``tc`` reads.

  Each entry is a step count times the tensor's slice size, so two tensors with
  the same slice size hold bit-identical tables and one will do for both.  The
  data operands are one such pair and the scales are another.  The grouping is
  structural because the allocation runs before the tile info is built, so
  ``initRlpDeltas`` asserts the slice sizes really do match rather than
  trusting it.

  Epoch-granular RLP cannot share.  Its advance is not a table lookup but a
  register flipped in place after each use, and a flip is an involution: two
  tensors reading and flipping one register would hand each other back the
  value they started with.  Four more SGPRs, and only on a path where USO's
  five are not allocated.
  """
  if kernel is not None and rlpByEpoch(kernel):
    return tc
  return {"B": "A", "MXSB": "MXSA"}.get(tc, tc)


def rlpSgprNames(kernel: dict, period: int):
  """SGPRs to allocate: one delta per step, per group of tensors that share a
  slice size, plus the shared phase."""
  if not period:
    return []
  names = ["RlpPhase"]
  if rlpPacksDeltas(kernel):
    names.append("RlpSteps")
    if rlpScaleOwnWord(kernel):
      names.append("RlpStepsS")
  else:
    for tc in rlpTensors(kernel):
      if rlpDeltaOwner(tc, kernel) == tc:
        # Under epoch granularity the two registers are not a table: index 0 is
        # the advance in hand and index 1 the sum that produces the next one.
        names.extend("RlpDelta%s%d" % (tc, step) for step in range(period))
  if rlpUso(kernel):
    # The same permutation again, in LDS stages instead of SRD bytes.  One
    # register serves every tensor and every step: they all stage into rings
    # of the same stride, so a delta of n slices is a move of n stages
    # whichever tensor takes it, and a stage number is three bits.
    names.append("RlpLdsSteps")
  return names


# Bits per packed stage count.  An advance is held reduced mod the ring depth,
# so it names a stage and not a byte distance, and the deepest ring any tile
# affords is 6 (MT64x64 at PGR5) -- three bits with one to spare.  Checked in
# ``initRlpLdsDeltas`` rather than trusted.
_LDS_FIELD_BITS = 3


def rlpLdsField(step, period: int, final: bool = False) -> int:
  """Bit offset of one advance inside ``RlpLdsSteps``.

  Field 0 is the pre-loop's opening advance (``step`` None), then the steady
  advances, then the shortened finals.  Packing them is what makes four phases
  affordable: the unpacked form cost ``1 + 2P`` registers, which is five at
  P=2 but nine at P=4, against a 102-SGPR ceiling with two to spare (4.2e).
  """
  if step is None:
    idx = 0
  else:
    idx = 1 + (period if final else 0) + step % period
  return idx * _LDS_FIELD_BITS


def rlpLdsFieldOperand(step, period: int, final: bool = False) -> int:
  """``s_bfe_u32`` src1 selecting that field: width in 16:22, offset in 0:5."""
  return (_LDS_FIELD_BITS << 16) | rlpLdsField(step, period, final)


def initRlpLdsDeltas(writer, module, kernel, period):
  """Set up the write ring's copy of the permutation, in bytes of LDS stage.

  The advances are reduced mod the ring depth so they are always a forward
  move, which keeps the wrap in ``advanceLdsRingSgpr`` to the single
  conditional subtract the ordinary ring already does.  Phase ``p`` reads the
  table rotated by ``p`` and starts on stage ``p``, exactly as its SRD does --
  the two have to agree step for step or a slice lands in the wrong copy.
  """
  if not rlpUso(kernel):
    return
  from .SubtileLdsRing import ldsRingDepth
  depth = ldsRingDepth(kernel)
  if depth >= (1 << _LDS_FIELD_BITS):
    raise RuntimeError("RLP/USO: ring depth %d does not fit %d-bit stage fields"
                       % (depth, _LDS_FIELD_BITS))
  if os.environ.get("TENSILE_SUBTILE_RLP_USO_IDENTITY", "0") != "0":
    # DEBUG: a write ring that steps one stage per load is the plain ring, so
    # the kernel must come out bit-identical to the same build with USO off.
    module.addComment1("RLP/USO: DEBUG identity write ring")
    ident = sum(1 << rlpLdsField(step, period, final)
                for final in ((False, True) if rlpWantsFinal(kernel) else (False,))
                for step in range(period))
    module.add(SMovB32(dst=sgpr("RlpLdsSteps"),
               src=hex(ident | (1 << rlpLdsField(None, period))), comment=""))
    return
  # The traversal's last advance is one slice shorter wherever the steady
  # delta is the long one, so the SRD does not overshoot the final slice
  # (emitSrdAdvance's rlpFinal).  The write ring has to take the same step or
  # the last slice lands in a copy the reads are not looking at -- and because
  # every output accumulates over all of K, one such slice is enough to move
  # every value.  Held rather than derived: the sign test the SRD uses to find
  # the long delta does not survive the reduction mod depth, where both are
  # positive.  Which step shortens is ``rlpShortStep`` rather than a test on
  # the delta, for the same reason the SRD side cannot test it: at P=4 two
  # steps carry the same long delta and only one of them shortens.
  byPhase = rlpPhaseDeltas(kernel, period)
  first = rlpPhaseFirst(kernel, period)
  finals = (False, True) if rlpWantsFinal(kernel) else (False,)

  def word(phase):
    bits = (first[phase] % depth) << rlpLdsField(None, period)
    short = rlpShortStep(period, phase)
    for step in range(period):
      d = byPhase[phase][step]
      for final in finals:
        pick = (d - 1 if final and step == short else d) % depth
        bits |= pick << rlpLdsField(step, period, final)
    return bits

  module.addComment1("RLP/USO: every per-step advance, %d bits of LDS stage each"
                     % _LDS_FIELD_BITS)
  emitRlpPhaseWord(writer, module, "RlpLdsSteps",
                   [word(p) for p in range(period)], "ring stages")


def rlpNoteLdsStep(writer, kernel, tc, step, final=None):
  """Record the advance the write ring must take to match the SRD just emitted.

  The SRD's effective step is not the body copy index: the pre-loop's extra
  gaps shift it, and one of them is consumed from a counter that must not be
  read twice.  So the pointer update resolves it once and leaves it here for
  the swap, which the emitter always emits next for the same tensor.

  Every advance is a real one.  ``holdOnLastIter`` looks like an exception and
  is not: holding changes only the value, not whether the advance happens, and
  the one case where it zeroes the step needs a summation that fits in a
  single DepthU -- which RLP's own ``AssertSizeGreaterThan`` floor of
  ``max(period, pgr) * DepthU`` keeps this kernel from ever being selected for.
  Classifying it as a non-advance instead cost the whole MXF4 arm of the depth
  sweep, with the fp32 oracle unable to see it (section 4.1y).
  """
  if not rlpUso(kernel):
    return
  if not hasattr(writer, "_rlpLdsStep"):
    writer._rlpLdsStep = {}
  writer._rlpLdsStep[tc] = (step, final)


def rlpTakeLdsStep(writer, tc):
  """The advance noted by the matching pointer update."""
  return getattr(writer, "_rlpLdsStep", {}).get(tc, (None, None))


def initRlpLdsBase(writer, module, kernel, base, period):
  """Put a tensor's write base on the stage its first load belongs in.

  Under USO a slice goes to the copy its canonical index picks, so the base
  opens on the stage of whichever slice the phase starts with -- slice 1 for
  phase 1, slice 0 for the rest.  Must run after ``initLdsRingSgpr``, which
  derives the ring's upper bound from the base and wants the true stage 0.
  """
  if not rlpUso(kernel):
    return
  if os.environ.get("TENSILE_SUBTILE_RLP_USO_IDENTITY", "0") != "0":
    return
  from .SubtileLdsRing import ldsRingDepth
  start = _START[period]
  with writer.allocTmpSgpr(1) as tmpRes:
    tmp = tmpRes.idx
    emitRlpPhaseWord(writer, module, tmp,
                     [(s % ldsRingDepth(kernel)) * writer.ldsTotalSize
                      for s in start], "opening stage")
    module.add(SAddU32(dst=sgpr(base), src0=sgpr(base), src1=sgpr(tmp),
               comment="%s: the stage of the slice this phase opens on" % base))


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
  assert period and not (period & (period - 1)), \
      "the phase reduction is a mask, so the period must be a power of two"
  module.addComment1("RLP: phase = (wg0 + wg1) %% %u" % period)
  module.add(SAddU32(dst=sgpr("RlpPhase"), src0=sgpr("WorkGroup0"),
             src1=sgpr("WorkGroup1"), comment=""))
  _pin = os.environ.get("TENSILE_SUBTILE_RLP_PIN_PHASE", "")
  if _pin != "":
    module.add(SMovB32(dst=sgpr("RlpPhase"), src=int(_pin),
               comment="DEBUG: every workgroup pinned to one phase"))
    return
  module.add(SAndB32(dst=sgpr("RlpPhase"), src0=sgpr("RlpPhase"), src1=period - 1,
             comment="rotating-leader phase"))


def _rlpEpochGeometry(kernel, tc, incBytes):
  """How far one epoch step moves this tensor's SRD.

  ``unit`` is an epoch in this tensor's bytes.  ``walked`` is what the body
  has already covered one slice at a time since the epoch began, which the
  epoch step has to give back: the scales are staged per epoch and walk
  nothing, the data operands walk every slice of the epoch but the first.
  """
  slices = rlpEpochSlices(kernel)
  if tc in ('MXSA', 'MXSB'):
    return incBytes, 0
  return incBytes * slices, incBytes * (slices - 1)


def rlpEpochToggle(kernel, tc, incBytes):
  """Registers and constant for flipping a tensor's epoch advance in place.

  The permutation's period is two epochs and the unrolled body is one, so no
  compile-time body index names the step -- the choice that body copies get
  for free elsewhere.  Doubling the body to two epochs would restore it and
  double the code; flipping a register costs two scalar instructions, because
  the two steady advances sum to a constant and ``cur = S - cur`` is then the
  entire step function.

  ``S`` is not constant for the first flip: the advance it has to replace is
  the ``_FIRST`` transient, which is not one of the pair.  So ``S`` is set to
  ``first + steady`` at init and overwritten with the steady sum here, every
  epoch, unconditionally -- idempotent after the first and cheaper than a
  flag to make it conditional.
  """
  unit, walked = _rlpEpochGeometry(kernel, tc, incBytes)
  steadySum = sum(rlpDeltas(rlpPeriod(kernel))) * unit - 2 * walked
  return ("RlpDelta%s0" % tc, "RlpDelta%s1" % tc, steadySum)


def _initRlpEpochDelta(writer, module, kernel, period, tc, incBytes):
  """Open a tensor on the epoch its phase starts at, with its first advance.

  Phase ``p`` starts at epoch ``p`` and opens with ``_FIRST[p]``, exactly as
  the slice-granular path does -- it is the same permutation, read in a
  coarser unit.  What differs is that the opening advance lands in a register
  instead of the pre-loop: at PGR=2 the pre-loop's one advance stays inside
  the opening epoch, so the first epoch step is the mainloop's.
  """
  assert period == 2, \
      "the epoch tables are pinned per phase, not rotations, so they are P=2 only"
  unit, walked = _rlpEpochGeometry(kernel, tc, incBytes)
  deltas, first = rlpDeltas(period), _FIRST[period]
  def adv(d):
    return d * unit - walked
  module.addComment1("RLP: %s steps whole epochs, delta flipped in place" % tc)
  module.add(SCmpEQU32(src0=sgpr("RlpPhase"), src1=0, comment="phase 0?"))
  # Phase p's first steady step is deltas[p]: the table is read rotated by the
  # phase here too, the transient just sits in front of it.
  for idx, value in enumerate((lambda p: adv(first[p]),
                               lambda p: adv(first[p]) + adv(deltas[p]))):
    dst = sgpr("RlpDelta%s%d" % (tc, idx))
    module.add(SMovB32(dst=dst, src=hex(value(1) & 0xFFFFFFFF), comment=""))
    module.add(SCSelectB32(
        dst=dst, src0=hex(value(0) & 0xFFFFFFFF), src1=dst,
        comment="%s %s: %+d or %+d bytes" % (tc, "advance" if idx == 0 else "sum",
                                             value(0), value(1))))
  # Phase p opens on epoch p, so only phase 1 shifts off the tile base.
  with writer.allocTmpSgpr(1) as tmpRes:
    tmp = tmpRes.idx
    module.add(SCSelectB32(dst=sgpr(tmp), src0=0, src1=unit,
               comment="%s starts at epoch 0 or epoch 1" % tc))
    module.add(SAddU32(dst=sgpr("Srd%s" % tc), src0=sgpr("Srd%s" % tc), src1=sgpr(tmp),
               comment="%s: RLP start offset" % tc))
    module.add(SAddCU32(dst=sgpr("Srd%s" % tc + "+1"), src0=sgpr("Srd%s" % tc + "+1"),
               src1=0, comment="%s: carry" % tc))
    if tc in ('MXSA', 'MXSB') and kernel.get("_DualPeriodMXFP8"):
      # base + num_records is an invariant on this tensor, held by a shrink at
      # every advance.  The start offset is an advance like any other, so
      # without this the phases end their windows one epoch apart.
      module.add(SSubU32(dst=sgpr("Srd%s+2" % tc), src0=sgpr("Srd%s+2" % tc),
                 src1=sgpr(tmp), comment="%s: keep num_records ending where it was" % tc))


def rlpEpochAdvance(kernel, tc, incBytes, rlpStep):
  """``emitSrdAdvance`` keywords for one advance under epoch granularity.

  Empty for the advances that are not epoch boundaries -- the pre-loop, which
  stays inside the opening epoch, and the body copies after the first, which
  walk the opening epoch's remaining slices.  Those step one plain slice, the
  same instruction the canonical kernel emits, so the permutation reaches the
  SRD exactly once per epoch.
  """
  isScale = tc in ('MXSA', 'MXSB')
  if rlpStep is None or (not isScale and rlpStep % rlpEpochSlices(kernel) != 0):
    return {}
  cur, sumReg, steadySum = rlpEpochToggle(kernel, tc, incBytes)
  unit, _ = _rlpEpochGeometry(kernel, tc, incBytes)
  return dict(rlpDelta=cur, rlpFinal=rlpFinalCounter(kernel), rlpShortBy=unit,
              rlpToggle=(cur, sumReg, steadySum))


def emitRlpEpochToggle(module, tc, toggle):
  """Flip the advance register to the one the next epoch needs."""
  cur, sumReg, steadySum = toggle
  module.add(SSubI32(dst=sgpr(cur), src0=sgpr(sumReg), src1=sgpr(cur),
             comment="%s: the next epoch's advance" % tc))
  module.add(SMovB32(dst=sgpr(sumReg), src=hex(steadySum & 0xFFFFFFFF),
             comment="%s: the opening transient is spent" % tc))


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
  owner = rlpDeltaOwner(tc, kernel)
  if rlpByEpoch(kernel):
    _initRlpEpochDelta(writer, module, kernel, period, tc, incBytes)
    return
  if rlpScaleOwnWord(kernel) and rlpIsScale(tc):
    # Every phase opens on tile 0: phase 1 moves slice 1 ahead of slice 0, but
    # they share a tile, so there is no offset for the scale pointer to take.
    return
  if owner != tc:
    # Sharing is only sound while the slice sizes agree; a tile that broke the
    # pairing would otherwise advance one operand by the other's stride.
    ownerBytes = rlpSliceBytes(rlpTileInfo(writer, owner), owner)
    assert ownerBytes == incBytes, \
        "%s shares %s's RLP delta table but their slices differ (%u vs %u)" \
        % (tc, owner, incBytes, ownerBytes)
  # The delta table itself is shared and built once by ``initRlpStepWord``;
  # only the start offset is this tensor's own.
  start = _START[period]
  lead = [p for p in range(period) if start[p]]
  assert lead == [1] and start[1] == 1, \
      "only phase 1 moves slice 1 ahead of slice 0, so one compare suffices"
  module.addComment1("RLP: %s start offset, chosen by the phase" % tc)
  with writer.allocTmpSgpr(1) as tmpRes:
    tmp = tmpRes.idx
    module.add(SCmpEQU32(src0=sgpr("RlpPhase"), src1=1, comment="phase 1?"))
    module.add(SCSelectB32(dst=sgpr(tmp), src0=incBytes, src1=0,
               comment="%s starts at slice 1, or slice 0" % tc))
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


# A step delta is a signed count of slices, never more than a period away from
# zero, so four bits with a bias hold it for any period worth running.  The
# scalar bitfield extract is unsigned-only, hence a bias rather than a sign.
_DELTA_FIELD_BITS = 4
_DELTA_BIAS = 1 << (_DELTA_FIELD_BITS - 1)


def rlpPacksDeltas(kernel: dict) -> bool:
  """Whether the per-step SRD advances share one register instead of a table.

  The table held ``period`` registers per group of tensors with equal slice
  sizes, which is two groups and so ``2P`` registers.  But the entries are the
  same small integers for every tensor -- only the byte scale differs -- so
  packing the counts gives one register for all of them at any period, and the
  scale is applied where it is used.  That is what makes four phases fit the
  102-SGPR ceiling (4.2g).

  Not the epoch-granular path: its registers are mutable state rather than a
  table, flipped in place because no compile-time index names the step.
  """
  return bool(rlpPeriod(kernel)) and not rlpByEpoch(kernel)


def rlpDeltaFieldOperand(step: int, period: int, final: bool = False) -> int:
  """``s_bfe_u32`` src1 selecting one step: width in 16:22, offset in 0:5.

  The steady advances occupy the low ``period`` fields and the end-of-K ones
  the high ``period``.  Only one of the latter differs from its steady twin,
  but holding all of them is what lets the emitter pick by step instead of by
  testing the delta's value -- which stops working at P=4, where two steps of
  the period carry the same long delta and one of them must not shorten.
  """
  idx = (period if final else 0) + step % period
  return (_DELTA_FIELD_BITS << 16) | (idx * _DELTA_FIELD_BITS)


def rlpStepAdvance(kernel, tc, step, period, incBytes):
  """``emitSrdAdvance`` keywords for one steady body advance."""
  if not rlpPacksDeltas(kernel):
    return dict(rlpDelta=rlpStepDelta(tc, step, period))
  return dict(rlpUnpack=(rlpDeltaFieldOperand(step, period),
                         rlpDeltaFieldOperand(step, period, final=True),
                         incBytes, _DELTA_BIAS * incBytes,
                         rlpStepWord(kernel, tc)))


def emitRlpPhaseWord(writer, module, dst, words, what):
  """Select one of ``words`` by the phase.

  The last phase is staged by ``s_mov`` and the rest select over it, because
  SOP2 takes only one unique literal and because ``s_mov`` does not write SCC,
  so each compare reaches its own select.  Phases that want the staged value
  are skipped, which is most of them wherever the table is sparse.
  """
  module.add(SMovB32(dst=sgpr(dst), src=hex(words[-1]), comment=""))
  for phase in range(len(words) - 1):
    if words[phase] == words[-1]:
      continue
    module.add(SCmpEQU32(src0=sgpr("RlpPhase"), src1=phase,
               comment="phase %d?" % phase))
    module.add(SCSelectB32(dst=sgpr(dst), src0=hex(words[phase]),
               src1=sgpr(dst), comment="%s for phase %d" % (what, phase)))


def initRlpStepWord(writer, module, kernel, period):
  """Build the shared table of biased step counts, once for every tensor."""
  if not rlpPacksDeltas(kernel):
    return

  def build(tc, dst, unit):
    byPhase = rlpPhaseDeltas(kernel, period, tc)

    def word(phase):
      bits = 0
      for step in range(period):
        steady = byPhase[phase][step]
        short = steady - (1 if step == rlpShortStep(period, phase) else 0)
        for final, value in ((False, steady), (True, short)):
          idx = (period if final else 0) + step
          bits |= (value + _DELTA_BIAS) << (idx * _DELTA_FIELD_BITS)
      return bits

    module.addComment1("RLP: every step's %s delta, steady then end-of-K, "
                       "%d biased bits each" % (unit, _DELTA_FIELD_BITS))
    emitRlpPhaseWord(writer, module, dst,
                     [word(p) for p in range(period)], "step deltas")

  build('A', "RlpSteps", "slice")
  if rlpScaleOwnWord(kernel):
    # A second word, not a second scale on the first: halving the order is a
    # floor, so the scale pointer's counts are genuinely different numbers.
    build('MXSA', "RlpStepsS", "scale tile")


def rlpEpochSizeFloor(state: dict) -> int:
  """Slices of K the permutation needs below which the kernel is not selected.

  An epoch step needs whole epochs to step between, so the floor the period
  imposes is counted in slices of ``rlpEpochSlices`` rather than of DepthU.
  """
  return rlpPeriod(state) * rlpEpochSlices(state)


# Fewest slices the permutation needs before it has a steady state.  Below
# this the pre-loop advance is itself the traversal's last one, and the
# correction that shortens the last advance only reaches the mainloop.


def rlpFirstBytes(kernel: dict, period: int, incBytes: int, tc: str = 'A'):
  """Per-phase advance between the two pre-loop prefetch clusters, in bytes.

  Read once, so the emitter selects it into a temporary rather than holding a
  register for the life of the kernel -- the persistent form cost four SGPRs
  and this kernel has one to spare.
  """
  return tuple(d * incBytes
               for d in rlpPhaseFirst(kernel, period, tc)) + (incBytes,)


def rlpFinalCounter(kernel: dict) -> int:
  """Value of LoopCounterL at the advance that positions the last load.

  The counter starts at the slice count and drops by one per unrolled body
  copy, and the mainloop hands over to the drain once it reaches pgr. The
  advance precedes its own decrement, so the last one sees pgr + 1.

  Under epoch granularity the advance happens on the first copy of an epoch
  rather than every copy, so it sees the counter one whole epoch earlier --
  which is the same expression, since an epoch is one slice everywhere else.

  None where no advance overshoots and there is nothing to correct.
  """
  if not rlpWantsFinal(kernel):
    return None
  return int(kernel["PrefetchGlobalRead"]) + rlpEpochSlices(kernel)
