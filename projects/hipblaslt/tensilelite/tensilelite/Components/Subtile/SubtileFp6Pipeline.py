# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Which LDS pipeline an fp6 subtile operand gets, and why.

fp6 is 0.75 B/elem, so a 128-K MFMA step of a row is 96 B and straddles the
128 B lines a canonical (K-contiguous) row is fetched in.  At DepthU 128 the
operands use the generic per-K-step images over NumLdsBlk buffers (PGR 1 or 2)
or three (PGR 3).  When a row's DepthU is a whole number of lines, DepthU 512
being the smallest, a PGR1 kernel switches to a pipeline built around lines:

  canonical operand    line planes (SubtileFp6Planes): plane p holds bytes
                       [128p, 128p + 128) of every row's DepthU, loaded as
                       whole lines.  One LDS buffer; a plane is refilled with
                       the next macro tile once the K steps reading it are
                       done.
  the other operand    a ring of K_RING_SLOTS K-step slots: the GR of K step
                       k fills slot k % R, R K steps before its LRs.  For a
                       c0c1 (COL256_R128) operand whose macro tile is one
                       256-row block, a K step is a contiguous image and the
                       waves copy it verbatim (c0c1Linear).

Scheduling (LogicalScheduler): a slot's GRs that overwrite nothing its own
LRs read are "early": they issue between its LRs instead of after a barrier
(_markIssueEarly, group_lr_gr), and the instruction scheduler interleaves and
spreads them (_interleaveReadsAndLoads).  The vmcnt counts are computed in
_gr_sort_key order, which puts early GRs first; emission must keep that order.

K that is not a whole DepthU runs a tail of one to three K steps
(build_tailloop_pgr0), which refills ring slots as it goes; a solution asks
for it with AssertSummationElementMultiple a multiple of the MFMA K.

SyncCheck verifies every emitted main loop against the hazards the scheduler
annotated, so a mistake in any of the above fails kernel generation.

The predicates below are the single statement of these rules; TileInfo,
the LDS layout and Solution validation call them.
"""

from .SubtileFp6Planes import LINE_BYTES

# Lines per row in the smallest line-plane DepthU (512 K at 0.75 B/elem).
_PLANE_LINES = 3


def depthUIsWholeLines(depthUGlobalBytes: int) -> bool:
    """Whether a row's DepthU of fp6 is a whole number of plane groups."""
    return depthUGlobalBytes % (_PLANE_LINES * LINE_BYTES) == 0


def usesLinePlanes(isFp6: bool, isC0C1: bool, depthUGlobalBytes: int) -> bool:
    """A canonical fp6 operand is held as line planes at a whole-line DepthU."""
    return isFp6 and not isC0C1 and depthUIsWholeLines(depthUGlobalBytes)


def usesKRing(isFp6: bool, isLinePlanes: bool, pgr: int, numKSteps: int,
              depthUGlobalBytes: int) -> bool:
    """The other fp6 operand of a line-plane kernel is a K-step ring (PGR1,
    at least four K steps per DepthU)."""
    return (isFp6 and not isLinePlanes and pgr == 1 and numKSteps >= 4
            and depthUIsWholeLines(depthUGlobalBytes))


def usesC0C1Linear(isC0C1: bool, macroTile: int, blockRows: int, blockBytes: int,
                   loadBytes: int, numWaves: int) -> bool:
    """A c0c1 ring operand whose macro tile is one whole block copies each K
    step's block image verbatim, in whole loads per wave."""
    return (isC0C1 and macroTile == blockRows
            and blockBytes % (loadBytes * numWaves) == 0)


def keepsSingleLdsBuffer(kRingSlots: int, isLinePlanes: bool, pgr: int) -> bool:
    """A ring, or line planes under PGR1, refill in place: one LDS buffer."""
    return bool(kRingSlots) or (isLinePlanes and pgr == 1)


def allowsKTail(depthU: int, pgr: int, asem: int, matrixInstK: int) -> bool:
    """A line-plane / ring kernel can take K that is not a whole DepthU, in
    whole MFMA K steps, when the solution asks for that granularity."""
    return (depthUIsWholeLines(depthU * 3 // 4) and pgr == 1
            and asem % matrixInstK == 0)
