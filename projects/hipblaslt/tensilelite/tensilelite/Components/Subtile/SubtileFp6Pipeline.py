# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Which LDS pipeline an fp6 subtile operand gets, and why.

fp6 is 0.75 B/elem, so a 128-K MFMA step of a row is 96 B and straddles the
128 B cachelines a canonical (K-contiguous) row is fetched in.  At DepthU 512
a row's DepthU is three whole cachelines, and under PGR1 the pipeline is
built around them:

  canonical operand    cacheline images (SubtileFp6Cachelines): image p holds
                       cacheline p, bytes [128p, 128p + 128), of every row's
                       DepthU, loaded as whole cachelines.  An image is
                       refilled with the next macro tile once the K steps
                       reading it are done.
  pre-shuffled operand a ring of two K-step slots: K step k lives in slot
                       k % 2.  Subiteration k reads K step k + 1 (PLR1) and,
                       behind a barrier after those reads, refills that slot
                       with K step k + 3, one K step earlier in the ring's GR
                       order, so a load has up to three K steps to land (all
                       three when the scheduler places it in subiteration k).

Every other kernel, and a canonical operand with more than four waves along
the other axis, uses the generic per-K-step images, double-buffered in LDS.

Outside cacheline images, an operand's slots are filled in 1 KB chunks
(TileInfo.fp6Paired): a pre-shuffled slot is a K step of tiles in pairs, a
canonical slot two K steps of each tile.

Scheduling: a slot's GRs that overwrite nothing its own LRs read issue
between its LRs (LogicalScheduler._markIssueEarly), and the instruction
scheduler interleaves and spreads them (_interleaveReadsAndLoads).

When both operands are cacheline images or rings, K that is not a whole
DepthU runs a tail of one to three K steps (build_tailloop_pgr0), which refills ring slots
as it goes; a solution asks for it with AssertSummationElementMultiple a
multiple of the MFMA K.

The predicates below are the single statement of these rules; TileInfo,
the LDS layout and Solution validation call them.
"""


def _linePipeline(depthU: int, pgr: int) -> bool:
    return depthU == 512 and pgr == 1


def usesCachelineImages(isPreShuffled: bool, depthU: int, pgr: int, otherAxisWaves: int) -> bool:
    """Whether a canonical fp6 operand is held as cacheline images.  Its loads
    fill one 8-row group per wave and round, and the waves along the other
    axis share each image's groups; a round covers at most two tiles
    (loadRatioGR 2), so more than four of them would need two groups per
    load."""
    return not isPreShuffled and _linePipeline(depthU, pgr) and otherAxisWaves <= 4


def usesKRing(isPreShuffled: bool, depthU: int, pgr: int) -> bool:
    """Whether a pre-shuffled fp6 operand is held as a ring of two K-step slots."""
    return isPreShuffled and _linePipeline(depthU, pgr)


def allowsKTail(isPreShuffled, otherAxisWaves, depthU: int, pgr: int,
                asem: int, matrixInstK: int) -> bool:
    """Whether a kernel takes K that is not a whole DepthU, in whole MFMA K
    steps: both operands must be cacheline images or rings, and the solution must ask
    for that granularity.  isPreShuffled and otherAxisWaves are per operand."""
    return (asem % matrixInstK == 0
            and all(usesKRing(p, depthU, pgr) or usesCachelineImages(p, depthU, pgr, w)
                    for p, w in zip(isPreShuffled, otherAxisWaves)))
