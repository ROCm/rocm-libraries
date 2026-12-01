# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Per-tensor PrefetchGlobalReadA/B (DecouplePGR).

Both keys must be set or both omitted.
Auto (-1) is resolved before the DepthU candidates, so it needs a concrete DepthU.

  omitted, omitted              legacy scalar PrefetchGlobalRead
  (-1, -1) and PGR >= 2         auto: max-LDS pair, start at PrefetchGlobalRead
  (-1, -1) and PGR is 0 or 1    drop A/B, keep that scalar (no auto pair)
  (k, k) for k >= 0             PrefetchGlobalRead=k  (includes (0,0) and (1,1))
  (-1, k) / (k, -1) for k >= 1  auto over the -1 tensor with the other held at k
  (-1, 0) / (0, -1)             reject (a divergent pair at level 0 has no cadence)
  (0, 1) / (1, 0)               reject (both single-buffered)
  one key only                  reject
"""


from typing import NamedTuple

from ..Common.DataType import DataType
from ..Common.Utilities import clusterEnabled, effectiveMatrixInstMN
from ..ExecutionPolicy import isPersistent, isStreamK
from . import TDMSplit
from .TDMFuse import (TDM_DATA_TENSORS, TDM_SCALE_TENSORS, tdmMemberIsLive, tdmSharedScaleSet, tdmStashedMembers,
                      tdmSharedScaleSetActive, tdmFusePaired, tdmGroupingName, tdmGroupingSeparatesAB, tdmLiveScales,
                      tdmPairOnEveryWave, tdmSeparateABDescriptors, tdmSharedScaleSetOwner,
                      TDM_GROUPS)

PGR_SPECIAL_AUTO = -1
PGR_AUTO_DEFAULT_LEVEL = 2


def pgrAutoPairCandidates(pgr):
    """Pairs from (`pgr`, `pgr`) down to (2,2), then (2,1)/(1,2)."""
    if pgr < 2:
        return []
    candidates = []
    for level in range(pgr, 1, -1):
        candidates.append((level, level))
    # Divergent pairs support at most two LDS blocks.
    candidates.append((2, 1))
    candidates.append((1, 2))
    return candidates


DCP_MAX_LDS_BLOCKS_DIVERGENT = 2


# gfx1250 DeviceLDS fallback when ISA data is unavailable here.
DCP_DEFAULT_MAX_LDS = 327680


def _macroTileFromMIGeometry(instM, instN, instBM, instBN, miWaveTile, miWaveGroup,
                             wavefrontSize):
    """Return MacroTile from MI geometry; MIBlock[0] == 4 needs unavailable ISA data."""
    for value in (instM, instN, instBM, instBN, wavefrontSize):
        if not isinstance(value, int) or value <= 0:
            return None
    if wavefrontSize % instN or (instM * instN) % wavefrontSize:
        return None
    threadTile0 = instBM * miWaveTile[0] * (instM * instN // wavefrontSize)
    threadTile1 = instBN * miWaveTile[1]
    subGroup0 = miWaveGroup[0] * (wavefrontSize // instN)
    subGroup1 = miWaveGroup[1] * instN
    return subGroup0 * threadTile0, subGroup1 * threadTile1


def macroTileFromMatrixInstruction(mi, wavefrontSize):
    """Return MacroTile after distributing MatrixInstB into MIBlock and MIWaveGroup."""
    if not isinstance(mi, (list, tuple)) or len(mi) < 9:
        return None
    if not isinstance(wavefrontSize, int) or wavefrontSize <= 0:
        return None
    if mi[0] == 4 or mi[0] <= 0 or mi[3] <= 0:
        return None
    waves = mi[7] * mi[8]
    wg0 = mi[4] * mi[0] * mi[7]
    if waves <= 0 or wg0 <= 0 or wg0 // mi[0] <= 0:
        return None
    instBM = min(wg0 // mi[0], mi[3])
    if instBM <= 0:
        return None
    instBN = mi[3] // instBM
    miwg0 = min((wg0 // mi[0]) // instBM, waves)
    if miwg0 <= 0:
        return None
    return _macroTileFromMIGeometry(mi[0], mi[1], instBM, instBN,
                                    (mi[5], mi[6]), (miwg0, waves // miwg0),
                                    wavefrontSize)


def autoPairCandidateIsLegal(pgrA, pgrB):
    """Return whether a pair is legal; filter before LDS ranking."""
    if pgrA == pgrB:
        return True
    if min(pgrA, pgrB) == 0:
        return False
    return max(ldsBlocksForPgrLevel(pgrA),
               ldsBlocksForPgrLevel(pgrB)) <= DCP_MAX_LDS_BLOCKS_DIVERGENT


def _asDataType(value):
    """DataType, or None if missing / not a name the DataType constructor accepts."""
    if value is None:
        return None
    if isinstance(value, DataType):
        return value
    try:
        return DataType(value)
    except Exception:
        return None


def _nonNegOrZero(value):
    """Treat unresolved padding as 0; auto LDS sizes are candidate-dependent lower bounds."""
    if value is None or value < 0:
        return 0
    return int(value)


def _ldsBytesAligned(depthU, macroTile, bpe, ldsPad=0, padInterval=0, align=64,
                     unrollMajor=False):
    """Same size math as calcLdsNumBytesAB."""
    if padInterval:
        raw = int(depthU * macroTile * bpe / padInterval * (padInterval + ldsPad * bpe))
    elif unrollMajor:
        raw = int((depthU + ldsPad) * macroTile * bpe)
    else:
        raw = int(depthU * (macroTile + ldsPad) * bpe)
    return (raw + align - 1) // align * align if align > 0 else raw


def _roundUpPow2(value):
    """Smallest power of two at or above `value`; 0 stays 0."""
    if value <= 0:
        return 0
    return 1 << (value - 1).bit_length()


def _maxLdsOrDefault(ks):
    """MaxLDS, or the default cap when it is missing or still -1."""
    maxLds = ks.get("MaxLDS", DCP_DEFAULT_MAX_LDS)
    if maxLds is None or maxLds < 0:
        return DCP_DEFAULT_MAX_LDS
    return maxLds


def _ldsAlignedBytes(ks, pt, mxTc, depthU, macroTile):
    """Aligned LDS bytes for A/B/MXSA/MXSB, matching calcLdsNumBytesAB."""
    if ks.get("DirectToVgpr%s" % mxTc):
        return 0
    tc = mxTc.replace("MXS", "")
    mxBlock = pt.get("MXBlock%s" % tc, 0) or 0
    if "MXS" in mxTc:
        if not mxBlock:
            return 0
        depthU = depthU // mxBlock
    mac = (_asDataType(pt.get("MacDataType%s" % tc))
           or _asDataType(pt.get("DataType%s" % tc))
           or _asDataType(pt.get("DataType")))
    if mac is None:
        return None
    if "MXS" in mxTc:
        bpe = 1
    elif ks.get("ConvertAfterDS"):
        bpe = (_asDataType(pt.get("DataType%s" % tc)) or mac).numBytes()
    else:
        bpe = mac.numBytes()
    align = 64 if mac.is6bitFloat() else int(64 / mac.numRegisters())
    return _ldsBytesAligned(
        depthU, macroTile, bpe,
        ldsPad=_nonNegOrZero(ks.get("LdsPad%s" % mxTc)),
        padInterval=_nonNegOrZero(ks.get("LdsBlockSizePerPad%s" % mxTc)),
        align=align,
        unrollMajor=ks.get("UnrollMajorLDS%s" % mxTc) in (1, True),
    )


def decouplePGRLdsBytesEstimate(ks, problemType=None):
    """Estimate candidate LDS bytes using the derived layout.

    Padding is unresolved and tail B is aligned, so the result is not exact.
    """
    depthU = ks["DepthU"]
    mt0 = ks["MacroTile0"]
    mt1 = ks["MacroTile1"]
    pt = problemType if problemType is not None else (ks.get("ProblemType") or {})

    ldsA = _ldsAlignedBytes(ks, pt, "A", depthU, mt0)
    ldsB = _ldsAlignedBytes(ks, pt, "B", depthU, mt1)
    if ldsA is None or ldsB is None:
        return None
    ldsMXSA = _ldsAlignedBytes(ks, pt, "MXSA", depthU, mt0)
    ldsMXSB = _ldsAlignedBytes(ks, pt, "MXSB", depthU, mt1)
    if ldsMXSA is None or ldsMXSB is None:
        return None

    _, nBlkA, nBlkB = decouplePGRBlocks(ks)
    if nBlkA != nBlkB:
        # As setLdsOffsetsDecoupled: nBlkA x [A|MXSA] then nBlkB x [MXSB|B], packed, except that at TDMFuse 2/3
        # the riding MX scale (dcpRidingScale) sits in its set owner's blocks: [A|MXSA|MXSB] or [B|MXSA|MXSB].
        # The rider is read on the row TDMFuse names: every kernel the derivation keeps runs that row, and auto's
        # ranking runs before NumWaves exists, where tdmGrouping would fall back to the default row.
        rider = dcpRidingScale(ks, TDM_GROUPS[tdmGroupingName(ks)])
        if rider == "MXSB":
            return nBlkA * (ldsA + ldsMXSA + ldsMXSB) + nBlkB * ldsB
        if rider == "MXSA":
            return nBlkA * ldsA + nBlkB * (ldsMXSA + ldsMXSB + ldsB)
        return nBlkA * (ldsA + ldsMXSA) + nBlkB * (ldsMXSB + ldsB)

    # setLdsOffsets: no metadata segment (Sparse is rejected), and one block is
    # sized as two.
    offsetB = ldsA + ldsMXSA + ldsMXSB
    offsetBlk = offsetB + ldsB
    if nBlkA == 2 and offsetBlk + _roundUpPow2(offsetBlk) <= _maxLdsOrDefault(ks):
        # The two-block xor swap rounds the block up, but only while the
        # rounded-up pair still fits -- the StoreSwapAddr test.
        offsetBlk = _roundUpPow2(offsetBlk)
    return (max(nBlkA, 2) - 1) * offsetBlk + offsetB + ldsB


def _macroTileFromState(state):
    """Resolve MacroTile from derived fields, MI fields, or MatrixInstruction."""
    mt0 = state.get("MacroTile0")
    mt1 = state.get("MacroTile1")
    if mt0 is not None and mt1 is not None:
        return mt0, mt1
    wavefrontSize = state.get("WavefrontSize")
    miBlock = state.get("MIBlock")
    miWaveTile = state.get("MIWaveTile")
    miWaveGroup = state.get("MIWaveGroup")
    if (isinstance(miBlock, (list, tuple)) and len(miBlock) == 6
            and isinstance(miWaveTile, (list, tuple)) and len(miWaveTile) == 2
            and isinstance(miWaveGroup, (list, tuple)) and len(miWaveGroup) == 2):
        if miBlock[0] == 4:
            return None
        instM, instN = effectiveMatrixInstMN(miBlock[0], miBlock[1],
                                             state.get("SourceSwap", False))
        return _macroTileFromMIGeometry(instM, instN, miBlock[4], miBlock[5],
                                        miWaveTile, miWaveGroup, wavefrontSize)
    mi = state.get("MatrixInstruction")
    if mi is not None:
        return macroTileFromMatrixInstruction(mi, wavefrontSize)
    return None


def _localReadWork(state):
    """Return per-thread A/B local-read elements for tie-breaking."""
    miWaveTile = state.get("MIWaveTile")
    inputA = state.get("MIInputPerThreadA")
    inputB = state.get("MIInputPerThreadB")
    if not (isinstance(miWaveTile, (list, tuple)) and len(miWaveTile) == 2):
        return None
    if not isinstance(inputA, int) or not isinstance(inputB, int):
        return None
    return miWaveTile[0] * inputA, miWaveTile[1] * inputB


def _thickSideRank(pair, state):
    """Prefer more local-read work on the thick side, then A-thick on exact ties."""
    blocksA = ldsBlocksForPgrLevel(pair[0])
    blocksB = ldsBlocksForPgrLevel(pair[1])
    if blocksA == blocksB:
        # Nothing is relocated. Top rank, so a tie never displaces an equal pair.
        return True, True
    thickIsA = blocksA > blocksB
    work = _localReadWork(state)
    placed = work is None or work[0] == work[1] or (work[0] > work[1]) == thickIsA
    return placed, thickIsA


def pgrAutoPairRanking(pgr, state, problemType=None, fixedA=None, fixedB=None):
    """Rank legal LDS-feasible pairs; retain successors for post-padding retries."""
    candidates = [pair for pair in pgrAutoPairCandidates(pgr)
                  if autoPairCandidateIsLegal(*pair)]
    if fixedA is not None:
        candidates = [pair for pair in candidates if pair[0] == fixedA]
    if fixedB is not None:
        candidates = [pair for pair in candidates if pair[1] == fixedB]
    if not candidates:
        return []
    macroTile = _macroTileFromState(state)
    if macroTile is None:
        return []
    depthU = state.get("DepthU")
    if not isinstance(depthU, int) or depthU <= 0:
        return []
    pt = problemType if problemType is not None else state.get("ProblemType")
    maxLds = _maxLdsOrDefault(state)
    probe = dict(state)
    probe["MacroTile0"], probe["MacroTile1"] = macroTile
    probe["DepthU"] = depthU
    ranked = []
    for pair in candidates:
        probe["PrefetchGlobalReadA"], probe["PrefetchGlobalReadB"] = pair
        lds = decouplePGRLdsBytesEstimate(probe, pt)
        if lds is None or lds > maxLds:
            continue
        ranked.append(((lds, _thickSideRank(pair, state)), pair))
    # Stable sort: a residual tie keeps pgrAutoPairCandidates' order.
    ranked.sort(key=lambda scored: scored[0], reverse=True)
    return [pair for _, pair in ranked]


def pgrSpecialValueRejectReason(pgrA, pgrB):
    """Reject one-sided keys. Every both-set combination passes here."""
    if pgrA is None and pgrB is None:
        return None
    if (pgrA is None) != (pgrB is None):
        return ("PrefetchGlobalReadA/B: PrefetchGlobalReadA and PrefetchGlobalReadB must "
                "both be set or both omitted")
    return None


def pgrAutoPairRequested(state):
    """Return whether the per-tensor keys request an auto ranking."""
    pgrA = state.get("PrefetchGlobalReadA")
    pgrB = state.get("PrefetchGlobalReadB")
    pgr = state.get("PrefetchGlobalRead", 0)
    if pgrSpecialValueRejectReason(pgrA, pgrB):
        return False
    autoA = pgrA == PGR_SPECIAL_AUTO
    autoB = pgrB == PGR_SPECIAL_AUTO
    if autoA and autoB:
        return pgr not in (0, 1)
    return autoA != autoB


def resolvePrefetchGlobalReadSpecialValues(state, skip=0):
    """Resolve auto (-1); `skip` advances the ranking after an LDS refusal."""
    pgrA = state.get("PrefetchGlobalReadA")
    pgrB = state.get("PrefetchGlobalReadB")
    pgr = state.get("PrefetchGlobalRead", 0)
    reason = pgrSpecialValueRejectReason(pgrA, pgrB)
    if reason:
        return reason
    autoA = pgrA == PGR_SPECIAL_AUTO
    autoB = pgrB == PGR_SPECIAL_AUTO
    pairAuto = autoA and autoB
    oneSided = autoA != autoB
    if not (pairAuto or oneSided):
        return None
    if pairAuto and pgr in (0, 1):
        state.pop("PrefetchGlobalReadA", None)
        state.pop("PrefetchGlobalReadB", None)
        return None
    fixedA = fixedB = held = heldTc = None
    start = pgr
    if oneSided:
        if autoA:
            fixedB = held = pgrB
            heldTc = "B"
        else:
            fixedA = held = pgrA
            heldTc = "A"
        if held == 0:
            return ("PrefetchGlobalReadA/B: PrefetchGlobalRead%s=0 cannot be held while "
                    "the other tensor is auto; a divergent pair has no level 0. Use 1 "
                    "or more." % heldTc)
        # A divergent pair needs a side at 2, whatever the scalar says.
        start = max(start, held, PGR_AUTO_DEFAULT_LEVEL)
    depthU = state.get("DepthU")
    if not isinstance(depthU, int) or depthU <= 0:
        return ("PrefetchGlobalReadA/B: auto needs a concrete DepthU; DepthU=-1 picks its "
                "own candidates later. Name a DepthU, or drop the per-tensor keys.")
    ranking = pgrAutoPairRanking(start, state, state.get("ProblemType"),
                                 fixedA=fixedA, fixedB=fixedB)
    if skip >= len(ranking):
        if oneSided:
            return ("PrefetchGlobalReadA/B: auto found no LDS-feasible pair with "
                    "PrefetchGlobalRead%s held at %d, starting from %d; lower DepthU "
                    "or the macro tile" % (heldTc, held, start))
        return ("PrefetchGlobalReadA/B: auto found no LDS-feasible pair starting from "
                "PrefetchGlobalRead=%s; lower DepthU or the macro tile" % pgr)
    state["PrefetchGlobalReadA"], state["PrefetchGlobalReadB"] = ranking[skip]
    return None


def pgrLevelsForTensors(ks):
    """Return (decoupled, pgrA, pgrB), using scalar PGR when keys are absent."""
    pgr = ks.get("PrefetchGlobalRead", 0)
    pgrA = ks.get("PrefetchGlobalReadA")
    pgrB = ks.get("PrefetchGlobalReadB")
    if pgrA is None and pgrB is None:
        return False, pgr, pgr
    return True, pgrA, pgrB


def ldsBlocksForPgrLevel(pgr):
    """LDS blocks for one per-tensor level; levels 0 and 1 both use one."""
    if pgr <= 1:
        return 1
    return pgr


DCP_LDS_SIDE = {"A": "A", "MXSA": "A", "B": "B", "MXSB": "B"}
# ClusterDim[1] peers share A, ClusterDim[0] peers share B.
DCP_PEER_AXIS = {"A": 1, "B": 0}


def dcpLdsSide(tc, ks=None, grouping=None):
    """Return the LDS side whose blocks `tc` follows: [A|MXSA] or [MXSB|B].

    This is layout stride, not descriptor ownership, except that a divergent pair swaps a
    descriptor set as one: at TDMFuse 2/3 the scale riding the other data tensor's set follows it.
    """
    if ks is not None and tc in TDM_SCALE_TENSORS and dcpThinSideAndAxis(ks) is not None:
        return tdmSharedScaleSetOwner(ks, grouping) or DCP_LDS_SIDE[tc]
    return DCP_LDS_SIDE[tc]


def dcpRidingScale(ks, grouping=None):
    """The MX scale riding the other data tensor's descriptor set, whose LDS side it follows (TDMFuse 2/3), or None."""
    return next((mx for mx in TDM_SCALE_TENSORS if dcpLdsSide(mx, ks, grouping) != DCP_LDS_SIDE[mx]), None)


def decouplePGRBlocks(ks):
    """Return (decoupled, numLdsBlkA, numLdsBlkB) without serializing derived state."""
    decoupled, pgrA, pgrB = pgrLevelsForTensors(ks)
    return decoupled, ldsBlocksForPgrLevel(pgrA), ldsBlocksForPgrLevel(pgrB)


def equalPairDegeneratesToScalar(ks):
    """True when both per-tensor levels are the same real depth (including 0 and 1)."""
    decoupled, pgrA, pgrB = pgrLevelsForTensors(ks)
    return bool(decoupled and pgrA == pgrB and pgrA != PGR_SPECIAL_AUTO)


def divergentPairUnsupportedReason(ks):
    """Why a divergent pair cannot relocate its single-buffered fill, or None."""
    decoupled, pgrA, pgrB = pgrLevelsForTensors(ks)
    if decoupled and min(pgrA, pgrB) == 0:
        # 0 and 1 both map to one block, so (0, N) would ship (1, N)'s
        # instructions under a second kernel name.
        return "level 0 has no distinct per-tensor cadence; use level 1 or higher"
    _, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(ks)
    if max(numLdsBlkA, numLdsBlkB) > DCP_MAX_LDS_BLOCKS_DIVERGENT:
        return ("divergent pairs support at most two LDS blocks per tensor (A=%u, B=%u)"
                % (numLdsBlkA, numLdsBlkB))
    if ks["ScheduleIterAlg"] != 4:
        # StinkyTofu places the thin-first schedule and derives every gate of it from the LDS tokens.
        return ("needs ScheduleIterAlg=4, whose StinkyTofu backend derives every gate of the thin-first "
                "schedule from the LDS tokens; got %u" % ks["ScheduleIterAlg"])
    if ks["PrefetchLocalRead"] < 1:
        return "PrefetchLocalRead=0 leaves no late-fill slot; use 1 or higher"
    loopIters = ks["DepthU"] // ks["LocalSplitU"] // ks["InnerUnroll"]
    if ks.get("EnableMatrixInstruction", True):
        loopIters //= ks["MatrixInstK"]
    if ks["PrefetchLocalRead"] % loopIters == 0:
        return ("PrefetchLocalRead=%u is a multiple of LoopIters=%u; no late-fill slot "
                "remains" % (ks["PrefetchLocalRead"], loopIters))
    if ks["NumWaves"] <= 1:
        return "wave-separated TDM requires NumWaves > 1; got %u" % ks["NumWaves"]
    return None


def dcpSharedDescriptorSetReason(ks):
    """Why a divergent pair cannot run on its TDMFuse grouping, or None."""
    decoupled, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(ks)
    if decoupled and numLdsBlkA != numLdsBlkB and ks.get("TDMFuse") == 4:
        return "needs separate descriptor sets for A and B; TDMFuse 4 staggers regions of a shared set"
    if (decoupled and numLdsBlkA != numLdsBlkB and ks.get("TDMFuse", 0) == 0 and ks.get("NumWaves", 1) > 1
            and ks.get("enableTDMA") and ks.get("enableTDMB")):
        # The two sides fill at different points of a trip; one set per wave could do that only behind a NULL fill
        # or a wave branch in every trip.
        return ("needs TDMFuse 1-3: at TDMFuse 0 A and B share one descriptor set per wave, so each side's fill "
                "could only issue on its own behind a NULL fill or a wave branch in every trip")
    return None


def dcpScaleRidesTheOtherSet(ks):
    """True when a live MX scale rides the other data tensor's descriptor set."""
    group = tdmSharedScaleSet(ks) or ()
    owner = next((tc for tc in group if tc in TDM_DATA_TENSORS), None)
    return owner is not None and any(tc in TDM_SCALE_TENSORS and tdmMemberIsLive(ks, tc) and tc[-1] != owner
                                     for tc in group)


def dcpOneScaleSet(ks):
    """True when the live MX scales ride one data tensor's set and the other data tensor has a set of its own.

    A scale riding the other data tensor's set (TDMFuse 2/3) follows that set's LDS blocks and is read with it.
    """
    return tdmSharedScaleSetActive(ks)


def dcpThinSideAndAxis(ks):
    """(single-buffered side, ClusterDim axis whose peers share it), or None for equal blocks."""
    _, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(ks)
    if numLdsBlkA == numLdsBlkB:
        return None
    thin = "A" if numLdsBlkA < numLdsBlkB else "B"
    return thin, DCP_PEER_AXIS[thin]


def dcpThinSet(ks):
    """Tensors on the single-buffered side's blocks, or None for equal blocks."""
    thin = dcpThinSideAndAxis(ks)
    return None if thin is None else tuple(tc for tc in DCP_LDS_SIDE if dcpLdsSide(tc, ks) == thin[0])


def dcpThickThinIssueOrder(items):
    """Order items thickest-first; stable ties preserve tensor-count age order."""
    return tuple(item for _, item in sorted(items, key=lambda pair: -pair[0]))


def decoupledSingleBuffered(ks):
    """True when exactly one tensor has one LDS block and needs a refill barrier."""
    decoupled, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(ks)
    return decoupled and min(numLdsBlkA, numLdsBlkB) == 1 and max(numLdsBlkA, numLdsBlkB) > 1


def decoupledOneBlockBoth(ks):
    """True when both tensors occupy one LDS block in a per-tensor prefetch loop."""
    decoupled, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(ks)
    return decoupled and max(numLdsBlkA, numLdsBlkB) == 1 and bool(ks["PrefetchGlobalRead"])


def tdmWaveIssueOrder(ks, itemA, itemB):
    """Return A/B items in fill issue order: a divergent pair's single-buffered tensor first, else A, B.

    The first item is the side that issues first; `dcpThickTensor` names the sides.
    """
    _, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(ks)
    order = dcpThickThinIssueOrder(((numLdsBlkA, itemA), (numLdsBlkB, itemB)))
    return order[::-1] if dcpThinFirst(ks) else order


def dcpThickTensor(ks):
    """The double-buffered tensor of a divergent pair, or None when both have the same blocks."""
    _, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(ks)
    if numLdsBlkA == numLdsBlkB:
        return None
    return "A" if numLdsBlkA > numLdsBlkB else "B"


def dcpThinFirst(ks):
    """True for a divergent pair: every divergent pair runs the thin-first schedule.

    The single-buffered tensor issues first and stays one tile ahead in its one block. The
    double-buffered tensor keeps two tiles in flight: the prologue fills both of its blocks
    and every trip refills the block it has just read. Each trip's gate then waits for the
    thin refill and leaves the newest thick refill in flight.
    """
    return decoupledSingleBuffered(ks)


def dcpThinFirstUnsupportedReason(ks):
    """Why a divergent pair cannot run the thin-first schedule, or None."""
    if not decoupledSingleBuffered(ks):
        return "needs one tensor on one LDS block and the other on two"
    if TDMSplit.any_split(ks):
        return "needs TDMSplit=0 on both tensors: each side refills one region per trip"
    if not ((tdmFusePaired(ks) or tdmPairOnEveryWave(ks, "A", "B") or dcpOneScaleSet(ks))
            and dcpThickGateFromTokenPasses(ks)):
        # One descriptor set per side, so each wave issues one fill per side with its own token.
        return ("needs TDMFuse=1 with MX scales on both tensors, A and B on a set each on every wave, or one MX "
                "data tensor's set carrying the MX scales")
    if tdmStashedMembers(ks) and tuple(ks.get("ClusterDim") or (1, 1)) != (1, 1):
        # A riding scale with a wave of its own multicasts along its own tensor's axis (its member's Group1 takes that
        # mask) under the one cluster handshake a trip; a stashed one trades its set's mask around every issue.
        return "needs ClusterDim [1, 1] while a stashed MX scale rides the other data tensor's set"
    if tdmStashedMembers(ks) and dcpLdsSide(tdmStashedMembers(ks)[0], ks) == dcpThickTensor(ks):
        # The last-trip NULL clears the resident's enable word only; the stash would need its own, every trip.
        return ("needs four waves at TDMFuse=%u with MX scales on both tensors when the double-buffered %s carries "
                "them: on two waves %s fills from a stash of its own, which the last-trip NULL fill does not cover"
                % (ks["TDMFuse"], dcpThickTensor(ks), tdmStashedMembers(ks)[0]))
    if tdmStashedMembers(ks) and ks["HalfPLR"]:
        return ("needs HalfPLR=0 with a stashed MX scale (two waves at TDMFuse %u with MX scales on both tensors): the "
                "stash issues through a descriptor of its own, so HalfPLR's last-trip disable would need one more mask on "
                "every trip" % ks["TDMFuse"])
    if ks["HalfPLR"]:
        # Halving the single-buffered tensor moves its refill to the end of the trip (KernelWriter).
        if clusterEnabled(ks.get("ClusterDim", [1, 1])):
            # The HalfPLR loop holds several trips with a conditional exit after each; StinkyTofu keeps one cluster
            # handshake per loop head, so the later trips would run without one.
            return "needs ClusterDim [1, 1] with HalfPLR=%u" % ks["HalfPLR"]
    if ks["PrefetchLocalRead"] < 1:
        # The thin refill sits between the two sides' reads of one sub-iteration.
        return "needs PrefetchLocalRead >= 1; got %u" % ks["PrefetchLocalRead"]
    stepK = ks.get("MatrixInstK", 0) * ks.get("LocalSplitU", 1) * ks["InnerUnroll"]
    if stepK and ks["PrefetchLocalRead"] * stepK >= ks["DepthU"]:
        # The refill follows the last single-buffered reads of the current tile, which come one
        # sub-iteration before the first next-tile reads.
        return ("needs PrefetchLocalRead below the %u sub-iterations of a trip; got %u"
                % (ks["DepthU"] // stepK, ks["PrefetchLocalRead"]))
    refillIter = ks["DepthU"] // stepK - ks["PrefetchLocalRead"] - 1 if stepK else 0
    if refillIter > 0 and ks.get("InitCIterWmma", -1) != 0 and clusterEnabled(ks.get("ClusterDim", [1, 1])):
        # The init-C copy of the first sub-iteration rejoins the loop at sub-iteration 1. A later single-buffered
        # refill would put the trip's cluster handshake in the loop tail both entries share.
        return ("needs InitCIterWmma=0 or PrefetchLocalRead=%u under ClusterDim %s: the single-buffered refill sits "
                "in sub-iteration %u, after the init-C copy rejoins the loop"
                % (refillIter + ks["PrefetchLocalRead"], list(ks["ClusterDim"]), refillIter))
    if ks.get("TDMPlusLdsBuf", 0):
        return "does not support TDMPlusLdsBuf, which rotates every LDS token"
    if ks.get("ExpandPointerSwap", False):
        return "needs ExpandPointerSwap=0: the thick side renames its two blocks once per trip"
    if clusterEnabled(ks.get("ClusterDim", [1, 1])) and not ks.get("ClusterBarrier", False):
        # StinkyTofu places the per-trip cluster handshake in front of the single-buffered refill.
        return "needs ClusterBarrier under ClusterDim=%s" % list(ks["ClusterDim"])
    return dcpThinFirstPersistentReason(ks)


# Cluster shapes the thin-first schedule runs with a persistent strategy.
DCP_THIN_FIRST_PERSISTENT_CLUSTERS = ([1, 1], [2, 1], [4, 1], [1, 2], [1, 4], [2, 4], [4, 4])


def dcpThinFirstPersistentReason(ks):
    """Why the thin-first schedule cannot run on this persistent kernel, or None; None for every other kernel.

    Each tile primes its own blocks after the tile handoff, so only the plain static-grid walk is in scope.
    """
    if not isPersistent(ks):
        return None
    if ks.get("WorkAssignment", "StaticGrid") != "StaticGrid":
        return "needs WorkAssignment=StaticGrid with a persistent strategy; got %s" % ks["WorkAssignment"]
    if ks.get("PrefetchAcrossPersistent", 0):
        return ("does not support PrefetchAcrossPersistent: the next tile's first group would refill the "
                "single-buffered block while the last trip still reads it")
    if ks.get("ReuseAcrossPersistent", 0):
        return "does not support ReuseAcrossPersistent=%u" % ks["ReuseAcrossPersistent"]
    if isStreamK(ks) and ks.get("StreamKAtomic", 0):
        return "does not support StreamKAtomic=%u" % ks["StreamKAtomic"]
    if ks.get("DebugStreamK", 0):
        return "does not support DebugStreamK=%u" % ks["DebugStreamK"]
    clusterDim = list(ks.get("ClusterDim", [1, 1]))
    if clusterDim not in [list(c) for c in DCP_THIN_FIRST_PERSISTENT_CLUSTERS]:
        return ("supports ClusterDim %s with a persistent strategy; got %s"
                % (", ".join(str(list(c)) for c in DCP_THIN_FIRST_PERSISTENT_CLUSTERS), clusterDim))
    return None


def dcpPersistentTailReset(ks):
    """True when the persistent tail puts each side of a divergent pair back on its own first LDS copy."""
    return dcpThinFirst(ks) and isPersistent(ks)


def dcpTailResetSecondCopy(ks, tc):
    """(second-copy base, stride) the persistent tail reset tests `tc`'s descriptor against, or None.

    None for a single-buffered side: its descriptor never leaves its only block. The values are the ones the
    per-trip swap of the decoupled layout uses.
    """
    _, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(ks)
    if dcpLdsSide(tc, ks) == "A":
        numBlk, stride = numLdsBlkA, ks["LdsOffsetBlkA"]
    else:
        numBlk, stride = numLdsBlkB, ks["LdsOffsetBlkB"]
    if numBlk < 2:
        return None
    return ks["LdsOffset%s" % tc] + stride, stride


# StinkyTofu options for the thin-first schedule under a cluster barrier. ReduceClusterBarrierPerLoop keeps, in each
# loop, the handshake whose signal can lead its wait the furthest; the writer starts a block right ahead of the
# double-buffered refill, so that is the single-buffered refill's trigger in every layout, and the kernel gets one
# handshake per loop trip, in front of that refill. The signal lead is
# in StinkyTofu's estimated cycles; pinning it keeps the placement off its per-loop heuristic.
DCP_THIN_FIRST_CLUSTER_OPTIONS = {"ReduceClusterBarrierPerLoop": 1, "ClusterBarrierRule3SignalLeadCycles": 200}


def dcpThinFirstStinkyTofuOptions(ks):
    """StinkyTofu module options the thin-first schedule needs under a cluster barrier; empty for every other kernel."""
    if not (dcpThinFirst(ks) and ks.get("ClusterBarrier", False)):
        return {}
    return dict(DCP_THIN_FIRST_CLUSTER_OPTIONS)


def dcpLateFillIncrements(ks, thinTc):
    """Increment modules the divergent-pair late fill moves with the thin tensor's set, or None.

    None when no increment module moves with the thin set alone. The paired row advances each
    set in its own module. An
    every-wave pair of a divergent pair is split the same way (KernelWriterAssembly.globalReadIncrementAB); a set
    carrying both MX scales (TDMFuse 2/3) advances both data sets in one module, so both modules move.
    """
    if tdmFusePaired(ks) or tdmPairOnEveryWave(ks, "A", "B") or dcpOneScaleSet(ks):
        return ("globalReadIncrement%s" % thinTc,)
    return None


DCP_THICK_GATE_TOKENS = "tokens"


class DcpThickGate(NamedTuple):
    """How a divergent decoupled pair's thick-tensor gate gets relaxed."""
    mechanism: str
    tensorcnt: int


def decoupledThickGateRelaxation(ks):
    """Return the token gate of a divergent pair, or None.

    The single-buffered tensor issues first, so each trip's gate leaves the newest double-buffered refill
    outstanding. Wait-count insertion derives it from the LDS tokens, which needs A and B on separate
    descriptor sets.
    """
    decoupled, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(ks)
    if not (decoupled and numLdsBlkA != numLdsBlkB) or min(numLdsBlkA, numLdsBlkB) != 1:
        return None
    if not (tdmGroupingSeparatesAB(ks) and tdmSeparateABDescriptors(ks)):
        return None
    return DcpThickGate(DCP_THICK_GATE_TOKENS, 1)


def dcpThickGateFromTokenPasses(ks):
    """True when barrier rebuilding and wait-count insertion emit the relaxation."""
    return decoupledThickGateRelaxation(ks) is not None
