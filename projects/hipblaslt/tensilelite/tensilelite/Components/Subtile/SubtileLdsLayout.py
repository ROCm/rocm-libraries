################################################################################
#
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
################################################################################
"""LDS layout for the subtile path.

LDS is packed as a flat sequence of per-operand regions::

    | A strips | B strips | MX scale A | MX scale B |
    0          offsetB    offsetMXSA   offsetMXSB

`computeLdsLayout` sizes them and returns the start offsets, which emitters read
back off the writer as ``ldsStartOffset<tc>`` / ``ldsTotalSize``.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, Tuple

from ...Common import roundUpToNearestMultiple
from .Kernel import TileInfo, selectABGeometry, selectDGeometry, selectMXScaleGeometry
from .SubtileTLUSwizzle import stripStrideBytes, swizzlePadPerStrip

# A GR load round covers one MMA tile in M and two in K; when four or more waves
# cooperate on that round it widens to two tiles in M.  LR is always the base
# shape regardless of wave config.
_GR_SUBTILE_SHAPE_BASE = (1, 2)
_GR_SUBTILE_SHAPE_WIDE = (2, 2)
_GR_WAVES_TO_WIDEN = 4

# states.overflowedResources code meaning "the LDS layout exceeds the device".
_LDS_OVERFLOW_RESOURCE_CODE = 8

_AB_OPERANDS = ('A', 'B')
_MX_SCALE_OPERANDS = ('MXSA', 'MXSB')


def mxBlockOf(kernel: dict, tc: str) -> int:
  """MXBlock size for operand 'A'/'B' (0 when that operand carries no scales)."""
  return kernel["ProblemType"].get("MXBlock%s" % tc, 0)


def selectGRSubtileShape(kernel: dict, tc: str) -> Tuple[int, int]:
  """GR subtile shape for one operand, from how many waves share its load.

  The waves cooperating on an operand are the ones spanning the *other* free
  dimension: a 1x4 wave group has 4 waves sharing A's load and 1 sharing B's.
  """
  waveGroup = kernel["MIWaveGroup"]
  numWaves = waveGroup[0] * waveGroup[1]
  wavesInFreeDim = waveGroup[0 if tc == 'A' else 1]
  wavesCooperating = numWaves // wavesInFreeDim
  return (_GR_SUBTILE_SHAPE_WIDE if wavesCooperating >= _GR_WAVES_TO_WIDEN
          else _GR_SUBTILE_SHAPE_BASE)


def matrixInfoOf(writer, tc: str):
  """The writer's per-operand state slot ('A' -> states.a, 'MXSA' -> states.mxsa)."""
  slots = {
    'A'    : writer.states.a,
    'B'    : writer.states.b,
    'D'    : writer.states.d,
    'MXSA' : writer.states.mxsa,
    'MXSB' : writer.states.mxsb,
  }
  if tc not in slots:
    raise ValueError("unknown subtile operand %r" % tc)
  return slots[tc]


def tileInfoOf(writer, tc: str):
  """The TileInfo built for one operand by `initSubtileInfo`."""
  return matrixInfoOf(writer, tc).tileInfo


def initSubtileInfo(writer, kernel: dict, tc: str):
  """Build the TileInfo for one operand and attach it to the writer's state."""
  matrixInfo = matrixInfoOf(writer, tc)
  if tc == 'D':
    geometry = selectDGeometry(kernel)
  elif tc in _AB_OPERANDS:
    matrixInfo.grSubtileShape = selectGRSubtileShape(kernel, tc)
    geometry = selectABGeometry(kernel, tc)
  else:
    geometry = selectMXScaleGeometry(kernel, tc)
  matrixInfo.tileInfo = TileInfo(geometry, tc, writer, kernel)


def initSubtileInfos(writer, kernel: dict):
  """Build TileInfos for every operand this kernel uses."""
  for tc in ('A', 'B', 'D'):
    initSubtileInfo(writer, kernel, tc)
  for tc in _AB_OPERANDS:
    if mxBlockOf(kernel, tc) > 0:
      initSubtileInfo(writer, kernel, 'MXS%s' % tc)


def subtileRegionSize(tileInfo, macroTile: int, ldsRowBankSize: int) -> int:
  """Bytes reserved for one operand's subtile strips, including alignment.

  Sized from *this* operand's subtileSize: on an asymmetric tile, charging B the
  A granularity would round B's strips up to A's much larger stack.

  LocalSplitU does not enter here.  The groups share one tile of the loop's
  whole DepthU -- they divide who reads it, not what is fetched -- so the
  footprint is the same as an unsplit kernel's at the same DepthU.
  """
  numStrips = int(tileInfo.globalSubtileGrid[0] * tileInfo.globalSubtileGrid[1])
  payload = (int(numStrips * tileInfo.subtileSize)
             + int(tileInfo.ldsRowPadBytes) * macroTile
             + swizzlePadPerStrip(tileInfo) * numStrips)

  # Regions are measured in subtiles but filled by DTL write groups, so round to
  # a whole group or a trailing partial spills into the next operand; at most one
  # subtile per write there is nothing to round.  Floor at an LDS bank row either
  # way, so the swizzle maps the same way in every region.
  subtilesPerWrite = tileInfo.loadRatioGR
  writeGroupBytes = (int(math.ceil(subtilesPerWrite) * tileInfo.subtileSize)
                     if subtilesPerWrite > 1 else 0)
  return roundUpToNearestMultiple(payload, max(writeGroupBytes, int(ldsRowBankSize)))


def subtileGroupStride(tileInfo) -> int:
  """Bytes from one LocalSplitU group's K slice of a region to the next.

  The region holds the whole DepthU as ``globalSubtileGrid[1]`` K windows, one
  after another, each window being ``globalSubtileGrid[0]`` strips (the LR and
  GR address a strip as ``sId0 + sId1 * globalSubtileGrid[0]``).  A group owns
  a whole number of those windows, so its slice starts a fixed number of bytes
  in and the local read reaches it with one add.

  Zero when the kernel does not split K, so the caller adds nothing.
  """
  lsu = int(getattr(tileInfo, "lsu", 1))
  if lsu <= 1:
    return 0
  windows = int(tileInfo.globalSubtileGrid[1])
  assert windows % lsu == 0, \
      "LocalSplitU=%d does not divide %s's %d K windows" % (lsu, tileInfo.tc, windows)
  return ((windows // lsu) * int(tileInfo.globalSubtileGrid[0])
          * stripStrideBytes(tileInfo))


def _mxScaleRegionSize(tileInfo, kernel: dict) -> int:
  """Bytes reserved for one MX scale operand.

  Counted from the waves rather than from the tile, because the GR is one DTL
  load per thread and `lds` is only legal on a few load widths -- notably not
  the 8 bytes a narrower split would ask for.  So the width stays at b128 and
  the block is whatever that fills.

  LocalSplitU does not widen this.  The groups read the same scales their
  shared A and B tiles need, so they share one region: each group's waves
  write the same bytes to the same place, and each group then reads out only
  the K slice it will multiply (``_mxScaleGroupStride``).
  """
  numWaves = kernel["MIWaveGroup"][0] * kernel["MIWaveGroup"][1]
  return tileInfo.loadWidthGR * kernel["WavefrontSize"] * numWaves


def _mxScaleGroupStride(tileInfo, kernel: dict) -> int:
  """Bytes from one LocalSplitU group's slice of the shared scales to the next.

  The block holds one iteration's scale column, contiguous in K along the
  thread index, so a group's slice is that column divided by the group count
  -- the same quantity the per-iteration scale SRD advance steps over.

  Zero when the kernel does not split K.
  """
  lsu = int(getattr(tileInfo, "lsu", 1))
  if lsu <= 1:
    return 0
  column = int(tileInfo.lrSubtileSize * tileInfo.lrGlobalSubtileGrid[1])
  assert column % lsu == 0, \
      "LocalSplitU=%d does not divide %s's %d-byte scale column" \
      % (lsu, tileInfo.tc, column)
  return column // lsu


@dataclass
class SubtileLdsLayout:
  """Start offset of each operand's LDS region, and the total they occupy."""
  offsets: Dict[str, int] = field(default_factory=dict)
  # Bytes between consecutive LocalSplitU wave groups' slices of a region.
  # Equal to the region size when LocalSplitU is 1.
  groupStrides: Dict[str, int] = field(default_factory=dict)
  totalSize: int = 0


# Writer attribute each region publishes.  Spelled out rather than built from a
# format string so the names the emit paths read are greppable to their source.
_LDS_START_ATTR = {
    'A':    "ldsStartOffsetA",
    'B':    "ldsStartOffsetB",
    'MXSA': "ldsStartOffsetMXSA",
    'MXSB': "ldsStartOffsetMXSB",
}

# Bytes from one LocalSplitU wave group's slice of a region to the next.
_LDS_GROUP_STRIDE_ATTR = {
    'A':    "ldsGroupStrideA",
    'B':    "ldsGroupStrideB",
    'MXSA': "ldsGroupStrideMXSA",
    'MXSB': "ldsGroupStrideMXSB",
}


def computeLdsLayout(writer, kernel: dict) -> SubtileLdsLayout:
  """Lay out A, B and (when present) the MX scale regions in LDS."""
  archCaps = writer.states.archCaps
  ldsRowBankSize = archCaps["LDSBankCount"] * archCaps["LDSBankWidth"]
  macroTiles = {'A': kernel["MacroTile0"], 'B': kernel["MacroTile1"]}

  sizes = [(tc,
            subtileRegionSize(tileInfoOf(writer, tc), macroTiles[tc], ldsRowBankSize),
            subtileGroupStride(tileInfoOf(writer, tc)))
           for tc in _AB_OPERANDS]
  # Scale regions are sized as a pair, so scales on one side only get no region
  # here -- initSubtileInfos builds a TileInfo per scaled operand regardless.
  if all(mxBlockOf(kernel, tc) > 0 for tc in _AB_OPERANDS):
    sizes += [(tc,
               _mxScaleRegionSize(tileInfoOf(writer, tc), kernel),
               _mxScaleGroupStride(tileInfoOf(writer, tc), kernel))
              for tc in _MX_SCALE_OPERANDS]

  # Each region starts at the next free byte, in order.
  layout = SubtileLdsLayout()
  for tc, size, groupStride in sizes:
    layout.offsets[tc] = layout.totalSize
    layout.groupStrides[tc] = groupStride
    layout.totalSize += size
  return layout


def lsuReductionBytes(kernel: dict) -> int:
  """Bytes the LocalSplitU epilogue needs to exchange partial sums.

  Each of the LocalSplitU groups stages its whole MacroTile0 x MacroTile1 of
  accumulators so the reduction can sum them.  Mirrors the ``ldsNumBytesReduction``
  Solution.py folds into the non-subtile LdsNumBytes, including the cap: when
  the full set does not fit, ``LocalSplitUReuseLDS`` says how many passes the
  reduction takes and the region is the whole device allowance.

  Zero when the kernel does not split K.
  """
  if int(kernel.get("LocalSplitU", 1)) <= 1:
    return 0
  full = (int(kernel["LocalSplitU"]) * int(kernel["MacroTile0"])
          * int(kernel["MacroTile1"])
          * int(kernel["ProblemType"]["ComputeDataType"].numBytes()))
  maxLds = int(kernel["MaxLDS"])
  return maxLds if full > maxLds else full


def applyLdsLayout(writer, kernel: dict) -> SubtileLdsLayout:
  """Build the subtile TileInfos, lay out LDS, and publish the result.

  Sets ``kernel["LdsNumBytes"]`` and flags an LDS overflow on the writer when
  the layout does not fit the device.
  """
  initSubtileInfos(writer, kernel)

  layout = computeLdsLayout(writer, kernel)
  for tc, offset in layout.offsets.items():
    setattr(writer, _LDS_START_ATTR[tc], offset)
  for tc, stride in layout.groupStrides.items():
    setattr(writer, _LDS_GROUP_STRIDE_ATTR[tc], stride)
  writer.ldsTotalSize = layout.totalSize

  # The reduction region is not laid out alongside the operands: it reuses the
  # whole allocation once the loop is done with it.  So it enters as a floor on
  # the total rather than as another region, which is how Solution.py folds it
  # into the LdsNumBytes this line overwrites.
  kernel["LdsNumBytes"] = max(1, int(layout.totalSize * kernel["NumLdsBlk"]),
                              lsuReductionBytes(kernel))
  if kernel["LdsNumBytes"] > writer.states.archCaps["DeviceLDS"]:
    writer.states.overflowedResources = _LDS_OVERFLOW_RESOURCE_CODE
  return layout
