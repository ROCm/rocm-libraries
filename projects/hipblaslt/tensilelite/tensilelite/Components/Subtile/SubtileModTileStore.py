# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Store side of the "modtile" ownership of an odd MIWaveTile MX scale dimension (SubtileScaleEmit).

The edge guards and the addresses of a wave's mod tile in the store arms.
Functions take the kernel writer, as the global-read side does
(SubtileGREmit); the shared store code calls them only for a kernel whose
dimension has the ownership (modTileDim).
"""

from rocisa.code import Module
from rocisa.container import sgpr, vgpr
from rocisa.instruction import SAddU32, SCSelectB32, SMinU32, SMulI32, SSubU32, VAddU32, VSubU32

from .SubtileLsu import lsuEnabled
from .SubtileScaleEmit import isModSlot, modTileDim, modTileDistance, OddScaleResourceError, OddScaleSchemeError


def emitModTileGuard(writer, kernel, edgeModule, dim, guard, tmpS):
  """ "modtile" ownership along dim: the valid rows / columns of this wave, in slot order, into sgpr `guard`.

  Wave w owns tiles w*(n-1) .. +n-2 and tile W*(n-1)+w.  Its valid rows are
  counted in slot order (pair part, then the mod tile); the mod tiles lie
  behind every pair tile, so the count is monotonic and the block guards and
  exec masks work on it as on the count of a contiguous wave:
    rows = min(max(valid - w*(n-1)*16, 0), (n-1)*16) + min(max(valid - (W*(n-1)+w)*16, 0), 16)
  with valid = rows of this macrotile inside the matrix.

  On entry `guard` holds valid as the subtraction "size - workgroup * macrotile"
  just left it (SCC set when it is out of range) and tmpS the wave's index
  w along dim, within its LocalSplitU group; tmpS is consumed.

  The SCC contract: the first instruction emitted here selects on the borrow
  of that subtraction, so the subtraction has to be the last instruction the
  caller added to edgeModule that writes SCC.  Scalar shifts, ands and
  compares all write it; whatever the caller still has to compute for tmpS
  (the LocalSplitU group split of the N index) goes ahead of the subtraction.
  """
  numWaves, waveTiles = modTileDim(writer, dim)
  tile = kernel["MatrixInstM"] if dim == 0 else kernel["MatrixInstN"]
  pair = (waveTiles - 1) * tile
  what, whats = ("row", "rows") if dim == 0 else ("column", "columns")
  modS = writer.sgprPool.checkOut(1, "subtileModTile%s" % whats.capitalize(), preventOverflow=False)
  edgeModule.add(SCSelectB32(dst=sgpr(guard), src0=0, src1=sgpr(guard), comment="0 if OOB"))
  edgeModule.add(SMulI32(dst=sgpr(modS), src0=sgpr(tmpS), src1=tile, comment="w * %d" % tile))
  edgeModule.add(SAddU32(dst=sgpr(modS), src0=sgpr(modS), src1=numWaves * pair,
                         comment="first %s of the mod tile = (W*(n-1) + w) * %d" % (what, tile)))
  edgeModule.add(SSubU32(dst=sgpr(modS), src0=sgpr(guard), src1=sgpr(modS), comment="valid - mod tile %s" % what))
  edgeModule.add(SCSelectB32(dst=sgpr(modS), src0=0, src1=sgpr(modS), comment="0 if the mod tile is OOB"))
  edgeModule.add(SMinU32(dst=sgpr(modS), src0=sgpr(modS), src1=tile, comment="valid %s of the mod tile" % whats))
  edgeModule.add(SMulI32(dst=sgpr(tmpS), src0=sgpr(tmpS), src1=pair, comment="first %s of the pair part = w * (n-1) * %d" % (what, tile)))
  edgeModule.add(SSubU32(dst=sgpr(guard), src0=sgpr(guard), src1=sgpr(tmpS), comment="valid - pair part %s" % what))
  edgeModule.add(SCSelectB32(dst=sgpr(guard), src0=0, src1=sgpr(guard), comment="0 if the pair part is OOB"))
  edgeModule.add(SMinU32(dst=sgpr(guard), src0=sgpr(guard), src1=pair, comment="valid %s of the pair part" % whats))
  edgeModule.add(SAddU32(dst=sgpr(guard), src0=sgpr(guard), src1=sgpr(modS),
                         comment=("remainder = valid rows of this wave in slot order" if dim == 0
                                  else "validN_wave = valid columns of this wave in slot order")))
  writer.sgprPool.checkIn(modS)


##############################################################################
# "modtile" ownership (odd MIWaveTile MX scales, SubtileScaleEmit): the last M
# slot of wave w is tile W*(n-1)+w of the macrotile, which lies
# (W-1)*(n-1) - w*(n-2) tiles past "pair-part base + the slot's static offset".
# The subtile element stores of D / TD and loads of C address a slot as
# coord0-based register plus that static offset; their call sites in
# GlobalWriteBatch (_addStoreSlot, _readCSlot) move the address register by
# the per-wave distance for a mod-tile element around addStore / readInput
# (modTileStoreShift, modTileReadShift, modTileUnshift): the float32
# destination's stores and the loads of C.  (The single-tile store of the
# 16-bit destinations builds its own address.)
#
# That distance, (W-1)*(n-1) - w*(n-2) tiles, depends only on the wave.  A
# store arm (one globalWriteElementBatch) computes it once per modtile
# dimension, in rows / columns, into an sgpr it holds to the end of the arm
# (modTileDistHold / modTileDistBegin / modTileDistEnd); the uses scale it (bytes per row,
# strides) into their own scratch.  The entry code is only emitted for an arm
# that uses the distance.  This is the only form: a store arm that cannot
# hold the sgpr within the budget drops the kernel as a register overflow
# does (OddScaleResourceError, error code -2).
##############################################################################


def modTileDistHold(writer):
  """Store-arm entry, before the batches are sized: take the distance sgprs.

  The store sizes its batches from the sgprs left under the cap
  (StoreState), so the hold has to be in the pool by then: an arm that
  cannot spare it fails here, by name, not as a batch that overflows later.
  """
  if writer.states.modTileDist:
    raise OddScaleSchemeError("%s: a store arm takes the mod-tile distance while another holds it (store arms do not nest)" % writer.states.kernelName)
  for dim in (0, 1):
    if modTileDim(writer, dim) is None:
      continue
    entry = Module("modTileDist%u" % dim)
    before = writer.sgprPool.size()
    try:
      sDist = writer.sgprPool.checkOut(1, "modTileDist%u" % dim, preventOverflow=False)
    except RuntimeError as ex:
      # the pool refusing to grow (occupancy limit)
      raise OddScaleResourceError("%s: \"modtile\" on dimension %u: no sgpr for the mod-tile distance of a store arm (%s)"
                                % (writer.states.kernelName, dim, ex)) from ex
    if writer.sgprPool.size() > max(before, writer.states.regCaps["MaxSgpr"]):
      raise OddScaleResourceError(
          "%s: \"modtile\" on dimension %u: holding the mod-tile distance for a store arm needs %u sgprs, the limit is %u"
          % (writer.states.kernelName, dim, writer.sgprPool.size(), writer.states.regCaps["MaxSgpr"]))
    writer.states.modTileDist[dim] = [sDist, entry, False]


def modTileDistBegin(writer, kernel, module):
  """Store-arm entry: the place the computation of the held distances goes."""
  for dim in sorted(writer.states.modTileDist):
    module.add(writer.states.modTileDist[dim][1])


def modTileDistEnd(writer):
  for sDist, _, _ in writer.states.modTileDist.values():
    writer.sgprPool.checkIn(sDist)
  writer.states.modTileDist = {}


def modTileDistSgpr(writer, kernel, dim):
  """The sgpr holding this wave's mod tile distance along dim, in rows (dim 0) / columns (dim 1), in the current store arm."""
  held = writer.states.modTileDist.get(dim)
  if held is None:
    raise OddScaleSchemeError("%s: mod-tile distance of dimension %u used outside a store arm" % (writer.states.kernelName, dim))
  sDist, entry, emitted = held
  if not emitted:
    numWaves, waveTiles = modTileDim(writer, dim)
    tile = kernel["MatrixInstM"] if dim == 0 else kernel["MatrixInstN"]
    what = "rows" if dim == 0 else "columns"
    if dim == 0:
      writer.emitWaveIndex(kernel, entry, sDist, modulo=numWaves)
    else:
      # the LocalSplitU group index sits above the wave's N index: drop it
      writer.emitWaveIndex(kernel, entry, sDist, divide=kernel["MIWaveGroup"][0],
                           modulo=numWaves if lsuEnabled(kernel) else None,
                           modComment="waveIdN within its LocalSplitU group")
    distBase, distPerWave = modTileDistance(numWaves, waveTiles)
    entry.add(SMulI32(dst=sgpr(sDist), src0=sgpr(sDist), src1=distPerWave * tile, comment="w * (n-2) tiles"))
    entry.add(SSubU32(dst=sgpr(sDist), src0=distBase * tile, src1=sgpr(sDist),
                      comment="mod tile distance: (W-1)*(n-1) - w*(n-2) tiles, in %s (held for this store arm)" % what))
    held[2] = True
  return sDist


def modTileDistScaled(writer, module, kernel, dim, unit, tmpS):
  """The mod tile distance times a positive integer `unit`: the held sgpr itself for unit 1, else tmpS."""
  if unit != int(unit) or unit < 1:
    raise OddScaleSchemeError("%s: mod-tile distance scaled by %r, not by a positive integer" % (writer.states.kernelName, unit))
  sDist = modTileDistSgpr(writer, kernel, dim)
  if unit == 1:
    return sDist
  module.add(SMulI32(dst=sgpr(tmpS), src0=sgpr(sDist), src1=int(unit), comment="mod tile distance * %u" % unit))
  return tmpS


def _modTileAddrShift(writer, kernel, module, addrCalc, addrVgprIdx, bytesPerRow):
  """Add the mod tile's per-wave row distance to an address vgpr; returns (sgpr to subtract, scratch to free), or None."""
  if addrVgprIdx is None or not isModSlot(writer, 0, addrCalc.coordOffset0):
    return None
  tmpS = writer.sgprPool.checkOut(1, "modTileAddrShift", preventOverflow=False)
  sShift = modTileDistScaled(writer, module, kernel, 0, bytesPerRow, tmpS)
  module.add(VAddU32(dst=vgpr(addrVgprIdx), src0=vgpr(addrVgprIdx), src1=sgpr(sShift), comment="address of the wave's mod tile"))
  return (sShift, tmpS)


def _modTileAddrUnshift(writer, module, addrVgprIdx, shift):
  if shift is None:
    return
  sShift, tmpS = shift    # the sgpr holding the distance, the scratch to return
  module.add(VSubU32(dst=vgpr(addrVgprIdx), src0=vgpr(addrVgprIdx), src1=sgpr(sShift), comment="back to the pair part's address"))
  writer.sgprPool.checkIn(tmpS)


def modTileStoreShift(writer, kernel, module, ss, tc: str, addrCalc):
  """Before addStore of a subtile D / TD element: move its address onto the wave's mod tile; returns what modTileUnshift takes."""
  addrIdx, bytesPerRow = None, 0
  # Only where the slot is addressed as shared base + static offset; the
  # per-element (edge) form derives the address from the element's coord0,
  # which AddrCalculation.emitAddressCoordIncrement has already moved.
  if kernel["BufferStore"] and kernel.get("UseSubtileImpl") and ss.optSingleColVgpr:
    if tc == 'D':
      addrIdx, bytesPerRow = addrCalc.addrDVgpr, writer.states.bpeCexternal
    elif tc == 'TD':
      addrIdx = addrCalc.addrGSUSyncVgprs
      bytesPerRow = writer.states.bpr * kernel["ProblemType"]["DestDataType"].numRegisters()
  return addrIdx, _modTileAddrShift(writer, kernel, module, addrCalc, addrIdx, bytesPerRow)


def modTileReadShift(writer, kernel, module, ss, tc: str, dataType, addrCalc, addr):
  """Before readInput of a subtile C element: move its address onto the wave's mod tile; returns what modTileUnshift takes."""
  addrIdx, bytesPerRow = None, 0
  if kernel["BufferStore"] and kernel.get("UseSubtileImpl") and ss.optSingleColVgpr:
    addrIdx = addr
    if dataType == kernel["ProblemType"]["ComputeDataType"]:
      bytesPerRow = writer.states.bpeCinternal
    elif tc == 'C' and kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel":
      bytesPerRow = writer.states.bpr * kernel["ProblemType"]["DestDataType"].numRegisters()
    else:
      bytesPerRow = writer.states.bpeCexternal
  return addrIdx, _modTileAddrShift(writer, kernel, module, addrCalc, addrIdx, bytesPerRow)


def modTileUnshift(writer, module, shifted):
  """After the store / read: the address register back on the pair part."""
  addrIdx, shift = shifted
  _modTileAddrUnshift(writer, module, addrIdx, shift)
