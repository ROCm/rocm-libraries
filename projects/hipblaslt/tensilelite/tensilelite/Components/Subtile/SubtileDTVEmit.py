# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""DirectToVgprA for host pre-shuffled A on the subtile path.

A pre-shuffled MFMA A tile is one contiguous block of mmaTileBytes (16 rows by
one MatrixInstK of K), laid out so that lane l reads 16 bytes at l * 16 and
again one wavefront-width later.  Those bytes are exactly what the LDS path
copies and reads back, so the same buffer_loads can fill the operand VGPRs
without the LDS round trip.

Block addresses on the pre-shuffled tensor:
  tile row block  -> blockRow * 16 * StrideA0I   (one block row holds 16 rows); the wave at M position
                     w owns blocks [w * tilesPerWave, (w + 1) * tilesPerWave), except under the "modtile"
                     ownership of an odd tile count, where it owns tilesPerWave - 1 blocks from
                     w * (tilesPerWave - 1) and the mod block at W * (tilesPerWave - 1) + w.  Waves along
                     N at the same M position load the same blocks into their own registers.
  K window        -> window * mmaTileBytes
  half of a tile  -> half * wavefrontSize * 16

The K window and half offset does not fit the 12-bit instruction offset beyond the
second window (DepthU above 256), so its multiple of 4096 rides in soffset and the
remainder in the instruction offset.  The gfx950 buffer range check counts soffset
together with the vgpr and instruction offsets (probed with a raw dwordx4 load), so
the SRD limit still zero-fills a window past the end of the tensor.  This is hardware
behavior measured on gfx950, not an architectural guarantee: LLVM's raw buffer intrinsics
document soffset as excluded from bounds checking (see _dtlKStepOperands in SubtileGREmit.py).
The soffset values are loop-invariant, so they live in SGPRs set once, not in an s_mov per load.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from rocisa.container import MUBUFModifiers, vgpr, sgpr
from rocisa.code import Module
from rocisa.instruction import (BufferLoadB128, SAddU32, SMovB32, SMulI32, SSubU32, VAndB32,
                                VLShiftLeftB32, VLShiftRightB32, VMulLOU32, VAddU32)
from .SubtileScaleEmit import modTileDim

LOAD_WIDTH_BYTES = 16
BUFFER_OFFSET12_MASK = 0xFFF


@dataclass
class DtvAOffsets:
  """Offset registers for the A global loads of one wave."""
  # voffsets[t] is the per-lane byte offset of wave-local tile t.
  voffsets: List[int] = field(default_factory=list)
  # soffsets[b] is the SGPR holding the K window byte offset b, a nonzero multiple of 4096.
  soffsets: Dict[int, int] = field(default_factory=dict)


def dtvLoadsPerTile(mmaTileBytes: int, wavefrontSize: int) -> int:
  """Wave-wide dwordx4 loads that fill one MFMA A tile."""
  loadBytes = wavefrontSize * LOAD_WIDTH_BYTES
  assert mmaTileBytes % loadBytes == 0, "mfma tile is not a whole number of wave loads"
  return mmaTileBytes // loadBytes


def _mmaTileBytes(tileInfo) -> int:
  return int(tileInfo.mmaTileShape[0] * tileInfo.mmaTileShape[1] * tileInfo.bpe)


def dtvLoadsPerAtom(kernel, tileInfo) -> int:
  """Buffer loads one scheduled A load (an MFMA tile of one K window) issues."""
  return dtvLoadsPerTile(_mmaTileBytes(tileInfo), kernel["WavefrontSize"])


def dtvLoadsPerDepthU(kernel, tileInfo, numSubIterK: int) -> int:
  """Buffer loads one wave issues for the whole A operand of one DepthU."""
  return int(tileInfo.localMMATileGrid[0]) * numSubIterK * dtvLoadsPerAtom(kernel, tileInfo)


def dtvLoadOffsets(subIterK: int, mmaTileBytes: int, wavefrontSize: int,
                   extraBytes: int = 0) -> List[Tuple[int, int]]:
  """(soffset bytes, offset12) of each load of one A tile at K window subIterK, in register order.

  extraBytes moves the load that many bytes further along K, for a load of a later DepthU than the SRD's.
  """
  base = subIterK * mmaTileBytes + extraBytes
  step = wavefrontSize * LOAD_WIDTH_BYTES
  offsets = [base + i * step for i in range(dtvLoadsPerTile(mmaTileBytes, wavefrontSize))]
  return [(offset & ~BUFFER_OFFSET12_MASK, offset & BUFFER_OFFSET12_MASK) for offset in offsets]


def dtvDepthUBytes(tileInfo, numWindows: int) -> int:
  """Bytes of the A tensor one DepthU spans along K."""
  return numWindows * _mmaTileBytes(tileInfo)


def dtvSoffsetBytes(numWindows: int, mmaTileBytes: int, wavefrontSize: int,
                    withNextDepthU: bool = False) -> List[int]:
  """The distinct nonzero soffset values the K windows of one DepthU need, and of the next one's if asked."""
  extras = (0, numWindows * mmaTileBytes) if withNextDepthU else (0,)
  return sorted({soffset for extra in extras for window in range(numWindows)
                 for soffset, _ in dtvLoadOffsets(window, mmaTileBytes, wavefrontSize, extra) if soffset})


def _checkOutSoffsetSgpr(writer, soffsetBytes: int) -> int:
  tag = "allocDtvOffsetRegs_soffset%u" % soffsetBytes
  sgprIdx = writer.sgprPool.checkOut(1, tag=tag, preventOverflow=False)
  if sgprIdx + 1 <= writer.states.regCaps["MaxSgpr"]:
    return sgprIdx
  writer._reportTmpSgprOverflow(1, tag)
  if writer.db["AssertOnSgprOverflow"]:
    writer.sgprPool.checkIn(sgprIdx)
    raise RuntimeError("dtv k window soffset SGPR overflow")
  writer.stopOnOverflowedResources(writer.states.kernel)
  return sgprIdx


def allocDtvOffsetRegs(writer, kernel, tileInfo) -> DtvAOffsets:
  """One per-lane offset VGPR per wave-local tile and one SGPR per K window soffset."""
  numTiles = int(tileInfo.localMMATileGrid[0])
  numWindows = kernel["DepthU"] // kernel["MatrixInstK"]
  regs = DtvAOffsets(voffsets=[
      writer.vgprPool.checkOut(1, tag="allocDtvOffsetRegs_voffset") for _ in range(numTiles)])
  for soffsetBytes in dtvSoffsetBytes(numWindows, _mmaTileBytes(tileInfo), kernel["WavefrontSize"]):
    regs.soffsets[soffsetBytes] = _checkOutSoffsetSgpr(writer, soffsetBytes)
  return regs


def allocDtvRingSoffsets(writer, kernel, tileInfo) -> Module:
  """The soffset SGPRs the late ring's loads of the next DepthU need beyond those of allocDtvOffsetRegs.

  The ring is chosen after the offset registers are allocated, so these are taken once it is, and set before
  the preloop.  A value that already has an SGPR keeps it.
  """
  regs = tileInfo.dtvOffsets
  numWindows = kernel["DepthU"] // kernel["MatrixInstK"]
  module = Module("DTV A ring offsets")
  for soffsetBytes in dtvSoffsetBytes(numWindows, _mmaTileBytes(tileInfo), kernel["WavefrontSize"], True):
    if soffsetBytes in regs.soffsets:
      continue
    regs.soffsets[soffsetBytes] = _checkOutSoffsetSgpr(writer, soffsetBytes)
    module.add(SMovB32(dst=sgpr(regs.soffsets[soffsetBytes]), src=hex(soffsetBytes),
                       comment="A DTV: K offset %u of the next DepthU beyond the 12-bit immediate" % soffsetBytes))
  return module


def shiftDtvRingSrdLimit(kernel, tileInfo, extend: bool) -> Module:
  """Grow or shrink the A buffer limit by one DepthU.

  The limit ends at the last tile row's current DepthU, as the loads of that DepthU need.  The ring's loads of the
  next DepthU lie one DepthU further, so the main loop gets the limit grown by that.  The tail loop tightens the
  limit to the remaining K from the original, so it is given the original back first.
  """
  numWindows = kernel["DepthU"] // kernel["MatrixInstK"]
  module = Module("DTV A ring SRD limit")
  op = SAddU32 if extend else SSubU32
  module.add(op(dst=sgpr("SrdA+2"), src0=sgpr("SrdA+2"), src1=dtvDepthUBytes(tileInfo, numWindows),
                comment="A DTV: %s the buffer limit by the next DepthU the ring loads" % ("grow" if extend else "restore")))
  return module


def deallocDtvOffsetRegs(writer, regs: DtvAOffsets):
  for voffset in regs.voffsets:
    writer.vgprPool.checkIn(voffset)
  for sgprIdx in regs.soffsets.values():
    writer.sgprPool.checkIn(sgprIdx)


def _emitWaveRowBlocks(writer, module, kernel, regs: DtvAOffsets, modTile: bool):
  """Leave the first row block of the wave in a VGPR and return it, or None for a single wave along M.

  A wave owns row blocks [w * n, (w + 1) * n) of the macro tile.  Under the "modtile" ownership of an odd
  tile count (n >= 3, several waves) it owns n - 1 of them from w * (n - 1) on and one mod tile at
  W * (n - 1) + w instead, which is parked in the last tile's offset register until the tile loop.
  """
  numWavesM = kernel["MIWaveGroup"][0]
  if numWavesM == 1:
    return None
  numTiles = len(regs.voffsets)
  waveRow = writer.vgprPool.checkOut(1, tag="initDtvOffsets_waveRow")
  # M waves are the fastest wave index, as in the LDS read partition of A, so the mask drops the N position.
  module.add(VLShiftRightB32(dst=vgpr(waveRow), shiftHex=hex(kernel["WavefrontSize"].bit_length() - 1),
                             src=vgpr("Serial"), comment="A DTV: wave id"))
  module.add(VAndB32(dst=vgpr(waveRow), src0=hex(numWavesM - 1), src1=vgpr(waveRow),
                     comment="A DTV: wave position along M"))
  ownedTiles = numTiles
  if modTile:
    ownedTiles = numTiles - 1
    module.add(VAddU32(dst=vgpr(regs.voffsets[-1]), src0=numWavesM * ownedTiles, src1=vgpr(waveRow),
                       comment="A DTV: row block of the mod tile"))
  module.add(VMulLOU32(dst=vgpr(waveRow), src0=ownedTiles, src1=vgpr(waveRow),
                       comment="A DTV: first tile row block of the wave"))
  return waveRow


def initDtvOffsets(writer, kernel, tileInfo, regs: DtvAOffsets) -> Module:
  """Compute the per-tile lane offsets once per tile, before the preloop."""
  module = Module("DTV A offsets")
  # 32-bit offsets cannot overflow: SrdA is already advanced to the macro tile, so a
  # voffset spans at most the rows of one macro tile.
  wavefrontSize = kernel["WavefrontSize"]
  tileRows = int(tileInfo.mmaTileShape[0])
  numWavesM = kernel["MIWaveGroup"][0]
  assert numWavesM & (numWavesM - 1) == 0, "wave id mask needs a power-of-two M wave count"
  numTiles = len(regs.voffsets)
  modTile = modTileDim(writer, 0) is not None
  if modTile:
    # This load is the global read that realises the ownership (Kernel.mainLoop checks it).
    writer.states.modTileGlobalReadDims.add(0)

  for soffsetBytes, sgprIdx in regs.soffsets.items():
    module.add(SMovB32(dst=sgpr(sgprIdx), src=hex(soffsetBytes),
                       comment="A DTV: K window offset %u beyond the 12-bit immediate" % soffsetBytes))
  waveRow = _emitWaveRowBlocks(writer, module, kernel, regs, modTile)
  lane = writer.vgprPool.checkOut(1, tag="initDtvOffsets_lane")
  rowBlock = writer.vgprPool.checkOut(1, tag="initDtvOffsets_rowBlock") if waveRow is not None else None
  rowStep = writer.sgprPool.checkOut(1, tag="initDtvOffsets_rowStep", preventOverflow=False)

  module.add(VAndB32(dst=vgpr(lane), src0=wavefrontSize - 1, src1=vgpr("Serial"),
                     comment="A DTV: lane id"))
  module.add(VLShiftLeftB32(dst=vgpr(lane), shiftHex=hex(LOAD_WIDTH_BYTES.bit_length() - 1),
                            src=vgpr(lane), comment="A DTV: lane * 16 bytes"))
  module.add(SMulI32(dst=sgpr(rowStep), src0=hex(tileRows), src1=sgpr("StrideA0I"),
                     comment="A DTV: bytes per tile row block"))
  for tile, voffset in enumerate(regs.voffsets):
    rowBlockOperand = tile
    if modTile and tile == numTiles - 1:
      # The mod tile's row block is already in its own offset register.
      rowBlockOperand = vgpr(voffset)
    elif waveRow is not None:
      module.add(VAddU32(dst=vgpr(rowBlock), src0=tile, src1=vgpr(waveRow),
                         comment="A DTV: row block of tile %u" % tile))
      rowBlockOperand = vgpr(rowBlock)
    module.add(VMulLOU32(dst=vgpr(voffset), src0=sgpr(rowStep), src1=rowBlockOperand,
                         comment="A DTV: tile %u row offset" % tile))
    module.add(VAddU32(dst=vgpr(voffset), src0=vgpr(voffset), src1=vgpr(lane),
                       comment="A DTV: tile %u per-lane global offset" % tile))
  writer.sgprPool.checkIn(rowStep)
  if rowBlock is not None:
    writer.vgprPool.checkIn(rowBlock)
  writer.vgprPool.checkIn(lane)
  if waveRow is not None:
    writer.vgprPool.checkIn(waveRow)
  return module


def emitDtvLoads(kernel, tileInfo, regs: DtvAOffsets, tileId: int,
                 subIterK: int, dstTile, extraBytes: int = 0) -> Module:
  """Load one A tile straight into its operand VGPRs, extraBytes further along K than the SRD."""
  module = Module("DTV A load")
  wavefrontSize = kernel["WavefrontSize"]
  mmaTileBytes = _mmaTileBytes(tileInfo)
  nonTemporal = kernel.get("NonTemporalA", 0)
  dstVgpr = dstTile.regList.indices[0]
  regsPerLoad = LOAD_WIDTH_BYTES // 4
  assert len(dstTile.regList.indices) == regsPerLoad * dtvLoadsPerTile(mmaTileBytes, wavefrontSize), \
      "operand tile does not match the dtv load count"
  assert dstVgpr % 2 == 0, "a 128-bit load destination needs an even VGPR"
  for half, (soffsetBytes, offset12) in enumerate(dtvLoadOffsets(subIterK, mmaTileBytes, wavefrontSize, extraBytes)):
    mubuf = MUBUFModifiers(offen=True, offset12=offset12, glc=bool(nonTemporal & 0x1),
                           slc=bool(nonTemporal & 0x2), nt=bool(nonTemporal & 0x4))
    soffset = sgpr(regs.soffsets[soffsetBytes]) if soffsetBytes else 0
    module.add(BufferLoadB128(
        dst=vgpr(dstVgpr + half * regsPerLoad, regsPerLoad), vaddr=vgpr(regs.voffsets[tileId]),
        saddr=sgpr("SrdA", 4), soffset=soffset, mubuf=mubuf,
        comment="A DTV tile %u K window %u load %u" % (tileId, subIterK, half)))
  return module
