# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""DirectToVgprA for host pre-shuffled A on the subtile path.

A pre-shuffled MFMA A tile is one contiguous block of mmaTileBytes (16 rows by
one MatrixInstK of K), laid out so that lane l reads 16 bytes at l * 16 and
again one wavefront-width later.  Those bytes are exactly what the LDS path
copies and reads back, so the same buffer_loads can fill the operand VGPRs
without the LDS round trip.

Block addresses on the pre-shuffled tensor:
  tile row block  -> blockRow * 16 * StrideA0I   (one block row holds 16 rows); wave w owns
                     blocks [w * tilesPerWave, (w + 1) * tilesPerWave)
  K window        -> window * mmaTileBytes
  half of a tile  -> half * wavefrontSize * 16
"""

from dataclasses import dataclass, field
from typing import List

from rocisa.container import MUBUFModifiers, vgpr, sgpr
from rocisa.code import Module
from rocisa.instruction import (BufferLoadB128, SMulI32, VAndB32,
                                VLShiftLeftB32, VLShiftRightB32, VMulLOU32, VAddU32)

LOAD_WIDTH_BYTES = 16
BUFFER_OFFSET12_MAX = 4095


@dataclass
class DtvAOffsets:
  """Offset registers for the A global loads of one wave."""
  # voffsets[t] is the per-lane byte offset of wave-local tile t.  The tile step
  # lives in the VGPR, not in soffset, because the buffer range check covers
  # voffset and the instruction offset but not soffset: only a VGPR offset lets
  # the SRD limit clamp the tiles past the end of the tensor.
  voffsets: List[int] = field(default_factory=list)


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


def dtvLoadImmediates(subIterK: int, mmaTileBytes: int, wavefrontSize: int) -> List[int]:
  """Buffer-load immediates of one A tile at K window subIterK, in register order."""
  base = subIterK * mmaTileBytes
  step = wavefrontSize * LOAD_WIDTH_BYTES
  imms = [base + i * step for i in range(dtvLoadsPerTile(mmaTileBytes, wavefrontSize))]
  assert imms[-1] <= BUFFER_OFFSET12_MAX, \
      "k window %u does not fit the buffer-load immediate" % subIterK
  return imms


def allocDtvOffsetRegs(writer, tileInfo) -> DtvAOffsets:
  """One per-lane offset VGPR per wave-local tile."""
  numTiles = int(tileInfo.localMMATileGrid[0])
  return DtvAOffsets(voffsets=[
      writer.vgprPool.checkOut(1, tag="allocDtvOffsetRegs_voffset") for _ in range(numTiles)])


def deallocDtvOffsetRegs(writer, regs: DtvAOffsets):
  for voffset in regs.voffsets:
    writer.vgprPool.checkIn(voffset)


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

  waveRow = writer.vgprPool.checkOut(1, tag="initDtvOffsets_waveRow")
  lane = writer.vgprPool.checkOut(1, tag="initDtvOffsets_lane")
  rowBlock = writer.vgprPool.checkOut(1, tag="initDtvOffsets_rowBlock")
  rowStep = writer.sgprPool.checkOut(1, tag="initDtvOffsets_rowStep", preventOverflow=False)

  # M waves are the fastest wave index, as in the LDS read partition of A.
  module.add(VLShiftRightB32(dst=vgpr(waveRow), shiftHex=hex(wavefrontSize.bit_length() - 1),
                             src=vgpr("Serial"), comment="A DTV: wave id"))
  module.add(VAndB32(dst=vgpr(waveRow), src0=hex(numWavesM - 1), src1=vgpr(waveRow),
                     comment="A DTV: wave position along M"))
  module.add(VMulLOU32(dst=vgpr(waveRow), src0=numTiles, src1=vgpr(waveRow),
                       comment="A DTV: first tile row block of the wave"))
  module.add(VAndB32(dst=vgpr(lane), src0=wavefrontSize - 1, src1=vgpr("Serial"),
                     comment="A DTV: lane id"))
  module.add(VLShiftLeftB32(dst=vgpr(lane), shiftHex=hex(LOAD_WIDTH_BYTES.bit_length() - 1),
                            src=vgpr(lane), comment="A DTV: lane * 16 bytes"))
  module.add(SMulI32(dst=sgpr(rowStep), src0=hex(tileRows), src1=sgpr("StrideA0I"),
                     comment="A DTV: bytes per tile row block"))
  for tile, voffset in enumerate(regs.voffsets):
    module.add(VAddU32(dst=vgpr(rowBlock), src0=tile, src1=vgpr(waveRow),
                       comment="A DTV: row block of tile %u" % tile))
    module.add(VMulLOU32(dst=vgpr(voffset), src0=sgpr(rowStep), src1=vgpr(rowBlock),
                         comment="A DTV: tile %u row offset" % tile))
    module.add(VAddU32(dst=vgpr(voffset), src0=vgpr(voffset), src1=vgpr(lane),
                       comment="A DTV: tile %u per-lane global offset" % tile))
  writer.sgprPool.checkIn(rowStep)
  writer.vgprPool.checkIn(rowBlock)
  writer.vgprPool.checkIn(lane)
  writer.vgprPool.checkIn(waveRow)
  return module


def emitDtvLoads(kernel, tileInfo, regs: DtvAOffsets, tileId: int,
                 subIterK: int, dstTile) -> Module:
  """Load one A tile straight into its operand VGPRs."""
  module = Module("DTV A load")
  wavefrontSize = kernel["WavefrontSize"]
  mmaTileBytes = _mmaTileBytes(tileInfo)
  nonTemporal = kernel.get("NonTemporalA", 0)
  dstVgpr = dstTile.regList.indices[0]
  regsPerLoad = LOAD_WIDTH_BYTES // 4
  assert len(dstTile.regList.indices) == regsPerLoad * dtvLoadsPerTile(mmaTileBytes, wavefrontSize), \
      "operand tile does not match the dtv load count"
  assert dstVgpr % 2 == 0, "a 128-bit load destination needs an even VGPR"
  for half, imm in enumerate(dtvLoadImmediates(subIterK, mmaTileBytes, wavefrontSize)):
    mubuf = MUBUFModifiers(offen=True, offset12=imm, glc=bool(nonTemporal & 0x1),
                           slc=bool(nonTemporal & 0x2), nt=bool(nonTemporal & 0x4))
    module.add(BufferLoadB128(
        dst=vgpr(dstVgpr + half * regsPerLoad, regsPerLoad), vaddr=vgpr(regs.voffsets[tileId]),
        saddr=sgpr("SrdA", 4), soffset=0, mubuf=mubuf,
        comment="A DTV tile %u K window %u load %u" % (tileId, subIterK, half)))
  return module
