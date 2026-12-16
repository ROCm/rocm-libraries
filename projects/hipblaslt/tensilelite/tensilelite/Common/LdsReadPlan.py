# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class LocalReadLoopPlan:

  numTilePerInst: int
  miInputPerThUnroll: int
  numVectorsPerTile: int
  numReadsPerVector: int
  numReadsPerUnroll: int
  numElementPerRead: int


def make_local_read_loop_plan(vectorWidth: int,
                              bpeDS: float,
                              bpe: float,
                              blockWidth: float,
                              unrollMajorLDS: bool,
                              miInputPerThread: int,
                              miWaveTile: int,
                              matrixInstT: int,
                              matrixInstTO: int,
                              lrvwTile: int,
                              convertAfterDS: bool,
                              useF32XEmulation: bool) -> LocalReadLoopPlan:
  numTilePerInst = matrixInstT // matrixInstTO
  miInputPerThUnroll = miInputPerThread // numTilePerInst
  tileBlockWidth = bpeDS / 4 if unrollMajorLDS else blockWidth
  unrollBlockWidth = blockWidth if unrollMajorLDS else bpeDS / 4
  numVectorsPerTile = miWaveTile // vectorWidth
  numReadsPerVector = int(
      (vectorWidth * bpeDS) / (tileBlockWidth * 4))
  numReadsPerUnroll = ceil(
      bpeDS * miInputPerThUnroll / (unrollBlockWidth * 4))
  if convertAfterDS and not useF32XEmulation:
    numElementPerRead = 1
  else:
    numElementPerRead = int(
        int(blockWidth * 4) // bpe // lrvwTile)
  return LocalReadLoopPlan(
      numTilePerInst, miInputPerThUnroll, numVectorsPerTile,
      numReadsPerVector, numReadsPerUnroll, numElementPerRead)


def gfx1250_lds_offset_bytes(*,
                             rIdx: int,
                             tiIdx: int,
                             tileOffsetElements: int,
                             localReadOffsetElements: int,
                             localReadVectorWidth: int,
                             numElementPerRead: int,
                             unrollStrideElements: int,
                             tileStrideElements: int,
                             matrixInstTO: int,
                             vectorWidth: int,
                             bpeDS: float,
                             unrollMajorLDS: bool,
                             isMXS: bool = False) -> int:
  if isMXS:
    incOffset = rIdx * numElementPerRead * unrollStrideElements
  elif unrollMajorLDS:
    incOffset = rIdx * numElementPerRead * unrollStrideElements * 2
    incOffset += tiIdx * matrixInstTO * vectorWidth * tileStrideElements
  else:
    incOffset = ((rIdx // localReadVectorWidth)
                 * unrollStrideElements * localReadVectorWidth)
    incOffset += rIdx * numElementPerRead * unrollStrideElements
  return int(
      (incOffset + tileOffsetElements + localReadOffsetElements) * bpeDS)


def force_lrvw_tile_one(macDataTypeBytes: float,
                        enableMatrixInstruction: bool,
                        miInputPerThread: int,
                        useF32XEmulation: bool,
                        useMFMAF32XEmulation: bool,
                        useCustomMainLoopSchedule: bool,
                        hasWMMAV3: bool) -> bool:
  wideType = macDataTypeBytes >= 4
  multiInputMI = enableMatrixInstruction and miInputPerThread > 1
  supportsWideXF32 = (useF32XEmulation
                      and (useMFMAF32XEmulation
                           or useCustomMainLoopSchedule
                           or hasWMMAV3))
  return wideType and multiInputMI and not supportsWideXF32


def effective_lrvw_tile(vectorWidth: int,
                        unrollMajorLDS: bool,
                        macDataTypeBytes: float,
                        enableMatrixInstruction: bool,
                        miInputPerThread: int,
                        useF32XEmulation: bool,
                        useMFMAF32XEmulation: bool,
                        useCustomMainLoopSchedule: bool,
                        hasWMMAV3: bool) -> int:
  forceOne = force_lrvw_tile_one(
      macDataTypeBytes, enableMatrixInstruction, miInputPerThread,
      useF32XEmulation, useMFMAF32XEmulation,
      useCustomMainLoopSchedule, hasWMMAV3)
  return vectorWidth if not unrollMajorLDS and not forceOne else 1


def wide_local_read_split(bpe: float,
                          miInputPerThread: int,
                          numReadsIterCoalesced: int,
                          blockWidth: float,
                          unrollMajorLDS: bool,
                          innerUnroll: int) -> int:
  """Extra ds_reads per tile that a coalesced (wider) unroll-major local read needs.

  With LRVW = n x MIInputPerThread and InnerUnroll >= n, one read at iui 0 loads the
  K-steps of n MIs. When n MIs exceed one ds_read (e.g. gfx11 int8: 16 B per MI already
  fills a b128), the read must be split along unroll; otherwise only the first MI's data
  is loaded.
  """
  if not unrollMajorLDS or numReadsIterCoalesced <= 1 or innerUnroll < numReadsIterCoalesced:
    return 1
  perMI = ceil(bpe * miInputPerThread / (blockWidth * 4))
  coalesced = ceil(bpe * miInputPerThread * numReadsIterCoalesced / (blockWidth * 4))
  return max(1, coalesced // perMI)


def iu4_bank_slot(logical: int, valuStart: int, accStart: int, isA: bool) -> int:
  """Physical VGPR offset of logical register `logical` in an iu4 bank-slot Valu block.

  Each 2-VGPR iu4 operand half gets its own 4-VGPR slot. With accumulators starting in
  bank C (accStart % 4; accumulators are 8 VGPRs, so all share it), A halves start in bank
  C+2 and B halves in bank C+3: the only gfx11 bank pattern that issues one iu4 WMMA every
  16 cycles. valuStart is the absolute first VGPR of the Valu block.
  """
  want = (accStart + (2 if isA else 3)) % 4
  off = (want - valuStart) % 4
  return 4 * (logical // 2) + off + logical % 2


def effective_lrvw_unroll(localReadVectorWidth: int,
                          unrollMajorLDS: bool) -> int:
  return localReadVectorWidth if unrollMajorLDS else 1


def local_read_input_per_thread(localReadVectorWidth: int,
                                miInputPerThread: int,
                                inTailLoop: bool,
                                useF32XEmulation: bool = False,
                                matrixInstM: int = 16,
                                matrixInstK: int = 16) -> int:
  if useF32XEmulation and (matrixInstM, matrixInstK) != (16, 16):
    return 4
  return miInputPerThread if inTailLoop else localReadVectorWidth


def fp32_lds_read_bytes(lrvwTile: int) -> int:
  if lrvwTile not in (1, 2, 4):
    raise ValueError(f"FP32 LDS padding does not model lrvwTile={lrvwTile}")
  return lrvwTile * 4


def validate_gfx1250_fp32_lds_read_width(lrvwTile: int,
                                        useF32XEmulation: bool) -> None:
  if not useF32XEmulation and lrvwTile != 1:
    raise RuntimeError(
        "gfx1250 tile-major TDM native FP32 LDS padding is only validated for "
        f"lrvwTile=1 (got {lrvwTile}). Update LdsPadding.py and its regression "
        "tests before enabling wider native FP32 local reads.")
