# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

# TODO: Add a size to config, for each filter to test the impact of the filter.
# TODO: add a Filter to MIdesign, when we have golden sizes, no need to tests other tiles.
# TODO: add a filter, if TilesPerCU is greater than 3, go only 5 rounds.


# MI_FILTER 1 trim from the end
# MI_FILTER 2 trim from end and in the middle

import logging
import math
import os
import sys

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from geko.config_generator.constants import *
from geko.config_generator.shared_utils import ForkParameter, GroupDimension



logger = logging.getLogger("GEKO")


@dataclass(frozen=True)
class MFMA:
  """Matrix Instruction configuration."""
  M: int  # M dimension of MFMA
  N: int  # N dimension of MFMA
  K: int  # K dimension of MFMA
  B: int  # Number of Blocks / Batch Factor
  MIBlockM: int  # Block size in M dimension
  waveTileM: int  # Wave tile in M dimension
  waveTileN: int  # Wave tile in N dimension
  waveM: int  # Waves in M dimension
  waveN: int  # Waves in N dimension

  @classmethod
  def from_list(cls, vals: Sequence[int]) -> "MFMA":
    """Construct an MFMA from a 9-element MatrixInstruction list."""
    if not isinstance(vals, (list, tuple)) or len(vals) != 9:
        raise ValueError(f"Expected a list/tuple of 9 elements, got {vals}")
    return cls(M=vals[0], N=vals[1], K=vals[2], B=vals[3], MIBlockM=vals[4],
               waveTileM=vals[5], waveTileN=vals[6], waveM=vals[7], waveN=vals[8])


@dataclass(frozen=True)
class MFMAParameters:
  """MFMA-derived tile and workgroup parameters."""
  MT0: int  # Tile size in M dimension
  MT1: int  # Tile size in N dimension
  TT0: int  # Thread tile in M dimension
  TT1: int  # Thread tile in N dimension
  WG0: int  # Workgroup size in first dimension
  WG1: int  # Workgroup size in second dimension
  MIBlockM: int  # Matrix instruction block size in M


@dataclass(frozen=True)
class GranularityMetrics:
  """Granularity and load-balancing metrics for a given MI and size."""
  NumTile0: float  # Number of tiles in M dimension
  NumTile1: float  # Number of tiles in N dimension
  Tile0Granularity: float  # Granularity in M dimension (0-1)
  Tile1Granularity: float  # Granularity in N dimension (0-1)
  TotalTiles: float  # Total number of tiles to process
  TilesPerCU: float  # Average tiles per compute unit
  CUGranularity: float  # Compute unit load granularity
  waveGranularity: float  # Wave-level granularity
  totalGranularity: float  # Combined granularity metric


@dataclass(frozen=True)
class MFMACandidate:
  """Complete MFMA candidate with all filtering and ranking metrics."""
  totalGranularity: float
  TilesPerCU: float
  mfma: MFMA  # MFMA configuration
  NumTile0: float
  NumTile1: float
  Tile0Granularity: float
  Tile1Granularity: float
  TotalTiles: float
  CUGranularity: float
  waveGranularity: float
  GSU: int  # Global split unit
  LSU: int  # Local split unit
  MT0: int  # Tile size in M dimension
  MT1: int  # Tile size in N dimension
  TT0: int  # Thread tile in M dimension
  TT1: int  # Thread tile in N dimension
  WG0: int  # Workgroup size in first dimension
  WG1: int  # Workgroup size in second dimension
  MIBlockM: int  # Matrix instruction block size in M


class MIDesign:
  """Build MatrixInstruction fork-parameter groups from ARCH, dtype, and size."""

  @staticmethod
  def calculate_granularities(
      MT0: int,
      MT1: int,
      M: int,
      N: int,
      batch_count: int,
      CUs: int,
      LSU: int,
      GSU: int,
      wave: Sequence[int],
  ) -> GranularityMetrics:
      """Compute granularity-related metrics for a given size and tile."""

      NumTile0 = M / float(MT0)
      NumTile1 = N / float(MT1)
      Tile0Granularity = NumTile0/math.ceil(NumTile0)
      Tile1Granularity = NumTile1/math.ceil(NumTile1)

      # LocalSplitU adds waves inside a workgroup, not independent output tiles.
      TotalTiles = math.ceil(NumTile0) * math.ceil(NumTile1) * batch_count * GSU

      TilesPerCU = TotalTiles / CUs
      CUGranularity = TilesPerCU / math.ceil(TilesPerCU)
      SIMDPerCU = 4

      waveGranularity = min(1.0, math.floor(TilesPerCU+1.0) * wave[0]*wave[1]*LSU/SIMDPerCU)
      totalGranularity = Tile0Granularity * Tile1Granularity * CUGranularity * waveGranularity

      return GranularityMetrics(NumTile0, NumTile1, Tile0Granularity, Tile1Granularity, TotalTiles, TilesPerCU, CUGranularity, waveGranularity, totalGranularity)

  @staticmethod
  def operand_bytes(
      data_type: str,
      mx_block: Optional[Tuple[int, int]] = None,
  ) -> Tuple[float, float]:
      """Logical operand bytes per element (including MX block-scale metadata)."""
      base = 0.5 if data_type == "F4" else float(dataSize.get(data_type, 2))
      if mx_block:
          return base + 1.0 / mx_block[0], base + 1.0 / mx_block[1]
      return base, base

  @staticmethod
  def geometry_cost(
      m: int,
      n: int,
      batch: int,
      k: int,
      mt0: int,
      mt1: int,
      *,
      cus: int,
      waves: int,
      lsu: int = 1,
      gsu: Optional[int] = None,
      a_bytes: float = 2.0,
      b_bytes: float = 2.0,
  ) -> float:
      """Rank MI geometry by grid fill, reuse and split costs, not predicted latency.

      Lower is better. Pass the emitted GSU for DP or GSU_PER_MI; ordinary
      StreamK discards proxy GSU and estimates parallelism from K instead.
      """
      # Heuristic scales, not hardware limits.
      K_SPLIT_SCALE = 1024.0  # Longer K amortizes split and reduction costs.
      OUTPUTS_PER_WAVE = 16384.0  # Soft threshold for accumulator pressure.
      OPERAND_WEIGHT = 32.0
      PRESSURE_WEIGHT = 0.25
      TAIL_WEIGHT = 2.0

      tiles_m, tiles_n = m / float(mt0), n / float(mt1)
      grid_m, grid_n = math.ceil(tiles_m), math.ceil(tiles_n)
      tiles_per_cu = grid_m * grid_n * batch / cus
      padding_factor = 1.0 / ((tiles_m / grid_m) * (tiles_n / grid_n))
      effective_k = max(1.0, float(k))
      emits_gsu = gsu is not None
      if emits_gsu:
          split_factor = float(gsu)
      elif tiles_per_cu < 1.0:
          split_factor = min(1.0 / tiles_per_cu, max(1.0, effective_k / K_SPLIT_SCALE))
      else:
          split_factor = 1.0

      effective_tiles_per_cu = tiles_per_cu * split_factor
      operand_bytes_per_output = (mt0 * a_bytes + mt1 * b_bytes) / (mt0 * mt1)
      base_cost = padding_factor / min(1.0, effective_tiles_per_cu) * (
          1.0 + OPERAND_WEIGHT * operand_bytes_per_output
      )
      short_k_factor = min(1.0, K_SPLIT_SCALE / effective_k)
      split_overhead = (split_factor - 1.0) * min(effective_k, K_SPLIT_SCALE) / effective_k
      accumulator_penalty = PRESSURE_WEIGHT * max(0.0, mt0 * mt1 / (OUTPUTS_PER_WAVE * waves) - 1.0)
      local_reduction_penalty = padding_factor * (lsu - 1) * short_k_factor

      if emits_gsu:
          tail_penalty = (
              1.0 - effective_tiles_per_cu / math.ceil(effective_tiles_per_cu)
              if effective_tiles_per_cu > 1.0 else 0.0
          )
      else:
          tail_penalty = (
              (math.ceil(tiles_per_cu) / tiles_per_cu - 1.0) * short_k_factor
              if tiles_per_cu > 1.0 else 0.0
          )
      # Only emitted splits replicate the output grid.
      replicas = split_factor if emits_gsu else 1.0
      return (base_cost * (replicas + split_overhead) + accumulator_penalty
              + TAIL_WEIGHT * tail_penalty + local_reduction_penalty)

  @staticmethod
  def calculate_mfma_parameters(MI: MFMA, waveFrontSize: int = 64) -> MFMAParameters:
      """Compute MFMA-derived parameters for a MatrixInstruction."""
      MatrixInstM = MI.M * MI.MIBlockM
      MT0 = MatrixInstM * MI.waveTileM * MI.waveM

      MatrixInstN = MI.N / MI.MIBlockM * MI.B
      MT1 = int(MatrixInstN * MI.waveTileN * MI.waveN)
      TT0 = MI.waveTileM
      TT1 = MI.waveTileN * MI.N
      WG0 = MatrixInstM * MI.waveM
      WG1 = int(MI.waveM * MI.waveN * waveFrontSize / WG0)

      return MFMAParameters(MT0, MT1, TT0, TT1, WG0, WG1, MI.MIBlockM)

  def generate_all_mfmas(self) -> Tuple[List[MFMA], int, int]:
      """Generate all valid MFMA configurations for the current config.

      Returns:
          (valid_mfmas, smallest_M_in_MFMA, smallest_N_in_MFMA). The smallest
          dimensions are taken from the effective MFMA allowlist (including
          a single MFMA override from config).
      """
      valid_mfmas: List[MFMA] = []

      search_space = self.config.get("search_space")
      mt_max_size = get_list_of_mt_max_size(search_space)

      hw = HARDWARE_MAP[self.config["ARCH"]]
      allowable_mfma = hw["ONLY_INCLUDE_MIs"][self._gt.data_type]

      # Override if specified in the input config
      if "MFMA" in self.config:
          mfma = list(self.config["MFMA"])
          allowable_mfma = [mfma]

      bm_max = 0
      # Based on our experiance MIBlockM>1 is not a winner. To test MIBlocM>1, uncomment the following line.
      # bm_max = int(math.log(MI[3], 2))

      smallest_M_in_MFMA = 512
      smallest_N_in_MFMA = 512
      for mfma in allowable_mfma:
          if mfma[0] < smallest_M_in_MFMA:
              smallest_M_in_MFMA = mfma[0]

          if mfma[1] < smallest_N_in_MFMA:
              smallest_N_in_MFMA = mfma[1]
      for MI in reversed(validMFMA[self._gt.data_type]):
          if MI not in allowable_mfma:
              continue
          for bm in range(bm_max + 1):
              MIBlockM = 2 ** bm

              for wave in LIST_OF_WAVEs_TO_INCLUDE:
                  waveTileM = 0
                  waveTileN = 0

                  while True:
                      waveTileM += 1
                      waveTileN = 0
                      MatrixInstM = MI[0] * MIBlockM
                      MT0 = MatrixInstM * waveTileM * wave[0]
                      if MT0 < MIN_MT0:
                          continue
                      if MT0 > MAX_MT0:
                          break

                      while True:
                          waveTileN += 1
                          MatrixInstN = MI[1] / MIBlockM * MI[3]
                          MT1 = int(MatrixInstN * waveTileN * wave[1])

                          if MT1 < MIN_MT1:
                              continue
                          if MT1 > MAX_MT1:
                              break

                          # LDS size check for lsu
                          LSU = max(1, 4 // wave[0] // wave[1])
                          if LSU > 1 and MT0 * MT1 * computeDataTypeSize[self._gt.data_type] * LSU > LSUTHRESHOLD:
                              continue

                          if MT0 * MT1 > mt_max_size[self._gt.data_type]:
                              continue

                          valid_mfmas.append(
                              MFMA(
                                  M=MI[0],
                                  N=MI[1],
                                  K=MI[2],
                                  B=MI[3],
                                  MIBlockM=MIBlockM,
                                  waveTileM=waveTileM,
                                  waveTileN=waveTileN,
                                  waveM=wave[0],
                                  waveN=wave[1],
                              )
                          )
      logger.info(" Total number of valid MatrixInstructions: %s", len(valid_mfmas))
      return valid_mfmas, smallest_M_in_MFMA, smallest_N_in_MFMA

  @staticmethod
  def _has_good_grid_coverage(size: Sequence[int], mt0: int, mt1: int, cus: int) -> bool:
      """Recognize small tiles with good coverage despite fewer than four waves."""
      m, n, batch, _ = size
      if mt0 * mt1 > 8192:
          return False
      tiles_m, tiles_n = math.ceil(m / mt0), math.ceil(n / mt1)
      tiles = tiles_m * tiles_n * batch
      if m % mt0 == n % mt1 == 0 and tiles in (cus, 2 * cus):
          return True
      # A long thin output can fill the device without splitting K. Reject
      # alternatives that achieve this by doing predominantly padded work.
      return (min(m, n) <= 32 and 0.75 * cus <= tiles <= 4 * cus and
              m * n >= 0.85 * tiles_m * mt0 * tiles_n * mt1)

  def _find_mi_for_size(self, valid_mfmas: Sequence[MFMA], smallest_M_in_MFMA: int, smallest_N_in_MFMA: int, size: Tuple[int, int, int, int], wavefront_size: int = 64) -> Tuple[List[MFMACandidate], float]:
    """Filter MIs for a single size: level 1 + level 2.

    Args:
        valid_mfmas: List of valid MFMA configurations.
        smallest_M_in_MFMA: Smallest M dimension in MFMA list.
        smallest_N_in_MFMA: Smallest N dimension in MFMA list.
        size: Problem size (M, N, B, K).
        wavefront_size: Wavefront size for SubGroup calculations (default 64).
    """

    mfma_list: List[MFMACandidate] = []
    max_TilesPerCU = 0.0
    min_TotalTile = sys.float_info.max
    max_totalGranularity = -1.0
    max_unsplit_granularity = 0.0
    min_regular_tile_count = sys.float_info.max
    cus = self.config['CUs']
    mi_filter = self.config['MI_FILTER']
    supplemental_candidates = []
    fallback_candidates: List[MFMACandidate] = []
    per_mi_gsu = self._per_mi_gsu
    maxGSU = max(size[3] // MinKGSU, 1)
    large_output = size[0] * size[1] > 65536 and min(size[0], size[1]) >= 64

    for mfma in valid_mfmas:
        mfma_params = self.calculate_mfma_parameters(MI=mfma, waveFrontSize=wavefront_size)

        # remove MI4x4 for larger MN
        if self.config["MI_FILTER"] > 0 and (mfma.M == 4 and (size[0] >= 16 and size[1] >= 16)):
            continue

        max_possible_LSU = int(4 / (mfma.waveN * mfma.waveM))

        # Keep exceptional low-wave candidates separate: letting them set the
        # global granularity or round thresholds can evict ordinary candidates.
        waves = mfma.waveM * mfma.waveN
        limited = large_output or mfma.waveTileM > 1 or mfma.waveTileN > 1
        allow_low_wave = (
            mi_filter > 0 and limited and waves < 4
            and (waves >= 2 or min(mfma_params.MT0, mfma_params.MT1) <= 32)
            and self._has_good_grid_coverage(size, mfma_params.MT0, mfma_params.MT1, cus)
        )
        if mi_filter > 0 and large_output and waves != 4 and not allow_low_wave:
            continue

        if self.config["MI_FILTER"] > 0: # no MI filter (if MI_FILTER is 1 or 2)

            # To remove large edge MFMAs
            if ((size[0] < smallest_M_in_MFMA and mfma_params.MT0 > smallest_M_in_MFMA)  or (size[1] < smallest_N_in_MFMA and mfma_params.MT1 > smallest_N_in_MFMA)):
                continue

            coe = 2 if self.config["StreamK"] else 1

            # to remove all MIs that one dimension is edge
            # for M=16< we still want to test MI16x16, rather than just MI4x4
            if ((mfma_params.MT0 > 16 and mfma_params.MT0 // coe > size[0] and size[0] >= smallest_M_in_MFMA) or (mfma_params.MT1 > 16 and mfma_params.MT1 // coe > size[1] and size[1] >= smallest_N_in_MFMA)):
                continue

        # reject0: UseSubtileImpl=1 with MX datatype requires even MIWaveTile
        if self._mx_enabled and self._subtile_enabled:
            if mfma.waveTileM % 2 != 0 or mfma.waveTileN % 2 != 0:
                logger.debug("reject0: MX+subtile requires even MIWaveTile, filtered MI: %s (WaveTileM=%d, WaveTileN=%d)", mfma, mfma.waveTileM, mfma.waveTileN)
                continue

        for LSU in range(1, max_possible_LSU+1):
          if LSU == 3: continue
          is_supplemental = allow_low_wave and LSU == 1
          if mi_filter > 0 and not is_supplemental:
              if large_output and waves != 4:
                  continue
              if waves * LSU < 4 and (mfma.waveTileM > 1 or mfma.waveTileN > 1):
                  continue

          for GSU in range(1, 2 if is_supplemental else maxGSU + 1):

            granular_metrics = self.calculate_granularities(
                mfma_params.MT0, mfma_params.MT1, size[0], size[1], size[2], self.config['CUs'], LSU,  GSU, [mfma.waveM, mfma.waveN])

            # Once the output grid has two rounds of work, prefer waves that
            # own distinct outputs to adding waves for a local K reduction.
            blocked_by_wave_filter = (
                mi_filter > 0 and not is_supplemental and waves < 4
                and granular_metrics.TilesPerCU >= 2.0
                and not (size[0] < smallest_M_in_MFMA and size[1] < smallest_N_in_MFMA)
            )
            if blocked_by_wave_filter and (GSU != 1 or mfma_list or supplemental_candidates):
                break

            if self._per_mi_gsu:
                #TODO BBK, check with Alex on the workspace size for streamk
                WorkspaceSizePerElemC = computeDataTypeSize[self._gt.compute_data_type]
                gsuMultiplier = GSU if GSU > 1 else 0

                if size[0] * size[1] * size[2] * WorkspaceSizePerElemC * gsuMultiplier > MAX_GSU_WORKSPACE_SIZE:
                    break

            if not self.config['StreamK']: # DP tuning
                # TODO: BBK/Koji, please check this condition.
                if (LSU > 1 and ((mfma_params.MT0*mfma_params.MT1*LSU*computeDataTypeSize[self._gt.data_type] > 64*1024) or (mfma_params.MT0*mfma_params.MT1*LSU*computeDataTypeSize[self._gt.data_type] >= 64*1024 and self._gt.transA == "N" and self._gt.transB == "T"))):
                    break
                
            max_TilesPerCU = max(max_TilesPerCU, granular_metrics.TilesPerCU)
            if not is_supplemental and not blocked_by_wave_filter:
                min_TotalTile = min(min_TotalTile, granular_metrics.TotalTiles)
                if mfma_params.MT0 <= 256 and mfma_params.MT1 <= 256:
                    min_regular_tile_count = min(min_regular_tile_count, granular_metrics.TotalTiles)
                max_totalGranularity = max(max_totalGranularity, granular_metrics.totalGranularity)
                if LSU == 1 and (GSU == 1 or not per_mi_gsu):
                    max_unsplit_granularity = max(max_unsplit_granularity, granular_metrics.totalGranularity)

            candidate = MFMACandidate(
                totalGranularity=granular_metrics.totalGranularity,
                TilesPerCU=granular_metrics.TilesPerCU,
                mfma=mfma,
                NumTile0=granular_metrics.NumTile0,
                NumTile1=granular_metrics.NumTile1,
                Tile0Granularity=granular_metrics.Tile0Granularity,
                Tile1Granularity=granular_metrics.Tile1Granularity,
                TotalTiles=granular_metrics.TotalTiles,
                CUGranularity=granular_metrics.CUGranularity,
                waveGranularity=granular_metrics.waveGranularity,
                GSU=GSU,
                LSU=LSU,
                MT0=mfma_params.MT0,
                MT1=mfma_params.MT1,
                TT0=mfma_params.TT0,
                TT1=mfma_params.TT1,
                WG0=mfma_params.WG0,
                WG1=mfma_params.WG1,
                MIBlockM=mfma_params.MIBlockM
            )
            if blocked_by_wave_filter:
                fallback_candidates.append(candidate)
                break
            if is_supplemental:
                supplemental_candidates.append(candidate)
                continue
            mfma_list.append(candidate)

            # For ordinary StreamK, GSU is a proxy discarded after sorting.
            # Once a split fills all CUs and waves, subsequent splits need more
            # rounds and cannot improve edge efficiency. Real splits still
            # follow the existing perfect-total-granularity stopping rule.
            if granular_metrics.totalGranularity == 1 or (
                not per_mi_gsu and granular_metrics.CUGranularity == 1
                and granular_metrics.waveGranularity == 1
            ):
                break

    if not mfma_list and not supplemental_candidates:
        supplemental_candidates = fallback_candidates

    logger.info(" # Total MIs for %s after level 1 filtering: %s              ", size, len(mfma_list))
    if not mfma_list and not supplemental_candidates:
        logger.warning("No MI exists for %s after level 1. Try MI_FILTER = 1 or 0. Otherwise, inform GEMM team.", size)        


    if self.config["MI_FILTER"] > 1 : # to filter the most MIs, there is a chance to miss some MT/MIs
        min_rounds = math.ceil(min_TotalTile/self.config["CUs"])
        # Don't let one very large tile set an unattainable rounds budget for
        # conventional tiles. Preserve the original compute/memory regime.
        min_regular_rounds = min_rounds
        if min_regular_tile_count != sys.float_info.max:
            min_regular_rounds = math.ceil(min_regular_tile_count / cus)
        num_CU_rounds_comp_bound = min_regular_rounds + (1 if min_regular_rounds > 2 else ROUND1)

        mfma_indices_to_remove = []

        logger.debug("refine filter (MI_FILTER = 2) for %s:", size)
        totalGranularity_threshold = 0.85 if size[0] * size[1] >= 256 * 256 else 0.5
        # Equivalent edge fractions can round one ULP apart at the cutoff.
        relative_floor = math.nextafter(GRANTHRESHOLD * max_totalGranularity, 0.0)
        for j in range(len(mfma_list)):
            mfma_cand = mfma_list[j]

            num_rounds = math.ceil(mfma_cand.TilesPerCU)

            # Only an unsplit tile can raise the cutoff for other unsplit
            # candidates when actual split factors are emitted. Ordinary
            # StreamK uses a hypothetical split only to estimate utilization.
            unsplit = mfma_cand.LSU == 1 and (mfma_cand.GSU == 1 or not per_mi_gsu)
            best_granularity = max_unsplit_granularity if unsplit else max_totalGranularity
            if best_granularity == 1.0 and mfma_cand.totalGranularity < totalGranularity_threshold:
                mfma_indices_to_remove.append(j)
                logger.debug(" gran_128x128, filtered: %s", mfma_cand)

            if mfma_cand.totalGranularity < relative_floor and max_totalGranularity > 0.2:
                mfma_indices_to_remove.append(j)
                logger.debug(" gran_128x128, filtered: %s", mfma_cand)

            # removing buckets
            # filter based on number of CU rounds/min_totalTile
            if (min_TotalTile >= self.config["CUs"]*0.15 and num_rounds > num_CU_rounds_comp_bound and mfma_cand.MT0 * mfma_cand.MT1 < 256*256):  # comp-bound 
                mfma_indices_to_remove.append(j)
                logger.debug(" CU_round_1, filtered: %s", mfma_cand) 
            elif (min_TotalTile < self.config["CUs"]*0.09 and num_rounds > ROUND2 + min_rounds):  # mem-bound 
                mfma_indices_to_remove.append(j)
                logger.debug(" CU_round_2, filtered: %s", mfma_cand)
            elif (min_TotalTile < self.config["CUs"]*0.15 and num_rounds > ROUND3 + min_rounds):  # mem-bound 
                mfma_indices_to_remove.append(j)
                logger.debug(" CU_round_3, filtered: %s", mfma_cand)

        mfma_indices_to_remove = set(mfma_indices_to_remove)
        mfma_list = [mfma_list[j] for j in range(len(mfma_list)) if j not in mfma_indices_to_remove]
        mfma_list.extend(supplemental_candidates)

        logger.info(" # Total MIs for %s after level 2 filtering: %s", size, len(mfma_list))
        if len(mfma_list) == 0:
            logger.warning("No MI exists for %s after refining level 1 MIs. Try MI_FILTER = 1 or 0. Otherwise, inform GEMM team.", size)        
        # bbk, uncomment after review
        # groups_to_remove = []
        # for mfma_entry in mfma_list:
        #     (totalGranularity, TilesPerCU, mfma, NumTile0, NumTile1, Tile0Granularity, Tile1Granularity, TotalTiles, CUGranularity, waveGranularity, GSU, LSU, MT0, MT1, TT0, TT1, WG0, WG1, MIBlockM) = mfma_entry
        #     # Threshold to remove MI with large MT for small sizes, which causes the TilesPerCU becomes very smaller (<<1).
        #     # Should be less than 1. The smaller this threshold is, the larger the number of MIs are in the outputs.
        #     # self.config['TILETHRESHOLD'] = 0.85  # TODO: BBK see where to add this
        #     # if (max_TilesPerCU > 1.0 and TilesPerCU < self.config['TILETHRESHOLD']):
        #     #     logger.debug("TILETHRESHOLD, filtered: size %s, MI %s", size, mfma_entry)
        #     #     groups_to_remove.append(mfma_entry)
        # for group in groups_to_remove:
        #     mfma_list.remove(group)
    elif supplemental_candidates:
        mfma_list.extend(supplemental_candidates)

    return mfma_list, max_TilesPerCU

  def _sort_mfmas(self, mfma_list: List[MFMACandidate]) -> List[MFMACandidate]:
    """Sort MFMAs by granularity heuristics.

    Prefer MFMAs with lower rounds -> this creates round buckets.
    If rounds same, order by decreasing number of TilesPerCU.
    If TilesPerCU same, order by decreasing order of totalGranularity.
    If totalGranularity is the same, prefer higher GSU.
    """
    mfma_list.sort(key=lambda entry: (math.ceil(entry.TilesPerCU), 1-entry.TilesPerCU, 1-entry.totalGranularity, -entry.GSU))
    return mfma_list
  
  def _remove_GSU_duplicates(self, mfma_list: List[MFMACandidate]) -> List[MFMACandidate]:
    """Remove entries that differ only in GSU by deduplicating on (mfma, LSU)."""
    seen = set()
    unique = []
    for entry in mfma_list:
      key = (entry.mfma, entry.LSU)  # (mfma, LSU)
      if key not in seen:
        seen.add(key)
        unique.append(entry)

    logger.info(" # Total MIs after level 3 filtering (GSU dedup): %s", len(unique))
    if len(unique) == 0:
      logger.warning("No MI exists after GSU dedup. Try MI_FILTER = 1 or 0. Otherwise, inform GEMM team.")

    return unique

  def get_mi_finder_log_name(self, size: Sequence[int]) -> Path:
    """Build the MI finder log path for a given size."""

    GEMM_type = self.config["GemmProblem"].name
    M_dim, N_dim, B_dim, K_dim = size
    catName = f'_M{M_dim}'+f'_N{N_dim}'+f'_B{B_dim}'+f'_K{K_dim}'
    # TODO: match the name with the lib name convention
    return self.outputfile / (GEMM_type + catName + '.log')

  def _create_mi_groups(
      self,
      size: Tuple[int, int, int, int],
      mfma_list: List[MFMACandidate],
      depthu_values: Optional[Sequence[int]] = None,
      wavefront_size: int = 64,
  ) -> Tuple[List[Dict[str, Any]], List[str], List[Dict[str, Any]]]:
    """Build MFMA group dicts and comments for a single size.

    For each MFMA:
    - Constructs a base group dict
    - If MX or subtile enabled, validates and expands into multiple groups (one per valid DepthU)
    - Otherwise, emits one group per MFMA

    Args:
        size: Problem size (M, N, B, K).
        mfma_list: Filtered list of MFMA candidates.
        depthu_values: Available DepthU candidates for validation. Required if MX or subtile enabled.
        wavefront_size: Wavefront size for SubGroup calculations (default 64).

    Returns:
        (mi_groups, comments, metadata) — parallel lists of group dicts, comment strings, and metadata dicts.
    """

    def _get_valid_depthu_for_mfma(mfma_cand: MFMACandidate) -> List[int]:
      """Return list of valid DepthU values for a single MFMA candidate.

      Validates reject3 (DepthU divisibility for subtile) and reject1/reject2
      (MXSA/MXSB scale loading).

      Args:
          mfma_cand: MFMACandidate with MFMA configuration and derived metrics.

      Returns:
          List of valid DepthU values for this MFMA, or empty list if none pass validation.
      """
      if depthu_values is None or not depthu_values:
        raise ValueError("No valid DepthU values available for MX/subtile validation.")

      mfma = mfma_cand.mfma
      MatrixInstK = mfma.K
      valid_depthu_list = []

      logger.debug("Validating DepthU for mfma=%s, LSU=%d, MT0=%d, MT1=%d, WG=(%d,%d)",
                   mfma, mfma_cand.LSU, mfma_cand.MT0, mfma_cand.MT1, mfma_cand.WG0, mfma_cand.WG1)

      for depthu in depthu_values:
        # reject3: DepthU must be multiple of (numSubIterK * MatrixInstK * LSU) for subtile
        if self._subtile_enabled:
          # numSubIterK=1 for F8 variants, 2 for others
          numSubIterK = 1 if self._gt.data_type in ("F8", "F8N", "F8B8", "B8F8") else 2
          depthu_unit = numSubIterK * MatrixInstK * mfma_cand.LSU
          if depthu % depthu_unit != 0:
            logger.debug("reject3: DepthU=%d not multiple of %d for MI mfma=%s, LSU=%d",
                        depthu, depthu_unit, mfma, mfma_cand.LSU)
            continue

        # reject1/reject2: bytesLoaded >= required bytes for MXSA/MXSB
        if self._mx_enabled:
          # Compute SubGroup sizes matching Solution.py logic
          # From Solution.py: SubGroup0/SubGroup1 derived from MatrixInst dims, MIWaveGroup, and wavefront size
          MatrixInstM = mfma.M
          MatrixInstN = mfma.N
          MatrixInstBM = min(mfma_cand.WG0 // mfma.M, mfma.B)
          MatrixInstBN = mfma.B // MatrixInstBM

          waves = mfma.waveM * mfma.waveN
          miwg0 = min((mfma_cand.WG0 // MatrixInstM) // MatrixInstBM, waves)
          MIWaveGroup = [miwg0, waves // miwg0]
          MIOutputVectorWidth = 1 if self._gt.data_type in ("D", "Z") else 4

          # Solution.py: if MIBlock[0] == 4 (which is mfma.M in our notation - the MI M dimension)
          if mfma.M == 4:
            # For MI4x4: SubGroup0 = MIWaveGroup[0] * MatrixInstM * MatrixInstBM // MIOutputVectorWidth
            SG0 = MIWaveGroup[0] * MatrixInstM * MatrixInstBM // MIOutputVectorWidth
            SG1 = MIWaveGroup[1] * MatrixInstN * MatrixInstBN
          else:
            # For non-MI4x4: SubGroup0 = MIWaveGroup[0] * (WavefrontSize // MatrixInstN)
            SG0 = MIWaveGroup[0] * (wavefront_size // MatrixInstN)
            SG1 = MIWaveGroup[1] * MatrixInstN

          NumThreads = int(SG0 * SG1 * mfma_cand.LSU)
          bytesLoaded = NumThreads * 16

          # reject1: MXSA
          MXBlockA = self._mx_block[0]
          numBytesMXSA = (depthu // MXBlockA) * mfma_cand.MT0
          if bytesLoaded < numBytesMXSA:
            logger.debug("reject1: DepthU=%d: bytesLoaded=%d < numBytesMXSA=%d (MT0=%d, MXBlockA=%d, WG=(%d,%d), LSU=%d)",
                        depthu, bytesLoaded, numBytesMXSA, mfma_cand.MT0, MXBlockA, mfma_cand.WG0, mfma_cand.WG1, mfma_cand.LSU)
            continue

          # reject2: MXSB
          MXBlockB = self._mx_block[1]
          numBytesMXSB = (depthu // MXBlockB) * mfma_cand.MT1
          if bytesLoaded < numBytesMXSB:
            logger.debug("reject2: DepthU=%d: bytesLoaded=%d < numBytesMXSB=%d (MT1=%d, MXBlockB=%d, WG=(%d,%d), LSU=%d)",
                          depthu, bytesLoaded, numBytesMXSB, mfma_cand.MT1, MXBlockB, mfma_cand.WG0, mfma_cand.WG1, mfma_cand.LSU)
            continue

        valid_depthu_list.append(depthu)

      return valid_depthu_list

    mi_groups: List[Dict[str, Any]]  = []
    comments: List[str] = []
    metadata: List[Dict[str, Any]] = []

    mx_or_subtile = self._mx_enabled or self._subtile_enabled

    mi_log_path = self.get_mi_finder_log_name(size)
    log_output = f"Size - {size}\n"

    for idx, mfma_cand in enumerate(mfma_list):
        comment = "MT {:7} - TT {:6} - WG {:6} - MIBlockM {:2} - GSU {:3} - LSU {:2} - totalGranularity {:8.5f} - TilesPerCU: {:8.5f} - TotalTiles: {:8} -- sizes [{}]".format(
            "{}x{}".format(mfma_cand.MT0, mfma_cand.MT1), "{}x{}".format(mfma_cand.TT0, mfma_cand.TT1), "{}x{}".format(mfma_cand.WG0, mfma_cand.WG1), mfma_cand.MIBlockM, mfma_cand.GSU, mfma_cand.LSU, mfma_cand.totalGranularity, mfma_cand.TilesPerCU, mfma_cand.TotalTiles, size)
        base_mfma_dict = {"MatrixInstruction": [mfma_cand.mfma.M, mfma_cand.mfma.N, mfma_cand.mfma.K, mfma_cand.mfma.B, mfma_cand.mfma.MIBlockM, mfma_cand.mfma.waveTileM, mfma_cand.mfma.waveTileN, mfma_cand.mfma.waveM, mfma_cand.mfma.waveN]}

        if mfma_cand.LSU > 1:
            base_mfma_dict["WorkGroup"] = [mfma_cand.WG0, mfma_cand.WG1, mfma_cand.LSU]
        if mfma_cand.GSU > 1 and self._per_mi_gsu:
            base_mfma_dict["GlobalSplitU"] = [mfma_cand.GSU]

        # Determine which DepthU values to emit
        if mx_or_subtile:
            valid_depthu_list = _get_valid_depthu_for_mfma(mfma_cand)
            depthu_to_emit = valid_depthu_list if valid_depthu_list else []
        else:
            depthu_to_emit = [None]

        for depthu in depthu_to_emit:
            mfma_dict = dict(base_mfma_dict)  # Copy base dict

            if depthu is not None:
                mfma_dict["DepthU"] = [depthu]

            log_output += "# - MatrixInstruction: [{:2}, {:2}, {:2}, {:2}, {:2}, {:2}, {:2}, {:2}, {:2}] # {}\n".format(mfma_cand.mfma.M, mfma_cand.mfma.N, mfma_cand.mfma.K, mfma_cand.mfma.B, mfma_cand.mfma.MIBlockM, mfma_cand.mfma.waveTileM, mfma_cand.mfma.waveTileN, mfma_cand.mfma.waveM, mfma_cand.mfma.waveN, comment)
            if mfma_cand.LSU > 1:
                log_output += f"#   WorkGroup: [{mfma_cand.WG0},{mfma_cand.WG1},{mfma_cand.LSU}]\n"
            if mfma_cand.GSU > 1:
                log_output += f"#   GlobalSplitU: [{mfma_cand.GSU}]\n"
            if depthu is not None:
                log_output += f"#   DepthU: [{depthu}]\n"

            if mfma_dict not in mi_groups: # This is to avoid duplicate MIs in StreamK.
                mi_groups.append(mfma_dict)
                comments.append(comment)
                meta = {
                    "MT": (mfma_cand.MT0, mfma_cand.MT1),
                    "GSU": mfma_cand.GSU,
                    "LSU": mfma_cand.LSU,
                    "wave": (mfma_cand.mfma.waveM, mfma_cand.mfma.waveN),
                }
                if depthu is not None:
                    meta["DepthU"] = depthu
                metadata.append(meta)

    with open(mi_log_path,'w') as out:
        out.write(log_output)

    return mi_groups, comments, metadata

  def __init__(
      self,
      outputfile: str | Path,
      config: Dict[str, Any],
      mx_block_values: Optional[Tuple[int, int]] = None,
      subtile_enabled: bool = False,
  ) -> None:
      """Initialize MI designer. Enumerates all valid MFMA configurations
      once (one-time setup). Call generate_for_size() per size.

      Args:
          outputfile: Output directory for MI finder logs.
          config: Configuration dict with GemmProblem, ARCH, etc.
          mx_block_values: (MXBlockA, MXBlockB) tuple if MX enabled, else None.
          subtile_enabled: Whether UseSubtileImpl=1 is active.
      """

      self.config = config
      self.outputfile = Path(outputfile)
      self._gt = config["GemmProblem"].gemm_type

      # MX and subtile configuration
      self._mx_block = mx_block_values
      self._mx_enabled = (mx_block_values is not None)
      self._subtile_enabled = subtile_enabled

      # Config must include GemmProblem (from load_prepared_config_from_yaml, optim.configure,
      # or equivalent) and ARCH/hardware defaults from apply_input_config_defaults.

      self._valid_mfmas, self._smallest_M, self._smallest_N = self.generate_all_mfmas()

  @property
  def _per_mi_gsu(self) -> bool:
      """MI groups carry their own GlobalSplitU in DP tuning, and with StreamK under GSU_PER_MI."""
      return not self.config["StreamK"] or bool(self.config.get("GSU_PER_MI"))

  def generate_for_size(
      self,
      size: Tuple[int, int, int, int],
      depthu_values: Optional[Sequence[int]] = None,
      wavefront_size: int = 64,
  ) -> GroupDimension:
      """Run the per-size MI pipeline: filter, sort, dedup, build groups.

      *size* is ``(M, N, B, K)``.

      Args:
          size: Problem size (M, N, B, K).
          depthu_values: Available DepthU candidates. Required if MX or subtile
              enabled, used to validate/expand groups per DepthU.
          wavefront_size: Wavefront size for SubGroup calculations (default 64).

      Returns:
          GroupDimension — list of dicts mapping param names to
          ForkParameter instances.
      """
      size = tuple(size)

      mfma_list, max_TilesPerCU = self._find_mi_for_size(
          self._valid_mfmas, self._smallest_M, self._smallest_N, size, wavefront_size=wavefront_size)

      mfma_list = self._sort_mfmas(mfma_list)
      # StreamK collapses candidates that differ only in GSU. GSU_PER_MI keeps
      # those values, so the dedup would throw away the split MIDesign just chose.
      per_mi_gsu = self._per_mi_gsu
      if self.config.get("StreamK", False) and not per_mi_gsu:
          logger.debug("Removing GSU duplicates for StreamK")
          mfma_list = self._remove_GSU_duplicates(mfma_list)

      # Stable sorting preserves proxy order on ties and leaves Ductile metadata intact.
      a_bytes, b_bytes = self.operand_bytes(self._gt.data_type, self._mx_block)
      cus = self.config["CUs"]
      mfma_list.sort(
          key=lambda c: self.geometry_cost(
              size[0], size[1], size[2], size[3], c.MT0, c.MT1,
              cus=cus, waves=c.mfma.waveM * c.mfma.waveN,
              lsu=c.LSU, gsu=c.GSU if per_mi_gsu else None,
              a_bytes=a_bytes, b_bytes=b_bytes,
          )
      )
      raw_groups, comments, metadata = self._create_mi_groups(
          size, mfma_list, depthu_values=depthu_values, wavefront_size=wavefront_size)

      return self._to_group_dimension(raw_groups, comments, metadata)

  @staticmethod
  def _to_group_dimension(raw_groups: List[Dict[str, Any]],
                          comments: List[str],
                          metadata: List[Dict[str, Any]]) -> GroupDimension:
      """Wrap raw MI group dicts into ForkParameter instances."""
      result: GroupDimension = []
      for idx, grp in enumerate(raw_groups):
          entry: Dict[str, ForkParameter] = {}
          comment = comments[idx] if idx < len(comments) else ""
          meta = metadata[idx] if idx < len(metadata) else {}
          for name, values in grp.items():
              entry[name] = ForkParameter(
                  name=name,
                  values=values,
                  comment=comment if name == "MatrixInstruction" else "",
                  metadata=meta if name == "MatrixInstruction" else {}
              )
          result.append(entry)
      return result
