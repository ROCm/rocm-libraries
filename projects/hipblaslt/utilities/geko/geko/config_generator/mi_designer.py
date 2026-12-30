# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

# TODO: Add a size to config, for each filter to test the impact of the filter.
# TODO: add a Filter to MIdesign, when we have golden sizes, no need to tests other tiles.
# TODO: add a filter, if TilesPerCU is greater than 3, go only 5 rounds.


# MI_FILTER 1 trim from the end
# MI_FILTER 2 trim from end and in the middle
# Subtile skips the wave-count and granularity rules, as it never uses GlobalSplitU.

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

# Arch VGPR cap that PostLoopStoreInNll subtile kernels must fit in;
# the shipped MT256x256 tile uses all of it.
MAX_SUBTILE_ACCUMULATORS = 256

# Data types whose A and B are both 8-bit float.
F8_DATA_TYPES = ("F8", "F8N", "F8B8", "B8F8")

# K covered by one HostPreSwizzle scale swizzle tile, TL's dual-period scale
# period.
MX_SCALE_SWIZZLE_K = 256
# Elements one lane reads from a pre-shuffled FP8 A row (TL swizzleGeometry laneSize).
SWIZZLE_LANE_ELEMENTS = 16
# PrefetchGlobalRead 3 keeps three LDS buffers; gfx950 has 160 KiB of LDS.
PGR3_LDS_BUFFERS = 3
LDS_BYTES = 160 * 1024
# DepthU values TL's subtileDirectToVgprRefusal accepts.
DTVA_DEPTHU_VALUES = (256, 512, 1024)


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

      TotalTiles = math.ceil(NumTile0) * math.ceil(NumTile1) * batch_count * GSU * LSU

      TilesPerCU = TotalTiles / CUs
      CUGranularity = TilesPerCU / math.ceil(TilesPerCU)
      SIMDPerCU = 4

      waveGranularity = min(1.0, math.floor(TilesPerCU+1.0) * wave[0]*wave[1]*LSU/SIMDPerCU)
      totalGranularity = Tile0Granularity * Tile1Granularity * CUGranularity * waveGranularity

      return GranularityMetrics(NumTile0, NumTile1, Tile0Granularity, Tile1Granularity, TotalTiles, TilesPerCU, CUGranularity, waveGranularity, totalGranularity)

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
    max_useful_totalGranularity = -1.0
    # Subtile kernels never use GlobalSplitU, which the wave-count and granularity rules rely on to fill the CUs.
    gsu_granularity_rules = not self._subtile_enabled
    
    for mfma in valid_mfmas:
        mfma_params = self.calculate_mfma_parameters(MI=mfma, waveFrontSize=wavefront_size)

        # remove MI4x4 for larger MN
        if self.config["MI_FILTER"] > 0 and (mfma.M == 4 and (size[0] >= 16 and size[1] >= 16)):
            continue

        max_possible_LSU = int(4 / (mfma.waveN * mfma.waveM))

        maxGSU = max(math.floor(size[3]/MinKGSU), 1) 

        # Skip [1, 2], [2, 1], and [1, 1] (and LSU>1) waves for larger sizes 
        if gsu_granularity_rules and self.config["MI_FILTER"] > 0 and ((size[0] * size[1] > 65536) and (size[0] >= 64 and size[1] >= 64) and (mfma.waveM * mfma.waveN != 4)):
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

        # reject0: only mxfp8 has the odd-scale schemes that serve an odd MIWaveTile,
        # so the other MX types need an even one.
        if self._mx_enabled and self._subtile_enabled and self._gt.data_type not in F8_DATA_TYPES:
            if mfma.waveTileM % 2 != 0 or mfma.waveTileN % 2 != 0:
                logger.debug("reject0: MX+subtile requires even MIWaveTile for non-F8 types, filtered MI: %s (WaveTileM=%d, WaveTileN=%d)", mfma, mfma.waveTileM, mfma.waveTileN)
                continue

        for LSU in range(1, max_possible_LSU+1):
          if LSU == 3: continue

          for GSU in range(1, maxGSU+1):

            granular_metrics = self.calculate_granularities(
                mfma_params.MT0, mfma_params.MT1, size[0], size[1], size[2], self.config['CUs'], LSU,  GSU, [mfma.waveM, mfma.waveN])

            # This condition removes MIs with less than 4 waves. 
            if gsu_granularity_rules and self.config["MI_FILTER"] > 0 and (mfma.waveM * mfma.waveN * LSU < 4 and (mfma.waveTileM > 1 or mfma.waveTileN > 1)):
                continue

            """
            For large sizes we do not want MIs that do not have 4 weaves. 
            For small MN sizes but batched, this is an exception as the numRounds might be large
            even with < 4 waves
            """
            if gsu_granularity_rules and self.config["MI_FILTER"] > 0 and (granular_metrics.TilesPerCU >= 2.0 and (mfma.waveN * mfma.waveM) < 4
                and not (size[0] < smallest_M_in_MFMA and size[1] < smallest_N_in_MFMA)): 
                continue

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
            min_TotalTile = min(min_TotalTile, granular_metrics.TotalTiles)
            max_totalGranularity = max(max_totalGranularity, granular_metrics.totalGranularity)
            # LSU > 1 with K < MI_K*LSU does no useful K work; it must not inflate the reference max
            if LSU == 1 or size[3] >= mfma.K * LSU:
                max_useful_totalGranularity = max(max_useful_totalGranularity, granular_metrics.totalGranularity)

            # TODO for streamK, GSU should be 1, are we taking care of that later? IN the old implementation, GSU will set to 1 for streamK in the fiter function. 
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
            mfma_list.append(candidate)

            # To remove unnecessary large GSUs - if with a smaller GSU, we can reach totalGranularity=1, 
            # checking larger GSUs, just increases TilesPerCU, even though we may get totalGranularity=1 with larger GSU again. So skip it.
            # Example: 1024x1024x8192 can reach to 256CU with MT256x256_GSU16, once we reach to 16, there is 
            if granular_metrics.totalGranularity == 1:
                break

    logger.info(" # Total MIs for %s after level 1 filtering: %s              ", size, len(mfma_list))
    if len(mfma_list) == 0:
        logger.warning("No MI exists for %s after level 1. Try MI_FILTER = 1 or 0. Otherwise, inform GEMM team.", size)        


    if gsu_granularity_rules and self.config["MI_FILTER"] > 1 : # to filter the most MIs, there is a chance to miss some MT/MIs
        min_rounds = math.ceil(min_TotalTile/self.config["CUs"])

        mfma_indices_to_remove = []

        logger.debug("refine filter (MI_FILTER = 2) for %s:", size)
        for j in range(len(mfma_list)):
            mfma_cand = mfma_list[j]

            num_rounds = math.ceil(mfma_cand.TilesPerCU)

            # triming the tail of each bucket
            # filter based on the MI granularities vs the max_granularity

            # TODO: What about batched sizes?
            if size[0] * size[1] >= 256*256:
                totalGranularity_threshold = 0.85
            else:
                totalGranularity_threshold = 0.5
            
            if max_useful_totalGranularity == 1.0 and mfma_cand.totalGranularity < totalGranularity_threshold:
                mfma_indices_to_remove.append(j)
                logger.debug(" gran_128x128, filtered: %s", mfma_cand)

            if mfma_cand.totalGranularity < GRANTHRESHOLD * max_useful_totalGranularity and max_useful_totalGranularity > 0.2:
                mfma_indices_to_remove.append(j)
                logger.debug(" gran_128x128, filtered: %s", mfma_cand)

            # if (MT0*MT1 > 128*128):
            #     # this is to remove MTs that results in low granularity tiles
            #     if mfma_cand.totalGranularity < GRANTHRESHOLD_128x128 and GRANTHRESHOLD_128x128 < max_totalGranularity:
            #         mfma_indices_to_remove.append(j)
            #         logger.debug(" gran_128x128, filtered: %s", mfma_cand)
            # elif (MT0*MT1 >= 64*32):
            #     if mfma_cand.totalGranularity < GRANTHRESHOLD_64x32 * max_totalGranularity:
            #         mfma_indices_to_remove.append(j)  # comp-bound
            #         logger.debug(" gran_64x32, filtered: %s", mfma_cand)
            # else:
            #     if mfma_cand.totalGranularity < GRANTHRESHOLD_SMALL * max_totalGranularity:
            #         mfma_indices_to_remove.append(j)  # mem-bound
            #         logger.debug(" gran_small, filtered: %s", mfma_cand)
           
            
            if min_rounds > 2:
                num_CU_rounds_comp_bound = min_rounds + 1
            else:
                num_CU_rounds_comp_bound = ROUND1 + min_rounds
            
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

  def _subtile_num_threads(self, mfma_cand: MFMACandidate, wavefront_size: int) -> int:
    """NumThreads of the workgroup, matching the SubGroup0/SubGroup1 logic of Solution.py."""
    mfma = mfma_cand.mfma
    block_m = min(mfma_cand.WG0 // mfma.M, mfma.B)
    block_n = mfma.B // block_m

    waves = mfma.waveM * mfma.waveN
    wave_group_0 = min((mfma_cand.WG0 // mfma.M) // block_m, waves)
    wave_group_1 = waves // wave_group_0
    output_vector_width = 1 if self._gt.data_type in ("D", "Z") else 4

    if mfma.M == 4:
      sub_group_0 = wave_group_0 * mfma.M * block_m // output_vector_width
      sub_group_1 = wave_group_1 * mfma.N * block_n
    else:
      sub_group_0 = wave_group_0 * (wavefront_size // mfma.N)
      sub_group_1 = wave_group_1 * mfma.N
    return int(sub_group_0 * sub_group_1 * mfma_cand.LSU)

  def _is_dual_period(self, mfma_cand: MFMACandidate, depthu: int) -> bool:
    """Whether TL takes the mxfp8 dual-period path (the scale period is a fixed 256 K) at this DepthU.

    Necessary conditions of TL's _DualPeriodMXFP8 (Solution.py), which also needs PrefetchGlobalRead 2,
    pinned by the caller. DepthU 256 is not dual-period: TL's legacy multi-DU path decides it.
    """
    mfma = mfma_cand.mfma
    return (self._is_mxfp8_tn_gfx950()
            and mfma.M == 16 and mfma.N == 16
            and max(mfma.waveTileM, mfma.waveTileN) >= 3
            and mfma_cand.LSU == 1
            and MX_SCALE_SWIZZLE_K % depthu == 0
            and MX_SCALE_SWIZZLE_K // depthu >= 2)

  def _is_multi_du(self, mfma_cand: MFMACandidate, depthu: int, dual_period: bool) -> bool:
    """Whether TL splits each K iteration into several data DepthU (the legacy mxfp8 multi-DU path) at this DepthU.

    Necessary conditions of TL's multi-DU (Solution.py depthUIteration): the data unroll is half the DepthU
    for a 128 K instruction, and the split applies when a macro tile is wider than it.
    """
    mfma = mfma_cand.mfma
    data_depthu = depthu * mfma.K // MX_SCALE_SWIZZLE_K
    return (not dual_period
            and data_depthu < depthu
            and max(mfma_cand.MT0, mfma_cand.MT1) > data_depthu)

  def _is_mxfp8_tn_gfx950(self) -> bool:
    """Whether the problem is gfx950 MXFP8 TN, the only kind TL's deep PrefetchLocalRead and PrefetchGlobalRead 3 accept."""
    return (self._mx_enabled
            and self.config["ARCH"] == "gfx950"
            and self._gt.data_type in F8_DATA_TYPES
            and self._gt.transA == "T" and self._gt.transB == "N")

  def _has_pgr3_group(self, mfma_cand: MFMACandidate, depthu: int, dual_period: bool) -> bool:
    """Whether this MI group also gets a PrefetchGlobalRead 3 group.

    TL reads global data three DepthU ahead (PrefetchGlobalRead 3, Solution.py subtilePgr3Refusal) only for
    gfx950 MXFP8 TN subtile kernels with a single DepthU per K iteration and no dual-period schedule. It keeps
    three LDS buffers, so a group whose three buffers of A and B data alone exceed the LDS can never fit. The
    scales and padding only add to the bytes, which keeps this bound below TL's own check.

    PGR 3 groups keep the weight of their PGR 1/2 twins, since the group cost depends on tile geometry only. No
    geometry rule is known to predict when PGR 3 wins, so no prune is added beyond the LDS lower bound; TL rejects
    the oversized groups the bound lets through.
    """
    return (self._subtile_enabled
            and self._is_mxfp8_tn_gfx950()
            and not dual_period
            and not self._is_multi_du(mfma_cand, depthu, dual_period)
            and PGR3_LDS_BUFFERS * (mfma_cand.MT0 + mfma_cand.MT1) * depthu <= LDS_BYTES)

  def _has_direct_store_group(self, mfma_cand: MFMACandidate) -> bool:
    """Whether this MI group also gets a DirectStoreEpilogue twin.

    Necessary conditions of TL's directStoreEpilogueUnmet (Solution.py) that MIDesign can see: the subtile
    path on gfx950 (any gfx950 variant) with MXFP8 inputs, a bf16 D, a single float32 compute type, no
    LocalSplitU and no GlobalSplitU. The knob DIRECT_STORE_EPILOGUE turns the twins on.

    PostLoopStoreInNll, the epilogue options and the strategy are left to TL, which rejects what does not fit
    (a twin whose kernel keeps PostLoopStoreInNll, such as PrefetchGlobalRead 2 on a small tile, only costs a build).
    That includes the TileProcessingStrategy StreamK entries of the execution_policy group: it is a separate
    group dimension crossed with the MI groups, where a later group overrides an earlier one, so a twin crossed
    with a StreamK policy is rejected by TL. The re-time pass only builds DataParallel variants for a twin winner.

    Twins keep the cost weight of their base group, which depends on the tile geometry only.
    """
    if not self.config.get("DIRECT_STORE_EPILOGUE"):
      return False
    # GSU only reaches the group when it is emitted per MI group.
    has_gsu = mfma_cand.GSU > 1 and self._per_mi_gsu
    # TL checks the ISA, so every gfx950 variant (gfx950_128cu) qualifies, unlike _is_mxfp8_tn_gfx950.
    return (self._subtile_enabled
            and self._mx_enabled
            and self.config["ARCH"].startswith("gfx950")
            and self._gt.data_type in F8_DATA_TYPES
            and self._gt.dest_data_type == "B"
            and self._gt.compute_data_type == "S"
            and mfma_cand.LSU == 1
            and not has_gsu)

  def _has_direct_to_vgpr_a_group(self, mfma_cand: MFMACandidate, depthu: int, dual_period: bool) -> bool:
    """Whether this MI group at this DepthU also gets a DirectToVgprA twin.

    Necessary conditions of TL's subtileDirectToVgprRefusal (Solution.py) that MIDesign can see: the subtile
    path on gfx950 with pre-shuffled MXFP8 TN A, the 16x16x128 instruction, a power-of-two number of M waves,
    no LocalSplitU, and a single non-dual-period DepthU of 256, 512 or 1024. The knob DIRECT_TO_VGPR_A turns
    the twins on.

    Everything that depends on the other fork parameters or the sizes is left to TL, which rejects what does
    not fit: PrefetchGlobalRead 0, the strategy, GlobalSplitU, PrefetchAcrossPersistent, AssertSummationElementMultiple,
    and the VGPR budget (an unschedulable kernel is dropped by the tuning build).

    Twins keep the cost weight of their base group, which depends on the tile geometry only.
    """
    if not self.config.get("DIRECT_TO_VGPR_A"):
      return False
    mfma = mfma_cand.mfma
    return (self._subtile_enabled
            and self._mx_enabled
            and self._gt.swizzle_a
            and self.config["ARCH"].startswith("gfx950")
            and self._gt.data_type in F8_DATA_TYPES
            and self._gt.transA == "T" and self._gt.transB == "N"
            and (mfma.M, mfma.N, mfma.K) == (16, 16, 128)
            and mfma.waveM & (mfma.waveM - 1) == 0
            and mfma_cand.LSU == 1
            and depthu in DTVA_DEPTHU_VALUES
            and not dual_period
            and not self._is_multi_du(mfma_cand, depthu, dual_period))

  def _deep_plr_values(self, mfma_cand: MFMACandidate, depthu: int, dual_period: bool) -> Optional[List[int]]:
    """PrefetchLocalRead values this MI group keeps, or None to keep the global fork.

    TL reads local data two or three K steps ahead (PrefetchLocalRead 2 and 3) only for gfx950 MXFP8 TN with a
    single DepthU per K iteration (Solution.py subtileDeepPlrRefusal); the group is pinned to 1 otherwise.
    The LocalReadVectorWidth geko emits is auto, which TL resolves to 32 elements, so PrefetchLocalRead 3 needs
    LoopIters (DepthU // (MatrixInstK * LSU)) of at least 3 (4 or more in practice, as DepthU is a multiple of
    2 * K * LSU). An explicit width of 16 would accept 2, but pinning [1, 2] below 3 avoids always-rejected candidates.
    """
    if not self._subtile_enabled:
      return None
    mfma = mfma_cand.mfma
    if (not self._is_mxfp8_tn_gfx950() or dual_period
        or self._is_multi_du(mfma_cand, depthu, dual_period)):
      return [1]
    if depthu // (mfma.K * mfma_cand.LSU) < 3:
      return [1, 2]
    return None

  @staticmethod
  def _mx_scale_bytes(period: int, mx_block: int, mt: int, rows_per_group: int = 32) -> int:
    """Bytes of one operand's MX scales over a scale period, in 32-row groups as TL loads them.

    rows_per_group is the scale rows the host stores per 32-row group: 32 for 1D scales, 1 for the 32x32 A scale.
    """
    return (period // mx_block) * (-(-mt // 32) * 32) * rows_per_group // 32

  def _get_valid_depthu(
      self,
      mfma_cand: MFMACandidate,
      depthu_values: Sequence[int],
      wavefront_size: int,
  ) -> List[Tuple[int, bool]]:
    """Return the valid (DepthU, pin_pgr2) pairs of one MFMA candidate.

    Validates the subtile LocalSplitU thread rules (reject4), the accumulator
    VGPR budget (reject5), the DepthU unit (reject3), the swizzled A/B load
    count (reject6) and the MXSA/MXSB scale loading (reject1/reject2).
    pin_pgr2 marks the dual-period DepthU, which TL only accepts with
    PrefetchGlobalRead 2.
    """
    if not depthu_values:
      raise ValueError("No valid DepthU values available for MX/subtile validation.")

    mfma = mfma_cand.mfma
    logger.debug("Validating DepthU for mfma=%s, LSU=%d, MT0=%d, MT1=%d, WG=(%d,%d)",
                 mfma, mfma_cand.LSU, mfma_cand.MT0, mfma_cand.MT1, mfma_cand.WG0, mfma_cand.WG1)

    num_threads = self._subtile_num_threads(mfma_cand, wavefront_size)
    # reject5: heuristic guard, not a TL validity rule. Subtile accumulators live in arch VGPRs and a
    # PostLoopStoreInNll kernel over the 256 VGPR cap is a fatal TL error that aborts the whole run.
    # Each LSU group holds the full tile, so the fp32 accumulators per thread are MT0*MT1 / (threads / LSU).
    if self._subtile_enabled:
      accumulators = mfma_cand.MT0 * mfma_cand.MT1 * mfma_cand.LSU // num_threads
      if accumulators > MAX_SUBTILE_ACCUMULATORS:
        logger.debug("reject5: %d accumulators per thread exceed %d for mfma=%s, MT0=%d, MT1=%d, LSU=%d",
                     accumulators, MAX_SUBTILE_ACCUMULATORS, mfma, mfma_cand.MT0, mfma_cand.MT1, mfma_cand.LSU)
        return []
    if self._subtile_enabled and mfma_cand.LSU > 1:
      mt_area = mfma_cand.MT0 * mfma_cand.MT1
      if num_threads % mfma_cand.MT0 != 0 or mt_area % num_threads != 0 or mt_area < num_threads:
        logger.debug("reject4: LSU=%d: NumThreads=%d incompatible with MT0=%d, MT1=%d for mfma=%s",
                     mfma_cand.LSU, num_threads, mfma_cand.MT0, mfma_cand.MT1, mfma)
        return []

    valid_depthu_list = []
    for depthu in depthu_values:
      dual_period = self._is_dual_period(mfma_cand, depthu)

      if self._subtile_enabled:
        # reject3: DepthU must be a multiple of numSubIterK * MatrixInstK * LSU.
        if self._mx_enabled:
          num_sub_iter_k = 1 if dual_period else 2
        else:
          num_sub_iter_k = 1 if self._gt.data_type in F8_DATA_TYPES else 2
        depthu_unit = num_sub_iter_k * mfma.K * mfma_cand.LSU
        if depthu % depthu_unit != 0:
          logger.debug("reject3: DepthU=%d not multiple of %d for MI mfma=%s, LSU=%d",
                       depthu, depthu_unit, mfma, mfma_cand.LSU)
          continue

      # reject6: TL applies totalVectors % NumThreads to both operands (setGlobalReadVectorWidth), and a swizzled
      # operand pins the vector width to one 16-element lane row, so MT * dataDepthU / 16 must split over the threads.
      if self._subtile_enabled and (self._gt.swizzle_a or self._gt.swizzle_b):
        multi_du = self._is_multi_du(mfma_cand, depthu, dual_period)
        data_depthu = depthu * mfma.K // MX_SCALE_SWIZZLE_K if multi_du else depthu
        bad_mt = None
        for swizzled, mt in ((self._gt.swizzle_a, mfma_cand.MT0), (self._gt.swizzle_b, mfma_cand.MT1)):
          if not swizzled:
            continue
          if (mt * data_depthu // SWIZZLE_LANE_ELEMENTS) % num_threads != 0:
            bad_mt = mt
            break
        if bad_mt is not None:
          logger.debug("reject6: swizzled operand DepthU=%d: macro tile %d does not split into %d threads for mfma=%s",
                       depthu, bad_mt, num_threads, mfma)
          continue

      # reject1/reject2: bytesLoaded >= required bytes for MXSA/MXSB.
      if self._mx_enabled:
        period = MX_SCALE_SWIZZLE_K if dual_period else depthu
        bytes_loaded_b = num_threads * 16
        # The 32x32 A scale loads a dword per thread and stores one scale row per 32-row group.
        bytes_loaded_a = num_threads * 4 if self._mx_a_2d else bytes_loaded_b

        bytes_a = self._mx_scale_bytes(period, self._mx_block[0], mfma_cand.MT0, 1 if self._mx_a_2d else 32)
        if bytes_loaded_a < bytes_a:
          logger.debug("reject1: DepthU=%d: bytesLoaded=%d < numBytesMXSA=%d (MT0=%d, MXBlockA=%d, 2D=%s, WG=(%d,%d), LSU=%d)",
                       depthu, bytes_loaded_a, bytes_a, mfma_cand.MT0, self._mx_block[0], self._mx_a_2d, mfma_cand.WG0, mfma_cand.WG1, mfma_cand.LSU)
          continue

        bytes_b = self._mx_scale_bytes(period, self._mx_block[1], mfma_cand.MT1)
        if bytes_loaded_b < bytes_b:
          logger.debug("reject2: DepthU=%d: bytesLoaded=%d < numBytesMXSB=%d (MT1=%d, MXBlockB=%d, WG=(%d,%d), LSU=%d)",
                       depthu, bytes_loaded_b, bytes_b, mfma_cand.MT1, self._mx_block[1], mfma_cand.WG0, mfma_cand.WG1, mfma_cand.LSU)
          continue

      valid_depthu_list.append((depthu, dual_period))

    return valid_depthu_list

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

        # Determine which (DepthU, pin PrefetchGlobalRead 2) pairs to emit.
        if mx_or_subtile:
            depthu_to_emit = self._get_valid_depthu(mfma_cand, depthu_values, wavefront_size)
        else:
            depthu_to_emit = [(None, False)]

        # One group per pinned PrefetchLocalRead value: Ductile expands a list-valued group entry into
        # several group entries, which would no longer match the one cost weight per group.
        # Likewise PrefetchGlobalRead 3 is a group of its own next to the one that keeps the global PGR values,
        # and a DirectStoreEpilogue and a DirectToVgprA twin follow each group they apply to. The two twins are
        # independent: no group sets both, which keeps the space linear in the number of features.
        direct_store_twin = self._has_direct_store_group(mfma_cand)
        # PlainLaunch rides on the DirectStoreEpilogue twin, so it adds no group.
        plain_launch = bool(self.config.get("PLAIN_LAUNCH"))
        pinned = []
        for depthu, pin_pgr in depthu_to_emit:
            plr_pins = (self._deep_plr_values(mfma_cand, depthu, pin_pgr) if depthu is not None else None) or [None]
            entries = [(depthu, pin_pgr, plr, False) for plr in plr_pins]
            if depthu is not None and self._has_pgr3_group(mfma_cand, depthu, pin_pgr):
                entries += [(depthu, pin_pgr, plr, True) for plr in plr_pins]
            for entry in entries:
                pinned.append(entry + (False, False))
                if direct_store_twin:
                    pinned.append(entry + (True, False))
                if depthu is not None and self._has_direct_to_vgpr_a_group(mfma_cand, depthu, pin_pgr):
                    pinned.append(entry + (False, True))
        for depthu, pin_pgr, plr_value, pgr3, direct_store, direct_to_vgpr_a in pinned:
            plr_values = None if plr_value is None else [plr_value]
            mfma_dict = dict(base_mfma_dict)  # Copy base dict

            if depthu is not None:
                mfma_dict["DepthU"] = [depthu]
            # A group key replaces the global fork parameter of the same name, so the other groups keep the global PGR values.
            if pin_pgr:
                mfma_dict["PrefetchGlobalRead"] = [2]
            if pgr3:
                mfma_dict["PrefetchGlobalRead"] = [3]
            if plr_values is not None:
                mfma_dict["PrefetchLocalRead"] = plr_values
            if direct_store:
                mfma_dict["DirectStoreEpilogue"] = [True]
                if plain_launch:
                    mfma_dict["PlainLaunch"] = [True]
            if direct_to_vgpr_a:
                mfma_dict["DirectToVgprA"] = [True]

            log_output += "# - MatrixInstruction: [{:2}, {:2}, {:2}, {:2}, {:2}, {:2}, {:2}, {:2}, {:2}] # {}\n".format(mfma_cand.mfma.M, mfma_cand.mfma.N, mfma_cand.mfma.K, mfma_cand.mfma.B, mfma_cand.mfma.MIBlockM, mfma_cand.mfma.waveTileM, mfma_cand.mfma.waveTileN, mfma_cand.mfma.waveM, mfma_cand.mfma.waveN, comment)
            if mfma_cand.LSU > 1:
                log_output += f"#   WorkGroup: [{mfma_cand.WG0},{mfma_cand.WG1},{mfma_cand.LSU}]\n"
            if mfma_cand.GSU > 1:
                log_output += f"#   GlobalSplitU: [{mfma_cand.GSU}]\n"
            if depthu is not None:
                log_output += f"#   DepthU: [{depthu}]\n"
            if pin_pgr:
                log_output += "#   PrefetchGlobalRead: [2]\n"
            if pgr3:
                log_output += "#   PrefetchGlobalRead: [3]\n"
            if plr_values is not None:
                log_output += f"#   PrefetchLocalRead: {plr_values}\n"
            if direct_store:
                log_output += "#   DirectStoreEpilogue: [True]\n"
                if plain_launch:
                    log_output += "#   PlainLaunch: [True]\n"
            if direct_to_vgpr_a:
                log_output += "#   DirectToVgprA: [True]\n"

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
                if pin_pgr:
                    meta["PrefetchGlobalRead"] = 2
                if pgr3:
                    meta["PrefetchGlobalRead"] = 3
                if plr_values is not None:
                    meta["PrefetchLocalRead"] = plr_values
                if direct_store:
                    meta["DirectStoreEpilogue"] = True
                    if plain_launch:
                        meta["PlainLaunch"] = True
                if direct_to_vgpr_a:
                    meta["DirectToVgprA"] = True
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
      mx_a_2d: bool = False,
  ) -> None:
      """Initialize MI designer. Enumerates all valid MFMA configurations
      once (one-time setup). Call generate_for_size() per size.

      Args:
          outputfile: Output directory for MI finder logs.
          config: Configuration dict with GemmProblem, ARCH, etc.
          mx_block_values: (MXBlockA, MXBlockB) tuple if MX enabled, else None.
          subtile_enabled: Whether UseSubtileImpl=1 is active.
          mx_a_2d: A has one scale per 32x32 block (MXBlockA [32, 32]).
      """

      self.config = config
      self.outputfile = Path(outputfile)
      self._gt = config["GemmProblem"].gemm_type

      # MX and subtile configuration
      self._mx_block = mx_block_values
      self._mx_enabled = (mx_block_values is not None)
      self._subtile_enabled = subtile_enabled
      self._mx_a_2d = mx_a_2d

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
      if self.config.get("StreamK", False) and not self.config.get("GSU_PER_MI"):
        logger.debug("Removing GSU duplicates for StreamK")
        mfma_list = self._remove_GSU_duplicates(mfma_list)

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
