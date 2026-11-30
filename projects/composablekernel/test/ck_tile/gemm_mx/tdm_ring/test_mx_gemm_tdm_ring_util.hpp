// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

// Shared by the comp_tdm_ring tests: the ring's kernel alias. The inputs, the device run and the
// bitwise check against reference_mx_gemm_tdm_scheduled are comp_tdm_scheduled's.

#include "../tdm_scheduled/test_mx_gemm_tdm_scheduled_util.hpp"

namespace mx_tdm_ring_test {

using ck_tile::index_t;
using namespace mx_tdm_scheduled_test;

/// The ring's traits: whole periods of K, or with Tail any K that is a multiple of 16; WideA and
/// WideD for A and E past 2^31 bytes.
template <bool Tail = false, bool WideA = false, bool WideD = false>
using RingTraits = ck_tile::MxTdmScheduledGemmTraits<false, false, WideA, false, WideD, Tail>;

/// The FP6 ring pipeline with E type O on a cluster of CX N tiles by CY M tiles, GL2 prefetch
/// distance Gl2, a TileM x TileN x 256 tile.
template <typename O,
          index_t CX,
          index_t CY,
          index_t Gl2     = 4,
          typename Traits = RingTraits<>,
          index_t TileM   = 256,
          index_t TileN   = 256>
using RingPipeline = ck_tile::MxGemmPipelineAgBgCrCompTDMRing<
    ck_tile::MxGemmTdmScheduledProblem<
        ck_tile::pk_fp6x16_t,
        ck_tile::pk_fp6x16_t,
        O,
        ck_tile::ClusterTileGemmShape<ck_tile::sequence<CY, CX, 1>,
                                      ck_tile::sequence<TileM, TileN, 256>,
                                      ck_tile::sequence<2, 2, 1>,
                                      ck_tile::sequence<16, 16, 128>>,
        Traits>,
    ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy<Gl2>>;

template <typename O,
          index_t CX,
          index_t CY,
          index_t Gl2     = 4,
          typename Traits = RingTraits<>,
          index_t TileM   = 256,
          index_t TileN   = 256>
using Ring = KernelOf<RingPipeline<O, CX, CY, Gl2, Traits, TileM, TileN>>;

} // namespace mx_tdm_ring_test
