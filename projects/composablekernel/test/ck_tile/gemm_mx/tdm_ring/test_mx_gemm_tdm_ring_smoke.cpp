// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// comp_tdm_ring smoke test on gfx1250: small problems of several tiles and periods against
// reference_mx_gemm_tdm_scheduled, bit for bit on the sparse check inputs: without a cluster, on a
// 2x2 cluster, on the 2x4 cluster with fp16 E, the 128x128 tile, and a K tail.
// test_mx_gemm_tdm_ring.cpp has the full coverage. Needs a gfx1250 device.

#include "test_mx_gemm_tdm_ring_util.hpp"

namespace {

using namespace mx_tdm_scheduled_test;
using namespace mx_tdm_ring_test;
using ck_tile::bf16_t;
using ck_tile::half_t;

// 2x2 tiles, two periods of K.
TEST(MxGemmTdmRingSmoke, NoCluster) { check_ring<Ring<bf16_t, 1, 1>>(512, 512, 4096); }

// A 2x2 cluster of 2x2 tiles, one period.
TEST(MxGemmTdmRingSmoke, Cluster2x2) { check_ring<Ring<bf16_t, 2, 2>>(512, 512, 2048); }

// The 2x4 cluster (2 N tiles by 4 M tiles) with fp16 E.
TEST(MxGemmTdmRingSmoke, Cluster2x4Fp16) { check_ring<Ring<half_t, 2, 4>>(1024, 512, 2048); }

// The 128x128 tile (4 repeats a wave) on a 2x2 cluster of 2x2 tiles each.
TEST(MxGemmTdmRingSmoke, Tile128)
{
    check_ring<Ring<bf16_t, 2, 2, 4, MxTdmRingGemmTraits<>, 128, 128>>(512, 512, 2048);
}

// A K tail: one period and 9 K steps, the last partial (K a multiple of 16, not of 128).
TEST(MxGemmTdmRingSmoke, KTail)
{
    check_ring<Ring<bf16_t, 1, 1, 4, MxTdmRingGemmTraits<false, false, false, true>>>(
        512, 256, 2048 + 8 * 128 + 48);
}

} // namespace
