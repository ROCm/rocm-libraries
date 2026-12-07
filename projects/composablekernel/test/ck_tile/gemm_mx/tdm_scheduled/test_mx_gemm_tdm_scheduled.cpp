// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// comp_tdm_scheduled on gfx1250 against reference_mx_gemm_tdm_scheduled, bit for bit on the
// sparse check inputs: every type and output, both atoms and wave groups, each schedule variant
// (grouped reads included; register scales in test_mx_gemm_tdm_scheduled_sreg.cpp, compiled into
// the same binaries), clusters, K paths (even and odd tile counts, the tile count modulo 3 with 3
// LDS buffers, K tails; FP6 K a multiple of 16 and below tile_k), edges and FP8 saturation. E goes
// through LDS and is stored by TDM. Needs a gfx1250 device.

#include "test_mx_gemm_tdm_scheduled_util.hpp"

namespace {

using namespace mx_tdm_scheduled_test;
using ck_tile::bf16_t;
using ck_tile::bf8_t;
using ck_tile::fp8_t;
using ck_tile::half_t;
using ck_tile::pk_fp4_t;
using ck_tile::pk_fp6x16_t;

template <typename O, typename Tuning, typename Traits>
using Fp4Big = Kernel<pk_fp4_t, pk_fp4_t, O, 256, 256, 512, 2, 2, 32, Tuning, Traits>;

// The tuned 4096 x 4096 FP4 instance: 256x256x512 tile, 4x4 cluster.
using Fp4C4x4      = Fp4Big<fp8_t, Tu<4, 4>, Shape<false, false, 0>>;
using Fp4C4x4Tail1 = Fp4Big<fp8_t, Tu<4, 4>, Shape<false, false, 1>>;
using Fp4C4x4Tail3 = Fp4Big<fp8_t, Tu<4, 4>, Shape<false, false, 3>>;

// FP4 128x128x1024 with a one-step K tail.
template <typename Tuning>
using Fp4K1024 =
    Kernel<pk_fp4_t, pk_fp4_t, fp8_t, 128, 128, 1024, 2, 2, 32, Tuning, Shape<false, false, 1>>;

TEST(MxGemmTdmScheduled, Fp4EvenTiles) { check<Fp4C4x4>(1024, 1024, 2048); }
TEST(MxGemmTdmScheduled, Fp4LongK) { check<Fp4C4x4>(1024, 1024, 65536); }
TEST(MxGemmTdmScheduled, Fp4OddTiles)
{
    check<Fp4C4x4>(1024, 1024, 512);
    check<Fp4C4x4>(1024, 1024, 1536);
    check<Fp4C4x4>(1024, 1024, 2560);
}
// One instance serves every whole-tile count: odd counts (1, 3) run its TailNumber::One kernel,
// even counts (2, 4) its Two kernel.
TEST(MxGemmTdmScheduled, Fp4TileCounts)
{
    for(index_t tiles = 1; tiles <= 4; ++tiles)
    {
        check<Fp4C4x4>(1024, 1024, tiles * 512);
        check<Fp4C4x4Tail1>(1024, 1024, tiles * 512 + 128);
    }
}
TEST(MxGemmTdmScheduled, Fp4KTail)
{
    check<Fp4C4x4Tail1>(1024, 1024, 2048 + 128);
    // A partial last K step: K a multiple of 32 only, its scales zero-padded.
    check<Fp4C4x4Tail1>(1024, 1024, 2048 + 32);
    check<Fp4C4x4Tail1>(1024, 1024, 2048 + 96);
    check<Fp4C4x4Tail3>(1024, 1024, 1536 + 384);
}

TEST(MxGemmTdmScheduled, Fp4OutputTypes)
{
    check<Fp4Big<half_t, Tu<4, 4>, Shape<false, false, 0>>>(1024, 1024, 2048);
    check<Fp4Big<bf16_t, Tu<4, 4>, Shape<false, false, 0>>>(1024, 1024, 2048);
}

TEST(MxGemmTdmScheduled, Fp4Clusters)
{
    check<Fp4Big<fp8_t, Tu<1, 1>, Shape<false, false, 0>>>(512, 768, 2048);
    check<Fp4Big<fp8_t, Tu<2, 2>, Shape<false, false, 0>>>(512, 1024, 2048);
    check<Fp4Big<fp8_t, Tu<4, 2>, Shape<false, false, 0>>>(512, 1024, 2048);
}

TEST(MxGemmTdmScheduled, Fp4ScheduleVariants)
{
    using S = Shape<false, false, 0>;
    check<Fp4Big<fp8_t, Tu<4, 4, 2>, S>>(1024, 1024, 4096);
    check<Fp4Big<fp8_t, Tu<4, 4, 4, true, false>, S>>(1024, 1024, 4096);
    check<Fp4Big<fp8_t, Tu<4, 4, 4, false, false>, S>>(1024, 1024, 4096);
    check<Fp4Big<fp8_t, Tu<4, 4, 4, true, true, false>, S>>(1024, 1024, 4096);
    check<Fp4Big<fp8_t, Tu<4, 4, 0>, S>>(1024, 1024, 4096);
    check<Fp4Big<fp8_t, Tu<4, 4, 8>, S>>(1024, 1024, 4096);
}

TEST(MxGemmTdmScheduled, Fp4TilesAndWaveGroups)
{
    check<Kernel<pk_fp4_t,
                 pk_fp4_t,
                 fp8_t,
                 256,
                 256,
                 256,
                 2,
                 2,
                 32,
                 Tu<4, 4>,
                 Shape<false, false, 0>>>(1024, 1024, 2048);
    check<Kernel<pk_fp4_t,
                 pk_fp4_t,
                 fp8_t,
                 128,
                 128,
                 1024,
                 2,
                 2,
                 32,
                 Tu<2, 2>,
                 Shape<false, false, 0>>>(512, 512, 4096);
    check<Kernel<pk_fp4_t,
                 pk_fp4_t,
                 fp8_t,
                 64,
                 256,
                 512,
                 1,
                 4,
                 32,
                 Tu<2, 2>,
                 Shape<false, false, 0>>>(512, 512, 2048);
    check<Kernel<pk_fp4_t,
                 pk_fp4_t,
                 fp8_t,
                 256,
                 64,
                 512,
                 4,
                 1,
                 32,
                 Tu<1, 1, 4, true, true, false>,
                 Shape<false, false, 0>>>(512, 512, 2048);
    // The 16x16 atom with FP4, and the 128x16x512 4x1-wave tile: tile_n 16, one N repeat.
    check<Kernel<pk_fp4_t,
                 pk_fp4_t,
                 fp8_t,
                 256,
                 256,
                 512,
                 2,
                 2,
                 16,
                 Tu<4, 4>,
                 Shape<false, false, 0>>>(1024, 1024, 2048);
    check<Kernel<pk_fp4_t,
                 pk_fp4_t,
                 fp8_t,
                 128,
                 16,
                 512,
                 4,
                 1,
                 16,
                 Tu<1, 4, 0, false, false>,
                 Shape<false, false, 0>>>(2048, 16, 4096);
    check<Kernel<pk_fp4_t,
                 pk_fp4_t,
                 fp8_t,
                 64,
                 16,
                 512,
                 4,
                 1,
                 16,
                 Tu<1, 1, 4, true, false>,
                 Shape<true, false, 0>>>(1000, 16, 2048);
}

TEST(MxGemmTdmScheduled, EightBitTypes)
{
    using S = Shape<false, false, 0>;
    check<Kernel<fp8_t, fp8_t, fp8_t, 128, 128, 256, 2, 2, 16, Tu<2, 2>, S>>(512, 512, 2048);
    check<Kernel<bf8_t, bf8_t, fp8_t, 128, 128, 256, 2, 2, 16, Tu<2, 2>, S>>(512, 512, 2048);
    check<Kernel<fp8_t, bf8_t, bf16_t, 128, 128, 256, 2, 2, 16, Tu<2, 2>, S>>(512, 512, 2048);
    check<Kernel<bf8_t, fp8_t, half_t, 128, 128, 128, 2, 2, 16, Tu<2, 2, 4, true, false>, S>>(
        512, 512, 2048);
    check<Kernel<fp8_t, fp8_t, fp8_t, 128, 128, 256, 2, 2, 16, Tu<2, 2, 4, false, false>, S>>(
        512, 512, 2048);
    // 8-bit edge and K tail: 1000 x 1000 x (2048 + 96) with bf8 B.
    check<Kernel<fp8_t, bf8_t, fp8_t, 128, 128, 256, 2, 2, 16, Tu<1, 1>, Shape<true, true, 1>>>(
        1000, 1000, 2048 + 96);
    check<Kernel<fp8_t, bf8_t, bf16_t, 128, 128, 256, 2, 2, 16, Tu<1, 1>, Shape<true, true, 1>>>(
        1000, 1001, 2048 + 96);
}

// FP6, bf16 out, with and without PrefetchLdsRead: the small tuning (64x128x512, PrefetchLdsRead,
// GL2 distance 2, no SplitBLdsRead, regions not interleaved; its 384 B rows straddle GL2 lines)
// and the MAB tuning (256x16x512 4x1, no PrefetchLdsRead, no GL2 prefetch).
template <typename Tuning, typename Traits>
using Fp6Small   = Kernel<pk_fp6x16_t, pk_fp6x16_t, bf16_t, 64, 128, 512, 2, 2, 16, Tuning, Traits>;
using Fp6SmallTu = Tu<4, 4, 2, true, false, false>;
using Fp6MabTu   = Tu<1, 2, 0, false, false>;

// Tile counts 1 to 4 (TailNumber::One and Two) with both tunings; 4 tiles of the small tuning is
// 256 x 2048 x 2048, the problem it is tuned for.
TEST(MxGemmTdmScheduled, Fp6TileCounts)
{
    for(index_t tiles = 1; tiles <= 4; ++tiles)
    {
        check<Fp6Small<Fp6SmallTu, Shape<false, false, 0>>>(256, 2048, tiles * 512);
        check<Fp6Mab<Fp6MabTu, Shape<false, false, 0>>>(1024, 16, tiles * 512);
    }
}

// K tails of one K step (small) and three (MAB), each after an even and an odd whole-tile count,
// the second with a partial last K step; and a partial tile of every K step, which runs in the
// loop.
TEST(MxGemmTdmScheduled, Fp6KTail)
{
    using SmallTail1 = Fp6Small<Fp6SmallTu, Shape<false, false, 1>>;
    using MabTail3   = Fp6Mab<Fp6MabTu, Shape<false, false, 3>>;
    check<SmallTail1>(256, 2048, 2048 + 128);
    check<SmallTail1>(256, 2048, 1536 + 32);
    check<MabTail3>(1024, 16, 1536 + 384);
    check<MabTail3>(1024, 16, 2048 + 352);
    check<Fp6Small<Fp6SmallTu, Shape<false, false, 0>>>(256, 2048, 1536 + 416);
    check<Fp6Mab<Fp6MabTu, Shape<false, false, 0>>>(1024, 16, 1536 + 480);
}

// FP6 K a multiple of 16: where K % 32 is 16, the last E8M0 scale covers 16 K values and 16
// zeros the TDM writes past K; and K below tile_k, where the K tail is the only tile and the
// loads past K (the second buffer's first load, the refills and the small tuning's GL2 prefetches)
// take tile 0. K = 16, 48, 96 and 112 (a one-step tail, no whole tile), 528 (one whole tile and
// a one-step tail), 144, 160 and 240 (two steps, no whole tile), 400 (a partial tile of every K
// step, run in the loop) and 1840 (three whole tiles and a three-step tail), with the small tuning
// (PrefetchLdsRead) and the MAB tuning (direct reads).
TEST(MxGemmTdmScheduled, Fp6KMultipleOf16)
{
    using ck_tile::TailNumber;
    using SmallTail1 = Fp6Small<Fp6SmallTu, Shape<false, false, 1>>;
    using MabTail1   = Fp6Mab<Fp6MabTu, Shape<false, false, 1>>;
    using SmallTail2 =
        WithTailNum<Fp6Small<Fp6SmallTu, Shape<false, false, 2>>, TailNumber::Two>::type;
    using MabTail2 = WithTailNum<Fp6Mab<Fp6MabTu, Shape<false, false, 2>>, TailNumber::Two>::type;
    using SmallTail3 =
        WithTailNum<Fp6Small<Fp6SmallTu, Shape<false, false, 3>>, TailNumber::One>::type;
    for(const index_t K : {16, 48, 96, 112, 528})
    {
        check<SmallTail1>(256, 2048, K);
        check<MabTail1>(1024, 16, K);
    }
    for(const index_t K : {144, 160, 240})
    {
        check_kernel<SmallTail2>(256, 2048, K, kSparseScaleShift);
        check_kernel<MabTail2>(1024, 16, K, kSparseScaleShift);
    }
    check<Fp6Small<Fp6SmallTu, Shape<false, false, 0>>>(256, 2048, 400);
    check<Fp6Mab<Fp6MabTu, Shape<false, false, 0>>>(1024, 16, 400);
    check_kernel<SmallTail3>(256, 2048, 1840, kSparseScaleShift);
    check<Fp6Mab<Fp6MabTu, Shape<false, false, 3>>>(1024, 16, 1840);
}

// Three LDS buffers: the small tuning (PrefetchLdsRead, cluster 4x4) and a direct-read tile
// (128x16x512 4x1, no PrefetchLdsRead, regions not interleaved; the MAB tile does not fit 3
// buffers) at tile counts 1 to 7, every remainder modulo 3 (TailNumber::One, Two, Three) and fewer
// tiles than buffers; and FP8 with SplitBLdsRead and a cluster, whose GL2 distance 4 prefetches
// the tile after the three loaded.
using Fp6Small3Tu = Tu<4, 4, 2, true, false, false, 3>;
template <typename Tuning, typename Traits>
using Fp6Narrow = Kernel<pk_fp6x16_t, pk_fp6x16_t, bf16_t, 128, 16, 512, 4, 1, 16, Tuning, Traits>;
using Fp6Narrow3Tu = Tu<1, 2, 0, false, false, false, 3>;

TEST(MxGemmTdmScheduled, ThreeBuffersTileCounts)
{
    using Fp8 = Kernel<fp8_t,
                       fp8_t,
                       fp8_t,
                       128,
                       128,
                       256,
                       2,
                       2,
                       16,
                       Tu<2, 2, 4, true, true, false, 3>,
                       Shape<false, false, 0>>;
    for(index_t tiles = 1; tiles <= 7; ++tiles)
    {
        check<Fp6Small<Fp6Small3Tu, Shape<false, false, 0>>>(256, 2048, tiles * 512);
        check<Fp6Narrow<Fp6Narrow3Tu, Shape<false, false, 0>>>(512, 16, tiles * 512);
        check<Fp8>(512, 512, tiles * 256);
    }
}

// K tails after 0 to 3 and 6 whole tiles (one K step with the small tuning, three with the
// direct-read tile without a cluster; 0: the K tail alone, 3 and 6: TailNumber::Three, its first
// triple before the loop), one with a partial last K step; a partial last tile of every K step, run
// before the loop (3 tiles) and in the loop's third buffer (6); SplitBLdsRead without a cluster
// (its refill waits on the next tile's reads) with edges, after 3 to 6 whole tiles.
TEST(MxGemmTdmScheduled, Fp6ThreeBuffersKTail)
{
    using SmallTail1  = Fp6Small<Fp6Small3Tu, Shape<false, false, 1>>;
    using NarrowTail3 = Fp6Narrow<Tu<1, 1, 0, false, false, false, 3>, Shape<false, false, 3>>;
    using SplitBEdge  = Fp6Small<Tu<1, 1, 2, true, true, false, 3>, Shape<true, true, 1>>;
    for(index_t tiles = 0; tiles <= 3; ++tiles)
    {
        check<SmallTail1>(256, 2048, tiles * 512 + 128);
        check<NarrowTail3>(512, 16, tiles * 512 + 384);
        check<SplitBEdge>(64 + 41, 128 + 67, (tiles + 3) * 512 + 128);
    }
    check<SmallTail1>(256, 2048, 6 * 512 + 128);
    check<NarrowTail3>(512, 16, 6 * 512 + 384);
    check<SmallTail1>(256, 2048, 2048 + 32);
    check<Fp6Small<Fp6Small3Tu, Shape<false, false, 0>>>(256, 2048, 1024 + 416);
    check<Fp6Small<Fp6Small3Tu, Shape<false, false, 0>>>(256, 2048, 2560 + 416);
}

// TailNumber::Full runs any whole-tile count: the tile triples from buffer 0, then the remainder
// modulo 3 chosen at run time, which without a K tail ends in the last tile and with one feeds the
// K tail; counts 1 and 2 run no triple. The small tuning without a cluster: k_tile_full's refill
// behind the workgroup barrier.
TEST(MxGemmTdmScheduled, Fp6ThreeBuffersFullTailNumber)
{
    using SmallFull     = Fp6Small<Tu<1, 1, 2, true, false, false, 3>, Shape<false, false, 0>>;
    using SmallFullTail = Fp6Small<Tu<1, 1, 2, true, false, false, 3>, Shape<false, false, 1>>;
    for(index_t tiles = 1; tiles <= 6; ++tiles)
    {
        check_kernel<SmallFull>(256, 2048, tiles * 512, kSparseScaleShift);
        check_kernel<SmallFullTail>(256, 2048, tiles * 512 + 128, kSparseScaleShift);
    }
}

// FP4 with 3 LDS buffers: the 32x16 atom, SplitBLdsRead and interleaved regions whose buffer stride
// is the buffer (not a power of two), the third buffer ending near the top of the LDS; GL2 distance
// 4; tile counts 1 to 3 (TailNumber::One, Two, Three).
TEST(MxGemmTdmScheduled, Fp4ThreeBuffers)
{
    using Fp4Lb3 = Kernel<pk_fp4_t,
                          pk_fp4_t,
                          fp8_t,
                          256,
                          128,
                          512,
                          2,
                          2,
                          32,
                          Tu<2, 2, 4, true, true, true, 3>,
                          Shape<false, false, 0>>;
    for(index_t tiles = 1; tiles <= 3; ++tiles)
        check<Fp4Lb3>(1024, 1024, tiles * 512);
}

// GroupLdsReads: a K step's WMMAs in L-order chunks, the next K step's reads in groups between
// them. The small tuning with 3 buffers and its 4x4 cluster (the split cluster barrier) at tile
// counts 1 to 7 (every remainder modulo 3), and at 1 to 4 tiles: the small tuning with 2 buffers
// and no cluster (the refill after group 0), the medium tile (4 x 4 repeats, 3 buffers, 2x4
// cluster), FP8 (4 reads per fragment, 2x2 cluster) and FP4 with the 16x16 atom.
using Fp6SmallRgTu = Tu<4, 4, 2, true, false, false, 3, true>;

TEST(MxGemmTdmScheduled, GroupedReadsTileCounts)
{
    using S        = Shape<false, false, 0>;
    using SmallLb2 = Fp6Small<Tu<1, 1, 2, true, false, false, 2, true>, S>;
    using Medium   = Kernel<pk_fp6x16_t,
                            pk_fp6x16_t,
                            bf16_t,
                            128,
                            128,
                            512,
                            2,
                            2,
                            16,
                            Tu<2, 4, 4, true, false, false, 3, true>,
                            S>;
    using Fp8      = Kernel<fp8_t,
                            fp8_t,
                            fp8_t,
                            128,
                            128,
                            256,
                            2,
                            2,
                            16,
                            Tu<2, 2, 4, true, false, false, 2, true>,
                            S>;
    using Fp4      = Kernel<pk_fp4_t,
                            pk_fp4_t,
                            fp8_t,
                            128,
                            128,
                            512,
                            2,
                            2,
                            16,
                            Tu<1, 1, 4, true, false, false, 2, true>,
                            S>;
    for(index_t tiles = 1; tiles <= 7; ++tiles)
        check<Fp6Small<Fp6SmallRgTu, S>>(256, 2048, tiles * 512);
    for(index_t tiles = 1; tiles <= 4; ++tiles)
    {
        check<SmallLb2>(256, 2048, tiles * 512);
        check<Medium>(512, 256, tiles * 512);
        check<Fp8>(512, 512, tiles * 256);
        check<Fp4>(512, 512, tiles * 512);
    }
}

// Grouped reads with K tails: one K step after 0 to 3 and 6 whole tiles with the 4x4 cluster (0:
// the K tail alone, where TailNumber::Three runs no tile before it; 6: the first triple before the
// loop and one in it), after 0 to 4 with 2 buffers without a cluster (TailNumber::Two likewise; 4:
// the first pair before the loop and one in it), after 1 to 4 with FP8 on 2 buffers and a 2x2
// cluster (8-bit K holds a whole tile; the TailNumber::Two loop starts at tile 0), after 2 and 4
// with FP4 on 2 buffers without a cluster (only its TailNumber::Two kernel, which runs the first
// pair before the loop), and after 3 to 6 with edges without a cluster; a partial last K step;
// TailNumber::Full without a cluster at tile counts 1 to 6, with and without a K tail; a partial
// last tile of every K step, run before the loop (3 tiles) and in it (6).
TEST(MxGemmTdmScheduled, GroupedReadsKTail)
{
    using ck_tile::TailNumber;
    using RgNoCluster = Tu<1, 1, 2, true, false, false, 3, true>;
    using SmallTail1  = Fp6Small<Fp6SmallRgTu, Shape<false, false, 1>>;
    using SmallEdge   = Fp6Small<RgNoCluster, Shape<true, true, 1>>;
    using SmallLb2Tail1 =
        Fp6Small<Tu<1, 1, 2, true, false, false, 2, true>, Shape<false, false, 1>>;
    using Fp8Lb2Tail1   = Kernel<fp8_t,
                                 fp8_t,
                                 fp8_t,
                                 128,
                                 128,
                                 256,
                                 2,
                                 2,
                                 16,
                                 Tu<2, 2, 4, true, false, false, 2, true>,
                                 Shape<false, false, 1>>;
    using Fp4Lb2Tail1   = Kernel<pk_fp4_t,
                                 pk_fp4_t,
                                 fp8_t,
                                 128,
                                 128,
                                 512,
                                 2,
                                 2,
                                 16,
                                 Tu<1, 1, 4, true, false, false, 2, true>,
                                 Shape<false, false, 1>>;
    using SmallFull     = Fp6Small<RgNoCluster, Shape<false, false, 0>>;
    using SmallFullTail = Fp6Small<RgNoCluster, Shape<false, false, 1>>;
    for(index_t tiles = 0; tiles <= 3; ++tiles)
    {
        check<SmallTail1>(256, 2048, tiles * 512 + 128);
        check<SmallEdge>(64 + 41, 128 + 67, (tiles + 3) * 512 + 128);
        check<SmallLb2Tail1>(256, 2048, tiles * 512 + 128);
    }
    check<SmallTail1>(256, 2048, 6 * 512 + 128);
    check<SmallLb2Tail1>(256, 2048, 4 * 512 + 128);
    for(index_t tiles = 1; tiles <= 4; ++tiles)
        check<Fp8Lb2Tail1>(512, 512, tiles * 256 + 128);
    for(const index_t tiles : {2, 4})
        check_kernel<WithTailNum<Fp4Lb2Tail1, TailNumber::Two>::type>(
            512, 512, tiles * 512 + 128, kSparseScaleShift);
    for(index_t tiles = 1; tiles <= 6; ++tiles)
    {
        check_kernel<SmallFull>(256, 2048, tiles * 512, kSparseScaleShift);
        check_kernel<SmallFullTail>(256, 2048, tiles * 512 + 128, kSparseScaleShift);
    }
    check<SmallTail1>(256, 2048, 2048 + 32);
    check<Fp6Small<Fp6SmallRgTu, Shape<false, false, 0>>>(256, 2048, 1024 + 416);
    check<Fp6Small<Fp6SmallRgTu, Shape<false, false, 0>>>(256, 2048, 2560 + 416);
}

// Grouped reads on more repeat shapes and K step counts, each on a tile the other tests run
// without them: tile_k 128 (one K step, whose refill follows group 0 in the step of the first
// chunk) with FP8 and FP6 without a cluster and FP6 with the split cluster barrier (4 x 4
// repeats); FP6 128x16x512 4x1 (2 x 1 repeats: two groups, both after chunk 0, group 1 reading A
// alone) with a 1x2 cluster and 3 buffers; and FP4 64x16x512 4x1 (1 x 1: one group, after the
// only chunk), no cluster. Tile counts 1 to 4.
TEST(MxGemmTdmScheduled, GroupedReadsTiles)
{
    using S          = Shape<false, false, 0>;
    using Fp8Step1   = Kernel<fp8_t,
                              fp8_t,
                              fp8_t,
                              128,
                              128,
                              128,
                              2,
                              2,
                              16,
                              Tu<1, 1, 4, true, false, true, 2, true>,
                              S>;
    using Fp6Step1   = Kernel<pk_fp6x16_t,
                              pk_fp6x16_t,
                              bf16_t,
                              128,
                              128,
                              128,
                              2,
                              2,
                              16,
                              Tu<1, 1, 4, true, false, false, 2, true>,
                              S>;
    using Fp6Step1C2 = Kernel<pk_fp6x16_t,
                              pk_fp6x16_t,
                              bf16_t,
                              128,
                              128,
                              128,
                              2,
                              2,
                              16,
                              Tu<2, 2, 4, true, false, true, 2, true>,
                              S>;
    using Narrow     = Fp6Narrow<Tu<1, 2, 0, true, false, false, 3, true>, S>;
    using Fp4One     = Kernel<pk_fp4_t,
                              pk_fp4_t,
                              fp8_t,
                              64,
                              16,
                              512,
                              4,
                              1,
                              16,
                              Tu<1, 1, 4, true, false, true, 2, true>,
                              S>;
    for(index_t tiles = 1; tiles <= 4; ++tiles)
    {
        check<Fp8Step1>(512, 512, tiles * 128);
        check<Fp6Step1>(512, 512, tiles * 128);
        check<Fp6Step1C2>(512, 512, tiles * 128);
        check<Narrow>(512, 16, tiles * 512);
        check<Fp4One>(512, 16, tiles * 512);
    }
}

// Partial M and N tiles with both tunings, the small one with a K tail. A and B load in iterate
// mode (small: A 2 and B 4 rows per block; MAB: A 4 and B 2), two components of half the tile each:
// the last tile's rows end inside a block, fewer rows than one block included, and leave the second
// component of A or B empty.
TEST(MxGemmTdmScheduled, Fp6Edges)
{
    using SmallEdge = Fp6Small<Tu<1, 1, 2, true, false, false>, Shape<true, true, 1>>;
    using MabEdge   = Fp6Mab<Tu<1, 1, 0, false, false>, Shape<true, true, 0>>;
    // Last tile: A 32 + 9 rows, B 64 + 3; then A 17 + 0, B 3 + 0.
    check<SmallEdge>(64 + 41, 128 + 67, 1024 + 128);
    check<SmallEdge>(64 + 17, 128 + 3, 1024 + 128);
    // Last tile: A 128 + 105 rows, B 8 + 1; then A 17 + 0, B 8 + 0.
    check<MabEdge>(256 + 233, 16 + 9, 2048);
    check<MabEdge>(256 + 17, 8, 2048);
}

// FP6 K below tile_k. With 3 LDS buffers every buffer's first load is tile 0: TailNumber::Three
// (no whole tile) with PrefetchLdsRead and the 4x4 cluster (one- and two-step tails) and with
// direct reads, and TailNumber::One (one partial tile of every K step, run in the loop); grouped
// reads; with 2 buffers and no cluster, partial M and N tiles, and GL2 distance 4, whose prologue
// prefetches tiles 2 and 3, which ClampK takes to tile 0: with rows of 36 and 84 B, the second
// line of each row is clamped at byte 0.
TEST(MxGemmTdmScheduled, Fp6ShortKBuffersAndEdges)
{
    using ck_tile::TailNumber;
    using Small3Tail2 =
        WithTailNum<Fp6Small<Fp6Small3Tu, Shape<false, false, 2>>, TailNumber::Three>::type;
    using NarrowTail1 =
        WithTailNum<Fp6Narrow<Fp6Narrow3Tu, Shape<false, false, 1>>, TailNumber::Three>::type;
    using Gl2Ahead = WithTailNum<Fp6Small<Tu<1, 1, 4, true, false, false>, Shape<false, false, 1>>,
                                 TailNumber::Two>::type;
    check<Fp6Small<Fp6Small3Tu, Shape<false, false, 1>>>(256, 2048, 48);
    check_kernel<Small3Tail2>(256, 2048, 240, kSparseScaleShift);
    check_kernel<NarrowTail1>(512, 16, 80, kSparseScaleShift);
    check<Fp6Small<Fp6Small3Tu, Shape<false, false, 0>>>(256, 2048, 400);
    check<Fp6Small<Fp6SmallRgTu, Shape<false, false, 1>>>(256, 2048, 112);
    check<Fp6Small<Tu<1, 1, 2, true, false, false>, Shape<true, true, 1>>>(64 + 41, 128 + 67, 48);
    check_kernel<Gl2Ahead>(256, 256, 48, kSparseScaleShift);
    check_kernel<Gl2Ahead>(256, 256, 112, kSparseScaleShift);
}

// tile_k 128 and 256 (96 B and 192 B rows: one GL2 line each, the one holding the tile's last
// byte), each with a partial last tile in the loop, whose line is clamped at the row's end;
// SplitBLdsRead with interleaved regions, with a cluster and without one (the refill's wait then
// counts the reads in flight, 3 per FP6 fragment); the 1x4 wave group; FP8 and FP16 out.
TEST(MxGemmTdmScheduled, Fp6TilesAndOutputs)
{
    using S       = Shape<false, false, 0>;
    using Fp6K128 = Kernel<pk_fp6x16_t, pk_fp6x16_t, fp8_t, 128, 128, 128, 2, 2, 16, Tu<2, 2>, S>;
    check<Fp6K128>(512, 512, 1024 + 32);
    // K below tile_k: the partial tile is the only one, and every load and GL2 prefetch past K,
    // the prologue's at distance 4 included, takes tile 0.
    check<Fp6K128>(512, 512, 112);
    check<Kernel<pk_fp6x16_t, pk_fp6x16_t, half_t, 128, 128, 256, 2, 2, 16, Tu<1, 1>, S>>(
        512, 512, 2048 + 160);
    check<Kernel<pk_fp6x16_t, pk_fp6x16_t, bf16_t, 64, 256, 512, 1, 4, 16, Tu<2, 2>, S>>(
        512, 512, 2048);
}

// FP6 with direct reads (no PrefetchLdsRead), scales in LDS and the GL2 prefetch: 128x128x256 1x4
// on a 4x4 cluster, distance 4, no SplitBLdsRead, regions not interleaved, edges along M; 4 x 16
// tiles and 24 K tiles (TailNumber::Two) and 25 (One). Each K step reads its fragments into VGPRs
// the register allocator may also give to a GL2 prefetch's address: the prefetch must read its
// address before they are overwritten, else it prefetches at an address made of fragment data.
TEST(MxGemmTdmScheduled, Fp6DirectReadsGl2Prefetch)
{
    using Fp6DirectGl2 = Kernel<pk_fp6x16_t,
                                pk_fp6x16_t,
                                bf16_t,
                                128,
                                128,
                                256,
                                1,
                                4,
                                16,
                                Tu<4, 4, 4, false, false, false>,
                                Shape<true, false, 0>>;
    for(const index_t K : {6144, 6400})
        check<Fp6DirectGl2>(512, 2048, K);
}

// The tile after the K loop reads no next tile and refills no buffer. Each schedule variant with
// a K tail after an odd and an even whole-tile count, one whole tile included; SplitB without a
// cluster is the variant whose refill waited on the next tile's reads.
TEST(MxGemmTdmScheduled, KTailAfterLoop)
{
    using S = Shape<true, true, 1>;
    for(index_t tiles : {1, 7, 8})
    {
        const index_t K = tiles * 256 + 96;
        check<Kernel<fp8_t, bf8_t, fp8_t, 128, 128, 256, 2, 2, 16, Tu<1, 1>, S>>(1000, 1000, K);
        if(tiles % 2 != 0)
        {
            check_kernel<Kernel<fp8_t, bf8_t, fp8_t, 128, 128, 256, 2, 2, 16, Tu<1, 1>, S>>(
                1000, 1000, K, kSparseScaleShift);
            check_kernel<Kernel<fp8_t,
                                bf8_t,
                                fp8_t,
                                128,
                                128,
                                256,
                                2,
                                2,
                                16,
                                Tu<1, 1>,
                                Shape<true, true, 0>>>(1000, 1000, tiles * 256, kSparseScaleShift);
            check_kernel<
                Kernel<fp8_t, bf8_t, fp8_t, 128, 128, 256, 2, 2, 16, Tu<1, 1, 4, false, false>, S>>(
                1000, 1000, K, kSparseScaleShift);
            check_kernel<Kernel<fp8_t,
                                bf8_t,
                                fp8_t,
                                128,
                                128,
                                256,
                                2,
                                2,
                                16,
                                Tu<1, 1, 4, false, false>,
                                Shape<true, true, 0>>>(1000, 1000, tiles * 256, kSparseScaleShift);
        }
        check<Kernel<fp8_t, bf8_t, fp8_t, 128, 128, 256, 2, 2, 16, Tu<1, 1, 4, true, false>, S>>(
            1000, 1000, K);
        check<Kernel<fp8_t, bf8_t, fp8_t, 128, 128, 256, 2, 2, 16, Tu<1, 1, 4, false, false>, S>>(
            1000, 1000, K);
    }
    check<Fp4K1024<Tu<1, 1>>>(512, 512, 3 * 1024 + 128);
    check<Fp4K1024<Tu<1, 1>>>(512, 512, 4 * 1024 + 128);
}

// FP4 tile_k 1024: two GL2 lines per row. With a K tail of 512 or less, the tail's second line
// starts past the end of its row, and of the last row of A and B past the end of the buffer: the
// GL2 prefetch clamps it to the row's last byte.
TEST(MxGemmTdmScheduled, Gl2PrefetchKTail)
{
    check<Fp4K1024<Tu<1, 1>>>(512, 512, 2 * 1024 + 32);
    check<Fp4K1024<Tu<1, 1>>>(512, 512, 3 * 1024 + 32);
    check<Fp4K1024<Tu<2, 2>>>(512, 512, 4 * 1024 + 128);
    check<Fp4K1024<Tu<2, 2>>>(512, 512, 5 * 1024 + 32);
}

// A partial last tile of every K step (K mod tile_k above tile_k - 128) runs in the loop as one
// more tile on an instance without a K tail, zero-filled past K, its last K step partial (its
// scales zero-padded). Loop tile counts 3, 8 and 9 run the TailNumber::One and Two kernels.
TEST(MxGemmTdmScheduled, LongKTailInTheLoop)
{
    using S = Shape<false, false, 0>;
    for(index_t tiles : {2, 7, 8})
    {
        check<Kernel<fp8_t, bf8_t, fp8_t, 128, 128, 128, 2, 2, 16, Tu<1, 1>, S>>(
            1024, 1024, tiles * 128 + 32);
        check<Kernel<fp8_t, bf8_t, fp8_t, 128, 128, 256, 2, 2, 16, Tu<1, 1>, S>>(
            1024, 1024, tiles * 256 + 160);
        check<Kernel<fp8_t, bf8_t, fp8_t, 128, 128, 256, 2, 2, 16, Tu<1, 1, 4, false, false>, S>>(
            1024, 1024, tiles * 256 + 256 - 32);
        check<Fp4C4x4>(1024, 1024, tiles * 512 + 416);
    }
}

TEST(MxGemmTdmScheduled, Edges)
{
    using Edge = Fp4Big<fp8_t, Tu<1, 1>, Shape<true, true, 0>>;
    check<Edge>(1000, 1000, 2048);
    check<Edge>(1000, 1001, 2048);
    check<Edge>(1, 1000, 2048);
    check<Edge>(1000, 8, 2048);
    // An edge kernel runs whole tiles too.
    check<Edge>(1024, 1024, 2048);
    // N odd.
    check<Kernel<pk_fp4_t,
                 pk_fp4_t,
                 bf16_t,
                 128,
                 128,
                 512,
                 2,
                 2,
                 32,
                 Tu<1, 1>,
                 Shape<true, true, 0>>>(1024, 1001, 2048);
}

/// E past the output range: scales 2^3, 2^8 and 2^14 above the sparse check's on each operand
/// (alpha 1, 2^10 and 2^22) take E past +-448 while the f32 sums stay exact. FP8
/// saturates to +-448; FP16 rounds without clamping, to inf past 65504.
TEST(MxGemmTdmScheduled, Fp8Saturation)
{
    using S = Shape<false, false, 0>;
    for(int shift : {0, 5, 11})
    {
        check<Fp4Big<fp8_t, Tu<1, 1>, S>>(256, 256, 2048, shift);
        check<Fp4Big<half_t, Tu<1, 1>, S>>(256, 256, 2048, shift);
    }
}

} // namespace
