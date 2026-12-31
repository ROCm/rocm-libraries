// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Unit tests for TensileLite::appendFusedSegment (no GPU, no file I/O).

#include <gtest/gtest.h>

#include <Tensile/FusedA2AKernArg.hpp>
#include <Tensile/KernelArguments.hpp>

#include <algorithm>

using namespace TensileLite;

namespace
{
    FusedA2APeerTable makePeers(size_t n)
    {
        FusedA2APeerTable peers = {};
        for(size_t j = 0; j < n; j++)
            for(size_t k = 0; k < FUSED_A2A_SLOT_COUNT; k++)
                peers[j][k] = reinterpret_cast<void*>(0x1000 + j * 0x100 + k * 8);
        return peers;
    }

    template <typename KA>
    void appendWorld(KA& args, uint32_t world)
    {
        void*        counter = reinterpret_cast<void*>(0xC0FFEE00);
        const size_t groups  = std::min<size_t>(world, FUSED_A2A_MAX_RANKS);
        appendFusedSegment(args, makePeers(groups), counter, 0, world, 0, 0, 304);
    }
}

TEST(FusedA2AKernArg, RejectsWorldSizeOutOfRange)
{
    for(uint32_t world : {(uint32_t)FUSED_A2A_MAX_RANKS + 1, 16u, 0u})
    {
        KernelArgumentsCounter args;
        EXPECT_THROW(appendWorld(args, world), std::runtime_error) << "world " << world;
    }
}

TEST(FusedA2AKernArg, RejectsRankOutsideWorld)
{
    void* counter = reinterpret_cast<void*>(0xC0FFEE00);
    for(uint32_t rank : {4u, (uint32_t)FUSED_A2A_MAX_RANKS})
    {
        KernelArgumentsCounter args;
        EXPECT_THROW(appendFusedSegment(args, makePeers(4), counter, rank, 4, 0, 0, 304),
                     std::runtime_error)
            << "rank " << rank;
    }
    KernelArgumentsCounter args;
    EXPECT_NO_THROW(appendFusedSegment(args, makePeers(4), counter, 3, 4, 0, 0, 304));
}

TEST(FusedA2AKernArg, AcceptsWorldOneAndMax)
{
    for(uint32_t world : {1u, (uint32_t)FUSED_A2A_MAX_RANKS})
    {
        KernelArgumentsCounter args;
        const size_t           before = args.size();
        EXPECT_NO_THROW(appendWorld(args, world)) << "world " << world;
        EXPECT_EQ(args.size() - before, FUSED_A2A_SEGMENT_BYTES) << "world " << world;
    }
}

TEST(FusedA2AKernArg, ScalarsFollowCounterInLayoutOrder)
{
    KernelArguments args;
    args.reserve(FUSED_A2A_SEGMENT_BYTES * 2, FUSED_A2A_MAX_RANKS * FUSED_A2A_SLOT_COUNT + 8);
    appendWorld(args, FUSED_A2A_MAX_RANKS);

    KernelArguments::const_iterator it(args, "counter_ptr");
    ASSERT_TRUE(it != args.end());
    for(char const* name : {"FusedMyRank", "FusedW", "FusedDrain", "FusedAM", "FusedNumCu"})
    {
        ++it;
        EXPECT_TRUE(it == KernelArguments::const_iterator(args, name)) << name;
    }
}

TEST(FusedA2AKernArg, AmTilesShiftsByLog2OfMt0)
{
    EXPECT_EQ(fusedA2AAmTiles(2048, 256), 8u);
    EXPECT_EQ(fusedA2AAmTiles(255, 256), 0u);
    EXPECT_EQ(fusedA2AAmTiles(256, 256), 1u);
    EXPECT_EQ(fusedA2AAmTiles(7, 1), 7u);
}

TEST(FusedA2AKernArg, AmTilesRejectsMt0ThatIsNotAPowerOfTwo)
{
    EXPECT_THROW(fusedA2AAmTiles(2048, 0), std::runtime_error);
    EXPECT_THROW(fusedA2AAmTiles(2048, 192), std::runtime_error);
}
