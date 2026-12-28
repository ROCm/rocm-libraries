// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Each instance of the MLA decode kernels against the CPU reference, with little work.

#include "mla_decode_test_util.hpp"

using MlaDecodeSmoke = MlaDecode;

// whole, combined by one cluster and by several, and cut by length
TEST_F(MlaDecodeSmoke, EveryInstance)
{
    for(int tile : kTiles)
        for(int page_size : {1, 64})
            for(int n : {1, 4, 32, kMlaBalanced})
            {
                SCOPED_TRACE(testing::Message()
                             << "tile " << tile << ", page size " << page_size << ", splits " << n);
                expect_matches_reference({700, 65}, 24, page_size, true, kScale, {tile, n});
                expect_matches_reference(
                    make_fp8_problem({1, 1}, {700, 65}, 24, page_size, kScale, true, 67),
                    true,
                    {tile, n});
            }
}

TEST_F(MlaDecodeSmoke, SeveralQueryTokens)
{
    for(int tile : kTiles)
        expect_matches_reference(
            make_mla_decode_problem({5, 2}, {300, 64}, 16, 64, kScale, true, 61), true, {tile, 4});
}
