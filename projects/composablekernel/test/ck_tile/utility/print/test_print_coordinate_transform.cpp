// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "test_print_common.hpp"
#include "ck_tile/core/algorithm/coordinate_transform.hpp"
#include "ck_tile/core/utility/print.hpp"

namespace ck_tile {

class PrintCoordinateTransformTest : public PrintTest
{
};

TEST_F(PrintCoordinateTransformTest, PrintPassThrough)
{
    // Test printing pass_through transform
    auto pt = make_pass_through_transform(number<32>{});

    std::string output = CapturePrintOutput(pt);

    // Verify it contains the pass_through identifier and some structure
    EXPECT_TRUE(output.find("pass_through{") == 0);
    EXPECT_TRUE(output.find("up_lengths_") != std::string::npos);
    EXPECT_TRUE(output.back() == '}');
}

TEST_F(PrintCoordinateTransformTest, PrintEmbed)
{
    // Test printing embed transform
    auto embed_transform = make_embed_transform(make_tuple(number<4>{}, number<8>{}),
                                                make_tuple(number<1>{}, number<4>{}));

    std::string output = CapturePrintOutput(embed_transform);

    // Verify it contains the embed identifier and key fields
    EXPECT_TRUE(output.find("embed{") == 0);
    EXPECT_TRUE(output.find("up_lengths_") != std::string::npos);
    EXPECT_TRUE(output.find("coefficients_") != std::string::npos);
    EXPECT_TRUE(output.back() == '}');
}

TEST_F(PrintCoordinateTransformTest, PrintMerge)
{
    // Test printing merge transform
    auto merge_transform = make_merge_transform(make_tuple(number<4>{}, number<8>{}));

    std::string output = CapturePrintOutput(merge_transform);

    // Verify it contains merge identifier and key fields
    EXPECT_TRUE(output.find("merge") ==
                0); // Could be merge_v2_magic_division or merge_v3_division_mod
    EXPECT_TRUE(output.find("low_lengths_") != std::string::npos ||
                output.find("up_lengths_") != std::string::npos);
    EXPECT_TRUE(output.back() == '}');
}

TEST_F(PrintCoordinateTransformTest, PrintUnmerge)
{
    // Test printing unmerge transform
    auto unmerge_transform = make_unmerge_transform(make_tuple(number<4>{}, number<8>{}));

    std::string output = CapturePrintOutput(unmerge_transform);

    // Verify it contains the unmerge identifier and key fields
    EXPECT_TRUE(output.find("unmerge{") == 0);
    EXPECT_TRUE(output.find("up_lengths_") != std::string::npos);
    EXPECT_TRUE(output.back() == '}');
}

TEST_F(PrintCoordinateTransformTest, PrintFreeze)
{
    // Test printing freeze transform
    auto freeze_transform = make_freeze_transform(number<5>{});

    std::string output = CapturePrintOutput(freeze_transform);

    // Verify it contains the freeze identifier and key fields
    EXPECT_TRUE(output.find("freeze{") == 0);
    EXPECT_TRUE(output.find("low_idx_") != std::string::npos);
    EXPECT_TRUE(output.back() == '}');
}

TEST_F(PrintCoordinateTransformTest, Unmerge24BitUpdateLowerIndexNegativeStep)
{
    auto u24 = make_unmerge_transform(make_tuple(number<4>{}, number<8>{}), bool_constant<true>{});
    auto u   = make_unmerge_transform(make_tuple(number<4>{}, number<8>{}), bool_constant<false>{});

    for(auto [d0, d1, expected] : {std::tuple<int, int, int>{0, -1, -1},
                                   std::tuple<int, int, int>{-1, 0, -8},
                                   std::tuple<int, int, int>{-1, -1, -9},
                                   std::tuple<int, int, int>{1, -1, 7}})
    {
        auto diff_up = make_multi_index(d0, d1);
        auto up      = make_multi_index(0, 0);

        auto diff_low24 = make_multi_index(0);
        auto low24      = make_multi_index(9);
        u24.update_lower_index(diff_low24, diff_up, low24, up);

        auto diff_low = make_multi_index(0);
        auto low      = make_multi_index(9);
        u.update_lower_index(diff_low, diff_up, low, up);

        EXPECT_EQ(diff_low24[number<0>{}], expected);
        EXPECT_EQ(diff_low[number<0>{}], expected);
        EXPECT_EQ(low24[number<0>{}], 9 + expected);
        EXPECT_EQ(low[number<0>{}], 9 + expected);
    }
}

} // namespace ck_tile
