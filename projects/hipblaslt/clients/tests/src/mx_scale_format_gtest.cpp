// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host test for the MX scale layout rule every kernel-selection path in
// tensile_host.cpp and rocblaslt_grouped_matmul.cpp shares, and for the
// widening search that keeps the rule from shortening a top-N request.

#include <gtest/gtest.h>

#include "../../../library/src/amd_detail/rocblaslt/include/rocblaslt-types.h"
#include "../../../library/src/amd_detail/rocblaslt/src/include/mx_scale_format.hpp"

#include <algorithm>
#include <vector>

namespace
{
    using Scale  = RocblasltContractionProblem::ScalingFormat;
    using Need   = rocblaslt_mx_scale_need;
    using Layout = TensileLite::MXScaleFormat;

    constexpr int kNoSwizzle           = static_cast<int>(Layout::NoSwizzle);
    constexpr int kHostPreSwizzle      = static_cast<int>(Layout::HostPreSwizzle);
    constexpr int kInMemorySwizzle     = static_cast<int>(Layout::InMemorySwizzle);
    constexpr int kHostPreSwizzle128x4 = static_cast<int>(Layout::HostPreSwizzle128x4);

    TEST(MXScaleFormat_smoke, packed_scales_never_take_a_preswizzled_kernel)
    {
        for(auto packed : {Scale::Block_32_UE8M0,
                           Scale::Block_16_UE8M0,
                           Scale::Block_32_UE4M3,
                           Scale::Block_16_UE4M3,
                           Scale::Block_32_UE5M3,
                           Scale::Block_16_UE5M3,
                           Scale::Block_128_UE8M0})
        {
            SCOPED_TRACE(static_cast<int>(packed));
            const Need need = rocblaslt_mx_scale_need_for(packed, packed);
            EXPECT_EQ(need, Need::Natural);
            EXPECT_TRUE(rocblaslt_mx_scale_layout_ok(need, kNoSwizzle));
            EXPECT_TRUE(rocblaslt_mx_scale_layout_ok(need, kInMemorySwizzle));
            EXPECT_FALSE(rocblaslt_mx_scale_layout_ok(need, kHostPreSwizzle));
        }
    }

    TEST(MXScaleFormat_smoke, mx_scales_refuse_unknown_layouts)
    {
        for(auto need : {Need::Natural, Need::PreSwizzled})
            for(int layout : {-1, 3, 255})
                EXPECT_FALSE(rocblaslt_mx_scale_layout_ok(need, layout)) << layout;
        EXPECT_TRUE(rocblaslt_mx_scale_layout_ok(Need::Any, 3));
    }

    TEST(MXScaleFormat_smoke, preswizzled_scales_take_only_a_preswizzled_kernel)
    {
        const Need need = rocblaslt_mx_scale_need_for(Scale::Block_32_UE8M0_32_8_EXT,
                                                      Scale::Block_32_UE8M0_32_8_EXT);
        EXPECT_EQ(need, Need::PreSwizzled);
        EXPECT_TRUE(rocblaslt_mx_scale_layout_ok(need, kHostPreSwizzle));
        EXPECT_FALSE(rocblaslt_mx_scale_layout_ok(need, kNoSwizzle));
        EXPECT_FALSE(rocblaslt_mx_scale_layout_ok(need, kInMemorySwizzle));
    }

    // The 32x32 A format keeps the natural 2D layout, which the gfx950 selection reaches
    // through a HostPreSwizzle kernel, like the 32x8 format.
    TEST(MXScaleFormat_smoke, block_32x32_a_scales_take_only_a_preswizzled_kernel)
    {
        for(Scale scaleB : {Scale::Block_32_UE8M0_32_8_EXT, Scale::None})
        {
            const Need need = rocblaslt_mx_scale_need_for(Scale::Block_32x32_UE8M0_EXT, scaleB);
            EXPECT_EQ(need, Need::PreSwizzled);
            EXPECT_TRUE(rocblaslt_mx_scale_layout_ok(need, kHostPreSwizzle));
            for(int layout : {kNoSwizzle, kInMemorySwizzle, kHostPreSwizzle128x4})
                EXPECT_FALSE(rocblaslt_mx_scale_layout_ok(need, layout)) << layout;
        }
        EXPECT_EQ(rocblaslt_mx_scale_need_for(Scale::Block_32x32_UE8M0_EXT), Need::PreSwizzled);
        EXPECT_EQ(rocblaslt_mx_scale_need_for(Scale::Block_32x32_UE8M0_EXT, Scale::Block_32_UE8M0),
                  Need::Conflict);
        EXPECT_EQ(rocblaslt_mx_scale_need_for(Scale::Block_32x32_UE8M0_EXT,
                                              Scale::Block_32_UE8M0_128_4_EXT),
                  Need::Conflict);
    }

    // Only a 32x32 A with the pre-swizzled 32x8 B is a valid pair involving the 2D format.
    TEST(MXScaleFormat_smoke, block_32x32_pairs_only_with_the_32x8_format_on_b)
    {
        constexpr Scale k2d = Scale::Block_32x32_UE8M0_EXT;
        constexpr Scale k1d = Scale::Block_32_UE8M0_32_8_EXT;
        EXPECT_TRUE(rocblaslt_scale_pair_valid(k2d, k1d));
        EXPECT_FALSE(rocblaslt_scale_pair_valid(k2d, Scale::Block_32_UE8M0));
        EXPECT_FALSE(rocblaslt_scale_pair_valid(k2d, Scale::None));
        EXPECT_FALSE(rocblaslt_scale_pair_valid(k2d, Scale::Scalar));
        EXPECT_FALSE(rocblaslt_scale_pair_valid(k2d, Scale::Vector));
        EXPECT_FALSE(rocblaslt_scale_pair_valid(k2d, k2d));
        EXPECT_FALSE(rocblaslt_scale_pair_valid(k1d, k2d));
        EXPECT_FALSE(rocblaslt_scale_pair_valid(Scale::None, k2d));
        // The w4a16 exception never lets the 2D format through.
        EXPECT_FALSE(rocblaslt_scale_pair_valid(Scale::Block_32_BF16, k2d));
        EXPECT_FALSE(rocblaslt_scale_pair_valid(Scale::Scalar, k2d));
    }

    // The rule every other pair already follows is unchanged.
    TEST(MXScaleFormat_smoke, scale_pairs_without_the_2d_format_are_unchanged)
    {
        EXPECT_TRUE(rocblaslt_scale_pair_valid(Scale::Block_32_UE8M0, Scale::Block_32_UE8M0));
        EXPECT_TRUE(rocblaslt_scale_pair_valid(Scale::Vector, Scale::Vector));
        EXPECT_TRUE(rocblaslt_scale_pair_valid(Scale::None, Scale::Block_32_UE8M0));
        EXPECT_TRUE(rocblaslt_scale_pair_valid(Scale::Block_32_UE8M0, Scale::None));
        EXPECT_FALSE(rocblaslt_scale_pair_valid(Scale::Block_32_UE8M0, Scale::Scalar));
        EXPECT_FALSE(
            rocblaslt_scale_pair_valid(Scale::Block_32_UE8M0, Scale::Block_32_UE8M0_32_8_EXT));
        EXPECT_TRUE(rocblaslt_scale_pair_valid(Scale::Block_32_BF16, Scale::Scalar));
    }

    TEST(MXScaleFormat_smoke, scales_128x4_take_only_a_128x4_kernel)
    {
        const Need need = rocblaslt_mx_scale_need_for(Scale::Block_32_UE8M0_128_4_EXT,
                                                      Scale::Block_32_UE8M0_128_4_EXT);
        EXPECT_EQ(need, Need::PreSwizzled128x4);
        EXPECT_TRUE(rocblaslt_mx_scale_layout_ok(need, kHostPreSwizzle128x4));
        for(int layout : {kNoSwizzle, kHostPreSwizzle, kInMemorySwizzle})
            EXPECT_FALSE(rocblaslt_mx_scale_layout_ok(need, layout)) << layout;
        EXPECT_FALSE(rocblaslt_mx_scale_layout_ok(Need::Natural, kHostPreSwizzle128x4));
        EXPECT_FALSE(rocblaslt_mx_scale_layout_ok(Need::PreSwizzled, kHostPreSwizzle128x4));
        EXPECT_EQ(
            rocblaslt_mx_scale_need_for(Scale::Block_32_UE8M0_128_4_EXT, Scale::Block_32_UE8M0),
            Need::Conflict);
        EXPECT_EQ(rocblaslt_mx_scale_need_for(Scale::Block_32_UE8M0_128_4_EXT,
                                              Scale::Block_32_UE8M0_32_8_EXT),
                  Need::Conflict);
    }

    TEST(MXScaleFormat_smoke, sides_and_groups_combine)
    {
        EXPECT_EQ(rocblaslt_mx_scale_need_for(Scale::Block_32_UE8M0, Scale::None), Need::Natural);
        EXPECT_EQ(rocblaslt_mx_scale_need_for(Scale::Scalar, Scale::Block_32_UE8M0_32_8_EXT),
                  Need::PreSwizzled);
        EXPECT_EQ(
            rocblaslt_mx_scale_need_for(Scale::Block_32_UE8M0, Scale::Block_32_UE8M0_32_8_EXT),
            Need::Conflict);
        EXPECT_EQ(rocblaslt_mx_scale_need_combine(Need::Natural, Need::PreSwizzled),
                  Need::Conflict);
        EXPECT_EQ(rocblaslt_mx_scale_need_combine(Need::Conflict, Need::Any), Need::Conflict);
        for(int layout : {kNoSwizzle, kHostPreSwizzle, kInMemorySwizzle})
            EXPECT_FALSE(rocblaslt_mx_scale_layout_ok(Need::Conflict, layout));
    }

    TEST(MXScaleFormat_smoke, non_mx_scales_take_any_kernel)
    {
        for(auto scale : {Scale::None, Scale::Scalar, Scale::Vector, Scale::Block_32_BF16})
        {
            SCOPED_TRACE(static_cast<int>(scale));
            const Need need = rocblaslt_mx_scale_need_for(scale, scale);
            EXPECT_EQ(need, Need::Any);
            for(int layout : {kNoSwizzle, kHostPreSwizzle, kInMemorySwizzle})
                EXPECT_TRUE(rocblaslt_mx_scale_layout_ok(need, layout));
        }
    }

    // A ranked library: each entry is a kernel's MX scale layout, best first.
    struct RankedSearch
    {
        std::vector<int> ranked;
        std::vector<int> requests;

        std::vector<int> operator()(int count)
        {
            requests.push_back(count);
            const size_t n = std::min(ranked.size(), static_cast<size_t>(count));
            return {ranked.begin(), ranked.begin() + n};
        }
    };

    auto dropFor(Need need)
    {
        return [need](int layout) { return !rocblaslt_mx_scale_layout_ok(need, layout); };
    }

    TEST(MXScaleFormat_smoke, top_one_reaches_past_a_dropped_first_rank)
    {
        RankedSearch search{{kHostPreSwizzle, kNoSwizzle, kNoSwizzle}};
        auto         kept = rocblaslt_find_top_kept(search, 1, dropFor(Need::Natural));
        EXPECT_EQ(kept, (std::vector<int>{kNoSwizzle}));
        EXPECT_EQ(search.requests, (std::vector<int>{1, 2}));
    }

    // The request doubles while every candidate is dropped, and the result is
    // trimmed to the request.
    TEST(MXScaleFormat_smoke, widening_doubles_and_trims_to_the_request)
    {
        RankedSearch search{{kHostPreSwizzle, kHostPreSwizzle, kNoSwizzle, kInMemorySwizzle}};
        auto         kept = rocblaslt_find_top_kept(search, 1, dropFor(Need::Natural));
        EXPECT_EQ(kept, (std::vector<int>{kNoSwizzle}));
        EXPECT_EQ(search.requests, (std::vector<int>{1, 2, 4}));
    }

    TEST(MXScaleFormat_smoke, widening_keeps_rank_order)
    {
        RankedSearch search{
            {kHostPreSwizzle, kNoSwizzle, kHostPreSwizzle, kInMemorySwizzle, kNoSwizzle}};
        auto kept = rocblaslt_find_top_kept(search, 3, dropFor(Need::Natural));
        EXPECT_EQ(kept, (std::vector<int>{kNoSwizzle, kInMemorySwizzle, kNoSwizzle}));
        EXPECT_EQ(search.requests, (std::vector<int>{3, 5}));
    }

    // With no compatible kernel, the search doubles until the library runs out:
    // 1,500 kernels take 12 searches.
    TEST(MXScaleFormat_smoke, no_compatible_kernel_ends_when_the_library_runs_out)
    {
        RankedSearch search{std::vector<int>(1500, kHostPreSwizzle)};
        auto         kept = rocblaslt_find_top_kept(search, 1, dropFor(Need::Natural));
        EXPECT_TRUE(kept.empty());
        std::vector<int> expected;
        for(int request = 1; request <= 2048; request *= 2)
            expected.push_back(request);
        EXPECT_EQ(search.requests, expected);
    }

    TEST(MXScaleFormat_smoke, nothing_dropped_searches_once)
    {
        RankedSearch search{{kHostPreSwizzle, kNoSwizzle}};
        auto         kept = rocblaslt_find_top_kept(search, 1, dropFor(Need::Any));
        EXPECT_EQ(kept, (std::vector<int>{kHostPreSwizzle}));
        EXPECT_EQ(search.requests, (std::vector<int>{1}));
    }
}
