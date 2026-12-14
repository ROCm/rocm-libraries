// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "model-runner/detail/PocListing.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

namespace
{

// Every way to change k settings, by nested loops over settings, then values.
void bruteForce(const std::vector<std::size_t>& counts,
                std::size_t k,
                std::size_t first,
                std::vector<mr::detail::SettingChange>& current,
                std::vector<std::vector<mr::detail::SettingChange>>& out)
{
    if(current.size() == k)
    {
        out.push_back(current);
        return;
    }
    for(std::size_t j = first; j < counts.size(); ++j)
    {
        for(std::size_t q = 0; q < counts[j]; ++q)
        {
            current.emplace_back(j, q);
            bruteForce(counts, k, j + 1, current, out);
            current.pop_back();
        }
    }
}

} // namespace

TEST(TestModelRunnerPocListing, UnrankingGivesTheNestedLoopOrder)
{
    const std::vector<std::size_t> counts = {2, 1, 3, 0, 2, 1};
    const mr::detail::ChangeLayers layers(counts, 4);
    std::vector<mr::detail::SettingChange> candidate;
    for(std::size_t k = 1; k <= 4; ++k)
    {
        SCOPED_TRACE(k);
        std::vector<std::vector<mr::detail::SettingChange>> expected;
        bruteForce(counts, k, 0, candidate, expected);
        ASSERT_EQ(layers.layerSize(k), expected.size());
        for(std::uint64_t r = 0; r < layers.layerSize(k); ++r)
        {
            layers.unrank(k, r, candidate);
            ASSERT_EQ(candidate, expected[static_cast<std::size_t>(r)]) << "r=" << r;
        }
        candidate.clear();
    }
}

TEST(TestModelRunnerPocListing, ScrambleIsOneToOne)
{
    for(const std::uint64_t size :
        {std::uint64_t{1}, std::uint64_t{64}, std::uint64_t{65}, std::uint64_t{1000}})
    {
        SCOPED_TRACE(size);
        const mr::detail::Scramble scramble(size, 7);
        std::vector<std::uint64_t> images;
        for(std::uint64_t x = 0; x < size; ++x)
        {
            images.push_back(scramble(x));
        }
        std::sort(images.begin(), images.end());
        for(std::uint64_t x = 0; x < size; ++x)
        {
            ASSERT_EQ(images[static_cast<std::size_t>(x)], x);
        }
    }
    const mr::detail::Scramble big(1000, 7);
    std::uint64_t moved = 0;
    for(std::uint64_t x = 0; x < 1000; ++x)
    {
        moved += big(x) != x ? 1 : 0;
    }
    EXPECT_GT(moved, 900u);
}
