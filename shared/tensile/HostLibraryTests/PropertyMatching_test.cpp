// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <Tensile/ContractionLibrary.hpp>
#include <Tensile/ContractionProblemProperties.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/Distance.hpp>
#include <Tensile/MatchingLibrary.hpp>

#include <memory>

using namespace Tensile;

namespace
{
    using Key = std::array<int64_t, 4>;
    using Table
        = Matching::DistanceMatchingTable<Key,
                                          ContractionProblem,
                                          std::shared_ptr<SolutionLibrary<ContractionProblem>>,
                                          std::shared_ptr<ContractionSolution>,
                                          Matching::Equality<Key>>;
    using Entry
        = Matching::MatchingTableEntry<Key, std::shared_ptr<SolutionLibrary<ContractionProblem>>>;

    std::shared_ptr<Table> makeEqualityTable()
    {
        std::vector<std::shared_ptr<Property<ContractionProblem>>> properties;
        auto freeSizeA   = std::make_shared<Contraction::FreeSizeA>();
        auto freeSizeB   = std::make_shared<Contraction::FreeSizeB>();
        auto batchSize   = std::make_shared<Contraction::BatchSize>();
        auto boundSize   = std::make_shared<Contraction::BoundSize>();
        freeSizeA->index = freeSizeB->index = batchSize->index = boundSize->index = 0;
        properties = {freeSizeA, freeSizeB, batchSize, boundSize};
        return std::make_shared<Table>(properties);
    }

    ContractionProblem gemm(size_t size)
    {
        return ContractionProblem::GEMM(
            false, false, size, size, size, size, size, size, 1.0, false, 1);
    }
}

// The table holds exactly its entries, so under AddressSanitizer a lookup that reads past
// the last entry reports a heap-buffer-overflow.
TEST(PropertyMatching, EqualityReturnsNullForKeysPastTheLastEntry)
{
    auto solution4 = std::make_shared<ContractionSolution>();
    auto solution8 = std::make_shared<ContractionSolution>();

    auto table   = makeEqualityTable();
    table->table = std::vector<Entry>{
        {{4, 4, 1, 4}, std::make_shared<SingleContractionLibrary>(solution4), 1.0},
        {{8, 8, 1, 8}, std::make_shared<SingleContractionLibrary>(solution8), 1.0}};
    ASSERT_EQ(table->table.capacity(), table->table.size());

    ProblemMatchingLibrary<ContractionProblem> lib;
    lib.table = table;
    AMDGPU gpu;

    EXPECT_EQ(lib.findBestSolution(gemm(4), gpu), solution4);
    EXPECT_EQ(lib.findBestSolution(gemm(8), gpu), solution8);
    EXPECT_EQ(lib.findBestSolution(gemm(3), gpu), nullptr);
    EXPECT_EQ(lib.findBestSolution(gemm(5), gpu), nullptr);
    EXPECT_EQ(lib.findBestSolution(gemm(9), gpu), nullptr);
}

TEST(PropertyMatching, EqualityReturnsNullForAnEmptyTable)
{
    ProblemMatchingLibrary<ContractionProblem> lib;
    lib.table = makeEqualityTable();
    AMDGPU gpu;

    EXPECT_EQ(lib.findBestSolution(gemm(4), gpu), nullptr);
}
