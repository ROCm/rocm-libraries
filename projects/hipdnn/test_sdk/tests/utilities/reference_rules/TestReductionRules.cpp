// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <array>
#include <set>
#include <stdexcept>
#include <tuple>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/ReductionRules.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::utilities::reference_rules;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;

namespace
{

using TypeTuple = std::tuple<DataType, DataType, DataType>;

std::set<TypeTuple> acceptedReductionTuples()
{
    std::set<TypeTuple> accepted;
    for(const auto x : EnumValuesDataType())
    {
        for(const auto y : EnumValuesDataType())
        {
            for(const auto compute : EnumValuesDataType())
            {
                if(acceptsReduction({x, y, compute}))
                {
                    accepted.emplace(x, y, compute);
                }
            }
        }
    }
    return accepted;
}

} // namespace

// The set both references accept. A change here changes what the CPU and GPU references grade,
// so it is a contract, not a detail: x and y each FLOAT, HALF, BFLOAT16 or one of the four fp8
// storage types, with FLOAT, DOUBLE, HALF or BFLOAT16 compute.
TEST(TestReductionRules, AcceptsExactlyTheReferenceSet)
{
    const std::array storage = {DataType::FLOAT,
                                DataType::HALF,
                                DataType::BFLOAT16,
                                DataType::FP8_E4M3,
                                DataType::FP8_E5M2,
                                DataType::FP8_E4M3_FNUZ,
                                DataType::FP8_E5M2_FNUZ};
    const std::array compute
        = {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::BFLOAT16};
    std::set<TypeTuple> expected;
    for(const auto x : storage)
    {
        for(const auto y : storage)
        {
            for(const auto c : compute)
            {
                expected.emplace(x, y, c);
            }
        }
    }

    EXPECT_EQ(acceptedReductionTuples(), expected);
}

// Every combination either reference accepted before the rule existed stays accepted: x and y in
// {FLOAT, HALF, BFLOAT16} with FLOAT compute (CPU: five of them; GPU: all nine, and nine more
// with DOUBLE compute).
TEST(TestReductionRules, KeepsEveryCombinationTheReferencesAcceptedBefore)
{
    const std::array storage = {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16};
    for(const auto x : storage)
    {
        for(const auto y : storage)
        {
            EXPECT_TRUE(acceptsReduction({x, y, DataType::FLOAT})) << x << " " << y;
            EXPECT_TRUE(acceptsReduction({x, y, DataType::DOUBLE})) << x << " " << y;
        }
    }
}

TEST(TestReductionRules, DeclinesNonFloatingPointRoles)
{
    EXPECT_FALSE(acceptsReduction({DataType::DOUBLE, DataType::FLOAT, DataType::FLOAT}));
    EXPECT_FALSE(acceptsReduction({DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT}));
    EXPECT_FALSE(acceptsReduction({DataType::INT32, DataType::FLOAT, DataType::FLOAT}));
    EXPECT_FALSE(acceptsReduction({DataType::FLOAT, DataType::INT8, DataType::FLOAT}));
    EXPECT_FALSE(acceptsReduction({DataType::FLOAT, DataType::FLOAT, DataType::INT32}));
    EXPECT_FALSE(acceptsReduction({DataType::FLOAT, DataType::FLOAT, DataType::FP8_E4M3}));
    EXPECT_FALSE(acceptsReduction({DataType::FLOAT, DataType::FLOAT, DataType::UNSET}));
    EXPECT_FALSE(acceptsReduction({DataType::UNSET, DataType::UNSET, DataType::FLOAT}));
}

TEST(TestReductionRules, ReductionDataTypesReadsEveryRole)
{
    auto spec = ReductionGraphSpec::packed(
        ReductionMode::ADD, {2, 3, 4, 5}, {2, 3, 1, 1}, DataType::HALF);
    spec.yDataType = DataType::BFLOAT16;
    spec.computeDataType = DataType::DOUBLE;
    const auto builder = createReductionGraph(spec);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    const auto types = reductionDataTypes(graph.getNode(0), graph.getTensorMap());
    EXPECT_EQ(types.x, DataType::HALF);
    EXPECT_EQ(types.y, DataType::BFLOAT16);
    EXPECT_EQ(types.compute, DataType::DOUBLE);

    auto withoutY = graph.getTensorMap();
    withoutY.erase(ReductionGraphSpec::Y_UID);
    EXPECT_THROW(reductionDataTypes(graph.getNode(0), withoutY), std::invalid_argument);

    auto withoutX = graph.getTensorMap();
    withoutX.erase(ReductionGraphSpec::X_UID);
    EXPECT_THROW(reductionDataTypes(graph.getNode(0), withoutX), std::invalid_argument);
}

TEST(TestReductionRules, ReductionDataTypesRejectsAnotherOperation)
{
    const auto builder = createValidResampleFwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_THROW(reductionDataTypes(graph.getNode(0), graph.getTensorMap()), std::invalid_argument);
}
