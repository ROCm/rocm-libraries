// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <array>
#include <set>
#include <stdexcept>
#include <tuple>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/ResampleRules.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::utilities::reference_rules;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;

namespace
{

using TypeTuple = std::tuple<DataType, DataType, DataType, DataType>;

template <typename Accepts>
std::set<TypeTuple> acceptedTuples(const Accepts& accepts)
{
    std::set<TypeTuple> accepted;
    for(const auto a : EnumValuesDataType())
    {
        for(const auto b : EnumValuesDataType())
        {
            for(const auto index : EnumValuesDataType())
            {
                for(const auto compute : EnumValuesDataType())
                {
                    if(accepts(a, b, index, compute))
                    {
                        accepted.emplace(a, b, index, compute);
                    }
                }
            }
        }
    }
    return accepted;
}

std::set<TypeTuple> expectedTuples()
{
    const std::array storage = {DataType::FLOAT,
                                DataType::HALF,
                                DataType::BFLOAT16,
                                DataType::FP8_E4M3,
                                DataType::FP8_E5M2,
                                DataType::FP8_E4M3_FNUZ,
                                DataType::FP8_E5M2_FNUZ};
    const std::array index = {DataType::UNSET, DataType::INT32};
    const std::array compute
        = {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::BFLOAT16};
    std::set<TypeTuple> expected;
    for(const auto a : storage)
    {
        for(const auto b : storage)
        {
            for(const auto i : index)
            {
                for(const auto c : compute)
                {
                    expected.emplace(a, b, i, c);
                }
            }
        }
    }
    return expected;
}

} // namespace

// The sets both references accept. A change here changes what the CPU and GPU references grade,
// so it is a contract, not a detail: x and y (dy and dx) each FLOAT, HALF, BFLOAT16 or one of the
// four fp8 storage types; an index tensor that is absent or INT32; FLOAT, DOUBLE, HALF or
// BFLOAT16 compute.
TEST(TestResampleRules, FwdAcceptsExactlyTheReferenceSet)
{
    EXPECT_EQ(acceptedTuples([](DataType x, DataType y, DataType index, DataType compute) {
                  return acceptsResampleFwd({x, y, index, compute});
              }),
              expectedTuples());
}

TEST(TestResampleRules, BwdAcceptsExactlyTheReferenceSet)
{
    EXPECT_EQ(acceptedTuples([](DataType dy, DataType dx, DataType index, DataType compute) {
                  return acceptsResampleBwd({dy, dx, index, compute});
              }),
              expectedTuples());
}

// Every combination either reference accepted before the rule existed stays accepted: x and y of
// one type in {FLOAT, HALF, BFLOAT16}, FLOAT compute, no index or an INT32 index.
TEST(TestResampleRules, KeepsEveryCombinationTheReferencesAcceptedBefore)
{
    for(const auto type : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
    {
        for(const auto index : {DataType::UNSET, DataType::INT32})
        {
            EXPECT_TRUE(acceptsResampleFwd({type, type, index, DataType::FLOAT})) << type;
            EXPECT_TRUE(acceptsResampleBwd({type, type, index, DataType::FLOAT})) << type;
        }
    }
}

TEST(TestResampleRules, DeclineAnIndexTensorOfAnotherType)
{
    for(const auto index : {DataType::INT64, DataType::FLOAT, DataType::UINT8, DataType::BOOLEAN})
    {
        EXPECT_FALSE(acceptsResampleFwd({DataType::FLOAT, DataType::FLOAT, index, DataType::FLOAT}))
            << index;
        EXPECT_FALSE(acceptsResampleBwd({DataType::FLOAT, DataType::FLOAT, index, DataType::FLOAT}))
            << index;
    }
}

TEST(TestResampleRules, ResampleFwdDataTypesReadsEveryRole)
{
    const auto builder = createValidResampleFwdGraph(true);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    // createValidResampleFwdGraph makes x, y FLOAT, the index INT32 and the node compute FLOAT.
    const auto types = resampleFwdDataTypes(graph.getNode(0), graph.getTensorMap());
    EXPECT_EQ(types.x, DataType::FLOAT);
    EXPECT_EQ(types.y, DataType::FLOAT);
    EXPECT_EQ(types.index, DataType::INT32);
    EXPECT_EQ(types.compute, DataType::FLOAT);

    // The tensor the node names for the index must be in the graph.
    auto withoutIndex = graph.getTensorMap();
    withoutIndex.erase(3);
    EXPECT_THROW(resampleFwdDataTypes(graph.getNode(0), withoutIndex), std::invalid_argument);

    auto withoutX = graph.getTensorMap();
    withoutX.erase(1);
    EXPECT_THROW(resampleFwdDataTypes(graph.getNode(0), withoutX), std::invalid_argument);
}

TEST(TestResampleRules, ResampleFwdDataTypesLeavesAnAbsentIndexUnset)
{
    const auto builder = createValidResampleFwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    const auto types = resampleFwdDataTypes(graph.getNode(0), graph.getTensorMap());
    EXPECT_EQ(types.index, DataType::UNSET);
}

TEST(TestResampleRules, ResampleBwdDataTypesReadsEveryRole)
{
    const auto builder = createValidResampleBwdGraph(true);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    // createValidResampleBwdGraph makes dy, dx FLOAT, the index INT32 and the node compute FLOAT.
    const auto types = resampleBwdDataTypes(graph.getNode(0), graph.getTensorMap());
    EXPECT_EQ(types.dy, DataType::FLOAT);
    EXPECT_EQ(types.dx, DataType::FLOAT);
    EXPECT_EQ(types.index, DataType::INT32);
    EXPECT_EQ(types.compute, DataType::FLOAT);

    auto withoutIndex = graph.getTensorMap();
    withoutIndex.erase(3);
    EXPECT_THROW(resampleBwdDataTypes(graph.getNode(0), withoutIndex), std::invalid_argument);

    auto withoutDx = graph.getTensorMap();
    withoutDx.erase(2);
    EXPECT_THROW(resampleBwdDataTypes(graph.getNode(0), withoutDx), std::invalid_argument);
}

TEST(TestResampleRules, ResampleBwdDataTypesLeavesAnAbsentIndexUnset)
{
    const auto builder = createValidResampleBwdGraph(false, ResampleMode::AVGPOOL_INCLUDE_PADDING);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    const auto types = resampleBwdDataTypes(graph.getNode(0), graph.getTensorMap());
    EXPECT_EQ(types.index, DataType::UNSET);
}

TEST(TestResampleRules, ReadersRejectAnotherOperation)
{
    const auto fwd = createValidResampleFwdGraph();
    const GraphWrapper fwdGraph(fwd.GetBufferPointer(), fwd.GetSize());
    EXPECT_THROW(resampleBwdDataTypes(fwdGraph.getNode(0), fwdGraph.getTensorMap()),
                 std::invalid_argument);

    const auto bwd = createValidResampleBwdGraph();
    const GraphWrapper bwdGraph(bwd.GetBufferPointer(), bwd.GetSize());
    EXPECT_THROW(resampleFwdDataTypes(bwdGraph.getNode(0), bwdGraph.getTensorMap()),
                 std::invalid_argument);
}
