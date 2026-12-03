// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <set>
#include <stdexcept>
#include <tuple>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/BlockScaleRules.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::utilities::reference_rules;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;

namespace
{

using TypeTuple = std::tuple<DataType, DataType, DataType, DataType>;

// FLOAT, HALF and BFLOAT16: the types of the data a block-scale pair converts to and from.
const DataType FLOAT_TYPES[] = {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16};

// The block-scaled storage types: the float types, the four fp8 types, fp4 and the two fp6.
const DataType BLOCK_TYPES[] = {DataType::FLOAT,
                                DataType::HALF,
                                DataType::BFLOAT16,
                                DataType::FP8_E4M3,
                                DataType::FP8_E5M2,
                                DataType::FP8_E4M3_FNUZ,
                                DataType::FP8_E5M2_FNUZ,
                                DataType::FP4_E2M1,
                                DataType::FP6_E2M3,
                                DataType::FP6_E3M2};

bool isFloatType(DataType type)
{
    return type == DataType::FLOAT || type == DataType::HALF || type == DataType::BFLOAT16;
}

bool isFp8Type(DataType type)
{
    return type == DataType::FP8_E4M3 || type == DataType::FP8_E5M2
           || type == DataType::FP8_E4M3_FNUZ || type == DataType::FP8_E5M2_FNUZ;
}

// The scale types a block type takes, from the table in BlockScaleRules.hpp.
std::set<DataType> scaleTypesFor(DataType blockType)
{
    if(isFloatType(blockType))
    {
        return {DataType::FLOAT};
    }
    if(isFp8Type(blockType))
    {
        return {DataType::FLOAT, DataType::FP8_E8M0};
    }
    return {DataType::FP8_E8M0};
}

std::set<TypeTuple> acceptedQuantizeTuples()
{
    std::set<TypeTuple> accepted;
    for(const auto x : EnumValuesDataType())
    {
        for(const auto y : EnumValuesDataType())
        {
            for(const auto scale : EnumValuesDataType())
            {
                for(const auto compute : EnumValuesDataType())
                {
                    if(acceptsBlockScaleQuantize({x, y, scale, compute}))
                    {
                        accepted.emplace(x, y, scale, compute);
                    }
                }
            }
        }
    }
    return accepted;
}

std::set<TypeTuple> acceptedDequantizeTuples()
{
    std::set<TypeTuple> accepted;
    for(const auto x : EnumValuesDataType())
    {
        for(const auto scale : EnumValuesDataType())
        {
            for(const auto y : EnumValuesDataType())
            {
                for(const auto compute : EnumValuesDataType())
                {
                    if(acceptsBlockScaleDequantize({x, scale, y, compute}))
                    {
                        accepted.emplace(x, scale, y, compute);
                    }
                }
            }
        }
    }
    return accepted;
}

} // namespace

// The set both references accept. A change here changes what the CPU and GPU references grade,
// so it is a contract, not a detail: x a float type; y a float, fp8, fp4 or fp6 type; the scale
// FLOAT for a float y, FLOAT or FP8_E8M0 for an fp8 y, FP8_E8M0 for fp4 and fp6; FLOAT compute.
TEST(TestBlockScaleRules, QuantizeAcceptsExactlyTheReferenceSet)
{
    std::set<TypeTuple> expected;
    for(const auto x : FLOAT_TYPES)
    {
        for(const auto y : BLOCK_TYPES)
        {
            for(const auto scale : scaleTypesFor(y))
            {
                expected.emplace(x, y, scale, DataType::FLOAT);
            }
        }
    }

    EXPECT_EQ(acceptedQuantizeTuples(), expected);
}

// x a float, fp8, fp4 or fp6 type; the scale as for a quantize y; y a float type; FLOAT compute.
TEST(TestBlockScaleRules, DequantizeAcceptsExactlyTheReferenceSet)
{
    std::set<TypeTuple> expected;
    for(const auto x : BLOCK_TYPES)
    {
        for(const auto scale : scaleTypesFor(x))
        {
            for(const auto y : FLOAT_TYPES)
            {
                expected.emplace(x, scale, y, DataType::FLOAT);
            }
        }
    }

    EXPECT_EQ(acceptedDequantizeTuples(), expected);
}

// No combination the CPU or GPU executors accepted before the rule is dropped.
TEST(TestBlockScaleRules, QuantizeKeepsEveryPreviouslyAcceptedCombination)
{
    const DataType passthrough[][2] = {{DataType::FLOAT, DataType::FLOAT},
                                       {DataType::FLOAT, DataType::HALF},
                                       {DataType::FLOAT, DataType::BFLOAT16},
                                       {DataType::HALF, DataType::HALF},
                                       {DataType::BFLOAT16, DataType::BFLOAT16}};
    for(const auto& [x, y] : passthrough)
    {
        EXPECT_TRUE(acceptsBlockScaleQuantize({x, y, DataType::FLOAT, DataType::FLOAT}))
            << "x=" << x << " y=" << y;
    }

    const DataType compact[] = {DataType::FP4_E2M1,
                                DataType::FP6_E2M3,
                                DataType::FP6_E3M2,
                                DataType::FP8_E4M3,
                                DataType::FP8_E5M2};
    for(const auto x : FLOAT_TYPES)
    {
        for(const auto y : compact)
        {
            EXPECT_TRUE(acceptsBlockScaleQuantize({x, y, DataType::FP8_E8M0, DataType::FLOAT}))
                << "x=" << x << " y=" << y;
        }
    }
}

TEST(TestBlockScaleRules, DequantizeKeepsEveryPreviouslyAcceptedCombination)
{
    const DataType passthrough[][2] = {{DataType::FLOAT, DataType::FLOAT},
                                       {DataType::HALF, DataType::FLOAT},
                                       {DataType::BFLOAT16, DataType::FLOAT},
                                       {DataType::HALF, DataType::HALF},
                                       {DataType::BFLOAT16, DataType::BFLOAT16}};
    for(const auto& [x, y] : passthrough)
    {
        EXPECT_TRUE(acceptsBlockScaleDequantize({x, DataType::FLOAT, y, DataType::FLOAT}))
            << "x=" << x << " y=" << y;
    }

    const DataType compact[] = {DataType::FP4_E2M1,
                                DataType::FP6_E2M3,
                                DataType::FP6_E3M2,
                                DataType::FP8_E4M3,
                                DataType::FP8_E5M2};
    for(const auto x : compact)
    {
        for(const auto y : FLOAT_TYPES)
        {
            EXPECT_TRUE(acceptsBlockScaleDequantize({x, DataType::FP8_E8M0, y, DataType::FLOAT}))
                << "x=" << x << " y=" << y;
        }
    }
}

TEST(TestBlockScaleRules, QuantizeDataTypesReadsEveryRole)
{
    const auto builder = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                            {65536, 1024, 32, 1},
                                                            {2, 2, 32, 32},
                                                            {2048, 1024, 32, 1},
                                                            32,
                                                            DataType::HALF,
                                                            DataType::FP8_E4M3,
                                                            DataType::FP8_E8M0,
                                                            DataType::DOUBLE);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    const auto types = blockScaleQuantizeDataTypes(graph.getNode(0), graph.getTensorMap());
    EXPECT_EQ(types.x, DataType::HALF);
    EXPECT_EQ(types.y, DataType::FP8_E4M3);
    EXPECT_EQ(types.scale, DataType::FP8_E8M0);
    EXPECT_EQ(types.compute, DataType::DOUBLE);

    for(const int64_t missing : {1, 2, 3})
    {
        auto withoutTensor = graph.getTensorMap();
        withoutTensor.erase(missing);
        EXPECT_THROW(blockScaleQuantizeDataTypes(graph.getNode(0), withoutTensor),
                     std::invalid_argument)
            << "tensor " << missing;
    }
}

TEST(TestBlockScaleRules, DequantizeDataTypesReadsEveryRole)
{
    const auto builder = createValidBlockScaleDequantizeGraph({65536, 2048, 64, 1},
                                                              {2, 32, 32, 64},
                                                              DataType::FP4_E2M1,
                                                              DataType::DOUBLE,
                                                              false,
                                                              DataType::FP8_E8M0,
                                                              DataType::BFLOAT16);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    const auto types = blockScaleDequantizeDataTypes(graph.getNode(0), graph.getTensorMap());
    EXPECT_EQ(types.x, DataType::FP4_E2M1);
    EXPECT_EQ(types.scale, DataType::FP8_E8M0);
    EXPECT_EQ(types.y, DataType::BFLOAT16);
    EXPECT_EQ(types.compute, DataType::DOUBLE);

    for(const int64_t missing : {1, 2, 3})
    {
        auto withoutTensor = graph.getTensorMap();
        withoutTensor.erase(missing);
        EXPECT_THROW(blockScaleDequantizeDataTypes(graph.getNode(0), withoutTensor),
                     std::invalid_argument)
            << "tensor " << missing;
    }
}

TEST(TestBlockScaleRules, ReadersRejectTheOtherOperation)
{
    const auto quantize = createValidBlockScaleQuantizeGraph();
    const GraphWrapper quantizeGraph(quantize.GetBufferPointer(), quantize.GetSize());
    const auto dequantize = createValidBlockScaleDequantizeGraph();
    const GraphWrapper dequantizeGraph(dequantize.GetBufferPointer(), dequantize.GetSize());

    EXPECT_THROW(
        blockScaleDequantizeDataTypes(quantizeGraph.getNode(0), quantizeGraph.getTensorMap()),
        std::invalid_argument);
    EXPECT_THROW(
        blockScaleQuantizeDataTypes(dequantizeGraph.getNode(0), dequantizeGraph.getTensorMap()),
        std::invalid_argument);
}
