// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <array>
#include <set>
#include <stdexcept>
#include <tuple>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/ConvolutionRules.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::utilities::reference_rules;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;

namespace
{

using TypeTuple = std::tuple<DataType, DataType, DataType, DataType>;

std::set<TypeTuple> acceptedConvolutionWrwTuples()
{
    std::set<TypeTuple> accepted;
    for(const auto x : EnumValuesDataType())
    {
        for(const auto dy : EnumValuesDataType())
        {
            for(const auto dw : EnumValuesDataType())
            {
                for(const auto compute : EnumValuesDataType())
                {
                    if(acceptsConvolutionWrw({x, dy, dw, compute}))
                    {
                        accepted.emplace(x, dy, dw, compute);
                    }
                }
            }
        }
    }
    return accepted;
}

} // namespace

// The set both references accept. A change here changes what the CPU and GPU references grade,
// so it is a contract, not a detail: (1) x, dy and dw each FLOAT, DOUBLE, HALF, BFLOAT16 or one
// of the four fp8 storage types, with FLOAT, DOUBLE, HALF or BFLOAT16 compute; or (2) INT8/UINT8
// x and dy, INT32/INT8/FLOAT dw, with INT32 compute.
TEST(TestConvolutionWrwRules, AcceptsExactlyTheReferenceSet)
{
    const std::array floatStorage = {DataType::FLOAT,
                                     DataType::DOUBLE,
                                     DataType::HALF,
                                     DataType::BFLOAT16,
                                     DataType::FP8_E4M3,
                                     DataType::FP8_E5M2,
                                     DataType::FP8_E4M3_FNUZ,
                                     DataType::FP8_E5M2_FNUZ};
    const std::array floatCompute
        = {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::BFLOAT16};
    std::set<TypeTuple> expected;
    for(const auto x : floatStorage)
    {
        for(const auto dy : floatStorage)
        {
            for(const auto dw : floatStorage)
            {
                for(const auto c : floatCompute)
                {
                    expected.emplace(x, dy, dw, c);
                }
            }
        }
    }

    const std::array intInputs = {DataType::INT8, DataType::UINT8};
    const std::array intOutputs = {DataType::INT32, DataType::INT8, DataType::FLOAT};
    for(const auto x : intInputs)
    {
        for(const auto dy : intInputs)
        {
            for(const auto dw : intOutputs)
            {
                expected.emplace(x, dy, dw, DataType::INT32);
            }
        }
    }

    EXPECT_EQ(acceptedConvolutionWrwTuples(), expected);
}

// Every combination either reference accepted before the rule existed stays accepted: the GPU
// took (FLOAT, FLOAT, FLOAT), (HALF, HALF, HALF) and (BFLOAT16, BFLOAT16, BFLOAT16) with FLOAT
// compute; the CPU took those and the HALF and BFLOAT16 triples with the same compute type.
TEST(TestConvolutionWrwRules, KeepsEveryCombinationTheReferencesAcceptedBefore)
{
    for(const auto type : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
    {
        EXPECT_TRUE(acceptsConvolutionWrw({type, type, type, DataType::FLOAT})) << type;
    }
    EXPECT_TRUE(
        acceptsConvolutionWrw({DataType::HALF, DataType::HALF, DataType::HALF, DataType::HALF}));
    EXPECT_TRUE(acceptsConvolutionWrw(
        {DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16}));
}

TEST(TestConvolutionWrwRules, DeclinesRolesOutsideTheFamilies)
{
    const std::array outsideFloatStorage = {DataType::INT8,
                                            DataType::UINT8,
                                            DataType::INT32,
                                            DataType::INT64,
                                            DataType::BOOLEAN,
                                            DataType::UNSET};
    for(const auto type : outsideFloatStorage)
    {
        EXPECT_FALSE(
            acceptsConvolutionWrw({type, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT}))
            << "x " << type;
        EXPECT_FALSE(
            acceptsConvolutionWrw({DataType::FLOAT, type, DataType::FLOAT, DataType::FLOAT}))
            << "dy " << type;
        EXPECT_FALSE(
            acceptsConvolutionWrw({DataType::FLOAT, DataType::FLOAT, type, DataType::FLOAT}))
            << "dw " << type;
    }

    const std::array outsideCompute
        = {DataType::INT8, DataType::INT32, DataType::FP8_E4M3, DataType::UNSET};
    for(const auto type : outsideCompute)
    {
        EXPECT_FALSE(
            acceptsConvolutionWrw({DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, type}))
            << "compute " << type;
    }

    // Invalid quantized INT32 combinations
    EXPECT_FALSE(
        acceptsConvolutionWrw({DataType::INT8, DataType::INT8, DataType::UINT8, DataType::INT32}));
    EXPECT_FALSE(
        acceptsConvolutionWrw({DataType::INT8, DataType::INT8, DataType::DOUBLE, DataType::INT32}));
    EXPECT_FALSE(
        acceptsConvolutionWrw({DataType::INT32, DataType::INT8, DataType::INT32, DataType::INT32}));
    EXPECT_FALSE(
        acceptsConvolutionWrw({DataType::INT8, DataType::INT32, DataType::INT32, DataType::INT32}));
}

TEST(TestConvolutionWrwRules, ConvolutionWrwDataTypesReadsEveryRole)
{
    // NOLINTBEGIN(misc-const-correctness) written through const_cast below
    auto builder = createValidConvWrwGraph();
    GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    // NOLINTEND(misc-const-correctness)

    // x is uid 1, dy is 2, dw is 3; each role gets a type of its own.
    ASSERT_TRUE(const_cast<TensorAttributes*>(graph.getTensorMap().at(1))
                    ->mutate_data_type(DataType::HALF));
    ASSERT_TRUE(const_cast<TensorAttributes*>(graph.getTensorMap().at(2))
                    ->mutate_data_type(DataType::BFLOAT16));
    ASSERT_TRUE(const_cast<TensorAttributes*>(graph.getTensorMap().at(3))
                    ->mutate_data_type(DataType::FP8_E4M3));
    ASSERT_TRUE(const_cast<Node&>(graph.getNode(0)).mutate_compute_data_type(DataType::DOUBLE));

    const auto types = convolutionWrwDataTypes(graph.getNode(0), graph.getTensorMap());
    EXPECT_EQ(types.x, DataType::HALF);
    EXPECT_EQ(types.dy, DataType::BFLOAT16);
    EXPECT_EQ(types.dw, DataType::FP8_E4M3);
    EXPECT_EQ(types.compute, DataType::DOUBLE);

    for(const int64_t uid : {int64_t{1}, int64_t{2}, int64_t{3}})
    {
        auto withoutTensor = graph.getTensorMap();
        withoutTensor.erase(uid);
        EXPECT_THROW(convolutionWrwDataTypes(graph.getNode(0), withoutTensor),
                     std::invalid_argument)
            << "uid " << uid;
    }
}

TEST(TestConvolutionWrwRules, ConvolutionWrwDataTypesRejectsAnotherOperation)
{
    const auto builder = createValidConvFwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_THROW(convolutionWrwDataTypes(graph.getNode(0), graph.getTensorMap()),
                 std::invalid_argument);
}
