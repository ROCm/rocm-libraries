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

std::set<TypeTuple> acceptedConvolutionBwdTuples()
{
    std::set<TypeTuple> accepted;
    for(const auto dy : EnumValuesDataType())
    {
        for(const auto w : EnumValuesDataType())
        {
            for(const auto dx : EnumValuesDataType())
            {
                for(const auto compute : EnumValuesDataType())
                {
                    if(acceptsConvolutionBwd({dy, w, dx, compute}))
                    {
                        accepted.emplace(dy, w, dx, compute);
                    }
                }
            }
        }
    }
    return accepted;
}

} // namespace

// The set both references accept. A change here changes what the CPU and GPU references grade,
// so it is a contract, not a detail: (1) dy, w and dx each FLOAT, DOUBLE, HALF, BFLOAT16 or one
// of the four fp8 storage types, with FLOAT, DOUBLE, HALF or BFLOAT16 compute; or (2) INT8/UINT8
// dy and w, INT32/INT8/FLOAT dx, with INT32 compute.
TEST(TestConvolutionBwdRules, AcceptsExactlyTheReferenceSet)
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
    for(const auto dy : floatStorage)
    {
        for(const auto w : floatStorage)
        {
            for(const auto dx : floatStorage)
            {
                for(const auto c : floatCompute)
                {
                    expected.emplace(dy, w, dx, c);
                }
            }
        }
    }

    const std::array intInputs = {DataType::INT8, DataType::UINT8};
    const std::array intOutputs = {DataType::INT32, DataType::INT8, DataType::FLOAT};
    for(const auto dy : intInputs)
    {
        for(const auto w : intInputs)
        {
            for(const auto dx : intOutputs)
            {
                expected.emplace(dy, w, dx, DataType::INT32);
            }
        }
    }

    EXPECT_EQ(acceptedConvolutionBwdTuples(), expected);
}

// Every combination either reference accepted before the rule existed stays accepted: the CPU
// and the GPU both took (FLOAT, FLOAT, FLOAT), (HALF, HALF, HALF) and (BFLOAT16, BFLOAT16,
// BFLOAT16) with FLOAT compute.
TEST(TestConvolutionBwdRules, KeepsEveryCombinationTheReferencesAcceptedBefore)
{
    for(const auto type : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
    {
        EXPECT_TRUE(acceptsConvolutionBwd({type, type, type, DataType::FLOAT})) << type;
    }
}

TEST(TestConvolutionBwdRules, DeclinesRolesOutsideTheFamilies)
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
            acceptsConvolutionBwd({type, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT}))
            << "dy " << type;
        EXPECT_FALSE(
            acceptsConvolutionBwd({DataType::FLOAT, type, DataType::FLOAT, DataType::FLOAT}))
            << "w " << type;
        EXPECT_FALSE(
            acceptsConvolutionBwd({DataType::FLOAT, DataType::FLOAT, type, DataType::FLOAT}))
            << "dx " << type;
    }

    const std::array outsideCompute
        = {DataType::INT8, DataType::INT32, DataType::FP8_E4M3, DataType::UNSET};
    for(const auto type : outsideCompute)
    {
        EXPECT_FALSE(
            acceptsConvolutionBwd({DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, type}))
            << "compute " << type;
    }

    // Invalid quantized INT32 combinations
    EXPECT_FALSE(
        acceptsConvolutionBwd({DataType::INT8, DataType::INT8, DataType::UINT8, DataType::INT32}));
    EXPECT_FALSE(
        acceptsConvolutionBwd({DataType::INT8, DataType::INT8, DataType::DOUBLE, DataType::INT32}));
    EXPECT_FALSE(
        acceptsConvolutionBwd({DataType::INT32, DataType::INT8, DataType::INT32, DataType::INT32}));
    EXPECT_FALSE(
        acceptsConvolutionBwd({DataType::INT8, DataType::INT32, DataType::INT32, DataType::INT32}));
}

TEST(TestConvolutionBwdRules, ConvolutionBwdDataTypesReadsEveryRole)
{
    // NOLINTBEGIN(misc-const-correctness) written through const_cast below
    auto builder = createValidConvBwdGraph();
    GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    // NOLINTEND(misc-const-correctness)

    // dy is uid 1, w is 2, dx is 3; each role gets a type of its own.
    ASSERT_TRUE(const_cast<TensorAttributes*>(graph.getTensorMap().at(1))
                    ->mutate_data_type(DataType::HALF));
    ASSERT_TRUE(const_cast<TensorAttributes*>(graph.getTensorMap().at(2))
                    ->mutate_data_type(DataType::BFLOAT16));
    ASSERT_TRUE(const_cast<TensorAttributes*>(graph.getTensorMap().at(3))
                    ->mutate_data_type(DataType::FP8_E4M3));
    ASSERT_TRUE(const_cast<Node&>(graph.getNode(0)).mutate_compute_data_type(DataType::DOUBLE));

    const auto types = convolutionBwdDataTypes(graph.getNode(0), graph.getTensorMap());
    EXPECT_EQ(types.dy, DataType::HALF);
    EXPECT_EQ(types.w, DataType::BFLOAT16);
    EXPECT_EQ(types.dx, DataType::FP8_E4M3);
    EXPECT_EQ(types.compute, DataType::DOUBLE);

    for(const int64_t uid : {int64_t{1}, int64_t{2}, int64_t{3}})
    {
        auto withoutTensor = graph.getTensorMap();
        withoutTensor.erase(uid);
        EXPECT_THROW(convolutionBwdDataTypes(graph.getNode(0), withoutTensor),
                     std::invalid_argument)
            << "uid " << uid;
    }
}

TEST(TestConvolutionBwdRules, ConvolutionBwdDataTypesRejectsAnotherOperation)
{
    const auto builder = createValidConvFwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_THROW(convolutionBwdDataTypes(graph.getNode(0), graph.getTensorMap()),
                 std::invalid_argument);
}
