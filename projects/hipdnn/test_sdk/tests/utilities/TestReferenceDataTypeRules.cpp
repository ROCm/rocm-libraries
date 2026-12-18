// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <array>
#include <set>
#include <stdexcept>
#include <tuple>

#include "cpu_graph_executor/ConvolutionGraphUtils.hpp"
#include "cpu_graph_executor/ConvolutionTensorBundles.hpp"
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceDataTypeRules.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::utilities::reference_rules;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_sdk_test_utils;

namespace
{

using TypeTuple = std::tuple<DataType, DataType, DataType, DataType>;

std::set<TypeTuple> acceptedConvolutionFwdTuples()
{
    std::set<TypeTuple> accepted;
    for(const auto x : EnumValuesDataType())
    {
        for(const auto w : EnumValuesDataType())
        {
            for(const auto y : EnumValuesDataType())
            {
                for(const auto compute : EnumValuesDataType())
                {
                    if(acceptsConvolutionFwd({x, w, y, compute}))
                    {
                        accepted.emplace(x, w, y, compute);
                    }
                }
            }
        }
    }
    return accepted;
}

} // namespace

// The set both references accept. A change here changes what the CPU and GPU references grade,
// so it is a contract, not a detail: (1) every combination of FLOAT, DOUBLE, HALF, BFLOAT16 and
// the four fp8 storage types, with FLOAT, DOUBLE, HALF or BFLOAT16 compute; or (2) INT8/UINT8
// inputs, INT32/INT8/FLOAT output, with INT32 compute.
TEST(TestReferenceDataTypeRules, ConvolutionFwdAcceptsExactlyTheReferenceSet)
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
        for(const auto w : floatStorage)
        {
            for(const auto y : floatStorage)
            {
                for(const auto c : floatCompute)
                {
                    expected.emplace(x, w, y, c);
                }
            }
        }
    }

    const std::array intInputs = {DataType::INT8, DataType::UINT8};
    const std::array intOutputs = {DataType::INT32, DataType::INT8, DataType::FLOAT};
    for(const auto x : intInputs)
    {
        for(const auto w : intInputs)
        {
            for(const auto y : intOutputs)
            {
                expected.emplace(x, w, y, DataType::INT32);
            }
        }
    }

    EXPECT_EQ(acceptedConvolutionFwdTuples(), expected);
}

TEST(TestReferenceDataTypeRules, ConvolutionFwdDataTypesReadsEveryRole)
{
    const std::vector<int64_t> xDims = {1, 1, 2, 2};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 2, 2};
    ConvolutionFwdTensorBundle<float> tensorBundle(xDims, wDims, yDims, 1, TensorLayout::NCHW);

    auto graphTuple = buildConvolutionFwdGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);
    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());

    const auto types = convolutionFwdDataTypes(graphWrap.getNode(0), graphWrap.getTensorMap());
    EXPECT_EQ(types.x, DataType::FLOAT);
    EXPECT_EQ(types.w, DataType::FLOAT);
    EXPECT_EQ(types.y, DataType::FLOAT);
    EXPECT_EQ(types.compute, DataType::FLOAT);

    auto withoutW = graphWrap.getTensorMap();
    withoutW.erase(2);
    EXPECT_THROW(convolutionFwdDataTypes(graphWrap.getNode(0), withoutW), std::invalid_argument);
}
