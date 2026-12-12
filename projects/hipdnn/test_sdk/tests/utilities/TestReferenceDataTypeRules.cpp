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
// so it is a contract, not a detail: every combination of FLOAT, HALF, BFLOAT16 and the four
// fp8 storage types, with FLOAT, DOUBLE, HALF or BFLOAT16 compute.
TEST(TestReferenceDataTypeRules, ConvolutionFwdAcceptsExactlyTheReferenceSet)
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
        for(const auto w : storage)
        {
            for(const auto y : storage)
            {
                for(const auto c : compute)
                {
                    expected.emplace(x, w, y, c);
                }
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
