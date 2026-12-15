// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <miopen/miopen.h>

#include "MiopenTensor.hpp"
#include "engines/plans/MiopenUnaryActivationPlan.hpp"

using namespace miopen_plugin;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;

using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

namespace
{

constexpr std::array<PointwiseMode, 5> SUPPORTED_MODES = {PointwiseMode::RELU_FWD,
                                                          PointwiseMode::SIGMOID_FWD,
                                                          PointwiseMode::TANH_FWD,
                                                          PointwiseMode::ABS,
                                                          PointwiseMode::IDENTITY};

void expectDescriptorFlat4d(const MiopenTensor& tensor,
                            int64_t expectedUid,
                            miopenDataType_t expectedDataType,
                            int expectedCount)
{
    int numDims = 0;
    ASSERT_EQ(miopenGetTensorDescriptorSize(tensor.tensorDescriptor(), &numDims),
              miopenStatusSuccess);
    ASSERT_EQ(numDims, 4);

    miopenDataType_t dataType = miopenFloat;
    std::vector<int> dims(static_cast<size_t>(numDims));
    std::vector<int> strides(static_cast<size_t>(numDims));
    ASSERT_EQ(miopenGetTensorDescriptor(
                  tensor.tensorDescriptor(), &dataType, dims.data(), strides.data()),
              miopenStatusSuccess);

    EXPECT_EQ(tensor.uid(), expectedUid);
    EXPECT_EQ(dataType, expectedDataType);
    EXPECT_EQ(dims, (std::vector<int>{1, 1, 1, expectedCount}));
    EXPECT_EQ(strides, (std::vector<int>{expectedCount, expectedCount, expectedCount, 1}));
}

} // namespace

TEST(TestMiopenUnaryActivationPlan, FlattensRank1TensorDescriptors)
{
    for(const auto mode : SUPPORTED_MODES)
    {
        const auto builder = createPointwiseGraph(PointwiseGraphSpec::unary(
            mode, {16}, std::vector<int64_t>{1}, {16}, std::vector<int64_t>{1}));
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        const auto* attrs = graph.getNode(0).attributes_as_PointwiseAttributes();
        ASSERT_NE(attrs, nullptr);

        const MiopenUnaryActivationPlan plan(*attrs, graph.getTensorMap());

        ASSERT_NO_FATAL_FAILURE(
            expectDescriptorFlat4d(plan.input(), attrs->in_0_tensor_uid(), miopenFloat, 16));
        ASSERT_NO_FATAL_FAILURE(
            expectDescriptorFlat4d(plan.output(), attrs->out_0_tensor_uid(), miopenFloat, 16));
    }
}

TEST(TestMiopenUnaryActivationPlan, FlattensNhwcTensorDescriptors)
{
    for(const auto mode : SUPPORTED_MODES)
    {
        const auto builder
            = createPointwiseGraph(PointwiseGraphSpec::unary(mode,
                                                             {2, 3, 4, 5},
                                                             std::vector<int64_t>{60, 1, 15, 3},
                                                             {2, 3, 4, 5},
                                                             std::vector<int64_t>{60, 1, 15, 3}));
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        const auto* attrs = graph.getNode(0).attributes_as_PointwiseAttributes();
        ASSERT_NE(attrs, nullptr);

        const MiopenUnaryActivationPlan plan(*attrs, graph.getTensorMap());

        ASSERT_NO_FATAL_FAILURE(
            expectDescriptorFlat4d(plan.input(), attrs->in_0_tensor_uid(), miopenFloat, 120));
        ASSERT_NO_FATAL_FAILURE(
            expectDescriptorFlat4d(plan.output(), attrs->out_0_tensor_uid(), miopenFloat, 120));
    }
}
