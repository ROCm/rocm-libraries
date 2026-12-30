// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "HipdnnMiopenSettings.hpp"
#include "MiopenApi.hpp"

namespace test_conv_common
{

/// Checks that a convolution plan built with benchmarking leaves its descriptor in Normal find
/// mode, as PyTorch's cudnn.benchmark=True does: MIOpen then neither returns an installed
/// find-db entry unmeasured nor skips non-dynamic solvers. A plan built without benchmarking
/// keeps MIOpen's default. Skips when that default is already Normal (MIOPEN_FIND_MODE=NORMAL),
/// where the two cases cannot be told apart.
template <typename Params, typename Plan, typename Attributes>
void expectBenchmarkingSelectsNormalFindMode(
    const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& graph,
    const Attributes& attributes)
{
    for(const bool benchmarking : {false, true})
    {
        SCOPED_TRACE(benchmarking ? "benchmarking" : "default");
        Params params(attributes, graph.getTensorMap());
        auto* convDescriptor = params.conv().convDescriptor();
        miopenConvolutionFindMode_t defaultMode{};
        ASSERT_EQ(miopenGetConvolutionFindMode(convDescriptor, &defaultMode), miopenStatusSuccess);
        if(defaultMode == miopenConvolutionFindModeNormal)
        {
            GTEST_SKIP() << "MIOpen's default find mode is already Normal (MIOPEN_FIND_MODE)";
        }

        HipdnnMiopenSettings settings;
        settings.setBenchmarkingEnabled(benchmarking);
        const Plan plan(handle, std::move(params), settings);

        miopenConvolutionFindMode_t mode{};
        ASSERT_EQ(miopenGetConvolutionFindMode(convDescriptor, &mode), miopenStatusSuccess);
        EXPECT_EQ(mode, benchmarking ? miopenConvolutionFindModeNormal : defaultMode);
    }
}

/// Verifies that calling Plan::execute() does not mutate the workspace size reported by
/// Plan::getWorkspaceSize().
template <typename Params, typename Plan, typename Attributes>
void expectWorkspaceSizeUnchangedAfterExecute(
    const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& graph,
    const Attributes& attributes)
{
    Params params(attributes, graph.getTensorMap());

    const size_t configuredSize = 1024 * 1024 + 13;
    HipdnnMiopenSettings settings;
    settings.setWorkspaceSizeLimit(configuredSize);

    const Plan plan(handle, std::move(params), settings);
    ASSERT_EQ(plan.getWorkspaceSize(handle), configuredSize);

    const hipdnn_data_sdk::utilities::Workspace workspace(configuredSize);
    std::vector<hipdnnPluginDeviceBuffer_t> deviceBuffers;
    std::vector<std::unique_ptr<hipdnn_data_sdk::utilities::ITensor>> tensors;
    for(const auto& [uid, tensorAttrPtr] : graph.getTensorMap())
    {
        if(!tensorAttrPtr->virtual_())
        {
            const auto dims = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                tensorAttrPtr->dims());
            const auto strides
                = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                    tensorAttrPtr->strides());
            auto tensor
                = hipdnn_test_sdk::detail::createTensor(tensorAttrPtr->data_type(), dims, strides);
            deviceBuffers.push_back({tensorAttrPtr->uid(), tensor->rawDeviceData()});
            tensors.push_back(std::move(tensor));
        }
    }

    ASSERT_NO_THROW(plan.execute(handle,
                                 deviceBuffers.data(),
                                 static_cast<uint32_t>(deviceBuffers.size()),
                                 workspace.get()));
    EXPECT_EQ(plan.getWorkspaceSize(handle), configuredSize);
}

} // namespace test_conv_common
