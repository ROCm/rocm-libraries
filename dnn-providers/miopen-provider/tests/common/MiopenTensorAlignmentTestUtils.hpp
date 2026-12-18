// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

namespace test_tensor_alignment_common
{

// True for tensors without a device pointer: virtual, runtime pass-by-value and baked constants.
// The applicability checks skip these when validating byte alignment.
inline bool isAlignmentExempt(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& tensor)
{
    return tensor.virtual_ || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor);
}

// Sets `alignment` on every tensor the builders must check (non-virtual, non-pass-by-value,
// non-constant).
inline flatbuffers::FlatBufferBuilder
    withDeviceTensorAlignment(const flatbuffers::FlatBufferBuilder& source, int64_t alignment)
{
    return hipdnn_test_sdk::utilities::mutateGraph(
        source, [alignment](hipdnn_flatbuffers_sdk::data_objects::GraphT& graph) {
            for(const auto& tensor : graph.tensors)
            {
                if(!isAlignmentExempt(*tensor))
                {
                    tensor->alignment = alignment;
                }
            }
        });
}

// Sets `alignment` on every virtual, pass-by-value and constant tensor and counts them.
inline flatbuffers::FlatBufferBuilder withExemptTensorAlignment(
    const flatbuffers::FlatBufferBuilder& source, int64_t alignment, size_t& exemptCount)
{
    return hipdnn_test_sdk::utilities::mutateGraph(
        source, [alignment, &exemptCount](hipdnn_flatbuffers_sdk::data_objects::GraphT& graph) {
            for(const auto& tensor : graph.tensors)
            {
                if(isAlignmentExempt(*tensor))
                {
                    tensor->alignment = alignment;
                    ++exemptCount;
                }
            }
        });
}

// Adds a ragged tensor that no node references.
inline flatbuffers::FlatBufferBuilder
    withUnreferencedRaggedTensor(const flatbuffers::FlatBufferBuilder& source)
{
    return hipdnn_test_sdk::utilities::mutateGraph(
        source, [](hipdnn_flatbuffers_sdk::data_objects::GraphT& graph) {
            int64_t nextUid = 0;
            for(const auto& tensor : graph.tensors)
            {
                nextUid = std::max(nextUid, tensor->uid + 1);
            }
            auto tensor
                = std::make_unique<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>();
            tensor->uid = nextUid;
            tensor->name = "unreferenced_ragged";
            tensor->data_type = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
            tensor->dims = {1};
            tensor->strides = {1};
            tensor->ragged_offset_tensor_uid = graph.tensors.front()->uid;
            graph.tensors.push_back(std::move(tensor));
        });
}

} // namespace test_tensor_alignment_common
