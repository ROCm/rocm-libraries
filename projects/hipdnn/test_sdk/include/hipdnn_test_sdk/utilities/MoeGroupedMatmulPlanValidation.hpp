// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include <hipdnn_flatbuffers_sdk/data_objects/moe_grouped_matmul_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>

namespace hipdnn_test_sdk::utilities
{

namespace moe_validation_detail
{

inline bool
    hasValidRank3TensorLayout(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor)
{
    if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr)
    {
        return false;
    }
    if(tensor->dims()->size() != 3 || tensor->strides()->size() != 3)
    {
        return false;
    }
    for(const int64_t dim : *tensor->dims())
    {
        if(dim <= 0)
        {
            return false;
        }
    }
    for(const int64_t stride : *tensor->strides())
    {
        if(stride < 0)
        {
            return false;
        }
    }
    return true;
}

} // namespace moe_validation_detail

/// Non-throwing layout, shape, and non-pass-by-value checks shared by the CPU and GPU forward
/// MoE grouped matmul plan builders.
inline bool isValidMoeGroupedMatmulForwardLayout(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* token,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* weight,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* firstTokenOffset,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* output,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tokenIndex,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tokenKs,
    hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode mode)
{
    using Mode = hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode;

    if(token == nullptr || weight == nullptr || firstTokenOffset == nullptr || output == nullptr)
    {
        return false;
    }

    if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(token)
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(weight)
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(firstTokenOffset)
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(output))
    {
        return false;
    }

    if(!moe_validation_detail::hasValidRank3TensorLayout(token)
       || !moe_validation_detail::hasValidRank3TensorLayout(weight)
       || !moe_validation_detail::hasValidRank3TensorLayout(firstTokenOffset)
       || !moe_validation_detail::hasValidRank3TensorLayout(output))
    {
        return false;
    }

    if(tokenIndex != nullptr)
    {
        if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tokenIndex)
           || !moe_validation_detail::hasValidRank3TensorLayout(tokenIndex))
        {
            return false;
        }
        if(tokenIndex->dims()->Get(0) != 1 || tokenIndex->dims()->Get(2) != 1)
        {
            return false;
        }
    }

    if(tokenKs != nullptr)
    {
        if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tokenKs)
           || !moe_validation_detail::hasValidRank3TensorLayout(tokenKs))
        {
            return false;
        }
        if(tokenKs->dims()->Get(0) != 1 || tokenKs->dims()->Get(2) != 1)
        {
            return false;
        }
    }

    if(token->dims()->Get(0) != 1 || output->dims()->Get(0) != 1)
    {
        return false;
    }
    if(firstTokenOffset->dims()->Get(1) != 1 || firstTokenOffset->dims()->Get(2) != 1)
    {
        return false;
    }
    if(token->dims()->Get(2) != weight->dims()->Get(1))
    {
        return false;
    }
    if(output->dims()->Get(2) != weight->dims()->Get(2))
    {
        return false;
    }

    const int64_t expertCount = weight->dims()->Get(0);
    if(firstTokenOffset->dims()->Get(0) % expertCount != 0)
    {
        return false;
    }

    const int64_t tokenRows = token->dims()->Get(1);
    const int64_t outputRows = output->dims()->Get(1);

    switch(mode)
    {
    case Mode::NONE:
        return tokenIndex == nullptr && tokenKs == nullptr && outputRows == tokenRows;
    case Mode::GATHER:
        return tokenIndex != nullptr && tokenKs == nullptr
               && outputRows == tokenIndex->dims()->Get(1);
    case Mode::SCATTER:
        return tokenIndex != nullptr && tokenKs != nullptr
               && tokenIndex->dims()->Get(1) == tokenKs->dims()->Get(1)
               && tokenIndex->dims()->Get(1) == tokenRows && outputRows == tokenRows;
    default:
        return false;
    }
}

/// Non-throwing layout, shape, and non-pass-by-value checks shared by the CPU and GPU backward
/// MoE grouped matmul plan builders.
inline bool isValidMoeGroupedMatmulBackwardLayout(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* doutput,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* token,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* firstTokenOffset,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* dweight)
{
    if(doutput == nullptr || token == nullptr || firstTokenOffset == nullptr || dweight == nullptr)
    {
        return false;
    }

    if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(doutput)
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(token)
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(firstTokenOffset)
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(dweight))
    {
        return false;
    }

    if(!moe_validation_detail::hasValidRank3TensorLayout(doutput)
       || !moe_validation_detail::hasValidRank3TensorLayout(token)
       || !moe_validation_detail::hasValidRank3TensorLayout(firstTokenOffset)
       || !moe_validation_detail::hasValidRank3TensorLayout(dweight))
    {
        return false;
    }

    if(doutput->dims()->Get(0) != 1 || token->dims()->Get(0) != 1)
    {
        return false;
    }
    if(firstTokenOffset->dims()->Get(1) != 1 || firstTokenOffset->dims()->Get(2) != 1)
    {
        return false;
    }
    if(firstTokenOffset->dims()->Get(0) != dweight->dims()->Get(0))
    {
        return false;
    }
    if(token->dims()->Get(2) != dweight->dims()->Get(1))
    {
        return false;
    }
    if(doutput->dims()->Get(2) != dweight->dims()->Get(2))
    {
        return false;
    }
    if(doutput->dims()->Get(1) != token->dims()->Get(1))
    {
        return false;
    }

    return true;
}

} // namespace hipdnn_test_sdk::utilities
