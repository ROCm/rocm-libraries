// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>

namespace hipdnn_test_sdk::utilities
{

/// Whether `dims` and `strides` form a rank-4 `[batch + 1, 1, 1, 1]` tensor with stride 1
/// on axis 0 (the layout required for `cu_seq_len_q` / `cu_seq_len_kv` tensors).
inline bool isCumulativeSeqLenLayout(const std::vector<int64_t>& dims,
                                     const std::vector<int64_t>& strides,
                                     int64_t batch)
{
    return dims.size() == 4 && dims[0] == batch + 1 && dims[1] == 1 && dims[2] == 1 && dims[3] == 1
           && strides.size() == 4 && strides[0] == 1;
}

inline bool isCumulativeSeqLenTensor(const hipdnn_data_sdk::utilities::TensorBase<int32_t>& tensor,
                                     int64_t batch)
{
    return isCumulativeSeqLenLayout(tensor.dims(), tensor.strides(), batch);
}

inline bool
    isCumulativeSeqLenTensor(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor,
                             int64_t batch)
{
    return tensor != nullptr
           && tensor->data_type() == hipdnn_flatbuffers_sdk::data_objects::DataType::INT32
           && !tensor->virtual_() && !hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor)
           && !tensor->ragged_offset_tensor_uid().has_value() && tensor->dims() != nullptr
           && tensor->dims()->size() == 4 && tensor->dims()->Get(0) == batch + 1
           && tensor->dims()->Get(1) == 1 && tensor->dims()->Get(2) == 1
           && tensor->dims()->Get(3) == 1 && tensor->strides() != nullptr
           && tensor->strides()->size() == 4 && tensor->strides()->Get(0) == 1;
}

inline bool
    isCumulativeSeqLenTensor(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& tensor,
                             int64_t batch)
{
    return tensor.data_type == hipdnn_flatbuffers_sdk::data_objects::DataType::INT32
           && !tensor.virtual_ && !hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor)
           && !tensor.ragged_offset_tensor_uid.has_value()
           && isCumulativeSeqLenLayout(tensor.dims, tensor.strides, batch);
}

/// Clamps a single cumulative difference `cuNext - cuCurr` to `[0, maxSeq]` (or `>= 0` when
/// `maxSeq` is unset).
inline int64_t clampCumulativeLength(int64_t cuCurr,
                                     int64_t cuNext,
                                     std::optional<int64_t> maxSeq = std::nullopt)
{
    const int64_t diff = std::max<int64_t>(0, cuNext - cuCurr);
    return maxSeq.has_value() ? std::min(diff, *maxSeq) : diff;
}

/// Converts a contiguous `[batch + 1]` cumulative-length array to `[batch]` per-batch lengths.
template <typename OutT = int64_t, typename InT>
inline std::vector<OutT>
    cumulativeToSeqLens(const InT* cu, int64_t batch, std::optional<int64_t> maxSeq = std::nullopt)
{
    std::vector<OutT> lens(static_cast<size_t>(batch));
    for(int64_t b = 0; b < batch; ++b)
    {
        const auto idx = static_cast<size_t>(b);
        lens[idx] = static_cast<OutT>(clampCumulativeLength(
            static_cast<int64_t>(cu[idx]), static_cast<int64_t>(cu[idx + 1]), maxSeq));
    }
    return lens;
}

/// Converts a `[batch + 1, ...]` INT32 cumulative-length tensor to `[batch]` per-batch lengths.
template <typename OutT = int64_t>
inline std::vector<OutT>
    cumulativeTensorToSeqLens(const hipdnn_data_sdk::utilities::TensorBase<int32_t>& cuTensor,
                              int64_t batch,
                              std::optional<int64_t> maxSeq = std::nullopt)
{
    std::vector<OutT> lens(static_cast<size_t>(batch));
    std::vector<int64_t> idx(cuTensor.dims().size(), 0);
    for(int64_t b = 0; b < batch; ++b)
    {
        idx[0] = b;
        const auto cuCurr = static_cast<int64_t>(cuTensor.getHostValue(idx));
        idx[0] = b + 1;
        const auto cuNext = static_cast<int64_t>(cuTensor.getHostValue(idx));
        lens[static_cast<size_t>(b)]
            = static_cast<OutT>(clampCumulativeLength(cuCurr, cuNext, maxSeq));
    }
    return lens;
}

/// Materializes a `[batch, 1, 1, 1]` INT32 per-batch length tensor from a `[batch + 1, ...]`
/// INT32 cumulative-length tensor, clamping each difference to `[0, maxSeq]` (or `>= 0`).
inline std::shared_ptr<hipdnn_data_sdk::utilities::Tensor<int32_t>>
    materializeCumulativeSeqLenTensor(
        const hipdnn_data_sdk::utilities::TensorBase<int32_t>& cuTensor,
        int64_t batch,
        std::optional<int64_t> maxSeq = std::nullopt)
{
    auto lengths = std::make_shared<hipdnn_data_sdk::utilities::Tensor<int32_t>>(
        std::vector<int64_t>{batch, 1, 1, 1});
    std::vector<int64_t> idx(cuTensor.dims().size(), 0);
    for(int64_t b = 0; b < batch; ++b)
    {
        idx[0] = b;
        const auto cuCurr = static_cast<int64_t>(cuTensor.getHostValue(idx));
        idx[0] = b + 1;
        const auto cuNext = static_cast<int64_t>(cuTensor.getHostValue(idx));
        lengths->setHostValue(static_cast<int32_t>(clampCumulativeLength(cuCurr, cuNext, maxSeq)),
                              {b, 0, 0, 0});
    }
    return lengths;
}

} // namespace hipdnn_test_sdk::utilities
