// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "MiopenApi.hpp"
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>

#include <array>
#include <cstddef>
#include <limits>
#include <vector>

namespace miopen_plugin
{

class MiopenTensor
{
public:
    MiopenTensor(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tensor);

    MiopenTensor(int64_t uid,
                 hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                 const std::vector<int64_t>& inputDims,
                 const std::vector<int64_t>& inputStrides);

    template <size_t Rank>
    MiopenTensor(int64_t uid,
                 hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                 const std::array<size_t, Rank>& dims,
                 const std::array<size_t, Rank>& strides)
        : MiopenTensor(uid, dataType, static_cast<int>(Rank), dims.data(), strides.data())
    {
        static_assert(Rank > 0 && Rank <= static_cast<size_t>(std::numeric_limits<int>::max()));
    }

    MiopenTensor(const MiopenTensor&) = delete;
    MiopenTensor& operator=(const MiopenTensor&) = delete;

    MiopenTensor(MiopenTensor&& other) noexcept;
    MiopenTensor& operator=(MiopenTensor&& other) noexcept;

    ~MiopenTensor();

    int64_t uid() const;

    miopenTensorDescriptor_t tensorDescriptor() const;

private:
    MiopenTensor(int64_t uid,
                 hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                 int rank,
                 const size_t* dims,
                 const size_t* strides);

    int64_t _uid;
    miopenTensorDescriptor_t _descriptor{nullptr};
};

}
