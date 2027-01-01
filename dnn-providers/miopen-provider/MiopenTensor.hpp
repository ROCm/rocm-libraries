// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "MiopenApi.hpp"
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>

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

    static MiopenTensor createWithLayout(int64_t uid,
                                         hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                                         miopenTensorLayout_t layout,
                                         const std::vector<int64_t>& inputDims);

    MiopenTensor(const MiopenTensor&) = delete;
    MiopenTensor& operator=(const MiopenTensor&) = delete;

    MiopenTensor(MiopenTensor&& other) noexcept;
    MiopenTensor& operator=(MiopenTensor&& other) noexcept;

    ~MiopenTensor();

    int64_t uid() const;

    miopenTensorDescriptor_t tensorDescriptor() const;

private:
    MiopenTensor(int64_t uid, miopenTensorDescriptor_t descriptor);

    int64_t _uid;
    miopenTensorDescriptor_t _descriptor{nullptr};
};

}
