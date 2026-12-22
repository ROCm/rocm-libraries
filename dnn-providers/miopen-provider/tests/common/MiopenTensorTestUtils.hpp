// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include "MiopenApi.hpp"
#include "MiopenTensor.hpp"

namespace test_common
{

inline void expectTensorDescriptor(const miopen_plugin::MiopenTensor& tensor,
                                   miopenDataType_t expectedDtype,
                                   const std::vector<int>& expectedDims,
                                   const std::vector<int>& expectedStrides)
{
    ASSERT_NE(tensor.tensorDescriptor(), nullptr);

    int rank = 0;
    ASSERT_EQ(miopenGetTensorDescriptorSize(tensor.tensorDescriptor(), &rank), miopenStatusSuccess);
    ASSERT_EQ(static_cast<size_t>(rank), expectedDims.size());

    miopenDataType_t dtype = miopenFloat;
    std::vector<int> dims(static_cast<size_t>(rank), 0);
    std::vector<int> strides(static_cast<size_t>(rank), 0);
    ASSERT_EQ(
        miopenGetTensorDescriptor(tensor.tensorDescriptor(), &dtype, dims.data(), strides.data()),
        miopenStatusSuccess);
    EXPECT_EQ(dtype, expectedDtype);
    EXPECT_EQ(dims, expectedDims);
    EXPECT_EQ(strides, expectedStrides);
}

} // namespace test_common
