// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>

#include <gtest/gtest.h>

#include "ck/host_utility/hip_check_error.hpp"
#include "ck/utility/common_header.hpp"

namespace {

__global__ void store_with_padding(int32_t* out, ck::index_t padded_offset)
{
    auto buffer      = ck::make_dynamic_buffer<ck::AddressSpaceEnum::Global>(out, ck::index_t{2});
    const bool valid = threadIdx.x == 0;
    buffer.Set(valid ? 0 : padded_offset, valid, int32_t{1});
}

TEST(BufferStore, PaddedOffsetCannotWrapIntoOutput)
{
    int32_t* device_out = nullptr;
    std::array<int32_t, 2> output{};
    HIP_CHECK_ERROR(hipMalloc(&device_out, sizeof(output)));
    HIP_CHECK_ERROR(hipMemset(device_out, 0, sizeof(output)));

    // The old 32-bit byte-offset addition wrapped this invalid store onto out[1].
    constexpr ck::index_t padded_offset = (uint32_t{1} << 31) / sizeof(int32_t) + 1;
    store_with_padding<<<1, 2>>>(device_out, padded_offset);
    HIP_CHECK_ERROR(hipGetLastError());
    HIP_CHECK_ERROR(hipMemcpy(output.data(), device_out, sizeof(output), hipMemcpyDeviceToHost));
    HIP_CHECK_ERROR(hipFree(device_out));

    EXPECT_EQ(output[0], 1);
    EXPECT_EQ(output[1], 0);
}

} // namespace
