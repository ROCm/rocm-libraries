// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <cstdint>

#include <gtest/gtest.h>

#include "ck/ck.hpp"
#include "ck/host_utility/hip_check_error.hpp"
#include "ck/library/utility/device_memory.hpp"
#include "ck/utility/common_header.hpp"
#include "ck/utility/dynamic_buffer.hpp"

namespace {

template <typename T, bool IsMax>
__global__ void update(T* out, ck::index_t size, ck::index_t padded)
{
    auto buffer         = ck::make_dynamic_buffer<ck::AddressSpaceEnum::Global>(out, size);
    const bool valid    = threadIdx.x == 0;
    const ck::index_t i = valid ? 0 : padded;
    if constexpr(IsMax)
    {
        buffer.AtomicMax(i, valid, T{1});
    }
    else
    {
        buffer.AtomicAdd(i, valid, T{1});
    }
}

// A kernel blocks the atomics of padded elements, and the byte offset of a padded element can be
// above 2^31 in a small buffer. If that offset wraps around, the atomic changes a right element.
// One thread updates element 0, the other one is blocked at 2^31 bytes plus one element, which
// wraps to element 1.
template <typename T, bool IsMax>
void check_blocked_atomic()
{
    constexpr ck::index_t padded = (std::uint32_t{1} << 31) / sizeof(T) + 1;

    std::array<T, 2> out{};
    ck::DeviceMem device(sizeof(out));
    device.ToDevice(out.data());
    update<T, IsMax><<<1, 2>>>(static_cast<T*>(device.GetDeviceBuffer()), 2, padded);
    ck::hip_check_error(hipGetLastError());
    device.FromDevice(out.data());

    EXPECT_EQ(out[0], T{1});
    EXPECT_EQ(out[1], T{0});
}

} // namespace

TEST(BufferBlockedAtomic, Add) { check_blocked_atomic<std::int32_t, false>(); }

TEST(BufferBlockedAtomic, Max) { check_blocked_atomic<double, true>(); }
