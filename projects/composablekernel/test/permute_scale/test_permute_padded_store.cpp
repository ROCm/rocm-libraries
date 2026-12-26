// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include "ck/ck.hpp"
#include "ck/library/utility/device_memory.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_elementwise_dynamic_vector_dims_impl.hpp"
#include "ck/tensor_operation/gpu/element/element_wise_operation.hpp"

namespace {

constexpr ck::index_t TileLength = 128;

using Permute = ck::tensor_operation::device::DeviceElementwiseImpl<
    ck::Tuple<float>,
    ck::Tuple<float>,
    ck::tensor_operation::element_wise::PassThrough,
    2,
    256,
    TileLength,
    TileLength,
    8,
    8,
    ck::Sequence<1, 0>,
    ck::Sequence<1>,
    ck::Sequence<1>>;

// The kernel pads a mode of length 3 to a whole tile and blocks the stores of the padded elements.
// With a very long second mode their byte offsets pass 2^31 although the tensor is small, and a
// blocked store that wraps around there overwrites right elements at the start of the tensor.
// Writes n points of 3 numbers as 3 arrays of n numbers and checks every number.
void permute_three_by(ck::index_t n)
{
    constexpr ck::index_t rows = 3;
    const std::size_t size     = static_cast<std::size_t>(rows) * n;

    std::vector<float> in(size), out(size);
    for(std::size_t i = 0; i < size; ++i)
    {
        in[i] = static_cast<float>(i % 65536 + 1); // never 0, the value a blocked store writes
    }

    ck::DeviceMem in_device(size * sizeof(float)), out_device(size * sizeof(float));
    in_device.ToDevice(in.data());
    out_device.SetZero();

    Permute permute;
    auto argument = permute.MakeArgumentPointer({rows, n},
                                                {std::array<ck::index_t, 2>{1, rows}},
                                                {std::array<ck::index_t, 2>{n, 1}},
                                                {in_device.GetDeviceBuffer()},
                                                {out_device.GetDeviceBuffer()},
                                                {});
    ASSERT_TRUE(permute.IsSupportedArgument(argument.get()));
    permute.MakeInvokerPointer()->Run(argument.get(), StreamConfig{nullptr, false});
    out_device.FromDevice(out.data());

    std::size_t wrong = 0, first = size;
    for(std::size_t i = 0; i < size; ++i)
    {
        if(static_cast<int>(out[i]) != static_cast<int>(in[i % n * rows + i / n]))
        {
            first = std::min(first, i);
            ++wrong;
        }
    }
    EXPECT_EQ(wrong, 0) << "the first wrong element is " << first;
}

constexpr ck::index_t LastWithoutWrap = (ck::index_t{1} << 29) / TileLength; // 2^31 bytes of float

} // namespace

TEST(PermutePaddedStore, PaddedOffsetsUpTo2GiB) { permute_three_by(LastWithoutWrap); }

TEST(PermutePaddedStore, PaddedOffsetsAbove2GiB) { permute_three_by(LastWithoutWrap + 1); }
