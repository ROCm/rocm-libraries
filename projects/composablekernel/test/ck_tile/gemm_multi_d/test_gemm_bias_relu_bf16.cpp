// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "ck_tile/host/device_memory.hpp"
#include "example/ck_tile/19_gemm_multi_d/gemm_bias_relu.hpp"

namespace {

using namespace ck_tile;

void check_bias_relu(int m, int n, int k)
{
    HostTensor<bf16_t> x({m, k}), w({n, k}), bias({n}), y({m, n});
    // Place the second product in the last K tile. Even rows accumulate 1 + 2^-9,
    // which rounds to 1 in BF16. Subtracting 1 must leave 2^-9, not zero.
    for(int i = 0; i < m; ++i)
    {
        x(i, 0)     = float_to_bf16(i % 2 ? -1.f : 1.f);
        x(i, k - 1) = float_to_bf16(1.f);
    }
    for(int j = 0; j < n; ++j)
    {
        w(j, 0)     = float_to_bf16(1.f);
        w(j, k - 1) = float_to_bf16(1.f / 512);
        // The next two columns hit opposite halfway cases (tie to even down and up).
        const float b[] = {-1.f, 1.f / 512, 5.f / 512, -2.f, 2.f};
        bias(j)         = float_to_bf16(b[j % 5]);
    }

    DeviceMem dx(x), dw(w), db(bias), dy(y.get_element_space_size_in_bytes());
    gemm_bias_relu::run(dx.GetDeviceBuffer(),
                        dw.GetDeviceBuffer(),
                        db.GetDeviceBuffer(),
                        dy.GetDeviceBuffer(),
                        m,
                        n,
                        k);
    dy.FromDevice(y.data());

    for(int i = 0; i < m; ++i)
        for(int j = 0; j < n; ++j)
        {
            const float dot = (i % 2 ? -1.f : 1.f) + 1.f / 512;
            const auto expected =
                float_to_bf16_rtn_raw(std::max(0.f, dot + bf16_to_float(bias(j))));
            ASSERT_EQ(bit_cast<uint16_t>(y(i, j)), expected) << "row " << i << ", column " << j;
        }
}

TEST(GemmBiasRelu, SingleTile) { check_bias_relu(2, 8, 64); }

TEST(GemmBiasRelu, PartialTiles) { check_bias_relu(131, 264, 136); }

TEST(GemmBiasRelu, RejectNonBroadcastStride)
{
    using Kernel    = gemm_bias_relu::Kernel;
    const auto args = Kernel::MakeKernelArgs(
        {nullptr, nullptr, {nullptr}, nullptr, 1, 128, 128, 256, 256, 256, {128}, 128});
    EXPECT_FALSE(Kernel::IsSupportedArgument(args));
}

} // namespace
