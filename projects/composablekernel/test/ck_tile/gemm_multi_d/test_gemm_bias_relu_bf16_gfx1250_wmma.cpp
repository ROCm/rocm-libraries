// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "ck_tile/host/device_memory.hpp"
#include "example/ck_tile/19_gemm_multi_d/gemm_bias_relu_gfx1250.hpp"

namespace {

using namespace ck_tile;
using Kernel = gemm_bias_relu::BiasReluKernel<gemm_bias_relu::Gfx1250>;

class GemmBiasReluGfx1250 : public ::testing::Test
{
    protected:
    void SetUp() override
    {
        if(!gemm_bias_relu::BiasReluPolicy<gemm_bias_relu::Gfx1250>::IsSupportedDevice())
            GTEST_SKIP() << "This executable targets gfx1250";
    }

    void Check(int m, int n, int k)
    {
        constexpr int guard = 128;
        HostTensor<bf16_t> x({m, k}), w({n, k}), bias({n}), y({m * n + guard});
        // Row 0 accumulates 1 + 2^-9. The first three biases exercise cancellation and
        // both ties-to-even directions. Other rows use every K position, including the tail.
        for(int i = 0; i < m; ++i)
            for(int p = 0; p < k; ++p)
                x(i, p) = float_to_bf16(i == 0 ? float(p == 0 || p == k - 1)
                                               : float((i + 3 * p) % 7 - 3));
        for(int j = 0; j < n; ++j)
        {
            for(int p = 1; p < k - 1; ++p)
                w(j, p) = float_to_bf16((3 * j + p) % 11 - 5);
            w(j, 0)             = float_to_bf16(1.f);
            w(j, k - 1)         = float_to_bf16(1.f / 512);
            constexpr float b[] = {-1.f, 1.f / 512, 5.f / 512, -2.f, 2.f};
            bias(j)             = float_to_bf16(b[j % 5]);
        }

        std::fill(y.begin(), y.end(), float_to_bf16(-7.f));
        DeviceMem dx(x), dw(w), db(bias), dy(y);
        gemm_bias_relu::run<Kernel>(dx.GetDeviceBuffer(),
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
                // These small dyadic inputs have an exact FP32 dot product in any order.
                float dot = 0;
                for(int p = 0; p < k; ++p)
                    dot += bf16_to_float(x(i, p)) * bf16_to_float(w(j, p));
                const auto expected =
                    float_to_bf16_rtn_raw(std::max(0.f, dot + bf16_to_float(bias(j))));
                ASSERT_EQ(bit_cast<uint16_t>(y(i * n + j)), expected)
                    << "row " << i << ", column " << j;
            }
        for(int t = 0; t < guard; ++t)
            ASSERT_EQ(bf16_to_float(y(m * n + t)), -7.f) << "store past Y at offset " << t;
    }
};

TEST_F(GemmBiasReluGfx1250, ShortK) { Check(1, 8, 8); }
TEST_F(GemmBiasReluGfx1250, FullTiles) { Check(128, 256, 256); }
TEST_F(GemmBiasReluGfx1250, PartialTilesAndSlotReuse) { Check(131, 264, 136); }
// 10 x 2 tiles: one full 9-row group of the spatially local partitioner plus its remainder.
TEST_F(GemmBiasReluGfx1250, PartitionerRowGroups) { Check(1160, 136, 64); }

TEST_F(GemmBiasReluGfx1250, RejectInvalidArguments)
{
    auto args = gemm_bias_relu::make_args<Kernel>(128, 128, 256);
    ASSERT_TRUE(gemm_bias_relu::is_supported<Kernel>(args));
    args.stride_Ds[0] = 128;
    EXPECT_FALSE(gemm_bias_relu::is_supported<Kernel>(args));
    args.stride_Ds[0] = 0;
    args.k_batch      = 2;
    EXPECT_FALSE(gemm_bias_relu::is_supported<Kernel>(args));

    const auto supported = [](int m, int n, int k) {
        return gemm_bias_relu::is_supported<Kernel>(gemm_bias_relu::make_args<Kernel>(m, n, k));
    };
    EXPECT_FALSE(supported(0, 128, 256));
    EXPECT_FALSE(supported(128, 129, 256));
    EXPECT_FALSE(supported(128, 128, 255));
    // Each buffer in turn reaches the 2 GiB limit. No large allocations are needed.
    EXPECT_FALSE(supported(32768, 8, 32768));
    EXPECT_FALSE(supported(8, 32768, 32768));
    EXPECT_FALSE(supported(32768, 32768, 8));
}

} // namespace
