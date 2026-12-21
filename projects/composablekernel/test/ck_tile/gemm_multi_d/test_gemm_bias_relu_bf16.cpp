// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "ck_tile/host/device_memory.hpp"
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/fill.hpp"
#include "example/ck_tile/19_gemm_multi_d/gemm_bias_relu.hpp"

namespace {

using namespace ck_tile;

// CMake builds this test only for gfx942 and gfx950, so other devices have no code object.
bool is_raw_w_device()
{
    const auto arch = get_device_name();
    return arch == "gfx942" || arch == "gfx950";
}

void check_bias_relu(int m, int n, int k)
{
    if(!is_raw_w_device())
        GTEST_SKIP() << "Raw W requires gfx942 or gfx950";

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

// check_bias_relu gives every column the same dot product and leaves interior K tiles zero.
// Random integers also catch row, column and K-tile indexing errors; the FP32 sums stay exact.
TEST(GemmBiasRelu, RandomIntegers)
{
    if(!is_raw_w_device())
        GTEST_SKIP() << "Raw W requires gfx942 or gfx950";

    constexpr int m = 131, n = 264, k = 136;
    HostTensor<bf16_t> x({m, k}), w({k, n}, {1, k}), bias({n}), y({m, n});
    FillUniformDistributionIntegerValue<bf16_t>{-5, 5, 123}(x);
    FillUniformDistributionIntegerValue<bf16_t>{-5, 5, 456}(w);
    for(int j = 0; j < n; ++j)
        bias(j) = float_to_bf16((j % 31 - 15) * 0.25f);

    DeviceMem dx(x), dw(w), db(bias), dy(y.get_element_space_size_in_bytes());
    gemm_bias_relu::run(dx.GetDeviceBuffer(),
                        dw.GetDeviceBuffer(),
                        db.GetDeviceBuffer(),
                        dy.GetDeviceBuffer(),
                        m,
                        n,
                        k);
    dy.FromDevice(y.data());
    EXPECT_TRUE(gemm_bias_relu::verify(x, w, bias, y));
}

TEST(GemmBiasRelu, PackedLayoutReuseAndRounding)
{
    if(!is_gfx95_supported())
        GTEST_SKIP() << "Packed W requires gfx950";

    constexpr int m = 128, n = 256, k = 256;
    HostTensor<bf16_t> x({m, k}), w({k, n}, {1, k}), bias({n}), y({m, n});
    for(int j = 0; j < n; ++j)
    {
        for(int p = 0; p < k; ++p)
            w(p, j) = float_to_bf16(((7 * j + p) % 29 - 14) / 16.f);
        w(0, j)     = float_to_bf16(1.f);
        w(k - 1, j) = float_to_bf16(1.f / 512);
        // Cancellation and both directions of a BF16 rounding tie.
        const float b[] = {-1.f, 1.f / 512, 5.f / 512};
        bias(j)         = float_to_bf16(b[j % 3]);
    }

    const auto packed = shuffle_b_v0<gemm_bias_relu::WeightLayout>(w);
    for(int j = 0; j < n; ++j)
        for(int p = 0; p < k; ++p)
        {
            const int offset = (((j / 16) * (k / 8) + p / 8) * 16 + j % 16) * 8 + p % 8;
            ASSERT_EQ(bit_cast<uint16_t>(packed.data()[offset]), bit_cast<uint16_t>(w(p, j)));
        }

    DeviceMem dx(x.get_element_space_size_in_bytes()), dw(packed), db(bias),
        dy(y.get_element_space_size_in_bytes());
    // Reuse the same packed device buffer for two inputs covering all K positions.
    for(int base : {0, m})
    {
        std::fill(x.begin(), x.end(), float_to_bf16(0.f));
        for(int i = 0; i < m; ++i)
            x(i, base + i) = float_to_bf16(1.f);
        if(base == 0)
            x(0, k - 1) = float_to_bf16(1.f);
        dx.ToDevice(x.data());
        gemm_bias_relu::run<gemm_bias_relu::PackedKernel>(dx.GetDeviceBuffer(),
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
                const float dot = bf16_to_float(w(base + i, j)) + (base + i == 0 ? 1.f / 512 : 0.f);
                const auto expected =
                    float_to_bf16_rtn_raw(std::max(0.f, dot + bf16_to_float(bias(j))));
                ASSERT_EQ(bit_cast<uint16_t>(y(i, j)), expected)
                    << "base " << base << ", row " << i << ", column " << j;
            }
    }
}

TEST(GemmBiasRelu, RejectUnsupportedPackedShapes)
{
    const auto reject = [](int m, int n, int k) {
        EXPECT_THROW(gemm_bias_relu::run<gemm_bias_relu::PackedKernel>(
                         nullptr, nullptr, nullptr, nullptr, m, n, k),
                     std::invalid_argument);
    };
    reject(65, 128, 256);
    reject(64, 136, 256);
    reject(64, 128, 264);
    reject(64, 32768, 32768); // W reaches the 2 GiB buffer limit.
}

TEST(GemmBiasRelu, RejectNonBroadcastStride)
{
    using Kernel    = gemm_bias_relu::Kernel;
    const auto args = Kernel::MakeKernelArgs(
        {nullptr, nullptr, {nullptr}, nullptr, 1, 128, 128, 256, 256, 256, {128}, 128});
    EXPECT_FALSE(Kernel::IsSupportedArgument(args));

    // The same arguments with stride 0 pass, so the stride alone causes the rejection. The
    // remaining checks query the device, so run this part only where the kernel is built.
    if(!is_raw_w_device())
        GTEST_SKIP() << "Raw W requires gfx942 or gfx950";
    EXPECT_TRUE(Kernel::IsSupportedArgument(gemm_bias_relu::make_args<Kernel>(128, 128, 256)));
}

} // namespace
