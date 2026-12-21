/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2019 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include <gtest/gtest.h>
#include <miopen/env.hpp>
#include <miopen/pooling.hpp>
#include "get_handle.hpp"
#include "gtest_common.hpp"
#include "pooling3d.hpp"

MIOPEN_DECLARE_ENV_VAR_STR(MIOPEN_TEST_FLAGS_ARGS)

namespace env = miopen::env;

namespace pooling3d_ndhwc {

class GPU_Pooling3d_NDHWC_FP32 : public testing::TestWithParam<std::vector<std::string>>
{
    MIOPEN_DECLARE_GTEST_USES_TEST_DRIVE();
};

class GPU_Pooling3d_NDHWC_FP16 : public testing::TestWithParam<std::vector<std::string>>
{
    MIOPEN_DECLARE_GTEST_USES_TEST_DRIVE();
};

class GPU_Pooling3d_NDHWC_BFP16 : public testing::TestWithParam<std::vector<std::string>>
{
    MIOPEN_DECLARE_GTEST_USES_TEST_DRIVE();
};

void GetArgs(const std::string& param, std::vector<std::string>& tokens)
{
    std::stringstream ss(param);
    std::istream_iterator<std::string> begin(ss);
    std::istream_iterator<std::string> end;
    while(begin != end)
        tokens.push_back(*begin++);
}

void Run3dDriver(miopenDataType_t prec)
{

    std::vector<std::string> params;
    switch(prec)
    {
    case miopenFloat: params = GPU_Pooling3d_NDHWC_FP32::GetParam(); break;
    case miopenHalf: params = GPU_Pooling3d_NDHWC_FP16::GetParam(); break;
    case miopenBFloat16: params = GPU_Pooling3d_NDHWC_BFP16::GetParam(); break;
    case miopenInt8:
    case miopenFloat8_fnuz:
    case miopenBFloat8_fnuz:
    case miopenInt32:
    case miopenInt64:
    case miopenDouble:
        FAIL() << "miopenInt8, miopenInt32, miopenDouble, miopenFloat8_fnuz, "
                  "miopenBFloat8_fnuz "
                  "data type not supported by "
                  "pooling3d_ndhwc test";
    }

    for(const auto& test_value : params)
    {
        std::vector<std::string> tokens;
        GetArgs(test_value, tokens);
        std::vector<const char*> ptrs;

        std::transform(tokens.begin(), tokens.end(), std::back_inserter(ptrs), [](const auto& str) {
            return str.data();
        });

        testing::internal::CaptureStderr();
        test_drive<pooling3d_driver>(ptrs.size(), ptrs.data());
        auto capture = testing::internal::GetCapturedStderr();
        std::cerr << capture;
    }
};

bool IsTestSupportedForDevice() { return true; }

std::vector<std::string> GetTestCases(const std::string& precision)
{
    const auto& flag_arg = env::value(MIOPEN_TEST_FLAGS_ARGS);

    return std::vector<std::string>{
        // clang-format off
        // Forward pooling with NDHWC layout (universal transpose - 3D)
        {"test_pooling3d " + precision + " --all --in_layout NDHWC --out_layout NDHWC " + flag_arg},
        // Backward pooling with NDHWC layout (universal transpose - 3D)
        {"test_pooling3d " + precision + " --forw 0 --in_layout NDHWC --out_layout NDHWC " + flag_arg}
        // clang-format on
    };
}

} // namespace pooling3d_ndhwc
using namespace pooling3d_ndhwc;

TEST_P(GPU_Pooling3d_NDHWC_FP32, FloatTest_pooling3d_ndhwc)
{
    if(IsTestSupportedForDevice())
    {
        Run3dDriver(miopenFloat);
    }
    else
    {
        GTEST_SKIP();
    }
};

TEST_P(GPU_Pooling3d_NDHWC_FP16, HalfTest_pooling3d_ndhwc)
{
    if(IsTestSupportedForDevice())
    {
        Run3dDriver(miopenHalf);
    }
    else
    {
        GTEST_SKIP();
    }
};

TEST_P(GPU_Pooling3d_NDHWC_BFP16, BFloat16Test_pooling3d_ndhwc)
{
    if(IsTestSupportedForDevice())
    {
        Run3dDriver(miopenBFloat16);
    }
    else
    {
        GTEST_SKIP();
    }
};

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         GPU_Pooling3d_NDHWC_FP32,
                         testing::Values(GetTestCases("--float")));

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         GPU_Pooling3d_NDHWC_FP16,
                         testing::Values(GetTestCases("--half")));

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         GPU_Pooling3d_NDHWC_BFP16,
                         testing::Values(GetTestCases("--bfloat16")));

using GPU_Pooling3d_NDHWC_AverageBackward_FP32 = testing::TestWithParam<bool>;

TEST_P(GPU_Pooling3d_NDHWC_AverageBackward_FP32, TransposedSolver)
{
    constexpr int n = 2, c = 3, d = 3, h = 4, w = 5;
    constexpr int od = d - 1, oh = h - 1, ow = w - 1;
    const bool padded       = GetParam();
    const std::size_t row   = w * c + (padded ? 5 : 0);
    const std::size_t plane = h * row + (padded ? 7 : 0);
    const std::size_t batch = d * plane + (padded ? 11 : 0);
    const std::vector<std::size_t> x_lengths{n, c, d, h, w};
    const std::vector<std::size_t> x_strides{batch, 1, plane, row, c};
    const miopen::TensorDescriptor dx_desc{miopenFloat, miopenTensorNDHWC, x_lengths, x_strides};
    const miopen::TensorDescriptor dy_desc{miopenFloat, miopenTensorNDHWC, {n, c, od, oh, ow}};
    ASSERT_EQ(dx_desc.IsPacked(), !padded);
    ASSERT_TRUE(dy_desc.IsPacked());

    const miopen::PoolingDescriptor pool{
        miopenPoolingAverage, miopenPaddingDefault, {2, 2, 2}, {1, 1, 1}, {0, 0, 0}};

    constexpr float sentinel    = -4096.0f;
    constexpr std::size_t guard = 32;
    const auto dx_offset        = [&](int b, int z, int y, int x, int ch) {
        return guard + b * batch + z * plane + y * row + x * c + ch;
    };
    std::vector<float> dy(n * od * oh * ow * c);
    std::vector<float> initial_dx(guard + dx_desc.GetElementSpace() + guard, sentinel);
    auto expected = initial_dx;
    for(int b = 0; b < n; ++b)
        for(int z = 0; z < d; ++z)
            for(int y = 0; y < h; ++y)
                for(int x = 0; x < w; ++x)
                    for(int ch = 0; ch < c; ++ch)
                        expected[dx_offset(b, z, y, x, ch)] = 0;

    // Scatter each packed output gradient over its valid 2x2x2 input window. Multiples
    // of 1/8 make the reference and all sums exactly representable in FP32.
    std::size_t i = 0;
    for(int b = 0; b < n; ++b)
        for(int z = 0; z < od; ++z)
            for(int y = 0; y < oh; ++y)
                for(int x = 0; x < ow; ++x)
                    for(int ch = 0; ch < c; ++ch, ++i)
                    {
                        dy[i] = static_cast<float>(1 + (i * 17) % 53);
                        for(int kz = 0; kz < 2; ++kz)
                            for(int ky = 0; ky < 2; ++ky)
                                for(int kx = 0; kx < 2; ++kx)
                                    expected[dx_offset(b, z + kz, y + ky, x + kx, ch)] +=
                                        dy[i] / 8.0f;
                    }

    // Rank-five NDHWC excludes the native backward solvers, leaving TransposedPoolingBwdNd.
    miopen::Handle handle;
    const auto dy_dev     = handle.Write(dy);
    const auto dx_dev     = handle.Write(initial_dx);
    const auto workspace  = handle.Create(pool.GetWorkSpaceSize(dy_desc));
    constexpr float alpha = 1, beta = 0;
    ASSERT_EQ(pool.Backward(handle,
                            &alpha,
                            dy_desc,
                            nullptr,
                            dy_desc,
                            dy_dev.get(),
                            dx_desc,
                            nullptr,
                            &beta,
                            dx_desc,
                            static_cast<float*>(dx_dev.get()) + guard,
                            workspace.get()),
              miopenStatusSuccess);

    const auto actual = handle.Read<float>(dx_dev, initial_dx.size());
    for(std::size_t offset = 0; offset < expected.size(); ++offset)
        ASSERT_EQ(actual[offset], expected[offset])
            << (expected[offset] == sentinel ? "padding/guard" : "logical dx") << " at offset "
            << offset;
}

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_Pooling3d_NDHWC_AverageBackward_FP32,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "PaddedDx" : "PackedDx";
                         });
