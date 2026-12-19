/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2023 Advanced Micro Devices, Inc.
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
#include <algorithm>
#include <tuple>

#include <gtest/gtest.h>
#include <gtest/gtest_ck_common.hpp>
#include <miopen/miopen.h>
#include <miopen/solver/ck_impl_lib_loader.hpp>

#include "tensor_util.hpp"
#include "get_handle.hpp"

#include "conv3d_test_case.hpp"

namespace conv_bias_act_res_add_fwd {

bool TestIsApplicable()
{
    const auto device = miopen::solver::GetCurrentDeviceName();
    if(GetBaseDeviceName(device) == "gfx1103")
        return miopen::solver::CkImplLibLoader::Get(device).IsLoaded();
    return ::IsDeviceSupportedForCK();
}
template <typename T>
void RunAndVerifyFusedConvBiasResAddActiv(miopen::Handle& handle,
                                          tensor<T>& input,
                                          tensor<T>& weights,
                                          miopen::ConvolutionDescriptor& conv_desc,
                                          miopenConvFwdAlgorithm_t algo,
                                          float alpha1,
                                          float alpha2,
                                          tensor<T>& z,
                                          tensor<T>& bias,
                                          tensor<T>& output,
                                          const miopen::Allocator::ManageDataPtr& in_dev,
                                          const miopen::Allocator::ManageDataPtr& wei_dev,
                                          const miopen::Allocator::ManageDataPtr& z_dev,
                                          const miopen::Allocator::ManageDataPtr& bias_dev,
                                          const miopen::Allocator::ManageDataPtr& out_dev)
{
    miopenActivationDescriptor_t activ_desc = nullptr;
    ASSERT_EQ(miopenCreateActivationDescriptor(&activ_desc), miopenStatusSuccess);
    ASSERT_EQ(miopenSetActivationDescriptor(activ_desc, miopenActivationRELU, 0.0, 0.0, 0.0),
              miopenStatusSuccess);
    const auto status = miopenConvolutionBiasActivationForward(&handle,
                                                               &alpha1,
                                                               &input.desc,
                                                               in_dev.get(),
                                                               &weights.desc,
                                                               wei_dev.get(),
                                                               &conv_desc,
                                                               algo,
                                                               nullptr, // workspace
                                                               0ull,    // workspace size
                                                               &alpha2,
                                                               &z.desc,
                                                               z_dev.get(),
                                                               &bias.desc,
                                                               bias_dev.get(),
                                                               activ_desc,
                                                               &output.desc,
                                                               out_dev.get());
    miopenDestroyActivationDescriptor(activ_desc);
    ASSERT_EQ(status, miopenStatusSuccess);

    output.data = handle.Read<T>(out_dev, output.data.size());

    auto ref_out = ref_conv_fwd(input, weights, output, conv_desc);
    ref_out.par_for_each([&](auto n, auto k, auto... spatial) {
        auto& o = ref_out(n, k, spatial...);
        o *= alpha1;
        o += alpha2 * z(n, k, spatial...) + bias.data[k];
        o = (o > T{0}) ? o : T{0}; // relu
    });

    EXPECT_FALSE(miopen::range_zero(ref_out)) << "Cpu data is all zeros";
    EXPECT_FALSE(miopen::range_zero(output)) << "Gpu data is all zeros";
    EXPECT_TRUE(miopen::range_distance(ref_out) == miopen::range_distance(output));
    EXPECT_FALSE(miopen::find_idx(ref_out, miopen::not_finite) >= 0)
        << "Non finite number found in the CPU data";

    const double threshold = std::numeric_limits<T>::epsilon() * 80;
    const auto error       = miopen::rms_range(ref_out, output);
    EXPECT_TRUE(error < threshold)
        << "Error beyond tolerance Error:" << error << ",  Threshold: " << threshold;
}

template <typename T>
void SetupAndRunFusedConvBiasResAddActiv(miopen::Handle& handle,
                                         miopenTensorLayout_t tensor_layout,
                                         const std::vector<std::size_t>& in_lens,
                                         const std::vector<std::size_t>& wei_lens,
                                         miopen::ConvolutionDescriptor& conv_desc,
                                         miopenConvFwdAlgorithm_t algo,
                                         float alpha1,
                                         float alpha2,
                                         bool plain_first = false)
{
    tensor<T> input{tensor_layout, in_lens};
    tensor<T> weights{tensor_layout, wei_lens};
    auto gen_value = [](auto...) {
        return prng::gen_A_to_B(static_cast<T>(-3.0), static_cast<T>(3.0));
    };
    input.generate(gen_value);
    weights.generate(gen_value);

    const auto output_desc =
        conv_desc.GetForwardOutputTensor(input.desc, weights.desc, miopen_type<T>());
    tensor<T> output{tensor_layout, output_desc.GetLengths()};
    // set output to zero since now beta is enabled in ref gpu kernel
    std::fill(output.begin(), output.end(), 0.0);

    tensor<T> z{tensor_layout, output_desc.GetLengths()};
    z.generate(gen_value);

    std::vector<std::size_t> bias_lens(in_lens.size(), 1);
    bias_lens[1] = wei_lens[0];
    const std::vector<std::size_t> bias_strides(in_lens.size(), 1);
    tensor<T> bias{tensor_layout, bias_lens, bias_strides};
    bias.generate(gen_value);

    auto in_dev   = handle.Write(input.data);
    auto wei_dev  = handle.Write(weights.data);
    auto out_dev  = handle.Write(output.data);
    auto z_dev    = handle.Write(z.data);
    auto bias_dev = handle.Write(bias.data);

    if(plain_first)
    {
        tensor<T> plain_out{tensor_layout, output_desc.GetLengths()};
        auto plain_out_dev  = handle.Write(plain_out.data);
        std::size_t ws_size = 0;
        ASSERT_EQ(miopenConvolutionForwardGetWorkSpaceSize(
                      &handle, &weights.desc, &input.desc, &conv_desc, &plain_out.desc, &ws_size),
                  miopenStatusSuccess);
        auto ws_dev = handle.Create(std::max<std::size_t>(ws_size, 1));
        miopenConvAlgoPerf_t perf{};
        int count = 0;
        ASSERT_EQ(miopenFindConvolutionForwardAlgorithm(&handle,
                                                        &input.desc,
                                                        in_dev.get(),
                                                        &weights.desc,
                                                        wei_dev.get(),
                                                        &conv_desc,
                                                        &plain_out.desc,
                                                        plain_out_dev.get(),
                                                        1,
                                                        &count,
                                                        &perf,
                                                        ws_dev.get(),
                                                        ws_size,
                                                        false),
                  miopenStatusSuccess);
        ASSERT_GT(count, 0);
        const float one = 1.0f, zero = 0.0f;
        ASSERT_EQ(miopenConvolutionForward(&handle,
                                           &one,
                                           &input.desc,
                                           in_dev.get(),
                                           &weights.desc,
                                           wei_dev.get(),
                                           &conv_desc,
                                           perf.fwd_algo,
                                           &zero,
                                           &plain_out.desc,
                                           plain_out_dev.get(),
                                           ws_dev.get(),
                                           ws_size),
                  miopenStatusSuccess);
    }

    RunAndVerifyFusedConvBiasResAddActiv(handle,
                                         input,
                                         weights,
                                         conv_desc,
                                         algo,
                                         alpha1,
                                         alpha2,
                                         z,
                                         bias,
                                         output,
                                         in_dev,
                                         wei_dev,
                                         z_dev,
                                         bias_dev,
                                         out_dev);
}

void Run2dNhwcFusedConvBiasResAddActiv(miopen::Handle& handle,
                                       std::size_t height,
                                       std::size_t width,
                                       float alpha1,
                                       float alpha2,
                                       bool plain_first = false)
{
    miopen::ConvolutionDescriptor conv_desc(
        std::vector<int>{1, 1}, std::vector<int>{1, 1}, std::vector<int>{1, 1});
    SetupAndRunFusedConvBiasResAddActiv<half_float::half>(handle,
                                                          miopenTensorNHWC,
                                                          {1, 16, height, width},
                                                          {16, 16, 3, 3},
                                                          conv_desc,
                                                          miopenConvolutionFwdAlgoImplicitGEMM,
                                                          alpha1,
                                                          alpha2,
                                                          plain_first);
}

std::vector<Conv3DTestCase> ConvTestConfigs()
{ // g   n   c   k   image   filter   pad   stride   dilation
    // clang-format off
    return {{1, 1, 4, 4, {14, 11, 1}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenConvolution},
            {1, 1, 1, 1, {1, 4, 4}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenConvolution},
            {1, 1, 1, 1, {8, 8, 8}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, miopenConvolution},
            {1, 1, 1, 1, {8, 8, 8}, {2, 2, 2}, {0, 0, 0}, {2, 2, 2}, {1, 1, 1}, miopenConvolution},
            {2, 8, 8, 4, {12, 14, 4}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenConvolution},
            {4, 8, 8, 16, {11, 11, 11}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenConvolution},
            {6, 8, 18, 18, {11, 11, 11}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenConvolution},
            {8, 8, 8, 8, {11, 11, 11}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenConvolution},
            {4, 8, 4, 8, {11, 11, 11}, {3, 4, 5}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenConvolution},
            {2, 8, 2, 2, {11, 11, 11}, {4, 4, 4}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenConvolution}};
    // clang-format on
}

template <typename T = float>
struct ConvFwdBiasResAddFixture
    : public ::testing::TestWithParam<
          std::tuple<miopenConvFwdAlgorithm_t, Conv3DTestCase, float, float, miopenTensorLayout_t>>
{
};

struct GPU_ConvFwdBiasResAddActiv_FP16 : ConvFwdBiasResAddFixture<half_float::half>
{
};

} // end namespace conv_bias_act_res_add_fwd
  //

using namespace conv_bias_act_res_add_fwd;

TEST_P(GPU_ConvFwdBiasResAddActiv_FP16, ConvFusedAPI)
{
    if(!TestIsApplicable())
        GTEST_SKIP();

    auto [algo, conv_config, alpha1, alpha2, tensor_layout] = GetParam();
    auto conv_desc                                          = conv_config.GetConv();
    SetupAndRunFusedConvBiasResAddActiv<half_float::half>(get_handle(),
                                                          tensor_layout,
                                                          conv_config.GetInput(),
                                                          conv_config.GetWeights(),
                                                          conv_desc,
                                                          algo,
                                                          alpha1,
                                                          alpha2);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_ConvFwdBiasResAddActiv_FP16,
                         testing::Combine(testing::Values(miopenConvolutionFwdAlgoImplicitGEMM),
                                          testing::ValuesIn(ConvTestConfigs()),
                                          testing::ValuesIn({1.0f, 2.0f}), // alpha1
                                          testing::ValuesIn({1.0f, 2.0f}), // alpha2
                                          testing::Values(miopenTensorNDHWC)));

// 2-D NHWC (ALMIOPEN-3485). The solver drives a 3-D CK op, so 2-D strides have to be widened;
// run once alone and once after a plain convolution, because stale stack contents made the
// broken version fault only in that order. alpha2 != 0 makes z (read with the output strides)
// matter.
struct GPU_ConvFwdBiasResAddActiv2D_FP16
    : public ::testing::TestWithParam<std::tuple<bool, float, float>>
{
};

TEST_P(GPU_ConvFwdBiasResAddActiv2D_FP16, ConvFusedAPIMatchesCpuReference)
{
    if(!TestIsApplicable())
        GTEST_SKIP();

    const bool plain_first = std::get<0>(GetParam());
    const float alpha1     = std::get<1>(GetParam());
    const float alpha2     = std::get<2>(GetParam());
    Run2dNhwcFusedConvBiasResAddActiv(get_handle(), 8, 8, alpha1, alpha2, plain_first);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_ConvFwdBiasResAddActiv2D_FP16,
                         testing::Combine(testing::Bool(),               // plain conv first
                                          testing::Values(1.0f, 2.0f),   // alpha1
                                          testing::Values(0.0f, 1.0f))); // alpha2

struct GPU_ConvFwdBiasResAddActiv2DFastFind_FP16 : public ::testing::TestWithParam<int>
{
};

TEST_P(GPU_ConvFwdBiasResAddActiv2DFastFind_FP16, FastFindModeWithTuningPolicySearchSucceeds)
{
    if(!TestIsApplicable())
        GTEST_SKIP();

    // GetFindModeValue() (projects/miopen/src/find_controls.cpp) caches MIOPEN_FIND_MODE_FUSION
    // in a function-local static const on first call per process, so ScopedEnvironment has no
    // effect after any earlier fusion call in the same binary. This test relies on the default
    // FindMode::Values::Fast (when MIOPEN_FIND_MODE_FUSION is unset at process launch) and uses
    // an uncached 7x7 spatial shape to exercise the FAST find-mode miss path under
    // miopenTuningPolicySearch.

    auto& handle                         = get_handle();
    miopenTuningPolicy_t original_policy = miopenTuningPolicyNone;
    ASSERT_EQ(miopenGetTuningPolicy(&handle, &original_policy), miopenStatusSuccess);
    struct TuningPolicyGuard
    {
        miopen::Handle& h;
        miopenTuningPolicy_t policy;
        ~TuningPolicyGuard() { miopenSetTuningPolicy(&h, policy); }
    } policy_guard{handle, original_policy};
    ASSERT_EQ(miopenSetTuningPolicy(&handle, miopenTuningPolicySearch), miopenStatusSuccess);

    Run2dNhwcFusedConvBiasResAddActiv(handle, 7, 7, 1.0f, 1.0f);
}

INSTANTIATE_TEST_SUITE_P(Standard, GPU_ConvFwdBiasResAddActiv2DFastFind_FP16, testing::Values(0));
