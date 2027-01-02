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

#include "bn.hpp"
/* typename XDataType,
   typename DxDataType,
   typename DyDataType,
   typename ScaleDataType,
   typename DscaleDbiasDataType,
   typename MeanVarDataType,
   typename AccDataType> */

struct GPU_BNBWDSmall_FP32 : BNBwdTest<half_float::half,
                                       float,
                                       float,
                                       float,
                                       half_float::half,
                                       float,
                                       double,
                                       BN2DTestCase>
{
};

struct GPU_BNOCLBWDLarge2D_FP16 : BNBwdTest<half_float::half,
                                            half_float::half,
                                            half_float::half,
                                            float,
                                            float,
                                            float,
                                            double,
                                            BN2DTestCase>
{
};

struct GPU_BNOCLBWDLarge3D_FP16 : BNBwdTest<half_float::half,
                                            half_float::half,
                                            half_float::half,
                                            float,
                                            float,
                                            float,
                                            double,
                                            BN3DTestCase>
{
};

struct GPU_BNCKBWDLarge2D_BFP16
    : BNBwdTest<bfloat16, float, float, float, bfloat16, float, double, BN2DTestCase>
{
};

struct GPU_BNOCLBWDLarge2D_BFP16
    : BNBwdTest<bfloat16, bfloat16, bfloat16, float, float, float, double, BN2DTestCase>
{
};

struct GPU_BNOCLBWDLarge3D_BFP16
    : BNBwdTest<bfloat16, bfloat16, bfloat16, float, float, float, double, BN3DTestCase>
{
};

struct GPU_BNBWDSmall2D_FP32
    : BNBwdTest<float, float, float, float, float, float, double, BN2DTestCase>
{
};

struct GPU_BNBWDLarge2D_FP32
    : BNBwdTest<float, float, float, float, float, float, double, BN2DTestCase>
{
};

struct GPU_BNBWDLarge3D_FP32
    : BNBwdTest<float, float, float, float, float, float, double, BN3DTestCase>
{
};

struct GPU_BNBWDSmall2D_FP64
    : BNBwdTest<double, double, double, double, double, double, double, BN2DTestCase>
{
};

struct GPU_BNBWDLarge2D_FP64
    : BNBwdTest<double, double, double, double, double, double, double, BN2DTestCase>
{
};

// fp16
TEST_P(GPU_BNBWDSmall_FP32, DISABLED_BnV2LargeBWDCK2D_fp16) {}
TEST_P(GPU_BNOCLBWDLarge2D_FP16, BnV2LargeBWDOCL2D_fp16) {}
TEST_P(GPU_BNOCLBWDLarge3D_FP16, BnV2LargeBWDOCL3D_fp16) {}

// bfp16
TEST_P(GPU_BNCKBWDLarge2D_BFP16, DISABLED_BnV2LargeBWDCKbfp16_2D) {}
TEST_P(GPU_BNOCLBWDLarge2D_BFP16, BnV2LargeBWDOCLbfp16_2D) {}
TEST_P(GPU_BNOCLBWDLarge3D_BFP16, BnV2LargeBWDOCLbfp16_3D) {}

// fp32 (float)
TEST_P(GPU_BNBWDSmall2D_FP32, BnV1SmallBWDCKfp32_2D) {}
TEST_P(GPU_BNBWDLarge2D_FP32, BnV2LargeBWDCKfp32_2D) {}
TEST_P(GPU_BNBWDLarge3D_FP32, BnV2LargeBWDCKfp32_3D) {}

// fp64
TEST_P(GPU_BNBWDSmall2D_FP64, DISABLED_BnV1SmallBWDCKfp64_2D) {}
TEST_P(GPU_BNBWDLarge2D_FP64, DISABLED_BnV2LargeBWDCKfp64_2D) {}

// fp16
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_BNBWDSmall_FP32,
                         testing::Combine(testing::ValuesIn(Network2DSmall<BN2DTestCase>()),
                                          testing::ValuesIn({miopenTensorNCHW, miopenTensorNHWC}),
                                          testing::ValuesIn({miopenBNSpatial,
                                                             miopenBNPerActivation}),
                                          testing::ValuesIn({testBNAPIV2}),
                                          testing::ValuesIn({miopenActivationPASTHRU})),
                         TestNameGenerator<BN2DTestCase>());

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         GPU_BNOCLBWDLarge2D_FP16,
                         testing::Combine(testing::ValuesIn(Network2DLarge<BN2DTestCase>()),
                                          testing::ValuesIn({miopenTensorNCHW, miopenTensorNHWC}),
                                          testing::ValuesIn({miopenBNSpatial,
                                                             miopenBNPerActivation}),
                                          testing::ValuesIn({testBNAPIV2}),
                                          testing::ValuesIn({miopenActivationPASTHRU})),
                         TestNameGenerator<BN2DTestCase>());

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         GPU_BNOCLBWDLarge3D_FP16,
                         testing::Combine(testing::ValuesIn(Network3DBN<BN3DTestCase>()),
                                          testing::ValuesIn({miopenTensorNCDHW, miopenTensorNDHWC}),
                                          testing::ValuesIn({miopenBNSpatial,
                                                             miopenBNPerActivation}),
                                          testing::ValuesIn({testBNAPIV2}),
                                          testing::ValuesIn({miopenActivationPASTHRU})),
                         TestNameGenerator<BN3DTestCase>());

// bfp16
INSTANTIATE_TEST_SUITE_P(Full,
                         GPU_BNCKBWDLarge2D_BFP16,
                         testing::Combine(testing::ValuesIn(Network2DLarge<BN2DTestCase>()),
                                          testing::ValuesIn({miopenTensorNCHW, miopenTensorNHWC}),
                                          testing::ValuesIn({miopenBNSpatial,
                                                             miopenBNPerActivation}),
                                          testing::ValuesIn({testBNAPIV2}),
                                          testing::ValuesIn({miopenActivationPASTHRU})),
                         TestNameGenerator<BN2DTestCase>());

INSTANTIATE_TEST_SUITE_P(Full,
                         GPU_BNOCLBWDLarge2D_BFP16,
                         testing::Combine(testing::ValuesIn(Network2DLarge<BN2DTestCase>()),
                                          testing::ValuesIn({miopenTensorNCHW, miopenTensorNHWC}),
                                          testing::ValuesIn({miopenBNSpatial,
                                                             miopenBNPerActivation}),
                                          testing::ValuesIn({testBNAPIV2}),
                                          testing::ValuesIn({miopenActivationPASTHRU})),
                         TestNameGenerator<BN2DTestCase>());

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         GPU_BNOCLBWDLarge3D_BFP16,
                         testing::Combine(testing::ValuesIn(Network3DBN<BN3DTestCase>()),
                                          testing::ValuesIn({miopenTensorNCDHW, miopenTensorNDHWC}),
                                          testing::ValuesIn({miopenBNSpatial,
                                                             miopenBNPerActivation}),
                                          testing::ValuesIn({testBNAPIV2}),
                                          testing::ValuesIn({miopenActivationPASTHRU})),
                         TestNameGenerator<BN3DTestCase>());

// fp32
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_BNBWDSmall2D_FP32,
                         testing::Combine(testing::ValuesIn(Network2DSmall<BN2DTestCase>()),
                                          testing::ValuesIn({miopenTensorNCHW, miopenTensorNHWC}),
                                          testing::ValuesIn({miopenBNSpatial,
                                                             miopenBNPerActivation}),
                                          testing::ValuesIn({testBNAPIV1}),
                                          testing::ValuesIn({miopenActivationPASTHRU})),
                         TestNameGenerator<BN2DTestCase>());

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         GPU_BNBWDLarge2D_FP32,
                         testing::Combine(testing::ValuesIn(Network2DLarge<BN2DTestCase>()),
                                          testing::ValuesIn({miopenTensorNCHW, miopenTensorNHWC}),
                                          testing::ValuesIn({miopenBNSpatial,
                                                             miopenBNPerActivation}),
                                          testing::ValuesIn({testBNAPIV2}),
                                          testing::ValuesIn({miopenActivationPASTHRU})),
                         TestNameGenerator<BN2DTestCase>());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         GPU_BNBWDLarge3D_FP32,
                         testing::Combine(testing::ValuesIn(Network3DBN<BN3DTestCase>()),
                                          testing::ValuesIn({miopenTensorNCDHW, miopenTensorNDHWC}),
                                          testing::ValuesIn({miopenBNSpatial,
                                                             miopenBNPerActivation}),
                                          testing::ValuesIn({testBNAPIV2}),
                                          testing::ValuesIn({miopenActivationPASTHRU})),
                         TestNameGenerator<BN3DTestCase>());
// fp64
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_BNBWDSmall2D_FP64,
                         testing::Combine(testing::ValuesIn(Network2DSmall<BN2DTestCase>()),
                                          testing::ValuesIn({miopenTensorNCHW, miopenTensorNHWC}),
                                          testing::ValuesIn({miopenBNSpatial,
                                                             miopenBNPerActivation}),
                                          testing::ValuesIn({testBNAPIV1}),
                                          testing::ValuesIn({miopenActivationPASTHRU})),
                         TestNameGenerator<BN2DTestCase>());

INSTANTIATE_TEST_SUITE_P(Full,
                         GPU_BNBWDLarge2D_FP64,
                         testing::Combine(testing::ValuesIn(Network2DLarge<BN2DTestCase>()),
                                          testing::ValuesIn({miopenTensorNCHW, miopenTensorNHWC}),
                                          testing::ValuesIn({miopenBNSpatial,
                                                             miopenBNPerActivation}),
                                          testing::ValuesIn({testBNAPIV2}),
                                          testing::ValuesIn({miopenActivationPASTHRU})),
                         TestNameGenerator<BN2DTestCase>());

// Backward without saved statistics recomputes mean and variance in the kernel. With a large input
// offset and a small spread, E[x^2] - mean^2 loses all precision in FP32, while Welford does not.
// The CPU reference is computed in double.
struct GPU_BNBWDRecomputeStats_FP32 : testing::TestWithParam<size_t>
{
};

TEST_P(GPU_BNBWDRecomputeStats_FP32, LargeOffsetSmallSpread)
{
    const size_t hw = GetParam();
    const BN2DTestCase config{2, 4, hw, hw, miopen::batchnorm::Direction::Backward, false, false};

    BNBwdTestData<float, float, float, float, float, float, double, BN2DTestCase> data{};
    data.SetUpImpl(config, miopenBNSpatial, miopenTensorNCHW);

    // Offset 1000 with a spread of 0.5; dy keeps its random values.
    for(size_t i = 0; i < data.input.data.size(); ++i)
        data.input.data[i] = 1000.0f + 0.5f * (static_cast<float>((i * 37) % 101) / 101.0f - 0.5f);

    auto&& handle = get_handle();
    data.in_dev   = handle.Write(data.input.data);

    ASSERT_EQ(miopenBatchNormalizationBackward(&handle,
                                               miopenBNSpatial,
                                               &data.alphaDataDiff,
                                               &data.betaDataDiff,
                                               &data.alphaParamDiff,
                                               &data.betaParamDiff,
                                               &data.input.desc,
                                               data.in_dev.get(),
                                               &data.dy.desc,
                                               data.dy_dev.get(),
                                               &data.output.desc,
                                               data.out_dev.get(),
                                               &data.bnScale.desc,
                                               data.bnScale_dev.get(),
                                               data.dScale_dev.get(),
                                               data.dBias_dev.get(),
                                               data.epsilon,
                                               nullptr,
                                               nullptr),
              miopenStatusSuccess);

    data.output.data = handle.Read<float>(data.out_dev, data.output.data.size());
    data.dScale.data = handle.Read<float>(data.dScale_dev, data.dScale.data.size());
    data.dBias.data  = handle.Read<float>(data.dBias_dev, data.dBias.data.size());

    tensor<float> empty;
    data.savedMean   = empty;
    data.savedInvVar = empty;
    test::ComputeCPUBNBwd(data);

    constexpr double tol = 4e-3;
    test::CompareTensor<float, double>(data.output, data.out_ref, tol);
    test::CompareTensor<float, double>(data.dScale, data.dScale_ref, tol);
    test::CompareTensor<float, double>(data.dBias, data.dBias_ref, tol);
}

INSTANTIATE_TEST_SUITE_P(Quick, GPU_BNBWDRecomputeStats_FP32, testing::Values(64, 63));
