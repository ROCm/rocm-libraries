/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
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

#include "unit_conv_solver.hpp"
#include <miopen/conv/solvers.hpp>

// The ASM-GTC NHWC solvers ConvAsmImplicitGemmGTCDynamic{Fwd,Bwd,Wrw}XdlopsNHWC index
// global tensor memory with 32-bit BYTE offsets. The bound is on bytes, not elements:
// for fp16 the effective element ceiling is half the byte ceiling.
//
// Forward and backward-data address a full 4 GiB window per dispatch slice and advance
// the base pointer per batch-split, so activations of any size are handled by the split
// mechanism. Only the per-group weight size has to fit the window. Backward-weights never
// splits, because 292 of its 900 kernels ignore the batch-split dimension
// (ROCm/rocm-libraries#11805). On gfx942 and gfx950 its FP32 and FP16 activations in a uniform
// NCHW or NHWC layout may use the whole 4 GiB window (FP16 above INT_MAX forces FP32 atomic
// reduction). Mixed layouts, BF16 and other devices keep the int32 bound.
//
// The first two cases share geometry and differ only in batch size N, so the byte
// count crosses the INT_MAX boundary and isolates the gate. The gate checks the
// (direction-independent) in/out/weights descriptors; for this shape both the input and
// output tensors have C*H*W per sample = 1024*162*92 = 15,261,696 elements, and fp16
// doubles that to bytes:
//     N=70 -> 2,136,637,440 bytes <= INT_MAX (2,147,483,647)
//     N=71 -> 2,167,160,832 bytes >  INT_MAX
// Backward-weights (fp16) stays gated at N=71 on every device; forward and backward-data stay
// applicable, since the weights here are only 18 MiB. GetWeightsOverBoundConvCase covers the
// bound that does still gate forward and backward-data: 16384x16384x3x3 fp16 weights are
// 4.50 GiB per group, over the 4 GiB window, while its activations stay small so the weight
// term is isolated.
//
// GetFp32WeightsOverInt32ConvCase() pins the other half of that bound. The 4 GiB window is for
// the activations: fp32 NHWC weights of 8192x8192x3x3 are 2,415,919,104 bytes, over INT_MAX and
// under the window, and backward-weights has to stay gated on every device while its 6 MiB
// activations keep every other term out of the way.
//
// The fp32 pair crosses 0xffffffff with the same per-sample geometry (61,046,784 bytes):
//     N=64 -> 3,906,994,176 bytes, inside the window
//     N=71 -> 4,334,321,664 bytes, over it
//
// The fp32 NCHW cases cover the same window on the IsLayoutDefault() branch. That is the layout
// of nearly every fp32 find-db row this bound restores, and the layout the ResNet recovery runs
// in. They use one of those restored shapes, x = 256x64x64 with a 1024x256x1x1 filter, whose
// larger activation is N * 1024 * 64 * 64 * 4 bytes, so N alone moves it across both ends:
//     N=128 -> 2,147,483,648 bytes, one byte over INT_MAX, inside the window
//     N=256 -> 4,294,967,296 bytes, one byte over the window
//
// GetFp32NchwResNetLayerConvCase() is a ResNet-50 batch-1024 layer, x = 256x56x56 with a
// 128x256x1x1 filter. x is 3,288,334,336 bytes, inside the window, and dy is half of that.
//
// GetFp32MixedLayoutOverInt32ConvCase() is the N=128 NCHW shape with 3x3 NHWC weights and
// padding 1, so dy is again one byte over INT_MAX. Mixed layouts keep the int32 bound on every
// device, so it is gated where the uniform NCHW case is applicable. The weights are not 1x1
// because a 1x1 weight tensor fits both layouts, and the problem is then read as uniform NCHW.
//
// The backward-weights batch-padding cases cover the hazard behind ROCM-31718. The fp16
// kernels with filter padding read batch rows in packs of 4 or 8 and rely on the buffer range
// check to zero the rows past N, but compute the row offsets in 32 bits. With N=1 and a
// 2048x2048 image of C=K=248 channels (2,080,374,784 bytes per tensor, under INT_MAX) the
// padding rows start at 1x, 2x and 3x that size. Rows 2 and 3 run past 4 GiB, wrap, and read
// real data, so this shape is now gated on every device although it is under the old bound.
// The C=K=256 case is the 2 GiB shape that failed GPU verification. With N=4 and a 1024x1024
// image there are no padding rows and every read stays below 4 GiB.
//
// The last two fp32 NCHW cases are the fp32 half of the same hazard, where one batch row of the
// last gemm-k split is read past N. A row counts as safe when it ends at or below 4 GiB.
//
// GetFp32NchwBatchPaddingWrapsConvCase() keeps both tensors inside the window and still has to
// be declined. It is x = 512x127x127 with a 1024x512x1x1 stride-1 filter at N=65, so ho*wo is
// 16,129 and the gemm-k length is never a whole number of nb_per_block blocks: every config
// reads batch row 65 of dy, which starts at 4,294,184,960 and ends at 4,360,249,344.
//
// GetFp32NchwPaddingFallbackConvCase() covers HeuristicInit()'s fallback. It is a restored
// shape, x = 512x127x127 with a 1024x512x1x1 stride-2 filter, with N raised from 128 to 130: dy
// is 4,294,184,960 bytes, 782,336 under the window. The config the usual heuristic picks splits
// gemm-k unevenly and reads dy row 130, which starts at 4,294,184,960 and ends at
// 4,327,217,152; the fallback finds a config whose splits are exact and that reads rows 0 to
// 129 only, so gfx942 and gfx950 keep the solver.

namespace {

auto GetInRangeConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenHalf, miopenTensorNHWC, {70, 1024, 162, 92}},
                        {miopenHalf, miopenTensorNHWC, {1024, 1024, 3, 3}},
                        miopenHalf,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

auto GetOverInt32ConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenHalf, miopenTensorNHWC, {71, 1024, 162, 92}},
                        {miopenHalf, miopenTensorNHWC, {1024, 1024, 3, 3}},
                        miopenHalf,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

auto GetWeightsOverBoundConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenHalf, miopenTensorNHWC, {1, 16384, 8, 8}},
                        {miopenHalf, miopenTensorNHWC, {16384, 16384, 3, 3}},
                        miopenHalf,
                        {{0, 0}, {1, 1}, {1, 1}}};
}

auto GetFp32WeightsOverInt32ConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenFloat, miopenTensorNHWC, {1, 8192, 14, 14}},
                        {miopenFloat, miopenTensorNHWC, {8192, 8192, 3, 3}},
                        miopenFloat,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

auto GetFp32InWindowConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenFloat, miopenTensorNHWC, {64, 1024, 162, 92}},
                        {miopenFloat, miopenTensorNHWC, {1024, 1024, 3, 3}},
                        miopenFloat,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

auto GetFp32OverWindowConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenFloat, miopenTensorNHWC, {71, 1024, 162, 92}},
                        {miopenFloat, miopenTensorNHWC, {1024, 1024, 3, 3}},
                        miopenFloat,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

auto GetFp32NchwInWindowConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenFloat, miopenTensorNCHW, {128, 256, 64, 64}},
                        {miopenFloat, miopenTensorNCHW, {1024, 256, 1, 1}},
                        miopenFloat,
                        {{0, 0}, {1, 1}, {1, 1}}};
}

auto GetFp32NchwOverWindowConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenFloat, miopenTensorNCHW, {256, 256, 64, 64}},
                        {miopenFloat, miopenTensorNCHW, {1024, 256, 1, 1}},
                        miopenFloat,
                        {{0, 0}, {1, 1}, {1, 1}}};
}

auto GetFp32NchwResNetLayerConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenFloat, miopenTensorNCHW, {1024, 256, 56, 56}},
                        {miopenFloat, miopenTensorNCHW, {128, 256, 1, 1}},
                        miopenFloat,
                        {{0, 0}, {1, 1}, {1, 1}}};
}

auto GetFp32MixedLayoutOverInt32ConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenFloat, miopenTensorNCHW, {128, 256, 64, 64}},
                        {miopenFloat, miopenTensorNHWC, {1024, 256, 3, 3}},
                        miopenFloat,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

auto GetBatchPaddingWrapsUnderInt32ConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenHalf, miopenTensorNHWC, {1, 248, 2048, 2048}},
                        {miopenHalf, miopenTensorNHWC, {248, 248, 3, 3}},
                        miopenHalf,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

auto GetBatchPaddingWrapsInWindowConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenHalf, miopenTensorNHWC, {1, 256, 2048, 2048}},
                        {miopenHalf, miopenTensorNHWC, {256, 256, 3, 3}},
                        miopenHalf,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

auto GetFp32NchwBatchPaddingWrapsConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenFloat, miopenTensorNCHW, {65, 512, 127, 127}},
                        {miopenFloat, miopenTensorNCHW, {1024, 512, 1, 1}},
                        miopenFloat,
                        {{0, 0}, {1, 1}, {1, 1}}};
}

auto GetFp32NchwPaddingFallbackConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenFloat, miopenTensorNCHW, {130, 512, 127, 127}},
                        {miopenFloat, miopenTensorNCHW, {1024, 512, 1, 1}},
                        miopenFloat,
                        {{0, 0}, {2, 2}, {1, 1}}};
}

auto GetBatchPaddingFitsConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenHalf, miopenTensorNHWC, {4, 248, 1024, 1024}},
                        {miopenHalf, miopenTensorNHWC, {248, 248, 3, 3}},
                        miopenHalf,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

auto GetFp16OverWindowConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    // N=141: 141 * 1024 * 162 * 92 * 2 = 4,303,798,272 B (> 4 GiB).
    return ConvTestCase{{miopenHalf, miopenTensorNHWC, {141, 1024, 162, 92}},
                        {miopenHalf, miopenTensorNHWC, {1024, 1024, 3, 3}},
                        miopenHalf,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

auto GetFp16NchwInWindowConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    // VGG conv2: in = 1.53 GiB, out = 3.06 GiB (within 4 GiB window).
    return ConvTestCase{{miopenHalf, miopenTensorNCHW, {1024, 64, 112, 112}},
                        {miopenHalf, miopenTensorNCHW, {128, 64, 3, 3}},
                        miopenHalf,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

auto GetFp16MixedLayoutOverInt32ConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenHalf, miopenTensorNCHW, {1024, 64, 112, 112}},
                        {miopenHalf, miopenTensorNHWC, {128, 64, 3, 3}},
                        miopenHalf,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

auto GetBf16OverInt32ConvCase()
{
    using miopen::unit_tests::ConvTestCase;
    return ConvTestCase{{miopenBFloat16, miopenTensorNHWC, {71, 1024, 162, 92}},
                        {miopenBFloat16, miopenTensorNHWC, {1024, 1024, 3, 3}},
                        miopenBFloat16,
                        {{1, 1}, {1, 1}, {1, 1}}};
}

// int32-safe shape: the solver keeps its usual device applicability (regression guard).
auto GetInRangeParams()
{
    auto p = miopen::unit_tests::UnitTestConvSolverParams(Gpu::gfx908 | Gpu::gfx90A | Gpu::gfx94X |
                                                          Gpu::gfx950);
    p.CheckXnackDisabled();
    return p;
}

// byte count > INT_MAX: the solver must be applicable on no device (gated off).
auto GetGatedParams()
{
    auto p = miopen::unit_tests::UnitTestConvSolverParams(Gpu::None);
    p.CheckXnackDisabled();
    return p;
}

// within the 4 GiB window but above INT_MAX: backward-weights is applicable on gfx942 and gfx950
// only.
auto GetWrw4GibWindowParams()
{
    auto p = miopen::unit_tests::UnitTestConvSolverParams(Gpu::gfx94X | Gpu::gfx950);
    p.CheckXnackDisabled();
    return p;
}

} // namespace

// --- Forward -------------------------------------------------------------------------

using CPU_UnitTestConvSolverAsmGTCFwdNHWCLargeTensorDevApplicability_NONE =
    CPU_UnitTestConvSolverDevApplicabilityFwd_NONE;

TEST_P(CPU_UnitTestConvSolverAsmGTCFwdNHWCLargeTensorDevApplicability_NONE,
       ConvAsmImplicitGemmGTCDynamicFwdXdlopsNHWC)
{
    this->RunTest(miopen::solver::conv::ConvAsmImplicitGemmGTCDynamicFwdXdlopsNHWC{});
};

INSTANTIATE_TEST_SUITE_P(StandardInt32Safe,
                         CPU_UnitTestConvSolverAsmGTCFwdNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetInRangeParams()),
                                          testing::Values(GetInRangeConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardActivationsOverInt32,
                         CPU_UnitTestConvSolverAsmGTCFwdNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetInRangeParams()),
                                          testing::Values(GetOverInt32ConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardWeightsOverBound,
                         CPU_UnitTestConvSolverAsmGTCFwdNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetGatedParams()),
                                          testing::Values(GetWeightsOverBoundConvCase())));

// --- Backward-data -------------------------------------------------------------------

using CPU_UnitTestConvSolverAsmGTCBwdNHWCLargeTensorDevApplicability_NONE =
    CPU_UnitTestConvSolverDevApplicabilityBwd_NONE;

TEST_P(CPU_UnitTestConvSolverAsmGTCBwdNHWCLargeTensorDevApplicability_NONE,
       ConvAsmImplicitGemmGTCDynamicBwdXdlopsNHWC)
{
    this->RunTest(miopen::solver::conv::ConvAsmImplicitGemmGTCDynamicBwdXdlopsNHWC{});
};

INSTANTIATE_TEST_SUITE_P(StandardInt32Safe,
                         CPU_UnitTestConvSolverAsmGTCBwdNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetInRangeParams()),
                                          testing::Values(GetInRangeConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardActivationsOverInt32,
                         CPU_UnitTestConvSolverAsmGTCBwdNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetInRangeParams()),
                                          testing::Values(GetOverInt32ConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardWeightsOverBound,
                         CPU_UnitTestConvSolverAsmGTCBwdNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetGatedParams()),
                                          testing::Values(GetWeightsOverBoundConvCase())));

// --- Backward-weights ----------------------------------------------------------------

using CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE =
    CPU_UnitTestConvSolverDevApplicabilityWrw_NONE;

TEST_P(CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
       ConvAsmImplicitGemmGTCDynamicWrwXdlopsNHWC)
{
    this->RunTest(miopen::solver::conv::ConvAsmImplicitGemmGTCDynamicWrwXdlopsNHWC{});
};

INSTANTIATE_TEST_SUITE_P(StandardInt32Safe,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetInRangeParams()),
                                          testing::Values(GetInRangeConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardOverInt32,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetWrw4GibWindowParams()),
                                          testing::Values(GetOverInt32ConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardFp16OverWindow,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetGatedParams()),
                                          testing::Values(GetFp16OverWindowConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardFp16NchwInWindow,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetWrw4GibWindowParams()),
                                          testing::Values(GetFp16NchwInWindowConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardFp16MixedLayoutOverInt32,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetGatedParams()),
                                          testing::Values(GetFp16MixedLayoutOverInt32ConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardBf16OverInt32,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetGatedParams()),
                                          testing::Values(GetBf16OverInt32ConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardFp32InWindow,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetWrw4GibWindowParams()),
                                          testing::Values(GetFp32InWindowConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardFp32OverWindow,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetGatedParams()),
                                          testing::Values(GetFp32OverWindowConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardFp32NchwInWindow,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetWrw4GibWindowParams()),
                                          testing::Values(GetFp32NchwInWindowConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardFp32NchwOverWindow,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetGatedParams()),
                                          testing::Values(GetFp32NchwOverWindowConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardFp32NchwResNetLayer,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetWrw4GibWindowParams()),
                                          testing::Values(GetFp32NchwResNetLayerConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardFp32MixedLayoutOverInt32,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetGatedParams()),
                                          testing::Values(GetFp32MixedLayoutOverInt32ConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardFp32WeightsOverInt32,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetGatedParams()),
                                          testing::Values(GetFp32WeightsOverInt32ConvCase())));

INSTANTIATE_TEST_SUITE_P(
    StandardBatchPaddingWrapsUnderInt32,
    CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
    testing::Combine(testing::Values(GetGatedParams()),
                     testing::Values(GetBatchPaddingWrapsUnderInt32ConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardBatchPaddingWrapsInWindow,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetGatedParams()),
                                          testing::Values(GetBatchPaddingWrapsInWindowConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardFp32NchwBatchPaddingWraps,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetGatedParams()),
                                          testing::Values(GetFp32NchwBatchPaddingWrapsConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardFp32NchwPaddingFallback,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetWrw4GibWindowParams()),
                                          testing::Values(GetFp32NchwPaddingFallbackConvCase())));

INSTANTIATE_TEST_SUITE_P(StandardBatchPaddingFits,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensorDevApplicability_NONE,
                         testing::Combine(testing::Values(GetInRangeParams()),
                                          testing::Values(GetBatchPaddingFitsConvCase())));

struct CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensor_NONE
    : public ::testing::TestWithParam<DevDescription>
{
};

TEST_P(CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensor_NONE, Fp16OverInt32ForcesFp32AtomicReduction)
{
    const auto conv_case = GetFp16NchwInWindowConvCase();
    auto problem = conv_case.GetProblemDescription(miopen::conv::Direction::BackwardWeights);

    MockHandle handle(GetParam(), true);
    miopen::ExecutionContext ctx(&handle);
    problem.SetupFloats(ctx);
    problem.SetupComputeType(ctx);

    const auto solver = miopen::solver::conv::ConvAsmImplicitGemmGTCDynamicWrwXdlopsNHWC{};
    ASSERT_TRUE(solver.IsApplicable(ctx, problem));

    auto cfg = solver.GetDefaultPerformanceConfig(ctx, problem);
    EXPECT_TRUE(solver.IsValidPerformanceConfig(ctx, problem, cfg));
    ASSERT_NE(cfg.gemm_k_global_split, 0);
    EXPECT_EQ(cfg.vector_store, 1);

    // A perf-config with gemm_k_global_split > 0, tensor_b_thread_lengths[3] != 1, and
    // vector_store == 0 (packed FP16 atomic add) must be rejected on > INT_MAX FP16 activations.
    ASSERT_NE(cfg.tensor_b_thread_lengths[3], 1);
    cfg.vector_store = 0;
    EXPECT_FALSE(solver.IsValidPerformanceConfig(ctx, problem, cfg));
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         CPU_UnitTestConvSolverAsmGTCWrwNHWCLargeTensor_NONE,
                         ::testing::Values(DevDescription{"gfx942", 304, 64},
                                           DevDescription{"gfx950", 256, 64}));
