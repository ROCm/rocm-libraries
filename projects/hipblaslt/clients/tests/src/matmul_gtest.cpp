/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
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
#include "hipBuffer.hpp"
#include "hipblaslt/hipblaslt-ext.hpp"
#include "hipblaslt_arguments.hpp"
#include "hipblaslt_data.hpp"
#include "hipblaslt_datatype2string.hpp"
#include "hipblaslt_scaling_format.hpp"
#include "hipblaslt_test.hpp"
#include "scoped_env.hpp"
#include "testing_matmul.hpp"
#include "testing_matmul_batch_offset.hpp"
#include "utility.hpp"
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hipblaslt/hostnumerics/Types.hpp>
#include <limits>
#include <roc/hostnumerics/epilogue.hpp>
#include <roc/hostnumerics/reduction.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest-spi.h>
#include <vector>

namespace
{
    // Element conversions in these tests truncate and wrap, as a C++ cast does.
    constexpr roc::hostnumerics::ScalarConversionOptions truncateAndWrap{
        roc::hostnumerics::IntegerRounding::TowardZero,
        roc::hostnumerics::IntegerOverflow::ModuloWrap};
} // namespace

TEST(HostNumericsTypeBridge, ConvergesOnScalarType)
{
    using namespace hipblaslt::hostnumerics;
    using roc::hostnumerics::ScalarType;

    EXPECT_EQ(scalarType<float>(), scalarType(HIP_R_32F));
    EXPECT_EQ(scalarType(static_cast<hipDataType>(HIP_R_8F_E5M3_EXT)), ScalarType::E5M3);
    EXPECT_FALSE(getScalarType(static_cast<hipDataType>(-1)));
}

TEST(HostNumericsTypeBridge, ValidatesComputeInputTypeBWhenAIsUnset)
{
    Arguments arguments{};
    arguments.init();
    arguments.compute_input_typeA = HIPBLASLT_DATATYPE_INVALID;
    arguments.compute_input_typeB = HIP_R_64F;

    EXPECT_THROW(hipblaslt::client::resolveMatmulDataTypes(arguments), std::invalid_argument);
}

TEST(MatmulAlgoIndex, MixedValidityContract)
{
    hipblaslt_local_handle                        handle;
    std::vector<hipblasLtMatmulHeuristicResult_t> allAlgorithms;
    const auto                                    status = hipblaslt_ext::getAllAlgos(handle,
                                                   hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                                   HIPBLAS_OP_N,
                                                   HIPBLAS_OP_N,
                                                   HIP_R_32F,
                                                   HIP_R_32F,
                                                   HIP_R_32F,
                                                   HIP_R_32F,
                                                   HIPBLAS_COMPUTE_32F,
                                                   allAlgorithms);
    if(status != HIPBLAS_STATUS_SUCCESS || allAlgorithms.empty())
        GTEST_SKIP() << "No F32 algorithms available";

    std::vector<int> validIndices;
    validIndices.reserve(allAlgorithms.size());
    for(auto& algorithm : allAlgorithms)
        validIndices.push_back(hipblaslt_ext::getIndexFromAlgo(algorithm.algo));

    auto verify = [&](std::vector<int> indices, hipblasStatus_t expectedStatus, size_t count) {
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        EXPECT_EQ(hipblaslt_ext::getAlgosFromIndex(handle, indices, results), expectedStatus);
        EXPECT_EQ(results.size(), count);
    };

    auto indices = validIndices;
    indices.push_back(std::numeric_limits<int>::max());
    verify(indices, HIPBLAS_STATUS_INVALID_VALUE, validIndices.size());
    indices = validIndices;
    indices.insert(indices.begin() + indices.size() / 2, std::numeric_limits<int>::max());
    verify(indices, HIPBLAS_STATUS_INVALID_VALUE, validIndices.size());
    indices = validIndices;
    std::reverse(indices.begin(), indices.end());
    verify(indices, HIPBLAS_STATUS_SUCCESS, validIndices.size());
    indices.clear();
    for(int index : validIndices)
        indices.insert(indices.end(), {index, index});
    verify(indices, HIPBLAS_STATUS_SUCCESS, 2 * validIndices.size());
    verify({}, HIPBLAS_STATUS_SUCCESS, 0);
    verify({std::numeric_limits<int>::max(), std::numeric_limits<int>::max() - 1},
           HIPBLAS_STATUS_INVALID_VALUE,
           0);
}

TEST(MatmulOrchestration, MapsScaleModes)
{
    const std::array mappings{
        std::pair{hipblaslt_scaling_format::none, HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F},
        std::pair{hipblaslt_scaling_format::Scalar, HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F},
        std::pair{hipblaslt_scaling_format::Vector, HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F},
        std::pair{hipblaslt_scaling_format::Block_32_UE8M0,
                  HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0},
        std::pair{hipblaslt_scaling_format::Block_16_UE8M0,
                  HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE8M0_EXT},
        std::pair{hipblaslt_scaling_format::Block_32_UE4M3,
                  HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE4M3_EXT},
        std::pair{hipblaslt_scaling_format::Block_16_UE4M3,
                  HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3},
        std::pair{hipblaslt_scaling_format::Block_32_UE5M3,
                  HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE5M3_EXT},
        std::pair{hipblaslt_scaling_format::Block_16_UE5M3,
                  HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT},
        std::pair{hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT,
                  HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT},
    };

    for(const auto& [format, expected] : mappings)
        EXPECT_EQ(hipblaslt::client::matmulScaleMode(format), expected);
    EXPECT_THROW(hipblaslt::client::matmulScaleMode(static_cast<hipblaslt_scaling_format>(-1)),
                 std::invalid_argument);
}

TEST(MatmulOrchestration, MapsSwizzledMatrixLayouts)
{
    EXPECT_TRUE(hipblaslt::client::supportsMatmulSwizzle(HIP_R_16F));
    EXPECT_TRUE(hipblaslt::client::supportsMatmulSwizzle(HIP_R_16BF));
    EXPECT_FALSE(hipblaslt::client::supportsMatmulSwizzle(HIP_R_32F));

    EXPECT_EQ(hipblaslt::client::matmulOrderForDataType(HIP_R_16F), HIPBLASLT_ORDER_COL16_4R8);
    EXPECT_EQ(hipblaslt::client::matmulOrderForDataType(HIP_R_8F_E4M3_FNUZ),
              HIPBLASLT_ORDER_COL16_4R16);
    EXPECT_EQ(hipblaslt::client::matmulOrderForDataType(HIP_R_4F_E2M1), HIPBLASLT_ORDER_COL16_4R32);
    EXPECT_THROW(hipblaslt::client::matmulOrderForDataType(HIP_R_32F), std::runtime_error);
}

TEST(MatmulOrchestration, MapsEpiloguePolicy)
{
    Arguments arguments;
    arguments.activation_type = hipblaslt_activation_type::none;
    arguments.bias_vector     = false;
    arguments.use_e           = false;
    arguments.gradient        = false;
    EXPECT_EQ(hipblaslt::client::matmulEpilogue(arguments), HIPBLASLT_EPILOGUE_DEFAULT);

    arguments.activation_type = hipblaslt_activation_type::relu;
    arguments.bias_vector     = true;
    EXPECT_EQ(hipblaslt::client::matmulEpilogue(arguments), HIPBLASLT_EPILOGUE_RELU_BIAS);

    arguments.use_e = true;
    EXPECT_EQ(hipblaslt::client::matmulEpilogue(arguments), HIPBLASLT_EPILOGUE_RELU_AUX_BIAS);

    arguments.activation_type = hipblaslt_activation_type::gelu;
    arguments.gradient        = true;
    EXPECT_EQ(hipblaslt::client::matmulEpilogue(arguments), HIPBLASLT_EPILOGUE_DGELU_BGRAD);

    arguments.activation_type = hipblaslt_activation_type::none;
    arguments.use_e           = false;
    arguments.bias_source     = hipblaslt_bias_source::a;
    EXPECT_EQ(hipblaslt::client::matmulEpilogue(arguments), HIPBLASLT_EPILOGUE_BGRADA);
    arguments.bias_source = hipblaslt_bias_source::b;
    EXPECT_EQ(hipblaslt::client::matmulEpilogue(arguments), HIPBLASLT_EPILOGUE_BGRADB);

    arguments                 = Arguments{};
    arguments.activation_type = hipblaslt_activation_type::none;
    arguments.bias_vector     = false;
    arguments.use_e           = true;
    arguments.gradient        = false;
    EXPECT_THROW(hipblaslt::client::matmulEpilogue(arguments), std::invalid_argument);

    arguments.use_e           = false;
    arguments.activation_type = static_cast<hipblaslt_activation_type>(-1);
    EXPECT_THROW(hipblaslt::client::matmulEpilogue(arguments), std::invalid_argument);
}

TEST(MatmulBatchOffsetPlan, ValidatesOffsetArithmetic)
{
    const auto negative = offsetMatrixPlan(4, -3);
    EXPECT_EQ(negative.padding, 3);
    EXPECT_EQ(negative.allocationElements, 7);
    EXPECT_EQ(negative.logicalStart(), 0);

    const auto positive = offsetMatrixPlan(4, 3);
    EXPECT_EQ(positive.padding, 0);
    EXPECT_EQ(positive.allocationElements, 7);
    EXPECT_EQ(positive.logicalStart(), 3);

    EXPECT_THROW(offsetMatrixPlan(1, std::numeric_limits<int64_t>::min()), std::overflow_error);
    EXPECT_THROW(offsetMatrixPlan(size_t(std::numeric_limits<ptrdiff_t>::max()), 1),
                 std::overflow_error);
}

TEST(MatmulBatchOffsetPlan, AcceptsZeroBatchAsEmptyWork)
{
    Arguments arguments{};
    arguments.init();
    arguments.a_type      = HIP_R_32F;
    arguments.b_type      = HIP_R_32F;
    arguments.c_type      = HIP_R_32F;
    arguments.d_type      = HIP_R_32F;
    arguments.transA      = 'N';
    arguments.transB      = 'N';
    arguments.batch_mode  = HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
    arguments.batch_count = 0;

    EXPECT_NO_THROW(testing_matmul_batch_offset(arguments));
}

TEST(HostNumericsTensorManipulation, SwizzlePreservesPaddedMatrixEncoding)
{
    constexpr size_t rows             = 18;
    constexpr size_t columns          = 17;
    constexpr size_t leadingDimension = 20;
    constexpr size_t tileRows         = 16;
    constexpr size_t tileColumns      = 16;
    constexpr size_t paddedRows       = 32;
    constexpr size_t paddedColumns    = 32;
    constexpr size_t columnGroups     = 4;
    constexpr size_t valuesPerGroup   = 4;

    std::vector<float> source(rows * leadingDimension, -1.0f);
    for(size_t row = 0; row < rows; ++row)
        for(size_t column = 0; column < columns; ++column)
            source[row * leadingDimension + column] = static_cast<float>(1000 * row + column);

    std::vector<float> observed(paddedRows * paddedColumns, -1.0f);
    Arguments          arguments;
    arguments.compute_type = HIPBLAS_COMPUTE_32F;
    swizzle_tensor(observed.data(),
                   source.data(),
                   HIP_R_32F,
                   arguments,
                   1,
                   rows,
                   columns,
                   leadingDimension,
                   false);

    std::vector<float> expected(paddedRows * paddedColumns, 0.0f);
    const size_t       rowTileCount    = paddedRows / tileRows;
    const size_t       columnTileCount = paddedColumns / tileColumns;
    for(size_t row = 0; row < rows; ++row)
        for(size_t column = 0; column < columns; ++column)
        {
            const size_t rowTile      = row / tileRows;
            const size_t rowInTile    = row % tileRows;
            const size_t columnTile   = column / tileColumns;
            const size_t columnGroup  = (column % tileColumns) / valuesPerGroup;
            const size_t valueInGroup = column % valuesPerGroup;
            const size_t destination
                = (((rowTile * columnTileCount + columnTile) * columnGroups + columnGroup)
                       * tileRows
                   + rowInTile)
                      * valuesPerGroup
                  + valueInGroup;
            ASSERT_LT(rowTile, rowTileCount);
            expected[destination] = source[row * leadingDimension + column];
        }

    EXPECT_EQ(observed, expected);
}

TEST(HostNumericsEpilogue, SupportsTensorBackedProductComposition)
{
    using namespace roc::hostnumerics;

    std::array<float, 4> input{-2, 1, 3, -4};
    std::array<float, 2> bias{1, 2};
    const Layout         matrixLayout(Shape{2, 2}, {1, 2}, 0);
    const Tensor         inputTensor = Tensor::copyNativeStorage<float>(matrixLayout, input);
    Tensor               output(ScalarType::Float32, matrixLayout);
    Tensor               rawOutput(ScalarType::Float32, matrixLayout);
    Tensor               auxiliary(ScalarType::Float32, matrixLayout);
    Tensor               amax = Tensor::copyNativeValues<float>(Shape{1}, std::array<float, 1>{5});

    EpilogueOptions options(ScalarType::Float32);
    options.outputScale    = Tensor(2.0f);
    options.auxiliaryScale = Tensor(3.0f);
    options.bias           = Tensor::copyNativeValues<float>(Shape{2}, bias).expandDims(1);
    options.activation     = ReluActivation{};
    options.accumulateAmax = true;
    referenceEpilogueInto(
        inputTensor,
        {.output = output, .rawOutput = rawOutput, .auxiliaryOutput = auxiliary, .amax = amax},
        options);

    const std::array<float, 4> expectedOutput{0, 6, 8, 0};
    const std::array<float, 4> expectedAuxiliary{-3, 9, 12, -6};
    for(size_t index = 0; index < expectedOutput.size(); ++index)
    {
        const auto coordinates
            = matrixLayout.shape().coordinates(index, roc::hostnumerics::Permutation{1, 0});
        EXPECT_EQ(output.loadAs<float>(coordinates, truncateAndWrap), expectedOutput[index]);
        EXPECT_EQ(rawOutput.loadAs<float>(coordinates, truncateAndWrap), expectedOutput[index]);
        EXPECT_EQ(auxiliary.loadAs<float>(coordinates, truncateAndWrap), expectedAuxiliary[index]);
    }
    EXPECT_EQ(amax.loadAs<float>({0}, truncateAndWrap), 5);
}

TEST(HostNumericsEpilogue, RoutesGradientAuxiliaryInput)
{
    using namespace roc::hostnumerics;

    std::array<float, 4> gradient{10, 20, 30, 40};
    std::array<float, 4> activationInput{-1, 1, 2, -2};
    const Layout         layout(Shape{2, 2}, {1, 2}, 0);
    const Tensor         gradientTensor = Tensor::copyNativeStorage<float>(layout, gradient);
    const Tensor activationTensor       = Tensor::copyNativeStorage<float>(layout, activationInput);
    Tensor       output(ScalarType::Float32, layout);

    EpilogueOptions options(ScalarType::Float32);
    options.auxiliaryInput        = activationTensor;
    options.activation            = ReluActivation{};
    options.activationApplication = ActivationApplication::Gradient;
    referenceEpilogueInto(gradientTensor, {.output = output}, options);

    const std::array<float, 4> expected{0, 20, 30, 0};
    for(size_t index = 0; index < expected.size(); ++index)
    {
        const auto coordinates
            = layout.shape().coordinates(index, roc::hostnumerics::Permutation{1, 0});
        EXPECT_EQ(output.loadAs<float>(coordinates, truncateAndWrap), expected[index]);
    }
    EXPECT_EQ(activationTensor.loadAs<float>({0, 0}, truncateAndWrap), -1);
    EXPECT_EQ(activationTensor.loadAs<float>({1, 1}, truncateAndWrap), -2);
}

TEST(HostNumericsEpilogue, SaturatesInt8Output)
{
    using namespace roc::hostnumerics;

    std::array<float, 4> input{-200.0f, -128.5f, 126.5f, 300.0f};
    const Layout         layout(Shape{2, 2}, {1, 2}, 0);
    const Tensor         inputTensor = Tensor::copyNativeStorage<float>(layout, input);
    Tensor               output(ScalarType::Int8, layout);
    EpilogueOptions      options(ScalarType::Float32);
    options.outputConversion = OutputConversion::SaturatingInt8;
    referenceEpilogueInto(inputTensor, {.output = output}, options);

    const std::array<int8_t, 4> expected{-128, -128, 126, 127};
    for(size_t index = 0; index < expected.size(); ++index)
    {
        const auto coordinates
            = layout.shape().coordinates(index, roc::hostnumerics::Permutation{1, 0});
        EXPECT_EQ(output.loadAs<int8_t>(coordinates, truncateAndWrap), expected[index]);
    }
}

TEST(HostNumericsEpilogue, UsesIdentityScaleDefaults)
{
    using namespace roc::hostnumerics;

    std::array<float, 4> input{-2, 1, 3, -4};
    const Layout         layout(Shape{2, 2}, {1, 2}, 0);
    const Tensor         inputTensor = Tensor::copyNativeStorage<float>(layout, input);
    Tensor               output(ScalarType::Float32, layout);
    Tensor               auxiliary(ScalarType::Float32, layout);
    referenceEpilogueInto(
        inputTensor,
        {.output = output, .auxiliaryOutput = auxiliary},
        roc::hostnumerics::EpilogueOptions{roc::hostnumerics::ScalarType::Float32});

    for(size_t index = 0; index < input.size(); ++index)
    {
        const auto coordinates
            = layout.shape().coordinates(index, roc::hostnumerics::Permutation{1, 0});
        EXPECT_EQ(output.loadAs<float>(coordinates, truncateAndWrap), input[index]);
        EXPECT_EQ(auxiliary.loadAs<float>(coordinates, truncateAndWrap), input[index]);
    }
}

TEST(HostNumericsReduction, SumsStridedTensor)
{
    using namespace roc::hostnumerics;

    const std::array<float, 8> input{1, 2, -99, 3, 4, -99, 5, 6};
    const Tensor               inputTensor
        = Tensor::copyNativeStorage<float>(Layout(Shape{2, 3}, {1, 3}, 0), input);
    Tensor output(ScalarType::Float32, Shape{2});
    referenceSumInto(inputTensor, output, {1}, ScalarType::Float32);

    EXPECT_EQ(output.loadAs<float>({0}, truncateAndWrap), 9);
    EXPECT_EQ(output.loadAs<float>({1}, truncateAndWrap), 12);
}

namespace
{

    void expect_preswizzled_layout_error(const Arguments& arg, const char* expected)
    {
        try
        {
            testing_matmul(arg);
            FAIL() << "Expected " << expected;
        }
        catch(const std::runtime_error& error)
        {
            EXPECT_STREQ(error.what(), expected);
        }
    }

    // A bias gradient reduced from B has one value per column of D; every other bias has one per
    // row.
    TEST(BenchVerify, smoke_BiasGradientNormLength)
    {
        EXPECT_EQ(bias_vector_length(hipblaslt_bias_source::b, 2, 5), 5);
        EXPECT_EQ(bias_vector_length(hipblaslt_bias_source::b, 5, 2), 2);
        EXPECT_EQ(bias_vector_length(hipblaslt_bias_source::a, 2, 5), 2);
        EXPECT_EQ(bias_vector_length(hipblaslt_bias_source::d, 2, 5), 2);
    }

    TEST(BenchVerify, smoke_BiasGradientRejectsMultipleBatches)
    {
        for(int check_kind : {0, 1, 2}) // norm, unit, allclose
        {
            SCOPED_TRACE(check_kind);
            Arguments arg{};
            arg.init();
            snprintf(arg.function, sizeof(arg.function), "%s", "matmul");
            arg.a_type = arg.b_type = arg.c_type = arg.d_type = HIP_R_32F;
            arg.compute_type                                  = HIPBLAS_COMPUTE_32F;
            arg.transA = arg.transB = 'N';
            arg.M[0] = arg.N[0] = arg.K[0] = 64;
            arg.lda[0] = arg.ldb[0] = arg.ldc[0] = arg.ldd[0] = 64;
            arg.stride_a[0] = arg.stride_b[0] = arg.stride_c[0] = arg.stride_d[0] = 64 * 64;
            arg.norm_check     = check_kind == 0;
            arg.unit_check     = check_kind == 1;
            arg.allclose_check = check_kind == 2;
            arg.gradient       = true;
            arg.bias_vector    = true;
            arg.batch_count    = 3;
            // The shared client must reject this before allocating or computing the reference.
            try
            {
                testing_matmul(arg);
                FAIL() << "Expected the unsupported bias-gradient batch count to be rejected";
            }
            catch(const std::invalid_argument& error)
            {
                EXPECT_STREQ(error.what(), "bias-gradient verification supports only one batch");
            }
        }
    }

    // Runs a 64 x 64 x 64 f32 GEMM through the hipblaslt-bench timing path with
    // --post_bench_verify_iters 3 and C stored in D, and counts the checks that failed.
    int64_t bench_relaunch_failures(double beta)
    {
        Arguments arg{};
        arg.init();
        snprintf(arg.function, sizeof(arg.function), "%s", "matmul");
        arg.a_type = arg.b_type = arg.c_type = arg.d_type = arg.aux_type = HIP_R_32F;
        arg.compute_type                                                 = HIPBLAS_COMPUTE_32F;
        arg.transA = arg.transB = 'N';
        arg.M[0] = arg.N[0] = arg.K[0] = 64;
        arg.lda[0] = arg.ldb[0] = arg.ldc[0] = arg.ldd[0] = arg.lde[0] = 64;
        arg.stride_a[0] = arg.stride_b[0] = arg.stride_c[0] = arg.stride_d[0] = arg.stride_e[0]
            = 64 * 64;
        arg.alpha             = 1;
        arg.beta              = beta;
        arg.c_equal_d         = true;
        arg.timing            = 1;
        arg.iters             = 3;
        arg.cold_iters        = 1;
        arg.unit_check        = 0;
        arg.norm_check        = 1;
        arg.allclose_check    = 1;
        arg.norm_check_assert = false;

        const int32_t saved = hipblaslt_bench_options::post_bench_verify_iters();
        hipblaslt_bench_options::post_bench_verify_iters() = 3;
        const int64_t before = hipblaslt_bench_options::verification_failures();
        testing_matmul(arg);
        hipblaslt_bench_options::post_bench_verify_iters() = saved;
        return hipblaslt_bench_options::verification_failures() - before;
    }

    // With beta 1, every launch adds A * B to the D the previous launch left, so each relaunch
    // gives a different D from the first launch. The bench refuses this setup from the command
    // line; here it stands in for a solution that writes a wrong result on some launches.
    TEST(BenchVerify, smoke_RelaunchThatChangesDIsCaught)
    {
        EXPECT_EQ(bench_relaunch_failures(1), 1);
    }

    TEST(BenchVerify, smoke_RepeatableRelaunchesPass)
    {
        EXPECT_EQ(bench_relaunch_failures(0), 0);
    }

    // The whole uniform_check path on real kernels: with uniform summation order off, some
    // gfx950 solution for bf16 1000 x 1000 x 7777 sums rows, or columns, in different orders, so
    // the check in direction must fail at least one solution, and with the order off no failure
    // counts as a failed check.
    void expectUsoOffFailsSomeSolution(hipblaslt_uniform_check direction)
    {
        int             device = 0;
        hipDeviceProp_t props;
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
        if(strncmp(props.gcnArchName, "gfx950", 6))
            GTEST_SKIP() << "which solutions fail depends on the gfx950 library";

        Arguments arg{};
        arg.init();
        snprintf(arg.function, sizeof(arg.function), "%s", "matmul");
        arg.a_type = arg.b_type = arg.c_type = arg.d_type = HIP_R_16BF;
        arg.compute_type                                  = HIPBLAS_COMPUTE_32F;
        arg.transA = arg.transB = 'N';
        arg.M[0] = arg.N[0] = arg.lda[0] = arg.ldc[0] = arg.ldd[0] = arg.lde[0] = 1000;
        arg.K[0] = arg.ldb[0] = 7777;
        arg.stride_a[0]       = 1000 * 7777;
        arg.stride_b[0]       = 7777 * 1000;
        arg.stride_c[0] = arg.stride_d[0] = arg.stride_e[0] = 1000 * 1000;
        arg.alpha                                           = 1;
        arg.beta                                            = 0;
        arg.initialization                                  = hipblaslt_initialization::hpl;
        arg.uniform_summation_order                         = 0;
        arg.uniform_check                                   = direction;
        arg.algo_method                                     = 1;
        arg.requested_solution_num                          = -1;
        arg.unit_check                                      = 0;

        const int64_t                  before = hipblaslt_bench_options::verification_failures();
        ::testing::TestPartResultArray results;
        {
            ::testing::ScopedFakeTestPartResultReporter reporter(
                ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                &results);
            testing_matmul(arg);
        }
        const char* expected = direction == hipblaslt_uniform_check::column
                                   ? "uniform_check column failed"
                                   : "uniform_check row failed";

        int uniformFailures = 0;
        for(int i = 0; i < results.size(); i++)
        {
            const auto& r = results.GetTestPartResult(i);
            if(r.failed() && std::string(r.message()).find(expected) != std::string::npos)
                uniformFailures++;
            else
                ADD_FAILURE() << r.message();
        }
        EXPECT_GT(uniformFailures, 0);
        EXPECT_EQ(hipblaslt_bench_options::verification_failures(), before);
    }

    TEST(UniformCheckBench, pre_checkin_UsoOffFailsSomeSolution)
    {
        expectUsoOffFailsSomeSolution(hipblaslt_uniform_check::row);
    }

    TEST(UniformCheckBench, pre_checkin_UsoOffFailsSomeSolutionColumn)
    {
        expectUsoOffFailsSomeSolution(hipblaslt_uniform_check::column);
    }

    // Runs an f32 m x n x 64 uniform_check case whose D has a single line in direction, so nothing
    // is compared, and expects the case to skip with reason rather than pass.
    void expectSingleLineSkips(hipblaslt_uniform_check direction,
                               int64_t                 m,
                               int64_t                 n,
                               const char*             reason)
    {
        Arguments arg{};
        arg.init();
        snprintf(arg.function, sizeof(arg.function), "%s", "matmul");
        arg.a_type = arg.b_type = arg.c_type = arg.d_type = HIP_R_32F;
        arg.compute_type                                  = HIPBLAS_COMPUTE_32F;
        arg.transA = arg.transB = 'N';
        arg.M[0] = arg.lda[0] = arg.ldc[0] = arg.ldd[0] = arg.lde[0] = m;
        arg.N[0]                                                     = n;
        arg.K[0] = arg.ldb[0] = 64;
        arg.stride_a[0]       = m * 64;
        arg.stride_b[0]       = 64 * n;
        arg.stride_c[0] = arg.stride_d[0] = arg.stride_e[0] = m * n;
        arg.alpha                                           = 1;
        arg.beta                                            = 0;
        arg.initialization                                  = hipblaslt_initialization::hpl;
        arg.uniform_summation_order                         = 0;
        arg.uniform_check                                   = direction;
        arg.unit_check                                      = 0;

        const int64_t                  before = hipblaslt_bench_options::verification_failures();
        ::testing::TestPartResultArray results;
        {
            ::testing::ScopedFakeTestPartResultReporter reporter(
                ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                &results);
            testing_matmul(arg);
        }
        ASSERT_EQ(results.size(), 1);
        const auto&       r        = results.GetTestPartResult(0);
        const std::string expected = std::string("uniform_check checked no solution: ") + reason;
        EXPECT_TRUE(r.skipped()) << r.message();
        EXPECT_NE(std::string(r.message()).find(expected), std::string::npos) << r.message();
        EXPECT_EQ(hipblaslt_bench_options::verification_failures(), before);
    }

    TEST(UniformCheckBench, pre_checkin_OneRowSkipsRowCheck)
    {
        expectSingleLineSkips(hipblaslt_uniform_check::row, 1, 64, "M is 1");
    }

    TEST(UniformCheckBench, pre_checkin_OneColumnSkipsColumnCheck)
    {
        expectSingleLineSkips(hipblaslt_uniform_check::column, 64, 1, "N is 1");
    }

    // Runs a 64 x 64 x 64 f32 GEMM with uniform_check in the given direction and one bit of D
    // flipped for the check, expects the check to report exactly that failure, and returns how
    // many checks of D it counted toward --verify_strict.
    int64_t uniform_check_inject_failures(hipblaslt_uniform_check direction, int32_t uso)
    {
        Arguments arg{};
        arg.init();
        snprintf(arg.function, sizeof(arg.function), "%s", "matmul");
        arg.a_type = arg.b_type = arg.c_type = arg.d_type = arg.aux_type = HIP_R_32F;
        arg.compute_type                                                 = HIPBLAS_COMPUTE_32F;
        arg.transA = arg.transB = 'N';
        arg.M[0] = arg.N[0] = arg.K[0] = 64;
        arg.lda[0] = arg.ldb[0] = arg.ldc[0] = arg.ldd[0] = arg.lde[0] = 64;
        arg.stride_a[0] = arg.stride_b[0] = arg.stride_c[0] = arg.stride_d[0] = arg.stride_e[0]
            = 64 * 64;
        arg.alpha                   = 1;
        arg.beta                    = 0;
        arg.unit_check              = 0;
        arg.freivalds               = 0;
        arg.uniform_summation_order = uso;
        arg.uniform_check           = direction;
        arg.uniform_check_inject    = 1;

        const int64_t                  before = hipblaslt_bench_options::verification_failures();
        ::testing::TestPartResultArray failures;
        {
            ::testing::ScopedFakeTestPartResultReporter reporter(
                ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                &failures);
            testing_matmul(arg);
        }
        const char* expected = direction == hipblaslt_uniform_check::column
                                   ? "uniform_check column failed"
                                   : "uniform_check row failed";
        EXPECT_EQ(failures.size(), 1);
        for(int i = 0; i < failures.size(); i++)
            EXPECT_NE(std::string(failures.GetTestPartResult(i).message()).find(expected),
                      std::string::npos)
                << failures.GetTestPartResult(i).message();
        return hipblaslt_bench_options::verification_failures() - before;
    }

    // A uniform_check failure counts toward --verify_strict only with uniform summation order
    // on, which promises that every row, or column, of D is identical.
    TEST(BenchVerify, smoke_UniformCheckColumnFailureCountsWithUniformOrder)
    {
        EXPECT_EQ(uniform_check_inject_failures(hipblaslt_uniform_check::column, 1), 1);
    }

    TEST(BenchVerify, smoke_UniformCheckColumnFailureDoesNotCountWithoutUniformOrder)
    {
        EXPECT_EQ(uniform_check_inject_failures(hipblaslt_uniform_check::column, 0), 0);
    }

    TEST(BenchVerify, smoke_UniformCheckRowFailureCountsWithUniformOrder)
    {
        EXPECT_EQ(uniform_check_inject_failures(hipblaslt_uniform_check::row, 1), 1);
    }

    TEST(BenchVerify, smoke_UniformCheckRowFailureDoesNotCountWithoutUniformOrder)
    {
        EXPECT_EQ(uniform_check_inject_failures(hipblaslt_uniform_check::row, 0), 0);
    }

    TEST(PreswizzledScaleLayout, smoke_rejects_nontransposed_A)
    {
        Arguments arg{};
        arg.init();
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;
        arg.transA              = 'N';
        arg.transB              = 'N';
        arg.M[0]                = 288;
        arg.N[0]                = 32;
        arg.K[0]                = 32;
        arg.lda[0]              = 288;
        arg.ldb[0]              = 32;
        arg.ldc[0] = arg.ldd[0] = 288;
        arg.freivalds           = 0;
        // This NN case used to allocate 512 scale bytes for A and write 2304.
        // Call the shared client entry so removing or moving its guard is observable.
        expect_preswizzled_layout_error(arg, "scaleA=1001 requires transA=T");
    }

    TEST(PreswizzledScaleLayout, smoke_rejects_transposed_B)
    {
        Arguments arg{};
        arg.init();
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;
        arg.transA              = 'T';
        arg.transB              = 'T';
        arg.M[0]                = 32;
        arg.N[0]                = 288;
        arg.K[0]                = 32;
        arg.lda[0]              = 32;
        arg.ldb[0]              = 288;
        arg.ldc[0] = arg.ldd[0] = 32;
        arg.freivalds           = 0;
        // A has its supported orientation, so it cannot mask a missing B check.
        expect_preswizzled_layout_error(arg, "scaleB=1001 requires transB=N");
    }

    // FP4 x FP4 is the one pairing the preswizzled path accepts in any layout, so the
    // non-TN scale generation can only be reached through it.
    void expect_preswizzled_fp4_error(const Arguments& arg, const char* expected)
    {
        try
        {
            auto typed   = arg;
            typed.a_type = typed.b_type = HIP_R_4F_E2M1;
            typed.c_type = typed.d_type = HIP_R_32F;
            typed.compute_type          = HIPBLAS_COMPUTE_32F;
            testing_matmul(typed);
            FAIL() << "Expected " << expected;
        }
        catch(const std::runtime_error& error)
        {
            EXPECT_STREQ(error.what(), expected);
        }
    }

    TEST(PreswizzledScaleLayout, smoke_rejects_partial_k_block_when_k_runs_along_columns)
    {
        Arguments arg{};
        arg.init();
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;
        arg.transA              = 'N'; // A is M-contiguous, so K runs along its columns
        arg.transB              = 'N';
        arg.M[0]                = 64;
        arg.N[0]                = 64;
        arg.K[0]                = 33;
        arg.lda[0]              = 64;
        arg.ldb[0]              = 33;
        arg.ldc[0] = arg.ldd[0] = 64;
        arg.freivalds           = 0;
        // M = 64 emits 66 scales, which divide by kBlocks = 2 and so satisfy the grid
        // check, while the reference indexes a 64 by 2 grid. The shape itself is refused.
        expect_preswizzled_fp4_error(
            arg, "GFX950 scales with K along the columns require K to be a multiple of 32, got 33");
    }

    TEST(PreswizzledScaleLayout, smoke_rejects_short_lda)
    {
        Arguments arg{};
        arg.init();
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;
        // TN, so the orientation guards pass and only the leading dimension is at fault.
        arg.transA = 'T';
        arg.transB = 'N';
        arg.M[0]   = 32;
        arg.N[0]   = 32;
        arg.K[0]   = 64;
        arg.lda[0] = 32; // A_row is K = 64
        arg.ldb[0] = 64;
        arg.ldc[0] = arg.ldd[0] = 32;
        arg.freivalds           = 0;
        expect_preswizzled_layout_error(arg, "MX scales require lda at least the rows stored");
    }

    TEST(PreswizzledScaleLayout, smoke_rejects_short_ldb)
    {
        Arguments arg{};
        arg.init();
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;
        arg.transA              = 'T';
        arg.transB              = 'N';
        arg.M[0]                = 32;
        arg.N[0]                = 32;
        arg.K[0]                = 64;
        arg.lda[0]              = 64; // correct, so it cannot mask a missing B check
        arg.ldb[0]              = 32; // B_row is K = 64
        arg.ldc[0] = arg.ldd[0] = 32;
        arg.freivalds           = 0;
        expect_preswizzled_layout_error(arg, "MX scales require ldb at least the rows stored");
    }

    TEST(FreivaldsMx_pre_checkin, unsupported_transpose_layouts_are_refused)
    {
        Arguments arg{};
        arg.init();
        arg.initialization = hipblaslt_initialization::integer_exact;
        arg.freivalds      = 1;
        arg.batch_count    = 1;
        arg.M[0] = arg.N[0] = 64;
        arg.K[0]            = 256;
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Block_32_UE8M0;
        for(char a : {'N', 'T', 'C'})
            for(char b : {'N', 'T', 'C'})
            {
                arg.transA = a;
                arg.transB = b;
                auto why   = freivalds_unsupported_reason(arg,
                                                        HIPBLASLT_BATCH_MODE_STRIDED,
                                                        false,
                                                        HIP_R_8F_E4M3,
                                                        HIP_R_8F_E5M2,
                                                        HIP_R_32F,
                                                        HIP_R_32F,
                                                        HIP_R_32F);
                if(a == 'T' && b == 'N')
                    EXPECT_TRUE(why.empty()) << why;
                else
                    EXPECT_NE(why.find("transA=T and transB=N"), std::string::npos)
                        << a << b << ": " << why;
            }
    }

    // ----------------------------------------------------------------------------
    // Memory preflight (AIHPBLAS-5352)
    // ----------------------------------------------------------------------------

    // Sets an environment variable for one scope, and then restores the value the run started
    // with, which a CI lane may have set for every test.
    class ScopedVariable
    {
    public:
        ScopedVariable(const char* name, const char* value)
            : m_name(name)
        {
            if(const char* old = std::getenv(name))
                m_saved = old;
            set(value);
        }
        ~ScopedVariable()
        {
            set(m_saved ? m_saved->c_str() : nullptr);
        }
        ScopedVariable(const ScopedVariable&) = delete;
        ScopedVariable& operator=(const ScopedVariable&) = delete;

    private:
        // nullptr unsets the variable.
        void set(const char* value) const
        {
#ifdef _WIN32
            _putenv_s(m_name, value ? value : "");
#else
            if(value)
                setenv(m_name, value, 1);
            else
                unsetenv(m_name);
#endif
        }

        const char*                m_name;
        std::optional<std::string> m_saved;
    };

    // An M x N x K NN GEMM, in and out of the same type, that the CPU reference checks with
    // unit_check.
    Arguments unit_check_case(int64_t m, int64_t n, int64_t k, hipDataType type)
    {
        Arguments arg{};
        arg.init();
        arg.a_type = arg.b_type = arg.c_type = arg.d_type = type;
        arg.initialization                                = hipblaslt_initialization::rand_int;
        arg.unit_check                                    = 1;
        arg.freivalds                                     = 0;
        arg.transA = arg.transB = 'N';
        arg.M[0]                = m;
        arg.N[0]                = n;
        arg.K[0]                = k;
        arg.lda[0]              = m;
        arg.ldb[0]              = k;
        arg.ldc[0] = arg.ldd[0] = m;
        return arg;
    }

    void run_short_unit_check_case()
    {
        static const Arguments arg = unit_check_case(4096, 4096, 16, HIP_R_32F);
        testing_matmul(arg);
    }

    TEST(MatmulMemory_pre_checkin, preflight_stops_a_unit_check_case_that_does_not_fit)
    {
        // The case needs about 384 MiB of host memory. Under a 64 MiB budget the preflight must
        // stop it before any allocation, and under HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP it fails.
        ScopedVariable limit("HIPBLASLT_CLIENT_HOST_MEMORY_LIMIT", "64M");
        ScopedVariable fail("HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP", "1");
        EXPECT_FATAL_FAILURE(run_short_unit_check_case(), MEMORY_SHORTAGE_STRING "this case needs");
    }

    // A pinned host allocation far beyond any host, checked as a test checks its buffers after the
    // memory preflight let its case run.
    void check_impossible_host_allocation()
    {
        HipHostBuffer impossible(HIP_R_8I, size_t(1) << 60);
        CHECK_HOST_ALLOCATION(host_allocation_failure(impossible));
    }

    TEST(MatmulMemory_pre_checkin, failed_allocation_fails_a_pre_checkin_test_by_default)
    {
        ScopedVariable unset("HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP", nullptr);
        EXPECT_FATAL_FAILURE(check_impossible_host_allocation(),
                             MEMORY_SHORTAGE_STRING "could not allocate");
    }

    // A pointer-array f16 GEMM whose batches start at the given element offsets, as in the
    // matmul_batch_offset cases.
    Arguments batch_offset_case(int64_t offset_a, int64_t offset_b, int64_t offset_c)
    {
        Arguments arg = unit_check_case(1024, 1024, 256, HIP_R_16F);
        strcpy(arg.function, "matmul_batch_offset");
        arg.batch_mode     = 1;
        arg.batch_count    = 2;
        arg.batch_offset_a = offset_a;
        arg.batch_offset_b = offset_b;
        arg.batch_offset_c = offset_c;
        arg.batch_offset_d = 4097;
        return arg;
    }

    void run_short_batch_offset_case()
    {
        static const Arguments arg = batch_offset_case(4096, 4097, 4098);
        testing_matmul_batch_offset(arg);
    }

    TEST(MatmulMemory_pre_checkin, preflight_stops_a_batch_offset_case_that_does_not_fit)
    {
        // matmul_batch_offset cases have their own test function; it needs the same preflight.
        // This one needs about 14 MiB of host memory.
        ScopedVariable limit("HIPBLASLT_CLIENT_HOST_MEMORY_LIMIT", "1M");
        ScopedVariable fail("HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP", "1");
        EXPECT_FATAL_FAILURE(run_short_batch_offset_case(),
                             MEMORY_SHORTAGE_STRING "this case needs");
    }

    // A strided grouped GEMM of two problems that the CPU reference checks with unit_check.
    Arguments grouped_unit_check_case()
    {
        Arguments arg    = unit_check_case(256, 144, 32, HIP_R_16F);
        arg.grouped_gemm = 2;
        for(int i = 0; i < arg.grouped_gemm; ++i)
        {
            arg.M[i]   = 256 >> i;
            arg.N[i]   = 144;
            arg.K[i]   = 32;
            arg.lda[i] = arg.ldc[i] = arg.ldd[i] = arg.M[i];
            arg.ldb[i]                           = arg.K[i];
            arg.stride_a[i]                      = arg.M[i] * arg.K[i];
            arg.stride_b[i]                      = arg.K[i] * arg.N[i];
            arg.stride_c[i] = arg.stride_d[i] = arg.M[i] * arg.N[i];
        }
        arg.use_ext = arg.use_ext_setproblem = true;
        arg.algo_method                      = 2;
        return arg;
    }

    TEST(MatmulMemory_pre_checkin, grouped_case_is_not_stopped_by_a_released_host_buffer)
    {
        // hC is released once it has seeded hD_gold. A check that took the released buffer for a
        // failed allocation would stop the case for memory, which fails here rather than skips.
        const int arch = hipblaslt_get_arch();
        if(arch / 100 == 11 || arch / 10 == 120)
            GTEST_SKIP() << "the grouped GEMM cases do not run on this architecture";
        ScopedVariable fail("HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP", "1");
        testing_matmul(grouped_unit_check_case());
        EXPECT_FALSE(IsSkipped());
    }

    TEST(MatmulMemory_pre_checkin, grouped_unit_check_case_runs_without_a_memory_stop)
    {
        // A grouped case allocates and checks its host buffers once per gemm, so a check that
        // misreads an earlier gemm's buffer stops the case for memory. The case needs well under
        // 1 MiB, so any memory stop is a bug, and HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP fails it.
        const int arch = hipblaslt_get_arch();
        if(arch / 100 == 11 || (arch / 100 == 12 && arch / 10 % 10 != 5))
            GTEST_SKIP() << "no grouped GEMM kernels for gfx" << arch;
        Arguments arg    = unit_check_case(127, 129, 127, HIP_R_16F);
        arg.grouped_gemm = 2;
        arg.M[1]         = 129;
        arg.N[1]         = 127;
        arg.K[1]         = 129;
        arg.lda[1]       = arg.M[1];
        arg.ldb[1]       = arg.K[1];
        arg.ldc[1] = arg.ldd[1] = arg.M[1];
        arg.beta                = 2;
        ScopedVariable fail("HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP", "1");
        testing_matmul(arg);
        EXPECT_FALSE(IsSkipped());
    }

    // Runs one case with the estimate check on and returns what it measured.
    MemoryEstimateMeasurement measure_estimate(const Arguments& arg)
    {
        ScopedVariable check("HIPBLASLT_TEST_CHECK_MEMORY_ESTIMATE", "1");
        last_memory_estimate_measurement() = {};
        testing_matmul(arg);
        return last_memory_estimate_measurement();
    }

    TEST(MatmulMemory_pre_checkin, host_estimate_matches_what_a_unit_check_case_uses)
    {
#ifndef __linux__
        GTEST_SKIP() << "the estimate check reads the peak resident memory from /proc";
#endif
        // In the f32 case two 256 MiB host buffers make up the estimate, each with the pool's 20%
        // extra: hD_gold, and hC, whose memory hD_1 then takes. In the f16 case the CPU
        // reference's 1 GiB float copy of A is most of it. The bound on the overestimate keeps
        // the preflight from skipping cases that would fit.
        struct Shape
        {
            const char* name;
            int64_t     m, n, k;
            hipDataType type;
        };
        const Shape shapes[] = {{"f32, 8192 x 8192 x 16", 8192, 8192, 16, HIP_R_32F},
                                {"f16, 16384 x 16 x 16384", 16384, 16, 16384, HIP_R_16F}};
        // TensileLite loads a problem type's kernel library on the first case of that type, and
        // the f16 one raised the peak by about 2 GiB on 96-CU gfx1250. A small case of each type
        // runs first so the measured cases leave that out. It also covers the check skipping
        // the first case in the process.
        for(const Shape& s : shapes)
            testing_matmul(unit_check_case(64, 64, 16, s.type));
        for(const Shape& s : shapes)
        {
            SCOPED_TRACE(s.name);
            auto m = measure_estimate(unit_check_case(s.m, s.n, s.k, s.type));
            if(HasFatalFailure() || IsSkipped())
                return;
            ASSERT_TRUE(m.measured) << "the peak resident memory could not be reset";
            EXPECT_LE(m.used, MemoryEstimateCheck::allowed(m.estimate));
            EXPECT_LE(m.estimate, m.used + m.used / 5 + (size_t(256) << 20))
                << "estimate " << m.estimate << ", used " << m.used;
        }
    }

    TEST(MatmulMemory_pre_checkin, peak_resident_memory_survives_the_estimate_check)
    {
#ifndef __linux__
        GTEST_SKIP() << "the peak resident memory is read from /proc";
#endif
        // The check resets the kernel's peak, which GNU time and getrusage report too. The peak
        // printed at the end of the run still includes memory touched before the reset.
        const size_t   pinned = size_t(1) << 30;
        ScopedVariable no_limit("HIPBLASLT_CLIENT_HOST_MEMORY_LIMIT", nullptr);
        {
            HipHostBuffer touched(HIP_R_8I, pinned);
            ASSERT_EQ(touched.memcheck(), hipSuccess);
        }
        auto before = peak_resident_bytes();
        ASSERT_GE(before.value_or(0), pinned);
        ScopedVariable check("HIPBLASLT_TEST_CHECK_MEMORY_ESTIMATE", "1");
        for(int i = 0; i < 2; i++) // the first check in a process measures nothing
            MemoryEstimateCheck{MemoryEstimateCheck::kMinBytes};
        ASSERT_TRUE(last_memory_estimate_measurement().measured)
            << "the peak resident memory could not be reset";
        // The kernel's resident counts drift by a few MiB, so compare with half the pinned size.
        size_t hwm = 0;
        ASSERT_TRUE(read_self_status("VmHWM:", hwm));
        EXPECT_LT(hwm, *before - pinned / 2);
        EXPECT_GE(peak_resident_bytes().value_or(0), *before - pinned / 2);
    }

    // ----------------------------------------------------------------------------
    // matmul
    // ----------------------------------------------------------------------------

    struct matmul_testing : hipblaslt_test_valid
    {
        void operator()(const Arguments& arg)
        {
            if(!strcmp(arg.function, "matmul"))
                testing_matmul(arg);
            else if(!strcmp(arg.function, "matmul_bad_arg"))
                testing_matmul_bad_arg(arg);
            else if(!strcmp(arg.function, "matmul_batch_offset"))
                testing_matmul_batch_offset(arg);
            else
                FAIL() << "Internal error: Test called with unknown function: " << arg.function;
        }
    };

    struct matmul_test : RocBlasLt_Test<matmul_test, matmul_testing>
    {
        // Filter for which types apply to this suite
        static bool type_filter(const Arguments& arg)
        {
            return type_filter_functor{}(arg);
        }

        // Filter for which functions apply to this suite
        static bool function_filter(const Arguments& arg)
        {
            return !strcmp(arg.function, "matmul") || !strcmp(arg.function, "matmul_bad_arg")
                   || !strcmp(arg.function, "matmul_batch_offset");
        }

        // Google Test name suffix based on parameters
        static std::string name_suffix(const Arguments& arg)
        {
            RocBlasLt_TestName<matmul_test> name(arg.name);

            if(strstr(arg.function, "_bad_arg") != nullptr)
            {
                name << "bad_arg";
            }
            else
            {
                name << hip_datatype_to_string(arg.a_type) << hip_datatype_to_string(arg.b_type)
                     << hip_datatype_to_string(arg.c_type) << hip_datatype_to_string(arg.d_type)
                     << hipblas_computetype_to_string(arg.compute_type);

                if(arg.activation_type != hipblaslt_activation_type::none)
                {
                    name << '_' << hipblaslt_activation_type_to_string(arg.activation_type);
                }

                if(arg.bias_vector)
                {
                    name << "_BIAS" << hipblaslt_bias_source_to_string(arg.bias_source);
                    name << "_" << hip_datatype_to_string(arg.bias_type);
                }

                if(arg.gradient)
                {
                    if(arg.use_e)
                    {
                        name << "_GRAD";
                    }
                }
                else
                {
                    if(arg.use_e)
                    {
                        name << "_AUX";
                        if(arg.aux_type != HIPBLASLT_DATATYPE_INVALID)
                            name << "_" << hip_datatype_to_string(arg.aux_type);
                    }
                }

                name << '_' << (char)std::toupper(arg.transA) << (char)std::toupper(arg.transB);

                name << '_' << arg.M[0] << '_' << arg.N[0] << '_' << arg.K[0] << '_' << arg.alpha
                     << '_' << arg.lda[0] << '_' << arg.ldb[0] << '_' << arg.beta << '_'
                     << arg.ldc[0] << '_' << arg.ldd[0];

                if(arg.use_e)
                {
                    name << '_' << arg.lde[0];
                }

                name << '_' << arg.batch_count;

                if(arg.scaleA == hipblaslt_scaling_format::Scalar)
                    name << "_SA";
                else if(arg.scaleA == hipblaslt_scaling_format::Vector)
                    name << "_SAV";
                else if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT)
                    name << "_SAMX_32_UE8M0_32_8";
                else if(isBlockScaling(arg.scaleA))
                    name << "_SAMX_" << blockSize(arg.scaleA) << "_" << mxScaleFormatName(arg.scaleA);
                else if(isW4A16Scaling(arg.scaleA))
                    name << "_SAG" << w4a16GroupSize(arg.scaleA)
                         << (isW4A16ZeroPoint(arg.scaleA) ? "_ZP" : "")
                         << (arg.int4_encoding ? "_U4" : "_S4");

                if(arg.scaleB == hipblaslt_scaling_format::Scalar)
                    name << "_SB";
                else if(arg.scaleB == hipblaslt_scaling_format::Vector)
                    name << "_SBV";
                else if(arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT)
                    name << "_SBMX_32_UE8M0_32_8";
                else if(isBlockScaling(arg.scaleB))
                    name << "_SBMX_" << blockSize(arg.scaleB) << "_" << mxScaleFormatName(arg.scaleB);

                if(arg.scaleC)
                    name << "_SC";

                if(arg.scaleD)
                    name << "_SD";

                if(arg.scaleE)
                    name << "_SAux";

                if(arg.scaleAlpha_vector)
                    name << "_SAV";

                if(arg.device_scalar_alpha)
                    name << "_DSA";

                if(arg.amaxScaleA)
                    name << "_ASA";

                if(arg.amaxScaleB)
                    name << "_ASB";

                if(arg.amaxD)
                    name << "_AMaxD";

                if(arg.grouped_gemm > 0)
                    name << "_GG" << arg.grouped_gemm;

                if(arg.c_equal_d)
                    name << "_C_EQUAL_D";
                if(arg.bounds_check)
                    name << "_BOUNDS";
                if(arg.timing)
                    name << "_TIMING";
                if(arg.placement[0])
                    name << "_PLACE_" << arg.placement;
                if(arg.integer_exact_pattern[0])
                    name << "_IE_" << arg.integer_exact_pattern;
                if(arg.api_method == kApiMethodGroupedC)
                    name << "_APIGroupedC";
                else if(arg.use_ext || arg.grouped_gemm > 0)
                    name << "_APIExt";
                if(arg.use_ext_setproblem)
                    name << "_APIExtSet";
                if(arg.algo_method == 2)
                    name << "_APIAlgoIndex";
                else if(arg.algo_method == 1)
                    name << "_APIFindAllAlgo";
                if(arg.use_user_args)
                    name << "_UserArgs";
                if(arg.gsu_vector[0])
                    name << "_GSU" << (int)arg.gsu_vector[0];
                if(arg.wgm_vector[0])
                    name << "_WGM" << (int)arg.wgm_vector[0];
            }

            return std::move(name);
        }
    };

    TEST(ClientUniformSummationOrderGrouped, smoke_GroupedSizesAndStridesAdmitCustomKernel)
    {
        if(hipblaslt_get_arch() != 942)
            GTEST_SKIP() << "The mixed FP8/FP16 custom kernel is specific to gfx942";

        Arguments arg{};
        arg.init();
        arg.grouped_gemm = 2;
        for(int i = 0; i < arg.grouped_gemm; ++i)
        {
            arg.M[i]   = 256;
            arg.N[i]   = 144;
            arg.K[i]   = 32;
            arg.lda[i] = arg.ldc[i] = arg.ldd[i] = arg.M[i];
            arg.ldb[i]                           = arg.K[i];
            arg.stride_a[i]                      = arg.M[i] * arg.K[i];
            arg.stride_b[i]                      = arg.K[i] * arg.N[i];
            arg.stride_c[i] = arg.stride_d[i] = arg.M[i] * arg.N[i];
        }
        arg.transA = arg.transB = 'N';
        arg.a_type              = HIP_R_8F_E4M3_FNUZ;
        arg.compute_type        = HIPBLAS_COMPUTE_32F_FAST_16F;
        arg.compute_input_typeA = arg.compute_input_typeB = HIP_R_16F;
        arg.alpha                                         = 2;
        arg.beta                                          = 1;
        arg.bias_vector                                   = true;
        arg.bias_type                                     = HIP_R_32F;
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Scalar;
        arg.initialization      = hipblaslt_initialization::rand_int;
        arg.use_ext = arg.use_ext_setproblem = true;
        arg.algo_method                      = 2;
        arg.uniform_summation_order          = 0;
        arg.unit_check                       = 1;
        arg.iters = arg.cold_iters = 0;

        // A handwritten kernel is refused when uniform order is on. Resolve its
        // index by name because library regeneration can renumber the solutions.
        hipblaslt_local_handle                        lookup;
        std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
        ASSERT_EQ(hipblaslt_ext::getAllAlgos(lookup,
                                             hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM,
                                             HIPBLAS_OP_N,
                                             HIPBLAS_OP_N,
                                             arg.a_type,
                                             arg.b_type,
                                             arg.c_type,
                                             arg.d_type,
                                             arg.compute_type,
                                             candidates),
                  HIPBLAS_STATUS_SUCCESS);
        const std::string kernel
            = "Custom_Cijk_Ailk_Bljk_F8NH_HHS_BH_Bias_GG_AS_SAB_SAV_UserArgs_shortname0_gfx942";
        for(auto& candidate : candidates)
        {
            if(hipblaslt_ext::getSolutionNameFromAlgo(lookup, candidate.algo) == kernel)
            {
                arg.solution_index = hipblaslt_ext::getIndexFromAlgo(candidate.algo);
                break;
            }
        }
        ASSERT_GE(arg.solution_index, 0) << "Required custom kernel is missing: " << kernel;
        testing_matmul(arg);
    }

    TEST_P(matmul_test, matmul)
    {
        SKIP_UNLESS_SELECTED_BY_FILTER();
        RUN_TEST_ON_THREADS_STREAMS(matmul_testing{}(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(matmul_test);

    // ----------------------------------------------------------------------------
    // MX scale layout on the TensileLite path
    // ----------------------------------------------------------------------------

    // HIPBLASLT_USE_ROCROLLER=0 keeps block-scaled problems on TensileLite, where
    // packed scales used to run a HostPreSwizzle kernel and fail the norm check.
    struct tensile_mx_layout_testing : hipblaslt_test_valid
    {
        void operator()(const Arguments& arg)
        {
            test_env::ScopedEnv rocRoller("HIPBLASLT_USE_ROCROLLER", "0");
            testing_matmul(arg);
        }
    };

    struct tensile_mx_layout_test
        : RocBlasLt_Test<tensile_mx_layout_test, tensile_mx_layout_testing>
    {
        static bool type_filter(const Arguments& arg)
        {
            return type_filter_functor{}(arg);
        }

        static bool function_filter(const Arguments& arg)
        {
            return !strcmp(arg.function, "tensile_mx_layout");
        }

        static std::string name_suffix(const Arguments& arg)
        {
            return matmul_test::name_suffix(arg);
        }
    };

    TEST_P(tensile_mx_layout_test, matmul)
    {
        if(GetParam().scaleA == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT)
        {
            tensile_mx_layout_testing{}(GetParam());
            return;
        }

        // Packed scales either find a kernel that reads them, and then must match
        // the reference, or find none. Today every gfx950 kernel for these FP8 and
        // FP4 types is HostPreSwizzle, so they find none.
        ::testing::TestPartResultArray results;
        {
            ::testing::ScopedFakeTestPartResultReporter reporter(
                ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                &results);
            tensile_mx_layout_testing{}(GetParam());
        }
        const bool noKernel
            = results.size() == 1 && results.GetTestPartResult(0).fatally_failed()
              && std::strstr(results.GetTestPartResult(0).message(), "NO solution found!")
                     != nullptr;
        if(noKernel)
            return;
        for(int i = 0; i < results.size(); i++)
        {
            const auto& r = results.GetTestPartResult(i);
            if(r.failed())
                ADD_FAILURE_AT(r.file_name() ? r.file_name() : "", r.line_number()) << r.message();
        }
    }
    INSTANTIATE_TEST_CATEGORIES(tensile_mx_layout_test);

#ifdef HIPBLASLT_USE_ROCROLLER
    // ----------------------------------------------------------------------------
    // rocRoller
    // ----------------------------------------------------------------------------

    struct rocroller_predicate_testing : hipblaslt_test_valid
    {
        void operator()(const Arguments& arg)
        {
            testing_matmul(arg);
        }
    };

    struct rocroller_predicate_test
        : RocBlasLt_Test<rocroller_predicate_test, rocroller_predicate_testing>
    {
        static bool type_filter(const Arguments& arg)
        {
            return type_filter_functor{}(arg);
        }

        static bool function_filter(const Arguments& arg)
        {
            return !strcmp(arg.function, "rocroller_predicate");
        }

        static std::string name_suffix(const Arguments& arg)
        {
            return matmul_test::name_suffix(arg);
        }
    };

    TEST_P(rocroller_predicate_test, unrollXYK)
    {
        // rocRoller has predicates that check the dimensions (M/N/K) must be
        // multiples of the work group sizes. This test set the K dimension
        // to not be a multiple, and thus we shall see failure.
        EXPECT_FATAL_FAILURE(rocroller_predicate_testing{}(GetParam()), "NO solution found!");
    }
    INSTANTIATE_TEST_CATEGORIES(rocroller_predicate_test);
#endif

} // namespace
