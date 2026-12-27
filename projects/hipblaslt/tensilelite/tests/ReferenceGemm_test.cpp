// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/DataTypes.hpp>
#include <TensileLite/Client/hostnumerics/GemmInvocationAdapter.hpp>
#include <TensileLite/Client/hostnumerics/HostNumericsBridge.hpp>
#include <TensileLite/Client/hostnumerics/Reference.hpp>
#include <roc/hostnumerics/sampling.hpp>
#include <roc/hostnumerics/validation.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace
{
    // Element conversions in these tests truncate and wrap, as a C++ cast does.
    constexpr roc::hostnumerics::ScalarConversionOptions truncateAndWrap{
        roc::hostnumerics::IntegerRounding::TowardZero,
        roc::hostnumerics::IntegerOverflow::ModuloWrap};
} // namespace

using namespace TensileLite;
using namespace TensileLite::Client;

namespace
{
    constexpr roc::hostnumerics::GemmBackend requireBlockedExecution
        = roc::hostnumerics::GemmBackend::Blocked;

    constexpr roc::hostnumerics::GemmBackend automaticExecution
        = roc::hostnumerics::GemmBackend::Automatic;

    static_assert(!std::is_default_constructible_v<hostnumerics::TranslatedGemmBatch>);
    static_assert(std::is_nothrow_move_constructible_v<hostnumerics::TranslatedGemmBatch>);
    static_assert(std::is_nothrow_move_assignable_v<hostnumerics::TranslatedGemmBatch>);

    ContractionProblemGemm makePackedProblem(rocisa::DataType typeA,
                                             rocisa::DataType typeB,
                                             rocisa::DataType typeC,
                                             size_t           M,
                                             size_t           N,
                                             size_t           K,
                                             size_t           batches = 1)
    {
        auto problem = ContractionProblemGemm::GEMM_Strides(false,
                                                            false,
                                                            typeA,
                                                            typeB,
                                                            typeC,
                                                            typeC,
                                                            M,
                                                            N,
                                                            K,
                                                            batches,
                                                            M,
                                                            M * K,
                                                            K,
                                                            K * N,
                                                            M,
                                                            M * N,
                                                            M,
                                                            M * N,
                                                            0.0);
        problem.setComputeInputTypeA(typeA);
        problem.setComputeInputTypeB(typeB);
        problem.setAlphaType(typeC);
        problem.setBetaType(typeC);
        return problem;
    }
} // namespace

TEST(ReferenceInvocationAdapter, ZeroOutputOrBatchIsNoOpWithoutBindings)
{
    constexpr std::array<std::array<size_t, 4>, 3> cases{{
        {0, 3, 4, 1},
        {2, 0, 4, 1},
        {2, 3, 4, 0},
    }};
    for(const auto& [m, n, k, batches] : cases)
    {
        SCOPED_TRACE("M=" + std::to_string(m) + ", N=" + std::to_string(n)
                     + ", K=" + std::to_string(k) + ", batches=" + std::to_string(batches));
        auto                    problem = makePackedProblem(rocisa::DataType::Float,
                                         rocisa::DataType::Float,
                                         rocisa::DataType::Float,
                                         m,
                                         n,
                                         k,
                                         batches);
        const ContractionInputs inputs;

        const auto translation = hostnumerics::translateGemmInvocation(
            problem,
            inputs,
            roc::hostnumerics::IndexRange::all(problem.d().totalLogicalElements()),
            roc::hostnumerics::LastDimensionFastest{});
        ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(translation));
        EXPECT_EQ(std::get<hostnumerics::GemmInvocationAdapter>(translation).batchCount(), 0);
        executeReferenceGemm(problem,
                             inputs,
                             roc::hostnumerics::IndexRange::all(problem.d().totalLogicalElements()),
                             roc::hostnumerics::LastDimensionFastest{},
                             automaticExecution);
    }
}

TEST(ReferenceInvocationAdapter, ZeroReductionDoesNotRequireProductOrAddendBindings)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 2, 3, 0);
    std::array<float, 6> output;
    output.fill(-99.0f);
    ContractionInputs inputs;
    inputs.d     = output.data();
    inputs.alpha = std::numeric_limits<float>::quiet_NaN();
    inputs.beta  = 0.0f;

    executeReferenceGemm(problem,
                         inputs,
                         roc::hostnumerics::IndexRange::all(problem.d().totalLogicalElements()),
                         roc::hostnumerics::LastDimensionFastest{},
                         automaticExecution);
    EXPECT_EQ(output, (std::array<float, 6>{}));
}

TEST(ReferenceInvocationAdapter, SampledProductUsesAlphaAfterAccumulatorConversion)
{
    constexpr auto type    = rocisa::DataType::BFloat16;
    auto           problem = makePackedProblem(type, type, type, 1, 2, 1);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);
    problem.setHighPrecisionAccumulate(false);

    // Alpha rounds to zero in bfloat16. Evaluating the product would propagate NaN.
    BFloat16                a(std::numeric_limits<float>::quiet_NaN());
    std::array<BFloat16, 2> b{BFloat16(2), BFloat16(3)};
    std::array<BFloat16, 2> c{BFloat16(5), BFloat16(7)};
    std::array<BFloat16, 2> d{BFloat16(-99), BFloat16(-99)};
    ContractionInputs       inputs(
        &a, b.data(), c.data(), d.data(), std::numeric_limits<float>::denorm_min(), 2.0f);

    executeReferenceGemm(problem, inputs, ReferenceElements::sampled(1), automaticExecution);
    EXPECT_EQ(float(d[0]), 10.0f);
    EXPECT_EQ(float(d[1]), -99.0f);
}

TEST(ReferenceInvocationAdapter, DetachedBatchHasZeroProductBeforeGemm)
{
    constexpr auto    type    = rocisa::DataType::Float;
    auto              problem = makePackedProblem(type, type, type, 1, 1, 1);
    float             a = 2, b = 3, c = 5, d = -99;
    ContractionInputs inputs(&a, &b, &c, &d, 1.0f, 2.0f);
    auto              invocation
        = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
    ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(invocation));
    auto batch = std::get<hostnumerics::GemmInvocationAdapter>(invocation).translateBatch(0);
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslatedGemmBatch>(batch));
    std::get<hostnumerics::TranslatedGemmBatch>(batch).runPostGemmOperationsAndCopyOutputs();
    EXPECT_EQ(d, 10);
}

TEST(ReferenceInvocationAdapter, InvalidAmaxStorageIsAnInvalidDescriptor)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 1, 1, 1);
    problem.setOutputAmaxD(true);
    problem.setAmaxD(rocisa::DataType::Float, true);
    problem.resetTensor(ContractionProblemGemm::TENSOR::AMAXD, rocisa::DataType::Float, {0}, {1});
    float             a = 2, b = 3, c = 0, d = -99, amax = -99;
    ContractionInputs inputs(&a, &b, &c, &d, 1.0f, 0.0f);
    inputs.amaxD           = &amax;
    const auto translation = hostnumerics::translateGemmInvocation(
        problem,
        inputs,
        roc::hostnumerics::IndexRange::all(problem.d().totalLogicalElements()),
        roc::hostnumerics::LastDimensionFastest{});
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslationFailure>(translation));
    const auto& failure = std::get<hostnumerics::TranslationFailure>(translation);
    EXPECT_EQ(failure.code, hostnumerics::TranslationFailureCode::InvalidDescriptor);
    EXPECT_NE(failure.reason.find("storage is too small"), std::string::npos);
    EXPECT_EQ(d, -99);
    EXPECT_EQ(amax, -99);
}

TEST(ReferenceInvocationAdapter, RejectsOutOfBoundsSetBeforeChoosingCompleteOutput)
{
    for(bool outputAmax : {false, true})
    {
        SCOPED_TRACE(outputAmax);
        auto problem = makePackedProblem(
            rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 1, 1, 1);
        problem.setOutputAmaxD(outputAmax);
        if(outputAmax)
            problem.setAmaxD(rocisa::DataType::Float, true);
        float             a = 2, b = 3, c = 0, d = -99, amax = -99;
        ContractionInputs inputs(&a, &b, &c, &d, 1.0f, 0.0f);
        inputs.amaxD = &amax;
        const std::set<size_t> indices{1};
        const auto             translation = hostnumerics::translateGemmInvocation(
            problem, inputs, indices, roc::hostnumerics::LastDimensionFastest{});
        ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslationFailure>(translation));
        EXPECT_EQ(std::get<hostnumerics::TranslationFailure>(translation).code,
                  hostnumerics::TranslationFailureCode::InvalidDescriptor);
        EXPECT_THROW(executeReferenceGemm(problem,
                                          inputs,
                                          indices,
                                          roc::hostnumerics::LastDimensionFastest{},
                                          requireBlockedExecution),
                     std::runtime_error);
        EXPECT_EQ(d, -99);
        EXPECT_EQ(amax, -99);
    }
}

TEST(ReferenceInvocationAdapter, InvalidScalarVariantIsAnInvalidDescriptor)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 1, 1, 1);
    float a = 2, b = 3, c = 0, d = -99;
    for(int argument = 0; argument < 3; ++argument)
    {
        SCOPED_TRACE(argument);
        ContractionInputs         inputs(&a, &b, &c, &d, 1.0f, 0.0f);
        const std::complex<float> invalid(1, 2);
        if(argument == 0)
            inputs.alpha = invalid;
        else if(argument == 1)
            inputs.beta = invalid;
        else
            inputs.activationArgs.push_back(invalid);
        const auto translation = hostnumerics::translateGemmInvocation(
            problem,
            inputs,
            roc::hostnumerics::IndexRange::all(problem.d().totalLogicalElements()),
            roc::hostnumerics::LastDimensionFastest{});
        ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslationFailure>(translation));
        EXPECT_EQ(std::get<hostnumerics::TranslationFailure>(translation).code,
                  hostnumerics::TranslationFailureCode::InvalidDescriptor);
        EXPECT_EQ(d, -99);
    }
}

TEST(ReferenceInvocationAdapter, RejectsUnrepresentableContiguousReferenceOutput)
{
    if(sizeof(size_t) < sizeof(ptrdiff_t))
        GTEST_SKIP() << "size_t cannot express the overflowing extent";
    const size_t m = static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()) + 1;
    ContractionProblemGemm::FreeIndices  freeIndices{{true, 0, 0, 0}, {false, 1, 1, 1}};
    ContractionProblemGemm::BatchIndices batchIndices{{2, 2, 2, 2}};
    ContractionProblemGemm::BoundIndices boundIndices{{1, 0, false, false}};
    TensorOps                            noOperations;
    // Zero strides keep descriptor backing storage tiny while the logical output
    // exceeds the signed extent used by a contiguous reference allocation.
    auto problem = ContractionProblemGemm::FromIndexSizes(freeIndices,
                                                          batchIndices,
                                                          boundIndices,
                                                          {m, 1, 1, 1},
                                                          rocisa::DataType::Float,
                                                          {0, 0, 0},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {0, 0, 0},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {0, 0, 0},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {0, 0, 0},
                                                          noOperations,
                                                          0.0);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);
    float                   a = 2, b = 3, c = 0, d = -99;
    const ContractionInputs inputs(&a, &b, &c, &d, 1.0f, 0.0f);
    const auto              translated = hostnumerics::translateGemmInvocation(
        problem,
        inputs,
        roc::hostnumerics::IndexRange::all(problem.d().totalLogicalElements()),
        roc::hostnumerics::LastDimensionFastest{});
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslationFailure>(translated));
    const auto& error = std::get<hostnumerics::TranslationFailure>(translated);
    EXPECT_EQ(error.code, hostnumerics::TranslationFailureCode::InvalidDescriptor);
    EXPECT_EQ(error.reason,
              "Tensor extent " + std::to_string(m) + " in dimension 0 exceeds ptrdiff_t.");
    EXPECT_EQ(d, -99);
}

TEST(ReferenceInvocationAdapter, UnsupportedScalarTypeIsDistinctFromInvalidValue)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 1, 1, 1);
    problem.setAlphaType(rocisa::DataType::Int8);
    float                   a = 2, b = 3, c = 0, d = -99;
    const ContractionInputs inputs(&a, &b, &c, &d, 1.0f, 0.0f);
    const auto              translated = hostnumerics::translateGemmInvocation(
        problem,
        inputs,
        roc::hostnumerics::IndexRange::all(problem.d().totalLogicalElements()),
        roc::hostnumerics::LastDimensionFastest{});
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslationFailure>(translated));
    EXPECT_EQ(std::get<hostnumerics::TranslationFailure>(translated).code,
              hostnumerics::TranslationFailureCode::UnsupportedDataType);
    EXPECT_EQ(d, -99);
}

TEST(ReferenceInvocationAdapter, NonfiniteIntegerScalarReturnsDescriptorFailure)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Int8, rocisa::DataType::Int8, rocisa::DataType::Int32, 1, 1, 1);
    int8_t     a = 2, b = 3;
    int32_t    c = 0, d = -99;
    const auto expectFailure = [&](const auto& result) {
        ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslationFailure>(result));
        EXPECT_EQ(std::get<hostnumerics::TranslationFailure>(result).code,
                  hostnumerics::TranslationFailureCode::InvalidDescriptor);
        EXPECT_EQ(d, -99);
    };
    for(auto alphaType : {rocisa::DataType::Int32, rocisa::DataType::Float})
    {
        problem.setAlphaType(alphaType);
        for(float alpha : {std::numeric_limits<float>::quiet_NaN(),
                           std::numeric_limits<float>::infinity(),
                           -std::numeric_limits<float>::infinity()})
        {
            const ContractionInputs inputs(&a, &b, &c, &d, alpha, int32_t{0});
            const auto              translated = hostnumerics::translateGemmInvocation(
                problem,
                inputs,
                roc::hostnumerics::IndexRange::all(problem.d().totalLogicalElements()),
                roc::hostnumerics::LastDimensionFastest{});
            if(alphaType == rocisa::DataType::Float)
            {
                ASSERT_TRUE(
                    std::holds_alternative<hostnumerics::GemmInvocationAdapter>(translated));
                expectFailure(
                    std::get<hostnumerics::GemmInvocationAdapter>(translated).translateBatch(0));
            }
            else
                expectFailure(translated);
        }
    }
}

TEST(ReferenceInvocationAdapter, BatchBoundsUseResultsForRecoverableAPIs)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 1, 1, 1);
    float                   a = 2, b = 3, c = 0, d = -99;
    const ContractionInputs inputs(&a, &b, &c, &d, 1.0f, 0.0f);
    auto                    translated = hostnumerics::translateGemmInvocation(
        problem,
        inputs,
        roc::hostnumerics::IndexRange::all(problem.d().totalLogicalElements()),
        roc::hostnumerics::LastDimensionFastest{});
    ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(translated));
    const auto& adapter = std::get<hostnumerics::GemmInvocationAdapter>(translated);
    const auto  batch   = adapter.translateBatch(1);
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslationFailure>(batch));
    EXPECT_EQ(std::get<hostnumerics::TranslationFailure>(batch).code,
              hostnumerics::TranslationFailureCode::InvalidBatchIndex);
    const auto prepared = adapter.prepareFreivalds(1, 0, {});
    EXPECT_TRUE(std::holds_alternative<roc::hostnumerics::FreivaldsPreparationFailure>(prepared));
    EXPECT_THROW(adapter.outputLayout(1), std::runtime_error);
    EXPECT_EQ(d, -99);
}

TEST(ReferenceBlockedBackend, PreservesDoublePrecisionForF64)
{
    const size_t M = 1;
    const size_t N = 1;
    const size_t K = 2;

    auto problem = makePackedProblem(
        rocisa::DataType::Double, rocisa::DataType::Double, rocisa::DataType::Double, M, N, K);

    const double a0 = 1.0 + std::ldexp(1.0, -40);
    const double a1 = 1.0 + std::ldexp(1.0, -41);
    const double b0 = 1.0 + std::ldexp(1.0, -42);
    const double b1 = 1.0 + std::ldexp(1.0, -43);

    std::vector<double> a = {a0, a1};
    std::vector<double> b = {b0, b1};
    std::vector<double> c = {0.0};
    std::vector<double> d = {0.0};

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 1.0, 0.0);
    executeReferenceGemm(problem, inputs, ReferenceElements::all(), requireBlockedExecution);

    const double expected = a0 * b0 + a1 * b1;
    ASSERT_NE(static_cast<double>(static_cast<float>(expected)), expected);
    EXPECT_EQ(d[0], expected);
}

TEST(ReferenceBlockedBackend, AppliesXFloat32OperandMathOpToBothOperands)
{
    const size_t M = 1;
    const size_t N = 1;
    const size_t K = 2;

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
    problem.setF32XdlMathOp(rocisa::DataType::XFloat32);

    std::vector<float> a = {1.234567f, -2.345678f};
    std::vector<float> b = {3.456789f, 4.567891f};
    std::vector<float> c = {0.0f};
    std::vector<float> d = {0.0f};

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    executeReferenceGemm(problem, inputs, ReferenceElements::all(), requireBlockedExecution);

    auto        xf32     = [](float v) { return static_cast<float>(XFloat32(v)); };
    const float expected = xf32(a[0]) * xf32(b[0]) + xf32(a[1]) * xf32(b[1]);
    const float fullF32  = a[0] * b[0] + a[1] * b[1];

    ASSERT_NE(expected, fullF32);
    EXPECT_EQ(d[0], expected);
}

TEST(ReferenceBlockedBackend, DelegatesDenseRuntimeGemm)
{
    const size_t M = 2;
    const size_t N = 2;
    const size_t K = 2;

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
    std::vector<float> a{1, 2, 3, 4};
    std::vector<float> b{5, 6, 7, 8};
    std::vector<float> c(M * N, 1);
    std::vector<float> d(M * N, -99);
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 2.0f, 3.0f);

    executeReferenceGemm(problem, inputs, ReferenceElements::all(), requireBlockedExecution);
    EXPECT_EQ(d, (std::vector<float>{49, 71, 65, 95}));
}

TEST(ReferenceDeviceScalarAlpha, OverridesInlineZero)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 1, 1, 2);
    problem.setUseScaleAlphaVec(1);
    problem.setParams().setDeviceScalarAlpha(true);

    for(const auto backend : {automaticExecution, requireBlockedExecution})
    {
        std::vector<float> a           = {1.0f, 2.0f};
        std::vector<float> b           = {3.0f, 4.0f};
        std::vector<float> c           = {0.0f};
        std::vector<float> d           = {0.0f};
        float              deviceAlpha = 2.0f;
        ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 0.0f, 0.0f);
        inputs.scaleAlphaVec = &deviceAlpha;

        executeReferenceGemm(problem, inputs, ReferenceElements::all(), backend);
        EXPECT_EQ(d[0], 22.0f);
    }
}

TEST(ReferenceDeviceScalarAlpha, ZeroSkipsProductReduction)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 1, 1, 2);
    problem.setUseScaleAlphaVec(1);
    problem.setParams().setDeviceScalarAlpha(true);

    for(const auto backend : {automaticExecution, requireBlockedExecution})
    {
        // NaN operands must not reach D, and absent operands must not be read.
        const float        nan         = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> a           = {nan, nan};
        std::vector<float> b           = {1.0f, 1.0f};
        std::vector<float> c           = {7.0f};
        std::vector<float> d           = {nan};
        float              deviceAlpha = 0.0f;
        ContractionInputs  withNaN(a.data(), b.data(), c.data(), d.data(), 2.0f, 3.0f);
        withNaN.scaleAlphaVec = &deviceAlpha;
        executeReferenceGemm(problem, withNaN, ReferenceElements::all(), backend);
        EXPECT_EQ(d[0], 21.0f);

        ContractionInputs withoutOperands(nullptr, nullptr, c.data(), d.data(), 2.0f, 4.0f);
        withoutOperands.scaleAlphaVec = &deviceAlpha;
        executeReferenceGemm(problem, withoutOperands, ReferenceElements::all(), backend);
        EXPECT_EQ(d[0], 28.0f);
    }
}

TEST(ReferenceBlockedBackend, SupportsAffineLayoutsAndMixedRealStorage)
{
    const size_t M = 2;
    const size_t N = 2;
    const size_t K = 2;

    ContractionProblemGemm::FreeIndices freeIndices{
        {true, 0, 0, 0},
        {false, 1, 1, 1},
    };
    ContractionProblemGemm::BatchIndices batchIndices{{2, 2, 2, 2}};
    ContractionProblemGemm::BoundIndices boundIndices{{1, 0, false, false}};
    TensorOps                            noOperations;
    auto problem = ContractionProblemGemm::FromIndexSizes(freeIndices,
                                                          batchIndices,
                                                          boundIndices,
                                                          {M, N, 1, K},
                                                          rocisa::DataType::Half,
                                                          {2, 7, 20},
                                                          noOperations,
                                                          rocisa::DataType::BFloat16,
                                                          {3, 8, 20},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {4, 9, 20},
                                                          noOperations,
                                                          rocisa::DataType::Double,
                                                          {3, 10, 20},
                                                          noOperations,
                                                          1.0);
    problem.setComputeInputTypeA(rocisa::DataType::Half);
    problem.setComputeInputTypeB(rocisa::DataType::BFloat16);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);

    std::vector<Half> a(problem.a().totalAllocatedElements(), Half(-99));
    a[0] = Half(1);
    a[2] = Half(2);
    a[7] = Half(3);
    a[9] = Half(4);
    std::vector<BFloat16> b(problem.b().totalAllocatedElements(), BFloat16(-99));
    b[0]  = BFloat16(5);
    b[3]  = BFloat16(6);
    b[8]  = BFloat16(7);
    b[11] = BFloat16(8);
    std::vector<float> c(problem.c().totalAllocatedElements(), -99);
    c[0]  = 1;
    c[4]  = 1;
    c[9]  = 1;
    c[13] = 1;
    std::vector<double> d(problem.d().totalAllocatedElements(), -99);

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 2.0f, 3.0f);
    executeReferenceGemm(problem, inputs, ReferenceElements::all(), requireBlockedExecution);
    EXPECT_EQ(d[0], 49);
    EXPECT_EQ(d[3], 71);
    EXPECT_EQ(d[10], 65);
    EXPECT_EQ(d[13], 95);
}

TEST(ReferenceInvocationAdapter, UsesFreeIndexRolesInsteadOfDeclarationOrder)
{
    const size_t M = 2;
    const size_t N = 3;
    const size_t K = 2;

    // The B free index is deliberately declared first. The normalized HostNumerics
    // request must still use the A free index as M and the B free index as N.
    ContractionProblemGemm::FreeIndices freeIndices{
        {false, 1, 1, 1},
        {true, 0, 0, 0},
    };
    ContractionProblemGemm::BatchIndices batchIndices{{2, 2, 2, 2}};
    ContractionProblemGemm::BoundIndices boundIndices{{1, 0, false, false}};
    TensorOps                            noOperations;
    auto problem = ContractionProblemGemm::FromIndexSizes(freeIndices,
                                                          batchIndices,
                                                          boundIndices,
                                                          {M, N, 1, K},
                                                          rocisa::DataType::Float,
                                                          {1, M, M * K},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, K, K * N},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, M, M * N},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, M, M * N},
                                                          noOperations,
                                                          0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);

    std::vector<float> a{1, 2, 3, 4};
    std::vector<float> b{5, 6, 7, 8, 9, 10};
    std::vector<float> c(M * N, 0);
    std::vector<float> d(M * N, -99);
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{23, 34, 31, 46, 39, 58}));
}

TEST(ReferenceInvocationAdapter, UsesIndependentCAndDIndexMappings)
{
    const size_t M = 2;
    const size_t N = 3;
    const size_t K = 2;

    // C is [N,M] while D is [M,N]. FreeIndex::c and FreeIndex::d are
    // independent descriptor dimensions even though both normalize to [M,N].
    ContractionProblemGemm::FreeIndices freeIndices{
        {true, 0, 1, 0},
        {false, 1, 0, 1},
    };
    ContractionProblemGemm::BatchIndices batchIndices{{2, 2, 2, 2}};
    ContractionProblemGemm::BoundIndices boundIndices{{1, 0, false, false}};
    TensorOps                            noOperations;
    auto problem = ContractionProblemGemm::FromIndexSizes(freeIndices,
                                                          batchIndices,
                                                          boundIndices,
                                                          {M, N, 1, K},
                                                          rocisa::DataType::Float,
                                                          {1, M, M * K},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, K, K * N},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, N, M * N},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, M, M * N},
                                                          noOperations,
                                                          1.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);

    std::vector<float> a{1, 2, 3, 4};
    std::vector<float> b{5, 6, 7, 8, 9, 10};
    std::vector<float> c{100, 200, 300, 400, 500, 600};
    std::vector<float> d(M * N, -99);
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 1.0f);

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{123, 434, 231, 546, 339, 658}));
}

TEST(ReferenceInvocationAdapter, RejectsUnknownScaleABMode)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 1, 1, 1);
    problem.setUseScaleAB("Unknown");

    std::vector<float> a{1};
    std::vector<float> b{1};
    std::vector<float> c{0};
    std::vector<float> d{-99};
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);

    const auto translation
        = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslationFailure>(translation));
    EXPECT_EQ(std::get<hostnumerics::TranslationFailure>(translation).code,
              hostnumerics::TranslationFailureCode::InvalidScaleConfiguration);
}

TEST(ReferenceBlockedBackend, DoesNotChangeHalfAccumulatorSemantics)
{
    const size_t K       = 64;
    auto         problem = makePackedProblem(
        rocisa::DataType::Half, rocisa::DataType::Half, rocisa::DataType::Half, 1, 1, K);
    std::vector<Half> a(K, Half(0.1f));
    std::vector<Half> b(K, Half(0.1f));
    std::vector<Half> c(1, Half(0));
    std::vector<Half> d(1, Half(-99));
    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), Half(1), Half(0));

    executeReferenceGemm(problem, inputs, ReferenceElements::all(), requireBlockedExecution);
    Half expected = Half(0);
    for(size_t reduction = 0; reduction < K; ++reduction)
        expected = Half(expected + Half(a[reduction] * b[reduction]));
    EXPECT_EQ(d[0], expected);
}

TEST(ReferenceGemmSelection, HandlesSparseHalfRequestsWithBlockedExecution)
{
    const size_t M       = 1;
    const size_t N       = 10;
    const size_t K       = 64;
    auto         problem = makePackedProblem(
        rocisa::DataType::Half, rocisa::DataType::Half, rocisa::DataType::Half, M, N, K);
    std::vector<Half> a(M * K, Half(0.1f));
    std::vector<Half> b(K * N, Half(0.1f));
    std::vector<Half> c(M * N, Half(0));
    std::vector<Half> d(M * N, Half(-99));
    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), Half(1), Half(0));

    Half  stepwiseExpected      = Half(0);
    float fullPrecisionExpected = 0;
    for(size_t reduction = 0; reduction < K; ++reduction)
    {
        stepwiseExpected = Half(stepwiseExpected + Half(a[reduction] * b[reduction]));
        fullPrecisionExpected
            += static_cast<float>(a[reduction]) * static_cast<float>(b[reduction]);
    }
    ASSERT_NE(stepwiseExpected, Half(fullPrecisionExpected));

    SolveGemmCPU(problem, inputs, ReferenceElements::sampled(1));
    EXPECT_EQ(d[0], stepwiseExpected);
    for(size_t index = 1; index < d.size(); ++index)
        EXPECT_EQ(d[index], Half(-99)) << "index=" << index;
}

TEST(ReferenceGemmSelection, ZeroRequestedElementsUsesSelectAllPolicy)
{
    const size_t M       = 1;
    const size_t N       = 2;
    const size_t K       = 64;
    auto         problem = makePackedProblem(
        rocisa::DataType::Half, rocisa::DataType::Half, rocisa::DataType::Half, M, N, K);
    std::vector<Half> a(M * K, Half(0.1f));
    std::vector<Half> b(K * N, Half(0.1f));
    std::vector<Half> c(M * N, Half(0));
    std::vector<Half> d(M * N, Half(-99));
    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), Half(1), Half(0));

    Half  stepwiseExpected      = Half(0);
    float fullPrecisionExpected = 0;
    for(size_t reduction = 0; reduction < K; ++reduction)
    {
        stepwiseExpected = Half(stepwiseExpected + Half(a[reduction] * b[reduction]));
        fullPrecisionExpected
            += static_cast<float>(a[reduction]) * static_cast<float>(b[reduction]);
    }
    ASSERT_NE(stepwiseExpected, Half(fullPrecisionExpected));

    SolveGemmCPU(problem, inputs, ReferenceElements::all());
    EXPECT_EQ(d, std::vector<Half>(M * N, stepwiseExpected));
}

TEST(ReferenceGemmSelection, UsesBlockedForSparseFloatValidation)
{
    const size_t M                  = 384;
    const size_t N                  = 384;
    const size_t K                  = 32;
    const size_t elementsToValidate = 128;
    auto         problem            = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
    std::vector<float> a(M * K, 1.0f);
    std::vector<float> b(K * N, 1.0f);
    std::vector<float> c(M * N, 0.0f);
    std::vector<float> d(M * N, -99.0f);
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);

    SolveGemmCPU(problem, inputs, ReferenceElements::sampled(elementsToValidate));

    const auto selection
        = roc::hostnumerics::primeIndexRange({.logicalElements = problem.d().totalLogicalElements(),
                                              .requestedElements = elementsToValidate});
    const std::vector<size_t> selected = selection.indices();
    ASSERT_EQ(selected.size(), elementsToValidate);

    std::vector<bool> expectedWritten(M * N, false);
    for(const size_t index : selected)
    {
        expectedWritten[index] = true;
        EXPECT_EQ(d[index], static_cast<float>(K)) << "index=" << index;
    }
    size_t written = 0;
    for(size_t index = 0; index < d.size(); ++index)
    {
        if(d[index] != -99.0f)
        {
            EXPECT_TRUE(expectedWritten[index]) << "index=" << index;
            ++written;
        }
    }
    EXPECT_EQ(written, selected.size());

    std::vector<float> observedSelected;
    observedSelected.reserve(selected.size());
    std::vector<float> expectedSelected(selected.size(), static_cast<float>(K));
    for(const size_t index : selected)
        observedSelected.push_back(d[index]);
    const auto selectedLayout = roc::hostnumerics::Layout::contiguousLastDimensionFastest(
        roc::hostnumerics::Shape{selected.size()});
    const auto matching
        = roc::hostnumerics::compare(roc::hostnumerics::Tensor::copyNativeStorage<float>(
                                         selectedLayout, std::span<const float>(observedSelected)),
                                     roc::hostnumerics::Tensor::copyNativeStorage<float>(
                                         selectedLayout, std::span<const float>(expectedSelected)),
                                     {});
    ASSERT_TRUE(matching.passed());

    observedSelected[selected.size() / 2] += 1.0f;
    const auto injectedFailure
        = roc::hostnumerics::compare(roc::hostnumerics::Tensor::copyNativeStorage<float>(
                                         selectedLayout, std::span<const float>(observedSelected)),
                                     roc::hostnumerics::Tensor::copyNativeStorage<float>(
                                         selectedLayout, std::span<const float>(expectedSelected)),
                                     {});
    EXPECT_FALSE(injectedFailure.passed());
    EXPECT_EQ(injectedFailure.mismatches, 1);
}

TEST(ReferenceIndexRange, ComputesPrimeStrideSubset)
{
    const size_t M = 4;
    const size_t N = 3;
    const size_t K = 2;

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);

    std::vector<float> a(M * K, 1.0f);
    std::vector<float> b(K * N, 1.0f);
    std::vector<float> c(M * N, 0.0f);
    std::vector<float> d(M * N, -99.0f);

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    const auto        selection = referenceIndexRange(problem.d(), ReferenceElements::sampled(3));
    executeReferenceGemm(problem, inputs, selection, roc::hostnumerics::GemmBackend::Automatic);

    for(size_t index = 0; index < d.size(); ++index)
    {
        const bool expectedToBeWritten = index == 0 || index == 5 || index == 10;
        EXPECT_EQ(d[index], expectedToBeWritten ? 2.0f : -99.0f) << "index=" << index;
    }
}

TEST(ReferenceEpilogueComposition, AppliesScaleCDOutsideMatmul)
{
    const size_t M = 2;
    const size_t N = 2;
    const size_t K = 1;

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
    problem.setUseScaleCD(true);
    problem.setScaleC(rocisa::DataType::Float);
    problem.setScaleD(rocisa::DataType::Float);

    std::vector<float> a{1, 2};
    std::vector<float> b{3, 4};
    std::vector<float> c(M * N, 1);
    std::vector<float> d(M * N, -99);
    float              scaleC = 2;
    float              scaleD = 3;

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.5f);
    inputs.scaleC = &scaleC;
    inputs.scaleD = &scaleD;

    auto invocation
        = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
    ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(invocation));
    auto adapter = std::move(std::get<hostnumerics::GemmInvocationAdapter>(invocation));
    auto batch   = adapter.translateBatch(0);
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslatedGemmBatch>(batch));
    auto translated = std::move(std::get<hostnumerics::TranslatedGemmBatch>(batch));

    translated.runGemm(roc::hostnumerics::GemmBackend::Automatic);
    translated.runPostGemmOperationsAndCopyOutputs();
    EXPECT_EQ(d, (std::vector<float>{12, 21, 15, 27}));
}

TEST(ReferenceStandaloneEpilogue, HandlesEAndAmaxScaleAndGate)
{
    const size_t M = 2;
    const size_t N = 2;
    const size_t K = 1;

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
    problem.setUseBias(1);
    problem.setBias(rocisa::DataType::Float, M, M);
    problem.setUseE(true);
    problem.setE(rocisa::DataType::Float, problem.d().sizes(), problem.d().strides(), true);
    problem.setOutputAmaxD(true);
    problem.setAmaxD(rocisa::DataType::Float, true);
    problem.setUseScaleCD(true);
    problem.setScaleC(rocisa::DataType::Float);
    problem.setScaleD(rocisa::DataType::Float);
    problem.setUseGateResidual(true);
    problem.setGateResidual(rocisa::DataType::Float, problem.d().sizes(), problem.d().strides());
    problem.setActivationType(ActivationType::Relu);

    std::vector<float> a{1, 2};
    std::vector<float> b{3, 4};
    std::vector<float> c(M * N, 1);
    std::vector<float> d(M * N, -99);
    std::vector<float> e(M * N, -99);
    std::vector<float> bias{1, -10};
    std::vector<float> gate{0.5f, 2.0f, -1.0f, 0.25f};
    float              scaleC = 2;
    float              scaleD = 3;
    float              amaxD  = 0;

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.5f);
    inputs.e            = e.data();
    inputs.bias         = bias.data();
    inputs.scaleC       = &scaleC;
    inputs.scaleD       = &scaleD;
    inputs.gateResidual = gate.data();
    inputs.amaxD        = &amaxD;

    executeReferenceGemm(problem, inputs, ReferenceElements::all(), requireBlockedExecution);
    EXPECT_EQ(e, (std::vector<float>{5, -3, 6, -1}));
    EXPECT_EQ(d, (std::vector<float>{8, 2, -19, 0.25f}));
    EXPECT_EQ(amaxD, 6);
}

TEST(ReferenceStandaloneEpilogue, CompletesDForPartialAmax)
{
    const size_t M = 2;
    const size_t N = 2;
    const size_t K = 1;

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
    problem.setOutputAmaxD(true);
    problem.setAmaxD(rocisa::DataType::Float, true);

    std::vector<float> a{1, 2};
    std::vector<float> b{1, 10};
    std::vector<float> c(M * N, 0);
    std::vector<float> d(M * N, -99);
    float              amaxD = 0;

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.amaxD = &amaxD;

    executeReferenceGemm(
        problem, inputs, ReferenceElements::sampled(2), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{1, 2, 10, 20}));
    EXPECT_EQ(amaxD, 20);
}

TEST(ReferenceStandaloneEpilogue, AccumulatesAmaxAcrossStridedBatches)
{
    auto problem = ContractionProblemGemm::GEMM_Strides(false,
                                                        false,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        1,
                                                        2,
                                                        1,
                                                        2,
                                                        1,
                                                        1,
                                                        1,
                                                        2,
                                                        1,
                                                        2,
                                                        1,
                                                        2,
                                                        0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);
    problem.setOutputAmaxD(true);
    problem.setAmaxD(rocisa::DataType::Float, true);

    std::vector<float> a{10, 1};
    std::vector<float> b{1, 2, 2, 3};
    std::vector<float> c(4, 0);
    std::vector<float> d(4, -99);
    float              amaxD = 999;

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.amaxD = &amaxD;

    executeReferenceGemm(
        problem, inputs, ReferenceElements::sampled(1), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{10, 20, 2, 3}));
    EXPECT_EQ(amaxD, 20);
}

TEST(ReferenceStandaloneEpilogue, HandlesGradientAuxiliaryInput)
{
    const size_t M = 2;
    const size_t N = 1;
    const size_t K = 1;

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
    problem.setUseE(true);
    problem.setE(rocisa::DataType::Float, problem.d().sizes(), problem.d().strides());
    problem.setUseGradient(true);
    problem.setActivationType(ActivationType::Relu);

    std::vector<float> a{10, 20};
    std::vector<float> b{1};
    std::vector<float> c(M * N, 0);
    std::vector<float> d(M * N, -99);
    std::vector<float> e{-1, 2};

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.e = e.data();

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{0, 40}));
    problem.setActivationType(ActivationType::DRelu);
    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{0, 20}));
    EXPECT_EQ(e, (std::vector<float>{-1, 2}));
}

TEST(ReferenceStandaloneEpilogue, UsesZeroAuxiliaryWhenGradientEIsDisabled)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 2, 1, 1);
    problem.setUseGradient(true);
    problem.setActivationType(ActivationType::Relu);

    std::vector<float> a{10, 20};
    std::vector<float> b{1};
    std::vector<float> c(2, 0);
    std::vector<float> d(2, -99);
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{0, 0}));
}

TEST(ReferenceStandaloneEpilogue, HandlesGradientBiasReduction)
{
    const size_t M = 2;
    const size_t N = 2;
    const size_t K = 1;

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
    problem.setUseE(true);
    problem.setE(rocisa::DataType::Float, problem.d().sizes(), problem.d().strides());
    problem.setUseGradient(true);
    problem.setActivationType(ActivationType::Relu);
    problem.setUseBias(1);
    problem.setBias(rocisa::DataType::Float, M, M, true, ContractionProblemGemm::D, 0);

    std::vector<float> a{1, 2};
    std::vector<float> b{3, 4};
    std::vector<float> c(M * N, 0);
    std::vector<float> d(M * N, -99);
    std::vector<float> e(M * N, 1);
    std::vector<float> bias(M, 0);

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.e    = e.data();
    inputs.bias = bias.data();

    executeReferenceGemm(
        problem, inputs, ReferenceElements::sampled(2), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{3, 6, 4, 8}));
    EXPECT_EQ(bias, (std::vector<float>{7, 14}));
}

TEST(ReferenceStandaloneEpilogue, WritesPointerArrayGradientBiasOutputs)
{
    const size_t M       = 2;
    const size_t N       = 1;
    const size_t K       = 1;
    const size_t batches = 2;
    auto         problem = ContractionProblemGemm::GEMM_Strides(false,
                                                        false,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        M,
                                                        N,
                                                        K,
                                                        batches,
                                                        M,
                                                        M * K,
                                                        K,
                                                        K * N,
                                                        M,
                                                        M * N,
                                                        M,
                                                        M * N,
                                                        0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);
    problem.setUseGradient(true);
    problem.setUseBias(1);
    problem.setBias(
        rocisa::DataType::Float, M, M, true, ContractionProblemGemm::A, /*factorDim=*/0);

    std::vector<float> a0{1, 2};
    std::vector<float> a1{3, 4};
    std::vector<float> b0{1};
    std::vector<float> b1{1};
    std::vector<float> c0(M * N, 0);
    std::vector<float> c1(M * N, 0);
    std::vector<float> d0(M * N, -99);
    std::vector<float> d1(M * N, -99);
    std::vector<float> bias0(M, 0);
    std::vector<float> bias1(M, 0);
    const void*        batchA[]    = {a0.data(), a1.data()};
    const void*        batchB[]    = {b0.data(), b1.data()};
    const void*        batchC[]    = {c0.data(), c1.data()};
    void*              batchD[]    = {d0.data(), d1.data()};
    const void*        batchBias[] = {bias0.data(), bias1.data()};

    ContractionInputs inputs(nullptr, nullptr, nullptr, nullptr, 1.0f, 0.0f);
    inputs.batchA    = batchA;
    inputs.batchB    = batchB;
    inputs.batchC    = batchC;
    inputs.batchD    = batchD;
    inputs.batchBias = batchBias;

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d0, a0);
    EXPECT_EQ(d1, a1);
    EXPECT_EQ(bias0, a0);
    EXPECT_EQ(bias1, a1);
}

TEST(ReferenceStandaloneEpilogue, SamplesGradientBiasSourceA)
{
    const size_t M = 2;
    const size_t N = 3;
    const size_t K = 2;

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
    problem.setUseGradient(true);
    problem.setUseBias(1);
    problem.setBias(
        rocisa::DataType::Float, M, M, true, ContractionProblemGemm::A, /*factorDim=*/0);

    auto               a = std::shared_ptr<float[]>(new float[]{1, 2, 3, 4, -99, -99});
    std::vector<float> b(K * N, 1);
    std::vector<float> c(M * N, 0);
    std::vector<float> bias(M, 0);

    hostnumerics::CpuGemmInputs inputs(a.get(), b.data(), c.data(), a.get(), 0.0f, 0.0f);
    inputs.storageA = {a, M * N * sizeof(float), rocisa::DataType::Float};
    inputs.bias     = bias.data();

    executeReferenceGemm(
        problem, inputs, ReferenceElements::sampled(2), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(std::vector<float>(a.get(), a.get() + M * N),
              (std::vector<float>{0, 2, 3, 0, -99, -99}));
    EXPECT_EQ(bias, (std::vector<float>{4, 6}));
}

TEST(ReferenceStandaloneEpilogue, SamplesGradientBiasSourceB)
{
    const size_t M = 2;
    const size_t N = 3;
    const size_t K = 2;

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
    problem.setUseGradient(true);
    problem.setUseBias(1);
    problem.setBias(
        rocisa::DataType::Float, N, N, true, ContractionProblemGemm::B, /*factorDim=*/1);

    std::vector<float> a(M * K, 1);
    auto               b = std::shared_ptr<float[]>(new float[]{1, 2, 3, 4, 5, 6});
    std::vector<float> c(M * N, 0);
    std::vector<float> bias(N, 0);

    hostnumerics::CpuGemmInputs inputs(a.data(), b.get(), c.data(), b.get(), 0.0f, 0.0f);
    inputs.storageB = {b, M * N * sizeof(float), rocisa::DataType::Float};
    inputs.bias     = bias.data();

    executeReferenceGemm(
        problem, inputs, ReferenceElements::sampled(2), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(std::vector<float>(b.get(), b.get() + M * N), (std::vector<float>{0, 2, 3, 0, 5, 6}));
    EXPECT_EQ(bias, (std::vector<float>{3, 7, 11}));
}

TEST(ReferenceStandaloneEpilogue, PreservesSharedFactorAxisWhenMEqualsN)
{
    const size_t M = 2;
    const size_t N = 2;
    const size_t K = 1;

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
    problem.setUseBias(1);
    problem.setBias(rocisa::DataType::Float, N, N, false, ContractionProblemGemm::D, 1);
    problem.setUseScaleAlphaVec(1);
    problem.setScaleAlphaVec(rocisa::DataType::Float, N, 1);

    std::vector<float> a{1, 2};
    std::vector<float> b{3, 4};
    std::vector<float> c(M * N, 0);
    std::vector<float> d(M * N, -99);
    std::vector<float> bias{1, 2};
    std::vector<float> scaleAlpha{10, 100};

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.bias          = bias.data();
    inputs.scaleAlphaVec = scaleAlpha.data();

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{31, 61, 402, 802}));
}

TEST(ReferenceStandaloneEpilogue, PreservesPartialIndices)
{
    const size_t M = 2;
    const size_t N = 2;
    const size_t K = 1;

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
    problem.setUseE(true);
    problem.setE(rocisa::DataType::Float, problem.d().sizes(), problem.d().strides(), true);

    std::vector<float> a{1, 2};
    std::vector<float> b{3, 4};
    std::vector<float> c(M * N, 0);
    std::vector<float> d(M * N, -99);
    std::vector<float> e(M * N, -99);
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.e = e.data();

    executeReferenceGemm(
        problem, inputs, ReferenceElements::sampled(2), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{3, -99, 4, -99}));
    EXPECT_EQ(e, (std::vector<float>{3, -99, 4, -99}));
}

TEST(ReferenceGemmSelection, UsesBlockedForInt32Accumulation)
{
    const size_t M = 2;
    const size_t N = 1;
    const size_t K = 2;

    auto problem = makePackedProblem(
        rocisa::DataType::Int8, rocisa::DataType::Int8, rocisa::DataType::Int32, M, N, K);

    std::vector<int8_t>  a{1, 2, 3, 4};
    std::vector<int8_t>  b{5, 6};
    std::vector<int32_t> c(M * N, 0);
    std::vector<int32_t> d(M * N, -99);

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), int32_t(1), int32_t(0));
    SolveGemmCPU(problem, inputs, ReferenceElements::all());
    EXPECT_EQ(d, (std::vector<int32_t>{23, 34}));
}

TEST(ReferenceGemmSelection, UsesBlockedAcrossPartiallySelectedBatches)
{
    constexpr size_t K       = 8192;
    auto             problem = ContractionProblemGemm::GEMM_Strides(false,
                                                        false,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        1,
                                                        1,
                                                        K,
                                                        2,
                                                        1,
                                                        K,
                                                        K,
                                                        K,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);

    std::vector<float> a(2 * K, 1.0f);
    std::vector<float> b(2 * K, 1.0f);
    std::vector<float> c(2, 0.0f);
    std::vector<float> d(2, -99.0f);
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);

    executeReferenceGemm(problem, inputs, ReferenceElements::sampled(1), automaticExecution);
    EXPECT_EQ(d, (std::vector<float>{static_cast<float>(K), -99.0f}));
}

TEST(ReferenceRuntimeGemm, SaturatesInt8Destination)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Int8, rocisa::DataType::Int8, rocisa::DataType::Int8, 1, 4, 1);
    problem.setAlphaType(rocisa::DataType::Int32);
    problem.setBetaType(rocisa::DataType::Int32);

    std::vector<int8_t> a{100};
    std::vector<int8_t> b{2, -2, 1, -1};
    std::vector<int8_t> c(4, 0);
    std::vector<int8_t> d(4, 0);

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), int32_t(1), int32_t(0));
    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<int8_t>{127, -128, 100, -100}));
}

TEST(ReferenceStandaloneEpilogue, SaturatesInt8Destination)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Int8, rocisa::DataType::Int8, rocisa::DataType::Int8, 1, 1, 1);
    problem.setAlphaType(rocisa::DataType::Int32);
    problem.setBetaType(rocisa::DataType::Int32);
    problem.setUseE(true);
    problem.setE(rocisa::DataType::Int8, problem.d().sizes(), problem.d().strides(), true);

    std::vector<int8_t> a{100};
    std::vector<int8_t> b{2};
    std::vector<int8_t> c{0};
    std::vector<int8_t> d{0};
    std::vector<int8_t> e{0};

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), int32_t(1), int32_t(0));
    inputs.e = e.data();
    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d[0], 127);
}

TEST(ReferenceBlockedBackend, SupportsMirroredBoundIndex)
{
    const size_t M     = 2;
    const size_t N     = 1;
    const size_t K     = 2;
    const size_t batch = 1;

    ContractionProblemGemm::FreeIndices freeIndices{
        {true, 0, 0, 0},
        {false, 1, 1, 1},
    };
    ContractionProblemGemm::BatchIndices batchIndices{{2, 2, 2, 2}};
    ContractionProblemGemm::BoundIndices boundIndices{{1, 0, true, false}};
    TensorOps                            noOperations;
    auto problem = ContractionProblemGemm::FromIndexSizes(freeIndices,
                                                          batchIndices,
                                                          boundIndices,
                                                          {M, N, batch, K},
                                                          rocisa::DataType::Float,
                                                          {1, M, M * K},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, K, K * N},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, M, M * N},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, M, M * N},
                                                          noOperations,
                                                          0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);

    std::vector<float> a{1, 2, 3, 4};
    std::vector<float> b{5, 6};
    std::vector<float> c(M * N, 0);
    std::vector<float> d(M * N, -99);
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);

    executeReferenceGemm(problem, inputs, ReferenceElements::all(), requireBlockedExecution);
    EXPECT_EQ(d, (std::vector<float>{21, 32}));
}

TEST(ReferenceRuntimeGemm, MirrorsBlockScalesWithTheBoundIndex)
{
    const size_t                        K = 32;
    ContractionProblemGemm::FreeIndices freeIndices{
        {true, 0, 0, 0},
        {false, 1, 1, 1},
    };
    ContractionProblemGemm::BatchIndices batchIndices{{2, 2, 2, 2}};
    ContractionProblemGemm::BoundIndices boundIndices{{1, 0, true, false}};
    TensorOps                            noOperations;
    auto problem = ContractionProblemGemm::FromIndexSizes(freeIndices,
                                                          batchIndices,
                                                          boundIndices,
                                                          {1, 1, 1, K},
                                                          rocisa::DataType::Float8,
                                                          {1, 1, K},
                                                          noOperations,
                                                          rocisa::DataType::Float8,
                                                          {1, K, K},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, 1, 1},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, 1, 1},
                                                          noOperations,
                                                          0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float8);
    problem.setComputeInputTypeB(rocisa::DataType::Float8);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);
    problem.setMXScaleA(rocisa::DataType::E8, 8);
    problem.setMXScaleB(rocisa::DataType::E8, 8);

    std::vector<Float8> a(K);
    std::vector<Float8> b(K, Float8(1.0f));
    for(size_t reduction = 0; reduction < K; ++reduction)
        a[reduction] = Float8(static_cast<float>(reduction / 8 + 1));
    std::vector<float>         c{0};
    std::vector<float>         d{-99};
    std::vector<E8>            scaleA(problem.mxsa().totalAllocatedElements(), E8(1.0f));
    std::vector<E8>            scaleB(problem.mxsb().totalAllocatedElements(), E8(1.0f));
    std::vector<int64_t>       scaleCoordinate(problem.mxsa().dimensions(), 0);
    const std::array<float, 4> scales{1, 2, 4, 8};
    for(size_t block = 0; block < scales.size(); ++block)
    {
        scaleCoordinate[1]                            = static_cast<int64_t>(block);
        scaleA[problem.mxsa().index(scaleCoordinate)] = E8(scales[block]);
    }

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.mxsa = scaleA.data();
    inputs.mxsb = scaleB.data();
    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d[0], 392);
}

TEST(ReferenceRuntimeGemm, HandlesPointerArrayBatches)
{
    const size_t M       = 2;
    const size_t N       = 1;
    const size_t K       = 1;
    const size_t batches = 2;

    auto problem = ContractionProblemGemm::GEMM_Strides(false,
                                                        false,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        M,
                                                        N,
                                                        K,
                                                        batches,
                                                        M,
                                                        M * K,
                                                        K,
                                                        K * N,
                                                        M,
                                                        M * N,
                                                        M,
                                                        M * N,
                                                        0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);
    problem.setUseBias(1);
    problem.setBias(rocisa::DataType::Float, M, M);
    problem.setUseGateResidual(true);
    problem.setGateResidual(rocisa::DataType::Float, problem.d().sizes(), problem.d().strides());

    std::vector<float> a0{-99, 1, 2};
    std::vector<float> a1{-99, 4, 5};
    std::vector<float> b0{-99, 3};
    std::vector<float> b1{-99, 2};
    std::vector<float> c0{-99, 0, 0};
    std::vector<float> c1{-99, 0, 0};
    std::vector<float> d0{-99, -99, -99};
    std::vector<float> d1{-99, -99, -99};
    std::vector<float> bias0{1, 2};
    std::vector<float> bias1{3, 4};
    std::vector<float> gate0{1, 1};
    std::vector<float> gate1{2, 2};
    const void*        batchA[]    = {a0.data(), a1.data()};
    const void*        batchB[]    = {b0.data(), b1.data()};
    const void*        batchC[]    = {c0.data(), c1.data()};
    void*              batchD[]    = {d0.data(), d1.data()};
    const void*        batchBias[] = {bias0.data(), bias1.data()};
    const void*        batchGate[] = {gate0.data(), gate1.data()};

    ContractionInputs inputs(nullptr, nullptr, nullptr, nullptr, 1.0f, 0.0f);
    inputs.batchA            = batchA;
    inputs.batchB            = batchB;
    inputs.batchC            = batchC;
    inputs.batchD            = batchD;
    inputs.batchBias         = batchBias;
    inputs.batchGateResidual = batchGate;
    inputs.batchOffsetA      = sizeof(float);
    inputs.batchOffsetB      = sizeof(float);
    inputs.batchOffsetC      = sizeof(float);
    inputs.batchOffsetD      = sizeof(float);

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d0, (std::vector<float>{-99, 5, 9}));
    EXPECT_EQ(d1, (std::vector<float>{-99, 24, 30}));
}

TEST(ReferenceInvocationAdapter, SnapshotsProblemPolicyBeforeBatchTranslation)
{
    const size_t M = 2;
    const size_t N = 3;
    const size_t K = 1;

    std::vector<float> a{1, 2};
    std::vector<float> b{3, 4, 5};
    std::vector<float> c(M * N, 0);
    std::vector<float> d(M * N, -99);
    std::vector<float> scaleAlpha{10, 100};
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.scaleAlphaVec = scaleAlpha.data();

    std::optional<hostnumerics::GemmInvocationAdapter> adapter;
    {
        auto problem = makePackedProblem(
            rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, M, N, K);
        problem.setUseScaleAlphaVec(1);
        problem.setScaleAlphaVec(rocisa::DataType::Float, M, /*factorDim=*/0);
        problem.setF32XdlMathOp(rocisa::DataType::XFloat32);

        auto invocation
            = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
        ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(invocation));
        adapter.emplace(std::move(std::get<hostnumerics::GemmInvocationAdapter>(invocation)));
    }

    auto batch = adapter->translateBatch(0);
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslatedGemmBatch>(batch));
    auto translated = std::move(std::get<hostnumerics::TranslatedGemmBatch>(batch));
    EXPECT_EQ(translated.matmulOptions().mathMode, roc::hostnumerics::MathMode::XFloat32);

    translated.runGemm(roc::hostnumerics::GemmBackend::Automatic);
    translated.runPostGemmOperationsAndCopyOutputs();
    EXPECT_EQ(d, (std::vector<float>{30, 600, 40, 800, 50, 1000}));
}

TEST(ReferenceInvocationAdapter, MaterializesStridedBatchOnDemand)
{
    auto problem = ContractionProblemGemm::GEMM_Strides(false,
                                                        false,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        1,
                                                        1,
                                                        1,
                                                        2,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);

    std::vector<float> a{2, 3};
    std::vector<float> b{4, 5};
    std::vector<float> c{0, 0};
    std::vector<float> d{-99, -99};
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);

    auto invocation
        = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
    ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(invocation));
    auto adapter = std::move(std::get<hostnumerics::GemmInvocationAdapter>(invocation));

    a[1]       = 7;
    auto batch = adapter.translateBatch(1);
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslatedGemmBatch>(batch));
    auto translated = std::move(std::get<hostnumerics::TranslatedGemmBatch>(batch));
    a[1]            = 9;

    translated.runGemm(roc::hostnumerics::GemmBackend::Automatic);
    translated.runPostGemmOperationsAndCopyOutputs();
    EXPECT_EQ(d, (std::vector<float>{-99, 35}));
}

TEST(ReferenceInvocationAdapter, MaterializesPointerArrayBatchOnDemand)
{
    auto problem = ContractionProblemGemm::GEMM_Strides(false,
                                                        false,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        1,
                                                        1,
                                                        1,
                                                        2,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);

    std::vector<float> a0{2};
    std::vector<float> a1{3};
    std::vector<float> b0{4};
    std::vector<float> b1{5};
    std::vector<float> c0{0};
    std::vector<float> c1{0};
    std::vector<float> d0{-99};
    std::vector<float> d1{-99};
    const void*        batchA[] = {a0.data(), a1.data()};
    const void*        batchB[] = {b0.data(), b1.data()};
    const void*        batchC[] = {c0.data(), c1.data()};
    void*              batchD[] = {d0.data(), d1.data()};

    std::optional<hostnumerics::GemmInvocationAdapter> adapter;
    {
        ContractionInputs inputs(nullptr, nullptr, nullptr, nullptr, 1.0f, 0.0f);
        inputs.batchA = batchA;
        inputs.batchB = batchB;
        inputs.batchC = batchC;
        inputs.batchD = batchD;

        auto invocation
            = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
        ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(invocation));
        adapter.emplace(std::move(std::get<hostnumerics::GemmInvocationAdapter>(invocation)));
    }

    batchA[1]  = a0.data();
    a1[0]      = 7;
    auto batch = adapter->translateBatch(1);
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslatedGemmBatch>(batch));
    auto translated = std::move(std::get<hostnumerics::TranslatedGemmBatch>(batch));
    a1[0]           = 9;

    translated.runGemm(roc::hostnumerics::GemmBackend::Automatic);
    translated.runPostGemmOperationsAndCopyOutputs();
    EXPECT_EQ(d0[0], -99);
    EXPECT_EQ(d1[0], 35);
}

#ifndef _WIN32
TEST(ReferenceInvocationAdapter, RebasesOddPackedBatchStrides)
{
    constexpr size_t                    M       = 3;
    constexpr size_t                    N       = 1;
    constexpr size_t                    K       = 3;
    constexpr size_t                    batches = 2;
    ContractionProblemGemm::FreeIndices freeIndices{
        {true, 0, 0, 0},
        {false, 1, 1, 1},
    };
    ContractionProblemGemm::BatchIndices batchIndices{{2, 2, 2, 2}};
    ContractionProblemGemm::BoundIndices boundIndices{{1, 0, true, false}};
    TensorOps                            noOperations;
    auto problem = ContractionProblemGemm::FromIndexSizes(freeIndices,
                                                          batchIndices,
                                                          boundIndices,
                                                          {M, N, batches, K},
                                                          rocisa::DataType::Float4,
                                                          {1, M, M * K},
                                                          noOperations,
                                                          rocisa::DataType::Float4,
                                                          {1, K, K * N},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, M, M * N},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, M, M * N},
                                                          noOperations,
                                                          0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float4);
    problem.setComputeInputTypeB(rocisa::DataType::Float4);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);

    const std::vector<float> aValues{
        1,
        1,
        1,
        2,
        2,
        2,
        3,
        3,
        3,
        2,
        2,
        2,
        3,
        3,
        3,
        4,
        4,
        4,
    };
    const std::vector<float> bValues{1, 2, 4, 1, 2, 4};
    auto                     pack = [](const std::vector<float>& values) {
        return std::make_shared<roc::hostnumerics::Tensor>(
            roc::hostnumerics::Tensor::copyValuesWithConversion(
                roc::hostnumerics::ScalarType::Float4E2M1,
                roc::hostnumerics::Shape{values.size()},
                std::span<const float>(values),
                truncateAndWrap));
    };
    auto                        packedA = pack(aValues);
    auto                        packedB = pack(bValues);
    auto                        bytesA  = packedA->rawEncodedBackingStorage();
    auto                        bytesB  = packedB->rawEncodedBackingStorage();
    std::vector<float>          c(M * N * batches, 0.0f);
    std::vector<float>          d(M * N * batches, -99.0f);
    hostnumerics::CpuGemmInputs inputs(
        bytesA.data(), bytesB.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.storageA
        = {std::shared_ptr<void>(packedA, bytesA.data()), bytesA.size(), rocisa::DataType::Float4};
    inputs.storageB
        = {std::shared_ptr<void>(packedB, bytesB.data()), bytesB.size(), rocisa::DataType::Float4};

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{11, 11, 11, 18, 18, 18}));
}
#endif

TEST(ReferenceInvocationAdapter, SynchronousCopybackCanFeedTheNextBatch)
{
    constexpr auto              type    = rocisa::DataType::Float;
    auto                        problem = makePackedProblem(type, type, type, 1, 1, 1, 2);
    auto                        a       = std::shared_ptr<float[]>(new float[]{2, 7, -99});
    auto                        b       = std::shared_ptr<float[]>(new float[]{5, 3});
    hostnumerics::CpuGemmInputs inputs(a.get(), b.get(), nullptr, a.get() + 1, 1.0f, 0.0f);
    inputs.storageA = {a, 3 * sizeof(float), type};
    inputs.storageB = {b, 2 * sizeof(float), type};

    executeReferenceGemm(problem, inputs, ReferenceElements::all(), automaticExecution);
    EXPECT_EQ(a[0], 2);
    EXPECT_EQ(a[1], 10);
    EXPECT_EQ(a[2], 30);

    std::array<float, 2> redirectedB{3, 2};
    inputs.b = redirectedB.data();
    executeReferenceGemm(problem, inputs, ReferenceElements::all(), automaticExecution);
    EXPECT_EQ(a[1], 6);
    EXPECT_EQ(a[2], 12);
}

TEST(ReferenceInvocationAdapter, SharesInPlaceAddendAcrossPaddedSampledBatches)
{
    constexpr auto type    = rocisa::DataType::Float;
    auto           problem = makePackedProblem(type, type, type, 1, 3, 1, 2);
    for(auto tensor : {ContractionProblemGemm::C, ContractionProblemGemm::D})
        problem.resetTensor(tensor, type, {1, 3, 2}, {1, 2, 6});
    std::array<float, 2> a{2, 3};
    std::array<float, 6> b{4, 5, 6, 7, 8, 9};
    auto                 cd = std::make_shared<std::array<float, 13>>(
        std::array<float, 13>{-99, 1, -99, 2, -99, 3, -99, 4, -99, 5, -99, 6, -99});
    hostnumerics::CpuGemmInputs inputs(a.data(), b.data(), cd->data(), cd->data(), 1.f, 2.f);
    inputs.storageC     = {std::shared_ptr<void>(cd, cd->data()), cd->size() * sizeof(float), type};
    inputs.batchOffsetC = sizeof(float);
    inputs.batchOffsetD = sizeof(float);

    // Select the middle column in both batches, leaving padding and other columns intact.
    executeReferenceGemm(problem,
                         inputs,
                         roc::hostnumerics::IndexRange(2, 4, 1),
                         roc::hostnumerics::LastDimensionFastest{},
                         automaticExecution);
    EXPECT_EQ(*cd, (std::array<float, 13>{-99, 1, -99, 14, -99, 3, -99, 4, -99, 34, -99, 6, -99}));
}

TEST(ReferenceInvocationAdapter, ReadsEntireAddendBeforeOverlappingCopyback)
{
    constexpr auto              type    = rocisa::DataType::Float;
    auto                        problem = makePackedProblem(type, type, type, 1, 3, 1);
    auto                        c       = std::shared_ptr<float[]>(new float[]{7, 3, 4, -99});
    hostnumerics::CpuGemmInputs inputs(nullptr, nullptr, c.get(), c.get() + 1, 0.f, 2.f);
    inputs.storageC = {c, 4 * sizeof(float), type};
    executeReferenceGemm(problem, inputs, ReferenceElements::all(), automaticExecution);
    EXPECT_EQ(c[1], 14);
    EXPECT_EQ(c[2], 6);
    EXPECT_EQ(c[3], 8);

    std::array<float, 3> redirected{3, 1, 5};
    inputs.c = redirected.data();
    executeReferenceGemm(problem, inputs, ReferenceElements::all(), automaticExecution);
    EXPECT_EQ(c[1], 6);
    EXPECT_EQ(c[2], 2);
    EXPECT_EQ(c[3], 10);
}

TEST(ReferenceInvocationAdapter, DetachedBatchAndFreivaldsSnapshotTheAddend)
{
    namespace hn                 = roc::hostnumerics;
    constexpr auto      type     = rocisa::DataType::Float;
    auto                problem  = makePackedProblem(type, type, type, 1, 1, 1);
    auto                c        = std::make_shared<float>(5.f);
    std::weak_ptr<void> lifetime = c;
    float               a = 2, b = 3, d = -99;
    auto                invocation = [&] {
        hostnumerics::CpuGemmInputs inputs(&a, &b, c.get(), &d, 1.f, 2.f);
        inputs.storageC = {c, sizeof(float), type};
        return hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
    }();
    ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(invocation));
    auto& adapter = std::get<hostnumerics::GemmInvocationAdapter>(invocation);
    auto  batch   = adapter.translateBatch(0);
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslatedGemmBatch>(batch));
    auto certificate = adapter.prepareFreivalds(0, 0, {});
    ASSERT_TRUE(std::holds_alternative<hn::FreivaldsPlan>(certificate));

    *c = 7;
    adapter.execute(automaticExecution);
    EXPECT_EQ(d, 20);
    c.reset();
    EXPECT_TRUE(lifetime.expired());
    auto& detached = std::get<hostnumerics::TranslatedGemmBatch>(batch);
    detached.runGemm(automaticExecution);
    detached.runPostGemmOperationsAndCopyOutputs();
    EXPECT_EQ(d, 16);
    EXPECT_EQ(std::get<hn::FreivaldsPlan>(certificate).exactValue(0, 0), 16);
}

TEST(ReferenceInvocationAdapter, DeferredPlanOutlivesCpuOperandOwner)
{
    namespace hn                 = roc::hostnumerics;
    constexpr auto      type     = rocisa::DataType::Float;
    auto                problem  = makePackedProblem(type, type, type, 1, 1, 1);
    auto                a        = std::make_shared<float>(2.0f);
    auto                owner    = std::make_shared<std::shared_ptr<float>>(a);
    std::weak_ptr<void> lifetime = owner;
    float               b = 3, d = -99;
    auto                translation = [&] {
        hostnumerics::CpuGemmInputs inputs(a.get(), &b, nullptr, &d, 1.0f, 0.0f);
        inputs.storageA = {std::shared_ptr<void>(owner, a.get()), sizeof(float), type};
        return hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
    }();
    ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(translation));
    auto& adapter     = std::get<hostnumerics::GemmInvocationAdapter>(translation);
    auto  certificate = adapter.prepareFreivalds(0, 0, {});
    ASSERT_TRUE(std::holds_alternative<hn::FreivaldsPlan>(certificate));
    owner.reset();
    EXPECT_TRUE(lifetime.expired());

    *a = 7;
    adapter.execute(automaticExecution);
    EXPECT_EQ(d, 21);
    const auto observed = hn::Tensor::copyNativeValues<float>(hn::Shape{1, 1}, std::array{6.0f});
    EXPECT_EQ(std::get<hn::FreivaldsPlan>(certificate)
                  .check(observed, std::numeric_limits<size_t>::max(), {})
                  .status,
              hn::VerificationStatus::Passed);
}

TEST(ReferenceRuntimeGemm, PreservesEarlierStridedBatchOutputs)
{
    const size_t batches = 2;
    auto         problem = ContractionProblemGemm::GEMM_Strides(false,
                                                        false,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        1,
                                                        1,
                                                        1,
                                                        batches,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);
    problem.setUseE(true);
    problem.setE(rocisa::DataType::Float, problem.d().sizes(), problem.d().strides(), true);

    std::vector<float> a{2, 3};
    std::vector<float> b{4, 5};
    std::vector<float> c{0, 0};
    std::vector<float> d{-99, -99};
    std::vector<float> e{-99, -99};
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.e = e.data();

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{8, 15}));
    EXPECT_EQ(e, d);
}

TEST(ReferenceBlockedBackend, RejectsInvalidPointerBatchBeforeWriting)
{
    const size_t M       = 1;
    const size_t N       = 1;
    const size_t K       = 1;
    const size_t batches = 2;

    auto problem = ContractionProblemGemm::GEMM_Strides(false,
                                                        false,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        M,
                                                        N,
                                                        K,
                                                        batches,
                                                        M,
                                                        M * K,
                                                        K,
                                                        K * N,
                                                        M,
                                                        M * N,
                                                        M,
                                                        M * N,
                                                        0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);

    std::vector<float> a0{2};
    std::vector<float> a1{3};
    std::vector<float> b0{4};
    std::vector<float> b1{5};
    std::vector<float> c0{0};
    std::vector<float> c1{0};
    std::vector<float> d0{-99};
    const void*        batchA[] = {a0.data(), a1.data()};
    const void*        batchB[] = {b0.data(), b1.data()};
    const void*        batchC[] = {c0.data(), c1.data()};
    void*              batchD[] = {d0.data(), nullptr};

    ContractionInputs inputs(nullptr, nullptr, nullptr, nullptr, 1.0f, 0.0f);
    inputs.batchA = batchA;
    inputs.batchB = batchB;
    inputs.batchC = batchC;
    inputs.batchD = batchD;

    const auto translation
        = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslationFailure>(translation));
    EXPECT_EQ(std::get<hostnumerics::TranslationFailure>(translation).code,
              hostnumerics::TranslationFailureCode::InvalidBatchPointer);

    try
    {
        executeReferenceGemm(problem, inputs, ReferenceElements::all(), requireBlockedExecution);
        FAIL() << "Expected invalid pointer-array translation to throw";
    }
    catch(const std::runtime_error& error)
    {
        EXPECT_NE(std::string(error.what()).find("null tensor pointer"), std::string::npos);
    }
    EXPECT_EQ(d0[0], -99);
}

TEST(ReferenceInvocationAdapter, PreflightsEveryBatchLayoutBeforeWriting)
{
    if constexpr(std::numeric_limits<size_t>::digits < std::numeric_limits<ptrdiff_t>::digits)
        GTEST_SKIP() << "size_t cannot express a ptrdiff_t-sized batch stride";

    auto problem = ContractionProblemGemm::GEMM_Strides(false,
                                                        false,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        1,
                                                        1,
                                                        1,
                                                        2,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        0.0);
    problem.resetTensor(ContractionProblemGemm::A,
                        rocisa::DataType::Float,
                        {1, 1, 2},
                        {1, 1, static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max())});
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);

    std::vector<float> a{2};
    std::vector<float> b{4, 5};
    std::vector<float> c{0, 0};
    std::vector<float> d{-99, -99};
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);

    const auto translation
        = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslationFailure>(translation));
    EXPECT_EQ(std::get<hostnumerics::TranslationFailure>(translation).code,
              hostnumerics::TranslationFailureCode::InvalidDescriptor);
    EXPECT_EQ(d, (std::vector<float>{-99, -99}));
}

TEST(ReferenceInvocationAdapter, OwnsStandaloneTemporariesAcrossAdapterLifetime)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 2, 2, 1);
    problem.setUseE(true);
    problem.setE(rocisa::DataType::Float, problem.d().sizes(), problem.d().strides(), true);

    std::vector<float> d(4, -99);
    std::vector<float> e(4, -99);

    std::optional<hostnumerics::TranslatedGemmBatch> translated;
    {
        auto                        a = std::shared_ptr<float[]>(new float[]{1, 2});
        auto                        b = std::shared_ptr<float[]>(new float[]{3, 4});
        hostnumerics::CpuGemmInputs inputs(a.get(), b.get(), nullptr, d.data(), 1.0f, 0.0f);
        inputs.storageA = {a, 2 * sizeof(float), rocisa::DataType::Float};
        inputs.storageB = {b, 2 * sizeof(float), rocisa::DataType::Float};
        inputs.e        = e.data();
        auto invocationTranslation
            = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
        ASSERT_TRUE(
            std::holds_alternative<hostnumerics::GemmInvocationAdapter>(invocationTranslation));
        auto adapter
            = std::move(std::get<hostnumerics::GemmInvocationAdapter>(invocationTranslation));

        auto batchTranslation = adapter.translateBatch(0);
        ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslatedGemmBatch>(batchTranslation));
        translated.emplace(
            std::move(std::get<hostnumerics::TranslatedGemmBatch>(batchTranslation)));
        a[0] = b[0] = -99;
    }

    translated->runGemm(roc::hostnumerics::GemmBackend::Blocked);
    translated->runPostGemmOperationsAndCopyOutputs();

    EXPECT_EQ(d, (std::vector<float>{3, 6, 4, 8}));
    EXPECT_EQ(e, d);
}

TEST(ReferenceInvocationAdapter, CopyOutputsPreservesUnselectedValuesAndPadding)
{
    auto problem = ContractionProblemGemm::GEMM_Strides(false,
                                                        false,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        1,
                                                        2,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        2,
                                                        1,
                                                        2,
                                                        3,
                                                        4,
                                                        0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);

    std::vector<float> a{2};
    std::vector<float> b{3, 4};
    std::vector<float> c{0, 0};
    std::vector<float> d(4, -99);
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);

    auto invocationTranslation
        = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::sampled(1));
    ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(invocationTranslation));
    auto adapter = std::move(std::get<hostnumerics::GemmInvocationAdapter>(invocationTranslation));

    auto batchTranslation = adapter.translateBatch(0);
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslatedGemmBatch>(batchTranslation));
    auto translated = std::move(std::get<hostnumerics::TranslatedGemmBatch>(batchTranslation));

    translated.runGemm(roc::hostnumerics::GemmBackend::Automatic);
    d[1] = 111;
    d[2] = 222;
    d[3] = 333;
    translated.runPostGemmOperationsAndCopyOutputs();

    EXPECT_EQ(d, (std::vector<float>{6, 111, 222, 333}));
}

TEST(ReferenceInvocationAdapter, RejectsDescriptorStrideThatCannotFitPtrdiff)
{
    if constexpr(std::numeric_limits<size_t>::digits <= std::numeric_limits<ptrdiff_t>::digits)
        GTEST_SKIP() << "size_t has no values outside ptrdiff_t range";

    auto problem = makePackedProblem(
        rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 1, 1, 1);
    const size_t oversizedStride = static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()) + 1;
    problem.resetTensor(
        ContractionProblemGemm::A, rocisa::DataType::Float, {1, 1, 1}, {1, oversizedStride, 1});

    std::vector<float> a{1};
    std::vector<float> b{1};
    std::vector<float> c{0};
    std::vector<float> d{-99};
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);

    const auto translation
        = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslationFailure>(translation));
    EXPECT_EQ(std::get<hostnumerics::TranslationFailure>(translation).code,
              hostnumerics::TranslationFailureCode::InvalidDescriptor);
}

TEST(ReferenceInvocationAdapter, RejectsMirroredOffsetMultiplicationOverflow)
{
    const size_t M = 1;
    const size_t N = 1;
    const size_t K = 3;

    ContractionProblemGemm::FreeIndices freeIndices{
        {true, 0, 0, 0},
        {false, 1, 1, 1},
    };
    ContractionProblemGemm::BatchIndices batchIndices{{2, 2, 2, 2}};
    ContractionProblemGemm::BoundIndices boundIndices{{1, 0, true, false}};
    TensorOps                            noOperations;
    const size_t                         oversizedMirroredStride
        = static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()) / 2 + 1;
    auto problem = ContractionProblemGemm::FromIndexSizes(freeIndices,
                                                          batchIndices,
                                                          boundIndices,
                                                          {M, N, 1, K},
                                                          rocisa::DataType::Float,
                                                          {1, oversizedMirroredStride, 1},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, K, K * N},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, M, M * N},
                                                          noOperations,
                                                          rocisa::DataType::Float,
                                                          {1, M, M * N},
                                                          noOperations,
                                                          0.0);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);

    std::vector<float> a(K, 1);
    std::vector<float> b(K, 1);
    std::vector<float> c{0};
    std::vector<float> d{-99};
    const void*        batchA[] = {a.data()};
    ContractionInputs  inputs(nullptr, b.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.batchA = batchA;

    const auto translation
        = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslationFailure>(translation));
    EXPECT_EQ(std::get<hostnumerics::TranslationFailure>(translation).code,
              hostnumerics::TranslationFailureCode::InvalidDescriptor);
}

TEST(ReferenceRuntimeGemm, HandlesFloat16Accumulation)
{
    const size_t M = 1;
    const size_t N = 1;
    const size_t K = 64;

    auto problem = makePackedProblem(
        rocisa::DataType::Half, rocisa::DataType::Half, rocisa::DataType::Half, M, N, K);

    std::vector<Half> a(K, Half(0.1f));
    std::vector<Half> b(K, Half(0.1f));
    std::vector<Half> c(1, Half(0));
    std::vector<Half> d(1, Half(-99));
    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), Half(1), Half(0));

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    Half expected = Half(0);
    for(size_t reduction = 0; reduction < K; ++reduction)
        expected = Half(expected + Half(a[reduction] * b[reduction]));
    EXPECT_EQ(d[0], expected);
}

TEST(ReferenceRuntimeGemm, AppliesScalarScaleBeforeComputeQuantization)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Half, rocisa::DataType::Float, rocisa::DataType::Float, 1, 1, 1);
    problem.setComputeInputTypeA(rocisa::DataType::Float8);
    problem.setUseScaleAB("Scalar");
    problem.setScaleA(rocisa::DataType::Float, 1);
    problem.setScaleB(rocisa::DataType::Float, 1);

    std::vector<Half>  a{Half(1.1f)};
    std::vector<float> b{1};
    std::vector<float> c{0};
    std::vector<float> d{-99};
    float              scaleA = 3;
    float              scaleB = 2;
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.scaleA = &scaleA;
    inputs.scaleB = &scaleB;

    auto invocation
        = hostnumerics::translateGemmInvocation(problem, inputs, ReferenceElements::all());
    ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(invocation));
    auto adapter = std::move(std::get<hostnumerics::GemmInvocationAdapter>(invocation));
    auto batch   = adapter.translateBatch(0);
    ASSERT_TRUE(std::holds_alternative<hostnumerics::TranslatedGemmBatch>(batch));
    auto translated = std::move(std::get<hostnumerics::TranslatedGemmBatch>(batch));

    translated.runGemm(roc::hostnumerics::GemmBackend::Automatic);
    translated.runPostGemmOperationsAndCopyOutputs();
    EXPECT_EQ(d[0], 6.5f);
    d[0] = -99;
    executeReferenceGemm(problem, inputs, ReferenceElements::all(), requireBlockedExecution);
    EXPECT_EQ(d[0], 6.5f);
}

TEST(ReferenceRuntimeGemm, AppliesVectorScaleAfterComputeQuantization)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Half, rocisa::DataType::Float, rocisa::DataType::Float, 2, 1, 1);
    problem.setComputeInputTypeA(rocisa::DataType::Float8);
    problem.setUseScaleAB("Vector");
    problem.setScaleA(rocisa::DataType::Float, 2);
    problem.setScaleB(rocisa::DataType::Float, 1);

    std::vector<Half>  a{Half(1.1f), Half(1.1f)};
    std::vector<float> b{1};
    std::vector<float> c(2, 0);
    std::vector<float> d(2, -99);
    std::vector<float> scaleA{3, 4};
    std::vector<float> scaleB{1};
    ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
    inputs.scaleA = scaleA.data();
    inputs.scaleB = scaleB.data();

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<float>{3.375f, 4.5f}));
    d.assign(2, -99);
    executeReferenceGemm(problem, inputs, ReferenceElements::all(), requireBlockedExecution);
    EXPECT_EQ(d, (std::vector<float>{3.375f, 4.5f}));
}

TEST(ReferenceRuntimeGemm, SupportsEveryConfiguredActivation)
{
    const std::array<ActivationType, 13> activations{
        ActivationType::Abs,
        ActivationType::Clippedrelu,
        ActivationType::Gelu,
        ActivationType::Geluscaling,
        ActivationType::Leakyrelu,
        ActivationType::Relu,
        ActivationType::Sigmoid,
        ActivationType::Tanh,
        ActivationType::DGelu,
        ActivationType::DRelu,
        ActivationType::Silu,
        ActivationType::Swish,
        ActivationType::Clamp,
    };

    for(const ActivationType activation : activations)
    {
        auto problem = makePackedProblem(
            rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 1, 1, 1);
        problem.setActivationType(activation);

        std::vector<float> a{2};
        std::vector<float> b{1};
        std::vector<float> c{0};
        std::vector<float> d{-99};
        ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
        inputs.activationArgs = {0.5f, 1.5f};

        SCOPED_TRACE("activation=" + ToString(activation));
        executeReferenceGemm(
            problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
        EXPECT_TRUE(std::isfinite(d[0])) << "activation=" << ToString(activation);
        if(activation == ActivationType::Clamp)
            EXPECT_EQ(d[0], 1.5f);
    }
}

TEST(ReferenceRuntimeGemm, Int32ClampPreservesInRangeValuesAndAppliesBothBounds)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Int8, rocisa::DataType::Int8, rocisa::DataType::Int32, 1, 4, 1);
    problem.setAlphaType(rocisa::DataType::Int32);
    problem.setBetaType(rocisa::DataType::Int32);
    problem.setActivationType(ActivationType::Clamp);

    std::vector<int8_t>  a{1};
    std::vector<int8_t>  b{-5, 6, 0, 2};
    std::vector<int32_t> c(4, 0);
    std::vector<int32_t> d(4, -99);

    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), int32_t(1), int32_t(0));
    inputs.activationArgs = {int32_t(-3), int32_t(4)};
    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d, (std::vector<int32_t>{-3, 4, 0, 2}));
}

TEST(ReferenceRuntimeGemm, NormalizesExplicitGradientActivations)
{
    for(const ActivationType activation : {ActivationType::DGelu, ActivationType::DRelu})
    {
        auto problem = makePackedProblem(
            rocisa::DataType::Float, rocisa::DataType::Float, rocisa::DataType::Float, 1, 1, 1);
        problem.setUseE(true);
        problem.setE(rocisa::DataType::Float, problem.d().sizes(), problem.d().strides());
        problem.setUseGradient(true);
        problem.setActivationType(activation);

        std::vector<float> a{2};
        std::vector<float> b{1};
        std::vector<float> c{0};
        std::vector<float> d{-99};
        std::vector<float> e{1};
        ContractionInputs  inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);
        inputs.e = e.data();

        SCOPED_TRACE("activation=" + ToString(activation));
        executeReferenceGemm(
            problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
        EXPECT_TRUE(std::isfinite(d[0])) << "activation=" << ToString(activation);
    }
}

#ifndef _WIN32
TEST(ReferencePackedStorage, Float6MatchesComponentCodec)
{
    Float6x32 packed{};
    packed.data.v0 = 0x01;
    packed.data.v1 = 0x02;
    packed.data.v2 = 0x07;
    packed.data.v3 = 0x1f;
    packed.data.v4 = 0x3f;

    const roc::hostnumerics::Tensor component
        = roc::hostnumerics::Tensor::copyEncodedBackingStorage(
            roc::hostnumerics::ScalarType::Float6E2M3,
            roc::hostnumerics::Layout::contiguousLastDimensionFastest(roc::hostnumerics::Shape{32}),
            std::as_bytes(std::span<const Float6x32>(&packed, 1)));
    for(size_t index = 0; index < 32; ++index)
        EXPECT_EQ(component.loadAs<float>({index}, truncateAndWrap), packed.getElement(index))
            << "index=" << index;
}

TEST(ReferenceRuntimeGemm, HandlesPackedFloat6Storage)
{
    auto problem = makePackedProblem(
        rocisa::DataType::Float6, rocisa::DataType::Float6, rocisa::DataType::Float, 1, 1, 32);
    std::vector<Float6x32> a{Float6x32(1.0f)};
    std::vector<Float6x32> b{Float6x32(2.0f)};
    std::vector<float>     c{0};
    std::vector<float>     d{-99};
    ContractionInputs      inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d[0], 64);
}
#endif

#ifndef _WIN32
TEST(ReferencePackedStorage, BFloat6MatchesComponentCodec)
{
    BFloat6x32 packed{};
    packed.data.v0 = 0x01;
    packed.data.v1 = 0x02;
    packed.data.v2 = 0x07;
    packed.data.v3 = 0x1f;
    packed.data.v4 = 0x3f;

    const roc::hostnumerics::Tensor component
        = roc::hostnumerics::Tensor::copyEncodedBackingStorage(
            roc::hostnumerics::ScalarType::Float6E3M2,
            roc::hostnumerics::Layout::contiguousLastDimensionFastest(roc::hostnumerics::Shape{32}),
            std::as_bytes(std::span<const BFloat6x32>(&packed, 1)));
    for(size_t index = 0; index < 32; ++index)
        EXPECT_EQ(component.loadAs<float>({index}, truncateAndWrap), packed.getElement(index))
            << "index=" << index;
}

TEST(ReferenceRuntimeGemm, HandlesPackedBFloat6Storage)
{
    auto problem = makePackedProblem(
        rocisa::DataType::BFloat6, rocisa::DataType::BFloat6, rocisa::DataType::Float, 1, 1, 32);
    std::vector<BFloat6x32> a{BFloat6x32(1.0f)};
    std::vector<BFloat6x32> b{BFloat6x32(2.0f)};
    std::vector<float>      c{0};
    std::vector<float>      d{-99};
    ContractionInputs       inputs(a.data(), b.data(), c.data(), d.data(), 1.0f, 0.0f);

    executeReferenceGemm(
        problem, inputs, ReferenceElements::all(), roc::hostnumerics::GemmBackend::Automatic);
    EXPECT_EQ(d[0], 64);
}
#endif

TEST(ReferenceInvocationAdapter, FreivaldsUsesScaledStridedBatchesAndPreservesOutput)
{
    namespace hn       = roc::hostnumerics;
    constexpr size_t m = 2, n = 3, k = 4, batches = 2;
    constexpr size_t lda = 5, ldb = 6, ldc = 4, ldd = 5;
    constexpr size_t strideA = 13, strideB = 20, strideC = 13, strideD = 19;
    auto             problem = ContractionProblemGemm::GEMM_Strides(true,
                                                        false,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        m,
                                                        n,
                                                        k,
                                                        batches,
                                                        lda,
                                                        strideA,
                                                        ldb,
                                                        strideB,
                                                        ldc,
                                                        strideC,
                                                        ldd,
                                                        strideD,
                                                        -1.0);
    problem.setComputeInputTypeA(rocisa::DataType::Half);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setAlphaType(rocisa::DataType::Float);
    problem.setBetaType(rocisa::DataType::Float);
    problem.setUseScaleAB("Scalar");
    problem.setScaleA(rocisa::DataType::Float, 1);
    problem.setScaleB(rocisa::DataType::Float, 1);
    std::vector<float> a(batches * strideA), b(batches * strideB), c(batches * strideC);
    std::vector<float> d(3 + batches * strideD, -99.0f);
    for(size_t batch = 0; batch < batches; ++batch)
    {
        for(size_t i = 0; i < m; ++i)
            for(size_t z = 0; z < k; ++z)
                a[batch * strideA + i * lda + z] = int(i + z + batch) - 2;
        for(size_t j = 0; j < n; ++j)
            for(size_t z = 0; z < k; ++z)
                b[batch * strideB + j * ldb + z] = int(z) - int(j);
        for(size_t j = 0; j < n; ++j)
            for(size_t i = 0; i < m; ++i)
                c[batch * strideC + j * ldc + i] = int(i + j + batch);
    }
    float             scaleA = 2, scaleB = -1;
    ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(), 2.0f, -1.0f);
    inputs.scaleA       = &scaleA;
    inputs.scaleB       = &scaleB;
    inputs.batchOffsetD = 3 * sizeof(float);
    auto invocation     = hostnumerics::translateGemmInvocation(
        problem,
        inputs,
        roc::hostnumerics::IndexRange::all(problem.d().totalLogicalElements()),
        roc::hostnumerics::LastDimensionFastest{});
    ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(invocation));
    auto adapter = std::get<hostnumerics::GemmInvocationAdapter>(std::move(invocation));
    std::vector<hn::FreivaldsPlan> plans;
    for(size_t batch = 0; batch < batches; ++batch)
    {
        auto prepared = adapter.prepareFreivalds(batch, 0, {});
        ASSERT_TRUE(std::holds_alternative<hn::FreivaldsPlan>(prepared))
            << std::get<hn::FreivaldsPreparationFailure>(prepared).reason;
        plans.push_back(std::get<hn::FreivaldsPlan>(std::move(prepared)));
        EXPECT_EQ(adapter.outputLayout(batch),
                  hn::Layout(hn::Shape{m, n}, {1, ldd}, batch * strideD));
        hn::Tensor observed(hn::ScalarType::Float32, hn::Shape{m, n});
        for(size_t i = 0; i < m; ++i)
            for(size_t j = 0; j < n; ++j)
            {
                int value = 0;
                for(size_t z = 0; z < k; ++z)
                    value += int(a[batch * strideA + i * lda + z])
                             * int(b[batch * strideB + j * ldb + z]);
                observed.storeFrom(
                    {i, j}, -4 * value - int(c[batch * strideC + j * ldc + i]), truncateAndWrap);
            }
        EXPECT_EQ(plans.back().check(observed, std::numeric_limits<size_t>::max(), {}).status,
                  hn::VerificationStatus::Passed);
        observed.storeFrom(
            {1, 2}, observed.loadAs<float>({1, 2}, truncateAndWrap) + 1, truncateAndWrap);
        EXPECT_EQ(plans.back().check(observed, std::numeric_limits<size_t>::max(), {}).status,
                  hn::VerificationStatus::Mismatch);
    }
    EXPECT_EQ(d, std::vector<float>(d.size(), -99.0f));

    a[0]         = 0.5f;
    auto changed = hostnumerics::translateGemmInvocation(
        problem,
        inputs,
        roc::hostnumerics::IndexRange::all(problem.d().totalLogicalElements()),
        roc::hostnumerics::LastDimensionFastest{});
    ASSERT_TRUE(std::holds_alternative<hostnumerics::GemmInvocationAdapter>(changed));
    auto refused
        = std::get<hostnumerics::GemmInvocationAdapter>(changed).prepareFreivalds(0, 0, {});
    ASSERT_TRUE(std::holds_alternative<hn::FreivaldsPreparationFailure>(refused));
    EXPECT_EQ(std::get<hn::FreivaldsPreparationFailure>(refused).status,
              hn::VerificationStatus::Unsupported);
}
