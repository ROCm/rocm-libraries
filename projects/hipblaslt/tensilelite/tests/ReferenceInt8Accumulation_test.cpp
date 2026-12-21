// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/DataTypes.hpp>
#include <TensileLite/Client/hostnumerics/Reference.hpp>

#include <cstdint>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

using namespace TensileLite;
using namespace TensileLite::Client;

namespace
{
    struct DotProductCase
    {
        const char* name;
        size_t      prefixCount;
        int8_t      prefixB;
        size_t      extraTerms;
        bool        floatAlpha;
        float       alpha;
        float       beta;
        int32_t     c;
        int32_t     expected;
    };

    void PrintTo(const DotProductCase& test, std::ostream* out)
    {
        *out << test.name;
    }

    // Regression: https://github.com/ROCm/rocm-libraries/issues/15764
    // 1024 products of (-128)*(-128) reach 2^24 exactly. At that magnitude,
    // float accumulation loses each trailing 1*1 term, whereas integer
    // accumulation preserves both terms before the epilogue conversion.
    // One trailing term rounds away even when the completed sum is cast once.
    // The negative case reaches -2^24 with 2048 products of (-128)*64.
    constexpr DotProductCase cases[] = {
        {"AtFloatExactLimit", 1024, -128, 0, true, 0.5f, 0.0f, 0, 8388608},
        {"RoundsCompletedSumOnce", 1024, -128, 1, true, 0.5f, 0.0f, 0, 8388608},
        {"PreservesTrailingTerms", 1024, -128, 2, true, 0.5f, 0.0f, 0, 8388609},
        {"FractionalBeta", 1024, -128, 2, true, 0.5f, 0.25f, 4, 8388610},
        {"NegativeDotProduct", 2048, 64, 2, true, 0.5f, 0.0f, 0, -8388609},
        {"IntegerAlphaControl", 1024, -128, 2, false, 1.0f, 0.0f, 0, 16777218},
    };

    ContractionProblemGemm makeInt8DotProductProblem(size_t           k,
                                                     bool             floatAlpha,
                                                     rocisa::DataType outputType
                                                     = rocisa::DataType::Int32)
    {
        auto problem
            = ContractionProblemGemm::GEMM_InnerProduct(rocisa::DataType::Int8, outputType, k, 0.0);
        const auto alphaType = floatAlpha ? rocisa::DataType::Float : rocisa::DataType::Int32;
        problem.setAlphaType(alphaType);
        problem.setBetaType(alphaType);
        return problem;
    }

    // `blocked` selects the Blocked backend explicitly; otherwise the reference chooses one.
    void solve(ContractionProblemGemm const& problem, ContractionInputs const& inputs, bool blocked)
    {
        executeReferenceGemm(problem,
                             inputs,
                             ReferenceElements::all(),
                             blocked ? roc::hostnumerics::GemmBackend::Blocked
                                     : roc::hostnumerics::GemmBackend::Automatic);
    }
} // namespace

TEST(ContractionProblemGemm, InnerProductUsesPackedVectorsAndScalarOutput)
{
    for(auto inputType : {rocisa::DataType::Int8, rocisa::DataType::Float})
    {
        SCOPED_TRACE(static_cast<int>(inputType));
        for(size_t k : {size_t{0}, size_t{1}, size_t{7}})
        {
            SCOPED_TRACE(k);
            auto problem = ContractionProblemGemm::GEMM_InnerProduct(
                inputType, rocisa::DataType::Int32, k, 0.25);
            EXPECT_EQ(problem.a().dataType(), inputType);
            EXPECT_EQ(problem.b().dataType(), inputType);
            EXPECT_EQ(problem.computeInputTypeA(), inputType);
            EXPECT_EQ(problem.computeInputTypeB(), inputType);
            EXPECT_EQ(problem.a().sizes(), (std::vector<size_t>{1, k, 1}));
            EXPECT_EQ(problem.b().sizes(), (std::vector<size_t>{k, 1, 1}));
            EXPECT_EQ(problem.a().totalAllocatedElements(), k);
            EXPECT_EQ(problem.b().totalAllocatedElements(), k);
            for(size_t i = 0; i < k; ++i)
            {
                EXPECT_EQ(problem.a().index(size_t{0}, i, size_t{0}), i);
                EXPECT_EQ(problem.b().index(i, size_t{0}, size_t{0}), i);
            }
            EXPECT_EQ(problem.c().dataType(), rocisa::DataType::Int32);
            EXPECT_EQ(problem.d().dataType(), rocisa::DataType::Int32);
            EXPECT_EQ(problem.c().sizes(), (std::vector<size_t>{1, 1, 1}));
            EXPECT_EQ(problem.d().sizes(), (std::vector<size_t>{1, 1, 1}));
            EXPECT_EQ(problem.c().totalAllocatedElements(), 1);
            EXPECT_EQ(problem.d().totalAllocatedElements(), 1);
            EXPECT_EQ(problem.beta(), 0.25);
        }
    }
}

class ReferenceInt8Accumulation : public ::testing::TestWithParam<std::tuple<DotProductCase, bool>>
{
};

TEST_P(ReferenceInt8Accumulation, IntegerDotProductBeforeEpilogue)
{
    const auto& [test, blocked] = GetParam();
    const size_t        k       = test.prefixCount + test.extraTerms;
    std::vector<int8_t> a(k, -128);
    std::vector<int8_t> b(k, test.prefixB);
    const int8_t        tailB = test.prefixB > 0 ? -1 : 1;

    for(size_t i = test.prefixCount; i < k; ++i)
    {
        a[i] = 1;
        b[i] = tailB;
    }

    int64_t integerDot = 0;
    for(size_t i = 0; i < k; ++i)
    {
        integerDot += int64_t(a[i]) * int64_t(b[i]);
        // Every prefix fits Int32, excluding overflow as a source of mismatch.
        ASSERT_GE(integerDot, std::numeric_limits<int32_t>::min());
        ASSERT_LE(integerDot, std::numeric_limits<int32_t>::max());
    }

    auto    problem = makeInt8DotProductProblem(k, test.floatAlpha);
    int32_t c       = test.c;
    int32_t d       = -1;

    if(test.floatAlpha)
    {
        ContractionInputs inputs(a.data(), b.data(), &c, &d, test.alpha, test.beta);
        solve(problem, inputs, blocked);
    }
    else
    {
        ContractionInputs inputs(a.data(), b.data(), &c, &d, int32_t(1), int32_t(0));
        solve(problem, inputs, blocked);
    }

    EXPECT_EQ(d, test.expected) << "K=" << k << ", exact integer dot product=" << integerDot;
}

INSTANTIATE_TEST_SUITE_P(
    CPUReference,
    ReferenceInt8Accumulation,
    ::testing::Combine(::testing::ValuesIn(cases), ::testing::Bool()),
    [](const ::testing::TestParamInfo<ReferenceInt8Accumulation::ParamType>& info) {
        const auto& test    = std::get<0>(info.param);
        const bool  blocked = std::get<1>(info.param);
        return std::string(test.name) + (blocked ? "Blocked" : "Automatic");
    });

class ReferenceInt8MX : public ::testing::TestWithParam<std::tuple<bool, bool, bool>>
{
};

TEST_P(ReferenceInt8MX, RejectsMXScalesBeforeWritingOutput)
{
    const auto [floatAlpha, oneSided, blocked] = GetParam();
    constexpr size_t    k                      = 32;
    std::vector<int8_t> a(k, 1);
    std::vector<int8_t> b(k, 1);
    auto                problem = makeInt8DotProductProblem(k, floatAlpha);
    problem.setMXScaleA(rocisa::DataType::E8, k, {}, /*padScaleTensor=*/false);
    if(!oneSided)
        problem.setMXScaleB(rocisa::DataType::E8, k, {}, /*padScaleTensor=*/false);

    std::vector<E8>   scales(problem.mxsa().totalAllocatedElements(), E8(0.125f));
    int32_t           c = 0;
    int32_t           d = -1;
    ContractionInputs inputs(a.data(), b.data(), &c, &d, 1.0f, 0.0f);
    if(!floatAlpha)
    {
        inputs.alpha = int32_t(1);
        inputs.beta  = int32_t(0);
    }
    inputs.mxsa = scales.data();
    if(!oneSided)
        inputs.mxsb = scales.data();

    try
    {
        solve(problem, inputs, blocked);
        ADD_FAILURE() << "Expected MX-scaled Int8 to be rejected";
    }
    catch(std::runtime_error const& error)
    {
        const std::string expected = oneSided ? "One-sided MX block scaling is unsupported."
                                              : "Int8 CPU reference does not support MX scales";
        EXPECT_NE(std::string(error.what()).find(expected), std::string::npos) << error.what();
    }
    EXPECT_EQ(d, -1);
}

INSTANTIATE_TEST_SUITE_P(
    CPUReference,
    ReferenceInt8MX,
    ::testing::Combine(::testing::Bool(), ::testing::Bool(), ::testing::Bool()),
    [](const ::testing::TestParamInfo<ReferenceInt8MX::ParamType>& info) {
        return std::string(std::get<0>(info.param) ? "FloatAlpha" : "IntegerAlpha")
               + (std::get<1>(info.param) ? "ScaleAOnly" : "ScaleAB")
               + (std::get<2>(info.param) ? "Blocked" : "Automatic");
    });

template <typename Tuple>
class ReferenceInt8Output : public ::testing::Test
{
};

// Tuple wrappers allow gtest to print type information for Half (_Float16).
using Int8OutputTypes = ::testing::
    Types<std::tuple<int32_t>, std::tuple<int8_t>, std::tuple<Half>, std::tuple<BFloat16>>;
TYPED_TEST_SUITE(ReferenceInt8Output, Int8OutputTypes);

TYPED_TEST(ReferenceInt8Output, AmaxPreservesFloatEpilogueBeforeOutputCast)
{
    using OutputT         = typename std::tuple_element<0, TypeParam>::type;
    const size_t        k = 1026;
    std::vector<int8_t> a(k, -128);
    std::vector<int8_t> b(k, -128);
    a[k - 2] = a[k - 1] = b[k - 2] = b[k - 1] = 1;

    auto problem = makeInt8DotProductProblem(k, true, TypeInfo<OutputT>::Enum);
    problem.setOutputAmaxD(true);
    problem.setAmaxD(rocisa::DataType::Float, /*isOutput=*/true);

    OutputT           c     = static_cast<OutputT>(0);
    OutputT           d     = static_cast<OutputT>(-1);
    float             amaxD = -1.0f;
    ContractionInputs inputs(a.data(), b.data(), &c, &d, 0x1p-19f, 0.0f);
    inputs.amaxD = &amaxD;
    solve(problem, inputs, /*blocked=*/false);

    // (2^24 + 2) * 2^-19 = 32 + 2^-18, exactly one float ULP above 32.
    // Every output type rounds/truncates D to 32, but float AMAX-D retains it.
    EXPECT_EQ(static_cast<float>(d), 32.0f);
    EXPECT_EQ(amaxD, 0x1.000002p5f);
}

TEST(ReferenceInt8Wrapping, CompletedSumIsSignedInt32BeforeFloatEpilogue)
{
    // 2^17 products of 2^14 reach 2^31: the 32-bit MAC result is INT32_MIN.
    // The fractional epilogue then produces an in-range Int32 output.
    const size_t        k = 131072;
    std::vector<int8_t> a(k, -128);
    std::vector<int8_t> b(k, -128);
    auto                problem = makeInt8DotProductProblem(k, true);
    int32_t             c       = 0;

    for(bool blocked : {false, true})
    {
        SCOPED_TRACE(blocked);
        int32_t           d = -1;
        ContractionInputs inputs(a.data(), b.data(), &c, &d, 0.5f, 0.0f);
        solve(problem, inputs, blocked);
        EXPECT_EQ(d, -1073741824);
    }
}

template <typename Tuple>
class ReferenceInt8IntegerWrapping : public ::testing::Test
{
};

using Int8IntegerOutputTypes = ::testing::Types<std::tuple<int32_t>, std::tuple<int8_t>>;
TYPED_TEST_SUITE(ReferenceInt8IntegerWrapping, Int8IntegerOutputTypes);

TYPED_TEST(ReferenceInt8IntegerWrapping, BothOverflowDirectionsBeforeIntegerEpilogue)
{
    using OutputT = typename std::tuple_element<0, TypeParam>::type;
    struct WrappingCase
    {
        size_t  k;
        int8_t  b;
        int32_t expected;
    };
    // (-128)*(-128)*2^17 = 2^31, which wraps to INT32_MIN.
    // (-128)*64*(2^18+1) = -2^31-8192, which wraps to 2^31-8192.
    const WrappingCase wrappingCases[] = {
        {131072, -128, std::numeric_limits<int32_t>::min()},
        {262145, 64, 2147475456},
    };
    for(auto const& test : wrappingCases)
    {
        SCOPED_TRACE(test.k);
        std::vector<int8_t> a(test.k, -128);
        std::vector<int8_t> b(test.k, test.b);
        auto    problem = makeInt8DotProductProblem(test.k, false, TypeInfo<OutputT>::Enum);
        OutputT c       = 0;
        for(bool blocked : {false, true})
        {
            SCOPED_TRACE(blocked);
            OutputT           d = 0;
            ContractionInputs inputs(a.data(), b.data(), &c, &d, int32_t(1), int32_t(0));
            solve(problem, inputs, blocked);
            if constexpr(std::is_same_v<OutputT, int8_t>)
                EXPECT_EQ(d,
                          test.expected < 0 ? std::numeric_limits<int8_t>::min()
                                            : std::numeric_limits<int8_t>::max());
            else
                EXPECT_EQ(d, test.expected);
        }
    }
}

namespace
{
    // Int32 alpha/beta epilogue cases whose dot product fits Int32 but whose
    // epilogue does not. GPU Int32-compute kernels apply alpha, ScaleAlphaVec
    // and beta*C with v_mul_lo_u32/v_add_u32, i.e. modulo 2^32.
    struct IntegerEpilogueCase
    {
        const char* name;
        size_t      k;
        int8_t      a;
        int8_t      b;
        int32_t     c;
        int32_t     alpha;
        int32_t     beta;
        bool        scaleAlphaVec; // alpha is 1 and this value is the vector entry
        int32_t     scaleAlpha;
        int32_t     expected;
    };

    void PrintTo(const IntegerEpilogueCase& test, std::ostream* out)
    {
        *out << test.name;
    }

    constexpr int32_t int32Max = std::numeric_limits<int32_t>::max();
    constexpr int32_t int32Min = std::numeric_limits<int32_t>::min();

    constexpr IntegerEpilogueCase integerEpilogueCases[] = {
        // 1 + INT32_MAX
        {"AddWrapsToMin", 1, 1, 1, int32Max, 1, 1, false, 0, int32Min},
        // 2 * INT32_MAX
        {"AlphaWrapsToMinusTwo", 2, 1, 1, 0, int32Max, 0, false, 0, -2},
        // -1 + INT32_MIN
        {"AddWrapsToMax", 1, 1, -1, int32Min, 1, 1, false, 0, int32Max},
        // 2 * -INT32_MAX
        {"AlphaWrapsToTwo", 2, 1, 1, 0, -int32Max, 0, false, 0, 2},
        // 0 + 2 * INT32_MAX
        {"BetaTimesCWrapsToMinusTwo", 1, 0, 0, int32Max, 1, 2, false, 0, -2},
        // 2 * 1 * INT32_MAX
        {"ScaleAlphaVecWrapsToMinusTwo", 2, 1, 1, 0, 1, 0, true, int32Max, -2},
    };

    ContractionProblemGemm makeIntegerEpilogueProblem(IntegerEpilogueCase const& test,
                                                      rocisa::DataType           outputType)
    {
        auto problem = makeInt8DotProductProblem(test.k, false, outputType);
        if(test.scaleAlphaVec)
        {
            problem.setUseScaleAlphaVec(1);
            problem.setScaleAlphaVec(rocisa::DataType::Int32, 1);
        }
        return problem;
    }

    template <typename OutputT>
    OutputT solveIntegerEpilogue(IntegerEpilogueCase const& test, OutputT c, bool tryFastPath)
    {
        std::vector<int8_t> a(test.k, test.a);
        std::vector<int8_t> b(test.k, test.b);
        auto                problem    = makeIntegerEpilogueProblem(test, TypeInfo<OutputT>::Enum);
        int32_t             scaleAlpha = test.scaleAlpha;
        OutputT             d          = 0;
        ContractionInputs   inputs(a.data(), b.data(), &c, &d, test.alpha, test.beta);
        if(test.scaleAlphaVec)
            inputs.scaleAlphaVec = &scaleAlpha;
        executeReferenceGemm(problem,
                             inputs,
                             ReferenceElements::all(),
                             tryFastPath ? roc::hostnumerics::GemmBackend::Blocked
                                         : roc::hostnumerics::GemmBackend::Automatic);
        return d;
    }
} // namespace

class ReferenceInt32EpilogueWrapping
    : public ::testing::TestWithParam<std::tuple<IntegerEpilogueCase, bool>>
{
};

TEST_P(ReferenceInt32EpilogueWrapping, Int32OutputWrapsModulo2To32)
{
    const auto& [test, tryFastPath] = GetParam();
    EXPECT_EQ(solveIntegerEpilogue<int32_t>(test, test.c, tryFastPath), test.expected);
}

TEST_P(ReferenceInt32EpilogueWrapping, Int8OutputSaturatesTheWrappedValue)
{
    const auto& [test, tryFastPath] = GetParam();
    if(test.c != 0)
        GTEST_SKIP() << "C does not fit Int8";
    // The wrapped Int32 values fit Int8, so saturating before wrapping would
    // give 127 or -128 instead.
    const int8_t d = solveIntegerEpilogue<int8_t>(test, int8_t(0), tryFastPath);
    EXPECT_EQ(int32_t(d), test.expected);
}

INSTANTIATE_TEST_SUITE_P(
    CPUReference,
    ReferenceInt32EpilogueWrapping,
    ::testing::Combine(::testing::ValuesIn(integerEpilogueCases), ::testing::Bool()),
    [](const ::testing::TestParamInfo<ReferenceInt32EpilogueWrapping::ParamType>& info) {
        const auto& test        = std::get<0>(info.param);
        const bool  tryFastPath = std::get<1>(info.param);
        return std::string(test.name) + (tryFastPath ? "TryFastPath" : "SlowPath");
    });
