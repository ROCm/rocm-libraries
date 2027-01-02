// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipblaslt/hostnumerics/MatmulValidation.hpp>
#include <hipblaslt/hostnumerics/norm.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
    // Element conversions in these tests truncate and wrap, as a C++ cast does.
    constexpr roc::hostnumerics::ScalarConversionOptions truncateAndWrap{
        roc::hostnumerics::IntegerRounding::TowardZero,
        roc::hostnumerics::IntegerOverflow::ModuloWrap};

    std::pair<double, bool> validatePointerArrayNorm(const std::array<float, 2>& observed,
                                                     bool                        assertNorm)
    {
        using namespace hipblaslt::hostnumerics;

        const std::array<float, 2> expected{1.0f, 1.0f};
        MatmulValidationCase       testCase;
        for(size_t batch = 0; batch < expected.size(); ++batch)
        {
            testCase.outputs.emplace_back(roc::hostnumerics::Tensor(expected[batch]),
                                          roc::hostnumerics::Tensor(observed[batch]));
        }

        const MatmulValidationSummary summary = validateMatmulOutputs(
            {.compareNorm = true, .assertNorm = assertNorm}, std::span(&testCase, 1));
        return {summary.relativeFrobeniusError, summary.passed};
    }

    hipblaslt::hostnumerics::MatmulValidationCase::TensorPair scalarComparison(float expected,
                                                                               float observed)
    {
        return {roc::hostnumerics::Tensor(expected), roc::hostnumerics::Tensor(observed)};
    }

    std::pair<double, double>
        validateAllClose(std::span<const hipblaslt::hostnumerics::MatmulValidationCase> cases)
    {
        using namespace hipblaslt::hostnumerics;

        const MatmulValidationSummary summary
            = validateMatmulOutputs({.searchAllClose = true}, cases);
        return {summary.absoluteTolerance, summary.relativeTolerance};
    }

    // M x N x batch outputs whose expected values repeat 1, 2, 3; scale changes one batch.
    struct BatchedOutputs
    {
        roc::hostnumerics::Tensor expected;
        roc::hostnumerics::Tensor observed;

        BatchedOutputs(roc::hostnumerics::ScalarType type, size_t m, size_t n, size_t batches)
            : expected(type, roc::hostnumerics::Shape{m, n, batches})
            , observed(type, roc::hostnumerics::Shape{m, n, batches})
        {
            for(size_t b = 0; b < batches; ++b)
                for(size_t i = 0; i < m; ++i)
                    for(size_t j = 0; j < n; ++j)
                    {
                        const double value = 1.0 + double((i + j * m + b) % 3);
                        expected.storeFrom({i, j, b}, value, truncateAndWrap);
                        observed.storeFrom({i, j, b}, value, truncateAndWrap);
                    }
        }

        void scaleBatch(size_t batch, double factor) const
        {
            for(size_t i = 0; i < observed.shape()[0]; ++i)
                for(size_t j = 0; j < observed.shape()[1]; ++j)
                    observed.storeFrom({i, j, batch},
                                       observed.loadAs<double>({i, j, batch}, truncateAndWrap)
                                           * factor,
                                       truncateAndWrap);
        }

        hipblaslt::hostnumerics::MatmulValidationSummary
            validate(roc::hostnumerics::ScalarType inputType) const
        {
            hipblaslt::hostnumerics::MatmulValidationCase testCase;
            testCase.outputs.emplace_back(expected, observed);
            return hipblaslt::hostnumerics::validateMatmulOutputs({.compareNorm    = true,
                                                                   .searchAllClose = true,
                                                                   .inputTypeA     = inputType,
                                                                   .inputTypeB     = inputType},
                                                                  std::span(&testCase, 1));
        }
    };
}

TEST(HostUnitMatmulValidation, smoke_PointerArrayNormCountsEachBatchOnce)
{
    const auto [error, passed] = validatePointerArrayNorm({2.0f, 3.0f}, false);
    EXPECT_DOUBLE_EQ(error, 3.0);
    EXPECT_TRUE(passed);
}

TEST(HostUnitMatmulValidation, smoke_PointerArrayNormChecksEachBatch)
{
    const auto [error, passed] = validatePointerArrayNorm({100.0f, 1.0f}, true);
    EXPECT_DOUBLE_EQ(error, 99.0);
    EXPECT_FALSE(passed);
}

TEST(HostUnitMatmulValidation, smoke_PointerArrayOutputsKeepCombinedAllCloseTolerance)
{
    using namespace hipblaslt::hostnumerics;

    const std::array<float, 3> expected{0.0f, 1.0f, 1.0f};
    const std::array<float, 3> observed{0.005f, 1.005f, 1.0f};
    MatmulValidationCase       testCase;
    for(size_t output = 0; output < expected.size(); ++output)
        testCase.outputs.push_back(scalarComparison(expected[output], observed[output]));

    const auto [absolute, relative]
        = validateAllClose(std::span<const MatmulValidationCase>(&testCase, 1));
    EXPECT_DOUBLE_EQ(absolute, 1e-2);
    EXPECT_DOUBLE_EQ(relative, 1e-2);
}

TEST(HostUnitMatmulValidation, smoke_StridedAllClosePairCoversBothBatches)
{
    using namespace hipblaslt::hostnumerics;
    using roc::hostnumerics::ScalarType;

    // The zero result needs atol >= 0.0005. The other batch needs rtol >=
    // (5 - atol) / 1000. Keeping only the pair with the larger atol loses the latter.
    BatchedOutputs outputs(ScalarType::Float32, 1, 1, 2);
    outputs.expected.storeFrom({0, 0, 0}, 0.0005, truncateAndWrap);
    outputs.observed.storeFrom({0, 0, 0}, 0.0, truncateAndWrap);
    outputs.expected.storeFrom({0, 0, 1}, 1005.0, truncateAndWrap);
    outputs.observed.storeFrom({0, 0, 1}, 1000.0, truncateAndWrap);
    const auto summary = outputs.validate(ScalarType::Float32);
    EXPECT_DOUBLE_EQ(summary.absoluteTolerance, 1e-3);
    EXPECT_DOUBLE_EQ(summary.relativeTolerance, 1e-2);
    EXPECT_FALSE(summary.allCloseFailure);
}

TEST(HostUnitMatmulValidation, smoke_GroupedCasesKeepEarlierAllCloseFailure)
{
    using namespace hipblaslt::hostnumerics;

    const std::array<float, 2>          expected{0.0f, 1.0f};
    const std::array<float, 2>          observed{2.0f, 1.0f};
    std::array<MatmulValidationCase, 2> cases;
    for(size_t problem = 0; problem < cases.size(); ++problem)
        cases[problem].outputs.push_back(scalarComparison(expected[problem], observed[problem]));

    const auto [absolute, relative] = validateAllClose(cases);
    EXPECT_DOUBLE_EQ(absolute, 1.0);
    EXPECT_DOUBLE_EQ(relative, 1.0);
}

TEST(HostUnitMatmulValidation, smoke_EmptyOutputsAreNoOps)
{
    using namespace hipblaslt::hostnumerics;
    using namespace roc::hostnumerics;

    MatmulValidationCase testCase;
    testCase.outputs.emplace_back(Tensor(ScalarType::Float32, Shape{0, 3, 2}),
                                  Tensor(ScalarType::Float32, Shape{0, 3, 2}));

    const MatmulValidationSummary summary = validateMatmulOutputs({.compareAllClose = true,
                                                                   .compareNorm     = true,
                                                                   .searchAllClose  = true,
                                                                   .computeUlp      = true,
                                                                   .assertNorm      = true},
                                                                  std::span(&testCase, 1));
    EXPECT_TRUE(summary.passed);
    EXPECT_EQ(summary.relativeFrobeniusError, 0.0);
    EXPECT_EQ(summary.absoluteTolerance, 0.0);
    EXPECT_EQ(summary.relativeTolerance, 0.0);
    EXPECT_EQ(summary.maximumUlp, 0.0);
    EXPECT_EQ(summary.averageUlp, 0.0);
}

TEST(HostUnitMatmulValidation, smoke_UlpReportUsesReferenceRelativeStep)
{
    using namespace hipblaslt::hostnumerics;
    using namespace roc::hostnumerics;

    // hipblaslt-bench --ulp divides each difference by 2^(e - 23) for an FP32 reference in
    // (2^(e-1), 2^e), twice the FP32 spacing there, so the successor of 1.5 is 0.5 away.
    const std::array<float, 2> expected{1.5f, 1.0f};
    const std::array<float, 2> observed{std::nextafter(1.5f, 2.0f), 1.0f};
    MatmulValidationCase       testCase;
    testCase.outputs.emplace_back(
        Tensor::copyNativeValues(Shape{2}, std::span<const float>(expected)),
        Tensor::copyNativeValues(Shape{2}, std::span<const float>(observed)));

    const MatmulValidationSummary summary
        = validateMatmulOutputs({.computeUlp = true}, std::span(&testCase, 1));
    EXPECT_DOUBLE_EQ(summary.maximumUlp, 0.5);
    EXPECT_DOUBLE_EQ(summary.averageUlp, 0.25);
}

TEST(HostUnitMatmulValidation, smoke_UnitCheckPreservesNonFiniteSemantics)
{
    using namespace hipblaslt::hostnumerics;

    const float          nan = std::numeric_limits<float>::quiet_NaN();
    MatmulValidationCase matching;
    MatmulValidationCase mismatching;
    matching.outputs.push_back(scalarComparison(nan, nan));
    mismatching.outputs.push_back(scalarComparison(nan, 1.0f));
    const MatmulValidationOptions options{.compareAllClose = true};

    EXPECT_TRUE(validateMatmulOutputs(options, std::span(&matching, 1)).passed);
    EXPECT_FALSE(validateMatmulOutputs(options, std::span(&mismatching, 1)).passed);
}

TEST(HostUnitMatmulValidation, smoke_NormOnlyPreservesNonFiniteConsistencyCheck)
{
    using namespace hipblaslt::hostnumerics;

    const float          infinity = std::numeric_limits<float>::infinity();
    MatmulValidationCase mismatching;
    mismatching.outputs.push_back(scalarComparison(infinity, 1.0f));

    EXPECT_FALSE(validateMatmulOutputs({.compareNorm = true}, std::span(&mismatching, 1)).passed);
    const MatmulValidationOptions search{.compareNorm = true, .searchAllClose = true};
    EXPECT_FALSE(validateMatmulOutputs(search, std::span(&mismatching, 1)).passed);
    mismatching.outputs.front() = scalarComparison(infinity, infinity);
    const auto matching         = validateMatmulOutputs(search, std::span(&mismatching, 1));
    EXPECT_TRUE(matching.passed);
    EXPECT_TRUE(matching.outputCheckFailures.empty());
    const float nan             = std::numeric_limits<float>::quiet_NaN();
    mismatching.outputs.front() = scalarComparison(nan, nan);
    EXPECT_FALSE(validateMatmulOutputs(search, std::span(&mismatching, 1)).passed);
}

TEST(HostUnitMatmulValidation, smoke_NormDistinguishesZeroFromALostResult)
{
    using namespace hipblaslt::hostnumerics;

    MatmulValidationCase testCase;
    testCase.outputs.push_back(scalarComparison(0.0f, -0.0f));
    const auto validate = [&] {
        return validateMatmulOutputs({.compareNorm = true, .assertNorm = true},
                                     std::span(&testCase, 1));
    };
    EXPECT_TRUE(validate().passed);
    // Both norms are below double epsilon, but losing the whole result is a 100% error.
    testCase.outputs.front() = scalarComparison(0x1p-53f, 0.0f);
    const auto lost          = validate();
    EXPECT_FALSE(lost.passed);
    EXPECT_DOUBLE_EQ(lost.relativeFrobeniusError, 1.0);
    testCase.outputs.front() = scalarComparison(100000.0f, 100001.0f);
    EXPECT_FALSE(validate().passed); // Exactly at the strict FP32 limit.
}

TEST(HostUnitMatmulValidation, smoke_AllCloseRejectsInfiniteResultForFiniteReference)
{
    using namespace hipblaslt::hostnumerics;

    // An infinite result also makes rtol * |result| infinite. Check its class first.
    MatmulValidationCase testCase;
    testCase.outputs.push_back(scalarComparison(1.0f, std::numeric_limits<float>::infinity()));
    const auto summary = validateMatmulOutputs({.searchAllClose = true, .assertAllClose = true},
                                               std::span(&testCase, 1));
    EXPECT_FALSE(summary.passed);
    ASSERT_TRUE(summary.allCloseFailure);
    EXPECT_EQ(summary.allCloseFailure->badCount, 1u);
}

TEST(HostUnitMatmulValidation, smoke_NormKeepsFiniteErrorAndEarlierSpecialValueFailure)
{
    using namespace hipblaslt::hostnumerics;
    using roc::hostnumerics::ScalarType;

    // The other entry in the first batch changes from 2 to 3. Its error is 1/2
    // after excluding the matching non-finite pair. The last batch is exact.
    BatchedOutputs outputs(ScalarType::Float32, 1, 2, 2);
    outputs.observed.storeFrom({0, 1, 0}, 3.0, truncateAndWrap);
    for(bool nan : {false, true})
    {
        const double value = nan ? std::numeric_limits<double>::quiet_NaN()
                                 : std::numeric_limits<double>::infinity();
        outputs.expected.storeFrom({0, 0, 0}, value, truncateAndWrap);
        outputs.observed.storeFrom({0, 0, 0}, value, truncateAndWrap);
        MatmulValidationCase testCase;
        testCase.outputs.emplace_back(outputs.expected, outputs.observed);
        for(bool search : {false, true})
        {
            SCOPED_TRACE(::testing::Message() << "nan=" << nan << " search=" << search);
            const auto summary = validateMatmulOutputs(
                {.compareNorm = true, .searchAllClose = search}, std::span(&testCase, 1));
            EXPECT_EQ(summary.passed, !nan);
            EXPECT_DOUBLE_EQ(summary.relativeFrobeniusError, 0.5);
            ASSERT_FALSE(summary.outputCheckFailures.empty());
            EXPECT_EQ(summary.outputCheckFailures.front().batch, 0u);
        }
    }
}

TEST(HostUnitMatmulValidation, smoke_NormChecksBatchCountsBeforeSlicing)
{
    using namespace hipblaslt::hostnumerics;
    using namespace roc::hostnumerics;

    MatmulValidationCase testCase;
    EXPECT_TRUE(validateMatmulOutputs({.compareNorm = true}, std::span(&testCase, 1)).passed);
    testCase.outputs.emplace_back(Tensor(ScalarType::Float32, Shape{1, 2, 1}),
                                  Tensor(ScalarType::Float32, Shape{1, 2, 2}));
    EXPECT_THROW((void)validateMatmulOutputs({.compareNorm = true}, std::span(&testCase, 1)),
                 std::runtime_error);
}

// Norm and all-close failures are recorded without assertNorm, so a benchmark can count them.
TEST(HostUnitMatmulValidation, smoke_WrongLaterBatchRecordsNormAndAllCloseFailures)
{
    using Kind = hipblaslt::hostnumerics::MatmulOutputCheckFailure::Kind;
    using roc::hostnumerics::ScalarType;

    BatchedOutputs outputs(ScalarType::Float32, 8, 4, 3);
    outputs.observed.storeFrom({5, 0, 2}, 7.0, truncateAndWrap);
    const auto summary = outputs.validate(ScalarType::Float32);
    EXPECT_TRUE(summary.passed);
    EXPECT_GT(summary.relativeFrobeniusError, 0.1);
    EXPECT_EQ(summary.absoluteTolerance, 1.0);
    ASSERT_EQ(summary.outputCheckFailures.size(), 2u);
    EXPECT_EQ(summary.outputCheckFailures[0].kind, Kind::Norm);
    EXPECT_EQ(summary.outputCheckFailures[0].batch, 2u);
    EXPECT_DOUBLE_EQ(summary.outputCheckFailures[0].limit, 1e-5);
    EXPECT_EQ(summary.outputCheckFailures[1].kind, Kind::AllClose);
}

TEST(HostUnitMatmulValidation, smoke_MatchingPointerArrayRecordsNoFailure)
{
    using namespace hipblaslt::hostnumerics;

    MatmulValidationCase testCase;
    for(size_t batch = 0; batch < 3; ++batch)
        testCase.outputs.push_back(scalarComparison(1.0f + batch, 1.0f + batch));
    const auto summary = validateMatmulOutputs({.compareNorm = true, .searchAllClose = true},
                                               std::span(&testCase, 1));
    EXPECT_TRUE(summary.outputCheckFailures.empty());
    EXPECT_EQ(summary.relativeFrobeniusError, 0.0);
    EXPECT_EQ(summary.absoluteTolerance, 1e-6);
}

// Each batch is off by about 4e-6 relative, under the f32 limit of 1e-5. The reported
// error sums the eight batches past the limit, but each batch passes on its own.
TEST(HostUnitMatmulValidation, smoke_AccurateBatchesDoNotAddUpToNormFailure)
{
    using roc::hostnumerics::ScalarType;

    using namespace hipblaslt::hostnumerics;
    for(bool auxiliary : {false, true})
    {
        SCOPED_TRACE(auxiliary ? "E" : "D");
        BatchedOutputs outputs(ScalarType::Float32, 8, 4, 8);
        for(size_t batch = 0; batch < 8; ++batch)
            outputs.scaleBatch(batch, 1.000004);
        MatmulValidationCase             testCase;
        MatmulValidationCase::TensorPair pair{outputs.expected, outputs.observed};
        if(auxiliary)
        {
            testCase.outputs.emplace_back(outputs.expected, outputs.expected);
            testCase.auxiliary = MatmulValidationCase::SideOutput{pair, pair, true};
        }
        else
            testCase.outputs.push_back(pair);
        const auto validate = [&] {
            return validateMatmulOutputs({.compareNorm = true, .assertNorm = true},
                                         std::span(&testCase, 1));
        };
        const auto summary = validate();
        EXPECT_TRUE(summary.passed);
        EXPECT_TRUE(summary.outputCheckFailures.empty());
        EXPECT_GT(summary.relativeFrobeniusError, 1e-5);
        outputs.scaleBatch(7, 2.0);
        EXPECT_FALSE(validate().passed);
    }
}

TEST(HostUnitMatmulValidation, smoke_PointerArrayNormFailureNamesItsBatch)
{
    using namespace hipblaslt::hostnumerics;

    MatmulValidationCase testCase;
    testCase.outputs.push_back(scalarComparison(1.0f, 1.0f));
    testCase.outputs.push_back(scalarComparison(1.0f, 1.5f));
    testCase.outputs.push_back(scalarComparison(1.0f, 1.0f));
    const auto summary = validateMatmulOutputs({.compareNorm = true}, std::span(&testCase, 1));
    ASSERT_EQ(summary.outputCheckFailures.size(), 1u);
    EXPECT_EQ(summary.outputCheckFailures[0].batch, 1u);
    EXPECT_DOUBLE_EQ(summary.outputCheckFailures[0].error, 0.5);
}

TEST(HostUnitMatmulValidation, smoke_MixedPrecisionNormUsesGemmTolerance)
{
    using roc::hostnumerics::ScalarType;

    BatchedOutputs outputs(ScalarType::Float32, 8, 4, 1);
    outputs.scaleBatch(0, 1.001);
    const auto summary = outputs.validate(ScalarType::Float16);
    EXPECT_TRUE(summary.outputCheckFailures.empty());
    EXPECT_GT(summary.relativeFrobeniusError, *norm_tolerance(ScalarType::Float32));
    EXPECT_DOUBLE_EQ(
        *norm_tolerance(
            ScalarType::Float32, HIPBLAS_COMPUTE_32F, ScalarType::Float16, ScalarType::Float16),
        0.01);
    EXPECT_DOUBLE_EQ(
        *norm_tolerance(
            ScalarType::Float16, HIPBLAS_COMPUTE_32F, ScalarType::BFloat16, ScalarType::BFloat16),
        0.1);
    EXPECT_DOUBLE_EQ(*norm_tolerance(ScalarType::Float32,
                                     HIPBLAS_COMPUTE_32F_FAST_16BF,
                                     ScalarType::Float32,
                                     ScalarType::Float32),
                     0.5);
}

// F16 output uses the f16 limit of 0.01: a 0.4% error passes, which the f32 limit would
// fail, and a 2% error fails, which the bf16 limit would pass. All-close passes both.
TEST(HostUnitMatmulValidation, smoke_HalfOutputNormUsesHalfTolerance)
{
    using Kind = hipblaslt::hostnumerics::MatmulOutputCheckFailure::Kind;
    using roc::hostnumerics::ScalarType;

    BatchedOutputs withinLimit(ScalarType::Float16, 8, 4, 2);
    BatchedOutputs beyondLimit(ScalarType::Float16, 8, 4, 2);
    for(size_t batch = 0; batch < 2; ++batch)
    {
        withinLimit.scaleBatch(batch, 1.004);
        beyondLimit.scaleBatch(batch, 1.02);
    }
    const auto within = withinLimit.validate(ScalarType::Float16);
    EXPECT_TRUE(within.outputCheckFailures.empty());
    EXPECT_GT(within.relativeFrobeniusError, *norm_tolerance(ScalarType::Float32));
    const auto beyond = beyondLimit.validate(ScalarType::Float16);
    ASSERT_EQ(beyond.outputCheckFailures.size(), 1u);
    EXPECT_EQ(beyond.outputCheckFailures[0].kind, Kind::Norm);
}

// The norm check of a bias gradient reads only the bias vector's length. Values beyond it are
// mismatched sentinels, so a check that read further would fail.
TEST(HostUnitMatmulValidation, smoke_BiasGradientNormReadsOnlyTheVector)
{
    using namespace hipblaslt::hostnumerics;
    using namespace roc::hostnumerics;
    using Output = MatmulOutputCheckFailure::Output;

    for(size_t length : {2u, 5u})
    {
        constexpr size_t capacity = 5;
        Tensor           expectedStorage(ScalarType::Float32, Shape{capacity});
        Tensor           observedStorage(ScalarType::Float32, Shape{capacity});
        for(size_t i = 0; i < capacity; ++i)
        {
            expectedStorage.storeFrom({i}, 1.0, truncateAndWrap);
            observedStorage.storeFrom({i}, i < length ? 1.0 : 1000.0, truncateAndWrap);
        }
        const Layout vector = Layout::contiguousLastDimensionFastest(Shape{length});
        const MatmulValidationCase::TensorPair bias{expectedStorage.shareStorageWithLayout(vector),
                                                    observedStorage.shareStorageWithLayout(vector)};
        MatmulValidationCase                   testCase;
        testCase.outputs.push_back({Tensor(1.0f), Tensor(1.0f)});
        testCase.bias = MatmulValidationCase::SideOutput{bias, bias, false};

        for(bool corrupt : {false, true})
        {
            SCOPED_TRACE(::testing::Message() << "length=" << length << " corrupt=" << corrupt);
            observedStorage.storeFrom({length - 1}, corrupt ? 2.0 : 1.0, truncateAndWrap);
            const auto summary = validateMatmulOutputs({.compareNorm = true, .assertNorm = true},
                                                       std::span(&testCase, 1));
            EXPECT_EQ(summary.passed, !corrupt);
            ASSERT_EQ(summary.outputCheckFailures.size(), corrupt ? 1u : 0u);
            if(corrupt)
            {
                EXPECT_EQ(summary.outputCheckFailures[0].output, Output::Bias);
                EXPECT_GT(summary.outputCheckFailures[0].error, 0.1);
            }
            else
                EXPECT_EQ(summary.relativeFrobeniusError, 0.0);
        }
    }
}

// amaxD is one value for the whole GEMM. Mismatched sentinels after it make a per-batch read fail.
TEST(HostUnitMatmulValidation, smoke_AmaxChecksOneValuePerGemm)
{
    using namespace hipblaslt::hostnumerics;
    using namespace roc::hostnumerics;
    using Output = MatmulOutputCheckFailure::Output;

    Tensor expectedStorage(ScalarType::Float32, Shape{3});
    Tensor observedStorage(ScalarType::Float32, Shape{3});
    for(size_t i = 0; i < 3; ++i)
    {
        expectedStorage.storeFrom({i}, 1.0, truncateAndWrap);
        observedStorage.storeFrom({i}, 1000.0, truncateAndWrap);
    }
    const Layout scalar = Layout::contiguousLastDimensionFastest(Shape{1});
    const MatmulValidationCase::TensorPair amax{expectedStorage.shareStorageWithLayout(scalar),
                                                observedStorage.shareStorageWithLayout(scalar)};
    MatmulValidationCase                   testCase;
    testCase.outputs.push_back({Tensor(1.0f), Tensor(1.0f)});
    testCase.maximum = MatmulValidationCase::SideOutput{amax, amax, false};

    for(bool unit : {false, true})
        for(bool corrupt : {false, true})
        {
            SCOPED_TRACE(::testing::Message() << "unit=" << unit << " corrupt=" << corrupt);
            observedStorage.storeFrom({0}, corrupt ? 2.0 : 1.0, truncateAndWrap);
            const auto summary = validateMatmulOutputs(
                {.compareAllClose = unit, .compareNorm = !unit, .assertNorm = true},
                std::span(&testCase, 1));
            EXPECT_EQ(summary.passed, !corrupt);
            // Only the norm check records a failure for the benchmark to count.
            ASSERT_EQ(summary.outputCheckFailures.size(), corrupt && !unit ? 1u : 0u);
            if(corrupt && !unit)
            {
                EXPECT_EQ(summary.outputCheckFailures[0].output, Output::Maximum);
                EXPECT_EQ(summary.outputCheckFailures[0].batch, 0u);
                EXPECT_DOUBLE_EQ(summary.outputCheckFailures[0].error, 1.0);
            }
        }
}

// A wrong E is recorded under its own name, apart from D, whether or not the norm is asserted.
TEST(HostUnitMatmulValidation, smoke_WrongAuxiliaryIsRecordedApartFromD)
{
    using namespace hipblaslt::hostnumerics;
    using roc::hostnumerics::ScalarType;
    using Output = MatmulOutputCheckFailure::Output;

    BatchedOutputs auxiliary(ScalarType::Float32, 8, 4, 3);
    auxiliary.observed.storeFrom({5, 0, 2}, 7.0, truncateAndWrap);
    MatmulValidationCase testCase;
    testCase.outputs.emplace_back(auxiliary.expected, auxiliary.expected);
    MatmulValidationCase::TensorPair pair{auxiliary.expected, auxiliary.observed};
    testCase.auxiliary = MatmulValidationCase::SideOutput{pair, pair, true};

    const auto summary = validateMatmulOutputs({.compareNorm = true}, std::span(&testCase, 1));
    EXPECT_TRUE(summary.passed);
    ASSERT_EQ(summary.outputCheckFailures.size(), 1u);
    EXPECT_EQ(summary.outputCheckFailures[0].output, Output::Auxiliary);
    EXPECT_EQ(summary.outputCheckFailures[0].batch, 2u);
    EXPECT_STREQ(outputName(Output::Auxiliary), "E");
}

// One bad batch out of eight fails the asserted norm check of D or E and is named, although the
// mean error over the batches is under the limit.
TEST(HostUnitMatmulValidation, smoke_NormAssertRejectsOneBadBatch)
{
    using namespace hipblaslt::hostnumerics;
    using roc::hostnumerics::ScalarType;
    using Output = MatmulOutputCheckFailure::Output;

    for(bool auxiliary : {false, true})
    {
        SCOPED_TRACE(auxiliary ? "E" : "D");
        BatchedOutputs outputs(ScalarType::Float32, 1, 1, 8);
        outputs.expected.storeFrom({0, 0, 7}, 1.0, truncateAndWrap);
        outputs.observed.storeFrom({0, 0, 7}, 1.00004, truncateAndWrap);
        MatmulValidationCase             testCase;
        MatmulValidationCase::TensorPair pair{outputs.expected, outputs.observed};
        if(auxiliary)
        {
            testCase.outputs.emplace_back(outputs.expected, outputs.expected);
            testCase.auxiliary = MatmulValidationCase::SideOutput{pair, pair, true};
        }
        else
            testCase.outputs.push_back(pair);
        const auto summary = validateMatmulOutputs({.compareNorm = true, .assertNorm = true},
                                                   std::span(&testCase, 1));
        EXPECT_FALSE(summary.passed);
        ASSERT_EQ(summary.outputCheckFailures.size(), 1u);
        EXPECT_EQ(summary.outputCheckFailures[0].output, auxiliary ? Output::Auxiliary : Output::D);
        EXPECT_EQ(summary.outputCheckFailures[0].batch, 7u);
        EXPECT_GT(summary.relativeFrobeniusError, 1e-5);
        EXPECT_LT(summary.relativeFrobeniusError / 8, 1e-5);
    }
}

// An all-close failure of D fails the summary when asserted, even when the norm check passes.
// One of 4096 f16 elements is off by 1, which keeps the error under the f16 norm limit of 0.01
// and puts the element outside every all-close tolerance.
TEST(HostUnitMatmulValidation, smoke_AssertedAllCloseFailureFailsEvenWhenNormPasses)
{
    using namespace hipblaslt::hostnumerics;
    using roc::hostnumerics::ScalarType;
    using Kind = MatmulOutputCheckFailure::Kind;

    BatchedOutputs outputs(ScalarType::Float16, 64, 64, 1);
    outputs.observed.storeFrom({36, 1, 0}, 3.0, truncateAndWrap);
    MatmulValidationCase testCase;
    testCase.outputs.emplace_back(outputs.expected, outputs.observed);
    for(bool assertAllClose : {false, true})
    {
        SCOPED_TRACE(assertAllClose);
        const auto summary = validateMatmulOutputs({.compareNorm    = true,
                                                    .searchAllClose = true,
                                                    .assertNorm     = true,
                                                    .assertAllClose = assertAllClose,
                                                    .inputTypeA     = ScalarType::Float16,
                                                    .inputTypeB     = ScalarType::Float16},
                                                   std::span(&testCase, 1));
        EXPECT_EQ(summary.passed, !assertAllClose);
        EXPECT_LT(summary.relativeFrobeniusError, 0.01);
        EXPECT_EQ(summary.absoluteTolerance, 1.0);
        ASSERT_EQ(summary.outputCheckFailures.size(), 1u);
        EXPECT_EQ(summary.outputCheckFailures[0].kind, Kind::AllClose);
    }
}

// An output type without a norm limit is recorded as not verified and fails an asserted check:
// an uncomputed error is not evidence of a correct result.
TEST(HostUnitMatmulValidation, smoke_OutputWithoutNormLimitIsNotVerified)
{
    using namespace hipblaslt::hostnumerics;
    using roc::hostnumerics::ScalarType;
    using Kind   = MatmulOutputCheckFailure::Kind;
    using Output = MatmulOutputCheckFailure::Output;

    ASSERT_FALSE(norm_tolerance(ScalarType::Int16));
    for(bool auxiliary : {false, true})
        for(bool assertNorm : {false, true})
        {
            SCOPED_TRACE(::testing::Message()
                         << "auxiliary=" << auxiliary << " assertNorm=" << assertNorm);
            BatchedOutputs                   outputs(ScalarType::Int16, 8, 4, 3);
            MatmulValidationCase             testCase;
            MatmulValidationCase::TensorPair pair{outputs.expected, outputs.observed};
            if(auxiliary)
            {
                BatchedOutputs d(ScalarType::Float32, 8, 4, 3);
                testCase.outputs.emplace_back(d.expected, d.observed);
                testCase.auxiliary = MatmulValidationCase::SideOutput{pair, pair, true};
            }
            else
                testCase.outputs.push_back(pair);
            const auto summary = validateMatmulOutputs({.compareNorm = true,
                                                        .assertNorm  = assertNorm,
                                                        .inputTypeA  = ScalarType::Int16,
                                                        .inputTypeB  = ScalarType::Int16},
                                                       std::span(&testCase, 1));
            EXPECT_EQ(summary.passed, !assertNorm);
            ASSERT_EQ(summary.outputCheckFailures.size(), 1u);
            EXPECT_EQ(summary.outputCheckFailures[0].kind, Kind::NormUnavailable);
            EXPECT_EQ(summary.outputCheckFailures[0].output,
                      auxiliary ? Output::Auxiliary : Output::D);
        }
}
