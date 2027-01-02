// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>
#include <vector>

#include <roc/hostnumerics/freivalds.hpp>
#include <roc/hostnumerics/generation.hpp>

#include "test_support.hpp"

using roc::hostnumerics::test::truncateAndWrap;

namespace {
using namespace roc::hostnumerics;

FreivaldsPlan requirePlan(FreivaldsPreparation preparation) {
    if (auto* failure = std::get_if<FreivaldsPreparationFailure>(&preparation))
        throw std::runtime_error(failure->reason);
    return std::get<FreivaldsPlan>(std::move(preparation));
}

TEST(Freivalds, PortableArithmeticAgainstPythonIntegers) {
    // Python arbitrary-precision (a*b) % (2**61-1), Random(10553).
    constexpr std::array<std::array<uint64_t, 3>, 13> cases{{
        {0ULL, 2305843009213693950ULL, 0ULL},
        {1ULL, 2305843009213693950ULL, 2305843009213693950ULL},
        {2305843009213693950ULL, 2305843009213693950ULL, 1ULL},
        {1073741823ULL, 2147483647ULL, 2305843005992468481ULL},
        {2305843009213693944ULL, 1152921504606846977ULL, 1152921504606846965ULL},
        {104216524951811245ULL, 298223097308506144ULL, 1086628811878190498ULL},
        {592387488533065461ULL, 1439522938617976405ULL, 488141800147647174ULL},
        {2267224452869148450ULL, 1746580757113766441ULL, 266036010684942379ULL},
        {22643363649869263ULL, 2238659301217645286ULL, 1394380869765904007ULL},
        {2302603675674544793ULL, 2007655769066124803ULL, 1042870232776945308ULL},
        {757340777883838368ULL, 705280989041101058ULL, 731033953114695433ULL},
        {1572943161541149861ULL, 829758084459182445ULL, 474383800946562170ULL},
        {767893914326189169ULL, 901514372969724752ULL, 678976497543470989ULL},
    }};
    for (const auto& c : cases) EXPECT_EQ(freivaldsMultiply(c[0], c[1]), c[2]);
    EXPECT_EQ(freivaldsAdd(freivaldsModulus - 1, 1), 0);
    EXPECT_EQ(freivaldsResidue(std::numeric_limits<int64_t>::min()), freivaldsModulus - 4);
    EXPECT_THROW(freivaldsMultiply(freivaldsModulus, 1), std::runtime_error);
    for (size_t i = 0; i < 100; ++i) {
        const auto value = freivaldsProbe(73, i);
        EXPECT_GT(value, 0);
        EXPECT_LT(value, freivaldsModulus);
        EXPECT_EQ(value, freivaldsProbe(73, i));
    }
}

TEST(Freivalds, DenseIntegerOracleWithScalesBiasRoundingAndSaturation) {
    constexpr size_t m = 13, n = 11, k = 129;
    const auto recipe = GenerationRecipe::realOnly(
        GenerationRecipe::uniformInteger({.lower = -2, .upper = 2}), 10553);
    auto a = generate(ScalarType::BFloat16, Shape{m, k}, recipe, Permutation::identity(2));
    auto b = generate(ScalarType::BFloat16, Shape{k, n}, recipe, Permutation::identity(2));
    auto c = generate(ScalarType::Float32, Shape{m, n}, recipe, Permutation::identity(2));
    Tensor row(ScalarType::Float32, Shape{m, 1}), col(ScalarType::Float32, Shape{n});
    Tensor bias(ScalarType::Float32, Shape{m, 1});
    for (size_t i = 0; i < m; ++i) {
        row.storeFrom({i, 0}, int(1 + i % 3), truncateAndWrap);
        bias.storeFrom({i, 0}, int(i % 5) - 2, truncateAndWrap);
    }
    for (size_t j = 0; j < n; ++j) col.storeFrom({j}, int(1 + j % 2), truncateAndWrap);
    EpilogueOptions e(ScalarType::Float32);
    e.inputScale = Tensor(3.0f);
    e.inputScaleFactors = {row, col};
    e.addendScale = Tensor(-2.0f);
    e.addend = c;
    e.bias = bias;
    e.outputScale = Tensor(2.0f);
    for (const auto type : {ScalarType::Float32, ScalarType::Float16, ScalarType::BFloat16,
                            ScalarType::Int8, ScalarType::Float8E4M3Fnuz}) {
        SCOPED_TRACE(static_cast<int>(type));
        auto plan =
            requirePlan(prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32}, e, type, 0, {}));
        Tensor d(type, Layout(Shape{m, n}, {1, ptrdiff_t(m + 7)}, 3));
        const ScalarConversionOptions conversion{
            IntegerRounding::TowardZero,     IntegerOverflow::Saturate,
            FloatingRounding::NearestEven,   FloatingSourcePrecision::Float32,
            FloatingOverflow::FormatDefault, E8M0Underflow::Nearest};
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < n; ++j) {
                int64_t sum = 0;
                for (size_t z = 0; z < k; ++z)
                    sum += a.loadAs<int64_t>({i, z}, truncateAndWrap) *
                           b.loadAs<int64_t>({z, j}, truncateAndWrap);
                const int64_t expected =
                    2 * (3 * int64_t(1 + i % 3) * int64_t(1 + j % 2) * sum -
                         2 * c.loadAs<int64_t>({i, j}, truncateAndWrap) + int64_t(i % 5) - 2);
                EXPECT_EQ(plan.exactValue(i, j), expected);
                d.storeFrom({i, j}, expected, conversion);
            }
        auto report = plan.check(d, std::numeric_limits<size_t>::max(), {});
        EXPECT_EQ(report.status, VerificationStatus::Passed) << report.reason;
        EXPECT_EQ(report.checkedElements, m * n);
        if (type == ScalarType::BFloat16 || type == ScalarType::Int8)
            EXPECT_GT(report.recomputedElements, 0);
        // Store a representable finite wrong value for every output format.
        const double correct = d.loadAs<double>({5, 7}, truncateAndWrap);
        d.storeFrom({5, 7}, correct == 1 ? 2 : 1, truncateAndWrap);
        report = plan.check(d, std::numeric_limits<size_t>::max(), {});
        EXPECT_EQ(report.status, VerificationStatus::Mismatch);
    }
}

TEST(Freivalds, ProjectsAddendAndBiasAtTheirUnexpandedShapes) {
    constexpr auto type = ScalarType::Float32;
    const auto a = Tensor::copyNativeValues<float>(Shape{2, 1}, std::array{1.f, -2.f});
    const auto b = Tensor::copyNativeValues<float>(Shape{1, 3}, std::array{1.f, -1.f, 2.f});
    constexpr std::array product{1, -1, 2, -2, 2, -4};
    struct Case {
        Tensor term;
        std::array<int, 6> dense;
    };
    const std::array row{2.f, -5.f, 1.f};
    const Case cases[] = {
        {Tensor(-3.f), {-3, -3, -3, -3, -3, -3}},
        {Tensor::copyNativeValues<float>(Shape{1}, std::array{4.f}), {4, 4, 4, 4, 4, 4}},
        {Tensor::copyNativeValues<float>(Shape{3}, row), {2, -5, 1, 2, -5, 1}},
        {Tensor::copyNativeValues<float>(Shape{1, 3}, row), {2, -5, 1, 2, -5, 1}},
        {Tensor::copyNativeStorage<float>(Layout(Shape{2, 1}, {-2, 1}, 3),
                                          std::array{0.5f, -1.f, 0.5f, 9.f}),
         {9, 9, 9, -1, -1, -1}},
        {Tensor::copyNativeValues<float>(Shape{2, 3}, std::array{1.f, -7.f, 3.f, 2.f, 4.f, -2.f}),
         {1, -7, 3, 2, 4, -2}},
    };
    for (const auto& [term, dense] : cases) {
        SCOPED_TRACE(testing::PrintToString(dense));
        for (bool asAddend : {true, false}) {
            SCOPED_TRACE(asAddend);
            EpilogueOptions e(type);
            if (asAddend) {
                e.addend = term;
                e.addendScale = Tensor(-2.f);
            } else {
                e.bias = term;
            }
            e.outputScale = Tensor(-3.f);
            FreivaldsLimits limits;
            const size_t work = 2 * (2 + 3 + term.elementCount());
            limits.maxPreparationMultiplyAdds = work - 1;
            const auto prepare = [&] {
                return prepareFreivalds(a, b, MatmulOptions{type}, e, type, 10553, limits);
            };
            EXPECT_EQ(std::get<FreivaldsPreparationFailure>(prepare()).status,
                      VerificationStatus::Incomplete);
            limits.maxPreparationMultiplyAdds = work;
            const auto plan = requirePlan(prepare());
            EXPECT_EQ(plan.statistics().preparationMultiplyAdds, work);
            EXPECT_EQ(plan.statistics().retainedInputBytes, (work / 2) * sizeof(float));
            const int coefficient = asAddend ? -2 : 1;
            Tensor d(type, Shape{2, 3});
            int bound = 0;
            for (size_t i = 0; i < dense.size(); ++i) {
                const int expected = -3 * (product[i] + coefficient * dense[i]);
                EXPECT_EQ(plan.exactValue(i / 3, i % 3), expected);
                d.storeFrom({i / 3, i % 3}, expected, truncateAndWrap);
                const int rowBound = i < 3 ? 2 : 4;
                bound = std::max(bound, 3 * (rowBound + std::abs(coefficient * dense[i])));
            }
            EXPECT_EQ(plan.statistics().maximumResultMagnitude, bound);
            EXPECT_EQ(plan.check(d, 0, {}).status, VerificationStatus::Passed);
            d.storeFrom({1, 2}, 1, truncateAndWrap);
            EXPECT_EQ(plan.check(d, 0, {}).status, VerificationStatus::Mismatch);
        }
    }
}

TEST(Freivalds, BroadcastBoundsApplyBeforeOutputScalingAndIgnoreInactiveAddend) {
    constexpr auto type = ScalarType::Float32;
    Tensor a(type, Shape{2, 0}), b(type, Shape{0, 3});
    EpilogueOptions e(type);
    e.outputScale = Tensor(0.f);
    e.addend = Tensor(0.5f);
    e.addendScale = Tensor(0.f);
    e.bias = Tensor::copyNativeValues<float>(Shape{2, 1}, std::array{1.f, 0x1p24f});
    FreivaldsLimits limits;
    limits.maxPreparationMultiplyAdds = 4;
    const auto prepare = [&] {
        return prepareFreivalds(a, b, MatmulOptions{type}, e, type, 0, limits);
    };
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(prepare()).status,
              VerificationStatus::Unsupported);
    e.bias->storeFrom({1, 0}, 7, truncateAndWrap);
    const auto plan = requirePlan(prepare());
    EXPECT_EQ(plan.statistics().preparationMultiplyAdds, 4);
    EXPECT_EQ(plan.check(Tensor(type, Shape{2, 3}), 0, {}).status, VerificationStatus::Passed);
}

TEST(Freivalds, ImmutableInputsAndSingleAndCancellingErrors) {
    Tensor a(ScalarType::Float32, Shape{2, 3}), b(ScalarType::Float32, Shape{3, 2});
    for (size_t i = 0; i < 2; ++i)
        for (size_t k = 0; k < 3; ++k) {
            a.storeFrom({i, k}, int(i + k + 1), truncateAndWrap);
            b.storeFrom({k, i}, int(k - i + 1), truncateAndWrap);
        }
    auto plan = requirePlan(prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32},
                                             EpilogueOptions{ScalarType::Float32},
                                             ScalarType::Float32, 0, {}));
    Tensor d(ScalarType::Float32, Shape{2, 2});
    for (size_t i = 0; i < 2; ++i)
        for (size_t j = 0; j < 2; ++j) {
            int64_t sum = 0;
            for (size_t k = 0; k < 3; ++k)
                sum += a.loadAs<int64_t>({i, k}, truncateAndWrap) *
                       b.loadAs<int64_t>({k, j}, truncateAndWrap);
            d.storeFrom({i, j}, sum, truncateAndWrap);
        }
    a.storeFrom({0, 0}, 99, truncateAndWrap);
    b.storeFrom({0, 0}, -7, truncateAndWrap);
    EXPECT_EQ(plan.check(d, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Passed);
    d.storeFrom({1, 0}, d.loadAs<int>({1, 0}, truncateAndWrap) + 1, truncateAndWrap);
    auto result = plan.check(d, std::numeric_limits<size_t>::max(), {});
    EXPECT_EQ(result.status, VerificationStatus::Mismatch);
    EXPECT_EQ(result.badRows, (std::vector<size_t>{1}));
    EXPECT_EQ(result.badColumns, (std::vector<size_t>{0}));
    d.storeFrom({1, 1}, d.loadAs<int>({1, 1}, truncateAndWrap) - 1, truncateAndWrap);
    EXPECT_EQ(plan.check(d, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Mismatch);
}

TEST(Freivalds, BoundedAccumulationRetainsExactDefaultAndDetectsCorruption) {
    // GFX11 DOT2 can return 2^-23 for -2 + 1*1 + 1*1. See rocm-systems#12056.
    Tensor a(ScalarType::Float32, Shape{1, 4}), b(ScalarType::Float32, Shape{4, 1});
    a.storeFrom({0, 0}, -2, truncateAndWrap);
    a.storeFrom({0, 2}, 1, truncateAndWrap);
    a.storeFrom({0, 3}, 1, truncateAndWrap);
    for (size_t k = 0; k < 4; ++k) b.storeFrom({k, 0}, 1, truncateAndWrap);
    constexpr size_t budget = 4;
    const FreivaldsCheckOptions options{.maximumAbsoluteComputationError = 0x1p-20};
    for (const auto type : {ScalarType::Float32, ScalarType::Float16, ScalarType::BFloat16}) {
        const auto plan =
            requirePlan(prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32},
                                         EpilogueOptions{ScalarType::Float32}, type, 0, {}));
        Tensor d(type, Shape{1, 1});
        d.storeFrom({0, 0}, 0x1p-23, truncateAndWrap);
        EXPECT_EQ(plan.check(d, std::numeric_limits<size_t>::max(), {}).status,
                  VerificationStatus::Mismatch);
        const auto check = plan.check(d, budget, options);
        EXPECT_EQ(check.status, VerificationStatus::Passed);
        EXPECT_EQ(check.recomputedElements, 1);
        EXPECT_EQ(plan.check(d, 0, options).status, VerificationStatus::Incomplete);
        d.storeFrom({0, 0}, 1, truncateAndWrap);
        EXPECT_EQ(plan.check(d, budget, options).status, VerificationStatus::Mismatch);
        d.storeFrom({0, 0}, 0x1p-8, truncateAndWrap);
        EXPECT_EQ(plan.check(d, budget, options).status, VerificationStatus::Mismatch);
        d.storeFrom({0, 0}, std::numeric_limits<double>::quiet_NaN(), truncateAndWrap);
        EXPECT_EQ(plan.check(d, budget, options).status, VerificationStatus::Mismatch);
        d.storeFrom({0, 0}, std::numeric_limits<double>::infinity(), truncateAndWrap);
        EXPECT_EQ(plan.check(d, budget, options).status, VerificationStatus::Mismatch);
        for (const double invalid : {-1.0, 0.5, std::numeric_limits<double>::infinity(),
                                     std::numeric_limits<double>::quiet_NaN()})
            EXPECT_EQ(plan.check(d, budget, {invalid}).status, VerificationStatus::Unsupported);
    }
}

TEST(Freivalds, ComputationBoundIncludesOutputRoundingTies) {
    Tensor a(ScalarType::Float32, Shape{2, 1}), b(ScalarType::Float32, Shape{1, 1});
    b.storeFrom({0, 0}, 1, truncateAndWrap);
    // The perturbation survives the F32 conversion preceding F16/BF16 encoding.
    const FreivaldsCheckOptions options{.maximumAbsoluteComputationError = 0x1p-8};
    for (const auto type : {ScalarType::Float16, ScalarType::BFloat16}) {
        const int midpoint = type == ScalarType::Float16 ? 2049 : 257;
        a.storeFrom({0, 0}, midpoint, truncateAndWrap);
        a.storeFrom({1, 0}, -midpoint, truncateAndWrap);
        const auto plan =
            requirePlan(prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32},
                                         EpilogueOptions{ScalarType::Float32}, type, 0, {}));
        Tensor d(type, Shape{2, 1});
        d.storeFrom({0, 0}, midpoint + 1, truncateAndWrap);
        d.storeFrom({1, 0}, -midpoint - 1, truncateAndWrap);
        EXPECT_EQ(plan.check(d, std::numeric_limits<size_t>::max(), {}).status,
                  VerificationStatus::Mismatch);
        EXPECT_EQ(plan.check(d, 2, options).status, VerificationStatus::Passed);
        d.storeFrom({0, 0}, midpoint + 3, truncateAndWrap);
        EXPECT_EQ(plan.check(d, 2, options).status, VerificationStatus::Mismatch);
    }
}

TEST(Freivalds, ComputationBoundCannotCrossConsecutiveIntegerBoundary) {
    const FreivaldsCheckOptions options{.maximumAbsoluteComputationError =
                                            std::nextafter(0.5, 0.0)};
    for (const auto type : {ScalarType::Float64, ScalarType::Float32, ScalarType::Float16,
                            ScalarType::BFloat16, ScalarType::Int32, ScalarType::Int8}) {
        SCOPED_TRACE(scalarTypeInfo(type).name);
        const double limit = type == ScalarType::Float16    ? 0x1p11
                             : type == ScalarType::BFloat16 ? 0x1p8
                             : type == ScalarType::Int8     ? 128
                                                            : 0x1p24;
        Tensor a(ScalarType::Float32, Shape{2, 1}), b(ScalarType::Float32, Shape{1, 1});
        a.storeFrom({0, 0}, limit - 1, truncateAndWrap);
        a.storeFrom({1, 0}, -limit + 1, truncateAndWrap);
        b.storeFrom({0, 0}, 1, truncateAndWrap);
        const auto plan =
            requirePlan(prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32},
                                         EpilogueOptions{ScalarType::Float32}, type, 0, {}));
        Tensor d(type, Shape{2, 1});
        d.storeFrom({0, 0}, limit - 1, truncateAndWrap);
        d.storeFrom({1, 0}, -limit + 1, truncateAndWrap);
        EXPECT_EQ(plan.check(d, 2, options).status, VerificationStatus::Passed);
        d.storeFrom({1, 0}, -limit, truncateAndWrap);
        EXPECT_EQ(plan.check(d, 2, options).status, VerificationStatus::Mismatch);
        if (type != ScalarType::Int8) {
            d.storeFrom({0, 0}, limit, truncateAndWrap);
            EXPECT_EQ(plan.check(d, 2, options).status, VerificationStatus::Mismatch);
        }
    }
    Tensor a(ScalarType::Float64, Shape{1, 1}), b(ScalarType::Float64, Shape{1, 1});
    a.storeFrom({0, 0}, 0x1p50, truncateAndWrap);
    b.storeFrom({0, 0}, 1, truncateAndWrap);
    const auto plan = requirePlan(prepareFreivalds(a, b, MatmulOptions(ScalarType::Float64),
                                                   EpilogueOptions(ScalarType::Float64),
                                                   ScalarType::Float64, 0, {}));
    Tensor d(ScalarType::Float64, Shape{1, 1});
    d.storeFrom({0, 0}, 0x1p50, truncateAndWrap);
    EXPECT_EQ(plan.check(d, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Passed);
    EXPECT_EQ(plan.check(d, 1, {0x1p-20}).status, VerificationStatus::Unsupported);
}

TEST(Freivalds, ExportedTensorsCannotMutatePlanState) {
    Tensor a(ScalarType::Float32, Shape{2, 1}), b(ScalarType::Float32, Shape{1, 2});
    a.storeFrom({0, 0}, 1, truncateAndWrap);
    a.storeFrom({1, 0}, 2, truncateAndWrap);
    b.storeFrom({0, 0}, 3, truncateAndWrap);
    b.storeFrom({0, 1}, 4, truncateAndWrap);
    const auto plan = requirePlan(prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32},
                                                   EpilogueOptions{ScalarType::Float32},
                                                   ScalarType::Float32, 0, {}));
    const auto request = plan.copyRequest();
    ASSERT_EQ(request.rightProbe.type(), ScalarType::UInt64);
    ASSERT_EQ(request.rightProbe.shape(), (Shape{2}));
    const auto right = request.rightProbe.loadAs<uint64_t>({0}, truncateAndWrap);
    const auto left = request.leftProbe.loadAs<uint64_t>({0}, truncateAndWrap);
    request.rightProbe.storeFrom({0}, 0, truncateAndWrap);
    request.leftProbe.storeFrom({0}, 0, truncateAndWrap);
    plan.copyExpectedRowSums().storeFrom({0}, 0, truncateAndWrap);
    plan.copyExpectedColumnSums().storeFrom({0}, 0, truncateAndWrap);
    EXPECT_EQ(plan.copyRequest().rightProbe.loadAs<uint64_t>({0}, truncateAndWrap), right);
    EXPECT_EQ(plan.copyRequest().leftProbe.loadAs<uint64_t>({0}, truncateAndWrap), left);
    auto d = matmul(a, b, ScalarType::Float32, MatmulOptions{ScalarType::Float32}, std::nullopt,
                    GemmBackend::Automatic);
    EXPECT_EQ(plan.check(d, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Passed);
    d.storeFrom({0, 0}, 4, truncateAndWrap);
    EXPECT_EQ(plan.check(d, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Mismatch);
}

TEST(Freivalds, StridedObservationsValidateTypeResiduesAndCompleteBackingStorage) {
    Tensor a(ScalarType::Float32, Shape{2, 0}), b(ScalarType::Float32, Shape{0, 3});
    FreivaldsLimits limits;
    limits.maxObservationBytes = 256;
    const auto plan = requirePlan(prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32},
                                                   EpilogueOptions{ScalarType::Float32},
                                                   ScalarType::Float32, 0, limits));
    FreivaldsObservation observation;
    observation.requestIdentity = plan.copyRequest().identity;
    observation.checkedElements = 6;
    observation.rowSums = Tensor(ScalarType::UInt64, Layout(Shape{2}, {2}, 1));
    observation.columnSums = Tensor(ScalarType::UInt64, Layout(Shape{3}, {-1}, 2));
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Passed);
    observation.columnSums.storeFrom({2}, freivaldsModulus - 1, truncateAndWrap);
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Mismatch);
    EXPECT_EQ(observation.columnSums.loadAs<uint64_t>({2}, truncateAndWrap), freivaldsModulus - 1);
    observation.columnSums.storeFrom({2}, freivaldsModulus, truncateAndWrap);
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Incomplete);
    observation.columnSums = Tensor(ScalarType::Int64, Shape{3});
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Incomplete);
    observation.columnSums = Tensor(ScalarType::UInt64, Shape{1, 3});
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Incomplete);
    observation.columnSums = Tensor::takeOwnershipOfEncodedBackingStorage(
        ScalarType::UInt64, Layout(Shape{3}, {1}, 0), std::vector<std::byte>(1024));
    const auto result = plan.check(observation, std::numeric_limits<size_t>::max(), {});
    EXPECT_EQ(result.status, VerificationStatus::Incomplete);
    EXPECT_NE(result.reason.find("storage budget"), std::string::npos);
}

TEST(Freivalds, ReducesModularPartialsWithArbitraryLayouts) {
    Tensor partials(ScalarType::UInt64, Layout(Shape{16, 2}, {1, 20}, 2));
    for (size_t chunk = 0; chunk < 16; ++chunk) {
        partials.storeFrom({chunk, 0}, freivaldsModulus - 1, truncateAndWrap);
        partials.storeFrom({chunk, 1}, chunk % 2 ? freivaldsModulus - 7 : 7, truncateAndWrap);
    }
    auto result = reduceFreivaldsProjections(partials);
    EXPECT_EQ(result.shape(), (Shape{2}));
    EXPECT_EQ(result.type(), ScalarType::UInt64);
    EXPECT_EQ(result.loadAs<uint64_t>({0}, truncateAndWrap), freivaldsModulus - 16);
    EXPECT_EQ(result.loadAs<uint64_t>({1}, truncateAndWrap), 0);
    result = reduceFreivaldsProjections(Tensor(ScalarType::UInt64, Shape{0, 2}));
    EXPECT_EQ(result.loadAs<uint64_t>({0}, truncateAndWrap), 0);
    EXPECT_EQ(result.loadAs<uint64_t>({1}, truncateAndWrap), 0);
    partials.storeFrom({13, 1}, freivaldsModulus, truncateAndWrap);
    EXPECT_THROW(reduceFreivaldsProjections(partials), std::runtime_error);
    EXPECT_THROW(reduceFreivaldsProjections(Tensor(ScalarType::Float64, Shape{2, 2})),
                 std::runtime_error);
    EXPECT_THROW(reduceFreivaldsProjections(Tensor(ScalarType::UInt64, Shape{2})),
                 std::runtime_error);
}

TEST(Freivalds, ObservationCompletenessAndExceptionBudgets) {
    Tensor a(ScalarType::Float32, Shape{2, 0}), b(ScalarType::Float32, Shape{0, 3});
    FreivaldsLimits limits;
    limits.maxRecomputeMultiplyAdds = 1;
    auto plan = requirePlan(prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32},
                                             EpilogueOptions{ScalarType::Float32},
                                             ScalarType::Float32, 0, limits));
    FreivaldsObservation observation;
    observation.requestIdentity = plan.copyRequest().identity;
    observation.checkedElements = 6;
    observation.rowSums = Tensor(ScalarType::UInt64, Shape{2});
    observation.columnSums = Tensor(ScalarType::UInt64, Shape{3});
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Passed);
    observation.requestIdentity++;
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Incomplete);
    observation.requestIdentity--;
    observation.checkedElements--;
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Incomplete);
    observation.checkedElements++;
    observation.exceptions = {{1, 2, 0}};
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Passed);
    observation.exceptions.push_back({1, 2, 0});
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Incomplete);
    observation.exceptions = {{7, 2, 0}};
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Incomplete);
    observation.exceptions = {{1, 2, std::numeric_limits<double>::quiet_NaN()}};
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Mismatch);
    observation.exceptions.clear();
    observation.rowSums.storeFrom({0}, freivaldsModulus, truncateAndWrap);
    EXPECT_EQ(plan.check(observation, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Incomplete);
}

TEST(Freivalds, ReportsRoundedMismatchesInObservationOrder) {
    // The last term takes each dot to +/-257 or +/-259. These BF16 ties round in
    // opposite directions. The projections omit all of them.
    constexpr size_t m = 16, n = 16, k = 65;
    Tensor signs(ScalarType::Int8, Shape{m, 1});
    for (size_t i = 0; i < m; ++i) signs.storeFrom({i, 0}, i % 2 ? -1 : 1, truncateAndWrap);
    std::vector<float> values(k * n, 4.0f);
    for (size_t j = 0; j < n; ++j) values[(k - 1) * n + j] = j % 2 ? 3.0f : 1.0f;
    FreivaldsLimits limits;
    limits.maxReportedIndices = 2;
    const auto plan = requirePlan(prepareFreivalds(
        signs.broadcastTo(Shape{m, k}), Tensor::copyNativeValues<float>(Shape{k, n}, values),
        MatmulOptions{ScalarType::Float32}, EpilogueOptions{ScalarType::Float32},
        ScalarType::BFloat16, 10553, limits));
    FreivaldsObservation observation;
    observation.requestIdentity = plan.requestIdentity();
    observation.checkedElements = m * n;
    observation.rowSums = Tensor(ScalarType::UInt64, Shape{m});
    observation.columnSums = Tensor(ScalarType::UInt64, Shape{n});
    auto& exceptions = observation.exceptions;
    for (size_t j = n; j-- > 0;)
        for (size_t i = 0; i < m; ++i)
            exceptions.push_back({i, j, (i % 2 ? -1 : 1) * (j % 2 ? 260.0 : 256.0)});

    const auto correct = plan.check(observation, m * n, {});
    EXPECT_EQ(correct.status, VerificationStatus::Passed);
    EXPECT_EQ(correct.recomputedElements, m * n);
    exceptions.front().storedValue = 0;
    exceptions[m * n / 2].storedValue = 0;
    exceptions.back().storedValue = 0;
    const auto corrupt = plan.check(observation, m * n, {});
    EXPECT_EQ(corrupt.status, VerificationStatus::Mismatch);
    EXPECT_EQ(corrupt.badElementCount, 3);
    EXPECT_EQ(corrupt.badRowCount, 0);
    EXPECT_EQ(corrupt.badColumnCount, 0);
    ASSERT_EQ(corrupt.badElements.size(), 2);
    EXPECT_EQ(corrupt.badElements[0].column, n - 1);
    EXPECT_EQ(corrupt.badElements[1].column, n / 2 - 1);
}

TEST(Freivalds, ChecksExplicitIntegerOutputConversion) {
    const Tensor input(ScalarType::Float32, Shape{1, 1});
    EpilogueOptions e(ScalarType::Float32);
    e.outputConversion = truncateAndWrap;
    auto prepare = [&] {
        return prepareFreivalds(input, input, MatmulOptions{ScalarType::Float32}, e,
                                ScalarType::Int8, 0, {});
    };
    EXPECT_TRUE(std::holds_alternative<FreivaldsPlan>(prepare()));
    e.outputConversion =
        ScalarConversionOptions{IntegerRounding::NearestEven, IntegerOverflow::Saturate};
    EXPECT_TRUE(std::holds_alternative<FreivaldsPlan>(prepare()));
    e.outputConversion->integerRounding = IntegerRounding::TowardZero;
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(prepare()).status,
              VerificationStatus::Unsupported);
}

TEST(Freivalds, RejectsInexactNonlinearAndOverBudgetProblems) {
    Tensor a(ScalarType::Float32, Shape{1, 2}), b(ScalarType::Float32, Shape{2, 1});
    a.storeFrom({0, 0}, 0x1p24f, truncateAndWrap);
    a.storeFrom({0, 1}, -0x1p24f, truncateAndWrap);
    b.storeFrom({0, 0}, 1.0f, truncateAndWrap);
    b.storeFrom({1, 0}, 1.0f, truncateAndWrap);
    auto rejected =
        prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32},
                         EpilogueOptions{ScalarType::Float32}, ScalarType::Float32, 0, {});
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(rejected).status,
              VerificationStatus::Unsupported);
    a.storeFrom({0, 0}, 0.5f, truncateAndWrap);
    EXPECT_EQ(
        std::get<FreivaldsPreparationFailure>(
            prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32},
                             EpilogueOptions{ScalarType::Float32}, ScalarType::Float32, 0, {}))
            .status,
        VerificationStatus::Unsupported);
    a.storeFrom({0, 0}, 1, truncateAndWrap);
    a.storeFrom({0, 1}, -1, truncateAndWrap);
    EpilogueOptions e(ScalarType::Float32);
    auto prepare = [&] {
        return prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32}, e, ScalarType::Float32, 0,
                                {});
    };
    ASSERT_TRUE(std::holds_alternative<FreivaldsPlan>(prepare()));
    e.inputScale = Tensor(std::complex<float>{1, 2});
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(prepare()).status,
              VerificationStatus::Unsupported);
    e.inputScale.reset();
    e.activation = ReluActivation{};
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(prepare()).status,
              VerificationStatus::Unsupported);
    e.activation = ActivationFunction{}.derivative();
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(prepare()).status,
              VerificationStatus::Unsupported);
    e.activation = ActivationFactor{IdentityActivation{}, Tensor(ScalarType::Float32, Shape{1, 1})};
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(prepare()).status,
              VerificationStatus::Unsupported);
    e.activation = IdentityActivation{};
    e.outputTransform = AffineTransform{Tensor(2.0f), Tensor(3.0f)};
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(prepare()).status,
              VerificationStatus::Unsupported);
    // Zero-storage inputs can describe a huge output. Refuse its summaries
    // before attempting a shape-sized allocation.
    Tensor hugeA(ScalarType::Float32, Shape{size_t{1} << 32, 0});
    Tensor emptyB(ScalarType::Float32, Shape{0, 1});
    EXPECT_EQ(
        std::get<FreivaldsPreparationFailure>(
            prepareFreivalds(hugeA, emptyB, MatmulOptions{ScalarType::Float32},
                             EpilogueOptions{ScalarType::Float32}, ScalarType::Float32, 0, {}))
            .status,
        VerificationStatus::Incomplete);
    Tensor emptyA(ScalarType::Float32, Shape{0, 3}), normalB(ScalarType::Float32, Shape{3, 7});
    auto empty = requirePlan(prepareFreivalds(emptyA, normalB, MatmulOptions{ScalarType::Float32},
                                              EpilogueOptions{ScalarType::Float32},
                                              ScalarType::Float32, 0, {}));
    EXPECT_EQ(
        empty
            .check(Tensor(ScalarType::Float32, Shape{0, 7}), std::numeric_limits<size_t>::max(), {})
            .status,
        VerificationStatus::Passed);
}

TEST(Freivalds, RefusesRepresentableOutputBeyondHalfAccumulatorExactRange) {
    Tensor a(ScalarType::Float16, Shape{1, 2}), b(ScalarType::Float16, Shape{2, 1});
    for (size_t k = 0; k < 2; ++k) {
        a.storeFrom({0, k}, 100.0f, truncateAndWrap);
        b.storeFrom({k, 0}, 100.0f, truncateAndWrap);
    }
    // 20000 is representable as half, but its partial sums exceed half's exact integer range.
    Tensor output(ScalarType::Float16, Shape{1, 1});
    output.storeFrom({0, 0}, 20000.0f, truncateAndWrap);
    ASSERT_EQ(output.loadAs<float>({0, 0}, truncateAndWrap), 20000.0f);
    const auto prepared =
        prepareFreivalds(a, b, MatmulOptions{ScalarType::Float16},
                         EpilogueOptions{ScalarType::Float16}, ScalarType::Float16, 0, {});
    ASSERT_TRUE(std::holds_alternative<FreivaldsPreparationFailure>(prepared));
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(prepared).status,
              VerificationStatus::Unsupported);
}

TEST(Freivalds, UsesMatmulOperandScalesAndCertifiesComputeConversion) {
    Tensor a(ScalarType::Float32, Shape{2, 3}), b(ScalarType::Float32, Shape{3, 2});
    for (size_t i = 0; i < 2; ++i)
        for (size_t k = 0; k < 3; ++k) {
            a.storeFrom({i, k}, int(i + k) - 1, truncateAndWrap);
            b.storeFrom({k, i}, int(k) - int(i), truncateAndWrap);
        }
    MatmulOptions operation(ScalarType::Float32);
    operation.computeTypeA = ScalarType::Float16;
    Tensor alongK(ScalarType::Float32, Shape{3});
    for (size_t k = 0; k < 3; ++k) alongK.storeFrom({k}, int(k + 1), truncateAndWrap);
    operation.preQuantizationScalesA = {Tensor(2.0f), alongK};
    operation.preQuantizationScalesB = {Tensor(-3.0f)};
    const auto plan = requirePlan(prepareFreivalds(
        a, b, operation, EpilogueOptions{ScalarType::Float32}, ScalarType::Float32, 0, {}));
    auto observed =
        matmul(a, b, ScalarType::Float32, operation, std::nullopt, GemmBackend::Automatic);
    EXPECT_EQ(plan.check(observed, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Passed);
    observed.storeFrom({1, 1}, observed.loadAs<float>({1, 1}, truncateAndWrap) + 1,
                       truncateAndWrap);
    EXPECT_EQ(plan.check(observed, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Mismatch);

    // Integer input alone is insufficient: quantizing 2049 to F16 loses a unit.
    operation.preQuantizationScalesA.clear();
    a.storeFrom({0, 0}, 2049.0f, truncateAndWrap);
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(
                  prepareFreivalds(a, b, operation, EpilogueOptions{ScalarType::Float32},
                                   ScalarType::Float32, 0, {}))
                  .status,
              VerificationStatus::Unsupported);
    // A subsequent zero must not hide an inexact scaling prefix.
    a.storeFrom({0, 0}, 1.0f, truncateAndWrap);
    operation.preQuantizationScalesA = {Tensor(0x1p53), Tensor(0.0f)};
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(
                  prepareFreivalds(a, b, operation, EpilogueOptions{ScalarType::Float32},
                                   ScalarType::Float32, 0, {}))
                  .status,
              VerificationStatus::Unsupported);

    operation.preQuantizationScalesA = {Tensor(2.0f)};
    FreivaldsLimits limits;
    limits.maxPreparationMultiplyAdds = 1;
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(
                  prepareFreivalds(a, b, operation, EpilogueOptions{ScalarType::Float32},
                                   ScalarType::Float32, 0, limits))
                  .status,
              VerificationStatus::Incomplete);
}

TEST(Freivalds, ObservationStorageIsBoundedBeforeCopiesAndExceptionGrowth) {
    Tensor a(ScalarType::Float32, Shape{2, 0}), b(ScalarType::Float32, Shape{0, 3});
    FreivaldsLimits limits;
    limits.maxObservationBytes = 256;
    auto plan = requirePlan(prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32},
                                             EpilogueOptions{ScalarType::Float32},
                                             ScalarType::Float32, 0, limits));
    EXPECT_EQ(plan.copyRequest().maximumExceptions, 2);
    Tensor d(ScalarType::Float32, Shape{2, 3});
    EXPECT_EQ(plan.check(d, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Passed);
    for (size_t j = 0; j < 3; ++j) d.storeFrom({0, j}, 0x1p24f, truncateAndWrap);
    EXPECT_EQ(plan.check(d, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Incomplete);

    FreivaldsObservation observation;
    observation.requestIdentity = plan.copyRequest().identity;
    observation.checkedElements = 6;
    observation.rowSums = Tensor(ScalarType::UInt64, Shape{2});
    observation.columnSums = Tensor(ScalarType::UInt64, Shape{3});
    observation.exceptions = {{1, 2, 0}, {1, 2, 0}};
    auto result = plan.check(observation, std::numeric_limits<size_t>::max(), {});
    EXPECT_EQ(result.status, VerificationStatus::Incomplete);
    EXPECT_NE(result.reason.find("duplicated"), std::string::npos);
    observation.exceptions.clear();
    observation.exceptions.reserve(3);
    result = plan.check(observation, std::numeric_limits<size_t>::max(), {});
    EXPECT_EQ(result.status, VerificationStatus::Incomplete);
    EXPECT_NE(result.reason.find("storage budget"), std::string::npos);
    limits.maxObservationBytes = 1;
    EXPECT_EQ(
        std::get<FreivaldsPreparationFailure>(
            prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32},
                             EpilogueOptions{ScalarType::Float32}, ScalarType::Float32, 0, limits))
            .status,
        VerificationStatus::Incomplete);
}

TEST(Freivalds, ZeroResultDoesNotHideInexactFactorPrefixes) {
    Tensor a(ScalarType::Float32, Shape{1, 1}), b(ScalarType::Float32, Shape{1, 1});
    EpilogueOptions epilogue(ScalarType::Float32);
    // (4097*4097) rounds in F32 before the later zero is encountered.
    epilogue.inputScaleFactors = {Tensor(4097.0f), Tensor(4097.0f), Tensor(0.0f)};
    auto result = prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32}, epilogue,
                                   ScalarType::Float32, 0, {});
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(result).status,
              VerificationStatus::Unsupported);
    // The same issue across a row and a column factor must be caught too.
    epilogue.inputScaleFactors[0] = Tensor(4097.0f).reshapeSharingStorage(Shape{1, 1});
    result = prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32}, epilogue,
                              ScalarType::Float32, 0, {});
    EXPECT_EQ(std::get<FreivaldsPreparationFailure>(result).status,
              VerificationStatus::Unsupported);
    epilogue.inputScaleFactors = {Tensor(0.0f), Tensor(4097.0f), Tensor(4097.0f)};
    auto plan = requirePlan(prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32}, epilogue,
                                             ScalarType::Float32, 0, {}));
    EXPECT_EQ(
        plan.check(Tensor(ScalarType::Float32, Shape{1, 1}), std::numeric_limits<size_t>::max(), {})
            .status,
        VerificationStatus::Passed);
}

TEST(Freivalds, WideIntegerComputationAndRoundedInfinity) {
    Tensor a(ScalarType::Float64, Shape{1, 3}), b(ScalarType::Float64, Shape{3, 1});
    a.storeFrom({0, 0}, 0x1p40, truncateAndWrap);
    a.storeFrom({0, 1}, 3.0, truncateAndWrap);
    a.storeFrom({0, 2}, -0x1p40, truncateAndWrap);
    for (size_t k = 0; k < 3; ++k) b.storeFrom({k, 0}, 1.0, truncateAndWrap);
    const MatmulOptions operation(ScalarType::Float64);
    const EpilogueOptions epilogue(ScalarType::Float64);
    auto plan =
        requirePlan(prepareFreivalds(a, b, operation, epilogue, ScalarType::Float64, 0, {}));
    Tensor d(ScalarType::Float64, Shape{1, 1});
    d.storeFrom({0, 0}, 3.0, truncateAndWrap);
    EXPECT_EQ(plan.check(d, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Passed);
    d.storeFrom({0, 0}, 4.0, truncateAndWrap);
    EXPECT_EQ(plan.check(d, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Mismatch);

    a.storeFrom({0, 2}, 0.0, truncateAndWrap);
    auto narrow =
        requirePlan(prepareFreivalds(a, b, operation, epilogue, ScalarType::Float16, 0, {}));
    Tensor half(ScalarType::Float16, Shape{1, 1});
    half.storeFrom({0, 0}, 0x1p40 + 3, truncateAndWrap);
    ASSERT_TRUE(std::isinf(half.loadAs<double>({0, 0}, truncateAndWrap)));
    EXPECT_EQ(narrow.check(half, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Passed);
    EXPECT_EQ(narrow.check(half, std::numeric_limits<size_t>::max(), {}).recomputedElements, 1U);
    EXPECT_EQ(narrow.check(half, 0, {}).status, VerificationStatus::Incomplete);
    half.storeFrom({0, 0}, -std::numeric_limits<double>::infinity(), truncateAndWrap);
    EXPECT_EQ(narrow.check(half, std::numeric_limits<size_t>::max(), {}).status,
              VerificationStatus::Mismatch);
}

TEST(Freivalds, RefusesModulusAliasesAndFractionalCoefficients) {
    Tensor a = Tensor(2.0f).reshapeSharingStorage(Shape{1, 1});
    Tensor b = Tensor(1.0f).reshapeSharingStorage(Shape{1, 1});
    EpilogueOptions epilogue(ScalarType::Float32);
    // An incorrect zero aliases +/- (2^61-1) under every modular probe.
    // Input certification must reject this before accepting any observation.
    for (int sign : {1, -1}) {
        epilogue.inputScale = Tensor(sign * 0x1p60);
        epilogue.bias = Tensor(float(-sign)).reshapeSharingStorage(Shape{1, 1});
        EXPECT_EQ(std::get<FreivaldsPreparationFailure>(
                      prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32}, epilogue,
                                       ScalarType::Float32, 0, {}))
                      .status,
                  VerificationStatus::Unsupported);
    }
    epilogue.inputScale = Tensor(1.0f);
    epilogue.bias = Tensor(-2.0f).reshapeSharingStorage(Shape{1, 1});
    EXPECT_EQ(
        requirePlan(prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32}, epilogue,
                                     ScalarType::Float32, 0, {}))
            .check(Tensor(ScalarType::Float32, Shape{1, 1}), std::numeric_limits<size_t>::max(), {})
            .status,
        VerificationStatus::Passed);
    for (int field = 0; field < 4; ++field) {
        EpilogueOptions fractional(ScalarType::Float32);
        switch (field) {
            case 0:
                fractional.inputScale = Tensor(0.5f);
                break;
            case 1:
                fractional.outputScale = Tensor(0.5f);
                break;
            case 2:
                fractional.inputScaleFactors = {Tensor(0.5f)};
                break;
            case 3:
                fractional.bias = Tensor(0.5f).reshapeSharingStorage(Shape{1, 1});
                break;
        }
        EXPECT_EQ(std::get<FreivaldsPreparationFailure>(
                      prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32}, fractional,
                                       ScalarType::Float32, 0, {}))
                      .status,
                  VerificationStatus::Unsupported);
    }
}

TEST(Freivalds, DetectsShiftedRowsAndDuplicatedColumns) {
    Tensor a(ScalarType::Float32, Shape{3, 1}), b(ScalarType::Float32, Shape{1, 4});
    for (size_t i = 0; i < 3; ++i) a.storeFrom({i, 0}, int(i + 1), truncateAndWrap);
    for (size_t j = 0; j < 4; ++j) b.storeFrom({0, j}, int(j + 2), truncateAndWrap);
    const auto plan = requirePlan(prepareFreivalds(a, b, MatmulOptions{ScalarType::Float32},
                                                   EpilogueOptions{ScalarType::Float32},
                                                   ScalarType::Float32, 0, {}));
    for (int fault = 0; fault < 3; ++fault) {
        Tensor d(ScalarType::Float32, Shape{3, 4});
        for (size_t i = 0; i < 3; ++i)
            for (size_t j = 0; j < 4; ++j) {
                const auto row = fault == 1 ? (i + 1) % 3 : i;
                const auto col = fault == 2 && j == 2 ? 1 : j;
                d.storeFrom({i, j}, int((row + 1) * (col + 2)), truncateAndWrap);
            }
        EXPECT_EQ(plan.check(d, std::numeric_limits<size_t>::max(), {}).status,
                  fault ? VerificationStatus::Mismatch : VerificationStatus::Passed);
    }
}
}  // namespace
