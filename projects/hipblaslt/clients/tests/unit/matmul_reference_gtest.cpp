// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <hipblaslt/hostnumerics/MatmulReference.hpp>

#include <cmath>
#include <complex>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace
{
    using namespace hipblaslt::hostnumerics;
    using namespace roc::hostnumerics;
    constexpr auto f32 = ScalarType::Float32;

    Tensor floats(Shape shape, std::initializer_list<float> values)
    {
        return Tensor::copyNativeValues<float>(shape, std::span(values));
    }

    void expectValues(const Tensor& actual, std::initializer_list<float> values)
    {
        ASSERT_EQ(actual.elementCount(), values.size());
        size_t i = 0;
        for(auto expected : values)
        {
            const size_t cols = actual.shape()[1];
            EXPECT_EQ(actual.loadAs<float>({i / cols, i % cols}, castConversion), expected) << i;
            ++i;
        }
    }

    // K = 1 and beta = 0: the non-integral data and alpha expose an accidental
    // float accumulator even for this small GEMM.
    TEST(HostUnitMatmulReference, smoke_Fp64GemmKeepsDoublePrecision)
    {
        const ScalarType accumulator = referenceAccumulatorType(HIP_R_64F);
        ASSERT_EQ(accumulator, ScalarType::Float64);

        constexpr size_t    m = 4, n = 3, k = 1;
        std::vector<double> aValues(m * k), bValues(k * n);
        for(size_t i = 0; i < m; i++)
            aValues[i] = 0.1 + 1e-3 * double(i);
        for(size_t j = 0; j < n; j++)
            bValues[j] = 0.3 - 1e-3 * double(j);
        const double alphaValue = 0.1;

        const Tensor a = Tensor::copyNativeStorage(
            Layout::contiguousFirstDimensionFastest(Shape{m, k}), std::span<const double>(aValues));
        const Tensor b = Tensor::copyNativeStorage(
            Layout::contiguousFirstDimensionFastest(Shape{k, n}), std::span<const double>(bValues));

        const Layout layout = Layout::contiguousFirstDimensionFastest(Shape{m, n});
        Tensor       d(ScalarType::Float64, layout);
        referenceMatmulInto(
            a, b, d, MatmulOptions(accumulator), {Tensor(alphaValue), Tensor(0.0)}, d);

        for(size_t j = 0; j < n; j++)
            for(size_t i = 0; i < m; i++)
                EXPECT_DOUBLE_EQ(d.loadAs<double>({i, j}, castConversion),
                                 alphaValue * aValues[i] * bValues[j])
                    << "i=" << i << " j=" << j;
    }

    TEST(HostUnitMatmulReference, smoke_Fp8ScalarScalesPreserveEpilogueRounding)
    {
        constexpr auto fp8 = ScalarType::Float8E4M3;
        const auto     a   = floats({1, 3}, {-9, -7, -3}).copyConvertedTo(fp8, castConversion);
        const auto     b   = floats({3, 1}, {9, 3, 1}).copyConvertedTo(fp8, castConversion);
        const auto     c   = floats({1, 1}, {4});
        const Tensor   d(fp8, Shape{1, 1});

        const Fp8ProductScales scales{Tensor(0.2f), Tensor(0.5f)};
        for(float beta : {0.0f, 0.5f})
        {
            SCOPED_TRACE(beta);
            std::optional<MatmulEpilogue> post;
            if(beta == 0.0f)
                post.emplace().bias = floats({1, 1}, {2});

            // The dot is -105. Adding 2 through bias or beta*C gives the E4M3
            // midpoint -8.5. Scaling A before accumulation rounds the result to -9.
            const MatmulScalars scalars{
                .alpha = Tensor(1.0f), .beta = Tensor(beta), .productScales = scales};
            referenceMatmulInto(a, b, c, MatmulOptions(f32), scalars, d, post);
            expectValues(d, {-8});
        }

        // (10 * 0.1f) * 0.1f reaches the same midpoint. Combining the two
        // scales before multiplying by alpha gives the next larger FP32 value.
        const Fp8ProductScales tenths{Tensor(0.1f), Tensor(0.1f)};
        const MatmulScalars    nonunit{
               .alpha = Tensor(10.0f), .beta = Tensor(0.5f), .productScales = tenths};
        referenceMatmulInto(a, b, c, MatmulOptions(f32), nonunit, d);
        expectValues(d, {-8});
    }

    TEST(HostUnitMatmulReference, smoke_WorkspaceFollowsLiveMatricesInOneBatch)
    {
        constexpr size_t       m = 5, n = 7, k = 3;
        constexpr size_t       matrix = m * n * sizeof(float);
        constexpr size_t       blas   = (m * k + k * n + m * n) * sizeof(float);
        const Tensor           one(1.0f), zero(0.0f);
        const ReferenceStorage plain{f32, f32};
        const ReferenceStorage post{.accumulatorType = f32, .outputType = f32, .epilogue = true};
        const ReferenceStorage gradient{
            .accumulatorType = f32, .outputType = f32, .epilogue = true, .reduceD = true};
        EXPECT_EQ(referenceWorkspaceBytes(m, n, k, one, zero, plain), blas);
        const ReferenceStorage scaled{
            .accumulatorType = f32, .outputType = f32, .scaleProduct = true};
        EXPECT_EQ(referenceWorkspaceBytes(m, n, k, one, zero, scaled), blas + matrix);
        EXPECT_EQ(referenceWorkspaceBytes(m, n, k, one, zero, {f32, f32, true}), blas + matrix);
        EXPECT_EQ(referenceWorkspaceBytes(m, n, k, one, zero, {f32, ScalarType::Int8}),
                  blas + matrix);
        EXPECT_EQ(referenceWorkspaceBytes(m, n, k, one, Tensor(std::complex<float>{0, 1}), plain),
                  blas + matrix);
        // No pinned batches, no raw output for a forward epilogue. BLAS has
        // already released its staging when a D gradient needs the raw matrix.
        EXPECT_EQ(referenceWorkspaceBytes(m, n, k, one, zero, post), blas + matrix);
        EXPECT_EQ(referenceWorkspaceBytes(m, n, k, one, one, gradient), blas + matrix);
        EXPECT_EQ(referenceWorkspaceBytes(m, n, k, zero, one, post), matrix);
        EXPECT_EQ(referenceWorkspaceBytes(m, n, k, zero, one, gradient), 2 * matrix);
        const auto halfZero = Tensor::scalar(ScalarType::Float16, 0, castConversion);
        EXPECT_EQ(referenceWorkspaceBytes(m, n, k, halfZero, one, post), matrix + matrix / 2);
        EXPECT_EQ(referenceWorkspaceBytes(m, n, 0, one, one, plain), matrix);
        EXPECT_EQ(referenceWorkspaceBytes(0, n, k, one, zero, plain), 0u);
        EXPECT_EQ(referenceWorkspaceBytes(m, 0, k, one, zero, plain), 0u);
        const size_t huge = std::numeric_limits<size_t>::max() / sizeof(float) / 2 + 1;
        EXPECT_THROW(referenceWorkspaceBytes(huge, 1, 1, one, zero, plain), std::runtime_error);
    }

    TEST(HostUnitMatmulReference, smoke_PureImaginaryBetaNeedsCWithoutAnExplicitScale)
    {
        using Complex     = std::complex<float>;
        const auto matrix = [](Complex value) {
            return Tensor::copyNativeValues<Complex>(Shape{1, 1}, std::span(&value, 1));
        };
        const Complex x{1, 2}, y{3, -1}, z{-2, 4}, beta{0, 1};
        const auto    d = matrix({});
        referenceMatmulInto(matrix(x),
                            matrix(y),
                            matrix(z),
                            MatmulOptions(d.type()),
                            {Tensor(Complex{1, 0}), Tensor(beta)},
                            d);
        EXPECT_EQ(d.loadAs<Complex>({0, 0}, castConversion), x * y + beta * z);
    }

    TEST(HostUnitMatmulReference, smoke_ScaledAddendBiasAuxiliaryAmaxAndSaturation)
    {
        const auto          a = floats({2, 1}, {1, -2});
        const auto          b = floats({1, 3}, {1, 2, -1});
        const auto          c = floats({2, 3}, {1, 1, 1, 1, 1, 1});
        const MatmulScalars scalars{Tensor(2.0f), Tensor(0.5f), Tensor(4.0f), Tensor(16.0f)};
        MatmulEpilogue      post;
        post.bias           = floats({2, 1}, {-1, 3});
        post.activation     = referenceActivation(hipblaslt_activation_type::relu, 0, 0);
        post.auxiliaryScale = Tensor(0.5f);

        const auto d    = Tensor(ScalarType::Int8, Layout(Shape{2, 3}, {1, 5}, 2));
        const auto e    = Tensor(f32, Layout(Shape{2, 3}, {1, 4}, 1));
        const auto amax = floats({1}, {0});
        post.auxiliary  = e;
        post.amax       = amax;
        referenceMatmulInto(a, b, c, MatmulOptions(f32), scalars, d, post);
        // E is scaled before ReLU. AMAX sees the activation before D scaling.
        expectValues(e, {1.5f, 2.5f, -0.5f, 0.5f, -1.5f, 4.5f});
        expectValues(d, {48, 80, 0, 16, 0, 127});
        EXPECT_EQ(amax.loadAs<float>({0}, castConversion), 9);
        amax.storeFrom({0}, 12, castConversion);
        referenceMatmulInto(a, b, c, MatmulOptions(f32), scalars, d, post);
        EXPECT_EQ(amax.loadAs<float>({0}, castConversion), 12);
    }

    TEST(HostUnitMatmulReference, smoke_GradientReducesLogicalAOrBOrUnconvertedD)
    {
        const auto          a = floats({2, 2}, {1, 2, 3, 4});
        const auto          b = floats({3, 2}, {1, 4, 2, 5, 3, 6}).permute(Permutation{1, 0});
        const Tensor        d(ScalarType::Int8, Shape{2, 3});
        const MatmulScalars scalars{
            .alpha = Tensor(1.0f), .beta = Tensor(0.0f), .scaleD = Tensor(8.0f)};
        MatmulEpilogue post;
        post.activation         = ReluActivation{};
        post.activationGradient = true;
        post.auxiliary          = floats({2, 3}, {-1, 1, 1, 1, -1, 1});
        const auto gradient     = [&](hipblaslt_bias_source source, size_t length) {
            const Tensor out(f32, Layout(Shape{length}, {1}, 4));
            post.biasGradient = BiasGradient{source, out};
            referenceMatmulInto(a, b, d, MatmulOptions(f32), scalars, d, post);
            return out;
        };
        const auto da = gradient(hipblaslt_bias_source::a, 2);
        EXPECT_EQ(da.loadAs<float>({0}, castConversion), 3);
        EXPECT_EQ(da.loadAs<float>({1}, castConversion), 7);
        const auto db = gradient(hipblaslt_bias_source::b, 3);
        EXPECT_EQ(db.loadAs<float>({0}, castConversion), 5);
        EXPECT_EQ(db.loadAs<float>({1}, castConversion), 7);
        EXPECT_EQ(db.loadAs<float>({2}, castConversion), 9);
        // The second row sums 152 + 0 + 264 before saturating to int8.
        const auto dd = gradient(hipblaslt_bias_source::d, 2);
        EXPECT_EQ(dd.loadAs<float>({0}, castConversion), 216);
        EXPECT_EQ(dd.loadAs<float>({1}, castConversion), 416);
        expectValues(d, {0, 96, 120, 127, 0, 127});
    }

    TEST(HostUnitMatmulReference, smoke_SkipsUnusedTermsAndStillConvertsDirectProducts)
    {
        const auto          ignored = floats({1, 1}, {std::numeric_limits<float>::quiet_NaN()});
        const auto          c       = floats({1, 1}, {3});
        const Tensor        d(f32, Shape{1, 1});
        const MatmulOptions options(f32);
        referenceMatmulInto(ignored,
                            ignored,
                            c,
                            options,
                            {Tensor(0.0f), Tensor(2.0f), Tensor(0.5f), Tensor(-2.0f)},
                            d);
        expectValues(d, {-6});
        referenceMatmulInto(Tensor(f32, Shape{1, 0}),
                            Tensor(f32, Shape{0, 1}),
                            c,
                            options,
                            {Tensor(2.0f), Tensor(3.0f)},
                            d);
        expectValues(d, {9});
        referenceMatmulInto(c, c, ignored, options, {Tensor(1.0f), Tensor(0.0f)}, d);
        expectValues(d, {9});
        const Tensor bytes(ScalarType::Int8, Shape{1, 2});
        referenceMatmulInto(
            c, floats({1, 2}, {100, -100}), ignored, options, {Tensor(1.0f), Tensor(0.0f)}, bytes);
        expectValues(bytes, {127, -128});
        EXPECT_THROW(
            referenceMatmulInto(Tensor(1.0f), c, c, options, {Tensor(1.0f), Tensor(0.0f)}, d),
            std::runtime_error);
    }

    TEST(HostUnitMatmulReference, smoke_RoundsAtTheCoefficientBoundaryBeforeBias)
    {
        const auto   one = floats({1, 1}, {1});
        const Tensor d(ScalarType::Float64, Shape{1, 1});
        // 1 + 2^-12 must first round to half, then cancel with the bias.
        const auto     half    = ScalarType::Float16;
        const Tensor   halfOne = Tensor::scalar(half, 1.0f, castConversion);
        MatmulEpilogue halfPost;
        halfPost.bias = floats({1, 1}, {-1});
        referenceMatmulInto(one,
                            one,
                            floats({1, 1}, {0x1p-12f}),
                            MatmulOptions(referenceAccumulatorType(HIP_R_16F)),
                            {halfOne, halfOne},
                            d,
                            halfPost);
        EXPECT_EQ(d.loadAs<double>({0, 0}, castConversion), 0);

        // A wide product reaches 2^31. Conversion to int32 wraps *before* adding 1.
        MatmulEpilogue intPost;
        intPost.bias = one;
        referenceMatmulInto(one,
                            floats({1, 1}, {2}),
                            one,
                            MatmulOptions(referenceAccumulatorType(HIP_R_32I)),
                            {Tensor(int32_t{1 << 30}), Tensor(int32_t{0})},
                            d,
                            intPost);
        EXPECT_EQ(d.loadAs<double>({0, 0}, castConversion), -2147483647.0);
    }

    // The cases of smoke_matmul_complex_lowp.RoundToNearestEvenOnStore, which needs a gfx1251
    // device, on the host path for complex FP16 and BF16, which computes in ComplexFloat32 and
    // rounds each component of D once. alpha*(1+si*i)*1 + beta*(c+si*c*i) with alpha = sa and
    // beta = sa/2 gives sa*(1+c/2)*(1+si*i), which D rounds to nearest even:
    //   c = ulp:         tie 1+ulp/2   -> 1        (rejects ties away from zero)
    //   c = 3*ulp:       tie 1+3ulp/2  -> 1+2*ulp  (rejects ties toward zero)
    //   c = 2-ulp:       tie 2-ulp/2   -> 2        (rounding carries into the exponent)
    //   c = ulp*(1+ulp): just above a tie -> 1+ulp (rejects truncation)
    TEST(HostUnitMatmulReference, smoke_ComplexLowPrecisionStoresRoundToNearestEven)
    {
        using Complex = std::complex<float>;
        for(const hipDataType type : {HIP_C_16F, HIP_C_16BF})
        {
            const ScalarType complexType = scalarType(type);
            const auto       matrix      = [&](Complex value) {
                Tensor tensor(complexType, Shape{1, 1});
                tensor.storeFrom({0, 0}, value, castConversion);
                return tensor;
            };
            const float                   ulp     = std::ldexp(1.0f, type == HIP_C_16F ? -10 : -7);
            const std::pair<float, float> cases[] = {{ulp, 1.0f},
                                                     {3.0f * ulp, 1.0f + 2.0f * ulp},
                                                     {2.0f - ulp, 2.0f},
                                                     {ulp * (1.0f + ulp), 1.0f + ulp}};
            const std::pair<float, float> signs[] = {{1.0f, 1.0f}, {-1.0f, 1.0f}, {1.0f, -1.0f}};
            for(const auto [c, expected] : cases)
                for(const auto [sa, si] : signs)
                {
                    const Tensor d(complexType, Shape{1, 1});
                    referenceMatmulInto(
                        matrix({1.0f, si}),
                        matrix({1.0f, 0.0f}),
                        matrix({c, si * c}),
                        MatmulOptions(referenceAccumulatorType(HIP_C_32F)),
                        {Tensor(Complex{sa, 0.0f}), Tensor(Complex{0.5f * sa, 0.0f})},
                        d);
                    EXPECT_EQ(d.loadAs<Complex>({0, 0}, castConversion),
                              Complex(sa * expected, sa * si * expected))
                        << "type=" << type << " c=" << c << " sa=" << sa << " si=" << si;
                }
        }
    }
} // namespace
