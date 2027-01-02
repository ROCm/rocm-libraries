// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <hipblaslt/hostnumerics/HipblasltDataInitialization.hpp>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace hn     = roc::hostnumerics;
namespace client = hipblaslt::hostnumerics;

TEST(HostUnitMatrixInitialization, MixedInfinitiesNegateOnlyB)
{
    constexpr hn::ScalarConversionOptions exact{hn::IntegerRounding::TowardZero,
                                                hn::IntegerOverflow::ModuloWrap};
    constexpr double                      infinity = std::numeric_limits<double>::infinity();
    for(auto role : {client::MatrixRole::A, client::MatrixRole::B, client::MatrixRole::C})
    {
        hn::Tensor tensor(hn::ScalarType::BFloat16, hn::Shape{2, 3});
        client::initializeMatrix(tensor, role, hipblaslt_initialization::inf_neg_inf, 0);
        const double expected = role == client::MatrixRole::B ? -infinity : infinity;
        for(size_t i = 0; i < 2; ++i)
            for(size_t j = 0; j < 3; ++j)
                EXPECT_EQ(tensor.loadAs<double>({i, j}, exact), expected);
    }
}

TEST(HostUnitMatrixInitialization, MixedInfinitiesRejectIntegerStorage)
{
    for(bool forceNaN : {false, true})
    {
        hn::Tensor tensor(hn::ScalarType::Int8, hn::Shape{1, 1});
        EXPECT_THROW(client::initializeMatrix(tensor,
                                              client::MatrixRole::A,
                                              hipblaslt_initialization::inf_neg_inf,
                                              0,
                                              {.forceNaN = forceNaN}),
                     std::invalid_argument)
            << "forceNaN = " << forceNaN;
    }
}

// Complex FP16 and BF16 matrices are initialized as rows of components: row 2k holds the real
// parts of complex row k and row 2k + 1 the imaginary parts. C may also be complex FP32.
TEST(HostUnitMatrixInitialization, ComplexAccumulatorProbeFillsInterleavedComponents)
{
    constexpr hn::ScalarConversionOptions exact{hn::IntegerRounding::TowardZero,
                                                hn::IntegerOverflow::ModuloWrap};
    const client::MatrixInitializationOptions probe{.complexAccumulatorProbe = true};
    // K = 4 complex rows of B in 3 columns with a leading dimension of 5.
    const hn::Layout b(hn::Shape{4, 3}, {1, 5}, 0);
    const hn::Layout a(hn::Shape{2, 4}, {1, 2}, 0);
    for(const auto [type, magnitude] :
        {std::pair{HIP_C_16F, 2048.0}, std::pair{HIP_C_16BF, 1.0078125}})
    {
        SCOPED_TRACE(static_cast<int>(type));
        const auto component = hn::scalarComponentType(client::scalarType(type));
        const auto rowsB     = client::interleavedComplexRowsLayout(b);
        ASSERT_TRUE(rowsB.shape() == (hn::Shape{8, 3}));
        EXPECT_EQ(rowsB.stride(0), 1);
        EXPECT_EQ(rowsB.stride(1), 10);

        const auto initialize = [&](client::MatrixRole role, const hn::Layout& rows) {
            hn::Tensor tensor(component, rows);
            client::initializeMatrix(
                tensor, role, hipblaslt_initialization::fp16_accumulator_probe, 0, probe);
            return tensor;
        };
        const auto probeB = initialize(client::MatrixRole::B, rowsB);
        for(size_t i = 0; i < 8; ++i)
            for(size_t j = 0; j < 3; ++j)
                EXPECT_EQ(probeB.loadAs<double>({i, j}, exact),
                          i % 2 != 0 ? 0.0 : (i / 2 < 2 ? magnitude : -magnitude))
                    << i << ", " << j;

        const auto rowsA  = client::interleavedComplexRowsLayout(a);
        const auto probeA = initialize(client::MatrixRole::A, rowsA);
        const auto probeC = initialize(client::MatrixRole::C, rowsA);
        for(size_t i = 0; i < 4; ++i)
            for(size_t j = 0; j < 4; ++j)
            {
                EXPECT_EQ(probeA.loadAs<double>({i, j}, exact), 1.0);
                EXPECT_EQ(probeC.loadAs<double>({i, j}, exact), 0.0);
            }
    }

    std::vector<std::complex<float>> values(4, {3.0f, -5.0f});
    const auto                       complexC
        = hn::Tensor::copyNativeValues<std::complex<float>>(hn::Shape{2, 2}, values);
    client::initializeMatrix(complexC,
                             client::MatrixRole::C,
                             hipblaslt_initialization::fp16_accumulator_probe,
                             0,
                             probe);
    for(size_t i = 0; i < 2; ++i)
        for(size_t j = 0; j < 2; ++j)
            EXPECT_EQ(complexC.loadAs<std::complex<float>>({i, j}, exact),
                      std::complex<float>(0.0f, 0.0f));
}
