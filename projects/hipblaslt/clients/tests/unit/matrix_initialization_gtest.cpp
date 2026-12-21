// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <gtest/gtest.h>
#include <hipblaslt/hostnumerics/HipblasltDataInitialization.hpp>
#include <limits>
#include <stdexcept>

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
