// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <Reference.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/DataTypes.hpp>
#include <Tensile/TensorOps.hpp>

#include <gtest/gtest.h>

#include <complex>
#include <vector>

using namespace TensileLite;
using namespace TensileLite::Client;

namespace
{
    template <typename Input, typename Output>
    void checkReference(bool conjugateA)
    {
        const TensorOps aOps = conjugateA ? TensorOps{TensorOp::ComplexConjugate()} : TensorOps{};
        auto problem = ContractionProblemGemm::GEMM_Strides(
            false, false, TypeInfo<Input>::Enum, TypeInfo<Input>::Enum,
            TypeInfo<Output>::Enum, TypeInfo<Output>::Enum,
            2, 2, 1, 1, 2, 2, 1, 2, 2, 4, 2, 4, 1.0);
        problem.setAOps(aOps);
        problem.setComputeInputTypeA(TypeInfo<Input>::Enum);
        problem.setComputeInputTypeB(TypeInfo<Input>::Enum);
        problem.setAlphaType(rocisa::DataType::ComplexFloat);
        problem.setBetaType(rocisa::DataType::ComplexFloat);
        problem.setHighPrecisionAccumulate(true);

        std::vector<Input> a{Input(1.1f, 2.2f), Input(3.3f, 4.4f)};
        std::vector<Input> b{Input(5.5f, 6.6f), Input(7.7f, 8.8f)};
        std::vector<Output> c(4, Output(std::complex<float>(1.0f, -1.0f)));
        std::vector<Output> d(4);
        ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(),
                                 std::complex<float>(1.0f, 0.0f),
                                 std::complex<float>(1.0f, 0.0f));

        EXPECT_FALSE(isFastPathEligible(problem));
        SolveGemmCPU(problem, inputs, /*elementsToValidate=*/-1, /*tryFastPath=*/true);

        for(size_t col = 0; col < 2; ++col)
        {
            for(size_t row = 0; row < 2; ++row)
            {
                auto lhs = static_cast<std::complex<float>>(a[row]);
                auto rhs = static_cast<std::complex<float>>(b[col]);
                if(conjugateA)
                    lhs = std::conj(lhs);
                auto expected = lhs * rhs + static_cast<std::complex<float>>(c[row + 2 * col]);
                auto stored = Output(expected);
                EXPECT_EQ(static_cast<std::complex<float>>(d[row + 2 * col]),
                          static_cast<std::complex<float>>(stored));
            }
        }
    }
} // namespace

TEST(ComplexLowPrecisionReference, FourSupportedTuplesAndConjugation)
{
    checkReference<ComplexHalf, ComplexHalf>(false);
    checkReference<ComplexHalf, std::complex<float>>(true);
    checkReference<ComplexBFloat16, ComplexBFloat16>(false);
    checkReference<ComplexBFloat16, std::complex<float>>(true);
    EXPECT_FALSE(AlmostEqual(ComplexHalf(1.0f, 0.0f), ComplexHalf(1.0f, 1.0f)));
    EXPECT_FALSE(AlmostEqual(ComplexBFloat16(1.0f, 0.0f),
                             ComplexBFloat16(1.0f, 1.0f)));
}
