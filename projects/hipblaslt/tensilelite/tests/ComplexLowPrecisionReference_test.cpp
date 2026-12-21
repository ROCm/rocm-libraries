// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/DataTypes.hpp>
#include <Tensile/TensorOps.hpp>
#include <TensileLite/Client/hostnumerics/Reference.hpp>

#include <gtest/gtest.h>

#include <array>
#include <complex>
#include <vector>

using namespace TensileLite;
using namespace TensileLite::Client;

namespace
{
    template <typename Input, typename Output>
    ContractionProblemGemm makeProblem(bool conjugateA, size_t batchCount = 1)
    {
        const TensorOps aOps = conjugateA ? TensorOps{TensorOp::ComplexConjugate()} : TensorOps{};
        auto            problem = ContractionProblemGemm::GEMM_Strides(false,
                                                            false,
                                                            TypeInfo<Input>::Enum,
                                                            TypeInfo<Input>::Enum,
                                                            TypeInfo<Output>::Enum,
                                                            TypeInfo<Output>::Enum,
                                                            2,
                                                            2,
                                                            1,
                                                            batchCount,
                                                            2,
                                                            2,
                                                            1,
                                                            2,
                                                            2,
                                                            4,
                                                            2,
                                                            4,
                                                            1.0);
        problem.setAOps(aOps);
        problem.setComputeInputTypeA(TypeInfo<Input>::Enum);
        problem.setComputeInputTypeB(TypeInfo<Input>::Enum);
        problem.setAlphaType(rocisa::DataType::ComplexFloat);
        problem.setBetaType(rocisa::DataType::ComplexFloat);
        problem.setHighPrecisionAccumulate(true);
        return problem;
    }

    template <typename Input, typename Output>
    void checkReference(bool conjugateA)
    {
        const auto problem = makeProblem<Input, Output>(conjugateA);

        std::vector<Input> a{Input(1.1f, 2.2f), Input(3.3f, 4.4f)};
        std::vector<Input> b{Input(5.5f, 6.6f), Input(7.7f, 8.8f)};
        std::vector<Output> c(4, Output(std::complex<float>(1.0f, -1.0f)));
        std::vector<Output> d(4);
        ContractionInputs inputs(a.data(), b.data(), c.data(), d.data(),
                                 std::complex<float>(1.0f, 0.0f),
                                 std::complex<float>(1.0f, 0.0f));

        ASSERT_NO_THROW(SolveGemmCPU(problem, inputs, ReferenceElements::all()));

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

    // Elements outside the selection keep their stored encoding.
    template <typename Input>
    void checkSelectedElement()
    {
        const auto         problem = makeProblem<Input, Input>(false);
        std::vector<Input> a{Input(1.0f, 2.0f), Input(3.0f, 4.0f)};
        std::vector<Input> b{Input(5.0f, 6.0f), Input(7.0f, 8.0f)};
        std::vector<Input> c(4, Input(1.0f, -1.0f));
        const Input        unwritten(-99.0f, 7.0f);
        std::vector<Input> d(4, unwritten);
        ContractionInputs  inputs(a.data(),
                                 b.data(),
                                 c.data(),
                                 d.data(),
                                 std::complex<float>(1.0f, 0.0f),
                                 std::complex<float>(1.0f, 0.0f));

        ASSERT_NO_THROW(SolveGemmCPU(problem, inputs, roc::hostnumerics::IndexRange(1, 2, 1)));

        size_t written = 0;
        for(size_t col = 0; col < 2; ++col)
        {
            for(size_t row = 0; row < 2; ++row)
            {
                const auto value = d[row + 2 * col];
                if(value == unwritten)
                    continue;
                ++written;
                const auto expected = static_cast<std::complex<float>>(a[row])
                                          * static_cast<std::complex<float>>(b[col])
                                      + std::complex<float>(1.0f, -1.0f);
                EXPECT_EQ(static_cast<std::complex<float>>(value), expected);
            }
        }
        EXPECT_EQ(written, 1u);
    }

    // Each batch of a pointer-array GEMM has its own A, B, C and D buffers.
    template <typename Input>
    void checkPointerArrayBatches()
    {
        const auto                        problem = makeProblem<Input, Input>(false, 2);
        std::array<std::vector<Input>, 2> a{std::vector{Input(1.0f, 2.0f), Input(3.0f, 4.0f)},
                                            std::vector{Input(-1.0f, 0.5f), Input(2.0f, -2.0f)}};
        std::array<std::vector<Input>, 2> b{std::vector{Input(5.0f, 6.0f), Input(7.0f, 8.0f)},
                                            std::vector{Input(0.5f, 1.0f), Input(-3.0f, 1.0f)}};
        std::array<std::vector<Input>, 2> c{std::vector<Input>(4, Input(1.0f, -1.0f)),
                                            std::vector<Input>(4, Input(-2.0f, 0.0f))};
        std::array<std::vector<Input>, 2> d{std::vector<Input>(4), std::vector<Input>(4)};
        const void*                       batchA[] = {a[0].data(), a[1].data()};
        const void*                       batchB[] = {b[0].data(), b[1].data()};
        const void*                       batchC[] = {c[0].data(), c[1].data()};
        void*                             batchD[] = {d[0].data(), d[1].data()};
        ContractionInputs                 inputs(nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 std::complex<float>(1.0f, 0.0f),
                                 std::complex<float>(1.0f, 0.0f));
        inputs.batchA = batchA;
        inputs.batchB = batchB;
        inputs.batchC = batchC;
        inputs.batchD = batchD;

        ASSERT_NO_THROW(SolveGemmCPU(problem, inputs, ReferenceElements::all()));

        for(size_t batch = 0; batch < 2; ++batch)
            for(size_t col = 0; col < 2; ++col)
                for(size_t row = 0; row < 2; ++row)
                {
                    const auto expected = static_cast<std::complex<float>>(a[batch][row])
                                              * static_cast<std::complex<float>>(b[batch][col])
                                          + static_cast<std::complex<float>>(c[batch][0]);
                    EXPECT_EQ(static_cast<std::complex<float>>(d[batch][row + 2 * col]), expected)
                        << "batch " << batch << ", row " << row << ", column " << col;
                }
    }
} // namespace

TEST(ComplexLowPrecisionReference, FourSupportedTuplesAndConjugation)
{
    checkReference<ComplexHalf, ComplexHalf>(false);
    checkReference<ComplexHalf, std::complex<float>>(true);
    checkReference<ComplexBFloat16, ComplexBFloat16>(false);
    checkReference<ComplexBFloat16, std::complex<float>>(true);
}

TEST(ComplexLowPrecisionReference, SelectedOutputLeavesOtherElementsUnchanged)
{
    checkSelectedElement<ComplexHalf>();
    checkSelectedElement<ComplexBFloat16>();
}

TEST(ComplexLowPrecisionReference, PointerArrayBatches)
{
    checkPointerArrayBatches<ComplexHalf>();
    checkPointerArrayBatches<ComplexBFloat16>();
}
