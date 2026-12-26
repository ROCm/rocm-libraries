// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The CPU reference GEMM's slow-path type dispatch for type combinations the
// rest of the suite does not run, the reference epilogue activations, and the
// client's DataInitialization enum stream operators.
//
// Every reference problem is tiny (at most 2x1x2) and uses operand values whose
// result is exact in every output type, so each case checks D against a
// literal.

#include <gtest/gtest.h>

#include <DataInitialization.hpp>
#include <Reference.hpp>
#include <TypedId.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/DataTypes.hpp>

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace TensileLite::Client
{
    // Defined in Reference.cpp without a header declaration.
    uint64_t getInputContractionInputsTypeId(ContractionProblemGemm const& problem);
}

using namespace TensileLite;
using namespace TensileLite::Client;

namespace
{
    template <typename T>
    T makeValue(float v)
    {
        if constexpr(std::is_same_v<T, Float4x2>)
            return Float4x2(v, v);
        else if constexpr(std::is_same_v<T, Float6x32> || std::is_same_v<T, BFloat6x32>)
            return T(v);
        else if constexpr(std::is_same_v<T, Int8x4>)
        {
            auto i = static_cast<int8_t>(v);
            return Int8x4(i, i, i, i);
        }
        else
            return static_cast<T>(v);
    }

    // Two logical elements (v0, v1) laid out the way the reference indexes them. The
    // packed floating-point types hold both in lanes 0 and 1 of their first object; every
    // other type, Int8x4 included, uses one object per element.
    template <typename T>
    std::vector<T> makeOperand(float v0, float v1)
    {
        std::vector<T> out(4, makeValue<T>(0.0f));
        if constexpr(std::is_same_v<T, Float4x2>)
            out[0] = Float4x2(v0, v1);
        else if constexpr(std::is_same_v<T, Float6x32> || std::is_same_v<T, BFloat6x32>)
            out[0] = T(v0, v1, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                       0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
        else
        {
            out[0] = makeValue<T>(v0);
            out[1] = makeValue<T>(v1);
        }
        return out;
    }

    template <typename T>
    double toDouble(T v)
    {
        if constexpr(std::is_same_v<T, double>)
            return v;
        else if constexpr(std::is_integral_v<T>)
            return static_cast<double>(v);
        else
            return static_cast<double>(static_cast<float>(v));
    }

    template <typename T>
    ConstantVariant makeScalar(double v)
    {
        if constexpr(std::is_same_v<T, int32_t>)
            return ConstantVariant(static_cast<int32_t>(v));
        else if constexpr(std::is_same_v<T, double>)
            return ConstantVariant(v);
        else
            return ConstantVariant(static_cast<float>(v));
    }

    // Runs D = 1 * A(1x2) * B(2x1) + 1 * C with A = (2, 1), B = (1, 3) and C = 1 through the
    // slow (templated) reference for the type combination TG, and checks D.
    template <typename TG>
    void runTypedGemm(bool highPrecisionAccumulate = true)
    {
        using A     = typename TG::AType;
        using B     = typename TG::BType;
        using C     = typename TG::CType;
        using D     = typename TG::DType;
        using Alpha = typename TG::AlphaType;
        using Beta  = typename TG::BetaType;

        constexpr size_t M = 1, N = 1, K = 2;
        auto             problem = ContractionProblemGemm::GEMM_Strides(false,
                                                            false,
                                                            TypeInfo<A>::Enum,
                                                            TypeInfo<B>::Enum,
                                                            TypeInfo<C>::Enum,
                                                            TypeInfo<D>::Enum,
                                                            M,
                                                            N,
                                                            K,
                                                            1,
                                                            M,
                                                            M * K,
                                                            K,
                                                            K * N,
                                                            M,
                                                            M * N,
                                                            M,
                                                            M * N,
                                                            1.0);
        problem.setAlphaType(TypeInfo<Alpha>::Enum);
        problem.setBetaType(TypeInfo<Beta>::Enum);
        problem.setComputeInputTypeA(TypeInfo<typename TG::ComputeInputTypeA>::Enum);
        problem.setComputeInputTypeB(TypeInfo<typename TG::ComputeInputTypeB>::Enum);
        problem.setHighPrecisionAccumulate(highPrecisionAccumulate);

        ASSERT_EQ(getInputContractionInputsTypeId(problem), TG::TypeId());

        // A = (2, 1) and B = (1, 3): the result needs both K elements, each read from its
        // own position, so a reference that reads one element or one packed lane twice
        // gives 4 or 2 instead of 5. Every value involved is exact in every type used.
        std::vector<A> a = makeOperand<A>(2.0f, 1.0f);
        std::vector<B> b = makeOperand<B>(1.0f, 3.0f);
        std::vector<C> c(4, makeValue<C>(1.0f));
        std::vector<D> d(4, makeValue<D>(0.0f));

        ContractionInputs inputs(
            a.data(), b.data(), c.data(), d.data(), makeScalar<Alpha>(1.0), makeScalar<Beta>(1.0));

        ASSERT_NO_THROW(
            SolveGemmCPU(problem, inputs, /*elementsToValidate=*/-1, /*tryFastPath=*/false));

        // 2*1 + 1*3 = 5, plus C = 1. Int8x4 multiplies four lanes per element.
        const double product  = std::is_same_v<A, Int8x4> ? 4.0 : 1.0;
        const double expected = 5.0 * product + 1.0;
        EXPECT_EQ(toDouble(d[0]), expected);
        // Only the one output element is written.
        EXPECT_EQ(toDouble(d[1]), 0.0);
    }

#define COV_TYPED(TG)            \
    {                            \
        SCOPED_TRACE(#TG);       \
        runTypedGemm<TG>();      \
    }
}

TEST(ReferenceTypeDispatch, MixedHalfFloatAndIntegerTypes)
{
    COV_TYPED(TypedGemm_SH_H_H_S);
    COV_TYPED(TypedGemm_HS_H_H_S);
    COV_TYPED(TypedGemm_I8x4_I32_I32);
    COV_TYPED(TypedGemm_I32_I32_I32);
    COV_TYPED(TypedGemm_S_B_S);
    {
        SCOPED_TRACE("TypedGemm_H_B_H_S HPA");
        runTypedGemm<TypedGemm_H_B_H_S>(true);
    }
    {
        SCOPED_TRACE("TypedGemm_H_B_H_S non-HPA");
        runTypedGemm<TypedGemm_H_B_H_S>(false);
    }
}

TEST(ReferenceTypeDispatch, Float8WithHalfAndBFloat16Outputs)
{
    COV_TYPED(TypedGemm_F8_H_S);
    COV_TYPED(TypedGemm_F8_B_S);
    COV_TYPED(TypedGemm_B8_H_S);
    COV_TYPED(TypedGemm_B8_B_S);
    COV_TYPED(TypedGemm_F8B8_S_S);
    COV_TYPED(TypedGemm_F8B8_H_S);
    COV_TYPED(TypedGemm_F8B8_B_S);
    COV_TYPED(TypedGemm_B8F8_S_S);
    COV_TYPED(TypedGemm_B8F8_H_S);
    COV_TYPED(TypedGemm_B8F8_B_S);
    COV_TYPED(TypedGemm_F8N_H_S);
    COV_TYPED(TypedGemm_F8N_B_S);
    COV_TYPED(TypedGemm_B8N_H_S);
    COV_TYPED(TypedGemm_B8N_B_S);
    COV_TYPED(TypedGemm_F8B8N_S_S);
    COV_TYPED(TypedGemm_F8B8N_H_S);
    COV_TYPED(TypedGemm_F8B8N_B_S);
    COV_TYPED(TypedGemm_B8F8N_S_S);
    COV_TYPED(TypedGemm_B8F8N_H_S);
    COV_TYPED(TypedGemm_B8F8N_B_S);
}

TEST(ReferenceTypeDispatch, HalfMixedWithFloat8)
{
    COV_TYPED(TypedGemm_HF8_H_S_S);
    COV_TYPED(TypedGemm_F8H_H_S_S);
    COV_TYPED(TypedGemm_HF8_H_H_S);
    COV_TYPED(TypedGemm_F8H_H_H_S);
    COV_TYPED(TypedGemm_HF8N_H_S_S);
    COV_TYPED(TypedGemm_F8NH_H_S_S);
    COV_TYPED(TypedGemm_HF8N_H_H_S);
    COV_TYPED(TypedGemm_F8NH_H_H_S);
}

TEST(ReferenceTypeDispatch, PackedFloat6AndFloat4)
{
    COV_TYPED(TypedGemm_F6_S_S);
    COV_TYPED(TypedGemm_BF6_S_S);
    COV_TYPED(TypedGemm_F4_H_S);
    COV_TYPED(TypedGemm_F4_B_S);
    COV_TYPED(TypedGemm_F6B6_S_S);
    COV_TYPED(TypedGemm_B6F6_S_S);
    COV_TYPED(TypedGemm_F6F4_S_S);
    COV_TYPED(TypedGemm_F4F6_S_S);
    COV_TYPED(TypedGemm_F6F4_B_S);
    COV_TYPED(TypedGemm_F4F6_B_S);
    COV_TYPED(TypedGemm_B6F4_S_S);
    COV_TYPED(TypedGemm_F4B6_S_S);
    COV_TYPED(TypedGemm_B6F4_B_S);
    COV_TYPED(TypedGemm_F4B6_B_S);
    COV_TYPED(TypedGemm_F4_F8_S);
}

TEST(ReferenceTypeDispatch, Float4MixedWithFloat8)
{
    COV_TYPED(TypedGemm_F8F4_S_S);
    COV_TYPED(TypedGemm_F4F8_S_S);
    COV_TYPED(TypedGemm_B8F4_S_S);
    COV_TYPED(TypedGemm_F4B8_S_S);
    COV_TYPED(TypedGemm_F8F4_F8_S);
    COV_TYPED(TypedGemm_F4F8_F8_S);
    COV_TYPED(TypedGemm_B8F4_F8_S);
    COV_TYPED(TypedGemm_F4B8_F8_S);
    COV_TYPED(TypedGemm_F8F4_B8_S);
    COV_TYPED(TypedGemm_F4F8_B8_S);
    COV_TYPED(TypedGemm_B8F4_B8_S);
    COV_TYPED(TypedGemm_F4B8_B8_S);
    COV_TYPED(TypedGemm_F8F4_H_S);
    COV_TYPED(TypedGemm_F4F8_H_S);
    COV_TYPED(TypedGemm_B8F4_H_S);
    COV_TYPED(TypedGemm_F4B8_H_S);
    COV_TYPED(TypedGemm_F8F4_B_S);
    COV_TYPED(TypedGemm_F4F8_B_S);
    COV_TYPED(TypedGemm_B8F4_B_S);
    COV_TYPED(TypedGemm_F4B8_B_S);
}

TEST(ReferenceTypeDispatch, Float6WithHalfAndBFloat16Outputs)
{
    COV_TYPED(TypedGemm_F6_H_S);
    COV_TYPED(TypedGemm_F6_B_S);
    COV_TYPED(TypedGemm_BF6_H_S);
    COV_TYPED(TypedGemm_BF6_B_S);
    COV_TYPED(TypedGemm_F6B6_H_S);
    COV_TYPED(TypedGemm_F6B6_B_S);
    COV_TYPED(TypedGemm_B6F6_H_S);
    COV_TYPED(TypedGemm_B6F6_B_S);
    COV_TYPED(TypedGemm_F6F4_H_S);
    COV_TYPED(TypedGemm_F4F6_H_S);
    COV_TYPED(TypedGemm_F6F8_H_S);
    COV_TYPED(TypedGemm_F6F8_B_S);
    COV_TYPED(TypedGemm_F8F6_H_S);
    COV_TYPED(TypedGemm_F8F6_B_S);
    COV_TYPED(TypedGemm_F6B8_H_S);
    COV_TYPED(TypedGemm_F6B8_B_S);
    COV_TYPED(TypedGemm_B8F6_H_S);
    COV_TYPED(TypedGemm_B8F6_B_S);
    COV_TYPED(TypedGemm_B6F4_H_S);
    COV_TYPED(TypedGemm_F4B6_H_S);
    COV_TYPED(TypedGemm_B6F8_H_S);
    COV_TYPED(TypedGemm_B6F8_B_S);
    COV_TYPED(TypedGemm_F8B6_H_S);
    COV_TYPED(TypedGemm_F8B6_B_S);
    COV_TYPED(TypedGemm_B6B8_H_S);
    COV_TYPED(TypedGemm_B6B8_B_S);
    COV_TYPED(TypedGemm_B8B6_H_S);
    COV_TYPED(TypedGemm_B8B6_B_S);
}

TEST(ReferenceTypeDispatch, UnsupportedCombinationThrows)
{
    // Double A with float D has no reference instantiation.
    auto problem = ContractionProblemGemm::GEMM_Strides(false,
                                                        false,
                                                        rocisa::DataType::Double,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        rocisa::DataType::Float,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        1,
                                                        0.0);
    double            a = 1.0;
    float             b = 1.0f, c = 0.0f, d = 0.0f;
    ContractionInputs inputs(&a, &b, &c, &d, 1.0f, 0.0f);
    EXPECT_THROW(SolveGemmCPU(problem, inputs, -1, false), std::runtime_error);
}

// ---------------------------------------------------------------------------
// Epilogue activations of the slow reference path.
// ---------------------------------------------------------------------------

namespace
{
    // D(2x1) = act(A(2x1) * B(1x1)) with A = {x0, x1} and B = 1, beta = 0.
    template <typename T>
    std::vector<double> runActivation(ActivationType               act,
                                      T                            x0,
                                      T                            x1,
                                      std::vector<ConstantVariant> args)
    {
        constexpr size_t M = 2, N = 1, K = 1;
        auto             problem = ContractionProblemGemm::GEMM_Strides(false,
                                                            false,
                                                            TypeInfo<T>::Enum,
                                                            TypeInfo<T>::Enum,
                                                            TypeInfo<T>::Enum,
                                                            TypeInfo<T>::Enum,
                                                            M,
                                                            N,
                                                            K,
                                                            1,
                                                            M,
                                                            M * K,
                                                            K,
                                                            K * N,
                                                            M,
                                                            M * N,
                                                            M,
                                                            M * N,
                                                            0.0);
        problem.setAlphaType(TypeInfo<T>::Enum);
        problem.setBetaType(TypeInfo<T>::Enum);
        problem.setActivationType(act);

        std::vector<T>    a = {x0, x1};
        std::vector<T>    b = {T(1)};
        std::vector<T>    c = {T(0), T(0)};
        std::vector<T>    d = {T(0), T(0)};
        ContractionInputs inputs(
            a.data(), b.data(), c.data(), d.data(), makeScalar<T>(1.0), makeScalar<T>(0.0));
        inputs.activationArgs = std::move(args);

        SolveGemmCPU(problem, inputs, -1, false);
        return {toDouble(d[0]), toDouble(d[1])};
    }

    double gelu(double x)
    {
        return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x)));
    }
}

TEST(ReferenceActivationFormulas, FloatActivations)
{
    using CV = ConstantVariant;
    auto run = [](ActivationType act, std::vector<CV> args = {}) {
        SCOPED_TRACE(ToString(act));
        return runActivation<float>(act, 2.0f, -2.0f, std::move(args));
    };

    auto abs = run(ActivationType::Abs);
    EXPECT_EQ(abs[0], 2.0);
    EXPECT_EQ(abs[1], 2.0);

    auto clipped = run(ActivationType::Clippedrelu, {CV(0.0f), CV(1.5f)});
    EXPECT_EQ(clipped[0], 1.5);
    EXPECT_EQ(clipped[1], 0.0);

    auto clamp = run(ActivationType::Clamp, {CV(-1.0f), CV(1.0f)});
    EXPECT_EQ(clamp[0], 1.0);
    EXPECT_EQ(clamp[1], -1.0);

    auto ex = run(ActivationType::Exp);
    EXPECT_NEAR(ex[0], std::exp(2.0), 1e-5);
    EXPECT_NEAR(ex[1], std::exp(-2.0), 1e-6);

    auto ge = run(ActivationType::Gelu);
    EXPECT_NEAR(ge[0], gelu(2.0), 1e-5);
    EXPECT_NEAR(ge[1], gelu(-2.0), 1e-5);

    auto gs = run(ActivationType::Geluscaling, {CV(3.0f)});
    EXPECT_NEAR(gs[0], 3.0 * gelu(2.0), 1e-5);
    EXPECT_NEAR(gs[1], 3.0 * gelu(-2.0), 1e-5);

    auto leaky = run(ActivationType::Leakyrelu, {CV(0.25f)});
    EXPECT_EQ(leaky[0], 2.0);
    EXPECT_EQ(leaky[1], -0.5);

    auto sig = run(ActivationType::Sigmoid);
    EXPECT_NEAR(sig[0], 1.0 / (1.0 + std::exp(-2.0)), 1e-6);
    EXPECT_NEAR(sig[1], 1.0 / (1.0 + std::exp(2.0)), 1e-6);

    auto th = run(ActivationType::Tanh, {CV(0.5f), CV(2.0f)});
    EXPECT_NEAR(th[0], std::tanh(1.0) * 2.0, 1e-6);
    EXPECT_NEAR(th[1], std::tanh(-1.0) * 2.0, 1e-6);

    auto silu = run(ActivationType::Silu);
    EXPECT_NEAR(silu[0], 2.0 / (1.0 + std::exp(-2.0)), 1e-6);
    EXPECT_NEAR(silu[1], -2.0 / (1.0 + std::exp(2.0)), 1e-6);

    auto swish = run(ActivationType::Swish, {CV(0.5f)});
    EXPECT_NEAR(swish[0], 2.0 / (1.0 + std::exp(-1.0)), 1e-6);
    EXPECT_NEAR(swish[1], -2.0 / (1.0 + std::exp(1.0)), 1e-6);
}

TEST(ReferenceActivationFormulas, DoubleAndInt32Activations)
{
    using CV = ConstantVariant;
    {
        auto abs = runActivation<double>(ActivationType::Abs, 3.0, -3.0, {});
        EXPECT_EQ(abs[0], 3.0);
        EXPECT_EQ(abs[1], 3.0);
        auto clipped
            = runActivation<double>(ActivationType::Clippedrelu, 3.0, -3.0, {CV(0.0), CV(2.5)});
        EXPECT_EQ(clipped[0], 2.5);
        EXPECT_EQ(clipped[1], 0.0);
        auto leaky = runActivation<double>(ActivationType::Leakyrelu, 3.0, -3.0, {CV(0.5)});
        EXPECT_EQ(leaky[0], 3.0);
        EXPECT_EQ(leaky[1], -1.5);
    }
    {
        auto abs = runActivation<int32_t>(ActivationType::Abs, 5, -5, {});
        EXPECT_EQ(abs[0], 5.0);
        EXPECT_EQ(abs[1], 5.0);
        auto clipped = runActivation<int32_t>(
            ActivationType::Clippedrelu, 5, -5, {CV(int32_t(0)), CV(int32_t(4))});
        EXPECT_EQ(clipped[0], 4.0);
        EXPECT_EQ(clipped[1], 0.0);
        auto relu = runActivation<int32_t>(ActivationType::Relu, 5, -5, {});
        EXPECT_EQ(relu[0], 5.0);
        EXPECT_EQ(relu[1], 0.0);
    }
}

TEST(ReferenceActivationFormulas, Int32ClampPreservesInRangeValuesAndAppliesBothBounds)
{
    const std::vector<ConstantVariant> bounds = {int32_t(-3), int32_t(4)};
    EXPECT_EQ(runActivation<int32_t>(ActivationType::Clamp, -5, 6, bounds),
              (std::vector<double>{-3.0, 4.0}));
    EXPECT_EQ(runActivation<int32_t>(ActivationType::Clamp, 0, 2, bounds),
              (std::vector<double>{0.0, 2.0}));
}

// ---------------------------------------------------------------------------
// DataInitialization enum streams
// ---------------------------------------------------------------------------

namespace
{
    template <typename T>
    T parse(std::string const& text)
    {
        std::istringstream in(text);
        T                  value{};
        in >> value;
        return value;
    }

    template <typename T>
    std::string print(T const& value)
    {
        std::ostringstream out;
        out << value;
        return out.str();
    }
}

TEST(DataInitModeNames, InitModeNamesAndNumbersRoundTrip)
{
    for(int i = 0; i < static_cast<int>(InitMode::Count); i++)
    {
        auto        mode = static_cast<InitMode>(i);
        std::string name = ToString(mode);
        SCOPED_TRACE(name);
        EXPECT_EQ(print(mode), name);
        // Free has a name but is only reachable by number.
        if(mode != InitMode::Free)
            EXPECT_EQ(parse<InitMode>(name), mode);
        EXPECT_EQ(parse<InitMode>(std::to_string(i)), mode);
    }
    EXPECT_EQ(ToString(InitMode::TrigIndAbsCos), "TrigIndAbsCos");
    EXPECT_EQ(ToString(InitMode::UniformLowPrecision), "UniformLowPrecision");
    EXPECT_THROW(ToString(InitMode::Count), std::runtime_error);
    EXPECT_THROW(parse<InitMode>(std::to_string(static_cast<int>(InitMode::Count))),
                 std::runtime_error);
    EXPECT_THROW(parse<InitMode>("Sometimes"), std::runtime_error);
}

TEST(DataInitModeNames, BoundsCheckModeRoundTrip)
{
    const std::vector<std::pair<BoundsCheckMode, std::string>> table
        = {{BoundsCheckMode::Disable, "Disable"},
           {BoundsCheckMode::NaN, "NaN"},
           {BoundsCheckMode::GuardPageFront, "GuardPageFront"},
           {BoundsCheckMode::GuardPageBack, "GuardPageBack"},
           {BoundsCheckMode::GuardPageAll, "GuardPageAll"}};
    for(auto const& [mode, name] : table)
    {
        SCOPED_TRACE(name);
        EXPECT_EQ(print(mode), name);
        EXPECT_EQ(parse<BoundsCheckMode>(name), mode);
        EXPECT_EQ(parse<BoundsCheckMode>(std::to_string(static_cast<int>(mode))), mode);
    }
    EXPECT_THROW(print(BoundsCheckMode::MaxMode), std::runtime_error);
    EXPECT_THROW(parse<BoundsCheckMode>("5"), std::runtime_error);
    EXPECT_THROW(parse<BoundsCheckMode>("Front"), std::runtime_error);
}

TEST(DataInitModeNames, PruneSparseModeRoundTrip)
{
    const std::vector<std::pair<PruneSparseMode, std::string>> table
        = {{PruneSparseMode::PruneRandom, "PruneRandom"},
           {PruneSparseMode::PruneXX00, "PruneXX00"},
           {PruneSparseMode::PruneX0X0, "PruneX0X0"},
           {PruneSparseMode::Prune0XX0, "Prune0XX0"},
           {PruneSparseMode::PruneX00X, "PruneX00X"},
           {PruneSparseMode::Prune0X0X, "Prune0X0X"},
           {PruneSparseMode::Prune00XX, "Prune00XX"}};
    for(auto const& [mode, name] : table)
    {
        SCOPED_TRACE(name);
        EXPECT_EQ(print(mode), name);
        EXPECT_EQ(parse<PruneSparseMode>(name), mode);
        EXPECT_EQ(parse<PruneSparseMode>(std::to_string(static_cast<int>(mode))), mode);
    }
    EXPECT_THROW(print(PruneSparseMode::MaxPruneMode), std::runtime_error);
    EXPECT_THROW(parse<PruneSparseMode>("7"), std::runtime_error);
    EXPECT_THROW(parse<PruneSparseMode>("Prune"), std::runtime_error);
}
