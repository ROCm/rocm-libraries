// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ClientArgsTestUtils.hpp"
#include "ClientProblemFactory.hpp"
#include "DataInitialization.hpp"
#include "DataInitializationHelpers.hpp"
#include "ProgramOptions.hpp"
#include "TimingInstrumentation.hpp"
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/DataTypes.hpp>
#include <Tensile/KernelLanguageTypes.hpp>
#include <Tensile/PerformanceMetricTypes.hpp>
#include <Tensile/ScaleAlphaVec.hpp>
#include <Tensile/TensorDescriptor.hpp>
#include <Tensile/Utils.hpp>
#include <Tensile/hip/HipUtils.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
#include <hip/hip_runtime.h>
#include <mxDataGenerator/dataTypeInfo.hpp>
#include <mxDataGenerator/ocp_e2m1_mxfp4.hpp>
#include <mxDataGenerator/ocp_e2m3_mxfp6.hpp>
#include <mxDataGenerator/ocp_e3m2_mxfp6.hpp>
#include <mxDataGenerator/ocp_e4m3_mxfp8.hpp>
#include <mxDataGenerator/ocp_e5m2_mxfp8.hpp>
#endif

using TensileLite::ContractionProblemGemm;
using TensileLite::ContractionSolution;
using TensileLite::DataTypeInfo;
using TensileLite::KernelLanguage;
using TensileLite::PerformanceMetric;
using TensileLite::TensorDescriptor;
using TensileLite::Client::isMXProblem;
using TensileLite::Client::isMXTensor;
using TensileLite::TestUtils::makeMinimalClientArgs;
using TensileLite::TestUtils::setOption;

// Shorthand for the production helper namespace under test (MX builds only).
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
namespace dt = TensileLite::Client::detail;
#endif
namespace
{
    // -----------------------------------------------------------------------
    // Helper: build a ContractionProblemGemm with the requested A/B dtypes.
    // Mirrors tests/MXScalePadding_test.cpp::makeMXProblem so the geometry
    // matches what the real client produces, then enables MX scaling on each
    // side independently. mxBlock==0 means "do NOT call setMXScale*", so the
    // problem's mxBlockA() / mxBlockB() stays 0 and isMXTensor returns
    // false on that side. This is exactly the lever needed to drive every
    // branch of isMXProblem.
    // -----------------------------------------------------------------------
    ContractionProblemGemm makeProblem(rocisa::DataType aType,
                                       rocisa::DataType bType,
                                       int              mxBlockA,
                                       int              mxBlockB,
                                       size_t           M = 128,
                                       size_t           N = 128,
                                       size_t           K = 256,
                                       size_t           batch  = 1,
                                       bool             transA = true,
                                       bool             transB = false,
                                       int              mxBlockFreeA = 1,
                                       int              mxBlockFreeB = 1)
    {
        auto problem = ContractionProblemGemm::GEMM_Strides(
            transA, transB,
            aType, bType,
            rocisa::DataType::BFloat16, rocisa::DataType::BFloat16,
            M, N, K, batch,
            transA ? K : M,                 // lda
            transA ? K * M : M * K,         // strideA
            transB ? N : K,                 // ldb
            transB ? N * K : K * N,         // strideB
            M, M * N,                       // ldc, strideC
            M, M * N,                       // ldd, strideD
            0.0);                           // beta
        if(mxBlockA > 0)
            problem.setMXScaleA(rocisa::DataType::E8, mxBlockA, {},
                                /*padScaleTensorFreeDim=*/true, mxBlockFreeA);
        if(mxBlockB > 0)
            problem.setMXScaleB(rocisa::DataType::E8, mxBlockB, {},
                                /*padScaleTensorFreeDim=*/true, mxBlockFreeB);
        return problem;
    }
} // namespace

TEST(ClientAlphaMode, ScalarSupportDefaultsToScalarAndAllowsRuntimeOverride)
{
    for(int modes : {1, 2, 3, 5, 6, 7})
        for(int runtimeOverride : {-1, 0, 1})
        {
            SCOPED_TRACE(::testing::Message() << "modes=" << modes
                                             << " override=" << runtimeOverride);
            auto args = makeMinimalClientArgs(0);
            setOption(args, "use-scaleAlphaVec", modes);
            if(runtimeOverride >= 0)
                setOption(args, "device-scalar-alpha", runtimeOverride != 0);
            TensileLite::Client::ClientProblemFactory factory(args);
            ASSERT_EQ(factory.problems().size(), 1u);
            auto problem = std::dynamic_pointer_cast<ContractionProblemGemm>(factory.problems()[0]);
            ASSERT_NE(problem, nullptr);
            const bool scalar = runtimeOverride < 0 ? modes >= 5 : runtimeOverride != 0;
            EXPECT_EQ(problem->getParams().deviceScalarAlpha(), scalar);
            EXPECT_EQ(problem->useScaleAlphaVec(),
                      scalar ? TensileLite::ScaleAlphaVecDeviceScalarBit : modes & 3);
            EXPECT_EQ(problem->scaleAlphaVec().totalLogicalElements(), scalar ? 1u : 128u);
        }
}

TEST(ClientAlphaMode, RejectsReservedScalarOnlyAndUnknownSupportModes)
{
    for(int modes : {-1, 4, 8})
    {
        auto args = makeMinimalClientArgs(0);
        setOption(args, "use-scaleAlphaVec", modes);
        EXPECT_THROW(TensileLite::Client::ClientProblemFactory factory(args), std::invalid_argument);
    }
}

// A random alpha or beta is drawn once for the problem and again for the launch, so a
// draw of +-1 here must not restrict the problem to a value-specialized solution: the
// launch would then throw "Alpha value X doesn't match that set in problem".
TEST(ClientScalarRestriction, RandomAlphaAndBetaAreUnrestricted)
{
    auto args = makeMinimalClientArgs(0);
    setOption(args, "init-alpha", TensileLite::Client::InitMode::Random);
    setOption(args, "init-beta", TensileLite::Client::InitMode::Random);
    // Each draw is in [-1000, 1000]; 4000 problems draw +-1 with probability 1 - e^-8.
    for(int i = 0; i < 4000; ++i)
    {
        TensileLite::Client::ClientProblemFactory factory(args);
        auto problem = std::dynamic_pointer_cast<ContractionProblemGemm>(factory.problems()[0]);
        ASSERT_NE(problem, nullptr);
        ASSERT_EQ(problem->alphaRestriction(), TensileLite::ScalarValue::Any) << "problem " << i;
        ASSERT_EQ(problem->betaRestriction(), TensileLite::ScalarValue::Any) << "problem " << i;
    }
}

TEST(ClientScalarRestriction, FixedAlphaAndBetaKeepTheirRestriction)
{
    auto args = makeMinimalClientArgs(0);
    setOption(args, "init-alpha", TensileLite::Client::InitMode::One);
    setOption(args, "init-beta", TensileLite::Client::InitMode::One);
    TensileLite::Client::ClientProblemFactory factory(args);
    auto problem = std::dynamic_pointer_cast<ContractionProblemGemm>(factory.problems()[0]);
    ASSERT_NE(problem, nullptr);
    EXPECT_EQ(problem->alphaRestriction(), TensileLite::ScalarValue::One);
    EXPECT_EQ(problem->betaRestriction(), TensileLite::ScalarValue::One);
}

TEST(ClientProblemFactoryDefaults, DisablesOmittedOptionalOutputsAndScales)
{
    using namespace TensileLite::Client;
    po::variables_map args;
    const std::array  omitted{"use-bias",
                             "bias-source",
                             "use-e",
                             "use-scaleCD",
                             "use-scaleAlphaVec",
                             "use-gradient",
                             "output-amaxD"};
    for(const auto& entry : makeMinimalClientArgs(0))
        if(std::find(omitted.begin(), omitted.end(), entry.first) == omitted.end())
            args.insert(entry);

    // Nonzero storage exposes missing defaults regardless of earlier tests.
    alignas(ClientProblemFactory) std::array<std::byte, sizeof(ClientProblemFactory)> storage;
    storage.fill(std::byte{0xa5});
    auto destroy = [](ClientProblemFactory* factory) { std::destroy_at(factory); };
    std::unique_ptr<ClientProblemFactory, decltype(destroy)> factory(
        std::construct_at(reinterpret_cast<ClientProblemFactory*>(storage.data()), args), destroy);

    ASSERT_EQ(factory->problems().size(), 1u);
    const auto& problem = dynamic_cast<const ContractionProblemGemm&>(*factory->problems().front());
    EXPECT_FALSE(problem.useE());
    EXPECT_FALSE(problem.useGradient());
    EXPECT_FALSE(problem.outputAmaxD());
    EXPECT_EQ(problem.useBias(), 0);
    EXPECT_EQ(problem.biasSrc(), ContractionProblemGemm::TENSOR::D);
    EXPECT_FALSE(problem.useScaleCD());
    EXPECT_EQ(problem.useScaleAlphaVec(), 0);
}

// =============================================================================
//   Section 1 - TensileLite::Client::isMXTensor
//
//       bool isMXTensor(t, mxBlock) {
//           if(mxBlock == 0) return false;            // (a) short-circuit
//           return dt in {Float4, Float6, BFloat6, Float8, BFloat8}; // (b) dtype gate
//       }
// =============================================================================
struct TensorParam
{
    rocisa::DataType dtype;
    size_t           mxBlock;
    bool             expected;
    char const*      name;
};
class IsMXTensorTest : public ::testing::TestWithParam<TensorParam>
{
};
TEST_P(IsMXTensorTest, MatchesContract)
{
    auto const& p = GetParam();
    // 1x1 descriptor is enough; the helper only inspects .dataType().
    TensorDescriptor t("t", p.dtype, {1, 1}, {1, 1});
    EXPECT_EQ(isMXTensor(t, p.mxBlock), p.expected)
        << "case=" << p.name
        << " dtype=" << static_cast<int>(p.dtype)
        << " mxBlock=" << p.mxBlock;
}

INSTANTIATE_TEST_SUITE_P(
    MXFP4OrFP8Coverage,
    IsMXTensorTest,
    ::testing::Values(
        // ----- (a) mxBlock==0 must short-circuit even for MX dtypes --------
        TensorParam{rocisa::DataType::Float4,   0, false, "Float4_block0"},
        TensorParam{rocisa::DataType::Float6,   0, false, "Float6_block0"},
        TensorParam{rocisa::DataType::BFloat6,  0, false, "BFloat6_block0"},
        TensorParam{rocisa::DataType::Float8,   0, false, "Float8_block0"},
        TensorParam{rocisa::DataType::BFloat8,  0, false, "BFloat8_block0"},
        // ----- (b) supported MX dtypes with mxBlock>0 -> true --------------
        TensorParam{rocisa::DataType::Float4,  32, true,  "Float4_block32"},
        TensorParam{rocisa::DataType::Float6,  32, true,  "Float6_block32"},
        TensorParam{rocisa::DataType::BFloat6, 32, true,  "BFloat6_block32"},
        TensorParam{rocisa::DataType::Float8,  32, true,  "Float8_block32"},
        TensorParam{rocisa::DataType::BFloat8, 32, true,  "BFloat8_block32"},
        // ----- (b') unsupported dtypes with mxBlock>0 -> false -------------
        TensorParam{rocisa::DataType::Float,   32, false, "Float_block32"},
        TensorParam{rocisa::DataType::Half,    32, false, "Half_block32"},
        TensorParam{rocisa::DataType::BFloat16,32, false, "BFloat16_block32"},
        TensorParam{rocisa::DataType::Int8,    32, false, "Int8_block32"},
        TensorParam{rocisa::DataType::Int32,   32, false, "Int32_block32"},
        // ----- mxBlock not equal to 32 (any positive value works) ----------
        TensorParam{rocisa::DataType::Float8,    1, true, "Float8_block1"},
        TensorParam{rocisa::DataType::BFloat8, 128, true, "BFloat8_block128"}
    ),
    [](::testing::TestParamInfo<TensorParam> const& info) {
        return std::string(info.param.name);
    }
);

// =============================================================================
//   Section 2 - TensileLite::Client::isMXProblem
//
//   Contract:
//       isMXProblem(P)
//         = isMXTensor(P.a, P.mxBlockA)
//            || isMXTensor(P.b, P.mxBlockB)
// =============================================================================
TEST(IsMXProblem, BothFP4)
{
    auto p = makeProblem(rocisa::DataType::Float4, rocisa::DataType::Float4,
                         /*mxBlockA=*/32, /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, BothFP6)
{
    auto p = makeProblem(rocisa::DataType::Float6, rocisa::DataType::Float6,
                         /*mxBlockA=*/32, /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, BothBFloat6)
{
    auto p = makeProblem(rocisa::DataType::BFloat6, rocisa::DataType::BFloat6,
                         /*mxBlockA=*/32, /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, BothFP8)
{
    auto p = makeProblem(rocisa::DataType::Float8, rocisa::DataType::Float8,
                         /*mxBlockA=*/32, /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, BothBFloat8)
{
    auto p = makeProblem(rocisa::DataType::BFloat8, rocisa::DataType::BFloat8,
                         /*mxBlockA=*/32, /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, MixedFP4AandFP8B)
{
    auto p = makeProblem(rocisa::DataType::Float4, rocisa::DataType::Float8,
                         /*mxBlockA=*/32, /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, MixedBFloat8AandFP4B)
{
    auto p = makeProblem(rocisa::DataType::BFloat8, rocisa::DataType::Float4,
                         /*mxBlockA=*/32, /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, OnlyA_isMX_BIsBF16)
{
    // First disjunct true, second disjunct short-circuits false (mxBlockB=0).
    auto p = makeProblem(rocisa::DataType::Float8, rocisa::DataType::BFloat16,
                         /*mxBlockA=*/32, /*mxBlockB=*/0);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, OnlyB_isMX_AIsBF16)
{
    auto p = makeProblem(rocisa::DataType::BFloat16, rocisa::DataType::Float4,
                         /*mxBlockA=*/0, /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, BothFP8Block128)
{
    // 1x128 block scaling: mxBlock only has to be positive, so widening the
    // block must not change MX-problem detection or the scale dtypes.
    auto p = makeProblem(rocisa::DataType::Float8, rocisa::DataType::Float8,
                         /*mxBlockA=*/128, /*mxBlockB=*/128);
    EXPECT_TRUE(isMXProblem(p));
    EXPECT_EQ(p.mxBlockA(), 128);
    EXPECT_EQ(p.mxBlockB(), 128);
}
TEST(IsMXProblem, BothFP8FreeTile128)
{
    // 128x128 block scaling. isMXProblem keys off mxBlock{A,B} only, so adding a
    // free-dimension extent must not change detection either way.
    auto p = makeProblem(rocisa::DataType::Float8, rocisa::DataType::Float8,
                         /*mxBlockA=*/128, /*mxBlockB=*/128,
                         /*M=*/128, /*N=*/128, /*K=*/256, /*batch=*/1,
                         /*transA=*/true, /*transB=*/false,
                         /*mxBlockFreeA=*/128, /*mxBlockFreeB=*/128);
    EXPECT_TRUE(isMXProblem(p));
    EXPECT_EQ(p.mxBlockA(), 128);
    EXPECT_EQ(p.mxBlockB(), 128);
    EXPECT_EQ(p.mxBlockFreeA(), 128);
    EXPECT_EQ(p.mxBlockFreeB(), 128);
}
TEST(IsMXProblem, FreeTileDefaultsToOne)
{
    // Every problem built before MXBlockFree* existed must keep reporting 1,
    // which is the divide-by-nothing 1xmxBlock layout.
    auto p = makeProblem(rocisa::DataType::Float8, rocisa::DataType::Float8,
                         /*mxBlockA=*/128, /*mxBlockB=*/128);
    EXPECT_EQ(p.mxBlockFreeA(), 1);
    EXPECT_EQ(p.mxBlockFreeB(), 1);
}
TEST(IsMXProblem, NeitherIsMX)
{
    auto p = makeProblem(rocisa::DataType::BFloat16, rocisa::DataType::BFloat16,
                         /*mxBlockA=*/0, /*mxBlockB=*/0);
    EXPECT_FALSE(isMXProblem(p));
}
TEST(IsMXProblem, FloatABIsFalse)
{
    auto p = makeProblem(rocisa::DataType::Float, rocisa::DataType::Float,
                         /*mxBlockA=*/0, /*mxBlockB=*/0);
    EXPECT_FALSE(isMXProblem(p));
}

TEST(IsRandomLike, AcceptsOnlyRandomModes)
{
    using TensileLite::Client::InitMode;
    using TensileLite::Client::IsRandomLike;
    for(auto mode : {InitMode::Random,
                     InitMode::RandomNarrow,
                     InitMode::RandomNegPosLimited,
                     InitMode::UniformLowPrecision})
        EXPECT_TRUE(IsRandomLike(mode)) << mode;
    for(auto mode : {InitMode::Zero,
                     InitMode::One,
                     InitMode::SerialIdx,
                     InitMode::Identity,
                     InitMode::TrigSin,
                     InitMode::TrigIndSin})
        EXPECT_FALSE(IsRandomLike(mode)) << mode;
}

// =============================================================================
//   Section 3 — Byte-stride formula
//
//   For FP8 / BFloat8 the OCP standard packs one element per byte. The
//   DataTypeInfo for these dtypes therefore reports elementSize == 1, and the
//   formula must be the identity on strides[2]. These tests pin BOTH facts:
//   if anyone ever changes elementSize for FP8, or breaks multiplyElementSize,
//   the failure surfaces here instead of as a silent multi-batch FP8 bug.
// =============================================================================
TEST(InitializeMXDataForFP4OrFP8_BatchStrideFormula, FP8_OneBytePerElement)
{
    auto const info = DataTypeInfo::Get(rocisa::DataType::Float8);
    ASSERT_EQ(info.elementSize, 1u)
        << "OCP E4M3 must pack 1 byte per element; if this assertion fires the "
           "patch 3/3 batch-stride formula needs to be revisited.";
    constexpr size_t kStrideElems = 12345; // arbitrary, prime-ish
    size_t const     bytes        = TensileLite::multiplyElementSize(
        kStrideElems, static_cast<float>(info.elementSize));
    EXPECT_EQ(bytes, kStrideElems);
}

TEST(InitializeMXDataForFP4OrFP8_BatchStrideFormula, BFloat8_OneBytePerElement)
{
    auto const info = DataTypeInfo::Get(rocisa::DataType::BFloat8);
    ASSERT_EQ(info.elementSize, 1u) << "OCP E5M2 must pack 1 byte per element.";
    constexpr size_t kStrideElems = 1u << 20; // 1 Mi elements
    size_t const     bytes        = TensileLite::multiplyElementSize(
        kStrideElems, static_cast<float>(info.elementSize));
    EXPECT_EQ(bytes, kStrideElems);
}

#if HIPBLASLT_ENABLE_MXDATAGENERATOR
TEST(DataInitializationReferenceRecompute, Gfx950RequiresPerSolutionRecomputeForSwizzledMX)
{
    hipDeviceProp_t prop{};
    ASSERT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess);
    if(std::string(prop.gcnArchName).find("gfx950") == std::string::npos)
        GTEST_SKIP() << "gfx950-specific recompute behavior is only observable on gfx950";

    auto problem = makeProblem(rocisa::DataType::Float8,
                               rocisa::DataType::Float8,
                               /*mxBlockA=*/32,
                               /*mxBlockB=*/32);
    auto args = makeMinimalClientArgs(/*mxScaleFormat=*/1);
    TensileLite::Client::ClientProblemFactory factory(args);
    TensileLite::Client::DataInitialization   dataInit(args, factory);

    ContractionSolution noSwizzleSolution;
    noSwizzleSolution.problemType.mxScaleFormat = 0;
    ContractionSolution swizzleSolution;
    swizzleSolution.problemType.mxScaleFormat = 1;

    EXPECT_FALSE(dataInit.referenceNeedsPerSolutionRecompute(problem, &noSwizzleSolution));
    EXPECT_TRUE(dataInit.referenceNeedsPerSolutionRecompute(problem, &swizzleSolution));
}

TEST(DataInitializationReferenceRecompute, Gfx1250ReusesPreswizzledMXAcrossSolutions)
{
    hipDeviceProp_t prop{};
    ASSERT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess);
    if(std::string(prop.gcnArchName).find("gfx1250") == std::string::npos)
        GTEST_SKIP() << "gfx1250-specific reuse behavior is only observable on gfx1250";

    auto problem = makeProblem(rocisa::DataType::Float8,
                               rocisa::DataType::Float8,
                               /*mxBlockA=*/32,
                               /*mxBlockB=*/32);
    auto args = makeMinimalClientArgs(/*mxScaleFormat=*/1);
    TensileLite::Client::ClientProblemFactory factory(args);
    TensileLite::Client::DataInitialization   dataInit(args, factory);

    ContractionSolution swizzleSolution;
    swizzleSolution.problemType.mxScaleFormat = 1;

    EXPECT_FALSE(dataInit.referenceNeedsPerSolutionRecompute(problem, &swizzleSolution));
}

namespace
{
    // Exposes the state DataInitialization keeps to reuse MX inputs across solutions.
    class MXReuseProbe : public TensileLite::Client::DataInitialization
    {
    public:
        using DataInitialization::DataInitialization;

        bool preswizzledA() const
        {
            return m_mxPreswizzledA;
        }
        TensorDescriptor const& initDescriptor(int tensor) const
        {
            return m_vdata[tensor].pristine.begin()->second.initDescriptor[0];
        }
    };

    bool deviceIsGfx950()
    {
        hipDeviceProp_t prop{};
        return hipGetDeviceProperties(&prop, 0) == hipSuccess
               && std::string(prop.gcnArchName).find("gfx950") != std::string::npos;
    }

    // RAII guard: enables timing instrumentation for the test scope and
    // restores the previous state on destruction so tests don't leak.
    // Pattern from SynchronizerValidatorReporting_test.cpp.
    struct TimingCapture
    {
        bool                                              savedEnabled = TensileLite::Client::g_timingInstrumentationEnabled;
        std::vector<TensileLite::Client::TimingRec> savedBuffer  = std::move(TensileLite::Client::g_timingBuffer);

        explicit TimingCapture(bool enabled)
        {
            TensileLite::Client::g_timingBuffer.clear();
            TensileLite::Client::g_timingInstrumentationEnabled = enabled;
        }
        ~TimingCapture()
        {
            TensileLite::Client::g_timingInstrumentationEnabled = savedEnabled;
            TensileLite::Client::g_timingBuffer                 = std::move(savedBuffer);
        }
    };

    TensileLite::Client::po::variables_map
        makeMXLaunchArgs(std::vector<std::vector<size_t>> const& problemSizes)
    {
        using TensileLite::Client::InitMode;

        auto args = makeMinimalClientArgs(/*mxScaleFormat=*/1);
        setOption(args, "problem-size", problemSizes);
        setOption(args, "mx-a-block", 32);
        setOption(args, "mx-b-block", 32);
        setOption(args, "mx-a-free-block", 1);
        setOption(args, "mx-b-free-block", 1);
        setOption(args, "uniform-summation-order", 0);
        setOption(args, "bias-type-args", std::vector<rocisa::DataType>{rocisa::DataType::Float});
        // Random keeps every scale at 1.0, which makes swizzled and canonical
        // scales identical; RandomNarrow varies them.
        for(auto const* name : {"init-a", "init-b", "init-mx-a", "init-mx-b"})
            setOption(args, name, InitMode::RandomNarrow);
        return args;
    }

    void setMXSolution(ContractionSolution& solution, int mxScaleFormat, int miK)
    {
        solution.problemType.mxScaleFormat     = mxScaleFormat;
        solution.sizeMapping.matrixInstruction = {16, 16, miK, 1};
    }

    std::vector<uint8_t> deviceMXScaleA(std::shared_ptr<TensileLite::ProblemInputs> const& inputs,
                                        ContractionProblemGemm const&                    problem)
    {
        auto const* gemmInputs
            = dynamic_cast<TensileLite::ContractionInputs const*>(inputs.get());
        std::vector<uint8_t> bytes(problem.mxsa().totalAllocatedBytes());
        HIP_CHECK_EXC(
            hipMemcpy(bytes.data(), gemmInputs->mxsa, bytes.size(), hipMemcpyDeviceToHost));
        return bytes;
    }
}

// From the second problem on, preSolution re-initializes the MX inputs before
// prepareGPUInputs runs. With validation off, the non-MX tensors must still be
// initialized for the new problem.
TEST(DataInitializationMXReuse, LaterProblemsInitializeNonMXInputs)
{
    if(!deviceIsGfx950())
        GTEST_SKIP() << "solution-dependent MX preswizzle only runs on gfx950";

    auto args = makeMXLaunchArgs({{128, 128, 1, 512}, {256, 128, 1, 512}});
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              dataInit(args, factory);
    ContractionSolution                       solution;
    setMXSolution(solution, /*mxScaleFormat=*/1, /*miK=*/128);

    for(auto const& problem : factory.problems())
    {
        auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*problem);
        dataInit.preProblem(problem.get());
        dataInit.preSolution(&solution);
        dataInit.prepareGPUInputs(problem.get());
        EXPECT_EQ(dataInit.initDescriptor(ContractionProblemGemm::TENSOR::C), gemm.c());
        dataInit.postSolution();
        dataInit.postProblem();
    }
}

// A NoSwizzle solution uploads the canonical scales. The next HostPreSwizzle
// solution with the same MFMA K must get the swizzled scales back.
TEST(DataInitializationMXReuse, NoSwizzleSolutionDoesNotLeakIntoNextPreswizzle)
{
    if(!deviceIsGfx950())
        GTEST_SKIP() << "solution-dependent MX preswizzle only runs on gfx950";

    auto args = makeMXLaunchArgs({{128, 128, 1, 512}});
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              dataInit(args, factory);
    auto*       problem = factory.problems()[0].get();
    auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
    ContractionSolution preswizzle;
    ContractionSolution noSwizzle;
    setMXSolution(preswizzle, /*mxScaleFormat=*/1, /*miK=*/128);
    setMXSolution(noSwizzle, /*mxScaleFormat=*/0, /*miK=*/128);

    auto run = [&](ContractionSolution& solution) {
        dataInit.preSolution(&solution);
        auto bytes = deviceMXScaleA(dataInit.prepareGPUInputs(problem), gemm);
        dataInit.postSolution();
        return bytes;
    };

    dataInit.preProblem(problem);
    // The first prepareGPUInputs builds the swizzled scales; the second
    // solution goes through preSolution's re-init and records its MFMA K.
    auto const swizzled = run(preswizzle);
    EXPECT_EQ(run(preswizzle), swizzled);
    ASSERT_NE(run(noSwizzle), swizzled) << "the layouts must differ for this test to be meaningful";
    EXPECT_EQ(run(preswizzle), swizzled);
    EXPECT_TRUE(dataInit.preswizzledA());
    dataInit.postProblem();
}

// =============================================================================
//   Section 3b — gfx1250 MX fast-path reuse in prepareGPUInputs (PR #14425)
//
//   On gfx1250 MX, the scale layout is geometry-based (not solution-dependent),
//   so after the first evaluation's slow path, subsequent evaluations of the
//   same problem should take the fast path and skip the redundant GPU copies.
//   Switching to a new problem must force a slow-path pass before reuse.
//
//   These tests use the ScopedTimer instrumentation to detect which path was
//   taken: "gpu_input_prep_slow_path" is recorded only on the slow path.
// =============================================================================

// First eval of an MX problem must take the slow path; second eval of the
// same problem must take the fast path (no slow-path timer recorded).
TEST(DataInitializationMXFastPath, Gfx1250MXFastPathReuseAcrossSolutions)
{
    hipDeviceProp_t prop{};
    ASSERT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess);
    if(std::string(prop.gcnArchName).find("gfx1250") == std::string::npos)
        GTEST_SKIP() << "gfx1250-specific fast-path reuse is only observable on gfx1250";

    auto args = makeMXLaunchArgs({{128, 128, 1, 512}});
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              dataInit(args, factory);
    auto*       problem = factory.problems()[0].get();
    ContractionSolution solution;
    setMXSolution(solution, /*mxScaleFormat=*/1, /*miK=*/128);

    TimingCapture capture(true);

    auto hasSlowPath = [] {
        for(auto const& rec : TensileLite::Client::g_timingBuffer)
            if(std::string(rec.category).find("gpu_input_prep_slow_path") != std::string::npos)
                return true;
        return false;
    };

    // First eval: must take the slow path.
    dataInit.preProblem(problem);
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath()) << "first eval should take the slow path";
    dataInit.postSolution();

    // Second eval (same problem, different solution object): must take fast path.
    ContractionSolution solution2;
    setMXSolution(solution2, /*mxScaleFormat=*/1, /*miK=*/64);
    dataInit.preSolution(&solution2);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath())
        << "second eval of the same problem should take the fast path";
    dataInit.postSolution();

    dataInit.postProblem();
}

// When switching from problem 1 to problem 2, the first eval of problem 2
// must take the slow path (m_gpuSwizzledReadyForProblem resets in preProblem).
// The MX scale bytes must also differ between the two problems.
TEST(DataInitializationMXFastPath, Gfx1250MXFastPathResetsAcrossProblems)
{
    hipDeviceProp_t prop{};
    ASSERT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess);
    if(std::string(prop.gcnArchName).find("gfx1250") == std::string::npos)
        GTEST_SKIP() << "gfx1250-specific fast-path reuse is only observable on gfx1250";

    // Two problems with different geometry so their MX scales differ.
    auto args = makeMXLaunchArgs({{128, 128, 1, 512}, {256, 128, 1, 512}});
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              dataInit(args, factory);
    ContractionSolution solution;
    setMXSolution(solution, /*mxScaleFormat=*/1, /*miK=*/128);

    TimingCapture capture(true);

    auto hasSlowPath = [] {
        for(auto const& rec : TensileLite::Client::g_timingBuffer)
            if(std::string(rec.category).find("gpu_input_prep_slow_path") != std::string::npos)
                return true;
        return false;
    };

    auto* problem0 = factory.problems()[0].get();
    auto* problem1 = factory.problems()[1].get();
    auto const& gemm0 = dynamic_cast<ContractionProblemGemm const&>(*problem0);
    auto const& gemm1 = dynamic_cast<ContractionProblemGemm const&>(*problem1);

    // Problem 0, first eval: slow path.
    dataInit.preProblem(problem0);
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs0 = dataInit.prepareGPUInputs(problem0);
    EXPECT_TRUE(hasSlowPath()) << "first eval of problem 0 should take the slow path";
    auto scales0 = deviceMXScaleA(inputs0, gemm0);
    dataInit.postSolution();

    // Problem 0, second eval: fast path.
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem0);
    EXPECT_FALSE(hasSlowPath())
        << "second eval of problem 0 should take the fast path";
    dataInit.postSolution();
    dataInit.postProblem();

    // Problem 1, first eval: slow path (preProblem resets the per-problem latch).
    dataInit.preProblem(problem1);
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs1 = dataInit.prepareGPUInputs(problem1);
    EXPECT_TRUE(hasSlowPath()) << "first eval of problem 1 should take the slow path";
    auto scales1 = deviceMXScaleA(inputs1, gemm1);
    dataInit.postSolution();

    // Problem 1, second eval: fast path.
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem1);
    EXPECT_FALSE(hasSlowPath())
        << "second eval of problem 1 should take the fast path";
    dataInit.postSolution();
    dataInit.postProblem();

    // The two problems have different geometry, so their scales must differ.
    EXPECT_NE(scales0, scales1)
        << "MX scales for different problem geometries must differ; "
           "stale reuse across problems would be a correctness bug";
}

// When a solution changes mxScaleFormat (e.g. 1→0), the fast path must be
// skipped so copySwizzledToGPUBuffer can upload the correct layout.
TEST(DataInitializationMXFastPath, Gfx1250MXFormatChangeForcesSlowPath)
{
    hipDeviceProp_t prop{};
    ASSERT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess);
    if(std::string(prop.gcnArchName).find("gfx1250") == std::string::npos)
        GTEST_SKIP() << "gfx1250-specific fast-path reuse is only observable on gfx1250";

    auto args = makeMXLaunchArgs({{128, 128, 1, 512}});
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              dataInit(args, factory);
    auto* problem = factory.problems()[0].get();

    TimingCapture capture(true);

    auto hasSlowPath = [] {
        for(auto const& rec : TensileLite::Client::g_timingBuffer)
            if(std::string(rec.category).find("gpu_input_prep_slow_path") != std::string::npos)
                return true;
        return false;
    };

    // First eval with format=1: slow path.
    ContractionSolution swizzled;
    setMXSolution(swizzled, /*mxScaleFormat=*/1, /*miK=*/128);
    dataInit.preProblem(problem);
    dataInit.preSolution(&swizzled);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath()) << "first eval should take the slow path";
    dataInit.postSolution();

    // Second eval with same format=1: fast path.
    dataInit.preSolution(&swizzled);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath()) << "same format should take the fast path";
    dataInit.postSolution();

    // Third eval with format=0: must take slow path (format changed).
    ContractionSolution canonical;
    setMXSolution(canonical, /*mxScaleFormat=*/0, /*miK=*/128);
    dataInit.preSolution(&canonical);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath())
        << "mxScaleFormat change (1->0) should force the slow path";
    dataInit.postSolution();

    // Fourth eval with format=1 again: must take slow path (format changed back).
    dataInit.preSolution(&swizzled);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath())
        << "mxScaleFormat change (0->1) should force the slow path";
    dataInit.postSolution();

    // Fifth eval with same format=1: fast path again.
    dataInit.preSolution(&swizzled);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath())
        << "stable format should take the fast path";
    dataInit.postSolution();

    dataInit.postProblem();
}

// gfx950 MX must always take the slow path because its preswizzle depends
// on the solution's matrix-instruction shape.
TEST(DataInitializationMXFastPath, Gfx950MXStaysOnSlowPath)
{
    if(!deviceIsGfx950())
        GTEST_SKIP() << "gfx950-specific test requires gfx950";

    auto args = makeMXLaunchArgs({{128, 128, 1, 512}});
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              dataInit(args, factory);
    auto* problem = factory.problems()[0].get();
    ContractionSolution solution;
    setMXSolution(solution, /*mxScaleFormat=*/1, /*miK=*/128);

    TimingCapture capture(true);

    auto hasSlowPath = [] {
        for(auto const& rec : TensileLite::Client::g_timingBuffer)
            if(std::string(rec.category).find("gpu_input_prep_slow_path") != std::string::npos)
                return true;
        return false;
    };

    dataInit.preProblem(problem);
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath()) << "first eval on gfx950 should take the slow path";
    dataInit.postSolution();

    // Second eval: gfx950 MX must still take the slow path.
    ContractionSolution solution2;
    setMXSolution(solution2, /*mxScaleFormat=*/1, /*miK=*/64);
    dataInit.preSolution(&solution2);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath())
        << "gfx950 MX should always take the slow path (solution-dependent preswizzle)";
    dataInit.postSolution();

    dataInit.postProblem();
}

#endif

// =============================================================================
//   Section 4 — direct calls into TensileLite::Client::detail (MX builds only)
// =============================================================================
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
// -----------------------------------------------------------------------------
// 4.1  detail::hipMxScaleTypeForDataGenerator
// -----------------------------------------------------------------------------
TEST(HipMxScaleTypeForDataGenerator, MapsFloat8ToHIP_R_8F_E4M3)
{
    EXPECT_EQ(dt::hipMxScaleTypeForDataGenerator(rocisa::DataType::Float8),
              HIP_R_8F_E4M3);
}
TEST(HipMxScaleTypeForDataGenerator, MapsE5M3ToHIP_R_8F_E5M3_EXT)
{
    EXPECT_EQ(dt::hipMxScaleTypeForDataGenerator(rocisa::DataType::E5M3),
              static_cast<hipDataType>(HIP_R_8F_E5M3_EXT));
}
TEST(HipMxScaleTypeForDataGenerator, MapsE8AndNoneToHIP_R_8F_UE8M0)
{
    EXPECT_EQ(dt::hipMxScaleTypeForDataGenerator(rocisa::DataType::E8),
              HIP_R_8F_UE8M0);
    EXPECT_EQ(dt::hipMxScaleTypeForDataGenerator(rocisa::DataType::None),
              HIP_R_8F_UE8M0);
}
TEST(HipMxScaleTypeForDataGenerator, ThrowsOnUnsupportedScaleType)
{
    EXPECT_THROW(dt::hipMxScaleTypeForDataGenerator(rocisa::DataType::Float4),
                 std::runtime_error);
    EXPECT_THROW(dt::hipMxScaleTypeForDataGenerator(rocisa::DataType::BFloat8),
                 std::runtime_error);
    EXPECT_THROW(dt::hipMxScaleTypeForDataGenerator(rocisa::DataType::Float),
                 std::runtime_error);
}

// -----------------------------------------------------------------------------
// 4.2  detail::hipMxDataTypeForDataGenerator
// -----------------------------------------------------------------------------
TEST(HipMxDataTypeForDataGenerator, MapsFloat4ToHIP_R_4F_E2M1)
{
    EXPECT_EQ(dt::hipMxDataTypeForDataGenerator(rocisa::DataType::Float4),
              static_cast<hipDataType>(HIP_R_4F_E2M1));
}
TEST(HipMxDataTypeForDataGenerator, MapsFloat8ToHIP_R_8F_E4M3)
{
    EXPECT_EQ(dt::hipMxDataTypeForDataGenerator(rocisa::DataType::Float8),
              HIP_R_8F_E4M3);
}
TEST(HipMxDataTypeForDataGenerator, MapsBFloat8ToHIP_R_8F_E5M2)
{
    EXPECT_EQ(dt::hipMxDataTypeForDataGenerator(rocisa::DataType::BFloat8),
              HIP_R_8F_E5M2);
}
TEST(HipMxDataTypeForDataGenerator, MapsFloat6ToHIP_R_6F_E2M3)
{
    EXPECT_EQ(dt::hipMxDataTypeForDataGenerator(rocisa::DataType::Float6),
              static_cast<hipDataType>(HIP_R_6F_E2M3));
}
TEST(HipMxDataTypeForDataGenerator, MapsBFloat6ToHIP_R_6F_E3M2)
{
    EXPECT_EQ(dt::hipMxDataTypeForDataGenerator(rocisa::DataType::BFloat6),
              static_cast<hipDataType>(HIP_R_6F_E3M2));
}
TEST(HipMxDataTypeForDataGenerator, ThrowsOnUnsupportedDataType)
{
    EXPECT_THROW(dt::hipMxDataTypeForDataGenerator(rocisa::DataType::Float),
                 std::runtime_error);
    EXPECT_THROW(dt::hipMxDataTypeForDataGenerator(rocisa::DataType::Half),
                 std::runtime_error);
    EXPECT_THROW(dt::hipMxDataTypeForDataGenerator(rocisa::DataType::BFloat16),
                 std::runtime_error);
}

// -----------------------------------------------------------------------------
// 4.8  detail::decodeE8M0
// -----------------------------------------------------------------------------
TEST(DecodeE8M0, ZeroByteIsZero)        { EXPECT_EQ(dt::decodeE8M0(0x00), 0.0f); }
TEST(DecodeE8M0, AllOnesByteIsNaN)      { EXPECT_TRUE(std::isnan(dt::decodeE8M0(0xFF))); }
TEST(DecodeE8M0, BiasByteIsOne)         { EXPECT_EQ(dt::decodeE8M0(0x7F), 1.0f); }   // 2^0
TEST(DecodeE8M0, NextAboveBiasIsTwo)    { EXPECT_EQ(dt::decodeE8M0(0x80), 2.0f); }   // 2^1
TEST(DecodeE8M0, NextBelowBiasIsHalf)   { EXPECT_EQ(dt::decodeE8M0(0x7E), 0.5f); }   // 2^-1
TEST(DecodeE8M0, MatchesLdexpFormulaOverWideRange)
{
    for(int byte = 1; byte < 0xFF; ++byte)
    {
        float expected = std::ldexp(1.0f, byte - 127);
        EXPECT_EQ(dt::decodeE8M0(static_cast<uint8_t>(byte)), expected)
            << "byte=" << byte;
    }
}

// -----------------------------------------------------------------------------
// 4.9  detail::decodeMXElement
//      Calls the production dispatcher AND DGen directly with the same inputs;
//      the two must agree for every supported dtype, and the unsupported
//      branch must return NaN.
// -----------------------------------------------------------------------------
TEST(DecodeMXElement, FP4PathMatchesDGenToFloatPacked)
{
    // Two FP4 elements packed in one byte: low nibble 0x2 (= +1.0),
    // high nibble 0x0 (= +0.0). Scale 0x7F = 1.0.
    uint8_t data [1] = {0x02};
    uint8_t scale[1] = {0x7F};
    for(size_t e : {size_t{0}, size_t{1}})
    {
        float prod = dt::decodeMXElement(rocisa::DataType::Float4,
                                         scale, data, 0, e);
        float dgen = DGen::toFloatPacked<DGen::ocp_e2m1_mxfp4>(
            scale, data, 0, e);
        EXPECT_EQ(prod, dgen) << "elem=" << e;
    }
}
TEST(DecodeMXElement, Float8PathMatchesDGenToFloat_E4M3)
{
    uint8_t data [1] = {0x38};   // 2^0 = +1.0 in E4M3
    uint8_t scale[1] = {0x7F};
    float   prod = dt::decodeMXElement(rocisa::DataType::Float8,
                                       scale, data, 0, 0);
    float   dgen = DGen::toFloat<DGen::ocp_e4m3_mxfp8>(scale, data, 0, 0);
    EXPECT_EQ(prod, dgen);
    EXPECT_EQ(prod, 1.0f);
}
TEST(DecodeMXElement, BFloat8PathMatchesDGenToFloat_E5M2)
{
    uint8_t data [1] = {0x3C};   // 2^0 = +1.0 in E5M2
    uint8_t scale[1] = {0x7F};
    float   prod = dt::decodeMXElement(rocisa::DataType::BFloat8,
                                       scale, data, 0, 0);
    float   dgen = DGen::toFloat<DGen::ocp_e5m2_mxfp8>(scale, data, 0, 0);
    EXPECT_EQ(prod, dgen);
    EXPECT_EQ(prod, 1.0f);
}
TEST(DecodeMXElement, Float6PathMatchesDGenToFloatPacked)
{
    uint8_t data [3] = {0x00, 0x00, 0x00};
    uint8_t scale[1] = {0x7F};
    for(size_t e = 0; e < 4; ++e)
    {
        float prod = dt::decodeMXElement(rocisa::DataType::Float6,
                                         scale, data, 0, e);
        float dgen = DGen::toFloatPacked<DGen::ocp_e2m3_mxfp6>(
            scale, data, 0, e);
        EXPECT_EQ(prod, dgen) << "elem=" << e;
    }
}
TEST(DecodeMXElement, BFloat6PathMatchesDGenToFloatPacked)
{
    uint8_t data [3] = {0x00, 0x00, 0x00};
    uint8_t scale[1] = {0x7F};
    for(size_t e = 0; e < 4; ++e)
    {
        float prod = dt::decodeMXElement(rocisa::DataType::BFloat6,
                                         scale, data, 0, e);
        float dgen = DGen::toFloatPacked<DGen::ocp_e3m2_mxfp6>(
            scale, data, 0, e);
        EXPECT_EQ(prod, dgen) << "elem=" << e;
    }
}
TEST(DecodeMXElement, UnsupportedDataTypeReturnsNaN)
{
    uint8_t data [1] = {0x00};
    uint8_t scale[1] = {0x7F};
    EXPECT_TRUE(std::isnan(dt::decodeMXElement(rocisa::DataType::Float,
                                               scale, data, 0, 0)));
    EXPECT_TRUE(std::isnan(dt::decodeMXElement(rocisa::DataType::Half,
                                               scale, data, 0, 0)));
}

// -----------------------------------------------------------------------------
// 4.10 detail::naturalMXScaleFromCanonical
//      Must undo restrideMXScaleBufferKFast, so the swizzled GPU scale can be
//      built from the canonical copy instead of regenerating the MX data.
// -----------------------------------------------------------------------------
TEST(NaturalMXScaleFromCanonical, InvertsKFastRestride)
{
    // K = 576 with mxBlock 32: 18 K blocks, padded to 24.
    size_t const         compactFree = 5, compactKBlocks = 18, paddedKBlocks = 24;
    std::vector<uint8_t> natural(compactFree * compactKBlocks);
    std::iota(natural.begin(), natural.end(), uint8_t{1});

    std::vector<uint8_t> canonical(compactFree * paddedKBlocks, 0xAB);
    std::memcpy(canonical.data(), natural.data(), natural.size());
    restrideMXScaleBufferKFast(canonical.data(), compactFree, compactKBlocks, paddedKBlocks, 1);
    ASSERT_NE(std::vector<uint8_t>(canonical.begin(), canonical.begin() + natural.size()), natural);

    EXPECT_EQ(dt::naturalMXScaleFromCanonical(canonical.data(),
                                              natural.size(),
                                              /*kFast=*/true,
                                              compactFree,
                                              compactKBlocks,
                                              paddedKBlocks,
                                              1),
              natural);
}
TEST(NaturalMXScaleFromCanonical, CopiesPrefixWhenNotRestrided)
{
    std::vector<uint8_t> canonical(64);
    std::iota(canonical.begin(), canonical.end(), uint8_t{1});
    std::vector<uint8_t> const prefix(canonical.begin(), canonical.begin() + 40);

    // K-slow: the canonical copy keeps the natural order, padding at the tail.
    EXPECT_EQ(dt::naturalMXScaleFromCanonical(canonical.data(), 40, false, 5, 8, 16, 1), prefix);
    // K-fast without K-block padding: nothing was restrided.
    EXPECT_EQ(dt::naturalMXScaleFromCanonical(canonical.data(), 40, true, 5, 8, 8, 1), prefix);
}

// -----------------------------------------------------------------------------
// 4.11 detail::swizzleNaturalMXScale
//      Swizzling the natural scales must give exactly what generateMXInput
//      emits when asked for the layout, for every operand orientation. The
//      client calls generateMXInput with the data tensor's sizes: {K, MN}
//      when K is along the rows (TN A, N B), {MN, K} otherwise.
// -----------------------------------------------------------------------------
struct SwizzleParam
{
    hipDataType   dataType;
    MXScaleLayout layout;
    bool          isMatrixA;
    bool          transposed;
    size_t        K;
    size_t        MN;
};
class SwizzleNaturalMXScaleTest : public ::testing::TestWithParam<SwizzleParam>
{
};
TEST_P(SwizzleNaturalMXScaleTest, MatchesGenerateMXInputWithLayout)
{
    auto const&       p         = GetParam();
    constexpr int     mxBlock   = 32;
    constexpr uint8_t sentinel  = 0xAB;
    bool const        kIsRows   = (p.isMatrixA && p.transposed) || (!p.isMatrixA && !p.transposed);
    size_t const      rows      = kIsRows ? p.K : p.MN;
    size_t const      cols      = kIsRows ? p.MN : p.K;
    size_t const      dataBytes = p.dataType == static_cast<hipDataType>(HIP_R_4F_E2M1)
                                      ? (rows * cols + 1) / 2
                                      : rows * cols;
    size_t const      naturalBytes = ((rows + mxBlock - 1) / mxBlock) * cols;

    auto generate = [&](MXScaleLayout layout, std::vector<uint8_t>& scale) {
        std::vector<uint8_t> data(dataBytes);
        scale.assign(4 * naturalBytes + 4096, sentinel);
        generateMXInput(p.dataType,
                        HIP_R_8F_UE8M0,
                        data.data(),
                        scale.data(),
                        rows,
                        cols,
                        rows,
                        p.transposed,
                        p.isMatrixA ? mxBlock : 1,
                        p.isMatrixA ? 1 : mxBlock,
                        p.isMatrixA,
                        layout,
                        "Bounded",
                        -1.0f,
                        1.0f);
        return data;
    };

    std::vector<uint8_t> natural, expected;
    auto const           dataNatural  = generate(MXScaleLayout::None, natural);
    auto const           dataSwizzled = generate(p.layout, expected);
    ASSERT_EQ(dataNatural, dataSwizzled);
    natural.resize(naturalBytes);

    auto const swizzled
        = dt::swizzleNaturalMXScale(natural, p.layout, rows, cols, mxBlock, kIsRows);
    ASSERT_LT(swizzled.size(), expected.size());
    EXPECT_EQ(swizzled, std::vector<uint8_t>(expected.begin(), expected.begin() + swizzled.size()));
    EXPECT_EQ(expected[swizzled.size()], sentinel)
        << "generateMXInput wrote more swizzled bytes than swizzleNaturalMXScale returned";
}
INSTANTIATE_TEST_SUITE_P(
    MXScaleLayouts,
    SwizzleNaturalMXScaleTest,
    ::testing::ValuesIn([] {
        std::vector<SwizzleParam> params;
        for(auto dataType : {HIP_R_8F_E4M3, static_cast<hipDataType>(HIP_R_4F_E2M1)})
            for(auto layout : {MXScaleLayout::GFX950, MXScaleLayout::GFX1250})
                for(bool isMatrixA : {true, false})
                    for(bool transposed : {true, false})
                        for(auto [K, MN] : {std::pair<size_t, size_t>{512, 128},
                                            std::pair<size_t, size_t>{576, 96}})
                            params.push_back({dataType, layout, isMatrixA, transposed, K, MN});
        return params;
    }()),
    [](::testing::TestParamInfo<SwizzleParam> const& info) {
        auto const& p = info.param;
        return std::string(p.dataType == HIP_R_8F_E4M3 ? "FP8" : "FP4")
               + (p.layout == MXScaleLayout::GFX950 ? "_gfx950" : "_gfx1250")
               + (p.isMatrixA ? "_A" : "_B") + (p.transposed ? "T" : "N") + "_K"
               + std::to_string(p.K) + "_MN" + std::to_string(p.MN);
    });


// =============================================================================
//   Section 5 - downsampleMXScaleFreeDim
//
//   mxDataGenerator only tiles scales along one axis, so a 2D MX scaling tile
//   (MXBlockFree{A,B} > 1) is produced by generating the 1xmxBlock layout and
//   collapsing every group of mxBlockFree free-dimension entries here. The
//   representative is the group MAXIMUM for UE8M0 scales (byte order == numeric
//   order, so a byte-wise max is exact) and the group's first entry otherwise.
//
//   Two buffer layouts have to work:
//     kFast  (bound dim at index 0, TN A / NT B) -> [free][kBlock]
//     !kFast                                     -> [kBlock][free]
// =============================================================================

// kFast: src is [free][kBlock] with 4 free rows x 2 K-blocks; a 2-row tile
// collapses it to [2][2], taking the max down each column of the pair.
TEST(DownsampleMXScaleFreeDim, KFastTakesGroupMaxPerKBlock)
{
    //            kb0   kb1
    // free 0:     10     1
    // free 1:      3    20
    // free 2:      7     7
    // free 3:      7     8
    std::vector<uint8_t> src = {10, 1, 3, 20, 7, 7, 7, 8};
    std::vector<uint8_t> dst(4, 0xEE);

    dt::downsampleMXScaleFreeDim(dst.data(), src.data(), /*compactFreeDim=*/4,
                                 /*kBlocks=*/2, /*mxBlockFree=*/2, /*elemBytes=*/1,
                                 /*kFast=*/true, /*unsignedExponentScale=*/true);

    EXPECT_EQ(dst[0], 10); // tile 0, kb0: max(10, 3)
    EXPECT_EQ(dst[1], 20); // tile 0, kb1: max(1, 20)
    EXPECT_EQ(dst[2],  7); // tile 1, kb0: max(7, 7)
    EXPECT_EQ(dst[3],  8); // tile 1, kb1: max(7, 8)
}

// !kFast: src is [kBlock][free], so the free axis is the fast one.
TEST(DownsampleMXScaleFreeDim, KSlowTakesGroupMaxPerKBlock)
{
    // kb0: free 0..3 = 10, 3, 7, 7
    // kb1: free 0..3 =  1, 20, 7, 8
    std::vector<uint8_t> src = {10, 3, 7, 7, 1, 20, 7, 8};
    std::vector<uint8_t> dst(4, 0xEE);

    dt::downsampleMXScaleFreeDim(dst.data(), src.data(), /*compactFreeDim=*/4,
                                 /*kBlocks=*/2, /*mxBlockFree=*/2, /*elemBytes=*/1,
                                 /*kFast=*/false, /*unsignedExponentScale=*/true);

    // dst is [kBlock][tiledFree] with tiledFree == 2.
    EXPECT_EQ(dst[0], 10); // kb0, tile 0
    EXPECT_EQ(dst[1],  7); // kb0, tile 1
    EXPECT_EQ(dst[2], 20); // kb1, tile 0
    EXPECT_EQ(dst[3],  8); // kb1, tile 1
}

// A free dimension that is not a multiple of the tile leaves a short last
// group; the max must be taken over only the entries that exist.
TEST(DownsampleMXScaleFreeDim, PartialLastTileStopsAtTheFreeDimension)
{
    // 3 free rows x 1 K-block, tile of 2 -> tiles {0,1} and {2}.
    std::vector<uint8_t> src = {5, 9, 4};
    std::vector<uint8_t> dst(2, 0xEE);

    dt::downsampleMXScaleFreeDim(dst.data(), src.data(), /*compactFreeDim=*/3,
                                 /*kBlocks=*/1, /*mxBlockFree=*/2, /*elemBytes=*/1,
                                 /*kFast=*/true, /*unsignedExponentScale=*/true);

    EXPECT_EQ(dst[0], 9); // max(5, 9)
    EXPECT_EQ(dst[1], 4); // the lone survivor, not a read past the buffer
}

// Without an unsigned-exponent encoding a byte-wise max is meaningless, so the
// group's first entry is copied verbatim.
TEST(DownsampleMXScaleFreeDim, NonExponentScaleKeepsFirstOfEachGroup)
{
    std::vector<uint8_t> src = {5, 9, 4, 1};
    std::vector<uint8_t> dst(2, 0xEE);

    dt::downsampleMXScaleFreeDim(dst.data(), src.data(), /*compactFreeDim=*/4,
                                 /*kBlocks=*/1, /*mxBlockFree=*/2, /*elemBytes=*/1,
                                 /*kFast=*/true, /*unsignedExponentScale=*/false);

    EXPECT_EQ(dst[0], 5);
    EXPECT_EQ(dst[1], 4);
}

// mxBlockFree == 1 is the layout every pre-MXBlockFree config uses: the helper
// must not touch the destination at all, since the caller writes straight into
// the scale buffer in that case.
TEST(DownsampleMXScaleFreeDim, TileExtentOneIsANoOp)
{
    std::vector<uint8_t> src = {5, 9, 4, 1};
    std::vector<uint8_t> dst(4, 0xEE);

    dt::downsampleMXScaleFreeDim(dst.data(), src.data(), 4, 1, /*mxBlockFree=*/1, 1,
                                 true, true);
    for(auto b : dst)
        EXPECT_EQ(b, 0xEE);

    // Empty buffers are equally inert.
    dt::downsampleMXScaleFreeDim(dst.data(), src.data(), /*compactFreeDim=*/0, 1, 2, 1,
                                 true, true);
    dt::downsampleMXScaleFreeDim(dst.data(), src.data(), 4, /*kBlocks=*/0, 2, 1,
                                 true, true);
    for(auto b : dst)
        EXPECT_EQ(b, 0xEE);
}

// Multi-byte scale elements are copied whole. elemBytes != 1 also disables the
// max, since the comparison only inspects the first byte.
TEST(DownsampleMXScaleFreeDim, MultiByteElementsAreCopiedWhole)
{
    // 4 free rows x 1 K-block, 2 bytes per scale, tile of 2.
    std::vector<uint8_t> src = {0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44};
    std::vector<uint8_t> dst(4, 0xEE);

    dt::downsampleMXScaleFreeDim(dst.data(), src.data(), /*compactFreeDim=*/4,
                                 /*kBlocks=*/1, /*mxBlockFree=*/2, /*elemBytes=*/2,
                                 /*kFast=*/true, /*unsignedExponentScale=*/true);

    EXPECT_EQ(dst[0], 0xAA);
    EXPECT_EQ(dst[1], 0xBB);
    EXPECT_EQ(dst[2], 0x11);
    EXPECT_EQ(dst[3], 0x22);
}

// =============================================================================
//   Section 6 - varyMXScaleFreeTiles
//
//   Random data quantizes every block against 0x7F, so the downsampled 2D
//   scales are all equal and a wrong scale row would still validate. The helper
//   offsets each tile by -2..2 so neighbouring free tiles always differ.
// =============================================================================

// kFast: [tiledFree][kBlock]. delta = (g + 2*kb) % 5 - 2.
TEST(VaryMXScaleFreeTiles, KFastNeighbouringTilesDiffer)
{
    std::vector<uint8_t> s(4 * 2, 0x7F); // 4 tiles x 2 K-blocks

    dt::varyMXScaleFreeTiles(s.data(), /*tiledFreeDim=*/4, /*kBlocks=*/2, /*kFast=*/true);

    EXPECT_EQ(s[0], 0x7F - 2); // g0 kb0
    EXPECT_EQ(s[1], 0x7F + 0); // g0 kb1
    EXPECT_EQ(s[2], 0x7F - 1); // g1 kb0
    EXPECT_EQ(s[3], 0x7F + 1); // g1 kb1
    EXPECT_EQ(s[4], 0x7F + 0); // g2 kb0
    EXPECT_EQ(s[6], 0x7F + 1); // g3 kb0
    for(size_t kb = 0; kb < 2; kb++)
        for(size_t g = 0; g + 1 < 4; g++)
            EXPECT_NE(s[g * 2 + kb], s[(g + 1) * 2 + kb]) << "g=" << g << " kb=" << kb;
}

// !kFast: [kBlock][tiledFree] gets the same per-(tile, K-block) offset.
TEST(VaryMXScaleFreeTiles, KSlowMatchesKFastPerTile)
{
    std::vector<uint8_t> fast(3 * 2, 0x7F);
    std::vector<uint8_t> slow(3 * 2, 0x7F);

    dt::varyMXScaleFreeTiles(fast.data(), 3, 2, /*kFast=*/true);
    dt::varyMXScaleFreeTiles(slow.data(), 3, 2, /*kFast=*/false);

    for(size_t g = 0; g < 3; g++)
        for(size_t kb = 0; kb < 2; kb++)
            EXPECT_EQ(fast[g * 2 + kb], slow[kb * 3 + g]) << "g=" << g << " kb=" << kb;
}

// Zero and NaN encodings are left alone; the result never reaches either.
TEST(VaryMXScaleFreeTiles, KeepsZeroNaNAndClampsToFiniteRange)
{
    std::vector<uint8_t> s = {0x00, 0xFF, 0x01, 0xFE};

    // kFast, 4 tiles x 1 K-block: deltas -2, -1, 0, +1.
    dt::varyMXScaleFreeTiles(s.data(), 4, 1, /*kFast=*/true);

    EXPECT_EQ(s[0], 0x00);
    EXPECT_EQ(s[1], 0xFF);
    EXPECT_EQ(s[2], 0x01); // 0x01 + 0
    EXPECT_EQ(s[3], 0xFE); // 0xFE + 1 clamps to 0xFE
}

#endif // HIPBLASLT_ENABLE_MXDATAGENERATOR

// =============================================================================
//   Section 5 — TensileLite::hip::CopyTensorVoid
// =============================================================================
TEST(CopyTensorVoid, CopiesSource)
{
    TensorDescriptor   desc("t", rocisa::DataType::Float, {3, 2});
    std::vector<float> src(desc.totalAllocatedElements());
    std::iota(src.begin(), src.end(), 1.0f);
    std::vector<float> dst(src.size(), 0.0f);

    TensileLite::hip::CopyTensorVoid(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);

    EXPECT_EQ(dst, src);
}

// =============================================================================
//   Section 8 — DataInitialization::initArrayTrig over a broadcast dimension
// =============================================================================
// A zero-stride batch dimension shares one matrix across batches, so the 3 x 4 x 2 tensor below
// has 12 allocated elements. Trig must fill them once, from batch 0 (sin of the logical index
// 0..11); otherwise batch 1 races to overwrite them with sin(12..23).
TEST(TrigInit, BroadcastDimensionHoldsFirstBatch)
{
    using TensileLite::Client::DataInitialization;
    TensorDescriptor desc("a", rocisa::DataType::Float, {3, 4, 2}, {1, 3, 0});
    ASSERT_EQ(desc.totalAllocatedElements(), 12u);
    for(int rep = 0; rep < 20; rep++)
    {
        std::vector<float> array(12, 42.0f);
        DataInitialization::initArrayTrig<float, false, false>(array.data(), desc);
        for(size_t k = 0; k < array.size(); k++)
            ASSERT_EQ(array[k], static_cast<float>(std::sin(double(k))))
                << "rep " << rep << ", element " << k;
    }
}

// =============================================================================
//   Section 9 — DataInitialization::getValue<T, InitMode::RandomNarrow>
// =============================================================================
// RandomNarrow assembles random sign/significand bits with an exponent in [-100, 0], so every
// value must be finite with magnitude below 2 and a biased exponent in [bias - 100, bias].
// BFloat16 used to pass the assembled bit pattern to BFloat16's value constructor, which treats
// it as a number (0x3f80 became 16256.0f instead of 1.0f).
namespace
{
    template <typename T>
    void expectRandomNarrowRange(int expBits, int sigBits, uint32_t (*bitsOf)(T))
    {
        using TensileLite::Client::DataInitialization;
        using TensileLite::Client::InitMode;
        const int bias = (1 << (expBits - 1)) - 1;
        for(int i = 0; i < 10000; i++)
        {
            T        v    = DataInitialization::getValue<T, InitMode::RandomNarrow>();
            float    f    = static_cast<float>(v);
            uint32_t bits = bitsOf(v);
            int      exp  = (bits >> sigBits) & ((1 << expBits) - 1);
            ASSERT_TRUE(std::isfinite(f)) << "bits=0x" << std::hex << bits;
            ASSERT_LT(std::fabs(f), 2.0f) << "bits=0x" << std::hex << bits;
            ASSERT_GE(exp, bias - 100) << "bits=0x" << std::hex << bits;
            ASSERT_LE(exp, bias) << "bits=0x" << std::hex << bits;
        }
    }
} // namespace

TEST(RandomNarrowInit, FloatStaysInNarrowRange)
{
    expectRandomNarrowRange<float>(8, 23, [](float v) {
        uint32_t u;
        std::memcpy(&u, &v, sizeof(u));
        return u;
    });
}

TEST(RandomNarrowInit, BFloat16StaysInNarrowRange)
{
    expectRandomNarrowRange<TensileLite::BFloat16>(
        8, 7, [](TensileLite::BFloat16 v) { return uint32_t(v.data); });
}
