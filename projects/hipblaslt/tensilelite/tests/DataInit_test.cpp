// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ClientArgsTestUtils.hpp"
#include "ClientProblemFactory.hpp"
#include "DataInitialization.hpp"
#include "DataInitializationHelpers.hpp"
#include "DeviceTestUtils.hpp"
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
#include <complex>
#include <cstddef>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <tuple>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <hip/hip_runtime.h>
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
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
using TensileLite::Client::DataInitialization;
using TensileLite::Client::isMXProblem;
using TensileLite::Client::isMXTensor;
using TensileLite::TestUtils::makeMinimalClientArgs;
using TensileLite::TestUtils::setOption;

TEST(DataInit, ComplexLowPrecisionModesRoundBothComponents)
{
    using TensileLite::ComplexHalf;
    using TensileLite::ComplexBFloat16;
    using TensileLite::Client::DataInitialization;
    using TensileLite::Client::InitMode;

    auto halfZero = DataInitialization::getValue<ComplexHalf, InitMode::Zero>();
    EXPECT_EQ(static_cast<std::complex<float>>(halfZero), std::complex<float>(0.0f, 0.0f));
    auto bfOne = DataInitialization::getValue<ComplexBFloat16, InitMode::One>();
    EXPECT_EQ(static_cast<std::complex<float>>(bfOne), std::complex<float>(1.0f, 0.0f));
    auto halfMax = DataInitialization::getValue<ComplexHalf, InitMode::Max>();
    EXPECT_TRUE(std::isfinite(static_cast<float>(halfMax.real)));
    EXPECT_TRUE(std::isfinite(static_cast<float>(halfMax.imag)));
    auto halfDenorm = DataInitialization::getValue<ComplexHalf, InitMode::DenormMin>();
    EXPECT_GT(static_cast<float>(halfDenorm.real), 0.0f);
    auto bfDenorm = DataInitialization::getValue<ComplexBFloat16, InitMode::DenormMin>();
    EXPECT_GT(static_cast<float>(bfDenorm.imag), 0.0f);

    auto halfNan = DataInitialization::getValue<ComplexHalf, InitMode::BadInput>();
    auto bfInf = DataInitialization::getValue<ComplexBFloat16, InitMode::BadOutput>();
    EXPECT_TRUE(DataInitialization::isBadInput(halfNan));
    EXPECT_TRUE(DataInitialization::isBadOutput(bfInf));

    auto halfSerial = DataInitialization::ConvertTo<ComplexHalf>(3);
    EXPECT_EQ(static_cast<std::complex<float>>(halfSerial), std::complex<float>(3.0f, 3.0f));
    auto bfTrig = DataInitialization::getTrigValue<ComplexBFloat16>(1, false, false);
    EXPECT_EQ(static_cast<float>(bfTrig.real), static_cast<float>(bfTrig.imag));
}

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
// The CPU reference is recomputed only when DataInitialization::inputEpoch() moves. The epoch is
// published by DataInitialization::preSolution(), so asking for it before that has run for the
// solution must be a loud error (a listener-ordering mistake would otherwise give a stale
// reference silently).
TEST(DataInitializationInputEpoch, PerSolutionEpochRequiresPreSolution)
{
    SKIP_IF_NO_DEVICE();
    hipDeviceProp_t prop{};
    ASSERT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess);
    auto args = makeMinimalClientArgs(/*mxScaleFormat=*/1);
    TensileLite::Client::ClientProblemFactory factory(args);
    TensileLite::Client::DataInitialization   dataInit(args, factory);

    ContractionSolution solution;
    solution.problemType.mxScaleFormat = 1;
    ContractionSolution otherSolution;

    EXPECT_THROW(dataInit.inputEpoch(&solution), std::logic_error);
    EXPECT_THROW(dataInit.inputEpoch(nullptr), std::logic_error);

    auto const problemEpoch = dataInit.inputEpoch();
    // No problem is registered, so preSolution() has nothing to refresh: the epoch must not move.
    dataInit.preSolution(&solution);
    EXPECT_EQ(dataInit.inputEpoch(&solution), problemEpoch);

    // A different solution that preSolution() has not seen is still rejected.
    EXPECT_THROW(dataInit.inputEpoch(&otherSolution), std::logic_error);
}
#endif

namespace
{
    class UploadCacheProbe : public DataInitialization
    {
    public:
        using DataInitialization::DataInitialization;

        auto& pristine(size_t tensor, TensorDescriptor const& descriptor)
        {
            return m_vdata[tensor].pristine.at(descriptor.dataType());
        }
        size_t rotatingPoolCount() const
        {
            return m_rm->getRotatingMemory().size();
        }
        void emptyRotatingPools()
        {
            m_rm = std::make_shared<TensileLite::RotatingMemory>(0);
        }
        void invalidateInput(size_t tensor, TensorDescriptor const& descriptor)
        {
            invalidateGPUValid(pristine(tensor, descriptor));
        }
    };

    auto makeFloatUploadArgs()
    {
        auto args = makeMinimalClientArgs(0);
        for(auto const* name : {"type",
                                "a-type",
                                "b-type",
                                "c-type",
                                "d-type",
                                "compute-input-type-A",
                                "compute-input-type-B"})
            setOption(args, name, rocisa::DataType::Float);
        for(auto const* name : {"init-a", "init-b", "init-c"})
            setOption(args, name, TensileLite::Client::InitMode::SerialDim0);
        setOption(args,
                  "problem-size",
                  std::vector<std::vector<size_t>>{{16, 24, 2, 32}, {200, 136, 3, 128}});
        setOption(args, "verify-upload-skip", true);
        setOption(args, "init-beta", TensileLite::Client::InitMode::One);
        return args;
    }
}

// =============================================================================
//   Section 3b - prepareCPUInputs / prepareGPUInputs copy the current problem's extent
//
//   The copies only cover the current problem's tensors, not the run's largest one. With
//   problem-independent data (Random) every GPU call after the first takes the fast path and
//   copies no inputs, so the first copy must still fill the whole buffers: a later, larger
//   problem reads them as they are. With problem-dependent data (SerialDim0) every call copies;
//   its values depend on the coordinate, so a copy that misses part of a problem's extent
//   leaves an earlier problem's values there, which the independent expectation catches.
//   Sizes start below the run's maximum, shrink, then grow to it.
//   Each problem is then reset as before a second solution: the host data has not changed, so
//   the upload to the GPU's pristine copy is skipped, and the debug mode (verify-upload-skip)
//   reads that copy back and throws if it differs from the host data.
// =============================================================================
class DataInitializationCopyExtentTest
    : public ::testing::TestWithParam<TensileLite::Client::InitMode>
{
};

TEST_P(DataInitializationCopyExtentTest, GpuInputsMatchCpuInputsWhenProblemsShrinkAndGrow)
{
    using TensileLite::Client::InitMode;

    SKIP_IF_NO_DEVICE();

    auto args = makeMinimalClientArgs(/*mxScaleFormat=*/0);
    for(auto const* name : {"type",
                            "a-type",
                            "b-type",
                            "c-type",
                            "d-type",
                            "compute-input-type-A",
                            "compute-input-type-B"})
        setOption(args, name, rocisa::DataType::Float);
    setOption(args,
              "problem-size",
              std::vector<std::vector<size_t>>{
                  {96, 80, 1, 72}, {16, 24, 1, 8}, {200, 136, 2, 120}, {40, 40, 1, 40}});
    for(auto const* name : {"init-a", "init-b", "init-c"})
        setOption(args, name, GetParam());
    setOption(args, "verify-upload-skip", true);

    TensileLite::Client::ClientProblemFactory factory(args);
    TensileLite::Client::DataInitialization   dataInit(args, factory);
    ASSERT_EQ(factory.problems().size(), 4u);

    for(size_t k = 0; k < factory.problems().size(); k++)
    {
        auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[k]);
        // The client prepares the reference (CPU) inputs before the GPU ones.
        auto cpu = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
            dataInit.prepareCPUInputs(&problem));
        for(char const* call : {"problem", "solution reset"})
        {
            std::shared_ptr<TensileLite::ContractionInputs> gpu;
            ASSERT_NO_THROW(gpu = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
                                dataInit.prepareGPUInputs(&problem)))
                << call << " of problem " << k;
            ASSERT_TRUE(cpu && gpu);

            std::pair<void const*, void const*> const inputs[]
                = {{cpu->a, gpu->a}, {cpu->b, gpu->b}, {cpu->c, gpu->c}};
            for(size_t i = 0; i < std::size(inputs); i++)
            {
                auto const&          desc  = problem.tensors()[i];
                size_t               bytes = desc.totalAllocatedBytes();
                std::vector<uint8_t> fromGpu(bytes);
                ASSERT_EQ(hipMemcpy(fromGpu.data(), inputs[i].second, bytes, hipMemcpyDeviceToHost),
                          hipSuccess);
                EXPECT_EQ(std::memcmp(fromGpu.data(), inputs[i].first, bytes), 0)
                    << "tensor " << desc.getName() << " after the " << call << " of problem " << k;
                if(GetParam() == InitMode::SerialDim0)
                {
                    // Packed tensors: every element of the extent is written.
                    std::vector<float> expected(desc.totalAllocatedElements());
                    DataInitialization::initArraySerialDim<float>(expected.data(), 0, desc);
                    EXPECT_EQ(std::memcmp(expected.data(), inputs[i].first, bytes), 0)
                        << "CPU tensor " << desc.getName() << " of problem " << k;
                    EXPECT_EQ(std::memcmp(expected.data(), fromGpu.data(), bytes), 0)
                        << "GPU tensor " << desc.getName() << " after the " << call
                        << " of problem " << k;
                }
            }
        }
    }

    // With problem-dependent data (SerialDim0) every reset takes the slow path, whose uploads
    // are skipped and verified; Random takes the fast path, which uploads nothing.
    testing::internal::CaptureStdout();
    dataInit.finalizeReport();
    std::string const report = testing::internal::GetCapturedStdout();
    if(GetParam() == InitMode::SerialDim0)
        EXPECT_EQ(report.find("Verified 0 "), std::string::npos) << report;
    EXPECT_NE(report.find("skipped GPU input uploads against the host data"), std::string::npos)
        << report;
}

INSTANTIATE_TEST_SUITE_P(InitModes,
                         DataInitializationCopyExtentTest,
                         ::testing::Values(TensileLite::Client::InitMode::Random,
                                           TensileLite::Client::InitMode::SerialDim0),
                         [](::testing::TestParamInfo<TensileLite::Client::InitMode> const& info) {
                             return TensileLite::Client::ToString(info.param);
                         });

// =============================================================================
//   Section 3c - batched-pointer arrays follow the bounds-check padding
//
//   prepareGPUInputs uploads, per tensor, an array with the start pointer of each batch
//   (inputs->batchA..D), and skips the upload when the array was built from the same start
//   pointer and batch geometry. The start pointer includes the bounds-check padding, which
//   depends on the problem and, with GuardPageAll, flips between the two runs of one solution
//   (GuardPageFront: no padding, GuardPageBack: the tensor ends at the guard page) without a new
//   problem, input epoch or buffer. Each problem is run like the client runs two solutions
//   (GuardPageAll: Front, Back, Front, Back). After every call the arrays must hold the pointers
//   of that call's tensors; the debug mode (verify-upload-skip) reads back every skipped array
//   and throws if it is stale. NaN mode keeps its padding for the whole problem, so its later
//   runs skip the upload. Disable and GuardPageFront have no padding, so the start pointer stays
//   the same across problems and only the batch geometry tells them apart: the second problem has
//   other batch strides, the last one only another batch count. Disable also reuses the cached
//   inputs from the first problem on, which must still refresh the arrays.
// =============================================================================
class DataInitializationBatchedPointersTest
    : public ::testing::TestWithParam<TensileLite::Client::BoundsCheckMode>
{
};

TEST_P(DataInitializationBatchedPointersTest, FollowBoundsCheckRunsAndProblems)
{
    using TensileLite::Client::BoundsCheckMode;

    SKIP_IF_NO_DEVICE();

    auto args = makeMinimalClientArgs(/*mxScaleFormat=*/0);
    for(auto const* name : {"type",
                            "a-type",
                            "b-type",
                            "c-type",
                            "d-type",
                            "compute-input-type-A",
                            "compute-input-type-B"})
        setOption(args, name, rocisa::DataType::Float);
    // Sizes (i, j, batch, l): the second problem has other batch strides and paddings, the last
    // one the third's strides with more batches.
    setOption(args,
              "problem-size",
              std::vector<std::vector<size_t>>{
                  {64, 48, 3, 40}, {32, 24, 5, 16}, {64, 48, 3, 40}, {64, 48, 5, 40}});
    setOption(args, "bounds-check", GetParam());
    setOption(args, "verify-upload-skip", true);

    TensileLite::Client::ClientProblemFactory factory(args);
    TensileLite::Client::DataInitialization   dataInit(args, factory);
    ASSERT_EQ(factory.problems().size(), 4u);

    TensileLite::Client::TimingEvents const noEvents({}, 0, 0);
    for(size_t k = 0; k < factory.problems().size(); k++)
    {
        auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[k]);
        ASSERT_EQ(problem.batchIndices().size(), 1u);
        auto const   batchIndex = problem.batchIndices()[0];
        size_t const batchCount = problem.batchSize(0);
        dataInit.prepareCPUInputs(&problem);

        void const* frontA = nullptr;
        for(size_t run = 0; run < 4; run++)
        {
            bool const back = GetParam() == BoundsCheckMode::GuardPageAll && run % 2 == 1;
            std::shared_ptr<TensileLite::ContractionInputs> gpu;
            ASSERT_NO_THROW(gpu = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
                                dataInit.prepareGPUInputs(&problem)))
                << "run " << run << " of problem " << k;
            ASSERT_TRUE(gpu);
            if(!back)
                frontA = frontA ? frontA : gpu->a;
            // GuardPageAll's two runs use different start pointers, the same in both solutions.
            EXPECT_EQ(gpu->a == frontA, !back) << "run " << run << " of problem " << k;

            struct
            {
                void const*        start;
                void const* const* batch;
                size_t             index;
            } const tensors[] = {{gpu->a, gpu->batchA, batchIndex.a},
                                 {gpu->b, gpu->batchB, batchIndex.b},
                                 {gpu->c, gpu->batchC, batchIndex.c},
                                 {gpu->d, gpu->batchD, batchIndex.d}};
            for(size_t i = 0; i < std::size(tensors); i++)
            {
                auto const&        desc = problem.tensors()[i];
                std::vector<void*> onGpu(batchCount);
                ASSERT_EQ(hipMemcpy(onGpu.data(),
                                    tensors[i].batch,
                                    batchCount * sizeof(void*),
                                    hipMemcpyDeviceToHost),
                          hipSuccess);
                for(size_t b = 0; b < batchCount; b++)
                {
                    auto const* expected = static_cast<uint8_t const*>(tensors[i].start)
                                           + b * desc.strides()[tensors[i].index] * sizeof(float);
                    EXPECT_EQ(onGpu[b], expected) << "tensor " << desc.getName() << " batch " << b
                                                  << ", run " << run << " of problem " << k;
                }
            }

            // End of a run, then of a solution after its second run.
            dataInit.validateWarmups({0}, noEvents, noEvents);
            if(run % 2 == 1)
                dataInit.postSolution();
        }
    }

    testing::internal::CaptureStdout();
    dataInit.finalizeReport();
    std::string const report = testing::internal::GetCapturedStdout();
    if(GetParam() != BoundsCheckMode::GuardPageAll)
        EXPECT_EQ(report.find("Verified 0 skipped GPU batched-pointer uploads"), std::string::npos)
            << report;
    EXPECT_NE(report.find("skipped GPU batched-pointer uploads"), std::string::npos) << report;
}

INSTANTIATE_TEST_SUITE_P(
    BoundsCheckModes,
    DataInitializationBatchedPointersTest,
    ::testing::Values(TensileLite::Client::BoundsCheckMode::Disable,
                      TensileLite::Client::BoundsCheckMode::NaN,
                      TensileLite::Client::BoundsCheckMode::GuardPageFront,
                      TensileLite::Client::BoundsCheckMode::GuardPageAll),
    [](::testing::TestParamInfo<TensileLite::Client::BoundsCheckMode> const& info) {
        switch(info.param)
        {
        case TensileLite::Client::BoundsCheckMode::Disable:
            return "Disable";
        case TensileLite::Client::BoundsCheckMode::NaN:
            return "NaN";
        case TensileLite::Client::BoundsCheckMode::GuardPageFront:
            return "GuardPageFront";
        default:
            return "GuardPageAll";
        }
    });

// The unused destination tail distinguishes extent-limited copies from whole-buffer copies.
// Sparse inputs exercise compressed data/metadata, and both rotating modes use the same uploads.
struct CopyBoundaryParam
{
    TensileLite::Client::BoundsCheckMode bounds;
    int                                  sparse;
    int                                  rotatingMode; // -1 disables rotation
};
class DataInitializationCopyBoundaryTest : public ::testing::TestWithParam<CopyBoundaryParam>
{
};

TEST_P(DataInitializationCopyBoundaryTest, LeavesUnusedCurrentBufferTailsUntouched)
{
    SKIP_IF_NO_DEVICE();
    auto args = makeFloatUploadArgs();
    setOption(args, "bounds-check", GetParam().bounds);
    setOption(args, "sparse", GetParam().sparse);
    if(GetParam().sparse)
        for(auto const* name : {"a-type", "b-type", "compute-input-type-A", "compute-input-type-B"})
            setOption(args, name, rocisa::DataType::Half);

    if(GetParam().rotatingMode >= 0)
    {
        setOption(args, "rotating-buffer-size", 2);
        setOption(args, "rotating-buffer-mode", GetParam().rotatingMode);
    }
    TensileLite::Client::ClientProblemFactory factory(args);
    UploadCacheProbe                          init(args, factory);
    auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    using Tensor        = ContractionProblemGemm::TENSOR;
    std::vector<size_t> tensors{Tensor::A, Tensor::B, Tensor::C};
    if(GetParam().sparse)
    {
        tensors.push_back(Tensor::COMPRESSED);
        tensors.push_back(Tensor::METADATA);
    }
    constexpr uint8_t sentinel = 0xa5;
    for(auto i : tensors)
    {
        auto const& desc  = problem.tensors()[i];
        auto&       p     = init.pristine(i, desc);
        size_t      bytes = TensileLite::multiplyElementSize(p.maxElements, desc.elementBytes());
        std::memset(p.cpuInput.current.get(), sentinel, bytes);
        ASSERT_EQ(hipMemset(p.gpuInput.current.get(), sentinel, bytes), hipSuccess);
    }
    init.prepareCPUInputs(problem);
    auto gpuInputs = init.prepareGPUInputs(problem);
    if(GetParam().rotatingMode >= 0)
    {
        auto rotated = init.prepareRotatingGPUOutput(3, &problem, gpuInputs, nullptr);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        size_t const expected
            = GetParam().rotatingMode == 1 ? std::min(size_t{3}, init.rotatingPoolCount()) : 3;
        ASSERT_GE(expected, 2u);
        ASSERT_EQ(rotated.size(), expected);
        for(size_t r = 1; r < rotated.size(); ++r)
        {
            auto const* inputs
                = dynamic_cast<TensileLite::ContractionInputs const*>(rotated[r].get());
            ASSERT_NE(inputs, nullptr);
            void const* sources[] = {inputs->a, inputs->b, inputs->c};
            for(size_t i = 0; i < std::size(sources); ++i)
            {
                auto const& desc = problem.tensors()[i];
                auto&       p    = init.pristine(i, desc);
                EXPECT_NE(sources[i], p.gpuInput.current.get());
                std::vector<uint8_t> bytes(desc.totalAllocatedBytes());
                ASSERT_EQ(hipMemcpy(bytes.data(), sources[i], bytes.size(), hipMemcpyDeviceToHost),
                          hipSuccess);
                EXPECT_EQ(std::memcmp(bytes.data(), p.cpuInput.valid.get(), bytes.size()), 0)
                    << "rotating copy " << r << " tensor " << desc.getName();
            }
        }
    }
    for(auto i : tensors)
    {
        SCOPED_TRACE(problem.tensors()[i].getName());
        auto const& desc   = problem.tensors()[i];
        auto&       p      = init.pristine(i, desc);
        size_t      bytes  = TensileLite::multiplyElementSize(p.maxElements, desc.elementBytes());
        size_t      extent = desc.totalAllocatedBytes();
        ASSERT_LT(extent, bytes);
        auto const* cpu = static_cast<uint8_t const*>(p.cpuInput.current.get());
        EXPECT_EQ(std::memcmp(cpu, p.cpuInput.valid.get(), extent), 0);
        EXPECT_TRUE(
            std::all_of(cpu + extent, cpu + bytes, [](uint8_t v) { return v == sentinel; }));
        std::vector<uint8_t> gpu(bytes);
        ASSERT_EQ(hipMemcpy(gpu.data(), p.gpuInput.current.get(), bytes, hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_EQ(std::memcmp(gpu.data(), p.cpuInput.valid.get(), extent), 0);
        EXPECT_TRUE(
            std::all_of(gpu.begin() + extent, gpu.end(), [](uint8_t v) { return v == sentinel; }));
    }
}

INSTANTIATE_TEST_SUITE_P(
    Layouts,
    DataInitializationCopyBoundaryTest,
    ::testing::Values(
        CopyBoundaryParam{TensileLite::Client::BoundsCheckMode::Disable, 0, -1},
        CopyBoundaryParam{TensileLite::Client::BoundsCheckMode::GuardPageFront, 0, -1},
        CopyBoundaryParam{TensileLite::Client::BoundsCheckMode::Disable, 1, -1},
        CopyBoundaryParam{TensileLite::Client::BoundsCheckMode::GuardPageFront, 1, -1},
        CopyBoundaryParam{TensileLite::Client::BoundsCheckMode::Disable, 2, -1},
        CopyBoundaryParam{TensileLite::Client::BoundsCheckMode::GuardPageFront, 2, -1},
        CopyBoundaryParam{TensileLite::Client::BoundsCheckMode::Disable, 0, 0},
        CopyBoundaryParam{TensileLite::Client::BoundsCheckMode::Disable, 0, 1}),
    [](::testing::TestParamInfo<CopyBoundaryParam> const& info) {
        return std::string(info.param.bounds == TensileLite::Client::BoundsCheckMode::Disable
                               ? "Disable"
                               : "GuardFront")
               + "Sparse" + std::to_string(info.param.sparse)
               + (info.param.rotatingMode < 0
                      ? "NoRotation"
                      : "Rotating" + std::to_string(info.param.rotatingMode));
    });

TEST(DataInitializationRotatingTest, EmptyModeOnePoolsKeepOnlyOriginalInputs)
{
    SKIP_IF_NO_DEVICE();
    auto args = makeFloatUploadArgs();
    setOption(args, "rotating-buffer-size", 2);
    setOption(args, "rotating-buffer-mode", 1);
    TensileLite::Client::ClientProblemFactory factory(args);
    UploadCacheProbe                          init(args, factory);
    auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    init.prepareCPUInputs(problem);
    auto inputs = init.prepareGPUInputs(problem);
    // Normal allocation creates at least one pool. Exercise the defensive empty-pool
    // path while the initializer retains the original GPU storage.
    init.emptyRotatingPools();
    ASSERT_EQ(init.rotatingPoolCount(), 0u);
    auto rotated = init.prepareRotatingGPUOutput(3, &problem, inputs, nullptr);
    ASSERT_EQ(rotated.size(), 1u);
    EXPECT_EQ(rotated.front(), inputs);
}

class DataInitializationUploadVerificationTest : public ::testing::TestWithParam<bool>
{
};

TEST_P(DataInitializationUploadVerificationTest, RejectsCorruptionAndRepairsAfterInvalidation)
{
    SKIP_IF_NO_DEVICE();
    auto                                      args = makeFloatUploadArgs();
    TensileLite::Client::ClientProblemFactory factory(args);
    UploadCacheProbe                          init(args, factory);
    auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    init.prepareCPUInputs(problem);
    init.prepareGPUInputs(problem);
    // Establish a successful verified cache hit before corrupting its contents.
    ASSERT_NO_THROW(init.prepareGPUInputs(problem));
    auto&      p     = init.pristine(ContractionProblemGemm::TENSOR::A, problem.a());
    auto const epoch = init.inputEpoch();
    if(GetParam())
    {
        void* corrupt = nullptr;
        ASSERT_EQ(
            hipMemcpy(p.gpuInput.batch.get(), &corrupt, sizeof(corrupt), hipMemcpyHostToDevice),
            hipSuccess);
    }
    else
    {
        uint8_t corrupt = *static_cast<uint8_t*>(p.cpuInput.valid.get()) ^ 0xff;
        ASSERT_EQ(
            hipMemcpy(p.gpuInput.valid.get(), &corrupt, sizeof(corrupt), hipMemcpyHostToDevice),
            hipSuccess);
    }
    try
    {
        init.prepareGPUInputs(problem);
        FAIL() << "verification accepted corrupted cached contents";
    }
    catch(std::runtime_error const& error)
    {
        EXPECT_NE(std::string(error.what())
                      .find(GetParam() ? "Stale GPU batched pointers" : "Stale GPU input"),
                  std::string::npos);
    }
    EXPECT_EQ(init.inputEpoch(), epoch);
    if(GetParam())
        p.gpuBatchKey.reset();
    else
        init.invalidateInput(ContractionProblemGemm::TENSOR::A, problem.a());
    ASSERT_NO_THROW(init.prepareGPUInputs(problem)); // repair
    ASSERT_NO_THROW(init.prepareGPUInputs(problem)); // verify repaired bytes
}

INSTANTIATE_TEST_SUITE_P(Buffers,
                         DataInitializationUploadVerificationTest,
                         ::testing::Values(false, true),
                         [](::testing::TestParamInfo<bool> const& info) {
                             return info.param ? "BatchPointers" : "PristineInput";
                         });

TEST(DataInitializationCopyExtent, GroupedGemmsCopyTheWholePristineBuffer)
{
    SKIP_IF_NO_DEVICE();
    auto args = makeFloatUploadArgs();
    setOption(args, "grouped-gemm", true);
    TensileLite::Client::ClientProblemFactory factory(args);
    UploadCacheProbe                          init(args, factory);
    ASSERT_EQ(factory.problems().size(), 1u);
    auto const& problem
        = dynamic_cast<TensileLite::ContractionProblemGroupedGemm const&>(*factory.problems()[0]);
    ASSERT_EQ(problem.gemms.size(), 2u);
    init.prepareCPUInputs(problem);
    init.prepareGPUInputs(problem);
    ASSERT_NO_THROW(init.prepareGPUInputs(problem));
    for(size_t i = 0; i < 3; ++i)
    {
        auto const& desc = problem.gemms[0].tensors()[i];
        auto&       p    = init.pristine(i, desc);
        ASSERT_EQ(p.groupedGemmOffsets.size(), 2u);
        size_t bytes = TensileLite::multiplyElementSize(p.maxElements, desc.elementBytes());
        ASSERT_GT(bytes, desc.totalAllocatedBytes());
        EXPECT_EQ(std::memcmp(p.cpuInput.current.get(), p.cpuInput.valid.get(), bytes), 0);
        std::vector<uint8_t> gpu(bytes);
        ASSERT_EQ(hipMemcpy(gpu.data(), p.gpuInput.current.get(), bytes, hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_EQ(std::memcmp(gpu.data(), p.cpuInput.valid.get(), bytes), 0);
    }
}

// =============================================================================
//   Shared non-MX helpers for tensor-swizzle and fast-path tests.
//   These compile independently of HIPBLASLT_ENABLE_MXDATAGENERATOR.
// =============================================================================
namespace
{
    std::vector<uint8_t> readDevice(const void* ptr, size_t bytes)
    {
        std::vector<uint8_t> out(bytes);
        HIP_CHECK_EXC(hipMemcpy(out.data(), ptr, bytes, hipMemcpyDeviceToHost));
        return out;
    }

    // RAII guard: enables timing instrumentation for the test scope and
    // restores the previous state on destruction so tests don't leak.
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

    auto hasSlowPath() -> bool
    {
        for(auto const& rec : TensileLite::Client::g_timingBuffer)
            if(std::string(rec.category).find("gpu_input_prep_slow_path") != std::string::npos)
                return true;
        return false;
    }

    // Probe that exposes CPU source data, Synchronizer buffer, and staging-cache
    // observability for non-MX tests.
    class SwizzleFastPathProbe : public UploadCacheProbe
    {
    public:
        using UploadCacheProbe::UploadCacheProbe;

        const void* cpuSource(int tensor) const
        {
            return m_vdata[tensor].pristine.begin()->second.cpuInput.valid.get();
        }
        void* gpuSyncPtr() const
        {
            auto idx = static_cast<size_t>(ContractionProblemGemm::TENSOR::Synchronizer);
            return (idx < m_gpuPtrs.size()) ? m_gpuPtrs[idx] : nullptr;
        }
        size_t gpuSyncBytes(ContractionProblemGemm const& problem) const
        {
            return problem.tensors()[ContractionProblemGemm::TENSOR::Synchronizer]
                .totalAllocatedBytes();
        }
        // Staging-cache observability: number of cached entries.
        size_t swizzleCacheSize() const
        {
            return m_swizzleCache.size();
        }
    };

    // Creates args for a non-MX tensor-swizzle test. Does not reference MX types.
    TensileLite::Client::po::variables_map
        makeSwizzleTestArgs(std::vector<std::vector<size_t>> const& problemSizes,
                            bool                                     swizzleA = true,
                            bool                                     swizzleB = true)
    {
        auto args = makeMinimalClientArgs(0);
        setOption(args, "problem-size", problemSizes);
        setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
        setOption(args, "swizzle-tensor-a", swizzleA);
        setOption(args, "swizzle-tensor-b", swizzleB);
        for(auto const* name : {"init-a", "init-b"})
            setOption(args, name, TensileLite::Client::InitMode::RandomNarrow);
        return args;
    }
} // namespace

#if HIPBLASLT_ENABLE_MXDATAGENERATOR
namespace
{
    // Exposes the state DataInitialization keeps to reuse MX inputs across solutions.
    class MXReuseProbe : public UploadCacheProbe
    {
    public:
        using UploadCacheProbe::UploadCacheProbe;

        bool preswizzledA() const
        {
            return m_mxPreswizzledA;
        }
        TensorDescriptor const& initDescriptor(int tensor) const
        {
            return m_vdata[tensor].pristine.begin()->second.initDescriptor[0];
        }
        void useGfx950ScaleLayout()
        {
            // Exercise the host layout code on any HIP device; no gfx950 kernel is launched.
            m_mxScaleLayout = MXScaleLayout::GFX950;
        }
        void useGfx1250ScaleLayout()
        {
            // Exercise the host layout code on any HIP device; no gfx1250 kernel is launched.
            m_mxScaleLayout = MXScaleLayout::GFX1250;
        }
        std::vector<uint8_t> canonicalBytes(int tensor, TensorDescriptor const& descriptor) const
        {
            auto const& pristine = m_vdata[tensor].pristine.at(descriptor.dataType());
            auto const* bytes    = static_cast<uint8_t const*>(pristine.cpuInput.valid.get());
            return {bytes, bytes + descriptor.totalAllocatedBytes()};
        }
        void invalidateHostData(int tensor, TensorDescriptor const& descriptor)
        {
            auto& data = m_vdata[tensor];
            data.init  = TensileLite::Client::InitMode::One;
            data.pristine.at(descriptor.dataType()).initDescriptor[0] = TensorDescriptor{};
        }
        void clearSwizzledScaleCache()
        {
            m_mxSwizzledDescriptor.clear();
        }
        void initializeNonMXB(ContractionProblemGemm const& problem)
        {
            initNonMXSideWithMXGenerator(ContractionProblemGemm::TENSOR::B,
                                         ContractionProblemGemm::TENSOR::MXSB,
                                         problem.b(),
                                         problem.transB(),
                                         false);
        }
        const void* cpuSource(int tensor) const
        {
            return m_vdata[tensor].pristine.begin()->second.cpuInput.valid.get();
        }
        void* gpuSyncPtr() const
        {
            auto idx = static_cast<size_t>(ContractionProblemGemm::TENSOR::Synchronizer);
            return (idx < m_gpuPtrs.size()) ? m_gpuPtrs[idx] : nullptr;
        }
        size_t gpuSyncBytes(ContractionProblemGemm const& problem) const
        {
            return problem.tensors()[ContractionProblemGemm::TENSOR::Synchronizer]
                .totalAllocatedBytes();
        }
    };

    bool deviceIsGfx950()
    {
        hipDeviceProp_t prop{};
        EXPECT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess)
            << "Failed to get device properties";
        return std::string(prop.gcnArchName).find("gfx950") != std::string::npos;
    }

    // readDevice, TimingCapture and hasSlowPath are defined outside the MX
    // guard above so non-MX tensor-swizzle tests can use them too.

    // Rebuilds each problem's MX scale descriptors the way a gfx1250 runner builds them (K blocks
    // padded to 128 / block, the free dimension unpadded), whatever device runs the test:
    // ClientProblemFactory pads the free dimension to 32 and the K blocks to 8 on a gfx950
    // runner. Call it before constructing the DataInitialization, so the buffers follow these
    // descriptors.
    void useGfx1250ScaleDescriptors(TensileLite::Client::ClientProblemFactory const& factory)
    {
        for(auto const& problem : factory.problems())
        {
            auto& gemm = dynamic_cast<ContractionProblemGemm&>(*problem);
            if(gemm.mxBlockA())
                gemm.setMXScaleA(gemm.mxTypeA(), gemm.mxBlockA(), {}, false, gemm.mxBlockFreeA());
            if(gemm.mxBlockB())
                gemm.setMXScaleB(gemm.mxTypeB(), gemm.mxBlockB(), {}, false, gemm.mxBlockFreeB());
        }
    }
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

class DataInitializationCanonicalEpoch : public ::testing::TestWithParam<int>
{
};

TEST_P(DataInitializationCanonicalEpoch, HostRewriteAdvancesButSwizzleAndCacheReuseDoNot)
{
    SKIP_IF_NO_DEVICE();
    using Tensor = ContractionProblemGemm::TENSOR;
    auto args    = makeMXLaunchArgs({{128, 128, 1, 512}});
    setOption(args, "mx-data-generator", GetParam());
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              dataInit(args, factory);
    dataInit.useGfx950ScaleLayout();
    auto*       problem = factory.problems()[0].get();
    auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
    dataInit.preProblem(problem);
    auto const beforeProblem = dataInit.inputEpoch();
    dataInit.prepareCPUInputs(problem);
    EXPECT_GT(dataInit.inputEpoch(), beforeProblem);
    dataInit.prepareGPUInputs(problem); // allocate the GPU buffers required by the swizzle gate
    auto const epoch     = dataInit.inputEpoch();
    auto const hostA     = dataInit.canonicalBytes(Tensor::A, gemm.a());
    auto const hostScale = dataInit.canonicalBytes(Tensor::MXSA, gemm.mxsa());

    ContractionSolution first;
    setMXSolution(first, 1, 128);
    dataInit.preSolution(&first); // first swizzled upload, with canonical inputs already ready
    EXPECT_TRUE(dataInit.preswizzledA());
    EXPECT_EQ(dataInit.inputEpoch(&first), epoch);
    EXPECT_EQ(dataInit.canonicalBytes(Tensor::A, gemm.a()), hostA);
    EXPECT_EQ(dataInit.canonicalBytes(Tensor::MXSA, gemm.mxsa()), hostScale);

    ContractionSolution cached;
    setMXSolution(cached, 1, 64);
    dataInit.preSolution(&cached); // different MI-K, matching canonical and swizzled cache
    EXPECT_EQ(dataInit.inputEpoch(&cached), epoch);

    dataInit.clearSwizzledScaleCache();
    ContractionSolution rebuild;
    setMXSolution(rebuild, 1, 128);
    dataInit.preSolution(&rebuild);
    EXPECT_TRUE(dataInit.preswizzledA());
    EXPECT_EQ(dataInit.inputEpoch(&rebuild), epoch);
    EXPECT_EQ(dataInit.canonicalBytes(Tensor::A, gemm.a()), hostA);
    EXPECT_EQ(dataInit.canonicalBytes(Tensor::MXSA, gemm.mxsa()), hostScale);

    dataInit.invalidateHostData(Tensor::A, gemm.a());
    dataInit.preSolution(&cached); // actual canonical generation, with a different init mode
    EXPECT_GT(dataInit.inputEpoch(&cached), epoch);
    EXPECT_NE(dataInit.canonicalBytes(Tensor::A, gemm.a()), hostA);
}

INSTANTIATE_TEST_SUITE_P(GeneratorModes, DataInitializationCanonicalEpoch, ::testing::Values(0, 1));

TEST(DataInitializationInputEpoch, NonMXGeneratorWriterAdvancesOnlyOnDescriptorMiss)
{
    SKIP_IF_NO_DEVICE();
    using Tensor = ContractionProblemGemm::TENSOR;
    auto args    = makeMXLaunchArgs({{128, 128, 1, 512}});
    setOption(args, "mx-b-block", 0);
    setOption(args, "mx-data-generator", 1);
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              dataInit(args, factory);
    auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    dataInit.prepareCPUInputs(problem);
    auto const before = dataInit.inputEpoch();
    auto const hostB  = dataInit.canonicalBytes(Tensor::B, problem.b());
    dataInit.invalidateHostData(Tensor::B, problem.b());
    dataInit.initializeNonMXB(problem);
    EXPECT_GT(dataInit.inputEpoch(), before);
    EXPECT_NE(dataInit.canonicalBytes(Tensor::B, problem.b()), hostB);
    auto const after = dataInit.inputEpoch();
    dataInit.initializeNonMXB(problem);
    EXPECT_EQ(dataInit.inputEpoch(), after);
}

class DataInitializationMXUploadTest : public ::testing::TestWithParam<int>
{
};

TEST_P(DataInitializationMXUploadTest, CanonicalAndSwizzledTransitionsReplaceWholeScaleBuffers)
{
    SKIP_IF_NO_DEVICE();
    auto args = makeMXLaunchArgs({{128, 128, 1, 512}, {256, 256, 1, 512}});
    setOption(args, "mx-data-generator", GetParam());
    setOption(args, "verify-upload-skip", true);
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              init(args, factory);
    init.useGfx950ScaleLayout(); // host transform only; no architecture-specific kernel is launched
    auto*       problem = factory.problems()[0].get();
    auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
    using Tensor        = ContractionProblemGemm::TENSOR;
    ContractionSolution swizzle, canonical;
    setMXSolution(swizzle, 1, 128);
    setMXSolution(canonical, 0, 128);
    init.preProblem(problem);
    init.prepareCPUInputs(problem);
    init.prepareGPUInputs(problem); // prepare buffers before selecting a solution

    auto const epoch = init.inputEpoch();
    auto       run   = [&](ContractionSolution& solution) {
        for(auto tensor : {Tensor::MXSA, Tensor::MXSB})
        {
            auto const& desc = gemm.tensors()[tensor];
            auto&       p    = init.pristine(tensor, desc);
            size_t bytes = TensileLite::multiplyElementSize(p.maxElements, desc.elementBytes());
            HIP_CHECK_EXC(hipMemset(p.gpuInput.current.get(), 0xa5, bytes));
        }
        init.preSolution(&solution);
        init.prepareGPUInputs(problem);
        init.postSolution();
        std::vector<std::vector<uint8_t>> result;
        for(auto tensor : {Tensor::MXSA, Tensor::MXSB})
        {
            auto const& desc = gemm.tensors()[tensor];
            auto&       p    = init.pristine(tensor, desc);
            size_t bytes = TensileLite::multiplyElementSize(p.maxElements, desc.elementBytes());
            EXPECT_GT(bytes, desc.totalAllocatedBytes());
            std::vector<uint8_t> gpu(bytes);
            HIP_CHECK_EXC(
                hipMemcpy(gpu.data(), p.gpuInput.current.get(), bytes, hipMemcpyDeviceToHost));
            std::vector<uint8_t> pristine(bytes);
            HIP_CHECK_EXC(
                hipMemcpy(pristine.data(), p.gpuInput.valid.get(), bytes, hipMemcpyDeviceToHost));
            EXPECT_EQ(gpu, pristine); // MX copies preserve the whole currently selected layout
            if(solution.problemType.mxScaleFormat == 0)
            {
                EXPECT_EQ(std::memcmp(gpu.data(), p.cpuInput.valid.get(), bytes), 0);
                EXPECT_EQ(std::memcmp(p.cpuInput.current.get(), p.cpuInput.valid.get(), bytes), 0);
                EXPECT_EQ(p.gpuValidEpoch, epoch);
                EXPECT_EQ(p.gpuValidElements, p.maxElements);
            }
            else
                EXPECT_EQ(p.gpuValidElements, 0u);
            // The next problem's unused tail is outside this layout and may retain canonical
            // bytes after a format change. Compare only the current scale layout across runs.
            gpu.resize(desc.totalAllocatedBytes());
            result.push_back(std::move(gpu));
        }
        EXPECT_EQ(init.inputEpoch(), epoch);
        return result;
    };
    auto const swizzled = run(swizzle);
    EXPECT_EQ(run(swizzle), swizzled);
    auto const unpermuted = run(canonical);
    ASSERT_NE(unpermuted, swizzled) << "scale layouts must differ for the invalidation test";
    EXPECT_EQ(run(canonical), unpermuted); // canonical upload cache hit
    EXPECT_EQ(run(swizzle), swizzled); // canonical tag must be invalidated
    EXPECT_EQ(run(canonical), unpermuted); // swizzled bytes must be replaced
    init.postProblem();
}

INSTANTIATE_TEST_SUITE_P(GeneratorModes, DataInitializationMXUploadTest, ::testing::Values(0, 1));

// From the second problem on, preSolution re-initializes the MX inputs before
// prepareGPUInputs runs. With validation off, the non-MX tensors must still be
// initialized for the new problem.
TEST(DataInitializationMXReuse, LaterProblemsInitializeNonMXInputs)
{
    SKIP_IF_NO_DEVICE();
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
    SKIP_IF_NO_DEVICE();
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
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    auto args = makeMXLaunchArgs({{128, 128, 1, 512}});
    TensileLite::Client::ClientProblemFactory factory(args);
    useGfx1250ScaleDescriptors(factory);
    MXReuseProbe                              dataInit(args, factory);
    dataInit.useGfx1250ScaleLayout();
    auto*       problem = factory.problems()[0].get();
    ContractionSolution solution;
    setMXSolution(solution, /*mxScaleFormat=*/2, /*miK=*/128);

    TimingCapture capture(true);

    auto hasSlowPath = [] {
        for(auto const& rec : TensileLite::Client::g_timingBuffer)
            if(std::string(rec.category).find("gpu_input_prep_slow_path") != std::string::npos)
                return true;
        return false;
    };

    // First eval: must take the slow path.
    dataInit.preProblem(problem);
    dataInit.prepareCPUInputs(problem);
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath()) << "first eval should take the slow path";
    dataInit.postSolution();

    // Second eval (same problem, different solution object): must take fast path.
    ContractionSolution solution2;
    setMXSolution(solution2, /*mxScaleFormat=*/2, /*miK=*/64);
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
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    // Two problems with different geometry so their MX scales differ.
    auto args = makeMXLaunchArgs({{128, 128, 1, 512}, {256, 128, 1, 512}});
    TensileLite::Client::ClientProblemFactory factory(args);
    useGfx1250ScaleDescriptors(factory);
    MXReuseProbe                              dataInit(args, factory);
    dataInit.useGfx1250ScaleLayout();
    ContractionSolution solution;
    setMXSolution(solution, /*mxScaleFormat=*/2, /*miK=*/128);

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

    // Compute expected scales for each problem via the HostPreSwizzle reference path.
    auto computeExpected = [&](std::vector<std::vector<size_t>> const& sizes) {
        auto refArgs = makeMXLaunchArgs(sizes);
        setOption(refArgs, "mx-scale-format", 1);
        TensileLite::Client::ClientProblemFactory refFactory(refArgs);
        useGfx1250ScaleDescriptors(refFactory);
        MXReuseProbe refInit(refArgs, refFactory);
        refInit.useGfx1250ScaleLayout();
        auto*               refProblem = refFactory.problems()[0].get();
        auto const&         refGemm = dynamic_cast<ContractionProblemGemm const&>(*refProblem);
        ContractionSolution refSolution;
        setMXSolution(refSolution, /*mxScaleFormat=*/1, /*miK=*/128);
        refInit.preProblem(refProblem);
        refInit.prepareCPUInputs(refProblem);
        refInit.preSolution(&refSolution);
        auto const  refInputs = refInit.prepareGPUInputs(refProblem);
        auto const* refGI = dynamic_cast<TensileLite::ContractionInputs const*>(refInputs.get());
        auto a = readDevice(refGI->mxsa, refGemm.mxsa().totalAllocatedBytes());
        refInit.postSolution();
        refInit.postProblem();
        return a;
    };
    auto expected0 = computeExpected({{128, 128, 1, 512}});
    auto expected1 = computeExpected({{256, 128, 1, 512}});

    // Problem 0, first eval: slow path.
    dataInit.preProblem(problem0);
    dataInit.prepareCPUInputs(problem0);
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs0 = dataInit.prepareGPUInputs(problem0);
    EXPECT_TRUE(hasSlowPath()) << "first eval of problem 0 should take the slow path";
    auto scales0 = deviceMXScaleA(inputs0, gemm0);
    EXPECT_EQ(scales0, expected0) << "problem 0 scales must match expected layout";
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
    dataInit.prepareCPUInputs(problem1);
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs1 = dataInit.prepareGPUInputs(problem1);
    EXPECT_TRUE(hasSlowPath()) << "first eval of problem 1 should take the slow path";
    auto scales1 = deviceMXScaleA(inputs1, gemm1);
    EXPECT_EQ(scales1, expected1) << "problem 1 scales must match expected layout";
    dataInit.postSolution();

    // Problem 1, second eval (fast path): scales must still match the expected layout.
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs1Cached = dataInit.prepareGPUInputs(problem1);
    EXPECT_FALSE(hasSlowPath())
        << "second eval of problem 1 should take the fast path";
    auto scales1Cached = deviceMXScaleA(inputs1Cached, gemm1);
    EXPECT_EQ(scales1Cached, expected1)
        << "cache-hit scales must match expected layout";
    dataInit.postSolution();
    dataInit.postProblem();

    // The two problems must produce genuinely different scale content.
    auto minLen = std::min(expected0.size(), expected1.size());
    ASSERT_GT(minLen, 0u);
    EXPECT_NE(std::vector<uint8_t>(expected0.begin(), expected0.begin() + minLen),
              std::vector<uint8_t>(expected1.begin(), expected1.begin() + minLen))
        << "expected scales for different geometries must differ in content";
}

// When a solution changes mxScaleFormat (e.g. 2→0→2), the fast path must be
// skipped so copySwizzledToGPUBuffer can upload the correct layout. Verifies
// the actual scale bytes after each format transition and cache hit.
TEST(DataInitializationMXFastPath, Gfx1250MXFormatChangeForcesSlowPath)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    auto args = makeMXLaunchArgs({{128, 128, 1, 512}});
    TensileLite::Client::ClientProblemFactory factory(args);
    useGfx1250ScaleDescriptors(factory);
    MXReuseProbe                              dataInit(args, factory);
    dataInit.useGfx1250ScaleLayout();
    auto*       problem = factory.problems()[0].get();
    auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);

    TimingCapture capture(true);

    auto hasSlowPath = [] {
        for(auto const& rec : TensileLite::Client::g_timingBuffer)
            if(std::string(rec.category).find("gpu_input_prep_slow_path") != std::string::npos)
                return true;
        return false;
    };

    // Helper: read back MXSA and MXSB scale bytes.
    auto readScales = [&](std::shared_ptr<TensileLite::ProblemInputs> const& inputs) {
        auto const* gi = dynamic_cast<TensileLite::ContractionInputs const*>(inputs.get());
        auto a = readDevice(gi->mxsa, gemm.mxsa().totalAllocatedBytes());
        auto b = readDevice(gi->mxsb, gemm.mxsb().totalAllocatedBytes());
        return std::make_pair(std::move(a), std::move(b));
    };

    // Compute expected swizzled scales (format 2 via HostPreSwizzle reference).
    auto expectedSwizzled = [&]() {
        auto refArgs = makeMXLaunchArgs({{128, 128, 1, 512}});
        setOption(refArgs, "mx-scale-format", 1);
        TensileLite::Client::ClientProblemFactory refFactory(refArgs);
        useGfx1250ScaleDescriptors(refFactory);
        MXReuseProbe refInit(refArgs, refFactory);
        refInit.useGfx1250ScaleLayout();
        auto* refProblem = refFactory.problems()[0].get();
        auto const& refGemm = dynamic_cast<ContractionProblemGemm const&>(*refProblem);
        ContractionSolution refSol;
        setMXSolution(refSol, 1, 128);
        refInit.preProblem(refProblem);
        refInit.prepareCPUInputs(refProblem);
        refInit.preSolution(&refSol);
        auto refInputs = refInit.prepareGPUInputs(refProblem);
        auto const* refGI = dynamic_cast<TensileLite::ContractionInputs const*>(refInputs.get());
        auto a = readDevice(refGI->mxsa, refGemm.mxsa().totalAllocatedBytes());
        auto b = readDevice(refGI->mxsb, refGemm.mxsb().totalAllocatedBytes());
        refInit.postSolution();
        refInit.postProblem();
        return std::make_pair(std::move(a), std::move(b));
    }();

    ContractionSolution swizzled;
    setMXSolution(swizzled, /*mxScaleFormat=*/2, /*miK=*/128);
    ContractionSolution canonical;
    setMXSolution(canonical, /*mxScaleFormat=*/0, /*miK=*/128);

    dataInit.preProblem(problem);
    dataInit.prepareCPUInputs(problem);

    // First eval: format=2 → slow path. Verify swizzled layout.
    dataInit.preSolution(&swizzled);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs1 = dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath()) << "first eval should take the slow path";
    auto [a1, b1] = readScales(inputs1);
    EXPECT_EQ(a1, expectedSwizzled.first) << "format-2 A scales must match swizzled layout";
    EXPECT_EQ(b1, expectedSwizzled.second) << "format-2 B scales must match swizzled layout";
    dataInit.postSolution();

    // Second eval: same format=2 → fast path. Scales unchanged.
    dataInit.preSolution(&swizzled);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs2 = dataInit.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath()) << "same format should take the fast path";
    auto [a2, b2] = readScales(inputs2);
    EXPECT_EQ(a2, expectedSwizzled.first) << "cache-hit A must match swizzled layout";
    EXPECT_EQ(b2, expectedSwizzled.second) << "cache-hit B must match swizzled layout";
    dataInit.postSolution();

    // Third eval: format=0 → slow path. Canonical layout (host scales as-is).
    dataInit.preSolution(&canonical);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs3 = dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath()) << "format change (2->0) should force the slow path";
    auto [a3, b3] = readScales(inputs3);
    // Canonical scales must differ from swizzled layout.
    auto canonicalA = dataInit.canonicalBytes(ContractionProblemGemm::TENSOR::MXSA, gemm.mxsa());
    auto canonicalB = dataInit.canonicalBytes(ContractionProblemGemm::TENSOR::MXSB, gemm.mxsb());
    EXPECT_EQ(a3, canonicalA) << "format-0 A must match canonical host scales";
    EXPECT_EQ(b3, canonicalB) << "format-0 B must match canonical host scales";
    dataInit.postSolution();

    // Fourth eval: format=2 again → slow path. Swizzled layout restored.
    dataInit.preSolution(&swizzled);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs4 = dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath()) << "format change (0->2) should force the slow path";
    auto [a4, b4] = readScales(inputs4);
    EXPECT_EQ(a4, expectedSwizzled.first) << "restored format-2 A must match swizzled layout";
    EXPECT_EQ(b4, expectedSwizzled.second) << "restored format-2 B must match swizzled layout";
    dataInit.postSolution();

    // Fifth eval: same format=2 → fast path. Cache hit preserves swizzled bytes.
    dataInit.preSolution(&swizzled);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs5 = dataInit.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath()) << "stable format should take the fast path";
    auto [a5, b5] = readScales(inputs5);
    EXPECT_EQ(a5, expectedSwizzled.first) << "final cache-hit A must match swizzled layout";
    EXPECT_EQ(b5, expectedSwizzled.second) << "final cache-hit B must match swizzled layout";
    dataInit.postSolution();

    dataInit.postProblem();
}

// gfx950 MX must always take the slow path because its preswizzle depends
// on the solution's matrix-instruction shape.
TEST(DataInitializationMXFastPath, Gfx950MXStaysOnSlowPath)
{
    // deviceIsGfx950() queries device 0, so the CPU-only lane needs the device check first.
    SKIP_IF_NO_DEVICE();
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

// Production gfx1250 MX cache path: client --mx-scale-format=0 (the default,
// which makes prepareGPUInputs() swizzle scales on the fly via
// InMemorySwizzle), solution format 2.  Exercises the full slow-path → cache-
// hit sequence with nonuniform scales and a K that crosses a 128-element
// boundary.  Verifies the uploaded A and B scales match the expected gfx1250
// layout, not just each other.  Runs on any HIP device (uses
// useGfx1250ScaleDescriptors + useGfx1250ScaleLayout, no gfx1250 kernel).
TEST(DataInitializationMXFastPath, Gfx1250InMemorySwizzleCacheHitMatchesExpected)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    // K=161 crosses a 128-element MX block boundary (ceil(161/32)=6 K blocks,
    // grouped into ceil(6, 128/32)=2 groups of 4, the second group partial).
    auto args = makeMXLaunchArgs({{64, 48, 1, 161}});
    setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
    setOption(args, "mx-scale-format", 0);
    TensileLite::Client::ClientProblemFactory factory(args);
    useGfx1250ScaleDescriptors(factory);
    MXReuseProbe dataInit(args, factory);
    dataInit.useGfx1250ScaleLayout();
    auto*       problem = factory.problems()[0].get();
    auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);

    TimingCapture capture(true);

    auto hasSlowPath = [] {
        for(auto const& rec : TensileLite::Client::g_timingBuffer)
            if(std::string(rec.category).find("gpu_input_prep_slow_path") != std::string::npos)
                return true;
        return false;
    };

    // Compute the expected gfx1250 scale bytes from the host staging path
    // (client format 1, kernel format 1 → HostPreSwizzle): these are the
    // reference bytes the InMemorySwizzle path must match.
    auto expectedScales = [&]() {
        auto refArgs = makeMXLaunchArgs({{64, 48, 1, 161}});
        setOption(refArgs, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
        setOption(refArgs, "mx-scale-format", 1);
        TensileLite::Client::ClientProblemFactory refFactory(refArgs);
        useGfx1250ScaleDescriptors(refFactory);
        MXReuseProbe refInit(refArgs, refFactory);
        refInit.useGfx1250ScaleLayout();
        auto*               refProblem = refFactory.problems()[0].get();
        auto const&         refGemm = dynamic_cast<ContractionProblemGemm const&>(*refProblem);
        ContractionSolution refSolution;
        setMXSolution(refSolution, /*mxScaleFormat=*/1, /*miK=*/128);
        refInit.preProblem(refProblem);
        refInit.prepareCPUInputs(refProblem);
        refInit.preSolution(&refSolution);
        auto const  refInputs = refInit.prepareGPUInputs(refProblem);
        auto const* refGI
            = dynamic_cast<TensileLite::ContractionInputs const*>(refInputs.get());
        auto a = readDevice(refGI->mxsa, refGemm.mxsa().totalAllocatedBytes());
        auto b = readDevice(refGI->mxsb, refGemm.mxsb().totalAllocatedBytes());
        refInit.postSolution();
        refInit.postProblem();
        return std::make_pair(std::move(a), std::move(b));
    }();

    // Prepare GPU inputs before selecting a solution, as main.cpp does.
    dataInit.preProblem(problem);
    dataInit.prepareCPUInputs(problem);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath()) << "pre-solution prepareGPUInputs should take the slow path";

    // First format-2 (InMemorySwizzle) solution → slow path (format changed from -1).
    ContractionSolution solution1;
    setMXSolution(solution1, /*mxScaleFormat=*/2, /*miK=*/128);
    dataInit.preSolution(&solution1);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs1 = dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath()) << "first format-2 eval should take the slow path";
    auto const* gi1 = dynamic_cast<TensileLite::ContractionInputs const*>(inputs1.get());
    auto scalesA1 = readDevice(gi1->mxsa, gemm.mxsa().totalAllocatedBytes());
    auto scalesB1 = readDevice(gi1->mxsb, gemm.mxsb().totalAllocatedBytes());
    EXPECT_EQ(scalesA1, expectedScales.first) << "slow-path A scales must match expected layout";
    EXPECT_EQ(scalesB1, expectedScales.second) << "slow-path B scales must match expected layout";
    dataInit.postSolution();

    // Second format-2 solution, same problem → cache hit.
    ContractionSolution solution2;
    setMXSolution(solution2, /*mxScaleFormat=*/2, /*miK=*/64);
    dataInit.preSolution(&solution2);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs2 = dataInit.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath()) << "second format-2 eval should take the fast path";
    auto const* gi2 = dynamic_cast<TensileLite::ContractionInputs const*>(inputs2.get());
    auto scalesA2 = readDevice(gi2->mxsa, gemm.mxsa().totalAllocatedBytes());
    auto scalesB2 = readDevice(gi2->mxsb, gemm.mxsb().totalAllocatedBytes());
    EXPECT_EQ(scalesA2, expectedScales.first) << "cache-hit A scales must match expected layout";
    EXPECT_EQ(scalesB2, expectedScales.second) << "cache-hit B scales must match expected layout";
    dataInit.postSolution();

    dataInit.postProblem();
}

// With output validation on, dirtying D before a cache hit must be restored
// by resetOutput while input scales remain unchanged.  This covers the non-
// rotation validated cache-hit path.
TEST(DataInitializationMXFastPath, ValidatedCacheHitRestoresD)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    auto args = makeMXLaunchArgs({{64, 48, 1, 128}});
    setOption(args, "num-elements-to-validate", -1);
    TensileLite::Client::ClientProblemFactory factory(args);
    useGfx1250ScaleDescriptors(factory);
    MXReuseProbe dataInit(args, factory);
    dataInit.useGfx1250ScaleLayout();
    auto*       problem = factory.problems()[0].get();
    auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);

    TimingCapture capture(true);

    auto hasSlowPath = [] {
        for(auto const& rec : TensileLite::Client::g_timingBuffer)
            if(std::string(rec.category).find("gpu_input_prep_slow_path") != std::string::npos)
                return true;
        return false;
    };

    // First eval: slow path.
    ContractionSolution solution;
    setMXSolution(solution, /*mxScaleFormat=*/2, /*miK=*/128);
    dataInit.preProblem(problem);
    dataInit.prepareCPUInputs(problem);
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs0 = dataInit.prepareGPUInputs(problem);
    ASSERT_TRUE(hasSlowPath());
    auto const* gi0 = dynamic_cast<TensileLite::ContractionInputs const*>(inputs0.get());

    // Read D's initial bytes and scale A after the slow path.
    size_t dBytes = gemm.d().totalAllocatedBytes();
    auto   dInitial = readDevice(gi0->d, dBytes);
    auto   scalesInitial = deviceMXScaleA(inputs0, gemm);
    dataInit.postSolution();

    // Dirty D with a sentinel (simulating a kernel writing output).
    std::vector<uint8_t> junk(dBytes, 0xCD);
    HIP_CHECK_EXC(hipMemcpy(const_cast<void*>(gi0->d), junk.data(), dBytes, hipMemcpyHostToDevice));

    // Second eval: cache hit with validation on → resetOutput should restore D.
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs1 = dataInit.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath()) << "second eval should take the fast path";
    auto const* gi1 = dynamic_cast<TensileLite::ContractionInputs const*>(inputs1.get());

    auto dRestored = readDevice(gi1->d, dBytes);
    EXPECT_EQ(dRestored, dInitial)
        << "validated cache hit must restore D to its initial bytes";

    auto scalesAfter = deviceMXScaleA(inputs1, gemm);
    EXPECT_EQ(scalesAfter, scalesInitial)
        << "input scales must remain unchanged after a validated cache hit";
    dataInit.postSolution();

    dataInit.postProblem();
}


// With output validation and --check-synchronizer both off, the Synchronizer
// buffer must still be zeroed before a kernel that may use it.  Dirtying it
// before a cache hit exercises the fast path's conditional memset.
TEST(DataInitializationMXFastPath, SynchronizerResetOnCacheHit)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    auto args = makeMXLaunchArgs({{128, 128, 1, 512}});
    setOption(args, "num-elements-to-validate", 0);
    setOption(args, "check-synchronizer", false);
    TensileLite::Client::ClientProblemFactory factory(args);
    useGfx1250ScaleDescriptors(factory);
    MXReuseProbe dataInit(args, factory);
    dataInit.useGfx1250ScaleLayout();
    auto*       problem = factory.problems()[0].get();
    auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);

    TimingCapture capture(true);

    auto hasSlowPath = [] {
        for(auto const& rec : TensileLite::Client::g_timingBuffer)
            if(std::string(rec.category).find("gpu_input_prep_slow_path") != std::string::npos)
                return true;
        return false;
    };

    // First eval: slow path populates everything.
    // Use globalAccumulation=3 (MBSK) to make solutionMayUseSynchronizer() return true.
    ContractionSolution syncUser;
    setMXSolution(syncUser, /*mxScaleFormat=*/2, /*miK=*/128);
    syncUser.sizeMapping.globalAccumulation = 3;
    dataInit.preProblem(problem);
    dataInit.preSolution(&syncUser);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    ASSERT_TRUE(hasSlowPath());
    dataInit.postSolution();

    size_t syncBytes = dataInit.gpuSyncBytes(gemm);
    void*  syncPtr   = dataInit.gpuSyncPtr();
    if(syncBytes == 0 || syncPtr == nullptr)
        GTEST_SKIP() << "No Synchronizer buffer allocated for this problem";

    // Dirty the Synchronizer.
    std::vector<uint8_t> sentinel(syncBytes, 0xAB);
    HIP_CHECK_EXC(hipMemcpy(syncPtr, sentinel.data(), syncBytes, hipMemcpyHostToDevice));

    // Cache hit with a Synchronizer-using solution: must clear the buffer.
    dataInit.preSolution(&syncUser);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath()) << "second eval should take the fast path";
    auto afterStreamK = readDevice(syncPtr, syncBytes);
    EXPECT_EQ(afterStreamK, std::vector<uint8_t>(syncBytes, 0))
        << "Synchronizer-using solution must zero the buffer on a cache hit";
    dataInit.postSolution();

    // Dirty again.
    HIP_CHECK_EXC(hipMemcpy(syncPtr, sentinel.data(), syncBytes, hipMemcpyHostToDevice));

    // Cache hit with a plain solution: must leave the buffer untouched.
    ContractionSolution plain;
    setMXSolution(plain, /*mxScaleFormat=*/2, /*miK=*/128);
    dataInit.preSolution(&plain);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath()) << "plain eval should also take the fast path";
    auto afterPlain = readDevice(syncPtr, syncBytes);
    EXPECT_EQ(afterPlain, sentinel)
        << "plain solution must leave the Synchronizer untouched on a cache hit";
    dataInit.postSolution();

    dataInit.postProblem();
}

// -----------------------------------------------------------------------------
// gfx950 2D A scale (A=[32,32]): the canonical scale is the dense layout
// S[batch][ceil(M/32)][Kbp]. The GPU copy has the same size (no pre-swizzle
// padding) with the K blocks of every 8-byte group interleaved by MFMA K step.
// The client derives the scale padding from the device architecture, so these
// tests run on gfx950 only.
// -----------------------------------------------------------------------------
namespace
{
    struct MXScaleABytes
    {
        TensorDescriptor     desc;
        std::vector<uint8_t> cpu;
        std::vector<uint8_t> gpu;
        TensorDescriptor     dataDesc;
        std::vector<uint8_t> data;
    };
} // namespace

// Plain K-block order to the interleaved order, with the byte order of one
// 8-byte group written out literally: [S0,S4,S1,S5,S2,S6,S3,S7].
static std::vector<uint8_t> swizzled2DReference(std::vector<uint8_t> const& plain)
{
    static constexpr size_t source[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    std::vector<uint8_t>    out(plain.size());
    for(size_t i = 0; i < plain.size(); ++i)
        out[i] = plain[i / 8 * 8 + source[i % 8]];
    return out;
}

// Runs the client's MX initialization for one TN problem (K-contiguous A).
static MXScaleABytes initMXScaleA(size_t M,
                                  size_t N,
                                  size_t K,
                                  size_t batch,
                                  int    freeBlockA,
                                  int    mxDataGenerator,
                                  int    mxScaleFormat = 1)
{
    TensileLite::Client::po::variables_map args = makeMXLaunchArgs({{M, N, batch, K}});
    setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
    setOption(args, "mx-a-free-block", freeBlockA);
    setOption(args, "mx-data-generator", mxDataGenerator);
    setOption(args, "mx-scale-format", mxScaleFormat);
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              init(args, factory);
    ContractionSolution                       solution;
    setMXSolution(solution, mxScaleFormat, /*miK=*/128);
    TensileLite::ContractionProblem* problem = factory.problems()[0].get();
    auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);

    init.preProblem(problem);
    init.preSolution(&solution);
    std::shared_ptr<TensileLite::ProblemInputs> const inputs = init.prepareGPUInputs(problem);
    MXScaleABytes result{gemm.mxsa(),
                         init.canonicalBytes(ContractionProblemGemm::TENSOR::MXSA, gemm.mxsa()),
                         deviceMXScaleA(inputs, gemm),
                         gemm.a(),
                         init.canonicalBytes(ContractionProblemGemm::TENSOR::A, gemm.a())};
    init.postSolution();
    init.postProblem();
    return result;
}

class DataInitializationMX2DScaleTest
    : public ::testing::TestWithParam<std::tuple<size_t, size_t>>
{
};

// The expected bytes come from a naive loop that does not share code with the client.
TEST_P(DataInitializationMX2DScaleTest, LayoutIsTheGroupMaxOfThe1DScalesInterleaved)
{
    if(!deviceIsGfx950())
        GTEST_SKIP() << "the 2D A scale layout is selected for gfx950 only";

    auto [M, K]        = GetParam();
    const size_t N     = 64;
    const size_t batch = 2;
    const size_t rows  = TensileLite::CeilDivide(M, size_t(32));
    const size_t kBlks = TensileLite::CeilDivide(K, size_t(32));
    const size_t kbp   = TensileLite::RoundUpToMultiple(kBlks, size_t(8));

    MXScaleABytes const flat = initMXScaleA(M, N, K, batch, /*freeBlockA=*/1, /*gen=*/-1);
    MXScaleABytes       tile;
    ASSERT_NO_THROW(tile = initMXScaleA(M, N, K, batch, /*freeBlockA=*/32, /*gen=*/-1));

    ASSERT_EQ(tile.desc.sizes()[0], kbp);
    ASSERT_EQ(tile.desc.sizes()[1], rows);
    ASSERT_EQ(tile.desc.sizes()[2], batch);
    ASSERT_EQ(tile.desc.strides()[1], kbp);
    ASSERT_EQ(tile.desc.strides()[2], rows * kbp);
    ASSERT_EQ(tile.desc.totalAllocatedElements(), rows * kbp * batch);
    ASSERT_EQ(tile.cpu.size(), rows * kbp * batch);
    ASSERT_EQ(tile.gpu.size(), rows * kbp * batch);

    // The 1D scale pads its free dimension; those rows must be zero so they can
    // never contribute to a group maximum.
    const size_t flatRows = flat.desc.sizes()[1];
    for(size_t b = 0; b < batch; ++b)
        for(size_t m = M; m < flatRows; ++m)
            for(size_t kb = 0; kb < kbp; ++kb)
                ASSERT_EQ(flat.cpu[b * flat.desc.strides()[2] + m * flat.desc.strides()[1] + kb], 0)
                    << "padded 1D row m=" << m;

    std::vector<uint8_t> expected(rows * kbp * batch, 0);
    for(size_t b = 0; b < batch; ++b)
        for(size_t r = 0; r < rows; ++r)
            for(size_t kb = 0; kb < kBlks; ++kb)
            {
                // Only rows below M exist, so the last group can be shorter than 32.
                uint8_t best = 0;
                for(size_t m = r * 32; m < std::min(r * 32 + 32, M); ++m)
                    best = std::max(best, flat.cpu[b * flat.desc.strides()[2] + m * kbp + kb]);
                // Mirrors varyMXScaleFreeTiles: zero and NaN are kept.
                if(best != 0x00 && best != 0xFF)
                {
                    // Intentionally duplicates the varyMXScaleFreeTiles formula to stay independent of it.
                    const int32_t delta = static_cast<int32_t>((r + 2 * kb) % 5) - 2;
                    best = static_cast<uint8_t>(std::clamp<int32_t>(best + delta, 1, 254));
                }
                expected[b * rows * kbp + r * kbp + kb] = best;
            }

    EXPECT_EQ(tile.cpu, expected);
    EXPECT_EQ(tile.gpu, swizzled2DReference(expected));

    // K padding bytes are zero in every row of every batch.
    for(size_t b = 0; b < batch; ++b)
        for(size_t r = 0; r < rows; ++r)
            for(size_t kb = kBlks; kb < kbp; ++kb)
            {
                EXPECT_EQ(tile.cpu[b * rows * kbp + r * kbp + kb], 0)
                    << "cpu b=" << b << " r=" << r << " kb=" << kb;
                EXPECT_EQ(tile.gpu[b * rows * kbp + r * kbp + ::mxScale32x32SwizzledKb(kb)], 0)
                    << "gpu b=" << b << " r=" << r << " kb=" << kb;
            }
}

// M that is not a multiple of 32 leaves a partial last row group. K is a multiple of 32.
INSTANTIATE_TEST_SUITE_P(Swizzled2D,
                         DataInitializationMX2DScaleTest,
                         ::testing::Combine(::testing::Values(1u, 16u, 33u, 40u, 64u, 96u, 100u,
                                                              160u, 1000u),
                                            ::testing::Values(224u, 256u, 288u, 992u)));

// mx-data-generator=0 takes the scales from init-mx-a; the 2D tensor must still
// come out in the dense canonical layout with zero K padding.
TEST(DataInitializationMX2DScale, InitArrayScalesKeepTheDenseLayoutAndZeroPadding)
{
    if(!deviceIsGfx950())
        GTEST_SKIP() << "the 2D A scale layout is selected for gfx950 only";

    const size_t M = 96, N = 64, K = 288, batch = 2;
    const size_t rows  = 3;
    const size_t kBlks = 9;
    const size_t kbp   = 16;
    MXScaleABytes tile;
    ASSERT_NO_THROW(tile = initMXScaleA(M, N, K, batch, /*freeBlockA=*/32, /*gen=*/0));

    ASSERT_EQ(tile.cpu.size(), rows * kbp * batch);
    bool anyScale = false;
    for(size_t b = 0; b < batch; ++b)
        for(size_t r = 0; r < rows; ++r)
            for(size_t kb = 0; kb < kbp; ++kb)
            {
                uint8_t const byte = tile.cpu[b * rows * kbp + r * kbp + kb];
                if(kb >= kBlks)
                    EXPECT_EQ(byte, 0) << "b=" << b << " r=" << r << " kb=" << kb;
                else
                    anyScale = anyScale || byte != 0;
            }
    EXPECT_TRUE(anyScale);
    EXPECT_EQ(tile.gpu, swizzled2DReference(tile.cpu));
}

// Without the MX scale format the 2D A scale is uploaded as is, in the canonical
// layout, even on the gfx950 scale layout.
TEST(DataInitializationMX2DScale, ScaleFormatZeroUploadsTheCanonicalLayout)
{
    if(!deviceIsGfx950())
        GTEST_SKIP() << "the 2D A scale layout is selected for gfx950 only";

    const size_t M = 96, N = 64, K = 288, batch = 2;
    MXScaleABytes tile;
    ASSERT_NO_THROW(tile = initMXScaleA(M, N, K, batch, /*freeBlockA=*/32, /*gen=*/-1,
                                        /*mxScaleFormat=*/0));

    EXPECT_EQ(tile.cpu.size(), tile.desc.totalAllocatedBytes());
    EXPECT_EQ(tile.gpu, tile.cpu);
    EXPECT_NE(swizzled2DReference(tile.cpu), tile.cpu)
        << "the interleave must differ from the canonical bytes for this test to be meaningful";
}

// The swizzled 2D scale buffer is exactly the descriptor size, with none of the
// dimk row padding, so sanitizers and bounds checks can catch overreads.
TEST(DataInitializationMX2DScale, AllocationIsExactlyTheDescriptorSize)
{
    // The sizing happens in the constructor, from the device architecture.
    if(!deviceIsGfx950())
        GTEST_SKIP() << "the 2D A scale layout is selected for gfx950 only";

    // 3 rows (96) and 5 rows (160) would pad to 4 and 8 rows with the dimk padding.
    // The partial-M sizes (1, 16, 33, 40, 100, 1000) also get exactly ceil(M/32) rows.
    for(size_t M : {96u, 160u, 1u, 16u, 33u, 40u, 100u, 1000u})
    {
        TensileLite::Client::po::variables_map args = makeMXLaunchArgs({{M, 64, 2, 288}});
        setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
        setOption(args, "mx-a-free-block", 32);
        TensileLite::Client::ClientProblemFactory factory(args);
        MXReuseProbe                              init(args, factory);
        auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);

        TensorDescriptor const& mxsa = gemm.mxsa();
        ASSERT_EQ(mxsa.totalAllocatedElements(), TensileLite::CeilDivide(M, size_t(32)) * 16 * 2);
        EXPECT_EQ(init.pristine(ContractionProblemGemm::TENSOR::MXSA, mxsa).maxElements,
                  mxsa.totalAllocatedElements())
            << "M=" << M;
    }
}

// The K-slow 2D downsample has no swizzled layout, so it fails loudly.
TEST(DataInitializationMX2DScale, KSlowOperandIsRejected)
{
    if(!deviceIsGfx950())
        GTEST_SKIP() << "the 2D A scale layout is selected for gfx950 only";

    TensileLite::Client::po::variables_map args = makeMXLaunchArgs({{96, 64, 1, 256}}); // NN: A is K-slow
    setOption(args, "mx-a-free-block", 32);
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              init(args, factory);
    ContractionSolution                       solution;
    setMXSolution(solution, /*mxScaleFormat=*/1, /*miK=*/128);
    TensileLite::ContractionProblem* problem = factory.problems()[0].get();
    init.preProblem(problem);
    init.preSolution(&solution);
    EXPECT_THROW(init.prepareGPUInputs(problem), std::runtime_error);
}

// The cached swizzled 2D scale does not depend on the solution's MFMA K: a later
// solution reuses it without uploading again, and a cleared cache rebuilds it.
TEST(DataInitializationMX2DScale, SwizzledScaleIsReusedAcrossMFMAK)
{
    if(!deviceIsGfx950())
        GTEST_SKIP() << "the 2D A scale layout is selected for gfx950 only";

    using Tensor = ContractionProblemGemm::TENSOR;
    TensileLite::Client::po::variables_map args = makeMXLaunchArgs({{96, 64, 2, 288}});
    setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
    setOption(args, "mx-a-free-block", 32);
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              init(args, factory);
    init.useGfx950ScaleLayout();
    TensileLite::ContractionProblem* problem = factory.problems()[0].get();
    auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
    TensorDescriptor const& desc = gemm.mxsa();
    size_t const bytes  = desc.totalAllocatedBytes();
    ContractionSolution first, cached, rebuild;
    setMXSolution(first, 1, 128);
    setMXSolution(cached, 1, 64);
    setMXSolution(rebuild, 1, 128);

    auto readValidScale = [&]() {
        std::vector<uint8_t> gpu(bytes);
        HIP_CHECK_EXC(hipMemcpy(gpu.data(),
                                init.pristine(Tensor::MXSA, desc).gpuInput.valid.get(),
                                bytes,
                                hipMemcpyDeviceToHost));
        return gpu;
    };

    init.preProblem(problem);
    init.preSolution(&first);
    init.prepareGPUInputs(problem);
    ASSERT_TRUE(init.preswizzledA());
    std::vector<uint8_t> const swizzled = readValidScale();
    ASSERT_EQ(swizzled, swizzled2DReference(init.canonicalBytes(Tensor::MXSA, desc)));
    DataInitialization::InputEpoch const epoch = init.inputEpoch();

    // A cache hit must not touch the device scale, so a poison pattern survives.
    HIP_CHECK_EXC(
        hipMemset(init.pristine(Tensor::MXSA, desc).gpuInput.valid.get(), 0xa5, bytes));
    init.preSolution(&cached);
    EXPECT_TRUE(init.preswizzledA());
    EXPECT_EQ(init.inputEpoch(), epoch);
    EXPECT_EQ(readValidScale(), std::vector<uint8_t>(bytes, 0xa5));

    init.clearSwizzledScaleCache();
    init.preSolution(&rebuild);
    EXPECT_TRUE(init.preswizzledA());
    EXPECT_EQ(init.inputEpoch(), epoch);
    EXPECT_EQ(readValidScale(), swizzled);
    init.postProblem();
}

// B keeps the 1D scale layout even with a free tile: padded descriptor, no
// interleave, and no mx-data-generator=0 support.
class DataInitializationMXBTileTest : public ::testing::Test
{
protected:
    static constexpr size_t m = 96, n = 48, k = 288, batch = 2;

    TensileLite::Client::po::variables_map makeArgs(int mxDataGenerator)
    {
        TensileLite::Client::po::variables_map args = makeMXLaunchArgs({{m, n, batch, k}});
        setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
        setOption(args, "mx-b-free-block", 32);
        setOption(args, "mx-a-free-block", 1);
        setOption(args, "mx-data-generator", mxDataGenerator);
        return args;
    }
};

TEST_F(DataInitializationMXBTileTest, InitArrayScalesAreRejected)
{
    if(!deviceIsGfx950())
        GTEST_SKIP() << "the scale padding is selected for gfx950 only";

    TensileLite::Client::po::variables_map args = makeArgs(0);
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              init(args, factory);
    ContractionSolution                       solution;
    setMXSolution(solution, /*mxScaleFormat=*/1, /*miK=*/128);
    TensileLite::ContractionProblem* problem = factory.problems()[0].get();
    init.preProblem(problem);
    EXPECT_THROW(
        {
            init.preSolution(&solution);
            init.prepareGPUInputs(problem);
        },
        std::runtime_error);
}

// B never takes the 2D interleave: the gfx950 pre-swizzle of a free tile is still
// rejected, as it was before the 2D A scale existed.
TEST_F(DataInitializationMXBTileTest, PreswizzleIsStillRejected)
{
    if(!deviceIsGfx950())
        GTEST_SKIP() << "the scale padding is selected for gfx950 only";

    TensileLite::Client::po::variables_map args = makeArgs(-1);
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              init(args, factory);
    ContractionSolution                       solution;
    setMXSolution(solution, /*mxScaleFormat=*/1, /*miK=*/128);
    TensileLite::ContractionProblem* problem = factory.problems()[0].get();
    init.preProblem(problem);
    init.preSolution(&solution);
    try
    {
        init.prepareGPUInputs(problem);
        FAIL() << "the pre-swizzle of a B free tile was accepted";
    }
    catch(std::runtime_error const& error)
    {
        EXPECT_NE(std::string(error.what()).find("pre-swizzle is not supported"),
                  std::string::npos);
    }
}

namespace
{
    // Exposes the CPU initialization and the pristine CPU copy of a tensor.
    class CPUInputProbe : public TensileLite::Client::DataInitialization
    {
    public:
        using DataInitialization::DataInitialization;
        using DataInitialization::initializeCPUInputs;

        TensileLite::Client::InitMode initOf(int tensor) const
        {
            return m_vdata[tensor].init;
        }

        std::vector<uint8_t> cpuBytes(int tensor, rocisa::DataType type, size_t bytes) const
        {
            auto const* data = static_cast<uint8_t const*>(
                m_vdata[tensor].pristine.at(type).cpuInput.valid.get());
            return {data, data + bytes};
        }

        // Replaces the pristine CPU copy of a tensor with one that has `slack` bytes of
        // `sentinel` past the size the client allocates, so a write past the end lands where the
        // test can see it. Returns the allocated size.
        size_t guardCPUTail(int tensor, rocisa::DataType type, size_t slack, uint8_t sentinel)
        {
            auto&        pristine = m_vdata[tensor].pristine.at(type);
            size_t const bytes    = TensileLite::multiplyElementSize(
                pristine.maxElements, DataTypeInfo::Get(type).elementSize);
            auto* guarded = static_cast<uint8_t*>(std::malloc(bytes + slack));
            std::memset(guarded, sentinel, bytes + slack);
            pristine.cpuInput.valid = std::shared_ptr<void>(guarded, [](void* p) { std::free(p); });
            return bytes;
        }
    };

    template <typename T>
    std::vector<uint8_t> asBytes(std::vector<T> const& values)
    {
        auto const* data = reinterpret_cast<uint8_t const*>(values.data());
        return {data, data + values.size() * sizeof(T)};
    }
}

// mx-data-generator=1 fills non-MX FP8 A/B through generateMXInput, which writes codes meant for
// a block scale and drops the scale. The MAF modes prescribe non-block-scaled FP8 data of their
// own, so those sides must come out exactly as initArray writes them.
TEST(DataInitializationMafNonMX, GeneratorFlagKeepsTheMafData)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    auto args = makeMinimalClientArgs(/*mxScaleFormat=*/0); // non-MX FP8 A and B
    setOption(args, "mx-data-generator", 1);
    setOption(args, "init-a", InitMode::Maf2_0);
    setOption(args, "init-b", InitMode::Maf1_0);
    ClientProblemFactory factory(args);
    CPUInputProbe        dataInit(args, factory);
    auto const&          gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    dataInit.initializeCPUInputs(gemm);

    std::vector<TensileLite::Float8> a(gemm.a().totalAllocatedElements());
    std::vector<TensileLite::Float8> b(gemm.b().totalAllocatedElements());
    DataInitialization::initArrayMaf2_0(a.data(), a.size(), ContractionProblemGemm::TENSOR::A);
    DataInitialization::initArrayMaf1_0(
        b.data(), gemm.b().sizes(), gemm.b().strides(), ContractionProblemGemm::TENSOR::B);
    auto const f8 = rocisa::DataType::Float8;
    EXPECT_EQ(dataInit.cpuBytes(ContractionProblemGemm::TENSOR::A, f8, a.size()), asBytes(a));
    EXPECT_EQ(dataInit.cpuBytes(ContractionProblemGemm::TENSOR::B, f8, b.size()), asBytes(b));
}

// Maf2_0 E8M0 scales are 2^(k - 11), k ~ Binomial(21, 0.5): half of them are at most 2^-1
// (byte 0x7E). With two free elements per scaling tile the client keeps one draw per tile; the
// tile maximum would leave only a quarter at or below 0x7E. Checks the scales the client writes.
TEST(DataInitializationMafScaleTiles, Maf2_0KeepsTheBinomialScalesWithFreeBlocks)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    auto args = makeMXLaunchArgs({{128, 128, 1, 512}});
    setOption(args, "mx-a-free-block", 2);
    for(auto const* name : {"init-a", "init-b", "init-mx-a", "init-mx-b"})
        setOption(args, name, InitMode::Maf2_0);
    ClientProblemFactory factory(args);
    CPUInputProbe        dataInit(args, factory);
    auto const&          gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    dataInit.initializeCPUInputs(gemm);

    auto const scales = dataInit.cpuBytes(ContractionProblemGemm::TENSOR::MXSA,
                                          gemm.mxsa().dataType(),
                                          gemm.mxsa().totalAllocatedBytes());
    size_t     drawn = 0, atMostHalf = 0;
    for(uint8_t s : scales)
        if(s != 0) // K-block padding stays 0; binomial scales are 0x74..0x89
        {
            drawn++;
            atMostHalf += s <= 0x7E;
        }
    ASSERT_GE(drawn, 512u);
    EXPECT_NEAR(double(atMostHalf) / drawn, 0.5, 0.08);
}

// MAF1.0 scales A and B by 0.5 each (hipBLASLt's maf1_0 does the same). With scalar scaling on, a
// Maf1_0 operand's scale defaults to 0.5 instead of the client default of 2, while an explicit
// init-scaleA/B and every other operand init keep 2.
TEST(DataInitializationMafScales, Maf1_0ScalesDefaultToHalf)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    auto scales = [](InitMode a, InitMode b, bool explicitScaleB) {
        auto args = makeMinimalClientArgs(/*mxScaleFormat=*/0);
        setOption(args, "use-scaleAB", std::string("Scalar"));
        setOption(args, "init-a", a);
        setOption(args, "init-b", b);
        if(explicitScaleB)
            setOption(args, "init-scaleB", InitMode::Two);
        ClientProblemFactory factory(args);
        CPUInputProbe        dataInit(args, factory);
        auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
        dataInit.initializeCPUInputs(gemm);

        std::array<float, 2> values{};
        for(int s = 0; s < 2; s++)
        {
            int const tensor = s == 0 ? ContractionProblemGemm::TENSOR::SCALEA
                                      : ContractionProblemGemm::TENSOR::SCALEB;
            EXPECT_EQ(gemm.tensors()[tensor].dataType(), rocisa::DataType::Float);
            auto const bytes = dataInit.cpuBytes(tensor, rocisa::DataType::Float, sizeof(float));
            std::memcpy(&values[s], bytes.data(), sizeof(float));
        }
        return values;
    };
    EXPECT_EQ(scales(InitMode::Maf1_0, InitMode::Maf1_0, false),
              (std::array<float, 2>{0.5f, 0.5f}));
    EXPECT_EQ(scales(InitMode::Maf1_0, InitMode::Maf1_0, true), (std::array<float, 2>{0.5f, 2.0f}));
    EXPECT_EQ(scales(InitMode::Random, InitMode::Maf2_0, false),
              (std::array<float, 2>{2.0f, 2.0f}));
}

// The MAF data modes prescribe their own block scales. An MX scale whose init-mx-a/b is not given
// takes its operand's MAF mode, which the MX generator treats as no separate scale init, so the
// "cannot be decoupled" warning stays quiet; the bytes equal those of an explicit init-mx One.
// Other operand inits keep One, and an explicit init-mx-a/b always wins.
TEST(DataInitializationMafScales, MXScaleDefaultFollowsMafData)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    int const tensors[] = {ContractionProblemGemm::TENSOR::A,
                           ContractionProblemGemm::TENSOR::MXSA,
                           ContractionProblemGemm::TENSOR::B,
                           ContractionProblemGemm::TENSOR::MXSB};
    // Returns the init the client picked for MXSA and MXSB, and the A, MXSA, B, MXSB bytes.
    auto run = [&](InitMode data, InitMode const* explicitScale) {
        // makeMXLaunchArgs sets init-mx-a/b; leave them unset unless explicitScale is given.
        po::variables_map args;
        for(auto const& [key, value] : makeMXLaunchArgs({{64, 64, 1, 128}}))
            if(key != "init-mx-a" && key != "init-mx-b")
                args[key] = value;
        setOption(args, "init-a", data);
        setOption(args, "init-b", data);
        if(explicitScale)
        {
            setOption(args, "init-mx-a", *explicitScale);
            setOption(args, "init-mx-b", *explicitScale);
        }
        ClientProblemFactory factory(args);
        CPUInputProbe        dataInit(args, factory);
        auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
        dataInit.initializeCPUInputs(gemm);
        std::vector<std::vector<uint8_t>> bytes;
        for(int t : tensors)
        {
            auto const& desc = gemm.tensors()[t];
            bytes.push_back(dataInit.cpuBytes(t, desc.dataType(), desc.totalAllocatedBytes()));
        }
        return std::make_tuple(dataInit.initOf(ContractionProblemGemm::TENSOR::MXSA),
                               dataInit.initOf(ContractionProblemGemm::TENSOR::MXSB),
                               bytes);
    };
    InitMode const one = InitMode::One, two = InitMode::Two;
    for(InitMode mode : {InitMode::Maf1_0, InitMode::Maf2_0, InitMode::Maf2_0UnitScale})
    {
        SCOPED_TRACE(ToString(mode));
        auto const [sa, sb, bytes] = run(mode, nullptr);
        EXPECT_EQ(sa, mode);
        EXPECT_EQ(sb, mode);
        EXPECT_EQ(bytes, std::get<2>(run(mode, &one)));
        auto const [ea, eb, explicitBytes] = run(mode, &two);
        EXPECT_EQ(ea, InitMode::Two);
        EXPECT_EQ(eb, InitMode::Two);
    }
    auto const [sa, sb, bytes] = run(InitMode::RandomNarrow, nullptr);
    EXPECT_EQ(sa, InitMode::One);
    EXPECT_EQ(sb, InitMode::One);
}

// hipBLASLt fills each pointer-array batch as its own matrix, seeded A/B/C + 3 * batch. In
// pointer-array mode the client must draw the same data: batch b of each tensor equals a Maf2_0
// fill of one batch with seed index tensor + 3 * b. The first A value of batch 1 is the one
// hipblaslt-bench draws there, 0.914811 (thread 0 starts at element 0 for any thread count).
TEST(DataInitializationMafPointerArray, Maf2_0SeedsEachBatchLikeHipblaslt)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    auto args = makeMinimalClientArgs(/*mxScaleFormat=*/0);
    for(auto const* name : {"type",
                            "a-type",
                            "b-type",
                            "c-type",
                            "d-type",
                            "alpha-type",
                            "beta-type",
                            "compute-input-type-A",
                            "compute-input-type-B",
                            "f32-xdl-math-op",
                            "activation-compute-type"})
        setOption(args, name, rocisa::DataType::Double);
    setOption(args, "problem-size", std::vector<std::vector<size_t>>{{4, 3, 2, 5}});
    setOption(args, "batch-mode", 1);
    for(auto const* name : {"init-a", "init-b", "init-c"})
        setOption(args, name, InitMode::Maf2_0);
    ClientProblemFactory factory(args);
    CPUInputProbe        dataInit(args, factory);
    auto const&          gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    ASSERT_EQ(gemm.batchMode(), ContractionProblemGemm::BATCHMODE::POINTER_ARRAY);
    dataInit.initializeCPUInputs(gemm);

    auto const& batch = gemm.batchIndices().at(0);
    for(int tensor : {ContractionProblemGemm::TENSOR::A,
                      ContractionProblemGemm::TENSOR::B,
                      ContractionProblemGemm::TENSOR::C})
    {
        auto const&  desc = gemm.tensors()[tensor];
        size_t const dim  = tensor == ContractionProblemGemm::TENSOR::A   ? batch.a
                            : tensor == ContractionProblemGemm::TENSOR::B ? batch.b
                                                                          : batch.c;
        ASSERT_EQ(desc.sizes()[dim], 2u);
        size_t const batchElements = desc.totalAllocatedElements() - desc.strides()[dim];
        auto const   bytes         = dataInit.cpuBytes(
            tensor, rocisa::DataType::Double, desc.totalAllocatedElements() * sizeof(double));
        std::vector<double> data(desc.totalAllocatedElements());
        std::memcpy(data.data(), bytes.data(), bytes.size());
        for(size_t b = 0; b < 2; b++)
        {
            std::vector<double> expected(batchElements);
            DataInitialization::initArrayMaf2_0(expected.data(), batchElements, tensor + 3 * b);
            std::vector<double> const got(data.begin() + b * desc.strides()[dim],
                                          data.begin() + b * desc.strides()[dim] + batchElements);
            EXPECT_EQ(got, expected) << "tensor " << tensor << " batch " << b;
            if(tensor == ContractionProblemGemm::TENSOR::A && b == 1)
                EXPECT_NEAR(got[0], 0.914811, 5e-7);
        }
    }
}

// The per-batch byte offset must be exact past 2^24 elements. A batch stride of 2^24 + 3 FP8
// elements rounds to 2^24 + 4 in float, which would leave batch 1's first byte unwritten and
// write one byte past the allocation; the CPU copy carries a sentinel tail to see that.
TEST(DataInitializationMafPointerArray, Maf2_0BatchOffsetIsExactPast2To24Elements)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    size_t const batchStride = (size_t(1) << 24) + 3;
    auto         args        = makeMinimalClientArgs(/*mxScaleFormat=*/0); // non-MX FP8 A and B
    setOption(args, "problem-size", std::vector<std::vector<size_t>>{{4, 3, 2, 5}});
    setOption(args, "batch-mode", 1);
    setOption(args, "a-strides", std::vector<std::vector<size_t>>{{1, 4, batchStride}});
    setOption(args, "init-a", InitMode::Maf2_0);
    ClientProblemFactory factory(args);
    CPUInputProbe        dataInit(args, factory);
    auto const&          gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    ASSERT_EQ(gemm.batchMode(), ContractionProblemGemm::BATCHMODE::POINTER_ARRAY);
    auto const&  a   = gemm.a();
    size_t const dim = gemm.batchIndices().at(0).a;
    ASSERT_EQ(a.dataType(), rocisa::DataType::Float8);
    ASSERT_EQ(a.sizes()[dim], 2u);
    ASSERT_EQ(a.strides()[dim], batchStride);
    size_t const  slack    = 64;
    uint8_t const sentinel = 0xA5;
    size_t const  allocated
        = dataInit.guardCPUTail(ContractionProblemGemm::TENSOR::A, a.dataType(), slack, sentinel);
    ASSERT_EQ(allocated, a.totalAllocatedElements());
    dataInit.initializeCPUInputs(gemm);

    size_t const batchElements = allocated - batchStride;
    auto const   bytes
        = dataInit.cpuBytes(ContractionProblemGemm::TENSOR::A, a.dataType(), allocated + slack);
    for(size_t i = allocated; i < bytes.size(); i++)
        ASSERT_EQ(bytes[i], sentinel)
            << "written " << i - allocated << " bytes past the allocation";
    for(size_t b = 0; b < 2; b++)
    {
        std::vector<TensileLite::Float8> expected(batchElements);
        DataInitialization::initArrayMaf2_0(
            expected.data(), batchElements, ContractionProblemGemm::TENSOR::A + 3 * b);
        std::vector<uint8_t> const got(bytes.begin() + b * batchStride,
                                       bytes.begin() + b * batchStride + batchElements);
        EXPECT_EQ(got, asBytes(expected)) << "batch " << b;
    }
}

// Maf2_0UnitScale selected through the client options, with two batches of A and a broadcast B
// (batch stride 0). Each batch of each operand must hold generateMXInput's maf2_0_unit_scale draw
// for its own seed index, as hipBLASLt seeds it (A: 3 * batch; B: 1, batch 0 for every batch),
// and every block scale must be 1.0 (E8M0 0x7F; padding stays 0). A wrong mode mapping or batch
// index changes the bytes.
TEST(DataInitializationMafUnitScale, BatchedAndBroadcastOperandsGetTheirOwnDraws)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    auto args = makeMXLaunchArgs({{64, 64, 2, 128}});
    // TN: both operands keep K along the stored rows (transposed A, non-transposed B).
    setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
    setOption(args, "b-strides", std::vector<std::vector<size_t>>{{1, 128, 0}});
    for(auto const* name : {"init-a", "init-b", "init-mx-a", "init-mx-b"})
        setOption(args, name, InitMode::Maf2_0UnitScale);
    ClientProblemFactory factory(args);
    CPUInputProbe        dataInit(args, factory);
    auto const&          gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    ASSERT_TRUE(gemm.transA());
    ASSERT_FALSE(gemm.transB());
    ASSERT_EQ(gemm.b().strides()[2], 0u);
    dataInit.initializeCPUInputs(gemm);

    struct Side
    {
        int  data, scale;
        bool isMatrixA, transposed;
    };
    std::vector<std::vector<uint8_t>> batchesOfA;
    for(Side s : {Side{ContractionProblemGemm::TENSOR::A,
                       ContractionProblemGemm::TENSOR::MXSA,
                       true,
                       gemm.transA()},
                  Side{ContractionProblemGemm::TENSOR::B,
                       ContractionProblemGemm::TENSOR::MXSB,
                       false,
                       gemm.transB()}})
    {
        auto const&  desc   = gemm.tensors()[s.data];
        size_t const rows   = desc.sizes()[0];
        size_t const cols   = desc.sizes()[1];
        size_t const ld     = desc.strides()[1];
        size_t const extent = ld * (cols - 1) + rows;
        size_t const stride = desc.strides()[2];
        auto const   data = dataInit.cpuBytes(s.data, desc.dataType(), desc.totalAllocatedBytes());
        for(size_t b = 0; b < desc.sizes()[2]; b++)
        {
            std::vector<uint8_t> expected(extent), scale(extent);
            generateMXInput(HIP_R_8F_E4M3,
                            HIP_R_8F_UE8M0,
                            expected.data(),
                            scale.data(),
                            rows,
                            cols,
                            ld,
                            s.transposed,
                            s.isMatrixA ? 32 : 1,
                            s.isMatrixA ? 1 : 32,
                            s.isMatrixA,
                            MXScaleLayout::None,
                            "maf2_0_unit_scale",
                            -1.0f,
                            1.0f,
                            "maf2_0_unit_scale",
                            (s.isMatrixA ? 0 : 1) + 3 * (stride == 0 ? 0 : b));
            std::vector<uint8_t> const got(data.begin() + b * stride,
                                           data.begin() + b * stride + extent);
            EXPECT_EQ(got, expected) << (s.isMatrixA ? "A" : "B") << " batch " << b;
            if(s.isMatrixA)
                batchesOfA.push_back(got);
        }

        auto const& scaleDesc = gemm.tensors()[s.scale];
        auto const  scales
            = dataInit.cpuBytes(s.scale, scaleDesc.dataType(), scaleDesc.totalAllocatedBytes());
        // Every batch, read through the scale descriptor: each (free element, K block) the data
        // has is a unit scale (0x7F), and the descriptor's padding stays 0x00. A batch whose
        // scales were never written fails here even if another batch's are.
        size_t const boundIdx = s.isMatrixA ? gemm.boundIndices()[0].a : gemm.boundIndices()[0].b;
        size_t const freeIdx  = 1 - boundIdx;
        size_t const kBlocks  = (desc.sizes()[boundIdx] + 31) / 32;
        size_t const freeExt  = desc.sizes()[freeIdx];
        auto const&  ss       = scaleDesc.strides();
        size_t const scaleBatches = scaleDesc.sizes().size() > 2 ? scaleDesc.sizes()[2] : 1;
        for(size_t b = 0; b < scaleBatches; b++)
            for(size_t i0 = 0; i0 < scaleDesc.sizes()[0]; i0++)
                for(size_t i1 = 0; i1 < scaleDesc.sizes()[1]; i1++)
                {
                    size_t const coord[2] = {i0, i1};
                    bool const   active   = coord[boundIdx] < kBlocks && coord[freeIdx] < freeExt;
                    size_t const at = i0 * ss[0] + i1 * ss[1] + (scaleBatches > 1 ? b * ss[2] : 0);
                    ASSERT_LT(at, scales.size());
                    ASSERT_EQ(scales[at], active ? 0x7F : 0x00)
                        << (s.isMatrixA ? "A" : "B") << " batch " << b << " scale (" << i0 << ", "
                        << i1 << ")";
                }
    }
    ASSERT_EQ(batchesOfA.size(), 2u);
    EXPECT_NE(batchesOfA[0], batchesOfA[1]) << "the two batches of A must be drawn apart";
}

// B is K = 32 (one MX block) by N = 2 with a leading dimension of 64, so the client allocates
// 64 + 32 = 96 bytes. The generated data must stay inside them; a generator buffer of
// ldb * N = 128 bytes would spill 32 bytes past the end.
class DataInitializationMXPaddedLd : public ::testing::TestWithParam<TensileLite::Client::InitMode>
{
};

TEST_P(DataInitializationMXPaddedLd, StaysInsideTheAllocation)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    auto args = makeMXLaunchArgs({{32, 2, 1, 32}});
    setOption(args, "b-strides", std::vector<std::vector<size_t>>{{1, 64, 128}});
    for(auto const* name : {"init-a", "init-b", "init-mx-a", "init-mx-b"})
        setOption(args, name, GetParam());
    ClientProblemFactory factory(args);
    CPUInputProbe        dataInit(args, factory);
    auto const&          gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    ASSERT_EQ(gemm.b().totalAllocatedBytes(), 96u);

    constexpr uint8_t sentinel = 0xA5;
    constexpr size_t  slack    = 64;
    size_t const      bytes    = dataInit.guardCPUTail(
        ContractionProblemGemm::TENSOR::B, gemm.b().dataType(), slack, sentinel);
    ASSERT_EQ(bytes, 96u);
    dataInit.initializeCPUInputs(gemm);

    auto const guarded
        = dataInit.cpuBytes(ContractionProblemGemm::TENSOR::B, gemm.b().dataType(), bytes + slack);
    size_t written = 0;
    for(size_t i = bytes; i < guarded.size(); i++)
        written += guarded[i] != sentinel;
    EXPECT_EQ(written, 0u) << "bytes written past the " << bytes << "-byte allocation";
}

INSTANTIATE_TEST_SUITE_P(Modes,
                         DataInitializationMXPaddedLd,
                         ::testing::Values(TensileLite::Client::InitMode::RandomNarrow,
                                           TensileLite::Client::InitMode::Maf1_0,
                                           TensileLite::Client::InitMode::Maf2_0,
                                           TensileLite::Client::InitMode::Maf2_0UnitScale),
                         [](auto const& info) { return TensileLite::Client::ToString(info.param); });

// FP4 packs two elements per byte. A non-transposed FP4 A of M = 3, K = 33 (lda = 3) has 99
// elements: the client would allocate 49 bytes and the packer write 50 (and totalAllocatedBytes()
// asserts in debug builds), so the client refuses the shape when it sizes its buffers. M = 4 (132
// elements, 66 bytes) fills whole bytes and goes through.
TEST(DataInitializationMXPackedData, OddElementCountIsRefused)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    for(size_t m : {size_t(3), size_t(4)})
    {
        SCOPED_TRACE("M " + std::to_string(m));
        auto args = makeMXLaunchArgs({{m, 64, 1, 33}});
        setOption(args, "problem-identifier", std::string("Contraction_l_Ailk_Bljk_Cijk_Dijk"));
        setOption(args, "a-type", rocisa::DataType::Float4);
        setOption(args, "compute-input-type-A", rocisa::DataType::Float4);
        for(auto const* name : {"init-a", "init-b", "init-mx-a", "init-mx-b"})
            setOption(args, name, InitMode::Maf2_0);
        ClientProblemFactory factory(args);
        auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
        ASSERT_EQ(gemm.a().dataType(), rocisa::DataType::Float4);
        ASSERT_EQ(gemm.a().totalAllocatedElements(), m * 33);
        if(m == 4)
        {
            EXPECT_NO_THROW({
                CPUInputProbe dataInit(args, factory);
                dataInit.initializeCPUInputs(gemm);
            });
            continue;
        }
        try
        {
            CPUInputProbe dataInit(args, factory);
            ADD_FAILURE() << "expected an odd FP4 element count to be refused";
        }
        catch(std::runtime_error const& e)
        {
            std::string const what = e.what();
            EXPECT_NE(what.find("allocated element count (99)"), std::string::npos) << what;
        }
    }
}

// Float6 / BFloat6 take 6 bits per element, so 4 elements fill 3 bytes; their DataTypeInfo
// packing (32, the Float6x32 container) is not a byte constraint. The gfx1250 FP6 kernel tests
// size B as 63 x 144 = 9072 elements, which must still be accepted when the client sizes buffers.
TEST(DataInitializationMXPackedData, Float6ExtentOffContainerIsAccepted)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    for(auto type : {rocisa::DataType::Float6, rocisa::DataType::BFloat6})
    {
        SCOPED_TRACE(TensileLite::ToString(type));
        auto args = makeMXLaunchArgs({{64, 63, 1, 144}});
        setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
        for(auto const* name : {"a-type", "b-type", "compute-input-type-A", "compute-input-type-B"})
            setOption(args, name, type);
        ClientProblemFactory factory(args);
        auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
        ASSERT_EQ(gemm.b().dataType(), type);
        ASSERT_EQ(gemm.b().totalAllocatedElements(), size_t(63 * 144));
        EXPECT_NO_THROW({ CPUInputProbe dataInit(args, factory); });
    }
}

// Every batch must start on a byte. Two FP4 batches of M = 3, K = 33 hold 198 elements (99 whole
// bytes) but the second batch starts at element 99, mid-byte, so the shape is refused. A single
// batch never steps its batch stride, so only its element count is checked.
TEST(DataInitializationMXPackedData, OddBatchStrideIsRefused)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    auto args = makeMXLaunchArgs({{3, 64, 2, 33}});
    setOption(args, "problem-identifier", std::string("Contraction_l_Ailk_Bljk_Cijk_Dijk"));
    setOption(args, "a-type", rocisa::DataType::Float4);
    setOption(args, "compute-input-type-A", rocisa::DataType::Float4);
    ClientProblemFactory factory(args);
    auto const&          gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    ASSERT_EQ(gemm.a().totalAllocatedElements(), size_t(2 * 3 * 33));
    ASSERT_EQ(gemm.a().strides()[2], size_t(3 * 33));
    try
    {
        CPUInputProbe dataInit(args, factory);
        ADD_FAILURE() << "expected an FP4 batch stride of 99 elements to be refused";
    }
    catch(std::runtime_error const& e)
    {
        std::string const what = e.what();
        EXPECT_NE(what.find("batch strides must fill whole bytes"), std::string::npos) << what;
    }
}

// Non-transposed A keeps K along its stored columns; its scales are one per (m, K block),
// K-block-major, and fill the scale tensor the client allocates, never more. 40 x 128 used to
// write 256 scales into 160, and 48 x 128 with two free elements per scaling tile 256 into a
// 192-byte staging buffer; 64 x 33 has a partial trailing K block. Each scale must equal the
// generator's (with free tiles, the first draw of each tile), read through the descriptor's
// strides so either architecture's padding works.
struct MXKAlongColumnsParam
{
    size_t m, k, freeBlock;
};
class DataInitializationMXKAlongColumns : public ::testing::TestWithParam<MXKAlongColumnsParam>
{
};

TEST_P(DataInitializationMXKAlongColumns, ScalesFillTheirTensorExactly)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    auto const p    = GetParam();
    auto       args = makeMXLaunchArgs({{p.m, 64, 1, p.k}});
    // NN: A is [M, K] with M contiguous, so K runs along its stored columns.
    setOption(args, "problem-identifier", std::string("Contraction_l_Ailk_Bljk_Cijk_Dijk"));
    setOption(args, "mx-a-free-block", int(p.freeBlock));
    for(auto const* name : {"init-a", "init-b", "init-mx-a", "init-mx-b"})
        setOption(args, name, InitMode::Maf2_0);
    ClientProblemFactory factory(args);
    CPUInputProbe        dataInit(args, factory);
    auto const&          gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    ASSERT_FALSE(gemm.transA());

    constexpr uint8_t sentinel = 0xA5;
    constexpr size_t  slack    = 64;
    auto const&       sa       = gemm.mxsa();
    size_t const      bytes    = dataInit.guardCPUTail(
        ContractionProblemGemm::TENSOR::MXSA, sa.dataType(), slack, sentinel);
    dataInit.initializeCPUInputs(gemm);
    auto const scales
        = dataInit.cpuBytes(ContractionProblemGemm::TENSOR::MXSA, sa.dataType(), bytes + slack);
    size_t written = 0;
    for(size_t i = bytes; i < scales.size(); i++)
        written += scales[i] != sentinel;
    EXPECT_EQ(written, 0u) << "scales written past the " << bytes << "-byte allocation";

    size_t const         kBlocks = (p.k + 31) / 32;
    std::vector<uint8_t> data(p.m * p.k), natural(p.m * kBlocks + slack, sentinel);
    generateMXInput(HIP_R_8F_E4M3,
                    HIP_R_8F_UE8M0,
                    data.data(),
                    natural.data(),
                    p.m,
                    p.k,
                    gemm.a().strides()[1],
                    /*isTranspose=*/false,
                    32,
                    1,
                    /*isMatrixA=*/true,
                    MXScaleLayout::None,
                    "maf2_0",
                    -1.0f,
                    1.0f,
                    "maf2_0",
                    /*seedIndex=*/0);
    for(size_t i = p.m * kBlocks; i < natural.size(); i++)
        ASSERT_EQ(natural[i], sentinel) << "generator wrote past m * ceil(k / 32) scales";
    size_t const tiles = (p.m + p.freeBlock - 1) / p.freeBlock;
    for(size_t kb = 0; kb < kBlocks; kb++)
        for(size_t t = 0; t < tiles; t++)
            ASSERT_EQ(scales[t * sa.strides()[0] + kb * sa.strides()[1]],
                      natural[kb * p.m + t * p.freeBlock])
                << "scale (tile " << t << ", K block " << kb << ")";
    // Padding of the free dimension (gfx950 rounds it up to 32) and of the K blocks stays zero.
    for(size_t kb = 0; kb < sa.sizes()[1]; kb++)
        for(size_t t = 0; t < sa.sizes()[0]; t++)
            if(kb >= kBlocks || t >= tiles)
                ASSERT_EQ(scales[t * sa.strides()[0] + kb * sa.strides()[1]], 0)
                    << "padding (tile " << t << ", K block " << kb << ")";
}

INSTANTIATE_TEST_SUITE_P(Shapes,
                         DataInitializationMXKAlongColumns,
                         ::testing::Values(MXKAlongColumnsParam{40, 128, 1},
                                           MXKAlongColumnsParam{64, 33, 1},
                                           MXKAlongColumnsParam{48, 128, 2}),
                         [](auto const& info) {
                             return "M" + std::to_string(info.param.m) + "_K"
                                    + std::to_string(info.param.k) + "_FreeBlock"
                                    + std::to_string(info.param.freeBlock);
                         });

// GFX1250 swizzle of a batched non-transposed A (64 x 128, two batches): one lane's scale register
// holds the 128 / 32 = 4 K blocks of a WMMA K step, so scale (m, kBlock) lands at
// (kBlock / 4) * 4M + 4m + kBlock % 4 of its batch, the batch at the descriptor's batch stride.
TEST(DataInitializationMXKAlongColumns, Gfx1250UploadGroupsKBlocksInEachBatch)
{
    SKIP_IF_NO_DEVICE();
    auto args = makeMXLaunchArgs({{64, 64, 2, 128}});
    setOption(args, "problem-identifier", std::string("Contraction_l_Ailk_Bljk_Cijk_Dijk"));
    setOption(args, "verify-upload-skip", true);
    TensileLite::Client::ClientProblemFactory factory(args);
    useGfx1250ScaleDescriptors(factory);
    MXReuseProbe init(args, factory);
    init.useGfx1250ScaleLayout(); // host transform only; no architecture-specific kernel runs
    auto*       problem = factory.problems()[0].get();
    auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
    ASSERT_FALSE(gemm.transA());
    ContractionSolution swizzle;
    setMXSolution(swizzle, 1, 128);
    init.preProblem(problem);
    init.prepareCPUInputs(problem);
    init.preSolution(&swizzle);
    auto const inputs = init.prepareGPUInputs(problem);
    init.postSolution();

    auto const&  sa = gemm.mxsa();
    size_t const m = 64, kBlocks = 4, mxBlock = 32;
    size_t const batchStep = sa.strides()[2];
    auto const   canonical = init.canonicalBytes(ContractionProblemGemm::TENSOR::MXSA, sa);
    auto const   device    = deviceMXScaleA(inputs, gemm);
    size_t const dimk      = 128 / mxBlock;
    ASSERT_LE(batchStep + m * kBlocks, device.size());
    for(size_t b = 0; b < 2; b++)
        for(size_t kb = 0; kb < kBlocks; kb++)
            for(size_t i = 0; i < m; i++)
                ASSERT_EQ(device[b * batchStep + (kb / dimk) * m * dimk + i * dimk + kb % dimk],
                          canonical[b * batchStep + kb * sa.strides()[1] + i * sa.strides()[0]])
                    << "batch " << b << " m " << i << " K block " << kb;
    init.postProblem();
}

// A scale tensor shared by every batch (batch stride 0) is swizzled once. Stepping it per batch
// made several OpenMP threads write offset 0 at once. Two batches of a non-transposed A share one
// scale tensor; the upload must hold exactly the GFX1250 grouping of that one tensor.
TEST(DataInitializationMXKAlongColumns, Gfx1250BroadcastScaleIsSwizzledOnce)
{
    SKIP_IF_NO_DEVICE();
    auto args = makeMXLaunchArgs({{64, 64, 2, 128}});
    setOption(args, "problem-identifier", std::string("Contraction_l_Ailk_Bljk_Cijk_Dijk"));
    setOption(args, "verify-upload-skip", true);
    TensileLite::Client::ClientProblemFactory factory(args);
    useGfx1250ScaleDescriptors(factory);
    auto* problem = factory.problems()[0].get();
    auto& gemm    = dynamic_cast<ContractionProblemGemm&>(*problem);
    {
        auto const&         sa = gemm.mxsa();
        std::vector<size_t> broadcast{sa.strides()[0], sa.strides()[1], 0};
        gemm.setMXScaleA(gemm.mxTypeA(), gemm.mxBlockA(), broadcast, false, gemm.mxBlockFreeA());
    }
    ASSERT_EQ(gemm.mxsa().sizes()[2], 2u);
    ASSERT_EQ(gemm.mxsa().strides()[2], 0u);
    MXReuseProbe init(args, factory);
    init.useGfx1250ScaleLayout(); // host transform only; no architecture-specific kernel runs
    ContractionSolution swizzle;
    setMXSolution(swizzle, 1, 128);
    init.preProblem(problem);
    init.prepareCPUInputs(problem);
    init.preSolution(&swizzle);
    auto const inputs = init.prepareGPUInputs(problem);
    init.postSolution();

    auto const&  sa = gemm.mxsa();
    size_t const m = 64, kBlocks = 4, dimk = 128 / 32;
    auto const   canonical = init.canonicalBytes(ContractionProblemGemm::TENSOR::MXSA, sa);
    auto const   device    = deviceMXScaleA(inputs, gemm);
    ASSERT_LE(m * kBlocks, device.size());
    for(size_t kb = 0; kb < kBlocks; kb++)
        for(size_t i = 0; i < m; i++)
            ASSERT_EQ(device[(kb / dimk) * m * dimk + i * dimk + kb % dimk],
                      canonical[kb * sa.strides()[1] + i * sa.strides()[0]])
                << "m " << i << " K block " << kb;
    init.postProblem();
}

// The default upload (the kernel's InMemorySwizzle, with no --mx-scale-format) swizzles the
// canonical scales in prepareGPUInputs; --mx-scale-format 1 builds the swizzled copy from the
// generator's scales. Both must give a gfx1250 kernel the same bytes in every orientation, a
// partial trailing K block included, and across groups of 128 / block K blocks (K = 161 and 256).
// The descriptors are the gfx1250 ones whatever device runs the test (a gfx950 runner pads the
// free dimension, which would move the second group).
TEST(DataInitializationMXKAlongColumns, Gfx1250DefaultAndOptInUploadsAgree)
{
    SKIP_IF_NO_DEVICE();
    for(auto const* layout : {"Contraction_l_Alik_Bljk_Cijk_Dijk",
                              "Contraction_l_Ailk_Bljk_Cijk_Dijk",
                              "Contraction_l_Ailk_Bjlk_Cijk_Dijk",
                              "Contraction_l_Alik_Bjlk_Cijk_Dijk"})
        for(size_t k : {size_t(128), size_t(33), size_t(161), size_t(256)})
        {
            SCOPED_TRACE(std::string(layout) + " K " + std::to_string(k));
            // Uploads the scales of A and B the way a gfx1250 kernel with this format reads them.
            auto upload = [&](int clientFormat, int kernelFormat) {
                auto args = makeMXLaunchArgs({{64, 48, 1, k}});
                setOption(args, "problem-identifier", std::string(layout));
                setOption(args, "mx-scale-format", clientFormat);
                TensileLite::Client::ClientProblemFactory factory(args);
                useGfx1250ScaleDescriptors(factory);
                MXReuseProbe init(args, factory);
                init.useGfx1250ScaleLayout(); // host transform only; no kernel runs
                auto*               problem = factory.problems()[0].get();
                auto const&         gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
                ContractionSolution solution;
                setMXSolution(solution, kernelFormat, 128);
                init.preProblem(problem);
                init.prepareCPUInputs(problem);
                init.preSolution(&solution);
                auto const  inputs = init.prepareGPUInputs(problem);
                auto const* gemmInputs
                    = dynamic_cast<TensileLite::ContractionInputs const*>(inputs.get());
                std::vector<uint8_t> a(gemm.mxsa().totalAllocatedBytes());
                std::vector<uint8_t> b(gemm.mxsb().totalAllocatedBytes());
                HIP_CHECK_EXC(
                    hipMemcpy(a.data(), gemmInputs->mxsa, a.size(), hipMemcpyDeviceToHost));
                HIP_CHECK_EXC(
                    hipMemcpy(b.data(), gemmInputs->mxsb, b.size(), hipMemcpyDeviceToHost));
                init.postSolution();
                init.postProblem();
                return std::make_pair(a, b);
            };
            auto const inMemory = upload(/*clientFormat=*/0, /*kernelFormat=*/2);
            auto const hostPre  = upload(/*clientFormat=*/1, /*kernelFormat=*/1);
            EXPECT_EQ(inMemory.first, hostPre.first) << "scales of A";
            EXPECT_EQ(inMemory.second, hostPre.second) << "scales of B";
        }
}

// Grouped GEMM fills MX sides through initArray, not mxDataGenerator, so a MAF mode on an MX side
// (its data or its block scales) is refused by name instead of running another recipe. Other
// initializations of a grouped MX problem still go through.
TEST(DataInitializationMafGroupedMX, MafOnAnMXSideIsRefused)
{
    SKIP_IF_NO_DEVICE();
    using TensileLite::Client::InitMode;
    struct Case
    {
        char const* option;
        InitMode    mode;
        char const* message; // empty: accepted
    };
    for(Case c : {Case{"init-a", InitMode::Maf2_0, "Maf2_0 block-scaled (MX) data"},
                  Case{"init-b", InitMode::Maf1_0, "Maf1_0 block-scaled (MX) data"},
                  Case{"init-mx-a", InitMode::Maf2_0UnitScale, "Maf2_0UnitScale block-scaled"},
                  Case{"init-a", InitMode::RandomNarrow, ""}})
    {
        SCOPED_TRACE(std::string(c.option) + " " + TensileLite::Client::ToString(c.mode));
        auto args = makeMXLaunchArgs({{64, 64, 1, 128}, {32, 64, 1, 128}});
        setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
        setOption(args, "grouped-gemm", true);
        setOption(args, c.option, c.mode);
        auto run = [&] {
            TensileLite::Client::ClientProblemFactory factory(args);
            MXReuseProbe                              init(args, factory);
            auto const& problem = dynamic_cast<TensileLite::ContractionProblemGroupedGemm const&>(
                *factory.problems()[0]);
            init.prepareCPUInputs(problem);
        };
        if(*c.message == 0)
        {
            EXPECT_NO_THROW(run());
            continue;
        }
        try
        {
            run();
            ADD_FAILURE() << "expected grouped MX with a MAF mode to be refused";
        }
        catch(std::runtime_error const& e)
        {
            std::string const what = e.what();
            EXPECT_NE(what.find(c.message), std::string::npos) << what;
            EXPECT_NE(what.find("not supported for grouped GEMM"), std::string::npos) << what;
        }
    }
}

// With mx-data-generator=0 the MX scales come from initArray. With Float8 (E4M3) scales it would
// fill a MAF scale init with sin(idx) or N(0, 1), negative values included (E8 scales already
// throw there). A MAF init-mx-a/b is refused instead, as a MAF init-a/b already is, even when the
// data init is not MAF; a constant scale init still goes through.
TEST(DataInitializationMafScales, MafScaleInitWithoutGeneratorIsRefused)
{
    SKIP_IF_NO_DEVICE();
    using namespace TensileLite::Client;
    for(InitMode scale : {InitMode::Maf1_0, InitMode::Maf2_0, InitMode::Two})
    {
        SCOPED_TRACE(ToString(scale));
        auto args = makeMXLaunchArgs({{64, 64, 1, 128}});
        setOption(args, "mx-data-generator", 0);
        setOption(args, "mx-a-type", rocisa::DataType::Float8);
        setOption(args, "init-mx-a", scale);
        auto run = [&] {
            ClientProblemFactory factory(args);
            CPUInputProbe        dataInit(args, factory);
            dataInit.initializeCPUInputs(
                dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]));
        };
        if(scale == InitMode::Two)
        {
            EXPECT_NO_THROW(run());
            continue;
        }
        try
        {
            run();
            ADD_FAILURE() << "expected a MAF scale init without the generator to be refused";
        }
        catch(std::runtime_error const& e)
        {
            std::string const what = e.what();
            EXPECT_NE(what.find(ToString(scale) + " block scales (MX) need mx-data-generator=1"),
                      std::string::npos)
                << what;
        }
    }
}

// The GFX1250 swizzle groups 128 / block K blocks per free element (or, with MXBlockFree > 1, per
// free tile) in every orientation, and the scale tensor pads K blocks to 128 / block as well, so
// each swizzled batch fills its slot at the descriptor's batch stride. With K along the columns
// (non-transposed A, M = 50) scale (tile t, K block kb) lands at
// (kb / 4) * tiles * 4 + t * 4 + kb % 4 of its batch, for one and two batches, with one and two
// free elements per scaling tile. K = 161 has six K blocks, the last one partial, padded to eight:
// the second group checks the stride between groups, and the two padding blocks must upload as
// zero in every batch. Grouping the free dimension instead used to need more bytes than the slot
// holds. The descriptors are the gfx1250 ones whatever device runs the test.
TEST(DataInitializationMXKAlongColumns, Gfx1250UploadGroupsKBlocksWithFreeTiles)
{
    SKIP_IF_NO_DEVICE();
    struct Case
    {
        size_t batches, freeBlock, k;
    };
    for(Case c : {Case{1, 1, 128},
                  Case{2, 1, 128},
                  Case{1, 2, 128},
                  Case{2, 2, 128},
                  Case{1, 1, 161},
                  Case{2, 1, 161},
                  Case{2, 2, 161}})
    {
        SCOPED_TRACE("batches " + std::to_string(c.batches) + " free block "
                     + std::to_string(c.freeBlock) + " K " + std::to_string(c.k));
        auto args = makeMXLaunchArgs({{50, 64, c.batches, c.k}});
        setOption(args, "problem-identifier", std::string("Contraction_l_Ailk_Bljk_Cijk_Dijk"));
        setOption(args, "mx-a-free-block", int(c.freeBlock));
        setOption(args, "verify-upload-skip", true);
        TensileLite::Client::ClientProblemFactory factory(args);
        useGfx1250ScaleDescriptors(factory);
        MXReuseProbe init(args, factory);
        init.useGfx1250ScaleLayout(); // host transform only; no architecture-specific kernel
        auto*               problem = factory.problems()[0].get();
        auto const&         gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
        ContractionSolution swizzle;
        setMXSolution(swizzle, 1, 128);
        init.preProblem(problem);
        init.prepareCPUInputs(problem);
        init.preSolution(&swizzle);
        auto const inputs = init.prepareGPUInputs(problem);
        init.postSolution();

        auto const&  sa        = gemm.mxsa();
        size_t const tiles     = sa.sizes()[0];
        size_t const kBlocks   = sa.sizes()[1];
        size_t const active    = (c.k + 31) / 32;
        size_t const dimk      = 128 / 32;
        size_t const batchStep = c.batches > 1 ? sa.strides()[2] : 0;
        ASSERT_EQ(tiles, (50 + c.freeBlock - 1) / c.freeBlock);
        ASSERT_EQ(kBlocks, (active + dimk - 1) / dimk * dimk);
        auto const canonical = init.canonicalBytes(ContractionProblemGemm::TENSOR::MXSA, sa);
        auto const device    = deviceMXScaleA(inputs, gemm);
        ASSERT_LE((c.batches - 1) * batchStep + tiles * kBlocks, device.size());
        for(size_t b = 0; b < c.batches; b++)
            for(size_t kb = 0; kb < kBlocks; kb++)
                for(size_t t = 0; t < tiles; t++)
                {
                    uint8_t const got
                        = device[b * batchStep + (kb / dimk) * tiles * dimk + t * dimk + kb % dimk];
                    if(kb < active)
                        ASSERT_EQ(
                            got,
                            canonical[b * batchStep + kb * sa.strides()[1] + t * sa.strides()[0]])
                            << "batch " << b << " tile " << t << " K block " << kb;
                    else
                        ASSERT_EQ(got, 0)
                            << "padding: batch " << b << " tile " << t << " K block " << kb;
                }
        init.postProblem();
    }
}
#endif

// =============================================================================
//   Section 4 — direct calls into TensileLite::Client::detail (MX builds only)
// =============================================================================
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
// -----------------------------------------------------------------------------
// 4.0  detail::selectMXScaleHostLayout
// -----------------------------------------------------------------------------
TEST(SelectMXScaleHostLayout, Gfx950A32x32IsSwizzled2DWhateverTheSolution)
{
    for(bool preswizzleApplies : {false, true})
        EXPECT_EQ(dt::selectMXScaleHostLayout(
                      MXScaleLayout::GFX950, 1, /*isMatrixA=*/true, 32, 32, preswizzleApplies),
                  dt::MXScaleHostLayout::Gfx950Swizzled2D);
}

TEST(SelectMXScaleHostLayout, Gfx950BTileKeepsThePreswizzleDecision)
{
    EXPECT_EQ(
        dt::selectMXScaleHostLayout(MXScaleLayout::GFX950, 1, /*isMatrixA=*/false, 32, 32, true),
        dt::MXScaleHostLayout::Gfx950Preswizzle);
    EXPECT_EQ(
        dt::selectMXScaleHostLayout(MXScaleLayout::GFX950, 1, /*isMatrixA=*/false, 32, 32, false),
        dt::MXScaleHostLayout::Canonical);
}

TEST(SelectMXScaleHostLayout, Gfx950OtherATilesKeepThePreswizzleDecision)
{
    // Free 64, and free 32 with a K block of 16 or 128, are not the 32x32 tile.
    std::vector<std::pair<int64_t, int64_t>> const tiles = {{32, 64}, {16, 32}, {128, 32}};
    for(auto const& [mxBlock, mxBlockFree] : tiles)
    {
        EXPECT_EQ(dt::selectMXScaleHostLayout(
                      MXScaleLayout::GFX950, 1, /*isMatrixA=*/true, mxBlock, mxBlockFree, true),
                  dt::MXScaleHostLayout::Gfx950Preswizzle);
        EXPECT_EQ(dt::selectMXScaleHostLayout(
                      MXScaleLayout::GFX950, 1, /*isMatrixA=*/true, mxBlock, mxBlockFree, false),
                  dt::MXScaleHostLayout::Canonical);
    }
}

TEST(SelectMXScaleHostLayout, Gfx950FreeOneKeepsThePreswizzleDecision)
{
    for(bool isMatrixA : {false, true})
    {
        EXPECT_EQ(dt::selectMXScaleHostLayout(MXScaleLayout::GFX950, 1, isMatrixA, 32, 1, true),
                  dt::MXScaleHostLayout::Gfx950Preswizzle);
        EXPECT_EQ(dt::selectMXScaleHostLayout(MXScaleLayout::GFX950, 1, isMatrixA, 32, 1, false),
                  dt::MXScaleHostLayout::Canonical);
    }
}

TEST(SelectMXScaleHostLayout, Gfx1250IsUnchangedForFreeOneAndFreeTile)
{
    for(bool isMatrixA : {false, true})
        for(int64_t mxBlockFree : {1, 32, 128})
            EXPECT_EQ(dt::selectMXScaleHostLayout(
                          MXScaleLayout::GFX1250, 1, isMatrixA, 32, mxBlockFree, false),
                      dt::MXScaleHostLayout::Gfx1250);
}

TEST(SelectMXScaleHostLayout, NoHostPreSwizzleOrNoMXIsCanonical)
{
    EXPECT_EQ(dt::selectMXScaleHostLayout(MXScaleLayout::GFX950, 0, true, 32, 32, true),
              dt::MXScaleHostLayout::Canonical);
    EXPECT_EQ(dt::selectMXScaleHostLayout(MXScaleLayout::GFX1250, 0, true, 32, 1, true),
              dt::MXScaleHostLayout::Canonical);
    EXPECT_EQ(dt::selectMXScaleHostLayout(MXScaleLayout::GFX950, 1, true, 0, 32, true),
              dt::MXScaleHostLayout::Canonical);
    EXPECT_EQ(dt::selectMXScaleHostLayout(MXScaleLayout::None, 1, true, 32, 32, true),
              dt::MXScaleHostLayout::Canonical);
}

TEST(MXSwizzleOf, MapsHostLayoutsToTheSwizzleTheyNeed)
{
    EXPECT_EQ(dt::mxSwizzleOf(dt::MXScaleHostLayout::Canonical), MXScaleLayout::None);
    // The 2D swizzle is applied by swizzleMXScale2D, not by generateMXInput.
    EXPECT_EQ(dt::mxSwizzleOf(dt::MXScaleHostLayout::Gfx950Swizzled2D), MXScaleLayout::None);
    EXPECT_EQ(dt::mxSwizzleOf(dt::MXScaleHostLayout::Gfx950Preswizzle), MXScaleLayout::GFX950);
    EXPECT_EQ(dt::mxSwizzleOf(dt::MXScaleHostLayout::Gfx1250), MXScaleLayout::GFX1250);
}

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
// 2D A scale swizzle: [S0,S4,S1,S5,S2,S6,S3,S7] within every group of 8 K blocks.
// -----------------------------------------------------------------------------
TEST(MXScale2DSwizzle, RejectsAPitchThatIsNotAMultipleOf8)
{
    std::vector<uint8_t> src(2 * 16), dst(2 * 16);
    EXPECT_THROW(dt::swizzleMXScale2D(dst.data(), src.data(), 2, 12), std::runtime_error);
    EXPECT_NO_THROW(dt::swizzleMXScale2D(dst.data(), src.data(), 2, 8));
}

TEST(MXScale2DSwizzle, SwizzlesEveryRowIndependently)
{
    const int64_t        rows = 3, kbp = 16;
    std::vector<uint8_t> plain(rows * kbp), swizzled(rows * kbp);
    std::iota(plain.begin(), plain.end(), uint8_t{0});
    dt::swizzleMXScale2D(swizzled.data(), plain.data(), rows, kbp);
    static constexpr size_t source[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    for(size_t i = 0; i < plain.size(); ++i)
        EXPECT_EQ(swizzled[i], plain[i / 8 * 8 + source[i % 8]]) << "i=" << i;
}

// The whole buffer must exceed 2^31 bytes for a 32-bit offset to overflow, so this
// allocates about 2 x 2.2 GB of host memory. Only the host swizzle is exercised.
TEST(MXScale2DSwizzle, OffsetsBeyond2GiBAreNotTruncated)
{
    const int64_t rows = 70001, kbp = 30720;
    const int64_t size = rows * kbp;
    ASSERT_GT(size, std::numeric_limits<int32_t>::max());

    std::vector<uint8_t> plain, swizzled;
    try
    {
        plain.resize(size);
        swizzled.assign(size, 0);
    }
    catch(std::bad_alloc const&)
    {
        GTEST_SKIP() << "not enough host memory for the 2 GiB swizzle buffers";
    }
    for(int64_t i = 0; i < size; ++i)
        plain[i] = static_cast<uint8_t>(i ^ (i >> 8) ^ (i >> 16) ^ (i >> 24));
    dt::swizzleMXScale2D(swizzled.data(), plain.data(), rows, kbp);

    // The first row at or beyond 2^31 bytes, its predecessor, and the last row.
    const int64_t firstRowBeyond = (int64_t(1) << 31) / kbp + 1;
    for(int64_t r : {int64_t(0), firstRowBeyond - 1, firstRowBeyond, rows - 1})
        for(int64_t kb = 0; kb < kbp; ++kb)
            ASSERT_EQ(swizzled[r * kbp + ::mxScale32x32SwizzledKb(kb)], plain[r * kbp + kb])
                << "r=" << r << " kb=" << kb;

    // A strided sample over the whole buffer, covering every residue of kb mod 8.
    for(int64_t i = 0; i < size; i += 1000003)
    {
        const int64_t r = i / kbp, kb = i % kbp;
        ASSERT_EQ(swizzled[r * kbp + ::mxScale32x32SwizzledKb(kb)], plain[i]) << "i=" << i;
    }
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

// K-slow with a padded free dimension (gfx950 pads it to a multiple of 32): each K block's row of
// 40 free-element scales sits 64 apart in the canonical copy; the natural scales are the rows
// packed back together.
TEST(NaturalMXScaleFromCanonical, UnpacksKSlowRowsFromAPaddedFreeStride)
{
    size_t const         free = 40, kBlocks = 3, paddedFree = 64;
    std::vector<uint8_t> natural(free * kBlocks);
    std::iota(natural.begin(), natural.end(), uint8_t{1});
    std::vector<uint8_t> canonical(paddedFree * kBlocks, 0xEE);
    for(size_t kb = 0; kb < kBlocks; kb++)
        std::copy_n(natural.begin() + kb * free, free, canonical.begin() + kb * paddedFree);
    EXPECT_EQ(dt::naturalMXScaleFromCanonical(
                  canonical.data(), natural.size(), false, free, kBlocks, kBlocks, 1, paddedFree),
              natural);
}

// -----------------------------------------------------------------------------
// 4.11 Natural scale swizzling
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
    // One scale per MN element and K block, a partial trailing block included.
    size_t const naturalBytes = p.MN * ((p.K + mxBlock - 1) / mxBlock);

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

    // Both gfx950 paths share the permutation covered by MXPreSwizzleTest and GPU validation.
    auto const swizzled
        = p.layout == MXScaleLayout::GFX950
              ? swizzleScaleGFX950(natural, rows, cols, kIsRows, mxBlock)
              : dt::swizzleNaturalMXScaleGFX1250(natural, rows, cols, mxBlock, kIsRows);
    ASSERT_LT(swizzled.size(), expected.size());
    EXPECT_EQ(swizzled, std::vector<uint8_t>(expected.begin(), expected.begin() + swizzled.size()));
    EXPECT_EQ(expected[swizzled.size()], sentinel)
        << "generateMXInput wrote more swizzled bytes than the permutation returned";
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
                                            std::pair<size_t, size_t>{576, 96},
                                            std::pair<size_t, size_t>{33, 40}})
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

TEST(VaryMXScaleFreeTiles, SkipsMafScales)
{
    using TensileLite::Client::InitMode;
    // A random scale init varies the E8 tiles when the free-dim block is above one.
    EXPECT_TRUE(dt::shouldVaryMXScaleFreeTiles(InitMode::Random, InitMode::Random, 2, true));
    EXPECT_FALSE(dt::shouldVaryMXScaleFreeTiles(InitMode::Random, InitMode::Random, 1, true));
    EXPECT_FALSE(dt::shouldVaryMXScaleFreeTiles(InitMode::Random, InitMode::Random, 2, false));
    // MAF data keeps its prescribed scales (e.g. MAF1.0's 0x7E would become 0x7C).
    for(auto mode : {InitMode::Maf1_0, InitMode::Maf2_0, InitMode::Maf2_0UnitScale})
        EXPECT_FALSE(dt::shouldVaryMXScaleFreeTiles(mode, InitMode::Random, 2, true))
            << TensileLite::Client::ToString(mode);
}

// The free-dim downsample keeps each tile's largest E8 scale, except for the MAF modes, whose
// scales are prescribed and would be skewed by the maximum; those keep the first of each tile.
TEST(DownsampleMXScaleFreeDim, MafKeepsTheFirstScaleOfEachTile)
{
    using TensileLite::Client::InitMode;
    EXPECT_TRUE(dt::takeMXScaleTileMax(InitMode::Random, true));
    EXPECT_FALSE(dt::takeMXScaleTileMax(InitMode::Random, false));
    for(auto mode : {InitMode::Maf1_0, InitMode::Maf2_0, InitMode::Maf2_0UnitScale})
    {
        EXPECT_FALSE(dt::takeMXScaleTileMax(mode, true)) << TensileLite::Client::ToString(mode);
        std::vector<uint8_t> const src = {0x70, 0x80, 0x85, 0x75}; // 2 tiles x 2 rows, 1 K-block
        std::vector<uint8_t>       dst(2, 0);
        dt::downsampleMXScaleFreeDim(dst.data(),
                                     src.data(),
                                     /*compactFreeDim=*/4,
                                     /*kBlocks=*/1,
                                     /*mxBlockFree=*/2,
                                     /*elemBytes=*/1,
                                     /*kFast=*/true,
                                     dt::takeMXScaleTileMax(mode, true));
        EXPECT_EQ(dst, (std::vector<uint8_t>{0x70, 0x85})) << TensileLite::Client::ToString(mode);
    }
}

// -----------------------------------------------------------------------------
// Re-quantizing FP8 data to the scale of its 2D tile.
// -----------------------------------------------------------------------------
using TensileLite::Client::detail::MXFp8Kind;

// Value of a code by its fields, written apart from the client's decoder: E4M3 and E5M2
// differ in exponent width, bias and special codes only.
static double fp8Value(uint8_t code, MXFp8Kind kind)
{
    int32_t const manBits = kind == MXFp8Kind::E4M3 ? 3 : 2;
    int32_t const expBits = kind == MXFp8Kind::E4M3 ? 4 : 5;
    int32_t const bias    = (1 << (expBits - 1)) - 1;
    int32_t const exp     = (code >> manBits) & ((1 << expBits) - 1);
    int32_t const man     = code & ((1 << manBits) - 1);
    double const  mag
        = exp == 0 ? std::ldexp(static_cast<double>(man) / (1 << manBits), 1 - bias)
                   : std::ldexp(1.0 + static_cast<double>(man) / (1 << manBits), exp - bias);
    return (code & 0x80) ? -mag : mag;
}

static bool fp8IsFinite(uint8_t code, MXFp8Kind kind)
{
    return kind == MXFp8Kind::E4M3 ? (code & 0x7F) != 0x7F : (code & 0x7C) != 0x7C;
}

// Brute-force nearest finite code to the target, ties to the even code, keeping the sign
// of the original code.
static uint8_t nearestFp8Code(double target, uint8_t signSource, MXFp8Kind kind)
{
    uint8_t const sign   = signSource & 0x80;
    double const  goal   = std::fabs(target);
    uint8_t       best   = sign;
    double        bestEr = std::numeric_limits<double>::infinity();
    for(int32_t c = 0; c < 128; ++c)
    {
        if(!fp8IsFinite(static_cast<uint8_t>(c), kind))
            continue;
        double const err = std::fabs(fp8Value(static_cast<uint8_t>(c), kind) - goal);
        if(err < bestEr || (err == bestEr && c % 2 == 0))
        {
            best   = sign | static_cast<uint8_t>(c);
            bestEr = err;
        }
    }
    return best;
}

static uint8_t expectedRequantizedCode(uint8_t code, int32_t delta, MXFp8Kind kind)
{
    if(!fp8IsFinite(code, kind))
        return code;
    return nearestFp8Code(std::ldexp(fp8Value(code, kind), -delta), code, kind);
}

static std::vector<MXFp8Kind> const fp8Kinds{MXFp8Kind::E4M3, MXFp8Kind::E5M2};

TEST(RequantizeMXFp8, CodeMatchesNearestValueForEveryCodeAndShift)
{
    using TensileLite::Client::detail::requantizeMXFp8Code;
    for(MXFp8Kind kind : fp8Kinds)
        for(int32_t delta = 0; delta <= 30; ++delta)
            for(int32_t c = 0; c < 256; ++c)
            {
                uint8_t const code = static_cast<uint8_t>(c);
                EXPECT_EQ(requantizeMXFp8Code(code, delta, kind),
                          expectedRequantizedCode(code, delta, kind))
                    << "kind=" << static_cast<int32_t>(kind) << " delta=" << delta << " code=" << c;
            }
}

// Hand-computed anchors for the brute-force oracle above, which the full sweep trusts.
TEST(RequantizeMXFp8, AShiftOfOneExactlyHalvesNormalValues)
{
    using TensileLite::Client::detail::requantizeMXFp8Code;
    // 1.0 is 0x38 in E4M3 and 0x3C in E5M2; half of it is one exponent step lower.
    EXPECT_EQ(requantizeMXFp8Code(0x38, 1, MXFp8Kind::E4M3), 0x30);
    EXPECT_EQ(requantizeMXFp8Code(0xB8, 1, MXFp8Kind::E4M3), 0xB0);
    EXPECT_EQ(requantizeMXFp8Code(0x3C, 1, MXFp8Kind::E5M2), 0x38);
}

// Own scales of a 5-row free dimension with 2-row tiles and three K blocks (the last one
// partial). The byte-wise tile maximum makes a NaN scale win its tile: row 2 has a NaN scale
// at K block 0, so tile 1 is NaN there and rows 2 and 3 are skipped; row 4 is alone in tile 2
// with a NaN scale at K block 2, so it is skipped there. Elsewhere rows below the tile maximum
// (such as row 0 in tile 0) are re-quantized.
static constexpr size_t  reqFree = 5, reqTile = 2, reqKExtent = 70, reqBlock = 32, reqBlocks = 3;
static constexpr uint8_t ownScales[reqFree][reqBlocks]
    = {{120, 127, 100}, {125, 127, 130}, {0xFF, 127, 127}, {127, 126, 129}, {110, 127, 0xFF}};

// The tile scale a caller (downsampleMXScaleFreeDim) writes: the byte-wise group maximum.
static uint8_t tileScaleOf(size_t tile, size_t kb)
{
    uint8_t best = 0;
    for(size_t f = tile * reqTile; f < std::min(reqFree, (tile + 1) * reqTile); ++f)
        best = std::max(best, ownScales[f][kb]);
    return best;
}

// Runs the row-level function on a padded buffer and checks every byte against the
// brute-force expectation computed from the plain (f, k) indices.
static void checkRequantizeRowLevel(bool kFast, MXFp8Kind kind)
{
    using TensileLite::Client::detail::requantizeMXFp8ToTileScales;
    constexpr size_t tiles  = (reqFree + reqTile - 1) / reqTile;
    size_t const     stride = kFast ? reqKExtent + 9 : reqFree + 3;
    size_t const     bytes  = kFast ? reqFree * stride : reqKExtent * stride;
    auto dataAt = [&](size_t f, size_t k) { return kFast ? f * stride + k : k * stride + f; };

    std::vector<uint8_t> data(bytes, 0xA5);
    for(size_t f = 0; f < reqFree; ++f)
        for(size_t k = 0; k < reqKExtent; ++k)
            data[dataAt(f, k)] = static_cast<uint8_t>((f * 37 + k * 11 + 5) & 0xFF);

    std::vector<uint8_t> own(reqFree * reqBlocks), tile(tiles * reqBlocks);
    for(size_t f = 0; f < reqFree; ++f)
        for(size_t kb = 0; kb < reqBlocks; ++kb)
            own[kFast ? f * reqBlocks + kb : kb * reqFree + f] = ownScales[f][kb];
    for(size_t t = 0; t < tiles; ++t)
        for(size_t kb = 0; kb < reqBlocks; ++kb)
            tile[kFast ? t * reqBlocks + kb : kb * tiles + t] = tileScaleOf(t, kb);

    std::vector<uint8_t> const original = data;
    requantizeMXFp8ToTileScales(data.data(),
                                stride,
                                own.data(),
                                tile.data(),
                                reqFree,
                                reqKExtent,
                                reqBlock,
                                reqTile,
                                kFast,
                                kind);

    std::vector<uint8_t> expected = original;
    for(size_t f = 0; f < reqFree; ++f)
        for(size_t k = 0; k < reqKExtent; ++k)
        {
            int32_t const o = ownScales[f][k / reqBlock];
            int32_t const t = tileScaleOf(f / reqTile, k / reqBlock);
            // A NaN scale on either side leaves the row's codes as they are.
            if(o == 0xFF || t == 0xFF)
                continue;
            expected[dataAt(f, k)] = expectedRequantizedCode(original[dataAt(f, k)], t - o, kind);
        }
    EXPECT_EQ(data, expected) << "kFast=" << kFast << " kind=" << static_cast<int32_t>(kind);
    EXPECT_NE(data, original) << "the fixture must contain a row that changes";
}

TEST(RequantizeMXFp8, RowLevelFollowsTheTileScaleInBothLayouts)
{
    for(MXFp8Kind kind : fp8Kinds)
        for(bool kFast : {true, false})
            checkRequantizeRowLevel(kFast, kind);
}

// The 2D free-tile scale init on the gfx1250 host layout (K-contiguous A, free tiles of 32):
// rows whose own scale lost to the tile maximum hold the codes that keep their generated value.
// The free-block-1 run is the reference: it draws the same seeded data and scales as the tiled
// run, before the tile scale replaces them.
namespace
{
    struct MXOperandAFp8
    {
        TensorDescriptor     scaleDesc;
        std::vector<uint8_t> scale;
        TensorDescriptor     dataDesc;
        std::vector<uint8_t> data;
    };
}

static MXOperandAFp8 initGfx1250OperandA(size_t M, size_t N, size_t K, size_t batch, int freeBlockA)
{
    auto args = makeMXLaunchArgs({{M, N, batch, K}});
    setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
    setOption(args, "mx-a-free-block", freeBlockA);
    setOption(args, "verify-upload-skip", true);
    TensileLite::Client::ClientProblemFactory factory(args);
    useGfx1250ScaleDescriptors(factory);
    MXReuseProbe init(args, factory);
    init.useGfx1250ScaleLayout(); // host transform only; no architecture-specific kernel runs
    auto*               problem = factory.problems()[0].get();
    auto const&         gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
    ContractionSolution solution;
    setMXSolution(solution, 1, 128);
    init.preProblem(problem);
    init.prepareCPUInputs(problem);
    init.preSolution(&solution);
    init.prepareGPUInputs(problem);
    MXOperandAFp8 result{gemm.mxsa(),
                         init.canonicalBytes(ContractionProblemGemm::TENSOR::MXSA, gemm.mxsa()),
                         gemm.a(),
                         init.canonicalBytes(ContractionProblemGemm::TENSOR::A, gemm.a())};
    init.postSolution();
    init.postProblem();
    return result;
}

TEST(RequantizeMXFp8, InitMXScaleARequantizesRowsBelowTheTileScale)
{
    SKIP_IF_NO_DEVICE();
    size_t const M = 100, N = 64, K = 224, batch = 2, tile = 32;
    size_t const kBlocks = TensileLite::CeilDivide(K, static_cast<size_t>(32));

    MXOperandAFp8 const flat  = initGfx1250OperandA(M, N, K, batch, /*freeBlockA=*/1);
    MXOperandAFp8 const tiled = initGfx1250OperandA(M, N, K, batch, static_cast<int>(tile));

    auto flatScale = [&](size_t b, size_t m, size_t kb) -> int32_t {
        return flat.scale[b * flat.scaleDesc.strides()[2] + m * flat.scaleDesc.strides()[1]
                          + kb * flat.scaleDesc.strides()[0]];
    };
    auto dataAt = [](MXOperandAFp8 const& op, size_t b, size_t m, size_t k) {
        return b * op.dataDesc.strides()[2] + m * op.dataDesc.strides()[1]
               + k * op.dataDesc.strides()[0];
    };

    size_t changed = 0;
    for(size_t b = 0; b < batch; ++b)
        for(size_t m = 0; m < M; ++m)
            for(size_t kb = 0; kb < kBlocks; ++kb)
            {
                int32_t tileScale = 0;
                for(size_t g = m / tile * tile; g < std::min(M, m / tile * tile + tile); ++g)
                    tileScale = std::max(tileScale, flatScale(b, g, kb));
                int32_t const delta = tileScale - flatScale(b, m, kb);
                for(size_t k = kb * 32; k < (kb + 1) * 32; ++k)
                {
                    uint8_t const original = flat.data[dataAt(flat, b, m, k)];
                    uint8_t const actual   = tiled.data[dataAt(tiled, b, m, k)];
                    ASSERT_EQ(actual, expectedRequantizedCode(original, delta, MXFp8Kind::E4M3))
                        << "b=" << b << " m=" << m << " k=" << k;
                    changed += actual != original;
                }
            }
    EXPECT_GT(changed, 0u) << "no row had a scale below its tile maximum";
}

// ---------------------------------------------------------------------------
//  Swizzled operand (SwizzleTensorA/B): K block per architecture, K padding,
//  allocation size and the host-side staging into [nO, kO, kM, nI, kI].
// ---------------------------------------------------------------------------
namespace
{
    using TensileLite::Client::detail::calculateKforSwizzling;
    using TensileLite::Client::detail::getSwizzledTensorNumAllocatedElements;
    using TensileLite::Client::detail::stageSwizzledTensor;
    using TensileLite::Client::detail::swizzleStageGeometry;
    using TensileLite::Client::detail::swizzledPaddedKUnit;
    using TensileLite::Client::detail::swizzledKPadsTo64Bytes;

    constexpr size_t kMi = 16; // swizzled free-dimension block (MiM / MiN)

    // Element (n, k) of a [N, K] row-major operand with leading dimension ld and batch stride bs.
    uint8_t srcByte(size_t b, size_t n, size_t k, size_t ld, size_t bs)
    {
        return uint8_t(1 + (b * bs + n * ld + k) % 251);
    }

    struct SwizzleCase
    {
        rocisa::DataType dtype;
        size_t           bytes; // element bytes (whole bytes only)
        size_t           k, n, batches, ld, bs;
    };

    // Stage a descriptor of dtype with the source filled by srcByte and return the staged bytes.
    std::vector<uint8_t> stageCase(const SwizzleCase& c, bool padTo64Bytes, size_t& padK)
    {
        // The kernel sees [K, free, batch]: dim0 = K (fastest).
        TensorDescriptor desc("a", c.dtype, {c.k, c.n, c.batches}, {1, c.ld, c.bs});
        const auto       g = swizzleStageGeometry(desc, padTo64Bytes);
        padK               = g.paddedShape[1];

        std::vector<uint8_t> src(((c.batches - 1) * c.bs + (c.n - 1) * c.ld + c.k) * c.bytes, 0);
        for(size_t b = 0; b < c.batches; ++b)
            for(size_t n = 0; n < c.n; ++n)
                for(size_t k = 0; k < c.k; ++k)
                    for(size_t j = 0; j < c.bytes; ++j)
                        src[(b * c.bs + n * c.ld + k) * c.bytes + j]
                            = uint8_t(srcByte(b, n, k, c.ld, c.bs) + j);

        auto                 staged = stageSwizzledTensor(desc, src.data(), g);
        std::vector<uint8_t> out(staged.getNumBytes());
        std::memcpy(out.data(), staged.as<void>(), out.size());
        return out;
    }

    // Independent model of the host layout for 1-byte elements: [nO, kO, kM, nI, kI] with a
    // 16-byte kI block, kM = 2 lane groups (gfx1250 32 B swz granule) over a padK-wide row.
    size_t swizzledOffset(size_t n, size_t k, size_t padK)
    {
        const size_t nO = n / kMi, nI = n % kMi;
        const size_t kBlock = k / 16, kI = k % 16;
        const size_t kO = kBlock / 2, kM = kBlock % 2;
        const size_t KO = padK / 32;
        return (((nO * KO + kO) * 2 + kM) * kMi + nI) * 16 + kI;
    }
} // namespace

TEST(SwizzledPaddedK, Gfx942KeepsItsSwizzleKBlock)
{
    EXPECT_EQ(swizzledPaddedKUnit(64, 1.0f, false), 64u);
    EXPECT_EQ(swizzledPaddedKUnit(32, 2.0f, false), 32u);
    EXPECT_EQ(swizzledPaddedKUnit(128, 0.5f, false), 128u);
}

TEST(SwizzledPaddedK, Gfx1250PadsToSixtyFourBytes)
{
    EXPECT_EQ(swizzledPaddedKUnit(32, 1.0f, true), 64u);  // F8: 32 B swizzle block -> 64 elements
    EXPECT_EQ(swizzledPaddedKUnit(16, 2.0f, true), 32u);  // BF16
    EXPECT_EQ(swizzledPaddedKUnit(64, 0.5f, true), 128u); // F4: byte-packed, 64 B = 128 elements
    EXPECT_EQ(swizzledPaddedKUnit(256, 1.0f, true), 256u) << "a larger block is never narrowed";
}

TEST(SwizzledPaddedK, FollowsTheSwizzlePathOfTheKernel)
{
    // Only the subtile swizzle of F4 (gfx950 MXF4) pads K to its 32-byte block; every other swizzle
    // path (TDM, classic) and every other type pads to 64 bytes.
    EXPECT_FALSE(swizzledKPadsTo64Bytes(rocisa::DataType::Float4, true));
    EXPECT_TRUE(swizzledKPadsTo64Bytes(rocisa::DataType::Float4, false));
    for(auto dtype : {rocisa::DataType::Float8, rocisa::DataType::BFloat8, rocisa::DataType::Int8,
                      rocisa::DataType::BFloat16, rocisa::DataType::Half})
    {
        EXPECT_TRUE(swizzledKPadsTo64Bytes(dtype, true)) << int(dtype);
        EXPECT_TRUE(swizzledKPadsTo64Bytes(dtype, false)) << int(dtype);
    }

    // F4, K = 40 elements (20 B): 64 elements (32 B) for the subtile swizzle, 128 (64 B) otherwise.
    TensorDescriptor desc("a", rocisa::DataType::Float4, {40, 16, 1});
    EXPECT_EQ(swizzleStageGeometry(desc, swizzledKPadsTo64Bytes(rocisa::DataType::Float4, true))
                  .paddedShape[1],
              32u);
    EXPECT_EQ(swizzleStageGeometry(desc, swizzledKPadsTo64Bytes(rocisa::DataType::Float4, false))
                  .paddedShape[1],
              64u);
}

TEST(SwizzledKBlock, IsTheSameOnEveryArchitecture)
{
    // One K block per data type everywhere (the gfx942 one): gfx1250 only differs in how K is padded,
    // and the flattened (kO, kM) index makes the staged bytes independent of the block size.
    struct Row
    {
        rocisa::DataType dtype;
        size_t           mik;
    };
    const Row rows[] = {{rocisa::DataType::Half, 16},
                        {rocisa::DataType::BFloat16, 16},
                        {rocisa::DataType::Int8, 32},
                        {rocisa::DataType::Float8, 32},
                        {rocisa::DataType::BFloat8, 32},
                        {rocisa::DataType::Float4, 32}};
    for(const auto& r : rows)
    {
        size_t MiK = 0, MiKv = 0, PackK = 0;
        calculateKforSwizzling(r.dtype, MiK, MiKv, PackK);
        EXPECT_EQ(MiK, r.mik) << int(r.dtype);
    }
    size_t MiK = 0, MiKv = 0, PackK = 0;
    EXPECT_THROW(calculateKforSwizzling(rocisa::DataType::None, MiK, MiKv, PackK),
                 std::runtime_error);
}

TEST(SwizzledAllocation, SameWithAndWithoutThe64ByteKPaddingForEveryK)
{
    // 1- and 2-byte types: the swizzle K block is already 64 bytes, so padding K to 64 bytes (gfx1250)
    // changes nothing. (F4 is the exception: gfx942/gfx950 keep their 32-byte padding, see the F4 test.)
    for(auto dtype : {rocisa::DataType::Float8, rocisa::DataType::BFloat16, rocisa::DataType::Half,
                      rocisa::DataType::Int8})
    {
        for(size_t k = 1; k <= 300; k += 7)
        {
            TensorDescriptor desc("a", dtype, {k, 20, 1});
            size_t           MiK = 0, MiKv = 0, PackK = 0;
            calculateKforSwizzling(dtype, MiK, MiKv, PackK);
            EXPECT_EQ(getSwizzledTensorNumAllocatedElements(desc, kMi, MiK, PackK, false),
                      getSwizzledTensorNumAllocatedElements(desc, kMi, MiK, PackK, true))
                << int(dtype) << " K=" << k;
        }
    }
}

TEST(SwizzledAllocation, PadsFreeDimAndKAndHonoursTheBatchStride)
{
    size_t MiK = 0, MiKv = 0, PackK = 0;
    calculateKforSwizzling(rocisa::DataType::Float8, MiK, MiKv, PackK);
    // K=100 -> 128, N=20 -> 32: one batch is 4096 elements.
    EXPECT_EQ(getSwizzledTensorNumAllocatedElements(
                  TensorDescriptor("a", rocisa::DataType::Float8, {100, 20, 1}), kMi, MiK, PackK, true),
              4096u);
    // Batched, dense: batches follow each other.
    EXPECT_EQ(getSwizzledTensorNumAllocatedElements(
                  TensorDescriptor("a", rocisa::DataType::Float8, {100, 20, 3}, {1, 100, 2000}),
                  kMi, MiK, PackK, true),
              std::max<size_t>(4096 * 3, 2000 * 2 + 4096));
    // A batch stride wider than the padded batch is kept (the kernel steps by it).
    EXPECT_EQ(getSwizzledTensorNumAllocatedElements(
                  TensorDescriptor("a", rocisa::DataType::Float8, {100, 20, 3}, {1, 100, 8192}),
                  kMi, MiK, PackK, true),
              8192u * 2 + 4096);
}

TEST(SwizzledStaging, Gfx1250MatchesTheHostLayoutModel)
{
    for(size_t k : {size_t(32), size_t(33), size_t(64), size_t(100), size_t(200)})
    {
        for(size_t n : {size_t(16), size_t(20), size_t(40)})
        {
            SwizzleCase c{rocisa::DataType::Float8, 1, k, n, 1, k, 0};
            size_t      padK = 0;
            auto        out  = stageCase(c, true, padK);
            ASSERT_EQ(padK % 64, 0u) << "K is padded to 64 bytes";
            ASSERT_GE(padK, k);
            const size_t paddedN = (n + kMi - 1) / kMi * kMi;
            ASSERT_EQ(out.size(), paddedN * padK);
            std::vector<uint8_t> expect(out.size(), 0);
            for(size_t r = 0; r < n; ++r)
                for(size_t kk = 0; kk < k; ++kk)
                    expect[swizzledOffset(r, kk, padK)] = srcByte(0, r, kk, k, 0);
            EXPECT_EQ(out, expect) << "K=" << k << " N=" << n;
        }
    }
}

TEST(SwizzledStaging, IdenticalBytesWithAndWithoutThe64ByteKPadding)
{
    // gfx942 swizzles in 64-byte K blocks, gfx1250 kernels read 32-byte ones; flattening (kO, kM) gives
    // the same bytes once K is padded the same way, and for the 1- and 2-byte types the swizzle K block
    // is already 64 B, so the 64-byte padding flag (gfx1250) changes nothing.
    struct Row
    {
        rocisa::DataType dtype;
        size_t           bytes;
    };
    for(const Row r : {Row{rocisa::DataType::Float8, 1}, Row{rocisa::DataType::BFloat8, 1},
                       Row{rocisa::DataType::Int8, 1}, Row{rocisa::DataType::BFloat16, 2},
                       Row{rocisa::DataType::Half, 2}})
    {
        for(size_t k : {size_t(40), size_t(64), size_t(150), size_t(256)})
        {
            SwizzleCase c{r.dtype, r.bytes, k, 24, 1, k, 0};
            size_t      pad942 = 0, pad1250 = 0;
            auto        a = stageCase(c, false, pad942);
            auto        b = stageCase(c, true, pad1250);
            EXPECT_EQ(pad942, pad1250) << int(r.dtype) << " K=" << k;
            EXPECT_EQ(a, b) << int(r.dtype) << " K=" << k;
        }
    }
}

TEST(SwizzledStaging, BatchesSitAtTheSourceBatchStrideAndKeepTheLeadingDimension)
{
    // ld (160) > K (100) and a batch stride wider than one padded batch (128 * 32 = 4096).
    SwizzleCase c{rocisa::DataType::Float8, 1, 100, 20, 3, 160, 5000};
    size_t      padK = 0;
    auto        out  = stageCase(c, true, padK);
    ASSERT_EQ(padK, 128u);
    ASSERT_EQ(out.size(), 2 * 5000u + 32 * 128u);
    for(size_t b = 0; b < c.batches; ++b)
        for(size_t n = 0; n < c.n; ++n)
            for(size_t k = 0; k < c.k; ++k)
                ASSERT_EQ(out[b * c.bs + swizzledOffset(n, k, padK)], srcByte(b, n, k, c.ld, c.bs))
                    << "b=" << b << " n=" << n << " k=" << k;
    // The gap between one batch's padded data and the next batch is zero.
    for(size_t i = 32 * 128; i < 5000; ++i)
        ASSERT_EQ(out[i], 0) << i;
}

TEST(SwizzledStaging, TwoByteElementsUseSixteenByteKBlocks)
{
    // BF16: one 16-byte block is 8 elements; K pads to 32 elements (64 B).
    TensorDescriptor desc("a", rocisa::DataType::BFloat16, {20, 16, 1}); // K=20, N=16
    const auto       g = swizzleStageGeometry(desc, true);
    EXPECT_EQ(g.paddedShape[0], 16u);
    EXPECT_EQ(g.paddedShape[1], 32u);
    EXPECT_EQ(g.totalNative, 16u * 32u);
    EXPECT_FALSE(g.isSubByte);
}

TEST(SwizzledStaging, SubByteElementsStageAsBytes)
{
    // F4 is staged as packed bytes. K=40 elements = 20 bytes: gfx1250 pads K to 64 bytes
    // (128 elements), gfx942/gfx950 keep their 32-byte padding (64 elements).
    TensorDescriptor desc("a", rocisa::DataType::Float4, {40, 16, 1});
    const auto       g1250 = swizzleStageGeometry(desc, true);
    const auto       g942  = swizzleStageGeometry(desc, false);
    EXPECT_TRUE(g1250.isSubByte);
    EXPECT_EQ(g1250.effUnrolled, 20u);
    EXPECT_EQ(g1250.paddedShape[1], 64u);
    EXPECT_EQ(g942.paddedShape[1], 32u);
    EXPECT_EQ(g1250.totalNative, 16u * 128u) << "native elements: 16 rows x 64 B x 2";
    EXPECT_EQ(g942.totalNative, 16u * 64u);

    // With K already a whole 64 bytes the two stage the same bytes.
    TensorDescriptor full("a", rocisa::DataType::Float4, {128, 16, 1});
    const auto       f1250 = swizzleStageGeometry(full, true);
    const auto       f942  = swizzleStageGeometry(full, false);
    EXPECT_EQ(f1250.totalNative, f942.totalNative);
    std::vector<uint8_t> src(16 * 64);
    for(size_t i = 0; i < src.size(); ++i)
        src[i] = uint8_t(1 + i % 251);
    auto a = stageSwizzledTensor(full, src.data(), f1250);
    auto b = stageSwizzledTensor(full, src.data(), f942);
    ASSERT_EQ(a.getNumBytes(), b.getNumBytes());
    EXPECT_EQ(std::memcmp(a.as<void>(), b.as<void>(), a.getNumBytes()), 0);
}

TEST(SwizzledStaging, RejectsAStrideThatCannotHoldAPaddedBatch)
{
    // One padded batch is 4096 elements, but the batches are only 2000 apart: the kernel would step
    // into the previous batch's data.
    TensorDescriptor desc("a", rocisa::DataType::Float8, {100, 20, 3}, {1, 100, 2000});
    try
    {
        swizzleStageGeometry(desc, true);
        FAIL() << "expected the batch stride check to throw";
    }
    catch(const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("batch stride 2000 is smaller"), std::string::npos)
            << e.what();
    }
    // A single batch has no stride to violate.
    TensorDescriptor one("a", rocisa::DataType::Float8, {100, 20, 1}, {1, 100, 2000});
    EXPECT_NO_THROW(swizzleStageGeometry(one, true));
}

TEST(SwizzledStaging, RejectsAnUnpackedSubByteLeadingDimension)
{
    TensorDescriptor desc("a", rocisa::DataType::Float4, {64, 16, 1}, {1, 80, 0});
    EXPECT_THROW(swizzleStageGeometry(desc, true), std::runtime_error);
}

#endif // HIPBLASLT_ENABLE_MXDATAGENERATOR

// =============================================================================
//   Non-MX tensor-swizzle and fast-path tests.
//   These compile independently of HIPBLASLT_ENABLE_MXDATAGENERATOR.
//   Shared helpers (readDevice, TimingCapture, hasSlowPath, SwizzleFastPathProbe,
//   makeSwizzleTestArgs) are defined above.
// =============================================================================

// Regression: a multi-problem config where problem 2 revisits problem 0's
// tensor A geometry with regenerated source data.
TEST(DataInitializationSwizzleFastPath, GeometryRevisitWithRegeneratedDataNonMX)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    auto args = makeSwizzleTestArgs({{256, 128, 1, 256}, {384, 128, 1, 256}, {256, 192, 1, 256}},
                                     /*swizzleA=*/true, /*swizzleB=*/false);
    setOption(args, "init-c", TensileLite::Client::InitMode::SerialDim0);
    TensileLite::Client::ClientProblemFactory factory(args);
    DataInitialization                        dataInit(args, factory);

    ContractionSolution solution;

    std::vector<std::vector<uint8_t>> gpuA(3);
    for(size_t pi = 0; pi < 3; ++pi)
    {
        auto*       problem = factory.problems()[pi].get();
        auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
        dataInit.preProblem(problem);
        dataInit.prepareCPUInputs(problem);
        dataInit.preSolution(&solution);
        auto const  inputs = dataInit.prepareGPUInputs(problem);
        auto const* gi     = dynamic_cast<TensileLite::ContractionInputs const*>(inputs.get());
        gpuA[pi] = readDevice(gi->a, gemm.a().totalAllocatedBytes());
        dataInit.postSolution();
        dataInit.postProblem();
    }

    ASSERT_EQ(gpuA[0].size(), gpuA[2].size());
    EXPECT_NE(gpuA[0], gpuA[2])
        << "problem 0 and 2 share A geometry but have different source data; "
           "GPU bytes must differ";
}

// Regression: two DataInitialization instances with identical geometry and
// different source data, processed sequentially.
TEST(DataInitializationSwizzleFastPath, MultiInstanceSameGeometryDifferentDataNonMX)
{
    using TensileLite::Client::detail::stageSwizzledTensor;
    using TensileLite::Client::detail::swizzleStageGeometry;
    using Tensor = ContractionProblemGemm::TENSOR;

    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    const bool padTo64 = true;

    // Deterministic, distinct, non-uniform inputs: instance 0 uses SerialIdx,
    // instance 1 uses Trig (cos). Both are reproducible and produce different
    // bytes for the same geometry.
    auto makeInstance = [&](TensileLite::Client::InitMode initB) {
        auto args = makeSwizzleTestArgs({{128, 128, 1, 256}}, false, true);
        setOption(args, "init-b", initB);
        auto factory = std::make_shared<TensileLite::Client::ClientProblemFactory>(args);
        auto init    = std::make_shared<SwizzleFastPathProbe>(args, *factory);
        return std::make_tuple(std::move(args), std::move(factory), std::move(init));
    };

    auto [args0, factory0, init0] = makeInstance(TensileLite::Client::InitMode::SerialIdx);
    auto [args1, factory1, init1] = makeInstance(TensileLite::Client::InitMode::TrigCos);

    ContractionSolution solution;

    // Call preProblem() on both instances before preparing either —
    // matching the actual MetaRunListener lifecycle where
    // listeners.preProblem() iterates all listeners before any
    // device prepares GPU inputs.
    auto* problem0 = factory0->problems()[0].get();
    auto* problem1 = factory1->problems()[0].get();
    init0->preProblem(problem0);
    init1->preProblem(problem1);

    // Helper: prepare + verify one instance's GPU bytes against expected staging.
    auto prepareAndVerify = [&](auto& init, auto& factory, char const* label)
        -> std::vector<uint8_t>
    {
        auto*       problem = factory->problems()[0].get();
        auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
        init->prepareCPUInputs(problem);
        init->preSolution(&solution);
        auto const  inputs = init->prepareGPUInputs(problem);
        auto const* gi     = dynamic_cast<TensileLite::ContractionInputs const*>(inputs.get());
        auto const  geom   = swizzleStageGeometry(gemm.b(), padTo64);
        auto gpu = readDevice(gi->b, geom.totalNative
                                     * static_cast<size_t>(gemm.b().elementBytes()));

        // Compare against this instance's own expected staging.
        auto expected = stageSwizzledTensor(gemm.b(), init->cpuSource(Tensor::B), geom);
        auto const* expectedPtr = static_cast<uint8_t const*>(expected.template as<void>());
        std::vector<uint8_t> expectedBytes(expectedPtr, expectedPtr + expected.getNumBytes());
        EXPECT_EQ(gpu, expectedBytes)
            << label << ": GPU bytes must match this instance's expected staging";

        // Also verify on subsequent fast-path reuse.
        init->preSolution(&solution);
        auto const  inputs2 = init->prepareGPUInputs(problem);
        auto const* gi2     = dynamic_cast<TensileLite::ContractionInputs const*>(inputs2.get());
        auto gpu2 = readDevice(gi2->b, geom.totalNative
                                       * static_cast<size_t>(gemm.b().elementBytes()));
        EXPECT_EQ(gpu2, expectedBytes)
            << label << ": fast-path reuse must preserve correct bytes";

        init->postSolution();
        init->postProblem();
        return gpu;
    };

    auto gpu0 = prepareAndVerify(init0, factory0, "instance 0");
    auto gpu1 = prepareAndVerify(init1, factory1, "instance 1");

    // Deterministic different inits must produce different swizzled bytes.
    ASSERT_EQ(gpu0.size(), gpu1.size());
    EXPECT_NE(gpu0, gpu1)
        << "two instances with deterministic different data must produce "
           "different GPU bytes";
}

// When a solution changes useSubtileImpl, the K-padding of the swizzled
// Float4 tensor layout changes (32 B vs 64 B).
TEST(DataInitializationSwizzleFastPath, SubtileChangeForcesTensorSwizzleSlowPathNonMX)
{
    using TensileLite::Client::detail::stageSwizzledTensor;
    using TensileLite::Client::detail::swizzleStageGeometry;
    using TensileLite::Client::detail::swizzledKPadsTo64Bytes;

    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    auto args = makeMinimalClientArgs(0);
    setOption(args, "type", rocisa::DataType::Float4);
    setOption(args, "a-type", rocisa::DataType::Float4);
    setOption(args, "b-type", rocisa::DataType::Float4);
    setOption(args, "c-type", rocisa::DataType::BFloat16);
    setOption(args, "d-type", rocisa::DataType::BFloat16);
    setOption(args, "problem-size", std::vector<std::vector<size_t>>{{32, 32, 1, 64}});
    setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
    setOption(args, "swizzle-tensor-a", true);
    setOption(args, "swizzle-tensor-b", true);
    for(auto const* name : {"init-a", "init-b"})
        setOption(args, name, TensileLite::Client::InitMode::RandomNarrow);
    TensileLite::Client::ClientProblemFactory factory(args);
    SwizzleFastPathProbe                      dataInit(args, factory);
    auto* problem = factory.problems()[0].get();
    auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*problem);

    TimingCapture capture(true);

    auto readTensorA = [&](std::shared_ptr<TensileLite::ProblemInputs> const& inputs,
                           bool padTo64) -> std::pair<std::vector<uint8_t>, std::vector<uint8_t>>
    {
        auto const* gi = dynamic_cast<TensileLite::ContractionInputs const*>(inputs.get());
        auto const  geom     = swizzleStageGeometry(gemm.a(), padTo64);
        auto        expected = stageSwizzledTensor(gemm.a(), dataInit.cpuSource(0), geom);
        auto        got      = readDevice(gi->a, expected.getNumBytes());
        auto const* ep = static_cast<uint8_t const*>(expected.template as<void>());
        return {std::move(got), {ep, ep + expected.getNumBytes()}};
    };

    ContractionSolution noSubtile;
    noSubtile.sizeMapping.useSubtileImpl = false;
    ContractionSolution withSubtile;
    withSubtile.sizeMapping.useSubtileImpl = true;

    ASSERT_TRUE(swizzledKPadsTo64Bytes(rocisa::DataType::Float4, false));
    ASSERT_FALSE(swizzledKPadsTo64Bytes(rocisa::DataType::Float4, true));

    dataInit.preProblem(problem);
    dataInit.preSolution(&noSubtile);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs0 = dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath());
    auto [gpu0, expected0] = readTensorA(inputs0, true);
    EXPECT_EQ(gpu0, expected0);
    dataInit.postSolution();

    dataInit.preSolution(&noSubtile);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath());
    dataInit.postSolution();

    dataInit.preSolution(&withSubtile);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs1 = dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath());
    auto [gpu1, expected1] = readTensorA(inputs1, false);
    EXPECT_EQ(gpu1, expected1);
    dataInit.postSolution();

    EXPECT_NE(gpu0, gpu1);

    dataInit.preSolution(&withSubtile);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath());
    dataInit.postSolution();

    dataInit.preSolution(&noSubtile);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs2 = dataInit.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath());
    auto [gpu2, expected2] = readTensorA(inputs2, true);
    EXPECT_EQ(gpu2, expected0);
    dataInit.postSolution();

    dataInit.postProblem();
}

// Mode-1 rotation with output validation: D in slot 1 must be restored.
TEST(DataInitializationFastPath, RotationMode1OutputResetWithValidationNonMX)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    auto args = makeMinimalClientArgs(0);
    for(auto const* name : {"type", "a-type", "b-type", "c-type", "d-type",
                            "compute-input-type-A", "compute-input-type-B"})
        setOption(args, name, rocisa::DataType::Float);
    setOption(args, "problem-size", std::vector<std::vector<size_t>>{{16, 24, 1, 32}});
    setOption(args, "rotating-buffer-size", 2);
    setOption(args, "rotating-buffer-mode", 1);
    setOption(args, "num-elements-to-validate", -1);
    TensileLite::Client::ClientProblemFactory factory(args);
    UploadCacheProbe                          init(args, factory);
    auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);

    TimingCapture capture(true);

    init.prepareCPUInputs(problem);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs = init.prepareGPUInputs(problem);
    ASSERT_TRUE(hasSlowPath());

    auto rotated = init.prepareRotatingGPUOutput(3, &problem, inputs, nullptr);
    ASSERT_GE(rotated.size(), 2u);

    auto const* gi1 = dynamic_cast<TensileLite::ContractionInputs const*>(rotated[1].get());
    ASSERT_NE(gi1, nullptr);
    size_t dBytes = problem.d().totalAllocatedBytes();
    auto   slot1Initial = readDevice(gi1->d, dBytes);

    std::vector<uint8_t> junk(dBytes, 0xCD);
    HIP_CHECK_EXC(hipMemcpy(const_cast<void*>(gi1->d), junk.data(), dBytes, hipMemcpyHostToDevice));

    TensileLite::Client::g_timingBuffer.clear();
    init.prepareGPUInputs(problem);
    EXPECT_TRUE(hasSlowPath());
    auto slot1Restored = readDevice(gi1->d, dBytes);
    EXPECT_EQ(slot1Restored, slot1Initial);
}

TEST(DataInitializationFastPath, RotationMode1FastPathWithoutValidationNonMX)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    auto args = makeMinimalClientArgs(0);
    for(auto const* name : {"type", "a-type", "b-type", "c-type", "d-type",
                            "compute-input-type-A", "compute-input-type-B"})
        setOption(args, name, rocisa::DataType::Float);
    setOption(args, "problem-size", std::vector<std::vector<size_t>>{{16, 24, 1, 32}});
    setOption(args, "rotating-buffer-size", 2);
    setOption(args, "rotating-buffer-mode", 1);
    setOption(args, "num-elements-to-validate", 0);
    TensileLite::Client::ClientProblemFactory factory(args);
    UploadCacheProbe                          init(args, factory);
    auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);

    TimingCapture capture(true);

    init.prepareCPUInputs(problem);
    TensileLite::Client::g_timingBuffer.clear();
    init.prepareGPUInputs(problem);
    ASSERT_TRUE(hasSlowPath());

    TensileLite::Client::g_timingBuffer.clear();
    init.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath());
}

TEST(DataInitializationFastPath, RotationMode1SingleSlotFastPathWithValidationNonMX)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    auto args = makeMinimalClientArgs(0);
    for(auto const* name : {"type", "a-type", "b-type", "c-type", "d-type",
                            "compute-input-type-A", "compute-input-type-B"})
        setOption(args, name, rocisa::DataType::Float);
    setOption(args, "problem-size", std::vector<std::vector<size_t>>{{512, 512, 1, 512}});
    setOption(args, "rotating-buffer-size", 1);
    setOption(args, "rotating-buffer-mode", 1);
    setOption(args, "num-elements-to-validate", -1);
    TensileLite::Client::ClientProblemFactory factory(args);
    UploadCacheProbe                          init(args, factory);
    auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);

    TimingCapture capture(true);

    init.prepareCPUInputs(problem);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs = init.prepareGPUInputs(problem);
    ASSERT_TRUE(hasSlowPath());

    auto rotated = init.prepareRotatingGPUOutput(3, &problem, inputs, nullptr);
    ASSERT_EQ(rotated.size(), 1u);

    auto const* gi0 = dynamic_cast<TensileLite::ContractionInputs const*>(rotated[0].get());
    ASSERT_NE(gi0, nullptr);
    size_t dBytes   = problem.d().totalAllocatedBytes();
    auto   dInitial = readDevice(gi0->d, dBytes);

    std::vector<uint8_t> junk(dBytes, 0xCD);
    HIP_CHECK_EXC(hipMemcpy(const_cast<void*>(gi0->d), junk.data(), dBytes, hipMemcpyHostToDevice));

    TensileLite::Client::g_timingBuffer.clear();
    init.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath());
    auto dRestored = readDevice(gi0->d, dBytes);
    EXPECT_EQ(dRestored, dInitial);
}

// Multi-slot pool capped to one active launch still uses fast path with validation.
// prepareRotatingGPUOutput may cap the slot count to 1 when maxRotatingBufferNum == 1,
// even if the pool was allocated for multiple slots.  With m_activeRotatingSlots == 1
// the rotation guard should NOT force the slow path.
TEST(DataInitializationFastPath, RotationMode1MultiSlotPoolCappedToOneActiveLaunchNonMX)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    // Large rotating buffer so the pool allocates multiple slots for this problem size.
    auto args = makeMinimalClientArgs(0);
    for(auto const* name : {"type", "a-type", "b-type", "c-type", "d-type",
                            "compute-input-type-A", "compute-input-type-B"})
        setOption(args, name, rocisa::DataType::Float);
    setOption(args, "problem-size", std::vector<std::vector<size_t>>{{64, 64, 1, 64}});
    // 1 MB rotating buffer; with ~49 KB per slot the pool allocates ~20 slots for this problem.
    setOption(args, "rotating-buffer-size", 1);
    setOption(args, "rotating-buffer-mode", 1);
    setOption(args, "num-elements-to-validate", -1);
    TensileLite::Client::ClientProblemFactory factory(args);
    UploadCacheProbe                          init(args, factory);
    auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);

    TimingCapture capture(true);

    // First call: slow path.
    init.prepareCPUInputs(problem);
    TensileLite::Client::g_timingBuffer.clear();
    auto inputs = init.prepareGPUInputs(problem);
    ASSERT_TRUE(hasSlowPath());

    // Cap to 1 active launch even though pool has many slots.
    auto rotated = init.prepareRotatingGPUOutput(1, &problem, inputs, nullptr);
    // rotated should have exactly 1 entry (the original).
    ASSERT_EQ(rotated.size(), 1u);

    // Second call: fast path expected because m_activeRotatingSlots == 1.
    TensileLite::Client::g_timingBuffer.clear();
    init.prepareGPUInputs(problem);
    EXPECT_FALSE(hasSlowPath()) << "Active slot count is 1; rotation guard must not force slow path";
}

// SwizzleTensorA/B: three-pass coverage (slow/fast/slow).
TEST(DataInitializationSwizzle, UploadsTheStagedLayoutForAAndBNonMX)
{
    using TensileLite::Client::detail::stageSwizzledTensor;
    using TensileLite::Client::detail::swizzleStageGeometry;

    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    const bool padTo64Bytes = true;

    auto args = makeSwizzleTestArgs({{48, 40, 1, 100}});
    TensileLite::Client::ClientProblemFactory factory(args);
    SwizzleFastPathProbe                      dataInit(args, factory);
    ContractionSolution                       solution;
    auto*       problem = factory.problems()[0].get();
    auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
    ASSERT_TRUE(gemm.swizzleTensorA());
    ASSERT_TRUE(gemm.swizzleTensorB());

    TimingCapture capture(true);

    auto verifyTensors = [&](TensileLite::ContractionInputs const* gemmInputs,
                             char const*                            label) {
        struct { int tensor; const void* device; TensorDescriptor const& desc; }
        const tensors[] = {{ContractionProblemGemm::TENSOR::A, gemmInputs->a, gemm.a()},
                           {ContractionProblemGemm::TENSOR::B, gemmInputs->b, gemm.b()}};
        for(auto const& t : tensors)
        {
            const auto geom     = swizzleStageGeometry(t.desc, padTo64Bytes);
            auto       expected = stageSwizzledTensor(t.desc, dataInit.cpuSource(t.tensor), geom);
            auto       got      = readDevice(t.device, expected.getNumBytes());
            EXPECT_EQ(std::memcmp(got.data(), expected.as<void>(), got.size()), 0)
                << "tensor " << t.tensor << " " << label;
        }
    };

    dataInit.preProblem(problem);
    dataInit.preSolution(&solution);
    {
        TensileLite::Client::g_timingBuffer.clear();
        auto const  inputs = dataInit.prepareGPUInputs(problem);
        EXPECT_TRUE(hasSlowPath());
        auto const* gi     = dynamic_cast<TensileLite::ContractionInputs const*>(inputs.get());
        ASSERT_NE(gi, nullptr);
        verifyTensors(gi, "pass 0 (staging miss)");
    }
    {
        TensileLite::Client::g_timingBuffer.clear();
        auto const  inputs = dataInit.prepareGPUInputs(problem);
        EXPECT_FALSE(hasSlowPath());
        auto const* gi     = dynamic_cast<TensileLite::ContractionInputs const*>(inputs.get());
        ASSERT_NE(gi, nullptr);
        verifyTensors(gi, "pass 1 (GPU fast path)");
    }
    dataInit.postSolution();
    dataInit.postProblem();

    dataInit.preProblem(problem);
    dataInit.preSolution(&solution);
    {
        TensileLite::Client::g_timingBuffer.clear();
        auto const  inputs = dataInit.prepareGPUInputs(problem);
        EXPECT_TRUE(hasSlowPath());
        auto const* gi     = dynamic_cast<TensileLite::ContractionInputs const*>(inputs.get());
        ASSERT_NE(gi, nullptr);
        verifyTensors(gi, "pass 2 (fresh staging after preProblem)");
    }
    dataInit.postSolution();
    dataInit.postProblem();
}

// Verify that the per-instance m_swizzleCache provides within-problem staging
// reuse and is correctly invalidated across problems.
TEST(DataInitializationSwizzleFastPath, StagingCacheReusesWithinProblemAndInvalidatesAcross)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "No HIP device";

    // Two problems with different A geometry (different M) but same swizzle config.
    // init-c=SerialDim0 forces data regeneration between problems.
    // verify-upload-skip=true forces the slow path for swizzled inputs, ensuring
    // copySwizzledToGPUBuffer is called and the cache is actually consulted.
    auto args = makeSwizzleTestArgs({{64, 32, 1, 128}, {128, 32, 1, 128}}, true, false);
    setOption(args, "init-c", TensileLite::Client::InitMode::SerialDim0);
    setOption(args, "verify-upload-skip", true);
    TensileLite::Client::ClientProblemFactory factory(args);
    SwizzleFastPathProbe                      dataInit(args, factory);

    TimingCapture capture(true);
    ContractionSolution solution;

    // Problem 0: first eval populates the cache via the slow path.
    auto* problem0 = factory.problems()[0].get();
    dataInit.preProblem(problem0);
    EXPECT_EQ(dataInit.swizzleCacheSize(), 0u) << "preProblem must clear the cache";
    dataInit.prepareCPUInputs(problem0);
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem0);
    EXPECT_TRUE(hasSlowPath()) << "first eval must take the slow path";
    EXPECT_GT(dataInit.swizzleCacheSize(), 0u) << "slow path must populate the cache";

    size_t cacheAfterFirst = dataInit.swizzleCacheSize();

    // Problem 0: second eval — verify-upload-skip forces the slow path for
    // swizzled inputs, so copySwizzledToGPUBuffer runs and consults the cache.
    dataInit.preSolution(&solution);
    TensileLite::Client::g_timingBuffer.clear();
    dataInit.prepareGPUInputs(problem0);
    EXPECT_TRUE(hasSlowPath()) << "verify-upload-skip must force slow path";
    EXPECT_EQ(dataInit.swizzleCacheSize(), cacheAfterFirst)
        << "within-problem reuse: cache size must not grow (staging reused)";
    dataInit.postSolution();
    dataInit.postProblem();

    // Problem 1: preProblem clears the cache; new problem populates it fresh.
    auto* problem1 = factory.problems()[1].get();
    dataInit.preProblem(problem1);
    EXPECT_EQ(dataInit.swizzleCacheSize(), 0u) << "preProblem must clear the cache";
    dataInit.prepareCPUInputs(problem1);
    dataInit.preSolution(&solution);
    dataInit.prepareGPUInputs(problem1);
    EXPECT_GT(dataInit.swizzleCacheSize(), 0u) << "new problem must repopulate";
    dataInit.postSolution();
    dataInit.postProblem();
}

// Maf1_0 fills element (i, j, b) of a padded 3 x 4 x 2 tensor (ld 5, batch stride 23) with
// sin (A) or cos (other tensors) of the logical index i + 3 * j + 12 * b, ScaleA/ScaleB with
// 0.5, and leaves the padding alone.
TEST(Maf1_0Init, LogicalIndexOverPaddedLayout)
{
    using TensileLite::Client::DataInitialization;
    std::vector<size_t> const sizes{3, 4, 2};
    std::vector<size_t> const strides{1, 5, 23};
    size_t const              allocated = 1 + 2 * 1 + 3 * 5 + 1 * 23;
    for(size_t tensor : {size_t(ContractionProblemGemm::TENSOR::A),
                         size_t(ContractionProblemGemm::TENSOR::B),
                         size_t(ContractionProblemGemm::TENSOR::C),
                         size_t(ContractionProblemGemm::TENSOR::SCALEA),
                         size_t(ContractionProblemGemm::TENSOR::SCALEB)})
    {
        SCOPED_TRACE("tensor " + std::to_string(tensor));
        std::vector<double> array(allocated, 42.0);
        DataInitialization::initArrayMaf1_0(array.data(), sizes, strides, tensor);
        std::vector<bool> written(allocated, false);
        for(size_t b = 0; b < 2; b++)
            for(size_t j = 0; j < 4; j++)
                for(size_t i = 0; i < 3; i++)
                {
                    double const x = double(i + 3 * j + 12 * b);
                    double const expected
                        = tensor == ContractionProblemGemm::TENSOR::A ? std::sin(x)
                          : tensor == ContractionProblemGemm::TENSOR::SCALEA
                                  || tensor == ContractionProblemGemm::TENSOR::SCALEB
                              ? 0.5
                              : std::cos(x);
                    size_t const offset = i + 5 * j + 23 * b;
                    EXPECT_EQ(array[offset], expected) << i << "," << j << "," << b;
                    written[offset] = true;
                }
        for(size_t k = 0; k < allocated; k++)
            if(!written[k])
                EXPECT_EQ(array[k], 42.0) << "padding " << k;
    }
}

// A zero-stride batch dimension shares one matrix across batches. Maf1_0 must write it once, with
// batch 0's values, rather than racing batches with different values into the same storage.
TEST(Maf1_0Init, BroadcastDimensionHoldsFirstBatch)
{
    using TensileLite::Client::DataInitialization;
    std::vector<size_t> const sizes{3, 4, 2};
    std::vector<size_t> const strides{1, 3, 0};
    for(int rep = 0; rep < 20; rep++)
    {
        std::vector<double> array(12, 42.0);
        DataInitialization::initArrayMaf1_0(
            array.data(), sizes, strides, ContractionProblemGemm::TENSOR::A);
        for(size_t k = 0; k < array.size(); k++)
            ASSERT_EQ(array[k], std::sin(double(k))) << "rep " << rep << ", element " << k;
    }
}

// Overlapping nonzero strides: with sizes {3, 4, 2} and strides {1, 3, 6} batch 1 starts inside
// batch 0, so indices 6 and 12 (and others) share an element. The fill must be deterministic, with
// the later logical index winning, not a race between OpenMP workers.
TEST(Maf1_0Init, OverlappingStridesKeepTheLastIndex)
{
    using TensileLite::Client::DataInitialization;
    std::vector<size_t> const sizes{3, 4, 2};
    std::vector<size_t> const strides{1, 3, 6};
    std::vector<double>       expected(18, 42.0);
    for(size_t idx = 0; idx < 24; idx++)
        expected[idx % 3 + (idx / 3) % 4 * 3 + idx / 12 * 6] = std::sin(double(idx));
    for(int rep = 0; rep < 20; rep++)
    {
        std::vector<double> array(18, 42.0);
        DataInitialization::initArrayMaf1_0(
            array.data(), sizes, strides, ContractionProblemGemm::TENSOR::A);
        ASSERT_EQ(array, expected) << "rep " << rep;
    }
}

// Each value is rounded once from double. sin(11446) = -0.923828140... lies just past the BF16
// midpoint -0.923828125, which is where rounding to float first lands (and would then tie to
// even, -0.921875).
TEST(Maf1_0Init, RoundsOnceFromDouble)
{
    using TensileLite::Client::DataInitialization;
    TensileLite::BFloat16 bf;
    DataInitialization::initArrayMaf1_0(&bf, {1}, {1}, ContractionProblemGemm::TENSOR::A);
    EXPECT_EQ(bf.data, 0x0000);
    std::vector<TensileLite::BFloat16> row(11447);
    DataInitialization::initArrayMaf1_0(
        row.data(), {row.size()}, {1}, ContractionProblemGemm::TENSOR::A);
    EXPECT_EQ(row[11446].data, 0xbf6d);
    EXPECT_EQ(float(row[1]), 0.83984375f); // sin(1) = 0.84147 -> 0x3f57

    // OCP E4M3: sin(1) -> 0.8125, sin(2) -> 0.9375; cos(0) = 1.
    std::vector<TensileLite::Float8> f8(3);
    DataInitialization::initArrayMaf1_0(f8.data(), {3}, {1}, ContractionProblemGemm::TENSOR::A);
    EXPECT_EQ(float(f8[1]), 0.8125f);
    EXPECT_EQ(float(f8[2]), 0.9375f);
    DataInitialization::initArrayMaf1_0(f8.data(), {3}, {1}, ContractionProblemGemm::TENSOR::B);
    EXPECT_EQ(float(f8[0]), 1.0f);

    std::vector<float> f32(2);
    DataInitialization::initArrayMaf1_0(f32.data(), {2}, {1}, ContractionProblemGemm::TENSOR::C);
    EXPECT_EQ(f32[1], static_cast<float>(std::cos(1.0)));
}

// Maf2_0 rounds each double draw once to BF16. The Double fill of the same tensor draws the same
// values, so every BF16 element must equal its double rounded to nearest even, computed here
// without going through float. About one draw in 2^17 lands where rounding to float first
// changes the result; 4M draws hit a few dozen, and must hit one or the check proves nothing.
TEST(Maf2_0Init, RoundsOnceToBF16)
{
    using TensileLite::Client::DataInitialization;
    size_t const                       n = size_t(1) << 22;
    std::vector<double>                d(n);
    std::vector<TensileLite::BFloat16> bf(n);
    DataInitialization::initArrayMaf2_0(d.data(), n, ContractionProblemGemm::TENSOR::A);
    DataInitialization::initArrayMaf2_0(bf.data(), n, ContractionProblemGemm::TENSOR::A);
    // Nearest even with 8 significant bits; dividing by a power of two is exact.
    auto bf16 = [](double v) {
        if(v == 0)
            return v;
        double const ulp = std::ldexp(1.0, std::ilogb(v) - 7);
        return std::nearbyint(v / ulp) * ulp;
    };
    size_t wrong = 0, viaFloatDiffers = 0;
    for(size_t k = 0; k < n; k++)
    {
        double const once = bf16(d[k]);
        if(static_cast<double>(float(bf[k])) != once)
            wrong++;
        if(bf16(static_cast<float>(d[k])) != once)
            viaFloatDiffers++;
    }
    EXPECT_EQ(wrong, 0u);
    EXPECT_GT(viaFloatDiffers, 0u);
}

TEST(Maf1_0Init, UnsupportedTypesThrow)
{
    using TensileLite::Client::DataInitialization;
    int32_t i32 = 0;
    EXPECT_THROW(DataInitialization::initArrayMaf1_0(&i32, {1}, {1}, 0), std::runtime_error);
    std::complex<float> c32;
    EXPECT_THROW(DataInitialization::initArrayMaf1_0(&c32, {1}, {1}, 0), std::runtime_error);
    using TensileLite::Client::InitMode;
    EXPECT_THROW(DataInitialization::getValue<float>(InitMode::Maf1_0), std::runtime_error);
}

TEST(Maf1_0Init, NameRoundTrips)
{
    using TensileLite::Client::InitMode;
    EXPECT_EQ(static_cast<int>(InitMode::Maf1_0), 28);
    EXPECT_EQ(TensileLite::Client::ToString(InitMode::Maf1_0), "Maf1_0");
    InitMode           mode = InitMode::Zero;
    std::istringstream in("Maf1_0");
    in >> mode;
    EXPECT_EQ(mode, InitMode::Maf1_0);
    std::istringstream num("28");
    num >> mode;
    EXPECT_EQ(mode, InitMode::Maf1_0);
}

// =============================================================================
//   Section 7 — TensileLite::hip::CopyTensorVoid
// =============================================================================
TEST(CopyTensorVoid, CopiesSource)
{
    SKIP_IF_NO_DEVICE();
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

// =============================================================================
//   Section 10 - DataInitialization::initArrayTrig(array, tensor)
//
//       Each element gets getTrigValue(idx), idx being its logical (column-major) index, at
//       tensor.index(coordinate of idx) / Packing. Packed descriptors take a flat loop, others
//       a per-coordinate loop; both must write exactly the bytes of the original algorithm
//       (initArrayTrigReference: CoordNumbered + TensorDescriptor::index per element, serial),
//       and leave the stride gaps untouched.
// =============================================================================
namespace
{
    class InitArrayThreadTest : public ::testing::Test
    {
    protected:
        void configureThreads(int requested)
        {
#ifdef _OPENMP
            omp_set_dynamic(0);
            omp_set_num_threads(requested);
            int actual = 0;
#pragma omp parallel
            {
#pragma omp single
                actual = omp_get_num_threads();
            }
            ASSERT_EQ(actual, requested) << "parallel init coverage requires the requested team";
#else
            if(requested > 1)
                GTEST_SKIP() << "parallel init coverage requires an OpenMP-enabled build";
#endif
        }

        void TearDown() override
        {
#ifdef _OPENMP
            omp_set_num_threads(m_previousThreads);
            omp_set_dynamic(m_previousDynamic);
#endif
        }

    private:
#ifdef _OPENMP
        int m_previousThreads = omp_get_max_threads();
        int m_previousDynamic = omp_get_dynamic();
#endif
    };

    template <typename T, bool useCos, bool useAbs>
    void initArrayTrigReference(T* array, TensorDescriptor const& tensor)
    {
        auto const&  sizes = tensor.sizes();
        size_t const count = TensileLite::CoordCount(sizes.begin(), sizes.end());
        for(size_t idx = 0; idx < count; idx += TensileLite::TypeInfo<T>::Packing)
        {
            std::vector<size_t> coord(tensor.dimensions(), 0);
            TensileLite::CoordNumbered(idx, coord.begin(), coord.end(), sizes.begin(), sizes.end());
            array[tensor.index(coord) / TensileLite::TypeInfo<T>::Packing]
                = DataInitialization::getTrigValue<T>(idx, useCos, useAbs);
        }
    }

    struct TrigLayout
    {
        std::vector<size_t> sizes;
        std::vector<size_t> strides; // empty: default (packed) strides
        char const* name;

        friend void PrintTo(TrigLayout const& layout, std::ostream* os)
        {
            *os << layout.name;
        }
    };

    bool supportsPacking(TrigLayout const& layout, size_t packing)
    {
        if(packing == 1)
            return true;
        // Packs must stay within contiguous rows, and outer strides must start whole packs.
        if(layout.sizes[0] % packing != 0)
            return false;
        if(layout.strides.empty())
            return true;
        if(layout.strides[0] != 1)
            return false;
        return std::all_of(layout.strides.begin() + 1, layout.strides.end(),
                           [=](size_t stride) { return stride % packing == 0; });
    }

    template <typename T, bool useCos, bool useAbs>
    void expectTrigMatchesReference(TrigLayout const& layout)
    {
        using Info = TensileLite::TypeInfo<T>;
        if(!supportsPacking(layout, Info::Packing))
            return;

        TensorDescriptor const tensor
            = layout.strides.empty()
                  ? TensorDescriptor("t", Info::Enum, layout.sizes.begin(), layout.sizes.end())
                  : TensorDescriptor("t",
                                     Info::Enum,
                                     layout.sizes.begin(),
                                     layout.sizes.end(),
                                     layout.strides.begin(),
                                     layout.strides.end());
        size_t const bytes = tensor.totalAllocatedElements() / Info::Packing * sizeof(T);

        std::vector<unsigned char> expected(bytes, 0xcc);
        std::vector<unsigned char> actual(bytes, 0xcc);
        initArrayTrigReference<T, useCos, useAbs>(reinterpret_cast<T*>(expected.data()), tensor);
        DataInitialization::initArrayTrig<T, useCos, useAbs>(reinterpret_cast<T*>(actual.data()),
                                                             tensor);

        auto const diff = std::mismatch(expected.begin(), expected.end(), actual.begin());
        EXPECT_TRUE(diff.first == expected.end())
            << "type=" << Info::Name() << " useCos=" << useCos << " useAbs=" << useAbs
            << " tensor=" << tensor << ": first differing byte " << (diff.first - expected.begin())
            << " of " << bytes;
    }

    template <typename T>
    void expectTrigMatchesReferenceAllModes(TrigLayout const& layout)
    {
        expectTrigMatchesReference<T, false, false>(layout);
        expectTrigMatchesReference<T, true, false>(layout);
        expectTrigMatchesReference<T, false, true>(layout);
        expectTrigMatchesReference<T, true, true>(layout);
    }
} // namespace

class InitArrayTrigTest
    : public InitArrayThreadTest,
      public ::testing::WithParamInterface<std::tuple<TrigLayout, int>>
{
    void SetUp() override { configureThreads(std::get<1>(GetParam())); }
};
TEST_P(InitArrayTrigTest, MatchesPerElementAlgorithm)
{
    auto const& layout = std::get<0>(GetParam());
    expectTrigMatchesReferenceAllModes<float>(layout);
    expectTrigMatchesReferenceAllModes<double>(layout);
    expectTrigMatchesReferenceAllModes<TensileLite::Half>(layout);
    expectTrigMatchesReferenceAllModes<TensileLite::BFloat16>(layout);
    expectTrigMatchesReferenceAllModes<TensileLite::Float8>(layout);
    expectTrigMatchesReferenceAllModes<TensileLite::BFloat8_fnuz>(layout);
    expectTrigMatchesReferenceAllModes<std::complex<float>>(layout);
    expectTrigMatchesReferenceAllModes<std::complex<double>>(layout);
#ifndef _WIN32
    expectTrigMatchesReferenceAllModes<TensileLite::Float4x2>(layout);
    expectTrigMatchesReferenceAllModes<TensileLite::Float6x32>(layout);
    expectTrigMatchesReferenceAllModes<TensileLite::BFloat6x32>(layout);
#endif
}

INSTANTIATE_TEST_SUITE_P(
    PackedAndStrided,
    InitArrayTrigTest,
    ::testing::Combine(::testing::Values(
        // ----- packed: default strides (flat loop) -------------------------
        TrigLayout{{4096}, {}, "Packed1D"},
        TrigLayout{{52, 20, 2}, {}, "PackedDefaultStrides"},
        TrigLayout{{64, 40}, {1, 64}, "PackedExplicitStrides"},
        TrigLayout{{1000, 37, 2}, {1, 1000, 37000}, "PackedBatched"},
        // 4800 FP6/BF6 packs cross the 4096-iteration schedule chunk boundary.
        TrigLayout{{256, 600}, {}, "Packed32ElementPacks"},
        // ----- strided (per-coordinate loop) -------------------------------
        TrigLayout{{60, 40}, {1, 64}, "LeadingDimPadding"},
        TrigLayout{{48, 36, 3}, {1, 48, 1800}, "BatchStridePadding"},
        TrigLayout{{1000, 37, 2}, {1, 1004, 40000}, "LeadingDimAndBatchPadding"},
        TrigLayout{{64, 1, 5}, {1, 4, 128}, "SizeOneDimNonDefaultStride"},
        TrigLayout{{40, 64}, {64, 1}, "Transposed"},
        TrigLayout{{256, 600}, {1, 288}, "Padded32ElementPacks"}
    ), ::testing::Values(1, 4)),
    [](::testing::TestParamInfo<std::tuple<TrigLayout, int>> const& info) {
        return std::string(std::get<0>(info.param).name) + "Threads"
               + std::to_string(std::get<1>(info.param));
    }
);

// =============================================================================
//   Section 11 - DataInitialization Serial / Identity init loops
//
//       SerialIdx, SerialDim0/1 and Identity values depend only on the element's logical index,
//       so the parallel loops (dynamic schedule) must write exactly the bytes of a serial run
//       of the same per-element algorithm, and leave the stride gaps untouched. The layouts
//       with 74,000 elements span many schedule chunks.
// =============================================================================
namespace
{
    enum class SerialInit
    {
        SerialIdx,
        SerialDim0,
        SerialDim1,
        Identity
    };

    char const* toString(SerialInit init)
    {
        switch(init)
        {
        case SerialInit::SerialIdx:
            return "SerialIdx";
        case SerialInit::SerialDim0:
            return "SerialDim0";
        case SerialInit::SerialDim1:
            return "SerialDim1";
        case SerialInit::Identity:
            return "Identity";
        }
        return "?";
    }

    template <typename T>
    void initArraySerialReference(T* array, TensorDescriptor const& tensor, SerialInit init)
    {
        using TensileLite::Half;
        auto const&  sizes   = tensor.sizes();
        size_t const count   = TensileLite::CoordCount(sizes.begin(), sizes.end());
        size_t const packing = TensileLite::TypeInfo<T>::Packing;
        // DataInitialization's SerialDim specialization for Half writes the coordinate as raw
        // bits, for every element.
        bool const halfBits = std::is_same_v<T, Half>
                              && (init == SerialInit::SerialDim0 || init == SerialInit::SerialDim1);
        for(size_t idx = 0; idx < count; idx += halfBits ? 1 : packing)
        {
            std::vector<size_t> coord(tensor.dimensions(), 0);
            TensileLite::CoordNumbered(idx, coord.begin(), coord.end(), sizes.begin(), sizes.end());
            size_t const tensorIndex = tensor.index(coord) / packing;
            size_t       value       = 0;
            switch(init)
            {
            case SerialInit::SerialIdx:
                value = idx;
                break;
            case SerialInit::SerialDim0:
                value = coord[0];
                break;
            case SerialInit::SerialDim1:
                value = coord[1];
                break;
            case SerialInit::Identity:
                value = coord[0] == coord[1] ? 1 : 0;
                break;
            }
            if constexpr(std::is_same_v<T, Half>)
            {
                if(halfBits)
                {
                    uint16_t const bits = static_cast<uint16_t>(value);
                    std::memcpy(&array[tensorIndex], &bits, sizeof(bits));
                    continue;
                }
            }
            array[tensorIndex] = DataInitialization::ConvertTo<T>(value);
        }
    }

    template <typename T>
    void runSerialInit(T* array, TensorDescriptor const& tensor, SerialInit init)
    {
        switch(init)
        {
        case SerialInit::SerialIdx:
            DataInitialization::initArraySerialIdx<T>(array, tensor);
            break;
        case SerialInit::SerialDim0:
            DataInitialization::initArraySerialDim<T>(array, 0, tensor);
            break;
        case SerialInit::SerialDim1:
            DataInitialization::initArraySerialDim<T>(array, 1, tensor);
            break;
        case SerialInit::Identity:
            DataInitialization::initArrayIdentity<T>(array, tensor);
            break;
        }
    }

    template <typename T>
    void expectSerialMatchesReference(TrigLayout const& layout, SerialInit init)
    {
        using Info = TensileLite::TypeInfo<T>;
        if(!supportsPacking(layout, Info::Packing))
            return;
        // SerialDim1 and Identity read the coordinate of dimension 1.
        if(init != SerialInit::SerialIdx && init != SerialInit::SerialDim0
           && layout.sizes.size() < 2)
            return;

        TensorDescriptor const tensor
            = layout.strides.empty()
                  ? TensorDescriptor("t", Info::Enum, layout.sizes.begin(), layout.sizes.end())
                  : TensorDescriptor("t",
                                     Info::Enum,
                                     layout.sizes.begin(),
                                     layout.sizes.end(),
                                     layout.strides.begin(),
                                     layout.strides.end());
        size_t const bytes = tensor.totalAllocatedElements() / Info::Packing * sizeof(T);

        std::vector<unsigned char> expected(bytes, 0xcc);
        std::vector<unsigned char> actual(bytes, 0xcc);
        initArraySerialReference<T>(reinterpret_cast<T*>(expected.data()), tensor, init);
        runSerialInit<T>(reinterpret_cast<T*>(actual.data()), tensor, init);

        auto const diff = std::mismatch(expected.begin(), expected.end(), actual.begin());
        EXPECT_TRUE(diff.first == expected.end())
            << "type=" << Info::Name() << " init=" << toString(init) << " tensor=" << tensor
            << ": first differing byte " << (diff.first - expected.begin()) << " of " << bytes;
    }

    // The flat SerialIdx overload (array, elements) writes ConvertTo(i) to pack i.
    template <typename T>
    void expectFlatSerialMatchesReference(size_t elements)
    {
        using Info           = TensileLite::TypeInfo<T>;
        size_t const   packs = elements / Info::Packing;
        // A trailing sentinel keeps zero-pack storage valid and catches stray writes.
        std::vector<T> expected(packs + 1);
        std::vector<T> actual(packs + 1);
        size_t const bytes = expected.size() * sizeof(T);
        std::memset(expected.data(), 0xcc, bytes);
        std::memset(actual.data(), 0xcc, bytes);
        for(size_t i = 0; i < packs; i++)
            expected[i] = DataInitialization::ConvertTo<T>(i);
        DataInitialization::initArrayConvert<T>(actual.data(), elements);
        EXPECT_EQ(std::memcmp(expected.data(), actual.data(), bytes), 0)
            << "type=" << Info::Name() << " elements=" << elements;
    }

    template <typename T>
    void expectSerialMatchesReferenceAllModes(TrigLayout const& layout)
    {
        for(SerialInit init : {SerialInit::SerialIdx,
                               SerialInit::SerialDim0,
                               SerialInit::SerialDim1,
                               SerialInit::Identity})
            expectSerialMatchesReference<T>(layout, init);
    }
} // namespace

class InitArraySerialTest
    : public InitArrayThreadTest,
      public ::testing::WithParamInterface<std::tuple<TrigLayout, int>>
{
    void SetUp() override { configureThreads(std::get<1>(GetParam())); }
};
TEST_P(InitArraySerialTest, MatchesPerElementAlgorithm)
{
    auto const& layout = std::get<0>(GetParam());
    expectSerialMatchesReferenceAllModes<float>(layout);
    expectSerialMatchesReferenceAllModes<double>(layout);
    expectSerialMatchesReferenceAllModes<TensileLite::Half>(layout);
    expectSerialMatchesReferenceAllModes<TensileLite::BFloat16>(layout);
    expectSerialMatchesReferenceAllModes<TensileLite::Float8>(layout);
    expectSerialMatchesReferenceAllModes<TensileLite::BFloat8_fnuz>(layout);
    expectSerialMatchesReferenceAllModes<int32_t>(layout);
    expectSerialMatchesReferenceAllModes<int8_t>(layout);
    expectSerialMatchesReferenceAllModes<std::complex<float>>(layout);
    expectSerialMatchesReferenceAllModes<std::complex<double>>(layout);
#ifndef _WIN32
    expectSerialMatchesReferenceAllModes<TensileLite::Float4x2>(layout);
    expectSerialMatchesReferenceAllModes<TensileLite::Float6x32>(layout);
    expectSerialMatchesReferenceAllModes<TensileLite::BFloat6x32>(layout);
#endif
}

INSTANTIATE_TEST_SUITE_P(
    PackedAndStrided,
    InitArraySerialTest,
    ::testing::Combine(::testing::Values(
        TrigLayout{{4096}, {}, "Packed1D"},
        TrigLayout{{52, 20, 2}, {}, "PackedDefaultStrides"},
        TrigLayout{{1000, 37, 2}, {1, 1000, 37000}, "PackedBatched"},
        TrigLayout{{60, 40}, {1, 64}, "LeadingDimPadding"},
        TrigLayout{{1000, 37, 2}, {1, 1004, 40000}, "LeadingDimAndBatchPadding"},
        TrigLayout{{40, 64}, {64, 1}, "Transposed"},
        TrigLayout{{256, 600}, {}, "Packed32ElementPacks"},
        TrigLayout{{256, 600}, {1, 288}, "Padded32ElementPacks"}
    ), ::testing::Values(1, 4)),
    [](::testing::TestParamInfo<std::tuple<TrigLayout, int>> const& info) {
        return std::string(std::get<0>(info.param).name) + "Threads"
               + std::to_string(std::get<1>(info.param));
    }
);

class InitArrayConvertTest : public InitArrayThreadTest, public ::testing::WithParamInterface<int>
{
    void SetUp() override { configureThreads(GetParam()); }
};

TEST_P(InitArrayConvertTest, MatchesSerialLoop)
{
    for(size_t elements : {size_t(0), size_t(1), size_t(4096), size_t(74000), size_t(153600)})
    {
        expectFlatSerialMatchesReference<float>(elements);
        expectFlatSerialMatchesReference<TensileLite::BFloat16>(elements);
        expectFlatSerialMatchesReference<int32_t>(elements);
#ifndef _WIN32
        expectFlatSerialMatchesReference<TensileLite::Float4x2>(elements);
        expectFlatSerialMatchesReference<TensileLite::Float6x32>(elements);
        expectFlatSerialMatchesReference<TensileLite::BFloat6x32>(elements);
#endif
    }
}

INSTANTIATE_TEST_SUITE_P(ThreadCounts, InitArrayConvertTest, ::testing::Values(1, 4));

class InitArraySeededRandomTest
    : public InitArrayThreadTest, public ::testing::WithParamInterface<int>
{
    void SetUp() override { configureThreads(GetParam()); }
};

TEST_P(InitArraySeededRandomTest, SingleChunkMatchesSeededSerialDraws)
{
#ifndef _WIN32
    using T = TensileLite::Float4x2; // This Random specialization draws from rand(), not random_device.
    using TensileLite::Client::InitMode;
    // The schedule chunk counts packs, so 4096 FP4 packs are 8192 logical elements.
    for(size_t packs : {size_t(1), DataInitialization::initLoopChunk})
        for(unsigned seed : {137u, 987u})
        {
            SCOPED_TRACE(::testing::Message() << "packs=" << packs << " seed=" << seed);
            std::vector<T> expected(packs), actual(packs);
            std::srand(seed);
            for(T& value : expected)
                value = DataInitialization::getValue<T, InitMode::Random>();
            int const nextExpected = std::rand();

            std::srand(seed);
            DataInitialization::initArray<T, InitMode::Random>(
                actual.data(), packs * TensileLite::TypeInfo<T>::Packing);
            EXPECT_EQ(std::memcmp(expected.data(), actual.data(), packs * sizeof(T)), 0);
            EXPECT_EQ(std::rand(), nextExpected) << "the fill must consume the same seeded draws";
        }
#else
    GTEST_SKIP() << "the rand-backed FP4 initialization mode is unavailable on Windows";
#endif
}

INSTANTIATE_TEST_SUITE_P(ThreadCounts, InitArraySeededRandomTest, ::testing::Values(1, 4));

// Sub-byte data fills whole bytes when count * bits is a multiple of 8: Float4 needs an even count,
// Float6 / BFloat6 a multiple of 4 (not of their 32-element DataTypeInfo container). The client
// refuses A/B extents that do not, and must keep accepting every Float6 shape that does (208 and
// 9072 come from the gfx1250 FP6 kernel tests).
TEST(FillsWholeBytes, CountsBitsNotContainers)
{
    using TensileLite::Client::FillsWholeBytes;
    EXPECT_FALSE(FillsWholeBytes(rocisa::DataType::Float4, 99));
    EXPECT_TRUE(FillsWholeBytes(rocisa::DataType::Float4, 132));
    for(auto type : {rocisa::DataType::Float6, rocisa::DataType::BFloat6})
    {
        EXPECT_TRUE(FillsWholeBytes(type, 208)); // 156 bytes, not a multiple of 32 elements
        EXPECT_TRUE(FillsWholeBytes(type, 9072));
        EXPECT_FALSE(FillsWholeBytes(type, 3));
        EXPECT_FALSE(FillsWholeBytes(type, 6));
        EXPECT_FALSE(FillsWholeBytes(type, 99));
    }
    // Int8x4 is one byte per element even though its container packs four.
    EXPECT_TRUE(FillsWholeBytes(rocisa::DataType::Int8x4, 3));
    EXPECT_TRUE(FillsWholeBytes(rocisa::DataType::Float8, 99));
    EXPECT_TRUE(FillsWholeBytes(rocisa::DataType::Float, 3));
}
