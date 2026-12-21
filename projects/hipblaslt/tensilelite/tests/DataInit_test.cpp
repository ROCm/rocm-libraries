// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ClientArgsTestUtils.hpp"
#include "ClientProblemFactory.hpp"
#include "DataInitialization.hpp"
#include "DeviceTestUtils.hpp"
#include "ProgramOptions.hpp"
#include "ReferenceValidator.hpp"
#include "ResultReporter.hpp"
#include "SwizzleStaging.hpp"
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
#include <TensileLite/Client/hostnumerics/DataInitializationHelpers.hpp>
#include <TensileLite/Client/hostnumerics/HostNumericsBridge.hpp>
#include <TensileLite/Client/hostnumerics/Reference.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <limits>
#include <memory>
#include <numeric>
#include <roc/hostnumerics/amd_gpu_layout/mx.hpp>
#include <roc/hostnumerics/validation.hpp>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace
{
    // Element conversions in these tests truncate and wrap, as a C++ cast does.
    constexpr roc::hostnumerics::ScalarConversionOptions truncateAndWrap{
        roc::hostnumerics::IntegerRounding::TowardZero,
        roc::hostnumerics::IntegerOverflow::ModuloWrap};
} // namespace

using TensileLite::ContractionProblemGemm;
using TensileLite::ContractionSolution;
using TensileLite::DataTypeInfo;
using TensileLite::KernelLanguage;
using TensileLite::PerformanceMetric;
using TensileLite::TensorDescriptor;
using TensileLite::Client::DataInitialization;
using TensileLite::Client::DataInitializationKey;
using TensileLite::Client::initCPUSparseInput;
using TensileLite::Client::initializeHostBufferWithHostNumerics;
using TensileLite::Client::InitMode;
using TensileLite::Client::isMXProblem;
using TensileLite::Client::isMXTensor;
using TensileLite::Client::PruneSparseMode;
using TensileLite::Client::toHostNumericsScalarType;
using TensileLite::TestUtils::makeMinimalClientArgs;
using TensileLite::TestUtils::setOption;

// Shorthand for the production helper namespace under test.
namespace dt = TensileLite::Client::hostnumerics::detail;
namespace
{
    constexpr DataInitializationKey fixedInitializationKey{0x12345678ULL, 0x01020304ULL};
    constexpr DataInitializationKey firstRandomInitializationKey{0x12345678ULL, 101};
    constexpr DataInitializationKey secondRandomInitializationKey{0x12345678ULL, 202};
    constexpr DataInitializationKey otherSeedInitializationKey{0x87654321ULL, 101};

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
                                       size_t           M            = 128,
                                       size_t           N            = 128,
                                       size_t           K            = 256,
                                       size_t           batch        = 1,
                                       bool             transA       = true,
                                       bool             transB       = false,
                                       int              mxBlockFreeA = 1,
                                       int              mxBlockFreeB = 1)
    {
        auto problem = ContractionProblemGemm::GEMM_Strides(transA,
                                                            transB,
                                                            aType,
                                                            bType,
                                                            rocisa::DataType::BFloat16,
                                                            rocisa::DataType::BFloat16,
                                                            M,
                                                            N,
                                                            K,
                                                            batch,
                                                            transA ? K : M, // lda
                                                            transA ? K * M : M * K, // strideA
                                                            transB ? N : K, // ldb
                                                            transB ? N * K : K * N, // strideB
                                                            M,
                                                            M * N, // ldc, strideC
                                                            M,
                                                            M * N, // ldd, strideD
                                                            0.0); // beta
        if(mxBlockA > 0)
            problem.setMXScaleA(rocisa::DataType::E8, mxBlockA, {}, true, mxBlockFreeA);
        if(mxBlockB > 0)
            problem.setMXScaleB(rocisa::DataType::E8, mxBlockB, {}, true, mxBlockFreeB);
        return problem;
    }
} // namespace

TEST(HostNumericsDataInitialization, GeneratesStridedProblemDependentPatterns)
{
    TensorDescriptor   descriptor("t", rocisa::DataType::Float, {2, 3}, {1, 4});
    std::vector<float> values(descriptor.totalAllocatedElements(), -99.0f);

    initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                         InitMode::SerialIdx,
                                         values.data(),
                                         descriptor,
                                         fixedInitializationKey);
    EXPECT_EQ(values[0], 0);
    EXPECT_EQ(values[1], 1);
    EXPECT_EQ(values[4], 2);
    EXPECT_EQ(values[5], 3);
    EXPECT_EQ(values[8], 4);
    EXPECT_EQ(values[9], 5);
    EXPECT_EQ(values[2], -99);
    EXPECT_EQ(values[3], -99);

    TensorDescriptor   identityDescriptor("identity", rocisa::DataType::Float, {3, 4}, {1, 3});
    std::vector<float> identity(identityDescriptor.totalAllocatedElements(), -1.0f);
    initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                         InitMode::Identity,
                                         identity.data(),
                                         identityDescriptor,
                                         fixedInitializationKey);
    for(size_t column = 0; column < 4; ++column)
        for(size_t row = 0; row < 3; ++row)
            EXPECT_EQ(identity[row + column * 3], row == column ? 1.0f : 0.0f);

    TensorDescriptor halfDescriptor("half-raw-dimension", rocisa::DataType::Half, {2, 3}, {1, 4});
    std::vector<uint16_t> halfBits(halfDescriptor.totalAllocatedElements(), 0xffffU);
    initializeHostBufferWithHostNumerics(rocisa::DataType::Half,
                                         InitMode::SerialDim1,
                                         halfBits.data(),
                                         halfDescriptor,
                                         fixedInitializationKey);
    for(size_t column = 0; column < 3; ++column)
        for(size_t row = 0; row < 2; ++row)
            EXPECT_EQ(halfBits[row + column * 4], column);
    EXPECT_EQ(halfBits[2], 0xffffU);
    EXPECT_EQ(halfBits[3], 0xffffU);
}

TEST(HostNumericsDataInitialization, SizesDescriptorStorageForTheRequestedType)
{
    TensorDescriptor bfloat16Descriptor(
        "cross-type-bias", rocisa::DataType::BFloat16, {3, 1, 1}, {1, 3, 0});
    std::array<float, 3> floatValues{-1.0f, -1.0f, -1.0f};

    initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                         InitMode::Zero,
                                         floatValues.data(),
                                         bfloat16Descriptor,
                                         fixedInitializationKey);
    EXPECT_EQ(floatValues, (std::array<float, 3>{0.0f, 0.0f, 0.0f}));

    TensorDescriptor halfDescriptor(
        "cross-type-bias", rocisa::DataType::Half, {3, 1, 1}, {1, 3, 0});
    initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                         InitMode::Random,
                                         floatValues.data(),
                                         halfDescriptor,
                                         fixedInitializationKey);
}

TEST(HostNumericsDataInitialization, ThrowsForUnsupportedTypeOrRecipe)
{
    std::array<float, 1> value{};
    EXPECT_THROW(initializeHostBufferWithHostNumerics(rocisa::DataType::None,
                                                      InitMode::Zero,
                                                      value.data(),
                                                      value.size(),
                                                      fixedInitializationKey),
                 std::runtime_error);
    EXPECT_THROW(initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                                      InitMode::UniformLowPrecision,
                                                      value.data(),
                                                      value.size(),
                                                      fixedInitializationKey),
                 std::runtime_error);
}

TEST(HostNumericsDataInitialization, RejectsDescriptorStrideOutsidePtrdiff)
{
    if constexpr(std::numeric_limits<size_t>::digits <= std::numeric_limits<ptrdiff_t>::digits)
        GTEST_SKIP() << "size_t has no values outside ptrdiff_t range";

    const size_t oversizedStride = static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()) + 1;
    TensorDescriptor descriptor(
        "oversized-stride", rocisa::DataType::Float, {1, 1}, {1, oversizedStride});
    std::array<float, 1> value{};
    EXPECT_THROW(initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                                      InitMode::Zero,
                                                      value.data(),
                                                      descriptor,
                                                      fixedInitializationKey),
                 std::runtime_error);
}

TEST(HostNumericsDataInitialization, HandlesIndexedAndEncodedRandomModes)
{
    std::array<float, 4> values{-1, -1, -1, -1};
    initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                         InitMode::RandomNarrow,
                                         values.data(),
                                         values.size(),
                                         fixedInitializationKey);
    for(float value : values)
    {
        const uint32_t exponent = (std::bit_cast<uint32_t>(value) >> 23) & 0xffU;
        EXPECT_GE(exponent, 27U);
        EXPECT_LE(exponent, 127U);
    }

    initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                         InitMode::Two,
                                         values.data(),
                                         values.size(),
                                         fixedInitializationKey);
    EXPECT_EQ(values, (std::array<float, 4>{2, 2, 2, 2}));

    std::array<float, 4> randomFirst{};
    std::array<float, 4> randomSecond{};
    std::array<float, 4> randomFirstRepeat{};
    std::array<float, 4> randomOtherSeed{};
    initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                         InitMode::Random,
                                         randomFirst.data(),
                                         randomFirst.size(),
                                         firstRandomInitializationKey);
    initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                         InitMode::Random,
                                         randomSecond.data(),
                                         randomSecond.size(),
                                         secondRandomInitializationKey);
    initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                         InitMode::Random,
                                         randomFirstRepeat.data(),
                                         randomFirstRepeat.size(),
                                         firstRandomInitializationKey);
    initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                         InitMode::Random,
                                         randomOtherSeed.data(),
                                         randomOtherSeed.size(),
                                         otherSeedInitializationKey);
    EXPECT_EQ(randomFirst, randomFirstRepeat);
    EXPECT_NE(randomFirst, randomSecond);
    EXPECT_NE(randomFirst, randomOtherSeed);
    for(float value : randomFirst)
    {
        EXPECT_GE(value, -100);
        EXPECT_LE(value, 100);
    }

    std::array<uint8_t, 64> e8Values{};
    initializeHostBufferWithHostNumerics(rocisa::DataType::E8,
                                         InitMode::RandomNegPosLimited,
                                         e8Values.data(),
                                         e8Values.size(),
                                         fixedInitializationKey);

    std::array<TensileLite::E5M3, 64> unsignedScale{};
    initializeHostBufferWithHostNumerics(rocisa::DataType::E5M3,
                                         InitMode::Random,
                                         unsignedScale.data(),
                                         unsignedScale.size(),
                                         fixedInitializationKey);
    for(const TensileLite::E5M3 value : unsignedScale)
    {
        EXPECT_FALSE(value.is_nan());
        EXPECT_GE(static_cast<float>(value), 0);
        EXPECT_LE(static_cast<float>(value), 3);
    }

#ifndef _WIN32
#ifdef TENSILE_USE_FP4
    constexpr size_t                                  logicalFP4Elements = 1024;
    std::array<uint8_t, (logicalFP4Elements + 1) / 2> packedFP4{};
    initializeHostBufferWithHostNumerics(rocisa::DataType::Float4,
                                         InitMode::RandomNarrow,
                                         packedFP4.data(),
                                         logicalFP4Elements,
                                         fixedInitializationKey);
    bool observedEncodingFifteen = false;
    for(size_t index = 0; index < logicalFP4Elements; ++index)
    {
        const uint8_t byte = packedFP4[index / 2];
        const uint8_t raw  = index % 2 == 0 ? byte & 0xfU : byte >> 4;
        EXPECT_LE(raw, 15);
        observedEncodingFifteen |= raw == 15;
    }
    EXPECT_TRUE(observedEncodingFifteen);
#endif
#endif
}

TEST(HostNumericsDataInitialization, ComplexRandomValuesAreRepeatableAndIndependent)
{
    std::array<std::complex<float>, 32> first{};
    std::array<std::complex<float>, 32> repeat{};
    std::array<std::complex<float>, 32> other{};

    initializeHostBufferWithHostNumerics(rocisa::DataType::ComplexFloat,
                                         InitMode::Random,
                                         first.data(),
                                         first.size(),
                                         firstRandomInitializationKey);
    initializeHostBufferWithHostNumerics(rocisa::DataType::ComplexFloat,
                                         InitMode::Random,
                                         repeat.data(),
                                         repeat.size(),
                                         firstRandomInitializationKey);
    initializeHostBufferWithHostNumerics(rocisa::DataType::ComplexFloat,
                                         InitMode::Random,
                                         other.data(),
                                         other.size(),
                                         secondRandomInitializationKey);

    EXPECT_EQ(first, repeat);
    EXPECT_NE(first, other);
    EXPECT_TRUE(std::ranges::any_of(
        first, [](const std::complex<float>& value) { return value.real() != value.imag(); }));
    for(const std::complex<float>& value : first)
    {
        EXPECT_GE(value.real(), -3);
        EXPECT_LE(value.real(), 3);
        EXPECT_GE(value.imag(), -3);
        EXPECT_LE(value.imag(), 3);
    }
}

namespace
{
    template <typename Complex>
    std::array<std::complex<float>, 8> complexLowPrecisionValues(InitMode mode)
    {
        std::array<Complex, 8> storage{};
        initializeHostBufferWithHostNumerics(TensileLite::TypeInfo<Complex>::Enum,
                                             mode,
                                             storage.data(),
                                             storage.size(),
                                             fixedInitializationKey);
        std::array<std::complex<float>, 8> values{};
        for(size_t i = 0; i < storage.size(); ++i)
            values[i] = static_cast<std::complex<float>>(storage[i]);
        return values;
    }
}

TEST(HostNumericsDataInitialization, ComplexLowPrecisionModesInitializeEachComponent)
{
    using TensileLite::ComplexBFloat16;
    using TensileLite::ComplexHalf;
    const auto expectAll
        = [](const std::array<std::complex<float>, 8>& values, std::complex<float> expected) {
              for(const std::complex<float>& value : values)
                  EXPECT_EQ(value, expected);
          };

    expectAll(complexLowPrecisionValues<ComplexHalf>(InitMode::Zero), {0.0f, 0.0f});
    expectAll(complexLowPrecisionValues<ComplexBFloat16>(InitMode::One), {1.0f, 0.0f});
    expectAll(complexLowPrecisionValues<ComplexHalf>(InitMode::Max), {65504.0f, 65504.0f});
    // As for BF16, the Float32 maximum rounds to infinity in each component.
    const float infinity = std::numeric_limits<float>::infinity();
    expectAll(complexLowPrecisionValues<ComplexBFloat16>(InitMode::Max), {infinity, infinity});
    const float halfDenormMin = std::ldexp(1.0f, -24);
    expectAll(complexLowPrecisionValues<ComplexHalf>(InitMode::DenormMin),
              {halfDenormMin, halfDenormMin});
    const float bfloatDenormMin = std::ldexp(1.0f, -133);
    expectAll(complexLowPrecisionValues<ComplexBFloat16>(InitMode::DenormMin),
              {bfloatDenormMin, bfloatDenormMin});
    for(const std::complex<float>& value :
        complexLowPrecisionValues<ComplexHalf>(InitMode::BadInput))
        EXPECT_TRUE(std::isnan(value.real()) && std::isnan(value.imag())) << value;
    for(const std::complex<float>& value :
        complexLowPrecisionValues<ComplexBFloat16>(InitMode::BadOutput))
        EXPECT_TRUE(std::isinf(value.real()) && std::isinf(value.imag())) << value;

    const auto serial = complexLowPrecisionValues<ComplexHalf>(InitMode::SerialIdx);
    for(size_t i = 0; i < serial.size(); ++i)
        EXPECT_EQ(serial[i], std::complex<float>(i, i));
    for(const std::complex<float>& value :
        complexLowPrecisionValues<ComplexBFloat16>(InitMode::TrigSin))
        EXPECT_EQ(value.real(), value.imag());
    const auto random = complexLowPrecisionValues<ComplexHalf>(InitMode::Random);
    EXPECT_TRUE(std::ranges::any_of(
        random, [](const std::complex<float>& value) { return value.real() != value.imag(); }));
}

namespace
{
    template <typename T>
    void expectComponentInitializationBytes(rocisa::DataType dataType,
                                            InitMode         mode,
                                            const T&         expected)
    {
        constexpr size_t                 logicalElements = TensileLite::TypeInfo<T>::Packing;
        std::array<std::byte, sizeof(T)> observed{};
        initializeHostBufferWithHostNumerics(
            dataType, mode, observed.data(), logicalElements, fixedInitializationKey);
        EXPECT_EQ(std::memcmp(observed.data(), &expected, sizeof(T)), 0)
            << "dataType=" << dataType << " mode=" << mode;
    }
}

TEST(HostNumericsDataInitialization, TypeDerivedSpecialValuesMatchTensileEncoding)
{
    expectComponentInitializationBytes<int8_t>(
        rocisa::DataType::Int8, InitMode::Max, std::numeric_limits<int8_t>::max());
    expectComponentInitializationBytes<int32_t>(
        rocisa::DataType::Int32, InitMode::Max, std::numeric_limits<int32_t>::max());
    expectComponentInitializationBytes<int8_t>(
        rocisa::DataType::Int8, InitMode::BadInput, std::numeric_limits<int8_t>::max());
    expectComponentInitializationBytes<int8_t>(
        rocisa::DataType::Int8, InitMode::BadOutput, std::numeric_limits<int8_t>::min());
    expectComponentInitializationBytes<int32_t>(
        rocisa::DataType::Int32, InitMode::BadInput, std::numeric_limits<int32_t>::max());
    expectComponentInitializationBytes<int32_t>(
        rocisa::DataType::Int32, InitMode::BadOutput, std::numeric_limits<int32_t>::min());

    expectComponentInitializationBytes<TensileLite::BFloat16>(
        rocisa::DataType::BFloat16,
        InitMode::Max,
        TensileLite::BFloat16(std::numeric_limits<float>::max()));
#ifndef _WIN32
    expectComponentInitializationBytes<TensileLite::BFloat6x32>(
        rocisa::DataType::BFloat6, InitMode::Max, TensileLite::BFloat6x32(7.5f));
    expectComponentInitializationBytes<TensileLite::BFloat6x32>(
        rocisa::DataType::BFloat6, InitMode::DenormMin, TensileLite::BFloat6x32(0.125f));
    expectComponentInitializationBytes<TensileLite::BFloat6x32>(
        rocisa::DataType::BFloat6, InitMode::DenormMax, TensileLite::BFloat6x32(0.875f));
#endif

    expectComponentInitializationBytes<TensileLite::E8>(
        rocisa::DataType::E8, InitMode::Zero, TensileLite::E8(uint8_t{0}));
    expectComponentInitializationBytes<TensileLite::E8>(
        rocisa::DataType::E8, InitMode::One, TensileLite::E8(1.0f));
    expectComponentInitializationBytes<TensileLite::E8>(
        rocisa::DataType::E8, InitMode::Two, TensileLite::E8(2.0f));
    expectComponentInitializationBytes<TensileLite::E8>(
        rocisa::DataType::E8, InitMode::Max, TensileLite::E8(static_cast<uint8_t>(0xfe)));
    for(const InitMode mode : {InitMode::NaN, InitMode::BadInput, InitMode::BadOutput})
        expectComponentInitializationBytes<TensileLite::E8>(
            rocisa::DataType::E8, mode, TensileLite::E8(static_cast<uint8_t>(0xff)));
}

TEST(HostNumericsDataInitialization, ExplicitNonfiniteModesRejectFiniteOnlyPackedTypes)
{
    std::array<std::byte, 24> storage{}; // 32 FP6 values
    for(auto type : {rocisa::DataType::Float4, rocisa::DataType::Float6, rocisa::DataType::BFloat6})
    {
        SCOPED_TRACE(static_cast<int>(type));
        for(auto mode : {InitMode::NaN, InitMode::Inf, InitMode::BadInput, InitMode::BadOutput})
        {
            SCOPED_TRACE(static_cast<int>(mode));
            EXPECT_THROW(initializeHostBufferWithHostNumerics(
                             type, mode, storage.data(), 32, fixedInitializationKey),
                         std::runtime_error);
        }
    }
}

TEST(HostNumericsStructuredSparsity, TensileAdapterMatchesStandaloneComponent)
{
    auto problem = makeProblem(rocisa::DataType::Int8,
                               rocisa::DataType::Int8,
                               /*mxBlockA=*/0,
                               /*mxBlockB=*/0,
                               /*M=*/2,
                               /*N=*/2,
                               /*K=*/8,
                               /*batch=*/1,
                               /*transA=*/false,
                               /*transB=*/false);
    problem.setSparse(1, 0);

    const TensorDescriptor& denseDescriptor      = problem.a();
    const TensorDescriptor& compressedDescriptor = problem.compressed();
    const TensorDescriptor& metadataDescriptor   = problem.metadata();
    const size_t            sparseAxis           = problem.boundIndices()[0].a;

    std::vector<int8_t> original(denseDescriptor.totalAllocatedElements());
    for(size_t index = 0; index < original.size(); ++index)
        original[index] = static_cast<int8_t>(index + 1);

    std::vector<int8_t>  adapterPruned = original;
    std::vector<int8_t>  adapterCompressed(compressedDescriptor.totalAllocatedElements());
    std::vector<uint8_t> adapterMetadata(metadataDescriptor.totalAllocatedElements());
    initCPUSparseInput(PruneSparseMode::PruneXX00,
                       adapterPruned.data(),
                       adapterCompressed.data(),
                       adapterMetadata.data(),
                       denseDescriptor,
                       compressedDescriptor,
                       metadataDescriptor,
                       sparseAxis,
                       problem.metadataLayout());

    auto layout = [](const TensorDescriptor& descriptor) {
        return TensileLite::Client::hostnumericsLayout(descriptor);
    };
    using namespace roc::hostnumerics;
    const ScalarType     scalarType = toHostNumericsScalarType(denseDescriptor.dataType());
    std::vector<int8_t>  componentPruned(original.size());
    std::vector<int8_t>  componentCompressed(adapterCompressed.size());
    std::vector<uint8_t> componentMetadata(adapterMetadata.size());
    const Shape          logicalMetadataShape{
        denseDescriptor.sizes()[0], denseDescriptor.sizes()[1] / 8, denseDescriptor.sizes()[2]};
    const Layout metadataLayout = layout(metadataDescriptor);
    const Layout logicalMetadataLayout(
        logicalMetadataShape,
        {metadataLayout.stride(1), metadataLayout.stride(0), metadataLayout.stride(2)},
        0);

    const StructuredSparsityPattern pattern{
        .axis             = sparseAxis,
        .groupSize        = 4,
        .retainedElements = 2,
        .selection        = roc::hostnumerics::FixedStructuredSparsitySelection{{0, 1}},
        .indexOrder       = roc::hostnumerics::Permutation{0, 1, 2},
    };
    Tensor componentPrunedTensor = Tensor::copyEncodedBackingStorage(
        scalarType,
        layout(denseDescriptor),
        std::as_writable_bytes(std::span<int8_t>(componentPruned)));
    Tensor componentCompressedTensor = Tensor::copyEncodedBackingStorage(
        scalarType,
        layout(compressedDescriptor),
        std::as_writable_bytes(std::span<int8_t>(componentCompressed)));
    Tensor componentMetadataTensor = Tensor::copyEncodedBackingStorage(
        ScalarType::UInt8,
        logicalMetadataLayout,
        std::as_writable_bytes(std::span<uint8_t>(componentMetadata)));
    applyStructuredSparsityInto(
        Tensor::copyEncodedBackingStorage(
            scalarType, layout(denseDescriptor), std::as_bytes(std::span<const int8_t>(original))),
        {.pruned            = componentPrunedTensor,
         .compressed        = componentCompressedTensor,
         .twoOfFourMetadata = componentMetadataTensor},
        pattern,
        {});
    std::memcpy(componentPruned.data(),
                componentPrunedTensor.rawEncodedBackingStorage().data(),
                componentPrunedTensor.rawEncodedBackingStorage().size());
    std::memcpy(componentCompressed.data(),
                componentCompressedTensor.rawEncodedBackingStorage().data(),
                componentCompressedTensor.rawEncodedBackingStorage().size());
    std::memcpy(componentMetadata.data(),
                componentMetadataTensor.rawEncodedBackingStorage().data(),
                componentMetadataTensor.rawEncodedBackingStorage().size());

    EXPECT_EQ(componentPruned, adapterPruned);
    EXPECT_EQ(componentCompressed, adapterCompressed);
    EXPECT_EQ(componentMetadata, adapterMetadata);
}

TEST(HostNumericsStructuredSparsity, ValidationFailureDoesNotMutateCallerStorage)
{
    const TensorDescriptor dense("dense", rocisa::DataType::Int8, {2, 4}, {1, 2});
    const TensorDescriptor compressed("compressed", rocisa::DataType::Int8, {2, 2}, {1, 4});
    const TensorDescriptor metadata("metadata", rocisa::DataType::Int8, {2, 2}, {1, 4});

    std::vector<int8_t>  pruned(dense.totalAllocatedElements(), 11);
    std::vector<int8_t>  compressedOutput(compressed.totalAllocatedElements(), 22);
    std::vector<uint8_t> metadataOutput(metadata.totalAllocatedElements(), 33);
    const auto           originalPruned     = pruned;
    const auto           originalCompressed = compressedOutput;
    const auto           originalMetadata   = metadataOutput;

    ASSERT_GT(compressed.totalAllocatedElements(), compressed.totalLogicalElements());
    ASSERT_GT(metadata.totalAllocatedElements(), metadata.totalLogicalElements());
    EXPECT_THROW(initCPUSparseInput(PruneSparseMode::PruneXX00,
                                    pruned.data(),
                                    compressedOutput.data(),
                                    metadataOutput.data(),
                                    dense,
                                    compressed,
                                    metadata,
                                    dense.dimensions(),
                                    false),
                 std::runtime_error);

    EXPECT_EQ(pruned, originalPruned);
    EXPECT_EQ(compressedOutput, originalCompressed);
    EXPECT_EQ(metadataOutput, originalMetadata);
}

TEST(HostNumericsStructuredSparsity, ZeroExtentIsANoOp)
{
    const TensorDescriptor dense("dense", rocisa::DataType::Int8, {0, 4}, {1, 1});
    const TensorDescriptor compressed("compressed", rocisa::DataType::Int8, {0, 4}, {1, 1});
    const TensorDescriptor metadata("metadata", rocisa::DataType::Int8, {0, 4}, {1, 1});

    EXPECT_NO_THROW(initCPUSparseInput(PruneSparseMode::PruneXX00,
                                       nullptr,
                                       nullptr,
                                       nullptr,
                                       dense,
                                       compressed,
                                       metadata,
                                       0,
                                       false));
}

TEST(HostNumericsStructuredSparsity, TensileAdapterCoversModesLayoutsAndSparseSides)
{
    const std::array<PruneSparseMode, 7> modes{
        PruneSparseMode::PruneRandom,
        PruneSparseMode::PruneXX00,
        PruneSparseMode::PruneX0X0,
        PruneSparseMode::Prune0XX0,
        PruneSparseMode::PruneX00X,
        PruneSparseMode::Prune0X0X,
        PruneSparseMode::Prune00XX,
    };
    const std::array<std::array<size_t, 2>, 7> retainedPositionSets{{
        {0, 0},
        {0, 1},
        {0, 2},
        {1, 2},
        {0, 3},
        {1, 3},
        {2, 3},
    }};
    struct SparseCase
    {
        int  sparseSide;
        bool transA;
        bool transB;
    };
    const std::array<SparseCase, 4> sparseCases{{
        {1, false, false},
        {1, true, false},
        {2, false, false},
        {2, false, true},
    }};

    for(const SparseCase& sparseCase : sparseCases)
    {
        for(const int metadataLayout : {0, 1})
        {
            for(const PruneSparseMode mode : modes)
            {
                SCOPED_TRACE(::testing::Message()
                             << "sparseSide=" << sparseCase.sparseSide
                             << " transA=" << sparseCase.transA << " transB=" << sparseCase.transB
                             << " metadataLayout=" << metadataLayout
                             << " mode=" << static_cast<int>(mode));
                auto problem = makeProblem(rocisa::DataType::Int8,
                                           rocisa::DataType::Int8,
                                           0,
                                           0,
                                           8,
                                           8,
                                           16,
                                           2,
                                           sparseCase.transA,
                                           sparseCase.transB);
                problem.setSparse(sparseCase.sparseSide, metadataLayout);

                const TensorDescriptor& denseDescriptor
                    = sparseCase.sparseSide == 1 ? problem.a() : problem.b();
                const TensorDescriptor& compressedDescriptor = problem.compressed();
                const TensorDescriptor& metadataDescriptor   = problem.metadata();
                const size_t sparseAxis = sparseCase.sparseSide == 1 ? problem.boundIndices()[0].a
                                                                     : problem.boundIndices()[0].b;

                std::vector<int8_t> original(denseDescriptor.totalAllocatedElements());
                for(size_t index = 0; index < original.size(); ++index)
                    original[index] = static_cast<int8_t>(index % 127 + 1);
                std::vector<int8_t>  pruned = original;
                std::vector<int8_t>  compressed(compressedDescriptor.totalAllocatedElements(),
                                               static_cast<int8_t>(-101));
                std::vector<uint8_t> metadata(metadataDescriptor.totalAllocatedElements(), 0xff);

                initCPUSparseInput(mode,
                                   pruned.data(),
                                   compressed.data(),
                                   metadata.data(),
                                   denseDescriptor,
                                   compressedDescriptor,
                                   metadataDescriptor,
                                   sparseAxis,
                                   problem.metadataLayout());

                const size_t groupsPerSlice = denseDescriptor.sizes()[sparseAxis] / 4;
                const size_t sliceCount
                    = denseDescriptor.totalLogicalElements() / denseDescriptor.sizes()[sparseAxis];
                std::vector<size_t> denseCoordinates(denseDescriptor.dimensions(), 0);
                std::vector<size_t> compressedCoordinates(compressedDescriptor.dimensions(), 0);
                std::vector<size_t> metadataCoordinates(metadataDescriptor.dimensions(), 0);
                for(size_t slice = 0; slice < sliceCount; ++slice)
                {
                    TensileLite::CoordNumberedExclude(slice,
                                                      denseCoordinates.begin(),
                                                      denseCoordinates.end(),
                                                      denseDescriptor.sizes().begin(),
                                                      denseDescriptor.sizes().end(),
                                                      sparseAxis);
                    TensileLite::CoordNumberedExclude(slice,
                                                      metadataCoordinates.begin(),
                                                      metadataCoordinates.end(),
                                                      metadataDescriptor.sizes().begin(),
                                                      metadataDescriptor.sizes().end(),
                                                      problem.metadataLayout());
                    compressedCoordinates = denseCoordinates;
                    for(size_t group = 0; group < groupsPerSlice; ++group)
                    {
                        std::array<size_t, 2>        randomRetainedPositions{};
                        const std::array<size_t, 2>* retained
                            = &retainedPositionSets[static_cast<uint32_t>(mode)];
                        if(mode == PruneSparseMode::PruneRandom)
                        {
                            size_t retainedCount = 0;
                            for(size_t position = 0; position < 4; ++position)
                            {
                                denseCoordinates[sparseAxis] = group * 4 + position;
                                if(pruned[denseDescriptor.index(denseCoordinates)] != 0)
                                {
                                    ASSERT_LT(retainedCount, randomRetainedPositions.size());
                                    randomRetainedPositions[retainedCount++] = position;
                                }
                            }
                            ASSERT_EQ(retainedCount, randomRetainedPositions.size());
                            retained = &randomRetainedPositions;
                        }
                        const uint8_t expectedMetadata
                            = static_cast<uint8_t>((*retained)[0] | ((*retained)[1] << 2));

                        for(size_t position = 0; position < 4; ++position)
                        {
                            denseCoordinates[sparseAxis] = group * 4 + position;
                            const size_t denseIndex      = denseDescriptor.index(denseCoordinates);
                            const bool   isRetained
                                = position == (*retained)[0] || position == (*retained)[1];
                            EXPECT_EQ(pruned[denseIndex], isRetained ? original[denseIndex] : 0);
                        }
                        for(size_t retainedIndex = 0; retainedIndex < retained->size();
                            ++retainedIndex)
                        {
                            denseCoordinates[sparseAxis] = group * 4 + (*retained)[retainedIndex];
                            compressedCoordinates[sparseAxis] = group * 2 + retainedIndex;
                            EXPECT_EQ(compressed[compressedDescriptor.index(compressedCoordinates)],
                                      original[denseDescriptor.index(denseCoordinates)]);
                        }

                        metadataCoordinates[problem.metadataLayout()] = group / 2;
                        const size_t metadataIndex
                            = TensileLite::CoordFlattenIndex(metadataCoordinates.begin(),
                                                             metadataCoordinates.end(),
                                                             metadataDescriptor.sizes().begin(),
                                                             metadataDescriptor.sizes().end());
                        const uint8_t observedMetadata
                            = static_cast<uint8_t>(metadata[metadataIndex] >> ((group % 2) * 4));
                        EXPECT_EQ(observedMetadata & 0xfU, expectedMetadata);
                    }
                }
            }
        }
    }
}

TEST(ClientAlphaMode, ScalarSupportDefaultsToScalarAndAllowsRuntimeOverride)
{
    for(int modes : {1, 2, 3, 5, 6, 7})
        for(int runtimeOverride : {-1, 0, 1})
        {
            SCOPED_TRACE(::testing::Message()
                         << "modes=" << modes << " override=" << runtimeOverride);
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
        EXPECT_THROW(TensileLite::Client::ClientProblemFactory factory(args),
                     std::invalid_argument);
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
        << "case=" << p.name << " dtype=" << static_cast<int>(p.dtype) << " mxBlock=" << p.mxBlock;
}

INSTANTIATE_TEST_SUITE_P(MXFP4OrFP8Coverage,
                         IsMXTensorTest,
                         ::testing::Values(
                             // ----- (a) mxBlock==0 must short-circuit even for MX dtypes --------
                             TensorParam{rocisa::DataType::Float4, 0, false, "Float4_block0"},
                             TensorParam{rocisa::DataType::Float6, 0, false, "Float6_block0"},
                             TensorParam{rocisa::DataType::BFloat6, 0, false, "BFloat6_block0"},
                             TensorParam{rocisa::DataType::Float8, 0, false, "Float8_block0"},
                             TensorParam{rocisa::DataType::BFloat8, 0, false, "BFloat8_block0"},
                             // ----- (b) supported MX dtypes with mxBlock>0 -> true --------------
                             TensorParam{rocisa::DataType::Float4, 32, true, "Float4_block32"},
                             TensorParam{rocisa::DataType::Float6, 32, true, "Float6_block32"},
                             TensorParam{rocisa::DataType::BFloat6, 32, true, "BFloat6_block32"},
                             TensorParam{rocisa::DataType::Float8, 32, true, "Float8_block32"},
                             TensorParam{rocisa::DataType::BFloat8, 32, true, "BFloat8_block32"},
                             // ----- (b') unsupported dtypes with mxBlock>0 -> false -------------
                             TensorParam{rocisa::DataType::Float, 32, false, "Float_block32"},
                             TensorParam{rocisa::DataType::Half, 32, false, "Half_block32"},
                             TensorParam{rocisa::DataType::BFloat16, 32, false, "BFloat16_block32"},
                             TensorParam{rocisa::DataType::Int8, 32, false, "Int8_block32"},
                             TensorParam{rocisa::DataType::Int32, 32, false, "Int32_block32"},
                             // ----- mxBlock not equal to 32 (any positive value works) ----------
                             TensorParam{rocisa::DataType::Float8, 1, true, "Float8_block1"},
                             TensorParam{rocisa::DataType::BFloat8, 128, true, "BFloat8_block128"}),
                         [](::testing::TestParamInfo<TensorParam> const& info) {
                             return std::string(info.param.name);
                         });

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
    auto p = makeProblem(rocisa::DataType::Float4,
                         rocisa::DataType::Float4,
                         /*mxBlockA=*/32,
                         /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, BothFP6)
{
    auto p = makeProblem(rocisa::DataType::Float6,
                         rocisa::DataType::Float6,
                         /*mxBlockA=*/32,
                         /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, BothBFloat6)
{
    auto p = makeProblem(rocisa::DataType::BFloat6,
                         rocisa::DataType::BFloat6,
                         /*mxBlockA=*/32,
                         /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, BothFP8)
{
    auto p = makeProblem(rocisa::DataType::Float8,
                         rocisa::DataType::Float8,
                         /*mxBlockA=*/32,
                         /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, BothBFloat8)
{
    auto p = makeProblem(rocisa::DataType::BFloat8,
                         rocisa::DataType::BFloat8,
                         /*mxBlockA=*/32,
                         /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, MixedFP4AandFP8B)
{
    auto p = makeProblem(rocisa::DataType::Float4,
                         rocisa::DataType::Float8,
                         /*mxBlockA=*/32,
                         /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, MixedBFloat8AandFP4B)
{
    auto p = makeProblem(rocisa::DataType::BFloat8,
                         rocisa::DataType::Float4,
                         /*mxBlockA=*/32,
                         /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, OnlyA_isMX_BIsBF16)
{
    // First disjunct true, second disjunct short-circuits false (mxBlockB=0).
    auto p = makeProblem(rocisa::DataType::Float8,
                         rocisa::DataType::BFloat16,
                         /*mxBlockA=*/32,
                         /*mxBlockB=*/0);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, OnlyB_isMX_AIsBF16)
{
    auto p = makeProblem(rocisa::DataType::BFloat16,
                         rocisa::DataType::Float4,
                         /*mxBlockA=*/0,
                         /*mxBlockB=*/32);
    EXPECT_TRUE(isMXProblem(p));
}
TEST(IsMXProblem, BothFP8Block128)
{
    // 1x128 block scaling: mxBlock only has to be positive, so widening the
    // block must not change MX-problem detection or the scale dtypes.
    auto p = makeProblem(rocisa::DataType::Float8,
                         rocisa::DataType::Float8,
                         /*mxBlockA=*/128,
                         /*mxBlockB=*/128);
    EXPECT_TRUE(isMXProblem(p));
    EXPECT_EQ(p.mxBlockA(), 128);
    EXPECT_EQ(p.mxBlockB(), 128);
}
TEST(IsMXProblem, BothFP8FreeTile128)
{
    // 128x128 block scaling. isMXProblem keys off mxBlock{A,B} only, so adding a
    // free-dimension extent must not change detection either way.
    auto p = makeProblem(rocisa::DataType::Float8,
                         rocisa::DataType::Float8,
                         /*mxBlockA=*/128,
                         /*mxBlockB=*/128,
                         /*M=*/128,
                         /*N=*/128,
                         /*K=*/256,
                         /*batch=*/1,
                         /*transA=*/true,
                         /*transB=*/false,
                         /*mxBlockFreeA=*/128,
                         /*mxBlockFreeB=*/128);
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
    auto p = makeProblem(rocisa::DataType::Float8,
                         rocisa::DataType::Float8,
                         /*mxBlockA=*/128,
                         /*mxBlockB=*/128);
    EXPECT_EQ(p.mxBlockFreeA(), 1);
    EXPECT_EQ(p.mxBlockFreeB(), 1);
}
TEST(IsMXProblem, NeitherIsMX)
{
    auto p = makeProblem(rocisa::DataType::BFloat16,
                         rocisa::DataType::BFloat16,
                         /*mxBlockA=*/0,
                         /*mxBlockB=*/0);
    EXPECT_FALSE(isMXProblem(p));
}
TEST(IsMXProblem, FloatABIsFalse)
{
    auto p = makeProblem(rocisa::DataType::Float,
                         rocisa::DataType::Float,
                         /*mxBlockA=*/0,
                         /*mxBlockB=*/0);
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
    size_t const     bytes
        = TensileLite::multiplyElementSize(kStrideElems, static_cast<float>(info.elementSize));
    EXPECT_EQ(bytes, kStrideElems);
}

TEST(InitializeMXDataForFP4OrFP8_BatchStrideFormula, BFloat8_OneBytePerElement)
{
    auto const info = DataTypeInfo::Get(rocisa::DataType::BFloat8);
    ASSERT_EQ(info.elementSize, 1u) << "OCP E5M2 must pack 1 byte per element.";
    constexpr size_t kStrideElems = 1u << 20; // 1 Mi elements
    size_t const     bytes
        = TensileLite::multiplyElementSize(kStrideElems, static_cast<float>(info.elementSize));
    EXPECT_EQ(bytes, kStrideElems);
}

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

TEST(DataInitializationReferenceInputs, SharesOnlyUnguardedStridedHostOperands)
{
    using namespace TensileLite::Client;
    int devices = 0;
    if(hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
        GTEST_SKIP() << "DataInitialization allocates HIP buffers";

    for(auto bounds : {BoundsCheckMode::Disable, BoundsCheckMode::NaN})
    {
        for(bool strided : {false, true})
        {
            auto args = makeFloatUploadArgs();
            setOption(args, "bounds-check", bounds);
            setOption(args, "strided-batched", strided);
            ClientProblemFactory factory(args);
            DataInitialization   init(args, factory);
            const auto&          problem
                = dynamic_cast<const ContractionProblemGemm&>(*factory.problems().front());
            auto cpu = std::dynamic_pointer_cast<hostnumerics::CpuGemmInputs>(
                init.prepareCPUInputs(problem));
            ASSERT_TRUE(cpu);
            if(bounds == BoundsCheckMode::Disable && strided)
            {
                EXPECT_EQ(cpu->a, cpu->storageA.data.get());
                EXPECT_EQ(cpu->b, cpu->storageB.data.get());
                EXPECT_EQ(cpu->c, cpu->storageC.data.get());
                EXPECT_GE(cpu->storageA.bytes, problem.a().totalAllocatedBytes());
                EXPECT_GE(cpu->storageB.bytes, problem.b().totalAllocatedBytes());
                EXPECT_GE(cpu->storageC.bytes, problem.c().totalAllocatedBytes());
                EXPECT_EQ(cpu->storageA.type, problem.a().dataType());
                EXPECT_EQ(cpu->storageB.type, problem.b().dataType());
                EXPECT_EQ(cpu->storageC.type, problem.c().dataType());
            }
            else
            {
                EXPECT_FALSE(cpu->storageA.data);
                EXPECT_FALSE(cpu->storageB.data);
                EXPECT_FALSE(cpu->storageC.data);
            }
        }
    }
}

TEST(DataInitializationGroupedInputs, RepeatedPreparationReturnsOneExtentPerTensor)
{
    int devices = 0;
    if(hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
        GTEST_SKIP() << "DataInitialization allocates HIP buffers";
    auto args = makeFloatUploadArgs();
    setOption(args, "grouped-gemm", true);
    TensileLite::Client::ClientProblemFactory factory(args);
    DataInitialization                        init(args, factory);
    ASSERT_EQ(factory.problems().size(), 1u);
    auto const& group = dynamic_cast<TensileLite::ContractionProblemGroupedGemm const&>(
        *factory.problems().front());
    ASSERT_EQ(group.gemms.size(), 2u);
    auto check = [&](std::shared_ptr<TensileLite::ProblemInputs> const& prepared) {
        auto inputs = std::dynamic_pointer_cast<TensileLite::ContractionGroupedInputs>(prepared);
        ASSERT_TRUE(inputs);
        ASSERT_EQ(inputs->grouped.size(), group.gemms.size());
        for(size_t i = 0; i < group.gemms.size(); ++i)
        {
            auto const& extents = inputs->grouped[i].maxElements;
            auto const& tensors = group.gemms[i].tensors();
            ASSERT_EQ(extents.size(), tensors.size());
            for(auto t : {ContractionProblemGemm::TENSOR::A,
                          ContractionProblemGemm::TENSOR::B,
                          ContractionProblemGemm::TENSOR::C,
                          ContractionProblemGemm::TENSOR::D})
                EXPECT_EQ(extents[t], tensors[t].totalAllocatedElements());
        }
    };
    check(init.prepareCPUInputs(group));
    check(init.prepareGPUInputs(group));
    check(init.prepareCPUInputs(group));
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
                    for(size_t index = 0; index < expected.size(); ++index)
                        expected[index] = static_cast<float>(index % desc.sizes()[0]);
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
    // Universal pointer-array kernels consume the cached tables when bounds checking is off.
    auto const batchMode = GetParam() == BoundsCheckMode::Disable
                               ? ContractionProblemGemm::BATCHMODE::POINTER_ARRAY
                               : ContractionProblemGemm::BATCHMODE::STRIDED;
    setOption(args, "batch-mode", static_cast<int>(batchMode));
    setOption(args, "bounds-check", GetParam());
    setOption(args, "verify-upload-skip", true);

    TensileLite::Client::ClientProblemFactory factory(args);
    TensileLite::Client::DataInitialization   dataInit(args, factory);
    ASSERT_EQ(factory.problems().size(), 4u);

    TensileLite::Client::TimingEvents const noEvents({}, 0, 0);
    for(size_t k = 0; k < factory.problems().size(); k++)
    {
        auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[k]);
        ASSERT_EQ(problem.batchMode(), batchMode);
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

namespace
{
    auto packedBatchArgs(size_t batches)
    {
        auto args = makeMinimalClientArgs(0);
        setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
        setOption(args, "problem-size", std::vector<std::vector<size_t>>{{16, 16, batches, 96}});
        setOption(args, "type", rocisa::DataType::Float4);
        for(auto name : {"a-type", "compute-input-type-A"})
            setOption(args, name, rocisa::DataType::Float4);
        for(auto name : {"b-type", "compute-input-type-B"})
            setOption(args, name, rocisa::DataType::Float6);
        setOption(args, "a-strides", std::vector<std::vector<size_t>>{{1, 96, 4096}});
        setOption(args, "b-strides", std::vector<std::vector<size_t>>{{1, 96, 2304}});
        setOption(args, "init-a", InitMode::One);
        setOption(args, "init-b", InitMode::One);
        setOption(args, "batch-mode", 1);
        return args;
    }
}

class DataInitializationPackedBatches : public ::testing::Test
{
protected:
    void SetUp() override
    {
        if(DataTypeInfo::Get(rocisa::DataType::Float4).elementSize != 0.5f
           || DataTypeInfo::Get(rocisa::DataType::Float6).elementSize != 0.75f)
            GTEST_SKIP() << "requires packed FP4 and FP6 storage";
        int devices = 0;
        if(hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
            GTEST_SKIP() << "No HIP device";
    }
};

TEST_F(DataInitializationPackedBatches, TablePointsToEachCopiedBatch)
{
    using TensileLite::Client::BoundsCheckMode;
    for(auto mode :
        {BoundsCheckMode::Disable, BoundsCheckMode::NaN, BoundsCheckMode::GuardPageBack})
    {
        SCOPED_TRACE(::testing::Message() << mode);
        auto args = packedBatchArgs(3);
        setOption(args, "bounds-check", mode);
        // K = 96 expands to 128 in the staged FP4 operand.
        bool const swizzled = mode != BoundsCheckMode::Disable;
        setOption(args, "swizzle-tensor-a", swizzled);
        TensileLite::Client::ClientProblemFactory factory(args);
        UploadCacheProbe                          init(args, factory);
        auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
        init.prepareCPUInputs(problem);
        auto inputs = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
            init.prepareGPUInputs(problem));
        ASSERT_TRUE(inputs);
        for(size_t i = 0; i < 2; ++i)
        {
            auto const& desc = problem.tensors()[i];
            SCOPED_TRACE(desc.getName());
            auto const* first = static_cast<uint8_t const*>(i == 0 ? inputs->a : inputs->b);
            auto        table = i == 0 ? inputs->batchA : inputs->batchB;
            ASSERT_NE(table, nullptr);
            std::array<void const*, 3> addresses{};
            ASSERT_EQ(hipMemcpy(addresses.data(), table, sizeof(addresses), hipMemcpyDeviceToHost),
                      hipSuccess);
            size_t const batchBytes = i == 0 ? 4096 / 2 : 2304 * 3 / 4;
            size_t const dataBytes  = i == 0 ? 16 * (swizzled ? 128 : 96) / 2 : 16 * 96 * 3 / 4;
            auto const&  unit       = init.pristine(i, desc);
            auto const*  valid      = static_cast<uint8_t const*>(unit.gpuInput.valid.get());
            for(size_t b = 0; b < addresses.size(); ++b)
            {
                EXPECT_EQ(addresses[b], first + b * batchBytes) << "batch " << b;
                if(addresses[b] == first + b * batchBytes)
                {
                    std::vector<uint8_t> expected(dataBytes), actual(dataBytes);
                    ASSERT_EQ(hipMemcpy(expected.data(),
                                        valid + b * batchBytes,
                                        dataBytes,
                                        hipMemcpyDeviceToHost),
                              hipSuccess);
                    ASSERT_EQ(
                        hipMemcpy(actual.data(), addresses[b], dataBytes, hipMemcpyDeviceToHost),
                        hipSuccess);
                    EXPECT_TRUE(actual == expected) << "uploaded bytes of batch " << b;
                }
            }
            if(mode == BoundsCheckMode::GuardPageBack)
            {
                auto const*  allocation = static_cast<uint8_t const*>(unit.gpuInput.current.get());
                size_t const allocationBytes
                    = i == 0 ? unit.maxElements / 2 : unit.maxElements * 3 / 4;
                EXPECT_EQ(first + 2 * batchBytes + dataBytes, allocation + allocationBytes);
            }
        }
    }
}

TEST_F(DataInitializationPackedBatches, SubByteBatchStartRequiresStridedAddressing)
{
    for(size_t operand = 0; operand < 2; ++operand)
        for(int batchMode : {0, 1, 2})
        {
            SCOPED_TRACE(operand);
            SCOPED_TRACE(batchMode);
            auto args = packedBatchArgs(17);
            setOption(args, "batch-mode", batchMode == 1 ? 1 : 0);
            setOption(args, "strided-batched", batchMode != 2);
            for(auto name : {"b-type", "compute-input-type-B"})
                setOption(args, name, rocisa::DataType::BFloat6);
            if(operand == 0)
                setOption(args, "a-strides", std::vector<std::vector<size_t>>{{1, 96, 4097}});
            else
                setOption(args, "b-strides", std::vector<std::vector<size_t>>{{1, 96, 2306}});
            TensileLite::Client::ClientProblemFactory factory(args);
            DataInitialization                        init(args, factory);
            auto const&                               problem
                = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
            init.prepareCPUInputs(problem);
            if(batchMode)
                EXPECT_THROW(init.prepareGPUInputs(problem), std::invalid_argument);
            else
            {
                auto inputs = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
                    init.prepareGPUInputs(problem));
                ASSERT_TRUE(inputs);
                EXPECT_EQ(operand == 0 ? inputs->batchA : inputs->batchB, nullptr);
                EXPECT_NE(operand == 0 ? inputs->batchB : inputs->batchA, nullptr);
            }
        }
}

TEST_F(DataInitializationPackedBatches, CachedBuffersRefreshTablesAcrossProblems)
{
    auto args = packedBatchArgs(17);
    setOption(args, "batch-mode", 0);
    setOption(args, "problem-size", std::vector<std::vector<size_t>>(3, {16, 16, 17, 96}));
    setOption(args,
              "a-strides",
              std::vector<std::vector<size_t>>{{1, 96, 4096}, {1, 96, 4097}, {1, 96, 6144}});
    setOption(args, "b-strides", std::vector<std::vector<size_t>>(3, {1, 96, 2304}));
    TensileLite::Client::ClientProblemFactory factory(args);
    DataInitialization                        init(args, factory);
    ASSERT_EQ(factory.problems().size(), 3u);
    for(size_t i = 0; i < factory.problems().size(); ++i)
    {
        auto* p = factory.problems()[i].get();
        init.preProblem(p);
        init.prepareCPUInputs(p);
        auto inputs
            = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(init.prepareGPUInputs(p));
        ASSERT_TRUE(inputs);
        if(i == 1)
            EXPECT_EQ(inputs->batchA, nullptr);
        else
        {
            ASSERT_NE(inputs->batchA, nullptr);
            void const* next{};
            ASSERT_EQ(hipMemcpy(&next, inputs->batchA + 1, sizeof(next), hipMemcpyDeviceToHost),
                      hipSuccess);
            EXPECT_EQ(next, static_cast<uint8_t const*>(inputs->a) + (i == 0 ? 2048 : 3072));
        }
    }
}

TEST_F(DataInitializationPackedBatches, StagedBytesFollowTheBatchStrideAcrossProblems)
{
    using TensileLite::Client::detail::stageSwizzledTensor;
    using TensileLite::Client::detail::swizzleStageGeometry;

    auto args = packedBatchArgs(3);
    setOption(args, "swizzle-tensor-a", true);
    setOption(args, "init-a", InitMode::Random);
    setOption(args, "problem-size", std::vector<std::vector<size_t>>(2, {16, 16, 3, 96}));
    setOption(args, "a-strides", std::vector<std::vector<size_t>>{{1, 96, 4096}, {1, 96, 6144}});
    TensileLite::Client::ClientProblemFactory factory(args);
    UploadCacheProbe                          init(args, factory);
    const auto                                epoch = init.inputEpoch();
    for(size_t i : {0, 1, 0})
    {
        SCOPED_TRACE(i);
        auto*       p    = factory.problems().at(i).get();
        auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*p);
        init.preProblem(p);
        init.prepareCPUInputs(p);
        auto inputs
            = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(init.prepareGPUInputs(p));
        ASSERT_TRUE(inputs);
        EXPECT_EQ(init.inputEpoch(), epoch);
        auto const& source
            = init.pristine(ContractionProblemGemm::TENSOR::A, gemm.a()).cpuInput.valid;
        auto const             geometry = swizzleStageGeometry(gemm.a(), true);
        auto const             expected = stageSwizzledTensor(gemm.a(), source.get(), geometry);
        std::vector<std::byte> actual(expected.size());
        ASSERT_EQ(hipMemcpy(actual.data(), inputs->a, actual.size(), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_TRUE(actual == expected) << "batch stride " << geometry.batchStride;
        init.postProblem();
    }
}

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

    // Exposes the source data and staging cache for non-MX tests.
    class SwizzleFastPathProbe : public UploadCacheProbe
    {
    public:
        using UploadCacheProbe::UploadCacheProbe;

        const void* cpuSource(int tensor) const
        {
            return m_vdata[tensor].pristine.begin()->second.cpuInput.valid.get();
        }
        void setAInitMode(InitMode mode)
        {
            m_vdata[ContractionProblemGemm::TENSOR::A].init = mode;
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
        void useGfx1250ScaleLayout()
        {
            m_mxScaleLayout = hipblaslt::hostnumerics::MxScaleStorageLayout::FastDimensionTiles;
        }
        using DataInitialization::initializeCPUInputs;
        InitMode initOf(int tensor) const
        {
            return m_vdata[tensor].init;
        }
        void useGfx950ScaleLayout()
        {
            // Exercise the host layout code on any HIP device; no gfx950 kernel is launched.
            m_mxScaleLayout = hipblaslt::hostnumerics::MxScaleStorageLayout::Tile32x8;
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

    bool deviceIsGfx950()
    {
        hipDeviceProp_t prop{};
        EXPECT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess)
            << "Failed to get device properties";
        return std::string(prop.gcnArchName).find("gfx950") != std::string::npos;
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

    // The canonical buffer follows the operand descriptor. The gfx950 kernel reads
    // [free, K block] scales in 32 x 8 tiles, with zero in every padding byte.
    std::vector<uint8_t> expectedGfx950Scales(std::vector<uint8_t> const& canonical,
                                              TensorDescriptor const&     descriptor,
                                              bool                        kFast,
                                              size_t                      freeSize,
                                              size_t                      kBlocks)
    {
        using roc::hostnumerics::amd_gpu_layout::MxScaleStoragePlan;
        auto const           plan    = MxScaleStoragePlan::tile32x8({freeSize, kBlocks});
        size_t const         batches = descriptor.sizes().at(2);
        std::vector<uint8_t> expected(batches * plan.physicalByteCount(), 0);
        for(size_t batch = 0; batch < batches; ++batch)
            for(size_t mn = 0; mn < freeSize; ++mn)
                for(size_t kb = 0; kb < kBlocks; ++kb)
                {
                    size_t const source
                        = kFast ? descriptor.index(kb, mn, batch) : descriptor.index(mn, kb, batch);
                    size_t const destination = batch * plan.physicalByteCount()
                                               + plan.transform().physicalIndex(mn * kBlocks + kb);
                    expected.at(destination) = canonical.at(source);
                }
        return expected;
    }

    std::vector<uint8_t> deviceMXScaleA(std::shared_ptr<TensileLite::ProblemInputs> const& inputs,
                                        ContractionProblemGemm const&                      problem)
    {
        auto const* gemmInputs = dynamic_cast<TensileLite::ContractionInputs const*>(inputs.get());
        std::vector<uint8_t> bytes(problem.mxsa().totalAllocatedBytes());
        HIP_CHECK_EXC(
            hipMemcpy(bytes.data(), gemmInputs->mxsa, bytes.size(), hipMemcpyDeviceToHost));
        return bytes;
    }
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
// must take the slow path (preProblem invalidates the prepared layout).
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
    MXReuseProbe         dataInit(args, factory);
    auto const&          gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
    dataInit.initializeCPUInputs(gemm);

    auto const scales = dataInit.canonicalBytes(ContractionProblemGemm::TENSOR::MXSA, gemm.mxsa());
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
        MXReuseProbe         dataInit(args, factory);
        auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
        dataInit.initializeCPUInputs(gemm);

        std::array<float, 2> values{};
        for(int s = 0; s < 2; s++)
        {
            int const tensor = s == 0 ? ContractionProblemGemm::TENSOR::SCALEA
                                      : ContractionProblemGemm::TENSOR::SCALEB;
            EXPECT_EQ(gemm.tensors()[tensor].dataType(), rocisa::DataType::Float);
            auto const bytes = dataInit.canonicalBytes(tensor, gemm.tensors()[tensor]);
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
        MXReuseProbe         dataInit(args, factory);
        auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
        dataInit.initializeCPUInputs(gemm);
        std::vector<std::vector<uint8_t>> bytes;
        for(int t : tensors)
        {
            auto const& desc = gemm.tensors()[t];
            bytes.push_back(dataInit.canonicalBytes(t, desc));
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
            MXReuseProbe         dataInit(args, factory);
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

TEST(DataInitializationBoundsCheck, PackedMxOperandsPreserveHostDataAndFloatOutputGuards)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
        GTEST_SKIP() << "DataInitialization allocates HIP buffers";

    using Tensor = ContractionProblemGemm::TENSOR;
    for(auto type : {rocisa::DataType::Float4, rocisa::DataType::Float6, rocisa::DataType::BFloat6})
    {
        SCOPED_TRACE(static_cast<int>(type));
        // TN with a whole number of packs along K, and partial tiles along M and N.
        auto args = makeMXLaunchArgs({{3, 5, 1, 64}});
        setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
        setOption(args, "type", rocisa::DataType::Float);
        for(auto name : {"a-type", "b-type", "compute-input-type-A", "compute-input-type-B"})
            setOption(args, name, type);
        for(auto name : {"init-a", "init-b", "init-mx-a", "init-mx-b"})
            setOption(args, name, InitMode::Random);
        setOption(args, "bounds-check", TensileLite::Client::BoundsCheckMode::NaN);
        setOption(args, "init-d", InitMode::Zero);
        setOption(args, "init-alpha", InitMode::One);
        setOption(args, "init-beta", InitMode::Zero);
        TensileLite::Client::ClientProblemFactory factory(args);
        UploadCacheProbe                          init(args, factory);
        auto const& problem = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);
        auto        inputs  = init.prepareCPUInputs(problem);
        auto const& data    = dynamic_cast<TensileLite::ContractionInputs const&>(*inputs);

        for(auto tensor : {Tensor::A, Tensor::B})
        {
            auto const& desc = problem.tensors()[tensor];
            ASSERT_EQ(desc.dataType(), type);
            auto const& pristine = init.pristine(tensor, desc);
            auto const* valid    = static_cast<uint8_t const*>(pristine.cpuInput.valid.get());
            auto const* raw = static_cast<uint8_t const*>(tensor == Tensor::A ? data.a : data.b);
            auto const* current = static_cast<uint8_t const*>(pristine.cpuInput.current.get());
            const auto  bytes
                = TensileLite::multiplyElementSize(pristine.maxElements, desc.elementBytes());
            ASSERT_GT(raw, current);
            const size_t front = static_cast<size_t>(raw - current);
            const size_t after = front + desc.totalAllocatedBytes();
            ASSERT_LT(after, bytes);
            const auto isMarker = [](uint8_t byte) { return byte == 0xff; };
            EXPECT_TRUE(std::all_of(current, raw, isMarker));
            EXPECT_EQ(std::memcmp(raw, valid, desc.totalAllocatedBytes()), 0);
            EXPECT_TRUE(std::all_of(current + after, current + bytes, isMarker));
        }
        auto const& output  = init.pristine(Tensor::D, problem.d());
        auto const* current = static_cast<float const*>(output.cpuInput.current.get());
        auto const* out     = static_cast<float const*>(data.d);
        ASSERT_GT(out, current);
        ASSERT_LT(out + problem.d().totalAllocatedElements(), current + output.maxElements);
        EXPECT_EQ(out[0], 0.0f);
        EXPECT_TRUE(std::isinf(out[-1]));
        EXPECT_TRUE(std::isinf(out[problem.d().totalAllocatedElements()]));
    }
}

TEST(DataInitializationBoundsCheck, PackedRowsSharePartialBytesWithInputGuards)
{
    if(DataTypeInfo::Get(rocisa::DataType::Float4).elementSize != 0.5f
       || DataTypeInfo::Get(rocisa::DataType::Float6).elementSize != 0.75f)
        GTEST_SKIP() << "requires packed FP4 and FP6 storage";
    int devices = 0;
    if(hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
        GTEST_SKIP() << "DataInitialization allocates HIP buffers";

    for(auto type : {rocisa::DataType::Float4, rocisa::DataType::Float6, rocisa::DataType::BFloat6})
    {
        SCOPED_TRACE(static_cast<int>(type));
        auto args = makeMXLaunchArgs({{3, 8, 1, 64}});
        setOption(args, "a-type", type);
        setOption(args, "compute-input-type-A", type);
        setOption(args, "init-a", InitMode::Zero);
        setOption(args, "init-mx-a", InitMode::One);
        setOption(args, "a-strides", std::vector<std::vector<size_t>>{{1, 35}});
        setOption(args, "bounds-check", TensileLite::Client::BoundsCheckMode::NaN);
        TensileLite::Client::ClientProblemFactory factory(args);
        DataInitialization                        init(args, factory);
        auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*factory.problems()[0]);

        // Each row has three zero values followed by an all-ones gap.
        const size_t         bits = type == rocisa::DataType::Float4 ? 4 : 6;
        std::vector<uint8_t> expected(gemm.a().totalAllocatedBytes(), 0xff);
        for(size_t row = 0; row < 64; ++row)
            for(size_t bit = row * 35 * bits; bit < (row * 35 + 3) * bits; ++bit)
                expected[bit / 8] &= static_cast<uint8_t>(~(1u << (bit % 8)));

        auto cpu = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
            init.prepareCPUInputs(gemm));
        auto gpu = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
            init.prepareGPUInputs(gemm));
        ASSERT_TRUE(cpu && gpu);
        EXPECT_EQ(std::memcmp(cpu->a, expected.data(), expected.size()), 0);
        std::vector<uint8_t> actual(expected.size());
        ASSERT_EQ(hipMemcpy(actual.data(), gpu->a, actual.size(), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_EQ(actual, expected);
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

TEST(DataInitializationMXReuse, SolutionRefreshPreservesGuardedReferenceInputs)
{
    using Tensor = ContractionProblemGemm::TENSOR;
    auto args    = makeMXLaunchArgs({{128, 128, 1, 512}});
    setOption(args, "bounds-check", TensileLite::Client::BoundsCheckMode::NaN);
    setOption(args, "a-strides", std::vector<std::vector<size_t>>{{1, 160}});
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              init(args, factory);
    init.useGfx950ScaleLayout();
    auto*       problem = factory.problems()[0].get();
    auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
    init.preProblem(problem);
    auto reference
        = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(init.prepareCPUInputs(problem));
    ASSERT_TRUE(reference);
    init.prepareGPUInputs(problem);

    auto checkReference = [&] {
        const auto canonical = init.canonicalBytes(Tensor::A, gemm.a());
        // E4M3 padding stays 0x7f between rows and on both sides of the tensor.
        std::vector<uint8_t> expected(canonical.size(), 0x7f);
        for(size_t k = 0; k < gemm.boundSize(0); ++k)
        {
            const size_t offset = k * gemm.a().strides()[1];
            std::copy_n(canonical.data() + offset, gemm.freeSizeA(0), expected.data() + offset);
        }
        const auto* a = static_cast<uint8_t const*>(reference->a);
        EXPECT_EQ(std::memcmp(a, expected.data(), expected.size()), 0);
        EXPECT_EQ(a[-1], 0x7f);
        EXPECT_EQ(a[expected.size()], 0x7f);
        const auto scales = init.canonicalBytes(Tensor::MXSA, gemm.mxsa());
        EXPECT_EQ(std::memcmp(reference->mxsa, scales.data(), scales.size()), 0);
    };
    checkReference();

    ContractionSolution solution;
    setMXSolution(solution, 1, 128);
    const auto epoch = init.inputEpoch();
    init.preSolution(&solution);
    EXPECT_EQ(init.inputEpoch(&solution), epoch);
    checkReference();

    init.invalidateHostData(Tensor::A, gemm.a());
    setMXSolution(solution, 1, 64);
    init.preSolution(&solution);
    EXPECT_GT(init.inputEpoch(&solution), epoch);
    checkReference();
}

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

struct MXUploadCase
{
    rocisa::DataType type;
    bool             kFastA;
    bool             testPadding;
};

class DataInitializationMXUploadTest
    : public ::testing::TestWithParam<std::tuple<int, MXUploadCase>>
{
};

TEST_P(DataInitializationMXUploadTest, CanonicalAndSwizzledTransitionsReplaceWholeScaleBuffers)
{
    SKIP_IF_NO_DEVICE();
    auto const [generator, test]           = GetParam();
    auto const [type, kFastA, testPadding] = test;
    // The aligned control uses a single batch. The other shapes pad both free
    // dimensions and end partway through the tenth K block.
    auto args = testPadding ? makeMXLaunchArgs({{48, 66, 2, 300}, {160, 160, 2, 512}})
                            : makeMXLaunchArgs({{128, 128, 1, 512}, {256, 256, 1, 512}});
    setOption(args,
              "problem-identifier",
              std::string(kFastA ? "Contraction_l_Alik_Bjlk_Cijk_Dijk"
                                 : "Contraction_l_Ailk_Bljk_Cijk_Dijk"));
    for(auto option : {"type", "a-type", "b-type", "compute-input-type-A", "compute-input-type-B"})
        setOption(args, option, type);
    if(testPadding)
        for(auto option : {"a-strides", "b-strides"})
            setOption(args, option, std::vector<std::vector<size_t>>{{1, 320}, {}});
    setOption(args, "mx-data-generator", generator);
    setOption(args, "verify-upload-skip", true);
    TensileLite::Client::ClientProblemFactory factory(args);
    // Use the gfx950 descriptor padding on every HIP device.
    for(auto const& item : factory.problems())
    {
        auto& p = dynamic_cast<ContractionProblemGemm&>(*item);
        p.setMXScaleA(rocisa::DataType::E8, 32, {}, true);
        p.setMXScaleB(rocisa::DataType::E8, 32, {}, true);
    }
    MXReuseProbe init(args, factory);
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
    for(size_t operand = 0; operand < 2; ++operand)
    {
        bool const isA = operand == 0;
        SCOPED_TRACE(isA ? "MXSA" : "MXSB");
        auto const&  desc    = isA ? gemm.mxsa() : gemm.mxsb();
        size_t const free    = isA ? gemm.freeSizeA(0) : gemm.freeSizeB(0);
        size_t const block   = isA ? gemm.mxBlockA() : gemm.mxBlockB();
        size_t const kBlocks = TensileLite::CeilDivide(gemm.boundSize(0), block);
        auto         expected
            = expectedGfx950Scales(unpermuted[operand], desc, isA == kFastA, free, kBlocks);
        EXPECT_EQ(swizzled[operand], expected);
        EXPECT_NE(swizzled[operand], unpermuted[operand]);
    }
    EXPECT_EQ(run(canonical), unpermuted); // canonical upload cache hit
    EXPECT_EQ(run(swizzle), swizzled); // canonical tag must be invalidated
    EXPECT_EQ(run(canonical), unpermuted); // swizzled bytes must be replaced
    init.postProblem();
}

INSTANTIATE_TEST_SUITE_P(
    GeneratorModes,
    DataInitializationMXUploadTest,
    ::testing::Combine(::testing::Values(0, 1),
                       ::testing::Values(MXUploadCase{rocisa::DataType::Float8, false, false},
                                         MXUploadCase{rocisa::DataType::Float4, false, true},
                                         MXUploadCase{rocisa::DataType::Float4, true, true},
                                         MXUploadCase{rocisa::DataType::Float8, false, true},
                                         MXUploadCase{rocisa::DataType::Float8, true, true})));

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

    auto                                      args = makeMXLaunchArgs({{128, 128, 1, 512}});
    TensileLite::Client::ClientProblemFactory factory(args);
    MXReuseProbe                              dataInit(args, factory);
    auto*                                     problem = factory.problems()[0].get();
    auto const&         gemm = dynamic_cast<ContractionProblemGemm const&>(*problem);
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

namespace
{
    // Exposes the host-side source of each tensor so the staged upload can be checked.
    class SwizzleProbe : public TensileLite::Client::DataInitialization
    {
    public:
        using DataInitialization::DataInitialization;

        const void* cpuSource(int tensor) const
        {
            return m_vdata[tensor].pristine.begin()->second.cpuInput.valid.get();
        }
    };

} // namespace

// SwizzleTensorA/B: prepareGPUInputs allocates the padded buffer, stages the source into the
// swizzled layout and uploads it (a second call reuses the cached staging).
TEST(DataInitializationSwizzle, UploadsTheStagedLayoutForAAndB)
{
    using TensileLite::Client::detail::stageSwizzledTensor;
    using TensileLite::Client::detail::swizzleStageGeometry;

    // The default solution is not a subtile one: K is padded to 64 bytes whatever the device.
    const bool padTo64Bytes = true;

    auto args = makeMXLaunchArgs({{48, 40, 1, 100}});
    setOption(args, "mx-a-block", 0);
    setOption(args, "mx-b-block", 0);
    setOption(args, "mx-scale-format", 0);
    // Swizzled operands are K-fastest (TN): A is [K, M], B is [K, N].
    setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
    setOption(args, "swizzle-tensor-a", true);
    setOption(args, "swizzle-tensor-b", true);
    TensileLite::Client::ClientProblemFactory factory(args);
    SwizzleProbe                              dataInit(args, factory);
    ContractionSolution                       solution;
    auto*                                     problem = factory.problems()[0].get();
    auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*problem);
    ASSERT_TRUE(gemm.swizzleTensorA());
    ASSERT_TRUE(gemm.swizzleTensorB());

    dataInit.preProblem(problem);
    dataInit.preSolution(&solution);
    for(int pass = 0; pass < 2; ++pass) // the second pass takes the cached-staging path
    {
        auto const inputs = dataInit.prepareGPUInputs(problem);
        auto const* gemmInputs
            = dynamic_cast<TensileLite::ContractionInputs const*>(inputs.get());
        ASSERT_NE(gemmInputs, nullptr);
        struct
        {
            int                     tensor;
            const void*             device;
            TensorDescriptor const& desc;
        } const tensors[] = {{ContractionProblemGemm::TENSOR::A, gemmInputs->a, gemm.a()},
                             {ContractionProblemGemm::TENSOR::B, gemmInputs->b, gemm.b()}};
        for(auto const& t : tensors)
        {
            const auto geom     = swizzleStageGeometry(t.desc, padTo64Bytes);
            auto       expected = stageSwizzledTensor(t.desc, dataInit.cpuSource(t.tensor), geom);
            auto       got      = readDevice(t.device, expected.size());
            EXPECT_EQ(std::memcmp(got.data(), expected.data(), got.size()), 0)
                << "tensor " << t.tensor << " pass " << pass;
        }
    }
    dataInit.postSolution();
    dataInit.postProblem();
}

// =============================================================================
//   Section 4 — direct calls into TensileLite::Client::detail
// =============================================================================
TEST(TensileMxGenerationTranslation, MapsTypesAndInitializationPolicy)
{
    using namespace roc::hostnumerics;

    const MxTensor generated = dt::generateMxData(rocisa::DataType::Float4,
                                                  rocisa::DataType::E5M3,
                                                  Shape{8, 4},
                                                  8,
                                                  0,
                                                  4,
                                                  InitMode::Random,
                                                  InitMode::One,
                                                  17,
                                                  false);
    EXPECT_EQ(generated.data.type(), ScalarType::Float4E2M1);
    EXPECT_EQ(generated.scales.type(), ScalarType::E5M3);
}

TEST(TensileMxGenerationTranslation, PreservesTheFullCallerSeed)
{
    using namespace roc::hostnumerics;

    const auto generateWithSeed = [](uint64_t seed) {
        return dt::generateMxData(rocisa::DataType::Float4,
                                  rocisa::DataType::E8,
                                  Shape{32, 4},
                                  32,
                                  0,
                                  32,
                                  InitMode::Random,
                                  InitMode::One,
                                  seed,
                                  false);
    };
    const MxTensor first  = generateWithSeed(17);
    const MxTensor replay = generateWithSeed(17);
    const MxTensor other  = generateWithSeed(17 + (uint64_t{1} << 40));

    EXPECT_TRUE(std::ranges::equal(first.data.rawEncodedBackingStorage(),
                                   replay.data.rawEncodedBackingStorage()));
    EXPECT_FALSE(std::ranges::equal(first.data.rawEncodedBackingStorage(),
                                    other.data.rawEncodedBackingStorage()));
}

TEST(TensileMxGenerationTranslation, TrigonometricFp8UsesVariedBlockScales)
{
    using namespace roc::hostnumerics;
    const auto generated
        = dt::generateMxData(rocisa::DataType::Float8,
                             rocisa::DataType::E8,
                             Shape{128, 16},
                             128,
                             0,
                             32,
                             InitMode::TrigSin,
                             InitMode::TrigSin,
                             TensileLite::Client::stableDataInitializationStream("a"),
                             false);
    const auto scales              = generated.scales.rawEncodedBackingStorage();
    const auto [smallest, largest] = std::ranges::minmax(scales);
    EXPECT_LT(smallest, largest);
    EXPECT_GT(smallest, std::byte{119});
    EXPECT_LE(largest, std::byte{127});
}

TEST(TensileMxGenerationTranslation, MapsArchitectureToPhysicalScaleLayout)
{
    using hipblaslt::hostnumerics::MxScaleStorageLayout;

    EXPECT_EQ(dt::mxScaleStorageLayoutForArchName("gfx950"), MxScaleStorageLayout::Tile32x8);
    EXPECT_EQ(dt::mxScaleStorageLayoutForArchName("gfx950:sramecc+:xnack-"),
              MxScaleStorageLayout::Tile32x8);
    EXPECT_EQ(dt::mxScaleStorageLayoutForArchName("gfx1250"),
              MxScaleStorageLayout::FastDimensionTiles);
    EXPECT_EQ(dt::mxScaleStorageLayoutForArchName("gfx942"), MxScaleStorageLayout::Natural);
}

// One scale must cover a whole MX block of K. Every element of a block shares its scale
// index, and its reference value divided by that scale lies on the FP4 E2M1 grid.
class TensileMxBlockScaleGranularity : public ::testing::TestWithParam<size_t>
{
};

TEST_P(TensileMxBlockScaleGranularity, BlockSharesOneScale)
{
    using namespace roc::hostnumerics;

    const size_t   mxBlock   = GetParam();
    const size_t   K         = 512;
    const size_t   M         = 64;
    const MxTensor generated = dt::generateMxData(rocisa::DataType::Float4,
                                                  rocisa::DataType::E8,
                                                  Shape{K, M},
                                                  K,
                                                  0,
                                                  mxBlock,
                                                  InitMode::Random,
                                                  InitMode::Random,
                                                  29,
                                                  false);
    ASSERT_EQ(generated.scales.elementCount(), (K / mxBlock) * M);

    const std::array<double, 8> grid{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const auto                  decoded = generated.dequantize();
    for(size_t m = 0; m < M; ++m)
        for(size_t k = 0; k < K; ++k)
        {
            const double scale = generated.scales.loadAs<double>({m, k / mxBlock}, truncateAndWrap);
            EXPECT_EQ(decoded.loadAs<double>({k, m}, truncateAndWrap),
                      scale * generated.data.loadAs<double>({k, m}, truncateAndWrap));
            ASSERT_GT(scale, 0.0);
            const double quotient
                = std::abs(decoded.loadAs<double>({k, m}, truncateAndWrap)) / scale;
            EXPECT_TRUE(std::ranges::any_of(
                grid, [&](double value) { return std::abs(quotient - value) <= 1e-6; }))
                << quotient << " at k=" << k << " m=" << m;
        }
}

INSTANTIATE_TEST_SUITE_P(MxBlockSizes,
                         TensileMxBlockScaleGranularity,
                         ::testing::Values(size_t{32}, size_t{128}));

namespace
{
    roc::hostnumerics::Tensor mxScales(roc::hostnumerics::ScalarType type,
                                       roc::hostnumerics::Shape      shape,
                                       std::vector<uint8_t>          bytes)
    {
        return roc::hostnumerics::Tensor::copyEncodedBackingStorage(
            type,
            roc::hostnumerics::Layout::contiguousLastDimensionFastest(std::move(shape)),
            std::as_bytes(std::span<const uint8_t>(bytes)));
    }

    std::vector<uint8_t> mxScaleBytes(const roc::hostnumerics::Tensor& scales)
    {
        std::vector<size_t> all(scales.elementCount());
        std::iota(all.begin(), all.end(), size_t{0});
        const auto flat = scales.copySelectedElements(
            all, roc::hostnumerics::Permutation::identity(scales.shape().rank()));
        std::vector<uint8_t> result;
        for(const std::byte byte : flat.rawEncodedBackingStorage())
            result.push_back(std::to_integer<uint8_t>(byte));
        return result;
    }

    constexpr auto kE8 = roc::hostnumerics::ScalarType::E8M0Zero;
}

// A K-fast operand's scales are [free, K block]; a 2-row tile keeps each column's maximum.
TEST(TileMxScalesAlongFreeDimension, KFastTakesGroupMaximumPerKBlock)
{
    const auto tiled = dt::tileMxScalesAlongFreeDimension(
        mxScales(kE8, {4, 2}, {10, 1, 3, 20, 7, 7, 7, 8}), 0, 2);
    EXPECT_EQ(tiled.shape(), (roc::hostnumerics::Shape{2, 2}));
    EXPECT_EQ(mxScaleBytes(tiled), (std::vector<uint8_t>{10, 20, 7, 8}));
}

TEST(TileMxScalesAlongFreeDimension, KSlowTakesGroupMaximumPerKBlock)
{
    const auto tiled = dt::tileMxScalesAlongFreeDimension(
        mxScales(kE8, {2, 4}, {10, 3, 7, 7, 1, 20, 7, 8}), 1, 2);
    EXPECT_EQ(tiled.shape(), (roc::hostnumerics::Shape{2, 2}));
    EXPECT_EQ(mxScaleBytes(tiled), (std::vector<uint8_t>{10, 7, 20, 8}));
}

TEST(TileMxScalesAlongFreeDimension, PartialLastTileStopsAtTheFreeDimension)
{
    const auto tiled = dt::tileMxScalesAlongFreeDimension(mxScales(kE8, {3, 1}, {5, 9, 4}), 0, 2);
    EXPECT_EQ(mxScaleBytes(tiled), (std::vector<uint8_t>{9, 4}));
}

// The maximum keeps NaN, whose 0xFF byte orders above every finite E8M0 scale.
TEST(TileMxScalesAlongFreeDimension, NaNDominatesItsTile)
{
    const auto tiled
        = dt::tileMxScalesAlongFreeDimension(mxScales(kE8, {2, 1}, {0x7F, 0xFF}), 0, 2);
    EXPECT_EQ(mxScaleBytes(tiled), (std::vector<uint8_t>{0xFF}));
}

// Without an exponent-ordered encoding, each tile keeps its first scale.
TEST(TileMxScalesAlongFreeDimension, NonExponentScaleKeepsFirstOfEachTile)
{
    const auto tiled = dt::tileMxScalesAlongFreeDimension(
        mxScales(roc::hostnumerics::ScalarType::E4M3, {4, 1}, {5, 9, 4, 1}), 0, 2);
    EXPECT_EQ(mxScaleBytes(tiled), (std::vector<uint8_t>{5, 4}));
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
        std::vector<uint8_t> out(staged.size());
        std::memcpy(out.data(), staged.data(), out.size());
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
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size()), 0);
}

TEST_F(DataInitializationPackedBatches, SwizzleRealignsSourceNibblesAtKernelByteOffsets)
{
    using TensileLite::Client::BoundsCheckMode;
    for(auto [k, rows, batches, stride] : {std::array<size_t, 4>{96, 16, 3, 4097},
                                           std::array<size_t, 4>{63, 16, 3, 2049},
                                           std::array<size_t, 4>{63, 15, 4, 2049}})
        for(auto mode :
            {BoundsCheckMode::Disable, BoundsCheckMode::NaN, BoundsCheckMode::GuardPageBack})
        {
            SCOPED_TRACE(::testing::Message() << "K " << k << " batches " << batches << " stride "
                                              << stride << " bounds " << mode);
            auto args = packedBatchArgs(batches);
            setOption(args, "batch-mode", 0);
            setOption(args, "swizzle-tensor-a", true);
            setOption(args, "init-a", InitMode::Random);
            setOption(args, "bounds-check", mode);
            setOption(
                args, "problem-size", std::vector<std::vector<size_t>>{{rows, 16, batches, k}});
            setOption(args, "a-strides", std::vector<std::vector<size_t>>{{1, k, stride}});
            for(auto name : {"b-type", "compute-input-type-B"})
                setOption(args, name, rocisa::DataType::Float8);
            TensileLite::Client::ClientProblemFactory factory(args);
            UploadCacheProbe                          init(args, factory);
            auto*                                     problem = factory.problems()[0].get();
            auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*problem);
            init.preProblem(problem);
            init.prepareCPUInputs(problem);
            auto& unit = init.pristine(ContractionProblemGemm::TENSOR::A, gemm.a());
            EXPECT_EQ(unit.maxElements % 2, 0u);
            auto const* source = static_cast<uint8_t const*>(unit.cpuInput.valid.get());
            for(bool subtile : {false, true})
            {
                SCOPED_TRACE(subtile);
                ContractionSolution solution;
                solution.sizeMapping.useSubtileImpl = subtile;
                init.preSolution(&solution);
                auto gpu = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
                    init.prepareGPUInputs(problem));
                ASSERT_TRUE(gpu);
                EXPECT_EQ(gpu->batchA, nullptr);
                // The kernel right-shifts (batch * stride) to form its byte address.
                size_t const         rowUnit    = subtile ? 32 : 64;
                size_t const         rowBytes   = ((k + 1) / 2 + rowUnit - 1) / rowUnit * rowUnit;
                size_t const         blockBytes = 16 * rowBytes;
                std::vector<uint8_t> expected((batches - 1) * stride / 2 + blockBytes,
                                              mode == BoundsCheckMode::NaN ? 0xff : 0);
                for(size_t batch = 0; batch < batches; ++batch)
                {
                    auto* block = expected.data() + batch * stride / 2;
                    std::fill_n(block, blockBytes, 0);
                    for(size_t row = 0; row < rows; ++row)
                        for(size_t lane = 0; lane < k; ++lane)
                        {
                            size_t const  index = batch * stride + row * k + lane;
                            uint8_t const code  = (source[index / 2] >> (4 * (index % 2))) & 0xf;
                            block[swizzledOffset(row, lane / 2, rowBytes)] |= code
                                                                              << (4 * (lane % 2));
                        }
                }
                std::vector<uint8_t> actual(expected.size());
                ASSERT_EQ(hipMemcpy(actual.data(), gpu->a, actual.size(), hipMemcpyDeviceToHost),
                          hipSuccess);
                EXPECT_TRUE(actual == expected);
                if(mode == BoundsCheckMode::GuardPageBack)
                    EXPECT_EQ(static_cast<uint8_t const*>(gpu->a) + expected.size(),
                              static_cast<uint8_t const*>(unit.gpuInput.current.get())
                                  + unit.maxElements / 2);
                init.postSolution();
            }
            init.postProblem();
        }
}

TEST_F(DataInitializationPackedBatches, EmptySwizzledInputsHaveNoPhysicalExtent)
{
    using TensileLite::Client::BoundsCheckMode;
    for(bool standalone : {true, false})
        for(auto mode :
            {BoundsCheckMode::Disable, BoundsCheckMode::NaN, BoundsCheckMode::GuardPageBack})
        {
            SCOPED_TRACE(::testing::Message() << "standalone " << standalone << " bounds " << mode);
            auto args = makeMinimalClientArgs(0);
            setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
            for(auto name : {"type", "a-type", "compute-input-type-A"})
                setOption(args, name, rocisa::DataType::Float4);
            std::vector<std::vector<size_t>> sizes{{16, 16, 0, 96}};
            std::vector<std::vector<size_t>> strides{{1, 96, 1536}};
            if(!standalone)
            {
                sizes   = {{16, 16, 2, 128}, {16, 16, 0, 96}, {16, 16, 2, 0}};
                strides = {{1, 128, 2048}, {1, 96, 1536}, {1, 0, 4096}};
            }
            setOption(args, "problem-size", sizes);
            setOption(args, "a-strides", strides);
            setOption(args, "swizzle-tensor-a", true);
            setOption(args, "bounds-check", mode);

            TensileLite::Client::ClientProblemFactory factory(args);
            DataInitialization                        init(args, factory);
            for(auto const& p : factory.problems())
            {
                SCOPED_TRACE(p->description());
                auto const& gemm = dynamic_cast<ContractionProblemGemm const&>(*p);
                init.preProblem(p.get());
                auto gpu = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
                    init.prepareGPUInputs(gemm));
                ASSERT_TRUE(gpu);
                if(gemm.a().totalLogicalElements() == 0)
                {
                    EXPECT_EQ(gemm.a().totalAllocatedElements(), 0u);
                    auto const geometry
                        = TensileLite::Client::detail::swizzleStageGeometry(gemm.a(), true);
                    EXPECT_EQ(geometry.totalNative, 0u);
                    EXPECT_EQ(gpu->batchA, nullptr);
                    if(standalone)
                        EXPECT_EQ(gpu->a, nullptr);
                    if(gemm.boundSize(0) == 0)
                        EXPECT_NE(gpu->d, nullptr);
                }
                init.postProblem();
            }
        }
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
    SwizzleFastPathProbe                       dataInit(args, factory);

    ContractionSolution solution;

    std::vector<std::vector<uint8_t>> gpuA(3);
    for(size_t pi = 0; pi < 3; ++pi)
    {
        auto*       problem = factory.problems()[pi].get();
        auto const& gemm    = dynamic_cast<ContractionProblemGemm const&>(*problem);
        dataInit.preProblem(problem);
        // Revisiting a shape with the same recipe reproduces its input bytes.
        // Change the recipe so a stale cache entry is observable.
        if(pi == 2)
            dataInit.setAInitMode(InitMode::One);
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
        auto const* expectedPtr = reinterpret_cast<uint8_t const*>(expected.data());
        std::vector<uint8_t> expectedBytes(expectedPtr, expectedPtr + expected.size());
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
        auto        got      = readDevice(gi->a, expected.size());
        auto const* ep = reinterpret_cast<uint8_t const*>(expected.data());
        return {std::move(got), {ep, ep + expected.size()}};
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
            auto       got      = readDevice(t.device, expected.size());
            EXPECT_EQ(std::memcmp(got.data(), expected.data(), got.size()), 0)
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

TEST(TileMxScalesAlongFreeDimension, TileExtentOneKeepsEveryScale)
{
    const auto tiled
        = dt::tileMxScalesAlongFreeDimension(mxScales(kE8, {2, 2}, {5, 9, 4, 1}), 0, 1);
    EXPECT_EQ(mxScaleBytes(tiled), (std::vector<uint8_t>{5, 9, 4, 1}));
}

// The offset is (tile + 2 * K block) % 5 - 2, so neighbouring tiles always differ.
TEST(VaryMxScaleTiles, KFastNeighbouringTilesDiffer)
{
    const auto varied = mxScaleBytes(
        dt::varyMxScaleTiles(mxScales(kE8, {4, 2}, std::vector<uint8_t>(8, 0x7F)), 0));
    EXPECT_EQ(varied, (std::vector<uint8_t>{0x7D, 0x7F, 0x7E, 0x80, 0x7F, 0x81, 0x80, 0x7D}));
}

TEST(VaryMxScaleTiles, KSlowMatchesKFastPerTile)
{
    const auto fast = mxScaleBytes(
        dt::varyMxScaleTiles(mxScales(kE8, {3, 2}, std::vector<uint8_t>(6, 0x7F)), 0));
    const auto slow = mxScaleBytes(
        dt::varyMxScaleTiles(mxScales(kE8, {2, 3}, std::vector<uint8_t>(6, 0x7F)), 1));
    for(size_t tile = 0; tile < 3; ++tile)
        for(size_t block = 0; block < 2; ++block)
            EXPECT_EQ(fast[tile * 2 + block], slow[block * 3 + tile]);
}

TEST(VaryMxScaleTiles, KeepsZeroAndNaNAndClampsToFiniteRange)
{
    const auto varied
        = mxScaleBytes(dt::varyMxScaleTiles(mxScales(kE8, {4, 1}, {0x00, 0xFF, 0x01, 0xFE}), 0));
    EXPECT_EQ(varied, (std::vector<uint8_t>{0x00, 0xFF, 0x01, 0xFE}));
}

TEST(TensileMxGenerationTranslation, RejectsUnsupportedTypesAndModes)
{
    using namespace roc::hostnumerics;

    EXPECT_THROW(dt::generateMxData(rocisa::DataType::Float,
                                    rocisa::DataType::E8,
                                    Shape{8, 4},
                                    8,
                                    0,
                                    4,
                                    InitMode::Random,
                                    InitMode::One,
                                    17,
                                    false),
                 std::runtime_error);
    EXPECT_THROW(dt::generateMxData(rocisa::DataType::Float4,
                                    rocisa::DataType::E8,
                                    Shape{8, 4},
                                    8,
                                    0,
                                    4,
                                    InitMode::Free,
                                    InitMode::One,
                                    17,
                                    false),
                 std::runtime_error);
}

TEST(DataInitializationFreivalds, RestoresOutputAndChecksRequestedGuards)
{
    using namespace TensileLite::Client;
    class Reporter : public ResultReporter
    {
    public:
        std::vector<std::string> verdicts;
        void reportValue_string(const std::string& key, const std::string& value) override
        {
            if(key == ResultKey::Validation)
                verdicts.push_back(value);
        }
        void reportValue_uint(const std::string&, uint64_t) override {}
        void reportValue_int(const std::string&, int64_t) override {}
        void reportValue_double(const std::string&, double) override {}
        void reportValue_sizes(const std::string&, const std::vector<size_t>&) override {}
        void reportValue_vecOfSizes(const std::string&,
                                    const std::vector<std::vector<size_t>>&) override
        {
        }
        void finalizeReport() override {}
    };
    auto args = makeMinimalClientArgs(0);
    setOption(args, "problem-size", std::vector<std::vector<size_t>>{{2, 3, 2, 4}});
    setOption(args, "d-strides", std::vector<std::vector<size_t>>{{1, 4, 16}});
    for(const char* name : {"type",
                            "a-type",
                            "b-type",
                            "c-type",
                            "d-type",
                            "compute-input-type-A",
                            "compute-input-type-B"})
        setOption(args, name, rocisa::DataType::Float);
    setOption(args, "init-seed", 0u);
    for(const char* name : {"init-a", "init-b", "init-c", "init-alpha", "init-beta"})
        setOption(args, name, InitMode::One);
    setOption(args, "init-d", InitMode::Two);
    setOption(args, "freivalds", true);
    for(const char* name : {"print-valids",
                            "print-tensor-a",
                            "print-tensor-b",
                            "print-tensor-c",
                            "print-tensor-d",
                            "print-tensor-ref",
                            "print-tensor-bias",
                            "print-tensor-gate",
                            "print-tensor-scale-alpha-vec",
                            "print-tensor-amaxd"})
        setOption(args, name, false);
    setOption(args, "print-max", 8);
    auto device = std::make_shared<DeviceContext>(0, false);
    for(const auto bounds : {BoundsCheckMode::Disable, BoundsCheckMode::NaN})
    {
        SCOPED_TRACE(static_cast<int>(bounds));
        setOption(args, "bounds-check", bounds);
        ClientProblemFactory factory(args);
        auto                 dataInit = std::make_shared<DataInitialization>(args, factory);
        auto*                problem  = factory.problems().front().get();
        auto                 reporter = std::make_shared<Reporter>();
        device->dataInit              = dataInit;
        std::vector<std::shared_ptr<DeviceContext>> devices{device};
        ReferenceValidator                          validator(args);
        validator.setDevices(&devices);
        validator.setReporter(reporter);
        dataInit->preProblem(problem);
        validator.preProblem(problem);
        const TimingEvents events({}, 0, 0);
        for(int attempt = 0; attempt < 4; ++attempt)
        {
            SCOPED_TRACE(attempt);
            validator.preSolution(nullptr);
            EXPECT_EQ(validator.numWarmupRuns(), 1);
            auto inputs               = dataInit->prepareGPUInputs(problem);
            device->inputArr          = {inputs};
            auto&              output = dynamic_cast<TensileLite::ContractionInputs&>(*inputs);
            std::vector<float> observed(26);
            ASSERT_EQ(hipMemcpy(observed.data(),
                                output.d,
                                observed.size() * sizeof(float),
                                hipMemcpyDeviceToHost),
                      hipSuccess);
            for(size_t batch = 0; batch < 2; ++batch)
                for(size_t column = 0; column < 3; ++column)
                    for(size_t row = 0; row < 2; ++row)
                    {
                        const size_t index = batch * 16 + column * 4 + row;
                        EXPECT_EQ(observed[index], 2);
                        observed[index] = 5; // four 1*1 products plus C=1
                    }
            if(bounds == BoundsCheckMode::NaN)
                EXPECT_FALSE(std::isfinite(observed[2]));
            if(attempt == 1)
                observed[17] += 1; // finite fault in the second batch
            if(attempt == 2)
                observed[2] = 5; // padding is checked only when requested
            ASSERT_EQ(hipMemcpyAsync(output.d,
                                     observed.data(),
                                     observed.size() * sizeof(float),
                                     hipMemcpyHostToDevice,
                                     device->stream),
                      hipSuccess);
            validator.postWarmup(events, events);
            validator.validateWarmups({0}, events, events);
            EXPECT_EQ(validator.numWarmupRuns(), 0);
            validator.postSolution();
        }
        EXPECT_EQ(reporter->verdicts,
                  (std::vector<std::string>{"PASSED",
                                            "FAILED",
                                            bounds == BoundsCheckMode::NaN ? "FAILED" : "PASSED",
                                            "PASSED"}));
        EXPECT_EQ(validator.error(), bounds == BoundsCheckMode::NaN ? 2 : 1);
    }
}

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

// A zero-stride batch dimension shares one matrix across batches, so the 3 x 4 x 2 tensor below
// has 12 allocated elements. Trig must fill them once, from batch 0 (sin of the logical index
// 0..11); otherwise batch 1 races to overwrite them with sin(12..23).
TEST(TrigInit, BroadcastDimensionHoldsFirstBatch)
{
    TensorDescriptor desc("a", rocisa::DataType::Float, {3, 4, 2}, {1, 3, 0});
    ASSERT_EQ(desc.totalAllocatedElements(), 12u);
    for(int rep = 0; rep < 20; rep++)
    {
        std::vector<float> array(12, 42.0f);
        initializeHostBufferWithHostNumerics(
            rocisa::DataType::Float, InitMode::TrigSin, array.data(), desc, {0, 0});
        for(size_t k = 0; k < array.size(); k++)
            ASSERT_EQ(array[k], static_cast<float>(std::sin(double(k))))
                << "rep " << rep << ", element " << k;
    }
}

// RandomNarrow assembles random sign/significand bits with an exponent in [-100, 0], so every
// value must be finite with magnitude below 2 and a biased exponent in [bias - 100, bias].
// BFloat16 once passed the assembled bit pattern to BFloat16's value constructor, which treats
// it as a number (0x3f80 became 16256.0f instead of 1.0f).
namespace
{
    template <typename T>
    void expectRandomNarrowRange(rocisa::DataType type,
                                 int              expBits,
                                 int              sigBits,
                                 uint32_t (*bitsOf)(T))
    {
        constexpr size_t count = 10000;
        const int        bias  = (1 << (expBits - 1)) - 1;
        TensorDescriptor desc("a", type, {count}, {1});
        std::vector<T>   values(count);
        initializeHostBufferWithHostNumerics(
            type, InitMode::RandomNarrow, values.data(), desc, firstRandomInitializationKey);
        for(T v : values)
        {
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
    expectRandomNarrowRange<float>(rocisa::DataType::Float, 8, 23, [](float v) {
        uint32_t u;
        std::memcpy(&u, &v, sizeof(u));
        return u;
    });
}

TEST(RandomNarrowInit, BFloat16StaysInNarrowRange)
{
    expectRandomNarrowRange<TensileLite::BFloat16>(
        rocisa::DataType::BFloat16, 8, 7, [](TensileLite::BFloat16 v) { return uint32_t(v.data); });
}

TEST(TrigInit, BroadcastDimensionsKeepOriginalLogicalIndices)
{
    const std::array modes = {std::tuple{InitMode::TrigSin, false, false},
                              std::tuple{InitMode::TrigCos, true, false},
                              std::tuple{InitMode::TrigAbsSin, false, true},
                              std::tuple{InitMode::TrigAbsCos, true, true},
                              std::tuple{InitMode::TrigIndSin, false, false},
                              std::tuple{InitMode::TrigIndCos, true, false},
                              std::tuple{InitMode::TrigIndAbsSin, false, true},
                              std::tuple{InitMode::TrigIndAbsCos, true, true}};
    for(const auto& strides :
        {std::vector<size_t>{0, 2, 11}, std::vector<size_t>{2, 0, 9}, std::vector<size_t>{2, 9, 0}})
        for(const auto& [mode, cosine, absolute] : modes)
        {
            SCOPED_TRACE(mode);
            SCOPED_TRACE(::testing::PrintToString(strides));
            TensorDescriptor desc(
                "a", rocisa::DataType::Float, {3, 4, 2}, {strides[0], strides[1], strides[2]});
            std::vector<float> actual(desc.totalAllocatedElements(), 42.0f);
            auto               expected = actual;
            for(size_t b = 0; b < 2; ++b)
                for(size_t j = 0; j < 4; ++j)
                    for(size_t i = 0; i < 3; ++i)
                    {
                        if((strides[0] == 0 && i != 0) || (strides[1] == 0 && j != 0)
                           || (strides[2] == 0 && b != 0))
                            continue;
                        const double index = static_cast<double>(i + 3 * j + 12 * b);
                        double       value = cosine ? std::cos(index) : std::sin(index);
                        if(absolute)
                            value = std::abs(value);
                        expected[i * strides[0] + j * strides[1] + b * strides[2]]
                            = static_cast<float>(value);
                    }
            initializeHostBufferWithHostNumerics(
                rocisa::DataType::Float, mode, actual.data(), desc, {0, 0});
            EXPECT_EQ(actual, expected);
        }
}

TEST(TensileMxGenerationTranslation, IndependentDataMatchesOrdinaryInitialization)
{
    using namespace roc::hostnumerics;
    for(auto type : {rocisa::DataType::Float8, rocisa::DataType::BFloat8, rocisa::DataType::Float4})
        for(size_t blockAxis : {0u, 1u})
            for(auto scaleMode : {InitMode::Two, InitMode::SerialDim0, InitMode::SerialDim1})
            {
                const auto             generated = dt::generateMxData(type,
                                                          rocisa::DataType::E8,
                                                          Shape{8, 12},
                                                          16,
                                                          blockAxis,
                                                          4,
                                                          InitMode::SerialDim1,
                                                          scaleMode,
                                                          17,
                                                          true);
                const TensorDescriptor descriptor("A", type, {8, 12}, {1, 16});
                std::vector<std::byte> expected(descriptor.totalAllocatedBytes());
                initializeHostBufferWithHostNumerics(
                    type, InitMode::SerialDim1, expected.data(), descriptor, {17, 0});
                const auto ordinary = Tensor::copyEncodedBackingStorage(
                    toHostNumericsScalarType(type), generated.data.layout(), expected);
                const size_t           scaleRows = blockAxis == 0 ? 2 : 8;
                const size_t           scaleCols = blockAxis == 0 ? 12 : 3;
                const TensorDescriptor scaleDescriptor(
                    "MXSA", rocisa::DataType::E8, {scaleRows, scaleCols}, {1, scaleRows});
                std::vector<std::byte> expectedScale(scaleDescriptor.totalAllocatedBytes());
                initializeHostBufferWithHostNumerics(rocisa::DataType::E8,
                                                     scaleMode,
                                                     expectedScale.data(),
                                                     scaleDescriptor,
                                                     {17, 0});
                const auto ordinaryScale = Tensor::copyEncodedBackingStorage(
                    toHostNumericsScalarType(rocisa::DataType::E8),
                    Layout(Shape{scaleRows, scaleCols}, {1, static_cast<ptrdiff_t>(scaleRows)}, 0),
                    expectedScale);
                const auto decoded = generated.dequantize();
                for(size_t row = 0; row < 8; ++row)
                    for(size_t col = 0; col < 12; ++col)
                    {
                        const float data
                            = generated.data.loadAs<float>({row, col}, truncateAndWrap);
                        const size_t scaleRow = blockAxis == 0 ? row / 4 : row;
                        const size_t scaleCol = blockAxis == 0 ? col : col / 4;
                        const float  scale
                            = ordinaryScale.loadAs<float>({scaleRow, scaleCol}, truncateAndWrap);
                        EXPECT_EQ(data, ordinary.loadAs<float>({row, col}, truncateAndWrap));
                        EXPECT_EQ(
                            generated.scales.loadAs<float>({scaleCol, scaleRow}, truncateAndWrap),
                            scale);
                        EXPECT_EQ(decoded.loadAs<float>({row, col}, truncateAndWrap), data * scale);
                    }
            }
}

TEST(TensileMxGenerationTranslation, NonMxSwitchUsesCoordinatedBytesForBothOperands)
{
    using namespace TensileLite::Client;
    using namespace roc::hostnumerics;
    for(auto type : {rocisa::DataType::Float8, rocisa::DataType::BFloat8})
    {
        auto args = makeMinimalClientArgs(0);
        setOption(args, "problem-size", std::vector<std::vector<size_t>>{{8, 12, 2, 64}});
        setOption(args, "mx-data-generator", 1);
        setOption(args, "init-seed", 17u);
        for(const char* name :
            {"type", "a-type", "b-type", "compute-input-type-A", "compute-input-type-B"})
            setOption(args, name, type);
        for(const char* name : {"init-a", "init-b"})
            setOption(args, name, InitMode::RandomNarrow);
        for(const char* name : {"init-mx-a", "init-mx-b", "init-alpha", "init-beta"})
            setOption(args, name, InitMode::One);
        setOption(args, "init-mx-b", InitMode::Two);
        ClientProblemFactory factory(args);
        DataInitialization   dataInit(args, factory);
        const auto&          problem
            = dynamic_cast<const ContractionProblemGemm&>(*factory.problems().front());
        const auto inputs = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
            dataInit.prepareCPUInputs(problem));
        ASSERT_NE(inputs, nullptr);
        for(bool matrixA : {true, false})
        {
            const auto& descriptor = matrixA ? problem.a() : problem.b();
            const auto  storage    = std::span<const std::byte>(
                static_cast<const std::byte*>(matrixA ? inputs->a : inputs->b),
                descriptor.totalAllocatedBytes());
            const auto observed = Tensor::copyEncodedBackingStorage(
                toHostNumericsScalarType(type), hostnumericsLayout(descriptor), storage);
            const size_t blockAxis
                = matrixA ? (problem.transA() ? 0 : 1) : (problem.transB() ? 1 : 0);
            for(size_t batch = 0; batch < 2; ++batch)
            {
                const auto generated = dt::generateMxData(
                    type,
                    rocisa::DataType::E8,
                    Shape{descriptor.sizes()[0], descriptor.sizes()[1]},
                    descriptor.strides()[1],
                    blockAxis,
                    32,
                    InitMode::RandomNarrow,
                    matrixA ? InitMode::One : InitMode::Two,
                    17 + stableDataInitializationStream(descriptor.getName()) + batch,
                    false);
                for(size_t row = 0; row < descriptor.sizes()[0]; ++row)
                    for(size_t col = 0; col < descriptor.sizes()[1]; ++col)
                        EXPECT_EQ(observed.loadAs<float>({row, col, batch}, truncateAndWrap),
                                  generated.data.loadAs<float>({row, col}, truncateAndWrap));
            }
        }
    }
}

// Random 2D MX scales vary across tiles. The client writes those scales into the
// logical region and zeros the remaining bytes in the padded destination.
TEST(TensileMxGenerationTranslation, FreeTileScalesAreTiledAndVaried)
{
    using namespace TensileLite::Client;
    using namespace roc::hostnumerics;
    constexpr int  mxBlock     = 32;
    constexpr int  mxBlockFree = 32;
    constexpr auto scaleType   = rocisa::DataType::E8;

    auto args = makeMinimalClientArgs(0);
    setOption(args, "problem-size", std::vector<std::vector<size_t>>{{80, 64, 1, 64}});
    setOption(args, "mx-data-generator", 1);
    setOption(args, "init-seed", 17u);
    for(const char* name : {"mx-a-block", "mx-b-block"})
        setOption(args, name, mxBlock);
    for(const char* name : {"mx-a-free-block", "mx-b-free-block"})
        setOption(args, name, mxBlockFree);
    for(const char* name : {"init-a", "init-b", "init-mx-a", "init-mx-b"})
        setOption(args, name, InitMode::Random);

    for(bool padFreeDim : {false, true})
    {
        SCOPED_TRACE(padFreeDim);
        ClientProblemFactory factory(args);
        auto& problem = dynamic_cast<ContractionProblemGemm&>(*factory.problems().front());
        ASSERT_EQ(problem.mxBlockFreeA(), mxBlockFree);
        ASSERT_EQ(problem.mxBlockFreeB(), mxBlockFree);

        // Exercise gfx950's padding on every test host.
        problem.setMXScaleA(scaleType, mxBlock, {}, padFreeDim, mxBlockFree);
        problem.setMXScaleB(scaleType, mxBlock, {}, padFreeDim, mxBlockFree);
        DataInitialization dataInit(args, factory);
        const auto         inputs = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
            dataInit.prepareCPUInputs(problem));
        ASSERT_NE(inputs, nullptr);

        for(bool matrixA : {true, false})
        {
            SCOPED_TRACE(matrixA ? "A" : "B");
            const auto&  descriptor      = matrixA ? problem.a() : problem.b();
            const auto&  scaleDescriptor = matrixA ? problem.mxsa() : problem.mxsb();
            const size_t boundIndex
                = matrixA ? problem.boundIndices()[0].a : problem.boundIndices()[0].b;
            const size_t freeAxis = boundIndex == 0 ? 0 : 1;
            const auto   generated
                = dt::generateMxData(rocisa::DataType::Float8,
                                     scaleType,
                                     Shape{descriptor.sizes()[0], descriptor.sizes()[1]},
                                     descriptor.strides()[1],
                                     boundIndex,
                                     mxBlock,
                                     InitMode::Random,
                                     InitMode::Random,
                                     17 + stableDataInitializationStream(descriptor.getName()),
                                     false);
            const auto tiled
                = dt::tileMxScalesAlongFreeDimension(generated.scales, freeAxis, mxBlockFree);
            const auto varied       = dt::varyMxScaleTiles(tiled, freeAxis);
            const auto logicalBytes = mxScaleBytes(varied);
            ASSERT_NE(logicalBytes, mxScaleBytes(tiled));

            const auto&  logicalShape = varied.shape();
            const size_t freeTiles    = matrixA ? 3 : 2;
            ASSERT_EQ(logicalShape[freeAxis], freeTiles);
            ASSERT_EQ(logicalShape[1 - freeAxis], 2u);

            const Shape paddedShape{scaleDescriptor.sizes()[1], scaleDescriptor.sizes()[0]};
            ASSERT_EQ(paddedShape[freeAxis], padFreeDim ? 32u : freeTiles);
            ASSERT_EQ(paddedShape[1 - freeAxis], padFreeDim ? 8u : 4u);
            ASSERT_EQ(scaleDescriptor.totalAllocatedBytes(), paddedShape.elementCount());

            std::vector<uint8_t> expected(paddedShape.elementCount(), 0);
            for(size_t row = 0; row < logicalShape[0]; ++row)
                std::copy_n(logicalBytes.data() + row * logicalShape[1],
                            logicalShape[1],
                            expected.data() + row * paddedShape[1]);

            const auto* observed
                = static_cast<const uint8_t*>(matrixA ? inputs->mxsa : inputs->mxsb);
            ASSERT_NE(observed, nullptr);
            EXPECT_EQ(std::vector<uint8_t>(observed, observed + expected.size()), expected);
        }
    }
}

TEST(TensileMxGenerationTranslation, IndependentSwitchPreservesDataScalePatternsAndPadding)
{
    using namespace TensileLite::Client;
    using namespace roc::hostnumerics;
    for(auto type : {rocisa::DataType::Float8, rocisa::DataType::BFloat8, rocisa::DataType::Float4})
    {
        auto args = makeMinimalClientArgs(0);
        setOption(args, "problem-size", std::vector<std::vector<size_t>>{{8, 12, 1, 64}});
        setOption(args, "mx-data-generator", 0);
        setOption(args, "init-seed", 17u);
        for(const char* name :
            {"type", "a-type", "b-type", "compute-input-type-A", "compute-input-type-B"})
            setOption(args, name, type);
        for(const char* name : {"mx-a-block", "mx-b-block"})
            setOption(args, name, 32);
        for(const char* name : {"init-a", "init-b"})
            setOption(args, name, InitMode::SerialDim1);
        for(const char* name : {"init-mx-a", "init-mx-b"})
            setOption(args, name, InitMode::SerialDim0);
        ClientProblemFactory factory(args);
        auto& problem = dynamic_cast<ContractionProblemGemm&>(*factory.problems().front());
        // Exercise gfx950's free-dimension padding on every architecture.
        problem.setMXScaleA(rocisa::DataType::E8, 32, {}, true);
        problem.setMXScaleB(rocisa::DataType::E8, 32, {}, true);
        DataInitialization dataInit(args, factory);
        const auto         inputs = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
            dataInit.prepareCPUInputs(problem));
        ASSERT_NE(inputs, nullptr);
        for(bool matrixA : {true, false})
        {
            const auto&            descriptor = matrixA ? problem.a() : problem.b();
            std::vector<std::byte> expected(descriptor.totalAllocatedBytes());
            initializeHostBufferWithHostNumerics(
                type, InitMode::SerialDim1, expected.data(), descriptor, {17, 0});
            const auto layout   = hostnumericsLayout(descriptor);
            const auto ordinary = Tensor::copyEncodedBackingStorage(
                toHostNumericsScalarType(type), layout, expected);
            const auto observed = Tensor::copyEncodedBackingStorage(
                toHostNumericsScalarType(type),
                layout,
                std::span<const std::byte>(
                    static_cast<const std::byte*>(matrixA ? inputs->a : inputs->b),
                    expected.size()));
            const auto& scaleDescriptor = matrixA ? problem.mxsa() : problem.mxsb();
            const auto  scaleLayout     = hostnumericsLayout(scaleDescriptor);
            const auto  scales          = Tensor::copyEncodedBackingStorage(
                toHostNumericsScalarType(rocisa::DataType::E8),
                scaleLayout,
                std::span<const std::byte>(
                    static_cast<const std::byte*>(matrixA ? inputs->mxsa : inputs->mxsb),
                    scaleDescriptor.totalAllocatedBytes()));
            const size_t blockAxis
                = matrixA ? (problem.transA() ? 0 : 1) : (problem.transB() ? 1 : 0);
            const size_t blocks = descriptor.sizes()[blockAxis] / 32;
            for(size_t row = 0; row < descriptor.sizes()[0]; ++row)
                for(size_t col = 0; col < descriptor.sizes()[1]; ++col)
                    EXPECT_EQ(observed.loadAs<float>({row, col, 0}, truncateAndWrap),
                              ordinary.loadAs<float>({row, col, 0}, truncateAndWrap));
            std::vector<std::byte> expectedScales(scaleDescriptor.totalAllocatedBytes());
            initializeHostBufferWithHostNumerics(rocisa::DataType::E8,
                                                 InitMode::SerialDim0,
                                                 expectedScales.data(),
                                                 scaleDescriptor,
                                                 {17, 0});
            const auto ordinaryScales = Tensor::copyEncodedBackingStorage(
                toHostNumericsScalarType(rocisa::DataType::E8), scaleLayout, expectedScales);
            for(size_t row = 0; row < scaleDescriptor.sizes()[0]; ++row)
                for(size_t col = 0; col < scaleDescriptor.sizes()[1]; ++col)
                {
                    const bool padding
                        = (blockAxis == 0 ? row : col) >= blocks
                          || (blockAxis == 0 ? col : row) >= descriptor.sizes()[1 - blockAxis];
                    EXPECT_EQ(scales.loadAs<float>({row, col, 0}, truncateAndWrap),
                              padding
                                  ? 0.0f
                                  : ordinaryScales.loadAs<float>({row, col, 0}, truncateAndWrap));
                }
        }
    }
}

TEST(TensileMafInitialization, LogicalBroadcastAndMxTailScales)
{
    using namespace roc::hostnumerics;
    const TensorDescriptor descriptor("A", rocisa::DataType::Double, {3, 4, 2}, {1, 3, 0});
    std::vector<std::byte> storage(descriptor.totalAllocatedBytes());
    initializeHostBufferWithHostNumerics(
        rocisa::DataType::Double,
        InitMode::Maf1_0,
        storage.data(),
        descriptor,
        {0, TensileLite::Client::stableDataInitializationStream("A")});
    const auto observed = Tensor::copyEncodedBackingStorage(
        ScalarType::Float64, TensileLite::Client::hostnumericsLayout(descriptor), storage);
    for(size_t b = 0; b < 2; ++b)
        for(size_t j = 0; j < 4; ++j)
            for(size_t i = 0; i < 3; ++i)
                EXPECT_EQ(observed.loadAs<double>({i, j, b}, truncateAndWrap),
                          std::sin(double(i + j * 3)));
    for(size_t axis : {0u, 1u})
    {
        auto mx = dt::generateMxData(rocisa::DataType::Float4,
                                     rocisa::DataType::E8,
                                     axis == 0 ? Shape{40, 4} : Shape{4, 40},
                                     48,
                                     axis,
                                     32,
                                     InitMode::Maf1_0,
                                     InitMode::One,
                                     0,
                                     false,
                                     0,
                                     0);
        EXPECT_EQ(mx.scales.type(), ScalarType::E8M0);
        EXPECT_EQ(mx.scales.elementCount(), 8);
        EXPECT_EQ(mx.data.loadAs<double>({1, 0}, truncateAndWrap), 1.0);
        EXPECT_EQ(mx.dequantize().loadAs<double>({1, 0}, truncateAndWrap), 0.5);
    }
}

TEST(TensileMafInitialization, NonMxGeneratorSwitchUsesNormalForBothOperands)
{
    using namespace TensileLite::Client;
    using namespace roc::hostnumerics;
    for(auto type : {rocisa::DataType::Float8, rocisa::DataType::BFloat8})
    {
        auto args = makeMinimalClientArgs(0);
        setOption(args, "problem-size", std::vector<std::vector<size_t>>{{64, 64, 2, 256}});
        setOption(args, "mx-data-generator", 1);
        for(const char* name :
            {"type", "a-type", "b-type", "compute-input-type-A", "compute-input-type-B"})
            setOption(args, name, type);
        for(const char* name : {"init-a", "init-b"})
            setOption(args, name, InitMode::Maf2_0);
        ClientProblemFactory factory(args);
        DataInitialization   dataInit(args, factory);
        const auto&          problem
            = dynamic_cast<const ContractionProblemGemm&>(*factory.problems().front());
        const auto inputs = std::dynamic_pointer_cast<TensileLite::ContractionInputs>(
            dataInit.prepareCPUInputs(problem));
        ASSERT_NE(inputs, nullptr);
        for(bool matrixA : {true, false})
        {
            const auto& desc     = matrixA ? problem.a() : problem.b();
            const auto  observed = Tensor::copyEncodedBackingStorage(
                toHostNumericsScalarType(type),
                hostnumericsLayout(desc),
                std::span<const std::byte>(
                    static_cast<const std::byte*>(matrixA ? inputs->a : inputs->b),
                    desc.totalAllocatedBytes()));
            std::vector<std::byte> expected(desc.totalAllocatedBytes());
            initializeHostBufferWithHostNumerics(
                type,
                InitMode::Maf2_0,
                expected.data(),
                desc,
                {0, stableDataInitializationStream(matrixA ? "A" : "B")});
            EXPECT_TRUE(std::ranges::equal(observed.rawEncodedBackingStorage(), expected));
            double squares = 0;
            for(size_t b = 0; b < 2; ++b)
                for(size_t j = 0; j < desc.sizes()[1]; ++j)
                    for(size_t i = 0; i < desc.sizes()[0]; ++i)
                        squares += std::pow(observed.loadAs<double>({i, j, b}, truncateAndWrap), 2);
            EXPECT_NEAR(squares / observed.elementCount(), 1.0, 0.04);
        }
    }
}

TEST(TensileMafInitialization, ForcedGeneratorKeepsMafOnOnePointerArrayOperand)
{
    using namespace TensileLite::Client;
    constexpr size_t batchStride = (size_t{1} << 24) + 3;
    for(size_t stride : {size_t{0}, batchStride})
    {
        auto args = makeMinimalClientArgs(0);
        setOption(args, "problem-size", std::vector<std::vector<size_t>>{{4, 3, 2, 5}});
        setOption(args, "batch-mode", 1);
        setOption(args, "a-strides", std::vector<std::vector<size_t>>{{1, 4, stride}});
        setOption(args, "init-a", InitMode::Maf2_0);
        setOption(args, "init-b", InitMode::RandomNarrow);
        setOption(args, "mx-data-generator", 1);
        ClientProblemFactory factory(args);
        const auto&          problem
            = dynamic_cast<const ContractionProblemGemm&>(*factory.problems().front());
        ASSERT_EQ(problem.batchMode(), ContractionProblemGemm::BATCHMODE::POINTER_ARRAY);
        MXReuseProbe init(args, factory);
        init.initializeCPUInputs(problem);
        const auto& desc = problem.a();
        ASSERT_EQ(desc.dataType(), rocisa::DataType::Float8);
        const auto             bytes = init.canonicalBytes(ContractionProblemGemm::TENSOR::A, desc);
        const TensorDescriptor slice("a",
                                     desc.dataType(),
                                     {desc.sizes()[0], desc.sizes()[1]},
                                     {desc.strides()[0], desc.strides()[1]});
        for(size_t batch = 0; batch < 2; ++batch)
        {
            std::vector<uint8_t> expected(slice.totalAllocatedBytes());
            initializeHostBufferWithHostNumerics(
                desc.dataType(),
                InitMode::Maf2_0,
                expected.data(),
                slice,
                {0, stableDataInitializationStream("a"), stride == 0 ? 0 : batch});
            ASSERT_EQ(std::memcmp(bytes.data() + stride * batch, expected.data(), expected.size()),
                      0);
        }
    }
}

TEST(TensileMafInitialization, ParserPreservesConfigurationValues)
{
    for(auto const& [mode, name, number] :
        {std::tuple{InitMode::Maf2_0, "Maf2_0", 29},
         std::tuple{InitMode::Maf2_0UnitScale, "Maf2_0UnitScale", 30},
         std::tuple{InitMode::Maf1_0, "Maf1_0", 28}})
    {
        EXPECT_EQ(static_cast<int>(mode), number);
        EXPECT_EQ(TensileLite::Client::ToString(mode), name);
        for(auto const& text : {std::string(name), std::to_string(number)})
        {
            InitMode           parsed = InitMode::Zero;
            std::istringstream input(text);
            input >> parsed;
            EXPECT_EQ(parsed, mode);
        }
    }
}

TEST(TensileMafInitialization, ScalarAndVectorOperandScalesAreHalf)
{
    using namespace TensileLite::Client;
    for(auto name : {"scaleA", "scaleB"})
    {
        const TensorDescriptor descriptor(name, rocisa::DataType::Float, {7}, {1});
        std::vector<float>     values(7);
        initializeHostBufferWithHostNumerics(rocisa::DataType::Float,
                                             InitMode::Maf1_0,
                                             values.data(),
                                             descriptor,
                                             {0, stableDataInitializationStream(name)});
        EXPECT_TRUE(std::ranges::all_of(values, [](float value) { return value == 0.5f; }));
    }
}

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

    struct InitLayout
    {
        std::vector<size_t> sizes;
        std::vector<size_t> strides;
        const char*         name;
    };

    double expectedInitValue(InitMode mode, size_t index, const std::vector<size_t>& coord)
    {
        switch(mode)
        {
        case InitMode::TrigSin:
            return std::sin(double(index));
        case InitMode::TrigCos:
            return std::cos(double(index));
        case InitMode::TrigAbsSin:
            return std::abs(std::sin(double(index)));
        case InitMode::TrigAbsCos:
            return std::abs(std::cos(double(index)));
        case InitMode::SerialIdx:
            return double(index);
        case InitMode::SerialDim0:
            return double(coord[0]);
        case InitMode::SerialDim1:
            return double(coord[1]);
        case InitMode::Identity:
            return coord[0] == coord[1] ? 1.0 : 0.0;
        default:
            throw std::logic_error("Unexpected coordinate initialization mode.");
        }
    }

    void expectCoordinateInitialization(const TensorDescriptor& desc, InitMode mode)
    {
        const auto   type  = toHostNumericsScalarType(desc.dataType());
        const auto   info  = roc::hostnumerics::scalarTypeInfo(type);
        const size_t bytes = (desc.totalAllocatedElements() * info.storageBits + 7) / 8;
        // The sentinel covers stride gaps, unused bits of the last pack and one guard byte.
        std::vector<std::byte> expected(bytes + 1, std::byte{0xcc});
        auto                   actual = expected;
        std::vector<size_t>    coord(desc.dimensions());
        for(size_t index = 0; index < desc.totalLogicalElements(); ++index)
        {
            TensileLite::CoordNumbered(
                index, coord.begin(), coord.end(), desc.sizes().begin(), desc.sizes().end());
            const size_t offset = desc.index(coord);
            const double value  = expectedInitValue(mode, index, coord);
            if(desc.dataType() == rocisa::DataType::Half
               && (mode == InitMode::SerialDim0 || mode == InitMode::SerialDim1))
            {
                const auto bits = static_cast<uint16_t>(value);
                std::memcpy(expected.data() + offset * sizeof(bits), &bits, sizeof(bits));
            }
            else if(info.category == roc::hostnumerics::ScalarCategory::Complex)
                roc::hostnumerics::encodeScalar(
                    type, expected, offset, std::complex<double>(value, value), truncateAndWrap);
            else
                roc::hostnumerics::encodeScalar(type, expected, offset, value, truncateAndWrap);
        }
        initializeHostBufferWithHostNumerics(
            desc.dataType(), mode, actual.data(), desc, fixedInitializationKey);
        const auto diff = std::mismatch(expected.begin(), expected.end(), actual.begin());
        EXPECT_EQ(diff.first - expected.begin(), expected.size()) << desc << " mode=" << mode;
    }
} // namespace

class CoordinateInitTest : public InitArrayThreadTest,
                           public ::testing::WithParamInterface<std::tuple<InitLayout, int>>
{
    void SetUp() override { configureThreads(std::get<1>(GetParam())); }
};

TEST_P(CoordinateInitTest, WritesEachLogicalValueAndPreservesGaps)
{
    const auto& layout = std::get<0>(GetParam());
    for(auto type : {
            rocisa::DataType::Float,
            rocisa::DataType::Double,
            rocisa::DataType::Half,
            rocisa::DataType::BFloat16,
            rocisa::DataType::Float8,
            rocisa::DataType::BFloat8_fnuz,
            rocisa::DataType::Int32,
            rocisa::DataType::Int8,
            rocisa::DataType::ComplexFloat,
            rocisa::DataType::ComplexDouble,
#ifndef _WIN32
            rocisa::DataType::Float4,
            rocisa::DataType::Float6,
            rocisa::DataType::BFloat6,
#endif
        })
    {
        TensorDescriptor desc("t",
                              type,
                              layout.sizes.begin(),
                              layout.sizes.end(),
                              layout.strides.begin(),
                              layout.strides.end());
        for(auto mode : {InitMode::TrigSin,
                         InitMode::TrigCos,
                         InitMode::TrigAbsSin,
                         InitMode::TrigAbsCos,
                         InitMode::SerialIdx,
                         InitMode::SerialDim0,
                         InitMode::SerialDim1,
                         InitMode::Identity})
        {
            if(desc.dimensions() == 1
               && (mode == InitMode::SerialDim1 || mode == InitMode::Identity))
                continue;
            expectCoordinateInitialization(desc, mode);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    PackedAndStrided,
    CoordinateInitTest,
    ::testing::Combine(::testing::Values(InitLayout{{4097}, {}, "PartialFinalPack"},
                                         InitLayout{{52, 20, 2}, {}, "DefaultStrides"},
                                         InitLayout{{64, 40}, {1, 64}, "ExplicitStrides"},
                                         InitLayout{{257, 65, 2}, {1, 260, 17000}, "PaddedBatched"},
                                         InitLayout{{64, 1, 5}, {1, 4, 128}, "Singleton"},
                                         InitLayout{{40, 64}, {64, 1}, "Transposed"},
                                         InitLayout{{256, 600}, {1, 288}, "LargePaddedRows"}),
                       ::testing::Values(1, 4)),
    [](::testing::TestParamInfo<std::tuple<InitLayout, int>> const& info) {
        return std::string(std::get<0>(info.param).name) + "Threads"
               + std::to_string(std::get<1>(info.param));
    });

class FlatInitTest : public InitArrayThreadTest, public ::testing::WithParamInterface<int>
{
    void SetUp() override { configureThreads(GetParam()); }
};

TEST_P(FlatInitTest, SerialIndexCountsLogicalElements)
{
    for(auto type : {
            rocisa::DataType::Float,
            rocisa::DataType::BFloat16,
            rocisa::DataType::Int32,
#ifndef _WIN32
            rocisa::DataType::Float4,
            rocisa::DataType::Float6,
            rocisa::DataType::BFloat6,
#endif
        })
    {
        const auto scalar = toHostNumericsScalarType(type);
        for(size_t count : {0, 1, 4097, 74000})
        {
            const size_t bytes
                = (count * roc::hostnumerics::scalarTypeInfo(scalar).storageBits + 7) / 8;
            std::vector<std::byte> expected(bytes + 1, std::byte{0xcc});
            auto                   actual = expected;
            for(size_t index = 0; index < count; ++index)
                roc::hostnumerics::encodeScalar(scalar, expected, index, index, truncateAndWrap);
            initializeHostBufferWithHostNumerics(
                type, InitMode::SerialIdx, actual.data(), count, fixedInitializationKey);
            EXPECT_TRUE(actual == expected) << type << " count=" << count;
        }
    }
}

#ifndef _WIN32
TEST_P(FlatInitTest, SeededPackedRandomReplaysAcrossThreadCounts)
{
    constexpr size_t       count = 8193;
    std::vector<std::byte> serial((count + 1) / 2, std::byte{0xcc});
    auto                   actual = serial;
    configureThreads(1);
    initializeHostBufferWithHostNumerics(rocisa::DataType::Float4,
                                         InitMode::Random,
                                         serial.data(),
                                         count,
                                         firstRandomInitializationKey);
    configureThreads(GetParam());
    initializeHostBufferWithHostNumerics(rocisa::DataType::Float4,
                                         InitMode::Random,
                                         actual.data(),
                                         count,
                                         firstRandomInitializationKey);
    EXPECT_TRUE(actual == serial);
    EXPECT_EQ(actual.back() & std::byte{0xf0}, std::byte{0xc0});
    initializeHostBufferWithHostNumerics(rocisa::DataType::Float4,
                                         InitMode::Random,
                                         actual.data(),
                                         count,
                                         otherSeedInitializationKey);
    EXPECT_TRUE(actual != serial);
}
#endif

INSTANTIATE_TEST_SUITE_P(ThreadCounts, FlatInitTest, ::testing::Values(1, 4));

namespace
{
    template <typename T>
    T parseModeName(std::string const& text)
    {
        std::istringstream in(text);
        T                  value{};
        in >> value;
        return value;
    }

    template <typename T>
    std::string printModeName(T const& value)
    {
        std::ostringstream out;
        out << value;
        return out.str();
    }
}

TEST(DataInitModeNames, InitModeNamesAndNumbersRoundTrip)
{
    using TensileLite::Client::InitMode;
    for(int i = 0; i < static_cast<int>(InitMode::Count); i++)
    {
        auto        mode = static_cast<InitMode>(i);
        std::string name = TensileLite::Client::ToString(mode);
        SCOPED_TRACE(name);
        EXPECT_EQ(printModeName(mode), name);
        // Free has a name but is only reachable by number.
        if(mode != InitMode::Free)
            EXPECT_EQ(parseModeName<InitMode>(name), mode);
        EXPECT_EQ(parseModeName<InitMode>(std::to_string(i)), mode);
    }
    EXPECT_EQ(TensileLite::Client::ToString(InitMode::TrigIndAbsCos), "TrigIndAbsCos");
    EXPECT_EQ(TensileLite::Client::ToString(InitMode::UniformLowPrecision), "UniformLowPrecision");
    EXPECT_THROW(TensileLite::Client::ToString(InitMode::Count), std::runtime_error);
    EXPECT_THROW(parseModeName<InitMode>(std::to_string(static_cast<int>(InitMode::Count))),
                 std::runtime_error);
    EXPECT_THROW(parseModeName<InitMode>("Sometimes"), std::runtime_error);
}

TEST(DataInitModeNames, BoundsCheckModeRoundTrip)
{
    using TensileLite::Client::BoundsCheckMode;
    const std::vector<std::pair<BoundsCheckMode, std::string>> table
        = {{BoundsCheckMode::Disable, "Disable"},
           {BoundsCheckMode::NaN, "NaN"},
           {BoundsCheckMode::GuardPageFront, "GuardPageFront"},
           {BoundsCheckMode::GuardPageBack, "GuardPageBack"},
           {BoundsCheckMode::GuardPageAll, "GuardPageAll"}};
    for(auto const& [mode, name] : table)
    {
        SCOPED_TRACE(name);
        EXPECT_EQ(printModeName(mode), name);
        EXPECT_EQ(parseModeName<BoundsCheckMode>(name), mode);
        EXPECT_EQ(parseModeName<BoundsCheckMode>(std::to_string(static_cast<int>(mode))), mode);
    }
    EXPECT_THROW(printModeName(BoundsCheckMode::MaxMode), std::runtime_error);
    EXPECT_THROW(parseModeName<BoundsCheckMode>("5"), std::runtime_error);
    EXPECT_THROW(parseModeName<BoundsCheckMode>("Front"), std::runtime_error);
}

TEST(DataInitModeNames, PruneSparseModeRoundTrip)
{
    using TensileLite::Client::PruneSparseMode;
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
        EXPECT_EQ(printModeName(mode), name);
        EXPECT_EQ(parseModeName<PruneSparseMode>(name), mode);
        EXPECT_EQ(parseModeName<PruneSparseMode>(std::to_string(static_cast<int>(mode))), mode);
    }
    EXPECT_THROW(printModeName(PruneSparseMode::MaxPruneMode), std::runtime_error);
    EXPECT_THROW(parseModeName<PruneSparseMode>("7"), std::runtime_error);
    EXPECT_THROW(parseModeName<PruneSparseMode>("Prune"), std::runtime_error);
}
