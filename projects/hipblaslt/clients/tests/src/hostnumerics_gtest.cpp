// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipBuffer.hpp>
#include <hipblaslt/client/DeviceHpl.hpp>
#include <hipblaslt/client/MatmulProblem.hpp>
#include <hipblaslt/hostnumerics/HipblasltDataInitialization.hpp>
#include <hipblaslt/hostnumerics/MatmulValidation.hpp>
#include <hipblaslt/hostnumerics/MatrixTransformReference.hpp>
#include <hipblaslt/hostnumerics/Types.hpp>
#include <hipblaslt/hostnumerics/near.hpp>
#include <hipblaslt/hostnumerics/norm.hpp>

#include <gtest/gtest.h>

#include <hip/hip_runtime.h>
#include <roc/hostnumerics/amd_gpu_layout/mx.hpp>
#include <roc/hostnumerics/backends/blas.hpp>
#include <roc/hostnumerics/epilogue.hpp>
#include <roc/hostnumerics/tensor_operations.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{
    // Element conversions in these tests truncate and wrap, as a C++ cast does.
    constexpr roc::hostnumerics::ScalarConversionOptions truncateAndWrap{
        roc::hostnumerics::IntegerRounding::TowardZero,
        roc::hostnumerics::IntegerOverflow::ModuloWrap};

    uint64_t seedForMatrixRole(uint64_t seed, hipblaslt::hostnumerics::MatrixRole role)
    {
        using hipblaslt::hostnumerics::MatrixRole;
        using hipblaslt::hostnumerics::initialization::OperandSequence;
        using hipblaslt::hostnumerics::initialization::seedForSequence;

        switch(role)
        {
        case MatrixRole::A:
            return seedForSequence(seed, OperandSequence::MatrixA);
        case MatrixRole::B:
            return seedForSequence(seed, OperandSequence::MatrixB);
        case MatrixRole::C:
            return seedForSequence(seed, OperandSequence::MatrixC);
        }
        throw std::runtime_error("Unsupported hipBLASLt matrix role.");
    }

    std::vector<float>
        groupedValues(size_t                                                   size,
                      hipblaslt_initialization                                 mode,
                      hipblaslt::hostnumerics::initialization::OperandSequence operand,
                      uint64_t seed = hipblaslt::hostnumerics::defaultInitializationSeed)
    {
        using namespace roc::hostnumerics;
        using namespace hipblaslt::hostnumerics;
        const Tensor generated = generate(
            ScalarType::Float32,
            Shape{size},
            groupedGemmInitializationRecipe(ScalarType::Float32,
                                            mode,
                                            operand,
                                            initialization::seedForSequence(seed, operand)));
        std::vector<float> result(size);
        generated.copyLogicalElementsToEncodedStorage(std::as_writable_bytes(std::span(result)));
        return result;
    }

    template <typename Compute>
    computeTypeInterface computeInterfaceValue(Compute value)
    {
        computeTypeInterface result{};
        if constexpr(std::is_same_v<Compute, hipblasLtHalf>)
            result.f16 = value;
        else if constexpr(std::is_same_v<Compute, float>)
            result.f32 = value;
        else if constexpr(std::is_same_v<Compute, double>)
            result.f64 = value;
        else if constexpr(std::is_same_v<Compute, int32_t>)
            result.i32 = value;
        else if constexpr(std::is_same_v<Compute, std::complex<float>>)
            result.cf = value;
        else if constexpr(std::is_same_v<Compute, std::complex<double>>)
            result.cd = value;
        return result;
    }

    template <typename Compute>
    void testTensorMatmulOperations(hipblasOperation_t transA,
                                    hipblasOperation_t transB,
                                    int64_t            m,
                                    int64_t            n,
                                    int64_t            k,
                                    Compute            alpha,
                                    const void*        a,
                                    int64_t            lda,
                                    const void*        b,
                                    int64_t            ldb,
                                    Compute            beta,
                                    const void*        c,
                                    int64_t            ldc,
                                    void*              d,
                                    int64_t            ldd,
                                    const void*        alphaVector,
                                    const void*        scaleA,
                                    const void*        scaleB,
                                    Compute            scaleD,
                                    bool               scaleAIsVector,
                                    bool               scaleBIsVector,
                                    hipDataType        typeA,
                                    hipDataType        typeB,
                                    hipDataType        typeC,
                                    hipDataType        typeD,
                                    hipDataType        computeInputTypeA,
                                    hipDataType        computeInputTypeB,
                                    bool               scaleAIsMx = false,
                                    bool               scaleBIsMx = false,
                                    Compute            scaleC     = Compute{1})
    {
        constexpr hipDataType coefficientType = [] {
            if constexpr(std::is_same_v<Compute, hipblasLtHalf>)
                return HIP_R_16F;
            else if constexpr(std::is_same_v<Compute, float>)
                return HIP_R_32F;
            else if constexpr(std::is_same_v<Compute, double>)
                return HIP_R_64F;
            else if constexpr(std::is_same_v<Compute, int32_t>)
                return HIP_R_32I;
            else if constexpr(std::is_same_v<Compute, std::complex<float>>)
                return HIP_C_32F;
            else
                return HIP_C_64F;
        }();
        const auto scaleCValue  = computeInterfaceValue(scaleC);
        const auto scaleDValue  = computeInterfaceValue(scaleD);
        const auto matrixLayout = [](size_t             rows,
                                     size_t             columns,
                                     int64_t            leadingDimension,
                                     hipblasOperation_t operation) {
            return roc::hostnumerics::Layout(roc::hostnumerics::Shape{rows, columns},
                                             {operation == HIPBLAS_OP_N ? 1 : leadingDimension,
                                              operation == HIPBLAS_OP_N ? leadingDimension : 1},
                                             0);
        };
        const auto layoutA = matrixLayout(m, k, lda, transA);
        const auto layoutB = matrixLayout(k, n, ldb, transB);
        const auto layoutC = matrixLayout(m, n, ldc, HIPBLAS_OP_N);
        const auto layoutD = matrixLayout(m, n, ldd, HIPBLAS_OP_N);
        auto       output  = hipblaslt::hostnumerics::copyTensorFromEncodedStorage(
            d, hipblaslt::hostnumerics::scalarType(typeD), layoutD);
        const auto inputA = hipblaslt::hostnumerics::copyTensorFromEncodedStorage(
            a, hipblaslt::hostnumerics::scalarType(typeA), layoutA);
        const auto inputB = hipblaslt::hostnumerics::copyTensorFromEncodedStorage(
            b, hipblaslt::hostnumerics::scalarType(typeB), layoutB);
        const auto inputC = hipblaslt::hostnumerics::copyTensorFromEncodedStorage(
            c, hipblaslt::hostnumerics::scalarType(typeC), layoutC);

        using namespace roc::hostnumerics;
        const ScalarType accumulatorType
            = hipblaslt::hostnumerics::referenceAccumulatorType(coefficientType);
        MatmulOptions options(accumulatorType);
        options.conjugateA = transA == HIPBLAS_OP_C;
        options.conjugateB = transB == HIPBLAS_OP_C;
        const ScalarType inputComputeTypeA
            = scaleAIsMx ? inputA.type()
                         : hipblaslt::hostnumerics::referenceComputeType(computeInputTypeA);
        const ScalarType inputComputeTypeB
            = scaleBIsMx ? inputB.type()
                         : hipblaslt::hostnumerics::referenceComputeType(computeInputTypeB);
        if(inputComputeTypeA != inputA.type())
            options.computeTypeA = inputComputeTypeA;
        if(inputComputeTypeB != inputB.type())
            options.computeTypeB = inputComputeTypeB;

        const auto vector = [&](const void* values, size_t elements) {
            return hipblaslt::hostnumerics::copyTensorFromEncodedStorage(
                values,
                hipblaslt::hostnumerics::scalarType(coefficientType),
                Layout::contiguousLastDimensionFastest(Shape{elements}));
        };
        if(scaleA && !scaleAIsMx)
            options.preQuantizationScalesA.push_back(
                vector(scaleA, scaleAIsVector ? static_cast<size_t>(m) : 1).expandDims(1));
        if(alphaVector)
            options.preQuantizationScalesA.push_back(
                vector(alphaVector, static_cast<size_t>(m)).expandDims(1));
        if(scaleB && !scaleBIsMx)
            options.preQuantizationScalesB.push_back(
                vector(scaleB, scaleBIsVector ? static_cast<size_t>(n) : 1).expandDims(0));

        const Tensor alphaTensor
            = hipblaslt::hostnumerics::scalarValue(computeInterfaceValue(alpha), coefficientType);
        const Tensor betaTensor
            = hipblaslt::hostnumerics::scalarValue(computeInterfaceValue(beta), coefficientType);
        const Tensor scaleCTensor
            = hipblaslt::hostnumerics::realOnlyScalarValue(&scaleCValue, coefficientType);
        const Tensor scaleDTensor
            = hipblaslt::hostnumerics::scalarValue(&scaleDValue, coefficientType);

        std::optional<Tensor> referenceAccumulator;
        if(alphaTensor.item<std::complex<double>>(truncateAndWrap) != std::complex<double>(0.0, 0.0)
           && inputA.shape()[1] != 0)
        {
            const Tensor product
                = matmulWithBlasBackend(inputA, inputB, accumulatorType, options, std::nullopt);
            referenceAccumulator
                = multiply(product, alphaTensor, accumulatorType, accumulatorType, std::nullopt);
        }
        if(betaTensor.item<std::complex<double>>(truncateAndWrap) != std::complex<double>(0.0, 0.0))
        {
            const Tensor cScale = multiply(
                betaTensor, scaleCTensor, accumulatorType, accumulatorType, std::nullopt);
            Tensor addend
                = multiply(inputC, cScale, accumulatorType, accumulatorType, std::nullopt);
            referenceAccumulator
                = referenceAccumulator ? add(
                      *referenceAccumulator, addend, accumulatorType, accumulatorType, std::nullopt)
                                       : std::move(addend);
        }
        if(!referenceAccumulator)
            referenceAccumulator.emplace(accumulatorType,
                                         Shape{inputA.shape()[0], inputB.shape()[1]});

        EpilogueOptions conversion(accumulatorType);
        conversion.outputScale = scaleDTensor;
        if(output.type() == ScalarType::Int8)
            conversion.outputConversion = OutputConversion::SaturatingInt8;
        referenceEpilogueInto(*referenceAccumulator, {.output = output}, conversion);

        hipblaslt::hostnumerics::copyTensorEncodedBackingStorageToBuffer(
            d, storageBytesForLayout(output.type(), output.layout()), output);
    }
} // namespace

TEST(HostNumericsInitialization, UnsignedFloatingPointMatrixBDoesNotAlternateSigns)
{
    using namespace roc::hostnumerics;
    for(auto type : {ScalarType::E4M3, ScalarType::E5M3, ScalarType::E8M0, ScalarType::E8M0Zero})
    {
        SCOPED_TRACE(std::string(scalarTypeName(type)));
        Tensor a(type, Shape{4, 8});
        Tensor b(type, a.shape());
        hipblaslt::hostnumerics::initializeMatrix(
            a, hipblaslt::hostnumerics::MatrixRole::A, hipblaslt_initialization::rand_int, 37);
        hipblaslt::hostnumerics::initializeMatrix(
            b, hipblaslt::hostnumerics::MatrixRole::B, hipblaslt_initialization::rand_int, 37);
        for(size_t row = 0; row < 4; ++row)
            for(size_t column = 0; column < 8; ++column)
            {
                const double value = b.loadAs<double>({row, column}, truncateAndWrap);
                EXPECT_GT(value, 0.0);
                EXPECT_EQ(value, a.loadAs<double>({row, column}, truncateAndWrap));
            }
    }
}

TEST(HostNumericsTensorStorage, HipHostBufferTensorRetainsAndMutatesThePinnedAllocation)
{
    using namespace roc::hostnumerics;

    Tensor tensor = [] {
        HipHostBuffer buffer(HIP_R_32F, 2);
        Tensor        wrapped
            = buffer.tensor(ScalarType::Float32, Layout::contiguousLastDimensionFastest(Shape{2}));
        wrapped.storeFrom({1}, 7.0f, truncateAndWrap);
        EXPECT_EQ(buffer.as<float>()[1], 7.0f);
        return wrapped;
    }();

    EXPECT_EQ(tensor.loadAs<float>({1}, truncateAndWrap), 7.0f);
    Tensor alias = tensor;
    alias.storeFrom({0}, 3.0f, truncateAndWrap);
    EXPECT_EQ(tensor.loadAs<float>({0}, truncateAndWrap), 3.0f);
}

TEST(HostNumericsTensorStorage, EncodedStorageBridgeCopiesOwnershipAndBackingPadding)
{
    using namespace hipblaslt::hostnumerics;
    using namespace roc::hostnumerics;

    std::array<float, 3> storage{1.0f, -7.0f, 2.0f};
    Tensor               tensor
        = copyTensorFromEncodedStorage(storage.data(), storage.size(), Layout(Shape{2}, {2}, 0));

    storage[0] = 9.0f;
    tensor.storeFrom({1}, 4.0f, truncateAndWrap);
    EXPECT_EQ(tensor.loadAs<float>({0}, truncateAndWrap), 1.0f);
    EXPECT_EQ(storage, (std::array<float, 3>{9.0f, -7.0f, 2.0f}));

    copyTensorEncodedBackingStorageToBuffer(storage.data(), storage.size(), tensor);
    EXPECT_EQ(storage, (std::array<float, 3>{1.0f, -7.0f, 4.0f}));
}

TEST(HostNumericsTypeBridge, UsesScalarTypeAsTheExternalTypeConversionHub)
{
    using hipblaslt::hostnumerics::scalarType;
    using roc::hostnumerics::ScalarType;

    constexpr std::array mappings{
        std::pair{ScalarType::Float4E2M1, static_cast<hipDataType>(HIP_R_4F_E2M1_EXT)},
        std::pair{ScalarType::Float6E2M3, static_cast<hipDataType>(HIP_R_6F_E2M3_EXT)},
        std::pair{ScalarType::Float6E3M2, static_cast<hipDataType>(HIP_R_6F_E3M2_EXT)},
        std::pair{ScalarType::Float8E4M3, HIP_R_8F_E4M3},
        std::pair{ScalarType::Float8E5M2, HIP_R_8F_E5M2},
        std::pair{ScalarType::E8M0, HIP_R_8F_UE8M0},
        std::pair{ScalarType::E5M3, static_cast<hipDataType>(HIP_R_8F_E5M3_EXT)},
    };
    for(const auto& [scalar, hip] : mappings)
        EXPECT_EQ(scalarType(hip), scalar);
}

TEST(HostNumericsMxGenerationBridge, MapsScaleLayoutsAndGeneratesTypedData)
{
    using namespace hipblaslt::hostnumerics;
    using namespace roc::hostnumerics;
    using hipblaslt::hostnumerics::MxScaleStorageLayout;

    EXPECT_EQ(mxScaleStorageLayoutForArchName("gfx950"), MxScaleStorageLayout::Tile32x8);
    EXPECT_EQ(mxScaleStorageLayoutForArchName("gfx1250"), MxScaleStorageLayout::FastDimensionTiles);
    EXPECT_EQ(mxScaleStorageLayoutForArchName("gfx942"), MxScaleStorageLayout::Natural);
    EXPECT_EQ(mxScaleStorageLayoutForArchName("gfx950:sramecc+:xnack-"),
              MxScaleStorageLayout::Tile32x8);
    EXPECT_EQ(mxScaleStorageLayoutForArchName("gfx1250-strict:xnack-"),
              MxScaleStorageLayout::FastDimensionTiles);
    for(const std::string_view name : {"notgfx950",
                                       "gfx9500",
                                       "gfx950-sramecc+",
                                       "gfx12500",
                                       "gfx1250suffix",
                                       "gfx1250-strictsuffix"})
        EXPECT_EQ(mxScaleStorageLayoutForArchName(name), MxScaleStorageLayout::Natural);

    EXPECT_EQ(
        mxScaleStorageLayoutForFormat(hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT, "gfx950"),
        MxScaleStorageLayout::Tile32x8);
    for(const std::string_view arch : {"gfx950", "gfx1250", "gfx942"})
        EXPECT_EQ(
            mxScaleStorageLayoutForFormat(hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT, arch),
            MxScaleStorageLayout::Tile128x4);

    const MxTensor generated = generateMxData((hipDataType)HIP_R_4F_E2M1,
                                              HIP_R_8F_UE8M0,
                                              Shape{8, 4},
                                              8,
                                              0,
                                              4,
                                              hipblaslt_initialization::hpl,
                                              17,
                                              MatrixRole::A);
    EXPECT_EQ(generated.data.type(), ScalarType::Float4E2M1);
    EXPECT_EQ(generated.scales.type(), ScalarType::E8M0);
    EXPECT_EQ(generated.dequantize().shape(), (Shape{8, 4}));
}

TEST(HostNumericsDataInitializationBridge, GeneratesComplexTrigonometricValues)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;

    const Tensor values = generate(ScalarType::ComplexFloat32,
                                   Shape{4},
                                   initializationRecipe(ScalarType::ComplexFloat32,
                                                        hipblaslt_initialization::trig_float,
                                                        17,
                                                        TrigonometricComponent::Sine));

    for(size_t index = 0; index < values.elementCount(); ++index)
    {
        const auto value = values.loadAs<std::complex<float>>({index}, truncateAndWrap);
        EXPECT_FLOAT_EQ(value.real(), std::sin(static_cast<float>(index)));
        EXPECT_FLOAT_EQ(value.imag(), std::cos(static_cast<float>(index)));
    }
}

TEST(HostNumericsDataInitializationBridge, ComplexRandomUsesTypedCartesianDomains)
{
    using namespace roc::hostnumerics;

    const GenerationRecipe recipe = hipblaslt::hostnumerics::initializationRecipe(
        ScalarType::ComplexFloat32,
        hipblaslt_initialization::rand_int,
        hipblaslt::hostnumerics::defaultInitializationSeed,
        hipblaslt::hostnumerics::TrigonometricComponent::Cosine);
    const Tensor first  = generate(ScalarType::ComplexFloat32, Shape{8}, recipe);
    const Tensor second = generate(ScalarType::ComplexFloat32, Shape{8}, recipe);
    EXPECT_TRUE(
        std::ranges::equal(first.rawEncodedBackingStorage(), second.rawEncodedBackingStorage()));

    constexpr std::array<float, 8> expectedReal{2, 6, 3, 9, 10, 8, 1, 9};
    constexpr std::array<float, 8> expectedImaginary{8, 5, 9, 5, 1, 5, 6, 7};
    for(size_t index = 0; index < first.elementCount(); ++index)
    {
        const auto value = first.loadAs<std::complex<float>>({index}, truncateAndWrap);
        EXPECT_EQ(value.real(), expectedReal[index]);
        EXPECT_EQ(value.imag(), expectedImaginary[index]);
    }
}

TEST(HostNumericsDataInitializationBridge, GroupedGemmUsesStableRoleSequencesAndDefaultSeed)
{
    using namespace hipblaslt::hostnumerics;
    using namespace roc::hostnumerics;

    const auto a = groupedValues(
        5, hipblaslt_initialization::rand_int, initialization::OperandSequence::MatrixA);
    const auto b = groupedValues(
        7, hipblaslt_initialization::rand_int, initialization::OperandSequence::MatrixB);
    const auto c = groupedValues(
        4, hipblaslt_initialization::rand_int, initialization::OperandSequence::MatrixC);
    const auto bias = groupedValues(
        3, hipblaslt_initialization::rand_int, initialization::OperandSequence::Bias);

    const auto expected = [](size_t size, initialization::OperandSequence sequence) {
        std::vector<float>          values(size);
        GenerationRecipe::Component component
            = GenerationRecipe::uniformInteger({.lower = 1, .upper = 10});
        if(sequence == initialization::OperandSequence::MatrixB)
            component
                = component.withAlternatingSign({.dimensions = {0}, .negativeWhenOdd = false});
        const Tensor generated
            = generate(ScalarType::Float32,
                       Shape{size},
                       GenerationRecipe::realOnly(
                           std::move(component),
                           initialization::seedForSequence(defaultInitializationSeed, sequence),
                           roc::hostnumerics::LastDimensionFastest{}));
        generated.copyLogicalElementsToEncodedStorage(std::as_writable_bytes(std::span(values)));
        return values;
    };

    EXPECT_EQ(a, expected(a.size(), initialization::OperandSequence::MatrixA));
    EXPECT_EQ(b, expected(b.size(), initialization::OperandSequence::MatrixB));
    EXPECT_EQ(c, expected(c.size(), initialization::OperandSequence::MatrixC));
    EXPECT_EQ(bias, expected(bias.size(), initialization::OperandSequence::Bias));
}

TEST(HostNumericsDataInitializationBridge, InitializationSeedDependsOnSeedAndSequence)
{
    using hipblaslt::hostnumerics::initialization::seedForSequence;

    constexpr uint64_t seed     = 0x123456789abcdef0ULL;
    constexpr uint64_t sequence = 0x1020304050607080ULL;
    EXPECT_EQ(seedForSequence(seed, sequence), seed + sequence);
}

TEST(HostNumericsDataInitializationBridge, GroupedGemmPropagatesCallerSeed)
{
    constexpr size_t   elements = 32;
    constexpr uint64_t seed     = 0x123456789abcdef0ULL;

    const auto generated = [](uint64_t callerSeed) {
        using hipblaslt::hostnumerics::initialization::OperandSequence;
        return std::array{
            groupedValues(
                elements, hipblaslt_initialization::rand_int, OperandSequence::MatrixA, callerSeed),
            groupedValues(
                elements, hipblaslt_initialization::rand_int, OperandSequence::MatrixB, callerSeed),
            groupedValues(
                elements, hipblaslt_initialization::rand_int, OperandSequence::MatrixC, callerSeed),
            groupedValues(
                elements, hipblaslt_initialization::rand_int, OperandSequence::Bias, callerSeed),
        };
    };

    const auto first       = generated(seed);
    const auto replay      = generated(seed);
    const auto changedSeed = generated(seed + 10);
    EXPECT_EQ(first, replay);
    EXPECT_NE(first, changedSeed);

    for(size_t operand = 0; operand < first.size(); ++operand)
        for(size_t index = 0; index < first[operand].size(); ++index)
        {
            const float value = first[operand][index];
            EXPECT_EQ(value, std::trunc(value));
            EXPECT_GE(std::abs(value), 1);
            EXPECT_LE(std::abs(value), 10);
            if(operand == 1)
                EXPECT_EQ(value < 0, index % 2 == 0);
            else
                EXPECT_GT(value, 0);
        }
}

TEST(HostNumericsDataInitializationBridge, GroupedGemmDefinesHplAndSpecialRecipes)
{
    const auto initialize = [&](hipblaslt_initialization initialization) {
        using hipblaslt::hostnumerics::initialization::OperandSequence;
        return std::tuple{
            groupedValues(4, initialization, OperandSequence::MatrixA),
            groupedValues(4, initialization, OperandSequence::MatrixB),
            groupedValues(4, initialization, OperandSequence::MatrixC),
            groupedValues(4, initialization, OperandSequence::Bias),
        };
    };
    const auto expectHplRange = [](const auto& values) {
        for(const float value : values)
        {
            EXPECT_GE(value, -0.5f);
            EXPECT_LE(value, 0.5f);
        }
    };

    auto [a, b, c, bias] = initialize(hipblaslt_initialization::hpl);
    expectHplRange(a);
    expectHplRange(b);
    expectHplRange(c);
    expectHplRange(bias);

    std::tie(a, b, c, bias) = initialize(hipblaslt_initialization::special);
    for(const float value : a)
        EXPECT_EQ(value, 65'280.0f);
    for(const float value : b)
        EXPECT_EQ(value, 0.0000607967376708984375f);
    expectHplRange(c);
    expectHplRange(bias);
}

TEST(HostNumericsDataInitializationBridge,
     GroupedGemmHandlesZeroAndRejectsUnsupportedInitialization)
{
    using hipblaslt::hostnumerics::initialization::OperandSequence;
    const auto a    = groupedValues(1, hipblaslt_initialization::zero, OperandSequence::MatrixA);
    const auto b    = groupedValues(1, hipblaslt_initialization::zero, OperandSequence::MatrixB);
    const auto c    = groupedValues(1, hipblaslt_initialization::zero, OperandSequence::MatrixC);
    const auto bias = groupedValues(1, hipblaslt_initialization::zero, OperandSequence::Bias);
    EXPECT_EQ(a[0], 0.0f);
    EXPECT_EQ(b[0], 0.0f);
    EXPECT_EQ(c[0], 0.0f);
    EXPECT_EQ(bias[0], 0.0f);

    EXPECT_THROW(hipblaslt::hostnumerics::groupedGemmInitializationRecipe(
                     roc::hostnumerics::ScalarType::Float32,
                     hipblaslt_initialization::norm_dist,
                     OperandSequence::MatrixA,
                     hipblaslt::hostnumerics::defaultInitializationSeed),
                 std::runtime_error);
}

TEST(HostNumericsMatrixTransformBridge_pre_checkin, MapsLayoutsAndTransposes)
{
    constexpr size_t      rows        = 2;
    constexpr size_t      columns     = 3;
    constexpr size_t      batches     = 2;
    constexpr size_t      batchStride = 12;
    std::array<float, 20> a{};
    std::array<float, 20> b{};
    std::array<float, 20> observed{};

    for(size_t batch = 0; batch < batches; ++batch)
    {
        for(size_t row = 0; row < rows; ++row)
        {
            for(size_t column = 0; column < columns; ++column)
            {
                const float aValue = static_cast<float>(1 + row + 2 * column + 3 * batch);
                const float bValue = static_cast<float>(2 - static_cast<int>(row) + column + batch);
                a[batch * batchStride + 2 * column + row]        = aValue;
                b[batch * batchStride + 4 * row + column]        = bValue;
                observed[batch * batchStride + row + 3 * column] = 2.0f * aValue - bValue;
            }
        }
    }

    using namespace roc::hostnumerics;
    const Tensor observedTensor = hipblaslt::hostnumerics::copyTensorFromEncodedStorage(
        observed.data(),
        observed.size(),
        hipblaslt::hostnumerics::matrixTransformLayout(
            rows, columns, batches, 3, batchStride, false, false));
    const Tensor aTensor = hipblaslt::hostnumerics::copyTensorFromEncodedStorage(
        a.data(),
        a.size(),
        hipblaslt::hostnumerics::matrixTransformLayout(
            rows, columns, batches, 2, batchStride, true, true));
    const Tensor bTensor = hipblaslt::hostnumerics::copyTensorFromEncodedStorage(
        b.data(),
        b.size(),
        hipblaslt::hostnumerics::matrixTransformLayout(
            rows, columns, batches, 4, batchStride, true, false));

    const auto comparison = hipblaslt::hostnumerics::referenceMatrixTransform(
        observedTensor, aTensor, bTensor, 2.0, -1.0, {});
    EXPECT_EQ(comparison.compared, rows * columns * batches);
    EXPECT_TRUE(comparison.passed());
}

TEST(HostNumericsMatrixTransformBridge_pre_checkin, ScalesInFloatBeforeAddingBroadcastInputs)
{
    using namespace roc::hostnumerics;
    using hipblaslt::hostnumerics::referenceMatrixTransform;

    // 1 + delta rounds to 1 in both 16-bit formats. Cancellation exposes the difference.
    constexpr float delta = 0x1p-12f;
    const Tensor    b
        = Tensor::copyNativeValues<int8_t>(Shape{1, 2, 1}, std::array<int8_t, 2>{-2, -4});
    const Tensor observed = Tensor::copyNativeValues<float>(
        Shape{1, 2, 2}, std::array{delta, 1 + 2 * delta, 2 * delta, 2 + 4 * delta});
    for(auto type : {ScalarType::Float16, ScalarType::BFloat16})
    {
        const Tensor a(type, Layout(Shape{1, 2, 2}, {1, 3, 4096}, 7));
        a.storeFrom({0, 0, 0}, 1, truncateAndWrap);
        a.storeFrom({0, 0, 1}, 2, truncateAndWrap);
        a.storeFrom({0, 1, 0}, 2, truncateAndWrap);
        a.storeFrom({0, 1, 1}, 4, truncateAndWrap);
        const auto report = referenceMatrixTransform(observed, a, b, 1.0 + delta, 0.5, {});
        EXPECT_EQ(report.compared, 4);
        EXPECT_TRUE(report.passed());
    }
}

TEST(HostNumericsMatrixTransformBridge_pre_checkin, OnlyScalesPresentInputsAndUsesCallerTolerance)
{
    using namespace roc::hostnumerics;
    using hipblaslt::hostnumerics::referenceMatrixTransform;

    const Tensor               input(int32_t{16777217}); // The next float after 2^24 is 2^24 + 2.
    const std::complex<double> unused{0, 1};
    const auto exact = referenceMatrixTransform(input, input, std::nullopt, 1.0, unused, {});
    EXPECT_FALSE(exact.passed());
    EXPECT_EQ(exact.maxAbsoluteDifference, 1.0);

    ComparisonOptions options;
    options.absoluteTolerance = 1.0;
    const auto tolerant
        = referenceMatrixTransform(input, std::nullopt, input, unused, 1.0, options);
    EXPECT_TRUE(tolerant.passed());
    EXPECT_EQ(tolerant.maxAbsoluteDifference, 1.0);

    EXPECT_THROW(referenceMatrixTransform(input, input, std::nullopt, unused, 1.0, {}),
                 std::runtime_error);
}

TEST(HostNumericsMatrixTransformBridge_pre_checkin, RejectsInvalidOperandsAndOutput)
{
    using namespace roc::hostnumerics;
    using hipblaslt::hostnumerics::referenceMatrixTransform;

    const Tensor scalar(1.0f);
    const Tensor complexInput(std::complex<float>{1, 0});
    const Tensor packed(ScalarType::Int4, Shape{});
    const Tensor wrongShape(ScalarType::Float32, Shape{1});
    EXPECT_THROW(referenceMatrixTransform(scalar, {}, {}, 1.0, 1.0, {}), std::runtime_error);
    EXPECT_THROW(referenceMatrixTransform(scalar, complexInput, {}, 1.0, 1.0, {}),
                 std::runtime_error);
    EXPECT_THROW(referenceMatrixTransform(packed, scalar, {}, 1.0, 1.0, {}), std::runtime_error);
    EXPECT_THROW(referenceMatrixTransform(scalar, scalar, wrongShape, 1.0, 1.0, {}),
                 std::runtime_error);
}

TEST(HostNumericsTolerancePolicy, Gfx11ScalesComputeTypeEpsilon)
{
    EXPECT_DOUBLE_EQ(sum_error_tolerance_for_compute_type(HIP_R_32F),
                     std::numeric_limits<float>::epsilon());
    EXPECT_DOUBLE_EQ(sum_error_tolerance_for_compute_type(HIP_R_16F),
                     std::numeric_limits<hipblasLtHalf>::epsilon());
    EXPECT_DOUBLE_EQ(gfx11_low_precision_accumulation_tolerance_coefficient(HIP_R_32F, 8),
                     64.0 * std::numeric_limits<float>::epsilon());
    EXPECT_DOUBLE_EQ(bfloat16_output_rounding_tolerance_coefficient(), 0x1p-8);
    EXPECT_THROW(sum_error_tolerance_for_compute_type(HIP_R_8I), std::runtime_error);
    EXPECT_FALSE(norm_tolerance(roc::hostnumerics::ScalarType::Count));
}

TEST(HostNumericsDataInitializationBridge, CounterBasedGenerationIsRepeatable)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;

    const GenerationRecipe recipe = initializationRecipe(ScalarType::Float32,
                                                         hipblaslt_initialization::norm_dist,
                                                         17,
                                                         TrigonometricComponent::Cosine);
    const Tensor           first  = generate(ScalarType::Float32, Shape{16}, recipe);
    const Tensor           second = generate(ScalarType::Float32, Shape{16}, recipe);
    EXPECT_TRUE(
        std::ranges::equal(first.rawEncodedBackingStorage(), second.rawEncodedBackingStorage()));
}

TEST(HostNumericsDataInitializationBridge, DirectMatrixNormalGenerationIsRepeatable)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;

    const Layout layout(Shape{4, 4}, {1, 4}, 0);
    auto         initialize = [&] {
        Tensor result(ScalarType::Float32, layout);
        initializeMatrix(result,
                         MatrixRole::A,
                         hipblaslt_initialization::norm_dist,
                         seedForMatrixRole(defaultInitializationSeed, MatrixRole::A));
        return result;
    };
    const Tensor first  = initialize();
    const Tensor second = initialize();

    EXPECT_TRUE(
        std::ranges::equal(first.rawEncodedBackingStorage(), second.rawEncodedBackingStorage()));
}

TEST(HostNumericsDataInitializationBridge, TranslatesInitializationModesToComponentRecipes)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;

    const Layout layout(Shape{2, 2}, {1, 3}, 0);
    const Tensor values
        = generate(ScalarType::Float32,
                   layout,
                   initializationRecipe(ScalarType::Float32,
                                        hipblaslt_initialization::rand_int,
                                        defaultInitializationSeed,
                                        hipblaslt::hostnumerics::TrigonometricComponent::Cosine));

    for(const size_t index : {size_t{0}, size_t{1}, size_t{3}, size_t{4}})
    {
        const float value = values.shareStorageWithLayout(Layout(Shape{5}, {1}, 0))
                                .loadAs<float>({index}, truncateAndWrap);
        EXPECT_EQ(value, std::trunc(value));
        EXPECT_GE(value, 1);
        EXPECT_LE(value, 10);
    }
    EXPECT_EQ(
        values.shareStorageWithLayout(Layout(Shape{5}, {1}, 0)).loadAs<float>({2}, truncateAndWrap),
        0);

    const Tensor nanValues
        = generate(ScalarType::Float32,
                   Shape{8},
                   initializationRecipe(ScalarType::Float32,
                                        hipblaslt_initialization::nan,
                                        defaultInitializationSeed,
                                        hipblaslt::hostnumerics::TrigonometricComponent::Cosine));
    for(size_t index = 0; index < nanValues.elementCount(); ++index)
        EXPECT_TRUE(std::isnan(nanValues.loadAs<float>({index}, truncateAndWrap)));

    constexpr std::array integerTypes{
        ScalarType::Boolean,
        ScalarType::UInt8,
        ScalarType::Int8,
        ScalarType::UInt16,
        ScalarType::Int16,
        ScalarType::UInt32,
        ScalarType::Int32,
        ScalarType::UInt64,
        ScalarType::Int64,
        ScalarType::Int4,
    };
    for(const ScalarType type : integerTypes)
    {
        const Tensor zeroOrOne = generate(
            type,
            Shape{64},
            initializationRecipe(type,
                                 hipblaslt_initialization::uniform_01,
                                 17,
                                 hipblaslt::hostnumerics::TrigonometricComponent::Cosine));
        for(size_t index = 0; index < zeroOrOne.elementCount(); ++index)
        {
            const int64_t value = zeroOrOne.loadAs<int64_t>({index}, truncateAndWrap);
            EXPECT_TRUE(value == 0 || value == 1) << scalarTypeName(type);
        }
    }
}

TEST(HostNumericsDataInitializationBridge, RuntimeDispatchSupportsEveryFp8Encoding)
{
    constexpr std::array<hipDataType, 4> fp8Types{
        HIP_R_8F_E4M3_FNUZ,
        HIP_R_8F_E5M2_FNUZ,
        HIP_R_8F_E4M3,
        HIP_R_8F_E5M2,
    };

    for(const hipDataType type : fp8Types)
    {
        using namespace roc::hostnumerics;
        const Tensor value
            = generate(hipblaslt::hostnumerics::scalarType(type),
                       Shape{1},
                       GenerationRecipe::realOnly(
                           GenerationRecipe::zero(), 0, roc::hostnumerics::LastDimensionFastest{}));
        EXPECT_EQ(value.rawEncodedBackingStorage().front(), std::byte{0})
            << "hipDataType=" << static_cast<int>(type);
    }
}

TEST(HostNumericsDataInitializationBridge, GeneratesProblemLevelMatrixRecipes)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;

    const Layout exactLayout(Shape{2, 3, 2}, {1, 4, 12}, 0);
    const auto   initializeExact = [&] {
        Tensor result(ScalarType::Float32, exactLayout);
        initializeMatrix(result,
                         MatrixRole::B,
                         hipblaslt_initialization::integer_exact,
                         seedForMatrixRole(defaultInitializationSeed, MatrixRole::B));
        return result;
    };
    const Tensor exactMatrix = initializeExact();
    const Tensor exactReplay = initializeExact();
    EXPECT_EQ(exactMatrix.layout(), exactLayout);
    EXPECT_EQ(exactMatrix.rawEncodedBackingStorage().size(),
              storageBytesForLayout(ScalarType::Float32, exactLayout));
    for(size_t batch = 0; batch < 2; ++batch)
        for(size_t column = 0; column < 3; ++column)
            for(size_t row = 0; row < 2; ++row)
            {
                const float value
                    = exactMatrix.loadAs<float>({row, column, batch}, truncateAndWrap);
                EXPECT_EQ(value, exactReplay.loadAs<float>({row, column, batch}, truncateAndWrap));
                EXPECT_EQ(value, std::trunc(value));
                EXPECT_LE(std::abs(value), 2);
                if(value != 0)
                    EXPECT_EQ(value > 0, ((row ^ column) & 1U) != 0);
            }
    const size_t exactStorageElements
        = exactMatrix.rawEncodedBackingStorage().size() / sizeof(float);
    Tensor exactAllocation
        = exactMatrix.shareStorageWithLayout(Layout(Shape{exactStorageElements}, {1}, 0));
    for(const size_t index : {size_t{2},
                              size_t{3},
                              size_t{6},
                              size_t{7},
                              size_t{10},
                              size_t{11},
                              size_t{14},
                              size_t{15},
                              size_t{18},
                              size_t{19}})
        EXPECT_EQ(exactAllocation.loadAs<float>({index}, truncateAndWrap), 0);

    Tensor probeMatrix(ScalarType::Float16, Layout(Shape{4, 2}, {1, 4}, 0));
    initializeMatrix(probeMatrix,
                     MatrixRole::B,
                     hipblaslt_initialization::fp16_accumulator_probe,
                     seedForMatrixRole(defaultInitializationSeed, MatrixRole::B));
    for(size_t column = 0; column < 2; ++column)
        for(size_t row = 0; row < 4; ++row)
            EXPECT_EQ(probeMatrix.loadAs<float>({row, column}, truncateAndWrap),
                      row % 2 == 0 ? 2 : -2);
}

TEST(HostNumericsDataInitializationBridge,
     OneSpecialInitializationSelectsALogicalElementAndPreservesGaps)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;

    const Layout expectedLayout(Shape{2, 3, 2}, {1, 4, 16}, 0);
    Tensor       actual(ScalarType::Float32, expectedLayout);
    initializeMatrix(actual,
                     MatrixRole::A,
                     hipblaslt_initialization::norm_dist_one_special,
                     seedForMatrixRole(oneSpecialInitializationSeed, MatrixRole::A));
    EXPECT_EQ(actual.layout(), expectedLayout);
    EXPECT_EQ(actual.rawEncodedBackingStorage().size(),
              storageBytesForLayout(ScalarType::Float32, expectedLayout));

    Tensor baseline(ScalarType::Float32, expectedLayout);
    generate(baseline,
             initializationRecipe(ScalarType::Float32,
                                  hipblaslt_initialization::norm_dist,
                                  seedForMatrixRole(oneSpecialInitializationSeed, MatrixRole::A),
                                  hipblaslt::hostnumerics::TrigonometricComponent::Cosine)
                 .withIndexOrder(roc::hostnumerics::Permutation{2, 1, 0}));

    constexpr size_t  expectedSpecialLogicalIndex = 6;
    const size_t      storageElements = actual.rawEncodedBackingStorage().size() / sizeof(float);
    std::vector<bool> logicalStorageElements(storageElements, false);
    size_t            infinityCount = 0;
    for(size_t batch = 0; batch < expectedLayout.shape()[2]; ++batch)
        for(size_t column = 0; column < expectedLayout.shape()[1]; ++column)
            for(size_t row = 0; row < expectedLayout.shape()[0]; ++row)
            {
                const size_t logicalIndex
                    = row
                      + expectedLayout.shape()[0] * (column + expectedLayout.shape()[1] * batch);
                const size_t storageIndex            = row + 4 * column + 16 * batch;
                logicalStorageElements[storageIndex] = true;

                const float value = actual.loadAs<float>({row, column, batch}, truncateAndWrap);
                if(logicalIndex == expectedSpecialLogicalIndex)
                {
                    EXPECT_TRUE(std::isinf(value));
                    EXPECT_FALSE(std::signbit(value));
                    ++infinityCount;
                }
                else
                {
                    EXPECT_EQ(value, baseline.loadAs<float>({row, column, batch}, truncateAndWrap));
                }
            }
    EXPECT_EQ(infinityCount, 1);

    const Tensor allocation = actual.shareStorageWithLayout(Layout(Shape{storageElements}, {1}, 0));
    for(size_t storageIndex = 0; storageIndex < logicalStorageElements.size(); ++storageIndex)
        if(!logicalStorageElements[storageIndex])
            EXPECT_EQ(allocation.loadAs<float>({storageIndex}, truncateAndWrap), 0.0f);

    Tensor negative(ScalarType::Float32, expectedLayout);
    initializeMatrix(negative,
                     MatrixRole::A,
                     hipblaslt_initialization::norm_dist_one_special,
                     seedForMatrixRole(oneSpecialInitializationSeed, MatrixRole::A),
                     {.oneSpecialValue = OneSpecialValue::NegativeInfinity});
    const float negativeInfinity = negative.loadAs<float>({0, 0, 1}, truncateAndWrap);
    EXPECT_TRUE(std::isinf(negativeInfinity));
    EXPECT_TRUE(std::signbit(negativeInfinity));

    Tensor nan(ScalarType::Float32, expectedLayout);
    initializeMatrix(nan,
                     MatrixRole::A,
                     hipblaslt_initialization::norm_dist_one_special,
                     seedForMatrixRole(oneSpecialInitializationSeed, MatrixRole::A),
                     {.oneSpecialValue = OneSpecialValue::NaN});
    EXPECT_TRUE(std::isnan(nan.loadAs<float>({0, 0, 1}, truncateAndWrap)));

    Tensor fiveElements(ScalarType::Float32, Layout(Shape{5, 1}, {1, 7}, 0));
    initializeMatrix(fiveElements,
                     MatrixRole::A,
                     hipblaslt_initialization::norm_dist_one_special,
                     seedForMatrixRole(oneSpecialInitializationSeed, MatrixRole::A));
    for(size_t row = 0; row < 5; ++row)
        EXPECT_EQ(std::isinf(fiveElements.loadAs<float>({row, 0}, truncateAndWrap)), row == 4);
}

TEST(HostNumericsDataInitializationBridge, StochasticMatrixModesUseRoleSpecificSequences)
{
    using namespace hipblaslt::hostnumerics;

    constexpr std::array modes{
        hipblaslt_initialization::rand_int,
        hipblaslt_initialization::hpl,
        hipblaslt_initialization::uniform_low_precision,
        hipblaslt_initialization::norm_dist,
        hipblaslt_initialization::norm_dist_one_special,
        hipblaslt_initialization::uniform_01,
        hipblaslt_initialization::integer_exact,
    };

    const auto values = [](const Tensor& tensor) {
        return std::vector<std::byte>(tensor.rawEncodedBackingStorage().begin(),
                                      tensor.rawEncodedBackingStorage().end());
    };

    for(const hipblaslt_initialization mode : modes)
    {
        const auto initialized = [&](MatrixRole role) {
            Tensor         result(ScalarType::Float32, Shape{8, 8});
            const uint64_t baseSeed = mode == hipblaslt_initialization::norm_dist_one_special
                                          ? oneSpecialInitializationSeed
                                          : defaultInitializationSeed;
            initializeMatrix(result, role, mode, seedForMatrixRole(baseSeed, role));
            return result;
        };

        const auto matrixA = values(initialized(MatrixRole::A));
        EXPECT_EQ(matrixA, values(initialized(MatrixRole::A)));
        const auto matrixB = values(initialized(MatrixRole::B));
        EXPECT_EQ(matrixB, values(initialized(MatrixRole::B)));
        const auto matrixC = values(initialized(MatrixRole::C));
        EXPECT_EQ(matrixC, values(initialized(MatrixRole::C)));

        EXPECT_NE(matrixA, matrixB) << "initialization=" << static_cast<int>(mode);
        EXPECT_NE(matrixA, matrixC) << "initialization=" << static_cast<int>(mode);
        EXPECT_NE(matrixB, matrixC) << "initialization=" << static_cast<int>(mode);
    }
}

TEST(HostNumericsDataInitializationBridge, MatrixInitializationUsesTheExactCallerSeed)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;

    const auto initialized = [](MatrixRole role, uint64_t seed) {
        Tensor result(ScalarType::Float32, Shape{8, 8});
        initializeMatrix(result, role, hipblaslt_initialization::norm_dist, seed);
        return result;
    };

    const Tensor first  = initialized(MatrixRole::A, 17);
    const Tensor replay = initialized(MatrixRole::A, 17);
    const Tensor next   = initialized(MatrixRole::A, 18);
    const Tensor c      = initialized(MatrixRole::C, 17);

    EXPECT_TRUE(
        std::ranges::equal(first.rawEncodedBackingStorage(), replay.rawEncodedBackingStorage()));
    EXPECT_FALSE(
        std::ranges::equal(first.rawEncodedBackingStorage(), next.rawEncodedBackingStorage()));
    EXPECT_TRUE(std::ranges::equal(first.rawEncodedBackingStorage(), c.rawEncodedBackingStorage()));
}

TEST(HostNumericsDataInitializationBridge, PositiveOnlyMatrixPolicyIsExplicit)
{
    using namespace hipblaslt::hostnumerics;

    Tensor         signedMatrix(ScalarType::Float32, Shape{8, 8});
    Tensor         positiveMatrix(ScalarType::Float32, Shape{8, 8});
    const uint64_t seed = seedForMatrixRole(defaultInitializationSeed, MatrixRole::A);
    initializeMatrix(signedMatrix, MatrixRole::A, hipblaslt_initialization::hpl, seed);
    initializeMatrix(
        positiveMatrix, MatrixRole::A, hipblaslt_initialization::hpl, seed, {.positiveOnly = true});
    for(size_t column = 0; column < 8; ++column)
        for(size_t row = 0; row < 8; ++row)
        {
            const float signedValue = signedMatrix.loadAs<float>({row, column}, truncateAndWrap);
            const float positiveValue
                = positiveMatrix.loadAs<float>({row, column}, truncateAndWrap);
            EXPECT_FLOAT_EQ(positiveValue, std::abs(signedValue));
        }
}

TEST(HostNumericsDataInitializationBridge, UnsupportedModesThrowInsteadOfProducingFallbackData)
{
    using namespace hipblaslt::hostnumerics;

    Tensor value(ScalarType::Float32, Shape{1});
    EXPECT_THROW(initializeMatrix(value,
                                  MatrixRole::A,
                                  hipblaslt_initialization::fp16_accumulator_probe,
                                  defaultInitializationSeed),
                 std::runtime_error);

    EXPECT_THROW(
        initializeMatrix(value,
                         MatrixRole::A,
                         static_cast<hipblaslt_initialization>(std::numeric_limits<int>::max()),
                         defaultInitializationSeed),
        std::runtime_error);

    EXPECT_THROW(initializationRecipe(ScalarType::Float32,
                                      hipblaslt_initialization::fp16_accumulator_probe,
                                      defaultInitializationSeed,
                                      TrigonometricComponent::Cosine),
                 std::runtime_error);

    for(auto mode : {hipblaslt_initialization::maf1_0,
                     hipblaslt_initialization::maf2_0,
                     hipblaslt_initialization::maf2_0_unit_scale})
    {
        EXPECT_THROW(initializationRecipe(ScalarType::Float32,
                                          mode,
                                          defaultInitializationSeed,
                                          TrigonometricComponent::Cosine),
                     std::invalid_argument);
    }
}

TEST(HostNumericsDataInitializationBridge, PinnedTensorInitializationUploadsToDevice)
{
    using namespace hipblaslt::hostnumerics;

    const Layout     layout(Shape{2, 3, 2}, {1, 4, 12}, 0);
    constexpr size_t elements = 22;
    HipHostBuffer    host(HIP_R_32F, elements);
    Tensor           expected = host.tensor(ScalarType::Float32, layout);
    std::ranges::fill(expected.rawEncodedBackingStorage(), std::byte{0});
    initializeMatrix(expected,
                     MatrixRole::B,
                     hipblaslt_initialization::integer_exact,
                     seedForMatrixRole(defaultInitializationSeed, MatrixRole::B));

    HipDeviceBuffer device(HIP_R_32F, elements);
    ASSERT_EQ(device.memcheck(), hipSuccess);
    EXPECT_EQ(synchronize(device, host), hipSuccess);
    std::vector<std::byte> observed(expected.rawEncodedBackingStorage().size());
    EXPECT_EQ(hipMemcpy(observed.data(), device.buf(), observed.size(), hipMemcpyDeviceToHost),
              hipSuccess);
    EXPECT_TRUE(
        std::equal(observed.begin(), observed.end(), expected.rawEncodedBackingStorage().begin()));
}

TEST(HostNumericsDataInitializationBridge, DenseDeviceHplMatchesHostInEveryRotationBlock)
{
    using namespace hipblaslt::hostnumerics;

    const auto    layout    = Layout::contiguousFirstDimensionFastest(Shape{43, 75, 3});
    constexpr int rotations = 3;
    for(const hipDataType type : {HIP_R_32F, HIP_R_16BF})
    {
        Tensor          expected(scalarType(type), layout);
        const size_t    elements = layout.shape().elementCount();
        HipDeviceBuffer device(type, rotations * elements);
        ASSERT_EQ(device.memcheck(), hipSuccess);
        std::vector<std::byte> observed(device.getNumBytes());
        for(auto role : {MatrixRole::A, MatrixRole::B})
            for(const uint64_t base :
                {defaultInitializationSeed, std::numeric_limits<uint64_t>::max()})
            {
                const uint64_t seed = seedForMatrixRole(base, role);
                SCOPED_TRACE(::testing::Message() << "type " << type << " seed " << seed);
                initializeMatrix(expected, role, hipblaslt_initialization::hpl, seed);
                ASSERT_EQ(hipblaslt::client::generateDenseHplInput(
                              device.buf(), type, elements, rotations, seed, nullptr),
                          hipSuccess);
                ASSERT_EQ(
                    hipMemcpy(
                        observed.data(), device.buf(), observed.size(), hipMemcpyDeviceToHost),
                    hipSuccess);
                const auto bytes = expected.rawEncodedBackingStorage();
                for(int block = 0; block < rotations; ++block)
                    EXPECT_TRUE(std::ranges::equal(
                        bytes, std::span(observed).subspan(block * bytes.size(), bytes.size())))
                        << "rotation block " << block;
            }
    }
}

TEST(HostNumericsCblasBridge, DistinctHalfCAndFloatD)
{
    const std::array<float, 6>   a{1, 4, 2, 5, 3, 6};
    const std::array<float, 6>   b{7, 9, 11, 8, 10, 12};
    std::array<hipblasLtHalf, 6> c{1, 2, -99, 3, 4, -99};
    const auto                   originalC = c;
    std::array<float, 4>         d{-1, -2, -3, -4};

    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      2,
                                      2,
                                      3,
                                      2,
                                      a.data(),
                                      2,
                                      b.data(),
                                      3,
                                      3,
                                      c.data(),
                                      3,
                                      d.data(),
                                      2,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      1,
                                      false,
                                      false,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_16F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      false,
                                      false,
                                      2.0f);

    for(size_t index = 0; index < c.size(); ++index)
        EXPECT_FLOAT_EQ(static_cast<float>(c[index]), static_cast<float>(originalC[index]));
    EXPECT_FLOAT_EQ(d[0], 2 * 58 + 3 * 2 * static_cast<float>(originalC[0]));
    EXPECT_FLOAT_EQ(d[1], 2 * 139 + 3 * 2 * static_cast<float>(originalC[1]));
    EXPECT_FLOAT_EQ(d[2], 2 * 64 + 3 * 2 * static_cast<float>(originalC[3]));
    EXPECT_FLOAT_EQ(d[3], 2 * 154 + 3 * 2 * static_cast<float>(originalC[4]));
}

TEST(HostNumericsCblasBridge, ComposesAlphaMatmulAndBetaCWithTensorOperations)
{
    using namespace roc::hostnumerics;

    const std::array<float, 4> a{1, 2, 3, 4};
    const std::array<float, 4> b{5, 6, 7, 8};
    const std::array<float, 4> c{1, 1, 1, 1};
    const Tensor               inputA = Tensor::copyNativeValues<float>(Shape{2, 2}, a);
    const Tensor               inputB = Tensor::copyNativeValues<float>(Shape{2, 2}, b);
    const Tensor               inputC = Tensor::copyNativeValues<float>(Shape{2, 2}, c);
    const Tensor               output
        = matmul(inputA,
                 inputB,
                 ScalarType::Float32,
                 roc::hostnumerics::MatmulOptions{roc::hostnumerics::ScalarType::Float32},
                 std::nullopt,
                 roc::hostnumerics::GemmBackend::Automatic)
              * 2.0f
          + inputC * 3.0f;

    EXPECT_FLOAT_EQ(output.loadAs<float>({0, 0}, truncateAndWrap), 41.0f);
    EXPECT_FLOAT_EQ(output.loadAs<float>({0, 1}, truncateAndWrap), 47.0f);
    EXPECT_FLOAT_EQ(output.loadAs<float>({1, 0}, truncateAndWrap), 89.0f);
    EXPECT_FLOAT_EQ(output.loadAs<float>({1, 1}, truncateAndWrap), 103.0f);
}

TEST(HostNumericsCblasBridge, AppliesScaleCInsideSharedGemm)
{
    const float a      = 4.0f;
    const float b      = 5.0f;
    const float c      = 7.0f;
    float       d      = -1.0f;
    const float scaleC = 2.0f;
    const float scaleD = 1.0f;
    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      1,
                                      1,
                                      1,
                                      2.0f,
                                      &a,
                                      1,
                                      &b,
                                      1,
                                      3.0f,
                                      &c,
                                      1,
                                      &d,
                                      1,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      scaleD,
                                      false,
                                      false,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      false,
                                      false,
                                      scaleC);

    EXPECT_FLOAT_EQ(d, 82.0f);
}

TEST(HostNumericsCblasBridge, RejectsUnsupportedCoefficientType)
{
    computeTypeInterface value{};

    EXPECT_THROW(hipblaslt::hostnumerics::scalarValue(value, HIP_R_8I), std::runtime_error);
}

TEST(HostNumericsCblasBridge, MixedHalfInputs)
{
    const std::array<hipblasLtHalf, 6> a{1, 4, 2, 5, 3, 6};
    const std::array<hipblasLtHalf, 6> b{7, 9, 11, 8, 10, 12};
    std::array<float, 4>               d{};

    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      2,
                                      2,
                                      3,
                                      1,
                                      a.data(),
                                      2,
                                      b.data(),
                                      3,
                                      0,
                                      d.data(),
                                      2,
                                      d.data(),
                                      2,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      1,
                                      false,
                                      false,
                                      HIP_R_16F,
                                      HIP_R_16F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_16F,
                                      HIP_R_16F);

    EXPECT_FLOAT_EQ(d[0], 58);
    EXPECT_FLOAT_EQ(d[1], 139);
    EXPECT_FLOAT_EQ(d[2], 64);
    EXPECT_FLOAT_EQ(d[3], 154);
}

TEST(HostNumericsCblasBridge, QuantizesCombinedOperandScaleAndAlphaVector)
{
    const std::array<float, 1> a{0.3f};
    const std::array<float, 1> b{1.0f};
    std::array<float, 1>       d{};
    const std::array<float, 1> alphaVector{0.6f};
    const std::array<float, 1> scaleA{0.7f};

    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      1,
                                      1,
                                      1,
                                      1.0f,
                                      a.data(),
                                      1,
                                      b.data(),
                                      1,
                                      0.0f,
                                      d.data(),
                                      1,
                                      d.data(),
                                      1,
                                      alphaVector.data(),
                                      scaleA.data(),
                                      nullptr,
                                      1.0f,
                                      false,
                                      false,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_8F_E4M3,
                                      HIP_R_32F);

    const float expected = static_cast<float>(hipblaslt_f8(a[0] * scaleA[0] * alphaVector[0]));
    EXPECT_FLOAT_EQ(d[0], expected);
}

TEST(HostNumericsCblasBridge, AppliesSameWidthCrossFormatComputeQuantization)
{
    const std::array<hipblaslt_f8, 1> a{hipblaslt_f8(1.125f)};
    const std::array<float, 1>        b{1.0f};
    std::array<float, 1>              d{};

    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      1,
                                      1,
                                      1,
                                      1.0f,
                                      a.data(),
                                      1,
                                      b.data(),
                                      1,
                                      0.0f,
                                      d.data(),
                                      1,
                                      d.data(),
                                      1,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      1.0f,
                                      false,
                                      false,
                                      HIP_R_8F_E4M3,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_8F_E5M2,
                                      HIP_R_32F);

    EXPECT_FLOAT_EQ(d[0], static_cast<float>(hipblaslt_bf8(static_cast<float>(a[0]))));
}

TEST(HostNumericsCblasBridge, AppliesOutputScaleBeforeNarrowConversion)
{
    const std::array<float, 1>   a{0.3333f};
    const std::array<float, 1>   b{3.0f};
    std::array<hipblasLtHalf, 1> d{hipblasLtHalf(0.0f)};

    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      1,
                                      1,
                                      1,
                                      1.0f,
                                      a.data(),
                                      1,
                                      b.data(),
                                      1,
                                      0.0f,
                                      d.data(),
                                      1,
                                      d.data(),
                                      1,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      0.1f,
                                      false,
                                      false,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_16F,
                                      HIP_R_16F,
                                      HIP_R_32F,
                                      HIP_R_32F);

    const hipblasLtHalf expected((a[0] * b[0]) * 0.1f);
    EXPECT_FLOAT_EQ(static_cast<float>(d[0]), static_cast<float>(expected));
}

TEST(HostNumericsCblasBridge, ConvertsFnuzOutputWithComponentCodec)
{
    const std::array<float, 1>       a{1.3f};
    const std::array<float, 1>       b{1.0f};
    std::array<hipblaslt_f8_fnuz, 1> d{hipblaslt_f8_fnuz(0.0f)};

    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      1,
                                      1,
                                      1,
                                      1.0f,
                                      a.data(),
                                      1,
                                      b.data(),
                                      1,
                                      0.0f,
                                      d.data(),
                                      1,
                                      d.data(),
                                      1,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      1.0f,
                                      false,
                                      false,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_8F_E4M3_FNUZ,
                                      HIP_R_8F_E4M3_FNUZ,
                                      HIP_R_32F,
                                      HIP_R_32F);

    EXPECT_EQ(d[0], hipblaslt_f8_fnuz(a[0]));
}

TEST(HostNumericsCblasBridge, SaturatesRoundedInt8Output)
{
    const std::array<float, 1> a{63.75f};
    const std::array<float, 1> b{2.0f};
    std::array<int8_t, 1>      d{};

    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      1,
                                      1,
                                      1,
                                      1.0f,
                                      a.data(),
                                      1,
                                      b.data(),
                                      1,
                                      0.0f,
                                      d.data(),
                                      1,
                                      d.data(),
                                      1,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      1.0f,
                                      false,
                                      false,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_8I,
                                      HIP_R_8I,
                                      HIP_R_32F,
                                      HIP_R_32F);

    EXPECT_EQ(d[0], 127);
}

TEST(HostNumericsCblasBridge, ZeroScalarsSuppressNonFiniteInputs)
{
    const float          nan      = std::numeric_limits<float>::quiet_NaN();
    const float          infinity = std::numeric_limits<float>::infinity();
    const float          finiteC  = 3.0f;
    std::array<float, 1> output{};

    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      1,
                                      1,
                                      1,
                                      0.0f,
                                      &nan,
                                      1,
                                      &infinity,
                                      1,
                                      2.0f,
                                      &finiteC,
                                      1,
                                      output.data(),
                                      1,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      1.0f,
                                      false,
                                      false,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F);
    EXPECT_EQ(output[0], 6.0f);

    const float a = 2.0f;
    const float b = 4.0f;
    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      1,
                                      1,
                                      1,
                                      1.0f,
                                      &a,
                                      1,
                                      &b,
                                      1,
                                      0.0f,
                                      &infinity,
                                      1,
                                      output.data(),
                                      1,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      1.0f,
                                      false,
                                      false,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F);
    EXPECT_EQ(output[0], 8.0f);
}

TEST(HostNumericsCblasBridge, IntegerComputeUsesWideReferenceAndSaturatingOutput)
{
    const std::array<int8_t, 2> a{100, 100};
    const std::array<int8_t, 2> b{1, 1};
    std::array<int8_t, 1>       d{};

    testTensorMatmulOperations<int32_t>(HIPBLAS_OP_N,
                                        HIPBLAS_OP_N,
                                        1,
                                        1,
                                        2,
                                        1,
                                        a.data(),
                                        1,
                                        b.data(),
                                        2,
                                        0,
                                        d.data(),
                                        1,
                                        d.data(),
                                        1,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        1,
                                        false,
                                        false,
                                        HIP_R_8I,
                                        HIP_R_8I,
                                        HIP_R_8I,
                                        HIP_R_8I,
                                        HIP_R_32I,
                                        HIP_R_32I);

    EXPECT_EQ(d[0], 127);
}

TEST(HostNumericsCblasBridge, TransposedPaddedScaleUsesLogicalRows)
{
    // Stored A is K x M with one padding element after each column.
    const std::array<float, 6> a{1.0f, 2.0f, -99.0f, 3.0f, 4.0f, -99.0f};
    const std::array<float, 2> b{5.0f, 6.0f};
    const std::array<float, 2> scaleA{2.0f, 3.0f};
    std::array<float, 2>       d{};

    testTensorMatmulOperations<float>(HIPBLAS_OP_T,
                                      HIPBLAS_OP_N,
                                      2,
                                      1,
                                      2,
                                      1.0f,
                                      a.data(),
                                      3,
                                      b.data(),
                                      2,
                                      0.0f,
                                      d.data(),
                                      2,
                                      d.data(),
                                      2,
                                      nullptr,
                                      scaleA.data(),
                                      nullptr,
                                      1.0f,
                                      true,
                                      false,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F);

    EXPECT_FLOAT_EQ(d[0], (1.0f * 5.0f + 2.0f * 6.0f) * 2.0f);
    EXPECT_FLOAT_EQ(d[1], (3.0f * 5.0f + 4.0f * 6.0f) * 3.0f);
}

#if defined(HIPBLASLT_USE_FP4)
TEST(HostNumericsCblasBridge, PackedFloat4InputUsesLogicalElementLayout)
{
    const std::array<hipblaslt_f4x2, 1> a{hipblaslt_f4x2(1.0f, 2.0f)};
    const std::array<float, 2>          b{3.0f, 4.0f};
    std::array<float, 1>                d{};

    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      1,
                                      1,
                                      2,
                                      1.0f,
                                      a.data(),
                                      1,
                                      b.data(),
                                      2,
                                      0.0f,
                                      d.data(),
                                      1,
                                      d.data(),
                                      1,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      1.0f,
                                      false,
                                      false,
                                      static_cast<hipDataType>(HIP_R_4F_E2M1),
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      static_cast<hipDataType>(HIP_R_4F_E2M1),
                                      HIP_R_32F);

    EXPECT_FLOAT_EQ(d[0], 11.0f);
}
#endif

TEST(HostNumericsCblasBridge, ComplexConjugateTranspose)
{
    using Complex = std::complex<float>;

    const std::array<Complex, 2> a{Complex(1, 2), Complex(3, -1)};
    const std::array<Complex, 2> b{Complex(2, -1), Complex(-4, 3)};
    std::array<Complex, 1>       d{Complex(0, 0)};

    testTensorMatmulOperations<Complex>(HIPBLAS_OP_C,
                                        HIPBLAS_OP_N,
                                        1,
                                        1,
                                        2,
                                        Complex(1, 0),
                                        a.data(),
                                        2,
                                        b.data(),
                                        2,
                                        Complex(0, 0),
                                        d.data(),
                                        1,
                                        d.data(),
                                        1,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        Complex(1, 0),
                                        false,
                                        false,
                                        HIP_C_32F,
                                        HIP_C_32F,
                                        HIP_C_32F,
                                        HIP_C_32F,
                                        HIP_C_32F,
                                        HIP_C_32F);

    const Complex expected = std::conj(a[0]) * b[0] + std::conj(a[1]) * b[1];
    EXPECT_FLOAT_EQ(d[0].real(), expected.real());
    EXPECT_FLOAT_EQ(d[0].imag(), expected.imag());
}

TEST(HostNumericsCblasBridge, UsesResolvedComplexReferenceTypes)
{
    using Complex = std::complex<float>;

    Arguments arguments{};
    arguments.init();
    arguments.a_type     = HIP_C_32F;
    arguments.b_type     = HIP_C_32F;
    arguments.c_type     = HIP_C_32F;
    arguments.d_type     = HIP_C_32F;
    const auto dataTypes = hipblaslt::client::resolveMatmulDataTypes(arguments);

    const Complex a{1.0f, 2.0f};
    const Complex b{3.0f, -1.0f};
    const Complex c{-2.0f, 4.0f};
    const Complex alpha{2.0f, 3.0f};
    const Complex beta{4.0f, 5.0f};
    Complex       d{};

    testTensorMatmulOperations<Complex>(HIPBLAS_OP_N,
                                        HIPBLAS_OP_N,
                                        1,
                                        1,
                                        1,
                                        alpha,
                                        &a,
                                        1,
                                        &b,
                                        1,
                                        beta,
                                        &c,
                                        1,
                                        &d,
                                        1,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        Complex{1.0f, 0.0f},
                                        false,
                                        false,
                                        HIP_C_32F,
                                        HIP_C_32F,
                                        HIP_C_32F,
                                        HIP_C_32F,
                                        dataTypes.computeInputA,
                                        dataTypes.computeInputB);

    const Complex expected = alpha * a * b + beta * c;
    EXPECT_FLOAT_EQ(d.real(), expected.real());
    EXPECT_FLOAT_EQ(d.imag(), expected.imag());
}

TEST(HostNumericsCblasBridge, BuildsEmptyBatchLayoutsWithoutAddressingAnElement)
{
    using namespace roc::hostnumerics;

    const hipblaslt::client::MatmulMatrix matrix{
        HIP_R_32F, Layout(Shape{4, 0, 3}, {1, 4, 17}, 0), 51};

    const Layout emptyColumns = matrix.logicalBatchLayout(HIPBLAS_OP_N, 2, false);
    EXPECT_EQ(emptyColumns, Layout(Shape{4, 0}, {1, 4}, 34));

    const Layout emptyRows = matrix.logicalBatchLayout(HIPBLAS_OP_T, 2, false);
    EXPECT_EQ(emptyRows, Layout(Shape{0, 4}, {4, 1}, 34));

    const Layout separate = matrix.logicalBatchLayout(HIPBLAS_OP_N, 2, true);
    EXPECT_EQ(separate, Layout(Shape{4, 0}, {1, 4}, 0));
}

TEST(HostNumericsCblasBridge, EmptyOutputShapesAreNoOps)
{
    const std::array<float, 6> values{1, 2, 3, 4, 5, 6};

    EXPECT_NO_THROW(testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                                      HIPBLAS_OP_N,
                                                      0,
                                                      3,
                                                      2,
                                                      1.0f,
                                                      nullptr,
                                                      1,
                                                      values.data(),
                                                      2,
                                                      0.0f,
                                                      nullptr,
                                                      1,
                                                      nullptr,
                                                      1,
                                                      nullptr,
                                                      nullptr,
                                                      nullptr,
                                                      1.0f,
                                                      false,
                                                      false,
                                                      HIP_R_32F,
                                                      HIP_R_32F,
                                                      HIP_R_32F,
                                                      HIP_R_32F,
                                                      HIP_R_32F,
                                                      HIP_R_32F));

    EXPECT_NO_THROW(testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                                      HIPBLAS_OP_N,
                                                      3,
                                                      0,
                                                      2,
                                                      1.0f,
                                                      values.data(),
                                                      3,
                                                      nullptr,
                                                      2,
                                                      0.0f,
                                                      nullptr,
                                                      3,
                                                      nullptr,
                                                      3,
                                                      nullptr,
                                                      nullptr,
                                                      nullptr,
                                                      1.0f,
                                                      false,
                                                      false,
                                                      HIP_R_32F,
                                                      HIP_R_32F,
                                                      HIP_R_32F,
                                                      HIP_R_32F,
                                                      HIP_R_32F,
                                                      HIP_R_32F));
}

TEST(HostNumericsCblasBridge, ComplexScaleCUsesOnlyItsRealComponent)
{
    using Complex = std::complex<float>;

    const Complex a{0.0f, 0.0f};
    const Complex b{0.0f, 0.0f};
    const Complex c{3.0f, 4.0f};
    Complex       d{-1.0f, -1.0f};

    testTensorMatmulOperations<Complex>(HIPBLAS_OP_N,
                                        HIPBLAS_OP_N,
                                        1,
                                        1,
                                        1,
                                        Complex(0.0f, 0.0f),
                                        &a,
                                        1,
                                        &b,
                                        1,
                                        Complex(1.0f, 0.0f),
                                        &c,
                                        1,
                                        &d,
                                        1,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        Complex(1.0f, 0.0f),
                                        false,
                                        false,
                                        HIP_C_32F,
                                        HIP_C_32F,
                                        HIP_C_32F,
                                        HIP_C_32F,
                                        HIP_C_32F,
                                        HIP_C_32F,
                                        false,
                                        false,
                                        Complex(2.0f, 9.0f));

    EXPECT_EQ(d, Complex(6.0f, 8.0f));
}

TEST(HostNumericsCblasBridge, LargeProblemUsesAcceleratedBackend)
{
    constexpr int64_t  m = 601;
    std::vector<float> a(m);
    for(int64_t row = 0; row < m; ++row)
        a[row] = static_cast<float>(row % 7);
    const std::array<float, 1> b{2};
    std::vector<float>         d(m, 1);

    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      m,
                                      1,
                                      1,
                                      3,
                                      a.data(),
                                      m,
                                      b.data(),
                                      1,
                                      4,
                                      d.data(),
                                      m,
                                      d.data(),
                                      m,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      1,
                                      false,
                                      false,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F);

    for(int64_t row = 0; row < m; ++row)
        EXPECT_FLOAT_EQ(d[row], 6 * a[row] + 4);
}

TEST(HostNumericsCblasBridge, ZeroReductionDoesNotRequireBlasOperands)
{
    std::array<float, 1> d{2.0f};

    testTensorMatmulOperations<float>(HIPBLAS_OP_N,
                                      HIPBLAS_OP_N,
                                      1,
                                      1,
                                      0,
                                      0.0f,
                                      nullptr,
                                      601,
                                      nullptr,
                                      601,
                                      3.0f,
                                      d.data(),
                                      1,
                                      d.data(),
                                      1,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      1.0f,
                                      false,
                                      false,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F,
                                      HIP_R_32F);

    EXPECT_FLOAT_EQ(d[0], 6.0f);
}

TEST(HostNumericsInitialization_pre_checkin, integer_exact_mx_values_are_exact_with_varied_scales)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;
    const uint64_t rows = 64, cols = 128;
    for(hipDataType type : {HIP_R_8F_E4M3, HIP_R_8F_E5M2})
        for(bool isMatrixA : {true, false})
            for(bool transpose : {false, true})
            {
                const bool kMajor    = isMatrixA == transpose;
                const auto generated = generateMxData(type,
                                                      HIP_R_8F_UE8M0,
                                                      Shape{rows, cols},
                                                      rows,
                                                      kMajor ? 0 : 1,
                                                      32,
                                                      hipblaslt_initialization::integer_exact,
                                                      17,
                                                      isMatrixA ? MatrixRole::A : MatrixRole::B);
                const auto data      = generated.data.rawEncodedBackingStorage();
                const auto scale     = generated.scales.rawEncodedBackingStorage();
                const auto ref       = generated.dequantize();
                ASSERT_EQ(ref.shape().elementCount(), rows * cols);
                bool sawLargeScale = false, sawUnitScale = false, sawNegative = false;
                for(size_t idx = 0; idx < rows * cols; ++idx)
                {
                    const float v = ref.loadAs<float>({idx % rows, idx / rows}, truncateAndWrap);
                    const float a = std::fabs(v);
                    ASSERT_TRUE(a == 0 || a == 1 || a == 2 || a == 4 || a == 8)
                        << v << " isMatrixA=" << isMatrixA << " transpose=" << transpose;
                    sawLargeScale |= a == 8 || a == 4;
                    sawUnitScale |= a == 1;
                    sawNegative |= v < 0;
                }
                EXPECT_TRUE(sawLargeScale && sawUnitScale);
                EXPECT_EQ(sawNegative, !isMatrixA);

                // K runs along the stored rows when A is transposed or B is not;
                // each run of 32 along K shares a scale.
                auto decode = [type](uint8_t code) {
                    if(type == HIP_R_8F_E5M2 && (code & 0x7f) == 0x3c)
                        code = uint8_t((code & 0x80) | 0x38);
                    switch(code)
                    {
                    case 0xC0:
                        return -2.f;
                    case 0xB8:
                        return -1.f;
                    case 0x00:
                        return 0.f;
                    case 0x38:
                        return 1.f;
                    case 0x40:
                        return 2.f;
                    }
                    ADD_FAILURE() << "unexpected fp8 code " << int(code);
                    return 0.f;
                };
                for(size_t idx = 0; idx < rows * cols; idx++)
                {
                    const size_t row = idx % rows, k = idx / rows;
                    const size_t si        = kMajor ? idx / 32 : (k / 32) * rows + row;
                    const auto   scaleCode = std::to_integer<uint8_t>(scale[si]);
                    ASSERT_GE(scaleCode, 127);
                    ASSERT_LE(scaleCode, 129);
                    const float expected = decode(std::to_integer<uint8_t>(data[idx]))
                                           * std::ldexp(1.f, int(scaleCode) - 127);
                    ASSERT_EQ(ref.loadAs<float>({row, k}, truncateAndWrap), expected)
                        << "element " << idx << " isMatrixA=" << isMatrixA
                        << " transpose=" << transpose;
                }
                const auto repeated = generateMxData(type,
                                                     HIP_R_8F_UE8M0,
                                                     Shape{rows, cols},
                                                     rows,
                                                     kMajor ? 0 : 1,
                                                     32,
                                                     hipblaslt_initialization::integer_exact,
                                                     17,
                                                     isMatrixA ? MatrixRole::A : MatrixRole::B);
                EXPECT_TRUE(std::ranges::equal(data, repeated.data.rawEncodedBackingStorage()));
                EXPECT_TRUE(std::ranges::equal(scale, repeated.scales.rawEncodedBackingStorage()));
            }
}

TEST(HostNumericsInitialization_pre_checkin, integer_exact_mx_swizzled_references_match_or_refuse)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;
    using hipblaslt::hostnumerics::MxScaleStorageLayout;
    for(hipDataType type : {HIP_R_8F_E4M3, HIP_R_8F_E5M2})
        for(bool isA : {true, false})
            for(bool transpose : {true, false})
                for(auto layout :
                    {MxScaleStorageLayout::Tile32x8, MxScaleStorageLayout::FastDimensionTiles})
                    for(const auto& shape : {std::pair<size_t, size_t>{64, 256}, {80, 160}})
                    {
                        const auto [mn, K]  = shape;
                        const bool   kMajor = isA == transpose;
                        const size_t rows = kMajor ? K : mn, cols = kMajor ? mn : K;
                        const size_t blocks = K / 32;
                        const size_t ld     = rows + (mn == 80 ? 7 : 0);
                        const auto   generated
                            = generateMxData(type,
                                             HIP_R_8F_UE8M0,
                                             Shape{rows, cols},
                                             ld,
                                             kMajor ? 0 : 1,
                                             32,
                                             hipblaslt_initialization::integer_exact,
                                             17,
                                             isA ? MatrixRole::A : MatrixRole::B);
                        const std::array<size_t, 2> scaleShape{mn, blocks};
                        const auto                  plan
                            = layout == MxScaleStorageLayout::Tile32x8
                                  ? amd_gpu_layout::MxScaleStoragePlan::tile32x8(scaleShape)
                                  : amd_gpu_layout::MxScaleStoragePlan::fastDimensionTiles(
                                      scaleShape, 4);
                        std::vector<std::byte> scale(plan.physicalByteCount());
                        copyMxScalesForDevice(generated, plan, scale);
                        const auto data = generated.data.rawEncodedBackingStorage();
                        const auto ref  = generated.dequantize();
                        ASSERT_EQ(ref.shape().elementCount(), rows * cols);
                        for(size_t idx = 0; idx < rows * cols; idx++)
                        {
                            const size_t k     = kMajor ? idx % rows : idx / rows;
                            const size_t m     = kMajor ? idx / rows : idx % rows;
                            const size_t block = k / 32;
                            size_t       si;
                            if(layout == MxScaleStorageLayout::FastDimensionTiles)
                            {
                                si = (block / 4) * mn * 4 + m * 4 + block % 4;
                            }
                            else
                            {
                                const size_t paddedBlocks = (blocks + 7) / 8 * 8;
                                si = (((((m / 32) * (paddedBlocks / 8) + block / 8) * 4 + block % 4)
                                           * 16
                                       + m % 16)
                                          * 2
                                      + (block / 4) % 2)
                                         * 2
                                     + (m / 16) % 2;
                            }
                            const uint8_t code
                                = std::to_integer<uint8_t>(data[(idx / rows) * ld + idx % rows]);
                            const uint8_t magnitude = code & 0x7f;
                            const uint8_t one       = type == HIP_R_8F_E4M3 ? 0x38 : 0x3c;
                            ASSERT_TRUE(magnitude == 0 || magnitude == one || magnitude == 0x40);
                            const float value = (magnitude == one    ? 1.f
                                                 : magnitude == 0x40 ? 2.f
                                                                     : 0.f)
                                                * ((code & 0x80) ? -1.f : 1.f);
                            const float expected
                                = value
                                  * std::ldexp(1.f, int(std::to_integer<uint8_t>(scale[si])) - 127);
                            ASSERT_EQ(ref.loadAs<float>({idx % rows, idx / rows}, truncateAndWrap),
                                      expected)
                                << "idx=" << idx << " isA=" << isA << " transpose=" << transpose
                                << " layout=" << int(layout);
                        }
                    }
}

TEST(HostNumericsInitialization_pre_checkin, integer_exact_patterns_keep_their_ranges)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;
    const size_t K = 200, M = 16, pad = 2;
    for(bool k_is_row : {false, true})
    {
        const size_t rows = k_is_row ? K : M, cols = k_is_row ? M : K, ld = rows + pad;
        Tensor       values(ScalarType::Float32, Layout(Shape{rows, cols}, {1, ptrdiff_t(ld)}, 0));
        initializeMatrix(values,
                         MatrixRole::A,
                         hipblaslt_initialization::integer_exact,
                         17,
                         {.integerExact = {.pattern       = IntegerExactPattern::SparseK,
                                           .reductionAxis = k_is_row ? 0u : 1u}});
        std::vector<bool> covered(K, false);
        for(size_t m = 0; m < M; m++)
        {
            size_t kept = 0;
            for(size_t k = 0; k < K; k++)
            {
                const size_t width = (K + 15) / 16;
                const bool   keep  = k % width == (k / width + m) % width || k + 1 == K;
                kept += keep;
                const float v = k_is_row ? values.loadAs<float>({k, m}, truncateAndWrap)
                                         : values.loadAs<float>({m, k}, truncateAndWrap);
                EXPECT_TRUE(v == 0 || v == 1 || v == 2) << "k=" << k << " m=" << m;
                if(!keep)
                    EXPECT_EQ(v, 0.f) << "k=" << k << " m=" << m << " k_is_row=" << k_is_row;
                else
                    EXPECT_NE(v, 0.f) << "k=" << k << " m=" << m;
                if(v != 0)
                    covered[k] = true;
            }
            EXPECT_LE(kept, 17u) << "m=" << m;
            EXPECT_GE(kept, 15u) << "m=" << m;
        }
        for(size_t k = 0; k < K; k++)
            EXPECT_TRUE(covered[k]) << "K index " << k << " is zero in every row";
    }

    for(MatrixRole role : {MatrixRole::A, MatrixRole::B, MatrixRole::C})
    {
        Tensor values(ScalarType::Float32, Shape{64, 64});
        initializeMatrix(values,
                         role,
                         hipblaslt_initialization::integer_exact,
                         17,
                         {.integerExact = {.pattern = IntegerExactPattern::Ternary}});
        int counts[3] = {0, 0, 0};
        for(size_t row = 0; row < 64; ++row)
            for(size_t col = 0; col < 64; ++col)
            {
                const float v = values.loadAs<float>({row, col}, truncateAndWrap);
                ASSERT_TRUE(v == -1 || v == 0 || v == 1) << v;
                counts[int(v) + 1]++;
            }
        EXPECT_GT(counts[0], 0);
        EXPECT_GT(counts[1], 0);
        EXPECT_GT(counts[2], 0);
    }
}

TEST(HostNumericsInitialization_pre_checkin, sparse_k_fill_stays_inside_overlapping_batches)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;
    const size_t       K = 64, M = 5, ld = 8, stride = 2 * ld, batches = 3, guard = 64;
    const size_t       used = ld * K + (batches - 1) * stride;
    std::vector<float> h(used + guard, 77.f);
    auto               values = Tensor::copyNativeStorage(
        Layout(Shape{M, K, batches}, {1, ptrdiff_t(ld), ptrdiff_t(stride)}, 0),
        std::span<const float>(h));
    initializeMatrix(
        values,
        MatrixRole::A,
        hipblaslt_initialization::integer_exact,
        17,
        {.integerExact = {.pattern = IntegerExactPattern::SparseK, .reductionAxis = 1}});
    std::memcpy(h.data(), values.rawEncodedBackingStorage().data(), h.size() * sizeof(float));
    for(size_t idx = used; idx < h.size(); idx++)
        EXPECT_EQ(h[idx], 77.f) << "offset " << idx;
}

TEST(HostNumericsDataInitializationBridge, ExplicitOrderPreservesVectorAndBatchedGeneration)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;
    for(const Shape& shape : {Shape{5}, Shape{2, 3, 2}})
    {
        Tensor output(ScalarType::Float32, shape);
        initializeMatrix(output, MatrixRole::A, hipblaslt_initialization::rand_int, 17);
        const auto order = roc::hostnumerics::Permutation::reverse(shape.rank());
        Tensor     expected(ScalarType::Float32, shape);
        const auto recipe
            = initializationRecipe(ScalarType::Float32,
                                   hipblaslt_initialization::rand_int,
                                   17,
                                   hipblaslt::hostnumerics::TrigonometricComponent::Cosine)
                  .withIndexOrder(order);
        for(size_t index = 0; index < expected.elementCount(); ++index)
            generateAt(expected, index, recipe);
        EXPECT_TRUE(compare(output, expected, {}).passed());
    }
}

TEST(HostNumericsDataInitializationBridge, MatmulValidationAcceptsScalarVectorAndBatchedOutputs)
{
    using namespace roc::hostnumerics;
    using namespace hipblaslt::hostnumerics;
    for(const Shape& shape : {Shape{}, Shape{3}, Shape{2, 3}, Shape{2, 3, 2}})
    {
        const Tensor expected
            = generate(ScalarType::Float32,
                       shape,
                       GenerationRecipe::realOnly(GenerationRecipe::constant({.value = 1.0}),
                                                  0,
                                                  roc::hostnumerics::LastDimensionFastest{}));
        MatmulValidationCase testCase;
        testCase.outputs.emplace_back(expected, expected.deepCopy());
        MatmulValidationOptions options;
        options.compareAllClose = true;
        options.compareNorm     = true;
        options.computeUlp      = true;
        options.searchAllClose  = true;
        const auto result       = validateMatmulOutputs(options, std::span(&testCase, 1));
        EXPECT_TRUE(result.passed);
        EXPECT_EQ(result.maximumUlp, 0.0);
        EXPECT_EQ(result.relativeFrobeniusError, 0.0);
    }
}
