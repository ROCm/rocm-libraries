// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <rocRoller/hostnumerics/HostDataGeneration.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <roc/hostnumerics/mx.hpp>
#include <rocRoller/DataTypes/DataTypes_Utils.hpp>
#include <rocRoller/Utilities/Settings.hpp>

namespace
{
    // Element conversions in these tests truncate and wrap, as a C++ cast does.
    constexpr roc::hostnumerics::ScalarConversionOptions truncateAndWrap{
        roc::hostnumerics::IntegerRounding::TowardZero,
        roc::hostnumerics::IntegerOverflow::ModuloWrap};

    using namespace rocRoller;
    using namespace rocRoller::hostnumerics;
    using roc::hostnumerics::GenerationRecipe;
    using roc::hostnumerics::Layout;
    using roc::hostnumerics::MxDataGeneration;
    using roc::hostnumerics::MxGenerationOptions;
    using roc::hostnumerics::MxScaleGenerationMode;
    using roc::hostnumerics::MxTensor;
    using roc::hostnumerics::ScalarType;
    using roc::hostnumerics::Shape;
    using roc::hostnumerics::Tensor;

    void require(bool condition, std::string const& message)
    {
        if(!condition)
            throw std::runtime_error(message);
    }

    std::vector<uint8_t> bytes(Tensor const& tensor)
    {
        std::vector<uint8_t> result(tensor.rawEncodedBackingStorage().size());
        std::transform(tensor.rawEncodedBackingStorage().begin(),
                       tensor.rawEncodedBackingStorage().end(),
                       result.begin(),
                       [](std::byte value) { return std::to_integer<uint8_t>(value); });
        return result;
    }

    bool sameStorage(Tensor const& first, Tensor const& second)
    {
        return first.type() == second.type() && first.layout() == second.layout()
               && bytes(first) == bytes(second);
    }

    void testScalarTypeMappings()
    {
        const std::array mappings{
            std::pair{DataType::UInt8, ScalarType::UInt8},
            std::pair{DataType::Int8, ScalarType::Int8},
            std::pair{DataType::UInt16, ScalarType::UInt16},
            std::pair{DataType::Int16, ScalarType::Int16},
            std::pair{DataType::UInt32, ScalarType::UInt32},
            std::pair{DataType::Int32, ScalarType::Int32},
            std::pair{DataType::UInt64, ScalarType::UInt64},
            std::pair{DataType::Int64, ScalarType::Int64},
            std::pair{DataType::Float, ScalarType::Float32},
            std::pair{DataType::Double, ScalarType::Float64},
            std::pair{DataType::ComplexFloat, ScalarType::ComplexFloat32},
            std::pair{DataType::ComplexDouble, ScalarType::ComplexFloat64},
        };
        for(auto const& [source, expected] : mappings)
            require(hostScalarType(source, DataTypeInterpretation::Unscaled) == expected,
                    "Ordinary scalar type mapping mismatch.");
    }

    GeneratedGEMMInputs generate(TensorDescriptor const&         descriptorA,
                                 TensorDescriptor const&         descriptorB,
                                 TensorDescriptor const&         descriptorC,
                                 DataInitialization const&       initialization,
                                 std::optional<BlockScaleFormat> scaleA = std::nullopt,
                                 std::optional<BlockScaleFormat> scaleB = std::nullopt,
                                 uint32_t                        seed   = 31415u)
    {
        return generateGEMMInputs(descriptorA,
                                  descriptorB,
                                  descriptorC,
                                  initialization,
                                  initialization,
                                  initialization,
                                  scaleA,
                                  scaleB,
                                  -1.0f,
                                  1.0f,
                                  seed);
    }

    Tensor generateC(TensorDescriptor const& descriptor,
                     DataInitialization      initialization,
                     uint32_t                seed = 31415u)
    {
        return generate(descriptor,
                        descriptor,
                        descriptor,
                        initialization,
                        std::nullopt,
                        std::nullopt,
                        seed)
            .c;
    }

    void testLayoutAndSeedOffsets()
    {
        TensorDescriptor   descriptor(DataType::Float, {4, 3}, "N");
        DataInitialization bounded{DataInitializationMode::Bounded};

        auto first       = generate(descriptor, descriptor, descriptor, bounded);
        auto repeated    = generate(descriptor, descriptor, descriptor, bounded);
        auto seedPlusOne = generate(
            descriptor, descriptor, descriptor, bounded, std::nullopt, std::nullopt, 31416u);
        auto seedPlusTwo = generate(
            descriptor, descriptor, descriptor, bounded, std::nullopt, std::nullopt, 31417u);

        require(first.a.layout() == Layout(Shape{4, 3}, {1, 4}, 0),
                "A descriptor layout was not preserved.");
        require(first.b.layout() == Layout(Shape{4, 3}, {1, 4}, 0),
                "B descriptor layout was not preserved.");
        require(first.c.layout() == Layout(Shape{4, 3}, {1, 4}, 0),
                "C descriptor layout was not preserved.");
        require(sameStorage(first.a, repeated.a) && sameStorage(first.b, repeated.b)
                    && sameStorage(first.c, repeated.c),
                "Generation is not reproducible for a fixed seed.");
        require(sameStorage(first.a, seedPlusOne.c), "A did not use the base seed plus one.");
        require(sameStorage(first.b, seedPlusTwo.c), "B did not use the base seed plus two.");
        require(!sameStorage(first.c, seedPlusOne.c),
                "Different generation seeds produced identical C storage.");
    }

    void testAllInitializationModes()
    {
        TensorDescriptor descriptor(DataType::Float, {4, 4}, "N");

        auto bounded = generateC(descriptor, DataInitialization{DataInitializationMode::Bounded});
        auto boundedView = bounded;
        for(size_t column = 0; column < 4; ++column)
            for(size_t row = 0; row < 4; ++row)
            {
                auto const value = boundedView.loadAs<float>({row, column}, truncateAndWrap);
                require(value >= -1.0f && value <= 1.0f, "Bounded generation exceeded [-1, 1].");
            }

        auto alternating = generateC(
            descriptor, DataInitialization{DataInitializationMode::BoundedAlternatingSign});
        auto alternatingView = alternating;
        for(size_t column = 0; column < 4; ++column)
            for(size_t row = 0; row < 4; ++row)
            {
                auto const value = alternatingView.loadAs<float>({row, column}, truncateAndWrap);
                auto const index = descriptor.index(row, column);
                require(index % 2 == 0 ? value >= 0.0f : value <= 0.0f,
                        "Alternating-sign generation did not follow physical storage order.");
                require(std::abs(value) <= 1.0f, "Alternating-sign generation exceeded [-1, 1].");
            }

        auto unbounded
            = generateC(descriptor, DataInitialization{DataInitializationMode::Unbounded});
        auto unboundedView        = unbounded;
        bool hasMagnitudeAboveOne = false;
        for(size_t column = 0; column < 4; ++column)
            for(size_t row = 0; row < 4; ++row)
            {
                auto const value = unboundedView.loadAs<float>({row, column}, truncateAndWrap);
                require(std::isfinite(value), "Unbounded generation produced a non-finite value.");
                hasMagnitudeAboveOne = hasMagnitudeAboveOne || std::abs(value) > 1.0f;
            }
        require(hasMagnitudeAboveOne,
                "Unbounded generation did not exercise values outside [-1, 1].");

        auto identity = generateC(descriptor, DataInitialization{DataInitializationMode::Identity});
        auto identityView = identity;
        for(size_t column = 0; column < 4; ++column)
            for(size_t row = 0; row < 4; ++row)
                require(identityView.loadAs<float>({row, column}, truncateAndWrap)
                            == (row == column ? 1.0f : 0.0f),
                        "Identity generation mismatch.");

        auto ones  = generateC(descriptor, DataInitialization{DataInitializationMode::Ones});
        auto zeros = generateC(descriptor, DataInitialization{DataInitializationMode::Zeros});
        for(size_t column = 0; column < 4; ++column)
            for(size_t row = 0; row < 4; ++row)
            {
                require(ones.loadAs<float>({row, column}, truncateAndWrap) == 1.0f,
                        "Ones generation mismatch.");
                require(zeros.loadAs<float>({row, column}, truncateAndWrap) == 0.0f,
                        "Zeros generation mismatch.");
            }

        auto trigonometric = generateC(
            descriptor, DataInitialization{DataInitializationMode::TrigonometricFromFloat});
        for(size_t column = 0; column < 4; ++column)
            for(size_t row = 0; row < 4; ++row)
            {
                auto const value = trigonometric.loadAs<float>({row, column}, truncateAndWrap);
                require(value >= -1.0f && value <= 1.0f,
                        "Trigonometric generation exceeded [-1, 1].");
            }

        DataInitialization normal{DataInitializationMode::NormalFromFloat, 2.0, 0.0};
        auto               normalValues = generateC(descriptor, normal);
        for(size_t column = 0; column < 4; ++column)
            for(size_t row = 0; row < 4; ++row)
                require(normalValues.loadAs<float>({row, column}, truncateAndWrap) == 2.0f,
                        "Normal generation did not preserve its mean and deviation.");
    }

    void testPackedStorageBytes()
    {
        auto const ones = DataInitialization{DataInitializationMode::Ones};

        TensorDescriptor halfDescriptor(DataType::Half, {2, 1}, "N");
        auto             half = generateC(halfDescriptor, ones);
        require(bytes(half) == std::vector<uint8_t>({0x00, 0x3c, 0x00, 0x3c}),
                "Half unity bytes mismatch.");
        require(copyTensorStorage<Half>(half).size() == 2,
                "Half typed storage copy size mismatch.");

        TensorDescriptor bfloat16Descriptor(DataType::BFloat16, {2, 1}, "N");
        auto             bfloat16 = generateC(bfloat16Descriptor, ones);
        require(bytes(bfloat16) == std::vector<uint8_t>({0x80, 0x3f, 0x80, 0x3f}),
                "BFloat16 unity bytes mismatch.");
        require(copyTensorStorage<BFloat16>(bfloat16).size() == 2,
                "BFloat16 typed storage copy size mismatch.");

        TensorDescriptor fp4Descriptor(DataType::FP4, {8, 1}, "N");
        auto             fp4 = generateC(fp4Descriptor, ones);
        require(bytes(fp4) == std::vector<uint8_t>({0x22, 0x22, 0x22, 0x22}),
                "FP4 packed bytes mismatch.");
        require(copyTensorStorage<FP4x8>(fp4).size() == 1, "FP4 typed storage copy size mismatch.");

        TensorDescriptor fp6Descriptor(DataType::FP6, {16, 1}, "N");
        auto             fp6 = generateC(fp6Descriptor, ones);
        require(bytes(fp6)
                    == std::vector<uint8_t>(
                        {0x08, 0x82, 0x20, 0x08, 0x82, 0x20, 0x08, 0x82, 0x20, 0x08, 0x82, 0x20}),
                "FP6 packed bytes mismatch.");
        require(copyTensorStorage<FP6x16>(fp6).size() == 1,
                "FP6 typed storage copy size mismatch.");

        TensorDescriptor bf6Descriptor(DataType::BF6, {16, 1}, "N");
        auto             bf6 = generateC(bf6Descriptor, ones);
        require(bytes(bf6)
                    == std::vector<uint8_t>(
                        {0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30}),
                "BF6 packed bytes mismatch.");
        require(copyTensorStorage<BF6x16>(bf6).size() == 1,
                "BF6 typed storage copy size mismatch.");

        TensorDescriptor partialFp4Descriptor(DataType::FP4, {5, 1}, "N");
        auto             partialFp4        = generateC(partialFp4Descriptor, ones);
        auto             partialFp4Storage = copyTensorStorage<FP4x8>(partialFp4);
        require(bytes(partialFp4) == std::vector<uint8_t>({0x22, 0x22, 0x02}),
                "Partial FP4 packed bytes mismatch.");
        require(partialFp4Storage.size() == 1,
                "Partial FP4 did not fit in one rocRoller upload container.");
        std::array<uint8_t, sizeof(FP4x8)> partialFp4Bytes{};
        std::memcpy(partialFp4Bytes.data(), partialFp4Storage.data(), partialFp4Bytes.size());
        require(partialFp4Bytes == std::array<uint8_t, sizeof(FP4x8)>{0x22, 0x22, 0x02, 0x00},
                "Partial FP4 upload container was not zero-padded.");
    }

    void testPaddedOrdinaryStorage()
    {
        TensorDescriptor descriptor(DataType::Float, {3, 2}, {1, 5}, 2);
        auto tensor  = generateC(descriptor, DataInitialization{DataInitializationMode::Ones});
        auto storage = copyTensorStorage<float>(tensor);

        require(tensor.layout() == Layout(Shape{3, 2}, {1, 5}, 2),
                "Padded ordinary descriptor layout was not preserved.");
        require(storage.size() == descriptor.totalAllocatedElements(),
                "Padded ordinary storage size differs from the descriptor allocation.");
        require(
            storage
                == std::vector<float>({0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f}),
            "Padded ordinary storage values mismatch.");
    }

    MxTensor expectedMxTensor(ScalarType dataType,
                              ScalarType scaleType,
                              Shape      shape,
                              ptrdiff_t  leadingDimension,
                              size_t     blockAxis,
                              uint32_t   seed)
    {
        MxDataGeneration data = MxDataGeneration::preserveGeneratedEncoding(
            GenerationRecipe::realOnly(GenerationRecipe::uniformFiniteEncodedValue(),
                                       seed,
                                       roc::hostnumerics::Permutation{1, 0}));
        MxGenerationOptions options;
        options.dataType         = dataType;
        options.scaleType        = scaleType;
        options.leadingDimension = leadingDimension;
        options.blockAxis        = blockAxis;
        options.blockSize        = 4;
        options.scale            = MxScaleGenerationMode::RandomFinite;
        return roc::hostnumerics::generateMx(std::move(shape), std::move(data), options);
    }

    void testScaledTypeBlockAndNaturalOrder()
    {
        TensorDescriptor descriptorA(DataType::FP4, {3, 8}, "T");
        TensorDescriptor descriptorB(DataType::FP4, {8, 5}, "N");
        TensorDescriptor descriptorC(DataType::Float, {3, 5}, "N");
        auto const       unbounded = DataInitialization{DataInitializationMode::Unbounded};
        auto             generated = generate(descriptorA,
                                  descriptorB,
                                  descriptorC,
                                  unbounded,
                                  BlockScaleFormat{DataType::E4M3, 4},
                                  BlockScaleFormat{DataType::E5M3, 4});

        require(generated.a.layout() == Layout(Shape{3, 8}, {8, 1}, 0),
                "Scaled A descriptor layout was not preserved.");
        require(generated.b.layout() == Layout(Shape{8, 5}, {1, 8}, 0),
                "Scaled B descriptor layout was not preserved.");
        require(generated.scaleA && generated.scaleB,
                "Scaled generation did not return scale tensors.");
        require(generated.scaleA->scales.type() == ScalarType::E4M3
                    && generated.scaleB->scales.type() == ScalarType::E5M3,
                "Scale type translation mismatch.");
        require(generated.scaleA->scales.layout() == Layout(Shape{3, 2}, {2, 1}, 0)
                    && generated.scaleB->scales.layout() == Layout(Shape{5, 2}, {2, 1}, 0),
                "K-contiguous canonical scale layout mismatch.");

        auto expectedA
            = expectedMxTensor(ScalarType::Float4E2M1, ScalarType::E4M3, Shape{8, 3}, 8, 0, 31416u);
        auto expectedB
            = expectedMxTensor(ScalarType::Float4E2M1, ScalarType::E5M3, Shape{8, 5}, 8, 0, 31417u);
        require(bytes(generated.a) == bytes(expectedA.data)
                    && bytes(generated.scaleA->scales) == bytes(expectedA.scales),
                "A data or natural scale order differs from generateMx.");
        require(bytes(generated.b) == bytes(expectedB.data)
                    && bytes(generated.scaleB->scales) == bytes(expectedB.scales),
                "B data or natural scale order differs from generateMx.");

        TensorDescriptor noncontiguousA(DataType::FP4, {3, 8}, "N");
        TensorDescriptor noncontiguousB(DataType::FP4, {8, 5}, "T");
        auto             noncontiguous = generate(noncontiguousA,
                                      noncontiguousB,
                                      descriptorC,
                                      unbounded,
                                      BlockScaleFormat{DataType::E4M3, 4},
                                      BlockScaleFormat{DataType::E5M3, 4});
        require(noncontiguous.scaleA && noncontiguous.scaleB,
                "K-strided scaled generation did not return scale tensors.");
        require(noncontiguous.scaleA->scales.layout() == Layout(Shape{3, 2}, {1, 3}, 0)
                    && noncontiguous.scaleB->scales.layout() == Layout(Shape{5, 2}, {1, 5}, 0),
                "K-strided canonical scale layout mismatch.");

        auto expectedNoncontiguousA
            = expectedMxTensor(ScalarType::Float4E2M1, ScalarType::E4M3, Shape{3, 8}, 3, 1, 31416u);
        auto expectedNoncontiguousB
            = expectedMxTensor(ScalarType::Float4E2M1, ScalarType::E5M3, Shape{5, 8}, 5, 1, 31417u);
        require(bytes(noncontiguous.a) == bytes(expectedNoncontiguousA.data)
                    && bytes(noncontiguous.scaleA->scales) == bytes(expectedNoncontiguousA.scales),
                "K-strided A generation did not use logical K blocks.");
        require(bytes(noncontiguous.b) == bytes(expectedNoncontiguousB.data)
                    && bytes(noncontiguous.scaleB->scales) == bytes(expectedNoncontiguousB.scales),
                "K-strided B generation did not use logical K blocks.");

        TensorDescriptor fp6A(DataType::FP6, {8, 4}, "N");
        TensorDescriptor fp6B(DataType::FP6, {4, 2}, "N");
        TensorDescriptor fp6C(DataType::Float, {8, 2}, "N");
        auto             fp6 = generate(fp6A,
                            fp6B,
                            fp6C,
                            DataInitialization{DataInitializationMode::Ones},
                            BlockScaleFormat{DataType::E8M0, 4},
                            BlockScaleFormat{DataType::E8M0, 4});
        require(fp6.scaleA && fp6.scaleA->scales.type() == ScalarType::E8M0,
                "E8M0 scale type translation mismatch.");
    }

    void testPaddedMxReference()
    {
        for(bool firstDimensionContiguous : {true, false})
        {
            TensorDescriptor descriptor
                = firstDimensionContiguous ? TensorDescriptor(DataType::FP4, {33, 2}, {1, 40}, 0)
                                           : TensorDescriptor(DataType::FP4, {2, 33}, {40, 1}, 0);
            size_t const blocked = firstDimensionContiguous ? 0 : 1;
            auto const   generated
                = generateHostTensor(descriptor,
                                     DataInitialization{DataInitializationMode::Bounded},
                                     BlockScaleGeneration{DataType::E8M0, blocked, 32},
                                     -4.0f,
                                     4.0f,
                                     31415u,
                                     true);
            require(generated.scales && generated.reference, "Missing requested MX reference.");
            auto const& reference = *generated.reference;
            require(reference.rawEncodedBackingStorage().size() == 66 * sizeof(float),
                    "The decoded MX reference must skip padding.");
            for(size_t row = 0; row < descriptor.size(0); ++row)
            {
                for(size_t column = 0; column < descriptor.size(1); ++column)
                {
                    size_t const free = firstDimensionContiguous ? column : row;
                    size_t const k    = firstDimensionContiguous ? row : column;
                    float const  scale
                        = generated.scales->loadAs<float>({free, k / 32}, truncateAndWrap);
                    require(
                        reference.loadAs<float>({row, column}, truncateAndWrap)
                            == generated.data.loadAs<float>({row, column}, truncateAndWrap) * scale,
                        "Padded MX reference mapped a value or a scale to the wrong coordinate.");
                }
            }
        }
    }

    void testUnscaledF8ModeSemantics()
    {
        auto       settings = Settings::getInstance();
        auto const ones     = DataInitialization{DataInitializationMode::Ones};

        TensorDescriptor fp8Descriptor(DataType::FP8, {1, 1}, "N");
        settings->set(Settings::F8ModeOption, F8Mode::OCP);
        auto fp8Ocp = generateC(fp8Descriptor, ones);
        require(fp8Ocp.type() == ScalarType::Float8E4M3
                    && bytes(fp8Ocp) == std::vector<uint8_t>{0x38},
                "Unscaled FP8 did not use rocRoller OCP semantics.");

        settings->set(Settings::F8ModeOption, F8Mode::NaNoo);
        auto fp8Fnuz = generateC(fp8Descriptor, ones);
        require(fp8Fnuz.type() == ScalarType::Float8E4M3Fnuz
                    && bytes(fp8Fnuz) == std::vector<uint8_t>{0x40},
                "Unscaled FP8 did not use rocRoller NaNoo semantics.");

        TensorDescriptor bf8Descriptor(DataType::BF8, {1, 1}, "N");
        settings->set(Settings::F8ModeOption, F8Mode::OCP);
        auto bf8Ocp = generateC(bf8Descriptor, ones);
        require(bf8Ocp.type() == ScalarType::Float8E5M2
                    && bytes(bf8Ocp) == std::vector<uint8_t>{0x3c},
                "Unscaled BF8 did not use rocRoller OCP semantics.");

        settings->set(Settings::F8ModeOption, F8Mode::NaNoo);
        auto bf8Fnuz = generateC(bf8Descriptor, ones);
        require(bf8Fnuz.type() == ScalarType::Float8E5M2Fnuz
                    && bytes(bf8Fnuz) == std::vector<uint8_t>{0x40},
                "Unscaled BF8 did not use rocRoller NaNoo semantics.");

        TensorDescriptor scaledFp8A(DataType::FP8, {1, 4}, "N");
        TensorDescriptor scaledFp8B(DataType::FP8, {4, 1}, "N");
        TensorDescriptor cDescriptor(DataType::Float, {1, 1}, "N");
        auto             scaled = generate(scaledFp8A,
                               scaledFp8B,
                               cDescriptor,
                               ones,
                               BlockScaleFormat{DataType::E8M0, 4},
                               BlockScaleFormat{DataType::E8M0, 4});
        require(scaled.a.type() == ScalarType::Float8E4M3
                    && bytes(scaled.a) == std::vector<uint8_t>({0x38, 0x38, 0x38, 0x38}),
                "Scaled FP8 did not retain the OCP MX encoding.");
        require(scaled.scaleA && bytes(scaled.scaleA->scales) == std::vector<uint8_t>{0x7f},
                "Scaled FP8 unity scale encoding mismatch.");

        settings->set(Settings::F8ModeOption, F8Mode::OCP);
    }
}

int main()
{
    // These tests check indexed seeds, modes, bounds, layouts, packed encodings
    // and natural scale order, not particular random byte sequences.
    testScalarTypeMappings();
    testLayoutAndSeedOffsets();
    testAllInitializationModes();
    testPackedStorageBytes();
    testPaddedOrdinaryStorage();
    testScaledTypeBlockAndNaturalOrder();
    testPaddedMxReference();
    testUnscaledF8ModeSemantics();
    return 0;
}
