// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <rocRoller/hostnumerics/HostReference.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
    // Element conversions in these tests truncate and wrap, as a C++ cast does.
    constexpr roc::hostnumerics::ScalarConversionOptions truncateAndWrap{
        roc::hostnumerics::IntegerRounding::TowardZero,
        roc::hostnumerics::IntegerOverflow::ModuloWrap};

    using namespace rocRoller;
    using namespace rocRoller::hostnumerics;
    using roc::hostnumerics::Layout;
    using roc::hostnumerics::MatmulBlockScale;
    using roc::hostnumerics::ScalarType;
    using roc::hostnumerics::Shape;
    using roc::hostnumerics::Tensor;

    void require(bool condition, std::string const& message)
    {
        if(!condition)
            throw std::runtime_error(message);
    }

    template <typename T, size_t Size>
    Tensor nativeTensor(ScalarType type, Layout layout, std::array<T, Size> const& values)
    {
        auto const bytes = std::as_bytes(std::span(values));
        return Tensor::takeOwnershipOfEncodedBackingStorage(
            type, std::move(layout), std::vector<std::byte>(bytes.begin(), bytes.end()));
    }

    Tensor scaleTensor(Shape shape, std::initializer_list<uint8_t> values)
    {
        std::vector<std::byte> storage;
        storage.reserve(values.size());
        for(uint8_t value : values)
            storage.push_back(static_cast<std::byte>(value));
        return Tensor::takeOwnershipOfEncodedBackingStorage(
            ScalarType::E8M0, Layout::contiguousLastDimensionFastest(shape), std::move(storage));
    }

    void testUnscaledReference()
    {
        const std::array<float, 4> a{1, 3, 2, 4};
        const std::array<float, 4> b{5, 7, 6, 8};
        const std::array<float, 4> c{1, 1, 1, 1};
        GeneratedGEMMInputs        inputs{
            nativeTensor(ScalarType::Float32, Layout(Shape{2, 2}, {1, 2}, 0), a),
            nativeTensor(ScalarType::Float32, Layout(Shape{2, 2}, {1, 2}, 0), b),
            nativeTensor(ScalarType::Float32, Layout(Shape{2, 2}, {1, 2}, 0), c),
            std::nullopt,
            std::nullopt,
        };

        const Tensor reference = computeHostReference(inputs, 2.0f, 3.0f);
        require(reference.layout() == hostOutputLayout(2, 2),
                "Host reference must return column-major output.");
        require(convertHostReference<float>(reference) == std::vector<float>({41, 89, 47, 103}),
                "Unscaled rocroller-gemm host reference mismatch.");
    }

    template <typename Output>
    void testAddendPrecision()
    {
        auto const one   = hostOutputTensor<float>(std::array{1.0f}, 1, 1);
        auto       check = [&](float value, float beta, float expected) {
            auto const   c = hostOutputTensor<Output>(std::array{Output(value)}, 1, 1);
            Tensor const result
                = computeHostReference(one, one, c, std::nullopt, std::nullopt, 1.0f, beta);
            Tensor const narrowed = convertHostReferenceTensor<Output>(result);
            require(result.loadAs<float>({0, 0}, truncateAndWrap) == expected
                        && narrowed.loadAs<float>({0, 0}, truncateAndWrap) == expected,
                    "Host reference rounded beta or beta*C before adding the product.");
        };
        // The first coefficient and the second product each round in C's format.
        check(-1.0f, 1.0f + 0x1p-12f, -0x1p-12f);
        constexpr float step = std::is_same_v<Output, Half> ? 0x1p-10f : 0x1p-7f;
        check(-1.0f - step, 1.5f, -0.5f - 1.5f * step);
    }

    void testIgnoredOperands()
    {
        auto const nan
            = hostOutputTensor<float>(std::array{std::numeric_limits<float>::quiet_NaN()}, 1, 1);
        auto const two = hostOutputTensor<float>(std::array{2.0f}, 1, 1);
        auto const product
            = computeHostReference(two, two, nan, std::nullopt, std::nullopt, 1.0f, 0.0f);
        auto const addend
            = computeHostReference(nan, nan, two, std::nullopt, std::nullopt, 0.0f, -3.0f);
        auto const zero
            = computeHostReference(nan, nan, nan, std::nullopt, std::nullopt, 0.0f, 0.0f);
        require(product.loadAs<float>({0, 0}, truncateAndWrap) == 4
                    && addend.loadAs<float>({0, 0}, truncateAndWrap) == -6
                    && zero.loadAs<float>({0, 0}, truncateAndWrap) == 0,
                "Zero coefficients must suppress NaNs in unused operands.");
    }

    void testZeroExtentReference()
    {
        const std::array<float, 0> empty{};

        {
            const std::array<float, 6> b{1, 2, 3, 4, 5, 6};
            GeneratedGEMMInputs        inputs{
                nativeTensor(ScalarType::Float32, Layout(Shape{0, 2}, {1, 0}, 0), empty),
                nativeTensor(ScalarType::Float32, Layout(Shape{2, 3}, {1, 2}, 0), b),
                nativeTensor(ScalarType::Float32, Layout(Shape{0, 3}, {1, 0}, 0), empty),
                std::nullopt,
                std::nullopt,
            };

            const Tensor reference = computeHostReference(inputs, 1.0f, 0.0f);
            require(reference.shape() == Shape{0, 3}
                        && convertHostReference<float>(reference).empty(),
                    "M-zero rocroller-gemm host reference mismatch.");
        }

        {
            const std::array<float, 6> a{1, 2, 3, 4, 5, 6};
            GeneratedGEMMInputs        inputs{
                nativeTensor(ScalarType::Float32, Layout(Shape{2, 3}, {1, 2}, 0), a),
                nativeTensor(ScalarType::Float32, Layout(Shape{3, 0}, {1, 3}, 0), empty),
                nativeTensor(ScalarType::Float32, Layout(Shape{2, 0}, {1, 2}, 0), empty),
                std::nullopt,
                std::nullopt,
            };

            const Tensor reference = computeHostReference(inputs, 1.0f, 0.0f);
            require(reference.shape() == Shape{2, 0}
                        && convertHostReference<float>(reference).empty(),
                    "N-zero rocroller-gemm host reference mismatch.");
        }

        {
            const std::array<float, 4> c{1, 2, 3, 4};
            GeneratedGEMMInputs        inputs{
                nativeTensor(ScalarType::Float32, Layout(Shape{2, 0}, {1, 2}, 0), empty),
                nativeTensor(ScalarType::Float32, Layout(Shape{0, 2}, {1, 0}, 0), empty),
                nativeTensor(ScalarType::Float32, Layout(Shape{2, 2}, {1, 2}, 0), c),
                std::nullopt,
                std::nullopt,
            };

            const Tensor reference = computeHostReference(inputs, 7.0f, -2.0f);
            require(convertHostReference<float>(reference) == std::vector<float>({-2, -4, -6, -8}),
                    "K-zero rocroller-gemm host reference did not apply beta to C.");
        }
    }

    void testScaledReference()
    {
        const std::array<float, 4> a{1, 1, 1, 1};
        const std::array<float, 4> b{1, 1, 1, 1};
        const std::array<float, 1> c{0};
        GeneratedGEMMInputs        inputs{
            nativeTensor(ScalarType::Float32, Layout(Shape{1, 4}, {1, 1}, 0), a),
            nativeTensor(ScalarType::Float32, Layout(Shape{4, 1}, {1, 4}, 0), b),
            nativeTensor(ScalarType::Float32, Layout(Shape{1, 1}, {1, 1}, 0), c),
            MatmulBlockScale{scaleTensor(Shape{1, 2}, {128, 129}), 2},
            MatmulBlockScale{scaleTensor(Shape{1, 2}, {130, 131}), 2},
        };

        const Tensor reference = computeHostReference(inputs, 1.0f, 0.0f);
        require(convertHostReference<float>(reference) == std::vector<float>({160}),
                "Block-scaled rocroller-gemm host reference mismatch.");

        const Tensor singleScaleReference
            = computeHostReference(inputs.a,
                                   inputs.b,
                                   inputs.c,
                                   hostUniformScale(DataType::E8M0, 128, 1, 4),
                                   hostUniformScale(DataType::E8M0, 130, 1, 4),
                                   1.0f,
                                   0.0f);
        require(convertHostReference<float>(singleScaleReference) == std::vector<float>({64}),
                "Single-scale rocroller-gemm host reference mismatch.");

        GeneratedGEMMInputs onlyA = inputs;
        onlyA.scaleB.reset();
        const Tensor onlyAReference = computeHostReference(onlyA, 1.0f, 0.0f);
        require(convertHostReference<float>(onlyAReference) == std::vector<float>({12}),
                "One-sided A scaling did not use a unity B scale.");

        GeneratedGEMMInputs onlyB = inputs;
        onlyB.scaleA.reset();
        const Tensor onlyBReference = computeHostReference(onlyB, 1.0f, 0.0f);
        require(convertHostReference<float>(onlyBReference) == std::vector<float>({48}),
                "One-sided B scaling did not use a unity A scale.");
    }

    void testGeneratedLogicalKScales()
    {
        const TensorDescriptor    descriptorA(DataType::FP4, {2, 4}, "N");
        const TensorDescriptor    descriptorB(DataType::FP4, {4, 3}, "T");
        const TensorDescriptor    descriptorC(DataType::Float, {2, 3}, "N");
        const DataInitialization  ones{DataInitializationMode::Ones};
        const GeneratedGEMMInputs inputs = generateGEMMInputs(descriptorA,
                                                              descriptorB,
                                                              descriptorC,
                                                              ones,
                                                              ones,
                                                              ones,
                                                              BlockScaleFormat{DataType::E8M0, 2},
                                                              BlockScaleFormat{DataType::E8M0, 2},
                                                              -1.0f,
                                                              1.0f,
                                                              31415u);

        require(inputs.scaleA && inputs.scaleB,
                "Logical-K generation did not return both scale tensors.");
        require(inputs.scaleA->scales.layout() == Layout(Shape{2, 2}, {1, 2}, 0)
                    && inputs.scaleB->scales.layout() == Layout(Shape{3, 2}, {1, 3}, 0)
                    && inputs.scaleA->blockSize == 2 && inputs.scaleB->blockSize == 2,
                "Logical-K generation returned the wrong canonical scale layouts.");

        const Tensor reference = computeHostReference(inputs, 1.0f, 0.0f);
        require(convertHostReference<float>(reference) == std::vector<float>({4, 4, 4, 4, 4, 4}),
                "Generated logical-K scales produced the wrong host reference.");

        // Scales 1 and 2 serve the first two B columns. The last uses 4 and 8.
        MatmulBlockScale const tiledB{scaleTensor(Shape{2, 2}, {127, 128, 129, 130}), 2, 2};
        const Tensor           tiled
            = computeHostReference(inputs.a, inputs.b, inputs.c, std::nullopt, tiledB, 1.0f, 0.0f);
        require(convertHostReference<float>(tiled) == std::vector<float>({6, 6, 6, 6, 24, 24}),
                "Block-scaled rocRoller GEMM used the wrong free-axis scale tile.");
    }

    void testScaleConstruction()
    {
        // Block scales need one value per block; a single value is not a uniform scale.
        const TensorDescriptor       descriptorA(DataType::FP4, {2, 4}, "N");
        const std::array<uint8_t, 4> blockValues{127, 128, 129, 130};
        const std::array<uint8_t, 1> oneValue{127};
        const MatmulBlockScale       blocks
            = hostBlockScale(DataType::E8M0, blockValues, descriptorA, 1, 2);
        require(blocks.blockSize == 2 && blocks.scales.shape() == Shape{2, 2},
                "Block scales have the wrong block size or shape.");
        bool rejected = false;
        try
        {
            (void)hostBlockScale(DataType::E8M0, oneValue, descriptorA, 1, 2);
        }
        catch(std::runtime_error const&)
        {
            rejected = true;
        }
        require(rejected, "Block scales accepted storage for one scale.");

        const MatmulBlockScale uniform = hostUniformScale(DataType::E8M0, 127, 3, 8);
        require(uniform.blockSize == 8 && uniform.scales.shape() == Shape{3, 1},
                "A uniform scale is not one block spanning K.");
        const MatmulBlockScale emptyK = hostUniformScale(DataType::E8M0, 127, 3, 0);
        require(emptyK.blockSize == 1 && emptyK.scales.shape() == Shape{3, 0},
                "A uniform scale over an empty K must have no blocks.");
    }

    void testOutputConversion()
    {
        constexpr float            bfloat16RoundingBoundary = 1.005859375f;
        const std::array<float, 3> values{1.25f, -2.5f, bfloat16RoundingBoundary};
        const Tensor               input
            = nativeTensor(ScalarType::Float32, Layout(Shape{3, 1}, {1, 3}, 0), values);

        require(convertHostReference<float>(input)
                    == std::vector<float>(values.begin(), values.end()),
                "F32 host-reference output conversion mismatch.");

        const auto half = convertHostReference<Half>(input);
        require(static_cast<float>(half[0]) == static_cast<float>(Half(values[0]))
                    && static_cast<float>(half[1]) == static_cast<float>(Half(values[1])),
                "F16 host-reference output conversion mismatch.");

        const auto bfloat16 = convertHostReference<BFloat16>(input);
        require(bfloat16[0].data == BFloat16(values[0]).data
                    && bfloat16[1].data == BFloat16(values[1]).data,
                "BF16 host-reference output conversion mismatch.");
        require(bfloat16[2].data == 0x3f80,
                "BF16 host-reference output did not preserve rocRoller truncation.");

        const Tensor bfloat16Tensor = convertHostReferenceTensor<BFloat16>(input);
        require(bfloat16Tensor.type() == ScalarType::BFloat16
                    && bfloat16Tensor.layout() == Layout(Shape{3, 1}, {1, 3}, 0)
                    && bfloat16Tensor.loadAs<float>({2, 0}, truncateAndWrap) == 1.0f,
                "Tensor host-reference output conversion mismatch.");
    }

    void testStrictComparison()
    {
        const std::array<float, 1> expected{1.0f};
        const std::array<float, 1> observed{2.0f};
        const auto                 expectedView = hostOutputTensor<float>(expected, 1, 1);
        const auto                 observedView = hostOutputTensor<float>(observed, 1, 1);

        const HostComparisonResult boundary = compareHostReference(
            observedView, expectedView, AcceptableGEMMError{1.0, "inclusive boundary"});
        require(boundary.statistics.relativeFrobeniusError == 1.0 && boundary.ok()
                    && boundary.statistics.frobeniusPassed,
                "rocroller-gemm comparison rejected an inclusive tolerance boundary.");

        const HostComparisonResult aboveBoundary = compareHostReference(
            observedView, expectedView, AcceptableGEMMError{1.01, "above boundary"});
        require(aboveBoundary.ok() && aboveBoundary.statistics.passed(),
                "rocroller-gemm comparison rejected a relative error below tolerance.");

        const std::array<float, 1> zero{};
        const auto zeroResult = compareHostReference(hostOutputTensor<float>(zero, 1, 1),
                                                     hostOutputTensor<float>(zero, 1, 1),
                                                     AcceptableGEMMError{1.0, "zero reference"});
        require(std::isnan(zeroResult.statistics.relativeFrobeniusError) && !zeroResult.ok(),
                "rocroller-gemm comparison changed zero-reference acceptance semantics.");

        const std::array<float, 1> infinity{std::numeric_limits<float>::infinity()};
        const auto                 infinityResult
            = compareHostReference(hostOutputTensor<float>(infinity, 1, 1),
                                   hostOutputTensor<float>(infinity, 1, 1),
                                   AcceptableGEMMError{1.0, "matching infinity"});
        require(std::isnan(infinityResult.statistics.relativeFrobeniusError)
                    && !infinityResult.ok(),
                "rocroller-gemm comparison changed matching-infinity acceptance semantics.");
    }
}

int main()
{
    testUnscaledReference();
    testAddendPrecision<Half>();
    testAddendPrecision<BFloat16>();
    testIgnoredOperands();
    testZeroExtentReference();
    testScaledReference();
    testGeneratedLogicalKScales();
    testScaleConstruction();
    testOutputConversion();
    testStrictComparison();
    return 0;
}
