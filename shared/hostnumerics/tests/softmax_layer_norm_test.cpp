// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "hostnumerics_test_support.hpp"
#include "test_support.hpp"

using roc::hostnumerics::test::truncateAndWrap;

namespace hostnumerics_test {
void testReferenceSoftmax() {
    using namespace roc::hostnumerics;

    const Shape shape{2, 3, 2};
    Tensor input(ScalarType::Float16, Layout(shape, {1, -3, 10}, 6));
    Tensor output(ScalarType::Float32, Layout(shape, {-1, 4, 12}, 1));
    for (size_t batch = 0; batch < 2; ++batch) {
        for (size_t row = 0; row < 2; ++row) {
            for (size_t column = 0; column < 3; ++column) {
                input.storeFrom(
                    {row, column, batch},
                    static_cast<float>(static_cast<int>(column) + 2 * static_cast<int>(row) -
                                       static_cast<int>(batch)),
                    truncateAndWrap);
            }
        }
    }

    referenceSoftmaxInto(input, output, 1, ScalarType::Float32);

    for (size_t batch = 0; batch < 2; ++batch) {
        for (size_t row = 0; row < 2; ++row) {
            float sum = 0;
            for (size_t column = 0; column < 3; ++column)
                sum += output.loadAs<float>({row, column, batch}, truncateAndWrap);
            require(std::abs(sum - 1.0f) < 1e-6f, "Reference softmax slice does not sum to one.");
        }
    }
    require(output.loadAs<float>({0, 0, 0}, truncateAndWrap) <
                    output.loadAs<float>({0, 1, 0}, truncateAndWrap) &&
                output.loadAs<float>({0, 1, 0}, truncateAndWrap) <
                    output.loadAs<float>({0, 2, 0}, truncateAndWrap),
            "Reference softmax ordering mismatch.");

    const Tensor owned = referenceSoftmax(input, 1, ScalarType::Float32, ScalarType::Float32);
    require(owned.layout() == Layout::contiguousLastDimensionFastest(shape) &&
                owned.type() == ScalarType::Float32,
            "Owning reference softmax result contract mismatch.");

    bool rejectedBeforeAllocation = false;
    try {
        (void)referenceSoftmax(input, shape.rank(), ScalarType::Float32, ScalarType::Float32);
    } catch (const std::runtime_error&) {
        rejectedBeforeAllocation = true;
    }
    require(rejectedBeforeAllocation, "Owning reference softmax accepted an invalid problem.");

    const Tensor singleton(ScalarType::Float32,
                           Layout(Shape{1}, {std::numeric_limits<ptrdiff_t>::min()}, 0));
    referenceSoftmaxInto(singleton, singleton, 0, ScalarType::Float32);
    require(singleton.loadAs<float>({0}, truncateAndWrap) == 1.0f,
            "Reference softmax used the stride of a singleton axis.");

    // An empty outer dimension means even a very long axis needs no temporary storage.
    const Tensor empty(ScalarType::Float32,
                       Layout(Shape{std::numeric_limits<size_t>::max(), 0}, {1, 1}, 0));
    referenceSoftmaxInto(empty, empty, 0, ScalarType::Float32);
    requireError([&] { referenceSoftmaxInto(empty, empty, 1, ScalarType::Float32); },
                 "Reference softmax accepted an empty normalized axis.");
}

void testReferenceLayerNorm() {
    using namespace roc::hostnumerics;

    const Shape shape{2, 3, 2};
    Tensor input(ScalarType::Float32, Layout(shape, {1, -3, 10}, 6));
    for (size_t batch = 0; batch < 2; ++batch) {
        for (size_t row = 0; row < 2; ++row) {
            for (size_t column = 0; column < 3; ++column)
                input.storeFrom({row, column, batch},
                                static_cast<float>(1 + column + 3 * row + 6 * batch),
                                truncateAndWrap);
        }
    }
    const std::array<float, 3> gammaValues{1.0f, 2.0f, 0.5f};
    const std::array<float, 3> betaValues{0.25f, -0.5f, 1.0f};
    const Tensor gamma = Tensor::copyValuesWithConversion(
        ScalarType::Float16, Shape{3}, std::span<const float>(gammaValues), truncateAndWrap);
    const Tensor beta = Tensor::copyValuesWithConversion(
        ScalarType::BFloat16, Shape{3}, std::span<const float>(betaValues), truncateAndWrap);
    Tensor output(ScalarType::Float32, Layout(shape, {1, -4, 12}, 8));
    Tensor mean(ScalarType::Float32, Layout(Shape{2, 2}, {3, -1}, 1));
    Tensor inverseVariance(ScalarType::Float32, Layout(Shape{2, 2}, {-1, 3}, 1));

    LayerNormOptions options{
        .axis = 1,
        .accumulatorType = ScalarType::Float32,
        .gamma = gamma,
        .beta = beta,
        .epsilon = 1e-5,
    };
    referenceLayerNormInto(
        input, {.output = output, .mean = mean, .inverseVariance = inverseVariance}, options);
    for (size_t row = 0; row < 2; ++row)
        for (size_t batch = 0; batch < 2; ++batch)
            require(mean.loadAs<float>({row, batch}, truncateAndWrap) ==
                        static_cast<float>(2 + 3 * row + 6 * batch),
                    "Reference LayerNorm mean mismatch.");
    require(std::abs(inverseVariance.loadAs<float>({0, 0}, truncateAndWrap) -
                     1.0f / std::sqrt(2.0f / 3.0f + 1e-5f)) < 1e-6f,
            "Reference LayerNorm inverse variance mismatch.");
    require(output.loadAs<float>({0, 1, 0}, truncateAndWrap) == -0.5f,
            "Reference LayerNorm affine output mismatch.");

    const LayerNormOutputs owned = referenceLayerNorm(input,
                                                      {.output = ScalarType::Float32,
                                                       .mean = ScalarType::Float32,
                                                       .inverseVariance = ScalarType::Float32},
                                                      options);
    require(owned.output.layout() == Layout::contiguousLastDimensionFastest(shape) && owned.mean &&
                owned.mean->layout() == Layout::contiguousLastDimensionFastest(Shape{2, 2}) &&
                owned.inverseVariance &&
                owned.inverseVariance->layout() ==
                    Layout::contiguousLastDimensionFastest(Shape{2, 2}) &&
                owned.output.loadAs<float>({0, 1, 0}, truncateAndWrap) == -0.5f,
            "Owning reference LayerNorm result contract mismatch.");

    LayerNormOptions invalidOptions = options;
    invalidOptions.epsilon = std::numeric_limits<double>::quiet_NaN();
    bool rejectedBeforeAllocation = false;
    try {
        (void)referenceLayerNorm(input, {.output = ScalarType::Float32}, invalidOptions);
    } catch (const std::runtime_error&) {
        rejectedBeforeAllocation = true;
    }
    require(rejectedBeforeAllocation, "Owning reference LayerNorm accepted invalid epsilon.");

    const LayerNormOutputs outputOnly =
        referenceLayerNorm(input, {.output = ScalarType::Float32}, options);
    require(!outputOnly.mean && !outputOnly.inverseVariance,
            "Owning reference LayerNorm created unrequested statistics.");

    const std::array<float, 3> rankOneValues{1.0f, 2.0f, 3.0f};
    const LayerNormOutputs rankOneResult = referenceLayerNorm(
        Tensor::copyNativeValues<float>(Shape{3}, std::span<const float>(rankOneValues)),
        {.output = ScalarType::Float32, .mean = ScalarType::Float32},
        {.axis = 0, .accumulatorType = ScalarType::Float32, .epsilon = 1e-5});
    require(rankOneResult.mean && rankOneResult.mean->shape() == Shape{} &&
                rankOneResult.mean->item<float>(truncateAndWrap) == 2.0f &&
                !rankOneResult.inverseVariance,
            "Owning reference LayerNorm did not preserve a requested rank-zero statistic.");
}

}  // namespace hostnumerics_test
