// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include <roc/hostnumerics/generation.hpp>

#include "detail/generation_values.hpp"

namespace roc::hostnumerics {
namespace {
void validateIntegerInterval(const UniformIntegerGenerationParameters& parameters) {
    if (parameters.lower > parameters.upper)
        throw std::runtime_error("Generation lower bound exceeds upper bound.");
}

}  // namespace

GenerationRecipe::Component::Component(Source source) : source_(std::move(source)) {}

bool GenerationRecipe::Component::isRaw() const noexcept {
    return std::holds_alternative<RawSource>(source_);
}

GenerationRecipe::Component GenerationRecipe::Component::append(Transform transform) const {
    if (isRaw())
        throw std::runtime_error(
            "Numerical generation modifiers do not apply to raw storage recipes.");
    Component result = *this;
    result.transforms_.push_back(std::move(transform));
    return result;
}

GenerationRecipe::Component GenerationRecipe::Component::abs() const {
    return append(static_cast<Unary>(std::abs));
}

GenerationRecipe::Component GenerationRecipe::Component::sin() const {
    return append(static_cast<Unary>(std::sin));
}

GenerationRecipe::Component GenerationRecipe::Component::cos() const {
    return append(static_cast<Unary>(std::cos));
}

GenerationRecipe::Component GenerationRecipe::Component::exp2() const {
    return append(static_cast<Unary>(std::exp2));
}

GenerationRecipe::Component GenerationRecipe::Component::affine(
    GenerationAffineValueParameters parameters) const {
    return append(parameters);
}

GenerationRecipe::Component GenerationRecipe::Component::withAlternatingSign(
    AlternatingSignGenerationParameters parameters) const {
    if (parameters.dimensions.empty())
        throw std::runtime_error("Alternating-sign generation requires at least one dimension.");
    return append(std::move(parameters));
}

GenerationRecipe::Component GenerationRecipe::Component::onDiagonal(size_t firstAxis,
                                                                    size_t secondAxis) const {
    return append(Diagonal{firstAxis, secondAxis});
}

GenerationRecipe::Component GenerationRecipe::constant(Value value) {
    return Component(value);
}

GenerationRecipe::Component GenerationRecipe::choice(std::vector<Value> values) {
    if (values.empty()) throw std::runtime_error("Choice generation requires at least one value.");
    return Component(std::move(values));
}

GenerationRecipe::Component GenerationRecipe::uniformInteger(
    UniformIntegerGenerationParameters parameters) {
    validateIntegerInterval(parameters);
    return Component(parameters);
}

GenerationRecipe::Component GenerationRecipe::uniformReal(
    UniformRealGenerationParameters parameters) {
    if (!(parameters.lower <= parameters.upper))
        throw std::runtime_error("Uniform-real bounds must be ordered and must not be NaN.");
    return Component(parameters);
}

GenerationRecipe::Component GenerationRecipe::normal(NormalGenerationParameters parameters) {
    if (!std::isfinite(parameters.mean) || !std::isfinite(parameters.standardDeviation) ||
        parameters.standardDeviation < 0.0)
        throw std::runtime_error(
            "Normal generation requires a finite mean and nonnegative finite standard deviation.");
    return Component(parameters);
}

GenerationRecipe::Component GenerationRecipe::binomialHalf(uint32_t trials) {
    if (trials > 64)
        throw std::runtime_error("Fair-binomial generation supports at most 64 trials.");
    return Component(Component::BinomialHalf{trials});
}

GenerationRecipe::Component GenerationRecipe::serialIndex() {
    return Component(Component::SerialIndex{});
}

GenerationRecipe::Component GenerationRecipe::serialDimension(size_t dimension) {
    return Component(Component::SerialDimension{dimension});
}

GenerationRecipe::Component GenerationRecipe::affineIndexRemainder(
    AffineIndexRemainderGenerationParameters parameters) {
    if (parameters.positiveDivisor <= 0)
        throw std::runtime_error("Affine-index remainder divisor must be positive.");
    return Component(std::move(parameters));
}

GenerationRecipe::Component GenerationRecipe::typeMaximum() {
    return Component(detail::typeMaximum);
}

GenerationRecipe::Component GenerationRecipe::typeLowest() {
    return Component(detail::typeLowest);
}

GenerationRecipe::Component GenerationRecipe::typeDenormalMinimum() {
    return Component(detail::typeDenormalMinimum);
}

GenerationRecipe::Component GenerationRecipe::typeDenormalMaximum() {
    return Component(detail::typeDenormalMaximum);
}

GenerationRecipe::Component GenerationRecipe::typeNaN() {
    return Component(detail::typeNaN);
}

GenerationRecipe::Component GenerationRecipe::typeInfinity() {
    return Component(+[](ScalarType type) { return detail::typeInfinity(type, false); });
}

GenerationRecipe::Component GenerationRecipe::typeNegativeInfinity() {
    return Component(+[](ScalarType type) { return detail::typeInfinity(type, true); });
}

GenerationRecipe::Component GenerationRecipe::uniformTypeRange() {
    return Component(Component::UniformTypeRange{});
}

GenerationRecipe::Component GenerationRecipe::randomEncodedExponent(
    RandomEncodedExponentGenerationParameters parameters) {
    if (parameters.lowerUnbiasedExponent > parameters.upperUnbiasedExponent)
        throw std::runtime_error("Random encoded-exponent lower bound exceeds upper bound.");
    if (parameters.sourceType.has_value()) {
        if (!isConcreteScalarType(*parameters.sourceType) ||
            scalarTypeInfo(*parameters.sourceType).exponentBits == 0)
            throw std::runtime_error(
                "Random encoded-exponent source type must have an exponent field.");
    }
    return Component(std::move(parameters));
}

GenerationRecipe::Component GenerationRecipe::rawConstant(uint64_t bits) {
    return Component(Component::RawSource{bits});
}

GenerationRecipe::Component GenerationRecipe::uniformRawInteger(
    UniformIntegerGenerationParameters parameters) {
    validateIntegerInterval(parameters);
    return Component(Component::RawSource{parameters});
}

GenerationRecipe::Component GenerationRecipe::uniformFiniteEncodedValue() {
    return Component(Component::RawSource{Component::UniformFiniteEncodedValue{}});
}

GenerationRecipe::Component GenerationRecipe::randomRawBits() {
    return Component(Component::RawSource{Component::RandomRawBits{}});
}

GenerationRecipe::Component GenerationRecipe::rawSerialDimension(size_t dimension) {
    return Component(Component::RawSource{Component::SerialDimension{dimension}});
}

GenerationRecipe::GenerationRecipe(Component real, Imaginary imaginary, uint64_t seed)
    : real_(std::move(real)), imaginary_(std::move(imaginary)), seed_(seed) {}

GenerationRecipe GenerationRecipe::realOnly(Component component, uint64_t seed) {
    return GenerationRecipe(std::move(component), ZeroImaginary{}, seed);
}

GenerationRecipe GenerationRecipe::replicated(Component component, uint64_t seed) {
    if (component.isRaw())
        throw std::runtime_error("Replicated complex generation requires a numerical component.");
    return GenerationRecipe(std::move(component), ReplicateReal{}, seed);
}

GenerationRecipe GenerationRecipe::cartesian(Component real, Component imaginary, uint64_t seed) {
    if (real.isRaw() || imaginary.isRaw())
        throw std::runtime_error("Cartesian complex generation requires numerical components.");
    return GenerationRecipe(std::move(real), std::move(imaginary), seed);
}

bool GenerationRecipe::isRaw() const noexcept {
    return real_.isRaw();
}

uint64_t GenerationRecipe::seed() const noexcept {
    return seed_;
}

size_t GenerationRecipe::indexOffset() const noexcept {
    return indexOffset_;
}

GenerationRecipe GenerationRecipe::withIndexOffset(size_t offset) const {
    GenerationRecipe result = *this;
    result.indexOffset_ = offset;
    return result;
}

GenerationRecipe GenerationRecipe::withSeed(uint64_t seed) const {
    GenerationRecipe result = *this;
    result.seed_ = seed;
    return result;
}

Tensor generate(ScalarType type, Layout layout, const GenerationRecipe& recipe,
                const Permutation& order, std::optional<ScalarConversionOptions> options) {
    Tensor result(type, std::move(layout));
    generate(result, recipe, order, options);
    return result;
}

Tensor generate(ScalarType type, Shape shape, const GenerationRecipe& recipe,
                const Permutation& order, std::optional<ScalarConversionOptions> options) {
    return generate(type, Layout::contiguousLastDimensionFastest(shape), recipe, order, options);
}

}  // namespace roc::hostnumerics
