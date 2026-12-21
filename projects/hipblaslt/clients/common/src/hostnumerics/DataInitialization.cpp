// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Product-private translation from hipBLASLt initialization modes to
// product-independent HostNumerics tensor generation recipes.

#include <TensileLite/Client/hostnumerics/MafInitialization.hpp>
#include <TensileLite/Client/hostnumerics/MxOperand.hpp>
#include <hipblaslt/hostnumerics/HipblasltDataInitialization.hpp>
#include <hipblaslt_datatype2string.hpp>

#include <roc/hostnumerics/reshape_permutation.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace hipblaslt::hostnumerics
{
    using ::roc::hostnumerics::generate;
    using ::roc::hostnumerics::generateAt;
    using ::roc::hostnumerics::GenerationRecipe;
    using ::roc::hostnumerics::Layout;
    using ::roc::hostnumerics::MxDataGeneration;
    using ::roc::hostnumerics::MxGenerationOptions;
    using ::roc::hostnumerics::MxScaleGenerationMode;
    using ::roc::hostnumerics::MxTensor;
    using ::roc::hostnumerics::ScalarCategory;
    using ::roc::hostnumerics::ScalarType;
    using ::roc::hostnumerics::scalarTypeInfo;
    using ::roc::hostnumerics::Shape;
    using ::roc::hostnumerics::Tensor;

    namespace
    {
        std::optional<maf::Mode> mafMode(hipblaslt_initialization mode)
        {
            switch(mode)
            {
            case hipblaslt_initialization::maf1_0:
                return maf::Mode::Maf1;
            case hipblaslt_initialization::maf2_0:
                return maf::Mode::Maf2;
            case hipblaslt_initialization::maf2_0_unit_scale:
                return maf::Mode::Maf2UnitScale;
            default:
                return std::nullopt;
            }
        }

        // Compatibility values inherited from hipblaslt_init_alt_impl_big/small.
        constexpr double specialInitializationAValue = 65'280.0;
        constexpr double specialInitializationBValue = 0.0000607967376708984375;

        // The historical FP16 accumulator probe alternates 2 * (max_finite - 4)
        // so the running sum exposes premature Float16 rounding without overflow.
        constexpr double maximumFiniteFloat16Value = 65'504.0;
        constexpr double fp16AccumulatorProbeStep  = 4.0;

        enum class ComplexGenerationPolicy
        {
            RealOnly,
            Replicated,
            Cartesian,
        };

        struct RandomIntegerRecipeConfiguration
        {
            bool                    small         = false;
            bool                    alternating   = false;
            ComplexGenerationPolicy complexPolicy = ComplexGenerationPolicy::Cartesian;
            uint64_t                seed          = defaultInitializationSeed;
        };

        struct HplRecipeConfiguration
        {
            bool                    positiveOnly  = false;
            bool                    alternating   = false;
            ComplexGenerationPolicy complexPolicy = ComplexGenerationPolicy::Cartesian;
            uint64_t                seed          = defaultInitializationSeed;
        };

        GenerationRecipe bindComponentRecipe(ScalarType                  destinationType,
                                             GenerationRecipe::Component component,
                                             ComplexGenerationPolicy     policy,
                                             uint64_t                    seed)
        {
            if(scalarTypeInfo(destinationType).category != ScalarCategory::Complex
               || policy == ComplexGenerationPolicy::RealOnly)
                return GenerationRecipe::realOnly(
                    std::move(component), seed, roc::hostnumerics::LastDimensionFastest{});
            if(policy == ComplexGenerationPolicy::Replicated)
                return GenerationRecipe::replicated(
                    std::move(component), seed, roc::hostnumerics::LastDimensionFastest{});
            GenerationRecipe::Component imaginary = component;
            return GenerationRecipe::cartesian(std::move(component),
                                               std::move(imaginary),
                                               seed,
                                               roc::hostnumerics::LastDimensionFastest{});
        }

        GenerationRecipe bindComponentPairRecipe(ScalarType                  destinationType,
                                                 GenerationRecipe::Component real,
                                                 GenerationRecipe::Component imaginary,
                                                 ComplexGenerationPolicy     policy,
                                                 uint64_t                    seed)
        {
            if(scalarTypeInfo(destinationType).category != ScalarCategory::Complex
               || policy == ComplexGenerationPolicy::RealOnly)
                return GenerationRecipe::realOnly(
                    std::move(real), seed, roc::hostnumerics::LastDimensionFastest{});
            if(policy == ComplexGenerationPolicy::Replicated)
                return GenerationRecipe::replicated(
                    std::move(real), seed, roc::hostnumerics::LastDimensionFastest{});
            return GenerationRecipe::cartesian(std::move(real),
                                               std::move(imaginary),
                                               seed,
                                               roc::hostnumerics::LastDimensionFastest{});
        }

        GenerationRecipe::Component trigonometricComponent(TrigonometricComponent component,
                                                           bool                   absolute = false)
        {
            GenerationRecipe::Component result = component == TrigonometricComponent::Sine
                                                     ? GenerationRecipe::sine()
                                                     : GenerationRecipe::cosine();
            return absolute ? result.withAbsoluteTransform() : result;
        }

        GenerationRecipe randomIntegerRecipe(ScalarType                       type,
                                             RandomIntegerRecipeConfiguration configuration = {})
        {
            const ScalarCategory category = scalarTypeInfo(type).category;
            if(category == ScalarCategory::Boolean)
                throw std::runtime_error(
                    "Random-integer initialization does not support Boolean tensors.");

            GenerationRecipe::Component component = [&] {
                if(configuration.small)
                    return GenerationRecipe::uniformInteger({.lower = 1, .upper = 10})
                        .withAffineValueMapping({.scale = 0.1});

                switch(type)
                {
                case ScalarType::Float16:
                case ScalarType::BFloat16:
                    return GenerationRecipe::uniformInteger({.lower = -2, .upper = 2});
                case ScalarType::Int8:
                    return GenerationRecipe::uniformInteger({.lower = 1, .upper = 3});
                case ScalarType::Float4E2M1:
                    return GenerationRecipe::uniformInteger({.lower = -4, .upper = 4});
                case ScalarType::Float6E2M3:
                    return GenerationRecipe::uniformInteger({.lower = -7, .upper = 7});
                case ScalarType::Float6E3M2:
                    return GenerationRecipe::uniformInteger({.lower = -28, .upper = 28});
                case ScalarType::E8M0:
                    return GenerationRecipe::randomEncodedExponent(
                        {.lowerUnbiasedExponent = -3, .upperUnbiasedExponent = 3});
                default:
                    break;
                }

                if(category == ScalarCategory::SignedInteger
                   || category == ScalarCategory::UnsignedInteger
                   || category == ScalarCategory::FloatingPoint
                   || category == ScalarCategory::Complex)
                    return GenerationRecipe::uniformInteger({.lower = 1, .upper = 10});
                throw std::runtime_error(
                    "Random-integer initialization requires an arithmetic tensor type.");
            }();

            if(configuration.alternating)
                component = component.withAlternatingSign(
                    {.dimensions = {0, 1}, .negativeWhenOdd = false});
            return bindComponentRecipe(
                type, std::move(component), configuration.complexPolicy, configuration.seed);
        }

        GenerationRecipe trigonometricRecipe(ScalarType              type,
                                             TrigonometricComponent  realComponent,
                                             bool                    positiveOnly = false,
                                             ComplexGenerationPolicy complexPolicy
                                             = ComplexGenerationPolicy::Cartesian,
                                             uint64_t seed = defaultInitializationSeed)
        {
            const TrigonometricComponent imaginaryComponent
                = realComponent == TrigonometricComponent::Sine ? TrigonometricComponent::Cosine
                                                                : TrigonometricComponent::Sine;
            return bindComponentPairRecipe(type,
                                           trigonometricComponent(realComponent, positiveOnly),
                                           trigonometricComponent(imaginaryComponent, positiveOnly),
                                           complexPolicy,
                                           seed);
        }

        GenerationRecipe hplRecipe(ScalarType type, HplRecipeConfiguration configuration = {})
        {
            GenerationRecipe::Component component = [&] {
                if(type == ScalarType::E8M0)
                    return GenerationRecipe::randomEncodedExponent(
                        {.lowerUnbiasedExponent = -3, .upperUnbiasedExponent = 3});
                if(type == ScalarType::Int8)
                    return GenerationRecipe::uniformInteger(
                        {.lower = configuration.positiveOnly ? 0 : -1, .upper = 1});

                GenerationRecipe::Component uniform = GenerationRecipe::uniformReal(
                    {.lower = hplLowerBound, .upper = hplUpperBound});
                return configuration.positiveOnly || type == ScalarType::E5M3
                           ? uniform.withAbsoluteTransform()
                           : uniform;
            }();

            if(configuration.alternating)
                component = component.withAlternatingSign(
                    {.dimensions = {0, 1}, .negativeWhenOdd = false});
            return bindComponentRecipe(
                type, std::move(component), configuration.complexPolicy, configuration.seed);
        }

        GenerationRecipe lowPrecisionRecipe(ScalarType              type,
                                            ComplexGenerationPolicy complexPolicy
                                            = ComplexGenerationPolicy::RealOnly,
                                            uint64_t seed = defaultInitializationSeed)
        {
            GenerationRecipe::Component component = [&] {
                if(type == ScalarType::E8M0)
                    return GenerationRecipe::randomEncodedExponent(
                        {.lowerUnbiasedExponent = -3, .upperUnbiasedExponent = 3});
                if(type == ScalarType::Int8)
                    return GenerationRecipe::uniformInteger({.lower = -6, .upper = 6});

                GenerationRecipe::Component uniform
                    = GenerationRecipe::uniformReal({.lower = -6.0, .upper = 6.0});
                return type == ScalarType::E5M3 ? uniform.withAbsoluteTransform() : uniform;
            }();
            return bindComponentRecipe(type, std::move(component), complexPolicy, seed);
        }

        GenerationRecipe nanRecipe(ScalarType              type,
                                   ComplexGenerationPolicy complexPolicy
                                   = ComplexGenerationPolicy::RealOnly,
                                   uint64_t seed = defaultInitializationSeed)
        {
            if(!scalarTypeInfo(type).supportsNaN)
                return GenerationRecipe::realOnly(GenerationRecipe::randomRawBits(),
                                                  seed,
                                                  roc::hostnumerics::LastDimensionFastest{});
            return bindComponentRecipe(type, GenerationRecipe::typeNaN(), complexPolicy, seed);
        }

        GenerationRecipe normalRecipe(ScalarType              type,
                                      ComplexGenerationPolicy complexPolicy
                                      = ComplexGenerationPolicy::RealOnly,
                                      uint64_t seed = defaultInitializationSeed)
        {
            return bindComponentRecipe(
                type,
                GenerationRecipe::normal({.mean = 0.0, .standardDeviation = 1.0}),
                complexPolicy,
                seed);
        }

        GenerationRecipe uniformZeroOneRecipe(ScalarType              type,
                                              ComplexGenerationPolicy complexPolicy
                                              = ComplexGenerationPolicy::RealOnly,
                                              uint64_t seed = defaultInitializationSeed)
        {
            const ScalarCategory category           = scalarTypeInfo(type).category;
            const bool           integerDestination = category == ScalarCategory::Boolean
                                            || category == ScalarCategory::SignedInteger
                                            || category == ScalarCategory::UnsignedInteger;
            GenerationRecipe::Component component
                = integerDestination ? GenerationRecipe::uniformInteger({.lower = 0, .upper = 1})
                                     : GenerationRecipe::uniformReal({.lower = 0.0, .upper = 1.0});
            return bindComponentRecipe(type, std::move(component), complexPolicy, seed);
        }

        // First output of the historical 32-bit linear-congruential selector.
        // The second output always selected positive infinity by default.
        inline constexpr uint32_t legacyOneSpecialIndexSelection = 3'554'416'254u;

        void validateInitialization(MatrixRole                     role,
                                    hipblaslt_initialization       initialization,
                                    std::optional<OneSpecialValue> oneSpecialValue,
                                    bool                           positiveOnly)
        {
            switch(role)
            {
            case MatrixRole::A:
            case MatrixRole::B:
            case MatrixRole::C:
                break;
            default:
                throw std::runtime_error("Unsupported hipBLASLt matrix role.");
            }

            if(oneSpecialValue && initialization != hipblaslt_initialization::norm_dist_one_special)
                throw std::runtime_error(
                    "A one-special value requires norm_dist_one_special initialization.");

            if(positiveOnly && initialization != hipblaslt_initialization::hpl
               && initialization != hipblaslt_initialization::trig_float)
                throw std::runtime_error(
                    "Positive-only initialization is only supported for hpl and trig_float.");
        }

        GenerationRecipe sentinelRecipe(GenerationRecipe::Component component, bool complexOutput)
        {
            return complexOutput
                       ? GenerationRecipe::replicated(
                           std::move(component), 0, roc::hostnumerics::LastDimensionFastest{})
                       : GenerationRecipe::realOnly(
                           std::move(component), 0, roc::hostnumerics::LastDimensionFastest{});
        }

        bool supportsExplicitFloatingSentinel(ScalarType type)
        {
            return type == ScalarType::Float16 || type == ScalarType::BFloat16
                   || type == ScalarType::Float32 || type == ScalarType::Float64;
        }

        MxDataGeneration mxDataGeneration(hipblaslt_initialization initialization,
                                          ScalarType               dataType,
                                          uint64_t                 seed,
                                          MatrixRole               role)
        {
            auto recipe = [&](GenerationRecipe::Component component) {
                return GenerationRecipe::realOnly(
                    std::move(component), seed, roc::hostnumerics::Permutation{1, 0});
            };

            switch(initialization)
            {
            case hipblaslt_initialization::hpl:
                return MxDataGeneration::preserveRange(
                    recipe(GenerationRecipe::uniformReal({.lower = -0.5, .upper = 0.5})),
                    {.lower = -0.5, .upper = 0.5});
            case hipblaslt_initialization::trig_float:
                return MxDataGeneration::quantize(
                    recipe(GenerationRecipe::uniformReal(
                               {.lower = 0.0, .upper = 6.28318530717958647692528676655900576})
                               .withCosineTransform()));
            case hipblaslt_initialization::uniform_01:
                return MxDataGeneration::preserveRange(
                    recipe(GenerationRecipe::uniformReal({.lower = 0.0, .upper = 1.0})),
                    {.lower = 0.0, .upper = 1.0});
            case hipblaslt_initialization::zero:
                return MxDataGeneration::quantize(recipe(GenerationRecipe::zero()));
            case hipblaslt_initialization::norm_dist:
                return MxDataGeneration::quantize(recipe(GenerationRecipe::normal(
                    {.mean              = 0.0,
                     .standardDeviation = dataType == ScalarType::Float4E2M1 ? 5.0 : 1.0})));
            case hipblaslt_initialization::rand_int:
            {
                std::pair<int, int> range{1, 10};
                if(dataType == ScalarType::Float4E2M1)
                    range = {-4, 4};
                else if(dataType == ScalarType::Float6E2M3)
                    range = {-7, 7};
                else if(dataType == ScalarType::Float6E3M2)
                    range = {-28, 28};
                return MxDataGeneration::quantize(recipe(GenerationRecipe::uniformInteger(
                    {.lower = range.first, .upper = range.second})));
            }
            case hipblaslt_initialization::uniform_low_precision:
                return MxDataGeneration::preserveRange(
                    recipe(GenerationRecipe::uniformReal({.lower = -6.0, .upper = 6.0})),
                    {.lower = -6.0, .upper = 6.0});
            case hipblaslt_initialization::integer_exact:
                return MxDataGeneration::quantize(recipe(GenerationRecipe::uniformInteger(
                    {.lower = role == MatrixRole::B ? -2 : 0, .upper = 2})));
            default:
                throw std::runtime_error("Unsupported hipBLASLt MX data initialization mode.");
            }
        }

        MxScaleGenerationMode mxScaleGenerationMode(hipblaslt_initialization initialization)
        {
            if(initialization == hipblaslt_initialization::zero)
                return MxScaleGenerationMode::Minimum;
            if(initialization == hipblaslt_initialization::rand_int
               || initialization == hipblaslt_initialization::integer_exact)
                return MxScaleGenerationMode::One;
            return MxScaleGenerationMode::Derived;
        }

        GenerationRecipe matrixGenerationRecipe(const Tensor&            destination,
                                                MatrixRole               role,
                                                hipblaslt_initialization initialization,
                                                uint64_t                 seed,
                                                bool                     forceNaN,
                                                bool                     positiveOnly,
                                                IntegerExactPattern      integerExactPattern)
        {
            const ScalarType type    = destination.type();
            const bool complexOutput = scalarTypeInfo(type).category == ScalarCategory::Complex;
            if(initialization == hipblaslt_initialization::inf_neg_inf
               && type != ScalarType::Float16 && type != ScalarType::BFloat16
               && type != ScalarType::Float32 && type != ScalarType::Float64)
                throw std::invalid_argument("inf_neg_inf requires f16, bf16, f32, or f64 storage");
            if(forceNaN)
            {
                if(!scalarTypeInfo(type).supportsNaN)
                    throw std::runtime_error(
                        "hipBLASLt input type has no supported NaN initialization.");
                return nanRecipe(type, ComplexGenerationPolicy::Replicated, seed);
            }

            switch(initialization)
            {
            case hipblaslt_initialization::rand_int:
            {
                const bool alternating = role == MatrixRole::B && scalarTypeInfo(type).isSigned;
                return randomIntegerRecipe(type, {.alternating = alternating, .seed = seed});
            }
            case hipblaslt_initialization::trig_float:
            {
                const TrigonometricComponent realComponent = role == MatrixRole::B
                                                                 ? TrigonometricComponent::Cosine
                                                                 : TrigonometricComponent::Sine;
                return trigonometricRecipe(
                    type, realComponent, positiveOnly, ComplexGenerationPolicy::Cartesian, seed);
            }
            case hipblaslt_initialization::hpl:
                return hplRecipe(type, {.positiveOnly = positiveOnly, .seed = seed});
            case hipblaslt_initialization::uniform_low_precision:
                return lowPrecisionRecipe(type, ComplexGenerationPolicy::RealOnly, seed);
            case hipblaslt_initialization::special:
            {
                if(role == MatrixRole::A)
                    return GenerationRecipe::realOnly(
                        GenerationRecipe::constant({.value = specialInitializationAValue}),
                        0,
                        roc::hostnumerics::LastDimensionFastest{});
                if(role == MatrixRole::B)
                    return GenerationRecipe::realOnly(
                        GenerationRecipe::constant({.value = specialInitializationBValue}),
                        0,
                        roc::hostnumerics::LastDimensionFastest{});
                return GenerationRecipe::realOnly(
                    GenerationRecipe::uniformInteger({.lower = 1, .upper = 10}),
                    seed,
                    roc::hostnumerics::LastDimensionFastest{});
            }
            case hipblaslt_initialization::zero:
                return GenerationRecipe::realOnly(
                    GenerationRecipe::zero(), 0, roc::hostnumerics::LastDimensionFastest{});
            case hipblaslt_initialization::norm_dist:
                return normalRecipe(type, ComplexGenerationPolicy::RealOnly, seed);
            case hipblaslt_initialization::norm_dist_one_special:
            {
                if(!supportsExplicitFloatingSentinel(type))
                    throw std::runtime_error("hipBLASLt one-special normal initialization "
                                             "requires an ordinary floating type.");
                return normalRecipe(type, ComplexGenerationPolicy::RealOnly, seed);
            }
            case hipblaslt_initialization::uniform_01:
                return uniformZeroOneRecipe(type, ComplexGenerationPolicy::RealOnly, seed);
            case hipblaslt_initialization::integer_exact:
            {
                GenerationRecipe::Component component
                    = integerExactPattern == IntegerExactPattern::Ternary
                          ? GenerationRecipe::uniformInteger({.lower = -1, .upper = 1})
                          : GenerationRecipe::uniformInteger({.lower = 0, .upper = 2});
                if(role == MatrixRole::B && integerExactPattern != IntegerExactPattern::Ternary)
                {
                    component = component.withAlternatingSign(
                        {.dimensions = {0, 1}, .negativeWhenOdd = false});
                }
                return GenerationRecipe::realOnly(
                    std::move(component), seed, roc::hostnumerics::LastDimensionFastest{});
            }
            case hipblaslt_initialization::fp16_accumulator_probe:
            {
                if(type != ScalarType::Float16)
                    throw std::runtime_error(
                        "hipBLASLt FP16 accumulator probe requires Float16 storage.");
                if(role == MatrixRole::A)
                    return GenerationRecipe::realOnly(
                        GenerationRecipe::constant(
                            {.value = maximumFiniteFloat16Value - fp16AccumulatorProbeStep}),
                        0,
                        roc::hostnumerics::LastDimensionFastest{});
                if(role == MatrixRole::B)
                    return GenerationRecipe::realOnly(
                        GenerationRecipe::constant({.value = 2.0})
                            .withAlternatingSign({.dimensions = {0}, .negativeWhenOdd = true}),
                        0,
                        roc::hostnumerics::LastDimensionFastest{});
                return GenerationRecipe::realOnly(
                    GenerationRecipe::zero(), 0, roc::hostnumerics::LastDimensionFastest{});
            }
            case hipblaslt_initialization::inf:
                if(!supportsExplicitFloatingSentinel(type))
                    throw std::runtime_error(
                        "hipBLASLt infinity initialization requires an ordinary floating type.");
                return sentinelRecipe(GenerationRecipe::typeInfinity(), complexOutput);
            case hipblaslt_initialization::neg_zero:
                if(!supportsExplicitFloatingSentinel(type))
                    throw std::runtime_error("hipBLASLt negative-zero initialization requires "
                                             "an ordinary floating type.");
                return sentinelRecipe(GenerationRecipe::typeNegativeZero(), complexOutput);
            case hipblaslt_initialization::neg_inf:
                if(!supportsExplicitFloatingSentinel(type))
                    throw std::runtime_error("hipBLASLt negative-infinity initialization "
                                             "requires an ordinary floating type.");
                return sentinelRecipe(GenerationRecipe::typeNegativeInfinity(), complexOutput);
            case hipblaslt_initialization::inf_neg_inf:
                return sentinelRecipe(role == MatrixRole::B
                                          ? GenerationRecipe::typeNegativeInfinity()
                                          : GenerationRecipe::typeInfinity(),
                                      complexOutput);
            case hipblaslt_initialization::nan:
                if(!supportsExplicitFloatingSentinel(type))
                    throw std::runtime_error(
                        "hipBLASLt NaN initialization requires an ordinary floating type.");
                return nanRecipe(type, ComplexGenerationPolicy::RealOnly, seed);
            case hipblaslt_initialization::maf2_0:
            case hipblaslt_initialization::maf2_0_unit_scale:
            case hipblaslt_initialization::maf1_0:
                throw std::runtime_error(
                    "MAF initialization fills tensors directly and has no generation recipe.");
            }
            throw std::runtime_error("Unsupported hipBLASLt host matrix initialization mode.");
        }

        void initializeSparseK(Tensor destination, uint64_t seed, size_t reductionAxis)
        {
            const Shape& shape = destination.shape();
            if((shape.rank() != 2 && shape.rank() != 3) || reductionAxis > 1)
                throw std::runtime_error(
                    "Sparse-K initialization requires a matrix with an optional batch axis.");

            generate(destination,
                     GenerationRecipe::realOnly(
                         GenerationRecipe::zero(), 0, roc::hostnumerics::LastDimensionFastest{}));
            const size_t kExtent = shape[reductionAxis];
            if(kExtent == 0)
                return;
            // Each row retains one term per approximately sixteenth of K,
            // plus the final term. Vary the position by row to cover all of K.
            constexpr size_t terms   = 16;
            const size_t     spacing = kExtent / terms + (kExtent % terms != 0);
            const size_t     batches = shape.rank() == 3 ? shape[2] : 1;
            const auto       order   = roc::hostnumerics::Permutation::reverse(shape.rank());
            const auto       nonzero = GenerationRecipe::realOnly(
                GenerationRecipe::uniformInteger({.lower = 1, .upper = 2}), seed, order);
            for(size_t batch = 0; batch < batches; ++batch)
                for(size_t row = 0; row < shape[1 - reductionAxis]; ++row)
                {
                    const auto keep = [&](size_t k) {
                        const size_t r = reductionAxis == 0 ? k : row;
                        const size_t c = reductionAxis == 0 ? row : k;
                        generateAt(destination, r + shape[0] * (c + shape[1] * batch), nonzero);
                    };
                    for(size_t start = 0; start < kExtent;)
                    {
                        const size_t offset = (start / spacing + row) % spacing;
                        if(offset < kExtent - start)
                            keep(start + offset);
                        if(kExtent - start <= spacing)
                            break;
                        start += spacing;
                    }
                    keep(kExtent - 1);
                }
        }

        // The accumulator probe for complex FP16 and BF16 A and B, whose components are stored
        // as rows: A = 1 + i, C = 0, and B is real, c for the first half of K and -c for the
        // second. The exact result is 0, but the running sum leaves the FP16 range (complex
        // FP16) or BF16 precision (complex BF16) before it cancels, also when a kernel keeps its
        // accumulator in reduced precision only between chunks of K of up to 128 (K >= 1024).
        void initializeComplexAccumulatorProbe(const Tensor& destination, MatrixRole role)
        {
            if(role == MatrixRole::C)
            {
                generate(destination,
                         GenerationRecipe::realOnly(GenerationRecipe::zero(),
                                                    0,
                                                    roc::hostnumerics::LastDimensionFastest{}));
                return;
            }
            double magnitude = 0.0;
            switch(destination.type())
            {
            case ScalarType::Float16:
                // 32 * 2048 already exceeds the FP16 range.
                magnitude = 2048.0;
                break;
            case ScalarType::BFloat16:
                // Multiples of 1 + 2^-7 need more than the 8 significant bits of BF16.
                magnitude = 1.0078125;
                break;
            default:
                throw std::runtime_error(
                    "The complex accumulator probe requires FP16 or BF16 components.");
            }
            if(role == MatrixRole::A)
            {
                generate(destination,
                         GenerationRecipe::realOnly(GenerationRecipe::constant({.value = 1.0}),
                                                    0,
                                                    roc::hostnumerics::LastDimensionFastest{}));
                return;
            }
            // Row 2k holds the real part of B's row k, and row 2k + 1 its imaginary part.
            const size_t reduction = destination.shape()[0] / 2;
            generate(
                destination,
                [&](std::span<const size_t> indices) {
                    const size_t row = indices[0];
                    if(row % 2 != 0)
                        return 0.0;
                    return row / 2 < reduction / 2 ? magnitude : -magnitude;
                },
                castConversion);
        }

        void injectOneSpecial(Tensor view, std::optional<OneSpecialValue> requestedValue)
        {
            const size_t logicalElements = view.shape().elementCount();
            if(logicalElements == 0)
                return;

            const size_t specialLinearIndex
                = size_t(legacyOneSpecialIndexSelection) % logicalElements;
            const OneSpecialValue specialValue
                = requestedValue.value_or(OneSpecialValue::PositiveInfinity);

            const GenerationRecipe::Component component = [&] {
                switch(specialValue)
                {
                case OneSpecialValue::PositiveInfinity:
                    return GenerationRecipe::typeInfinity();
                case OneSpecialValue::NegativeInfinity:
                    return GenerationRecipe::typeNegativeInfinity();
                case OneSpecialValue::NaN:
                    return GenerationRecipe::typeNaN();
                }
                throw std::runtime_error("Unsupported hipBLASLt one-special value.");
            }();
            const auto order = roc::hostnumerics::Permutation::reverse(view.shape().rank());
            generateAt(
                view,
                specialLinearIndex,
                sentinelRecipe(component,
                               scalarTypeInfo(view.type()).category == ScalarCategory::Complex)
                    .withIndexOrder(order));
        }
    } // namespace

    bool parseIntegerExactPattern(std::string_view name, IntegerExactPattern& pattern)
    {
        if(name.empty() || name == "standard")
            pattern = IntegerExactPattern::Standard;
        else if(name == "ternary")
            pattern = IntegerExactPattern::Ternary;
        else if(name == "sparse_k")
            pattern = IntegerExactPattern::SparseK;
        else
            return false;
        return true;
    }

    MxTensor generateMxData(hipDataType              dataType,
                            hipDataType              scaleType,
                            Shape                    shape,
                            uint64_t                 leadingDimension,
                            size_t                   blockAxis,
                            size_t                   blockSize,
                            hipblaslt_initialization initialization,
                            uint64_t                 seed,
                            MatrixRole               role,
                            size_t                   batchIndex)
    {
        if(shape.rank() != 2)
            throw std::runtime_error("hipBLASLt MX generation requires a rank-two shape.");
        if(leadingDimension > static_cast<uint64_t>(std::numeric_limits<ptrdiff_t>::max()))
            throw std::runtime_error("hipBLASLt MX leading dimension exceeds ptrdiff_t.");
        if(leadingDimension < shape[0])
            throw std::invalid_argument("Invalid MX leading dimension.");
        if(blockAxis == 1 && initialization != hipblaslt_initialization::maf1_0)
        {
            auto canonical = generateMxData(dataType,
                                            scaleType,
                                            {shape[1], shape[0]},
                                            shape[1],
                                            0,
                                            blockSize,
                                            initialization,
                                            seed,
                                            role,
                                            batchIndex);
            return storeMxWithKAlongColumns(canonical, static_cast<ptrdiff_t>(leadingDimension));
        }
        const ScalarType hostDataType = scalarType(dataType);
        const ScalarType hostScaleType
            = scaleType == HIP_R_8F_E4M3 ? ScalarType::E4M3 : scalarType(scaleType);
        if(const auto mode = mafMode(initialization))
        {
            auto generated = MxTensor::allocate(std::move(shape),
                                                hostDataType,
                                                hostScaleType,
                                                static_cast<ptrdiff_t>(leadingDimension),
                                                blockAxis,
                                                blockSize);
            maf::fill(generated, *mode, static_cast<size_t>(role), batchIndex);
            return generated;
        }
        if(initialization == hipblaslt_initialization::integer_exact
           && ((hostDataType != ScalarType::Float8E4M3 && hostDataType != ScalarType::Float8E5M2
                && hostDataType != ScalarType::Float6E2M3 && hostDataType != ScalarType::Float6E3M2)
               || hostScaleType != ScalarType::E8M0
               || (role != MatrixRole::A && role != MatrixRole::B)))
            throw std::runtime_error(
                "hipBLASLt integer_exact MX generation requires FP8 or FP6 A/B and E8M0 scales.");
        MxDataGeneration dataGeneration
            = mxDataGeneration(initialization, hostDataType, seed, role);

        MxGenerationOptions options{
            .dataType         = hostDataType,
            .scaleType        = hostScaleType,
            .leadingDimension = static_cast<ptrdiff_t>(leadingDimension),
            .blockAxis        = blockAxis,
            .blockSize        = blockSize,
            .scale            = mxScaleGenerationMode(initialization),
        };
        auto generated = generateMx(std::move(shape), std::move(dataGeneration), options);
        if(initialization == hipblaslt_initialization::integer_exact)
        {
            const uint64_t scaleSeed = hipblaslt::hostnumerics::initialization::seedForSequence(
                seed, role == MatrixRole::A ? 0x41 : 0x42);
            generate(
                generated.scales,
                GenerationRecipe::realOnly(GenerationRecipe::choice({.values = {1.0, 2.0, 4.0}}),
                                           scaleSeed,
                                           roc::hostnumerics::LastDimensionFastest{}));
        }
        return generated;
    }

    MxScaleStorageLayout mxScaleStorageLayoutForArchName(std::string_view archName)
    {
        const auto processor = archName.substr(0, archName.find(':'));
        if(processor == "gfx950")
            return MxScaleStorageLayout::Tile32x8;
        if(processor == "gfx1250" || processor == "gfx1250-strict")
            return MxScaleStorageLayout::FastDimensionTiles;
        return MxScaleStorageLayout::Natural;
    }

    MxScaleStorageLayout mxScaleStorageLayoutForFormat(hipblaslt_scaling_format scalingFormat,
                                                       std::string_view         archName)
    {
        if(scalingFormat == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT)
            return MxScaleStorageLayout::Tile32x8;
        if(scalingFormat == hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT)
            return MxScaleStorageLayout::Tile128x4;
        if(mxScaleStorageLayoutForArchName(archName) == MxScaleStorageLayout::FastDimensionTiles)
            return MxScaleStorageLayout::FastDimensionTiles;
        return MxScaleStorageLayout::Natural;
    }

    void copyMxScalesForDevice(
        const MxTensor&                                                               generated,
        const std::optional<::roc::hostnumerics::amd_gpu_layout::MxScaleStoragePlan>& kMajorPlan,
        std::span<std::byte>                                                          output)
    {
        const auto& scales = generated.scales;
        const auto  source = scales.rawEncodedBackingStorage();
        if(generated.blockAxis > 1)
            throw std::invalid_argument("hipBLASLt MX block axis must be 0 or 1.");
        if(scalarTypeInfo(scales.type()).storageBits != 8 || source.size() != scales.elementCount()
           || scales.shape().rank() != 2
           || scales.layout() != Layout::contiguousLastDimensionFastest(scales.shape()))
            throw std::invalid_argument("hipBLASLt MX scales require a compact matrix of bytes.");
        if(output.size() != (kMajorPlan ? kMajorPlan->physicalByteCount() : source.size()))
            throw std::invalid_argument("hipBLASLt MX scale output has the wrong size.");
        if(!kMajorPlan)
        {
            std::ranges::copy(source, output.begin());
            return;
        }

        const auto copy = [&](const auto& plan) {
            if(scales.shape() != plan.transform().naturalShape())
                throw std::invalid_argument("hipBLASLt MX scale shape does not match its plan.");
            if(source.size() != output.size())
                std::ranges::fill(output, std::byte{0});
            roc::hostnumerics::copyWithReshapePermutation<std::byte>(
                source, output, plan.transform());
        };
        if(generated.blockAxis == 1)
            copy(kMajorPlan->withTransposedInput());
        else
            copy(*kMajorPlan);
    }

    GenerationRecipe initializationRecipe(ScalarType               type,
                                          hipblaslt_initialization initialization,
                                          uint64_t                 seed,
                                          TrigonometricComponent   trigonometric)
    {
        switch(initialization)
        {
        case hipblaslt_initialization::rand_int:
            return randomIntegerRecipe(type, {.seed = seed});
        case hipblaslt_initialization::trig_float:
            return trigonometricRecipe(
                type, trigonometric, false, ComplexGenerationPolicy::Cartesian, seed);
        case hipblaslt_initialization::hpl:
            return hplRecipe(type, {.seed = seed});
        case hipblaslt_initialization::uniform_low_precision:
            return lowPrecisionRecipe(type, ComplexGenerationPolicy::Cartesian, seed);
        case hipblaslt_initialization::special:
            return GenerationRecipe::realOnly(
                GenerationRecipe::constant({.value = specialInitializationAValue}),
                seed,
                roc::hostnumerics::LastDimensionFastest{});
        case hipblaslt_initialization::zero:
            return GenerationRecipe::realOnly(
                GenerationRecipe::zero(), seed, roc::hostnumerics::LastDimensionFastest{});
        case hipblaslt_initialization::norm_dist:
            return normalRecipe(type, ComplexGenerationPolicy::Cartesian, seed);
        case hipblaslt_initialization::uniform_01:
            return uniformZeroOneRecipe(type, ComplexGenerationPolicy::Cartesian, seed);
        case hipblaslt_initialization::integer_exact:
            return bindComponentRecipe(type,
                                       GenerationRecipe::uniformInteger({.lower = 0, .upper = 2}),
                                       ComplexGenerationPolicy::Cartesian,
                                       seed);
        case hipblaslt_initialization::inf:
            return GenerationRecipe::realOnly(
                GenerationRecipe::typeInfinity(), seed, roc::hostnumerics::LastDimensionFastest{});
        case hipblaslt_initialization::neg_zero:
            return GenerationRecipe::realOnly(GenerationRecipe::typeNegativeZero(),
                                              seed,
                                              roc::hostnumerics::LastDimensionFastest{});
        case hipblaslt_initialization::neg_inf:
            return GenerationRecipe::realOnly(GenerationRecipe::typeNegativeInfinity(),
                                              seed,
                                              roc::hostnumerics::LastDimensionFastest{});
        case hipblaslt_initialization::nan:
            return nanRecipe(type, ComplexGenerationPolicy::RealOnly, seed);
        case hipblaslt_initialization::fp16_accumulator_probe:
        case hipblaslt_initialization::norm_dist_one_special:
        case hipblaslt_initialization::inf_neg_inf:
            throw std::runtime_error(
                "Requested hipBLASLt initialization requires matrix role and layout information.");
        case hipblaslt_initialization::maf2_0:
        case hipblaslt_initialization::maf2_0_unit_scale:
        case hipblaslt_initialization::maf1_0:
            throw std::invalid_argument(std::string(hipblaslt_initialization2string(initialization))
                                        + " is not supported by this client; use hipblaslt-bench");
        }
        throw std::runtime_error("Unsupported hipBLASLt tensor initialization mode.");
    }

    GenerationRecipe groupedGemmInitializationRecipe(ScalarType                      type,
                                                     hipblaslt_initialization        mode,
                                                     initialization::OperandSequence operand,
                                                     uint64_t                        seed)
    {
        if(hipblaslt_initialization_is_gemm_only(mode))
            throw std::runtime_error(
                "The grouped-GEMM benchmark does not support MAF initialization.");
        switch(mode)
        {
        case hipblaslt_initialization::rand_int:
        case hipblaslt_initialization::trig_float:
        case hipblaslt_initialization::hpl:
        case hipblaslt_initialization::uniform_low_precision:
        case hipblaslt_initialization::special:
        case hipblaslt_initialization::zero:
            break;
        default:
            throw std::runtime_error(
                "Grouped GEMM does not support the requested initialization mode.");
        }

        switch(operand)
        {
        case initialization::OperandSequence::MatrixA:
        case initialization::OperandSequence::MatrixB:
        case initialization::OperandSequence::MatrixC:
        case initialization::OperandSequence::Bias:
            break;
        default:
            throw std::runtime_error("Unsupported grouped GEMM initialization operand.");
        }

        if(mode == hipblaslt_initialization::rand_int)
        {
            GenerationRecipe::Component component
                = GenerationRecipe::uniformInteger({.lower = 1, .upper = 10});
            if(operand == initialization::OperandSequence::MatrixB)
                component
                    = component.withAlternatingSign({.dimensions = {0}, .negativeWhenOdd = false});
            return bindComponentRecipe(
                type, std::move(component), ComplexGenerationPolicy::RealOnly, seed);
        }

        if(mode == hipblaslt_initialization::special)
        {
            if(operand == initialization::OperandSequence::MatrixA)
                return GenerationRecipe::realOnly(
                    GenerationRecipe::constant({.value = specialInitializationAValue}),
                    seed,
                    roc::hostnumerics::LastDimensionFastest{});
            if(operand == initialization::OperandSequence::MatrixB)
                return GenerationRecipe::realOnly(
                    GenerationRecipe::constant({.value = specialInitializationBValue}),
                    seed,
                    roc::hostnumerics::LastDimensionFastest{});
            return hplRecipe(type, {.seed = seed});
        }

        return initializationRecipe(type,
                                    mode,
                                    seed,
                                    operand == initialization::OperandSequence::MatrixB
                                        ? TrigonometricComponent::Cosine
                                        : TrigonometricComponent::Sine);
    }

    void initializeMatrix(Tensor                             destination,
                          MatrixRole                         role,
                          hipblaslt_initialization           initialization,
                          uint64_t                           seed,
                          const MatrixInitializationOptions& options)
    {
        const auto& [forceNaN,
                     oneSpecialValue,
                     positiveOnly,
                     integerExact,
                     batchIndex,
                     complexAccumulatorProbe]
            = options;
        validateInitialization(role, initialization, oneSpecialValue, positiveOnly);
        if(integerExact.pattern != IntegerExactPattern::Standard
           && initialization != hipblaslt_initialization::integer_exact)
            throw std::runtime_error(
                "An integer-exact pattern requires integer_exact initialization.");
        if(const auto mode = mafMode(initialization))
        {
            maf::validateType(destination.type());
            if(!forceNaN)
            {
                maf::fill(destination, *mode, static_cast<size_t>(role), batchIndex);
                return;
            }
        }
        if(!forceNaN && integerExact.pattern == IntegerExactPattern::SparseK
           && role == MatrixRole::A)
        {
            initializeSparseK(destination, seed, integerExact.reductionAxis);
            return;
        }
        if(!forceNaN && complexAccumulatorProbe
           && initialization == hipblaslt_initialization::fp16_accumulator_probe)
        {
            initializeComplexAccumulatorProbe(destination, role);
            return;
        }
        const auto order = roc::hostnumerics::Permutation::reverse(destination.shape().rank());
        generate(destination,
                 matrixGenerationRecipe(destination,
                                        role,
                                        initialization,
                                        seed,
                                        forceNaN,
                                        positiveOnly,
                                        integerExact.pattern)
                     .withIndexOrder(order));

        if(initialization == hipblaslt_initialization::norm_dist_one_special)
            injectOneSpecial(destination, oneSpecialValue);
    }
} // namespace hipblaslt::hostnumerics
