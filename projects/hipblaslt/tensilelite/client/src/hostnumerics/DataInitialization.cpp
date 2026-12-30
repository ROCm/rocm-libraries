// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Product-private translation from TensileLite initialization descriptors to
// product-independent HostNumerics generation recipes.

#include "DataInitialization.hpp"
#include <TensileLite/Client/hostnumerics/DataInitializationHelpers.hpp>

#include <TensileLite/Client/hostnumerics/HostNumericsBridge.hpp>
#include <TensileLite/Client/hostnumerics/MafInitialization.hpp>
#include <TensileLite/Client/hostnumerics/MxOperand.hpp>
#include <roc/hostnumerics/generation.hpp>
#include <roc/hostnumerics/structured_sparsity.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace TensileLite::Client
{
    namespace
    {
        constexpr std::uint64_t dataInitializationFnvLikeOffsetBasis = 1469598103934665603ULL;
        constexpr std::uint64_t dataInitializationFnvLikePrime       = 1099511628211ULL;
        constexpr std::uint64_t sparsePruningSeed                    = 0x5350415253453234ULL;
    }

    std::uint64_t stableDataInitializationStream(std::string_view semanticName)
    {
        std::uint64_t hash = dataInitializationFnvLikeOffsetBasis;
        for(const unsigned char character : semanticName)
        {
            hash ^= character;
            hash *= dataInitializationFnvLikePrime;
        }
        return hash;
    }

    namespace
    {
        using roc::hostnumerics::FixedStructuredSparsitySelection;
        using roc::hostnumerics::GenerationRecipe;
        using roc::hostnumerics::Layout;
        using roc::hostnumerics::RandomStructuredSparsitySelection;
        using roc::hostnumerics::ScalarType;
        using roc::hostnumerics::Shape;
        using roc::hostnumerics::StructuredSparseTensor;
        using roc::hostnumerics::StructuredSparsityPattern;
        using roc::hostnumerics::StructuredSparsitySelection;
        using roc::hostnumerics::StructuredSparsitySliceRange;
        using roc::hostnumerics::Tensor;

        hipblaslt::hostnumerics::maf::Mode mafMode(InitMode mode)
        {
            using hipblaslt::hostnumerics::maf::Mode;
            return mode == InitMode::Maf1_0            ? Mode::Maf1
                   : mode == InitMode::Maf2_0UnitScale ? Mode::Maf2UnitScale
                                                       : Mode::Maf2;
        }

        GenerationRecipe generationRecipe(rocisa::DataType      dataType,
                                          InitMode              mode,
                                          bool                  problemDependent,
                                          std::uint64_t         seed,
                                          std::uint64_t         sequence,
                                          std::optional<double> freeValue = std::nullopt)
        {
            const uint64_t recipeSeed = seed + sequence;
            auto           realOnly   = [recipeSeed](GenerationRecipe::Component component) {
                return GenerationRecipe::realOnly(std::move(component), recipeSeed);
            };
            auto replicated = [recipeSeed](GenerationRecipe::Component component) {
                return GenerationRecipe::replicated(std::move(component), recipeSeed);
            };
            auto cartesian = [recipeSeed](GenerationRecipe::Component component) {
                GenerationRecipe::Component imaginary = component;
                return GenerationRecipe::cartesian(
                    std::move(component), std::move(imaginary), recipeSeed);
            };

            switch(mode)
            {
            case InitMode::Zero:
                if(dataType == rocisa::DataType::E8)
                    return realOnly(GenerationRecipe::rawConstant(0));
                return realOnly(GenerationRecipe::constant(0));
            case InitMode::One:
                return realOnly(GenerationRecipe::constant(1));
            case InitMode::Two:
                return realOnly(GenerationRecipe::constant(2));
            case InitMode::NegOne:
                return realOnly(GenerationRecipe::constant(-1));
            case InitMode::Max:
                if(dataType == rocisa::DataType::BFloat16
                   || dataType == rocisa::DataType::ComplexBFloat16)
                {
                    // Tensile's BF16 conversion rounds Float32 max to +Inf, in each component of
                    // a complex value too.
                    return replicated(GenerationRecipe::typeInfinity());
                }
                if(dataType == rocisa::DataType::BFloat6)
                {
                    // Tensile uses 7.5 for this mode even though E3M2 has a
                    // larger finite range.
                    return replicated(GenerationRecipe::constant(7.5));
                }
                return replicated(GenerationRecipe::typeMaximum());
            case InitMode::DenormMin:
                if(dataType == rocisa::DataType::BFloat6)
                {
                    return replicated(GenerationRecipe::constant(0.125));
                }
                return replicated(GenerationRecipe::typeDenormalMinimum());
            case InitMode::DenormMax:
                if(dataType == rocisa::DataType::BFloat6)
                {
                    return replicated(GenerationRecipe::constant(0.875));
                }
                return replicated(GenerationRecipe::typeDenormalMaximum());
            case InitMode::NaN:
                return replicated(GenerationRecipe::typeNaN());
            case InitMode::Inf:
                if(dataType == rocisa::DataType::Float8 || dataType == rocisa::DataType::Float8_fnuz
                   || dataType == rocisa::DataType::BFloat8_fnuz)
                    return replicated(GenerationRecipe::typeNaN());
                return replicated(GenerationRecipe::typeInfinity());
            case InitMode::BadInput:
                if(dataType == rocisa::DataType::Int8 || dataType == rocisa::DataType::Int32)
                    return replicated(GenerationRecipe::typeMaximum());
                return replicated(GenerationRecipe::typeNaN());
            case InitMode::BadOutput:
                if(dataType == rocisa::DataType::Int8 || dataType == rocisa::DataType::Int32)
                    return replicated(GenerationRecipe::typeLowest());
                if(dataType == rocisa::DataType::Float8 || dataType == rocisa::DataType::Float8_fnuz
                   || dataType == rocisa::DataType::BFloat8_fnuz || dataType == rocisa::DataType::E8
                   || dataType == rocisa::DataType::E5M3)
                    return replicated(GenerationRecipe::typeNaN());
                return replicated(GenerationRecipe::typeInfinity());
            case InitMode::Random:
                if(dataType == rocisa::DataType::E8)
                {
                    return realOnly(GenerationRecipe::randomEncodedExponent(
                        {.lowerUnbiasedExponent = -3, .upperUnbiasedExponent = 3}));
                }
                if(dataType == rocisa::DataType::E5M3)
                {
                    return cartesian(
                        GenerationRecipe::uniformInteger({.lower = -3, .upper = 3}).abs());
                }
                if(dataType == rocisa::DataType::Float4)
                {
                    return realOnly(GenerationRecipe::uniformRawInteger({.lower = 0, .upper = 15}));
                }
                if(dataType == rocisa::DataType::Float)
                    return cartesian(
                        GenerationRecipe::uniformInteger({.lower = -100, .upper = 100}));
                if(dataType == rocisa::DataType::Double)
                    return cartesian(
                        GenerationRecipe::uniformInteger({.lower = -1000, .upper = 1000}));
                return cartesian(GenerationRecipe::uniformInteger({.lower = -3, .upper = 3}));
            case InitMode::RandomNarrow:
                if(dataType == rocisa::DataType::E8 || dataType == rocisa::DataType::E5M3
                   || dataType == rocisa::DataType::Float4)
                    return generationRecipe(
                        dataType, InitMode::Random, problemDependent, seed, sequence, freeValue);
                if(dataType == rocisa::DataType::Int8 || dataType == rocisa::DataType::Int32
                   || dataType == rocisa::DataType::Int64)
                {
                    return cartesian(GenerationRecipe::uniformInteger({.lower = -3, .upper = 3}));
                }
                return cartesian(GenerationRecipe::randomEncodedExponent(
                    {.lowerUnbiasedExponent = dataType == rocisa::DataType::Double ? -189 : -100,
                     .upperUnbiasedExponent = 0,
                     .sourceType
                     = dataType == rocisa::DataType::Float6 || dataType == rocisa::DataType::BFloat6
                           ? std::optional<ScalarType>(ScalarType::Float32)
                           : std::nullopt}));
            case InitMode::RandomNegPosLimited:
                if(dataType == rocisa::DataType::E8)
                {
                    return realOnly(
                        GenerationRecipe::uniformRawInteger({.lower = -128, .upper = 128}));
                }
                if(dataType == rocisa::DataType::E5M3)
                {
                    return cartesian(
                        GenerationRecipe::uniformInteger({.lower = -128, .upper = 128}).abs());
                }
                if(dataType == rocisa::DataType::Int8 || dataType == rocisa::DataType::Int32
                   || dataType == rocisa::DataType::Int64)
                {
                    return cartesian(
                        GenerationRecipe::uniformInteger({.lower = -128, .upper = 128}));
                }
                return cartesian(GenerationRecipe::uniformReal({.lower = -1, .upper = 1}));
            case InitMode::UniformLowPrecision:
                if(dataType == rocisa::DataType::Float4)
                {
                    return realOnly(GenerationRecipe::uniformReal({.lower = -6.0, .upper = 6.0}));
                }
                if(dataType == rocisa::DataType::Float6 || dataType == rocisa::DataType::BFloat6)
                {
                    return cartesian(GenerationRecipe::uniformReal({.lower = -7.5, .upper = 7.5}));
                }
                throw std::runtime_error(
                    "Uniform-low-precision initialization requires Float4, Float6, or BFloat6.");
            case InitMode::Free:
                if(!freeValue)
                    throw std::runtime_error(
                        "Free initialization requires an explicit scalar value.");
                return realOnly(GenerationRecipe::constant(*freeValue));
            case InitMode::SerialIdx:
                return replicated(GenerationRecipe::serialIndex());
            case InitMode::SerialDim0:
                if(!problemDependent)
                    throw std::runtime_error(
                        "Serial-dimension initialization requires a tensor descriptor.");
                if(dataType == rocisa::DataType::Half)
                    return realOnly(GenerationRecipe::rawSerialDimension(0));
                return replicated(GenerationRecipe::serialDimension(0));
            case InitMode::SerialDim1:
                if(!problemDependent)
                    throw std::runtime_error(
                        "Serial-dimension initialization requires a tensor descriptor.");
                if(dataType == rocisa::DataType::Half)
                    return realOnly(GenerationRecipe::rawSerialDimension(1));
                return replicated(GenerationRecipe::serialDimension(1));
            case InitMode::Identity:
                if(!problemDependent)
                    throw std::runtime_error(
                        "Identity initialization requires a tensor descriptor.");
                return replicated(GenerationRecipe::constant(1).onDiagonal(0, 1));
            case InitMode::TrigSin:
            case InitMode::TrigIndSin:
                return replicated(GenerationRecipe::serialIndex().sin());
            case InitMode::TrigCos:
            case InitMode::TrigIndCos:
                return replicated(GenerationRecipe::serialIndex().cos());
            case InitMode::TrigAbsSin:
            case InitMode::TrigIndAbsSin:
                return replicated(GenerationRecipe::serialIndex().sin().abs());
            case InitMode::TrigAbsCos:
            case InitMode::TrigIndAbsCos:
                return replicated(GenerationRecipe::serialIndex().cos().abs());
            default:
                throw std::runtime_error("Unsupported TensileLite initialization mode.");
            }
        }

        Tensor mutableTensorView(ScalarType type, Layout layout, std::span<std::byte> storage)
        {
            std::shared_ptr<void> lifetimeAnchor;
            if(!storage.empty())
                lifetimeAnchor = std::shared_ptr<void>(storage.data(), [](void*) {});
            return Tensor::shareExternalMutableBackingStorage(
                type, std::move(layout), std::move(lifetimeAnchor), storage);
        }

        Layout logicalSparseMetadataLayout(const TensorDescriptor& dense,
                                           const TensorDescriptor& metadata,
                                           size_t                  sparseAxis,
                                           size_t                  metadataAxis)
        {
            if(dense.dimensions() != metadata.dimensions())
                throw std::runtime_error("TensileLite sparse data and metadata ranks differ.");
            if(sparseAxis >= dense.dimensions())
                throw std::runtime_error("TensileLite sparse axis exceeds the data tensor rank.");
            if(metadataAxis >= metadata.dimensions())
                throw std::runtime_error(
                    "TensileLite metadata axis exceeds the metadata tensor rank.");
            if(dense.sizes()[sparseAxis] % 4 != 0)
                throw std::runtime_error(
                    "TensileLite sparse axis extent must be divisible by four.");

            std::vector<size_t> logicalDimensions = dense.sizes();
            logicalDimensions[sparseAxis]         = (dense.sizes()[sparseAxis] / 4 + 1) / 2;
            const Layout           metadataLayout = hostnumericsLayout(metadata);
            std::vector<ptrdiff_t> logicalStrides(dense.dimensions());
            logicalStrides[sparseAxis] = metadataLayout.stride(metadataAxis);
            if(metadata.sizes()[metadataAxis] != logicalDimensions[sparseAxis])
                throw std::runtime_error("TensileLite sparse metadata axis extent mismatch.");

            size_t metadataDimension = 0;
            for(size_t denseDimension = 0; denseDimension < dense.dimensions(); ++denseDimension)
            {
                if(denseDimension == sparseAxis)
                    continue;
                while(metadataDimension == metadataAxis)
                    ++metadataDimension;
                if(metadataDimension >= metadata.dimensions()
                   || metadata.sizes()[metadataDimension] != logicalDimensions[denseDimension])
                    throw std::runtime_error(
                        "TensileLite sparse metadata non-axis extent mismatch.");
                logicalStrides[denseDimension] = metadataLayout.stride(metadataDimension);
                ++metadataDimension;
            }
            return Layout(Shape(std::move(logicalDimensions)), std::move(logicalStrides), 0);
        }

        StructuredSparsityPattern sparsePattern(PruneSparseMode mode, size_t sparseAxis)
        {
            const auto fixed = [](size_t first, size_t second) -> StructuredSparsitySelection {
                return FixedStructuredSparsitySelection{{first, second}};
            };
            const auto selection = [&]() -> StructuredSparsitySelection {
                switch(mode)
                {
                case PruneSparseMode::PruneRandom:
                    return RandomStructuredSparsitySelection{sparsePruningSeed};
                case PruneSparseMode::PruneXX00:
                    return fixed(0, 1);
                case PruneSparseMode::PruneX0X0:
                    return fixed(0, 2);
                case PruneSparseMode::Prune0XX0:
                    return fixed(1, 2);
                case PruneSparseMode::PruneX00X:
                    return fixed(0, 3);
                case PruneSparseMode::Prune0X0X:
                    return fixed(1, 3);
                case PruneSparseMode::Prune00XX:
                    return fixed(2, 3);
                default:
                    throw std::runtime_error("Unsupported TensileLite sparse pruning mode.");
                }
            }();
            return {
                .axis             = sparseAxis,
                .groupSize        = 4,
                .retainedElements = 2,
                .selection        = selection,
            };
        }

        void initializeStorageWithHostNumerics(ScalarType            type,
                                               rocisa::DataType      dataType,
                                               InitMode              mode,
                                               Layout                layout,
                                               std::span<std::byte>  storage,
                                               bool                  problemDependent,
                                               DataInitializationKey key,
                                               std::optional<double> freeValue = std::nullopt)
        {
            Tensor destination = mutableTensorView(type, std::move(layout), storage);
            if(hostnumerics::detail::isMaf(mode))
            {
                if(mode == InitMode::Maf1_0
                   && (key.semanticStream == stableDataInitializationStream("scaleA")
                       || key.semanticStream == stableDataInitializationStream("scaleB")))
                {
                    hipblaslt::hostnumerics::maf::validateType(type);
                    generate(destination,
                             GenerationRecipe::realOnly(GenerationRecipe::constant(0.5), 0),
                             roc::hostnumerics::Permutation::identity(destination.shape().rank()),
                             hipblaslt::hostnumerics::maf::conversion());
                    return;
                }
                const size_t operand
                    = key.semanticStream == 0
                              || key.semanticStream == stableDataInitializationStream("A")
                              || key.semanticStream == stableDataInitializationStream("a")
                          ? 0
                      : key.semanticStream == stableDataInitializationStream("B")
                              || key.semanticStream == stableDataInitializationStream("b")
                          ? 1
                          : 2;
                hipblaslt::hostnumerics::maf::fill(
                    destination, mafMode(mode), operand, key.batchIndex);
                return;
            }
            const auto order = roc::hostnumerics::Permutation::reverse(destination.shape().rank());
            const auto recipe = generationRecipe(
                dataType, mode, problemDependent, key.seed, key.semanticStream, freeValue);
            switch(mode)
            {
            case InitMode::TrigSin:
            case InitMode::TrigCos:
            case InitMode::TrigAbsSin:
            case InitMode::TrigAbsCos:
            case InitMode::TrigIndSin:
            case InitMode::TrigIndCos:
            case InitMode::TrigIndAbsSin:
            case InitMode::TrigIndAbsCos:
                if(std::ranges::find(destination.layout().strides(), 0)
                   != destination.layout().strides().end())
                {
                    // Broadcast trig uses coordinate zero but keeps indices from the original shape.
                    const auto          dimensions = destination.shape().dimensions();
                    std::vector<size_t> extents(dimensions.begin(), dimensions.end());
                    for(size_t axis = 0; axis < extents.size(); ++axis)
                        if(destination.layout().stride(axis) == 0)
                            extents[axis] = std::min(extents[axis], size_t{1});
                    Shape(extents).forEachCoordinate(
                        order, [&](std::span<const size_t> coordinates) {
                            roc::hostnumerics::generateAt(
                                destination,
                                destination.shape().linearIndex(coordinates, order),
                                recipe,
                                order);
                        });
                    return;
                }
                break;
            default:
                break;
            }
            roc::hostnumerics::generate(destination, recipe, order);
        }
    } // namespace

    void initializeHostBufferWithHostNumerics(rocisa::DataType      dataType,
                                              InitMode              mode,
                                              void*                 array,
                                              size_t                elements,
                                              DataInitializationKey key)
    {
        const ScalarType type   = toHostNumericsScalarType(dataType);
        Layout           layout = Layout::contiguousLastDimensionFastest(Shape{elements});
        const size_t     bytes  = roc::hostnumerics::storageBytesForLayout(type, layout);
        if(array == nullptr && bytes != 0)
            throw std::runtime_error("Null TensileLite host initialization buffer.");
        initializeStorageWithHostNumerics(type,
                                          dataType,
                                          mode,
                                          std::move(layout),
                                          {static_cast<std::byte*>(array), bytes},
                                          false,
                                          key);
    }

    void initializeHostBufferWithHostNumerics(rocisa::DataType      dataType,
                                              InitMode              mode,
                                              void*                 array,
                                              size_t                elements,
                                              DataInitializationKey key,
                                              double                freeValue)
    {
        const ScalarType type   = toHostNumericsScalarType(dataType);
        Layout           layout = Layout::contiguousLastDimensionFastest(Shape{elements});
        const size_t     bytes  = roc::hostnumerics::storageBytesForLayout(type, layout);
        if(array == nullptr && bytes != 0)
            throw std::runtime_error("Null TensileLite host initialization buffer.");
        initializeStorageWithHostNumerics(type,
                                          dataType,
                                          mode,
                                          std::move(layout),
                                          {static_cast<std::byte*>(array), bytes},
                                          false,
                                          key,
                                          freeValue);
    }

    void initializeHostBufferWithHostNumerics(rocisa::DataType        dataType,
                                              InitMode                mode,
                                              void*                   array,
                                              TensorDescriptor const& descriptor,
                                              DataInitializationKey   key)
    {
        const ScalarType type   = toHostNumericsScalarType(dataType);
        Layout           layout = hostnumericsLayout(descriptor);
        const size_t     bytes  = roc::hostnumerics::storageBytesForLayout(type, layout);
        if(array == nullptr && bytes != 0)
            throw std::runtime_error("Null TensileLite tensor initialization buffer.");
        initializeStorageWithHostNumerics(type,
                                          dataType,
                                          mode,
                                          std::move(layout),
                                          {static_cast<std::byte*>(array), bytes},
                                          true,
                                          key);
    }

    namespace
    {
        void initializeMxDataIndependently(rocisa::DataType                   dataType,
                                           rocisa::DataType                   scaleType,
                                           InitMode                           dataInitialization,
                                           InitMode                           scaleInitialization,
                                           uint64_t                           seed,
                                           const roc::hostnumerics::MxTensor& generated)
        {
            initializeStorageWithHostNumerics(generated.data.type(),
                                              dataType,
                                              dataInitialization,
                                              generated.data.layout(),
                                              generated.data.rawEncodedBackingStorage(),
                                              true,
                                              {seed, 0});
            // Natural MX scale coordinates reverse the operand's dimension order.
            const auto scales = generated.scales.permute(roc::hostnumerics::Permutation{1, 0});
            initializeStorageWithHostNumerics(scales.type(),
                                              scaleType,
                                              scaleInitialization,
                                              scales.layout(),
                                              scales.rawEncodedBackingStorage(),
                                              true,
                                              {seed, 0});
        }

        void initializeKFastTrigonometricMxFp8(const roc::hostnumerics::MxTensor&         generated,
                                               const roc::hostnumerics::GenerationRecipe& recipe)
        {
            using namespace roc::hostnumerics;
            constexpr ScalarConversionOptions conversion{IntegerRounding::TowardZero,
                                                         IntegerOverflow::Identity};
            constexpr int                     scaleBias         = 127;
            constexpr int                     fractionBits      = 3;
            constexpr int                     minNormalExponent = -6;

            const auto& shape   = generated.data.shape();
            const auto  samples = generate(ScalarType::Float64,
                                          Layout::contiguousFirstDimensionFastest(shape),
                                          recipe,
                                          Permutation{1, 0});
            for(size_t column = 0; column < shape[1]; ++column)
            {
                size_t start = 0;
                for(size_t block = 0; start < shape[0]; ++block)
                {
                    const size_t end = start + std::min(generated.blockSize, shape[0] - start);
                    double       exponentSum = 0.0;
                    size_t       nonzero     = 0;
                    for(size_t row = start; row < end; ++row)
                    {
                        const double value = samples.loadAs<double>({row, column}, conversion);
                        if(value != 0.0)
                        {
                            exponentSum += std::ilogb(value);
                            ++nonzero;
                        }
                    }

                    // The mean of the sample exponents varies between blocks. The peak
                    // of a block of cosine samples is almost always near one.
                    const int scaleExponent
                        = nonzero == 0
                              ? 0
                              : static_cast<int>(std::round(scaleBias + exponentSum / nonzero))
                                    - scaleBias;
                    generated.scales.storeFrom(
                        {column, block}, std::ldexp(1.0, scaleExponent), conversion);
                    for(size_t row = start; row < end; ++row)
                    {
                        const double value = std::ldexp(
                            samples.loadAs<double>({row, column}, conversion), -scaleExponent);
                        // Truncate at the FP8 precision before encoding. Below the normal
                        // range the subnormal step stays fixed at 2^-9.
                        const int valueExponent
                            = value == 0.0 ? minNormalExponent : std::ilogb(value);
                        const int shift = fractionBits - std::max(valueExponent, minNormalExponent);
                        generated.data.storeFrom(
                            {row, column},
                            std::ldexp(std::trunc(std::ldexp(value, shift)), -shift),
                            conversion);
                    }
                    start = end;
                }
            }
        }

        roc::hostnumerics::MxScaleGeneration mxScaleGeneration(InitMode mode)
        {
            using roc::hostnumerics::MxScaleGenerationMode;
            using roc::hostnumerics::Tensor;
            switch(mode)
            {
            case InitMode::Zero:
                return Tensor(0.0);
            case InitMode::Two:
                return Tensor(2.0);
            case InitMode::Max:
                return Tensor(std::numeric_limits<float>::max());
            case InitMode::NaN:
            case InitMode::BadInput:
                return Tensor(std::numeric_limits<float>::quiet_NaN());
            case InitMode::One:
            case InitMode::NegOne:
            case InitMode::DenormMin:
            case InitMode::DenormMax:
            case InitMode::Inf:
            case InitMode::BadOutput:
            case InitMode::Identity:
            case InitMode::SerialIdx:
            case InitMode::SerialDim0:
            case InitMode::SerialDim1:
            case InitMode::Random:
                return Tensor(1.0);
            case InitMode::TrigSin:
            case InitMode::TrigCos:
            case InitMode::TrigAbsSin:
            case InitMode::TrigAbsCos:
            case InitMode::RandomNarrow:
            case InitMode::RandomNegPosLimited:
            case InitMode::TrigIndSin:
            case InitMode::TrigIndCos:
            case InitMode::TrigIndAbsSin:
            case InitMode::TrigIndAbsCos:
            case InitMode::UniformLowPrecision:
                return MxScaleGenerationMode::Derived;
            case InitMode::Maf2_0:
            case InitMode::Maf2_0UnitScale:
            case InitMode::Maf1_0:
            case InitMode::Free:
            case InitMode::Count:
                break;
            }
            throw std::runtime_error("Unsupported TensileLite MX scale initialization.");
        }

        roc::hostnumerics::MxTensor
            generateQuantizedMx(const roc::hostnumerics::Shape&        shape,
                                InitMode                               mode,
                                uint64_t                               seed,
                                roc::hostnumerics::MxGenerationOptions options)
        {
            using namespace roc::hostnumerics;
            const auto        dataType = options.dataType;
            const Permutation order{1, 0};
            auto              quantize = [&](GenerationRecipe::Component component) {
                return generateMx(
                    shape, GenerationRecipe::realOnly(std::move(component), seed), order, options);
            };

            switch(mode)
            {
            case InitMode::Zero:
                return quantize(GenerationRecipe::constant(0));
            case InitMode::One:
                return quantize(GenerationRecipe::constant(1.0));
            case InitMode::Two:
                return quantize(GenerationRecipe::constant(2.0));
            case InitMode::NegOne:
                return quantize(GenerationRecipe::constant(-1.0));
            case InitMode::Max:
                return quantize(GenerationRecipe::typeMaximum());
            case InitMode::DenormMin:
                return quantize(GenerationRecipe::typeDenormalMinimum());
            case InitMode::DenormMax:
                return quantize(GenerationRecipe::typeDenormalMaximum());
            case InitMode::NaN:
            case InitMode::BadInput:
                return quantize(
                    GenerationRecipe::constant(std::numeric_limits<double>::quiet_NaN()));
            case InitMode::Inf:
            case InitMode::BadOutput:
                return quantize(GenerationRecipe::typeInfinity());
            case InitMode::Identity:
                return quantize(GenerationRecipe::constant(1).onDiagonal(0, 1));
            case InitMode::SerialIdx:
            case InitMode::SerialDim0:
            case InitMode::SerialDim1:
                return quantize(GenerationRecipe::affineIndexRemainder(
                    {.dimensionCoefficients = {static_cast<int64_t>(shape[1] % 256U), 1},
                     .positiveDivisor       = 256}));
            case InitMode::TrigSin:
            case InitMode::TrigCos:
            case InitMode::TrigAbsSin:
            case InitMode::TrigAbsCos:
            case InitMode::TrigIndSin:
            case InitMode::TrigIndCos:
            case InitMode::TrigIndAbsSin:
            case InitMode::TrigIndAbsCos:
            {
                const auto source
                    = GenerationRecipe::uniformReal(
                          {.lower = 0.0, .upper = 6.28318530717958647692528676655900576})
                          .cos();
                if(dataType == ScalarType::Float8E4M3 && options.scaleType == ScalarType::E8M0Zero
                   && options.usesDerivedScales())
                {
                    auto generated = MxTensor::allocate(shape,
                                                        dataType,
                                                        options.scaleType,
                                                        options.leadingDimension,
                                                        options.blockAxis,
                                                        options.blockSize);
                    initializeKFastTrigonometricMxFp8(generated,
                                                      GenerationRecipe::realOnly(source, seed));
                    return generated;
                }
                return quantize(source);
            }
            case InitMode::Random:
            {
                std::pair<int, int> range{1, 10};
                if(dataType == ScalarType::Float4E2M1)
                    range = {-4, 4};
                else if(dataType == ScalarType::Float6E2M3)
                    range = {-7, 7};
                else if(dataType == ScalarType::Float6E3M2)
                    range = {-28, 28};
                return quantize(GenerationRecipe::uniformInteger(
                    {.lower = range.first, .upper = range.second}));
            }
            case InitMode::RandomNarrow:
            case InitMode::RandomNegPosLimited:
            case InitMode::UniformLowPrecision:
            {
                const double bound            = mode == InitMode::UniformLowPrecision ? 6.0 : 1.0;
                options.representedValueRange = MxRepresentedValueRange{-bound, bound};
                return quantize(GenerationRecipe::uniformReal({-bound, bound}));
            }
            case InitMode::Maf2_0:
            case InitMode::Maf2_0UnitScale:
            case InitMode::Maf1_0:
            case InitMode::Free:
            case InitMode::Count:
                break;
            }
            throw std::runtime_error("Unsupported TensileLite MX data initialization.");
        }
    } // namespace

    namespace hostnumerics::detail
    {
        roc::hostnumerics::MxTensor generateMxData(rocisa::DataType         dataType,
                                                   rocisa::DataType         scaleType,
                                                   roc::hostnumerics::Shape shape,
                                                   size_t                   leadingDimension,
                                                   size_t                   blockAxis,
                                                   size_t                   blockSize,
                                                   InitMode                 dataInitialization,
                                                   InitMode                 scaleInitialization,
                                                   uint64_t                 seed,
                                                   bool                     independentData,
                                                   size_t                   operand,
                                                   size_t                   batchIndex)
        {
            using roc::hostnumerics::ScalarType;
            const ScalarType hostDataType = toHostNumericsScalarType(dataType);
            if(leadingDimension > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()))
                throw std::runtime_error("TensileLite MX leading dimension exceeds ptrdiff_t.");
            if(shape.rank() != 2 || leadingDimension < shape[0])
                throw std::runtime_error(
                    "Invalid TensileLite MX matrix shape or leading dimension.");
            if(blockAxis == 1 && !independentData && dataInitialization != InitMode::Maf1_0)
            {
                auto canonical = generateMxData(dataType,
                                                scaleType,
                                                {shape[1], shape[0]},
                                                shape[1],
                                                0,
                                                blockSize,
                                                dataInitialization,
                                                scaleInitialization,
                                                seed,
                                                false,
                                                operand,
                                                batchIndex);
                return hipblaslt::hostnumerics::storeMxWithKAlongColumns(
                    canonical, static_cast<ptrdiff_t>(leadingDimension));
            }
            const bool maf = isMaf(dataInitialization);
            const auto hostScaleType
                = maf && (scaleType == rocisa::DataType::None || scaleType == rocisa::DataType::E8)
                      ? ScalarType::E8M0
                      : toHostNumericsMxScaleType(scaleType);
            if(independentData)
            {
                // The client initializes each buffer separately. A valid scale descriptor
                // can use a type outside the coordinated MX generator's format pairs.
                using namespace roc::hostnumerics;
                if(blockAxis > 1 || blockSize == 0)
                    throw std::invalid_argument("Invalid TensileLite MX block axis or size.");
                const size_t blocks
                    = shape[blockAxis] / blockSize + (shape[blockAxis] % blockSize != 0);
                const Shape scaleShape
                    = blockAxis == 0 ? Shape{shape[1], blocks} : Shape{blocks, shape[0]};
                MxTensor generated{
                    Tensor(hostDataType,
                           Layout(shape, {1, static_cast<ptrdiff_t>(leadingDimension)}, 0)),
                    Tensor(hostScaleType, scaleShape),
                    blockAxis,
                    blockSize};
                initializeMxDataIndependently(
                    dataType, scaleType, dataInitialization, scaleInitialization, seed, generated);
                return generated;
            }
            if(maf)
            {
                auto generated = roc::hostnumerics::MxTensor::allocate(
                    std::move(shape),
                    hostDataType,
                    hostScaleType,
                    static_cast<ptrdiff_t>(leadingDimension),
                    blockAxis,
                    blockSize);
                hipblaslt::hostnumerics::maf::fill(
                    generated, mafMode(dataInitialization), operand, batchIndex);
                return generated;
            }
            return generateQuantizedMx(
                shape,
                dataInitialization,
                seed,
                {.dataType         = hostDataType,
                 .scaleType        = hostScaleType,
                 .leadingDimension = static_cast<ptrdiff_t>(leadingDimension),
                 .blockAxis        = blockAxis,
                 .blockSize        = blockSize,
                 .scale            = mxScaleGeneration(scaleInitialization)});
        }

        roc::hostnumerics::Tensor
            tileMxScalesAlongFreeDimension(const roc::hostnumerics::Tensor& scales,
                                           size_t                           freeAxis,
                                           size_t                           freeBlock,
                                           InitMode                         dataInit)
        {
            const auto& shape = scales.shape();
            if(shape.rank() != 2 || freeAxis > 1 || freeBlock == 0)
                throw std::invalid_argument(
                    "MX scale tiling requires a rank-two tensor, a valid free axis and a "
                    "nonzero tile extent.");
            const size_t free  = shape[freeAxis];
            const size_t tiles = free / freeBlock + static_cast<size_t>(free % freeBlock != 0);
            const Shape  tiledShape
                = freeAxis == 0 ? Shape{tiles, shape[1]} : Shape{shape[0], tiles};
            Tensor tiled(scales.type(), tiledShape);
            if(tiled.elementCount() == 0)
                return tiled;

            const Layout& layout = scales.layout();
            if(isMaf(dataInit) || !isUnsignedExponentScale(scales.type()) || freeBlock == 1
               || layout.stride(freeAxis) == 0)
            {
                // The first element of each tile is a strided view of the input.
                std::vector<ptrdiff_t> strides{layout.stride(0), layout.stride(1)};
                if(tiles > 1)
                    strides[freeAxis] *= static_cast<ptrdiff_t>(freeBlock);
                tiled.copyLogicalElementsFrom(scales.shareStorageWithLayout(
                    Layout(tiledShape, std::move(strides), layout.offset())));
                return tiled;
            }

            // E8M0 codes increase with the exponent, with NaN (0xff) last.
            const auto input  = scales.rawEncodedBackingStorage();
            const auto output = tiled.rawEncodedBackingStorage();
            const auto stride = layout.stride(freeAxis);
            for(size_t row = 0; row < tiledShape[0]; ++row)
                for(size_t column = 0; column < tiledShape[1]; ++column)
                {
                    std::array<size_t, 2> start{row, column};
                    start[freeAxis] *= freeBlock;
                    const size_t count   = std::min(freeBlock, free - start[freeAxis]);
                    const auto*  first   = input.data() + *layout.elementOffset(start);
                    auto         maximum = *first;
                    for(size_t i = 1; i < count; ++i)
                        maximum = std::max(maximum, first[static_cast<ptrdiff_t>(i) * stride]);
                    output[row * tiledShape[1] + column] = maximum;
                }
            return tiled;
        }

        // Uniform exponents can hide a kernel reading the wrong scale row. Offset each
        // finite, nonzero code by up to two powers of two for both kernel and reference.
        roc::hostnumerics::Tensor varyMxScaleTiles(const roc::hostnumerics::Tensor& scales,
                                                   size_t                           freeAxis)
        {
            const auto& shape = scales.shape();
            if(shape.rank() != 2 || freeAxis > 1 || !isUnsignedExponentScale(scales.type()))
                throw std::invalid_argument(
                    "MX scale variation requires rank-two E8M0 scales and a valid free axis.");
            Tensor varied(scales.type(), shape);
            varied.copyLogicalElementsFrom(scales);
            const auto bytes = varied.rawEncodedBackingStorage();
            for(size_t row = 0; row < shape[0]; ++row)
                for(size_t column = 0; column < shape[1]; ++column)
                {
                    auto&     byte  = bytes[row * shape[1] + column];
                    const int value = std::to_integer<int>(byte);
                    if(value == 0x00 || value == 0xFF)
                        continue;
                    const size_t tile  = freeAxis == 0 ? row : column;
                    const size_t block = freeAxis == 0 ? column : row;
                    const int    delta = static_cast<int>((tile + 2 * block) % 5) - 2;
                    byte               = static_cast<std::byte>(std::clamp(value + delta, 1, 254));
                }
            return varied;
        }
    } // namespace hostnumerics::detail

    double hostnumericsDoubleValue(InitMode mode, DataInitializationKey key, double freeValue)
    {
        double value = 0;
        initializeHostBufferWithHostNumerics(
            rocisa::DataType::Double, mode, &value, 1, key, freeValue);
        return value;
    }

    double hostnumericsUniformDouble(double lower, double upper, DataInitializationKey key)
    {
        if(lower > upper)
            throw std::runtime_error("TensileLite uniform lower bound exceeds upper bound.");

        const auto uniformRealRecipe = roc::hostnumerics::GenerationRecipe::realOnly(
            roc::hostnumerics::GenerationRecipe::uniformReal({.lower = lower, .upper = upper}),
            key.seed + key.semanticStream);

        Tensor generated(ScalarType::Float64, Shape{1});
        roc::hostnumerics::generate(
            generated, uniformRealRecipe, roc::hostnumerics::Permutation::identity(1));
        // Reading Float64 as double is exact, so the integer policies are unused.
        return generated.loadAs<double>({0},
                                        {roc::hostnumerics::IntegerRounding::TowardZero,
                                         roc::hostnumerics::IntegerOverflow::Identity});
    }

    void initCPUSparseInput(PruneSparseMode         mode,
                            void*                   dstPruned,
                            void*                   dstCompressed,
                            void*                   dstMeta,
                            TensorDescriptor const& tensor,
                            TensorDescriptor const& tensorC,
                            TensorDescriptor const& tensorMeta,
                            size_t                  dim,
                            bool                    metadataLayout)
    {
        const ScalarType scalarType = toHostNumericsScalarType(tensor.dataType());
        if(tensorC.dataType() != tensor.dataType())
            throw std::runtime_error("TensileLite sparse data and compressed tensor types differ.");
        if(tensorMeta.dataType() != rocisa::DataType::Int8)
            throw std::runtime_error("TensileLite sparse metadata must use byte storage.");
        const Layout denseLayout          = hostnumericsLayout(tensor);
        const Layout compressedLayout     = hostnumericsLayout(tensorC);
        const Layout metadataTensorLayout = logicalSparseMetadataLayout(
            tensor, tensorMeta, dim, static_cast<size_t>(metadataLayout));
        if(tensor.totalLogicalElements() == 0)
            return;
        if(dstPruned == nullptr && tensor.totalAllocatedBytes() != 0)
            throw std::runtime_error("Null TensileLite sparse input buffer.");
        if(dstCompressed == nullptr && tensorC.totalAllocatedBytes() != 0)
            throw std::runtime_error("Null TensileLite compressed sparse buffer.");
        if(dstMeta == nullptr && tensorMeta.totalAllocatedBytes() != 0)
            throw std::runtime_error("Null TensileLite sparse metadata buffer.");

        std::span<std::byte> prunedStorage(static_cast<std::byte*>(dstPruned),
                                           tensor.totalAllocatedBytes());
        std::span<std::byte> compressedStorage(static_cast<std::byte*>(dstCompressed),
                                               tensorC.totalAllocatedBytes());
        std::span<std::byte> metadataStorage(static_cast<std::byte*>(dstMeta),
                                             tensorMeta.totalAllocatedBytes());
        Tensor prunedTensor = mutableTensorView(scalarType, denseLayout, prunedStorage);
        Tensor compressedTensor
            = mutableTensorView(scalarType, compressedLayout, compressedStorage);
        Tensor metadataTensor
            = mutableTensorView(ScalarType::UInt8, metadataTensorLayout, metadataStorage);
        if(tensorC.totalAllocatedElements() > tensorC.totalLogicalElements())
            std::ranges::fill(compressedTensor.rawEncodedBackingStorage(), std::byte{0});
        if(tensorMeta.totalAllocatedElements() > tensorMeta.totalLogicalElements())
            std::ranges::fill(metadataTensor.rawEncodedBackingStorage(), std::byte{0});
        roc::hostnumerics::applyStructuredSparsityInto(
            prunedTensor,
            StructuredSparseTensor{.pruned            = prunedTensor,
                                   .compressed        = compressedTensor,
                                   .twoOfFourMetadata = metadataTensor},
            sparsePattern(mode, dim),
            roc::hostnumerics::Permutation::identity(prunedTensor.shape().rank()),
            {});
    }
} // namespace TensileLite::Client
