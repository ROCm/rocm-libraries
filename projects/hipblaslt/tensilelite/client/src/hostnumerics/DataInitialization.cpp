// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Product-private translation from TensileLite initialization descriptors to
// product-independent HostNumerics generation recipes.

#include "DataInitialization.hpp"
#include <TensileLite/Client/hostnumerics/DataInitializationHelpers.hpp>

#include <TensileLite/Client/hostnumerics/HostNumericsBridge.hpp>
#include <roc/hostnumerics/generation.hpp>
#include <roc/hostnumerics/structured_sparsity.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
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

        GenerationRecipe generationRecipe(rocisa::DataType      dataType,
                                          InitMode              mode,
                                          bool                  problemDependent,
                                          std::uint64_t         seed,
                                          std::uint64_t         sequence,
                                          std::optional<double> freeValue = std::nullopt)
        {
            const uint64_t recipeSeed = seed + sequence;
            auto           realOnly   = [recipeSeed](GenerationRecipe::Component component) {
                return GenerationRecipe::realOnly(
                    std::move(component), recipeSeed, roc::hostnumerics::LastDimensionFastest{});
            };
            auto replicated = [recipeSeed](GenerationRecipe::Component component) {
                return GenerationRecipe::replicated(
                    std::move(component), recipeSeed, roc::hostnumerics::LastDimensionFastest{});
            };
            auto cartesian = [recipeSeed](GenerationRecipe::Component component) {
                GenerationRecipe::Component imaginary = component;
                return GenerationRecipe::cartesian(std::move(component),
                                                   std::move(imaginary),
                                                   recipeSeed,
                                                   roc::hostnumerics::LastDimensionFastest{});
            };

            switch(mode)
            {
            case InitMode::Zero:
                if(dataType == rocisa::DataType::E8)
                    return realOnly(GenerationRecipe::rawConstant({.bits = 0}));
                return realOnly(GenerationRecipe::zero());
            case InitMode::One:
                return realOnly(GenerationRecipe::constant({.value = 1}));
            case InitMode::Two:
                return realOnly(GenerationRecipe::constant({.value = 2}));
            case InitMode::NegOne:
                return realOnly(GenerationRecipe::constant({.value = -1}));
            case InitMode::Max:
                if(dataType == rocisa::DataType::BFloat16)
                {
                    // Tensile's BF16 conversion rounds Float32 max to +Inf.
                    return replicated(GenerationRecipe::typeInfinity());
                }
                if(dataType == rocisa::DataType::BFloat6)
                {
                    // Tensile uses 7.5 for this mode even though E3M2 has a
                    // larger finite range.
                    return replicated(GenerationRecipe::constant({.value = 7.5}));
                }
                return replicated(GenerationRecipe::typeMaximum());
            case InitMode::DenormMin:
                if(dataType == rocisa::DataType::BFloat6)
                {
                    return replicated(GenerationRecipe::constant({.value = 0.125}));
                }
                return replicated(GenerationRecipe::typeDenormalMinimum());
            case InitMode::DenormMax:
                if(dataType == rocisa::DataType::BFloat6)
                {
                    return replicated(GenerationRecipe::constant({.value = 0.875}));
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
                        GenerationRecipe::absoluteUniformInteger({.lower = -3, .upper = 3}));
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
                        GenerationRecipe::absoluteUniformInteger({.lower = -128, .upper = 128}));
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
                return realOnly(GenerationRecipe::constant({.value = *freeValue}));
            case InitMode::SerialIdx:
                return replicated(GenerationRecipe::serialIndex());
            case InitMode::SerialDim0:
                if(!problemDependent)
                    throw std::runtime_error(
                        "Serial-dimension initialization requires a tensor descriptor.");
                if(dataType == rocisa::DataType::Half)
                    return realOnly(GenerationRecipe::rawSerialDimension({.dimension = 0}));
                return replicated(GenerationRecipe::serialDimension({.dimension = 0}));
            case InitMode::SerialDim1:
                if(!problemDependent)
                    throw std::runtime_error(
                        "Serial-dimension initialization requires a tensor descriptor.");
                if(dataType == rocisa::DataType::Half)
                    return realOnly(GenerationRecipe::rawSerialDimension({.dimension = 1}));
                return replicated(GenerationRecipe::serialDimension({.dimension = 1}));
            case InitMode::Identity:
                if(!problemDependent)
                    throw std::runtime_error(
                        "Identity initialization requires a tensor descriptor.");
                return replicated(GenerationRecipe::identity());
            case InitMode::TrigSin:
            case InitMode::TrigIndSin:
                return replicated(GenerationRecipe::sine());
            case InitMode::TrigCos:
            case InitMode::TrigIndCos:
                return replicated(GenerationRecipe::cosine());
            case InitMode::TrigAbsSin:
            case InitMode::TrigIndAbsSin:
                return replicated(GenerationRecipe::absoluteSine());
            case InitMode::TrigAbsCos:
            case InitMode::TrigIndAbsCos:
                return replicated(GenerationRecipe::absoluteCosine());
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

        StructuredSparsityPattern
            sparsePatternLastDimensionFastest(PruneSparseMode mode, size_t sparseAxis, size_t rank)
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
                .indexOrder       = roc::hostnumerics::Permutation::identity(rank),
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
                             GenerationRecipe::realOnly(GenerationRecipe::constant({.value = 0.5}),
                                                        0,
                                                        roc::hostnumerics::LastDimensionFastest{}),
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
                    destination, hostnumerics::detail::mafMode(mode), operand, key.batchIndex);
                return;
            }
            const auto order = roc::hostnumerics::Permutation::reverse(destination.shape().rank());
            const auto recipe
                = generationRecipe(
                      dataType, mode, problemDependent, key.seed, key.semanticStream, freeValue)
                      .withIndexOrder(order);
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
                                recipe);
                        });
                    return;
                }
                break;
            default:
                break;
            }
            roc::hostnumerics::generate(destination, recipe);
        }

        // ComplexHalf and ComplexBFloat16 have no HostNumerics scalar type, so each component
        // is initialized in its own 16-bit view. The real component takes the mode's value.
        // The imaginary component is zero for Zero, One, Two, NegOne and Free; otherwise it
        // is drawn again, independently for random modes.
        void initializeInterleavedComplexWithHostNumerics(rocisa::DataType      componentType,
                                                          InitMode              mode,
                                                          const Layout&         layout,
                                                          std::span<std::byte>  storage,
                                                          bool                  problemDependent,
                                                          DataInitializationKey key,
                                                          std::optional<double> freeValue
                                                          = std::nullopt)
        {
            if(hostnumerics::detail::isMaf(mode) || mode == InitMode::UniformLowPrecision)
                throw std::runtime_error(
                    "Complex FP16 and BF16 initialization does not support this mode.");
            const auto componentLayout = [&](ptrdiff_t component) {
                std::vector<ptrdiff_t> strides;
                strides.reserve(layout.shape().rank());
                for(size_t axis = 0; axis < layout.shape().rank(); ++axis)
                    strides.push_back(2 * layout.stride(axis));
                return Layout(layout.shape(), std::move(strides), 2 * layout.offset() + component);
            };
            // FP16 alone stores serial dimensions as raw bits; complex values hold the index.
            const rocisa::DataType recipeType
                = mode == InitMode::SerialDim0 || mode == InitMode::SerialDim1
                      ? rocisa::DataType::Float
                      : componentType;
            const ScalarType type = toHostNumericsScalarType(componentType);
            initializeStorageWithHostNumerics(type,
                                              recipeType,
                                              mode,
                                              componentLayout(0),
                                              storage,
                                              problemDependent,
                                              key,
                                              freeValue);

            const bool realOnly = mode == InitMode::Zero || mode == InitMode::One
                                  || mode == InitMode::Two || mode == InitMode::NegOne
                                  || mode == InitMode::Free;
            DataInitializationKey imaginaryKey = key;
            imaginaryKey.semanticStream += stableDataInitializationStream("imaginary");
            initializeStorageWithHostNumerics(type,
                                              recipeType,
                                              realOnly ? InitMode::Zero : mode,
                                              componentLayout(1),
                                              storage,
                                              problemDependent,
                                              imaginaryKey,
                                              freeValue);
        }

        size_t interleavedComplexStorageBytes(rocisa::DataType componentType, const Layout& layout)
        {
            return 2
                   * roc::hostnumerics::storageBytesForLayout(
                       toHostNumericsScalarType(componentType), layout);
        }
    } // namespace

    void initializeHostBufferWithHostNumerics(rocisa::DataType      dataType,
                                              InitMode              mode,
                                              void*                 array,
                                              size_t                elements,
                                              DataInitializationKey key)
    {
        if(const auto component = getInterleavedComplexComponentType(dataType))
        {
            const Layout layout = Layout::contiguousLastDimensionFastest(Shape{elements});
            const size_t bytes  = interleavedComplexStorageBytes(*component, layout);
            if(array == nullptr && bytes != 0)
                throw std::runtime_error("Null TensileLite host initialization buffer.");
            initializeInterleavedComplexWithHostNumerics(
                *component, mode, layout, {static_cast<std::byte*>(array), bytes}, false, key);
            return;
        }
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
        if(const auto component = getInterleavedComplexComponentType(dataType))
        {
            const Layout layout = Layout::contiguousLastDimensionFastest(Shape{elements});
            const size_t bytes  = interleavedComplexStorageBytes(*component, layout);
            if(array == nullptr && bytes != 0)
                throw std::runtime_error("Null TensileLite host initialization buffer.");
            initializeInterleavedComplexWithHostNumerics(*component,
                                                         mode,
                                                         layout,
                                                         {static_cast<std::byte*>(array), bytes},
                                                         false,
                                                         key,
                                                         freeValue);
            return;
        }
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
        if(const auto component = getInterleavedComplexComponentType(dataType))
        {
            const Layout layout = hostnumericsLayout(descriptor);
            const size_t bytes  = interleavedComplexStorageBytes(*component, layout);
            if(array == nullptr && bytes != 0)
                throw std::runtime_error("Null TensileLite tensor initialization buffer.");
            initializeInterleavedComplexWithHostNumerics(
                *component, mode, layout, {static_cast<std::byte*>(array), bytes}, true, key);
            return;
        }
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

    void hostnumerics::detail::initializeMxDataIndependently(
        rocisa::DataType                   dataType,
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

    void hostnumerics::detail::initializeKFastTrigonometricMxFp8(
        const roc::hostnumerics::MxTensor&         generated,
        const roc::hostnumerics::GenerationRecipe& recipe)
    {
        using namespace roc::hostnumerics;
        constexpr ScalarConversionOptions conversion{IntegerRounding::TowardZero,
                                                     IntegerOverflow::Identity};
        constexpr int                     scaleBias         = 127;
        constexpr int                     fractionBits      = 3;
        constexpr int                     minNormalExponent = -6;

        const auto& shape = generated.data.shape();
        const auto  samples
            = generate(ScalarType::Float64, Layout::contiguousFirstDimensionFastest(shape), recipe);
        for(size_t column = 0; column < shape[1]; ++column)
        {
            size_t start = 0;
            for(size_t block = 0; start < shape[0]; ++block)
            {
                const size_t end         = start + std::min(generated.blockSize, shape[0] - start);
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
                    = nonzero == 0 ? 0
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
                    const int valueExponent = value == 0.0 ? minNormalExponent : std::ilogb(value);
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
            key.seed + key.semanticStream,
            roc::hostnumerics::LastDimensionFastest{});

        Tensor generated(ScalarType::Float64, Shape{1});
        roc::hostnumerics::generate(generated, uniformRealRecipe);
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
            sparsePatternLastDimensionFastest(mode, dim, prunedTensor.shape().rank()),
            {});
    }
} // namespace TensileLite::Client
