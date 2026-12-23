// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <roc/hostnumerics/index_range.hpp>
#include <roc/hostnumerics/layout.hpp>
#include <roc/hostnumerics/permutation.hpp>
#include <roc/hostnumerics/scalar_storage.hpp>
#include <roc/hostnumerics/shape.hpp>
#include <roc/hostnumerics/storage_size.hpp>

namespace roc::hostnumerics {
namespace detail {
// Conversion policies of operations whose results are rounded to an output type:
// elementwise arithmetic, matrix operand materialization and recipe generation
// without explicit options. They truncate and wrap as a native C++ conversion
// does, except that Int4 and UInt4 saturate.
// Floating results use the defaults. Native numbers supplied as operands round
// directly to the operand type. Element access and explicit conversions take
// ScalarConversionOptions from the caller.
inline constexpr ScalarConversionOptions operationLoadOptions() {
    return {IntegerRounding::TowardZero,     IntegerOverflow::ModuloWrap,
            FloatingRounding::NearestEven,   FloatingSourcePrecision::Float32,
            FloatingOverflow::FormatDefault, E8M0Underflow::Nearest};
}

inline constexpr ScalarConversionOptions operationStoreOptions(ScalarType destination) {
    const IntegerOverflow overflow =
        destination == ScalarType::Int4 || destination == ScalarType::UInt4
            ? IntegerOverflow::Saturate
            : IntegerOverflow::ModuloWrap;
    return {IntegerRounding::TowardZero,     overflow,
            FloatingRounding::NearestEven,   FloatingSourcePrecision::Float32,
            FloatingOverflow::FormatDefault, E8M0Underflow::Nearest};
}

// encodeScalar requires a value that is not negative for the unsigned E4M3, E5M3 and E8M0
// formats. Tensor operations and generation throw std::runtime_error for such a value instead.
template <NativeScalar Source>
void requireEncodableValue(ScalarType type, const Source& value) {
    if (type != ScalarType::E4M3 && type != ScalarType::E5M3 && type != ScalarType::E8M0) return;
    double real;
    if constexpr (isComplexScalar<Source>)
        real = static_cast<double>(value.real());
    else
        real = static_cast<double>(value);
    if (real < 0) throw std::runtime_error("Unsigned scale formats cannot encode negative values.");
}

template <typename Tag, NativeScalar Source>
ScalarCode<Tag> encodeCheckedScalarCode(Source value, const ScalarConversionOptions& options) {
    if constexpr (Tag::type == ScalarType::E4M3 || Tag::type == ScalarType::E5M3 ||
                  Tag::type == ScalarType::E8M0)
        requireEncodableValue(Tag::type, value);
    return encodeScalarCode<Tag>(value, options);
}

inline void requireFloat32Range(double value) {
    if (std::isfinite(value) && std::abs(value) > std::numeric_limits<float>::max())
        throw std::runtime_error("Finite value exceeds the Float32 range.");
}

template <typename Tag, NativeScalar Source>
ScalarCode<Tag> encodeTensorScalarCode(Source value, const ScalarConversionOptions& options) {
    constexpr ScalarCategory category = scalarTypeInfo(Tag::type).category;
    if constexpr (isComplexScalar<Source> && category != ScalarCategory::Complex) {
        if (value.imag() != 0)
            throw std::runtime_error(
                "Conversion to a non-complex type requires a zero imaginary part.");
        return encodeTensorScalarCode<Tag>(value.real(), options);
    } else if constexpr (category == ScalarCategory::SignedInteger ||
                         category == ScalarCategory::UnsignedInteger) {
        return static_cast<ScalarCode<Tag>>(convertToIntegerBits<true>(
            value, Tag::storageBits, category == ScalarCategory::SignedInteger,
            options.integerRounding, options.integerOverflow));
    } else {
        if constexpr (Tag::type == ScalarType::Float32 && std::is_same_v<Source, double>)
            requireFloat32Range(value);
        if constexpr (Tag::type == ScalarType::ComplexFloat32 &&
                      std::is_same_v<Source, std::complex<double>>) {
            requireFloat32Range(value.real());
            requireFloat32Range(value.imag());
        }
        if constexpr (Tag::type == ScalarType::E4M3 || Tag::type == ScalarType::E5M3 ||
                      Tag::type == ScalarType::E8M0) {
            if (value < Source{0})
                throw std::runtime_error("Unsigned scale formats cannot encode negative values.");
        }
        return encodeScalarCode<Tag>(value, options);
    }
}
}  // namespace detail

// Runtime tensor handle consisting of a ScalarType, Layout, and owner-anchored
// storage. Copying or moving a handle shares the same view. deepCopy() duplicates
// the complete backing storage. shareStorageWithLayout() applies another layout to
// the same bytes, with its offset measured from the start of the backing storage. Const
// Tensor handles retain shallow mutability, so writes are visible through every
// shared handle.
//
// Copy factories allocate owned storage. shareExternalMutableBackingStorage()
// retains a caller-supplied lifetime anchor and performs no copy.
class Tensor {
   public:
    Tensor(const Tensor&) noexcept = default;
    Tensor& operator=(const Tensor&) noexcept = default;

    // A rank-zero tensor whose ScalarType is the native mapping of Source.
    template <NativeScalar Source>
    explicit Tensor(Source value)
        : Tensor(copyNativeValues(Shape{}, std::span<const Source>(&value, 1))) {}

    // Allocates storage with every bit zero. The shape form uses
    // Layout::contiguousLastDimensionFastest.
    Tensor(ScalarType type, Shape shape);

    Tensor(ScalarType type, Layout layout);

    // Allocates byte-addressable storage without initializing it. Every byte
    // that can be observed must be written before it is read or copied.
    static Tensor allocateUninitialized(ScalarType type, Layout layout);

    static Tensor allocateUninitialized(ScalarType type, Shape shape);

    template <NativeScalar Source>
    static Tensor scalar(ScalarType type, Source value, const ScalarConversionOptions& options) {
        Tensor result(type, Shape{});
        result.storeFrom({}, value, options);
        return result;
    }

    // Copies the complete encoded backing storage. The span may include
    // product-required padding beyond the elements addressed by layout.
    static Tensor copyEncodedBackingStorage(ScalarType type, Layout layout,
                                            std::span<const std::byte> storage);

    // Takes ownership of complete encoded backing storage, including any
    // product-required padding beyond the elements addressed by layout.
    static Tensor takeOwnershipOfEncodedBackingStorage(ScalarType type, Layout layout,
                                                       std::vector<std::byte> storage);

    // Shares an external mutable byte range without copying it. lifetimeAnchor
    // must keep that range valid until every Tensor sharing it is destroyed.
    // The span supplies the data address, so the anchor's stored pointer may be null.
    static Tensor shareExternalMutableBackingStorage(ScalarType type, Layout layout,
                                                     std::shared_ptr<void> lifetimeAnchor,
                                                     std::span<std::byte> storage);

    // Converts values in last-dimension-fastest order, with the same value
    // requirements as copyConvertedTo().
    template <NativeScalar Source>
    static Tensor copyValuesWithConversion(ScalarType type, Shape shape,
                                           std::span<const Source> values,
                                           const ScalarConversionOptions& options) {
        if (values.size() != shape.elementCount())
            throw std::runtime_error("Tensor value count does not match shape.");
        Tensor result(type, std::move(shape));
        const auto storage = result.rawEncodedBackingStorage();
        visitScalarType(type, [&]<typename Tag>() {
            uint64_t bitOffset = 0;
            for (Source value : values) {
                detail::writeScalarCode<Tag>(storage, bitOffset,
                                             detail::encodeTensorScalarCode<Tag>(value, options));
                bitOffset += Tag::storageBits;
            }
        });
        return result;
    }

    // Copies exactly one native value per logical element in last-dimension-fastest order.
    template <NativeScalar Source>
    static Tensor copyNativeValues(Shape shape, std::span<const Source> values) {
        if (values.size() != shape.elementCount())
            throw std::runtime_error("Tensor value count does not match shape.");
        return copyNativeStorage(Layout::contiguousLastDimensionFastest(shape), values);
    }

    // Copies the entire native backing array, including gaps and trailing padding.
    template <NativeScalar Source>
    static Tensor copyNativeStorage(Layout layout, std::span<const Source> values) {
        constexpr ScalarType type = nativeScalarType<Source>;
        static_assert(scalarTypeInfo(type).storageBits == sizeof(Source) * 8,
                      "Native Tensor storage requires one scalar per C++ object.");
        return copyEncodedBackingStorage(type, std::move(layout), std::as_bytes(values));
    }

    template <NativeScalar Source>
    static Tensor copyNativeStorage(Layout layout, std::span<Source> values) {
        return copyNativeStorage(std::move(layout), std::span<const Source>(values));
    }

    template <NativeScalar Source>
    static Tensor copyNativeStorage(std::span<const Source> values) {
        return copyNativeStorage(Layout::contiguousLastDimensionFastest(Shape{values.size()}),
                                 values);
    }

    template <NativeScalar Source>
    static Tensor copyNativeStorage(std::span<Source> values) {
        return copyNativeStorage(std::span<const Source>(values));
    }

    ScalarType type() const noexcept {
        return m_view->type;
    }

    const Shape& shape() const noexcept {
        return layout().shape();
    }

    const Layout& layout() const noexcept {
        return m_view->layout;
    }

    size_t elementCount() const noexcept {
        return shape().elementCount();
    }

    // Element reads use the caller's options and decodeScalar's value requirements.
    template <NativeScalar Target>
    Target item(const ScalarConversionOptions& options) const {
        if (shape().rank() != 0)
            throw std::runtime_error("Tensor item requires a rank-zero tensor.");
        return loadAs<Target>({}, options);
    }

    // Borrows the entire allocation, including gaps and padding. Keep a handle
    // to this storage alive while using the span.
    std::span<std::byte> rawEncodedBackingStorage() const noexcept {
        return m_view->bytes;
    }

    template <NativeScalar Target>
    Target loadAs(std::span<const size_t> indices, const ScalarConversionOptions& options) const {
        return decodeScalar<Target>(type(), rawEncodedBackingStorage(),
                                    static_cast<size_t>(checkedElementOffset(indices)), options);
    }

    template <NativeScalar Target>
    Target loadAs(std::initializer_list<size_t> indices,
                  const ScalarConversionOptions& options) const {
        return loadAs<Target>(std::span<const size_t>(indices.begin(), indices.size()), options);
    }

    // Element writes enforce the destination value requirements of copyConvertedTo().
    template <NativeScalar Source>
    void storeFrom(std::span<const size_t> indices, Source value,
                   const ScalarConversionOptions& options) const {
        const size_t offset = static_cast<size_t>(checkedElementOffset(indices));
        visitScalarType(type(), [&]<typename Tag>() {
            detail::writeScalarCode<Tag>(rawEncodedBackingStorage(),
                                         static_cast<uint64_t>(offset) * Tag::storageBits,
                                         detail::encodeTensorScalarCode<Tag>(value, options));
        });
    }

    template <NativeScalar Source>
    void storeFrom(std::initializer_list<size_t> indices, Source value,
                   const ScalarConversionOptions& options) const {
        storeFrom(std::span<const size_t>(indices.begin(), indices.size()), std::move(value),
                  options);
    }

    Tensor shareStorageWithLayout(Layout layout) const;

    Tensor deepCopy() const;

    // Copies only logical tensor elements into their encoded destination
    // locations. Bytes and bits used only for layout gaps remain unchanged.
    void copyLogicalElementsToEncodedStorage(std::span<std::byte> destination) const;

    void copySelectedElementsToEncodedStorage(std::span<std::byte> destination,
                                              const IndexRange& range,
                                              const Permutation& order) const;
    void copySelectedElementsToEncodedStorage(std::span<std::byte> destination,
                                              const std::set<size_t>& indices,
                                              const Permutation& order) const;

    // Copies the selected logical elements into a contiguous rank-one Tensor
    // in selection order. Encoded bits are preserved exactly.
    Tensor copySelectedElements(std::span<const size_t> linearIndices,
                                const Permutation& indexOrder) const;

    // Matching layouts map repeated destination offsets to the same source value.
    // A different destination layout must have provably distinct element offsets.
    void copyLogicalElementsFrom(const Tensor& source) const;

    // Returns a contiguous last-dimension-fastest view with the same storage, element offset
    // and element count. In that order, consecutive source elements must occupy increasing
    // adjacent offsets. Singleton axes can have any stride, as can all axes of an empty view.
    // The destination strides follow Layout::contiguousLastDimensionFastest.
    Tensor reshapeSharingStorage(Shape shape) const;

    // Inserts a singleton dimension without copying storage.
    Tensor expandDims(size_t axis) const;

    // Fixes one coordinate and removes its axis without copying storage.
    // For example, selecting index 2 on axis 1 of [4, 3, 5] gives a [4, 5]
    // view of x[:, 2, :]. Empty views retain the original offset.
    Tensor select(size_t axis, size_t index) const;

    // Returns a view with source axis destinationToSource[d] at axis d.
    // For example, {1, 0} transposes a matrix without moving its values.
    Tensor permute(const Permutation& destinationToSource) const;

    // Follows NumPy's trailing-axis broadcasting rules. Expanded axes have
    // stride zero. The view is writable, so a write changes every coordinate
    // that addresses the same element.
    Tensor broadcastTo(Shape shape) const;

    // Pads each axis at the high end with zero bits. For E8M0 the zero code
    // represents 2^-127. Existing logical elements retain their encodings.
    Tensor copyWithZeroPadding(Shape shape) const;

    // Materializes permute(destinationToSource) in last-dimension-fastest order.
    Tensor copyWithPermutedDimensions(const Permutation& destinationToSource) const;

    // Converts logical values according to options. Matching scalar types preserve
    // the encodings. A non-complex destination requires zero imaginary parts.
    // Integer destinations reject NaN and accept infinity only with Saturate.
    // With Identity, each rounded value must fit the destination. Finite values
    // converted to Float32 or a ComplexFloat32 component must fit the float range.
    // The unsigned E4M3, E5M3 and E8M0 formats reject negative values.
    // Values outside these domains throw std::runtime_error.
    Tensor copyConvertedTo(ScalarType type, const ScalarConversionOptions& options) const;

    // The destination must have the same shape. The source layout can be reused,
    // including any repeated offsets. A different nonempty layout must pass a
    // sufficient check for distinct offsets. Ignore singleton axes and visit the
    // others in increasing absolute stride order. Each absolute stride must
    // exceed the total offset difference spanned by the preceding axes.
    Tensor copyConvertedTo(ScalarType type, Layout layout,
                           const ScalarConversionOptions& options) const;

   private:
    template <typename Indices>
    void copySelectedElementsToEncodedStorageImpl(std::span<std::byte> destination,
                                                  const Indices& indices,
                                                  const Permutation& order) const;

    ptrdiff_t checkedElementOffset(std::span<const size_t> indices) const {
        const auto result = layout().elementOffset(indices);
        if (!result) throw std::runtime_error(result.error().message());
        return *result;
    }

    struct View {
        ScalarType type;
        Layout layout;
        std::shared_ptr<void> lifetimeAnchor;
        std::span<std::byte> bytes;
    };

    enum class Initialization { Zero, Uninitialized };
    Tensor(ScalarType type, Layout layout, Initialization initialization);
    Tensor(ScalarType type, Layout layout, std::shared_ptr<void> lifetimeAnchor,
           std::span<std::byte> bytes);
    std::shared_ptr<const View> m_view;
};
}  // namespace roc::hostnumerics
