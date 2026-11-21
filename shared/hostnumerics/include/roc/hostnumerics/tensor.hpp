// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <roc/hostnumerics/layout.hpp>
#include <roc/hostnumerics/permutation.hpp>
#include <roc/hostnumerics/scalar_storage.hpp>
#include <set>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace roc::hostnumerics {
namespace detail {
// Conversion policies used by the Tensor members that take no ScalarConversionOptions:
// truncation and two's-complement wrapping, as a native C++ conversion does, except
// that a value stored as Int4 saturates. Floating choices use the defaults.
inline constexpr ScalarConversionOptions implicitNativeConversionOptions() {
    return {IntegerRounding::TowardZero,     IntegerOverflow::ModuloWrap,
            FloatingRounding::NearestEven,   FloatingSourcePrecision::Float32,
            FloatingOverflow::FormatDefault, E8M0Underflow::Nearest};
}

inline constexpr ScalarConversionOptions implicitStorageConversionOptions(ScalarType destination) {
    const IntegerOverflow overflow =
        destination == ScalarType::Int4 ? IntegerOverflow::Saturate : IntegerOverflow::ModuloWrap;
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

// Checked storage geometry shared by throwing factories and product translators.
enum class StorageError {
    InvalidScalarType,
    BeforeStorageBase,
    SizeOverflow,
    ByteCountOverflow,
};

inline constexpr std::string_view message(StorageError error) noexcept {
    switch (error) {
        case StorageError::InvalidScalarType:
            return "Invalid Tensor scalar type.";
        case StorageError::BeforeStorageBase:
            return "Tensor layout addresses before the storage base.";
        case StorageError::SizeOverflow:
            return "Tensor storage size overflow.";
        case StorageError::ByteCountOverflow:
            return "Tensor storage byte count overflow.";
    }
    return "Unknown StorageError failure.";
}

struct StorageFailure {
    std::variant<StorageError, LayoutFailure> cause;
    StorageFailure(StorageError error) noexcept : cause(error) {}
    StorageFailure(LayoutFailure error) noexcept : cause(error) {}
};
inline std::string message(const StorageFailure& failure) {
    return std::visit(
        [](const auto& error) -> std::string {
            if constexpr (std::is_same_v<std::decay_t<decltype(error)>, LayoutFailure>)
                return error.message();
            else
                return std::string(message(error));
        },
        failure.cause);
}

Expected<size_t, StorageFailure> getStorageBytesForLayout(ScalarType type,
                                                          const Layout& layout) noexcept;
}  // namespace detail
size_t storageBytesForLayout(ScalarType type, const Layout& layout);

// Runtime tensor handle consisting of a ScalarType, Layout, and owner-anchored
// storage. Copies share storage. deepCopy() duplicates the complete backing storage,
// while shareStorageWithLayout() applies another layout to the same bytes. Const
// Tensor handles retain shallow mutability, so writes are visible through every
// shared handle.
//
// Copy factories allocate owned storage. shareExternalMutableBackingStorage()
// retains a caller-supplied lifetime anchor and performs no copy.
class Tensor {
   public:
    // A rank-zero tensor whose ScalarType is the native mapping of Source.
    template <typename Source>
        requires NativeScalar<Source>
    explicit Tensor(Source value) : Tensor(nativeScalarType<std::remove_cvref_t<Source>>, Shape{}) {
        encodeScalar(m_type, rawEncodedBackingStorage(), 0, value,
                     detail::implicitStorageConversionOptions(m_type));
    }

    // Allocates storage with every bit zero. The shape form uses
    // Layout::contiguousLastDimensionFastest.
    Tensor(ScalarType type, Shape shape);

    Tensor(ScalarType type, Layout layout);

    // Allocates byte-addressable storage without initializing it. Every byte
    // that can be observed must be written before it is read or copied.
    static Tensor allocateUninitialized(ScalarType type, Layout layout);

    static Tensor allocateUninitialized(ScalarType type, Shape shape);

    template <typename Source>
        requires NativeScalar<Source>
    static Tensor scalar(ScalarType type, Source value) {
        Tensor result(type, Shape{});
        detail::requireEncodableValue(type, value);
        encodeScalar(type, result.rawEncodedBackingStorage(), 0, value,
                     detail::implicitStorageConversionOptions(type));
        return result;
    }

    template <typename Source>
        requires NativeScalar<Source>
    static Tensor scalar(ScalarType type, Source value, const ScalarConversionOptions& options) {
        Tensor result(type, Shape{});
        detail::requireEncodableValue(type, value);
        encodeScalar(type, result.rawEncodedBackingStorage(), 0, value, options);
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
    static Tensor shareExternalMutableBackingStorage(ScalarType type, Layout layout,
                                                     std::shared_ptr<void> lifetimeAnchor,
                                                     std::span<std::byte> storage);

    template <typename Source>
    static Tensor copyValuesWithConversion(ScalarType type, Shape shape,
                                           std::span<const Source> values) {
        if (values.size() != shape.elementCount())
            throw std::runtime_error("Tensor value count does not match shape.");
        Tensor result(type, shape);
        for (size_t index = 0; index < values.size(); ++index) {
            detail::requireEncodableValue(type, values[index]);
            encodeScalar(type, result.rawEncodedBackingStorage(), index, values[index],
                         detail::implicitStorageConversionOptions(type));
        }
        return result;
    }

    template <typename Source>
    static Tensor copyValuesWithConversion(ScalarType type, Shape shape,
                                           std::span<const Source> values,
                                           const ScalarConversionOptions& options) {
        if (values.size() != shape.elementCount())
            throw std::runtime_error("Tensor value count does not match shape.");
        Tensor result(type, shape);
        for (size_t index = 0; index < values.size(); ++index) {
            detail::requireEncodableValue(type, values[index]);
            encodeScalar(type, result.rawEncodedBackingStorage(), index, values[index], options);
        }
        return result;
    }

    template <typename Source>
    static Tensor copyNativeValues(Shape shape, std::span<const Source> values) {
        return copyValuesWithConversion(nativeScalarType<Source>, std::move(shape), values);
    }

    template <typename Source>
    static Tensor copyNativeStorage(Layout layout, std::span<const Source> values) {
        constexpr ScalarType type = nativeScalarType<Source>;
        static_assert(scalarTypeInfo(type).storageBits == sizeof(Source) * 8,
                      "Native Tensor storage requires one scalar per C++ object.");
        const std::span<const std::byte> bytes = std::as_bytes(values);
        const size_t required = ::roc::hostnumerics::storageBytesForLayout(type, layout);
        if (bytes.size() < required)
            throw std::runtime_error("Native Tensor storage is too small for its layout.");
        return copyEncodedBackingStorage(type, std::move(layout), bytes);
    }

    template <typename Source>
    static Tensor copyNativeStorage(Layout layout, std::span<Source> values) {
        return copyNativeStorage(std::move(layout), std::span<const Source>(values));
    }

    template <typename Source>
    static Tensor copyNativeStorage(std::span<const Source> values) {
        return copyNativeStorage(Layout::contiguousLastDimensionFastest(Shape{values.size()}),
                                 values);
    }

    template <typename Source>
    static Tensor copyNativeStorage(std::span<Source> values) {
        return copyNativeStorage(std::span<const Source>(values));
    }

    ScalarType type() const {
        return m_type;
    }

    const Shape& shape() const {
        return m_layout.shape();
    }

    const Layout& layout() const {
        return m_layout;
    }

    size_t elementCount() const {
        return m_layout.shape().elementCount();
    }

    template <typename Target>
    Target item() const {
        if (shape().rank() != 0)
            throw std::runtime_error("Tensor item requires a rank-zero tensor.");
        return decodeScalar<Target>(
            type(), rawEncodedBackingStorage(),
            static_cast<size_t>(checkedElementOffset(std::span<const size_t>{})),
            detail::implicitNativeConversionOptions());
    }

    template <typename Target>
    Target item(const ScalarConversionOptions& options) const {
        if (shape().rank() != 0)
            throw std::runtime_error("Tensor item requires a rank-zero tensor.");
        return decodeScalar<Target>(
            type(), rawEncodedBackingStorage(),
            static_cast<size_t>(checkedElementOffset(std::span<const size_t>{})), options);
    }

    std::span<std::byte> rawEncodedBackingStorage() const {
        return m_storage.bytes;
    }

    template <typename Target>
    Target loadAs(std::span<const size_t> indices) const {
        return decodeScalar<Target>(m_type, rawEncodedBackingStorage(),
                                    static_cast<size_t>(checkedElementOffset(indices)),
                                    detail::implicitNativeConversionOptions());
    }

    template <typename Target>
    Target loadAs(std::span<const size_t> indices, const ScalarConversionOptions& options) const {
        return decodeScalar<Target>(m_type, rawEncodedBackingStorage(),
                                    static_cast<size_t>(checkedElementOffset(indices)), options);
    }

    template <typename Target>
    Target loadAs(std::initializer_list<size_t> indices) const {
        return loadAs<Target>(std::span<const size_t>(indices.begin(), indices.size()));
    }

    template <typename Target>
    Target loadAs(std::initializer_list<size_t> indices,
                  const ScalarConversionOptions& options) const {
        return loadAs<Target>(std::span<const size_t>(indices.begin(), indices.size()), options);
    }

    template <typename Source>
    void storeFrom(std::span<const size_t> indices, Source value) const {
        detail::requireEncodableValue(m_type, value);
        encodeScalar(m_type, rawEncodedBackingStorage(),
                     static_cast<size_t>(checkedElementOffset(indices)), value,
                     detail::implicitStorageConversionOptions(m_type));
    }

    template <typename Source>
    void storeFrom(std::span<const size_t> indices, Source value,
                   const ScalarConversionOptions& options) const {
        detail::requireEncodableValue(m_type, value);
        encodeScalar(m_type, rawEncodedBackingStorage(),
                     static_cast<size_t>(checkedElementOffset(indices)), value, options);
    }

    template <typename Source>
    void storeFrom(std::initializer_list<size_t> indices, Source value) const {
        storeFrom(std::span<const size_t>(indices.begin(), indices.size()), value);
    }

    template <typename Source>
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

    void copyLogicalElementsFrom(const Tensor& source) const;

    Tensor reshapeSharingStorage(Shape shape) const;

    // Inserts a singleton dimension without copying storage.
    Tensor expandDims(size_t axis) const;

    // Returns a shallow NumPy-style broadcast view. Missing leading
    // dimensions and expanded singleton dimensions receive stride zero.
    Tensor broadcastTo(Shape shape) const;

    // New storage bits are zero; existing logical elements retain their encodings.
    Tensor copyWithZeroPadding(Shape shape) const;

    // destinationToSource[d] names the source dimension copied to destination dimension d.
    Tensor copyWithPermutedDimensions(const Permutation& destinationToSource) const;

    Tensor copyConvertedTo(ScalarType type) const;

    Tensor copyConvertedTo(ScalarType type, const ScalarConversionOptions& options) const;

    Tensor copyConvertedTo(ScalarType type, Layout layout) const;

    Tensor copyConvertedTo(ScalarType type, Layout layout,
                           const ScalarConversionOptions& options) const;

   private:
    ptrdiff_t checkedElementOffset(std::span<const size_t> indices) const {
        const auto result = m_layout.elementOffset(indices);
        if (!result) throw std::runtime_error(result.error().message());
        return *result;
    }

    struct SharedStorage {
        SharedStorage() = default;

        SharedStorage(std::shared_ptr<void> lifetimeAnchor, std::span<std::byte> bytes);

        std::shared_ptr<void> lifetimeAnchor;
        std::span<std::byte> bytes;
    };

    Tensor(ScalarType type, Layout layout, SharedStorage storage);

    static SharedStorage allocateZeroInitializedStorage(size_t bytes);

    static SharedStorage allocateUninitializedStorage(size_t bytes);

    static SharedStorage storageFromVector(std::vector<std::byte> storage);

    void validateStorage();

    ScalarType m_type;
    Layout m_layout;
    SharedStorage m_storage;
};
}  // namespace roc::hostnumerics
