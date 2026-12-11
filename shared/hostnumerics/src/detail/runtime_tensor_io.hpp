// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <roc/hostnumerics/operation_types.hpp>
#include <roc/hostnumerics/tensor.hpp>

#include "index_iteration.hpp"
#include "layout_analysis.hpp"
#include "prepared_scalar_storage.hpp"
#include "reference_arithmetic.hpp"

namespace roc::hostnumerics::detail {
// Internal readers/writers require coordinates within the caller's validated
// Tensor and rank. Operation boundaries establish these preconditions once;
// conversion and certification still inspect numerical values as required.
inline bool isComplexScalarType(ScalarType type) {
    return scalarTypeInfo(type).category == ScalarCategory::Complex;
}

template <typename Accumulator>
using RuntimeLoadFunction = Accumulator (*)(std::span<const std::byte>, ptrdiff_t);

template <typename Accumulator>
using RuntimeLoadMatrixBlockFunction = void (*)(std::span<const std::byte>, ptrdiff_t, ptrdiff_t,
                                                ptrdiff_t, size_t, size_t, size_t, size_t,
                                                std::span<Accumulator>);

template <typename Accumulator>
using RuntimeStoreFunction = void (*)(std::span<std::byte>, ptrdiff_t, Accumulator);

template <typename Accumulator, typename Tag>
Accumulator runtimeLoadScalar(std::span<const std::byte> storage, ptrdiff_t logicalOffset) {
    return preparedDecodeScalarKnown<Tag, Accumulator>(storage, logicalOffset);
}

template <typename Accumulator, typename Tag>
void runtimeLoadMatrixBlock(std::span<const std::byte> storage, ptrdiff_t offset,
                            ptrdiff_t rowStride, ptrdiff_t columnStride, size_t rowBase,
                            size_t columnBase, size_t rows, size_t columns,
                            std::span<Accumulator> destination) {
    const auto decode = [&](ptrdiff_t logicalOffset) {
        if constexpr (!std::is_void_v<typename Tag::Storage>) {
            typename Tag::Storage encoded;
            std::memcpy(&encoded,
                        storage.data() + static_cast<size_t>(logicalOffset) * sizeof(encoded),
                        sizeof(encoded));
            return decodeScalarCode<Tag, Accumulator>(encoded, operationLoadOptions());
        } else {
            return preparedDecodeScalarKnown<Tag, Accumulator>(storage, logicalOffset);
        }
    };
    if (strideMagnitude(rowStride) < strideMagnitude(columnStride)) {
        for (size_t column = 0; column < columns; ++column) {
            const ptrdiff_t sourceColumn =
                offset + static_cast<ptrdiff_t>(columnBase + column) * columnStride;
            for (size_t row = 0; row < rows; ++row) {
                const ptrdiff_t sourceOffset =
                    sourceColumn + static_cast<ptrdiff_t>(rowBase + row) * rowStride;
                destination[row * columns + column] = decode(sourceOffset);
            }
        }
        return;
    }
    for (size_t row = 0; row < rows; ++row) {
        const ptrdiff_t sourceRow = offset + static_cast<ptrdiff_t>(rowBase + row) * rowStride;
        for (size_t column = 0; column < columns; ++column) {
            const ptrdiff_t sourceOffset =
                sourceRow + static_cast<ptrdiff_t>(columnBase + column) * columnStride;
            destination[row * columns + column] = decode(sourceOffset);
        }
    }
}

template <typename Accumulator, typename Tag>
void runtimeStoreScalar(std::span<std::byte> storage, ptrdiff_t logicalOffset, Accumulator value) {
    preparedEncodeScalarKnown<Tag>(storage, logicalOffset, value);
}

template <typename Accumulator>
RuntimeLoadFunction<Accumulator> runtimeLoadFunction(ScalarType type) {
    return visitScalarType(type,
                           []<typename Tag>() { return &runtimeLoadScalar<Accumulator, Tag>; });
}

template <typename Accumulator>
RuntimeLoadMatrixBlockFunction<Accumulator> runtimeLoadMatrixBlockFunction(ScalarType type) {
    return visitScalarType(
        type, []<typename Tag>() { return &runtimeLoadMatrixBlock<Accumulator, Tag>; });
}

template <typename Accumulator>
RuntimeStoreFunction<Accumulator> runtimeStoreFunction(ScalarType type) {
    return visitScalarType(type,
                           []<typename Tag>() { return &runtimeStoreScalar<Accumulator, Tag>; });
}

template <typename Accumulator>
class RuntimeMatrixReader {
   public:
    explicit RuntimeMatrixReader(const Tensor& view)
        : m_storage(view.rawEncodedBackingStorage()),
          m_offset(view.layout().offset()),
          m_rowStride(view.layout().strides()[0]),
          m_columnStride(view.layout().strides()[1]),
          m_load(runtimeLoadFunction<Accumulator>(view.type())) {}

    Accumulator operator()(size_t row, size_t column) const {
        return m_load(m_storage, m_offset + static_cast<ptrdiff_t>(row) * m_rowStride +
                                     static_cast<ptrdiff_t>(column) * m_columnStride);
    }

   private:
    std::span<const std::byte> m_storage;
    ptrdiff_t m_offset;
    ptrdiff_t m_rowStride;
    ptrdiff_t m_columnStride;
    RuntimeLoadFunction<Accumulator> m_load;
};

template <typename Accumulator>
class RuntimeMatrixBlockReader {
   public:
    // Resolve the encoded storage type once so a whole tile can be decoded without an indirect
    // function call for every scalar.
    explicit RuntimeMatrixBlockReader(const Tensor& view)
        : m_storage(view.rawEncodedBackingStorage()),
          m_offset(view.layout().offset()),
          m_rowStride(view.layout().strides()[0]),
          m_columnStride(view.layout().strides()[1]),
          m_load(runtimeLoadMatrixBlockFunction<Accumulator>(view.type())) {}

    // Caller supplies a tile and scratch span sized by the validated blocked invocation.
    void load(size_t rowBase, size_t columnBase, size_t rows, size_t columns,
              std::span<Accumulator> destination) const {
        m_load(m_storage, m_offset, m_rowStride, m_columnStride, rowBase, columnBase, rows, columns,
               destination);
    }

   private:
    std::span<const std::byte> m_storage;
    ptrdiff_t m_offset;
    ptrdiff_t m_rowStride;
    ptrdiff_t m_columnStride;
    RuntimeLoadMatrixBlockFunction<Accumulator> m_load;
};

template <typename Accumulator>
RuntimeStoreFunction<Accumulator> epilogueStoreFunction(ScalarType type,
                                                        OutputConversion conversion) {
    switch (conversion) {
        case OutputConversion::Default:
            return runtimeStoreFunction<Accumulator>(type);
        case OutputConversion::SaturatingInt8:
            if (type != ScalarType::Int8)
                throw std::runtime_error(
                    "Saturating output conversion requires an Int8 output tensor.");
            return [](std::span<std::byte> storage, ptrdiff_t offset, Accumulator value) {
                preparedEncodeScalarKnown<ScalarTag<ScalarType::Int8>>(
                    storage, offset, value,
                    {IntegerRounding::NearestEven, IntegerOverflow::Saturate});
            };
        case OutputConversion::InfinityToNaN:
            if (!scalarTypeInfo(type).supportsNaN || scalarTypeInfo(type).supportsInfinity)
                throw std::runtime_error(
                    "Infinity-to-NaN output conversion requires a format with NaN and no "
                    "infinity.");
            return visitScalarType(type, []<typename Tag>() -> RuntimeStoreFunction<Accumulator> {
                return [](std::span<std::byte> storage, ptrdiff_t offset, Accumulator value) {
                    if constexpr (std::is_floating_point_v<Accumulator>)
                        if (std::isinf(value))
                            value =
                                std::copysign(std::numeric_limits<Accumulator>::quiet_NaN(), value);
                    preparedEncodeScalarKnown<Tag>(storage, offset, value);
                };
            });
    }
    throw std::runtime_error("Invalid epilogue output conversion.");
}

template <typename Accumulator>
class RuntimeMatrixWriter {
   public:
    explicit RuntimeMatrixWriter(const Tensor& view,
                                 OutputConversion conversion = OutputConversion::Default)
        : m_storage(view.rawEncodedBackingStorage()),
          m_offset(view.layout().offset()),
          m_rowStride(view.layout().strides()[0]),
          m_columnStride(view.layout().strides()[1]),
          m_store(epilogueStoreFunction<Accumulator>(view.type(), conversion)) {}

    void store(size_t row, size_t column, Accumulator value) const {
        m_store(m_storage,
                m_offset + static_cast<ptrdiff_t>(row) * m_rowStride +
                    static_cast<ptrdiff_t>(column) * m_columnStride,
                value);
    }

   private:
    std::span<std::byte> m_storage;
    ptrdiff_t m_offset;
    ptrdiff_t m_rowStride;
    ptrdiff_t m_columnStride;
    RuntimeStoreFunction<Accumulator> m_store;
};

template <typename Accumulator>
class RuntimeVectorReader {
   public:
    explicit RuntimeVectorReader(const Tensor& view)
        : m_storage(view.rawEncodedBackingStorage()),
          m_offsets{view.layout().offset(), view.layout().strides()[0]},
          m_load(runtimeLoadFunction<Accumulator>(view.type())) {}

    Accumulator operator[](size_t index) const {
        return m_load(m_storage, m_offsets[index]);
    }

   private:
    std::span<const std::byte> m_storage;
    StridedOffsets m_offsets;
    RuntimeLoadFunction<Accumulator> m_load;
};

template <typename Accumulator>
class RuntimeTensorReader {
   public:
    explicit RuntimeTensorReader(const Tensor& view)
        : m_storage(view.rawEncodedBackingStorage()),
          m_layout(view.layout()),
          m_load(runtimeLoadFunction<Accumulator>(view.type())) {}

    Accumulator operator()(std::initializer_list<size_t> indices) const {
        return (*this)(std::span<const size_t>(indices.begin(), indices.size()));
    }

    Accumulator operator()(std::span<const size_t> indices) const {
        return m_load(m_storage, preparedElementOffset(m_layout, indices));
    }

    auto alongAxis(std::span<const size_t> origin, size_t axis) const {
        const auto offsets = offsetsAlongAxis(m_layout, origin, axis);
        return [offsets, storage = m_storage, load = m_load](size_t index) {
            return load(storage, offsets[index]);
        };
    }

   private:
    std::span<const std::byte> m_storage;
    Layout m_layout;
    RuntimeLoadFunction<Accumulator> m_load;
};

template <typename Accumulator>
class RuntimeTensorWriter {
   public:
    explicit RuntimeTensorWriter(const Tensor& view)
        : m_storage(view.rawEncodedBackingStorage()),
          m_layout(view.layout()),
          m_store(runtimeStoreFunction<Accumulator>(view.type())) {}

    void store(std::initializer_list<size_t> indices, Accumulator value) const {
        store(std::span<const size_t>(indices.begin(), indices.size()), value);
    }

    void store(std::span<const size_t> indices, Accumulator value) const {
        m_store(m_storage, preparedElementOffset(m_layout, indices), value);
    }

    auto alongAxis(std::span<const size_t> origin, size_t axis) const {
        const auto offsets = offsetsAlongAxis(m_layout, origin, axis);
        return [offsets, storage = m_storage, store = m_store](size_t index, Accumulator value) {
            store(storage, offsets[index], value);
        };
    }

   private:
    std::span<std::byte> m_storage;
    Layout m_layout;
    RuntimeStoreFunction<Accumulator> m_store;
};

template <typename Accumulator>
class RuntimeQuantizer {
   public:
    RuntimeQuantizer() = default;

    explicit RuntimeQuantizer(std::optional<ScalarType> type) {
        if (!type || *type == nativeScalarType<Accumulator>) return;
        m_load = runtimeLoadFunction<Accumulator>(*type);
        m_store = runtimeStoreFunction<Accumulator>(*type);
    }

    Accumulator operator()(Accumulator value) const {
        if (m_load == nullptr) return value;
        std::array<std::byte, 16> storage{};
        m_store(storage, 0, value);
        return m_load(storage, 0);
    }

   private:
    RuntimeLoadFunction<Accumulator> m_load = nullptr;
    RuntimeStoreFunction<Accumulator> m_store = nullptr;
};
}  // namespace roc::hostnumerics::detail
