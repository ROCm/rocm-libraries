// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <initializer_list>
#include <optional>
#include <span>

#include <roc/hostnumerics/tensor.hpp>

#include "index_iteration.hpp"

namespace roc::hostnumerics::detail {
// Internal readers/writers require coordinates within the caller's validated
// Tensor and rank. Operation boundaries establish these preconditions once;
// conversion and certification still inspect numerical values as required.
inline bool isComplexScalarType(ScalarType type) {
    return scalarTypeInfo(type).category == ScalarCategory::Complex;
}

inline bool isRealScalar(const Tensor& tensor) {
    return tensor.shape().rank() == 0 && !isComplexScalarType(tensor.type());
}

template <typename Accumulator>
using RuntimeLoadFunction = Accumulator (*)(std::span<const std::byte>, ptrdiff_t);

template <typename Accumulator>
RuntimeLoadFunction<Accumulator> runtimeLoadFunction(ScalarType type);

template <typename Accumulator>
class RuntimeStore {
   public:
    explicit RuntimeStore(ScalarType type,
                          std::optional<ScalarConversionOptions> conversion = std::nullopt);

    void operator()(std::span<std::byte> storage, ptrdiff_t offset, Accumulator value) const {
        m_store(storage, offset, value, m_options);
    }

   private:
    using Store = void (*)(std::span<std::byte>, ptrdiff_t, Accumulator,
                           const ScalarConversionOptions&);
    ScalarConversionOptions m_options;
    Store m_store;
};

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
class RuntimeMatrixWriter {
   public:
    explicit RuntimeMatrixWriter(const Tensor& view,
                                 std::optional<ScalarConversionOptions> conversion = std::nullopt)
        : m_storage(view.rawEncodedBackingStorage()),
          m_offset(view.layout().offset()),
          m_rowStride(view.layout().strides()[0]),
          m_columnStride(view.layout().strides()[1]),
          m_store(view.type(), conversion) {}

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
    RuntimeStore<Accumulator> m_store;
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
          m_store(view.type()) {}

    void store(std::initializer_list<size_t> indices, Accumulator value) const {
        store(std::span<const size_t>(indices.begin(), indices.size()), value);
    }

    void store(std::span<const size_t> indices, Accumulator value) const {
        m_store(m_storage, preparedElementOffset(m_layout, indices), value);
    }

   private:
    std::span<std::byte> m_storage;
    Layout m_layout;
    RuntimeStore<Accumulator> m_store;
};

template <typename Accumulator>
class RuntimeQuantizer {
   public:
    explicit RuntimeQuantizer(std::optional<ScalarType> type) {
        if (type && *type != nativeScalarType<Accumulator>) m_round = roundFunction(*type);
    }

    Accumulator operator()(Accumulator value) const {
        return m_round ? m_round(value) : value;
    }

   private:
    using Round = Accumulator (*)(Accumulator);
    static Round roundFunction(ScalarType type);
    Round m_round = nullptr;
};
}  // namespace roc::hostnumerics::detail
