// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <complex>
#include <cstddef>
#include <span>
#include <stdexcept>

#include <roc/hostnumerics/tensor.hpp>

#include "index_iteration.hpp"
#include "prepared_scalar_storage.hpp"

namespace roc::hostnumerics::detail {
// Resolve the scalar type once per tensor. Offsets must belong to the validated layout.
template <typename Accumulator>
using RealLoadFunction = Accumulator (*)(std::span<const std::byte>, ptrdiff_t);

template <typename Accumulator>
using RuntimeStoreFunction = void (*)(std::span<std::byte>, ptrdiff_t, Accumulator);

template <typename Accumulator, typename Tag>
Accumulator loadRealScalar(std::span<const std::byte> storage, ptrdiff_t logicalOffset) {
    if constexpr (scalarTypeInfo(Tag::type).category == ScalarCategory::Complex) {
        const auto value =
            preparedDecodeScalarKnown<Tag, std::complex<double>>(storage, logicalOffset);
        if (value.imag() != 0)
            throw std::runtime_error("A real accumulator requires a zero imaginary part.");
        return static_cast<Accumulator>(value.real());
    } else {
        return preparedDecodeScalarKnown<Tag, Accumulator>(storage, logicalOffset);
    }
}

template <typename Accumulator>
RealLoadFunction<Accumulator> realLoadFunction(ScalarType type) {
    return visitScalarType(type, []<typename Tag>() { return &loadRealScalar<Accumulator, Tag>; });
}

template <typename Accumulator>
class RuntimeVectorReader {
   public:
    explicit RuntimeVectorReader(const Tensor& view)
        : m_storage(view.rawEncodedBackingStorage()),
          m_offsets{view.layout().offset(), view.layout().strides()[0]},
          m_load(realLoadFunction<Accumulator>(view.type())) {}

    Accumulator operator[](size_t index) const {
        return m_load(m_storage, m_offsets[index]);
    }

   private:
    std::span<const std::byte> m_storage;
    StridedOffsets m_offsets;
    RealLoadFunction<Accumulator> m_load;
};

template <typename Accumulator>
class RuntimeTensorReader {
   public:
    explicit RuntimeTensorReader(const Tensor& view)
        : m_storage(view.rawEncodedBackingStorage()),
          m_layout(view.layout()),
          m_load(realLoadFunction<Accumulator>(view.type())) {}

    auto alongAxis(std::span<const size_t> origin, size_t axis) const {
        const auto offsets = offsetsAlongAxis(m_layout, origin, axis);
        return [offsets, storage = m_storage, load = m_load](size_t index) {
            return load(storage, offsets[index]);
        };
    }

   private:
    std::span<const std::byte> m_storage;
    Layout m_layout;
    RealLoadFunction<Accumulator> m_load;
};

template <typename Accumulator>
class RuntimeTensorWriter {
   public:
    explicit RuntimeTensorWriter(const Tensor& view)
        : m_storage(view.rawEncodedBackingStorage()),
          m_layout(view.layout()),
          m_store(visitScalarType(view.type(), []<typename Tag>() { return &storeScalar<Tag>; })) {}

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
    // A valid layout does not guarantee that a computed value fits its destination.
    // Use the same checked conversion as Tensor::storeFrom, including for packed codes.
    template <typename Tag>
    static void storeScalar(std::span<std::byte> storage, ptrdiff_t offset, Accumulator value) {
        writeScalarCode<Tag>(storage, preparedBitOffset(Tag::type, offset),
                             encodeTensorScalarCode<Tag>(value, operationStoreOptions(Tag::type)));
    }

    std::span<std::byte> m_storage;
    Layout m_layout;
    RuntimeStoreFunction<Accumulator> m_store;
};

}  // namespace roc::hostnumerics::detail
