// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <roc/hostnumerics/tensor.hpp>

#include "index_selection.hpp"
#include "prepared_scalar_storage.hpp"
#include "reference_validation.hpp"
#include "runtime_tensor_io.hpp"

namespace roc::hostnumerics::detail {
template <typename Function>
decltype(auto) visitRealComputeType(ScalarType type, Function function) {
    switch (type) {
        case ScalarType::Float16:
        case ScalarType::BFloat16:
        case ScalarType::Float32:
            return function.template operator()<float>();
        case ScalarType::Float64:
            return function.template operator()<double>();
        case ScalarType::Int32:
            return function.template operator()<int32_t>();
        default:
            throw std::runtime_error("Unsupported elementwise compute type.");
    }
}

// Owned elementwise results overwrite every logical element. Keep padding and the
// unused bits of the last packed byte zero, including for user-supplied layouts.
inline Tensor elementwiseOutput(ScalarType type, const Shape& shape, std::optional<Layout> layout,
                                const char* operation) {
    if (!isConcreteScalarType(type)) throw std::runtime_error("Invalid elementwise output type.");
    if (layout) {
        if (layout->shape() != shape)
            throw std::runtime_error(std::string(operation) + " output layout shape mismatch.");
        Tensor result(type, std::move(*layout));
        requireProvablyDistinctDestinationElementOffsets(result, operation, "output");
        return result;
    }
    if (scalarTypeInfo(type).isPacked()) return Tensor(type, shape);
    return Tensor::allocateUninitialized(type, shape);
}

// Bind the storage spans once and copy the operation and offsets into the inner
// loop. Stores through a byte pointer can otherwise force metadata reloads.
template <typename Function, typename Write, typename... Read>
void transformRuns(const IndexSelection& selection,
                   const std::array<const Layout*, 1 + sizeof...(Read)>& layouts, Function function,
                   Write write, Read... read) {
    selection.forEachRun(layouts, [&](OffsetRun<1 + sizeof...(Read)> run) {
        run.forEach([=](size_t, ptrdiff_t out, auto... offsets) {
            write(out, function(read(offsets)...));
        });
    });
}

template <typename T, ScalarType Type, typename Function, typename... Inputs>
void transformKnown(const IndexSelection& selection, const Tensor& output, ScalarType compute,
                    Function function, const Inputs&... inputs) {
    using Tag = ScalarTag<Type>;
    const auto read = [](const Tensor& input) {
        return [data = input.rawEncodedBackingStorage()](ptrdiff_t i) {
            return preparedDecodeScalarKnown<Tag, T>(data, i);
        };
    };
    const auto write = [data = output.rawEncodedBackingStorage(), compute](ptrdiff_t i, T value) {
        // A matching low-precision store rounds once. Explicit FP16/BF16 computation
        // also decodes the result, which canonicalizes the sign of a NaN.
        if constexpr (Type == ScalarType::Float16 || Type == ScalarType::BFloat16) {
            if (compute == Type && std::isnan(value))
                value = std::numeric_limits<float>::quiet_NaN();
        }
        preparedEncodeScalarKnown<Tag>(data, i, value);
    };
    transformRuns(selection, std::array{&output.layout(), &inputs.layout()...}, function, write,
                  read(inputs)...);
}

template <typename T, typename Function, typename... Inputs>
void transformElementwise(const IndexSelection& selection, const Tensor& output, ScalarType compute,
                          Function function, const Inputs&... inputs) {
    const auto type = output.type();
    if (((inputs.type() == type) && ...) && (compute == type || compute == nativeScalarType<T>)) {
        const auto same = [&]<ScalarType Type>() {
            transformKnown<T, Type>(selection, output, compute, function, inputs...);
        };
        if (type == nativeScalarType<T>) return same.template operator()<nativeScalarType<T>>();
        if constexpr (std::is_same_v<T, float>) {
            if (type == ScalarType::Float16) return same.template operator()<ScalarType::Float16>();
            if (type == ScalarType::BFloat16)
                return same.template operator()<ScalarType::BFloat16>();
        }
        if constexpr (std::is_same_v<T, std::complex<float>>) {
            if (type == ScalarType::ComplexFloat16)
                return same.template operator()<ScalarType::ComplexFloat16>();
            if (type == ScalarType::ComplexBFloat16)
                return same.template operator()<ScalarType::ComplexBFloat16>();
        }
    }

    // Bind mixed encodings independently, avoiding a kernel per combination.
    const auto read = [](const Tensor& input) {
        return [data = input.rawEncodedBackingStorage(),
                load = runtimeLoadFunction<T>(input.type())](ptrdiff_t i) { return load(data, i); };
    };
    const auto write = [data = output.rawEncodedBackingStorage(),
                        store = runtimeStoreFunction<T>(type),
                        quantize = RuntimeQuantizer<T>(compute)](ptrdiff_t i, T value) {
        store(data, i, quantize(value));
    };
    transformRuns(selection, std::array{&output.layout(), &inputs.layout()...}, function, write,
                  read(inputs)...);
}
}  // namespace roc::hostnumerics::detail
