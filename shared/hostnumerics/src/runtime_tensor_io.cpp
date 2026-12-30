// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/runtime_tensor_io.hpp"

#include <complex>
#include <cstdint>

#include "detail/operation_conversion.hpp"

namespace roc::hostnumerics::detail {
// Compile the storage encodings once per arithmetic type. Readers and writers
// select the appropriate codec once when binding a tensor.
template <typename Accumulator>
RuntimeLoadFunction<Accumulator> runtimeLoadFunction(ScalarType type) {
    return visitScalarType(type, []<typename Tag>() -> RuntimeLoadFunction<Accumulator> {
        return &loadOperationScalar<Tag, Accumulator>;
    });
}

template <typename Accumulator>
RuntimeStore<Accumulator>::RuntimeStore(ScalarType type,
                                        std::optional<ScalarConversionOptions> conversion)
    : m_options(conversion.value_or(operationStoreOptions(type))),
      m_store(visitScalarType(
          type, []<typename Tag>() -> Store { return &storeOperationScalar<Tag, Accumulator>; })) {}

template <typename Accumulator>
auto RuntimeQuantizer<Accumulator>::roundFunction(ScalarType type) -> Round {
    // The encoded value is already a complete scalar code, including for packed formats.
    return visitScalarType(type, []<typename Tag>() -> Round {
        return [](Accumulator value) {
            const auto code = encodeOperationScalar<Tag>(value);
            return decodeScalarCode<Tag, Accumulator>(code, operationLoadOptions());
        };
    });
}

template RuntimeLoadFunction<float> runtimeLoadFunction(ScalarType);
template RuntimeLoadFunction<double> runtimeLoadFunction(ScalarType);
template RuntimeLoadFunction<std::complex<float>> runtimeLoadFunction(ScalarType);
template RuntimeLoadFunction<std::complex<double>> runtimeLoadFunction(ScalarType);
template RuntimeLoadFunction<int32_t> runtimeLoadFunction(ScalarType);
template RuntimeLoadFunction<int64_t> runtimeLoadFunction(ScalarType);
template RuntimeLoadFunction<uint64_t> runtimeLoadFunction(ScalarType);

template class RuntimeStore<float>;
template class RuntimeStore<double>;
template class RuntimeStore<std::complex<float>>;
template class RuntimeStore<std::complex<double>>;
template class RuntimeStore<int32_t>;
template class RuntimeStore<uint64_t>;

template class RuntimeQuantizer<float>;
template class RuntimeQuantizer<double>;
template class RuntimeQuantizer<std::complex<float>>;
template class RuntimeQuantizer<std::complex<double>>;
template class RuntimeQuantizer<int32_t>;
}  // namespace roc::hostnumerics::detail
