// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/runtime_tensor_io.hpp"

#include <complex>
#include <cstdint>

#include "detail/prepared_scalar_storage.hpp"

namespace roc::hostnumerics::detail {
// Compile the storage encodings once per arithmetic type. Readers and writers
// select the appropriate codec once when binding a tensor.
template <typename Accumulator>
RuntimeLoadFunction<Accumulator> runtimeLoadFunction(ScalarType type) {
    return visitScalarType(type, []<typename Tag>() -> RuntimeLoadFunction<Accumulator> {
        return &preparedDecodeScalarKnown<Tag, Accumulator>;
    });
}

template <typename Accumulator>
RuntimeStoreFunction<Accumulator> runtimeStoreFunction(ScalarType type) {
    return visitScalarType(type, []<typename Tag>() -> RuntimeStoreFunction<Accumulator> {
        return &preparedEncodeScalarKnown<Tag, Accumulator>;
    });
}

template <typename Accumulator>
auto RuntimeQuantizer<Accumulator>::roundFunction(ScalarType type) -> Round {
    // The encoded value is already a complete scalar code, including for packed formats.
    return visitScalarType(type, []<typename Tag>() -> Round {
        return [](Accumulator value) {
            const auto code = encodeCheckedScalarCode<Tag>(value, operationStoreOptions(Tag::type));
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

template RuntimeStoreFunction<float> runtimeStoreFunction(ScalarType);
template RuntimeStoreFunction<double> runtimeStoreFunction(ScalarType);
template RuntimeStoreFunction<std::complex<float>> runtimeStoreFunction(ScalarType);
template RuntimeStoreFunction<std::complex<double>> runtimeStoreFunction(ScalarType);
template RuntimeStoreFunction<int32_t> runtimeStoreFunction(ScalarType);
template RuntimeStoreFunction<uint64_t> runtimeStoreFunction(ScalarType);

template class RuntimeQuantizer<float>;
template class RuntimeQuantizer<double>;
template class RuntimeQuantizer<std::complex<float>>;
template class RuntimeQuantizer<std::complex<double>>;
template class RuntimeQuantizer<int32_t>;
}  // namespace roc::hostnumerics::detail
