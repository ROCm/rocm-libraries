// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>

#include <roc/hostnumerics/mx.hpp>

#include "detail/checked_arithmetic.hpp"
#include "detail/scale_blocking.hpp"

namespace roc::hostnumerics {
namespace {
bool isSupportedDataType(ScalarType type) {
    switch (type) {
        case ScalarType::Float4E2M1:
        case ScalarType::Float6E2M3:
        case ScalarType::Float6E3M2:
        case ScalarType::Float8E4M3:
        case ScalarType::Float8E5M2:
            return true;
        default:
            return false;
    }
}

bool isSupportedTypePair(ScalarType dataType, ScalarType scaleType) {
    if (dataType == ScalarType::Float4E2M1)
        return scaleType == ScalarType::E8M0 || scaleType == ScalarType::E8M0Zero ||
               scaleType == ScalarType::E5M3 || scaleType == ScalarType::E4M3;
    return isSupportedDataType(dataType) &&
           (scaleType == ScalarType::E8M0 || scaleType == ScalarType::E8M0Zero);
}

}  // namespace

MxTensor MxTensor::allocate(Shape shape, ScalarType dataType, ScalarType scaleType,
                            std::optional<ptrdiff_t> leadingDimension, size_t blockAxis,
                            size_t blockSize) {
    if (shape.rank() != 2) throw std::runtime_error("MX storage requires a rank-two tensor.");
    if (blockAxis > 1) throw std::runtime_error("MX block axis exceeds the tensor rank.");
    if (blockSize == 0) throw std::runtime_error("MX block size must be nonzero.");
    if (!std::in_range<ptrdiff_t>(shape[0]))
        throw std::runtime_error("MX first tensor dimension exceeds ptrdiff_t.");
    const auto ld = leadingDimension.value_or(static_cast<ptrdiff_t>(shape[0]));
    if (ld < static_cast<ptrdiff_t>(shape[0]) || !std::in_range<size_t>(ld))
        throw std::runtime_error("Invalid MX leading dimension.");
    if (!isSupportedTypePair(dataType, scaleType))
        throw std::runtime_error("Unsupported MX data/scale scalar type combination.");
    const detail::ScaleBlocking blocking(shape, blockAxis, blockSize);
    const auto physicalElements = detail::checkedMultiply(static_cast<size_t>(ld), shape[1],
                                                          "MX physical element count overflow.");
    Tensor backing(dataType, Shape{physicalElements});
    return {backing.shareStorageWithLayout(Layout(std::move(shape), {1, ld}, 0)),
            Tensor(scaleType, blocking.mxScaleShape()), blockAxis, blockSize};
}
}  // namespace roc::hostnumerics
