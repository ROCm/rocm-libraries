// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <span>

#include <roc/hostnumerics/tensor.hpp>

namespace {
using namespace roc::hostnumerics;
constexpr ScalarConversionOptions options{IntegerRounding::TowardZero, IntegerOverflow::ModuloWrap};

void printTensor(const Tensor& tensor) {
    std::cout << scalarTypeInfo(tensor.type()).name << ' ' << tensor.shape().rank();
    for (size_t extent : tensor.shape().dimensions()) std::cout << ' ' << extent;
    tensor.shape().forEachCoordinateLastDimensionFastest([&](std::span<const size_t> index) {
        std::cout << ' ' << tensor.loadAs<float>(index, options);
    });
    std::cout << '\n';
}
}  // namespace

int main() {
    using namespace roc::hostnumerics;
    std::array<int32_t, 64> values;
    std::iota(values.begin(), values.end(), int32_t{-32});
    const Tensor storage = Tensor::copyNativeStorage(std::span<const int32_t>(values));

    ptrdiff_t rowStride;
    ptrdiff_t columnStride;
    while (std::cin >> rowStride >> columnStride) {
        const Tensor source =
            storage.shareStorageWithLayout(Layout(Shape{2, 3}, {rowStride, columnStride}, 32));
        printTensor(source.copyConvertedTo(ScalarType::Float32, options));
        printTensor(source.expandDims(1));
        printTensor(source.broadcastTo(Shape{2, 2, 3}));
        printTensor(source.copyWithZeroPadding(Shape{3, 5}));
        printTensor(source.copyWithPermutedDimensions(Permutation{1, 0}));
    }
}
