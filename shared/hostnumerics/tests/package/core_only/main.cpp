// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <complex>
#include <vector>

#include <roc/hostnumerics/reshape_permutation.hpp>
#include <roc/hostnumerics/tensor.hpp>

#ifdef _OPENMP
#error "The installed Core target must not export OpenMP compile flags."
#endif

TEST(Package, CoreOnly) {
    using namespace roc::hostnumerics;
    constexpr ScalarConversionOptions conversion{IntegerRounding::TowardZero,
                                                 IntegerOverflow::ModuloWrap};
    const roc::hostnumerics::Tensor scalar{std::complex<float>{1.5f, -2.0f}};
    roc::hostnumerics::Tensor tensor(roc::hostnumerics::ScalarType::Float32, Shape{2, 3});
    roc::hostnumerics::Tensor mxTensor(roc::hostnumerics::ScalarType::Float4E2M1, Shape{8});
    const roc::hostnumerics::Tensor reshaped = tensor.reshapeSharingStorage(Shape{3, 2});
    const roc::hostnumerics::Tensor padded = tensor.copyWithZeroPadding(Shape{3, 4});
    const roc::hostnumerics::Tensor permuted =
        tensor.copyWithPermutedDimensions(roc::hostnumerics::Permutation{1, 0});
    tensor.permute(Permutation{1, 0}).select(0, 2).storeFrom({1}, 9.0f, conversion);
    EXPECT_EQ(tensor.loadAs<float>({1, 2}, conversion), 9.0f);
    EXPECT_EQ(permuted.loadAs<float>({2, 1}, conversion), 0.0f);
    roc::hostnumerics::Tensor scalarTensor(roc::hostnumerics::ScalarType::Float32, Shape{});
    scalarTensor.storeFrom({}, 2.0f, conversion);
    const roc::hostnumerics::Tensor broadcast = scalarTensor.broadcastTo(Shape{2, 3});
    const Shape shape{2, 3};
    const std::array<size_t, 2> coordinates{1, 2};
    EXPECT_TRUE((scalar.type() == roc::hostnumerics::ScalarType::ComplexFloat32 &&
                 scalar.item<std::complex<float>>(conversion) == std::complex<float>{1.5f, -2.0f} &&
                 tensor.shape().elementCount() == 6 && reshaped.shape() == Shape{3, 2} &&
                 padded.shape() == Shape{3, 4} && permuted.shape() == Shape{3, 2} &&
                 broadcast.shape() == Shape{2, 3} && broadcast.layout().stride(0) == 0 &&
                 broadcast.layout().stride(1) == 0 &&
                 broadcast.loadAs<float>({1, 2}, conversion) == 2.0f &&
                 roc::hostnumerics::broadcastShapes(Shape{2, 1}, Shape{1, 3}) == Shape{2, 3} &&
                 shape.linearIndexLastDimensionFastest(coordinates) == 5 &&
                 shape.coordinatesLastDimensionFastest(5) == std::vector<size_t>({1, 2}) &&
                 mxTensor.type() == roc::hostnumerics::ScalarType::Float4E2M1 &&
                 mxTensor.shape().elementCount() == 8));
}

TEST(Package, CoreCopy) {
    const auto transform = roc::hostnumerics::ReshapePermutation::tiled({2, 4}, {2, 2});
    const std::vector<int> input{0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<int> output(transform.physicalElementCount());
    roc::hostnumerics::copyWithReshapePermutation<int>(input, output, transform);
    EXPECT_EQ(output, (std::vector<int>{0, 1, 4, 5, 2, 3, 6, 7}));
}
