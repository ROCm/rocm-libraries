// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <vector>

#include "gtest/gtest.h"
#include "ck/ck.hpp"
#include "ck/library/utility/device_memory.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_elementwise_dynamic_vector_dims_impl.hpp"
#include "ck/tensor_operation/gpu/element/unary_element_wise_operation.hpp"
#include "ck/utility/dtype_complex.hpp"
#include "complex_test_data.hpp"

namespace {

using ck::complex_t;
using ck::index_t;
using ck::tensor_operation::element_wise::ComplexConjugate;

template <typename T, typename Op>
using Unary = ck::tensor_operation::device::DeviceElementwiseImpl<ck::Tuple<complex_t<T>>,
                                                                  ck::Tuple<complex_t<T>>,
                                                                  Op,
                                                                  2,   // NumDim
                                                                  256, // BlockSize
                                                                  64,  // M0PerBlock
                                                                  64,  // M1PerBlock
                                                                  4,   // M0PerThread
                                                                  4,   // M1PerThread
                                                                  ck::Sequence<1, 0>,
                                                                  ck::Sequence<1>,
                                                                  ck::Sequence<1>>;

// y = op(x) on the device, for x.size() numbers in rows of kRow.
constexpr index_t kRow = 13;

template <typename T, typename Op>
std::vector<complex_t<T>> run(const std::vector<complex_t<T>>& x, Op op)
{
    const std::size_t bytes = sizeof(complex_t<T>) * x.size();
    ck::DeviceMem x_dev(bytes), y_dev(bytes);
    x_dev.ToDevice(x.data());
    y_dev.SetZero();

    const std::array<index_t, 2> lengths = {static_cast<index_t>(x.size()) / kRow, kRow};
    const std::array<index_t, 2> strides = {kRow, 1};

    Unary<T, Op> device_op;
    auto arg = device_op.MakeArgumentPointer(
        lengths, {strides}, {strides}, {x_dev.GetDeviceBuffer()}, {y_dev.GetDeviceBuffer()}, op);
    EXPECT_TRUE(device_op.IsSupportedArgument(arg.get()));
    device_op.MakeInvokerPointer()->Run(arg.get(), StreamConfig{nullptr, false});

    std::vector<complex_t<T>> y(x.size());
    y_dev.FromDevice(y.data());
    return y;
}

// Every pair of special values as (real, imag): 13 x 13 numbers.
template <typename T>
std::vector<complex_t<T>> special_pairs()
{
    std::vector<complex_t<T>> x;
    for(T re : ck_complex_test::special_values<T>())
    {
        for(T im : ck_complex_test::special_values<T>())
        {
            x.push_back(complex_t<T>{re, im});
        }
    }
    return x;
}

template <typename T>
void expect_same(const complex_t<T>& y, const complex_t<T>& expected, std::size_t i)
{
    EXPECT_TRUE(ck_complex_test::same_part(y.real, expected.real) &&
                ck_complex_test::same_part(y.imag, expected.imag))
        << "element " << i << ": (" << y.real << ", " << y.imag << "), expected (" << expected.real
        << ", " << expected.imag << ")";
}

template <typename T>
class ComplexElementwise : public ::testing::Test
{
};

using ComponentTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(ComplexElementwise, ComponentTypes);

TYPED_TEST(ComplexElementwise, ConjugateChangesOnlyTheSignOfImag)
{
    const auto x = special_pairs<TypeParam>();
    const auto y = run(x, ComplexConjugate{});
    for(std::size_t i = 0; i < x.size(); ++i)
    {
        expect_same(y[i], complex_t<TypeParam>{x[i].real, -x[i].imag}, i);
    }
}

} // namespace
