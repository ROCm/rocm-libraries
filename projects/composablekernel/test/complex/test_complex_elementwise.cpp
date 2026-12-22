// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <cmath>
#include <limits>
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
using ck::tensor_operation::element_wise::ComplexScale;
using ck::tensor_operation::element_wise::Scale;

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

// An infinity in the sense of C (Annex G): one part is infinite, whatever the other part is.
template <typename T>
bool is_infinity(const complex_t<T>& z)
{
    return std::isinf(z.real) || std::isinf(z.imag);
}

template <typename T>
bool is_finite_and_not_zero(const complex_t<T>& z)
{
    return std::isfinite(z.real) && std::isfinite(z.imag) &&
           (std::fpclassify(z.real) != FP_ZERO || std::fpclassify(z.imag) != FP_ZERO);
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

// Worked out by hand: (1 + 2i) * (3 + 4i) = -5 + 10i and (1 + 2i) * (0 + 1i) = -2 + 1i.
TYPED_TEST(ComplexElementwise, ScaleByHand)
{
    using C = complex_t<TypeParam>;
    std::vector<C> x(2 * kRow, C{TypeParam{3}, TypeParam{4}});
    x[5]         = C{TypeParam{0}, TypeParam{1}};
    const auto y = run(x, ComplexScale<TypeParam>{C{TypeParam{1}, TypeParam{2}}});
    for(std::size_t i = 0; i < x.size(); ++i)
    {
        const C expected =
            i == 5 ? C{TypeParam{-2}, TypeParam{1}} : C{TypeParam{-5}, TypeParam{10}};
        expect_same(y[i], expected, i);
    }
}

// 1/3 and 1/7 have no exact float or double, so a factor that passes through float changes
// the result for double.
TYPED_TEST(ComplexElementwise, ScaleKeepsThePrecisionOfTheFactor)
{
    using C       = complex_t<TypeParam>;
    const C scale = C{TypeParam{1} / TypeParam{3}, TypeParam{-1} / TypeParam{7}};
    const auto x  = special_pairs<TypeParam>();
    const auto y  = run(x, ComplexScale<TypeParam>{scale});
    for(std::size_t i = 0; i < x.size(); ++i)
    {
        expect_same(y[i], scale * x[i], i);
    }
}

// A real factor multiplies each part: 2 * (inf + 1i) is (inf, 2), not (inf, NaN). The same
// holds for an infinite or NaN factor.
TYPED_TEST(ComplexElementwise, RealFactorMultipliesEachPart)
{
    const auto x    = special_pairs<TypeParam>();
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for(const float scale : {2.f, 0.f, -0.75f, inf, -inf, nan})
    {
        const auto y = run(x, Scale{scale});
        for(std::size_t i = 0; i < x.size(); ++i)
        {
            const TypeParam s = scale;
            expect_same(y[i], complex_t<TypeParam>{s * x[i].real, s * x[i].imag}, i);
        }
    }
}

// The kernel of the elementwise operation is not the kernel the multiplication of complex_t
// is tested in, so the special values go through it too: every special number as the factor,
// times every special number. 69 of the 169 factors have an infinite or NaN part.
//
// Two checks. The device gives the host's product in every part. And one rule of C (Annex G)
// holds without the host's product as the reference: an infinity times an infinity, or times
// a finite number other than zero, is an infinity. The textbook formula breaks this rule: for
// (inf + NaN i) * (1 + 0i) it returns (NaN, NaN).
TYPED_TEST(ComplexElementwise, ScaleBySpecialFactors)
{
    using C      = complex_t<TypeParam>;
    const auto x = special_pairs<TypeParam>();
    long differ = 0, lost_infinity = 0, must_be_infinity = 0;
    for(const C& scale : special_pairs<TypeParam>())
    {
        const auto y = run(x, ComplexScale<TypeParam>{scale});
        for(std::size_t i = 0; i < x.size(); ++i)
        {
            const C host    = scale * x[i];
            const bool same = ck_complex_test::same_part(y[i].real, host.real) &&
                              ck_complex_test::same_part(y[i].imag, host.imag);
            const bool rule =
                (is_infinity(scale) && (is_infinity(x[i]) || is_finite_and_not_zero(x[i]))) ||
                (is_infinity(x[i]) && is_finite_and_not_zero(scale));
            const bool lost = rule && !is_infinity(y[i]);
            if((!same || lost) && differ + lost_infinity < 5)
            {
                ADD_FAILURE() << "(" << scale.real << ", " << scale.imag << ") * (" << x[i].real
                              << ", " << x[i].imag << "): device (" << y[i].real << ", "
                              << y[i].imag << "), host (" << host.real << ", " << host.imag << ")"
                              << (lost ? ", must be an infinity" : "");
            }
            differ += same ? 0 : 1;
            lost_infinity += lost ? 1 : 0;
            must_be_infinity += rule ? 1 : 0;
        }
    }
    EXPECT_EQ(differ, 0);
    EXPECT_EQ(lost_infinity, 0);
    // Of the 169 special numbers 48 are infinities and 96 are finite and not zero.
    EXPECT_EQ(must_be_infinity, 48 * 48 + 2 * 48 * 96);
}

} // namespace
