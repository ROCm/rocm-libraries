// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "ck/ck.hpp"
#include "ck/library/utility/device_memory.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_elementwise_dynamic_vector_dims_impl.hpp"
#include "ck/tensor_operation/gpu/element/binary_element_wise_operation.hpp"
#include "ck/utility/dtype_complex.hpp"
#include "complex_test_data.hpp"

namespace {

using ck::complex_t;
using ck::index_t;
using ck::tensor_operation::element_wise::Add;
using ck::tensor_operation::element_wise::Multiply;

template <typename T, typename Op>
using Binary =
    ck::tensor_operation::device::DeviceElementwiseImpl<ck::Tuple<complex_t<T>, complex_t<T>>,
                                                        ck::Tuple<complex_t<T>>,
                                                        Op,
                                                        2,   // NumDim
                                                        256, // BlockSize
                                                        64,  // M0PerBlock
                                                        64,  // M1PerBlock
                                                        4,   // M0PerThread
                                                        4,   // M1PerThread
                                                        ck::Sequence<1, 0>,
                                                        ck::Sequence<1, 1>,
                                                        ck::Sequence<1>>;

using Strides = std::array<index_t, 2>;

// Where the tensors of y = op(a, b) lie in their buffers.
struct Layout
{
    const char* name;
    std::array<index_t, 2> lengths;
    Strides a, b, y;
};

// How many numbers of a buffer lie from the first to the last element of the tensor.
std::size_t span(const std::array<index_t, 2>& lengths, const Strides& strides)
{
    return 1 +
           static_cast<std::size_t>((lengths[0] - 1) * strides[0] + (lengths[1] - 1) * strides[1]);
}

// What one launch left behind. The elements of y are in the order of a and b.
template <typename T>
struct Result
{
    std::vector<complex_t<T>> y;
    long changed_outside = 0; // numbers of the output buffer that are not elements of y
    long changed_inputs  = 0; // numbers of the buffers of a and b
};

// A store outside the tensor must show up. So each buffer has kGuard numbers before and after
// its tensor, and the guards and the padding between the elements are compared with what they
// held before the launch.
constexpr std::size_t kGuard = 32;

// y = op(a, b) on the device; a and b hold the elements row by row. With y_in_b the output is
// written into the buffer of b, as an update of b in place.
template <typename T, typename Op>
Result<T> run(const Layout& l,
              const std::vector<complex_t<T>>& a,
              const std::vector<complex_t<T>>& b,
              Op op,
              bool y_in_b = false)
{
    using C = complex_t<T>;
    const C filler{T{-7}, T{-7}};
    const auto at = [&](const Strides& s, index_t i, index_t j) {
        return kGuard + static_cast<std::size_t>(i * s[0] + j * s[1]);
    };
    const auto place = [&](const std::vector<C>* elements, const Strides& s) {
        std::vector<C> buffer(span(l.lengths, s) + 2 * kGuard, filler);
        for(index_t i = 0; elements != nullptr && i < l.lengths[0]; ++i)
        {
            for(index_t j = 0; j < l.lengths[1]; ++j)
            {
                buffer[at(s, i, j)] = (*elements)[static_cast<std::size_t>(i * l.lengths[1] + j)];
            }
        }
        return buffer;
    };
    const std::vector<C> a_before = place(&a, l.a);
    const std::vector<C> b_before = place(&b, l.b);
    const std::vector<C> y_before = y_in_b ? b_before : place(nullptr, l.y);

    ck::DeviceMem a_dev(sizeof(C) * a_before.size());
    ck::DeviceMem b_dev(sizeof(C) * b_before.size());
    ck::DeviceMem y_dev(sizeof(C) * y_before.size());
    a_dev.ToDevice(a_before.data());
    b_dev.ToDevice(b_before.data());
    y_dev.ToDevice(y_before.data());
    C* p_a = static_cast<C*>(a_dev.GetDeviceBuffer()) + kGuard;
    C* p_b = static_cast<C*>(b_dev.GetDeviceBuffer()) + kGuard;
    C* p_y = y_in_b ? p_b : static_cast<C*>(y_dev.GetDeviceBuffer()) + kGuard;

    Result<T> result;
    Binary<T, Op> device_op;
    auto arg = device_op.MakeArgumentPointer(l.lengths, {l.a, l.b}, {l.y}, {p_a, p_b}, {p_y}, op);
    EXPECT_TRUE(device_op.IsSupportedArgument(arg.get())) << l.name;
    device_op.MakeInvokerPointer()->Run(arg.get(), StreamConfig{nullptr, false});

    std::vector<C> a_after(a_before.size()), b_after(b_before.size()), y_after(y_before.size());
    a_dev.FromDevice(a_after.data());
    b_dev.FromDevice(b_after.data());
    (y_in_b ? b_dev : y_dev).FromDevice(y_after.data());

    std::vector<bool> is_element(y_after.size(), false);
    for(index_t i = 0; i < l.lengths[0]; ++i)
    {
        for(index_t j = 0; j < l.lengths[1]; ++j)
        {
            is_element[at(l.y, i, j)] = true;
            result.y.push_back(y_after[at(l.y, i, j)]);
        }
    }
    for(std::size_t k = 0; k < y_after.size(); ++k)
    {
        const bool same = ck_complex_test::same_bits(y_after[k], y_before[k]);
        result.changed_outside += !is_element[k] && !same ? 1 : 0;
    }
    for(std::size_t k = 0; k < a_after.size(); ++k)
    {
        result.changed_inputs += ck_complex_test::same_bits(a_after[k], a_before[k]) ? 0 : 1;
    }
    for(std::size_t k = 0; !y_in_b && k < b_after.size(); ++k)
    {
        result.changed_inputs += ck_complex_test::same_bits(b_after[k], b_before[k]) ? 0 : 1;
    }
    return result;
}

// Every element is expected(a, b), nothing else in the output buffer changed, and the inputs
// are as they were.
template <typename T, typename Expected>
void expect_result(const Result<T>& result,
                   const std::vector<complex_t<T>>& a,
                   const std::vector<complex_t<T>>& b,
                   Expected expected,
                   const char* name)
{
    ASSERT_EQ(result.y.size(), a.size()) << name;
    long wrong = 0;
    for(std::size_t i = 0; i < a.size(); ++i)
    {
        const complex_t<T> e = expected(a[i], b[i]);
        const complex_t<T> y = result.y[i];
        if(ck_complex_test::same_part(y.real, e.real) && ck_complex_test::same_part(y.imag, e.imag))
        {
            continue;
        }
        if(++wrong <= 5)
        {
            ADD_FAILURE() << name << ", element " << i << ": (" << a[i].real << ", " << a[i].imag
                          << ") and (" << b[i].real << ", " << b[i].imag << ") give (" << y.real
                          << ", " << y.imag << "), expected (" << e.real << ", " << e.imag << ")";
        }
    }
    EXPECT_EQ(wrong, 0) << name << ": of " << a.size() << " elements";
    EXPECT_EQ(result.changed_outside, 0) << name;
    EXPECT_EQ(result.changed_inputs, 0) << name;
}

// The sum by its definition, without operator+ of complex_t.
template <typename T>
complex_t<T> sum_of_parts(const complex_t<T>& a, const complex_t<T>& b)
{
    return complex_t<T>{a.real + b.real, a.imag + b.imag};
}

template <typename T>
complex_t<T> host_product(const complex_t<T>& a, const complex_t<T>& b)
{
    return a * b;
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

// |got - (a * b + c * d)| in units of u * |a * b + c * d|, with u = 2^-24 for float and 2^-53
// for double. The exact value is held as a sum of doubles: the two products, their rounding
// errors (from fma) and the rounding errors of the additions. Exact while nothing underflows.
template <typename T>
double error_in_u(T got, T a, T b, T c, T d)
{
    const double u  = std::ldexp(1.0, -std::numeric_limits<T>::digits);
    const double da = static_cast<double>(a), db = static_cast<double>(b);
    const double dc = static_cast<double>(c), dd = static_cast<double>(d);
    const double p1 = da * db, e1 = std::fma(da, db, -p1);
    const double p2 = dc * dd, e2 = std::fma(dc, dd, -p2);
    const auto two_sum = [](double x, double y, double& error) {
        const double s = x + y, t = s - x;
        error = (x - (s - t)) + (y - t);
        return s;
    };
    double es = 0, r1 = 0, r2 = 0;
    const double s    = two_sum(p1, p2, es);
    const double t1   = two_sum(es, e1, r1);
    const double t2   = two_sum(t1, e2, r2);
    const double diff = ((static_cast<double>(got) - s) - t2) - (r1 + r2);
    const double size = std::fabs(s + t2);
    return std::fabs(diff) / (u * size);
}

template <typename T>
class ComplexElementwiseBinary : public ::testing::Test
{
};

using ComponentTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(ComplexElementwiseBinary, ComponentTypes);

// Worked out by hand, with a = 1 + 2i:
//   b        a + b     a * b
//   3 + 4i   4 + 6i    -5 + 10i
//   0 + 1i   1 + 3i    -2 +  1i
//  -1 + 0i   0 + 2i    -1 -  2i
//   2 - 1i   3 + 1i     4 +  3i
TYPED_TEST(ComplexElementwiseBinary, ByHand)
{
    using C = complex_t<TypeParam>;
    const Layout l{"2 x 2", {2, 2}, {2, 1}, {2, 1}, {2, 1}};
    const std::vector<C> a(4, C{1, 2});
    const std::vector<C> b        = {C{3, 4}, C{0, 1}, C{-1, 0}, C{2, -1}};
    const std::vector<C> sums     = {C{4, 6}, C{1, 3}, C{0, 2}, C{3, 1}};
    const std::vector<C> products = {C{-5, 10}, C{-2, 1}, C{-1, -2}, C{4, 3}};
    const auto added              = run<TypeParam>(l, a, b, Add{});
    const auto multiplied         = run<TypeParam>(l, a, b, Multiply{});
    for(std::size_t i = 0; i < 4; ++i)
    {
        EXPECT_TRUE(ck_complex_test::same_bits(added.y[i], sums[i])) << "sum " << i;
        EXPECT_TRUE(ck_complex_test::same_bits(multiplied.y[i], products[i])) << "product " << i;
    }
}

template <typename T>
struct Operands
{
    std::vector<complex_t<T>> a, b;
};

// Every special number with every special number: 169 x 169 pairs in one launch, on a tensor
// of 3 x 3 blocks.
template <typename T>
Operands<T> special_operands()
{
    std::vector<complex_t<T>> numbers;
    for(T re : ck_complex_test::special_values<T>())
    {
        for(T im : ck_complex_test::special_values<T>())
        {
            numbers.push_back(complex_t<T>{re, im});
        }
    }
    Operands<T> pairs;
    for(const auto& x : numbers)
    {
        for(const auto& y : numbers)
        {
            pairs.a.push_back(x);
            pairs.b.push_back(y);
        }
    }
    return pairs;
}

constexpr Layout kAllPairs{"169 x 169", {169, 169}, {169, 1}, {169, 1}, {169, 1}};

TYPED_TEST(ComplexElementwiseBinary, AddSpecialValues)
{
    const auto [a, b] = special_operands<TypeParam>();
    expect_result(run<TypeParam>(kAllPairs, a, b, Add{}), a, b, sum_of_parts<TypeParam>, "Add");
}

// Two checks. The device gives the host's product in every part: the sign of zero, overflow
// and the infinities. And one rule of C (Annex G) holds without the host's product as the
// reference: an infinity times an infinity, or times a finite number other than zero, is an
// infinity. The textbook formula breaks this rule: for (inf + NaN i) * (1 + 0i) it returns
// (NaN, NaN).
TYPED_TEST(ComplexElementwiseBinary, MultiplySpecialValues)
{
    const auto [a, b] = special_operands<TypeParam>();
    const auto result = run<TypeParam>(kAllPairs, a, b, Multiply{});
    expect_result(result, a, b, host_product<TypeParam>, "Multiply");

    long lost_infinity = 0, must_be_infinity = 0;
    for(std::size_t i = 0; i < a.size(); ++i)
    {
        const bool rule =
            (is_infinity(a[i]) && (is_infinity(b[i]) || is_finite_and_not_zero(b[i]))) ||
            (is_infinity(b[i]) && is_finite_and_not_zero(a[i]));
        must_be_infinity += rule ? 1 : 0;
        lost_infinity += rule && !is_infinity(result.y[i]) ? 1 : 0;
    }
    EXPECT_EQ(lost_infinity, 0);
    // Of the 169 special numbers 48 are infinities and 96 are finite and not zero.
    EXPECT_EQ(must_be_infinity, 48 * 48 + 2 * 48 * 96);
}

// Products where one part cancels: a.real * b.real and a.imag * b.imag agree in the upper half
// of their digits, in every second pair for the imaginary part. The textbook formula loses
// those digits; Kahan's form, which complex_t uses, keeps each part within 2 u of the exact
// value (Jeannerod, Louvet and Muller, 2013). The exact value does not come from complex_t.
TYPED_TEST(ComplexElementwiseBinary, MultiplyKeepsCancellingProducts)
{
    using T = TypeParam;
    using C = complex_t<T>;
    const Layout l{"64 x 64", {64, 64}, {64, 1}, {64, 1}, {64, 1}};
    std::mt19937_64 gen(20261222);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    const auto part = [&] { // in [0.5, 1) or (-1, -0.5]
        const double v = uniform(gen);
        return static_cast<T>(v >= 0 ? 0.5 + v / 2 : -0.5 + v / 2);
    };
    const double half_digits = std::ldexp(1.0, -std::numeric_limits<T>::digits / 2);
    std::vector<C> a, b;
    for(int i = 0; i < 64 * 64; ++i)
    {
        const C x{part(), part()};
        const T shift = static_cast<T>(1.0 + uniform(gen) * half_digits);
        const T re    = part();
        // i even: x.real * re is close to x.imag * im; i odd: x.real * im is close to
        // -x.imag * re.
        const T im = i % 2 == 0 ? x.real * re / x.imag * shift : -x.imag * re / x.real * shift;
        a.push_back(x);
        b.push_back(C{re, im});
    }
    const auto result = run<T>(l, a, b, Multiply{});
    ASSERT_EQ(result.y.size(), a.size());
    double device_worst = 0, textbook_worst = 0;
    for(std::size_t i = 0; i < a.size(); ++i)
    {
        const T ac = a[i].real * b[i].real, bd = a[i].imag * b[i].imag;
        const T ad = a[i].real * b[i].imag, bc = a[i].imag * b[i].real;
        const T textbook_real = ac - bd, textbook_imag = ad + bc;
        const auto real_error = [&](T got) {
            return error_in_u<T>(got, a[i].real, b[i].real, -a[i].imag, b[i].imag);
        };
        const auto imag_error = [&](T got) {
            return error_in_u<T>(got, a[i].real, b[i].imag, a[i].imag, b[i].real);
        };
        device_worst =
            std::max({device_worst, real_error(result.y[i].real), imag_error(result.y[i].imag)});
        textbook_worst =
            std::max({textbook_worst, real_error(textbook_real), imag_error(textbook_imag)});
    }
    EXPECT_LE(device_worst, 2.0) << "in units of u";
    // The data must be able to tell the two formulas apart.
    EXPECT_GT(textbook_worst, 100.0) << "in units of u";
    EXPECT_EQ(result.changed_outside, 0);
    EXPECT_EQ(result.changed_inputs, 0);
}

// Distinct numbers with inexact products, so that an element read or written at a wrong place
// shows up.
template <typename T>
std::vector<complex_t<T>> numbers(std::size_t n, int seed)
{
    std::vector<complex_t<T>> v;
    for(std::size_t k = 0; k < n; ++k)
    {
        const T x = static_cast<T>(k + 1);
        v.push_back(complex_t<T>{x / static_cast<T>(2 + seed), -x / static_cast<T>(6 + seed)});
    }
    return v;
}

// The operands and the output each have a layout of their own: padded rows, a transposed
// operand, a transposed output, and tensors of several blocks.
TYPED_TEST(ComplexElementwiseBinary, Layouts)
{
    using T                           = TypeParam;
    const std::vector<Layout> layouts = {
        {"second operand transposed, 70 x 70", {70, 70}, {70, 1}, {1, 70}, {70, 1}},
        {"padded rows, 13 x 13", {13, 13}, {16, 1}, {15, 1}, {17, 1}},
        {"output transposed, 129 x 65", {129, 65}, {67, 1}, {65, 1}, {1, 131}},
        {"one element", {1, 1}, {1, 1}, {1, 1}, {1, 1}},
    };
    for(const Layout& l : layouts)
    {
        const auto n = static_cast<std::size_t>(l.lengths[0] * l.lengths[1]);
        const auto a = numbers<T>(n, 1), b = numbers<T>(n, 5);
        expect_result(run<T>(l, a, b, Add{}), a, b, sum_of_parts<T>, l.name);
        expect_result(run<T>(l, a, b, Multiply{}), a, b, host_product<T>, l.name);
    }
}

// b = op(a, b): the output is the buffer of the second operand.
TYPED_TEST(ComplexElementwiseBinary, OutputInTheSecondOperand)
{
    using T                           = TypeParam;
    const std::vector<Layout> layouts = {
        {"in place, 70 x 70", {70, 70}, {70, 1}, {70, 1}, {70, 1}},
        {"in place, first operand transposed, 70 x 70", {70, 70}, {1, 70}, {70, 1}, {70, 1}},
        {"in place, padded rows, 13 x 13", {13, 13}, {16, 1}, {17, 1}, {17, 1}},
    };
    for(const Layout& l : layouts)
    {
        const auto n = static_cast<std::size_t>(l.lengths[0] * l.lengths[1]);
        const auto a = numbers<T>(n, 1), b = numbers<T>(n, 5);
        expect_result(run<T>(l, a, b, Add{}, true), a, b, sum_of_parts<T>, l.name);
        expect_result(run<T>(l, a, b, Multiply{}, true), a, b, host_product<T>, l.name);
    }
}

} // namespace
