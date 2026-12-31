// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "ck/ck.hpp"
#include "ck/utility/dtype_complex.hpp"
#include "ck/library/utility/device_memory.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_complex_elementwise_utils.hpp"
#include "complex_test_data.hpp"

namespace {

using ck::complex_t;
using ck::tensor_operation::device::complex_elementwise_load_width;
using ck::tensor_operation::device::complex_elementwise_store_width;
using ck::tensor_operation::device::ComplexElementwisePlan;
using ck::tensor_operation::device::launch_complex_elementwise;
using ck::tensor_operation::device::make_complex_elementwise_plan;
using ck::tensor_operation::element_wise::ComplexExpand;
using ck_complex_test::same_bits;
using ck_complex_test::same_part;
using ck_complex_test::special_values;

template <typename T>
class ComplexExpandOperator : public ::testing::Test
{
};

using ComponentTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(ComplexExpandOperator, ComponentTypes);

// alpha = 2 + i and b = 3 + 4i, worked out by hand:
//   alpha * b       = (2*3 - 1*4) + (2*4 + 1*3)i = 2 + 11i
//   alpha * conj(b) = (2*3 + 1*4) + (-2*4 + 1*3)i = 10 - 5i
TYPED_TEST(ComplexExpandOperator, RowsWorkedOutByHand)
{
    using T = TypeParam;
    using C = complex_t<T>;
    const C alpha{T{2}, T{1}};
    const C b{T{3}, T{4}};
    C row0, row1;

    // A as it is: conj(t) and i * conj(t).
    ComplexExpand<T>{alpha, false, false}(row0, row1, b);
    EXPECT_TRUE(same_bits(row0, C{T{2}, T{-11}}));
    EXPECT_TRUE(same_bits(row1, C{T{11}, T{2}}));

    // conj(A): t and -i * t.
    ComplexExpand<T>{alpha, true, false}(row0, row1, b);
    EXPECT_TRUE(same_bits(row0, C{T{2}, T{11}}));
    EXPECT_TRUE(same_bits(row1, C{T{11}, T{-2}}));

    // conj(B), A as it is.
    ComplexExpand<T>{alpha, false, true}(row0, row1, b);
    EXPECT_TRUE(same_bits(row0, C{T{10}, T{5}}));
    EXPECT_TRUE(same_bits(row1, C{T{-5}, T{10}}));

    // conj(B) and conj(A).
    ComplexExpand<T>{alpha, true, true}(row0, row1, b);
    EXPECT_TRUE(same_bits(row0, C{T{10}, T{-5}}));
    EXPECT_TRUE(same_bits(row1, C{T{-5}, T{-10}}));
}

// What the rows are for: the real pair (real, imag) of a, multiplied with row q, is part q of
// the complex product opA(a) * alpha * opB(b). Small integers, so every result is exact, and the
// expected product is written out in integers.
TYPED_TEST(ComplexExpandOperator, RowsGiveTheComplexProduct)
{
    using T  = TypeParam;
    using C  = complex_t<T>;
    long bad = 0;
    for(int conj = 0; conj < 4; ++conj)
    {
        const bool conj_a = (conj & 1) != 0, conj_b = (conj & 2) != 0;
        for(int i = 0; i < 6 * 6 * 6 * 6 * 6 * 6; ++i)
        {
            // Six digits of i in base 6, each moved to -3 ... 2.
            int d[6], r = i;
            for(int& x : d)
            {
                x = r % 6 - 3;
                r /= 6;
            }
            const int ar = d[0], ai = conj_a ? -d[1] : d[1];
            const int br = d[2], bi = conj_b ? -d[3] : d[3];
            const int tr = d[4] * br - d[5] * bi, ti = d[4] * bi + d[5] * br; // alpha * opB(b)
            const int re = ar * tr - ai * ti, im = ar * ti + ai * tr;         // opA(a) * t

            C row0, row1;
            ComplexExpand<T>{C{T(d[4]), T(d[5])}, conj_a, conj_b}(row0, row1, C{T(d[2]), T(d[3])});
            const T a_real = T(d[0]), a_imag = T(d[1]); // a as it is stored
            const C got{a_real * row0.real + a_imag * row0.imag,
                        a_real * row1.real + a_imag * row1.imag};
            bad += got == C{T(re), T(im)} ? 0 : 1;
        }
    }
    EXPECT_EQ(bad, 0);
}

using Modes = std::vector<std::int64_t>;

// The plan as lists, outermost mode first.
struct PlanLists
{
    Modes len, in, out;
    bool operator==(const PlanLists&) const = default;
};

PlanLists lists(const ComplexElementwisePlan& p)
{
    PlanLists l;
    for(int d = 0; d < p.nd; ++d)
    {
        l.len.push_back(p.len[d]);
        l.in.push_back(p.in[d]);
        l.out.push_back(p.out[d]);
    }
    return l;
}

TEST(ComplexElementwisePlanTest, ContiguousTensorIsOneMode)
{
    ComplexElementwisePlan p;
    ASSERT_TRUE(make_complex_elementwise_plan({4, 5, 6}, {30, 6, 1}, {30, 6, 1}, p));
    EXPECT_EQ(lists(p), (PlanLists{{120}, {1}, {1}}));
    EXPECT_EQ(p.total, 120);
}

// Column-major input, row-major output: the two modes are neighbours in the output only.
TEST(ComplexElementwisePlanTest, TransposeKeepsBothModes)
{
    ComplexElementwisePlan p;
    ASSERT_TRUE(make_complex_elementwise_plan({4, 6}, {1, 4}, {6, 1}, p));
    EXPECT_EQ(lists(p), (PlanLists{{4, 6}, {1, 4}, {6, 1}}));
    EXPECT_EQ(p.total, 24);
}

// Rows of 6 numbers that are 8 apart in the input: a row doesn't continue into the next one.
TEST(ComplexElementwisePlanTest, PaddedInputKeepsBothModes)
{
    ComplexElementwisePlan p;
    ASSERT_TRUE(make_complex_elementwise_plan({4, 6}, {8, 1}, {6, 1}, p));
    EXPECT_EQ(lists(p), (PlanLists{{4, 6}, {8, 1}, {6, 1}}));
}

// The two inner modes merge (4 * 3 numbers, contiguous in both); the outer one has padding in
// the output (stride 24 for 12 numbers) and stays.
TEST(ComplexElementwisePlanTest, MergesOnlyModesThatContinue)
{
    ComplexElementwisePlan p;
    ASSERT_TRUE(make_complex_elementwise_plan({2, 3, 4}, {12, 4, 1}, {24, 4, 1}, p));
    EXPECT_EQ(lists(p), (PlanLists{{2, 12}, {12, 1}, {24, 1}}));
    EXPECT_EQ(p.total, 24);

    // The same modes given in another order.
    ComplexElementwisePlan q;
    ASSERT_TRUE(make_complex_elementwise_plan({4, 2, 3}, {1, 12, 4}, {1, 24, 4}, q));
    EXPECT_EQ(lists(q), lists(p));
}

TEST(ComplexElementwisePlanTest, DropsModesOfLengthOne)
{
    ComplexElementwisePlan p;
    ASSERT_TRUE(make_complex_elementwise_plan({1, 5, 1}, {7, 1, 9}, {3, 1, 2}, p));
    EXPECT_EQ(lists(p), (PlanLists{{5}, {1}, {1}}));

    // Strides of such modes are not looked at.
    ASSERT_TRUE(make_complex_elementwise_plan({1, 1}, {0, -3}, {0, 0}, p));
    EXPECT_EQ(lists(p), (PlanLists{{1}, {1}, {1}}));
    EXPECT_EQ(p.total, 1);

    ASSERT_TRUE(make_complex_elementwise_plan({}, {}, {}, p));
    EXPECT_EQ(p.total, 1);
}

TEST(ComplexElementwisePlanTest, EmptyTensor)
{
    ComplexElementwisePlan p;
    ASSERT_TRUE(make_complex_elementwise_plan({3, 0}, {1, 3}, {1, 3}, p));
    EXPECT_EQ(p.total, 0);
}

// Modes of length 2, row-major in the output and column-major in the input: no two of them
// merge. 12 are the most the plan holds.
TEST(ComplexElementwisePlanTest, TwelveModesAtMost)
{
    for(const int n : {12, 13})
    {
        Modes len(n, 2), in(n), out(n);
        for(int d = 0; d < n; ++d)
        {
            in[d]  = std::int64_t{1} << d;
            out[d] = std::int64_t{1} << (n - 1 - d);
        }
        ComplexElementwisePlan p;
        EXPECT_EQ(make_complex_elementwise_plan(len, in, out, p), n == 12);
        if(n == 12)
        {
            EXPECT_EQ(p.nd, 12);
            EXPECT_EQ(lists(p), (PlanLists{len, in, out}));
        }
    }
}

TEST(ComplexElementwisePlanTest, RefusesWhatTheKernelCantRun)
{
    const std::int64_t k = std::int64_t{1} << 15;
    ComplexElementwisePlan p;
    p.total = 77; // a refused layout leaves the plan as it was

    // 2^30 numbers fit, 2^31 don't.
    ComplexElementwisePlan big;
    EXPECT_TRUE(make_complex_elementwise_plan({k, k}, {k, 1}, {k, 1}, big));
    EXPECT_FALSE(make_complex_elementwise_plan({2 * k, k}, {k, 1}, {k, 1}, p));
    // The last number of the input is at 3 * 2^30 + 1, above the largest index.
    EXPECT_FALSE(make_complex_elementwise_plan({4, 2}, {k * k, 1}, {2, 1}, p));
    // The same in the output.
    EXPECT_FALSE(make_complex_elementwise_plan({4, 2}, {2, 1}, {k * k, 1}, p));
    // A stride that is no index at all.
    EXPECT_FALSE(make_complex_elementwise_plan({2, 2}, {4 * k * k, 1}, {2, 1}, p));
    // Strides below 1.
    EXPECT_FALSE(make_complex_elementwise_plan({2, 2}, {0, 1}, {2, 1}, p));
    EXPECT_FALSE(make_complex_elementwise_plan({2, 2}, {2, 1}, {2, -1}, p));
    // A negative length, and lists of different lengths.
    EXPECT_FALSE(make_complex_elementwise_plan({2, -2}, {2, 1}, {2, 1}, p));
    EXPECT_FALSE(make_complex_elementwise_plan({2, 2}, {2}, {2, 1}, p));
    EXPECT_EQ(p.total, 77);
}

// Output strides with which two elements can be at one place: two threads would write it.
TEST(ComplexElementwisePlanTest, RefusesOutputsAtOnePlace)
{
    ComplexElementwisePlan p;
    p.total = 77; // a refused layout leaves the plan as it was

    // Both modes step by 1: elements (0, 1) and (1, 0) are at place 1.
    EXPECT_FALSE(make_complex_elementwise_plan({2, 2}, {2, 1}, {1, 1}, p));
    // Rows of 4 numbers that are 3 apart: the last of a row is the first of the next.
    EXPECT_FALSE(make_complex_elementwise_plan({3, 4}, {4, 1}, {3, 1}, p));
    // The same inside a mode that has room.
    EXPECT_FALSE(make_complex_elementwise_plan({2, 3, 4}, {12, 4, 1}, {100, 3, 1}, p));
    // Refused too, though the four elements are at 0, 2, 3 and 5: the rule is that a stride
    // is at least the length times the stride of the next mode inside it, and 3 < 2 * 2.
    EXPECT_FALSE(make_complex_elementwise_plan({2, 2}, {2, 1}, {3, 2}, p));
    EXPECT_EQ(p.total, 77);

    // The input is only read, so there it is allowed.
    EXPECT_TRUE(make_complex_elementwise_plan({2, 2}, {1, 1}, {2, 1}, p));
    EXPECT_EQ(p.total, 4);
}

// One expansion on the device, checked against a plain loop on the host.
struct ExpandCase
{
    Modes len, in, out;               // the modes of B, the strides of B and of the two rows
    std::int64_t in_offset   = 0;     // B starts this many numbers into its buffer
    std::int64_t row1_offset = -1;    // row 1 starts here in the buffer of row 0; -1: own buffer
    int conj_cases           = 4;     // how many of the four conjugation cases to run
    int width_f32 = 0, width_f64 = 0; // numbers per load the kernel must use; 0: not checked
};

// The numbers a tensor with these lengths and strides spans, from its first to its last.
std::int64_t span(const Modes& len, const Modes& stride)
{
    std::int64_t s = 1;
    for(std::size_t d = 0; d < len.size(); ++d)
    {
        if(len[d] == 0)
        {
            return 0;
        }
        s += (len[d] - 1) * stride[d];
    }
    return s;
}

// Every complex number with special parts: 13 * 13 of them.
template <typename T>
std::vector<complex_t<T>> special_numbers()
{
    std::vector<complex_t<T>> c;
    for(const T re : special_values<T>())
    {
        for(const T im : special_values<T>())
        {
            c.push_back(complex_t<T>{re, im});
        }
    }
    return c;
}

// With `values`, B is filled with them, again and again, in place of the small numbers.
template <typename T>
void check_expand(const ExpandCase& t,
                  const complex_t<T>& alpha               = complex_t<T>{T{2}, T{-3}},
                  const std::vector<complex_t<T>>& values = {})
{
    using C = complex_t<T>;
    const C untouched{T{-77}, T{77}};
    const std::int64_t in_size   = t.in_offset + span(t.len, t.in) + 3;
    const std::int64_t rows_span = span(t.len, t.out);
    const bool one_buffer        = t.row1_offset >= 0;
    const std::int64_t out_size  = rows_span + (one_buffer ? t.row1_offset : 0) + 3;

    // Different numbers everywhere, small enough that every product is exact.
    std::vector<C> b(static_cast<std::size_t>(in_size));
    for(std::size_t i = 0; i < b.size(); ++i)
    {
        b[i] = C{static_cast<T>(i + 1), static_cast<T>(static_cast<int>(i % 61) - 30)};
        if(!values.empty())
        {
            b[i] = values[i % values.size()];
        }
    }

    ComplexElementwisePlan plan;
    ASSERT_TRUE(make_complex_elementwise_plan(t.len, t.in, t.out, plan));

    ck::DeviceMem b_dev(sizeof(C) * b.size());
    ck::DeviceMem y0_dev(sizeof(C) * static_cast<std::size_t>(out_size));
    ck::DeviceMem y1_dev(sizeof(C) * static_cast<std::size_t>(out_size));
    b_dev.ToDevice(b.data());
    const C* x_ptr = static_cast<const C*>(b_dev.GetDeviceBuffer()) + t.in_offset;
    C* y0_ptr      = static_cast<C*>(y0_dev.GetDeviceBuffer());
    C* y1_ptr = one_buffer ? y0_ptr + t.row1_offset : static_cast<C*>(y1_dev.GetDeviceBuffer());

    if(const int width = sizeof(T) == 4 ? t.width_f32 : t.width_f64; width != 0)
    {
        EXPECT_EQ(complex_elementwise_load_width(plan, x_ptr, y0_ptr, y1_ptr), width);
    }

    for(int conj = 0; conj < t.conj_cases; ++conj)
    {
        const ComplexExpand<T> op{alpha, (conj & 1) != 0, (conj & 2) != 0};

        // Expected: every element of B, found by counting through its modes.
        std::vector<C> e0(static_cast<std::size_t>(out_size), untouched), e1 = e0;
        std::vector<C>& rows1         = one_buffer ? e0 : e1;
        const std::int64_t rows1_base = one_buffer ? t.row1_offset : 0;
        std::int64_t count            = span(t.len, t.in) == 0 ? 0 : 1;
        for(const std::int64_t l : t.len)
        {
            count *= l;
        }
        Modes idx(t.len.size(), 0);
        for(std::int64_t n = 0; n < count; ++n)
        {
            std::int64_t ix = t.in_offset, iy = 0;
            for(std::size_t d = 0; d < idx.size(); ++d)
            {
                ix += idx[d] * t.in[d];
                iy += idx[d] * t.out[d];
            }
            op(e0[static_cast<std::size_t>(iy)],
               rows1[static_cast<std::size_t>(rows1_base + iy)],
               b[static_cast<std::size_t>(ix)]);
            for(std::size_t d = idx.size(); d-- > 0;)
            {
                if(++idx[d] < t.len[d])
                {
                    break;
                }
                idx[d] = 0;
            }
        }

        std::vector<C> y0(e0.size(), untouched), y1 = y0;
        y0_dev.ToDevice(y0.data());
        y1_dev.ToDevice(y1.data());
        launch_complex_elementwise(StreamConfig{nullptr, false}, plan, x_ptr, y0_ptr, y1_ptr, op);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        y0_dev.FromDevice(y0.data());
        y1_dev.FromDevice(y1.data());

        long bad = 0;
        for(std::size_t i = 0; i < e0.size(); ++i)
        {
            const bool ok0 = same_part(y0[i].real, e0[i].real) && same_part(y0[i].imag, e0[i].imag);
            const bool ok1 = same_part(y1[i].real, e1[i].real) && same_part(y1[i].imag, e1[i].imag);
            if(!(ok0 && ok1) && bad++ < 5)
            {
                const C& got  = ok0 ? y1[i] : y0[i];
                const C& want = ok0 ? e1[i] : e0[i];
                ADD_FAILURE() << "conjugation case " << conj << ", buffer of row " << (ok0 ? 1 : 0)
                              << ", element " << i << ": device (" << got.real << ", " << got.imag
                              << "), expected (" << want.real << ", " << want.imag << ")";
            }
        }
        EXPECT_EQ(bad, 0) << "conjugation case " << conj;
    }
}

// The width, from made-up pointers: 0x1000 is aligned to 16 bytes, 0x1008 is not.
TYPED_TEST(ComplexExpandOperator, LoadWidth)
{
    using C          = complex_t<TypeParam>;
    const int V      = sizeof(TypeParam) == 4 ? 4 : 2;
    const auto at    = [](std::uintptr_t address) { return reinterpret_cast<const C*>(address); };
    const auto width = [&](const Modes& len,
                           const Modes& in,
                           const Modes& out,
                           std::uintptr_t x  = 0x1000,
                           std::uintptr_t y0 = 0x2000,
                           std::uintptr_t y1 = 0x3000) {
        ComplexElementwisePlan p;
        EXPECT_TRUE(make_complex_elementwise_plan(len, in, out, p));
        return complex_elementwise_load_width(p, at(x), at(y0), at(y1));
    };
    EXPECT_EQ(width({6, 8}, {8, 1}, {8, 1}), V);   // contiguous
    EXPECT_EQ(width({6, 8}, {12, 1}, {16, 1}), V); // padded by multiples of the width
    EXPECT_EQ(width({6, 8}, {12, 1}, {8, 1}), V);  // B padded only
    EXPECT_EQ(width({6, 8}, {9, 1}, {8, 1}), 1);   // a row of B starts between two loads
    EXPECT_EQ(width({6, 8}, {8, 1}, {9, 1}), 1);   // the same in the output
    EXPECT_EQ(width({6, 9}, {12, 1}, {12, 1}), 1); // 9 numbers don't fill whole loads
    EXPECT_EQ(width({6, 8}, {1, 6}, {8, 1}), 1);   // B column-major
    EXPECT_EQ(width({6, 8}, {16, 2}, {8, 1}), 1);  // every second number of B
    if(sizeof(TypeParam) == 4)
    {
        EXPECT_EQ(width({6, 8}, {8, 1}, {8, 1}, 0x1008), 1); // each pointer in turn
        EXPECT_EQ(width({6, 8}, {8, 1}, {8, 1}, 0x1000, 0x2008), 1);
        EXPECT_EQ(width({6, 8}, {8, 1}, {8, 1}, 0x1000, 0x2000, 0x3008), 1);
    }
}

// The outputs alone decide the width of the stores: any layout of the input is allowed.
TYPED_TEST(ComplexExpandOperator, StoreWidth)
{
    using C          = complex_t<TypeParam>;
    const int V      = sizeof(TypeParam) == 4 ? 4 : 2;
    const auto at    = [](std::uintptr_t address) { return reinterpret_cast<const C*>(address); };
    const auto width = [&](const Modes& len,
                           const Modes& in,
                           const Modes& out,
                           std::uintptr_t y0 = 0x2000,
                           std::uintptr_t y1 = 0x3000) {
        ComplexElementwisePlan p;
        EXPECT_TRUE(make_complex_elementwise_plan(len, in, out, p));
        return complex_elementwise_store_width(p, at(y0), at(y1));
    };
    EXPECT_EQ(width({6, 8}, {8, 1}, {8, 1}), V);  // contiguous
    EXPECT_EQ(width({6, 8}, {1, 6}, {8, 1}), V);  // B column-major
    EXPECT_EQ(width({6, 8}, {9, 1}, {8, 1}), V);  // rows of B at odd places
    EXPECT_EQ(width({6, 8}, {1, 6}, {16, 1}), V); // output padded by a multiple of the width
    EXPECT_EQ(width({6, 8}, {1, 6}, {9, 1}), 1);  // a row of the output starts between two stores
    EXPECT_EQ(width({6, 9}, {1, 6}, {12, 1}), 1); // 9 numbers don't fill whole stores
    EXPECT_EQ(width({6, 8}, {1, 6}, {16, 2}), 1); // every second number of the output
    if(sizeof(TypeParam) == 4)
    {
        EXPECT_EQ(width({6, 8}, {1, 6}, {8, 1}, 0x2008), 1); // each pointer in turn
        EXPECT_EQ(width({6, 8}, {1, 6}, {8, 1}, 0x2000, 0x3008), 1);
    }
}

// Batch gives what one call per number gives, for every special number in every place of a
// group, next to ordinary numbers and next to other special ones.
TYPED_TEST(ComplexExpandOperator, BatchMatchesOneByOne)
{
    using T         = TypeParam;
    using C         = complex_t<T>;
    using L         = std::numeric_limits<T>;
    constexpr int V = 4;
    const auto v    = special_numbers<T>();
    long bad        = 0;
    for(const C& alpha : {C{T{1}, T{0}},
                          C{T{2}, T{-3}},
                          C{L::max() / T{4}, T{1}},
                          C{L::infinity(), T{1}},
                          C{L::denorm_min(), -L::denorm_min()}})
    {
        for(int conj = 0; conj < 4; ++conj)
        {
            const ComplexExpand<T> op{alpha, (conj & 1) != 0, (conj & 2) != 0};
            for(std::size_t i = 0; i < v.size(); ++i)
            {
                for(int place = 0; place < V; ++place)
                {
                    for(const bool ordinary : {true, false})
                    {
                        C b[V], r0[V], r1[V];
                        for(int k = 0; k < V; ++k)
                        {
                            b[k] = ordinary ? C{T(k + 1), T(-k)} : v[(i + 7 * (k + 1)) % v.size()];
                        }
                        b[place] = v[i];
                        op.template Batch<V>(r0, r1, b);
                        for(int k = 0; k < V; ++k)
                        {
                            C e0, e1;
                            op(e0, e1, b[k]);
                            bad += same_part(r0[k].real, e0.real) &&
                                           same_part(r0[k].imag, e0.imag) &&
                                           same_part(r1[k].real, e1.real) &&
                                           same_part(r1[k].imag, e1.imag)
                                       ? 0
                                       : 1;
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(bad, 0);
}

template <typename T>
class ComplexExpandDevice : public ::testing::Test
{
};

TYPED_TEST_SUITE(ComplexExpandDevice, ComponentTypes);

// Row-major B and rows: one mode of 48 numbers, loaded 4 (float) or 2 (double) at a time.
TYPED_TEST(ComplexExpandDevice, Contiguous)
{
    check_expand<TypeParam>(
        {.len = {6, 8}, .in = {8, 1}, .out = {8, 1}, .width_f32 = 4, .width_f64 = 2});
}

// The same B, starting at its second number. For float that is 8 bytes off the alignment of a
// load, so the kernel loads one number at a time. A complex double is 16 bytes itself, so a
// pointer to one is always aligned.
TYPED_TEST(ComplexExpandDevice, ContiguousNotAligned)
{
    check_expand<TypeParam>({.len       = {6, 8},
                             .in        = {8, 1},
                             .out       = {8, 1},
                             .in_offset = 1,
                             .width_f32 = 1,
                             .width_f64 = 2});
}

// Wide loads with unused numbers between the rows of B (4 after every 8, 4 before the first)
// and of the output (8 after every 8).
TYPED_TEST(ComplexExpandDevice, PaddedTensorsWideLoads)
{
    check_expand<TypeParam>({.len       = {5, 8},
                             .in        = {12, 1},
                             .out       = {16, 1},
                             .in_offset = 4,
                             .width_f32 = 4,
                             .width_f64 = 2});
}

// 231 numbers in one mode: an odd length, so one number at a time.
TYPED_TEST(ComplexExpandDevice, OddSizes)
{
    check_expand<TypeParam>(
        {.len = {7, 33}, .in = {33, 1}, .out = {33, 1}, .width_f32 = 1, .width_f64 = 1});
}

// Column-major B, row-major rows: two modes that don't merge. B is loaded one number at a time, the
// rows are stored 4 (float) or 2 (double) at a time.
TYPED_TEST(ComplexExpandDevice, Transpose)
{
    check_expand<TypeParam>(
        {.len = {5, 12}, .in = {1, 5}, .out = {12, 1}, .width_f32 = 1, .width_f64 = 1});
}

// B with 2 unused numbers after every 6 and 3 before the first; rows with 4 unused after
// every 6. The unused numbers of the rows must stay as they were. 6 is no multiple of 4, so
// float takes one number per load.
TYPED_TEST(ComplexExpandDevice, PaddedTensors)
{
    check_expand<TypeParam>({.len       = {4, 6},
                             .in        = {8, 1},
                             .out       = {10, 1},
                             .in_offset = 3,
                             .width_f32 = 1,
                             .width_f64 = 2});
}

// Three modes, stored in B in the order 1, 2, 0 and in the rows in the order 0, 1, 2.
TYPED_TEST(ComplexExpandDevice, ThreeModesInAnotherOrder)
{
    check_expand<TypeParam>({.len = {3, 4, 5}, .in = {1, 15, 3}, .out = {20, 5, 1}});
}

// The most modes the plan holds: 12 of length 2, in opposite orders in B and in the rows.
TYPED_TEST(ComplexExpandDevice, TwelveModes)
{
    ExpandCase t;
    for(int d = 0; d < 12; ++d)
    {
        t.len.push_back(2);
        t.in.push_back(std::int64_t{1} << d);
        t.out.push_back(std::int64_t{1} << (11 - d));
    }
    check_expand<TypeParam>(t);
}

// 30,720 numbers in three modes that don't merge: several blocks of threads.
TYPED_TEST(ComplexExpandDevice, SeveralBlocks)
{
    check_expand<TypeParam>({.len = {64, 48, 10}, .in = {1, 64, 3072}, .out = {480, 10, 1}});
}

// More work items than threads (1,056,775 against 1,048,576): threads take a second item.
TYPED_TEST(ComplexExpandDevice, MoreWorkThanThreads)
{
    check_expand<TypeParam>(
        {.len = {1025, 1031}, .in = {1031, 1}, .out = {1031, 1}, .conj_cases = 1});
}

// The same with wide loads: 4,227,100 numbers are 1,056,775 work items for float and twice as many
// for double.
TYPED_TEST(ComplexExpandDevice, MoreWorkThanThreadsWideLoads)
{
    check_expand<TypeParam>({.len        = {1025, 4124},
                             .in         = {4124, 1},
                             .out        = {4124, 1},
                             .conj_cases = 1,
                             .width_f32  = 4,
                             .width_f64  = 2});
}

TYPED_TEST(ComplexExpandDevice, OneNumberAndNone)
{
    check_expand<TypeParam>({.len = {1, 1}, .in = {1, 1}, .out = {1, 1}});
    check_expand<TypeParam>({.len = {}, .in = {}, .out = {}});
    check_expand<TypeParam>({.len = {3, 0}, .in = {1, 3}, .out = {1, 3}});
}

// The layout a contraction uses: both rows in one buffer, row 1 of every n right after row 0.
TYPED_TEST(ComplexExpandDevice, BothRowsInOneBuffer)
{
    check_expand<TypeParam>({.len         = {5, 6},
                             .in          = {6, 1},
                             .out         = {12, 1},
                             .row1_offset = 6,
                             .width_f32   = 1,
                             .width_f64   = 2});
    check_expand<TypeParam>({.len         = {5, 8},
                             .in          = {8, 1},
                             .out         = {16, 1},
                             .row1_offset = 8,
                             .width_f32   = 4,
                             .width_f64   = 2});
}

// ComplexExpand without Batch.
template <typename T>
struct ExpandOneByOne
{
    __host__ __device__ void
    operator()(complex_t<T>& row0, complex_t<T>& row1, const complex_t<T>& b) const
    {
        op(row0, row1, b);
    }

    ComplexExpand<T> op;
};

// The kernel also takes operators that have no Batch: with wide loads it then calls the
// operator once for each number of a load. 64 different numbers, contiguous and aligned.
TYPED_TEST(ComplexExpandDevice, OperatorWithoutBatch)
{
    using T                 = TypeParam;
    using C                 = complex_t<T>;
    constexpr std::size_t n = 64;
    std::vector<C> b(n), y0(n), y1(n);
    for(std::size_t i = 0; i < n; ++i)
    {
        b[i] = C{static_cast<T>(i + 1), static_cast<T>(-2 * static_cast<int>(i))};
    }
    ck::DeviceMem b_dev(sizeof(C) * n), y0_dev(sizeof(C) * n), y1_dev(sizeof(C) * n);
    b_dev.ToDevice(b.data());
    const C* x_ptr = static_cast<const C*>(b_dev.GetDeviceBuffer());
    C* y0_ptr      = static_cast<C*>(y0_dev.GetDeviceBuffer());
    C* y1_ptr      = static_cast<C*>(y1_dev.GetDeviceBuffer());

    ComplexElementwisePlan plan;
    ASSERT_TRUE(make_complex_elementwise_plan({64}, {1}, {1}, plan));
    ASSERT_EQ(complex_elementwise_load_width(plan, x_ptr, y0_ptr, y1_ptr), sizeof(T) == 4 ? 4 : 2);

    const ExpandOneByOne<T> op{ComplexExpand<T>{C{T{2}, T{-3}}, true, false}};
    launch_complex_elementwise(StreamConfig{nullptr, false}, plan, x_ptr, y0_ptr, y1_ptr, op);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    y0_dev.FromDevice(y0.data());
    y1_dev.FromDevice(y1.data());

    long bad = 0;
    for(std::size_t i = 0; i < n; ++i)
    {
        C e0, e1;
        op(e0, e1, b[i]);
        bad += same_bits(y0[i], e0) && same_bits(y1[i], e1) ? 0 : 1;
    }
    EXPECT_EQ(bad, 0);
}

// An operation with several kernels adds the times of its launches, so the launch gives its
// time back as every CK launch does. With time_kernel_ the kernel runs many times; the output
// must be the same as after one run.
TYPED_TEST(ComplexExpandDevice, ReturnsTheKernelTime)
{
    using T                 = TypeParam;
    using C                 = complex_t<T>;
    constexpr std::size_t n = 64;
    std::vector<C> b(n), y0(n), y1(n);
    for(std::size_t i = 0; i < n; ++i)
    {
        b[i] = C{static_cast<T>(i + 1), static_cast<T>(-2 * static_cast<int>(i))};
    }
    ck::DeviceMem b_dev(sizeof(C) * n), y0_dev(sizeof(C) * n), y1_dev(sizeof(C) * n);
    b_dev.ToDevice(b.data());
    const C* x_ptr = static_cast<const C*>(b_dev.GetDeviceBuffer());
    C* y0_ptr      = static_cast<C*>(y0_dev.GetDeviceBuffer());
    C* y1_ptr      = static_cast<C*>(y1_dev.GetDeviceBuffer());

    ComplexElementwisePlan plan;
    ASSERT_TRUE(make_complex_elementwise_plan({64}, {1}, {1}, plan));
    const ComplexExpand<T> op{C{T{2}, T{-3}}, true, false};

    const float untimed =
        launch_complex_elementwise(StreamConfig{nullptr, false}, plan, x_ptr, y0_ptr, y1_ptr, op);
    EXPECT_FLOAT_EQ(untimed, 0.f);
    const float timed =
        launch_complex_elementwise(StreamConfig{nullptr, true}, plan, x_ptr, y0_ptr, y1_ptr, op);
#if CK_TIME_KERNEL
    EXPECT_GT(timed, 0.f);
#else
    EXPECT_FLOAT_EQ(timed, 0.f);
#endif
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    y0_dev.FromDevice(y0.data());
    y1_dev.FromDevice(y1.data());

    long bad = 0;
    for(std::size_t i = 0; i < n; ++i)
    {
        C e0, e1;
        op(e0, e1, b[i]);
        bad += same_bits(y0[i], e0) && same_bits(y1[i], e1) ? 0 : 1;
    }
    EXPECT_EQ(bad, 0);
}

// The launch refuses a plan that make_complex_elementwise_plan would not have filled, and null
// pointers, before anything runs: with such a plan the kernel writes only a part of the output
// and reports no error. The outputs stay as they were.
TYPED_TEST(ComplexExpandDevice, LaunchRefusesBadPlansAndNullPointers)
{
    using T                 = TypeParam;
    using C                 = complex_t<T>;
    constexpr std::size_t n = 8;
    const C untouched{T{-77}, T{77}};
    std::vector<C> b(n, C{T{1}, T{2}}), y0(n, untouched), y1(n, untouched);
    ck::DeviceMem b_dev(sizeof(C) * n), y0_dev(sizeof(C) * n), y1_dev(sizeof(C) * n);
    b_dev.ToDevice(b.data());
    y0_dev.ToDevice(y0.data());
    y1_dev.ToDevice(y1.data());
    const C* x_ptr = static_cast<const C*>(b_dev.GetDeviceBuffer());
    C* y0_ptr      = static_cast<C*>(y0_dev.GetDeviceBuffer());
    C* y1_ptr      = static_cast<C*>(y1_dev.GetDeviceBuffer());
    const C* no_in = nullptr;
    C* no_out      = nullptr;

    const ComplexExpand<T> op{C{T{2}, T{-3}}, false, false};
    const StreamConfig stream{nullptr, false};
    const auto refused = [&](const ComplexElementwisePlan& p) {
        EXPECT_THROW(launch_complex_elementwise(stream, p, x_ptr, y0_ptr, y1_ptr, op),
                     std::runtime_error);
    };

    ComplexElementwisePlan good;
    ASSERT_TRUE(make_complex_elementwise_plan({8}, {1}, {1}, good));
    ComplexElementwisePlan p = good;
    p.nd                     = 0;
    refused(p);
    p    = good;
    p.nd = ComplexElementwisePlan::kMaxDims + 1;
    refused(p);
    p        = good;
    p.len[0] = 0; // 8 elements in a mode of length 0
    refused(p);
    p       = good;
    p.total = 16; // more elements than the modes hold
    refused(p);
    p       = good;
    p.total = -8;
    refused(p);
    p       = good;
    p.in[0] = 0;
    refused(p);
    p        = good;
    p.out[0] = -1;
    refused(p);

    EXPECT_THROW(launch_complex_elementwise(stream, good, no_in, y0_ptr, y1_ptr, op),
                 std::runtime_error);
    EXPECT_THROW(launch_complex_elementwise(stream, good, x_ptr, no_out, y1_ptr, op),
                 std::runtime_error);
    EXPECT_THROW(launch_complex_elementwise(stream, good, x_ptr, y0_ptr, no_out, op),
                 std::runtime_error);

    // A tensor without elements has no buffers.
    ComplexElementwisePlan empty;
    ASSERT_TRUE(make_complex_elementwise_plan({3, 0}, {1, 3}, {1, 3}, empty));
    EXPECT_NO_THROW(launch_complex_elementwise(stream, empty, no_in, no_out, no_out, op));

    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    y0_dev.FromDevice(y0.data());
    y1_dev.FromDevice(y1.data());
    long bad = 0;
    for(std::size_t i = 0; i < n; ++i)
    {
        bad += same_bits(y0[i], untouched) && same_bits(y1[i], untouched) ? 0 : 1;
    }
    EXPECT_EQ(bad, 0);
}

// B holds zeros. The numbers of B arrive on a stream of the caller: first a host function
// that sleeps, then a copy into B, and the expansion is launched on that stream right after
// them. A stream does its work in order, so the expansion reads the B that was copied. On any
// other stream it would start during the sleep and read the zeros.
TYPED_TEST(ComplexExpandDevice, OnTheCallersStream)
{
    using T                 = TypeParam;
    using C                 = complex_t<T>;
    constexpr std::size_t n = 64;
    std::vector<C> b(n), zeros(n, C{T{0}, T{0}}), y0(n), y1(n);
    for(std::size_t i = 0; i < n; ++i)
    {
        b[i] = C{static_cast<T>(i + 1), static_cast<T>(-2 * static_cast<int>(i))};
    }
    ck::DeviceMem src_dev(sizeof(C) * n), b_dev(sizeof(C) * n);
    ck::DeviceMem y0_dev(sizeof(C) * n), y1_dev(sizeof(C) * n);
    src_dev.ToDevice(b.data());
    b_dev.ToDevice(zeros.data());
    y0_dev.ToDevice(zeros.data());
    y1_dev.ToDevice(zeros.data());

    ComplexElementwisePlan plan;
    ASSERT_TRUE(make_complex_elementwise_plan({64}, {1}, {1}, plan));
    const ComplexExpand<T> op{C{T{2}, T{-3}}, false, true};

    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_EQ(hipLaunchHostFunc(
                  stream,
                  [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(300)); },
                  nullptr),
              hipSuccess);
    ASSERT_EQ(hipMemcpyAsync(b_dev.GetDeviceBuffer(),
                             src_dev.GetDeviceBuffer(),
                             sizeof(C) * n,
                             hipMemcpyDeviceToDevice,
                             stream),
              hipSuccess);
    launch_complex_elementwise(StreamConfig{stream, false},
                               plan,
                               static_cast<const C*>(b_dev.GetDeviceBuffer()),
                               static_cast<C*>(y0_dev.GetDeviceBuffer()),
                               static_cast<C*>(y1_dev.GetDeviceBuffer()),
                               op);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    EXPECT_EQ(hipStreamDestroy(stream), hipSuccess);
    y0_dev.FromDevice(y0.data());
    y1_dev.FromDevice(y1.data());

    long bad = 0;
    for(std::size_t i = 0; i < n; ++i)
    {
        C e0, e1;
        op(e0, e1, b[i]);
        bad += same_bits(y0[i], e0) && same_bits(y1[i], e1) ? 0 : 1;
    }
    EXPECT_EQ(bad, 0);
}

// Infinities, NaN, overflow, very small numbers and zeros of both signs, as B and in alpha:
// the device gives the host's rows, whether it takes the numbers in groups (176 numbers) or
// one at a time (177).
TYPED_TEST(ComplexExpandDevice, SpecialValuesMatchHost)
{
    using T = TypeParam;
    using C = complex_t<T>;
    using L = std::numeric_limits<T>;
    for(const C& alpha : {C{T{1}, T{0}},
                          C{T{2}, T{-3}},
                          C{L::max() / T{4}, T{1}},
                          C{L::infinity(), T{1}},
                          C{L::denorm_min(), -L::denorm_min()}})
    {
        check_expand<T>({.len = {176}, .in = {1}, .out = {1}, .width_f32 = 4, .width_f64 = 2},
                        alpha,
                        special_numbers<T>());
        check_expand<T>({.len = {177}, .in = {1}, .out = {1}, .width_f32 = 1, .width_f64 = 1},
                        alpha,
                        special_numbers<T>());
    }
}

// Numbers whose products are not exact, so that every rounding counts: the device gives the
// host's bits, in groups (176 numbers) and one at a time (177). It would not if the compiler
// changed Kahan's form on the device, for example by fusing a product into another operation.
TYPED_TEST(ComplexExpandDevice, InexactProductsMatchHost)
{
    using T = TypeParam;
    using C = complex_t<T>;
    std::vector<C> values;
    for(int i = 0; i < 353; ++i)
    {
        values.push_back(
            C{T{1} / static_cast<T>(3 + i), static_cast<T>(i + 1) / T{7} - T{9} / T{11}});
    }
    const C alpha{T{1} / T{3}, T{-7} / T{10}};
    check_expand<T>(
        {.len = {176}, .in = {1}, .out = {1}, .width_f32 = 4, .width_f64 = 2}, alpha, values);
    check_expand<T>(
        {.len = {177}, .in = {1}, .out = {1}, .width_f32 = 1, .width_f64 = 1}, alpha, values);
}

} // namespace
