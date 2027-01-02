// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "data_set_test_access.h"
#include "plan.h"
#include <algorithm>
#include <gtest/gtest.h>
#include <iterator>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// internal_test_main.cpp
extern size_t random_seed;
extern size_t num_random_cases;

struct field_test_access
{
    static rocfft_field_t unfinalized(const std::vector<rocfft_brick_t>& bricks)
    {
        rocfft_field_t field;
        for(const auto& brick : bricks)
            rocfft_field_t::add_brick_internal(field, brick);
        return field;
    }

    static void erase_unit_length_axis(rocfft_field_t& field, size_t axis)
    {
        field.erase_unit_length_axis(axis);
    }

    static void reorder_length_axes(rocfft_field_t& field, const std::vector<size_t>& order)
    {
        field.reorder_length_axes(order);
    }

    static void finalize(rocfft_field_t& field, rocfft_array_type type, rocfft_precision precision)
    {
        field.finalize(type, precision);
    }
};

namespace
{
    // All tables use this order, including the unset row and/or column.
    constexpr rocfft_array_type               all_array_types[] = {rocfft_array_type_unset,
                                                     rocfft_array_type_complex_interleaved,
                                                     rocfft_array_type_complex_planar,
                                                     rocfft_array_type_real,
                                                     rocfft_array_type_hermitian_interleaved,
                                                     rocfft_array_type_hermitian_planar};
    constexpr std::optional<rocfft_precision> all_precisions[]
        = {std::nullopt, rocfft_precision_half, rocfft_precision_single, rocfft_precision_double};

    // One-argument constructor: the first and a second brick must match and both be set.
    constexpr bool infer_type[6][6] = {
        // unset  CI     CP     R      HI     HP
        {false, false, false, false, false, false}, // unset
        {false, true, false, false, false, false}, // CI
        {false, false, true, false, false, false}, // CP
        {false, false, false, true, false, false}, // R
        {false, false, false, false, true, false}, // HI
        {false, false, false, false, false, true}, // HP
    };
    constexpr bool infer_precision[4][4] = {
        // unset  half   single double
        {false, false, false, false}, // unset
        {false, true, false, false}, // half
        {false, false, true, false}, // single
        {false, false, false, true}, // double
    };

    // Explicit constructor and finalize: rows describe a brick, columns the argument.
    constexpr bool assign_type[6][6] = {
        // unset  CI     CP     R      HI     HP
        {false, true, true, true, true, true}, // unset
        {false, true, false, false, false, false}, // CI
        {false, false, true, false, false, false}, // CP
        {false, false, false, true, false, false}, // R
        {false, false, false, false, true, false}, // HI
        {false, false, false, false, false, true}, // HP
    };
    constexpr bool assign_precision[4][3] = {
        // half   single double (there is no unset argument)
        {true, true, true}, // unset
        {true, false, false}, // half
        {false, true, false}, // single
        {false, false, true}, // double
    };

    enum outcome
    {
        Y, // accepted
        I, // invalid argument
        N // other logic error
    };
    constexpr outcome reinterpret_outcomes[6][6] = {
        // unset CI CP R  HI HP
        {I, I, I, I, I, I}, // unset
        {I, Y, I, N, Y, I}, // CI
        {I, I, Y, N, I, Y}, // CP
        {I, N, N, Y, N, N}, // R
        {I, Y, I, N, Y, I}, // HI
        {I, I, Y, N, I, Y}, // HP
    };

    template <typename F>
    outcome outcome_of(F&& f)
    {
        try
        {
            f();
            return Y;
        }
        catch(const std::invalid_argument&)
        {
            return I;
        }
        catch(const std::logic_error&)
        {
            return N;
        }
    }

    void expect_types(const rocfft_field_t& field,
                      rocfft_array_type     type,
                      rocfft_precision      precision)
    {
        EXPECT_EQ(field.get_array_type(), type);
        EXPECT_EQ(field.get_precision(), precision);
        EXPECT_EQ(field.get_global_data_range().get_array_type(), type);
        EXPECT_EQ(field.get_global_data_range().get_precision(), precision);
        for(const auto& brick : field.get_bricks())
        {
            SCOPED_TRACE(brick.layout.str());
            EXPECT_EQ(brick.layout.get_array_type(), type);
            EXPECT_EQ(brick.layout.get_precision(), precision);
        }
    }

    // Data-set equality ignores embedding and strides on unit axes.
    void expect_layout(const data_set_t& actual, const data_set_t& expected)
    {
        EXPECT_EQ(actual, expected);
        EXPECT_EQ(actual.strides_and_distances(), expected.strides_and_distances());
        EXPECT_EQ(actual.is_embedded(), expected.is_embedded());
        EXPECT_EQ(actual.corresponding_axes_in_embedding(),
                  expected.corresponding_axes_in_embedding());
        EXPECT_EQ(actual.get_embedding_data_set(), expected.get_embedding_data_set());
    }

    data_set_t with_type(data_set_t                      data_set,
                         rocfft_array_type               array_type,
                         std::optional<rocfft_precision> precision)
    {
        return data_set_test_access::with_type(std::move(data_set), array_type, precision);
    }

    void set_brick_types(std::vector<rocfft_brick_t>&    bricks,
                         rocfft_array_type               type,
                         std::optional<rocfft_precision> precision)
    {
        for(auto& brick : bricks)
            brick.layout = with_type(std::move(brick.layout), type, precision);
    }

    enum class brick_layout
    {
        random,
        packed,
        padded_real
    };

    rocfft_array_type complex_counterpart(rocfft_array_type type)
    {
        if(type == rocfft_array_type_hermitian_interleaved)
            return rocfft_array_type_complex_interleaved;
        if(type == rocfft_array_type_hermitian_planar)
            return rocfft_array_type_complex_planar;
        return type;
    }
}

// Replay a failing case with --seed <value> and --gtest_filter=field_test.<test>.
class field_test : public ::testing::Test
{
protected:
    std::mt19937_64        rng{random_seed};
    ::testing::ScopedTrace seed_trace{
        __FILE__, __LINE__, "random_seed = " + std::to_string(random_seed)};

    size_t uniform(size_t lo, size_t hi)
    {
        return std::uniform_int_distribution<size_t>(lo, hi)(rng);
    }

    size_t random_span()
    {
        return uniform(0, 3) == 0 ? 1 : uniform(2, 8);
    }

    std::vector<size_t> random_lengths(size_t min_rank = 1)
    {
        std::vector<size_t> lengths(uniform(min_rank, 3));
        for(auto& length : lengths)
            length = random_span();
        return lengths;
    }

    rocfft_precision random_precision()
    {
        return *all_precisions[uniform(1, std::size(all_precisions) - 1)];
    }

    // Repeatedly bisect a random box along a random splittable axis. This partitions
    // the whole range without gaps or overlap, even when the cuts use different axes.
    std::vector<rocfft_brick_t> random_bricks(const std::vector<size_t>& lengths,
                                              size_t                     min_bricks = 1,
                                              bool                       embed      = false,
                                              brick_layout layout = brick_layout::random)
    {
        const auto len_rank   = lengths.size();
        const auto batch_rank = uniform(1, 2);
        auto       upper      = lengths;
        for(size_t b = 0; b < batch_rank; b++)
            upper.push_back(random_span());
        upper.back() = std::max(upper.back(), min_bricks);

        struct box
        {
            std::vector<size_t> lower, upper;
        };
        std::vector<box> boxes{{std::vector<size_t>(upper.size(), 0), upper}};
        const auto       desired_bricks = uniform(min_bricks, 8);
        const auto       first_axis     = layout == brick_layout::random ? 0 : len_rank;
        while(boxes.size() < desired_bricks)
        {
            std::vector<std::pair<size_t, size_t>> cuts;
            for(size_t b = 0; b < boxes.size(); b++)
                for(size_t axis = first_axis; axis < upper.size(); axis++)
                    if(boxes[b].upper[axis] - boxes[b].lower[axis] > 1)
                        cuts.emplace_back(b, axis);
            if(cuts.empty())
                break;
            const auto [b, axis] = cuts[uniform(0, cuts.size() - 1)];
            auto       right     = boxes[b];
            const auto cut       = uniform(right.lower[axis] + 1, right.upper[axis] - 1);
            boxes[b].upper[axis] = cut;
            right.lower[axis]    = cut;
            boxes.push_back(std::move(right));
        }

        std::vector<size_t> axis_order(upper.size());
        std::iota(axis_order.begin(), axis_order.end(), 0);
        std::set<size_t> selected_axes;
        if(embed)
        {
            std::shuffle(axis_order.begin(), axis_order.begin() + len_rank, rng);
            selected_axes.insert(axis_order.begin(), axis_order.begin() + uniform(1, len_rank - 1));
        }

        std::vector<rocfft_brick_t> bricks;
        bricks.reserve(boxes.size());
        for(const auto& bounds : boxes)
        {
            std::vector<size_t> strides(upper.size());
            const bool          strided = layout == brick_layout::random && uniform(0, 1);
            std::iota(axis_order.begin(), axis_order.end(), 0);
            if(strided)
                std::shuffle(axis_order.begin(), axis_order.end(), rng);
            size_t next = strided ? uniform(2, 3) : 1;
            for(auto axis : axis_order)
            {
                strides[axis]   = next;
                const auto span = bounds.upper[axis] - bounds.lower[axis];
                const bool pad  = axis == 0 && layout == brick_layout::padded_real;
                next *= pad ? 2 * (span / 2 + 1) : span;
                if(strided)
                    next += uniform(0, 3);
            }
            auto data_set
                = data_set_test_access::untyped(bounds.lower, bounds.upper, strides, batch_rank);
            if(embed)
                data_set = data_set.get_data_set_for_len_axes(selected_axes);
            bricks.emplace_back(data_set, rocfft_location_t(0, static_cast<int>(bricks.size())));
        }
        return bricks;
    }
};

TEST_F(field_test, unfinalized_field_rejects_operations)
{
    const auto           lengths   = random_lengths(2);
    const auto           bricks    = random_bricks(lengths, 1);
    const auto           precision = random_precision();
    const rocfft_field_t finalized(bricks, rocfft_array_type_complex_interleaved, precision);
    std::vector<size_t>  order(lengths.size());
    std::iota(order.begin(), order.end(), 0);

    for(bool empty : {true, false})
    {
        SCOPED_TRACE(testing::Message() << "empty=" << empty);
        auto field = field_test_access::unfinalized(empty ? std::vector<rocfft_brick_t>{} : bricks);
        EXPECT_THROW(field.get_global_data_range(), std::logic_error);
        EXPECT_THROW(field.get_undistributed_length_dimensions(), std::logic_error);
        EXPECT_THROW(field.has_undistributed_length_axes(), std::logic_error);
        EXPECT_THROW(field.get_array_type(), std::logic_error);
        EXPECT_THROW(field.get_precision(), std::logic_error);
        EXPECT_THROW(field.reinterpret_as(rocfft_array_type_complex_interleaved), std::logic_error);
        EXPECT_THROW(field.get_field_for_len_axes({0}), std::logic_error);
        EXPECT_THROW(field.get_embedding_field(), std::logic_error);
        EXPECT_THROW(field.get_other_embarrassingly_parallel_io_field(rocfft_placement_inplace),
                     std::logic_error);
        EXPECT_THROW(field.get_other_embarrassingly_parallel_io_field(rocfft_placement_notinplace),
                     std::logic_error);
        EXPECT_THROW(static_cast<void>(field == finalized), std::logic_error);
        EXPECT_THROW(static_cast<void>(finalized == field), std::logic_error);
        EXPECT_THROW(static_cast<void>(field == field), std::logic_error);
        EXPECT_THROW(field.get_bricks(), std::logic_error);
        EXPECT_THROW(field.get_brick(0), std::logic_error);
        EXPECT_THROW(field.num_bricks(), std::logic_error);
        EXPECT_THROW(field.ranks(), std::logic_error);
        EXPECT_THROW(field_test_access::erase_unit_length_axis(field, 0), std::logic_error);
        EXPECT_THROW(field_test_access::reorder_length_axes(field, order), std::logic_error);
    }
}

TEST_F(field_test, constructor_infers_consistent_brick_types)
{
    for(size_t i = 0; i < num_random_cases; i++)
    {
        auto       bricks = random_bricks(random_lengths(), 2);
        const auto other  = uniform(1, bricks.size() - 1);
        SCOPED_TRACE(testing::Message() << "case " << i << ", brick " << other);
        for(size_t a = 0; a < std::size(all_array_types); a++)
            for(size_t p = 0; p < std::size(all_precisions); p++)
            {
                set_brick_types(bricks, all_array_types[a], all_precisions[p]);
                for(size_t b = 0; b < std::size(all_array_types); b++)
                    for(size_t q = 0; q < std::size(all_precisions); q++)
                    {
                        bricks[other].layout = with_type(
                            std::move(bricks[other].layout), all_array_types[b], all_precisions[q]);
                        SCOPED_TRACE(testing::Message() << "brick types " << a << ", " << b
                                                        << "; precisions " << p << ", " << q);
                        const auto expected = infer_type[a][b] && infer_precision[p][q] ? Y : I;
                        const auto result   = outcome_of([&] {
                            const rocfft_field_t field(bricks);
                            if(expected == Y)
                                expect_types(field, all_array_types[a], *all_precisions[p]);
                        });
                        EXPECT_EQ(result, expected);
                    }
            }
    }
}

TEST_F(field_test, constructor_and_finalize_assign_missing_brick_types)
{
    for(size_t i = 0; i < num_random_cases; i++)
    {
        auto       bricks = random_bricks(random_lengths(), i == 0 ? 2 : 1);
        const auto other  = i == 0 ? bricks.size() - 1 : uniform(0, bricks.size() - 1);
        SCOPED_TRACE(testing::Message() << "case " << i << ", brick " << other);
        for(bool mixed : {false, true})
        {
            SCOPED_TRACE(testing::Message() << "mixed brick attributes: " << mixed);
            if(mixed)
                set_brick_types(bricks, rocfft_array_type_unset, std::nullopt);
            for(size_t a = 0; a < std::size(all_array_types); a++)
                for(size_t p = 0; p < std::size(all_precisions); p++)
                {
                    if(mixed)
                        bricks[other].layout = with_type(
                            std::move(bricks[other].layout), all_array_types[a], all_precisions[p]);
                    else
                        set_brick_types(bricks, all_array_types[a], all_precisions[p]);
                    for(size_t b = 0; b < std::size(all_array_types); b++)
                        for(size_t q = 1; q < std::size(all_precisions); q++)
                        {
                            const auto type      = all_array_types[b];
                            const auto precision = *all_precisions[q];
                            const auto expected
                                = assign_type[a][b] && assign_precision[p][q - 1] ? Y : I;
                            SCOPED_TRACE(testing::Message()
                                         << "brick/argument types " << a << ", " << b
                                         << "; precisions " << p << ", " << q);
                            EXPECT_EQ(outcome_of([&] {
                                          const rocfft_field_t field(bricks, type, precision);
                                          if(expected == Y)
                                              expect_types(field, type, precision);
                                      }),
                                      expected);
                            auto field = field_test_access::unfinalized(bricks);
                            EXPECT_EQ(outcome_of([&] {
                                          field_test_access::finalize(field, type, precision);
                                          if(expected == Y)
                                              expect_types(field, type, precision);
                                      }),
                                      expected);
                        }
                }
        }
    }
}

TEST_F(field_test, reinterpret_as_returns_relabeled_copy)
{
    for(size_t i = 0; i < num_random_cases; i++)
    {
        const bool embed     = i % 2 == 0;
        auto       bricks    = random_bricks(random_lengths(embed ? 2 : 1), 1, embed);
        const auto precision = random_precision();
        SCOPED_TRACE(testing::Message() << "case " << i << ", embedded: " << embed);
        for(size_t a = 1; a < std::size(all_array_types); a++)
        {
            const auto from = all_array_types[a];
            set_brick_types(bricks, from, precision);
            const rocfft_field_t field(bricks);
            const auto           original_range = field.get_global_data_range();
            const auto original_undistributed   = field.get_undistributed_length_dimensions();
            for(size_t b = 0; b < std::size(all_array_types); b++)
            {
                const auto to = all_array_types[b];
                SCOPED_TRACE(testing::Message() << "from " << a << ", to " << b);
                const auto expected = reinterpret_outcomes[a][b];
                const auto result   = outcome_of([&] {
                    const auto relabeled = field.reinterpret_as(to);
                    if(expected != Y)
                        return;
                    expect_types(relabeled, to, precision);
                    expect_layout(relabeled.get_global_data_range(),
                                  with_type(original_range, to, precision));
                    EXPECT_EQ(relabeled.get_undistributed_length_dimensions(),
                              original_undistributed);
                    ASSERT_EQ(relabeled.num_bricks(), bricks.size());
                    for(size_t j = 0; j < bricks.size(); j++)
                    {
                        EXPECT_EQ(relabeled.get_brick(j).location, bricks[j].location);
                        expect_layout(relabeled.get_brick(j).layout,
                                      with_type(bricks[j].layout, to, precision));
                    }
                });
                EXPECT_EQ(result, expected);
                expect_types(field, from, precision);
                expect_layout(field.get_global_data_range(), original_range);
                EXPECT_EQ(field.get_undistributed_length_dimensions(), original_undistributed);
                ASSERT_EQ(field.num_bricks(), bricks.size());
                for(size_t j = 0; j < bricks.size(); j++)
                {
                    EXPECT_EQ(field.get_brick(j).location, bricks[j].location);
                    expect_layout(field.get_brick(j).layout, bricks[j].layout);
                }
            }
        }
    }
}

TEST_F(field_test, axis_changes_preserve_types)
{
    for(size_t i = 0; i < num_random_cases; i++)
    {
        auto       lengths   = random_lengths(i == 0 ? 3 : 2);
        const auto unit_axis = uniform(1, lengths.size() - 1);
        lengths[unit_axis]   = 1;
        if(lengths.size() == 3)
            lengths[3 - unit_axis] = uniform(2, 8);
        const auto          bricks    = random_bricks(lengths);
        const auto          precision = random_precision();
        std::vector<size_t> order(lengths.size());
        std::iota(order.begin(), order.end(), 0);
        std::swap(order.front(), order.back());
        SCOPED_TRACE(testing::Message() << "case " << i << ", unit axis " << unit_axis);
        for(size_t a = 1; a < std::size(all_array_types); a++)
        {
            const auto type = all_array_types[a];
            SCOPED_TRACE(testing::Message() << "array type " << a);
            rocfft_field_t field(bricks, type, precision);
            auto           reordered = field;
            if(type == rocfft_array_type_complex_interleaved
               || type == rocfft_array_type_complex_planar)
            {
                ASSERT_NO_THROW(field_test_access::reorder_length_axes(reordered, order));
                auto expected = lengths;
                std::swap(expected.front(), expected.back());
                EXPECT_EQ(reordered.get_global_data_range().lengths(), expected);
            }
            else
            {
                EXPECT_EQ(
                    outcome_of([&] { field_test_access::reorder_length_axes(reordered, order); }),
                    I);
                EXPECT_EQ(reordered, field);
                expect_layout(reordered.get_global_data_range(), field.get_global_data_range());
            }
            expect_types(reordered, type, precision);

            // Permute only outer axes; this is nontrivial when the rank is three.
            std::vector<size_t> pinned_order(lengths.size());
            std::iota(pinned_order.begin(), pinned_order.end(), 0);
            std::reverse(pinned_order.begin() + 1, pinned_order.end());
            ASSERT_NO_THROW(field_test_access::reorder_length_axes(field, pinned_order));
            expect_types(field, type, precision);

            auto expected = lengths;
            std::reverse(expected.begin() + 1, expected.end());
            EXPECT_EQ(field.get_global_data_range().lengths(), expected);
            const auto new_unit_axis = lengths.size() - unit_axis;
            ASSERT_NO_THROW(field_test_access::erase_unit_length_axis(field, new_unit_axis));
            expected.erase(expected.begin() + new_unit_axis);
            EXPECT_EQ(field.get_global_data_range().lengths(), expected);
            expect_types(field, type, precision);
        }

        // Erasing a unit innermost length axis is allowed for complex fields, rejected for real/Hermitian.
        auto unit0_lengths      = lengths;
        unit0_lengths.front()   = 1;
        const auto unit0_bricks = random_bricks(unit0_lengths, 1, false, brick_layout::packed);
        for(size_t a = 1; a < std::size(all_array_types); a++)
        {
            const auto     type = all_array_types[a];
            rocfft_field_t unit0_field(unit0_bricks, type, precision);
            const auto     original = unit0_field;
            if(type == rocfft_array_type_complex_interleaved
               || type == rocfft_array_type_complex_planar)
            {
                ASSERT_NO_THROW(field_test_access::erase_unit_length_axis(unit0_field, 0));
                auto expected = unit0_lengths;
                expected.erase(expected.begin());
                EXPECT_EQ(unit0_field.get_global_data_range().lengths(), expected);
            }
            else
            {
                EXPECT_EQ(
                    outcome_of([&] { field_test_access::erase_unit_length_axis(unit0_field, 0); }),
                    I);
                EXPECT_EQ(unit0_field, original);
                expect_layout(unit0_field.get_global_data_range(),
                              original.get_global_data_range());
            }
            expect_types(unit0_field, type, precision);
        }
    }
}

TEST_F(field_test, counterpart_field_types)
{
    constexpr auto CI = rocfft_array_type_complex_interleaved;
    constexpr auto CP = rocfft_array_type_complex_planar;
    constexpr auto R  = rocfft_array_type_real;
    constexpr auto HI = rocfft_array_type_hermitian_interleaved;
    constexpr auto HP = rocfft_array_type_hermitian_planar;
    const std::pair<rocfft_array_type, rocfft_array_type> cases[]
        = {{CI, CI}, {CP, CP}, {R, HI}, {HI, R}, {HP, HP}};

    for(size_t i = 0; i < num_random_cases; i++)
    {
        auto lengths = random_lengths();
        if(i == 0)
            lengths.front() = 1; // Exercise the Hermitian span-one parity rule.
        const auto precision = random_precision();
        auto       hermitian = lengths;
        hermitian.front()    = lengths.front() / 2 + 1;
        const bool odd       = lengths.front() % 2 != 0;
        for(const auto& [source, target] : cases)
        {
            auto bricks
                = random_bricks(source == HI || source == HP ? hermitian : lengths,
                                1,
                                false,
                                source == R ? brick_layout::padded_real : brick_layout::packed);
            for(auto& brick : bricks)
            {
                const std::array<size_t, 2> offsets
                    = {2 * uniform(0, 5), array_type_is_planar(source) ? uniform(0, 5) : 0};
                brick.layout = data_set_test_access::with_type(
                    std::move(brick.layout), source, precision, offsets);
            }
            const rocfft_field_t field(bricks);
            ASSERT_TRUE(field.has_undistributed_length_axes());
            for(auto placement : {rocfft_placement_inplace, rocfft_placement_notinplace})
            {
                SCOPED_TRACE(testing::Message() << "case " << i << ", source " << source
                                                << ", placement " << placement);
                if(source == HP)
                {
                    EXPECT_FALSE(field.get_other_embarrassingly_parallel_io_field(placement, odd)
                                     .has_value());
                    continue;
                }
                if(source == HI && hermitian.front() == 1)
                    EXPECT_THROW(field.get_other_embarrassingly_parallel_io_field(placement, false),
                                 std::invalid_argument);

                const auto counterpart
                    = field.get_other_embarrassingly_parallel_io_field(placement, odd);
                ASSERT_TRUE(counterpart);
                EXPECT_EQ(counterpart->num_bricks(), bricks.size());
                EXPECT_EQ(counterpart->get_global_data_range().lengths(),
                          target == HI ? hermitian : lengths);
                expect_types(*counterpart, target, precision);
                if(placement == rocfft_placement_notinplace)
                {
                    for(const auto& brick : counterpart->get_bricks())
                    {
                        EXPECT_EQ(brick.layout.strides_and_distances(),
                                  brick.layout.contiguous_strides_and_distances());
                        EXPECT_EQ(brick.layout.get_offsets(), (std::array<size_t, 2>{0, 0}));
                    }
                }
            }
        }
    }
}

TEST_F(field_test, constructor_rejects_inconsistent_embeddings)
{
    for(size_t i = 0; i < num_random_cases; i++)
    {
        const auto lengths   = random_lengths(2);
        auto       bricks    = random_bricks(lengths, 2);
        const auto precision = random_precision();
        set_brick_types(bricks, rocfft_array_type_complex_interleaved, precision);

        // Embedded vs non-embedded bricks with identical length and batch ranks
        auto       mixed_embedded = bricks;
        const auto emb_batch_rank = mixed_embedded[0].layout.get_full_rank() - 1;
        mixed_embedded[0].layout  = mixed_embedded[0].layout.get_data_set_for_len_axes({0});
        for(size_t b = 1; b < mixed_embedded.size(); b++)
        {
            const auto& lay          = mixed_embedded[b].layout;
            mixed_embedded[b].layout = data_set_t(lay.lower(),
                                                  lay.upper(),
                                                  lay.strides_and_distances(),
                                                  rocfft_array_type_complex_interleaved,
                                                  precision,
                                                  emb_batch_rank);
        }
        EXPECT_THROW(rocfft_field_t{mixed_embedded}, std::invalid_argument);
        // Same length rank but different embedded axis subsets
        auto diff_axes      = bricks;
        diff_axes[0].layout = diff_axes[0].layout.get_data_set_for_len_axes({0});
        for(size_t b = 1; b < diff_axes.size(); b++)
            diff_axes[b].layout = diff_axes[b].layout.get_data_set_for_len_axes({1});
        EXPECT_THROW(rocfft_field_t{diff_axes}, std::invalid_argument);
    }
}

TEST_F(field_test, field_for_len_axes_and_embedding_round_trip)
{
    for(size_t i = 0; i < num_random_cases; i++)
    {
        const auto lengths  = random_lengths(i == 0 ? 3 : 1);
        const auto len_rank = lengths.size();
        const auto bricks   = random_bricks(lengths);

        std::set<size_t> all_axes;
        for(size_t d = 0; d < len_rank; d++)
            all_axes.insert(d);

        std::vector<std::set<size_t>> subsets{all_axes};
        if(len_rank > 1)
        {
            // Include one proper subset containing axis 0 and one excluding axis 0.
            std::set<size_t> with_axis0{0};
            std::set<size_t> without_axis0;
            for(size_t d = 1; d < len_rank; d++)
            {
                if(uniform(0, 1))
                    with_axis0.insert(d);
                if(uniform(0, 1))
                    without_axis0.insert(d);
            }
            if(with_axis0.size() == len_rank)
                with_axis0.erase(len_rank - 1);
            if(without_axis0.empty())
                without_axis0.insert(uniform(1, len_rank - 1));
            subsets.push_back(std::move(with_axis0));
            subsets.push_back(std::move(without_axis0));
        }

        for(size_t a = 1; a < std::size(all_array_types); a++)
        {
            const auto type = all_array_types[a];
            for(size_t p = 1; p < std::size(all_precisions); p++)
            {
                const auto           precision = *all_precisions[p];
                const rocfft_field_t field(bricks, type, precision);
                SCOPED_TRACE(testing::Message()
                             << "case " << i << ", type " << a << ", precision " << p);

                EXPECT_THROW(field.get_field_for_len_axes({}), std::invalid_argument);
                EXPECT_THROW(field.get_field_for_len_axes({len_rank}), std::invalid_argument);

                // Non-embedded field returns an identical copy (preserving Hermitian types).
                const auto same_embedding = field.get_embedding_field();
                EXPECT_EQ(same_embedding, field);
                expect_types(same_embedding, type, precision);

                for(const auto& len_dims : subsets)
                {
                    const bool is_full       = len_dims.size() == len_rank;
                    const auto expected_type = is_full ? type : complex_counterpart(type);
                    const auto sub           = field.get_field_for_len_axes(len_dims);

                    expect_types(sub, expected_type, precision);
                    EXPECT_EQ(sub.get_global_data_range().get_len_rank(), len_dims.size());
                    ASSERT_EQ(sub.num_bricks(), field.num_bricks());
                    for(size_t b = 0; b < field.num_bricks(); b++)
                    {
                        EXPECT_EQ(sub.get_brick(b).location, field.get_brick(b).location);
                        expect_layout(
                            sub.get_brick(b).layout,
                            field.get_brick(b).layout.get_data_set_for_len_axes(len_dims));
                    }
                    if(is_full)
                        EXPECT_EQ(sub, field);

                    const auto emb          = sub.get_embedding_field();
                    const auto expected_emb = is_full ? field : field.reinterpret_as(expected_type);
                    EXPECT_EQ(emb, expected_emb);
                    expect_types(emb, expected_type, precision);
                    EXPECT_EQ(emb.get_undistributed_length_dimensions(),
                              field.get_undistributed_length_dimensions());
                }
            }
        }
    }
}

TEST_F(field_test, field_for_undistributed_len_axes_is_undistributed)
{
    for(size_t i = 0; i < num_random_cases; i++)
    {
        // Build a field with at least one distributed length axis and at least one
        // undistributed length axis by splitting along a chosen subset of length axes.
        auto       lengths    = random_lengths(2);
        const auto len_rank   = lengths.size();
        const auto split_axis = uniform(0, len_rank - 1);
        lengths[split_axis]   = std::max<size_t>(lengths[split_axis], 2);

        auto                        bricks = random_bricks(lengths, 1, false, brick_layout::packed);
        const auto                  cut    = uniform(1, lengths[split_axis] - 1);
        std::vector<rocfft_brick_t> split_bricks;
        split_bricks.reserve(bricks.size() * 2);
        for(const auto& brick : bricks)
        {
            auto lower_lo         = brick.layout.lower();
            auto lower_hi         = brick.layout.upper();
            auto upper_lo         = lower_lo;
            auto upper_hi         = lower_hi;
            lower_hi[split_axis]  = cut;
            upper_lo[split_axis]  = cut;
            const auto batch_rank = brick.layout.get_batch_rank();
            const auto strides    = brick.layout.strides_and_distances();
            split_bricks.emplace_back(
                data_set_test_access::untyped(lower_lo, lower_hi, strides, batch_rank),
                brick.location);
            split_bricks.emplace_back(
                data_set_test_access::untyped(upper_lo, upper_hi, strides, batch_rank),
                rocfft_location_t(0, static_cast<int>(split_bricks.size())));
        }

        for(size_t a = 1; a < std::size(all_array_types); a++)
        {
            const auto type = all_array_types[a];
            for(size_t p = 1; p < std::size(all_precisions); p++)
            {
                const auto           precision = *all_precisions[p];
                const rocfft_field_t field(split_bricks, type, precision);
                const auto&          undist = field.get_undistributed_length_dimensions();

                ASSERT_FALSE(field.has_undistributed_length_axes());
                ASSERT_FALSE(undist.empty());
                ASSERT_FALSE(undist.contains(split_axis));

                const auto sub = field.get_field_for_len_axes(undist);
                EXPECT_TRUE(sub.has_undistributed_length_axes());
                EXPECT_EQ(sub.get_undistributed_length_dimensions().size(), undist.size());
                expect_types(sub, complex_counterpart(type), precision);

                // Selecting only the split axis keeps it distributed.
                const auto split_sub = field.get_field_for_len_axes({split_axis});
                EXPECT_FALSE(split_sub.has_undistributed_length_axes());
                EXPECT_TRUE(split_sub.get_undistributed_length_dimensions().empty());
            }
        }
    }
}
