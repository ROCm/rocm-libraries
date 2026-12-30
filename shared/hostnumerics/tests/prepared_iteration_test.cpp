// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <vector>

#include <roc/hostnumerics/generation.hpp>
#include <roc/hostnumerics/reduction.hpp>
#include <roc/hostnumerics/tensor_operations.hpp>

#include "detail/generation_values.hpp"
#include "detail/index_selection.hpp"
#include "detail/layout_iteration.hpp"
#include "detail/runtime_tensor_io.hpp"
#include "test_support.hpp"

using roc::hostnumerics::test::truncateAndWrap;

using namespace roc::hostnumerics;

TEST(PreparedIteration, ScalarCodecsAgreeWithCheckedAccessForEveryType) {
    for (size_t value = 0; value < static_cast<size_t>(ScalarType::Count); ++value) {
        const auto type = static_cast<ScalarType>(value);
        if (!isConcreteScalarType(type)) continue;
        const Layout layout(Shape{2, 3}, {-7, 2}, 7);
        Tensor checked(type, layout), prepared(type, layout);
        const detail::RuntimeTensorWriter<double> writer(prepared);
        const detail::RuntimeTensorReader<double> reader(prepared);
        const detail::RuntimeQuantizer<double> quantize(type);
        for (size_t row = 0; row < 2; ++row)
            for (size_t column = 0; column < 3; ++column) {
                const double number = static_cast<double>(row + column) * 1.125;
                checked.storeFrom({row, column}, number, truncateAndWrap);
                writer.store({row, column}, number);
                const auto expected = checked.loadAs<double>({row, column}, truncateAndWrap);
                EXPECT_EQ(reader({row, column}), expected);
                EXPECT_EQ(quantize(number), expected);
            }
        EXPECT_TRUE(std::equal(checked.rawEncodedBackingStorage().begin(),
                               checked.rawEncodedBackingStorage().end(),
                               prepared.rawEncodedBackingStorage().begin()));
    }
}

TEST(PreparedIteration, ZeroStrideHugeCoordinatesDoNotOverflowSignedOffsets) {
    Tensor tensor(ScalarType::Float32, Layout(Shape{SIZE_MAX}, {0}, 0));
    tensor.storeFrom({0}, 7.0f, truncateAndWrap);
    const detail::RuntimeTensorReader<float> reader(tensor);
    EXPECT_EQ(reader({SIZE_MAX - 1}), 7.0f);
    const detail::RuntimeVectorReader<float> vector(tensor);
    EXPECT_EQ(vector[SIZE_MAX - 1], 7.0f);
    EXPECT_EQ(detail::preparedElementOffset(tensor.layout(), std::array<size_t, 1>{SIZE_MAX - 1}),
              0);
}

TEST(PreparedIteration, PreconditionsAreDiagnosedInDebug) {
#ifdef NDEBUG
    GTEST_SKIP() << "Prepared execution assertions are enabled in Debug builds.";
#else
    const detail::IndexIteration plan(Shape{2, 3}, std::vector<size_t>{0, 1});
    std::array<size_t, 2> point{};
    EXPECT_DEATH(plan.coordinates(0, std::span<size_t>(point).first(1)), "result.size()");
    EXPECT_DEATH(plan.coordinates(plan.count(), point), "index < m_count");
    const detail::IndexIteration empty(Shape{0}, std::vector<size_t>{0});
    EXPECT_DEATH(empty.coordinates(0, std::span<size_t>(point).first(1)), "index < m_count");
    const std::array<size_t, 2> outside{2, 0};
    EXPECT_DEATH((void)plan.linearIndex(outside), "validCoordinates");
    point = {0, 3};
    EXPECT_DEATH((void)plan.advance(point), "validCoordinates");
    const Layout layout(Shape{2, 3}, {3, 1}, 0);
    EXPECT_DEATH((void)detail::preparedElementOffset(layout, {}), "indices.size()");
    EXPECT_DEATH((void)detail::preparedElementOffset(layout, outside), "indices\\[axis\\]");
#endif
}

TEST(PreparedIteration, CheckedAndPreparedOffsetsAgreeForEveryPermutation) {
    const Shape shape{2, 3, 4};
    std::array<size_t, 3> order{0, 1, 2};
    do {
        const Layout layout = Layout::contiguous(shape, Permutation(order));
        const detail::IndexIteration plan(shape, order);
        std::array<size_t, 3> point{};
        for (size_t index = 0; index < plan.count(); ++index) {
            plan.coordinates(index, point);
            const auto checked = layout.elementOffset(point);
            ASSERT_TRUE(checked);
            EXPECT_EQ(*checked, static_cast<ptrdiff_t>(index));
            EXPECT_EQ(detail::preparedElementOffset(layout, point), *checked);
        }
    } while (std::next_permutation(order.begin(), order.end()));
}

TEST(PreparedIteration, PermutationsAndScalarHaveCorrectLoopBounds) {
    const Shape shape{2, 3, 4};
    std::vector<size_t> order{0, 1, 2};
    do {
        const detail::IndexIteration plan(shape, order);
        std::array<size_t, 3> point{};
        for (size_t index = 0; index < plan.count(); ++index) {
            EXPECT_EQ(shape.coordinates(index, Permutation(order)),
                      (std::vector<size_t>(point.begin(), point.end())));
            EXPECT_EQ(plan.linearIndex(point), index);
            EXPECT_EQ(plan.advance(point), index + 1 < plan.count());
        }
    } while (std::next_permutation(order.begin(), order.end()));
    const detail::IndexIteration scalar(Shape{}, {});
    EXPECT_EQ(scalar.count(), 1);
    EXPECT_EQ(scalar.linearIndex({}), 0);
    EXPECT_FALSE(scalar.advance({}));
    EXPECT_EQ(detail::IndexIteration(Shape{3, 0, 4}, std::vector<size_t>{0, 1, 2}).count(), 0);
    EXPECT_THROW(detail::IndexIteration(shape, std::vector<size_t>{0, 0, 2}), std::runtime_error);
}

TEST(PreparedIteration, IndexOrdersAgreeWithShapeAndLayout) {
    const Shape shape{2, 3, 4};
    std::vector<size_t> order{0, 1, 2};
    do {
        const detail::IndexIteration plan(shape, order);
        const Layout layout = Layout::contiguous(shape, Permutation(order));
        std::vector<size_t> point(shape.rank());
        for (const size_t index : std::set<size_t>{1, 7, 23}) {
            plan.coordinates(index, point);
            EXPECT_EQ(point, shape.coordinates(index, Permutation(order)));
            EXPECT_EQ(shape.linearIndex(point, Permutation(order)), index);
            const auto offset = layout.elementOffset(point);
            ASSERT_TRUE(offset);
            EXPECT_EQ(*offset, static_cast<ptrdiff_t>(index));
        }
    } while (std::next_permutation(order.begin(), order.end()));
}

TEST(PreparedIteration, PublicAccessChecksAndValueReturningConversion) {
    Tensor tensor(ScalarType::Float32, Shape{2});
    EXPECT_THROW(tensor.loadAs<float>({2}, truncateAndWrap), std::runtime_error);
    EXPECT_THROW(tensor.storeFrom({2}, 1.0f, truncateAndWrap), std::runtime_error);
    tensor.storeFrom({0}, 1.75f, truncateAndWrap);
    const detail::RuntimeTensorReader<int64_t> integerReader(tensor);
    EXPECT_EQ(integerReader({0}), 1);
    const auto affine = GenerationRecipe::realOnly(
        GenerationRecipe::affineIndexRemainder(
            {.dimensionCoefficients = {std::numeric_limits<int64_t>::max()},
             .offset = 1,
             .positiveDivisor = 7}),
        0);
    EXPECT_THROW(generate(tensor, affine, Permutation::identity(1)), std::runtime_error);
    EXPECT_EQ(tensor.loadAs<float>({0}, truncateAndWrap), 1.75f);
}

TEST(PreparedIteration, HugeZeroStrideRunAndInvalidEmptyOrders) {
    const Layout layout(Shape{SIZE_MAX}, {0}, 0);
    for (auto range :
         {IndexRange(SIZE_MAX - 2, SIZE_MAX, 1), IndexRange(1, SIZE_MAX, SIZE_MAX / 2 + 1)}) {
        size_t calls = 0;
        detail::forEachOffsetRun(
            std::array{&layout, &layout}, Permutation{0}, range,
            [&](const detail::OffsetRun<2>& run) {
                run.forEach([&](size_t index, ptrdiff_t first, ptrdiff_t second) {
                    EXPECT_EQ(index, range.start() + calls * range.stride());
                    EXPECT_EQ(first, 0);
                    EXPECT_EQ(second, 0);
                    ++calls;
                });
            });
        EXPECT_EQ(calls, 2);
    }
    EXPECT_THROW(detail::forEachOffsetRun(std::array{&layout, &layout}, Permutation{},
                                          IndexRange::all(0), [](const detail::OffsetRun<2>&) {}),
                 std::runtime_error);
}

TEST(PreparedIteration, SelectedRunsFoldOnlyAxesSharedByAllLayouts) {
    const Shape shape{2, 3, 1, 4};
    const Layout reversed(shape, {-12, -4, PTRDIFF_MIN, -1}, 23);
    const Layout scalar(shape, {0, 0, 0, 0}, 2);
    const Layout pitched(shape, {15, 4, 0, 1}, 0);
    const detail::IndexSelection selection(shape, IndexRange(2, 23, 3),
                                           Permutation::identity(shape.rank()));
    std::vector<size_t> lengths;
    size_t visited = 0;
    selection.forEachRun(std::array{&reversed, &scalar, &pitched}, [&](const auto& run) {
        lengths.push_back(run.count);
        run.forEach([&](size_t index, ptrdiff_t a, ptrdiff_t b, ptrdiff_t out) {
            EXPECT_EQ(index, 2 + 3 * visited++);
            EXPECT_EQ(a, 23 - static_cast<ptrdiff_t>(index));
            EXPECT_EQ(b, 2);
            EXPECT_EQ(out, static_cast<ptrdiff_t>(index + 3 * (index / 12)));
        });
    });
    EXPECT_EQ(lengths, (std::vector<size_t>{4, 3}));
}

TEST(PreparedIteration, AffinePrefixOverflowFailsBeforeAnyOutputWrite) {
    Tensor tensor(ScalarType::Float32, Shape{2, 2});
    generate(tensor, GenerationRecipe::realOnly(GenerationRecipe::constant({.value = 7.0}), 0),
             Permutation::identity(2));
    const auto recipe =
        GenerationRecipe::realOnly(GenerationRecipe::affineIndexRemainder({
                                       .dimensionCoefficients = {1, -1},
                                       .offset = std::numeric_limits<int64_t>::max(),
                                       .positiveDivisor = 7,
                                   }),
                                   0);
    EXPECT_THROW(generate(tensor, recipe, Permutation::identity(2)), std::runtime_error);
    EXPECT_EQ(tensor.loadAs<float>({0, 0}, truncateAndWrap), 7.0f);
}

TEST(PreparedIteration, AffineProductsAcceptInt64MinimumAndRejectOverflowBeforeWriting) {
    const auto recipe = [](int64_t coefficient) {
        return GenerationRecipe::realOnly(
            GenerationRecipe::affineIndexRemainder(
                {.dimensionCoefficients = {coefficient}, .positiveDivisor = 7}),
            0);
    };
    constexpr auto halfMinimum = std::numeric_limits<int64_t>::min() / 2;
    const auto valid = recipe(halfMinimum);
    Tensor output(ScalarType::Int32, Shape{3});
    generate(output, valid, Permutation::identity(1));
    EXPECT_EQ(output.loadAs<int32_t>({1}, truncateAndWrap), -4);
    EXPECT_EQ(output.loadAs<int32_t>({2}, truncateAndWrap), -1);
    output.storeFrom({2}, 19, truncateAndWrap);
    generateAt(output, 2, valid, Permutation::identity(1));
    EXPECT_EQ(output.loadAs<int32_t>({2}, truncateAndWrap), -1);

    output.storeFrom({0}, 19, truncateAndWrap);
    for (int64_t coefficient : {halfMinimum - 1, -halfMinimum}) {
        EXPECT_THROW(generate(output, recipe(coefficient), Permutation::identity(1)),
                     std::runtime_error);
        EXPECT_EQ(output.loadAs<int32_t>({0}, truncateAndWrap), 19);
    }
}

TEST(PreparedIteration, ElementwiseSelectionUsesPermutationAndRejectsInvalidEmptyOrders) {
    const Shape shape{2, 3, 4};
    Tensor input(ScalarType::Float32, shape), output(ScalarType::Float32, shape);
    generate(input, GenerationRecipe::realOnly(GenerationRecipe::serialIndex(), 0),
             Permutation::identity(shape.rank()));
    const Tensor one = Tensor::scalar(ScalarType::Float32, 1.0f, truncateAndWrap);
    const Permutation order{1, 0, 2};
    const auto check = [&](const auto& selection) {
        generate(output, GenerationRecipe::realOnly(GenerationRecipe::constant({.value = -7}), 0),
                 Permutation::identity(shape.rank()));
        addInto(input, one, output, ScalarType::Float32, selection, order);
        std::set<size_t> selected;
        shape.forEachCoordinate(selection, order,
                                [&](size_t index, auto) { selected.insert(index); });
        for (size_t index = 0; index < shape.elementCount(); ++index) {
            const auto coordinates = shape.coordinates(index, order);
            const bool included =
                std::find(selected.begin(), selected.end(), index) != selected.end();
            EXPECT_EQ(output.loadAs<float>(coordinates, truncateAndWrap),
                      included ? input.loadAs<float>(coordinates, truncateAndWrap) + 1.0f : -7.0f);
        }
    };
    check(IndexRange::all(shape.elementCount()));
    check(IndexRange(1, 16, 3));
    check(std::set<size_t>{});
    check(std::set<size_t>{5, 6, 7, 8});
    check(std::set<size_t>{1, 7, 19});
    for (const Shape& emptyOrScalar : {Shape{2, 0, 4}, Shape{}}) {
        Tensor tensor(ScalarType::Float32, emptyOrScalar);
        const Permutation invalidOrder{0, 1};
        const auto checkEmpty = [&](const auto& selection) {
            EXPECT_THROW(addInto(tensor, one, tensor, ScalarType::Float32, selection, invalidOrder),
                         std::runtime_error);
            EXPECT_THROW(activateInto(tensor, tensor, ReluActivation{}, ScalarType::Float32,
                                      selection, invalidOrder),
                         std::runtime_error);
        };
        checkEmpty(IndexRange::all(emptyOrScalar.elementCount()));
        checkEmpty(std::set<size_t>{});
    }
}

TEST(PreparedIteration, GenerationUsesTheOrderOfEachCall) {
    const auto recipe = GenerationRecipe::realOnly(GenerationRecipe::serialIndex(), 0);
    const Permutation order{2, 1, 0};
    const auto tensor = generate(ScalarType::Float32, Shape{2, 3, 4}, recipe, order);
    EXPECT_EQ(tensor.loadAs<float>({1, 0, 2}, truncateAndWrap), 13.0f);
    const Tensor selected = tensor.copySelectedElements(std::array<size_t, 2>{1, 7}, order);
    EXPECT_EQ(selected.loadAs<float>({0}, truncateAndWrap), 1.0f);
    EXPECT_EQ(selected.loadAs<float>({1}, truncateAndWrap), 7.0f);

    const auto other =
        generate(ScalarType::Float32, Shape{2, 3, 4}, recipe, Permutation::identity(3));
    EXPECT_EQ(other.loadAs<float>({1, 0, 2}, truncateAndWrap), 14.0f);
    EXPECT_THROW(generate(other, recipe, Permutation{}), std::runtime_error);
    EXPECT_THROW(generateAt(other, 0, recipe, Permutation{}), std::runtime_error);
    EXPECT_EQ(other.loadAs<float>({1, 0, 2}, truncateAndWrap), 14.0f);
    Tensor empty(ScalarType::Float32, Shape{2, 0});
    EXPECT_THROW(generate(empty, recipe, order), std::runtime_error);
    EXPECT_NO_THROW(generate(ScalarType::Float32, Shape{}, recipe, Permutation{}));
}

TEST(PreparedIteration, EncodedExponentIntervalSupportsFullIntRange) {
    const RandomEncodedExponentGenerationParameters parameters{
        .lowerUnbiasedExponent = std::numeric_limits<int>::min(),
        .upperUnbiasedExponent = std::numeric_limits<int>::max(),
    };
    const auto plan = detail::prepareEncodedExponent(parameters, ScalarType::Float32);
    EXPECT_EQ(plan.lowerExponent, std::numeric_limits<int>::min());
    EXPECT_EQ(plan.exponentCount, uint64_t{1} << 32);
    const auto recipe =
        GenerationRecipe::realOnly(GenerationRecipe::randomEncodedExponent(parameters), 0);
    EXPECT_NO_THROW(
        generate(Tensor(ScalarType::Float32, Shape{64}), recipe, Permutation::identity(1)));
}

TEST(PreparedIteration, EncodedExponentDecodersMatchTensorAccessForEveryFloatingType) {
    for (size_t value = 0; value < scalarTypeCount; ++value) {
        const auto type = static_cast<ScalarType>(value);
        const auto& info = scalarTypeInfo(type);
        if (info.category != ScalarCategory::FloatingPoint) continue;
        SCOPED_TRACE(info.name);
        const auto plan = detail::prepareEncodedExponent({}, type);
        for (uint64_t raw :
             {uint64_t{0}, uint64_t{1}, uint64_t{0x17}, std::numeric_limits<uint64_t>::max()}) {
            const auto storage =
                std::as_bytes(std::span(&raw, 1)).first((info.storageBits + 7) / 8);
            const auto tensor =
                Tensor::copyEncodedBackingStorage(type, Layout(Shape{}, {}, 0), storage);
            const double expected = tensor.loadAs<double>({}, truncateAndWrap);
            const double decoded = plan.decode(raw);
            if (std::isnan(expected))
                EXPECT_TRUE(std::isnan(decoded));
            else
                EXPECT_EQ(decoded, expected);
        }
    }
}
