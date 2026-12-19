// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Activation forward and backward on tensors that are not packed NCHW: channels-last, padded,
// packed in different layouts, transposed 2D, rank 3 and rank 1. Padded rows cover the 2D
// shortcut, and packed tensors that differ only in the strides of unit dimensions or in rank,
// rank 5 included, cover the packed kernel. Sequences of problems on one handle check that each
// problem gets its own cached invoker. Every case runs on a fresh handle, so no invoker cached by
// another test can mask or cause a failure. Output buffers carry a guard region past their
// element space, and every slot the output does not address must keep its sentinel, so a write
// outside the output fails the test.

#include <miopen/activ.hpp>
#include <miopen/handle.hpp>
#include <miopen/miopen.h>
#include <miopen/tensor.hpp>

#include <fusionHost.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <ostream>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr double kAlpha = 0.95;
constexpr double kBeta  = 2.3;
constexpr double kGamma = 3.4;

constexpr std::size_t kGuard = 256;
constexpr float kSentinel    = -12345.0f;

struct Layout
{
    std::vector<std::size_t> lens;
    std::vector<std::size_t> strides;
};

// Layouts of x, y, dy and dx for one problem; the forward test uses x and y only.
struct StridedCase
{
    std::string name;
    Layout x;
    Layout y;
    Layout dy;
    Layout dx;
};

std::ostream& operator<<(std::ostream& os, const StridedCase& c) { return os << c.name; }

std::string ModeName(miopenActivationMode_t mode)
{
    return mode == miopenActivationLOGISTIC ? "Logistic" : "LeakyRelu";
}

std::size_t ElementSpace(const Layout& layout)
{
    std::size_t space = 1;
    for(std::size_t d = 0; d < layout.lens.size(); ++d)
    {
        space += (layout.lens[d] - 1) * layout.strides[d];
    }
    return space;
}

// Memory offset of every element, in row-major order of the lengths.
std::vector<std::size_t> Offsets(const Layout& layout)
{
    std::size_t count = 1;
    for(const auto len : layout.lens)
    {
        count *= len;
    }
    std::vector<std::size_t> offsets(count);
    for(std::size_t i = 0; i < count; ++i)
    {
        std::size_t rem    = i;
        std::size_t offset = 0;
        for(std::size_t d = layout.lens.size(); d-- > 0;)
        {
            offset += (rem % layout.lens[d]) * layout.strides[d];
            rem /= layout.lens[d];
        }
        offsets[i] = offset;
    }
    return offsets;
}

miopen::TensorDescriptor Desc(const Layout& layout)
{
    return miopen::TensorDescriptor{miopenFloat, layout.lens, layout.strides};
}

// A buffer for @p layout holding @p values at its elements and the sentinel everywhere else,
// including a guard region past the element space.
std::vector<float> Scatter(const Layout& layout, const std::vector<float>& values)
{
    std::vector<float> buffer(ElementSpace(layout) + kGuard, kSentinel);
    const auto offsets = Offsets(layout);
    for(std::size_t i = 0; i < offsets.size(); ++i)
    {
        buffer[offsets[i]] = values[i];
    }
    return buffer;
}

std::vector<float> Values(std::size_t count, int seed)
{
    std::vector<float> values(count);
    for(std::size_t i = 0; i < count; ++i)
    {
        // Values in [-2, 2], negative ones included so that LEAKYRELU takes both branches.
        values[i] = static_cast<float>(static_cast<int>((i * 37 + seed) % 41) - 20) / 10.0f;
    }
    return values;
}

// Checks the elements of @p buffer against @p expected and that every other slot kept the
// sentinel.
void ExpectOutput(const std::string& what,
                  const Layout& layout,
                  const std::vector<float>& buffer,
                  const std::vector<float>& expected)
{
    const auto offsets = Offsets(layout);
    std::vector<bool> addressed(buffer.size(), false);
    std::size_t mismatches = 0;
    for(std::size_t i = 0; i < offsets.size(); ++i)
    {
        addressed[offsets[i]] = true;
        const auto tolerance  = 1e-5 + 1e-5 * std::fabs(expected[i]);
        if(!(std::fabs(buffer[offsets[i]] - expected[i]) <= tolerance))
        {
            if(mismatches++ < 5)
            {
                ADD_FAILURE() << what << ": element " << i << " is " << buffer[offsets[i]]
                              << ", expected " << expected[i];
            }
        }
    }
    EXPECT_EQ(mismatches, 0) << what << ": wrong elements out of " << offsets.size();

    std::size_t clobbered = 0;
    for(std::size_t slot = 0; slot < buffer.size(); ++slot)
    {
        if(!addressed[slot] && buffer[slot] != kSentinel)
        {
            if(clobbered++ < 5)
            {
                ADD_FAILURE() << what << ": wrote offset " << slot << " outside the output";
            }
        }
    }
    EXPECT_EQ(clobbered, 0) << what << ": slots written outside the output";
}

void RunForward(const miopen::Handle& handle, miopenActivationMode_t mode, const StridedCase& c)
{
    const auto count = Offsets(c.x).size();
    const auto x     = Values(count, 3);
    std::vector<float> expected(count);
    activationHostInfer(mode, kGamma, kBeta, kAlpha, x, expected);

    const auto x_dev = handle.Write(Scatter(c.x, x));
    auto y_host      = Scatter(c.y, std::vector<float>(count, kSentinel));
    const auto y_dev = handle.Write(y_host);

    const auto activ      = miopen::ActivationDescriptor{mode, kAlpha, kBeta, kGamma};
    const float alpha_one = 1.0f;
    const float beta_zero = 0.0f;
    const auto status     = activ.Forward(
        handle, &alpha_one, Desc(c.x), x_dev.get(), &beta_zero, Desc(c.y), y_dev.get());
    ASSERT_EQ(status, miopenStatusSuccess);

    y_host = handle.Read<float>(y_dev, y_host.size());
    ExpectOutput(c.name + " forward y", c.y, y_host, expected);
}

void RunBackward(const miopen::Handle& handle, miopenActivationMode_t mode, const StridedCase& c)
{
    const auto count = Offsets(c.x).size();
    const auto x     = Values(count, 3);
    const auto dy    = Values(count, 11);
    std::vector<float> y(count);
    activationHostInfer(mode, kGamma, kBeta, kAlpha, x, y);
    std::vector<float> expected(count);
    activationHostBwd(mode, kGamma, kBeta, kAlpha, dy, x, y, expected);

    const auto x_dev  = handle.Write(Scatter(c.x, x));
    const auto y_dev  = handle.Write(Scatter(c.y, y));
    const auto dy_dev = handle.Write(Scatter(c.dy, dy));
    auto dx_host      = Scatter(c.dx, std::vector<float>(count, kSentinel));
    const auto dx_dev = handle.Write(dx_host);

    const auto activ      = miopen::ActivationDescriptor{mode, kAlpha, kBeta, kGamma};
    const float alpha_one = 1.0f;
    const float beta_zero = 0.0f;
    const auto status     = activ.Backward(handle,
                                       &alpha_one,
                                       Desc(c.y),
                                       y_dev.get(),
                                       Desc(c.dy),
                                       dy_dev.get(),
                                       Desc(c.x),
                                       x_dev.get(),
                                       &beta_zero,
                                       Desc(c.dx),
                                       dx_dev.get());
    ASSERT_EQ(status, miopenStatusSuccess);

    dx_host = handle.Read<float>(dx_dev, dx_host.size());
    ExpectOutput(c.name + " backward dx", c.dx, dx_host, expected);
}

const Layout kNchw2344{{2, 3, 4, 4}, {48, 16, 4, 1}};
const Layout kNhwc2344{{2, 3, 4, 4}, {48, 1, 12, 3}};
const Layout kNhwcPadded2344{{2, 3, 4, 4}, {64, 1, 16, 4}};
const Layout kNchwPaddedRows2344{{2, 3, 4, 4}, {96, 32, 8, 1}};

std::vector<StridedCase> Cases()
{
    return {
        // An N stride equal to C*H*W used to hide the channels-last x from the strided path.
        {"ChannelsLastIntoPaddedChannelsLast",
         kNhwc2344,
         kNhwcPadded2344,
         kNchw2344,
         kNhwcPadded2344},
        // Both packed, in different layouts: no flat walk serves the pair.
        {"PackedMixedLayouts", kNchw2344, kNhwc2344, kNhwc2344, kNchw2344},
        {"PaddedRowsNchw", kNchwPaddedRows2344, kNchw2344, kNchwPaddedRows2344, kNchw2344},
        // Odd element count, so every tensor is read one element at a time.
        {"OddChannelsLast",
         {{1, 3, 5, 7}, {105, 1, 21, 3}},
         {{1, 3, 5, 7}, {105, 35, 7, 1}},
         {{1, 3, 5, 7}, {105, 1, 21, 3}},
         {{1, 3, 5, 7}, {105, 35, 7, 1}}},
        // The innermost axis is not contiguous, which the 2D shortcut cannot read.
        {"Transposed2D", {{4, 6}, {1, 4}}, {{4, 6}, {6, 1}}, {{4, 6}, {6, 1}}, {{4, 6}, {1, 4}}},
        {"Rank3ChannelsLast",
         {{3, 4, 5}, {1, 15, 3}},
         {{3, 4, 5}, {20, 5, 1}},
         {{3, 4, 5}, {1, 15, 3}},
         {{3, 4, 5}, {20, 5, 1}}},
        // Rank 1 has no row stride or height for the solvers to read.
        {"Rank1Packed", {{37}, {1}}, {{37}, {1}}, {{37}, {1}}, {{37}, {1}}},
        {"Rank1Strided", {{37}, {2}}, {{37}, {1}}, {{37}, {3}}, {{37}, {1}}},
        // Padded rows with a unit innermost stride, which the 2D shortcut reads row by row.
        {"PaddedRows2D",
         {{8, 12}, {16, 1}},
         {{8, 12}, {12, 1}},
         {{8, 12}, {16, 1}},
         {{8, 12}, {12, 1}}},
        {"PaddedRowsSingleImage",
         {{1, 1, 5, 6}, {40, 40, 8, 1}},
         {{1, 1, 5, 6}, {30, 30, 6, 1}},
         {{1, 1, 5, 6}, {40, 40, 8, 1}},
         {{1, 1, 5, 6}, {30, 30, 6, 1}}},
        // Packed with one element order, differing only in the strides of unit dimensions or
        // in rank, so the packed kernel walks them in step.
        {"PackedUnitDimStrides",
         {{1, 3, 4, 4}, {48, 16, 4, 1}},
         {{1, 3, 4, 4}, {7, 16, 4, 1}},
         {{1, 3, 4, 4}, {7, 16, 4, 1}},
         {{1, 3, 4, 4}, {48, 16, 4, 1}}},
        {"Rank5PackedUnitDimStrides",
         {{2, 1, 4, 4, 4}, {64, 64, 16, 4, 1}},
         {{2, 1, 4, 4, 4}, {64, 1, 16, 4, 1}},
         {{2, 1, 4, 4, 4}, {64, 1, 16, 4, 1}},
         {{2, 1, 4, 4, 4}, {64, 64, 16, 4, 1}}},
        {"Rank5IntoRank4Packed",
         {{2, 1, 4, 4, 4}, {64, 64, 16, 4, 1}},
         {{2, 4, 4, 4}, {64, 16, 4, 1}},
         {{2, 4, 4, 4}, {64, 16, 4, 1}},
         {{2, 1, 4, 4, 4}, {64, 64, 16, 4, 1}}},
    };
}

} // namespace

struct GPU_ActivationStrided_FP32
    : public ::testing::TestWithParam<std::tuple<miopenActivationMode_t, StridedCase>>
{
};

TEST_P(GPU_ActivationStrided_FP32, Forward)
{
    const auto& [mode, c] = GetParam();
    const auto handle     = miopen::Handle{};
    RunForward(handle, mode, c);
}

TEST_P(GPU_ActivationStrided_FP32, Backward)
{
    const auto& [mode, c] = GetParam();
    const auto handle     = miopen::Handle{};
    RunBackward(handle, mode, c);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_ActivationStrided_FP32,
                         ::testing::Combine(::testing::Values(miopenActivationLOGISTIC,
                                                              miopenActivationLEAKYRELU),
                                            ::testing::ValuesIn(Cases())),
                         [](const auto& info) {
                             return ModeName(std::get<0>(info.param)) + "_" +
                                    std::get<1>(info.param).name;
                         });

namespace {

// Problems run in order on one handle, each needing its own invoker.
struct StridedSequence
{
    std::string name;
    std::vector<StridedCase> problems;
};

std::ostream& operator<<(std::ostream& os, const StridedSequence& s) { return os << s.name; }

StridedCase Packed(const std::string& name, const std::vector<std::size_t>& lens)
{
    std::vector<std::size_t> strides(lens.size(), 1);
    for(std::size_t d = lens.size() - 1; d-- > 0;)
    {
        strides[d] = strides[d + 1] * lens[d + 1];
    }
    const Layout layout{lens, strides};
    return {name, layout, layout, layout, layout};
}

std::vector<StridedSequence> Sequences()
{
    const StridedCase paddedRows{
        "PaddedRows", kNchwPaddedRows2344, kNchw2344, kNchwPaddedRows2344, kNchw2344};
    const StridedCase channelsLast{"ChannelsLast",
                                   {{1, 2, 4, 4}, {64, 1, 16, 4}},
                                   {{1, 2, 4, 4}, {32, 16, 4, 1}},
                                   {{1, 2, 4, 4}, {64, 1, 16, 4}},
                                   {{1, 2, 4, 4}, {32, 16, 4, 1}}};
    const auto wide   = Packed("Packed8x768", {8, 768});
    const auto narrow = Packed("Packed68x9", {68, 9});
    const auto image  = Packed("Packed4x3x8x3", {4, 3, 8, 3});
    const auto column = Packed("Packed1x1x28x1", {1, 1, 28, 1});
    return {
        // Non-packed with the same height and width: the second used to run a kernel built
        // for the first problem's lengths and strides.
        {"NonPackedSameRows", {paddedRows, channelsLast, paddedRows}},
        // Packed problems whose unseparated key fields used to concatenate to the same
        // network config, so the second ran with the first problem's element count.
        {"PackedSameKeyDigits", {wide, narrow, wide}},
        {"PackedSameKeyDigitsRank4", {image, column, image}},
    };
}

} // namespace

struct GPU_ActivationStridedSequence_FP32
    : public ::testing::TestWithParam<std::tuple<miopenActivationMode_t, StridedSequence>>
{
};

TEST_P(GPU_ActivationStridedSequence_FP32, Forward)
{
    const auto& [mode, sequence] = GetParam();
    const auto handle            = miopen::Handle{};
    for(const auto& problem : sequence.problems)
    {
        RunForward(handle, mode, problem);
    }
}

TEST_P(GPU_ActivationStridedSequence_FP32, Backward)
{
    const auto& [mode, sequence] = GetParam();
    const auto handle            = miopen::Handle{};
    for(const auto& problem : sequence.problems)
    {
        RunBackward(handle, mode, problem);
    }
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_ActivationStridedSequence_FP32,
                         ::testing::Combine(::testing::Values(miopenActivationLOGISTIC,
                                                              miopenActivationLEAKYRELU),
                                            ::testing::ValuesIn(Sequences())),
                         [](const auto& info) {
                             return ModeName(std::get<0>(info.param)) + "_" +
                                    std::get<1>(info.param).name;
                         });
