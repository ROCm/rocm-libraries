// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Unit tests for the ConvHipConv solver (hipconv-backed convolution).
//
// Restrictions enforced by ConvHipConv::IsApplicable:
//   - 2D or 3D convolution: on gfx950 hipconv runs dense fprop and dgrad, grouped and
//     depthwise convolutions in 3D, and other 3D convolutions where they reduce to 2D
//   - packed tensors
//   - fp16, bf16, or fp32 with tf32 compute enabled
//   - NHWC/NDHWC, or 2D NCHW (served by transposing through NHWC scratch); 3D NCDHW is
//     not applicable, MakeTransposePlan() being 4D
//   - architectures recognised by hipconv (gfx950, gfx1250, gfx1250-strict)
//   - the hipconv library must have a valid kernel for the (params, direction) tuple

#include "unit_conv_solver.hpp"

#include <miopen/conv/solvers.hpp>
#include <miopen/convolution.hpp>
#include <miopen/solver_id.hpp>
#include <miopen/conv/data_invoke_params.hpp>
#include <miopen/conv/wrw_invoke_params.hpp>
#include <miopen/errors.hpp>

#include "../workspace.hpp"
#include "conv_common.hpp"
#include "conv_tensor_gen.hpp"
#include "get_handle.hpp"
#include "tensor_holder.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>

MIOPEN_LIB_ENV_VAR(MIOPEN_ENABLE_HIPCONV_FAST)

#if defined(MIOPEN_USE_HIPCONV) && MIOPEN_USE_HIPCONV

namespace {

using TestCase = miopen::unit_tests::ConvTestCase;

// Small representative cases (one per channels-per-group family) for smoke runs.
//
// Run in both layouts: NHWC reaches hipconv directly, NCHW exercises the solver's
// NCHW<->NHWC staging (input/weight transposes in, result transposed back out).
//
// tf32_compute selects tf32 MFMA compute for an fp32 problem: ConvHipConv's
// IsSupportedProblem() only allows fp32 via UseTF32(), plain pedantic fp32 is not
// applicable.
auto GetConvSmokeTestCases(miopenDataType_t datatype,
                           miopenTensorLayout_t layout,
                           bool tf32_compute = false)
{
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {4, 64, 8, 1}}, {datatype, layout, {64,  4, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 16, false, tf32_compute}}, // 4c
        TestCase{{datatype, layout, {4, 16, 8, 1}}, {datatype, layout, {16,  8, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1},  2, false, tf32_compute}}, // 8c
        TestCase{{datatype, layout, {4, 32, 8, 1}}, {datatype, layout, {32, 16, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1},  2, false, tf32_compute}}, // 16c
        TestCase{{datatype, layout, {4, 64, 8, 1}}, {datatype, layout, {64, 32, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1},  2, false, tf32_compute}}, // 32c
        // clang-format on
    };
}

// The same cases at depth 2, with depth left unconvolved so each folds into the batch.
//
// NDHWC only: 3D reaches hipconv directly, and the NCDHW staging path does not exist.
auto GetConv3dSmokeTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNDHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {4, 64, 2, 8, 1}}, {datatype, layout, {64,  4, 1, 3, 3}}, datatype, {{0, 1, 1}, {1, 1, 1}, {1, 1, 1}, 16, false, tf32_compute}}, // 4c
        TestCase{{datatype, layout, {4, 16, 2, 8, 1}}, {datatype, layout, {16,  8, 1, 3, 3}}, datatype, {{0, 1, 1}, {1, 1, 1}, {1, 1, 1},  2, false, tf32_compute}}, // 8c
        TestCase{{datatype, layout, {4, 32, 2, 8, 1}}, {datatype, layout, {32, 16, 1, 3, 3}}, datatype, {{0, 1, 1}, {1, 1, 1}, {1, 1, 1},  2, false, tf32_compute}}, // 16c
        TestCase{{datatype, layout, {4, 64, 2, 8, 1}}, {datatype, layout, {64, 32, 1, 3, 3}}, datatype, {{0, 1, 1}, {1, 1, 1}, {1, 1, 1},  2, false, tf32_compute}}, // 32c
        // clang-format on
    };
}

// The same cases with the depth dimension convolved instead of the spatial ones.
//
// Distinct from the above in where the filter's non-unit extent sits: here it is
// z, which a solver reading only y and x drops. No tf32 instantiation, because
// hipconv has no kernel for these at fp32. gfx950 only: they unfold to vertical filters.
auto GetConv3dDepthSmokeTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNDHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {4, 64, 8, 8, 1}}, {datatype, layout, {64,  4, 3, 1, 1}}, datatype, {{1, 0, 0}, {1, 1, 1}, {1, 1, 1}, 16, false, tf32_compute}}, // 4c
        TestCase{{datatype, layout, {4, 16, 8, 8, 1}}, {datatype, layout, {16,  8, 3, 1, 1}}, datatype, {{1, 0, 0}, {1, 1, 1}, {1, 1, 1},  2, false, tf32_compute}}, // 8c
        TestCase{{datatype, layout, {4, 32, 8, 8, 1}}, {datatype, layout, {32, 16, 3, 1, 1}}, datatype, {{1, 0, 0}, {1, 1, 1}, {1, 1, 1},  2, false, tf32_compute}}, // 16c
        TestCase{{datatype, layout, {4, 64, 8, 8, 1}}, {datatype, layout, {64, 32, 3, 1, 1}}, datatype, {{1, 0, 0}, {1, 1, 1}, {1, 1, 1},  2, false, tf32_compute}}, // 32c
        // clang-format on
    };
}

// Dense wgrad shapes whose channel count leaves a partial tile, which is where the
// direct_wgrad epilogue's channel guard splits a wave. The defect these cover (ROCM-31508)
// appeared only on non-default perf configs, which GetTestParams()'s Tunable(5) sweeps, and
// only on channel counts that are not a multiple of the 32-wide wave tile.
auto GetConvWrwDenseTestCases(miopenDataType_t datatype, miopenTensorLayout_t layout)
{
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {1,  40,  8, 32}}, {datatype, layout, { 70,  40, 5, 5}}, datatype, {{0, 0}, {1, 1}, {1, 1}}}, // C(40)
        TestCase{{datatype, layout, {9, 100, 12, 32}}, {datatype, layout, {128, 100, 5, 5}}, datatype, {{2, 2}, {1, 1}, {1, 1}}}, // C(100)
        TestCase{{datatype, layout, {6, 162,  8,  8}}, {datatype, layout, {128, 162, 5, 5}}, datatype, {{2, 2}, {1, 1}, {1, 1}}}, // C(162)
        // clang-format on
    };
}

// The lists below probe each hipconv kernel, NHWC only: the NCHW staging does not depend on
// the kernel, and the lists above cover it.

// Dense layers, one per filter shape the direct kernels specialize on.
//
// gfx950 runs them with direct_l1, direct or direct_flex, and direct_wgrad; gfx1250 runs them
// with direct and direct_wgrad.
auto GetConvDenseTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {9,  10, 16, 32}}, {datatype, layout, { 64, 10, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 1, false, tf32_compute}}, // C(10)
        TestCase{{datatype, layout, {1,  40,  8, 32}}, {datatype, layout, { 70, 40, 2, 2}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 1, false, tf32_compute}}, // 2x2
        TestCase{{datatype, layout, {7,  64,  8,  8}}, {datatype, layout, {128, 64, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 1, false, tf32_compute}}, // 3x3
        TestCase{{datatype, layout, {4,  64,  8,  8}}, {datatype, layout, { 64, 32, 4, 4}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 2, false, tf32_compute}}, // 4x4
        TestCase{{datatype, layout, {4,  64,  8,  8}}, {datatype, layout, { 64, 32, 5, 5}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 2, false, tf32_compute}}, // 5x5
        TestCase{{datatype, layout, {2, 256,  4,  8}}, {datatype, layout, {256, 32, 5, 5}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 8, false, tf32_compute}}, // 5x5, 8 groups
        // clang-format on
    };
}

// Vertical 3×1 filters: gfx950 runs every direction, tf32 included (direct_l1, direct_wgrad);
// gfx1250 runs every 16-bit direction (direct, direct_wgrad).
auto GetConvDenseVerticalTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {1,  40, 8, 32}}, {datatype, layout, { 70, 40, 3, 1}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 1, false, tf32_compute}}, // C(40)
        TestCase{{datatype, layout, {2, 128, 8, 16}}, {datatype, layout, {128, 32, 3, 1}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 4, false, tf32_compute}}, // 4 groups
        // clang-format on
    };
}

// Patch embedding: stride equal to the filter and no padding (patch_embed, gfx950 only).
auto GetConvPatchEmbedTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2, 3,  32,  32}}, {datatype, layout, {64, 3, 16, 16}}, datatype, {{0, 0}, {16, 16}, {1, 1}, 1, false, tf32_compute}}, // kw*c a multiple of 8
        TestCase{{datatype, layout, {1, 5,  22,  22}}, {datatype, layout, {32, 5, 11, 11}}, datatype, {{0, 0}, {11, 11}, {1, 1}, 1, false, tf32_compute}}, // kw*c odd
        TestCase{{datatype, layout, {2, 3,   8,  16}}, {datatype, layout, {64, 3,  2,  4}}, datatype, {{0, 0}, { 2,  4}, {1, 1}, 1, false, tf32_compute}}, // non-square patch
        TestCase{{datatype, layout, {4, 3,  64,  64}}, {datatype, layout, {61, 3, 16, 16}}, datatype, {{0, 0}, {16, 16}, {1, 1}, 1, false, tf32_compute}}, // K(61)
        TestCase{{datatype, layout, {5, 3, 112, 112}}, {datatype, layout, {96, 3, 16, 16}}, datatype, {{0, 0}, {16, 16}, {1, 1}, 1, false, tf32_compute}}, // wgrad split across workgroups
        // clang-format on
    };
}

// Odd channel counts, which the gfx950 16-bit kernels reject.
//
// gfx950 serves them in tf32 only (direct_l1, direct_wgrad); gfx1250 serves them in 16-bit
// (direct).
auto GetConvOddChannelTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2, 19, 32, 32}}, {datatype, layout, { 65, 19, 4, 4}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 1, false, tf32_compute}}, // C(19)
        TestCase{{datatype, layout, {2, 65, 32, 32}}, {datatype, layout, { 19, 65, 5, 5}}, datatype, {{2, 2}, {1, 1}, {1, 1}, 1, false, tf32_compute}}, // K(19)
        TestCase{{datatype, layout, {2, 12, 32, 32}}, {datatype, layout, { 16,  3, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 4, false, tf32_compute}}, // 3 channels per group
        // clang-format on
    };
}

// 1×1: gfx950 runs every direction with patch_embed, which writes dw in fp32 only; gfx1250 runs
// fprop and dgrad with direct.
auto GetConvPointwiseTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {4,  64, 32, 32}}, {datatype, layout, {  3,  64, 1, 1}}, datatype, {{0, 0}, {1, 1}, {1, 1}, 1, false, tf32_compute}}, // K(3)
        TestCase{{datatype, layout, {4, 127, 32, 32}}, {datatype, layout, {129, 127, 1, 1}}, datatype, {{0, 0}, {1, 1}, {1, 1}, 1, false, tf32_compute}}, // C(127), K(129)
        // clang-format on
    };
}

// Grouped 3x3 at stride 1, one layer per channels-per-group width.
//
// The direct kernels serve these too, so the suites use GetTestParamsTopRanked().
auto GetConvGroupedTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {4,  64, 8,  7}}, {datatype, layout, { 64,  4, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 16, false, tf32_compute}}, // 4c
        TestCase{{datatype, layout, {4,  64, 3,  5}}, {datatype, layout, { 64,  8, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1},  8, false, tf32_compute}}, // 8c
        TestCase{{datatype, layout, {2, 256, 8, 16}}, {datatype, layout, {256, 16, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 16, false, tf32_compute}}, // 16c
        TestCase{{datatype, layout, {2, 256, 4,  8}}, {datatype, layout, {256, 32, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1},  8, false, tf32_compute}}, // 32c
        // clang-format on
    };
}

// Grouped 3×3 at stride 2. gfx950 runs every direction (grouped, grouped_wgrad); gfx1250 runs
// fprop and dgrad.
auto GetConvGroupedStride2TestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {4,  64,  8,  9}}, {datatype, layout, { 64,  4, 3, 3}}, datatype, {{1, 1}, {2, 2}, {1, 1}, 16, false, tf32_compute}}, // 4c
        TestCase{{datatype, layout, {4, 128, 16, 32}}, {datatype, layout, {128,  4, 3, 3}}, datatype, {{1, 1}, {2, 2}, {1, 1}, 32, false, tf32_compute}}, // 4c, 32 groups
        TestCase{{datatype, layout, {4,  32,  8,  9}}, {datatype, layout, { 32, 16, 3, 3}}, datatype, {{1, 1}, {2, 2}, {1, 1},  2, false, tf32_compute}}, // 16c
        TestCase{{datatype, layout, {5,  32,  8, 16}}, {datatype, layout, { 32, 16, 3, 3}}, datatype, {{1, 1}, {2, 2}, {1, 1},  2, false, tf32_compute}}, // 16c, odd batch
        TestCase{{datatype, layout, {4,  64,  8,  9}}, {datatype, layout, { 64, 32, 3, 3}}, datatype, {{1, 1}, {2, 2}, {1, 1},  2, false, tf32_compute}}, // 32c
        TestCase{{datatype, layout, {4, 128, 16, 32}}, {datatype, layout, {128, 32, 3, 3}}, datatype, {{1, 1}, {2, 2}, {1, 1},  4, false, tf32_compute}}, // 32c, 4 groups
        // clang-format on
    };
}

// Grouped 3×3 at stride 2 with 8 channels per group. gfx950 runs every direction; gfx1250 runs
// fprop and dgrad.
auto GetConvGrouped8cStride2TestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {4, 16,  8,  7}}, {datatype, layout, {16, 8, 3, 3}}, datatype, {{1, 1}, {2, 2}, {1, 1}, 2, false, tf32_compute}}, // 2 groups
        TestCase{{datatype, layout, {4, 64, 16, 64}}, {datatype, layout, {64, 8, 3, 3}}, datatype, {{1, 1}, {2, 2}, {1, 1}, 8, false, tf32_compute}}, // 8 groups
        // clang-format on
    };
}

// Depthwise, one layer per filter size, two of them at stride 2.
//
// depthwise_1d_toeplitz and depthwise_wgrad_hankel on both architectures. No kernel serves a
// tf32 depthwise wgrad at every size here, so there is no TF32 Wrw suite.
auto GetConvDepthwiseTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2, 64, 17, 19}}, {datatype, layout, {64, 1,  3,  3}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 64, false, tf32_compute}}, // 3x3
        TestCase{{datatype, layout, {3, 65, 19, 37}}, {datatype, layout, {65, 1,  5,  5}}, datatype, {{2, 2}, {1, 1}, {1, 1}, 65, false, tf32_compute}}, // 5x5
        TestCase{{datatype, layout, {7, 32, 21, 33}}, {datatype, layout, {32, 1,  7,  7}}, datatype, {{0, 3}, {1, 1}, {1, 1}, 32, false, tf32_compute}}, // 7x7
        TestCase{{datatype, layout, {2, 64, 17, 19}}, {datatype, layout, {64, 1, 11, 11}}, datatype, {{5, 5}, {1, 1}, {1, 1}, 64, false, tf32_compute}}, // 11x11
        TestCase{{datatype, layout, {4, 20, 21, 21}}, {datatype, layout, {20, 1,  5,  5}}, datatype, {{2, 2}, {2, 2}, {1, 1}, 20, false, tf32_compute}}, // 5x5, stride 2
        TestCase{{datatype, layout, {2, 64, 17, 19}}, {datatype, layout, {64, 1,  9,  9}}, datatype, {{4, 4}, {2, 2}, {1, 1}, 64, false, tf32_compute}}, // 9x9, stride 2
        // clang-format on
    };
}

// Depthwise 1×kw and kh×1 (depthwise_1d_toeplitz, depthwise_wgrad_hankel, gfx950 only).
//
// A filter size with no config runs on the config of the next larger size, its extra taps zero.
auto GetConvDepthwise1dTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {4, 64,  1, 100}}, {datatype, layout, {64, 1,  1,  3}}, datatype, {{ 0,  1}, {1, 1}, {1, 1}, 64, false, tf32_compute}}, // 1×3
        TestCase{{datatype, layout, {4, 64,  1, 100}}, {datatype, layout, {64, 1,  1, 13}}, datatype, {{ 0,  6}, {1, 1}, {1, 1}, 64, false, tf32_compute}}, // 1×13, on the 1×15 config
        TestCase{{datatype, layout, {2, 80,  1,  60}}, {datatype, layout, {80, 1,  1, 31}}, datatype, {{ 0, 15}, {1, 1}, {1, 1}, 80, false, tf32_compute}}, // 1×31
        TestCase{{datatype, layout, {4, 64, 24,  24}}, {datatype, layout, {64, 1,  5,  1}}, datatype, {{ 2,  0}, {1, 1}, {1, 1}, 64, false, tf32_compute}}, // 5×1
        TestCase{{datatype, layout, {4, 64, 28,  28}}, {datatype, layout, {64, 1,  9,  1}}, datatype, {{ 4,  0}, {2, 2}, {1, 1}, 64, false, tf32_compute}}, // 9×1, stride 2
        TestCase{{datatype, layout, {2, 32, 40,  12}}, {datatype, layout, {32, 1, 25,  1}}, datatype, {{12,  0}, {1, 1}, {1, 1}, 32, false, tf32_compute}}, // 25×1, the largest tf32 kh in fprop and dgrad
        // clang-format on
    };
}

// Low output channel counts: lowk_fprop and lowk_wgrad (gfx950 only).
auto GetConvLowKFwdTestCases(miopenDataType_t datatype)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {1, 192, 17, 53}}, {datatype, layout, {5, 192, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}}}, // K(5)
        TestCase{{datatype, layout, {1, 148, 11, 40}}, {datatype, layout, {4, 148, 5, 5}}, datatype, {{2, 2}, {2, 2}, {1, 1}}}, // 5×5, stride 2
        // clang-format on
    };
}

auto GetConvLowKWrwTestCases(miopenDataType_t datatype)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2, 90, 21,  50}}, {datatype, layout, {16, 90, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}}}, // K(16)
        TestCase{{datatype, layout, {2, 48, 19, 131}}, {datatype, layout, { 8, 48, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}}, // K(8), no padding
        // clang-format on
    };
}

// Dgrad onto few input channels: stem_dgrad (gfx950 only).
auto GetConvStemBwdTestCases(miopenDataType_t datatype)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {1,  4, 16, 32}}, {datatype, layout, {16,  4, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}}}, // C(4), stride 1
        TestCase{{datatype, layout, {1,  3, 20, 20}}, {datatype, layout, {32,  3, 3, 3}}, datatype, {{2, 2}, {2, 2}, {1, 1}}}, // 3×3, stride 2
        TestCase{{datatype, layout, {1, 13,  9,  9}}, {datatype, layout, {64, 13, 7, 7}}, datatype, {{3, 3}, {2, 2}, {1, 1}}}, // 7×7, stride 2
        // clang-format on
    };
}

// Grouped 1×1: grouped_pointwise and grouped_pointwise_wgrad (gfx950 only).
auto GetConvGroupedPointwiseTestCases(miopenDataType_t datatype)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2, 64, 12, 12}}, {datatype, layout, {64, 4, 1, 1}}, datatype, {{0, 0}, {1, 1}, {1, 1}, 16}}, // 4c
        TestCase{{datatype, layout, {2, 40,  5,  7}}, {datatype, layout, {40, 8, 1, 1}}, datatype, {{0, 0}, {1, 1}, {1, 1},  5}}, // 8c
        // clang-format on
    };
}

// 1×1 with the weights held in registers: stream_pointwise and stream_pointwise_wgrad (gfx1250
// only).
auto GetConvStreamPointwiseTestCases(miopenDataType_t datatype)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2, 64, 14, 14}}, {datatype, layout, {64, 64, 1, 1}}, datatype, {{0, 0}, {1, 1}, {1, 1}}},    // C(64), K(64)
        TestCase{{datatype, layout, {2, 64, 14, 14}}, {datatype, layout, {64,  8, 1, 1}}, datatype, {{0, 0}, {1, 1}, {1, 1}, 8}}, // 8 groups
        // clang-format on
    };
}

// Cook-Toom convolution: cook_toom_f43 (gfx1250 only, fp16 fprop), the default config on these
// layers only with MIOPEN_ENABLE_HIPCONV_FAST set.
auto GetConvFastTestCases()
{
    constexpr auto type   = miopenHalf;
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{type, layout, {1, 512,  8, 32}}, {type, layout, {192, 512,  7, 7}}, type, {{3, 3}, {1, 1}, {1, 1}}}, // 7×7, C(512), K(192)
        TestCase{{type, layout, {1, 512, 16, 32}}, {type, layout, {256, 512,  7, 5}}, type, {{3, 2}, {1, 1}, {1, 1}}}, // 7×5
        TestCase{{type, layout, {1, 512, 16, 32}}, {type, layout, {256, 512, 13, 7}}, type, {{6, 3}, {1, 1}, {1, 1}}}, // 13×7
        TestCase{{type, layout, {1, 512, 16, 32}}, {type, layout, {256, 512,  5, 8}}, type, {{2, 0}, {1, 1}, {1, 1}}}, // 5×8
        TestCase{{type, layout, {2, 512, 16, 32}}, {type, layout, {256, 512,  7, 6}}, type, {{3, 0}, {1, 1}, {1, 1}}}, // 7×6, N(2)
        // clang-format on
    };
}

// Dense 1×3 and 1×5 with pad_h 0.
//
// gfx950: direct_l1 (H folded into N) and direct_flex run fprop and dgrad; direct_wgrad runs
// wgrad with H and W swapped. gfx1250: direct runs fprop and dgrad; direct_wgrad runs wgrad.
//
// hipconv runs tf32 1×3 in wgrad only and runs no tf32 1×5, so the tf32 list omits the 1×5 case.
auto GetConvDense1xnTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNHWC;
    auto cases            = std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2,  64, 1, 150}}, {datatype, layout, { 64,  64, 1, 3}}, datatype, {{0, 1}, {1, 1}, {1, 1}, 1, false, tf32_compute}}, // N × H = 2
        TestCase{{datatype, layout, {5, 256, 3,  17}}, {datatype, layout, {256, 256, 1, 3}}, datatype, {{0, 1}, {1, 1}, {1, 1}, 1, false, tf32_compute}}, // N × H = 15, fewer than a tile's 16 images
        // clang-format on
    };
    if(!tf32_compute)
    {
        // clang-format off
        cases.push_back(TestCase{{datatype, layout, {2, 128, 2, 150}}, {datatype, layout, {128, 128, 1, 5}}, datatype, {{0, 2}, {1, 1}, {1, 1}}}); // 1×5, K(128) the smallest direct_l1 accepts
        // clang-format on
    }
    return cases;
}

// Dense 5×1 in 16 bits: gfx950 runs it with direct_flex and direct_wgrad, gfx1250 with direct
// and direct_wgrad.
auto GetConvDense5x1TestCases(miopenDataType_t datatype)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {8, 64, 38, 19}}, {datatype, layout, {64, 64, 5, 1}}, datatype, {{2, 0}, {1, 1}, {1, 1}}},
        // clang-format on
    };
}

// A 3×3 wgrad over a tall image, for which the top-ranked direct_wgrad config splits the image
// rows into segments (gfx950 only).
auto GetConvDenseWrwTallTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2, 64, 128, 16}}, {datatype, layout, {64, 64, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 1, false, tf32_compute}},
        // clang-format on
    };
}

// 3×3×3 dense, which direct_l1 and direct_flex run in 3D (gfx950 only). No kernel runs its wgrad.
auto GetConv3dDenseTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNDHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2, 64, 4, 8, 16}}, {datatype, layout, {64, 64, 3, 3, 3}}, datatype, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 1, false, tf32_compute}},
        // clang-format on
    };
}

// 3×3×3 grouped, one layer per channels-per-group width and one at depth stride 2, which the
// grouped kernel runs in 3D (gfx950 only).
auto GetConv3dGroupedTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNDHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {4,  64, 4, 8,  7}}, {datatype, layout, { 64,  4, 3, 3, 3}}, datatype, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 16, false, tf32_compute}}, // 4c
        TestCase{{datatype, layout, {2,  64, 6, 8,  8}}, {datatype, layout, { 64,  4, 3, 3, 3}}, datatype, {{1, 1, 1}, {2, 1, 1}, {1, 1, 1}, 16, false, tf32_compute}}, // 4c, depth stride 2
        TestCase{{datatype, layout, {4,  64, 4, 3,  5}}, {datatype, layout, { 64,  8, 3, 3, 3}}, datatype, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1},  8, false, tf32_compute}}, // 8c
        TestCase{{datatype, layout, {2, 256, 3, 8, 16}}, {datatype, layout, {256, 16, 3, 3, 3}}, datatype, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 16, false, tf32_compute}}, // 16c
        TestCase{{datatype, layout, {2, 256, 3, 4,  8}}, {datatype, layout, {256, 32, 3, 3, 3}}, datatype, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1},  8, false, tf32_compute}}, // 32c
        // clang-format on
    };
}

// Depthwise 3D convolution (depthwise_1d_toeplitz, depthwise_wgrad_hankel, gfx950 only).
//
// With tf32_compute the list omits Kh(9) × Kw(9), which hipconv runs in tf32 only in wgrad.
auto GetConv3dDepthwiseTestCases(miopenDataType_t datatype, bool tf32_compute = false)
{
    constexpr auto layout = miopenTensorNDHWC;
    auto cases            = std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2, 64, 4,  8,  8}}, {datatype, layout, {64, 1, 3, 3, 3}}, datatype, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 64, false, tf32_compute}}, // Kd(3) × Kh(3) × Kw(3)
        TestCase{{datatype, layout, {2, 20, 5, 10, 10}}, {datatype, layout, {20, 1, 3, 3, 3}}, datatype, {{1, 1, 1}, {2, 2, 2}, {1, 1, 1}, 20, false, tf32_compute}}, // Kd(3) × Kh(3) × Kw(3), stride 2, C(20)
        TestCase{{datatype, layout, {1, 16, 9, 13, 40}}, {datatype, layout, {16, 1, 3, 3, 3}}, datatype, {{2, 1, 1}, {1, 1, 1}, {2, 1, 1}, 16, false, tf32_compute}}, // Kd(3) × Kh(3) × Kw(3), depth dilation 2
        TestCase{{datatype, layout, {2, 32, 6, 10, 10}}, {datatype, layout, {32, 1, 5, 5, 5}}, datatype, {{2, 2, 2}, {1, 1, 1}, {1, 1, 1}, 32, false, tf32_compute}}, // Kd(5) × Kh(5) × Kw(5)
        TestCase{{datatype, layout, {2, 64, 4, 14, 14}}, {datatype, layout, {64, 1, 3, 7, 7}}, datatype, {{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, 64, false, tf32_compute}}, // Kd(3) × Kh(7) × Kw(7)
        // clang-format on
    };
    if(!tf32_compute)
    {
        // clang-format off
        cases.push_back(TestCase{{datatype, layout, {2, 64, 6, 20, 20}}, {datatype, layout, {64, 1, 3, 9, 9}}, datatype, {{1, 4, 4}, {1, 1, 1}, {1, 1, 1}, 64}}); // Kd(3) × Kh(9) × Kw(9)
        // clang-format on
    }
    return cases;
}

// Vertical 7×1 in fprop and dgrad: direct_flex on gfx950, direct on gfx1250.
auto GetConvDense7x1TestCases(miopenDataType_t datatype)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {1, 128, 16, 16}}, {datatype, layout, {128, 128, 7, 1}}, datatype, {{3, 0}, {1, 1}, {1, 1}}},
        // clang-format on
    };
}

// Dense layers in 16 bits that only direct_flex runs (gfx950 only), in fprop and dgrad.
auto GetConvDenseFlexTestCases(miopenDataType_t datatype)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2, 128, 16, 16}}, {datatype, layout, {128, 128,  3,  3}}, datatype, {{1, 1}, {2, 2}, {1, 1}}}, // 3×3, stride 2, C(128)
        TestCase{{datatype, layout, {2,  64, 16, 16}}, {datatype, layout, { 64,  64,  3,  3}}, datatype, {{2, 2}, {1, 1}, {2, 2}}}, // 3×3, dilation 2
        TestCase{{datatype, layout, {2,  64, 16, 16}}, {datatype, layout, { 64,  64,  3,  3}}, datatype, {{1, 1}, {2, 1}, {1, 1}}}, // 3×3, stride (2, 1)
        TestCase{{datatype, layout, {2,  64, 32, 32}}, {datatype, layout, { 64,  64,  7,  7}}, datatype, {{3, 3}, {2, 2}, {1, 1}}}, // 7×7, stride 2
        TestCase{{datatype, layout, {2,  64, 16, 16}}, {datatype, layout, { 64,  64,  9,  9}}, datatype, {{4, 4}, {1, 1}, {1, 1}}}, // 9×9
        TestCase{{datatype, layout, {1,  32, 32, 32}}, {datatype, layout, { 64,  32, 16, 16}}, datatype, {{0, 0}, {1, 1}, {1, 1}}}, // 16×16
        TestCase{{datatype, layout, {2,  64, 16, 16}}, {datatype, layout, { 64,  64,  1,  7}}, datatype, {{0, 3}, {1, 1}, {1, 1}}}, // 1×7
        TestCase{{datatype, layout, {2,  64,  4,  4}}, {datatype, layout, { 64,  64,  3,  3}}, datatype, {{0, 0}, {2, 2}, {1, 1}}}, // 3×3, stride 2, output 1×1
        // clang-format on
    };
}

// Dense layers in 16 bits that only direct_flex runs, in fprop only.
//
// hipconv has no dgrad for a convolution both strided and dilated, or for a stride whose dgrad
// splits into more than 8 phases.
auto GetConvDenseFlexFwdTestCases(miopenDataType_t datatype)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2, 64, 16, 16}}, {datatype, layout, {64, 64, 3, 3}}, datatype, {{2, 2}, {2, 2}, {2, 2}}}, // 3×3, stride 2, dilation 2
        TestCase{{datatype, layout, {2, 64, 20, 20}}, {datatype, layout, {64, 64, 5, 5}}, datatype, {{2, 2}, {3, 3}, {1, 1}}}, // 5×5, stride 3
        // clang-format on
    };
}

// Dense conv3d in 16 bits that only direct_flex runs (gfx950 only), in fprop and dgrad.
auto GetConv3dDenseFlexTestCases(miopenDataType_t datatype)
{
    constexpr auto layout = miopenTensorNDHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {2, 32,  6, 8, 8}}, {datatype, layout, {32, 32, 5, 5, 5}}, datatype, {{2, 2, 2}, {1, 1, 1}, {1, 1, 1}}}, // Kd(5) × Kh(5) × Kw(5)
        TestCase{{datatype, layout, {2, 64,  6, 8, 8}}, {datatype, layout, {64, 64, 3, 3, 3}}, datatype, {{1, 1, 1}, {2, 2, 2}, {1, 1, 1}}}, // Kd(3) × Kh(3) × Kw(3), stride 2
        TestCase{{datatype, layout, {2, 64,  6, 8, 8}}, {datatype, layout, {64, 64, 3, 3, 3}}, datatype, {{2, 2, 2}, {1, 1, 1}, {2, 2, 2}}}, // Kd(3) × Kh(3) × Kw(3), dilation 2
        TestCase{{datatype, layout, {2, 64, 10, 8, 8}}, {datatype, layout, {64, 64, 7, 1, 1}}, datatype, {{3, 0, 0}, {1, 1, 1}, {1, 1, 1}}}, // Kd(7) × Kh(1) × Kw(1)
        TestCase{{datatype, layout, {2, 64,  4, 8, 8}}, {datatype, layout, {64, 64, 2, 2, 2}}, datatype, {{0, 0, 0}, {2, 2, 2}, {1, 1, 1}}}, // Kd(2) × Kh(2) × Kw(2), stride 2
        TestCase{{datatype, layout, {2, 64,  4, 8, 8}}, {datatype, layout, {64, 64, 3, 3, 3}}, datatype, {{0, 1, 1}, {2, 2, 2}, {1, 1, 1}}}, // Kd(3) × Kh(3) × Kw(3), stride 2, output depth 1
        // clang-format on
    };
}

template <class Base>
class HipConvTest : public Base
{
protected:
    void SetUp() override
    {
        if(!IsHipConvSupportedByDevice())
            GTEST_SKIP();
        Base::SetUp();
    }
};

auto MakeTestParams(Gpu supported_gpus, std::size_t tuning_iterations)
{
    auto p = miopen::unit_tests::UnitTestConvSolverParams(supported_gpus);
    p.Tunable(tuning_iterations);
    return p;
}

// gfx1250 has no CI test runner yet, so it skips there until one exists.
const auto& GetTestParams()
{
    static const auto params = MakeTestParams(Gpu::gfx950 | Gpu::gfx125X, 5);
    return params;
}

const auto& GetTestParamsGfx950()
{
    static const auto params = MakeTestParams(Gpu::gfx950, 5);
    return params;
}

const auto& GetTestParamsGfx125X()
{
    static const auto params = MakeTestParams(Gpu::gfx125X, 5);
    return params;
}

// Verifies hipconv's top-ranked config, which is the solver's default.
//
// GenericSearch samples configs at random, so on a layer several kernels serve, Tunable(5)
// verifies whichever kernel's sample is fastest. Tunable(0) samples none and runs the default.
const auto& GetTestParamsTopRanked()
{
    static const auto params = MakeTestParams(Gpu::gfx950 | Gpu::gfx125X, 0);
    return params;
}

// MIOpen enables tf32 compute on gfx942 and gfx95x only (IsTF32Supported), so the tf32 suites
// run on gfx950 alone, although hipconv's gfx1250 kernels also serve tf32.
const auto& GetTestParamsTF32()
{
    static const auto params = MakeTestParams(Gpu::gfx950, 5);
    return params;
}

const auto& GetTestParamsTF32TopRanked()
{
    static const auto params = MakeTestParams(Gpu::gfx950, 0);
    return params;
}

const auto& GetTestParamsGfx950TopRanked()
{
    static const auto params = MakeTestParams(Gpu::gfx950, 0);
    return params;
}

const auto& GetTestParamsGfx125XTopRanked()
{
    static const auto params = MakeTestParams(Gpu::gfx125X, 0);
    return params;
}

} // namespace

using GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16 = HipConvTest<GPU_UnitTestConvSolverFwd_FP16>;
using GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16 = HipConvTest<GPU_UnitTestConvSolverBwd_FP16>;
using GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16 = HipConvTest<GPU_UnitTestConvSolverWrw_FP16>;

using GPU_UnitTestConvSolverConvHipConvFwdNchw_FP16 = HipConvTest<GPU_UnitTestConvSolverFwd_FP16>;
using GPU_UnitTestConvSolverConvHipConvBwdNchw_FP16 = HipConvTest<GPU_UnitTestConvSolverBwd_FP16>;
using GPU_UnitTestConvSolverConvHipConvWrwNchw_FP16 = HipConvTest<GPU_UnitTestConvSolverWrw_FP16>;

using GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16 = HipConvTest<GPU_UnitTestConvSolverFwd_BFP16>;
using GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16 = HipConvTest<GPU_UnitTestConvSolverBwd_BFP16>;
using GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16 = HipConvTest<GPU_UnitTestConvSolverWrw_BFP16>;

using GPU_UnitTestConvSolverConvHipConvFwdNchw_BFP16 = HipConvTest<GPU_UnitTestConvSolverFwd_BFP16>;
using GPU_UnitTestConvSolverConvHipConvBwdNchw_BFP16 = HipConvTest<GPU_UnitTestConvSolverBwd_BFP16>;
using GPU_UnitTestConvSolverConvHipConvWrwNchw_BFP16 = HipConvTest<GPU_UnitTestConvSolverWrw_BFP16>;

using GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32 = HipConvTest<GPU_UnitTestConvSolverFwd_TF32>;
using GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32 = HipConvTest<GPU_UnitTestConvSolverBwd_TF32>;
using GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32 = HipConvTest<GPU_UnitTestConvSolverWrw_TF32>;

using GPU_UnitTestConvSolverConvHipConvFwdNchw_TF32 = HipConvTest<GPU_UnitTestConvSolverFwd_TF32>;
using GPU_UnitTestConvSolverConvHipConvBwdNchw_TF32 = HipConvTest<GPU_UnitTestConvSolverBwd_TF32>;
using GPU_UnitTestConvSolverConvHipConvWrwNchw_TF32 = HipConvTest<GPU_UnitTestConvSolverWrw_TF32>;

// Sets MIOPEN_ENABLE_HIPCONV_FAST for the duration of each test.
template <class Base>
class HipConvFastTest : public HipConvTest<Base>
{
protected:
    void SetUp() override
    {
        fast.emplace(MIOPEN_ENABLE_HIPCONV_FAST, true);
        HipConvTest<Base>::SetUp();
    }

private:
    std::optional<ScopedEnvironment<bool>> fast;
};

using GPU_UnitTestConvSolverConvHipConvFastFwdNhwc_FP16 =
    HipConvFastTest<GPU_UnitTestConvSolverFwd_FP16>;

TEST_P(GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvFastFwdNhwc_FP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvFwdNchw_FP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvBwdNchw_FP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvWrwNchw_FP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvFwdNchw_BFP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvBwdNchw_BFP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvWrwNchw_BFP16, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvFwdNchw_TF32, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvBwdNchw_TF32, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

TEST_P(GPU_UnitTestConvSolverConvHipConvWrwNchw_TF32, ConvHipConv)
{
    this->RunTest(miopen::solver::conv::ConvHipConv{});
};

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvSmokeTestCases(miopenHalf, miopenTensorNHWC))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvSmokeTestCases(miopenHalf, miopenTensorNHWC))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvSmokeTestCases(miopenHalf, miopenTensorNHWC))));

// NCHW: same shapes through the solver's NCHW<->NHWC staging path.

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverConvHipConvFwdNchw_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvSmokeTestCases(miopenHalf, miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverConvHipConvBwdNchw_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvSmokeTestCases(miopenHalf, miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverConvHipConvWrwNchw_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvSmokeTestCases(miopenHalf, miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvSmokeTestCases(miopenBFloat16, miopenTensorNHWC))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvSmokeTestCases(miopenBFloat16, miopenTensorNHWC))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvSmokeTestCases(miopenBFloat16, miopenTensorNHWC))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverConvHipConvFwdNchw_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvSmokeTestCases(miopenBFloat16, miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverConvHipConvBwdNchw_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvSmokeTestCases(miopenBFloat16, miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverConvHipConvWrwNchw_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvSmokeTestCases(miopenBFloat16, miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvSmokeTestCases(
                                              miopenFloat, miopenTensorNHWC, true))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvSmokeTestCases(
                                              miopenFloat, miopenTensorNHWC, true))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvSmokeTestCases(
                                              miopenFloat, miopenTensorNHWC, true))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverConvHipConvFwdNchw_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvSmokeTestCases(
                                              miopenFloat, miopenTensorNCHW, true))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverConvHipConvBwdNchw_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvSmokeTestCases(
                                              miopenFloat, miopenTensorNCHW, true))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverConvHipConvWrwNchw_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvSmokeTestCases(
                                              miopenFloat, miopenTensorNCHW, true))));

// 3D, NDHWC only: the NCDHW staging path does not exist, so these reuse the Nhwc suites.

INSTANTIATE_TEST_SUITE_P(StandardConv3d,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dSmokeTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(StandardConv3d,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dSmokeTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(StandardConv3d,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dSmokeTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3d,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dSmokeTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3d,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dSmokeTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3d,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dSmokeTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardConv3d,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dSmokeTestCases(miopenFloat,
                                                                                    true))));

INSTANTIATE_TEST_SUITE_P(StandardConv3d,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dSmokeTestCases(miopenFloat,
                                                                                    true))));

INSTANTIATE_TEST_SUITE_P(StandardConv3d,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dSmokeTestCases(miopenFloat,
                                                                                    true))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDepth,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDepthSmokeTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDepth,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDepthSmokeTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDepth,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDepthSmokeTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDepth,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDepthSmokeTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDepth,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDepthSmokeTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDepth,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDepthSmokeTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseWrw,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvWrwDenseTestCases(miopenHalf, miopenTensorNHWC))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseWrw,
    GPU_UnitTestConvSolverConvHipConvWrwNchw_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvWrwDenseTestCases(miopenHalf, miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(StandardDenseWrw,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvWrwDenseTestCases(
                                              miopenBFloat16, miopenTensorNHWC))));

INSTANTIATE_TEST_SUITE_P(StandardDenseWrw,
                         GPU_UnitTestConvSolverConvHipConvWrwNchw_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvWrwDenseTestCases(
                                              miopenBFloat16, miopenTensorNCHW))));

// Kernel probes, NHWC only.

INSTANTIATE_TEST_SUITE_P(StandardDense,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDenseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDense,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardDense,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDenseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDense,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardDense,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDenseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDense,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardDense,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDenseTestCases(miopenFloat,
                                                                                  true))));

INSTANTIATE_TEST_SUITE_P(StandardDense,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDenseTestCases(miopenFloat,
                                                                                  true))));

INSTANTIATE_TEST_SUITE_P(StandardDense,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDenseTestCases(miopenFloat,
                                                                                  true))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseVertical,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseVerticalTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseVertical,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseVerticalTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseVertical,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseVerticalTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseVertical,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseVerticalTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseVertical,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseVerticalTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseVertical,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseVerticalTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardPatchEmbed,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvPatchEmbedTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardPatchEmbed,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvPatchEmbedTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardPatchEmbed,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvPatchEmbedTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardPatchEmbed,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvPatchEmbedTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardPatchEmbed,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvPatchEmbedTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardPatchEmbed,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvPatchEmbedTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardOddChannels,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx125X()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvOddChannelTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardOddChannels,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx125X()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvOddChannelTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardOddChannels,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx125X()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvOddChannelTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardOddChannels,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx125X()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvOddChannelTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardOddChannels,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvOddChannelTestCases(miopenFloat,
                                                                                       true))));

INSTANTIATE_TEST_SUITE_P(StandardOddChannels,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvOddChannelTestCases(miopenFloat,
                                                                                       true))));

INSTANTIATE_TEST_SUITE_P(StandardOddChannels,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvOddChannelTestCases(miopenFloat,
                                                                                       true))));

INSTANTIATE_TEST_SUITE_P(
    StandardPointwise,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvPointwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardPointwise,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvPointwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardPointwise,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvPointwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardPointwise,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvPointwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardPointwise,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvPointwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardPointwise,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvPointwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardPointwise,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvPointwiseTestCases(miopenFloat,
                                                                                      true))));

INSTANTIATE_TEST_SUITE_P(StandardPointwise,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvPointwiseTestCases(miopenFloat,
                                                                                      true))));

INSTANTIATE_TEST_SUITE_P(StandardPointwise,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvPointwiseTestCases(miopenFloat,
                                                                                      true))));

INSTANTIATE_TEST_SUITE_P(StandardGrouped,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParamsTopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvGroupedTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardGrouped,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsTopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardGrouped,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParamsTopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvGroupedTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardGrouped,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsTopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardGrouped,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParamsTopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvGroupedTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardGrouped,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsTopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardGrouped,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvGroupedTestCases(miopenFloat,
                                                                                    true))));

INSTANTIATE_TEST_SUITE_P(StandardGrouped,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvGroupedTestCases(miopenFloat,
                                                                                    true))));

INSTANTIATE_TEST_SUITE_P(StandardGrouped,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvGroupedTestCases(miopenFloat,
                                                                                    true))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedStride2,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedStride2TestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedStride2,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedStride2TestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedStride2,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedStride2TestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedStride2,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedStride2TestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedStride2,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
    testing::Combine(testing::Values(GetTestParamsTF32()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedStride2TestCases(miopenFloat, true))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedStride2,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
    testing::Combine(testing::Values(GetTestParamsTF32()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedStride2TestCases(miopenFloat, true))));

INSTANTIATE_TEST_SUITE_P(
    StandardGrouped8cStride2,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGrouped8cStride2TestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardGrouped8cStride2,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGrouped8cStride2TestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardGrouped8cStride2,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGrouped8cStride2TestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardGrouped8cStride2,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGrouped8cStride2TestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardGrouped8cStride2,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGrouped8cStride2TestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardGrouped8cStride2,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGrouped8cStride2TestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardGrouped8cStride2,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
    testing::Combine(testing::Values(GetTestParamsTF32()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGrouped8cStride2TestCases(miopenFloat, true))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedStride2,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedStride2TestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedStride2,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedStride2TestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedStride2,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
    testing::Combine(testing::Values(GetTestParamsTF32()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedStride2TestCases(miopenFloat, true))));

INSTANTIATE_TEST_SUITE_P(
    StandardGrouped8cStride2,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
    testing::Combine(testing::Values(GetTestParamsTF32()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGrouped8cStride2TestCases(miopenFloat, true))));

INSTANTIATE_TEST_SUITE_P(
    StandardDepthwise,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDepthwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDepthwise,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDepthwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDepthwise,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDepthwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDepthwise,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDepthwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDepthwise,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDepthwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDepthwise,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDepthwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardDepthwise,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDepthwiseTestCases(miopenFloat,
                                                                                      true))));

INSTANTIATE_TEST_SUITE_P(StandardDepthwise,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDepthwiseTestCases(miopenFloat,
                                                                                      true))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseVertical,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
    testing::Combine(testing::Values(GetTestParamsTF32()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseVerticalTestCases(miopenFloat, true))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseVertical,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
    testing::Combine(testing::Values(GetTestParamsTF32()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseVerticalTestCases(miopenFloat, true))));

INSTANTIATE_TEST_SUITE_P(StandardPatchEmbed,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvPatchEmbedTestCases(miopenFloat,
                                                                                       true))));

INSTANTIATE_TEST_SUITE_P(StandardPatchEmbed,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvPatchEmbedTestCases(miopenFloat,
                                                                                       true))));

INSTANTIATE_TEST_SUITE_P(StandardPatchEmbed,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvPatchEmbedTestCases(miopenFloat,
                                                                                       true))));

INSTANTIATE_TEST_SUITE_P(
    StandardDepthwise1d,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDepthwise1dTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDepthwise1d,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDepthwise1dTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDepthwise1d,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDepthwise1dTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDepthwise1d,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDepthwise1dTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDepthwise1d,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDepthwise1dTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDepthwise1d,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDepthwise1dTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardDepthwise1d,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDepthwise1dTestCases(miopenFloat,
                                                                                        true))));

INSTANTIATE_TEST_SUITE_P(StandardDepthwise1d,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDepthwise1dTestCases(miopenFloat,
                                                                                        true))));

INSTANTIATE_TEST_SUITE_P(StandardDepthwise1d,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDepthwise1dTestCases(miopenFloat,
                                                                                        true))));

INSTANTIATE_TEST_SUITE_P(StandardLowK,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvLowKFwdTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(StandardLowK,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvLowKWrwTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(StandardStem,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvStemBwdTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedPointwise,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedPointwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedPointwise,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedPointwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedPointwise,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedPointwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardStreamPointwise,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx125XTopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvStreamPointwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardStreamPointwise,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx125XTopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvStreamPointwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardStreamPointwise,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx125XTopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvStreamPointwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardLowK,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvLowKFwdTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardLowK,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvLowKWrwTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardStem,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvStemBwdTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedPointwise,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedPointwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedPointwise,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedPointwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardGroupedPointwise,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvGroupedPointwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardStreamPointwise,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx125XTopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvStreamPointwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardStreamPointwise,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx125XTopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvStreamPointwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardStreamPointwise,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx125XTopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvStreamPointwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardFast,
                         GPU_UnitTestConvSolverConvHipConvFastFwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParamsGfx125XTopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvFastTestCases())));

INSTANTIATE_TEST_SUITE_P(StandardDense1xn,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDense1xnTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(StandardDense1xn,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDense1xnTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(StandardDense1xn,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDense1xnTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDense1xn,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDense1xnTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDense1xn,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDense1xnTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDense1xn,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDense1xnTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardDense1xn,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDense1xnTestCases(miopenFloat,
                                                                                     true))));

INSTANTIATE_TEST_SUITE_P(StandardDense5x1,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDense5x1TestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDense5x1,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDense5x1TestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardDense5x1,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDense5x1TestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDense5x1,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDense5x1TestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardDense5x1,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDense5x1TestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDense5x1,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDense5x1TestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseWrwTall,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseWrwTallTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseWrwTall,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseWrwTallTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseWrwTall,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
    testing::Combine(testing::Values(GetTestParamsTF32TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseWrwTallTestCases(miopenFloat, true))));

INSTANTIATE_TEST_SUITE_P(StandardConv3dDense,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParamsGfx950()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dDenseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(StandardConv3dDense,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParamsGfx950()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dDenseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDense,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDenseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDense,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDenseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardConv3dDense,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dDenseTestCases(miopenFloat,
                                                                                    true))));

INSTANTIATE_TEST_SUITE_P(StandardConv3dDense,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dDenseTestCases(miopenFloat,
                                                                                    true))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dGrouped,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dGroupedTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dGrouped,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dGroupedTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dGrouped,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dGroupedTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dGrouped,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dGroupedTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dGrouped,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dGroupedTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dGrouped,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950TopRanked()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dGroupedTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardConv3dGrouped,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dGroupedTestCases(miopenFloat,
                                                                                      true))));

INSTANTIATE_TEST_SUITE_P(StandardConv3dGrouped,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dGroupedTestCases(miopenFloat,
                                                                                      true))));

INSTANTIATE_TEST_SUITE_P(StandardConv3dGrouped,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32TopRanked()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dGroupedTestCases(miopenFloat,
                                                                                      true))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDepthwise,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDepthwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDepthwise,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDepthwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDepthwise,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDepthwiseTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDepthwise,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDepthwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDepthwise,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDepthwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDepthwise,
    GPU_UnitTestConvSolverConvHipConvWrwNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDepthwiseTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardConv3dDepthwise,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dDepthwiseTestCases(miopenFloat,
                                                                                        true))));

INSTANTIATE_TEST_SUITE_P(StandardConv3dDepthwise,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dDepthwiseTestCases(miopenFloat,
                                                                                        true))));

INSTANTIATE_TEST_SUITE_P(StandardConv3dDepthwise,
                         GPU_UnitTestConvSolverConvHipConvWrwNhwc_TF32,
                         testing::Combine(testing::Values(GetTestParamsTF32()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConv3dDepthwiseTestCases(miopenFloat,
                                                                                        true))));

INSTANTIATE_TEST_SUITE_P(StandardDense7x1,
                         GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDense7x1TestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(StandardDense7x1,
                         GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvDense7x1TestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDense7x1,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDense7x1TestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDense7x1,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDense7x1TestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseFlex,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseFlexTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseFlex,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseFlexTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseFlex,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseFlexTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseFlex,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseFlexTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseFlexFwd,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseFlexFwdTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardDenseFlexFwd,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConvDenseFlexFwdTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDenseFlex,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDenseFlexTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDenseFlex,
    GPU_UnitTestConvSolverConvHipConvFwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDenseFlexTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDenseFlex,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_FP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDenseFlexTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    StandardConv3dDenseFlex,
    GPU_UnitTestConvSolverConvHipConvBwdNhwc_BFP16,
    testing::Combine(testing::Values(GetTestParamsGfx950()),
                     testing::Values(miopenConvolutionAlgoDirect),
                     testing::ValuesIn(GetConv3dDenseFlexTestCases(miopenBFloat16))));

namespace {

struct WrwConfigCounts
{
    int with_ws        = 0;
    int without_ws     = 0;
    std::size_t min_ws = std::numeric_limits<std::size_t>::max();
};

// Runs the solution of every wgrad config of `test_case` and counts the configs with and
// without workspace.
//
// Each solution must fit GetWorkspaceSize(), compute dw on exactly the workspace it reports,
// and refuse one byte less. Under the deterministic attribute each config must also repeat its
// result bitwise. For an fp16 or bf16 layer, a config with no workspace writes dw in the weight
// type: one that writes fp32 needs workspace to stage the cast.
template <typename T>
WrwConfigCounts RunEveryWrwConfig(const TestCase& test_case, bool deterministic)
{
    auto input     = tensor<T>{test_case.GetXTensorDescriptor()};
    auto weights   = tensor<T>{test_case.GetWTensorDescriptor()};
    auto conv_desc = test_case.GetConv();
    if(deterministic)
        conv_desc.attribute.Set(MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC, 1);
    const auto output_desc =
        conv_desc.GetForwardOutputTensor(input.desc, weights.desc, miopen_type<T>{});
    auto output = tensor<T>{output_desc};
    input.generate(GenConvData<T, T>{output_desc.GetLengths()});
    output.generate(GenConvData<T, T>{output_desc.GetLengths()});
    std::fill(weights.begin(), weights.end(), T());

    auto&& handle      = get_handle();
    const auto in_dev  = handle.Write(input.data);
    const auto out_dev = handle.Write(output.data);

    const auto problem = miopen::conv::ProblemDescription(
        output.desc, weights.desc, input.desc, conv_desc, miopen::conv::Direction::BackwardWeights);
    auto ctx = miopen::ExecutionContext{&handle};
    problem.SetupFloats(ctx);
    problem.SetupComputeType(ctx);

    const auto solver = miopen::solver::conv::ConvHipConv{};
    EXPECT_TRUE(solver.IsApplicable(ctx, problem)) << test_case;
    const auto max_ws = solver.GetWorkspaceSize(ctx, problem);

    const auto ref = ref_conv_wrw(input, tensor<T>{weights.desc}, output, conv_desc);
    // Matches GetThreshold() in unit_conv_solver.cpp at its default tolerance.
    const double threshold = problem.UseTF32() ? std::numeric_limits<half_float::half>::epsilon()
                                               : std::numeric_limits<T>::epsilon();

    int configs = 0;
    auto counts = WrwConfigCounts{};
    for(;; ++configs)
    {
        auto config  = miopen::solver::conv::PerformanceConfigConvHipConv{};
        config.index = configs;
        if(!solver.IsValidPerformanceConfig(ctx, problem, config))
            break;
        const auto label = config.ToString();
        const auto sol   = solver.GetSolution(ctx, problem, config);
        EXPECT_LE(sol.workspace_sz, max_ws) << label;
        const auto invoker = handle.PrepareInvoker(*sol.invoker_factory, sol.construction_params);

        const auto launch = [&](std::size_t ws_bytes) {
            Workspace ws;
            ws.resize(ws_bytes);
            const auto wei_dev = handle.Write(weights.data);
            const auto tensors = miopen::ConvWrwTensors{
                output.desc, out_dev.get(), input.desc, in_dev.get(), weights.desc, wei_dev.get()};
            invoker(handle, miopen::conv::WrWInvokeParams{tensors, ws.ptr(), ws.size(), false});
            handle.Finish();
            return handle.Read<T>(wei_dev, weights.data.size());
        };

        const auto dw = launch(sol.workspace_sz);
        EXPECT_LT(miopen::rms_range(ref.data, dw), threshold) << label;
        counts.min_ws = std::min(counts.min_ws, sol.workspace_sz);
        if(sol.workspace_sz > 0)
        {
            ++counts.with_ws;
            EXPECT_THROW(launch(sol.workspace_sz - 1), miopen::Exception) << label;
        }
        else
        {
            ++counts.without_ws;
        }
        if(deterministic)
        {
            const auto again = launch(sol.workspace_sz);
            EXPECT_EQ(std::memcmp(dw.data(), again.data(), dw.size() * sizeof(T)), 0) << label;
        }
    }
    EXPECT_GE(configs, 1) << test_case;
    return counts;
}

// Runs the solution of every fprop or dgrad config of `test_case`, and returns the number of
// configs with workspace.
//
// Each solution must fit GetWorkspaceSize(), compute its output on exactly the workspace it
// reports, and refuse one byte less.
template <typename T>
int RunEveryDataConfig(const TestCase& test_case, miopen::conv::Direction direction)
{
    const bool fwd       = direction == miopen::conv::Direction::Forward;
    auto input           = tensor<T>{test_case.GetXTensorDescriptor()};
    auto weights         = tensor<T>{test_case.GetWTensorDescriptor()};
    const auto conv_desc = test_case.GetConv();
    const auto output_desc =
        conv_desc.GetForwardOutputTensor(input.desc, weights.desc, miopen_type<T>{});
    auto output = tensor<T>{output_desc};
    weights.generate(GenConvData<T, T>{weights.desc.GetLengths()});
    if(fwd)
        input.generate(GenConvData<T, T>{weights.desc.GetLengths()});
    else
        output.generate(GenConvData<T, T>{weights.desc.GetLengths()});

    // The source is x in fprop and dy in dgrad; the destination is the other.
    auto& src = fwd ? input : output;
    auto& dst = fwd ? output : input;
    std::fill(dst.begin(), dst.end(), T());

    auto&& handle      = get_handle();
    const auto src_dev = handle.Write(src.data);
    const auto wei_dev = handle.Write(weights.data);

    const auto problem =
        miopen::conv::ProblemDescription(src.desc, weights.desc, dst.desc, conv_desc, direction);
    auto ctx = miopen::ExecutionContext{&handle};
    problem.SetupFloats(ctx);
    problem.SetupComputeType(ctx);

    const auto solver = miopen::solver::conv::ConvHipConv{};
    EXPECT_TRUE(solver.IsApplicable(ctx, problem)) << test_case;
    const auto max_ws = solver.GetWorkspaceSize(ctx, problem);

    const auto ref         = fwd ? ref_conv_fwd(input, weights, tensor<T>{output.desc}, conv_desc)
                                 : ref_conv_bwd(tensor<T>{input.desc}, weights, output, conv_desc);
    const double threshold = std::numeric_limits<T>::epsilon();

    int configs = 0;
    int with_ws = 0;
    for(;; ++configs)
    {
        auto config  = miopen::solver::conv::PerformanceConfigConvHipConv{};
        config.index = configs;
        if(!solver.IsValidPerformanceConfig(ctx, problem, config))
            break;
        const auto label = config.ToString();
        const auto sol   = solver.GetSolution(ctx, problem, config);
        EXPECT_LE(sol.workspace_sz, max_ws) << label;
        const auto invoker = handle.PrepareInvoker(*sol.invoker_factory, sol.construction_params);

        const auto launch = [&](std::size_t ws_bytes) {
            Workspace ws;
            ws.resize(ws_bytes);
            const auto dst_dev = handle.Write(dst.data);
            const auto tensors = miopen::ConvDataTensors{
                src.desc, src_dev.get(), weights.desc, wei_dev.get(), dst.desc, dst_dev.get()};
            invoker(handle, miopen::conv::DataInvokeParams{tensors, ws.ptr(), ws.size(), false});
            handle.Finish();
            return handle.Read<T>(dst_dev, dst.data.size());
        };

        EXPECT_LT(miopen::rms_range(ref.data, launch(sol.workspace_sz)), threshold) << label;
        if(sol.workspace_sz > 0)
        {
            ++with_ws;
            EXPECT_THROW(launch(sol.workspace_sz - 1), miopen::Exception) << label;
        }
    }
    EXPECT_GE(configs, 1) << test_case;
    return with_ws;
}

template <typename F>
auto WithWrwProblem(const TestCase& test_case, bool deterministic, F f)
{
    const auto input   = test_case.GetXTensorDescriptor();
    const auto weights = test_case.GetWTensorDescriptor();
    auto conv_desc     = test_case.GetConv();
    if(deterministic)
        conv_desc.attribute.Set(MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC, 1);
    const auto output = conv_desc.GetForwardOutputTensor(
        input, weights, test_case.GetXTensorDescriptor().GetType());
    const auto problem = miopen::conv::ProblemDescription(
        output, weights, input, conv_desc, miopen::conv::Direction::BackwardWeights);
    auto ctx = miopen::ExecutionContext{&get_handle()};
    problem.SetupFloats(ctx);
    problem.SetupComputeType(ctx);
    return f(ctx, problem);
}

// Whether ConvHipConv applies to the wgrad of `test_case`.
bool IsWrwApplicable(const TestCase& test_case, bool deterministic)
{
    return WithWrwProblem(test_case, deterministic, [](const auto& ctx, const auto& problem) {
        return miopen::solver::conv::ConvHipConv{}.IsApplicable(ctx, problem);
    });
}

std::vector<std::string> GetWrwRecords(const TestCase& test_case, bool deterministic)
{
    std::vector<std::string> records;
    WithWrwProblem(test_case, deterministic, [&](const auto& ctx, const auto& problem) {
        const auto solver = miopen::solver::conv::ConvHipConv{};
        for(int index = 0;; ++index)
        {
            auto config  = miopen::solver::conv::PerformanceConfigConvHipConv{};
            config.index = index;
            if(!solver.IsValidPerformanceConfig(ctx, problem, config))
                break;
            records.push_back(config.descriptor);
        }
    });
    return records;
}

bool IsWrwRecordValid(const TestCase& test_case, bool deterministic, const std::string& record)
{
    return WithWrwProblem(test_case, deterministic, [&](const auto& ctx, const auto& problem) {
        auto config       = miopen::solver::conv::PerformanceConfigConvHipConv{};
        config.descriptor = record;
        return miopen::solver::conv::ConvHipConv{}.IsValidPerformanceConfig(ctx, problem, config);
    });
}

std::string RecordFamily(const std::string& record)
{
    const auto begin = record.find(':') + 1;
    return record.substr(begin, record.find('[', begin) - begin);
}

// Wgrad layers covering each kernel family but patch_embed, which GetConvPatchEmbedTestCases()
// covers.
//
// gfx950: direct_wgrad (with and without splitting the N × P × Q reduction),
// depthwise_wgrad_hankel and grouped_wgrad, all writing 16-bit dw; grouped_wgrad accumulates
// partial sums in fp32 workspace. gfx1250: direct_wgrad, depthwise_wgrad_hankel and
// grouped_wgrad.
auto GetWrwFamilyTestCases(miopenDataType_t datatype)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {1, 512, 32, 32}}, {datatype, layout, {512, 512, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}}},     // dense 3x3, unsplit
        TestCase{{datatype, layout, {7,  64,  8,  8}}, {datatype, layout, {128, 64, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}}},      // dense 3x3, split
        TestCase{{datatype, layout, {6, 162,  8,  8}}, {datatype, layout, {128, 162, 5, 5}}, datatype, {{2, 2}, {1, 1}, {1, 1}}},     // dense 5x5, C(162)
        TestCase{{datatype, layout, {2,  64, 17, 19}}, {datatype, layout, { 64,  1, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 64}},  // depthwise
        TestCase{{datatype, layout, {4,  64,  8,  7}}, {datatype, layout, { 64,  4, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 16}},  // grouped 4c
        // clang-format on
    };
}

// Layers whose gfx950 wgrad kernels are all deterministic.
auto GetWrwDeterministicTestCases(miopenDataType_t datatype)
{
    constexpr auto layout = miopenTensorNHWC;
    return std::vector<TestCase>{
        // clang-format off
        TestCase{{datatype, layout, {7,  64,  8,  8}}, {datatype, layout, {128, 64, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}}},      // dense 3x3
        TestCase{{datatype, layout, {2,  64, 17, 19}}, {datatype, layout, { 64,  1, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}, 64}},  // depthwise
        // clang-format on
    };
}

// Find, then an immediate-mode call to ConvHipConv on the workspace size GetSolutions()
// reports after Find.
template <typename T>
void RunFindThenImmediateWrw(const TestCase& test_case)
{
    auto input           = tensor<T>{test_case.GetXTensorDescriptor()};
    auto weights         = tensor<T>{test_case.GetWTensorDescriptor()};
    const auto conv_desc = test_case.GetConv();
    const auto output_desc =
        conv_desc.GetForwardOutputTensor(input.desc, weights.desc, miopen_type<T>{});
    auto output = tensor<T>{output_desc};
    input.generate(GenConvData<T, T>{output_desc.GetLengths()});
    output.generate(GenConvData<T, T>{output_desc.GetLengths()});
    std::fill(weights.begin(), weights.end(), T());

    auto&& handle      = get_handle();
    const auto in_dev  = handle.Write(input.data);
    const auto out_dev = handle.Write(output.data);
    const auto wei_dev = handle.Write(weights.data);

    const auto problem = miopen::conv::ProblemDescription(
        output.desc, weights.desc, input.desc, conv_desc, miopen::conv::Direction::BackwardWeights);
    auto ctx = miopen::ExecutionContext{&handle};
    problem.SetupFloats(ctx);

    Workspace find_ws;
    find_ws.resize(conv_desc.GetWorkSpaceSize(ctx, problem));
    int found = 0;
    miopenConvAlgoPerf_t perf;
    conv_desc.FindConvBwdWeightsAlgorithm(handle,
                                          output.desc,
                                          out_dev.get(),
                                          input.desc,
                                          in_dev.get(),
                                          weights.desc,
                                          wei_dev.get(),
                                          1,
                                          &found,
                                          &perf,
                                          find_ws.ptr(),
                                          find_ws.size(),
                                          false);

    const auto id = miopen::solver::Id{miopen::solver::conv::ConvHipConv{}.SolverDbId()};
    auto fallback = miopen::FallbackPath{};
    const auto solutions =
        conv_desc.GetSolutions(ctx, problem, std::numeric_limits<int>::max(), &fallback);
    const auto sol = std::find_if(solutions.begin(), solutions.end(), [&](const auto& s) {
        return s.solution_id == id.Value();
    });
    ASSERT_NE(sol, solutions.end()) << test_case;

    conv_desc.CompileSolution(ctx, problem, id);
    Workspace ws;
    ws.resize(sol->workspace_size);
    conv_desc.ConvolutionWrwImmediate(handle,
                                      output.desc,
                                      out_dev.get(),
                                      input.desc,
                                      in_dev.get(),
                                      weights.desc,
                                      wei_dev.get(),
                                      ws.ptr(),
                                      ws.size(),
                                      id);
    handle.Finish();

    const auto dw  = handle.Read<T>(wei_dev, weights.data.size());
    const auto ref = ref_conv_wrw(input, tensor<T>{weights.desc}, output, conv_desc);
    EXPECT_LT(miopen::rms_range(ref.data, dw), std::numeric_limits<T>::epsilon()) << test_case;
}

} // namespace

using GPU_ConvHipConvSearch_FP16       = ::testing::TestWithParam<int>;
using GPU_ConvHipConvWrwConfigs_FP16   = ::testing::TestWithParam<int>;
using GPU_ConvHipConvWrwConfigs_BFP16  = ::testing::TestWithParam<int>;
using GPU_ConvHipConvWrwConfigs_TF32   = ::testing::TestWithParam<int>;
using GPU_ConvHipConvDataConfigs_FP16  = ::testing::TestWithParam<int>;
using GPU_ConvHipConvDataConfigs_BFP16 = ::testing::TestWithParam<int>;

// GenericSearch's iterator begins at PerformanceConfigConvHipConv(bool) and advances only from
// a valid config, so the config the constructor makes must be valid.
TEST_P(GPU_ConvHipConvSearch_FP16, IteratorStartsAtFirstConfig)
{
    if(!IsHipConvSupportedByDevice())
        GTEST_SKIP();
    const auto test_case = GetConvDenseTestCases(miopenHalf)[2];
    const auto x         = test_case.GetXTensorDescriptor();
    const auto w         = test_case.GetWTensorDescriptor();
    const auto conv_desc = test_case.GetConv();
    const auto y         = conv_desc.GetForwardOutputTensor(x, w, miopenHalf);
    const auto problem =
        miopen::conv::ProblemDescription(x, w, y, conv_desc, miopen::conv::Direction::Forward);
    auto ctx = miopen::ExecutionContext{&get_handle()};
    problem.SetupFloats(ctx);

    const auto solver = miopen::solver::conv::ConvHipConv{};
    int configs       = 0;
    for(;; ++configs)
    {
        auto config  = miopen::solver::conv::PerformanceConfigConvHipConv{};
        config.index = configs;
        if(!solver.IsValidPerformanceConfig(ctx, problem, config))
            break;
    }
    EXPECT_GT(configs, 1);
    const auto first = miopen::solver::conv::PerformanceConfigConvHipConv{false};
    EXPECT_TRUE(solver.IsValidPerformanceConfig(ctx, problem, first));
}

TEST_P(GPU_ConvHipConvWrwConfigs_FP16, FindThenImmediate)
{
    if(!IsHipConvSupportedByDevice())
        GTEST_SKIP();
    for(const auto& test_case : GetWrwFamilyTestCases(miopenHalf))
        RunFindThenImmediateWrw<half_float::half>(test_case);
}

TEST_P(GPU_ConvHipConvWrwConfigs_FP16, Workspace)
{
    if(!IsHipConvSupportedByDevice())
        GTEST_SKIP();
    const auto cases = GetWrwFamilyTestCases(miopenHalf);
    int with_ws      = 0;
    for(const auto& test_case : cases)
    {
        const auto counts = RunEveryWrwConfig<half_float::half>(test_case, false);
        with_ws += counts.with_ws;
        if(&test_case == &cases[0])
            EXPECT_GT(counts.without_ws, 0);
    }
    EXPECT_GT(with_ws, 0);
}

TEST_P(GPU_ConvHipConvWrwConfigs_BFP16, Workspace)
{
    if(!IsHipConvSupportedByDevice())
        GTEST_SKIP();
    const auto cases = GetWrwFamilyTestCases(miopenBFloat16);
    int with_ws      = 0;
    for(const auto& test_case : cases)
    {
        const auto counts = RunEveryWrwConfig<bfloat16>(test_case, false);
        with_ws += counts.with_ws;
        if(&test_case == &cases[0])
            EXPECT_GT(counts.without_ws, 0);
    }
    EXPECT_GT(with_ws, 0);
}

// Grouped 3×3 and 3×3×3 layers of every channels-per-group width.
//
// On gfx950 their grouped_wgrad configs accumulate partial sums in fp32 workspace before writing
// a 16-bit dw.
template <typename T>
void RunGroupedWrwWorkspace(miopenDataType_t datatype)
{
    auto cases         = GetConvGroupedTestCases(datatype);
    const auto cases3d = GetConv3dGroupedTestCases(datatype);
    cases.insert(cases.end(), cases3d.begin(), cases3d.end());
    for(const auto& test_case : cases)
        EXPECT_GT(RunEveryWrwConfig<T>(test_case, false).with_ws, 0) << test_case;
}

TEST_P(GPU_ConvHipConvWrwConfigs_FP16, GroupedWorkspace)
{
    if(!IsTestSupportedByDevice(Gpu::gfx950))
        GTEST_SKIP();
    RunGroupedWrwWorkspace<half_float::half>(miopenHalf);
}

TEST_P(GPU_ConvHipConvWrwConfigs_BFP16, GroupedWorkspace)
{
    if(!IsTestSupportedByDevice(Gpu::gfx950))
        GTEST_SKIP();
    RunGroupedWrwWorkspace<bfloat16>(miopenBFloat16);
}

TEST_P(GPU_ConvHipConvWrwConfigs_TF32, Workspace)
{
    if(!IsTestSupportedByDevice(Gpu::gfx950))
        GTEST_SKIP();
    const int with_ws =
        RunEveryWrwConfig<float>(GetConvDenseTestCases(miopenFloat, true)[2], false).with_ws +
        RunEveryWrwConfig<float>(GetConvGroupedTestCases(miopenFloat, true)[0], false).with_ws;
    EXPECT_GT(with_ws, 0);
}

// patch_embed writes dw in fp32 only, so each config's workspace holds an fp32 dw to cast.
template <typename T>
void RunPatchEmbedWrwWorkspace(miopenDataType_t datatype)
{
    for(const auto& test_case : GetConvPatchEmbedTestCases(datatype))
    {
        const auto counts = RunEveryWrwConfig<T>(test_case, false);
        EXPECT_EQ(counts.without_ws, 0) << test_case;
        EXPECT_GE(counts.min_ws, test_case.GetWTensorDescriptor().GetElementSize() * sizeof(float))
            << test_case;
    }
}

TEST_P(GPU_ConvHipConvWrwConfigs_FP16, PatchEmbedWorkspace)
{
    if(!IsTestSupportedByDevice(Gpu::gfx950))
        GTEST_SKIP();
    RunPatchEmbedWrwWorkspace<half_float::half>(miopenHalf);
}

TEST_P(GPU_ConvHipConvWrwConfigs_BFP16, PatchEmbedWorkspace)
{
    if(!IsTestSupportedByDevice(Gpu::gfx950))
        GTEST_SKIP();
    RunPatchEmbedWrwWorkspace<bfloat16>(miopenBFloat16);
}

// Runs every fprop and dgrad config of the layers only direct_flex runs, some of whose configs
// split the work across workgroups through workspace, and of a 3×3 C(512) layer with direct_l1
// split_k configs.
template <typename T>
void RunDataWorkspace(miopenDataType_t datatype)
{
    using miopen::conv::Direction;
    auto cases         = GetConvDenseFlexTestCases(datatype);
    const auto cases3d = GetConv3dDenseFlexTestCases(datatype);
    cases.insert(cases.end(), cases3d.begin(), cases3d.end());
    cases.push_back(GetWrwFamilyTestCases(datatype)[0]);
    int with_ws = 0;
    for(const auto& test_case : cases)
        for(const auto direction : {Direction::Forward, Direction::BackwardData})
            with_ws += RunEveryDataConfig<T>(test_case, direction);
    for(const auto& test_case : GetConvDenseFlexFwdTestCases(datatype))
        with_ws += RunEveryDataConfig<T>(test_case, Direction::Forward);
    EXPECT_GT(with_ws, 0);
}

TEST_P(GPU_ConvHipConvDataConfigs_FP16, Workspace)
{
    if(!IsTestSupportedByDevice(Gpu::gfx950))
        GTEST_SKIP();
    RunDataWorkspace<half_float::half>(miopenHalf);
}

TEST_P(GPU_ConvHipConvDataConfigs_BFP16, Workspace)
{
    if(!IsTestSupportedByDevice(Gpu::gfx950))
        GTEST_SKIP();
    RunDataWorkspace<bfloat16>(miopenBFloat16);
}

template <typename T>
void CheckDeterministicDrop(const TestCase& test_case, const std::string& family)
{
    const auto all  = GetWrwRecords(test_case, false);
    const auto kept = GetWrwRecords(test_case, true);
    int dropped     = 0;
    for(const auto& record : all)
    {
        const bool is_kept = std::find(kept.begin(), kept.end(), record) != kept.end();
        if(!is_kept)
        {
            ++dropped;
            EXPECT_EQ(RecordFamily(record), family) << test_case << ' ' << record;
        }
        // The perf db does not key on the attribute, so a record tuned without it reaches a
        // deterministic run.
        EXPECT_EQ(IsWrwRecordValid(test_case, true, record), is_kept) << test_case << ' ' << record;
    }
    if(family.empty())
        EXPECT_EQ(dropped, 0) << test_case;
    else
        EXPECT_GT(dropped, 0) << test_case;
    EXPECT_EQ(IsWrwApplicable(test_case, true), !kept.empty()) << test_case;
    if(!kept.empty())
        RunEveryWrwConfig<T>(test_case, true);
}

template <typename T>
void RunDeterministicGfx950(miopenDataType_t datatype)
{
    for(const auto& test_case : GetWrwDeterministicTestCases(datatype))
        CheckDeterministicDrop<T>(test_case, "");
    for(const auto& test_case : GetConvGroupedTestCases(datatype))
        CheckDeterministicDrop<T>(test_case, "grouped_wgrad");
    // wgrad split across workgroups
    CheckDeterministicDrop<T>(GetConvPatchEmbedTestCases(datatype)[4], "patch_embed");
}

TEST_P(GPU_ConvHipConvWrwConfigs_FP16, Deterministic)
{
    if(!IsTestSupportedByDevice(Gpu::gfx950))
        GTEST_SKIP();
    RunDeterministicGfx950<half_float::half>(miopenHalf);
}

TEST_P(GPU_ConvHipConvWrwConfigs_BFP16, Deterministic)
{
    if(!IsTestSupportedByDevice(Gpu::gfx950))
        GTEST_SKIP();
    RunDeterministicGfx950<bfloat16>(miopenBFloat16);
}

template <typename T>
void RunDeterministicGfx125X(miopenDataType_t datatype)
{
    for(const auto& test_case : GetWrwDeterministicTestCases(datatype))
        RunEveryWrwConfig<T>(test_case, true);
}

TEST_P(GPU_ConvHipConvWrwConfigs_FP16, DeterministicGfx125X)
{
    if(!IsHipConvSupportedByDevice(Gpu::gfx125X))
        GTEST_SKIP();
    RunDeterministicGfx125X<half_float::half>(miopenHalf);
}

TEST_P(GPU_ConvHipConvWrwConfigs_BFP16, DeterministicGfx125X)
{
    if(!IsHipConvSupportedByDevice(Gpu::gfx125X))
        GTEST_SKIP();
    RunDeterministicGfx125X<bfloat16>(miopenBFloat16);
}

INSTANTIATE_TEST_SUITE_P(Standard, GPU_ConvHipConvSearch_FP16, ::testing::Values(0));
INSTANTIATE_TEST_SUITE_P(Standard, GPU_ConvHipConvWrwConfigs_FP16, ::testing::Values(0));
INSTANTIATE_TEST_SUITE_P(Standard, GPU_ConvHipConvWrwConfigs_BFP16, ::testing::Values(0));
INSTANTIATE_TEST_SUITE_P(Standard, GPU_ConvHipConvWrwConfigs_TF32, ::testing::Values(0));
INSTANTIATE_TEST_SUITE_P(Standard, GPU_ConvHipConvDataConfigs_FP16, ::testing::Values(0));
INSTANTIATE_TEST_SUITE_P(Standard, GPU_ConvHipConvDataConfigs_BFP16, ::testing::Values(0));

#endif // MIOPEN_USE_HIPCONV
