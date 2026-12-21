// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>

namespace hipblaslt::hostnumerics
{
    // Preserve the historical hipBLASLt client PRNG seed so existing test
    // inputs remain reproducible while callers explicitly derive operand and
    // problem streams from it.
    inline constexpr uint64_t defaultInitializationSeed = 69'069;

    // Preserve the former norm_dist_one_special device-generator seed. It is
    // intentionally independent from ordinary matrix generation.
    inline constexpr uint64_t oneSpecialInitializationSeed = 12'345;

    // Bounds of the HPL uniform-real matrix recipe.
    inline constexpr double hplLowerBound = -0.5;
    inline constexpr double hplUpperBound = 0.5;

    namespace initialization
    {
        enum class OperandSequence : uint64_t
        {
            MatrixA = 0,
            MatrixB = 1,
            MatrixC = 2,
            Bias    = 3,
            Auxiliary,
            ScaleA,
            ScaleB,
            ScaleC,
            ScaleD,
            ScaleE,
            AlphaVector,
            Count,
        };

        inline uint64_t seedForSequence(uint64_t seed, uint64_t sequence)
        {
            return seed + sequence;
        }

        inline uint64_t seedForSequence(uint64_t seed, OperandSequence sequence)
        {
            return seedForSequence(seed, static_cast<uint64_t>(sequence));
        }

        // Device initialization uses index-based generators. These offsets
        // select independent values without changing logical tensor indices.
        inline constexpr size_t complexImaginaryIndexOffset    = 1'000'000;
        inline constexpr size_t integerExactMatrixBIndexOffset = 1'000'003;
    } // namespace initialization
} // namespace hipblaslt::hostnumerics
