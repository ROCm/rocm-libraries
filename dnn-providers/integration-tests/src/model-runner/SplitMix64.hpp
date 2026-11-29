// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace hipdnn_integration_tests::model_runner
{

// SplitMix64 mixing function. The same input gives the same output on every platform.
constexpr std::uint64_t splitMix64(std::uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

// Counter-based generator: draw n is splitMix64(seed + n * gamma).
class SplitMix64
{
public:
    explicit SplitMix64(std::uint64_t seed)
        : _seed(seed)
    {
    }

    std::uint64_t next()
    {
        return splitMix64(_seed + 0x9e3779b97f4a7c15ULL * _counter++);
    }

    // Uniform integer in [0, bound). Rejection sampling keeps the result unbiased.
    std::uint64_t below(std::uint64_t bound)
    {
        if(bound <= 1)
        {
            return 0;
        }
        const std::uint64_t threshold = (0 - bound) % bound;
        for(;;)
        {
            const std::uint64_t r = next();
            if(r >= threshold)
            {
                return r % bound;
            }
        }
    }

private:
    std::uint64_t _seed;
    std::uint64_t _counter = 0;
};

} // namespace hipdnn_integration_tests::model_runner
