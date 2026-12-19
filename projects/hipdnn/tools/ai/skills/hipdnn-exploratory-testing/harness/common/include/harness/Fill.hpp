// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Deterministic tensor fill: the same (seed, count, range) yields the same values on every
// machine and run, independent of the standard library's distributions.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace harness
{

// splitmix64: small, high quality, fully specified.
class Rng
{
public:
    explicit Rng(uint64_t seed)
        : _state(seed)
    {
    }

    uint64_t next()
    {
        uint64_t z = (_state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Uniform in [lo, hi).
    float uniform(float lo, float hi)
    {
        const double unit = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * unit);
    }

private:
    uint64_t _state;
};

inline std::vector<float>
    randomFloats(size_t count, uint64_t seed, float lo = -1.0f, float hi = 1.0f)
{
    Rng rng(seed);
    std::vector<float> out(count);
    for(auto& v : out)
    {
        v = rng.uniform(lo, hi);
    }
    return out;
}

// 0, 1, 2, ... scaled: handy for layout and indexing probes where each element must be distinct.
inline std::vector<float> iotaFloats(size_t count, float scale = 1.0f)
{
    std::vector<float> out(count);
    for(size_t i = 0; i < count; ++i)
    {
        out[i] = static_cast<float>(i) * scale;
    }
    return out;
}

// Fills any contiguous container of T (e.g. a Tensor<T>'s host data) from the float stream.
template <class T>
void fillRandom(T* data, size_t count, uint64_t seed, float lo = -1.0f, float hi = 1.0f)
{
    Rng rng(seed);
    for(size_t i = 0; i < count; ++i)
    {
        data[i] = static_cast<T>(rng.uniform(lo, hi));
    }
}

} // namespace harness
