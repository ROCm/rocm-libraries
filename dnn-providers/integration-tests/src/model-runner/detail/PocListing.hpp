// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace hipdnn_integration_tests::model_runner::detail
{

// One changed setting: the setting number and the number of its new value.
using SettingChange = std::pair<std::size_t, std::size_t>;

// Counts and lists the ways to change k settings, one new value each. Setting j has
// valueCounts[j] new values. Layer k holds the ways that change exactly k settings. Its
// candidates are in order of the setting numbers, then of the value numbers.
class ChangeLayers
{
public:
    // Throws std::overflow_error when a layer holds more than 2^63 candidates.
    ChangeLayers(std::vector<std::size_t> valueCounts, std::size_t maxChanges);

    std::size_t maxChanges() const
    {
        return _maxChanges;
    }

    // Number of candidates in layer k, for k from 0 to maxChanges().
    std::uint64_t layerSize(std::size_t k) const;

    // Writes candidate r of layer k to `out`, settings in increasing order. Needs r < layerSize(k).
    void unrank(std::size_t k, std::uint64_t r, std::vector<SettingChange>& out) const;

private:
    std::vector<std::size_t> _valueCounts;
    std::size_t _maxChanges;
    // _ways[j * (_maxChanges + 1) + t]: ways to change t settings among settings j and after.
    std::vector<std::uint64_t> _ways;

    std::uint64_t ways(std::size_t j, std::size_t t) const
    {
        return _ways[j * (_maxChanges + 1) + t];
    }
};

// A fixed one-to-one map of [0, size) onto itself. It uses a 4-round Feistel network over the
// next even power of two and walks the cycle until the result is below size.
class Scramble
{
public:
    Scramble(std::uint64_t size, std::uint64_t seed);

    std::uint64_t operator()(std::uint64_t x) const;

private:
    std::uint64_t permute(std::uint64_t x) const;

    std::uint64_t _size;
    unsigned _halfBits = 0;
    std::array<std::uint64_t, 4> _keys{};
};

} // namespace hipdnn_integration_tests::model_runner::detail
