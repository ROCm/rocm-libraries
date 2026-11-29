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

// Dense numbering of all value combinations of K distinct dimensions (K = 2 or 3), dimensions
// in increasing order. A dimension is an axis or a setting; counts[d] is its value count.
template <std::size_t K>
class CombinationSpace
{
public:
    struct Block
    {
        std::array<std::size_t, K> dims;
        std::uint64_t offset;
        std::uint64_t size;
    };

    explicit CombinationSpace(std::vector<std::size_t> counts)
        : _counts(std::move(counts))
        , _offsets(power(_counts.size()), 0)
    {
        std::array<std::size_t, K> dims{};
        addBlocks(dims, 0, 0);
    }

    std::uint64_t size() const
    {
        return _size;
    }

    // dims strictly increasing.
    std::uint64_t index(const std::array<std::size_t, K>& dims,
                        const std::array<std::size_t, K>& values) const
    {
        std::uint64_t local = 0;
        for(std::size_t k = 0; k < K; ++k)
        {
            local = local * _counts[dims[k]] + values[k];
        }
        return _offsets[flat(dims)] + local;
    }

    const std::vector<Block>& blocks() const
    {
        return _blocks;
    }

    // Values of the combination at `local` (0 .. block.size - 1) inside `block`.
    std::array<std::size_t, K> decode(const Block& block, std::uint64_t local) const
    {
        std::array<std::size_t, K> values{};
        for(std::size_t k = K; k > 0; --k)
        {
            const std::size_t n = _counts[block.dims[k - 1]];
            values[k - 1] = static_cast<std::size_t>(local % n);
            local /= n;
        }
        return values;
    }

    std::size_t dimensionCount() const
    {
        return _counts.size();
    }

private:
    std::size_t power(std::size_t n) const
    {
        std::size_t p = 1;
        for(std::size_t k = 0; k < K; ++k)
        {
            p *= n;
        }
        return p;
    }

    std::size_t flat(const std::array<std::size_t, K>& dims) const
    {
        std::size_t f = 0;
        for(std::size_t k = 0; k < K; ++k)
        {
            f = f * _counts.size() + dims[k];
        }
        return f;
    }

    void addBlocks(std::array<std::size_t, K>& dims, std::size_t depth, std::size_t first)
    {
        if(depth == K)
        {
            std::uint64_t n = 1;
            for(std::size_t k = 0; k < K; ++k)
            {
                n *= _counts[dims[k]];
            }
            _offsets[flat(dims)] = _size;
            _blocks.push_back({dims, _size, n});
            _size += n;
            return;
        }
        for(std::size_t d = first; d < _counts.size(); ++d)
        {
            dims[depth] = d;
            addBlocks(dims, depth + 1, d + 1);
        }
    }

    std::vector<std::size_t> _counts;
    std::vector<std::uint64_t> _offsets;
    std::vector<Block> _blocks;
    std::uint64_t _size = 0;
};

using PairSpace = CombinationSpace<2>;
using TripleSpace = CombinationSpace<3>;

} // namespace hipdnn_integration_tests::model_runner::detail
