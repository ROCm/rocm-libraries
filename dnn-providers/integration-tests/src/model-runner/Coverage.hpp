// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

#include "model-runner/Model.hpp"
#include "model-runner/detail/CaseBuilder.hpp"
#include "model-runner/detail/CoverageSpace.hpp"

namespace hipdnn_integration_tests::model_runner
{

// Value pairs of two different axes, with the pairs that a valid case can hold.
class PairCoverage
{
public:
    // Marks a pair valid when the builder finds a valid case that holds it.
    PairCoverage(const Model& model, const detail::CaseBuilder& builder);

    const detail::PairSpace& space() const
    {
        return _space;
    }

    std::uint64_t index(int a, int va, int b, int vb) const;

    bool valid(std::uint64_t i) const
    {
        return _valid[i] != 0;
    }
    bool covered(std::uint64_t i) const
    {
        return _covered[i] != 0;
    }

    // Marks every pair of `c` covered (and valid). Returns the number of newly covered pairs.
    std::uint64_t add(const Case& c);

    std::uint64_t validCount() const
    {
        return _validCount;
    }
    std::uint64_t coveredCount() const
    {
        return _coveredCount;
    }

private:
    detail::PairSpace _space;
    std::vector<std::uint8_t> _valid;
    std::vector<std::uint8_t> _covered;
    std::uint64_t _validCount = 0;
    std::uint64_t _coveredCount = 0;
};

} // namespace hipdnn_integration_tests::model_runner
