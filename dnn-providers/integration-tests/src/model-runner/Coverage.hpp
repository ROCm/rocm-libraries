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

// Value pairs of two different axes, with the pairs that a valid case can hold. A shape tier is
// not a size class: a pair of a shape tier and an axis value is a shape tier pair, counted
// apart from the axis pairs.
class PairCoverage
{
public:
    // Marks a pair valid when the builder finds a valid case that holds it. Marks a shape tier
    // pair valid when such a case with that shape tier breaks no rule.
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

    // Marks every pair and shape tier pair of `c` covered (and valid). Returns the number of
    // newly covered axis pairs.
    std::uint64_t add(const Case& c);

    std::uint64_t validCount() const
    {
        return _validCount;
    }
    std::uint64_t coveredCount() const
    {
        return _coveredCount;
    }

    std::uint64_t shapeTierValidCount() const
    {
        return _shapeValidCount;
    }
    std::uint64_t shapeTierCoveredCount() const
    {
        return _shapeCoveredCount;
    }

private:
    void markValid(const Case& c);
    void markShapeTierValid(const Case& c, std::size_t tier);
    // The index of the shape tier pair of axis `a` value `va` and shape tier `tier`.
    std::uint64_t shapeTierIndex(std::size_t a, int va, std::size_t tier) const;
    // The shape tier of `c`, or -1 when it holds none.
    int shapeTierOf(const Case& c) const;

    detail::PairSpace _space;
    std::vector<std::uint8_t> _valid;
    std::vector<std::uint8_t> _covered;
    std::uint64_t _validCount = 0;
    std::uint64_t _coveredCount = 0;

    int _sizeClassAxis = -1;
    std::vector<int> _shapeTiers;
    std::vector<std::uint64_t> _shapeOffset;
    std::vector<std::uint8_t> _shapeValid;
    std::vector<std::uint8_t> _shapeCovered;
    std::uint64_t _shapeValidCount = 0;
    std::uint64_t _shapeCoveredCount = 0;
};

} // namespace hipdnn_integration_tests::model_runner
