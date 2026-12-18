// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "model-runner/CaseScope.hpp"
#include "model-runner/Model.hpp"
#include "model-runner/Positions.hpp"

namespace hipdnn_integration_tests::model_runner
{

// The cost limit of the next position of a generated list. The tier of a position comes from the
// model's tier counts and the number of positions counted so far, never from the tier that a run
// asks for. A model without a cost has no limit: the cap is inactive, counts nothing and
// evaluates nothing.
class TierCap
{
public:
    explicit TierCap(const Model& model)
        : _active(model.cost.has_value())
        , _limits(model.costLimits)
        , _cursor(model.tierCounts)
    {
    }

    bool active() const
    {
        return _active;
    }

    // The tier of the next position.
    std::size_t tier() const
    {
        return _cursor.tier();
    }

    // The cost limit of the tier of the next position.
    std::uint64_t limit() const
    {
        return _limits[_cursor.tier()];
    }

    // Counts one generated position.
    void advance()
    {
        if(_active)
        {
            _cursor.advance();
        }
    }

    // Ends the current tier early. Returns false in the full tier.
    bool endTier()
    {
        return _cursor.endTier();
    }

    // True when the case is within the limit of the next position. Needs an active cap.
    bool fits(const Model& model, const Case& c) const
    {
        return costFits(caseCost(model, c), limit());
    }

private:
    bool _active;
    std::array<std::uint64_t, TIER_NAMES.size()> _limits;
    TierCursor _cursor;
};

} // namespace hipdnn_integration_tests::model_runner
