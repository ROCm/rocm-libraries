// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

namespace miopen {
namespace conv {
namespace detail {

// Find times each solver in one contiguous block. A transient load can affect the
// entire block, so filtering individual outliers cannot always settle a close race.
// Reuse the warmed invokers in opposite orders, without changing the order of results.
template <class Solution, class CanCompare, class Measure>
std::optional<float>
RecheckFindPair(std::vector<Solution>& solutions, CanCompare can_compare, Measure measure)
{
    if(solutions.size() < 2)
        return std::nullopt;

    const auto valid = [](float t) { return std::isfinite(t) && t > 0; };
    Solution* first  = nullptr;
    Solution* second = nullptr;
    for(auto& s : solutions)
    {
        if(!valid(s.GetTime()))
            return std::nullopt;
        if(first == nullptr || s.GetTime() < first->GetTime())
        {
            second = first;
            first  = &s;
        }
        else if(second == nullptr || s.GetTime() < second->GetTime())
            second = &s;
    }

    // Spend four extra invocations only on a <=1% lead with at least an eightfold
    // workspace penalty. Limit the predicted extra device time to 400 ms.
    if(second->GetTime() > 100.0f || second->GetTime() > first->GetTime() * 1.01f ||
       first->GetWorkspaceSize() == 0 ||
       first->GetWorkspaceSize() / 8 < second->GetWorkspaceSize() || !can_compare(*first, *second))
        return std::nullopt;

    const float a1 = measure(*first);
    const float b1 = measure(*second);
    const float b2 = measure(*second);
    const float a2 = measure(*first);
    if(!valid(a1) || !valid(b1) || !valid(b2) || !valid(a2))
        return std::nullopt;

    // The median of the original score and the two probes tolerates one bad window.
    const auto median = [](float t, float x, float y) {
        return std::clamp(t, std::min(x, y), std::max(x, y));
    };
    const float a = median(first->GetTime(), a1, a2);
    const float b = median(second->GetTime(), b1, b2);

    // EvaluateInvokers already registered each algorithm's winner. Keep both
    // finalists ahead of the rest so those registrations remain valid.
    for(const auto& s : solutions)
        if(&s != first && &s != second && s.GetTime() <= std::max(a, b))
            return std::nullopt;

    first->SetTime(a);
    second->SetTime(b);
    return std::min(a, b);
}

} // namespace detail
} // namespace conv
} // namespace miopen
