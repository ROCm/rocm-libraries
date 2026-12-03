// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <functional>
#include <ostream>
#include <type_traits>
#include <variant>

#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/OperationSignatureKey.hpp>

namespace hipdnn_test_sdk::detail
{

/*
 * The registry key. Every plan reads its tensor data types at run time, so one key type (the
 * operation, plus a plan variant) covers every operation. A key type must have
 *  - hashSelf() method
 *  - equality operator
 *  - hash operator
 *  - A static method getPlanBuilders() which returns a map of keys to plan builders for that key
 */
using PlanRegistrySignatureKey = std::variant<OperationSignatureKey>;

struct PlanRegistrySignatureKeyHash
{
    std::size_t operator()(const PlanRegistrySignatureKey& k) const
    {
        return std::visit([](const auto& x) { return x.hashSelf(); }, k);
    }
};

struct PlanRegistrySignatureKeyEqual
{
    // Compare the active alternatives' indices first, then visit only `a` and fetch the matching
    // alternative from `b`. Visiting both variants would instantiate one visitor call per pair of
    // alternatives (N*N) instead of N.
    bool operator()(const PlanRegistrySignatureKey& a, const PlanRegistrySignatureKey& b) const
    {
        if(a.index() != b.index())
        {
            return false;
        }

        return std::visit(
            [&b](const auto& x) { return x == std::get<std::decay_t<decltype(x)>>(b); }, a);
    }
};

inline std::ostream& operator<<(std::ostream& os, const PlanRegistrySignatureKey& key)
{
    std::visit([&os](const auto& arg) { os << arg; }, key);
    return os;
}

} // namespace hipdnn_test_sdk::detail
