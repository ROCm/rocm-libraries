// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <ostream>
#include <type_traits>
#include <variant>

#include "GpuOperationSignatureKey.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

// The registry key. Every GPU plan passes its tensor data types to HipRTC at run time, so one key
// type (the operation, plus a plan variant) covers every operation.
using GpuPlanRegistrySignatureKey = std::variant<GpuOperationSignatureKey>;

struct GpuPlanRegistrySignatureKeyHash
{
    std::size_t operator()(const GpuPlanRegistrySignatureKey& k) const
    {
        return std::visit([](const auto& x) { return x.hashSelf(); }, k);
    }
};

struct GpuPlanRegistrySignatureKeyEqual
{
    // Compare the active alternatives' indices first, then visit only `a` and fetch the matching
    // alternative from `b`. Visiting both variants would instantiate one visitor call per pair of
    // alternatives (N*N) instead of N.
    bool operator()(const GpuPlanRegistrySignatureKey& a,
                    const GpuPlanRegistrySignatureKey& b) const
    {
        if(a.index() != b.index())
        {
            return false;
        }

        return std::visit(
            [&b](const auto& x) { return x == std::get<std::decay_t<decltype(x)>>(b); }, a);
    }
};

inline std::ostream& operator<<(std::ostream& os, const GpuPlanRegistrySignatureKey& key)
{
    std::visit([&os](const auto& arg) { os << arg; }, key);
    return os;
}

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
