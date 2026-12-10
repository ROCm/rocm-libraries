// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <sstream>
#include <variant>

#include "GpuPlanRegistrySignatureKey.hpp"
#include "IGpuGraphNodePlanBuilder.hpp"
#include "harness/ReferenceCapabilityError.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

using GpuPlanRegistryMap = std::unordered_map<GpuPlanRegistrySignatureKey,
                                              std::unique_ptr<IGpuGraphNodePlanBuilder>,
                                              GpuPlanRegistrySignatureKeyHash,
                                              GpuPlanRegistrySignatureKeyEqual>;

class GpuPlanBuilderRegistry
{
public:
    // One builder per operation, so the registry is built up front: no lazy, unsynchronized
    // initialization on the first lookup.
    GpuPlanBuilderRegistry()
    {
        registerBuildersForVariant(GpuPlanRegistrySignatureKey{});
    }

    GpuPlanBuilderRegistry(const GpuPlanBuilderRegistry&) = delete;
    GpuPlanBuilderRegistry& operator=(const GpuPlanBuilderRegistry&) = delete;
    GpuPlanBuilderRegistry(GpuPlanBuilderRegistry&&) = delete;
    GpuPlanBuilderRegistry& operator=(GpuPlanBuilderRegistry&&) = delete;

    const IGpuGraphNodePlanBuilder& getPlanBuilder(const GpuPlanRegistrySignatureKey& key) const
    {
        const auto it = _registry.find(key);
        if(it != _registry.end())
        {
            return *it->second;
        }

        // An operation with no GPU plan (a custom op, MoE grouped matmul) is a capability gap.
        std::ostringstream oss;
        oss << "No GPU plan builder registered for signature key: " << key;
        throw ReferenceCapabilityError(oss.str());
    }

private:
    template <class T>
    void registerBuilder()
    {
        auto builders = T::getPlanBuilders();
        for(auto& [key, builder] : builders)
        {
            _registry[key] = std::move(builder);
        }
    }

    template <class... Ts>
    void registerBuildersForVariant([[maybe_unused]] std::variant<Ts...> var)
    {
        (registerBuilder<Ts>(), ...);
    }

    GpuPlanRegistryMap _registry;
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
