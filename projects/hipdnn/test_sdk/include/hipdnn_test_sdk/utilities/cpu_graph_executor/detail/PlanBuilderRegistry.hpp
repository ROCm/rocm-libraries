// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <variant>

#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanRegistrySignatureKey.hpp>

#include <hipdnn_data_sdk/logging/Logger.hpp>
#include <sstream>

namespace hipdnn_test_sdk::detail
{

typedef std::unordered_map<PlanRegistrySignatureKey,
                           std::unique_ptr<IGraphNodePlanBuilder>,
                           PlanRegistrySignatureKeyHash,
                           PlanRegistrySignatureKeyEqual>
    PlanRegistryMap;

class PlanBuilderRegistry
{
public:
    // One builder per operation, so the registry is built up front: no lazy, unsynchronized
    // initialization on the first lookup.
    PlanBuilderRegistry()
    {
        registerBuildersForVariant(PlanRegistrySignatureKey{});
    }

    PlanBuilderRegistry(const PlanBuilderRegistry&) = delete;
    PlanBuilderRegistry& operator=(const PlanBuilderRegistry&) = delete;
    PlanBuilderRegistry(PlanBuilderRegistry&&) = delete;
    PlanBuilderRegistry& operator=(PlanBuilderRegistry&&) = delete;

    const IGraphNodePlanBuilder& getPlanBuilder(const PlanRegistrySignatureKey& key) const
    {
        HIPDNN_SDK_LOG_INFO("Looking up plan builder for signature key: " << key);

        const auto it = _registry.find(key);
        if(it != _registry.end())
        {
            return *it->second;
        }

        std::ostringstream oss;
        oss << "No plan builder registered for signature key: " << key;
        throw utilities::CpuReferenceNotApplicableError(oss.str());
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

    PlanRegistryMap _registry;
};
} // namespace hipdnn_test_sdk::detail
