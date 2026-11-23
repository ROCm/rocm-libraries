// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "AlgorithmEngine.hpp"
#include "AlgorithmPlans.hpp"
#include "device/ScopedDevice.hpp"

#include <algorithm>
#include <cstdint>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_details_generated.h>
#include <hipdnn_plugin_sdk/BehaviorNote.h>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>
#include <hipdnn_plugin_sdk/KnobFactory.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/heuristics/EngineFeatures.hpp>
#include <vector>

namespace hip_kernel_provider::gfx1250_sdpa_engine
{
namespace
{
using Engine = hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>;
using Graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;
using EngineConfig = hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig;
using Properties = hipdnn_plugin_sdk::ingestor::DeviceProperties;
constexpr int64_t MAX_WORKSPACE = 16 * 1024 * 1024;

size_t workspaceLimit(const EngineConfig& config)
{
    return static_cast<size_t>(std::min(
        MAX_WORKSPACE, hipdnn_plugin_sdk::heuristics::workspaceLimit(config).value_or(MAX_WORKSPACE)));
}

class AlgorithmEngine final : public Engine
{
public:
    AlgorithmEngine(Direction direction, const device::IDevicePropertyProvider& properties)
        : _direction(direction)
        , _properties(properties)
    {
    }

    int64_t id() const override
    {
        return hipdnn_data_sdk::utilities::engineNameToId(name());
    }

    bool isApplicable(Handle& handle, const Graph& graph) const override
    {
        return workspace(handle, graph, MAX_WORKSPACE).has_value();
    }

    void getDetails(Handle& handle,
                    const Graph&,
                    hipdnnPluginConstData_t& detailsOut) const override
    {
        using namespace hipdnn_flatbuffers_sdk::data_objects;
        flatbuffers::FlatBufferBuilder builder;
        const std::vector knobs{hipdnn_plugin_sdk::KnobFactory::createIntKnob(
            builder, hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME,
            "Maximum workspace size in bytes", MAX_WORKSPACE, 0, MAX_WORKSPACE, 1, {})};
        std::vector<int32_t> behaviorNotes{HIPDNN_BEHAVIOR_NOTE_SUPPORTS_GRAPH_CAPTURE};
        if(_direction == Direction::Backward)
        {
            behaviorNotes.push_back(HIPDNN_BEHAVIOR_NOTE_EXTERNAL_LIBRARY_DEPENDENCY);
        }
        const auto detail = CreateEngineDetailsDirect(builder, id(), &knobs, &behaviorNotes, name());
        builder.Finish(detail);
        auto buffer = std::make_unique<flatbuffers::DetachedBuffer>(builder.Release());
        detailsOut.ptr = buffer->data();
        detailsOut.size = buffer->size();
        handle.storeEngineDetailsDetachedBuffer(detailsOut.ptr, std::move(buffer));
    }

    size_t getMaxWorkspaceSize(const Handle& handle,
                               const Graph& graph,
                               const EngineConfig& config) const override
    {
        const auto bytes = workspace(handle, graph, workspaceLimit(config));
        if(!bytes)
        {
            decline();
        }
        return *bytes;
    }

    void initializeExecutionContext(const Handle& handle,
                                    const Graph& graph,
                                    const EngineConfig& config,
                                    Context& executionContext) const override
    {
        auto plan = match(handle, graph, [&](const MatchContext& context) {
            const auto cap = workspaceLimit(config);
            return _direction == Direction::Forward ? makeForwardPlan(context, cap)
                                                    : makeBackwardPlan(context, cap);
        });
        if(!plan)
        {
            decline();
        }
        executionContext.setExecutionSettings(Settings{});
        executionContext.setPlan(std::move(plan));
    }

private:
    const char* name() const
    {
        return _direction == Direction::Forward ? SPLIT_KV_ENGINE_NAME : GROUPED_BACKWARD_ENGINE_NAME;
    }

    template <typename F>
    auto match(const Handle& handle, const Graph& graph, F evaluate) const
        -> decltype(evaluate(std::declval<MatchContext>()))
    {
        int ordinal = -1;
        if(hipdnn_plugin_sdk::getDeviceFromStream(handle.getStream(), &ordinal) != hipSuccess
           || ordinal < 0)
        {
            return {};
        }
        const device::ScopedDevice bind(ordinal);
        if(!bind.bound())
        {
            return {};
        }
        const auto p = _properties.getDeviceProperties();
        const Properties properties{p.gcnArchName, p.warpSize, p.multiProcessorCount};
        return evaluate(MatchContext{graph, ordinal, properties});
    }

    std::optional<size_t> workspace(const Handle& handle, const Graph& graph, size_t cap) const
    {
        return match(handle, graph, [&](const MatchContext& context) {
            return _direction == Direction::Forward ? forwardWorkspace(context, cap)
                                                    : backwardWorkspace(context, cap);
        });
    }

    [[noreturn]] void decline() const
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, std::string(name()) + ": graph or workspace limit not admitted");
    }

    Direction _direction;
    const device::IDevicePropertyProvider& _properties;
};
} // namespace

std::unique_ptr<Engine> makeEngine(Direction direction, const device::IDevicePropertyProvider& properties)
{
    return std::make_unique<AlgorithmEngine>(direction, properties);
}

} // namespace hip_kernel_provider::gfx1250_sdpa_engine
