// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "AlgorithmEngine.hpp"
#include "AlgorithmPlans.hpp"
#include "device/ScopedDevice.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/packs/SdpaGraphMatch.hpp"
#if defined(HIPDNN_ENGINE_FLYDSL) || defined(HIPDNN_ENGINE_AOTRITON_BWD)
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#endif
#ifdef HIPDNN_ENGINE_FLYDSL
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaGfx1250Common.hpp"
#endif

#include <algorithm>
#include <array>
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
    return static_cast<size_t>(
        std::min(MAX_WORKSPACE,
                 hipdnn_plugin_sdk::heuristics::workspaceLimit(config).value_or(MAX_WORKSPACE)));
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
        return maxWorkspace(handle, graph, MAX_WORKSPACE).has_value();
    }

    void
        getDetails(Handle& handle, const Graph&, hipdnnPluginConstData_t& detailsOut) const override
    {
        using namespace hipdnn_flatbuffers_sdk::data_objects;
        flatbuffers::FlatBufferBuilder builder;
        const std::vector knobs{hipdnn_plugin_sdk::KnobFactory::createIntKnob(
            builder,
            hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME,
            "Maximum workspace size in bytes",
            MAX_WORKSPACE,
            0,
            MAX_WORKSPACE,
            1,
            {})};
        std::vector<int32_t> behaviorNotes{HIPDNN_BEHAVIOR_NOTE_SUPPORTS_GRAPH_CAPTURE};
        if(_direction == Direction::Backward)
        {
            behaviorNotes.push_back(HIPDNN_BEHAVIOR_NOTE_EXTERNAL_LIBRARY_DEPENDENCY);
        }
        const auto detail
            = CreateEngineDetailsDirect(builder, id(), &knobs, &behaviorNotes, name());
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
        const auto bytes = maxWorkspace(handle, graph, workspaceLimit(config));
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
        return _direction == Direction::Forward ? SPLIT_KV_ENGINE_NAME
                                                : GROUPED_BACKWARD_ENGINE_NAME;
    }

    template <typename F>
    auto match(const Handle& handle,
               const Graph& graph,
               F evaluate) const -> decltype(evaluate(std::declval<MatchContext>()))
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

    std::optional<size_t> maxWorkspace(const Handle& handle, const Graph& graph, size_t cap) const
    {
        return match(handle, graph, [&](const MatchContext& context) -> std::optional<size_t> {
            if(_direction == Direction::Forward)
            {
                return forwardWorkspace(context, cap);
            }
            const auto preview = previewBackward(context, cap);
            return preview ? std::optional<size_t>{preview->maxWorkspaceBytes} : std::nullopt;
        });
    }

    [[noreturn]] void decline() const
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
            std::string(name()) + ": graph or workspace limit not admitted");
    }

    Direction _direction;
    const device::IDevicePropertyProvider& _properties;
};
} // namespace

#ifdef HIPDNN_ENGINE_FLYDSL
namespace
{
enum class ForwardPreference
{
    Unchanged,
    General,
    Prefill,
};

ForwardPreference
    preferDenseLowPrecisionForward(const hipdnn_plugin_sdk::ingestor::MatchContext& context)
{
    using namespace kernel_ingestor_engine::flydsl_sdpa_rdna;
    namespace gfx = kernel_ingestor_engine::flydsl_sdpa_gfx1250;
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    const auto bound = gfx::graphMatches(context, false);
    if(!bound)
    {
        return ForwardPreference::Unchanged;
    }
    const auto binding = flydslSdpaRdnaBinding(*bound);
    if(binding.packed() || binding.padded() || binding.bias != NO_BIAS || binding.sink != NO_SINK
       || binding.dropsOut() || binding.leftBound != UNBOUNDED
       || binding.scaleSource != ScaleSource::BAKED)
    {
        return ForwardPreference::Unchanged;
    }
    const auto& q = requireTensor(context, binding.q);
    const auto& k = requireTensor(context, binding.k);
    const auto& v = requireTensor(context, binding.v);
    const auto& o = requireTensor(context, binding.o);
    const auto p = problemFor(q, k);
    for(const auto* t : {&q, &k, &v, &o})
    {
        const auto width = t->dims()->Get(HEAD_DIM_AXIS);
        const auto heads = t->dims()->Get(HEAD_AXIS);
        const auto rows = t->dims()->Get(SEQ_AXIS);
        const auto pitch = checkedProduct({width, heads});
        const auto span = checkedProduct({width, heads, rows});
        const auto headPitch = checkedProduct({width, rows});
        const auto& strides = *t->strides();
        const bool bshd = pitch && (heads == 1 || strides.Get(HEAD_AXIS) == width)
                          && (rows == 1 || strides.Get(SEQ_AXIS) == *pitch);
        const bool bhsd = p.headDim == 128 && p.seqLenQ >= 1024 && p.seqLenKv >= 1024
                          && binding.rightBound == UNBOUNDED && headPitch
                          && (heads == 1 || strides.Get(HEAD_AXIS) == *headPitch)
                          && (rows == 1 || strides.Get(SEQ_AXIS) == width);
        if(width != p.headDim || !span || strides.Get(HEAD_DIM_AXIS) != 1 || (!bshd && !bhsd)
           || (p.batch > 1 && strides.Get(BATCH_AXIS) != *span))
        {
            return ForwardPreference::Unchanged;
        }
    }
    if(v.dims()->Get(HEAD_AXIS) != p.numKvHeads)
    {
        return ForwardPreference::Unchanged;
    }
    const auto group = p.numHeads / p.numKvHeads;
    const auto masked = binding.rightBound == 0;
    const auto unmasked = binding.rightBound == UNBOUNDED;
    // For these short MHA regions the smaller general grid is faster,
    // including graphs that save Stats. Other Stats graphs keep their order.
    const bool shortSquareD64
        = p.headDim == 64 && p.dataType == fb::DataType::HALF && unmasked && p.seqLenQ == p.seqLenKv
          && ((p.batch == 2 && p.numHeads == 20 && p.seqLenQ >= 224 && p.seqLenQ <= 320)
              || (p.batch == 5 && p.numHeads == 6 && p.seqLenQ == 224));
    const bool shortCausalD59 = p.headDim == 59 && masked && binding.alignBottomRight == 0
                                && p.numHeads == 6 && p.seqLenQ <= p.seqLenKv && p.seqLenKv <= 512
                                && ((p.dataType == fb::DataType::BFLOAT16 && p.batch == 4
                                     && p.seqLenQ >= 128 && p.seqLenQ <= 192)
                                    || (p.dataType == fb::DataType::HALF && p.batch == 5
                                        && p.seqLenQ >= 224 && p.seqLenQ <= 288));
    if(group == 1 && (shortSquareD64 || shortCausalD59))
    {
        return ForwardPreference::General;
    }
    if(binding.stats != NO_STATS)
    {
        return ForwardPreference::Unchanged;
    }
    if((p.headDim == 59 || p.headDim == 64) && p.dataType == fb::DataType::HALF && masked
       && binding.alignBottomRight == 0 && group == 1 && p.seqLenQ <= 128)
    {
        return ForwardPreference::Prefill;
    }
    if(p.headDim == 256 && p.dataType == fb::DataType::BFLOAT16 && masked && p.seqLenQ >= 1024)
    {
        return ForwardPreference::General;
    }
    if(p.headDim == 64)
    {
        if(masked && p.seqLenQ >= 512)
        {
            return ForwardPreference::General;
        }
        if(unmasked && p.dataType == fb::DataType::BFLOAT16 && p.seqLenQ == 1 && group == 1
           && p.batch * p.numKvHeads >= 256 && p.seqLenKv == 2048)
        {
            return ForwardPreference::Prefill;
        }
    }
    if(p.headDim != 128 || (group != 1 && group != 4 && group != 8))
    {
        return ForwardPreference::Unchanged;
    }
    if(unmasked && p.seqLenQ >= 1024 && p.seqLenKv >= 1024)
    {
        return ForwardPreference::Prefill;
    }
    if(unmasked && group == 1 && p.seqLenQ <= 128 && p.seqLenKv <= 256
       && p.batch * p.numHeads >= 256)
    {
        return ForwardPreference::General;
    }
    if(!masked)
    {
        return ForwardPreference::Unchanged;
    }
    if(binding.alignBottomRight == 0 && p.seqLenQ <= 128)
    {
        return ForwardPreference::Prefill;
    }
    if(p.seqLenQ < 256)
    {
        return ForwardPreference::Unchanged;
    }
    // Short top-left prefixes and high-grid, medium MHA favor the smaller
    // general workgroups; the prefill tile wins with enough keys to pipeline.
    if((binding.alignBottomRight == 0 && p.seqLenQ <= 256 && p.seqLenKv >= 4096)
       || (group == 1 && p.seqLenQ == p.seqLenKv
           && ((p.numHeads >= 40 && p.seqLenQ >= 1024 && p.seqLenQ <= 2048)
               || (p.dataType == fb::DataType::HALF && p.seqLenQ <= 512))))
    {
        return ForwardPreference::General;
    }
    return ForwardPreference::Prefill;
}
} // namespace
#endif

void orderApplicableSdpa(const Handle& handle, const Graph& graph, std::vector<int64_t>& ids)
{
    using hipdnn_data_sdk::utilities::engineNameToId;
    namespace ingestor = kernel_ingestor_engine;
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    namespace sdk = hipdnn_plugin_sdk::ingestor;
    const auto split = engineNameToId(SPLIT_KV_ENGINE_NAME);
    const auto grouped = engineNameToId(GROUPED_BACKWARD_ENGINE_NAME);
    const auto fwd = engineNameToId("hipkernel:flydsl_sdpa_gfx1250");
    const auto prefill = engineNameToId("hipkernel:flydsl_sdpa_gfx1250_prefill");
    const auto aot = engineNameToId("hipkernel:aotriton_sdpa_gfx1250");
    const auto flyDecode = engineNameToId("hipkernel:flydsl_sdpa_rdna_decode");
    const auto directTail = engineNameToId("hipkernel:aotriton_sdpa_gfx1250_direct_tail");
    const auto aotBwd = engineNameToId("hipkernel:aotriton_sdpa_bwd_gfx1250");
    const auto aotBwdDecode = engineNameToId("hipkernel:aotriton_sdpa_bwd_gfx1250_decode");
    const auto aotBwdD59 = engineNameToId("hipkernel:aotriton_sdpa_bwd_gfx1250_d59");
    const auto flyBwd = engineNameToId("hipkernel:flydsl_sdpa_bwd_split");
    const auto flyBwdDecode = engineNameToId("hipkernel:flydsl_sdpa_bwd_decode");
    const auto selectiveBwd = engineNameToId("hipkernel:flydsl_sdpa_bwd_selective");
    const auto directBwd = engineNameToId("hipkernel:flydsl_sdpa_bwd_direct");
    const auto available = [&](int64_t id) { return std::find(ids.begin(), ids.end(), id); };
    const auto prefer = [&](int64_t first, int64_t second) {
        const auto a = available(first);
        const auto b = available(second);
        if(a != ids.end() && b != ids.end() && b < a)
        {
            std::rotate(b, a, a + 1);
        }
    };
    // Direct odd-width backward trades speed for zero workspace. Keep the
    // measured packed and hosted routes ahead without changing their order.
    if(const auto direct = available(directBwd); direct != ids.end())
    {
        auto last = direct;
        for(const auto other : {flyBwd, selectiveBwd, grouped, aotBwd, aotBwdD59})
        {
            const auto it = available(other);
            if(it != ids.end() && last < it)
            {
                last = it;
            }
        }
        if(direct != last)
        {
            std::rotate(direct, direct + 1, last + 1);
        }
    }
    if(ids.size() < 2 || graph.nodeCount() != 1
       || (available(split) == ids.end() && available(prefill) == ids.end()
           && available(flyDecode) == ids.end() && available(directTail) == ids.end()
           && (available(fwd) == ids.end() || available(aot) == ids.end())
           && available(grouped) == ids.end() && available(aotBwdDecode) == ids.end()
           && available(aotBwdD59) == ids.end() && available(selectiveBwd) == ids.end()
           && available(flyBwdDecode) == ids.end()
           && (available(aotBwd) == ids.end() || available(flyBwd) == ids.end())))
    {
        return;
    }
    const auto& resolver = ingestor::deviceResolver();
    const auto device = resolver.deviceId(handle);
    const auto& properties = resolver.deviceProperties(device);
    if(hipdnn_plugin_sdk::stripArchFeatures(properties.gcnArchName) != "gfx1250")
    {
        return;
    }
    const sdk::MatchContext context{graph, device, properties};
    const auto& node = graph.getNodeWrapper(0);
    if(node.attributesType() == fb::NodeAttributes::SdpaBackwardAttributes
       && available(flyBwdDecode) != ids.end())
    {
        for(const auto other : {flyBwd, selectiveBwd, grouped, aotBwdDecode, aotBwd, aotBwdD59})
        {
            prefer(flyBwdDecode, other);
        }
        return;
    }
    if(node.attributesType() == fb::NodeAttributes::SdpaBackwardAttributes
       && available(grouped) != ids.end() && shortMhaBackwardWorkspace(context))
    {
        for(const auto other : {aotBwdDecode, aotBwd, flyBwd})
        {
            prefer(grouped, other);
        }
        // If the KV-owned plan cannot fit, try the measured split fallback
        // before hosted backward while retaining hosted coverage.
        prefer(flyBwd, aotBwd);
        return;
    }
    if(node.attributesType() == fb::NodeAttributes::SdpaBackwardAttributes
       && available(grouped) != ids.end()
       && node.attributesAs<fb::SdpaBackwardAttributes>().padding_mask())
    {
        const auto preview = previewBackward(context, 0);
        if(preview && preview->preferredTier == BackwardTier::PaddedSingleVisibleKey)
        {
#if !defined(HIPDNN_ENGINE_AOTRITON_BWD)
            // In the standalone FlyDSL build, keep this zero-workspace native
            // route as a fallback when the split pack is missing or cannot fit.
            prefer(flyBwd, grouped);
#else
            for(const auto other : {aotBwdDecode, aotBwd, flyBwd})
            {
                prefer(grouped, other);
            }
#endif
            return;
        }
    }
    if(node.attributesType() == fb::NodeAttributes::SdpaAttributes)
    {
        for(const auto other : {fwd, prefill, aot})
        {
            prefer(split, other);
        }
#ifdef HIPDNN_ENGINE_FLYDSL
        if(available(fwd) != ids.end() && available(prefill) != ids.end()
           && ingestor::shouldPreferWideTransportGfx1250(context,
                                                         ingestor::discoverDescriptorSets()))
        {
            prefer(fwd, prefill);
            prefer(fwd, aot);
        }
        else if(available(prefill) != ids.end()
                && (ingestor::shouldPreferDenseGfx1250Prefill(context)
                    || ingestor::shouldPreferCarryZeroGfx1250Prefill(
                        context, ingestor::discoverDescriptorSets())))
        {
            prefer(prefill, fwd);
            prefer(prefill, aot);
        }
        else if(available(prefill) != ids.end()
                && ingestor::shouldPreferAlignedGfx1250Prefill(context))
        {
            // Applicability alone may have come from the generic prefill objects.
            static const bool hasAligned = [] {
                for(const auto& set : ingestor::discoverDescriptorSets())
                {
                    if(set.engine.name != "hipkernel:flydsl_sdpa_gfx1250_prefill")
                    {
                        continue;
                    }
                    for(const auto& pack : set.packs)
                    {
                        for(const auto& kernel : pack.kernels)
                        {
                            const auto field = kernel.metadata.find("aligned_causal");
                            if(field != kernel.metadata.end()
                               && std::get_if<int64_t>(&field->second) != nullptr
                               && std::get<int64_t>(field->second) == 1)
                            {
                                return true;
                            }
                        }
                    }
                }
                return false;
            }();
            if(hasAligned)
            {
                prefer(prefill, fwd);
                prefer(prefill, aot);
            }
        }
        else
        {
            switch(preferDenseLowPrecisionForward(context))
            {
            case ForwardPreference::General:
                prefer(fwd, prefill);
                prefer(fwd, aot);
                break;
            case ForwardPreference::Prefill:
                prefer(prefill, fwd);
                prefer(prefill, aot);
                break;
            case ForwardPreference::Unchanged:
            default:
                break;
            }
        }
        for(const auto other : {split, fwd, prefill, aot})
        {
            prefer(flyDecode, other);
        }
#endif
        for(const auto other : {flyDecode, split, fwd, prefill, aot})
        {
            prefer(directTail, other);
        }
    }
#if defined(HIPDNN_ENGINE_FLYDSL) && defined(HIPDNN_ENGINE_AOTRITON_BWD)
    else if(node.attributesType() == fb::NodeAttributes::SdpaBackwardAttributes
            && available(aotBwd) != ids.end() && available(flyBwd) != ids.end()
            && ingestor::shouldPreferQualifiedGfx1250SplitBackward(
                context, ingestor::discoverDescriptorSets()))
    {
        prefer(flyBwd, aotBwd);
    }
#endif
#ifdef HIPDNN_ENGINE_AOTRITON_BWD
    else if(node.attributesType() == fb::NodeAttributes::SdpaBackwardAttributes
            && available(aotBwd) != ids.end() && available(flyBwd) != ids.end()
            && ingestor::shouldPreferDenseAotritonBwd(context))
    {
        prefer(aotBwd, flyBwd);
    }
#endif
    else if(node.attributesType() == fb::NodeAttributes::SdpaBackwardAttributes
            && available(grouped) != ids.end())
    {
        const auto& attrs = node.attributesAs<fb::SdpaBackwardAttributes>();
        const auto* q = ingestor::sdpa_graph::findTensor(context, attrs.q_tensor_uid());
        const auto* k = ingestor::sdpa_graph::findTensor(context, attrs.k_tensor_uid());
        bool measuredFast = false;
        if(q != nullptr && k != nullptr && ingestor::sdpa_graph::isWellFormedOperand(*q)
           && ingestor::sdpa_graph::isWellFormedOperand(*k))
        {
            const auto p = ingestor::sdpa_graph::problemFor(*q, *k);
            constexpr std::array<std::array<int64_t, 4>, 5> legacy{{{32, 512, 32, 2},
                                                                    {128, 512, 16, 4},
                                                                    {256, 256, 8, 2},
                                                                    {32, 1024, 32, 8},
                                                                    {17, 512, 32, 2}}};
            const std::array shape{p.seqLenQ, p.seqLenKv, p.numQueryHeads, p.numKvHeads};
            const bool legacyWin
                = p.headSize == 64
                  && std::find(legacy.begin(), legacy.end(), shape) != legacy.end();
            const bool widerWin = p.headSize == 128
                                  && shape == std::array<int64_t, 4>{257, 513, 8, 8}
                                  && q->strides()->Get(2) == 128 && k->strides()->Get(2) == 128;
            if(p.batch == 1 && (legacyWin || widerWin))
            {
                const auto preview = previewBackward(context, MAX_WORKSPACE);
                measuredFast = preview && preview->preferredTier == BackwardTier::Grouped;
            }
        }
        if(measuredFast)
        {
            prefer(grouped, aotBwd);
            prefer(grouped, flyBwd);
        }
        else
        {
            // Keep coverage-only tiers reachable without letting them hide a faster pack.
            prefer(flyBwd, grouped);
            const bool masked = attrs.causal_mask() || attrs.causal_mask_bottom_right()
                                || attrs.left_bound().value_or(-1) != -1
                                || attrs.right_bound().value_or(-1) != -1;
            if(masked)
            {
                // The hosted contraction can propagate nonfinite values from
                // invisible keys. Do not promote it over a mask-safe route.
                prefer(grouped, aotBwd);
                prefer(flyBwd, grouped);
            }
            else
            {
                prefer(aotBwd, grouped);
                prefer(aotBwd, flyBwd);
            }
        }
    }
    else if(node.attributesType() == fb::NodeAttributes::SdpaBackwardAttributes)
    {
        // Keep the split fallback ahead of hosted AOTriton when both apply.
        // Descriptor discovery order can change as optional packs are added.
        prefer(flyBwd, aotBwd);
    }
    // The selective engine has no generic unsplit row. Below its minimum fit,
    // hosted is faster; leave generic split reachable when hosted cannot run.
    if(available(selectiveBwd) != ids.end())
    {
        prefer(aotBwd, flyBwd);
        prefer(selectiveBwd, flyBwd);
        prefer(selectiveBwd, aotBwd);
    }
    if(node.attributesType() == fb::NodeAttributes::SdpaBackwardAttributes
       && available(aotBwdDecode) != ids.end())
    {
        // The decode catalog admits only measured, packed single-query graphs.
        // Rank it without changing the relative order of the fallback engines.
        for(const auto other : {grouped, aotBwd, flyBwd})
        {
            prefer(aotBwdDecode, other);
        }
    }
    if(node.attributesType() == fb::NodeAttributes::SdpaBackwardAttributes
       && available(aotBwdD59) != ids.end())
    {
        // The four-stage engine advertises only the measured padded D59 rectangle.
        // Leave the incumbent order intact if it cannot fit or its pack is absent.
        for(const auto other : {aotBwdDecode, grouped, flyBwd, aotBwd})
        {
            prefer(aotBwdD59, other);
        }
    }
}

std::unique_ptr<Engine> makeEngine(Direction direction,
                                   const device::IDevicePropertyProvider& properties)
{
    return std::make_unique<AlgorithmEngine>(direction, properties);
}

} // namespace hip_kernel_provider::gfx1250_sdpa_engine
