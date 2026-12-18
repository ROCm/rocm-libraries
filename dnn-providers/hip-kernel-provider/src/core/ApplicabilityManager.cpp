// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "ApplicabilityManager.hpp"

#include <algorithm>
#include <charconv>
#include <exception>
#include <optional>
#include <utility>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#endif

namespace hip_kernel_provider::core
{

namespace
{

/// A non-negative integer spanning the whole of `text`, else nullopt.
std::optional<std::size_t> parseCount(const std::string& text)
{
    std::size_t value = 0;
    const auto* const end = text.data() + text.size();
    const auto [stop, error] = std::from_chars(text.data(), end, value);
    if(text.empty() || error != std::errc{} || stop != end)
    {
        return std::nullopt;
    }
    return value;
}

} // namespace

std::size_t parseMinOffloadVariants(const std::string& raw)
{
    if(raw.empty())
    {
        return DEFAULT_MIN_OFFLOAD_VARIANTS;
    }

    if(const auto value = parseCount(hipdnn_data_sdk::utilities::trim(raw)))
    {
        return *value;
    }

    HIPDNN_PLUGIN_LOG_WARN("ignoring unrecognized value for "
                           << APPLICABILITY_MIN_OFFLOAD_VARIANTS_ENV_NAME << ": '" << raw << "'");
    return DEFAULT_MIN_OFFLOAD_VARIANTS;
}

std::size_t minOffloadVariantsFromEnv()
{
    return parseMinOffloadVariants(
        hipdnn_data_sdk::utilities::getEnv(APPLICABILITY_MIN_OFFLOAD_VARIANTS_ENV_NAME));
}

std::size_t resolveTotalThreads(std::size_t pending, std::size_t cpus) noexcept
{
    return std::max<std::size_t>(1, std::min({pending, cpus, MAX_APPLICABILITY_THREADS}));
}

ApplicabilityManager::ApplicabilityManager([[maybe_unused]] ApplicabilityPool& pool)
#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
    : _pool(pool)
#endif
{
}

void ApplicabilityManager::addEngine(std::unique_ptr<Engine> engine,
                                     std::string_view name,
                                     const hipdnn_data_sdk::utilities::Version& maxGraphSchema)
{
    const auto engineId = engine->id();
    // The first registration stands, as the base class keeps the first engine of an id.
    _maxGraphSchema.emplace(engineId, maxGraphSchema);
    Base::addEngine(std::move(engine), name);

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
    // An insert may rehash, so the order is taken afresh from the base class.
    _entries.clear();
    _stagedCount = 0;
    for(const auto& [id, registered] : engines())
    {
        auto* staged = dynamic_cast<StagedEngine*>(registered.get());
        _entries.push_back({id, registered.get(), staged, gateOf(id)});
        _stagedCount += staged != nullptr ? 1 : 0;
    }
#endif
}

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
void ApplicabilityManager::addEngine(std::unique_ptr<Engine> engine,
                                     std::string_view name,
                                     const hipdnn_data_sdk::utilities::Version& maxGraphSchema,
                                     const OperationGate& gate)
{
    // The first registration stands, its gate included, as the base class keeps the first
    // engine of an id. Recorded before the entries are rebuilt, which read it.
    const auto engineId = engine->id();
    if(_maxGraphSchema.find(engineId) == _maxGraphSchema.end())
    {
        _operationGates.emplace(engineId, gate);
    }
    addEngine(std::move(engine), name, maxGraphSchema);
}

bool ApplicabilityManager::considers(const OperationGate* gate, const OperationMask* graphMask)
{
    return gate == nullptr || graphMask == nullptr
           || hipdnn_plugin_sdk::ingestor::considered(gate->mask, gate->match, *graphMask);
}

const ApplicabilityManager::OperationGate* ApplicabilityManager::gateOf(int64_t engineId) const
{
    const auto found = _operationGates.find(engineId);
    return found == _operationGates.end() ? nullptr : &found->second;
}
#endif

std::size_t ApplicabilityManager::stagedEngineCount() const noexcept
{
    return _stagedCount;
}

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
void applyEngineOrderRules(std::vector<int64_t>& engineIds)
{
    for(const auto& rule : kernel_ingestor_engine::ENGINE_ORDER_RULES)
    {
        const auto preferredId = hipdnn_data_sdk::utilities::engineNameToId(rule.preferred);
        const auto otherId = hipdnn_data_sdk::utilities::engineNameToId(rule.other);
        const auto preferred = std::find(engineIds.begin(), engineIds.end(), preferredId);
        const auto other = std::find(engineIds.begin(), engineIds.end(), otherId);
        if(preferred == engineIds.end() || other == engineIds.end() || preferred < other)
        {
            continue;
        }
        // The preferred engine moves to the other's slot; the other and whatever sat between
        // them shift one place later in the order they had.
        std::rotate(other, preferred, preferred + 1);
    }
}
#endif

hipdnn_data_sdk::utilities::Version ApplicabilityManager::maxGraphSchema(int64_t engineId) const
{
    const auto it = _maxGraphSchema.find(engineId);
    return it == _maxGraphSchema.end() ? providerBaselineGraphSchema() : it->second;
}

bool ApplicabilityManager::understands(int64_t engineId,
                                       const hipdnn_data_sdk::utilities::Version& floor) const
{
    return !(maxGraphSchema(engineId) < floor);
}

bool ApplicabilityManager::admits(int64_t engineId,
                                  const hipdnn_data_sdk::utilities::Version& floor) const
{
    if(understands(engineId, floor))
    {
        return true;
    }
    HIPDNN_PLUGIN_LOG_INFO("engine manager: engine "
                           << hipdnn_data_sdk::utilities::formatEngineIdHex(engineId)
                           << " declined the graph: it understands graph schema "
                           << maxGraphSchema(engineId).str() << " but this graph requires "
                           << floor.str());
    return false;
}

std::vector<int64_t> ApplicabilityManager::getApplicableEngineIds(Handle& handle,
                                                                  const IGraph& opGraph)
{
    auto ids = collectApplicableEngineIds(handle, opGraph);
    // Establish a deterministic baseline order independent of std::unordered_map
    // bucket layout before applying explicit provider preference rules.
    std::sort(ids.begin(), ids.end());
#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
    applyEngineOrderRules(ids);
#endif
    return ids;
}

std::vector<int64_t> ApplicabilityManager::collectApplicableEngineIds(Handle& handle,
                                                                      const IGraph& opGraph)
{
    // The provider's two guards: an engine that has not opted in to the graph's schema, or whose
    // operation gate does not consider the graph, never sees it, on whichever path the call
    // takes. The staged path applies them per engine, so the engines they admit keep their
    // threaded finish.
    const auto floor = graphSchemaFloor(opGraph);
#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
    // Once per call, and only when an engine has a gate: an ungated engine needs no mask.
    std::optional<OperationMask> graphMaskStorage;
    if(!_operationGates.empty())
    {
        graphMaskStorage = hipdnn_plugin_sdk::ingestor::graphOperationMask(opGraph);
    }
    const OperationMask* graphMask = graphMaskStorage ? &*graphMaskStorage : nullptr;

    // Fewer than two staged engines can never have two pending, so they keep the sequential loop.
    if(_stagedCount >= 2)
    {
        return getApplicableEngineIdsStaged(handle, opGraph, floor, graphMask);
    }
    const auto gated = [&](int64_t id) { return !considers(gateOf(id), graphMask); };
#else
    const auto gated = [](int64_t /*id*/) { return false; };
#endif
    // The base class's loop asks every engine, so it serves the call only when neither guard
    // holds one back.
    const bool guarded = std::any_of(engines().begin(), engines().end(), [&](const auto& entry) {
        return gated(entry.first) || !understands(entry.first, floor);
    });
    if(!guarded)
    {
        return Base::getApplicableEngineIds(handle, opGraph);
    }

    // The base class's sequential loop, in its order, over the engines the guards admit: one
    // that throws a std::exception is skipped with a warning and the others are still
    // reported. The operation gate is applied first, and its skip logs nothing.
    std::vector<int64_t> ids;
    for(const auto& [id, engine] : engines())
    {
        if(gated(id) || !admits(id, floor))
        {
            continue;
        }
        bool isApplicable = false;
        try
        {
            isApplicable = engine->isApplicable(handle, opGraph);
        }
        catch(const std::exception& e)
        {
            HIPDNN_PLUGIN_LOG_WARN("applicability manager: engine "
                                   << hipdnn_data_sdk::utilities::formatEngineIdHex(id)
                                   << " threw from its applicability check and is skipped: "
                                   << e.what());
        }
        if(isApplicable)
        {
            ids.push_back(id);
        }
    }
    return ids;
}

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

std::vector<int64_t> ApplicabilityManager::getApplicableEngineIdsStaged(
    Handle& handle,
    const IGraph& opGraph,
    const hipdnn_data_sdk::utilities::Version& floor,
    const OperationMask* graphMask)
{
    struct Slot
    {
        explicit Slot(const Entry& entry)
            : id(entry.id)
            , engine(entry.engine)
            , staged(entry.staged)
            , gate(entry.gate)
        {
        }

        int64_t id;
        Engine* engine;
        StagedEngine* staged;
        const OperationGate* gate;
        char verdict = 0;
        std::exception_ptr error;
        hipdnn_plugin_sdk::ingestor::PendingApplicability pending;
    };

    // Every pending borrows the scope's catalog key, so the scope is declared before the slots
    // that hold them, and every finish, inline or on the pool (tryRun joins before it returns),
    // completes before either is destroyed. The device is resolved, and cached, by
    // beginApplicability on this thread; finishApplicability needs neither it nor the handle.
    hipdnn_plugin_sdk::ingestor::ApplicabilityScope scope;

    std::vector<Slot> slots;
    slots.reserve(_entries.size());
    for(const auto& entry : _entries)
    {
        slots.emplace_back(entry);
    }

    // Caller thread, in order. An engine that throws a std::exception is recorded and the walk
    // goes on, as the sequential loop skips it and moves to the next engine. Any other
    // exception ends the walk where the sequential loop would have let it propagate, so no
    // later engine runs. An engine either guard holds back is not asked; its verdict stays
    // inapplicable and it has nothing pending. The operation gate is applied first, and its
    // skip logs nothing.
    for(std::size_t index = 0; index < slots.size(); ++index)
    {
        auto& slot = slots[index];
        if(!considers(slot.gate, graphMask) || !admits(slot.id, floor))
        {
            continue;
        }
        try
        {
            if(slot.staged != nullptr)
            {
                auto staged = slot.staged->beginApplicability(handle, opGraph, scope);
                slot.verdict = static_cast<char>(staged.verdict);
                slot.pending = std::move(staged.pending);
            }
            else
            {
                slot.verdict = static_cast<char>(slot.engine->isApplicable(handle, opGraph));
            }
        }
        catch(const std::exception&)
        {
            slot.error = std::current_exception();
        }
        catch(...)
        {
            slot.error = std::current_exception();
            slots.erase(slots.begin() + static_cast<std::ptrdiff_t>(index + 1), slots.end());
            break;
        }
    }

    std::vector<std::size_t> pendingSlots;
    std::size_t totalVariants = 0;
    std::size_t largest = 0;
    for(std::size_t index = 0; index < slots.size(); ++index)
    {
        if(slots[index].pending.valid())
        {
            const auto variants = slots[index].pending.predictedVariants();
            if(pendingSlots.empty() || variants > slots[largest].pending.predictedVariants())
            {
                largest = index;
            }
            pendingSlots.push_back(index);
            totalVariants += variants;
        }
    }

    // Any thread. finishApplicability makes no HIP runtime calls, so a pool thread needs no
    // device bound. Never throws, but a slot is the only way an error reaches the caller.
    auto finish = [&slots](std::size_t index) noexcept {
        auto& slot = slots[index];
        try
        {
            slot.verdict
                = static_cast<char>(slot.staged->finishApplicability(std::move(slot.pending)));
        }
        catch(...)
        {
            slot.error = std::current_exception();
        }
    };

    bool finished = false;
    if(pendingSlots.size() >= 2
       && totalVariants - slots[largest].pending.predictedVariants() >= minOffloadVariantsFromEnv())
    {
        // The largest goes first so it runs on the caller.
        std::vector<std::size_t> order;
        order.reserve(pendingSlots.size());
        order.push_back(largest);
        for(const auto index : pendingSlots)
        {
            if(index != largest)
            {
                order.push_back(index);
            }
        }

        const auto workers = resolveTotalThreads(pendingSlots.size(), affinityCpuCount()) - 1;
        if(workers > 0)
        {
            // Workers read the graph's lazily built views alongside this thread, so they are
            // built here first. Engines on this thread build them on demand, as the sequential
            // loop does, so a call that stays here never pays for them up front.
            hipdnn_plugin_sdk::ingestor::prewarmGraph(opGraph);
            finished = _pool.tryRun(order.size(), workers, [&finish, &order](std::size_t task) {
                finish(order[task]);
            });
        }
    }
    if(!finished)
    {
        for(const auto index : pendingSlots)
        {
            finish(index);
        }
    }

    // In the base class's iteration order (`_entries`), so the ids and the first non-std
    // exception match the sequential loop. An engine whose begin or finish threw a
    // std::exception is inapplicable and its siblings are still reported; anything else
    // propagates from the rethrow.
    std::vector<int64_t> applicable;
    for(const auto& slot : slots)
    {
        if(slot.error)
        {
            try
            {
                std::rethrow_exception(slot.error);
            }
            catch(const std::exception& e)
            {
                HIPDNN_PLUGIN_LOG_WARN("applicability manager: engine "
                                       << hipdnn_data_sdk::utilities::formatEngineIdHex(slot.id)
                                       << " threw from its applicability check and is skipped: "
                                       << e.what());
                continue;
            }
        }
        if(slot.verdict != 0)
        {
            applicable.push_back(slot.id);
        }
    }
    return applicable;
}

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR

} // namespace hip_kernel_provider::core
