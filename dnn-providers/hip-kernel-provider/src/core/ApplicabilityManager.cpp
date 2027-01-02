// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "ApplicabilityManager.hpp"

#include <algorithm>
#include <charconv>
#include <exception>
#include <iterator>
#include <optional>
#include <utility>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_details_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_plugin_sdk/BehaviorNote.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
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

bool graphWritesDropoutDump(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph)
{
    for(uint32_t index = 0; index < opGraph.nodeCount(); ++index)
    {
        const auto* sdpa = opGraph.getNode(index).attributes_as_SdpaAttributes();
        if(sdpa != nullptr && sdpa->rng_dump_tensor_uid().has_value())
        {
            return true;
        }
    }
    return false;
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
        _entries.push_back({id, registered.get(), staged});
        _stagedCount += staged != nullptr ? 1 : 0;
    }
#endif
}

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

void ApplicabilityManager::getEngineDetails(Handle& handle,
                                            const IGraph& opGraph,
                                            int64_t engineId,
                                            hipdnnPluginConstData_t& engineDetailsOut)
{
    Base::getEngineDetails(handle, opGraph, engineId, engineDetailsOut);
    if(!graphWritesDropoutDump(opGraph))
    {
        return;
    }

    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::Verifier verifier(static_cast<const uint8_t*>(engineDetailsOut.ptr),
                                   engineDetailsOut.size);
    if(engineDetailsOut.ptr == nullptr || !verifier.VerifyBuffer<data_objects::EngineDetails>())
    {
        if(engineDetailsOut.ptr != nullptr)
        {
            handle.removeEngineDetailsDetachedBuffer(engineDetailsOut.ptr);
        }
        engineDetailsOut = {nullptr, 0};
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "engine " + hipdnn_data_sdk::utilities::formatEngineIdHex(engineId)
                + " wrote engine details that do not verify");
    }
    const auto* details = flatbuffers::GetRoot<data_objects::EngineDetails>(engineDetailsOut.ptr);
    constexpr auto SERIALIZATION_NOTE
        = static_cast<int32_t>(HIPDNN_BEHAVIOR_NOTE_SUPPORTS_EXECUTION_PLAN_SERIALIZATION);
    const auto* notes = details->behavior_notes();
    if(notes == nullptr
       || std::find(notes->begin(), notes->end(), SERIALIZATION_NOTE) == notes->end())
    {
        return;
    }
    std::vector<int32_t> kept;
    std::copy_if(notes->begin(), notes->end(), std::back_inserter(kept), [](int32_t note) {
        return note != SERIALIZATION_NOTE;
    });

    // Rebuilt field by field rather than through the object API, whose Pack drops an empty
    // vector: an empty numerical_notes is the engine's claim of none, an absent one unknown.
    flatbuffers::FlatBufferBuilder builder;
    flatbuffers::Offset<flatbuffers::Vector<flatbuffers::Offset<data_objects::Knob>>> knobs;
    if(const auto* source = details->knobs())
    {
        std::vector<flatbuffers::Offset<data_objects::Knob>> offsets;
        for(const auto* knob : *source)
        {
            const std::unique_ptr<data_objects::KnobT> unpacked(knob->UnPack());
            offsets.push_back(data_objects::Knob::Pack(builder, unpacked.get()));
        }
        knobs = builder.CreateVector(offsets);
    }
    flatbuffers::Offset<data_objects::EngineCandidatePage> candidatePage;
    if(const auto* page = details->candidate_page())
    {
        const std::unique_ptr<data_objects::EngineCandidatePageT> unpacked(page->UnPack());
        candidatePage = data_objects::EngineCandidatePage::Pack(builder, unpacked.get());
    }
    flatbuffers::Offset<flatbuffers::Vector<int32_t>> numericalNotes;
    if(const auto* source = details->numerical_notes())
    {
        numericalNotes = builder.CreateVector(source->data(), source->size());
    }
    const auto name = details->name() != nullptr ? builder.CreateString(details->name())
                                                 : flatbuffers::Offset<flatbuffers::String>();
    builder.Finish(data_objects::CreateEngineDetails(builder,
                                                     details->engine_id(),
                                                     knobs,
                                                     builder.CreateVector(kept),
                                                     name,
                                                     candidatePage,
                                                     numericalNotes));
    auto buffer = std::make_unique<flatbuffers::DetachedBuffer>(builder.Release());
    // The handle owns both buffers by address; the base's copy is no longer handed out.
    handle.removeEngineDetailsDetachedBuffer(engineDetailsOut.ptr);
    engineDetailsOut.ptr = buffer->data();
    engineDetailsOut.size = buffer->size();
    handle.storeEngineDetailsDetachedBuffer(engineDetailsOut.ptr, std::move(buffer));
}

std::vector<int64_t> ApplicabilityManager::collectApplicableEngineIds(Handle& handle,
                                                                      const IGraph& opGraph)
{
    // The provider's schema guard: an engine that has not opted in to the graph's schema never
    // sees it, on whichever path the call takes. The staged path applies it per engine, so the
    // engines it admits keep their threaded finish.
    const auto floor = graphSchemaFloor(opGraph);
#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
    // Fewer than two staged engines can never have two pending, so they keep the sequential loop.
    if(_stagedCount >= 2)
    {
        return getApplicableEngineIdsStaged(handle, opGraph, floor);
    }
#endif
    const bool guarded = std::any_of(engines().begin(), engines().end(), [&](const auto& entry) {
        return !understands(entry.first, floor);
    });
    if(!guarded)
    {
        return Base::getApplicableEngineIds(handle, opGraph);
    }

    // The base class's sequential loop, in its order, over the engines the guard admits: one
    // that throws a std::exception is skipped with a warning and the others are still
    // reported.
    std::vector<int64_t> ids;
    for(const auto& [id, engine] : engines())
    {
        if(!admits(id, floor))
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
    Handle& handle, const IGraph& opGraph, const hipdnn_data_sdk::utilities::Version& floor)
{
    struct Slot
    {
        explicit Slot(const Entry& entry)
            : id(entry.id)
            , engine(entry.engine)
            , staged(entry.staged)
        {
        }

        int64_t id;
        Engine* engine;
        StagedEngine* staged;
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
    // later engine runs. An engine the schema guard holds back is not asked; its verdict stays
    // inapplicable and it has nothing pending.
    for(std::size_t index = 0; index < slots.size(); ++index)
    {
        auto& slot = slots[index];
        if(!admits(slot.id, floor))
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
