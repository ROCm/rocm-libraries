// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <iostream>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>

#include "tests/engines/kernel_ingestor_engine/packs/ModelBindingTestSupport.hpp"

/**
 * @file EnginePredictorCensus.hpp
 * @brief The engine-prediction (L1) census of one architecture's shard, given what the source
 *        root binds and what the product pack ships: TestShippedEnginePredictors runs it on
 *        the staged shard with the tables configure generates
 *        (ShippedEnginePredictorSources.hpp), and TestEnginePredictorCensus on sets built in
 *        memory.
 *
 * The tables are any ranges of records with these members:
 *   - bindings: `engine`, `archKey` and `trained`, one per (engine, architecture key) the
 *     source root's UEDs bind an L1 under; `trained` is false when every bound model is a
 *     native estimate (compiled code, which records no selector revision).
 *   - shipped: `arch` and `engine`, one per engine a product shard of an architecture ships,
 *     as the packer answered at configure for every architecture the product root names (not
 *     the build's GPU_TARGETS, so the table is the same in every build of the binary);
 *     `shippedKnown` is false when it could not be asked.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{

/// The metrics of the L1 models that loaded under @p archKey, or `tflops` when none did, so
/// a bound model that failed to load is still reported (as not having survived the loader).
inline std::set<std::string>
    loadedPredictorMetrics(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set,
                           const std::string& archKey)
{
    std::set<std::string> metrics;
    for(const auto& [metric, byArch] : set.enginePredictionsByMetric)
    {
        if(byArch.count(archKey) != 0)
        {
            metrics.insert(metric);
        }
    }
    if(metrics.empty())
    {
        metrics.insert("tflops");
    }
    return metrics;
}

/// Whether @p bindings records only native estimates under @p archKey of @p engine.
template <typename Bindings>
bool bindsOnlyNativeEstimates(const Bindings& bindings,
                              std::string_view engine,
                              std::string_view archKey)
{
    for(const auto& binding : bindings)
    {
        if(binding.engine == engine && binding.archKey == archKey)
        {
            return !binding.trained;
        }
    }
    return false;
}

/// A key whose bindings the table marks native: no model loaded under it may record a
/// selector revision, since a native estimate records none. One that does is a trained L1 the
/// table misclassified, which the census would otherwise skip unchecked.
inline void
    expectNoLoadedModelRecordsARevision(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set,
                                        const std::string& archKey)
{
    for(const auto& [metric, byArch] : set.enginePredictionsByMetric)
    {
        const auto model = byArch.find(archKey);
        if(model == byArch.end())
        {
            continue;
        }
        EXPECT_TRUE(model->second.trainedAgainstSelectorRevision.empty())
            << "engine '" << set.engine.name << "': the configure-time binding table marks its "
            << archKey << " predict_engine binding native, so the census skips it, but the "
            << metric << " model "
            << hipdnn_flatbuffers_sdk::utilities::formatUuid(model->second.id)
            << " loaded under that key records selector revision "
            << model->second.trainedAgainstSelectorRevision
            << ": a trained L1 the table misclassified";
    }
}

/// Whether @p shipped records @p engine as shipped for @p arch.
template <typename Shipped>
bool packShipsEngine(const Shipped& shipped, std::string_view arch, std::string_view engine)
{
    for(const auto& entry : shipped)
    {
        if(entry.arch == arch && entry.engine == engine)
        {
            return true;
        }
    }
    return false;
}

/// The census of @p arch's shard (@p sets): every trained L1 a set binds under @p arch or
/// `default` loads and records the selector revision this build computes
/// (expectBoundPredictorMatchesThisBuild). A shard carries its UED's models for every
/// architecture, but each architecture's selector is its own shard's (its packs are that
/// architecture's), so a model is held to this shard's revision only under those two keys.
///
/// Every trained binding the source root records for those keys must be accounted for:
///   - its engine is in the shard: the binding was compared or reported. A packed UED that
///     binds none there, while the source root binds a trained one, fails.
///   - its engine is not in the shard but the product pack ships it for @p arch: fails. A
///     packaging change that drops an engine would otherwise pass with only a NOTE, which a
///     CI log run without `-V` does not show.
///   - its engine is neither (a family this build does not enable, rocKE when it is off, or a
///     product root that does not ship it): a NOTE names it as not checked.
/// An engine whose UED dropped its L1 binding (a model removed, to be retrained) has no row,
/// so it is held to nothing.
///
/// Returns how many models' revisions were compared.
template <typename Bindings, typename Shipped>
std::size_t expectEveryShippedEnginePredictorMatchesThisBuild(
    const std::vector<hipdnn_plugin_sdk::ingestor::DescriptorSet>& sets,
    const std::string& arch,
    const Bindings& bindings,
    const Shipped& shipped,
    bool shippedKnown)
{
    std::set<std::string> packed;
    std::set<std::pair<std::string, std::string>> accounted;
    std::size_t compared = 0;
    for(const auto& set : sets)
    {
        packed.insert(set.engine.name);
        for(const std::string& archKey : {arch, std::string("default")})
        {
            if(bindsOnlyNativeEstimates(bindings, set.engine.name, archKey))
            {
                expectNoLoadedModelRecordsARevision(set, archKey);
                continue;
            }
            SCOPED_TRACE("engine '" + set.engine.name + "', predict_engine under " + archKey);
            for(const auto& metric : loadedPredictorMetrics(set, archKey))
            {
                const auto check = expectBoundPredictorMatchesThisBuild(set, metric, archKey);
                if(check == PredictorCheck::COMPARED)
                {
                    ++compared;
                }
                if(check != PredictorCheck::NONE_BOUND)
                {
                    accounted.emplace(set.engine.name, archKey);
                }
            }
        }
    }

    for(const auto& binding : bindings)
    {
        if(!binding.trained || (binding.archKey != arch && binding.archKey != "default"))
        {
            continue;
        }
        const std::string engine(binding.engine);
        const std::string archKey(binding.archKey);
        if(packed.count(engine) != 0)
        {
            EXPECT_EQ(accounted.count({engine, archKey}), 1u)
                << "engine '" << engine << "': the source root binds a trained L1 under " << archKey
                << ", but the UED packed in the " << arch
                << " shard binds none there, so nothing was compared";
        }
        else if(shippedKnown && packShipsEngine(shipped, arch, engine))
        {
            ADD_FAILURE() << "engine '" << engine << "': the product pack ships it for " << arch
                          << " and the source root binds a trained L1 for it under " << archKey
                          << ", but the " << arch
                          << " shard holds no descriptor set for it, so the L1 is not checked "
                             "and the engine runs without it";
        }
        else
        {
            std::cout << "[  NOTE    ] engine '" << engine << "' binds a trained L1 model under "
                      << archKey << " in the source root but this build does not pack it for "
                      << arch << ", so this census does not check it\n";
        }
    }
    return compared;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
