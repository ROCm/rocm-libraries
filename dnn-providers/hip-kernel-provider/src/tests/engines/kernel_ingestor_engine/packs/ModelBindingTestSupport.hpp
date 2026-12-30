// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>

#include "tests/engines/kernel_ingestor_engine/packs/UnpulledModelsRecord.hpp"

// The build's HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS, set by CMake on every census file
// that includes this header (src/tests/CMakeLists.txt).
#ifndef HKP_REQUIRE_DVC_DESCRIPTORS
#error "add the including file to the HKP_REQUIRE_DVC_DESCRIPTORS list in src/tests/CMakeLists.txt"
#endif

// Where the selector documents are written, set on both test binaries by
// src/tests/CMakeLists.txt.
#ifndef HKP_SELECTOR_DUMP_DIR
#error \
    "define HKP_SELECTOR_DUMP_DIR on the test binary that includes this header (src/tests/CMakeLists.txt)"
#endif

/**
 * @file ModelBindingTestSupport.hpp
 * @brief What the ModelBinding census suites share: the trained models a UED binds, and
 *        whether the packed tree the census reads must hold them.
 *
 * A model whose `model.bin` was never pulled (`dvc pull` not run) is packed without its
 * UHD, with a warning, unless the build sets HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS;
 * hkp_pack then also writes hkp-unpulled-models.record at the packed arch root, naming each
 * UHD it left out. A census accepts a bound model whose UHD the packed tree lacks only in
 * a non-strict build and only when that record names it. Any other absence (a packer that
 * lost the UHD or its model.bin) fails in every build, as does an absence in a strict
 * build. A bound model whose UHD the tree holds must load and its model file must be
 * present (the loader only warns about an absent one), whatever the mode.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{

using ModelMap = std::map<std::string,
                          std::map<std::string, hipdnn_plugin_sdk::ingestor::HeuristicDescriptor>>;

/// The model @p models holds for @p metric under arch key @p archKey, or null.
inline const hipdnn_plugin_sdk::ingestor::HeuristicDescriptor*
    findModel(const ModelMap& models, const std::string& metric, const std::string& archKey)
{
    const auto byArch = models.find(metric);
    if(byArch == models.end())
    {
        return nullptr;
    }
    const auto model = byArch->second.find(archKey);
    return model == byArch->second.end() ? nullptr : &model->second;
}

/// The ids a UED role map binds for arch key @p archKey.
inline std::vector<std::string> boundIds(
    const std::map<std::string, std::vector<hipdnn_plugin_sdk::ingestor::DescriptorId>>& role,
    const std::string& archKey)
{
    std::vector<std::string> ids;
    const auto byArch = role.find(archKey);
    if(byArch != role.end())
    {
        for(const auto& id : byArch->second)
        {
            ids.push_back(hipdnn_flatbuffers_sdk::utilities::formatUuid(id));
        }
    }
    return ids;
}

/// Whether the packed tree this census reads holds a UHD file naming `id`. A model left
/// out of the pack (its `model.bin` never pulled) has no UHD there.
inline bool packedTreeHoldsUhd(const std::string& id)
{
    const std::string root = hipdnn_data_sdk::utilities::getEnv("HIPDNN_DESCRIPTOR_DIR");
    if(root.empty())
    {
        return true; // no explicit root to inspect: treat the model as shipped
    }
    for(const auto& entry : std::filesystem::recursive_directory_iterator(root))
    {
        if(!entry.is_regular_file() || entry.path().string().find(".uhd.json") == std::string::npos)
        {
            continue;
        }
        const std::ifstream file(entry.path());
        std::stringstream text;
        text << file.rdbuf();
        if(text.str().find(id) != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

/// Whether hkp_pack's skip record in the packed tree names `id` as a UHD it left out for
/// an un-pulled model. The packer writes the record only when it skips, so a UHD or model
/// the packer lost for any other reason is in no record.
inline bool packedTreeRecordsUnpulled(const std::string& id)
{
    const std::string root = hipdnn_data_sdk::utilities::getEnv("HIPDNN_DESCRIPTOR_DIR");
    return !root.empty() && unpulledRecordNames(root, id);
}

/// Whether the case must check that the models `ids` name loaded. False only when the
/// packed tree lacks a UHD that the pack's skip record names: a model left out because
/// its `model.bin` was never pulled, which the pack warned about. A UHD absent for any
/// other reason (nothing in the record), or absent in a strict build (where the pack
/// should have failed), is a failure.
inline bool packedTreeObligesLoad(const std::vector<std::string>& ids, const char* role)
{
    for(const auto& id : ids)
    {
        if(packedTreeHoldsUhd(id))
        {
            continue;
        }
        // The macro is a compile-time 0 or 1, so one arm is dead in each build.
        // NOLINTNEXTLINE(misc-redundant-expression)
        if(HKP_REQUIRE_DVC_DESCRIPTORS != 0)
        {
            ADD_FAILURE() << "the " << role << " model " << id
                          << " has no UHD in the packed tree, and "
                             "HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS is ON; the pack "
                             "should have failed";
        }
        else if(!packedTreeRecordsUnpulled(id))
        {
            ADD_FAILURE() << "the " << role << " model " << id
                          << " has no UHD in the packed tree, and " << UNPULLED_RECORD
                          << " does not name it, so its model.bin was not left out as "
                             "un-pulled: the packer lost the UHD or its model";
        }
        else
        {
            std::cout << "[  NOTE    ] the " << role << " model " << id
                      << " has no UHD in the packed tree (its model.bin was not pulled, as "
                      << UNPULLED_RECORD
                      << " records); the pack warned and the engine runs with that role "
                         "off\n";
        }
        return false;
    }
    return true;
}

/// The loader only warns about a UHD whose model file is absent and keeps the model, so
/// "it loaded" does not mean its `model.bin` shipped. A packer that drops the file from the
/// packed tree would otherwise pass: check the file the loaded descriptor names.
inline void
    expectModelArtifactPresent(const hipdnn_plugin_sdk::ingestor::HeuristicDescriptor& model,
                               const char* role)
{
    std::error_code error;
    const auto path = std::filesystem::path(model.baseDir) / model.modelArtifactPath;
    EXPECT_TRUE(std::filesystem::is_regular_file(path, error))
        << "the " << role << " model " << hipdnn_flatbuffers_sdk::utilities::formatUuid(model.id)
        << " loaded, but its model file " << path.string()
        << " is absent from the packed tree: the packer lost it";
}

/// The L2 sort_kernel_catalog ranker @p set's UED binds under @p archKey, checked the way
/// every ModelBinding census checks it: the UED binds one, and when the packed tree obliges
/// it to load (packedTreeObligesLoad), one for @p metric survived the loader's pre-flight,
/// it is one the UED binds, and its model file is present. Null when none loaded (a
/// failure) or none had to.
inline const hipdnn_plugin_sdk::ingestor::HeuristicDescriptor*
    expectBoundRankerLoads(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set,
                           const std::string& metric,
                           const std::string& archKey)
{
    constexpr const char* ROLE = "L2 sort_kernel_catalog";
    const auto ids = boundIds(set.engine.sortKernelCatalog, archKey);
    if(ids.empty())
    {
        ADD_FAILURE() << "the UED binds no " << archKey << " sort_kernel_catalog ranker";
        return nullptr;
    }
    if(!packedTreeObligesLoad(ids, ROLE))
    {
        return nullptr;
    }

    // The loader prunes a ranker it refuses into unavailableHeuristicArches; a pruned one
    // is absent from the map, so presence is the load check.
    const auto* model = findModel(set.heuristicsByMetric, metric, archKey);
    if(model == nullptr)
    {
        ADD_FAILURE() << "no " << metric << " sort_kernel_catalog ranker under " << archKey
                      << " survived the loader's pre-flight; kernels rank by priority";
        return nullptr;
    }
    EXPECT_NE(
        std::find(ids.begin(), ids.end(), hipdnn_flatbuffers_sdk::utilities::formatUuid(model->id)),
        ids.end())
        << "the loaded " << metric << " ranker is not one the UED binds";
    expectModelArtifactPresent(*model, ROLE);
    return model;
}

/// Where this build writes @p set's selector document (HKP_SELECTOR_DUMP_DIR, the directory
/// the ASM SDPA engine's dump is written to): `<engine>.<census arch>.selector.json`, with
/// every character a file name cannot hold replaced. A shard's selector is its own
/// architecture's (its packs are that architecture's), so the census architecture names it.
inline std::filesystem::path selectorDumpPath(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set)
{
    std::string name = set.engine.name;
    std::replace_if(
        name.begin(),
        name.end(),
        [](unsigned char character) {
            return std::isalnum(character) == 0 && character != '_' && character != '-';
        },
        '_');
    const auto arch = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_EXPECTED_ARCH");
    if(!arch.empty())
    {
        name += "." + arch;
    }
    return std::filesystem::path(HKP_SELECTOR_DUMP_DIR) / (name + ".selector.json");
}

/// Writes @p set's selector document (engineSelectorDocument) to selectorDumpPath() and
/// returns where, or why it did not. Written whether or not the revision matches, so the
/// documents of two builds (a branch and its base, say) can be compared.
///
/// The directory is in the build tree that compiled this binary. An installed copy run on a
/// test host has no such tree and writes nothing rather than creating one there. Entries for
/// one engine and architecture can run at once (an entry and its controls under `ctest
/// --parallel`), so each writes a private temporary file and renames it into place: a reader
/// never sees a partial document.
inline std::string writeSelectorDump(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set)
{
    const auto path = selectorDumpPath(set);
    const auto buildTree = path.parent_path().parent_path();
    std::error_code error;
    if(!std::filesystem::is_directory(buildTree, error))
    {
        return "<not written: the build tree " + buildTree.generic_string()
               + " this binary was compiled in is absent>";
    }
    std::filesystem::create_directories(path.parent_path(), error);

    auto temporary = path;
    temporary += ".tmp" + std::to_string(std::random_device{}());
    {
        std::ofstream out(temporary);
        out << hipdnn_plugin_sdk::ingestor::engineSelectorDocument(set).dump(2) << "\n";
        out.close();
        if(!out)
        {
            std::filesystem::remove(temporary, error);
            return "<not written: " + temporary.generic_string() + " could not be written>";
        }
    }
    std::filesystem::rename(temporary, path, error);
    if(error)
    {
        std::filesystem::remove(temporary, error);
        return "<not written: " + path.generic_string() + " could not be replaced>";
    }
    return path.generic_string();
}

namespace detail
{

/// @p dependencies (a `umd` or `kmds` array of {id, revision}) in id order, so a model that
/// recorded them in another order compares equal.
inline nlohmann::json sortedById(nlohmann::json dependencies)
{
    if(dependencies.is_array())
    {
        std::sort(dependencies.begin(), dependencies.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.value("id", "") < rhs.value("id", "");
        });
    }
    return dependencies;
}

/// One line per descriptor dependency (UED, KMD or KMDs, UMDs) that @p model was trained
/// against and this build no longer has, or one line saying none moved.
inline std::string
    describeMovedDescriptors(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set,
                             const hipdnn_plugin_sdk::ingestor::HeuristicDescriptor& model)
{
    const auto current = hipdnn_plugin_sdk::ingestor::enginePredictionProvenance(set);
    const auto& recorded = model.trainedAgainstJson;
    std::string moved;
    for(const char* key : {"ued", "kmd", "kmds", "umd"})
    {
        const auto was = recorded.is_object() && recorded.contains(key)
                             ? sortedById(recorded.at(key))
                             : nlohmann::json();
        const auto now = current.contains(key) ? sortedById(current.at(key)) : nlohmann::json();
        if(was != now)
        {
            moved += std::string("\n    - the ") + key + " it was trained against was "
                     + (was.is_null() ? "<not recorded>" : was.dump()) + "; this build has "
                     + (now.is_null() ? "<none>" : now.dump());
        }
    }
    if(moved.empty())
    {
        return "\n    - the UED, KMD and matcher (UMD) descriptors it was trained against are "
               "unchanged (ids and revisions), so what moved is in the packs, the L2 rankers, "
               "the knobs or the native symbols";
    }
    return moved;
}

/// One line on whether the code objects themselves changed since @p model was measured.
inline std::string
    describeCodeObjectChange(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set,
                             const hipdnn_plugin_sdk::ingestor::HeuristicDescriptor& model)
{
    const auto codegen = hipdnn_plugin_sdk::ingestor::engineCodegenRevision(set);
    if(model.trainedAgainstCodegenRevision.empty())
    {
        return "\n    - the model records no codegen_revision, so whether the code objects "
               "themselves changed cannot be told from it (this build's is "
               + codegen + ")";
    }
    if(model.trainedAgainstCodegenRevision == codegen)
    {
        return "\n    - the code objects are byte-identical to the ones it was measured on "
               "(codegen_revision "
               + codegen
               + "): no kernel was rebuilt, added or replaced, so the change is in kernel "
                 "priorities, metadata, symbols, TOC keys or source files, the L2 rankers, the "
                 "knobs, or the matcher, dispatch and graph-match symbols. If it leaves what "
                 "the model measured unchanged, the model can be restamped";
    }
    return "\n    - the code objects changed too (codegen_revision "
           + model.trainedAgainstCodegenRevision + " when measured, " + codegen
           + " now): a kernel was rebuilt, added or replaced, so restamping is sound only if "
             "no kernel's performance changed";
}

} // namespace detail

/// The failure message for an L1 whose recorded selector revision this build no longer
/// computes: which model, both revisions, what the model's own provenance shows moved, where
/// this build's selector document is, the `uhd_gen restamp` command to try first, and what to
/// do when it refuses.
inline std::string
    describeRevisionMismatch(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set,
                             const hipdnn_plugin_sdk::ingestor::HeuristicDescriptor& model,
                             const std::string& metric,
                             const std::string& archKey,
                             const std::string& computed,
                             const std::string& dump)
{
    std::ostringstream message;
    message
        << "engine '" << set.engine.name << "': its " << archKey << " " << metric
        << " L1 predict_engine model " << hipdnn_flatbuffers_sdk::utilities::formatUuid(model.id)
        << " (" << model.baseDir.string()
        << ") records another selector revision than this build computes, so GenericEngine "
           "refuses it at runtime (PredictionStatus::UNAVAILABLE), logs one line and ranks the "
           "engine as if no model shipped.\n"
        << "  recorded trained_against.selector_revision: " << model.trainedAgainstSelectorRevision
        << "\n  this build computes:                         " << computed
        << "\n  What the model's provenance shows:" << detail::describeMovedDescriptors(set, model)
        << detail::describeCodeObjectChange(set, model)
        << "\n  This build's selector document, every input of the revision by name: " << dump
        << "\n    Run this census on the commit the model was trained at (or on this branch's "
           "base) for the other document; the two show exactly which inputs moved.\n"
        << "  Fix it in this change. First ask the restamp tool, which rewrites the recorded "
           "revision only when a rule proves the change leaves what the model measured valid "
           "(a pinned code object moved to another TOC key, a dispatch entry renamed), and "
           "otherwise explains each change and what to do instead. From projects/hipdnn/tools:\n"
           "      python -m uhd_gen restamp <the model's heuristic.uhd.json in the source tree "
           "(its path above, after arch_content/hip-kernel-provider/<arch>/, under "
           "src/engines/kernel_ingestor_engine/descriptors/)> --selector-before <the base's "
           "document> --selector-after "
        << dump
        << " --write\n"
           "  If it refuses, in this order:\n"
           "    - Retrain: the kernels or rankers may now perform differently from what the "
           "model measured. Measure the engine at this revision and generate a new L1 with the "
           "UHD pipeline, then install it with `uhd_gen promote` (procedure: "
           "projects/hipdnn/tools/ai/skills/hipdnn-uhd). A retrained L2 moves this revision "
           "too, so retrain the L1 after the L2s.\n"
           "    - Teach the tool a rule (projects/hipdnn/tools/uhd_gen/restamp.py), when the two "
           "documents alone prove the change harmless.\n"
           "    - Stop hashing the input (engineSelectorDocument() in the plugin SDK's "
           "MakeEngine.hpp), when it never affects which kernel runs, how it is launched or "
           "how fast; every UED engine's revision then moves once.\n"
           "    - Force, when you judge the refused change harmless for the model and will own "
           "it in review: run the same command with --force --reason \"<why the measurements "
           "still hold>\" --write. It records proof \"forced\", the reason and what was not "
           "proven in trained_against.x-restamps, and still refuses a model the loader would "
           "reject; then only retraining is left. Say in the PR why the measurements still "
           "hold, and attach this build's selector document and the base's.";
    return message.str();
}

/// What expectBoundPredictorMatchesThisBuild did with the L1 a UED binds under one key.
enum class PredictorCheck
{
    /// The UED binds no L1 there (and none loaded).
    NONE_BOUND,
    /// One is bound but its revision was not compared, and the case said why: a failure (no
    /// model survived the loader) or a NOTE (its model or a bound L2 was not pulled).
    REPORTED,
    /// A loaded model's revision was compared with this build's (a mismatch has failed).
    COMPARED,
};

/// The L1 predict_engine model @p set's UED binds under @p archKey, checked the way every
/// ModelBinding census checks it: with none bound, none loaded; with one bound and the packed
/// tree obliging it to load (packedTreeObligesLoad), one for @p metric survived the loader's
/// pre-flight, its model file is present, and it records the selector revision this build
/// computes. The engine selector's revision digests every launch's code identity and the L2
/// rankers, so a kernel or catalog change or a retrained L2 makes GenericEngine refuse the L1
/// (PredictionStatus::UNAVAILABLE) with nothing but a log line; this fails the build instead,
/// naming what moved and how to fix it (describeRevisionMismatch). It also writes the
/// selector document (writeSelectorDump) for every revision it compares.
/// A compiler that only rebuilt the code objects moves the codegen revision, which the engine
/// warns about and still binds; this prints a note so the team can decide when to retrain.
///
/// Returns what it did (PredictorCheck), so a census can hold every trained binding to having
/// been compared or reported.
inline PredictorCheck
    expectBoundPredictorMatchesThisBuild(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set,
                                         const std::string& metric,
                                         const std::string& archKey)
{
    constexpr const char* ROLE = "L1 predict_engine";
    const auto ids = boundIds(set.engine.predictEngine, archKey);
    if(ids.empty())
    {
        // No L1 ships. The check stays live: the day a UED binds one, the branches below
        // hold it to the revision this build computes.
        EXPECT_EQ(findModel(set.enginePredictionsByMetric, metric, archKey), nullptr)
            << "the UED binds no " << archKey << " predict_engine model, yet one loaded";
        return PredictorCheck::NONE_BOUND;
    }
    if(!packedTreeObligesLoad(ids, ROLE))
    {
        return PredictorCheck::REPORTED;
    }

    const auto* model = findModel(set.enginePredictionsByMetric, metric, archKey);
    if(model == nullptr)
    {
        ADD_FAILURE() << "no " << metric << " predict_engine model under " << archKey
                      << " survived the loader's pre-flight; the engine reports no prediction";
        return PredictorCheck::REPORTED;
    }
    expectModelArtifactPresent(*model, ROLE);

    // The revision digests the L2 too. With a bound L2 left out of the pack as un-pulled
    // (the L2 case reports that), the runtime refuses the L1 for that reason, not because the
    // L1 is stale, so the comparison below would blame the wrong model.
    for(const auto& ranker : boundIds(set.engine.sortKernelCatalog, archKey))
    {
        // The macro is a compile-time 0 or 1, so one arm is dead in each build.
        // NOLINTNEXTLINE(misc-redundant-expression)
        if(HKP_REQUIRE_DVC_DESCRIPTORS == 0 && !packedTreeHoldsUhd(ranker)
           && packedTreeRecordsUnpulled(ranker))
        {
            std::cout << "[  NOTE    ] the L2 sort_kernel_catalog model " << ranker
                      << " was not pulled, so this build's selector revision cannot match the "
                         "L1's and the engine runs with the L1 off too\n";
            return PredictorCheck::REPORTED;
        }
    }

    // The same call makeEngine() makes, on the same loaded set.
    const auto revision = hipdnn_plugin_sdk::ingestor::engineSelectorRevision(set);
    const auto dump = writeSelectorDump(set);
    if(model->trainedAgainstSelectorRevision != revision)
    {
        ADD_FAILURE() << describeRevisionMismatch(set, *model, metric, archKey, revision, dump);
        return PredictorCheck::COMPARED;
    }

    const auto codegenRevision = hipdnn_plugin_sdk::ingestor::engineCodegenRevision(set);
    if(!model->trainedAgainstCodegenRevision.empty()
       && model->trainedAgainstCodegenRevision != codegenRevision)
    {
        std::cout << "[  NOTE    ] the L1 predict_engine model was measured on other code objects "
                     "(codegen revision "
                  << model->trainedAgainstCodegenRevision << ", this build " << codegenRevision
                  << "); the engine still binds it and warns. Retrain it when the compiler "
                     "change matters.\n";
    }
    return PredictorCheck::COMPARED;
}

/// Every code object in @p set's packs carries the packager's compiler-independent identity,
/// for an engine whose kernels are all compiled from rocKE IR at pack time. Without one the
/// selector revision falls back to the code object's bytes, and the next compiler bump refuses
/// the L1.
inline void expectEveryPackedKernelIdentified(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set)
{
    const auto expectIdentified
        = [](const hipdnn_plugin_sdk::ingestor::KernelDescriptorPack& pack) {
              for(const auto& kernel : pack.kernels)
              {
                  if(kernel.sources.empty())
                  {
                      EXPECT_FALSE(kernel.source.identity.empty())
                          << "kernel " << kernel.name << " carries no code identity";
                  }
                  for(const auto& [launch, source] : kernel.sources)
                  {
                      EXPECT_FALSE(source.identity.empty())
                          << "kernel " << kernel.name << " launch " << launch
                          << " carries no code identity";
                  }
              }
          };
    auto packCount = set.packs.size();
    for(const auto& pack : set.packs)
    {
        expectIdentified(pack);
    }
    for(const auto& slot : set.slots)
    {
        packCount += slot.packs.size();
        for(const auto& pack : slot.packs)
        {
            expectIdentified(pack);
        }
    }
    EXPECT_NE(packCount, 0u) << "the engine loaded no packs";
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
