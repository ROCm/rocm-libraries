// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_corpus_gen/DeclaredOracle.hpp>
#include <hipdnn_corpus_gen/EngineSelection.hpp>
#include <hipdnn_corpus_gen/GraphBuilderRegistry.hpp>
#include <hipdnn_corpus_gen/GraphSize.hpp>
#include <hipdnn_corpus_gen/OperationDirectory.hpp>
#include <hipdnn_corpus_gen/ProblemSpace.hpp>

#include <hipdnn_frontend.hpp>

#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <vector>

/// @file MetadataCorpus.hpp
/// @brief Generating an engine's problems from declarations alone (RFC 0019.13 §4, §5).
namespace hipdnn_corpus_gen
{

/// One operation's corpus, and what it cost to find.
struct MetadataOperationCorpus
{
    std::string operation;
    std::string metadataPath;
    ProblemCorpus corpus;

    /// Graphs that could not be built at all: a metadata bug, counted apart from engine refusals.
    int64_t buildFailures = 0;

    /// First build failure seen.
    std::string firstBuildError;
};

namespace detail
{
/// Exposes the protected finalized backend descriptor, which the engine descriptor binds to.
class OracleGraph : public hipdnn_frontend::graph::Graph
{
public:
    using Graph::get_raw_graph_descriptor;
};
} // namespace detail

/// Where an engine query's time goes.
struct OracleTiming
{
    int64_t queries = 0;
    double buildSeconds = 0.0; ///< declaration -> graph bytes
    double loadSeconds = 0.0; ///< frontend deserialize + build_operation_graph
    double askSeconds = 0.0; ///< engine descriptor finalize (the engine's applicability check)

    /// Adds @p other's queries and times: the one place the fields are summed, so a new field
    /// is merged by adding it here.
    OracleTiming& operator+=(const OracleTiming& other)
    {
        queries += other.queries;
        buildSeconds += other.buildSeconds;
        loadSeconds += other.loadSeconds;
        askSeconds += other.askSeconds;
        return *this;
    }
};

/// @brief An oracle that asks each of @p engineIds, in order, about the graph @p metadata
/// builds for a point, and admits the point only if every one serves it.
///
/// The graph is built, deserialized and finalized once per point and every engine is asked on
/// it, stopping at the first refusal (@ref everyEngineServes). @p handle must be live; for the
/// no-engine case use @ref makeCorpusOracle with `nullptr`. The declared checks (builds, fits
/// @p maxBytes) reuse @ref buildAdmissible so this oracle and @ref makeDeclaredOracle cannot
/// disagree.
/// OracleTiming::queries counts engines asked, so a point two engines both serve counts two.
inline ProblemOracle makeMetadataOracle(hipdnnHandle_t handle,
                                        std::vector<int64_t> engineIds,
                                        const OperationMetadata& metadata,
                                        int64_t* buildFailures = nullptr,
                                        std::string* firstBuildError = nullptr,
                                        int64_t maxBytes = 0,
                                        OracleTiming* timing = nullptr)
{
    const BuildTally tally{buildFailures, firstBuildError};
    return [handle, engineIds = std::move(engineIds), &metadata, tally, maxBytes, timing](
               const ProblemPoint& point) -> bool {
        using Clock = std::chrono::steady_clock;
        auto mark = Clock::now();
        const auto lap = [&mark](double OracleTiming::*stage, OracleTiming* into) {
            const auto now = Clock::now();
            if(into != nullptr)
            {
                into->*stage += std::chrono::duration<double>(now - mark).count();
            }
            mark = now;
        };
        if(timing != nullptr)
        {
            ++timing->queries;
        }
        const auto built = buildAdmissible(metadata, point, maxBytes, tally);
        lap(&OracleTiming::buildSeconds, timing);
        if(!built.has_value())
        {
            return false;
        }

        try
        {
            detail::OracleGraph graph;
            const auto load = [&]() {
                const auto restored = graph.deserialize(handle, *built);
                if(!restored.is_good())
                {
                    // Counted as a build failure, not an engine refusal: an unreadable graph
                    // is broken for every point.
                    tally.note("deserialize: " + restored.get_message());
                    return false;
                }

                const auto finalized = graph.build_operation_graph(handle);
                lap(&OracleTiming::loadSeconds, timing);
                if(!finalized.is_good())
                {
                    tally.note("build_operation_graph: " + finalized.get_message());
                    return false;
                }
                return true;
            };

            // Whether an engine serves the graph is the engine descriptor's own question: it
            // finalizes only for an engine the plugins report applicable. Ranking the graph
            // would add what a corpus does not need -- running every heuristic policy per
            // query, and a device query that fails where no device is visible.
            const auto ask = [&](size_t index) {
                if(index > 0 && timing != nullptr)
                {
                    ++timing->queries;
                }
                hipdnn_frontend::detail::ScopedHipdnnBackendDescriptor engine;
                const auto asked = hipdnn_frontend::detail::createEngineDescriptorForGraph(
                    engine, graph.get_raw_graph_descriptor(), engineIds[index]);
                lap(&OracleTiming::askSeconds, timing);
                return asked.is_good();
            };
            return everyEngineServes(engineIds.size(), load, ask);
        }
        catch(const std::exception& error)
        {
            // A builder or frontend exception is a failure to build, not the engine declining.
            tally.note(std::string("exception: ") + error.what());
            return false;
        }
        catch(...)
        {
            tally.note("exception: unknown");
            return false;
        }
    };
}

/// @brief The oracle for a run, which may or may not have named an engine.
///
/// A null @p handle means no engine: the corpus is then every point the declaration can
/// express, produced without a device.
inline ProblemOracle makeCorpusOracle(hipdnnHandle_t handle,
                                      std::vector<int64_t> engineIds,
                                      const OperationMetadata& metadata,
                                      int64_t* buildFailures = nullptr,
                                      std::string* firstBuildError = nullptr,
                                      int64_t maxBytes = 0,
                                      OracleTiming* timing = nullptr)
{
    if(handle == nullptr)
    {
        return makeDeclaredOracle(metadata, buildFailures, firstBuildError, maxBytes);
    }
    return makeMetadataOracle(
        handle, std::move(engineIds), metadata, buildFailures, firstBuildError, maxBytes, timing);
}

/// Pre-oracle filter, given the operation name and the point. A refused point costs no oracle
/// call and does not count toward a combination's target.
using CorpusFilter = std::function<bool(const std::string&, const ProblemPoint&)>;

} // namespace hipdnn_corpus_gen
