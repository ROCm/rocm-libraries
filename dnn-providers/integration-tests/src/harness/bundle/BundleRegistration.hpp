// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "harness/BundleMetadata.hpp"
#include "harness/TestConfig.hpp"
#include "harness/bundle/BundleDiscovery.hpp"
#include "harness/bundle/CandidateListing.hpp"
#include "harness/bundle/GTestFilter.hpp"
#include "harness/bundle/HarnessDependencies.hpp"
#include "harness/bundle/IntegrationBundleVerificationHarness.hpp"
#include "harness/bundle/LoadedEngineTable.hpp"
#include "harness/bundle/SupportClaimReport.hpp"
#include "harness/bundle/SupportClaims.hpp"

namespace hipdnn_integration_tests::bundle
{

namespace detail
{

// Where this bundle's support claim lives. Delegates to the SupportClaims
// factories rather than re-deriving the paths, so the writer, the enforcer and
// the round-trip tests all name a bundle's sidecar by one rule -- a second
// derivation here could drift from that rule and have the writer overwrite a
// file the enforcer never reads.
inline SupportClaimLocator claimLocatorFor(const DiscoveredBundle& disc)
{
    if(disc.isTemplateSweepCase())
    {
        return sweepCaseClaimLocator(disc.jsonPath, disc.sweep->caseId);
    }
    return singleGraphClaimLocator(disc.jsonPath);
}

// A discovered bundle paired with its eagerly-loaded contents. The bundle is
// loaded once at registration time (not per test run) and shared into the test
// factory via shared_ptr so the factory lambda stays copyable.
struct LoadedBundle
{
    std::filesystem::path jsonPath;
    std::string suiteName;
    std::string testName;
    std::shared_ptr<IntegrationTestBundle> bundle;
    SupportClaimLocator claimLocator;

    /// "Suite.Test": the name GTest filters on.
    std::string fullName() const
    {
        return suiteName + "." + testName;
    }
};

// How a synthetic test ends. FAIL stands in for a bundle that failed to load, or
// for golden data nothing validated; SKIP for a declared coverage gap.
enum class SyntheticOutcome
{
    FAIL,
    SKIP,
};

// A GTest test body that immediately fails or skips with a stored diagnostic
// message. Registered in place of a real test, so the outcome surfaces as a test
// result attributed to that bundle's suite/test name instead of only a log line
// that nothing in CI asserts on.
//
// It also owes the outcome report its `started` and `finished` records: a bundle that
// failed to load is a case that was written and never ran, and a report that skipped it
// would read as a case that was never there. Always UNEXERCISED -- nothing about the
// engine was learned.
//
// TestBody() is public (rather than the usual protected/private override) so
// tests can invoke it directly to verify what it records; GTest's own dispatch
// through Test::Run() works the same regardless of access, since that call
// happens from within the base class.
class SyntheticBundleTest : public ::testing::Test
{
public:
    SyntheticBundleTest(SyntheticOutcome outcome,
                        std::string message,
                        CaseIdentity identity = {},
                        std::shared_ptr<IVerificationReporter> reporter
                        = std::make_shared<GlobalVerificationReporter>())
        : _outcome(outcome)
        , _message(std::move(message))
        , _identity(std::move(identity))
        , _reporter(std::move(reporter))
    {
    }

    void TestBody() override
    {
        _reporter->recordCaseStarted(_identity);
        _reporter->recordCaseOutcome(
            makeUnexercisedRecord(_identity, OutcomeStage::SETUP, _message));

        if(_outcome == SyntheticOutcome::SKIP)
        {
            GTEST_SKIP() << _message;
        }
        ADD_FAILURE() << _message;
    }

private:
    SyntheticOutcome _outcome;
    std::string _message;
    CaseIdentity _identity;
    std::shared_ptr<IVerificationReporter> _reporter;
};

// Who a synthetic test's records are about. Known at registration, when the suite and
// test name are, so the test body needs no GTest state to say it. `bundle` is the path
// the load diagnostic names, empty when there is none.
inline CaseIdentity syntheticIdentity(const std::string& suiteName,
                                      const std::string& testName,
                                      const std::string& bundle)
{
    CaseIdentity identity;
    identity.test = suiteName + "." + testName;
    identity.bundle = bundle;
    if(TestConfig::isInitialized())
    {
        const auto& config = TestConfig::get();
        if(config.hasEngineName())
        {
            identity.engine = config.getEngineName();
        }
        identity.arch = config.getCurrentArch();
        identity.platform = config.getCurrentPlatform();
    }
    return identity;
}

// Registers a synthetic test under a bundle's suite/test name. Registration of
// other, unrelated bundles is unaffected: this only replaces what would otherwise
// be a silently-dropped test.
inline void registerSyntheticBundleTest(const std::string& suiteName,
                                        const std::string& testName,
                                        SyntheticOutcome outcome,
                                        const std::string& message,
                                        const std::string& bundle = {})
{
    const auto identity = syntheticIdentity(suiteName, testName, bundle);
    ::testing::RegisterTest(suiteName.c_str(),
                            testName.c_str(),
                            nullptr,
                            nullptr,
                            __FILE__,
                            __LINE__,
                            [outcome, message, identity]() -> ::testing::Test* {
                                return new SyntheticBundleTest(outcome, message, identity);
                            });
}

// A bundle that failed to load, carrying enough information to register a
// failing SyntheticBundleTest in its place: the suite/test name it would have used
// had it loaded, plus a diagnostic message describing why it didn't.
struct FailedLoad
{
    std::string suiteName;
    std::string testName;
    std::string message;
    /// The path the load diagnostic names, for the outcome report.
    std::string bundle;
};

// A bundle that failed to load for an ordinary reason (malformed graph JSON, an
// absent sweep metadata block with no golden data to validate, a bad sweep
// case, ...). No test is registered for it — only the diagnostic message to
// log. Kept distinct from FailedLoad so only the failures that would otherwise
// shrink the suite behind our backs turn it red; every other load failure keeps
// the original log-and-skip behavior. Malformed metadata is never a SkippedLoad:
// it throws BundleMetadataError and becomes a FailedLoad.
struct SkippedLoad
{
    std::string message;
};

// The result of attempting to load one discovered bundle: it loaded
// successfully, it hit a contradiction that must hard-fail, or it failed to
// load for some other reason and should be skipped quietly.
using LoadOutcome = std::variant<LoadedBundle, FailedLoad, SkippedLoad>;

// Whether a discovered bundle's metadata says expected_rejection, read without
// loading the bundle: classifyBundle() asks it of a bundle that failed to load, where
// there is no loaded metadata to consult. False whenever the metadata cannot be read,
// which includes an absent file -- a malformed one already failed with its own message.
inline bool requestsExpectedRejection(const DiscoveredBundle& disc, SweepManifestCache& sweeps)
{
    try
    {
        if(!disc.isTemplateSweepCase())
        {
            const auto metadata = hipdnn_integration_tests::loadBundleMetadata(disc.jsonPath);
            return metadata.has_value() && metadata->expectedRejection;
        }

        const auto& sweep = sweeps.get(disc);
        if(!sweep.manifest.has_value())
        {
            return false;
        }
        const auto* caseJson = sweep.manifest->findCase(disc.sweep->caseId);
        if(caseJson == nullptr || !caseJson->contains("metadata")
           || caseJson->at("metadata").is_null())
        {
            return false;
        }
        return hipdnn_integration_tests::parseBundleMetadataJson(caseJson->at("metadata"),
                                                                 disc.diagnosticPath().string())
            .expectedRejection;
    }
    catch(const std::exception&)
    {
        return false;
    }
}

// Attempts to load one discovered bundle and classifies the outcome. Split out
// from registerBundleTests() so the decision (did this bundle load, and if
// not, why) is a pure function that can be unit tested without touching
// ::testing::RegisterTest, which is only valid to call before RUN_ALL_TESTS()
// runs and so can't be exercised from within a running test body. `sweeps` is
// shared across one load pass so each sweep manifest is parsed once.
inline LoadOutcome classifyBundle(const DiscoveredBundle& disc, SweepManifestCache& sweeps)
{
    const auto diagnosticPath = disc.diagnosticPath();
    LoadResult loadResult;
    try
    {
        loadResult = loadIntegrationTestBundle(disc, sweeps);
    }
    catch(const RuntimePassByValueInvariantError& e)
    {
        return FailedLoad{disc.suiteName,
                          disc.testName,
                          "Failed to load bundle " + diagnosticPath.string() + ": " + e.what(),
                          diagnosticPath.string()};
    }
    catch(const hipdnn_integration_tests::BundleMetadataError& e)
    {
        // Malformed metadata is an authoring error, not "metadata not recorded".
        // Skipping it would let a typo silently delete the test; failing it with
        // the parser's detail tells the author exactly what to fix.
        return FailedLoad{disc.suiteName,
                          disc.testName,
                          "Failed to load bundle " + diagnosticPath.string() + ": " + e.what(),
                          diagnosticPath.string()};
    }
    catch(const std::exception& e)
    {
        return SkippedLoad{"Skipping bundle " + diagnosticPath.string() + ": " + e.what()};
    }

    if(const auto* error = std::get_if<LoadError>(&loadResult))
    {
        // Golden blobs on disk with no metadata is the one LoadError that must not
        // be a skip. Skipping it means pulling the DVC data *removes* a test
        // and the run still passes — a more complete checkout verifying strictly less.
        // Every other error describes a bundle that was already unusable.
        if(*error == LoadError::UNVALIDATABLE_GOLDEN_DATA)
        {
            return FailedLoad{disc.suiteName,
                              disc.testName,
                              "Failed to load bundle " + diagnosticPath.string() + ": "
                                  + toString(*error),
                              diagnosticPath.string()};
        }
        // An expected-rejection bundle that cannot load is not "rejected by the
        // engine": it never reached one, and a quiet skip would let a bundle made
        // invalid at the schema level pass for a working one. The invalidity has to be
        // something only an engine can see.
        if(requestsExpectedRejection(disc, sweeps))
        {
            return FailedLoad{disc.suiteName,
                              disc.testName,
                              "Failed to load expected_rejection bundle " + diagnosticPath.string()
                                  + ": " + toString(*error)
                                  + "; the engine can only reject a bundle that loads, so make it "
                                    "invalid in a way the engine sees (a shape, type or "
                                    "attribute it does not support), not in its JSON or schema",
                              diagnosticPath.string()};
        }
        return SkippedLoad{"Skipping bundle " + diagnosticPath.string() + ": " + toString(*error)};
    }

    return LoadedBundle{diagnosticPath,
                        disc.suiteName,
                        disc.testName,
                        std::make_shared<IntegrationTestBundle>(
                            std::move(std::get<IntegrationTestBundle>(loadResult))),
                        claimLocatorFor(disc)};
}

// Registers one GTest test per preloaded bundle, run by the Engine executor.
// This is the runtime, macro-free equivalent of TEST_F + INSTANTIATE_TEST_SUITE_P:
// the suite/test names come from the filesystem scan, so they cannot be baked in
// at compile time the way the macros require. Only the graph is loaded already; each
// test's factory hands its shared bundle to the harness, which reads the tensors.
//
// Engine is the only runner (CpuRef / GpuRef were removed — those executors are
// covered by the standalone pipeline tests), so the executor and the
// requires-device flag are fixed here rather than passed in. The suite name is
// the discovered name as-is: with a single runner there is no second runner to
// disambiguate against, so no runner suffix is appended.
inline void registerBundles(const std::vector<LoadedBundle>& bundles,
                            const std::optional<LoadedEngine>& engineUnderTest,
                            const std::shared_ptr<DeviceInputFiller>& deviceFiller)
{
    for(const auto& bundle : bundles)
    {
        ::testing::RegisterTest(
            bundle.suiteName.c_str(),
            bundle.testName.c_str(),
            nullptr,
            nullptr,
            __FILE__,
            __LINE__,
            [loaded = bundle.bundle,
             path = bundle.jsonPath,
             locator = bundle.claimLocator,
             engineUnderTest,
             filler = std::weak_ptr<DeviceInputFiller>(deviceFiller)]() -> ::testing::Test* {
                auto* test = new IntegrationBundleVerificationHarness(
                    productionDependencies(TensorPlacement::DEVICE, filler.lock()),
                    engineUnderTest);
                test->setBundle(loaded, path, locator);
                return test;
            });
    }
}

} // namespace detail

// Resolves the bundle data root: an explicit CLI/env override from the shared
// TestConfig singleton if one was provided, otherwise the conventional install
// location next to the test binary (../lib/integration-test-bundles). This must
// match where the top-level integration-tests/CMakeLists.txt copies and installs
// the bundles (lib/integration-test-bundles).
inline std::filesystem::path resolveDataDir()
{
    const auto& config = TestConfig::get();
    if(config.hasGoldenDataDir())
    {
        return config.getGoldenDataDir();
    }
    return hipdnn_data_sdk::utilities::getCurrentExecutableDirectory()
           / "../lib/integration-test-bundles";
}

// The engine this run tests, or nothing when --test-engine was not given. main()
// has already exited non-zero if it named an engine that is not loaded, so a
// non-empty result is always a loaded engine.
inline std::optional<LoadedEngine> resolveEngineUnderTest()
{
    if(!LoadedEngineTable::get().isBuilt() || !TestConfig::get().hasEngineName())
    {
        return std::nullopt;
    }

    if(const auto* engine = LoadedEngineTable::get().find(TestConfig::get().getEngineName()))
    {
        return *engine;
    }
    return std::nullopt;
}

/// What registration did with the bundles it discovered, for the zero-tests diagnostic
/// in main(): "nothing discovered" and "everything filtered out before loading" are
/// different faults with different fixes, and the registered-test count alone cannot
/// tell them apart.
struct BundleRegistrationStats
{
    size_t discovered = 0;
    size_t excludedByFilter = 0;
};

namespace detail
{

// The bundle root, the bundles discovered under it, and the sweep roots that discovery
// counted but did not parse.
struct DiscoveredBundleSet
{
    std::filesystem::path dataDir;
    std::vector<DiscoveredBundle> bundles;
    std::vector<UnparsedSweep> unparsedSweeps;
};

// True when a discovery found no bundle test and no case in a sweep root that it did
// not parse.
inline bool hasNoDiscoveredBundles(const BundleDiscoveryResult& result)
{
    return result.bundles.empty()
           && std::all_of(result.unparsedSweeps.begin(),
                          result.unparsedSweeps.end(),
                          [](const UnparsedSweep& sweep) { return sweep.caseCount == 0; });
}

// The bundle root, or nullopt when bundles are switched off or the root does not exist;
// the reason is already on stderr.
inline std::optional<std::filesystem::path> enabledDataDir()
{
    if(!TestConfig::get().allowBundles())
    {
        return std::nullopt;
    }

    auto dataDir = resolveDataDir();
    if(!std::filesystem::exists(dataDir))
    {
        std::cerr << "WARNING: Bundle tests are enabled but the data directory does not exist: "
                  << dataDir << "\n";
        return std::nullopt;
    }
    return dataDir;
}

// Discovers the bundles under `dataDir`. Returns nullopt when there is nothing to
// discover; the reason is already on stderr.
//
// Without `mayParseSuite`, discovery parses every sweep manifest. With it, discovery
// parses only the sweep roots whose suite name it accepts; see discoverBundles().
inline std::optional<DiscoveredBundleSet>
    discoverBundleSet(std::filesystem::path dataDir,
                      const std::function<bool(const std::string& suiteName)>& mayParseSuite)
{
    BundleDiscoveryResult discovered;
    try
    {
        if(mayParseSuite)
        {
            discovered = discoverBundles(dataDir, mayParseSuite);
        }
        else
        {
            discovered.bundles = discoverBundles(dataDir);
        }
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_ERROR("Error during bundle discovery: " << e.what());
        throw;
    }

    if(hasNoDiscoveredBundles(discovered))
    {
        std::cerr << "WARNING: Bundle tests are enabled but no bundles were found in " << dataDir
                  << "\n";
        return std::nullopt;
    }

    return DiscoveredBundleSet{
        std::move(dataDir), std::move(discovered.bundles), std::move(discovered.unparsedSweeps)};
}

// Discovery for the golden-data binary: every sweep manifest is parsed. Returns nullopt
// when bundles are switched off or there is nothing to discover; the reason is already
// on stderr.
inline std::optional<DiscoveredBundleSet> discoverDataDirBundles()
{
    auto dataDir = enabledDataDir();
    if(!dataDir.has_value())
    {
        return std::nullopt;
    }
    return discoverBundleSet(std::move(*dataDir), {});
}

// The eager load, shared by both binaries. Returns nullopt when nothing loaded; the
// reason is already on stderr.
//
// `countFound` seeds graphsFound and `countClaims` seeds graphsWithClaims as bundles
// load. Only the engine binary enforces or authors claims, so the golden-data binary
// passes false for both rather than seeding counters no one will ever satisfy.
//
// A bundle that fails to load registers a synthetic failing test, unless `failures` is given:
// then it is appended there and no test is registered, for a caller (--list-candidates) that
// reports the failure itself and never runs a test.
inline std::optional<std::vector<LoadedBundle>>
    loadDiscoveredBundles(const DiscoveredBundleSet& discovered,
                          bool countFound,
                          bool countClaims,
                          std::vector<FailedLoad>* failures = nullptr)
{
    // Load all bundles eagerly, once, at registration time; classifyBundle()
    // decides each outcome. Four failures get a synthetic failing test
    // registered in place of the bundle (see detail::registerSyntheticBundleTest())
    // instead of just an ERROR log, so they turn the suite red rather than
    // quietly shrinking it:
    //   - the runtime-pass-by-value invariant (RuntimePassByValueInvariantError
    //     in IntegrationTestBundle.hpp);
    //   - malformed metadata (BundleMetadataError: not an object, a bad
    //     format_version or enforcement_level, a non-numeric inputs key, or a
    //     .meta.json that is unreadable or not valid JSON). Red even for
    //     graph-only bundles: a metadata typo must never delete a test;
    //   - golden blobs with no metadata at all
    //     (LoadError::UNVALIDATABLE_GOLDEN_DATA): pulling the data must never
    //     delete a test.
    //   - an expected_rejection bundle (metadata flag) that cannot load at all: it
    //     must reach an engine to be rejected by one, so a quiet skip would let it
    //     pass for a working bundle.
    // Every other load failure (malformed graph JSON, invalid graph, a bad sweep
    // case) keeps the original behavior: logged and skipped, no test registered.
    // A bundle's tensor blobs are not read here: it records where they are, and its
    // test reads them when it runs, so an absent, unreadable or wrong-size blob is that
    // test's own result.
    std::vector<LoadedBundle> bundles;
    bundles.reserve(discovered.bundles.size());

    // Loads the bundles it is handed: for the engine binary only the ones --gtest_filter
    // selects (see selectBundlesToLoad()), for the golden-data binary and
    // --write-support-claims all of them. Say how many: a large bundle root otherwise
    // looks like a hang.
    std::cerr << "Loading " << discovered.bundles.size() << " bundle test(s) from "
              << discovered.dataDir << "\n";

    SweepManifestCache sweeps;
    for(const auto& disc : discovered.bundles)
    {
        auto outcome = classifyBundle(disc, sweeps);

        if(auto* failed = std::get_if<FailedLoad>(&outcome))
        {
            HIPDNN_PLUGIN_LOG_ERROR(failed->message);
            if(failures != nullptr)
            {
                failures->push_back(std::move(*failed));
                continue;
            }
            registerSyntheticBundleTest(failed->suiteName,
                                        failed->testName,
                                        SyntheticOutcome::FAIL,
                                        failed->message,
                                        failed->bundle);
            continue;
        }
        if(auto* skipped = std::get_if<SkippedLoad>(&outcome))
        {
            HIPDNN_PLUGIN_LOG_ERROR(skipped->message);
            continue;
        }

        // Counted only for bundles that actually register a test. A bundle that
        // failed to load can never be queried, so counting its sidecar would make
        // the coverage guard fire on a gap it cannot close.
        if(countFound)
        {
            supportClaimCoverage().graphsFound++;
        }
        // The locator the registered test will carry, not a second derivation of it --
        // the coverage number has to count the file the run reads.
        // The predicate matches shouldObserveClaims() in the harness: an
        // expected-rejection bundle is never queried, so counting its sidecar (a sweep
        // case shares one with its claimed siblings) would seed a denominator nothing
        // can satisfy.
        const auto& loaded = std::get<LoadedBundle>(outcome);
        if(countClaims && std::filesystem::exists(loaded.claimLocator.sidecarPath)
           && !excludedFromSupportClaims(loaded.bundle->metadata))
        {
            supportClaimCoverage().graphsWithClaims++;
        }

        bundles.push_back(std::move(std::get<LoadedBundle>(outcome)));
    }

    if(bundles.empty())
    {
        std::cerr << "WARNING: No bundles could be loaded from " << discovered.dataDir << "\n";
        return std::nullopt;
    }

    return bundles;
}

/// The discovered bundles a --gtest_filter would run, and the ones it would drop. Both
/// keep discovery order, so a sweep's cases stay adjacent for SweepManifestCache.
struct FilterSplit
{
    std::vector<DiscoveredBundle> selected;
    std::vector<DiscoveredBundle> excluded;
};

inline FilterSplit splitByGTestFilter(std::vector<DiscoveredBundle> discovered,
                                      std::string_view filter)
{
    FilterSplit split;
    for(auto& bundle : discovered)
    {
        auto& into
            = gtestFilterSelects(filter, bundle.fullName()) ? split.selected : split.excluded;
        into.push_back(std::move(bundle));
    }
    return split;
}

// Narrows the discovered bundles to the ones `filter` selects, and accounts for the rest,
// before any of them is loaded. `unparsedSweeps` are the sweep roots that discovery did
// not parse because `filter` selects none of their cases. Their cases count as
// discovered and as excluded.
//
// GTest applies --gtest_filter only inside RUN_ALL_TESTS(), after every bundle would
// have been parsed, expanded and had its tensors read. Dropping what the filter is
// about to drop first makes a run's cost follow what it selects instead of the size of
// the bundle tree.
//
// `writing` (--write-support-claims) keeps every bundle: authoring needs every graph
// loaded, because `graphsFound` is the denominator for the graphs it did not observe.
// A writing run must therefore discover without unparsed sweeps.
//
// `observing` (an engine is named and claims are not being written) also counts the
// excluded bundles into `coverage`. The coverage ladder counts every claim-bearing
// graph on disk and attributes the gap to the filter (`not_selected`), so an excluded
// bundle is counted by sidecar presence only, which is what the load would have counted
// too. A bundle that would have failed to load is counted here and was not before; such
// a bundle is already a red test whenever a run does select it. All cases of a sweep
// share its sidecar, so an unparsed sweep counts its cases all together.
//
// These counters are the denominators the summary divides by, so a miscount here does
// not merely misreport -- it reattributes every gap line to the wrong cause. The
// counters are parameters so a test can check them.
inline std::vector<DiscoveredBundle>
    selectBundlesToLoad(std::vector<DiscoveredBundle> discovered,
                        const std::vector<UnparsedSweep>& unparsedSweeps,
                        std::string_view filter,
                        bool writing,
                        bool observing,
                        BundleRegistrationStats& stats,
                        SupportClaimCoverage& coverage)
{
    if(writing && !unparsedSweeps.empty())
    {
        throw std::logic_error("Writing support claims needs every sweep manifest parsed, but "
                               + std::to_string(unparsedSweeps.size())
                               + " sweep root(s) were not parsed");
    }

    size_t unparsedCases = 0;
    for(const auto& sweep : unparsedSweeps)
    {
        unparsedCases += sweep.caseCount;
    }

    stats.discovered = discovered.size() + unparsedCases;
    stats.excludedByFilter = 0;

    if(writing)
    {
        return discovered;
    }

    auto split = splitByGTestFilter(std::move(discovered), filter);
    stats.excludedByFilter = split.excluded.size() + unparsedCases;

    if(stats.excludedByFilter != 0)
    {
        std::cerr << "--gtest_filter excluded " << stats.excludedByFilter << " of "
                  << stats.discovered << " discovered bundle test(s) before loading\n";
    }

    if(observing)
    {
        for(const auto& bundle : split.excluded)
        {
            coverage.graphsFound++;
            if(std::filesystem::exists(claimLocatorFor(bundle).sidecarPath))
            {
                coverage.graphsWithClaims++;
            }
        }
        for(const auto& sweep : unparsedSweeps)
        {
            coverage.graphsFound += sweep.caseCount;
            if(sweep.caseCount != 0
               && std::filesystem::exists(
                   sweepCaseClaimLocator(sweep.sweepDir / "sweep.json", {}).sidecarPath))
            {
                coverage.graphsWithClaims += sweep.caseCount;
            }
        }
    }

    return std::move(split.selected);
}

// Discovery and selection for the engine binary. Discovers the bundles under `dataDir`
// and keeps the ones selectBundlesToLoad() selects. Returns nullopt when there is
// nothing to discover; the reason is already on stderr.
//
// A run that does not write claims parses only the sweep roots that `filter` can select.
// A writing run parses every sweep manifest.
inline std::optional<DiscoveredBundleSet> discoverAndSelectBundles(std::filesystem::path dataDir,
                                                                   const std::string& filter,
                                                                   bool writing,
                                                                   bool observing,
                                                                   BundleRegistrationStats& stats,
                                                                   SupportClaimCoverage& coverage)
{
    std::function<bool(const std::string&)> mayParseSuite;
    if(!writing)
    {
        mayParseSuite = [&filter](const std::string& suiteName) {
            return gtestFilterMaySelectSuite(filter, suiteName);
        };
    }

    auto discovered = discoverBundleSet(std::move(dataDir), mayParseSuite);
    if(!discovered.has_value())
    {
        return std::nullopt;
    }

    discovered->bundles = selectBundlesToLoad(std::move(discovered->bundles),
                                              discovered->unparsedSweeps,
                                              filter,
                                              writing,
                                              observing,
                                              stats,
                                              coverage);
    return discovered;
}

} // namespace detail

/// Registers the engine-verification suite: one test per bundle, driven against
/// the engine named by --test-engine. `deviceFiller` generates large inputs on the
/// device; the registered tests hold it weakly, so its owner decides when it dies, and a
/// test that outlives it fills on the host. Returns what registration did with the
/// bundles it discovered.
inline BundleRegistrationStats
    registerBundleTests(const std::shared_ptr<DeviceInputFiller>& deviceFiller)
{
    // A named engine is what makes a claim checkable, so a run without --test-engine
    // has nothing to count; seeding the coverage counters anyway would print a summary
    // reporting every claim on disk as unchecked by a run that was never going to check
    // one. Not keyed on the claim mode: a warn-only run reads the same sidecars and
    // needs the same denominators, and only the cost of a broken claim differs.
    //
    // `graphsWithClaims` uses the same predicate as the harness's shouldObserveClaims(),
    // with the per-graph sidecar check done as each bundle loads. Registration seeds
    // the denominators the summary divides by, so a mismatch here does not merely
    // miscount -- it reattributes every gap line to the wrong cause.
    const std::optional<LoadedEngine> engineUnderTest = resolveEngineUnderTest();
    const bool writing = TestConfig::get().writeSupportClaims();
    const bool observing = engineUnderTest.has_value() && !writing;

    BundleRegistrationStats stats;

    auto dataDir = detail::enabledDataDir();
    if(!dataDir.has_value())
    {
        return stats;
    }

    auto discovered = detail::discoverAndSelectBundles(std::move(*dataDir),
                                                       GTEST_FLAG_GET(filter),
                                                       writing,
                                                       observing,
                                                       stats,
                                                       supportClaimCoverage());
    if(!discovered.has_value() || discovered->bundles.empty())
    {
        return stats;
    }

    // Write mode needs `graphsFound` as the denominator for what the observer
    // saw: SetUp() can skip a bundle before the observer runs, and such a graph
    // is invisible to the observation log.
    auto bundles = detail::loadDiscoveredBundles(*discovered,
                                                 /*countFound=*/observing || writing,
                                                 /*countClaims=*/observing);
    if(!bundles.has_value())
    {
        return stats;
    }

    detail::registerBundles(*bundles, engineUnderTest, deviceFiller);

    HIPDNN_PLUGIN_LOG_INFO("Registered " << bundles->size() << " bundle test(s)");
    return stats;
}

/// The loaded bundles and the failed loads as the cases --list-candidates lists, in that order.
/// A failed load is listed with its diagnostic: a case that was written and cannot load must
/// read as an error, not as a case that was never there.
inline std::vector<ListingCase> toListingCases(const std::vector<detail::LoadedBundle>& bundles,
                                               const std::vector<detail::FailedLoad>& failures)
{
    std::vector<ListingCase> cases;
    cases.reserve(bundles.size() + failures.size());
    for(const auto& bundle : bundles)
    {
        cases.push_back(
            {bundle.fullName(), bundle.jsonPath.string(), bundle.bundle, std::string()});
    }
    for(const auto& failure : failures)
    {
        cases.push_back(
            {failure.suiteName + "." + failure.testName, failure.bundle, nullptr, failure.message});
    }
    return cases;
}

/// The cases this run would execute, for --list-candidates: the same discovery and the same
/// --gtest_filter selection as registerBundleTests(), loaded the same way, but registering no
/// test. Read after InitGoogleTest, which parses the filter.
inline std::vector<ListingCase> collectListingCases()
{
    BundleRegistrationStats stats;

    auto dataDir = detail::enabledDataDir();
    if(!dataDir.has_value())
    {
        return {};
    }

    // Not authoring and not observing: a listing neither writes claims nor counts coverage.
    auto discovered = detail::discoverAndSelectBundles(std::move(*dataDir),
                                                       GTEST_FLAG_GET(filter),
                                                       /*writing=*/false,
                                                       /*observing=*/false,
                                                       stats,
                                                       supportClaimCoverage());
    if(!discovered.has_value())
    {
        return {};
    }
    if(discovered->bundles.empty())
    {
        return {};
    }

    std::vector<detail::FailedLoad> failures;
    const auto bundles = detail::loadDiscoveredBundles(
        *discovered, /*countFound=*/false, /*countClaims=*/false, &failures);
    return toListingCases(bundles.value_or(std::vector<detail::LoadedBundle>{}), failures);
}

} // namespace hipdnn_integration_tests::bundle
