// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "harness/bundle/IntegrationBundleVerificationHarness.hpp"
#include "harness/bundle/RngDumpHandoff.hpp"

#include <algorithm>
#include <initializer_list>
#include <map>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include "harness/BundleMetadata.hpp"
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_test_sdk/utilities/ComparisonReport.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/RaggedLengthUids.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/VariantPackUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>

#include "harness/ReferenceCapabilityError.hpp"
#include "harness/TomlGuards.hpp"
#include "harness/bundle/LiveRows.hpp"
#include "harness/bundle/LoadedEngine.hpp"
#include "harness/bundle/LoadedEngineTable.hpp"
#include "harness/bundle/RaggedInputs.hpp"
#include "harness/bundle/SupportClaimReport.hpp"
#include "harness/bundle/SupportObservationLog.hpp"
#include "harness/bundle/SupportVerdict.hpp"
#include "harness/bundle/VariantPackBuilder.hpp"
#include "harness/input-init/FillInputs.hpp"
#include "harness/tolerance/ConvDynamicTolerance.hpp"
#include "harness/tolerance/SdpaBwdDynamicTolerance.hpp"
#include "harness/tolerance/ToleranceResolver.hpp"

namespace hipdnn_integration_tests::bundle
{

namespace
{

// The message for a staged device wait that came back with a failing status, shared by
// every call site that reports rather than throws on it (runEngine(),
// benchmarkIfVerified()).
std::string describeDeviceWaitFailure(hipError_t status)
{
    return std::string("engine device work failed: ") + hipGetErrorString(status);
}

// The --verification-mode value that selects `mode`, for messages.
const char* modeName(VerificationMode mode)
{
    switch(mode)
    {
    case VerificationMode::AUTO:
        return "auto";
    case VerificationMode::GOLDEN:
        return "golden";
    case VerificationMode::GPU:
        return "gpu";
    case VerificationMode::CPU:
        return "cpu";
    default:
        return "unknown";
    }
}

// In place, because a captured graph has its buffer addresses baked in. The device
// upload is a plain copy, so it must not run inside a capture.
void resetOutputsToSentinel(OutputTensors& outputs, bool useDevice)
{
    for(auto& [uid, tensor] : outputs)
    {
        tensor->fillWithSentinelValue();
        tensor->markHostModified();
        if(useDevice)
        {
            static_cast<void>(tensor->rawDeviceData());
        }
    }
}

const char* captureModeName(hipStreamCaptureMode mode)
{
    switch(mode)
    {
    case hipStreamCaptureModeGlobal:
        return "Global";
    case hipStreamCaptureModeThreadLocal:
        return "ThreadLocal";
    case hipStreamCaptureModeRelaxed:
        return "Relaxed";
    default:
        return "unknown mode";
    }
}

// The dynamic tolerance of one convolution output, with the coefficients the engine's settings
// file sets for the direction of the scale's convolution, the output type
// and the device's architecture ([conv_<direction>_tolerance.<type>], or its table for `arch`, the
// device's raw gcnArchName); the SDK's values when there is no settings file, or the file sets
// none for them. Nullopt when the output type is not modeled.
std::optional<hipdnn_test_sdk::utilities::conv::AbsRelTolerance>
    convToleranceFor(const tolerance::ConvErrorScale& scale,
                     hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                     const TestSettings* settings,
                     const std::string& arch)
{
    namespace sdk = hipdnn_test_sdk::utilities::conv;
    using hipdnn_flatbuffers_sdk::data_objects::DataType;

    if(settings == nullptr)
    {
        return tolerance::convOutputTolerance(scale, outputType);
    }

    std::string_view typeName;
    switch(outputType)
    {
    case DataType::HALF:
        typeName = "half";
        break;
    case DataType::BFLOAT16:
        typeName = "bfloat16";
        break;
    case DataType::FLOAT:
        typeName = "float";
        break;
    default:
        return std::nullopt;
    }
    const auto direction = std::visit(
        [](const auto& s) {
            using Scale = std::decay_t<decltype(s)>;
            if constexpr(std::is_same_v<Scale, sdk::ConvFpropErrorScale>)
            {
                return ConvToleranceDirection::FWD;
            }
            else if constexpr(std::is_same_v<Scale, sdk::ConvDgradErrorScale>)
            {
                return ConvToleranceDirection::DGRAD;
            }
            else
            {
                return ConvToleranceDirection::WRW;
            }
        },
        scale);
    return tolerance::convOutputTolerance(
        scale, outputType, settings->convToleranceCoefficients(direction, typeName, arch));
}

} // namespace

// ---- the one graph, the one query ------------------------------------------

GraphSession IntegrationBundleVerificationHarness::openGraph()
{
    if(_bundle == nullptr)
    {
        return GraphSession{};
    }
    return _deps.engineRunner->openGraph(*_bundle, _engineUnderTest);
}

void IntegrationBundleVerificationHarness::applyMetadataGuards() const
{
    if(auto reason = checkVramRequirement(_bundle->metadata, _deps.policy.deviceVramMb))
    {
        noteSkipBeforeObservation();
        GTEST_SKIP() << *reason;
    }

    if(auto reason = checkArchCompatibility(_bundle->metadata, _deps.policy.arch))
    {
        noteSkipBeforeObservation();
        GTEST_SKIP() << *reason;
    }
}

// ---- support claims --------------------------------------------------------

SupportObservation
    IntegrationBundleVerificationHarness::observeSupportClaims(const GraphSession& session)
{
    if(_bundle == nullptr || !shouldObserveClaims())
    {
        return {};
    }

    if(session.buildFailed)
    {
        // Silent on purpose: runComparison() reports this same build failure as the
        // test's outcome, and one fault deserves one message. NOT_QUERIED rather
        // than the default NONE so the coverage rules can tell "the query was
        // impossible" from "a sidecar sat there and nothing looked at it" — the
        // second is a harness bug, this is not.
        return SupportObservation{SidecarState::NOT_QUERIED, {}};
    }

    return _deps.claimObserver->observe(session.engines,
                                        _claimLocator,
                                        *_engineUnderTest,
                                        baseArchToken(_deps.policy.arch),
                                        _deps.policy.platform);
}

ClaimPhase IntegrationBundleVerificationHarness::observeClaims(const GraphSession& session)
{
    ClaimPhase phase;

    phase.observation = observeSupportClaims(session);

    // Everything from here down derives from the observation, so a throw above loses
    // only facts that were not yet true. graphsReachedBody is the exception and is
    // published from TestBody() instead, ahead of anything that can throw.
    const CoverageUpdate update = coverageFor(phase.observation, shouldObserveClaims());

    _deps.reporter->recordCoverage(update);

    phase.complaint = missedQueryComplaint(update, _bundlePath.string());
    return phase;
}

void IntegrationBundleVerificationHarness::raiseComplaints(
    std::initializer_list<std::optional<HarnessComplaint>> complaints)
{
    for(const auto& complaint : complaints)
    {
        if(!complaint.has_value())
        {
            continue;
        }

        // ADD_FAILURE() rather than FAIL(): FAIL() returns, and the caller still has
        // an outcome to report and possibly a second complaint to raise.
        ADD_FAILURE() << complaint->message;
    }
}

// The decision is finalizeClaims(); this only publishes what it returns. results is
// only ever non-empty when an engine was injected, so there is no engine-less case
// to handle here.
void IntegrationBundleVerificationHarness::commitClaims(const std::vector<SupportResult>& results,
                                                        const VerificationOutcome& outcome)
{
    if(!_engineUnderTest.has_value())
    {
        return;
    }

    for(const auto& record :
        finalizeClaims(results, _engineUnderTest->name, outcome, bundleRequiredDepth()))
    {
        _deps.reporter->recordVerdict(record);
    }
}

void IntegrationBundleVerificationHarness::reportOutcome(const VerificationOutcome& outcome)
{
    switch(outcome.status)
    {
    case OutcomeStatus::PASSED:
        return;
    case OutcomeStatus::SKIPPED:
        GTEST_SKIP() << outcome.message;
    case OutcomeStatus::FAILED:
        if(!outcome.message.empty())
        {
            FAIL() << outcome.message;
        }
        // A silent return is honest only for the one producer that promises the
        // detail is already on the record. Anything else reaching here is a failure
        // with nothing to say, and a bare failure beats a green run.
        if(!outcome.alreadyReported)
        {
            FAIL() << "verification failed at " << toString(outcome.depth) << " ("
                   << toString(outcome.origin) << ") with no message";
        }
        return;
    default:
        FAIL() << "Unknown outcome status";
        return;
    }
}

// ---- top-level dispatch ----------------------------------------------------

VerificationOutcome IntegrationBundleVerificationHarness::enforceAtLevel(EnforcementLevel level,
                                                                         GraphSession& session)
{
    if(level == EnforcementLevel::FULL)
    {
        return VerificationOutcome::failed(
            VerificationDepth::NOT_REACHED,
            FailureOrigin::HARNESS,
            "enforceAtLevel() handles APPLICABILITY/BUILDABLE only; FULL uses the normal path");
    }

    // The rung itself needs a named engine to check applicability against; claim
    // enforcement already ran in TestBody() and is not affected by this return.
    //
    // Worded after whichever asked for the rung, so a --skip-graph-validation run is
    // not told about an enforcement_level its bundle never set.
    const bool fromFlag = _deps.policy.skipGraphValidation;
    if(!_engineUnderTest.has_value())
    {
        return unverifiable(std::string(fromFlag ? "--skip-graph-validation" : "enforcement_level")
                            + " requires --test-engine");
    }

    const std::string rung
        = level == EnforcementLevel::APPLICABILITY ? "applicability" : "buildable";
    const std::string asked = fromFlag ? "--skip-graph-validation" : "enforcement_level=" + rung;

    // Same applicability answer the claim verdict and the executor read.
    if(!session.engines.accepted)
    {
        return unverifiable("Engine " + _engineUnderTest->name + " does not support this graph ("
                            + asked + ")");
    }

    if(level == EnforcementLevel::APPLICABILITY)
    {
        return VerificationOutcome::passed(VerificationDepth::APPLICABLE);
    }

    // BUILDABLE: additionally compile plans. A rung failure is the engine's doing,
    // and says so through the outcome rather than through a bare assertion.
    const EngineOpResult built = _deps.engineRunner->buildPlans(session, _engineUnderTest);

    // A provider is allowed to decline later than the ranked list suggested. That
    // is the same answer as `!accepted` above, just arrived at later, so it lands
    // in the same place rather than being blamed on the engine as a break.
    if(built.declined)
    {
        return unverifiable("Engine " + _engineUnderTest->name
                            + " declined this graph while compiling plans (enforcement_level="
                            + rung + "): " + built.message);
    }
    if(!built.ok)
    {
        return VerificationOutcome::failed(VerificationDepth::APPLICABLE,
                                           FailureOrigin::ENGINE,
                                           "[rung=buildable] " + built.message);
    }
    return VerificationOutcome::passed(VerificationDepth::BUILDABLE);
}

std::optional<std::string> IntegrationBundleVerificationHarness::expectedRejectionClaimError() const
{
    if(!carriesSidecar())
    {
        return std::nullopt;
    }

    const auto& sidecar = _claimLocator.sidecarPath;
    bool named = false;
    if(_claimLocator.isSweep())
    {
        for(const auto& [engine, groups] : loadSweepSupportClaimsFromPath(sidecar).claims)
        {
            for(const auto& group : groups)
            {
                named = named
                        || std::find(group.cases.begin(), group.cases.end(), _claimLocator.caseId)
                               != group.cases.end();
            }
        }
    }
    else
    {
        named = !loadSupportClaimsFromPath(sidecar).claims.empty();
    }

    if(!named)
    {
        return std::nullopt;
    }
    return "expected_rejection bundle " + _bundlePath.string() + " has a support claim in "
           + sidecar.string()
           + "; no engine may claim a graph every engine must reject. Remove the claim.";
}

VerificationOutcome
    IntegrationBundleVerificationHarness::expectedRejectionOutcome(GraphSession& session)
{
    // An authoring error is the bundle's, whichever engine this lane pins.
    if(auto claimError = expectedRejectionClaimError())
    {
        return VerificationOutcome::failed(
            VerificationDepth::NOT_REACHED, FailureOrigin::HARNESS, std::move(*claimError));
    }

    // "Every engine rejects it" is only checkable one lane at a time, so a run that
    // pinned no engine has nothing to judge. Same answer as enforceAtLevel().
    if(!_engineUnderTest.has_value())
    {
        return unverifiable("expected_rejection requires --test-engine");
    }
    const std::string& engine = _engineUnderTest->name;

    // The bundle has to reach an engine for the engine to refuse it. A graph that does
    // not even deserialize, or a ranked query that did not resolve, says nothing
    // about this engine, so neither may pass.
    if(session.buildFailed)
    {
        return VerificationOutcome::failed(VerificationDepth::NOT_REACHED,
                                           FailureOrigin::HARNESS,
                                           "expected-rejection bundle never reached an engine: "
                                           "from_binary failed: "
                                               + session.buildError + " (" + _bundlePath.string()
                                               + ")");
    }
    if(!isResolved(session.engines.status.get_code()))
    {
        return VerificationOutcome::failed(
            VerificationDepth::NOT_REACHED,
            FailureOrigin::HARNESS,
            "the ranked-engine query for an expected-rejection bundle did not resolve ("
                + session.engines.status.get_message() + "), so it is unknown whether " + engine
                + " rejects it (" + _bundlePath.string() + ")");
    }

    // The query resolved, so absence from the list is the engine's refusal.
    if(!session.engines.accepted)
    {
        return VerificationOutcome::rejected("ranked_list");
    }

    // Ranked: the engine took the graph. It may still refuse to build it, which is
    // equally a rejection; only a plan that builds is acceptance.
    const EngineOpResult built = _deps.engineRunner->buildPlans(session, _engineUnderTest);
    if(built.declined)
    {
        return VerificationOutcome::rejected("plan_build_declined");
    }
    if(!built.ok)
    {
        return VerificationOutcome::rejected("plan_build_failed");
    }
    return VerificationOutcome::failed(VerificationDepth::BUILDABLE,
                                       FailureOrigin::ENGINE,
                                       "Engine " + engine + " accepted expected-rejection bundle "
                                           + _bundlePath.string()
                                           + ": it is ranked and its plans build");
}

std::vector<ObservedGraphSupport> IntegrationBundleVerificationHarness::observeSupportOnly(
    const GraphSession& session, const std::vector<LoadedEngine>& engines)
{
    if(session.buildFailed)
    {
        HIPDNN_PLUGIN_LOG_WARN("observeSupportOnly: from_binary failed for " << _bundlePath << ": "
                                                                             << session.buildError);
        return {};
    }

    if(!isResolved(session.engines.status.get_code()))
    {
        HIPDNN_PLUGIN_LOG_WARN("observeSupportOnly: unresolved query for "
                               << _bundlePath << ": " << session.engines.status.get_message());
        return {};
    }

    const std::string arch = baseArchToken(_deps.policy.arch);
    const auto& rankedIds = session.engines.rankedIds;

    const auto observe = [&](const LoadedEngine& engine) {
        const bool engineIsSupported
            = std::find(rankedIds.begin(), rankedIds.end(), engine.id) != rankedIds.end();
        return ObservedGraphSupport{
            _claimLocator, engine.name, arch, _deps.policy.platform, engineIsSupported};
    };

    std::vector<ObservedGraphSupport> observations;

    if(_engineUnderTest)
    {
        // --test-engine was given: observe only that engine.
        observations.push_back(observe(*_engineUnderTest));
    }
    else
    {
        // No --test-engine: observe every loaded engine plugin.
        observations.reserve(engines.size());
        for(const auto& engine : engines)
        {
            observations.push_back(observe(engine));
        }
    }

    return observations;
}

void IntegrationBundleVerificationHarness::observeAndRecordSupport(const GraphSession& session)
{
    // Handed over whole, empty result included -- the early returns above leave a
    // graph this run cannot refresh, and the log counts those for the summary.
    SupportObservationLog::get().recordGraph(
        observeSupportOnly(session, LoadedEngineTable::get().all()));
}

VerificationOutcome IntegrationBundleVerificationHarness::runComparison(GraphSession& session)
{
    // A graph that would not load is the engine's problem, at every level, and it is
    // the reason nothing below can run. Checked once, here, so the rungs and the
    // modes can all assume a usable session.
    if(session.buildFailed)
    {
        return VerificationOutcome::failed(VerificationDepth::NOT_REACHED,
                                           FailureOrigin::ENGINE,
                                           "from_binary failed: " + session.buildError);
    }

    // --skip-graph-validation caps every bundle at the applicability rung, the same one
    // a bundle can ask for with enforcement_level. Claim enforcement has already run in
    // TestBody() and is not affected: a broken claim fails before this is reached.
    const EnforcementLevel level = _deps.policy.skipGraphValidation
                                       ? EnforcementLevel::APPLICABILITY
                                       : _bundle->metadata.enforcementLevel;
    if(level != EnforcementLevel::FULL)
    {
        return enforceAtLevel(level, session);
    }

    if(_bundle->outputTensorUids.empty())
    {
        return unverifiable("bundle has no output tensors to compare");
    }

    // Decided from the bundle's own metadata, so before any input is read or filled and
    // before the engine runs: the outcome would be the same whatever they did.
    if(auto skipped = disabledReferenceSkip())
    {
        return *skipped;
    }

    // A graph the engine declined never reads its inputs: every mode below reaches
    // runEngine() -- which reports the decline -- before anything touches
    // _inputs. Filling first made a declined graph pay the full host-side
    // allocation and RNG fill for its tensors, which on a 57M-element sweep case is
    // seconds per skip, and reading a golden bundle's blobs first made it pay for
    // those too.
    if(session.engines.accepted)
    {
        if(auto unavailable = prepareInputs())
        {
            return *unavailable;
        }
    }

    switch(_deps.policy.mode)
    {
    case VerificationMode::GOLDEN:
        return runGoldenMode(session);
    case VerificationMode::GPU:
    case VerificationMode::CPU:
    case VerificationMode::AUTO:
        return runReferenceMode(session);
    default:
        return VerificationOutcome::failed(
            VerificationDepth::NOT_REACHED, FailureOrigin::HARNESS, "Unknown verification mode");
    }
}

IntegrationBundleVerificationHarness::OracleChain
    IntegrationBundleVerificationHarness::resolveOracles(VerificationMode mode)
{
    OracleChain chain;
    chain.mode = mode;
    switch(mode)
    {
    case VerificationMode::AUTO:
        chain.candidates = {ReferenceExecutorType::GPU, ReferenceExecutorType::CPU};
        break;
    case VerificationMode::GPU:
        chain.candidates = {ReferenceExecutorType::GPU};
        break;
    case VerificationMode::CPU:
        chain.candidates = {ReferenceExecutorType::CPU};
        break;
    case VerificationMode::GOLDEN:
    default:
        // runComparison() sends only the reference modes here: golden mode demands its
        // one oracle in runGoldenMode(), and an unknown mode fails there. An empty
        // chain would FAIL as a bundle no oracle can verify, blaming the bundle for a
        // harness bug.
        throw std::invalid_argument(
            std::string("resolveOracles: no reference chain for verification-mode=")
            + modeName(mode));
    }
    return chain;
}

void IntegrationBundleVerificationHarness::dropDisabledReferences(OracleChain& chain) const
{
    const auto isDisabled = [this](ReferenceExecutorType type) {
        return type == ReferenceExecutorType::GPU ? _bundle->metadata.noGpuReference
                                                  : _bundle->metadata.noCpuReference;
    };

    std::vector<ReferenceExecutorType> kept;
    for(const auto type : chain.candidates)
    {
        if(isDisabled(type))
        {
            chain.declined(refLabel(type) + " (disabled by bundle metadata)");
        }
        else
        {
            kept.push_back(type);
        }
    }
    chain.candidates = std::move(kept);
}

std::optional<VerificationOutcome>
    IntegrationBundleVerificationHarness::disabledReferenceSkip() const
{
    const auto& metadata = _bundle->metadata;
    switch(_deps.policy.mode)
    {
    case VerificationMode::GPU:
        if(metadata.noGpuReference)
        {
            return VerificationOutcome::skipped(
                VerificationDepth::NOT_REACHED,
                "verification-mode=gpu names the GPU reference, which this bundle disables "
                "(no_gpu_reference)");
        }
        break;
    case VerificationMode::CPU:
        if(metadata.noCpuReference)
        {
            return VerificationOutcome::skipped(
                VerificationDepth::NOT_REACHED,
                "verification-mode=cpu names the CPU reference, which this bundle disables "
                "(no_cpu_reference)");
        }
        break;
    case VerificationMode::AUTO:
        // Golden data is all that can verify such a bundle. The loader guarantees it is
        // declared, so absent here means declared but not pulled.
        if(metadata.noCpuReference && metadata.noGpuReference && !_bundle->hasGoldenOutputs)
        {
            return VerificationOutcome::skipped(
                VerificationDepth::NOT_REACHED,
                "golden data not pulled; bundle disables both references (no_cpu_reference, "
                "no_gpu_reference) ("
                    + _bundlePath.string() + ")");
        }
        break;
    case VerificationMode::GOLDEN:
    default:
        // Golden mode demands golden data and keeps its own FAIL for its absence.
        break;
    }
    return std::nullopt;
}

std::optional<IntegrationBundleVerificationHarness::ResolvedReference>
    IntegrationBundleVerificationHarness::probeReference(OracleChain& chain,
                                                         ReferenceExecutorType type)
{
    const std::string label = refLabel(type);
    if(_deps.policy.benchmarkReference)
    {
        ReferenceBenchmarkResult result;
        result.reference = type == ReferenceExecutorType::GPU ? "gpu" : "cpu";
        _referenceBenchmarks.push_back(std::move(result));
    }
    // Still null in the catch below if creating the executor is what threw.
    IReferenceGraphExecutor* executor = nullptr;
    try
    {
        bool applicable = false;
        measureReference(&ReferenceBenchmarkResult::prepareMs, [&] {
            executor = &_deps.referenceExecutors->get(type);
            applicable
                = executor->isApplicable(_bundle->graphBuffer.data(), _bundle->graphBuffer.size());
        });
        if(applicable)
        {
            return ResolvedReference{type, executor};
        }
        chain.declined(label + " (not applicable)");
    }
    catch(const ReferenceCapabilityError& e)
    {
        chain.declined(label + " (not applicable: " + e.what() + ")");
    }
    catch(const ReferenceBenchmarkError&)
    {
        // A failed synchronize is the harness's fault, not this reference's: let it
        // fail the test rather than reach the catch below and fall back to the next.
        throw;
    }
    catch(const std::exception& e)
    {
        std::string detail
            = executor != nullptr ? "errored checking applicability" : "could not be created";
        detail.append(": ").append(e.what());
        std::string entry = label;
        entry.append(" (").append(detail).append(")");
        std::string error = label;
        error.append(" ").append(detail);
        referenceErrored(chain, std::move(entry), std::move(error));
    }
    // Still pending means neither catch above settled it, so it was not applicable.
    if(_deps.policy.benchmarkReference
       && _referenceBenchmarks.back().status == ReferenceBenchmarkStatus::PENDING)
    {
        _referenceBenchmarks.back().status = ReferenceBenchmarkStatus::DECLINED;
    }
    return std::nullopt;
}

void IntegrationBundleVerificationHarness::referenceErrored(OracleChain& chain,
                                                            std::string entry,
                                                            std::string error)
{
    if(_deps.policy.benchmarkReference)
    {
        _referenceBenchmarks.back().status = ReferenceBenchmarkStatus::ERRORED;
    }
    recordRefError(error);
    chain.tried.push_back({std::move(entry), std::move(error)});
}

VerificationOutcome
    IntegrationBundleVerificationHarness::engineDidNotRun(const EngineRunResult& run) const
{
    // The rung the engine actually cleared. A bundle that only has to compile still
    // gets credit for compiling, even though what came next did not work.
    const VerificationDepth reached
        = run.plansBuilt ? VerificationDepth::BUILDABLE : VerificationDepth::NOT_REACHED;

    if(run.status == EngineStatus::DECLINED)
    {
        std::ostringstream msg;
        msg << "Engine could not execute bundle " << _bundlePath;
        if(!run.message.empty())
        {
            msg << ": " << run.message;
        }
        return VerificationOutcome::skipped(reached, msg.str());
    }

    // ERRORED: the engine broke while compiling or executing, and the runner handed
    // back the frontend's own message. The engine is at fault.
    //
    // Named unconditionally: an empty message on a FAILED outcome means "the failure
    // is already on the gtest record", which only the comparison can promise. A
    // silent green test is the exact shape this harness exists to rule out.
    std::ostringstream msg;
    msg << "Engine failed on bundle " << _bundlePath;
    if(!run.message.empty())
    {
        msg << ": " << run.message;
    }
    return VerificationOutcome::failed(reached, FailureOrigin::ENGINE, msg.str());
}

VerificationOutcome IntegrationBundleVerificationHarness::runGoldenMode(GraphSession& session)
{
    // An explicit --verification-mode=golden is a demand for a specific oracle, not
    // a preference. Skipping when that oracle is absent means the run did not do
    // what it was asked and still went green — use `auto` if a fallback chain is
    // what you want.
    if(!_bundle->hasGoldenOutputs)
    {
        return VerificationOutcome::failed(
            VerificationDepth::NOT_REACHED,
            FailureOrigin::HARNESS,
            "verification-mode=golden was requested but this bundle has no golden "
            "data; run `dvc pull` for it, or use --verification-mode=auto");
    }

    if(_deps.policy.graphCapture.has_value() && _deps.policy.graphCapture->firstExecute)
    {
        return runGoldenModeViaFirstExecuteCapture(session);
    }

    auto engine = runEngine(session);
    if(engine.status != EngineStatus::RAN)
    {
        return engineDidNotRun(engine);
    }
    auto outcome = compareAgainstGolden(engine.outputs);
    _replayVerifier = [this](OutputTensors& outputs) { return compareAgainstGolden(outputs); };
    benchmarkIfVerified(session, engine.outputs, outcome);
    captureIfVerified(session, engine.outputs, outcome);
    return outcome;
}

VerificationOutcome IntegrationBundleVerificationHarness::runReferenceMode(GraphSession& session)
{
    if(_deps.policy.graphCapture.has_value() && _deps.policy.graphCapture->firstExecute)
    {
        return runReferenceModeViaFirstExecuteCapture(session);
    }

    // The engine runs before any oracle is looked at. A decline (a SKIP) or a break
    // (the engine's FAIL) needs no oracle to report, so only an engine that ran
    // creates or probes a reference.
    auto engine = runEngine(session);
    if(engine.status != EngineStatus::RAN)
    {
        return engineDidNotRun(engine);
    }

    auto outcome = verifyAgainstReferenceOracles(engine.outputs);
    benchmarkIfVerified(session, engine.outputs, outcome);
    captureIfVerified(session, engine.outputs, outcome);
    return outcome;
}

VerificationOutcome IntegrationBundleVerificationHarness::verifyAgainstReferenceOracles(
    OutputTensors& engineOutputs)
{
    auto oracles = resolveOracles(_deps.policy.mode);
    if(oracles.mode == VerificationMode::AUTO)
    {
        // Golden data is auto mode's first oracle; when the bundle has it, no
        // reference is consulted.
        if(_bundle->hasGoldenOutputs)
        {
            auto outcome = compareAgainstGolden(engineOutputs);
            _replayVerifier
                = [this](OutputTensors& outputs) { return compareAgainstGolden(outputs); };
            return outcome;
        }
        oracles.declined("golden (absent)");
    }
    // After golden, so a message lists what the chain tried in the order it tried it.
    dropDisabledReferences(oracles);
    return runOracleChain(engineOutputs, oracles);
}

VerificationOutcome
    IntegrationBundleVerificationHarness::runOracleChain(OutputTensors& engineOutputs,
                                                         OracleChain& chain)
{
    // isApplicable() said yes, but execute() can still find a capability gap the
    // check could not see, or crash. Either way the next candidate gets its turn;
    // only once the chain is spent does the bundle go without a verdict.
    for(std::size_t i = 0; i < chain.candidates.size(); ++i)
    {
        const auto ref = probeReference(chain, chain.candidates[i]);
        if(!ref)
        {
            continue;
        }
        const bool lastResort = i + 1 == chain.candidates.size();

        OutputTensors refOutputs;
        const RefRunResult result = runReferenceCapturingOutputs(*ref, refOutputs);
        const std::string label = refLabel(ref->type);
        switch(result.status)
        {
        case RefStatus::RAN:
        {
            const auto verifier = verifierFor(ref->type);
            auto outcome = compareOutputs(engineOutputs, refOutputs, result.site, verifier);
            if(_deps.policy.graphCapture.has_value())
            {
                // The replay is judged against this same oracle output, so it has to
                // outlive this call.
                _oracleOutputs = std::move(refOutputs);
                _replayVerifier = [this, site = result.site, verifier](OutputTensors& outputs) {
                    return compareOutputs(outputs, _oracleOutputs, site, verifier);
                };
            }
            return outcome;
        }
        case RefStatus::CAPABILITY_MISS:
            if(_deps.policy.benchmarkReference)
            {
                _referenceBenchmarks.back().status = ReferenceBenchmarkStatus::DECLINED;
            }
            chain.declined(label + " (cannot run this op: " + result.message + ")");
            break;
        case RefStatus::RUNTIME_ERROR:
        {
            if(_deps.policy.benchmarkReference)
            {
                _referenceBenchmarks.back().status = ReferenceBenchmarkStatus::ERRORED;
            }
            // "the next reference", not a name: the next candidate has not been probed
            // yet and may turn out not to be applicable.
            std::string context;
            if(chain.mode != VerificationMode::AUTO)
            {
                context = std::string("verification-mode=") + modeName(chain.mode);
            }
            else if(lastResort)
            {
                context = "auto mode, last resort";
            }
            else
            {
                context = "auto mode, falling through to the next reference";
            }
            std::string entry = label;
            entry.append(" (errored: ").append(result.message).append(")");
            std::string error = label;
            error.append(" errored (").append(context).append("): ").append(result.message);
            referenceErrored(chain, std::move(entry), std::move(error));
            break;
        }
        case RefStatus::HARNESS_ERROR:
            if(_deps.policy.benchmarkReference)
            {
                _referenceBenchmarks.back().status = ReferenceBenchmarkStatus::ERRORED;
            }
            // Not the reference's fault, so it neither falls through to the next one nor
            // goes in the reference-error report.
            return VerificationOutcome::failed(VerificationDepth::EXECUTED,
                                               FailureOrigin::HARNESS,
                                               label + " was not run: " + result.message);
        default:
            return VerificationOutcome::failed(
                VerificationDepth::EXECUTED, FailureOrigin::HARNESS, "Unknown RefStatus");
        }
    }

    // The chain is spent. An oracle that broke and one that declined are different
    // verdicts: the first is a bug in the oracle, the second leaves the bundle
    // unverifiable.
    if(chain.lastErrored())
    {
        return lastOracleErrored(chain);
    }
    return noOracle(chain);
}

VerificationOutcome
    IntegrationBundleVerificationHarness::lastOracleErrored(const OracleChain& chain) const
{
    // Led by the reference error as recorded, so the FAIL and its entry in the
    // reference-error report read the same.
    std::string message = *chain.tried.back().error;
    message.append("; ").append(describeTried(chain));
    message.append(" (").append(_bundlePath.string()).append(")");
    return VerificationOutcome::failed(
        VerificationDepth::EXECUTED, FailureOrigin::ORACLE, std::move(message));
}

VerificationOutcome IntegrationBundleVerificationHarness::noOracle(const OracleChain& chain)
{
    const bool refErrored = chain.anyErrored();
    std::string reason;
    if(refErrored)
    {
        reason = "a reference executor errored (see the reference-error report) and ";
    }
    // Auto mode exhausted every oracle; an explicit mode only the one it demanded.
    reason.append(chain.mode == VerificationMode::AUTO
                      ? "no oracle can verify this bundle"
                      : "the requested oracle cannot verify this bundle");
    reason.append("; ").append(describeTried(chain));

    return VerificationOutcome::failed(VerificationDepth::EXECUTED,
                                       refErrored ? FailureOrigin::ORACLE : FailureOrigin::HARNESS,
                                       recordUnverifiable(reason));
}

std::string IntegrationBundleVerificationHarness::describeTried(const OracleChain& chain) const
{
    std::string tried = "tried: ";
    for(std::size_t i = 0; i < chain.tried.size(); ++i)
    {
        tried.append(i == 0 ? "" : ", ").append(chain.tried[i].entry);
    }
    // An explicit mode never consults golden data. Say so when it is there, so the
    // message does not send anyone looking for data that is sitting in the bundle.
    if(chain.mode != VerificationMode::AUTO && _bundle->hasGoldenOutputs)
    {
        tried.append("; golden data is present but not used under --verification-mode=")
            .append(modeName(chain.mode));
    }
    return tried;
}

// ---- inputs ----------------------------------------------------------------

std::optional<VerificationOutcome> IntegrationBundleVerificationHarness::prepareInputs()
{
    if(!_bundle->blobs.has_value())
    {
        return fillBundleInputs();
    }

    if(!_bundle->metadata.aliases.empty())
    {
        return VerificationOutcome::failed(VerificationDepth::NOT_REACHED,
                                           FailureOrigin::HARNESS,
                                           "aliases cannot be used with tensor data read from "
                                           "blobs, which store each tensor apart ("
                                               + _bundlePath.string() + ")");
    }

    // Tensors read from blobs are unpacked, but the engine reads sub-byte operands
    // packed, and only fillBundleInputs() builds the packed set.
    const auto wrapper = _bundle->graphWrapper();
    const std::set<int64_t> outputUids(_bundle->outputTensorUids.begin(),
                                       _bundle->outputTensorUids.end());
    for(const auto& [uid, attrs] : wrapper.getTensorMap())
    {
        if(!attrs->virtual_() && outputUids.count(uid) == 0
           && hipdnn_test_sdk::detail::isSubByteDataType(attrs->data_type()))
        {
            return unverifiable("sub-byte input " + std::to_string(uid)
                                + " has no packed copy for the engine");
        }
    }

    // Read here, not at registration, so a golden bundle holds its tensors only while
    // its own test runs. A blob that is unreadable or the wrong size fails this test
    // instead of quietly dropping it from the run. Under --benchmark-reference the
    // golden outputs are read later, inside the reference timing; see
    // compareAgainstGolden().
    try
    {
        _inputs = _deps.policy.benchmarkReference ? _bundle->loadInputs() : _bundle->loadTensors();
        _inputsFromRecipes = false;
    }
    catch(const std::exception& e)
    {
        return VerificationOutcome::failed(VerificationDepth::NOT_REACHED,
                                           FailureOrigin::HARNESS,
                                           std::string("tensor data failed to load: ") + e.what()
                                               + " (" + _bundlePath.string() + ")");
    }
    return std::nullopt;
}

const std::unordered_map<int64_t, hipdnn_test_sdk::utilities::RaggedLengthUid>&
    IntegrationBundleVerificationHarness::cachedRaggedLengthUids() const
{
    if(!_raggedLengthUidsCache.has_value())
    {
        _raggedLengthUidsCache
            = hipdnn_test_sdk::utilities::raggedLengthSpecs(_bundle->graphWrapper().getGraph());
    }
    return *_raggedLengthUidsCache;
}

std::optional<VerificationOutcome> IntegrationBundleVerificationHarness::fillBundleInputs()
{
    const auto wrapper = _bundle->graphWrapper();
    const auto& tensorAttrMap = wrapper.getTensorMap();

    // Random offsets would send the engine reading out of bounds, so every offset and
    // seq_len tensor of a ragged graph must have its exact values in the metadata.
    std::unordered_map<int64_t, hipdnn_test_sdk::utilities::RaggedLengthUid> lengthUids;
    try
    {
        lengthUids = cachedRaggedLengthUids();
    }
    catch(const std::exception& e)
    {
        return VerificationOutcome::failed(VerificationDepth::NOT_REACHED,
                                           FailureOrigin::HARNESS,
                                           std::string("ragged graph cannot be filled: ") + e.what()
                                               + " (" + _bundlePath.string() + ")");
    }
    std::string missingValues;
    for(const int64_t uid : detail::raggedIndexUids(wrapper.getGraph(), tensorAttrMap))
    {
        if(!_inputFillRecipes.isSet(uid)
           || _inputFillRecipes.fill(uid).kind != FillRecipe::Kind::VALUES)
        {
            missingValues.append(missingValues.empty() ? "" : ", ").append(std::to_string(uid));
        }
    }
    if(!missingValues.empty())
    {
        return unverifiable("ragged inputs need exact offset values or golden blobs; tensor(s) "
                            + missingValues + " have no values fill spec");
    }

    const std::set<int64_t> outputUids(_bundle->outputTensorUids.begin(),
                                       _bundle->outputTensorUids.end());

    // A view has no tensor of its own: the variant pack points it into its owner.
    const auto& aliases = _bundle->metadata.aliases;
    std::set<int64_t> viewUids;
    for(const auto& alias : aliases)
    {
        viewUids.insert(alias.uid);
    }

    InputTensorMap inputs;
    std::vector<int64_t> leafInputUids;
    bool anySubByte = false;
    for(const auto& [uid, attrs] : tensorAttrMap)
    {
        if(attrs->virtual_() || outputUids.count(uid) != 0)
        {
            continue;
        }
        leafInputUids.push_back(uid);
        anySubByte = anySubByte || hipdnn_test_sdk::detail::isSubByteDataType(attrs->data_type());
        if(viewUids.count(uid) == 0)
        {
            inputs[uid] = hipdnn_test_sdk::detail::createTensorFromAttribute(*attrs);
        }
    }

    // Sub-byte graphs fill twice, once unpacked and once packed, and the two sets must
    // hold the same values. rocRAND does not fill sub-byte types and its stream differs
    // from the host's, so a graph with any sub-byte tensor is filled on the host
    // throughout. That is a deliberately conservative choice, not a correctness
    // requirement: a large non-sub-byte operand would get the same device values in
    // both sets, so relaxing it would only buy back speed on the large MX shapes.
    DeviceInputFiller* const device
        = _deps.policy.useDevice() && !anySubByte ? _deps.deviceFiller.get() : nullptr;

    // A recipe that cannot fill its tensor is an error in the bundle's metadata, not a
    // limit of the harness, so it fails the test.
    const auto fillFailure = [this](const FillResult& result) {
        if(result.status == FillResult::Status::INVALID)
        {
            return VerificationOutcome::failed(VerificationDepth::NOT_REACHED,
                                               FailureOrigin::HARNESS,
                                               "input fill failed: " + result.reason + " ("
                                                   + _bundlePath.string() + ")");
        }
        return unverifiable(result.reason);
    };

    const auto fillSet
        = [&](InputTensorMap& tensors, FillResult& result) -> std::optional<VerificationOutcome> {
        try
        {
            result = hipdnn_integration_tests::fillInputs(wrapper.getGraph(),
                                                          tensors,
                                                          leafInputUids,
                                                          _inputFillRecipes,
                                                          *_deps.referenceExecutors,
                                                          device,
                                                          aliases);
        }
        catch(const DeviceInputError& e)
        {
            // The device failed, not the graph, so this is a failure and not an
            // "unverifiable" skip that would let the run go green.
            return VerificationOutcome::failed(
                VerificationDepth::NOT_REACHED,
                FailureOrigin::HARNESS,
                std::string(e.what()) + " (" + _bundlePath.string()
                    + "); set HIPDNN_TEST_HOST_INPUT_FILL=1 to fill on the host");
        }
        catch(const std::exception& e)
        {
            return VerificationOutcome::failed(VerificationDepth::NOT_REACHED,
                                               FailureOrigin::HARNESS,
                                               std::string("input fill failed: ") + e.what() + " ("
                                                   + _bundlePath.string() + ")");
        }
        if(!result.filled)
        {
            return fillFailure(result);
        }
        return std::nullopt;
    };

    FillResult fillResult;
    if(auto failure = fillSet(inputs, fillResult))
    {
        return failure;
    }
    _deviceFilledInputs = fillResult.deviceFilled;

    if(anySubByte)
    {
        InputTensorMap packed;
        for(const int64_t uid : leafInputUids)
        {
            if(viewUids.count(uid) == 0)
            {
                packed[uid] = hipdnn_test_sdk::detail::createTensorFromAttribute(
                    *tensorAttrMap.at(uid), /*packSubByteElements=*/true);
            }
        }

        FillResult packedFill;
        if(auto failure = fillSet(packed, packedFill))
        {
            return failure;
        }
        _packedInputs = std::move(packed);
    }

    _inputs = std::move(inputs);
    _inputsFromRecipes = true;
    return checkRaggedLayouts(lengthUids);
}

std::optional<VerificationOutcome> IntegrationBundleVerificationHarness::checkRaggedLayouts(
    const std::unordered_map<int64_t, hipdnn_test_sdk::utilities::RaggedLengthUid>& lengthUids)
    const
{
    const auto wrapper = _bundle->graphWrapper();
    for(const auto& [uid, attrs] : wrapper.getTensorMap())
    {
        if(attrs->virtual_() || !attrs->ragged_offset_tensor_uid().has_value())
        {
            continue;
        }
        std::string problem;
        try
        {
            const auto footprint = detail::raggedLayoutFootprint(*attrs, _inputs, lengthUids);
            // An output buffer is sized to its footprint; an input has its dense size.
            const auto input = _inputs.find(uid);
            if(input != _inputs.end() && footprint.elementSpace > input->second->elementSpace())
            {
                problem = "does not fit its buffer: its offsets reach element "
                          + std::to_string(footprint.elementSpace - 1) + ", past the "
                          + std::to_string(input->second->elementSpace())
                          + " elements of its buffer";
            }
        }
        catch(const std::exception& e)
        {
            problem = std::string("has no valid ragged layout: ") + e.what();
        }
        if(!problem.empty())
        {
            return VerificationOutcome::failed(VerificationDepth::NOT_REACHED,
                                               FailureOrigin::HARNESS,
                                               "ragged tensor " + std::to_string(uid) + " "
                                                   + problem + " (" + _bundlePath.string() + ")");
        }
    }
    return std::nullopt;
}

// ---- engine + reference runs -----------------------------------------------

void IntegrationBundleVerificationHarness::measureReference(double ReferenceBenchmarkResult::*phase,
                                                            const std::function<void()>& work)
{
    if(_deps.policy.benchmarkReference)
    {
        _deps.referenceTimer.measure(_referenceBenchmarks.back().*phase, work);
    }
    else
    {
        work();
    }
}

OutputTensors IntegrationBundleVerificationHarness::allocateSentinelOutputs(bool onDevice) const
{
    const auto wrapper = _bundle->graphWrapper();
    return detail::allocateSentinelOutputs(wrapper.getTensorMap(),
                                           _bundle->outputTensorUids,
                                           _inputs,
                                           cachedRaggedLengthUids(),
                                           onDevice);
}

TensorMap& IntegrationBundleVerificationHarness::variantPackInputs(bool useDevice)
{
    return (useDevice && !_packedInputs.empty()) ? _packedInputs : _inputs;
}

std::unordered_map<int64_t, void*>
    IntegrationBundleVerificationHarness::buildVariantPack(OutputTensors& outputs, bool useDevice)
{
    const auto wrapper = _bundle->graphWrapper();
    try
    {
        return detail::buildVariantPack(variantPackInputs(useDevice),
                                        outputs,
                                        wrapper.getTensorMap(),
                                        _bundle->outputTensorUids,
                                        useDevice,
                                        _bundle->metadata.aliases);
    }
    catch(const std::invalid_argument& e)
    {
        throw std::invalid_argument(std::string(e.what()) + " (" + _bundlePath.string() + ")");
    }
}

detail::StartOffsetStaging IntegrationBundleVerificationHarness::stageStartOffsets(
    std::unordered_map<int64_t, void*>& variantPack, OutputTensors& outputs, bool useDevice)
{
    try
    {
        return {variantPack,
                variantPackInputs(useDevice),
                outputs,
                _bundle->metadata.startOffsets,
                _bundle->metadata.aliases,
                useDevice};
    }
    catch(const detail::DeviceOutputError& e)
    {
        throw detail::DeviceOutputError(std::string(e.what()) + " (" + _bundlePath.string() + ")");
    }
    catch(const std::invalid_argument& e)
    {
        throw std::invalid_argument(std::string(e.what()) + " (" + _bundlePath.string() + ")");
    }
}

IntegrationBundleVerificationHarness::EngineRunResult
    IntegrationBundleVerificationHarness::runEngine(GraphSession& session)
{
    // Decided once, in openGraph(), so applicability is one fact rather than three
    // opinions. A test states what it is simulating by setting engines.accepted on
    // the session it hands back.
    if(!session.engines.accepted)
    {
        return declinedByApplicability(session);
    }

    EngineRunResult run;

    run.outputs = allocateSentinelOutputs(_deps.policy.useDevice());
    auto variantPack = buildVariantPack(run.outputs, _deps.policy.useDevice());
    // The references run on the tensors themselves; only the engine sees the moved copies.
    auto staging = stageStartOffsets(variantPack, run.outputs, _deps.policy.useDevice());

    // The runner reports rather than asserts, so "the engine broke" is a value here
    // instead of a disposition read back off GTest, which cannot tell an engine
    // assertion apart from any other fatal failure in the same test.
    const EngineOpResult result
        = _deps.engineRunner->execute(session, _engineUnderTest, variantPack);

    run.plansBuilt = result.plansBuilt;

    if(result.declined)
    {
        run.status = EngineStatus::DECLINED;
        run.message = result.message;
        return run;
    }
    if(!result.ok)
    {
        run.status = EngineStatus::ERRORED;
        run.message = result.message;
        return run;
    }

    // The engine may run asynchronously, so a fault in its work on a moved copy can
    // first show here.
    if(const hipError_t status = staging.waitForEngine(); status != hipSuccess)
    {
        run.status = EngineStatus::ERRORED;
        run.message = describeDeviceWaitFailure(status);
        return run;
    }
    try
    {
        staging.copyOutputsBack();
    }
    catch(const detail::DeviceOutputError& e)
    {
        throw detail::DeviceOutputError(std::string(e.what()) + " (" + _bundlePath.string() + ")");
    }
    markOutputsModified(run.outputs);
    run.status = EngineStatus::RAN;
    return run;
}

IntegrationBundleVerificationHarness::EngineRunResult
    IntegrationBundleVerificationHarness::declinedByApplicability(const GraphSession& session) const
{
    const auto summary = std::to_string(_bundle->outputTensorUids.size()) + " output tensor(s), "
                         + std::to_string(session.engines.rankedIds.size()) + " ranked engine(s)";
    EngineRunResult run;
    run.status = EngineStatus::DECLINED;
    run.message = _engineUnderTest.has_value()
                      ? "Engine " + _engineUnderTest->name + " does not support this graph ("
                            + summary + ")"
                      : "No engine supports this graph (" + summary + ")";
    return run;
}

IntegrationBundleVerificationHarness::EngineRunResult
    IntegrationBundleVerificationHarness::runEngineViaFirstExecuteCapture(
        GraphSession& session, hipStreamCaptureMode mode, CaptureResult& captureResult)
{
    // Applicability is one fact, decided once in openGraph().
    if(!session.engines.accepted)
    {
        return declinedByApplicability(session);
    }

    EngineRunResult run;

    // build_plans() only: this session's plan must still be unexecuted when the
    // capture below runs, or the capture is not the plan's first execute.
    const EngineOpResult built = _deps.engineRunner->buildPlans(session, _engineUnderTest);
    run.plansBuilt = built.plansBuilt;
    if(built.declined)
    {
        run.status = EngineStatus::DECLINED;
        run.message = built.message;
        return run;
    }
    if(!built.ok)
    {
        run.status = EngineStatus::ERRORED;
        run.message = built.message;
        return run;
    }

    const bool useDevice = _deps.policy.useDevice();
    run.outputs = allocateSentinelOutputs(useDevice);
    auto variantPack = buildVariantPack(run.outputs, useDevice);

    CaptureSettings settings = *_deps.policy.graphCapture;
    settings.mode = mode;
    // One replay is enough to populate run.outputs for the comparison below; the
    // remaining modes replay the configured number of times once an oracle exists.
    settings.replays = 1;
    ReplayHooks hooks;
    hooks.resetOutputs = [&] { resetOutputsToSentinel(run.outputs, useDevice); };
    hooks.checkOutputs = [&] {
        // No oracle exists yet: the caller compares run.outputs once this returns.
        markOutputsModified(run.outputs);
        return true;
    };

    captureResult = _deps.engineRunner->captureReplay(session, variantPack, settings, hooks);

    if(captureResult.status == CaptureResult::Status::DECLINED)
    {
        run.status = EngineStatus::DECLINED;
        run.message = captureResult.message;
        return run;
    }
    if(captureResult.status != CaptureResult::Status::REPLAYED)
    {
        run.status = EngineStatus::ERRORED;
        run.message
            = captureResult.message.empty() ? "graph capture failed" : captureResult.message;
        return run;
    }

    run.status = EngineStatus::RAN;
    return run;
}

// In the first-execute lane the Global-mode capture is the engine run itself: it runs
// inside runEngineViaFirstExecuteCapture(), and its replay supplies the output the
// verdict is graded on. A decline or failure there ends the test as skipped or failed
// before any capture is reported, so it shows in the test counts and not in the capture
// tally's declined or failed counts. The Global-mode capture is reported, and counted,
// only once the engine has run.
VerificationOutcome
    IntegrationBundleVerificationHarness::runGoldenModeViaFirstExecuteCapture(GraphSession& session)
{
    CaptureResult globalCapture;
    auto engine
        = runEngineViaFirstExecuteCapture(session, hipStreamCaptureModeGlobal, globalCapture);
    if(engine.status != EngineStatus::RAN)
    {
        return engineDidNotRun(engine);
    }
    auto outcome = compareAgainstGolden(engine.outputs);
    _replayVerifier = [this](OutputTensors& outputs) { return compareAgainstGolden(outputs); };
    recordFirstExecuteCapture(hipStreamCaptureModeGlobal, std::move(globalCapture));
    if(outcome.status == OutcomeStatus::PASSED && outcome.depth == VerificationDepth::VERIFIED)
    {
        captureRemainingFirstExecuteModes();
    }
    return outcome;
}

VerificationOutcome IntegrationBundleVerificationHarness::runReferenceModeViaFirstExecuteCapture(
    GraphSession& session)
{
    CaptureResult globalCapture;
    auto engine
        = runEngineViaFirstExecuteCapture(session, hipStreamCaptureModeGlobal, globalCapture);
    if(engine.status != EngineStatus::RAN)
    {
        return engineDidNotRun(engine);
    }

    auto outcome = verifyAgainstReferenceOracles(engine.outputs);
    recordFirstExecuteCapture(hipStreamCaptureModeGlobal, std::move(globalCapture));
    if(outcome.status == OutcomeStatus::PASSED && outcome.depth == VerificationDepth::VERIFIED)
    {
        captureRemainingFirstExecuteModes();
    }
    return outcome;
}

IntegrationBundleVerificationHarness::RefRunResult
    IntegrationBundleVerificationHarness::runReferenceCapturingOutputs(const ResolvedReference& ref,
                                                                       OutputTensors& refOutputs)
{
    // Only an executor that asks for device pointers gets them. Handing host memory
    // to an executor that wants device memory — or the reverse — is a silent crash,
    // not an error, and the executor is the one that knows which it needs.
    bool useDevice = false;
    std::optional<std::string> harnessError;

    // isApplicable() already said yes in probeReference(); execute() can
    // still throw a ReferenceCapabilityError for what that check could not see.
    try
    {
        IReferenceGraphExecutor& executor = *ref.executor;
        VariantPack variantPack;
        measureReference(&ReferenceBenchmarkResult::prepareMs, [&] {
            useDevice = _deps.policy.useDevice() && executor.requiresDeviceMemory();
            refOutputs = allocateSentinelOutputs(useDevice);
            try
            {
                variantPack = buildVariantPack(refOutputs, useDevice);
            }
            catch(const std::invalid_argument& e)
            {
                // The variant pack is the harness's, so a fault in it is never the reference's.
                harnessError = e.what();
            }
        });
        if(harnessError.has_value())
        {
            return {RefStatus::HARNESS_ERROR, *harnessError};
        }
        measureReference(&ReferenceBenchmarkResult::executeMs, [&] {
            executor.execute(_bundle->graphBuffer.data(), _bundle->graphBuffer.size(), variantPack);
        });
    }
    catch(const ReferenceCapabilityError& e)
    {
        return {RefStatus::CAPABILITY_MISS, e.what()};
    }
    catch(const ReferenceBenchmarkError& e)
    {
        // A failed synchronize: HARNESS_ERROR fails the test without a fallback,
        // where the RUNTIME_ERROR the catch below gives would try the next reference.
        return {RefStatus::HARNESS_ERROR, e.what()};
    }
    catch(const detail::DeviceOutputError& e)
    {
        return {RefStatus::HARNESS_ERROR, e.what()};
    }
    catch(const std::exception& e)
    {
        return {RefStatus::RUNTIME_ERROR, e.what()};
    }

    detail::markOutputsModified(refOutputs, useDevice);
    return {RefStatus::RAN, {}, useDevice ? ValidationSite::DEVICE : ValidationSite::HOST};
}

void IntegrationBundleVerificationHarness::markOutputsModified(OutputTensors& outputs) const
{
    detail::markOutputsModified(outputs, _deps.policy.useDevice());
}

void IntegrationBundleVerificationHarness::benchmarkIfVerified(GraphSession& session,
                                                               OutputTensors& engineOutputs,
                                                               const VerificationOutcome& outcome)
{
    if(!_deps.policy.benchmark.has_value() || outcome.status != OutcomeStatus::PASSED
       || outcome.depth != VerificationDepth::VERIFIED)
    {
        return;
    }
    // A throw here must not reach TestBody()'s catch: it would replace the verified
    // PASS with a harness failure and change the support-claim verdict.
    try
    {
        auto variantPack = buildVariantPack(engineOutputs, _deps.policy.useDevice());
        auto staging = stageStartOffsets(variantPack, engineOutputs, _deps.policy.useDevice());
        _benchmark = _deps.engineRunner->benchmark(session, variantPack, *_deps.policy.benchmark);

        // The benchmark may run asynchronously, so a fault in its work on the moved
        // copies can first show here -- same as runEngine(). This also covers the
        // path where every candidate declines: unlike a successful autotune pass,
        // that path does not wait on its own, so this wait is the only thing
        // standing between the staged copies and the engine's still-running work
        // when `staging` goes out of scope below.
        if(const hipError_t status = staging.waitForEngine(); status != hipSuccess)
        {
            hipdnn_frontend::AutotuneResult failed;
            failed.errorMessage = describeDeviceWaitFailure(status);
            _benchmark = failed;
            return;
        }
        staging.copyOutputsBack();
        markOutputsModified(engineOutputs);
    }
    catch(const std::exception& e)
    {
        hipdnn_frontend::AutotuneResult failed;
        failed.errorMessage = e.what();
        _benchmark = failed;
    }
}

void IntegrationBundleVerificationHarness::captureIfVerified(GraphSession& session,
                                                             OutputTensors& engineOutputs,
                                                             const VerificationOutcome& outcome)
{
    if(!_deps.policy.graphCapture.has_value() || _deps.policy.graphCapture->firstExecute
       || outcome.status != OutcomeStatus::PASSED || outcome.depth != VerificationDepth::VERIFIED)
    {
        return;
    }
    // A throw here must not reach TestBody()'s catch, for the same reason as in
    // benchmarkIfVerified().
    try
    {
        const bool useDevice = _deps.policy.useDevice();
        auto variantPack = buildVariantPack(engineOutputs, useDevice);

        ReplayHooks hooks;
        hooks.resetOutputs = [&] { resetOutputsToSentinel(engineOutputs, useDevice); };
        hooks.checkOutputs = [&] {
            SCOPED_TRACE("graph-capture replay");
            markOutputsModified(engineOutputs);
            return _replayVerifier(engineOutputs).status == OutcomeStatus::PASSED;
        };
        _capture = _deps.engineRunner->captureReplay(
            session, variantPack, *_deps.policy.graphCapture, hooks);
    }
    catch(const std::exception& e)
    {
        _capture = CaptureResult::failed(e.what());
    }
}

void IntegrationBundleVerificationHarness::recordFirstExecuteCapture(hipStreamCaptureMode mode,
                                                                     CaptureResult result)
{
    const std::string label = std::string("first execute, ") + captureModeName(mode);
    result.message = result.message.empty() ? label : label + ": " + result.message;
    _firstExecuteCaptures.emplace_back(mode, std::move(result));
}

void IntegrationBundleVerificationHarness::captureRemainingFirstExecuteModes()
{
    const bool useDevice = _deps.policy.useDevice();
    // The three captures share one process, and a kernel code object loaded by the
    // Global-mode capture stays loaded for the next two. The free-memory check is
    // therefore meaningful for the first capture that loads each kernel code object in
    // the process; the ThreadLocal and Relaxed captures verify capturability and replay.
    for(const auto mode : {hipStreamCaptureModeThreadLocal, hipStreamCaptureModeRelaxed})
    {
        CaptureResult result;
        // A throw here must not reach TestBody()'s catch: the Global-mode capture
        // already decided the verdict runGoldenModeViaFirstExecuteCapture() /
        // runReferenceModeViaFirstExecuteCapture() return, same reason as
        // benchmarkIfVerified().
        try
        {
            // A session of its own, whose execute() never runs: the captured call is
            // the first execute of a freshly built plan.
            auto session = _deps.engineRunner->openGraph(*_bundle, _engineUnderTest);
            const EngineOpResult built = _deps.engineRunner->buildPlans(session, _engineUnderTest);
            if(!built.ok)
            {
                result = CaptureResult::failed("building a fresh plan failed: " + built.message);
            }
            else
            {
                auto outputs = allocateSentinelOutputs(useDevice);
                auto variantPack = buildVariantPack(outputs, useDevice);

                ReplayHooks hooks;
                hooks.resetOutputs = [&] { resetOutputsToSentinel(outputs, useDevice); };
                hooks.checkOutputs = [&] {
                    SCOPED_TRACE("graph-capture first-execute replay");
                    markOutputsModified(outputs);
                    return _replayVerifier(outputs).status == OutcomeStatus::PASSED;
                };

                CaptureSettings settings = *_deps.policy.graphCapture;
                settings.mode = mode;
                result = _deps.engineRunner->captureReplay(session, variantPack, settings, hooks);
            }
        }
        catch(const std::exception& e)
        {
            result = CaptureResult::failed(e.what());
        }

        const bool declined = result.status == CaptureResult::Status::DECLINED;
        recordFirstExecuteCapture(mode, std::move(result));
        // An engine without the note declines every mode alike; it would already
        // have declined the Global-mode capture, so this should not be reached, but
        // stop here too rather than pile on redundant declines.
        if(declined)
        {
            break;
        }
    }
}

// ---- comparison ------------------------------------------------------------

VerificationOutcome
    IntegrationBundleVerificationHarness::compareAgainstGolden(OutputTensors& engineOutputs)
{
    if(_deps.policy.benchmarkReference)
    {
        ReferenceBenchmarkResult result;
        result.reference = "golden";
        _referenceBenchmarks.push_back(std::move(result));
        // prepareInputs() left the golden outputs unread, so reading them is the
        // golden reference's execute phase.
        std::optional<std::string> loadError;
        measureReference(&ReferenceBenchmarkResult::executeMs, [&] {
            try
            {
                _bundle->loadGoldenOutputs(_inputs);
            }
            catch(const std::exception& e)
            {
                loadError = e.what();
            }
        });
        if(loadError.has_value())
        {
            // The same failure prepareInputs() reports for this blob without the flag.
            // Under the flag only a golden reference reads its blobs, so a corrupt blob
            // that a gpu or cpu run never compares against fails the test only without
            // the flag.
            _referenceBenchmarks.back().status = ReferenceBenchmarkStatus::ERRORED;
            return VerificationOutcome::failed(VerificationDepth::NOT_REACHED,
                                               FailureOrigin::HARNESS,
                                               "tensor data failed to load: " + *loadError + " ("
                                                   + _bundlePath.string() + ")");
        }
    }
    return compareAgainst(
        engineOutputs,
        [&](int64_t uid) -> hipdnn_data_sdk::utilities::ITensor& { return *_inputs.at(uid); },
        ValidationSite::HOST,
        Verifier::GOLDEN);
}

VerificationOutcome IntegrationBundleVerificationHarness::compareOutputs(
    OutputTensors& engineOutputs, OutputTensors& expected, ValidationSite site, Verifier verifier)
{
    return compareAgainst(
        engineOutputs,
        [&](int64_t uid) -> hipdnn_data_sdk::utilities::ITensor& { return *expected.at(uid); },
        site,
        verifier);
}

VerificationOutcome
    IntegrationBundleVerificationHarness::compareAgainst(OutputTensors& engineOutputs,
                                                         const ExpectedTensorLookup& expectedFor,
                                                         ValidationSite site,
                                                         Verifier verifier)
{
    auto wrapper = _bundle->graphWrapper();
    const auto validationSite = resolveValidationSite(_deps.policy.validator, site);
    if(_deps.policy.benchmarkReference)
    {
        _referenceBenchmarks.back().validator
            = validationSite == ValidationSite::DEVICE ? "gpu" : "cpu";
        // The comparison below would make these copies anyway. Doing them here moves
        // the transfer into the reference's timing and out of the comparison's.
        measureReference(&ReferenceBenchmarkResult::materializeMs, [&] {
            for(const auto uid : _bundle->outputTensorUids)
            {
                auto& expected = expectedFor(uid);
                if(validationSite == ValidationSite::DEVICE)
                {
                    static_cast<void>(expected.rawDeviceData());
                }
                else
                {
                    static_cast<void>(expected.rawHostData());
                }
            }
        });
    }
    // defaultTolerance() rather than resolveTolerance(): the TOML tolerance override is
    // applied by gradingForTensor(), which reads the validator override first and so is
    // the only place that can log the check that actually graded this tensor.
    //
    // A half, bfloat16 or float output of a convolution graph (forward, backward data or
    // backward weights) is graded with the dynamic tolerance computed from the graph and its
    // input statistics instead of the fixed per-op default. Inputs filled from a recipe take
    // their statistics from the recipe, at no cost; inputs read from golden blobs are scanned on
    // the host, once; a scalar baked into the graph is read from the graph (convErrorScale() asks
    // this lookup only for the rest). The scale is that of one output, computed the first time
    // the output is graded, and only when it needs it. The tolerance lookup gets the label of an
    // output, not its uid (a uid is not stable between a C++ graph test and the bundle captured
    // from it): the label names the output here, and an output that shares its label with
    // another has the per-op default.
    //
    // A half, bfloat16 or float output of a graph that is one SDPA backward node is graded with
    // the dynamic tolerance computed from the largest absolute value of the reference output of
    // that tensor. An output with live rows, a ragged output and an output that shares its label
    // with another have the per-op default.
    std::map<int64_t, std::optional<tolerance::InputMoments>> momentsCache;
    const auto momentsFor = [&](int64_t uid) -> std::optional<tolerance::InputMoments> {
        const auto cached = momentsCache.find(uid);
        if(cached != momentsCache.end())
        {
            return cached->second;
        }
        std::optional<tolerance::InputMoments> moments;
        if(_inputsFromRecipes)
        {
            moments = tolerance::recipeMoments(_inputFillRecipes.fill(uid));
        }
        else if(const auto it = _inputs.find(uid); it != _inputs.end())
        {
            moments
                = tolerance::hostMoments(*it->second, wrapper.getTensorMap().at(uid)->data_type());
        }
        momentsCache.emplace(uid, moments);
        return moments;
    };
    std::map<int64_t, std::optional<tolerance::ConvErrorScale>> convScales;
    const auto outputUidOf = [&](const std::string& label) -> std::optional<int64_t> {
        std::optional<int64_t> found;
        for(const auto uid : _bundle->outputTensorUids)
        {
            if(bundle::tensorLabel(uid, *wrapper.getTensorMap().at(uid)) != label)
            {
                continue;
            }
            if(found.has_value())
            {
                return std::nullopt;
            }
            found = uid;
        }
        return found;
    };
    LiveRowMap liveRows;
    const auto toleranceFor = [&](const std::string& label,
                                  hipdnn_flatbuffers_sdk::data_objects::DataType dataType) {
        std::optional<hipdnn_test_sdk::utilities::conv::AbsRelTolerance> dynamic;
        const auto outputUid = tolerance::hasDynamicToleranceFor(dataType)
                                   ? outputUidOf(label)
                                   : std::optional<int64_t>();
        if(outputUid.has_value())
        {
            auto convScale = convScales.find(*outputUid);
            if(convScale == convScales.end())
            {
                convScale = convScales
                                .emplace(*outputUid,
                                         tolerance::convErrorScale(wrapper, momentsFor, *outputUid))
                                .first;
            }
            if(convScale->second.has_value())
            {
                dynamic = convToleranceFor(
                    *convScale->second, dataType, _deps.policy.testSettings, _deps.policy.arch);
            }
        }
        if(dynamic.has_value())
        {
            return gradingForTensor(currentTestName(),
                                    label,
                                    _deps.policy.testSettings,
                                    static_cast<float>(dynamic->atol),
                                    static_cast<float>(dynamic->rtol));
        }
        if(tolerance::hasSdpaBwdDynamicToleranceFor(dataType))
        {
            const auto sdpaOutputUid = outputUidOf(label);
            const bool hasLiveRows
                = sdpaOutputUid.has_value() && liveRows.count(*sdpaOutputUid) != 0;
            const auto maxAbsOf = [&](int64_t uid) {
                return tolerance::referenceMaxAbs(
                    expectedFor(uid), wrapper.getTensorMap().at(uid)->data_type(), validationSite);
            };
            const auto& constants = tolerance::librarySdpaBwdConstants();
            const auto sdpaBand = tolerance::sdpaBwdDynamicBand(
                wrapper,
                sdpaOutputUid,
                hasLiveRows,
                maxAbsOf,
                constants,
                findTomlSdpaBwdOverride(_deps.policy.testSettings, dataType, _deps.policy.arch));
            if(sdpaBand.has_value())
            {
                return gradingForTensor(currentTestName(),
                                        label,
                                        _deps.policy.testSettings,
                                        static_cast<float>(sdpaBand->atol),
                                        static_cast<float>(sdpaBand->rtol));
            }
        }
        const auto value = tolerance::defaultTolerance(wrapper, dataType);
        return gradingForTensor(
            currentTestName(), label, _deps.policy.testSettings, value.atol, value.rtol);
    };

    // A Philox rng_dump is sanity-checked and, against a reference, compared with the
    // reference's own dump over the live positions; it stays out of the tolerance comparison.
    const auto dumps = bundle::findSdpaRngDumps(wrapper);
    for(const auto& dump : dumps)
    {
        const auto problem
            = bundle::checkRngDump(*engineOutputs.at(dump.uid), dump.dropoutProbability);
        if(!problem.empty())
        {
            ADD_FAILURE() << "Bundle: " << _bundlePath.string() << ": " << problem;
            return comparisonOutcome(false, verifier);
        }
    }
    if(verifier != Verifier::GOLDEN)
    {
        for(const auto& dump : dumps)
        {
            std::string problem;
            try
            {
                std::vector<std::unique_ptr<hipdnn_data_sdk::utilities::ITensor>> dumpViews;
                const auto lengthsOf = [&](std::optional<int64_t> seqLenUid,
                                           std::optional<int64_t> cuSeqLenUid,
                                           int64_t operandUid) -> std::vector<int64_t> {
                    if(seqLenUid.has_value())
                    {
                        const auto lengths = _inputs.find(*seqLenUid);
                        return lengths != _inputs.end()
                                   ? bundle::detail::readLengths(*lengths->second)
                                   : std::vector<int64_t>{};
                    }
                    if(cuSeqLenUid.has_value())
                    {
                        const auto cumulative = _inputs.find(*cuSeqLenUid);
                        if(cumulative == _inputs.end())
                        {
                            return {};
                        }
                        const auto offsets = bundle::detail::readLengths(*cumulative->second);
                        std::vector<int64_t> lengths;
                        for(size_t b = 1; b < offsets.size(); ++b)
                        {
                            lengths.push_back(offsets[b] - offsets[b - 1]);
                        }
                        return lengths;
                    }
                    const auto* attrs = wrapper.getTensorMap().at(operandUid);
                    const auto operand = _inputs.find(operandUid);
                    if(!attrs->ragged_offset_tensor_uid().has_value() || operand == _inputs.end())
                    {
                        return {};
                    }
                    dumpViews.push_back(bundle::detail::makeRaggedView(
                        operand->second->rawHostData(), *attrs, _inputs, cachedRaggedLengthUids()));
                    const auto layout = dumpViews.back()->raggedIterationInfo();
                    return layout.has_value() ? layout->lengths : std::vector<int64_t>{};
                };
                const auto qLengths = lengthsOf(
                    dump.lengths.seqLenQUid, dump.lengths.cuSeqLenQUid, dump.lengths.qUid);
                const auto kvLengths = lengthsOf(
                    dump.lengths.seqLenKvUid, dump.lengths.cuSeqLenKvUid, dump.lengths.kUid);
                problem = bundle::compareRngDumps(
                    *engineOutputs.at(dump.uid), expectedFor(dump.uid), qLengths, kvLengths);
            }
            catch(const std::exception& e)
            {
                return VerificationOutcome::failed(VerificationDepth::EXECUTED,
                                                   FailureOrigin::HARNESS,
                                                   std::string("rng_dump live positions cannot be "
                                                               "resolved: ")
                                                       + e.what() + " (" + _bundlePath.string()
                                                       + ")");
            }
            if(!problem.empty())
            {
                ADD_FAILURE() << "Bundle: " << _bundlePath.string() << ": " << problem;
                return comparisonOutcome(false, verifier);
            }
        }
    }
    // A filled ragged input is a dense buffer. A `like` entry reads its layout through a
    // ragged view of that buffer.
    std::vector<std::unique_ptr<hipdnn_data_sdk::utilities::ITensor>> raggedViews;
    try
    {
        liveRows = resolveLiveRows(_bundle->metadata.liveRows, wrapper, [&](int64_t uid) {
            const auto input = _inputs.find(uid);
            if(input != _inputs.end())
            {
                const auto* attrs = wrapper.getTensorMap().at(uid);
                if(attrs->ragged_offset_tensor_uid().has_value()
                   && !input->second->raggedIterationInfo().has_value())
                {
                    raggedViews.push_back(detail::makeRaggedView(
                        input->second->rawHostData(), *attrs, _inputs, cachedRaggedLengthUids()));
                    return raggedViews.back().get();
                }
                return input->second.get();
            }
            const auto output = engineOutputs.find(uid);
            return output != engineOutputs.end() ? output->second.get() : nullptr;
        });
    }
    catch(const std::exception& e)
    {
        return VerificationOutcome::failed(VerificationDepth::EXECUTED,
                                           FailureOrigin::HARNESS,
                                           std::string("metadata live_rows cannot be applied: ")
                                               + e.what() + " (" + _bundlePath.string() + ")");
    }

    const auto mismatches = bundle::compareOutputs(
        wrapper,
        bundle::comparedOutputUids(_bundle->outputTensorUids, dumps),
        engineOutputs,
        expectedFor,
        toleranceFor,
        validationSite,
        "Bundle: " + _bundlePath.string() + inputFillNote(),
        liveRows,
        resolveValidationSite(_deps.policy.validator, ValidationSite::HOST));

    // Reported one per tensor so each diff lands next to the tensor it describes;
    // the outcome carries no message because of it.
    for(const auto& mismatch : mismatches)
    {
        ADD_FAILURE() << mismatch.report;
    }

    if(_deps.policy.benchmarkReference)
    {
        _referenceBenchmarks.back().status = mismatches.empty()
                                                 ? ReferenceBenchmarkStatus::VERIFIED
                                                 : ReferenceBenchmarkStatus::MISMATCH;
    }
    return comparisonOutcome(mismatches.empty(), verifier);
}

// ---- reporting helpers -----------------------------------------------------

std::string IntegrationBundleVerificationHarness::recordUnverifiable(const std::string& reason)
{
    _deps.reporter->recordUnverifiable(_bundlePath.string(), reason);
    std::string message = "Unverifiable: ";
    message.append(reason).append(" (").append(_bundlePath.string()).append(")");
    return message;
}

VerificationOutcome IntegrationBundleVerificationHarness::unverifiable(const std::string& reason,
                                                                       VerificationDepth reached)
{
    return VerificationOutcome::skipped(reached, recordUnverifiable(reason));
}

void IntegrationBundleVerificationHarness::recordRefError(const std::string& reason)
{
    _deps.reporter->recordReferenceError(_bundlePath.string(), reason);
}

std::string IntegrationBundleVerificationHarness::inputFillNote() const
{
    if(_deviceFilledInputs == 0)
    {
        return {};
    }
    return " [" + std::to_string(_deviceFilledInputs)
           + " input tensor(s) filled on the device with rocRAND; set "
             "HIPDNN_TEST_HOST_INPUT_FILL=1 to reproduce with the host fill]";
}

std::string IntegrationBundleVerificationHarness::refLabel(ReferenceExecutorType type)
{
    return type == ReferenceExecutorType::GPU ? "GPU reference" : "CPU reference";
}

} // namespace hipdnn_integration_tests::bundle
