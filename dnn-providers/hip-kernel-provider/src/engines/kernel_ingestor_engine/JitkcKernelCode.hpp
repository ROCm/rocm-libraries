// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <jitkc/jitkc.h>

#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"

/**
 * @file JitkcKernelCode.hpp
 * @brief The jitkc kernel adapter. A UKD serves a jitkc engine in one of two shapes:
 *   - a `jitkc` source: it names a jitkc descriptor and optionally the knob vector (its
 *     `knobs`; without them the UKD's metadata is the knob vector), and the kernel is
 *     compiled for the plan's device at plan build (JIT);
 *   - a `kpack` source whose metadata carries `jitkc_descriptor` (the descriptor, relative
 *     to the UKD's directory) and `jitkc_artifact` (the launch metadata of the shipped
 *     object, schema jitkc.artifact/v0): an object compiled ahead of time for one target.
 *     It runs prebuilt for an unfused plan on that target, and is JIT-compiled from its
 *     descriptor with the artifact's `knobs` otherwise.
 *
 * Packs use it in three places:
 *   - kernel matching: checkJitkcMatch() evaluates the jitkc descriptor's knob
 *     constraints, param facts and applicability for one UKD and one problem, without compiling;
 *   - prepare: loadJitkcKernel() loads the prebuilt object or JIT-compiles, and returns the
 *     loaded code with the artifact's launch metadata;
 *   - launch: launchJitkc() packs kernel arguments by descriptor param name from the
 *     artifact's kernarg layout and launches with hipModuleLaunchKernel.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

struct JitkcArgsDeleter
{
    void operator()(jitkcArgs_t* a) const
    {
        jitkcArgsDestroy(a);
    }
};
using JitkcArgs = std::unique_ptr<jitkcArgs_t, JitkcArgsDeleter>;

JitkcArgs makeJitkcArgs();

/// The target name jitkc compiles for: the device's processor without feature flags.
std::string deviceJitkcTarget(const hipdnn_plugin_sdk::ingestor::MatchContext& context);

/// Empty when jitkc can start a compile worker for the current environment (probed lazily via
/// jitkcContextJitAvailable() using jitkc's worker search order and memoized per
/// JITKC_WORKER_PATH), else the diagnostic naming every searched path or startup failure.
std::string jitkcWorkerUnavailableReason();

/// Empty when the UKD's knob vector serves @p problem on this device, else the reason.
/// Never compiles. When @p requiresJit is true (a fused graph) or the entry is not prebuilt
/// for this device, checks jitkcWorkerUnavailableReason() (lazily probing via
/// jitkcContextJitAvailable() and memoizing per JITKC_WORKER_PATH), and for an unfused JIT
/// entry declines if its unfused compile failed earlier in this process. An unfused prebuilt
/// entry needs no worker and never triggers a worker probe or declines on compile failures.
/// With HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1 (the jitkc integration lanes), a missing worker
/// does not decline: the entry matches and its plan build fails with the worker's diagnostic.
std::string checkJitkcMatch(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                            const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                            const jitkcArgs_t& problem,
                            bool requiresJit = false);

/// A loaded jitkc kernel: the code and the artifact that describes how to launch it.
struct JitkcLoadedKernel
{
    std::shared_ptr<const jitkcArtifact_t> artifact;
    IngestorKernelCode code;
    /// True when the code is the shipped object; false when it was JIT-compiled.
    bool prebuilt = false;
};

/// Loads the UKD's kernel for the plan's device, with @p fusionJson (may be null).
///
/// A `kpack` UKD with a non-empty `jitkc_artifact` whose `target` is this device's runs
/// prebuilt when @p fusionJson is null: its code object is read once from the archive and
/// checked against the UKD's sha256, the module and the artifact are both built from those
/// bytes, and the artifact's symbol, target and argument layout must agree with the UKD.
/// The artifact is memoized per (UKD id, target). No compile worker starts.
///
/// Every other case JIT-compiles the knob vector: the artifact's `knobs` when the UKD
/// carries one, else the `jitkc` source's own `knobs` when it names them (each a boolean,
/// integer or string knob the descriptor declares), else its metadata without the `jitkc_*`
/// fields. Compiles always run in jitkc's supervised compile worker, so a compiler crash,
/// hang or memory blow-up is a failed compile, not a host crash. Compiled artifacts are
/// memoized in-process by computeJitkcCompileKey().
///
/// @throws HipdnnPluginException with HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE when a compile
///         fails (unsupported knob, an explicit knob the descriptor does not declare or
///         cannot take, generation or codegen error, worker failure): the failure
///         is logged and remembered under its compile key, so the plan builder skips this
///         candidate now and later plans with the same key decline it (checkJitkcMatch() for the
///         unfused key). HIPDNN_PLUGIN_STATUS_INVALID_VALUE for a malformed descriptor or
///         kernel file, and for a prebuilt object that fails its checks.
JitkcLoadedKernel loadJitkcKernel(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                  const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                                  const char* fusionJson);

/// Forgets every prebuilt artifact and drops the prebuilt module cache's references, so the
/// next prebuilt load reads its object from the archive again. A live plan keeps the module
/// and artifact it holds. The jitkc packs' module-cache resets call it.
void resetJitkcPrebuiltCaches();

/// The key a compile of the UKD is memoized and remembered as failed under: the resolved
/// descriptor path, the canonical knob vector loadJitkcKernel() compiles (never a `jitkc_*`
/// field), @p target, and @p fusionJson or `none` when it is null.
/// @throws HipdnnPluginException INVALID_VALUE when the UKD is not a jitkc kernel or its
///         `jitkc_artifact` is malformed.
std::string computeJitkcCompileKey(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                                   const std::string& target,
                                   const char* fusionJson);

/// Whether the artifact's kernel arguments sit where @p signature puts them, each at its size's
/// natural alignment (at most 8): the packed block a pack's launch builds then fits it unchanged.
bool hasArgumentLayout(const jitkcArtifact_t& artifact,
                       const std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>& signature);

/// For a pack whose dispatch marshals its own argument list (@p signature) and launches a
/// jitkc port of its prebuilt kernel (same symbol, same arguments): when @p kernel is a
/// single `jitkc` launch, compiles it for the plan's device and returns its code; for any
/// other kind returns nothing, and the pack loads its prebuilt object as before.
/// @throws HipdnnPluginException NOT_APPLICABLE on a failed compile (see
///         loadJitkcKernel), INVALID_VALUE when the compiled kernel's arguments are not
///         laid out as @p signature.
std::optional<IngestorKernelCode> compileJitkcForSignature(
    const hipdnn_plugin_sdk::ingestor::MatchContext& context,
    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
    const std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>& signature);

/// Sets grid, block and dynamic LDS on @p code from the artifact's launch formulas.
void applyJitkcLaunchDims(IngestorKernelCode& code,
                          const jitkcArtifact_t& artifact,
                          const jitkcArgs_t& args);

/// Packs @p args with the artifact's kernarg layout and launches on @p stream.
void launchJitkc(const IngestorKernelCode& code,
                 const jitkcArtifact_t& artifact,
                 const jitkcArgs_t& args,
                 hipStream_t stream);

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif
