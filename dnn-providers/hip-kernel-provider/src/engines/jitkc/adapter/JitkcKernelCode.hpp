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
 *   - a `jitkc` source: it names a jitkc descriptor, its metadata without the `jitkc_*`
 *     fields is the knob vector (each field a knob the descriptor declares), and the kernel is
 *     compiled at plan build (JIT) for the target its metadata's `jitkc_target` names (a
 *     generic target with the device's processor as a member), else for the device's processor;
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
/// Never compiles. A UKD whose knobs the descriptor refuses (a field that is not a declared
/// knob, a value of another type or outside its domain; see loadJitkcKernel()) is declined with
/// the reason, which is also logged once as a warning. When @p requiresJit is true (a fused graph) or the entry is not prebuilt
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

// ---------------------------------------------------------------------------------------------
// jitKC engines' interim instance ranking (docs/jitkc-engines.md, "Instance ranking"). Only the
// jitKC family-pack helper (JitkcFamilyPack.hpp) calls these, under each jitKC engine's own score
// symbol; no other engine's ranking and no shared catalog sort uses them. A trained UHD model for
// an engine replaces the rule.
// ---------------------------------------------------------------------------------------------

/// The problems of the specificity lattice: each integer scalar param of the descriptor takes
/// every value 1..JITKC_SPECIFICITY_LATTICE once (param j, in descriptor order, at point i is
/// 1 + (i * (2j + 1)) mod JITKC_SPECIFICITY_LATTICE).
constexpr int64_t JITKC_SPECIFICITY_LATTICE = 1024;

/// How specific the UKD's knob vector is on this device: the number of lattice problems its
/// descriptor's param facts, applicability and launch limits decline (jitkcKernelCheckArgs with
/// the entry's knobs and only the integer params set). 0 is a generic entry, one that accepts
/// every problem the engine supports; a divisibility requirement `cols % 8 == 0` declines 7/8 of
/// the lattice (896), a fixed extent nearly all of it. Never compiles; memoized per (descriptor,
/// knob vector, target).
/// @throws HipdnnPluginException INVALID_VALUE when the UKD is not a jitkc kernel or its knobs
///         are malformed (the ranker then degrades to declared order).
int64_t jitkcSpecificity(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                         const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// Whether the UKD is a shipped object for this device (a `kpack` entry whose artifact was
/// compiled for the device's processor, or for a generic target with it as a member), not a JIT
/// entry.
bool isJitkcShippedFor(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                       const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The target the UKD's instance is compiled for on this device, as declared, never retargeted:
/// a shipped object's artifact target (the processor or a generic target); otherwise the UKD's
/// `jitkc_target` metadata when it carries one; otherwise the device's processor. JIT and fused
/// compiles, compile keys, compile-failure keys and argument checks all use it.
/// @throws HipdnnPluginException INVALID_VALUE when the UKD is not a jitkc kernel, and
///         NOT_APPLICABLE when its `jitkc_target` is neither the device's processor nor a
///         generic target containing it (checkJitkcMatch() declines such an entry).
std::string jitkcInstanceTarget(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// Whether the UKD's instance targets the device's processor (jitkcInstanceTarget), not a
/// generic target.
bool isJitkcProcessorSpecificFor(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                 const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The score a jitKC engine's ranker returns: higher ranks first, ordered by
///   1. @p specificity (more specific first; never overridden by the keys below);
///   2. @p tieBreak, the engine's own native score, within one specificity;
///   3. @p processorSpecific (an instance for the device's processor) before a generic-target
///      one, then @p shipped before JIT, within tie-break scores equal to a relative 3e-8.
/// The tie-break is folded monotonically into [1/8, 7/8) and added to the integer specificity,
/// so a finite tie-break never reaches the next specificity; NaN ranks lowest within its
/// specificity.
double jitkcInstanceRankScore(int64_t specificity,
                              double tieBreak,
                              bool processorSpecific,
                              bool shipped);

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
/// A `kpack` UKD with a non-empty `jitkc_artifact` whose `target` is this device's processor,
/// or a generic target with it as a member, runs prebuilt when @p fusionJson is null: its code object is read once from the archive and
/// checked against the UKD's sha256, the module and the artifact are both built from those
/// bytes, and the artifact's symbol, target and argument layout must agree with the UKD.
/// The artifact is memoized per (UKD id, target). No compile worker starts.
///
/// Every other case JIT-compiles the knob vector for jitkcInstanceTarget(): the artifact's `knobs` when the UKD
/// carries one, else its metadata without the `jitkc_*` fields. Every artifact knob and every
/// non-`jitkc_*` metadata field must be a knob the descriptor declares, with a string, integer
/// or bool value it accepts; nothing is skipped. Compiles always run in jitkc's supervised compile worker, so a compiler crash,
/// hang or memory blow-up is a failed compile, not a host crash. Compiled artifacts are
/// memoized in-process by computeJitkcCompileKey().
///
/// @throws HipdnnPluginException with HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, logged, when the
///         descriptor refuses the UKD's knobs (a field that is not a declared knob, a value of
///         another type or outside the knob's domain), and when a compile fails (unsupported
///         fusion, generation or codegen error, worker failure): a compile failure is also
///         remembered under its compile key, so the plan builder skips this candidate now and
///         later plans with the same key decline it (checkJitkcMatch() for the unfused key).
///         HIPDNN_PLUGIN_STATUS_INVALID_VALUE for a malformed descriptor or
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
