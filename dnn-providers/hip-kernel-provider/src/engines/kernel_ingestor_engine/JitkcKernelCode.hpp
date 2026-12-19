// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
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
 *     artifact's kernarg layout and launches with hipModuleLaunchKernel. A pack that launches
 *     the same kernel with the same values many times packs once at prepare
 *     (JitkcKernargTemplate) and writes only its pointers and runtime values per launch
 *     (JitkcKernargBlock).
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

/// The target jitkc compiles for, from a device's reported architecture: the processor with the
/// device's sramecc / xnack settings ("gfx942:sramecc+:xnack-"), as HIPRTC compiles for it. A
/// bare processor would compile for xnack "any": LLVM then breaks every load clause whose
/// destination overlaps another load's address (an s_nop per load), which a device running
/// xnack off never needs. Other feature tokens are dropped; sramecc comes before xnack.
std::string jitkcTargetOf(std::string_view gcnArchName);

/// jitkcTargetOf for the device of @p context.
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

/// The value of an integer runtime param of the problem by name; nullopt when the caller does
/// not know it.
using JitkcParamLookup = std::function<std::optional<int64_t>(std::string_view name)>;

/// checkJitkcMatch, first declining in a few compares a knob vector that a bound of its
/// descriptor's applicability rules out for @p values: a conjunct `P op X` (op one of == != < <=
/// > >=) of an entry with no top-level `||` or `?`, P an integer param and X an integer literal,
/// knob or let that resolves from the knobs and the target alone. A bound applies only when every
/// param its entry reads is known (jitkc skips an entry for a param the args leave out) and every
/// let it reads resolves without them. The forms are read from the descriptor once and each knob
/// vector's bounds resolved once per target; the full check (jitkcKernelCheckArgs, tens of
/// microseconds a vector) runs only for the vectors they leave, and its verdict stands.
std::string checkJitkcMatch(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                            const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                            const jitkcArgs_t& problem,
                            const JitkcParamLookup& values);

/// The bound check of checkJitkcMatch(context, kernel, problem, values) alone: empty unless a
/// bound rules the knob vector out for @p values (then the reason). A caller with several
/// kernels to check (a plan's launches) runs every one's bounds before any full check.
std::string checkJitkcBounds(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                             const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                             const JitkcParamLookup& values);

/// The bound forms (`P op X`) the pre-check reads from a descriptor's applicability, for tests.
std::vector<std::string> jitkcParamBoundForms(const std::string& descriptorJson);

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

/// How many JIT compiles this process runs at once: the size of the compile worker pool
/// (jitkcContextWorkerStatsJson's pool_size; JITKC_WORKER_POOL overrides the provider's default,
/// half the hardware threads, at least 2 and at most 8). A jitkc dispatch handler returns it from
/// prepareConcurrency(), so a benchmarking plan build compiles its candidates that many at a
/// time; loadJitkcKernel() is thread-safe, and one key is compiled once however many threads
/// ask for it together.
size_t jitkcCompileConcurrency();

/// Set (to anything but 0/false/off) to keep the persistent JIT cache off. HIPDNN_DISABLE_CACHE
/// turns it off too, with every other hipDNN disk cache.
inline constexpr const char* JITKC_DISK_CACHE_DISABLE_ENV = "HIPKERNELPROVIDER_DISABLE_JITKC_CACHE";

/// The persistent JIT cache: every JIT compile is stored under hipDNN's cache root
/// (HIPDNN_CACHE_DIR, else its default) in `hip-kernel-provider/jitkc/<key>.co` and `<key>.json`,
/// keyed by jitkc's content key (jitkcCompileKey: descriptor, kernel text, imported modules and
/// std version, knobs, target, fusion request and the compile worker's toolchain), so a later
/// process loads it (jitkcArtifactLoad) instead of compiling. Each file is written through a
/// temporary file and a rename, the record last, so concurrent processes never read half an
/// entry. A record of another key, or a code object that does not match its recorded size and
/// sha256, is removed and recompiled. The directory, or empty when the cache is off.
std::filesystem::path jitkcDiskCacheDirectory();

/// Since process start: JIT compiles run, persistent cache hits, entries rejected as corrupt
/// or stale. FOR TESTS ONLY.
struct JitkcJitCounters
{
    int64_t compiles = 0;
    int64_t diskHits = 0;
    int64_t diskRejected = 0;
};
JitkcJitCounters jitkcJitCountersForTesting();

/// Forgets the in-process JIT artifacts, remembered failures and loaded JIT modules, as a new
/// process starts (the persistent cache stays; a live plan keeps the module it holds). FOR
/// TESTS ONLY.
void resetJitkcJitCachesForTesting();

/// The JIT code objects loaded in this process, one per (compile key, device). FOR TESTS ONLY.
size_t jitkcJitModuleCountForTesting();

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

/// Workgroups along x, y and z that replace the artifact's grid formula where set.
using JitkcGridOverride = std::array<std::optional<int64_t>, 3>;

/// Sets grid, block and dynamic LDS on @p code from the artifact's launch formulas; an axis
/// @p grid sets takes that count instead (checked: 1 to 2^32 - 1).
void applyJitkcLaunchDims(IngestorKernelCode& code,
                          const jitkcArtifact_t& artifact,
                          const jitkcArgs_t& args,
                          const JitkcGridOverride& grid = {});

/// Packs @p args with the artifact's kernarg layout and launches on @p stream.
void launchJitkc(const IngestorKernelCode& code,
                 const jitkcArtifact_t& artifact,
                 const jitkcArgs_t& args,
                 hipStream_t stream);

/// A jitkc kernel's argument block packed once at plan build, and the slots a launch writes:
/// pointer params (8 bytes), f32 params (4 bytes) and i32 params (4 bytes) whose values change
/// between executes.
///
/// The constructor packs the block twice, each slot holding a distinct sentinel per pack, and
/// takes as a slot's offset the one argument offset (jitkcArtifactArgOffsets) holding both of
/// its sentinels; every byte that differs between the two packs must lie in a slot. So a slot
/// is found by the bytes jitkc wrote, not by a name order, and a launch never writes a slot it
/// did not verify.
class JitkcKernargTemplate
{
public:
    /// The kernarg block a launch builds on the stack (the explicit-argument limit of the
    /// targets), and its argument count (each argument takes at least 4 bytes).
    static constexpr size_t MAX_BYTES = 4096;
    static constexpr size_t MAX_ARGS = MAX_BYTES / 4;

    /// Packs @p args, every value of which but those of @p pointerParams, @p f32Params and
    /// @p i32Params is final; it sets those (the sentinels) and leaves them set.
    /// @throws HipdnnPluginException INTERNAL_ERROR when the pack fails, the block is larger
    ///         than MAX_BYTES, or a slot is not found exactly once.
    JitkcKernargTemplate(const jitkcArtifact_t& artifact,
                         jitkcArgs_t& args,
                         const std::vector<std::string>& pointerParams,
                         const std::vector<std::string>& f32Params,
                         const std::vector<std::string>& i32Params = {});

    const std::vector<uint8_t>& bytes() const
    {
        return _bytes;
    }

    /// The offset of each kernel argument, in signature order.
    const std::vector<uint32_t>& argumentOffsets() const
    {
        return _argumentOffsets;
    }

    /// The offset of each pointer param's slot, in the constructor's order.
    const std::vector<uint32_t>& pointerSlots() const
    {
        return _pointerSlots;
    }

    /// The offset of each f32 param's slot, in the constructor's order.
    const std::vector<uint32_t>& f32Slots() const
    {
        return _f32Slots;
    }

    /// The offset of each i32 param's slot, in the constructor's order.
    const std::vector<uint32_t>& i32Slots() const
    {
        return _i32Slots;
    }

private:
    std::vector<uint8_t> _bytes;
    std::vector<uint32_t> _argumentOffsets;
    std::vector<uint32_t> _pointerSlots;
    std::vector<uint32_t> _f32Slots;
    std::vector<uint32_t> _i32Slots;
};

/// One launch's kernarg block, on the stack: the template's bytes, with the slots written.
/// The template must outlive it.
class JitkcKernargBlock
{
public:
    explicit JitkcKernargBlock(const JitkcKernargTemplate& kernargs);

    /// Writes pointer slot @p slot (an index into pointerSlots()).
    void setPointer(size_t slot, const void* pointer);

    /// Writes f32 slot @p slot (an index into f32Slots()).
    void setF32(size_t slot, float value);

    /// Writes i32 slot @p slot (an index into i32Slots()).
    void setI32(size_t slot, int32_t value);

    const uint8_t* data() const
    {
        return _bytes.data();
    }

    /// Launches @p code with this block on @p stream (grid, block and LDS as set on @p code).
    void launch(const IngestorKernelCode& code, hipStream_t stream);

    /// Launches @p code with this block on @p stream on @p grid (workgroups along x, y, z) for
    /// this launch only; block and LDS as set on @p code.
    void launchOnGrid(const IngestorKernelCode& code,
                      hipStream_t stream,
                      const std::array<unsigned int, 3>& grid);

private:
    const JitkcKernargTemplate& _kernargs;
    alignas(16) std::array<uint8_t, JitkcKernargTemplate::MAX_BYTES> _bytes;
};

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif
