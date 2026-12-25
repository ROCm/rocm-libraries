// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <hip/hip_runtime_api.h>

#include "engines/kernel_ingestor_engine/helpers/UnifiedAttentionMetadataFillContract.hpp"

/**
 * @file MetadataFillProgram.hpp
 * @brief The small device kernel that writes a unified-attention engine's metadata arrays
 *        into its workspace, and the process-wide cache that compiles and loads it.
 *
 * Why a kernel at all: the engines copy no plan-owned host memory into the workspace. A host
 * copy on every execute() waits on the host when its source is pageable, and a captured
 * execute would keep pointing at that host memory. Each array is an arithmetic progression
 * (value[i] = start + i * step), so one launch on the handle's stream writes them all with
 * nothing staged on the host.
 *
 * Why hipRTC and not a packaged kernel: a packaged helper would be one more kernel in every
 * engine's descriptor set, which changes the engines' selector revisions. The source is
 * embedded in the provider instead (UnifiedAttentionMetadataFill.cpp) and compiled for the
 * device's architecture when a plan is prepared.
 *
 * Lifetime rule: a module that has been cached here is NEVER unloaded. Unloading a module on
 * one thread invalidates a stream capture another thread has open in global mode, and a
 * captured graph keeps pointing at the function. The cache therefore lives in a leaked
 * singleton and holds each cached module for the life of the process (about 5 KB per device).
 * A code object that lacks the symbol is unloaded by the loader before it is cached.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// The entry symbol of the compiled kernel.
inline constexpr const char* METADATA_FILL_SYMBOL = "unified_attention_metadata_fill";

/// The key the kernel source and its contract header are embedded under.
inline constexpr const char* METADATA_FILL_SOURCE_KEY
    = "kernel_ingestor_engine/helpers/UnifiedAttentionMetadataFill.cpp";
inline constexpr const char* METADATA_FILL_CONTRACT_KEY
    = "UnifiedAttentionMetadataFillContract.hpp";

/// One int32 array to write: count entries of value[i] = start + i * step, at a byte offset
/// from the workspace base.
struct MetadataFillSection
{
    std::size_t offsetBytes = 0;
    int32_t count = 0;
    int32_t start = 0;
    int32_t step = 0;
};

/// What one fill launch writes: up to MAX_SECTIONS sections and the grid that covers them.
struct MetadataFillPlan
{
    std::array<MetadataFillSection, metadata_fill::MAX_SECTIONS> s{};
    int n = 0;
    unsigned gridBlocks = 0;
};

/// Validates @p sections and sizes the grid. The grid is the workgroup count that covers the
/// longest section one thread per entry, clamped to [1, MAX_GRID_BLOCKS]; the kernel strides
/// over a longer one.
///
/// @throws HipdnnPluginException (BAD_PARAM) for no section or more than MAX_SECTIONS, a
///         negative count, a count above MAX_SECTION_ENTRIES, an offset that is not 4-byte
///         aligned, or a section whose first or last value does not fit int32 (every value
///         between them then does too, and the kernel never narrows a wrapped one).
MetadataFillPlan makeMetadataFillPlan(const MetadataFillSection* sections, std::size_t count);

/// Same, for a braced list.
inline MetadataFillPlan makeMetadataFillPlan(std::initializer_list<MetadataFillSection> sections)
{
    return makeMetadataFillPlan(sections.begin(), sections.size());
}

/// The kernel argument block @p plan means for the workspace at @p workspace: each section's
/// destination is the workspace base plus its byte offset.
///
/// @throws HipdnnPluginException (BAD_PARAM) when @p workspace is null or a destination is
///         not 4-byte aligned.
metadata_fill::Args buildMetadataFillArgs(const MetadataFillPlan& plan, void* workspace);

/// Launches one fill on @p stream with hipModuleLaunchKernel and nothing else: no
/// allocation, copy, memset or synchronization, so it adds exactly one launch to execute().
///
/// The caller makes the function's device current (a module belongs to the device that was
/// current when it loaded).
///
/// @param function The function the cache returned for this device.
/// @throws HipdnnPluginException (INTERNAL_ERROR) when the launch fails.
void launchMetadataFill(hipFunction_t function,
                        const MetadataFillPlan& plan,
                        void* workspace,
                        hipStream_t stream);

/// What the compile step reports. Success is `status == 0` with a non-empty `codeObject`.
struct MetadataFillCompileResult
{
    std::vector<uint8_t> codeObject;
    /// The hipRTC result code (0 is success).
    int status = 0;
    /// hipRTC's name for `status`.
    std::string statusName;
    /// The compiler log, which hipRTC leaves empty when it cannot write its temporary files.
    std::string log;
};

/// Compiles the kernel for @p offloadArch, a base architecture name such as "gfx942". Never
/// throws for a compiler failure: it reports one through the result.
using MetadataFillCompileFn = std::function<MetadataFillCompileResult(const std::string&)>;

/// Loads @p codeObject on @p deviceOrdinal and returns the kernel function. Throws when the
/// device refuses it. The module it returns the function of must never be unloaded; a code
/// object without the symbol is unloaded before this throws.
using MetadataFillLoadFn = std::function<hipFunction_t(const std::vector<uint8_t>&, int)>;

/**
 * @brief Compiles the fill kernel once per architecture and loads it once per device.
 *
 * Plan build calls prepare(), which may compile and load, and execute() calls forLaunch(),
 * which only loads from bytes prepare() already compiled. Both are thread-safe. The compile
 * runs under a lock of its own, apart from the one forLaunch takes, so a thread launching a
 * plan never waits for a compiler; builders queue on it, and the ones that waited use what the
 * first built instead of compiling twice.
 *
 * Nothing about a failure is remembered, so a prepare() after the cause is fixed (a TMPDIR
 * that has become writable) succeeds.
 *
 * Compile and load are injected so the cache logic is testable with no compiler and no
 * device; metadataFillPrograms() wires the real ones.
 */
class MetadataFillProgramCache
{
public:
    MetadataFillProgramCache(MetadataFillCompileFn compile, MetadataFillLoadFn load);

    /// The fill function for @p deviceOrdinal, compiling for @p gcnArchName first when no
    /// device of that architecture has asked yet and loading when this device has not.
    ///
    /// The code object is compiled for the architecture with its feature suffixes removed
    /// ("gfx942:sramecc+:xnack-" compiles for "gfx942"), which loads on every feature
    /// setting; it is cached per raw name, as the device reports it.
    ///
    /// @throws HipdnnPluginException (INTERNAL_ERROR) naming the kernel, the hipRTC status,
    ///         its log and a hint about the temporary directory when the compile fails, and
    ///         naming the kernel and device when the load fails.
    hipFunction_t prepare(int deviceOrdinal, const std::string& gcnArchName);

    /// The function prepare() produced or can produce from bytes it already holds. Never
    /// compiles, so execute() cannot meet a compiler.
    ///
    /// @throws HipdnnPluginException (INTERNAL_ERROR) when no prepare() ran for
    ///         @p gcnArchName, or when the load fails.
    hipFunction_t forLaunch(int deviceOrdinal, const std::string& gcnArchName) const;

private:
    hipFunction_t loadLocked(int deviceOrdinal,
                             const std::string& gcnArchName,
                             const std::vector<uint8_t>& codeObject) const;

    MetadataFillCompileFn _compile;
    MetadataFillLoadFn _load;
    /// Held across a compile. Always taken before _mutex, never after it.
    std::mutex _compileMutex;
    /// Guards the two maps below, and is held across a load.
    mutable std::mutex _mutex;
    /// Never erased from, so a reference into it stays valid after _mutex is released.
    std::map<std::string, std::vector<uint8_t>> _codeObjects;
    /// Per device ordinal, per raw architecture name. Looked up by reference on every
    /// execute(), so a lookup copies nothing.
    mutable std::map<int, std::map<std::string, hipFunction_t, std::less<>>> _functions;
};

/// The real compile step: hipRTC over the embedded source, for @p offloadArch.
MetadataFillCompileResult compileMetadataFillWithHiprtc(const std::string& offloadArch);

/// The real load step: loadCodeObjectOnDevice, keeping the module loaded forever.
hipFunction_t loadMetadataFillOnDevice(const std::vector<uint8_t>& codeObject, int deviceOrdinal);

/// The process-wide cache, with the real compile and load. Leaked on purpose: a static
/// destructor would run after HIP may have shut down, and the modules must not be unloaded.
MetadataFillProgramCache& metadataFillPrograms();

/// What every engine's execute() does to fill its metadata: the function the process-wide
/// cache holds for @p deviceOrdinal and @p gcnArchName (loaded from bytes a plan build
/// already compiled, never compiled here), the launch made with that device current, and the
/// previously current device restored.
///
/// @p gcnArchName is the name the plan was prepared under, as metadataFillPrograms().prepare()
/// took it, and @p deviceOrdinal the device @p stream belongs to. Resolve the engine's own
/// kernels before calling this: a handle from another architecture is refused there, before
/// anything is enqueued.
///
/// @throws HipdnnPluginException (INTERNAL_ERROR) when no plan prepared @p gcnArchName, when the
///         load or the launch fails, or when the device cannot be made current; (BAD_PARAM) for
///         a null or misaligned @p workspace.
void launchMetadataFillOnStream(int deviceOrdinal,
                                const std::string& gcnArchName,
                                const MetadataFillPlan& plan,
                                void* workspace,
                                hipStream_t stream);

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
