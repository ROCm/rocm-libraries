// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include "engines/kernel_ingestor_engine/helpers/MetadataFillProgram.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hip/hiprtc.h>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "compilation/CodeObjectLoad.hpp"
#include "compilation/KpackProgram.hpp"
#include "device/ScopedDevice.hpp"
#include "kernel_includes.hpp"
#include "kernel_sources.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{

namespace
{

using hipdnn_plugin_sdk::HipdnnPluginException;

/// What the engine names this helper in every message, so a failure is attributable.
constexpr const char* KERNEL_LABEL = "unified_attention_metadata_fill";

bool fitsInt32(int64_t value)
{
    return value >= std::numeric_limits<int32_t>::min()
           && value <= std::numeric_limits<int32_t>::max();
}

/// Destroys a hipRTC program when it goes out of scope, so an exception between creating it
/// and the end of the compile leaks nothing.
class HiprtcProgramGuard
{
public:
    HiprtcProgramGuard() = default;
    ~HiprtcProgramGuard()
    {
        if(program != nullptr)
        {
            hiprtcDestroyProgram(&program);
        }
    }

    HiprtcProgramGuard(const HiprtcProgramGuard&) = delete;
    HiprtcProgramGuard& operator=(const HiprtcProgramGuard&) = delete;
    HiprtcProgramGuard(HiprtcProgramGuard&&) = delete;
    HiprtcProgramGuard& operator=(HiprtcProgramGuard&&) = delete;

    hiprtcProgram program = nullptr;
};

/// Keeps @p program, and so the module it owns, loaded for the life of the process. Held in a
/// list that is never destroyed (no module is unloaded) and reachable from a static, so a leak
/// checker counts it as held rather than lost.
void retainForever(std::unique_ptr<compilation::ICompiledProgram> program)
{
    static std::mutex s_mutex;
    static auto* s_held = new std::vector<std::unique_ptr<compilation::ICompiledProgram>>();
    const std::lock_guard<std::mutex> lock(s_mutex);
    s_held->push_back(std::move(program));
}

/// True when @p log says "warning" in any letter case: the one thing in a successful compile's
/// log that is worth more than an informational line.
bool logMentionsWarning(const std::string& log)
{
    static constexpr std::string_view WORD = "warning";
    const auto found
        = std::search(log.begin(), log.end(), WORD.begin(), WORD.end(), [](char a, char b) {
              return std::tolower(static_cast<unsigned char>(a))
                     == std::tolower(static_cast<unsigned char>(b));
          });
    return found != log.end();
}

[[noreturn]] void refuseSection(std::size_t index, const std::string& why)
{
    throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                std::string(KERNEL_LABEL) + ": section " + std::to_string(index)
                                    + " " + why);
}

} // namespace

MetadataFillPlan makeMetadataFillPlan(const MetadataFillSection* sections, std::size_t count)
{
    if(sections == nullptr || count == 0 || count > metadata_fill::MAX_SECTIONS)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                    std::string(KERNEL_LABEL) + ": a fill launch takes 1 to "
                                        + std::to_string(metadata_fill::MAX_SECTIONS)
                                        + " sections, got " + std::to_string(count));
    }

    MetadataFillPlan plan;
    int32_t longest = 0;
    for(std::size_t i = 0; i < count; ++i)
    {
        const MetadataFillSection& section = sections[i];
        if(section.count < 0)
        {
            refuseSection(i, "has a negative count " + std::to_string(section.count));
        }
        if(section.count > metadata_fill::MAX_SECTION_ENTRIES)
        {
            refuseSection(
                i,
                "has " + std::to_string(section.count) + " entries, more than the "
                    + std::to_string(metadata_fill::MAX_SECTION_ENTRIES)
                    + " one fill launch writes (INT32_MAX less one grid of "
                    + std::to_string(metadata_fill::MAX_GRID_BLOCKS * metadata_fill::BLOCK_THREADS)
                    + " threads, so that a 32-bit loop index cannot overflow)");
        }
        if(section.offsetBytes % sizeof(int32_t) != 0)
        {
            refuseSection(i,
                          "starts at byte offset " + std::to_string(section.offsetBytes)
                              + ", which is not 4-byte aligned");
        }
        if(section.count > 0)
        {
            // The values are an arithmetic progression, so the two ends bound every entry.
            const int64_t last
                = static_cast<int64_t>(section.start)
                  + static_cast<int64_t>(section.count - 1) * static_cast<int64_t>(section.step);
            if(!fitsInt32(last))
            {
                refuseSection(i,
                              "would write the value " + std::to_string(last)
                                  + ", which does not fit int32");
            }
        }
        longest = std::max(longest, section.count);
        plan.s[i] = section;
    }
    plan.n = static_cast<int>(count);

    const int64_t blocks = (static_cast<int64_t>(longest) + metadata_fill::BLOCK_THREADS - 1)
                           / metadata_fill::BLOCK_THREADS;
    plan.gridBlocks = static_cast<unsigned>(
        std::clamp<int64_t>(blocks, 1, static_cast<int64_t>(metadata_fill::MAX_GRID_BLOCKS)));
    return plan;
}

metadata_fill::Args buildMetadataFillArgs(const MetadataFillPlan& plan, void* workspace)
{
    if(workspace == nullptr)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                    std::string(KERNEL_LABEL) + ": launched without a workspace");
    }
    if(plan.n < 1 || plan.n > metadata_fill::MAX_SECTIONS || plan.gridBlocks < 1
       || plan.gridBlocks > static_cast<unsigned>(metadata_fill::MAX_GRID_BLOCKS))
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                    std::string(KERNEL_LABEL)
                                        + ": the fill plan was not made by makeMetadataFillPlan");
    }

    metadata_fill::Args args{};
    auto* base = static_cast<std::byte*>(workspace);
    for(int i = 0; i < plan.n; ++i)
    {
        const MetadataFillSection& section = plan.s[static_cast<std::size_t>(i)];
        std::byte* destination = base + section.offsetBytes;
        if(reinterpret_cast<std::uintptr_t>(destination) % sizeof(int32_t) != 0)
        {
            throw HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string(KERNEL_LABEL) + ": section " + std::to_string(i)
                    + " would be written at an address that is not 4-byte aligned (the workspace "
                      "must be 4-byte aligned)");
        }
        metadata_fill::Section& out = args.sections[i];
        out.dst = reinterpret_cast<int32_t*>(destination);
        out.count = section.count;
        out.start = section.start;
        out.step = section.step;
    }
    args.numSections = plan.n;
    args.gridThreads = static_cast<int>(plan.gridBlocks) * metadata_fill::BLOCK_THREADS;
    return args;
}

void launchMetadataFill(hipFunction_t function,
                        const MetadataFillPlan& plan,
                        void* workspace,
                        hipStream_t stream)
{
    metadata_fill::Args args = buildMetadataFillArgs(plan, workspace);
    std::array<void*, 1> kernelParams = {&args};
    const hipError_t status = hipModuleLaunchKernel(function,
                                                    plan.gridBlocks,
                                                    1,
                                                    1,
                                                    metadata_fill::BLOCK_THREADS,
                                                    1,
                                                    1,
                                                    0,
                                                    stream,
                                                    kernelParams.data(),
                                                    nullptr);
    if(status != hipSuccess)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                    std::string("hipModuleLaunchKernel of ") + KERNEL_LABEL
                                        + " failed: " + hipGetErrorString(status));
    }
}

MetadataFillProgramCache::MetadataFillProgramCache(MetadataFillCompileFn compile,
                                                   MetadataFillLoadFn load)
    : _compile(std::move(compile))
    , _load(std::move(load))
{
}

hipFunction_t MetadataFillProgramCache::prepare(int deviceOrdinal, const std::string& gcnArchName)
{
    if(deviceOrdinal < 0)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                    std::string(KERNEL_LABEL)
                                        + " cannot be loaded: the plan names no device (ordinal "
                                        + std::to_string(deviceOrdinal) + ")");
    }

    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto compiled = _codeObjects.find(gcnArchName);
        if(compiled != _codeObjects.end())
        {
            return loadLocked(deviceOrdinal, gcnArchName, compiled->second);
        }
    }

    // The compile runs under its own lock and not under _mutex, which execute() takes through
    // forLaunch: a thread launching a plan never waits for a compiler. Builders queue here,
    // and the second look below lets the ones that waited use what the first one built.
    const std::lock_guard<std::mutex> compileLock(_compileMutex);
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto compiled = _codeObjects.find(gcnArchName);
        if(compiled != _codeObjects.end())
        {
            return loadLocked(deviceOrdinal, gcnArchName, compiled->second);
        }
    }

    const std::string offloadArch(hipdnn_plugin_sdk::stripArchFeatures(gcnArchName));
    const MetadataFillCompileResult result = _compile(offloadArch);
    if(result.status != 0 || result.codeObject.empty())
    {
        throw HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            std::string("hipRTC could not compile ") + KERNEL_LABEL + " for '" + offloadArch
                + "' (device architecture '" + gcnArchName + "'): status " + result.statusName
                + " (" + std::to_string(result.status) + ")"
                + (result.status == 0 ? ", which produced no code object" : "")
                + ". Compiler log: " + (result.log.empty() ? "(empty)" : result.log)
                + ". hipRTC writes temporary files under TMPDIR (/tmp when unset); an empty "
                  "log with a compilation error usually means that directory is not "
                  "writable. Set TMPDIR to a writable directory and build the plan again.");
    }

    if(!result.log.empty())
    {
        // Once per process per architecture. A successful compile's log is usually banner text,
        // so it is only a warning when the compiler says so.
        if(logMentionsWarning(result.log))
        {
            HIPDNN_PLUGIN_LOG_WARN(KERNEL_LABEL << ": hipRTC log for '" << offloadArch
                                                << "': " << result.log);
        }
        else
        {
            HIPDNN_PLUGIN_LOG_INFO(KERNEL_LABEL << ": hipRTC log for '" << offloadArch
                                                << "': " << result.log);
        }
    }

    const std::lock_guard<std::mutex> lock(_mutex);
    const auto compiled = _codeObjects.emplace(gcnArchName, result.codeObject).first;
    return loadLocked(deviceOrdinal, gcnArchName, compiled->second);
}

hipFunction_t MetadataFillProgramCache::forLaunch(int deviceOrdinal,
                                                  const std::string& gcnArchName) const
{
    const std::lock_guard<std::mutex> lock(_mutex);

    const auto codeObject = _codeObjects.find(gcnArchName);
    if(codeObject == _codeObjects.end())
    {
        throw HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            std::string(KERNEL_LABEL) + " has no compiled code for '" + gcnArchName
                + "': execute() never compiles, so the plan that launches it must have prepared "
                  "it");
    }
    return loadLocked(deviceOrdinal, gcnArchName, codeObject->second);
}

hipFunction_t MetadataFillProgramCache::loadLocked(int deviceOrdinal,
                                                   const std::string& gcnArchName,
                                                   const std::vector<uint8_t>& codeObject) const
{
    auto& onDevice = _functions[deviceOrdinal];
    const auto loaded = onDevice.find(gcnArchName);
    if(loaded != onDevice.end())
    {
        return loaded->second;
    }

    hipFunction_t function = _load(codeObject, deviceOrdinal);
    if(function == nullptr)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                    std::string(KERNEL_LABEL) + " loaded on device "
                                        + std::to_string(deviceOrdinal) + " gave no function");
    }
    onDevice.emplace(gcnArchName, function);
    return function;
}

MetadataFillCompileResult compileMetadataFillWithHiprtc(const std::string& offloadArch)
{
    MetadataFillCompileResult result;
    const auto fail = [&result](hiprtcResult status) {
        result.status = static_cast<int>(status);
        result.statusName = hiprtcGetErrorString(status);
        return result;
    };

    // Both texts are embedded NUL-terminated raw literals, as Program.cpp relies on.
    const std::string_view source = hip_plugin::getKernelSrc(METADATA_FILL_SOURCE_KEY);
    const std::string_view contract = hip_plugin::getKernelInc(METADATA_FILL_CONTRACT_KEY);
    const std::string sourceText(source);
    const std::string contractText(contract);

    HiprtcProgramGuard guard;
    hiprtcProgram& program = guard.program;
    const std::array<const char*, 1> headerTexts = {contractText.c_str()};
    const std::array<const char*, 1> headerNames = {METADATA_FILL_CONTRACT_KEY};
    hiprtcResult status = hiprtcCreateProgram(&program,
                                              sourceText.c_str(),
                                              "UnifiedAttentionMetadataFill.cpp",
                                              static_cast<int>(headerTexts.size()),
                                              headerTexts.data(),
                                              headerNames.data());
    if(status != HIPRTC_SUCCESS)
    {
        return fail(status);
    }

    const std::string archOption = "--offload-arch=" + offloadArch;
    const std::array<const char*, 2> options = {"-std=c++17", archOption.c_str()};
    status = hiprtcCompileProgram(program, static_cast<int>(options.size()), options.data());

    // The log is read on success too, and prepare() logs it: a warning is worth keeping, and
    // on failure it is the only explanation hipRTC gives.
    std::size_t logSize = 0;
    if(hiprtcGetProgramLogSize(program, &logSize) == HIPRTC_SUCCESS && logSize > 1)
    {
        result.log.resize(logSize);
        if(hiprtcGetProgramLog(program, result.log.data()) != HIPRTC_SUCCESS)
        {
            result.log = "(failed to retrieve the compilation log)";
        }
        else
        {
            // The runtime counts the terminating NUL.
            result.log.resize(logSize - 1);
        }
    }

    if(status == HIPRTC_SUCCESS)
    {
        std::size_t codeSize = 0;
        status = hiprtcGetCodeSize(program, &codeSize);
        if(status == HIPRTC_SUCCESS)
        {
            result.codeObject.resize(codeSize);
            status = hiprtcGetCode(program, reinterpret_cast<char*>(result.codeObject.data()));
        }
    }

    if(status != HIPRTC_SUCCESS)
    {
        result.codeObject.clear();
        return fail(status);
    }
    result.status = 0;
    result.statusName = hiprtcGetErrorString(HIPRTC_SUCCESS);
    return result;
}

hipFunction_t loadMetadataFillOnDevice(const std::vector<uint8_t>& codeObject, int deviceOrdinal)
{
    try
    {
        auto loaded = compilation::loadCodeObjectOnDevice(
            codeObject,
            METADATA_FILL_SYMBOL,
            deviceOrdinal,
            KERNEL_LABEL,
            compilation::ModuleLoadLeakCheck::PROCESS_LIFETIME);

        // Once the module is cached it is never unloaded: dropping the program would
        // hipModuleUnload the module, which invalidates another thread's stream capture and any
        // graph that captured this function. The program is retained here, before anything
        // below can throw. (A code object that lacks the symbol never reaches this point:
        // loadCodeObjectOnDevice owns the module before its own symbol lookup, so that failure
        // unloads the module before anything is cached.)
        //
        // The loaded kernel hides its function handle and the program holds the module, so the
        // function is asked of the module again.
        //
        // If that second lookup fails, the module stays retained: about 5 KB per failed
        // attempt, deliberately never unloaded (an unload here would be the very call this file
        // avoids).
        const auto* program = dynamic_cast<const compilation::KpackProgram*>(loaded.program.get());
        retainForever(std::move(loaded.program));

        // loadCodeObjectOnDevice restored the previously current device on its way out, and a
        // module is bound to the device it was loaded on, so the lookup is made from there too.
        const device::ScopedDevice binding(deviceOrdinal);
        hipFunction_t function = nullptr;
        if(program == nullptr || !binding.bound()
           || hipModuleGetFunction(&function, program->module(), METADATA_FILL_SYMBOL) != hipSuccess
           || function == nullptr)
        {
            throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                        std::string(KERNEL_LABEL) + " loaded on device "
                                            + std::to_string(deviceOrdinal)
                                            + " but its function could not be resolved");
        }

        return function;
    }
    catch(const compilation::CodeObjectLoadFailure& failure)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                    std::string("cannot load ") + KERNEL_LABEL + ": "
                                        + failure.what());
    }
}

MetadataFillProgramCache& metadataFillPrograms()
{
    // Intentionally leaked: see the lifetime rule in MetadataFillProgram.hpp.
    static auto* s_programs
        = new MetadataFillProgramCache(&compileMetadataFillWithHiprtc, &loadMetadataFillOnDevice);
    return *s_programs;
}

void launchMetadataFillOnStream(int deviceOrdinal,
                                const std::string& gcnArchName,
                                const MetadataFillPlan& plan,
                                void* workspace,
                                hipStream_t stream)
{
    hipFunction_t function = metadataFillPrograms().forLaunch(deviceOrdinal, gcnArchName);

    // The module belongs to the device that was current when it loaded, and the launch must be
    // made from there.
    const device::ScopedDevice deviceBinding(deviceOrdinal);
    if(!deviceBinding.bound())
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                    std::string(KERNEL_LABEL) + ": cannot make device "
                                        + std::to_string(deviceOrdinal)
                                        + " current to launch the metadata fill");
    }
    launchMetadataFill(function, plan, workspace, stream);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
