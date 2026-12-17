// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/IDeviceResolver.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "TestDescriptorRoot.hpp"
#include "core/ApplicabilityManager.hpp"
#include "core/Container.hpp"
#include "core/Context.hpp"
#include "core/Handle.hpp"
#include "core/Settings.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"

/**
 * @file LazyEngineTestSupport.hpp
 * @brief Helpers shared by the suites of the lazy runtime (RFC 0028): TestLazyIngestorEngine.cpp,
 *        TestLazyEngineSelection.cpp and TestLazyHostOnlyCompletion.cpp.
 *
 * The decline fixture root (src/tests/engines/kernel_ingestor_engine/lazy_decline_descriptors/)
 * holds two UEDs that pass the UED stage and decline when they complete, one naming a KMD no
 * file defines and one with no pack. It is staged beside the test descriptor roots, never under
 * one, and installed with them. The descriptor roots of a process are fixed at its first
 * discovery, so only a run that starts with the fixture root on HIPDNN_DESCRIPTOR_PATH reaches
 * the TestLazyDecline* cases: the hip-kernel-provider-lazy-decline CTest entry, in the build
 * tree and in the installed CTest file.
 *
 * On Linux it also holds the counters of the HIP call interposers, which
 * core/TestLazyHostOnlyCompletion.cpp alone defines: a case arms them with HipCallCounting and
 * reads what completion called.
 */
namespace hip_kernel_provider::testing
{

using LazyTestEngine = hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>;

inline hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper
    wrap(const flatbuffers::FlatBufferBuilder& builder)
{
    return hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(builder.GetBufferPointer(),
                                                                      builder.GetSize());
}

/// Runs @p body and returns the message of the std::exception it threw, or an empty string.
/// For calls whose answer a case does not assert, only what they caused.
inline std::string exceptionMessageOf(const std::function<void()>& body)
{
    try
    {
        body();
    }
    catch(const std::exception& error)
    {
        return error.what();
    }
    return {};
}

/// Recorded log lines at @p severity holding @p text. Needs a live SharedLogRecorder.
inline std::size_t countLogsContaining(hipdnnSeverity_t severity, const std::string& text)
{
    using hipdnn_test_sdk::utilities::LogRecording;
    std::size_t count = 0;
    for(const auto& log : LogRecording::instance(LogRecording::Id::SHARED).getRecordedLogs())
    {
        if(log.severity == severity && log.message.find(text) != std::string::npos)
        {
            ++count;
        }
    }
    return count;
}

/// Every engine id the Container advertises, in advertised order.
inline std::vector<int64_t> advertisedEngineIds()
{
    uint32_t copied = 0;
    const auto total = core::Container::copyEngineIds(nullptr, 0, copied);
    std::vector<int64_t> ids(total);
    core::Container::copyEngineIds(ids.data(), total, copied);
    ids.resize(copied);
    return ids;
}

/// Substitutes @p resolver for deviceResolver() for its lifetime. Declare it, and the resolver,
/// before anything that builds an engine, so both outlive every engine holding the resolver.
class ScopedDeviceResolver
{
public:
    explicit ScopedDeviceResolver(
        const hipdnn_plugin_sdk::ingestor::IDeviceResolver<Handle>& resolver)
    {
        kernel_ingestor_engine::setDeviceResolverForTesting(&resolver);
    }

    ~ScopedDeviceResolver()
    {
        kernel_ingestor_engine::setDeviceResolverForTesting(nullptr);
    }

    ScopedDeviceResolver(const ScopedDeviceResolver&) = delete;
    ScopedDeviceResolver& operator=(const ScopedDeviceResolver&) = delete;
    ScopedDeviceResolver(ScopedDeviceResolver&&) = delete;
    ScopedDeviceResolver& operator=(ScopedDeviceResolver&&) = delete;
};

/// RDNA targets run 32-wide waves; every CDNA target this provider ships for runs 64-wide.
inline bool isWave32(const std::string& arch)
{
    return arch.rfind("gfx1", 0) == 0 && arch.size() >= 7;
}

/// A device resolver that reports one scripted device of one architecture, so completion and
/// the engines it builds read their device facts from no HIP call.
class ArchDeviceResolver final : public hipdnn_plugin_sdk::ingestor::IDeviceResolver<Handle>
{
public:
    explicit ArchDeviceResolver(const std::string& arch)
    {
        _properties.gcnArchName = arch;
        _properties.warpSize = isWave32(arch) ? 32 : 64;
        _properties.multiProcessorCount = isWave32(arch) ? 40 : 304;
        _properties.totalGlobalMem = std::size_t{192} << 30;
        _properties.memoryBusWidth = 8192;
        _properties.memoryClockRate = 1300000;
        _properties.sharedMemPerBlock = 65536;
    }

    hipdnn_plugin_sdk::ingestor::DeviceId deviceId(const Handle& /*handle*/) const override
    {
        return 0;
    }

    const hipdnn_plugin_sdk::ingestor::DeviceProperties&
        deviceProperties(hipdnn_plugin_sdk::ingestor::DeviceId /*deviceId*/) const override
    {
        return _properties;
    }

private:
    hipdnn_plugin_sdk::ingestor::DeviceProperties _properties;
};

#if defined(__linux__)

/// The HIP entry points core/TestLazyHostOnlyCompletion.cpp interposes and completion must not
/// call, in the order of HIP_CALL_NAMES.
enum class HipCall : std::size_t
{
    // Device, managed and pinned-host allocations.
    MALLOC,
    MALLOC_ASYNC,
    MALLOC_FROM_POOL_ASYNC,
    EXT_MALLOC_WITH_FLAGS,
    MALLOC_MANAGED,
    MALLOC_PITCH,
    HOST_MALLOC,
    HOST_ALLOC,
    HOST_REGISTER,
    // Code-object loads and unloads.
    MODULE_LOAD,
    MODULE_LOAD_DATA,
    MODULE_LOAD_DATA_EX,
    MODULE_UNLOAD,
    // Runtime compilation (libhiprtc): every hiprtc entry point the provider calls on a
    // program, from its creation to its release.
    HIPRTC_CREATE_PROGRAM,
    HIPRTC_COMPILE_PROGRAM,
    HIPRTC_GET_PROGRAM_LOG_SIZE,
    HIPRTC_GET_PROGRAM_LOG,
    HIPRTC_GET_CODE_SIZE,
    HIPRTC_GET_CODE,
    HIPRTC_DESTROY_PROGRAM,
    // Synchronizations, hipMemcpy included: it returns only once the copy has completed.
    DEVICE_SYNCHRONIZE,
    STREAM_SYNCHRONIZE,
    EVENT_SYNCHRONIZE,
    MEMCPY,
    // Device and pinned-host releases, fills and copies.
    FREE,
    FREE_HOST,
    MEMSET,
    MEMSET_ASYNC,
    MEMCPY_HTOD,
    MEMCPY_DTOH,
    MEMCPY_DTOD,
    COUNT,
};

inline constexpr std::size_t HIP_CALL_COUNT = static_cast<std::size_t>(HipCall::COUNT);

/// The exported name of each HipCall, the symbol each interposer defines and forwards to.
/// core/HipCallInterposers.list exports the same names, in the same order.
inline constexpr std::array<const char*, HIP_CALL_COUNT> HIP_CALL_NAMES{"hipMalloc",
                                                                        "hipMallocAsync",
                                                                        "hipMallocFromPoolAsync",
                                                                        "hipExtMallocWithFlags",
                                                                        "hipMallocManaged",
                                                                        "hipMallocPitch",
                                                                        "hipHostMalloc",
                                                                        "hipHostAlloc",
                                                                        "hipHostRegister",
                                                                        "hipModuleLoad",
                                                                        "hipModuleLoadData",
                                                                        "hipModuleLoadDataEx",
                                                                        "hipModuleUnload",
                                                                        "hiprtcCreateProgram",
                                                                        "hiprtcCompileProgram",
                                                                        "hiprtcGetProgramLogSize",
                                                                        "hiprtcGetProgramLog",
                                                                        "hiprtcGetCodeSize",
                                                                        "hiprtcGetCode",
                                                                        "hiprtcDestroyProgram",
                                                                        "hipDeviceSynchronize",
                                                                        "hipStreamSynchronize",
                                                                        "hipEventSynchronize",
                                                                        "hipMemcpy",
                                                                        "hipFree",
                                                                        "hipFreeHost",
                                                                        "hipMemset",
                                                                        "hipMemsetAsync",
                                                                        "hipMemcpyHtoD",
                                                                        "hipMemcpyDtoH",
                                                                        "hipMemcpyDtoD"};

using HipCallCounts = std::array<std::size_t, HIP_CALL_COUNT>;

/// The HIP device queries core/TestLazyHostOnlyCompletion.cpp interposes, in the order of
/// HIP_DEVICE_QUERY_NAMES. Counted apart from HipCall: a query is host-only, and an
/// applicability query reaches the hand-written engines, which ask the handle's device for its
/// architecture. Only the lazy engines read their device facts from the device resolver.
enum class HipDeviceQuery : std::size_t
{
    GET_DEVICE,
    GET_DEVICE_COUNT,
    GET_DEVICE_PROPERTIES,
    COUNT,
};

inline constexpr std::size_t HIP_DEVICE_QUERY_COUNT
    = static_cast<std::size_t>(HipDeviceQuery::COUNT);

/// The exported name of each HipDeviceQuery. <hip/hip_runtime_api.h> routes
/// hipGetDeviceProperties to hipGetDevicePropertiesR0600, the symbol every caller compiled
/// against it binds. core/HipCallInterposers.list exports the same names.
inline constexpr std::array<const char*, HIP_DEVICE_QUERY_COUNT> HIP_DEVICE_QUERY_NAMES{
    "hipGetDevice", "hipGetDeviceCount", "hipGetDevicePropertiesR0600"};

using HipDeviceQueryCounts = std::array<std::size_t, HIP_DEVICE_QUERY_COUNT>;

/// Whether the interposers count. Process-wide, not per thread: completion may run on an
/// applicability pool worker rather than on the thread that asked.
inline std::atomic<bool> hipCallCountingArmed{false};

/// Calls of each HipCall made while hipCallCountingArmed was set.
inline std::array<std::atomic<std::size_t>, HIP_CALL_COUNT> hipCallsWhileArmed{};

/// Calls of each HipDeviceQuery made while hipCallCountingArmed was set.
inline std::array<std::atomic<std::size_t>, HIP_DEVICE_QUERY_COUNT> hipDeviceQueriesWhileArmed{};

/// Arms the interposers' counters, from zero, for its lifetime.
class HipCallCounting
{
public:
    HipCallCounting()
    {
        for(auto& calls : hipCallsWhileArmed)
        {
            calls.store(0, std::memory_order_relaxed);
        }
        for(auto& queries : hipDeviceQueriesWhileArmed)
        {
            queries.store(0, std::memory_order_relaxed);
        }
        hipCallCountingArmed.store(true, std::memory_order_release);
    }

    ~HipCallCounting()
    {
        hipCallCountingArmed.store(false, std::memory_order_release);
    }

    HipCallCounting(const HipCallCounting&) = delete;
    HipCallCounting& operator=(const HipCallCounting&) = delete;
    HipCallCounting(HipCallCounting&&) = delete;
    HipCallCounting& operator=(HipCallCounting&&) = delete;

    /// The calls of each HipCall counted so far.
    static HipCallCounts counts()
    {
        HipCallCounts counted{};
        for(std::size_t i = 0; i < HIP_CALL_COUNT; ++i)
        {
            counted[i] = hipCallsWhileArmed[i].load(std::memory_order_relaxed);
        }
        return counted;
    }

    /// The calls of each HipDeviceQuery counted so far.
    static HipDeviceQueryCounts deviceQueries()
    {
        HipDeviceQueryCounts counted{};
        for(std::size_t i = 0; i < HIP_DEVICE_QUERY_COUNT; ++i)
        {
            counted[i] = hipDeviceQueriesWhileArmed[i].load(std::memory_order_relaxed);
        }
        return counted;
    }
};

/// Each HipCall @p counted holds a non-zero count for, as `name: count` lines.
inline std::string nonZeroCounts(const HipCallCounts& counted)
{
    std::ostringstream text;
    for(std::size_t i = 0; i < HIP_CALL_COUNT; ++i)
    {
        if(counted[i] != 0)
        {
            text << HIP_CALL_NAMES[i] << ": " << counted[i] << "\n";
        }
    }
    return text.str();
}

/// Each HipDeviceQuery @p counted holds a non-zero count for, as `name: count` lines.
inline std::string nonZeroDeviceQueries(const HipDeviceQueryCounts& counted)
{
    std::ostringstream text;
    for(std::size_t i = 0; i < HIP_DEVICE_QUERY_COUNT; ++i)
    {
        if(counted[i] != 0)
        {
            text << HIP_DEVICE_QUERY_NAMES[i] << ": " << counted[i] << "\n";
        }
    }
    return text.str();
}

#endif // defined(__linux__)

/// An engine that accepts every graph without reading it. For the gate's own cases, where only
/// the manager may touch the graph.
class FakeEngine : public LazyTestEngine
{
public:
    explicit FakeEngine(int64_t engineId)
        : _id(engineId)
    {
    }

    int64_t id() const override
    {
        return _id;
    }

    bool isApplicable(
        Handle& /*handle*/,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& /*graph*/) const override
    {
        return true;
    }

    void getDetails(Handle& /*handle*/,
                    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& /*graph*/,
                    hipdnnPluginConstData_t& /*details*/) const override
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       "not reached");
    }

    size_t getMaxWorkspaceSize(
        const Handle& /*handle*/,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& /*graph*/,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& /*config*/)
        const override
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       "not reached");
    }

    void initializeExecutionContext(
        const Handle& /*handle*/,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& /*graph*/,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& /*config*/,
        Context& /*context*/) const override
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       "not reached");
    }

private:
    int64_t _id;
};

inline constexpr int64_t BELOW_THE_FLOOR_ID = 0x4C415A59;

/// A hand-written engine whose declared schema is below every graph's floor: the schema guard
/// holds it back, so a manager holding it and one proxy takes the guarded sequential loop.
class BelowTheFloorEngine final : public FakeEngine
{
public:
    BelowTheFloorEngine()
        : FakeEngine(BELOW_THE_FLOOR_ID)
    {
    }

    bool isApplicable(
        Handle& /*handle*/,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& /*graph*/) const override
    {
        ADD_FAILURE() << "the schema guard asked an engine below the graph's floor";
        return false;
    }
};

/// Registers a BelowTheFloorEngine in @p manager, under a schema below every graph's floor.
inline void addBelowTheFloorEngine(core::ApplicabilityManager& manager)
{
    manager.addEngine(std::make_unique<BelowTheFloorEngine>(),
                      "below the floor",
                      hipdnn_data_sdk::utilities::Version{std::string("0.9.0")});
}

/// The engines of the decline fixture root.
inline constexpr std::array<const char*, 2> LAZY_DECLINE_ENGINES{
    "hipkerneltest:LazyDeclineMissingKmd", "hipkerneltest:LazyDeclineNoPack"};

/// The decline fixture root, resolved relative to this test binary.
inline std::filesystem::path lazyDeclineRoot()
{
    return descriptorSetRoot(HIPKERNELPROVIDER_LAZY_DECLINE_RELDIR);
}

/// Whether the decline fixture root is one of the provider's descriptor search directories.
inline bool lazyDeclineRootIsSearched()
{
    const auto fixture = lazyDeclineRoot();
    for(const auto& directory : kernel_ingestor_engine::descriptorSearchDirectories())
    {
        std::error_code failed;
        if(std::filesystem::equivalent(directory, fixture, failed))
        {
            return true;
        }
    }
    return false;
}

/// Skips the calling case unless the decline fixture root is searched, and fails it instead
/// when HKP_REQUIRE_LAZY_DECLINE_ROOT is set, as the hip-kernel-provider-lazy-decline entries
/// set it. Call it from SetUp() and return when IsSkipped() or HasFatalFailure() holds.
inline void requireLazyDeclineRoot()
{
    if(lazyDeclineRootIsSearched())
    {
        return;
    }
    if(!hipdnn_data_sdk::utilities::getEnv("HKP_REQUIRE_LAZY_DECLINE_ROOT").empty())
    {
        FAIL() << "HKP_REQUIRE_LAZY_DECLINE_ROOT is set, but no descriptor directory is the "
                  "LazyDecline fixture root "
               << lazyDeclineRoot();
    }
    GTEST_SKIP() << "the LazyDecline fixture root is searched only under the "
                    "hip-kernel-provider-lazy-decline CTest entry";
}

} // namespace hip_kernel_provider::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
