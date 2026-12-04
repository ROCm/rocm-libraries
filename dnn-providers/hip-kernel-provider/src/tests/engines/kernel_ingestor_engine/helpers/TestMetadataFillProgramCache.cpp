// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "engines/kernel_ingestor_engine/helpers/MetadataFillProgram.hpp"

/**
 * @file TestMetadataFillProgramCache.cpp
 * @brief The cache's compile-once, load-once and failure rules, driven by an injected compile
 *        and load, so no compiler and no device is involved.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

constexpr const char* GFX942_RAW = "gfx942:sramecc+:xnack-";
constexpr const char* GFX950_RAW = "gfx950:sramecc+:xnack-";

/// A function handle that names a slot, never dereferenced.
hipFunction_t fakeFunction(std::size_t slot)
{
    static std::array<char, 64> s_slots{};
    return reinterpret_cast<hipFunction_t>(&s_slots.at(slot));
}

/// The compiler and the loader the cache is given, recording every call.
class FakeToolchain
{
public:
    MetadataFillProgramCache makeCache()
    {
        return {[this](const std::string& arch) { return compile(arch); },
                [this](const std::vector<uint8_t>& bytes, int ordinal) {
                    return load(bytes, ordinal);
                }};
    }

    std::vector<std::string> compiledArchs() const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _compiledArchs;
    }

    std::vector<int> loadedOrdinals() const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _loadedOrdinals;
    }

    std::vector<std::vector<uint8_t>> loadedBytes() const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _loadedBytes;
    }

    /// The next compile fails with this status and log, then compiles succeed again.
    void failNextCompile(int status, std::string statusName, std::string log)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _failure = MetadataFillCompileResult{{}, status, std::move(statusName), std::move(log)};
    }

    /// The next compile reports success and no code.
    void returnNoCodeObject()
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _failure = MetadataFillCompileResult{{}, 0, "HIPRTC_SUCCESS", ""};
    }

    /// The next load throws, then loads succeed again.
    void failNextLoad()
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _failNextLoad = true;
    }

    /// The next load returns no function.
    void loadReturnsNull()
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _returnNull = true;
    }

    /// Every compile sleeps this long, so threads that ask together overlap in it.
    void slowCompiles(std::chrono::milliseconds duration)
    {
        _compileDelay = duration;
    }

    /// Makes a compile for @p arch stop inside the compiler until releaseHeldCompile().
    void holdCompileFor(std::string arch)
    {
        const std::lock_guard<std::mutex> lock(_gateMutex);
        _heldArch = std::move(arch);
        _heldStarted = false;
        _heldReleased = false;
    }

    /// Whether the held compile is now inside the compiler, waiting up to @p timeout.
    bool waitUntilHeldCompileStarts(std::chrono::milliseconds timeout)
    {
        std::unique_lock<std::mutex> lock(_gateMutex);
        return _gate.wait_for(lock, timeout, [this] { return _heldStarted; });
    }

    void releaseHeldCompile()
    {
        {
            const std::lock_guard<std::mutex> lock(_gateMutex);
            _heldReleased = true;
        }
        _gate.notify_all();
    }

private:
    MetadataFillCompileResult compile(const std::string& arch)
    {
        {
            std::unique_lock<std::mutex> lock(_gateMutex);
            if(arch == _heldArch)
            {
                _heldStarted = true;
                _gate.notify_all();
                _gate.wait(lock, [this] { return _heldReleased; });
            }
        }
        std::this_thread::sleep_for(_compileDelay);
        const std::lock_guard<std::mutex> lock(_mutex);
        _compiledArchs.push_back(arch);
        if(_failure.has_value())
        {
            auto failure = *_failure;
            _failure.reset();
            return failure;
        }
        MetadataFillCompileResult result;
        result.statusName = "HIPRTC_SUCCESS";
        // The bytes name the architecture they were compiled for, so a test can tell whose
        // code a load received.
        result.codeObject.assign(arch.begin(), arch.end());
        return result;
    }

    hipFunction_t load(const std::vector<uint8_t>& bytes, int ordinal)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        if(_failNextLoad)
        {
            _failNextLoad = false;
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                           "the device refused the code object");
        }
        _loadedOrdinals.push_back(ordinal);
        _loadedBytes.push_back(bytes);
        if(_returnNull)
        {
            _returnNull = false;
            return nullptr;
        }
        return fakeFunction(static_cast<std::size_t>(ordinal));
    }

    std::mutex _gateMutex;
    std::condition_variable _gate;
    std::string _heldArch;
    bool _heldStarted = false;
    bool _heldReleased = false;
    mutable std::mutex _mutex;
    std::chrono::milliseconds _compileDelay{0};
    std::vector<std::string> _compiledArchs;
    std::vector<int> _loadedOrdinals;
    std::vector<std::vector<uint8_t>> _loadedBytes;
    std::optional<MetadataFillCompileResult> _failure;
    bool _failNextLoad = false;
    bool _returnNull = false;
};

} // namespace

TEST(TestMetadataFillProgramCache, CompilesOncePerArchitectureForAnyNumberOfDevices)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();

    static_cast<void>(cache.prepare(0, GFX942_RAW));
    static_cast<void>(cache.prepare(1, GFX942_RAW));
    static_cast<void>(cache.prepare(2, GFX942_RAW));
    static_cast<void>(cache.prepare(0, GFX942_RAW));
    EXPECT_EQ(toolchain.compiledArchs().size(), 1u);

    static_cast<void>(cache.prepare(3, GFX950_RAW));
    static_cast<void>(cache.prepare(4, GFX950_RAW));
    EXPECT_EQ(toolchain.compiledArchs().size(), 2u);
}

// The code object is built for the base architecture, so one build serves every feature
// setting a device of it reports; the cache is keyed on the name as the device reports it.
TEST(TestMetadataFillProgramCache, CompilesForTheArchitectureWithItsFeatureSuffixesRemoved)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();

    static_cast<void>(cache.prepare(0, GFX942_RAW));
    static_cast<void>(cache.prepare(1, "gfx942"));
    static_cast<void>(cache.prepare(2, "gfx950:sramecc+:xnack-"));

    const std::vector<std::string> expected = {"gfx942", "gfx942", "gfx950"};
    EXPECT_EQ(toolchain.compiledArchs(), expected);
}

TEST(TestMetadataFillProgramCache, LoadsOncePerDeviceOrdinal)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();

    hipFunction_t first = cache.prepare(0, GFX942_RAW);
    EXPECT_EQ(cache.prepare(0, GFX942_RAW), first);
    EXPECT_EQ(toolchain.loadedOrdinals().size(), 1u);

    hipFunction_t second = cache.prepare(1, GFX942_RAW);
    EXPECT_NE(second, first);
    EXPECT_EQ(cache.prepare(1, GFX942_RAW), second);
    EXPECT_EQ(cache.prepare(0, GFX942_RAW), first);

    const std::vector<int> expected = {0, 1};
    EXPECT_EQ(toolchain.loadedOrdinals(), expected);
    EXPECT_EQ(toolchain.compiledArchs().size(), 1u);
}

TEST(TestMetadataFillProgramCache, EveryDeviceLoadsTheBytesCompiledForItsArchitecture)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();

    static_cast<void>(cache.prepare(0, GFX942_RAW));
    static_cast<void>(cache.prepare(1, GFX950_RAW));
    static_cast<void>(cache.prepare(2, GFX942_RAW));

    const auto bytes = toolchain.loadedBytes();
    ASSERT_EQ(bytes.size(), 3u);
    EXPECT_EQ(std::string(bytes[0].begin(), bytes[0].end()), "gfx942");
    EXPECT_EQ(std::string(bytes[1].begin(), bytes[1].end()), "gfx950");
    EXPECT_EQ(std::string(bytes[2].begin(), bytes[2].end()), "gfx942");
}

// A TMPDIR that was unwritable at the first plan build must not poison the process: nothing
// about the failure is kept, and the next build compiles again.
TEST(TestMetadataFillProgramCache, AFailedCompileIsNotCached)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();

    toolchain.failNextCompile(6, "HIPRTC_ERROR_COMPILATION", "");
    EXPECT_THROW(static_cast<void>(cache.prepare(0, GFX942_RAW)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_TRUE(toolchain.loadedOrdinals().empty());

    hipFunction_t function = nullptr;
    EXPECT_NO_THROW(function = cache.prepare(0, GFX942_RAW));
    EXPECT_NE(function, nullptr);
    EXPECT_EQ(toolchain.compiledArchs().size(), 2u);
    EXPECT_EQ(toolchain.loadedOrdinals().size(), 1u);
}

TEST(TestMetadataFillProgramCache, AFailedLoadIsNotCachedAndKeepsTheCompiledBytes)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();

    toolchain.failNextLoad();
    EXPECT_THROW(static_cast<void>(cache.prepare(0, GFX942_RAW)),
                 hipdnn_plugin_sdk::HipdnnPluginException);

    hipFunction_t function = nullptr;
    EXPECT_NO_THROW(function = cache.prepare(0, GFX942_RAW));
    EXPECT_NE(function, nullptr);
    // The compile is the expensive step and it succeeded, so it is not repeated.
    EXPECT_EQ(toolchain.compiledArchs().size(), 1u);
    EXPECT_EQ(toolchain.loadedOrdinals().size(), 1u);
}

TEST(TestMetadataFillProgramCache, ACompileErrorNamesTheKernelTheStatusTheLogAndTheTmpdir)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();
    toolchain.failNextCompile(6, "HIPRTC_ERROR_COMPILATION", "error: expected ';' after 'return'");

    try
    {
        static_cast<void>(cache.prepare(0, GFX942_RAW));
        FAIL() << "prepare() did not throw";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        const std::string message = e.what();
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
        EXPECT_NE(message.find(METADATA_FILL_SYMBOL), std::string::npos) << message;
        EXPECT_NE(message.find("HIPRTC_ERROR_COMPILATION"), std::string::npos) << message;
        EXPECT_NE(message.find("(6)"), std::string::npos) << message;
        EXPECT_NE(message.find("expected ';' after 'return'"), std::string::npos) << message;
        EXPECT_NE(message.find("TMPDIR"), std::string::npos) << message;
        // The architecture the code was built for, and the one the device reported.
        EXPECT_NE(message.find("'gfx942'"), std::string::npos) << message;
        EXPECT_NE(message.find(GFX942_RAW), std::string::npos) << message;
    }
}

// hipRTC reports an unwritable TMPDIR as a compilation error with nothing in the log, so the
// message has to say the log was empty rather than end after "log:".
TEST(TestMetadataFillProgramCache, AnEmptyLogIsSaidToBeEmpty)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();
    toolchain.failNextCompile(6, "HIPRTC_ERROR_COMPILATION", "");

    try
    {
        static_cast<void>(cache.prepare(0, GFX942_RAW));
        FAIL() << "prepare() did not throw";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        const std::string message = e.what();
        EXPECT_NE(message.find("(empty)"), std::string::npos) << message;
        EXPECT_NE(message.find("TMPDIR"), std::string::npos) << message;
    }
}

TEST(TestMetadataFillProgramCache, SuccessWithNoCodeObjectIsRefused)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();
    toolchain.returnNoCodeObject();

    EXPECT_THROW(static_cast<void>(cache.prepare(0, GFX942_RAW)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_TRUE(toolchain.loadedOrdinals().empty());
    EXPECT_NO_THROW(static_cast<void>(cache.prepare(0, GFX942_RAW)));
}

TEST(TestMetadataFillProgramCache, ALoadThatYieldsNoFunctionIsRefusedAndNotCached)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();
    toolchain.loadReturnsNull();

    EXPECT_THROW(static_cast<void>(cache.prepare(0, GFX942_RAW)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_NE(cache.prepare(0, GFX942_RAW), nullptr);
}

TEST(TestMetadataFillProgramCache, ADeviceThatNamesNoOrdinalIsRefusedBeforeAnyWork)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();

    EXPECT_THROW(static_cast<void>(cache.prepare(-1, GFX942_RAW)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_TRUE(toolchain.compiledArchs().empty());
}

// execute() has no business meeting a compiler: forLaunch answers from what prepare() built
// and refuses, rather than compiles, when nothing was built.
TEST(TestMetadataFillProgramCache, ForLaunchNeverCompiles)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();

    EXPECT_THROW(static_cast<void>(cache.forLaunch(0, GFX942_RAW)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_TRUE(toolchain.compiledArchs().empty());
    EXPECT_TRUE(toolchain.loadedOrdinals().empty());

    static_cast<void>(cache.prepare(0, GFX942_RAW));
    ASSERT_EQ(toolchain.compiledArchs().size(), 1u);

    // Another architecture was never prepared: still no compile.
    EXPECT_THROW(static_cast<void>(cache.forLaunch(0, GFX950_RAW)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_EQ(toolchain.compiledArchs().size(), 1u);
}

TEST(TestMetadataFillProgramCache, ForLaunchAnswersFromWhatPrepareCachedAndLoadsASecondDevice)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();

    hipFunction_t prepared = cache.prepare(0, GFX942_RAW);
    EXPECT_EQ(cache.forLaunch(0, GFX942_RAW), prepared);
    EXPECT_EQ(toolchain.loadedOrdinals().size(), 1u);

    // A second device of the architecture loads from the bytes already compiled.
    hipFunction_t second = cache.forLaunch(1, GFX942_RAW);
    EXPECT_NE(second, nullptr);
    EXPECT_NE(second, prepared);
    EXPECT_EQ(cache.forLaunch(1, GFX942_RAW), second);
    EXPECT_EQ(cache.prepare(1, GFX942_RAW), second);

    const std::vector<int> expectedLoads = {0, 1};
    EXPECT_EQ(toolchain.loadedOrdinals(), expectedLoads);
    EXPECT_EQ(toolchain.compiledArchs().size(), 1u);
}

TEST(TestMetadataFillProgramCache, ForLaunchDoesNotCacheAFailedLoad)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();
    static_cast<void>(cache.prepare(0, GFX942_RAW));

    toolchain.failNextLoad();
    EXPECT_THROW(static_cast<void>(cache.forLaunch(1, GFX942_RAW)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_NE(cache.forLaunch(1, GFX942_RAW), nullptr);
    EXPECT_EQ(toolchain.compiledArchs().size(), 1u);
}

// execute() resolves its function through forLaunch on whatever thread runs it, and a plan build
// on another thread may be inside the compiler for an architecture nobody has used yet. The
// launch must not wait for that compile.
TEST(TestMetadataFillProgramCache, ForLaunchDoesNotWaitForACompileOnAnotherThread)
{
    FakeToolchain toolchain;
    auto cache = toolchain.makeCache();
    hipFunction_t prepared = cache.prepare(0, GFX942_RAW);

    toolchain.holdCompileFor("gfx950");
    std::thread builder([&] { static_cast<void>(cache.prepare(1, GFX950_RAW)); });
    // Whatever happens next, the held compile must end, or the builder never joins.
    const auto releaseAndJoin = [&] {
        toolchain.releaseHeldCompile();
        builder.join();
    };
    if(!toolchain.waitUntilHeldCompileStarts(std::chrono::seconds(10)))
    {
        releaseAndJoin();
        FAIL() << "the held compile never started";
    }

    // The launch runs on its own thread, so a launch that did wait fails the test instead of
    // hanging it.
    auto launched = std::async(std::launch::async, [&] { return cache.forLaunch(0, GFX942_RAW); });
    const bool finished = launched.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    releaseAndJoin();

    ASSERT_TRUE(finished) << "forLaunch waited for a compile running on another thread";
    EXPECT_EQ(launched.get(), prepared);
    EXPECT_EQ(toolchain.compiledArchs().size(), 2u);
}

// Plans build on several threads. A cache that dropped its lock would compile and load more
// than once; the compile sleeps so that the threads overlap in it.
TEST(TestMetadataFillProgramCache, ConcurrentPreparesCompileAndLoadOnce)
{
    FakeToolchain toolchain;
    toolchain.slowCompiles(std::chrono::milliseconds(20));
    auto cache = toolchain.makeCache();

    constexpr int THREADS = 8;
    std::atomic<int> arrived{0};
    std::vector<hipFunction_t> results(THREADS, nullptr);
    std::vector<std::thread> threads;
    threads.reserve(THREADS);
    for(int t = 0; t < THREADS; ++t)
    {
        threads.emplace_back([&, t] {
            arrived.fetch_add(1);
            while(arrived.load() < THREADS)
            {
                std::this_thread::yield();
            }
            // Four threads ask for device 0 and four for device 1, all for one architecture.
            results[static_cast<std::size_t>(t)] = cache.prepare(t % 2, GFX942_RAW);
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }

    EXPECT_EQ(toolchain.compiledArchs().size(), 1u);
    EXPECT_EQ(toolchain.loadedOrdinals().size(), 2u);
    for(int t = 0; t < THREADS; ++t)
    {
        EXPECT_EQ(results[static_cast<std::size_t>(t)], results[static_cast<std::size_t>(t % 2)]);
    }
}

// The launch helper every engine's execute() calls goes through the process-wide cache, and
// execute() never compiles: an architecture no plan prepared is refused, by name, before any
// device is touched or anything is enqueued.
TEST(TestMetadataFillLaunchHelper, AnArchitectureNoPlanPreparedIsRefusedBeforeAnyLaunch)
{
    const auto plan = makeMetadataFillPlan({MetadataFillSection{0, 4, 0, 1}});
    std::array<int32_t, 4> workspace{};
    try
    {
        launchMetadataFillOnStream(0, "gfx-never-prepared", plan, workspace.data(), nullptr);
        ADD_FAILURE() << "the launch was accepted";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR) << e.what();
        EXPECT_NE(std::string(e.what()).find("gfx-never-prepared"), std::string::npos) << e.what();
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
