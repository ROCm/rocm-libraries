// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Fake plugin that exports hipdnnPluginSetCacheCallbacks (engine plugin API 1.8.0). When the
// backend hands it the cache table it counts the call and runs one put and get through the
// table, so a test can see that the table works from inside a plugin.
//
// Built twice: as test_cache_callbacks_plugin and, with TEST_CACHE_CALLBACKS_DUPLICATE, as
// test_cache_callbacks_duplicate_plugin. Both report the same plugin name, so the backend gives
// the table to whichever loads first only. The duplicate has its own engine ID, so only the
// plugin name collides.
//
// It also exports hipdnnEnginePluginGetEngineRevisions (engine plugin API 1.8.0), reporting
// fixed revisions for its engine and declining any other, and counts the queries for its engine.
//
// The test reads the result through exported C functions:
//   hipdnnTestCacheCallbacksPluginGetSetCount() -> uint32_t
//   hipdnnTestCacheCallbacksPluginGetRoundTrip() -> int32_t
//     (-1: no table yet, 1: the put and get round-tripped, 0: they did not)
//   hipdnnTestCacheCallbacksPluginGetRevisionQueries() -> uint32_t

#include "TestPluginCommon.hpp"
#include "TestPluginEngineIdMap.hpp"

#include <hipdnn_plugin_sdk/PluginCacheApi.h>

#include <atomic>
#include <cstdint>
#include <cstring>

// NOLINTNEXTLINE
thread_local char
    hipdnn_plugin_sdk::PluginLastErrorManager::s_lastError[HIPDNN_PLUGIN_ERROR_STRING_MAX_LENGTH]
    = "";

namespace
{

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<uint32_t> gSetCount{0};
std::atomic<int32_t> gRoundTrip{-1};
std::atomic<uint32_t> gRevisionQueries{0};
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

constexpr const char* PROBE_SUFFIX = "probe";
constexpr const char* PROBE_KEY = "probe-key";
constexpr const char* PROBE_VALUE = "cache-callbacks-probe";

bool roundTrip(const hipdnnPluginCacheCallbacks_t& table)
{
    const auto keySize = std::strlen(PROBE_KEY);
    const auto valueSize = std::strlen(PROBE_VALUE);
    if(table.put(table.user_data,
                 table.process_scope,
                 PROBE_SUFFIX,
                 1,
                 PROBE_KEY,
                 keySize,
                 PROBE_VALUE,
                 valueSize,
                 0)
       != HIPDNN_PLUGIN_CACHE_HIT)
    {
        return false;
    }

    hipdnnPluginCacheValue_t value{};
    if(table.get(table.user_data, table.process_scope, PROBE_SUFFIX, 1, PROBE_KEY, keySize, &value)
       != HIPDNN_PLUGIN_CACHE_HIT)
    {
        return false;
    }
    const bool same
        = value.size == valueSize && std::memcmp(value.data, PROBE_VALUE, valueSize) == 0;
    table.release(table.user_data, value.release_context);
    return same;
}

} // namespace

class CacheCallbacksPlugin : public TestPluginBase
{
public:
    const char* getPluginName() const override
    {
        return "test_CacheCallbacksPlugin";
    }
    const char* getPluginVersion() const override
    {
        return "1.0.0";
    }

    const char* getPluginApiVersion() const override
    {
        return apiVersionWithoutTweak();
    }

    int64_t getEngineId() const override
    {
#ifdef TEST_CACHE_CALLBACKS_DUPLICATE
        return hipdnn_tests::plugin_constants::engineId<CacheCallbacksDuplicatePlugin>();
#else
        return hipdnn_tests::plugin_constants::engineId<CacheCallbacksPlugin>();
#endif
    }
    uint32_t getNumEngines() const override
    {
        return 1;
    }
    uint32_t getNumApplicableEngines() const override
    {
        return 0;
    }
};

// Initialize plugin instance on load
__attribute__((constructor)) static void initializePlugin()
{
    TestPluginBase::setInstance(std::make_unique<CacheCallbacksPlugin>());
}

// Register all API functions
REGISTER_TEST_PLUGIN_API()

extern "C" {

HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnPluginSetCacheCallbacks(const hipdnnPluginCacheCallbacks_t* callbacks)
{
    gSetCount.fetch_add(1);
    if(callbacks == nullptr || callbacks->struct_size < sizeof(hipdnnPluginCacheCallbacks_t)
       || callbacks->version < HIPDNN_PLUGIN_CACHE_CALLBACKS_VERSION)
    {
        gRoundTrip.store(0);
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    gRoundTrip.store(roundTrip(*callbacks) ? 1 : 0);
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT uint32_t hipdnnTestCacheCallbacksPluginGetSetCount()
{
    return gSetCount.load();
}

HIPDNN_PLUGIN_EXPORT int32_t hipdnnTestCacheCallbacksPluginGetRoundTrip()
{
    return gRoundTrip.load();
}

HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginGetEngineRevisions(int64_t engineId,
                                         const char** selectorRevision,
                                         const char** codegenRevision)
{
    if(selectorRevision == nullptr || codegenRevision == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    if(engineId != TestPluginBase::getInstance()->getEngineId())
    {
        return HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE;
    }
    gRevisionQueries.fetch_add(1);
    *selectorRevision = "test-cache-callbacks-selector-1";
    *codegenRevision = "test-cache-callbacks-codegen-1";
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT uint32_t hipdnnTestCacheCallbacksPluginGetRevisionQueries()
{
    return gRevisionQueries.load();
}

HIPDNN_PLUGIN_EXPORT void hipdnnTestCacheCallbacksPluginResetCounters()
{
    gSetCount.store(0);
    gRoundTrip.store(-1);
    gRevisionQueries.store(0);
}

} // extern "C"
