// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "TestPluginEngineIdMap.hpp"
#include <filesystem>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <stdexcept>
#include <string>

namespace hipdnn_tests::plugin_constants
{
// Test plugin directory constants relative to backend library location
inline const std::string& getTestPluginDefaultDir()
{
    static const std::string s_defaultDir
        = (std::filesystem::path(".") / "test_plugins" / "default").string();
    return s_defaultDir;
}

inline const std::string& getTestPluginCustomDir()
{
    static const std::string s_customDir
        = (std::filesystem::path(".") / "test_plugins" / "custom").string();
    return s_customDir;
}

// Compose full plugin path with existence checking
inline std::string getTestCustomFilepathForPlugin(const char* pluginName)
{
    namespace fs = std::filesystem;

    const fs::path pluginFile = fs::path(getTestPluginCustomDir())
                                / hipdnn_data_sdk::utilities::getLibraryName(pluginName);

    return pluginFile.string();
}

// Plugins in test_plugins/cache_callbacks, kept out of custom/ so loading all of custom/ never
// runs them.
inline std::string getTestCacheCallbacksFilepathForPlugin(const char* pluginName)
{
    namespace fs = std::filesystem;
    return (fs::path(".") / "test_plugins" / "cache_callbacks"
            / hipdnn_data_sdk::utilities::getLibraryName(pluginName))
        .string();
}

inline std::string testDefaultGoodPluginPath()
{
    namespace fs = std::filesystem;
    return (fs::path(getTestPluginDefaultDir())
            / hipdnn_data_sdk::utilities::getLibraryName(TEST_GOOD_DEFAULT_PLUGIN_NAME))
        .string();
}

// Generic fake; reports K_TEST_GOOD_PLUGIN_API_VERSION ("1.1.0", TestGoodPluginApiVersion.hpp),
// below the runtime pass-by-value floor.
inline const std::string& testGoodPluginPath()
{
    static const std::string s_testGoodPluginPath
        = getTestCustomFilepathForPlugin(TEST_GOOD_PLUGIN_NAME);
    return s_testGoodPluginPath;
}

inline const std::string& testExecuteFailsPluginPath()
{
    static const std::string s_testExecuteFailsPluginPath
        = getTestCustomFilepathForPlugin(TEST_EXECUTE_FAILS_PLUGIN_NAME);
    return s_testExecuteFailsPluginPath;
}

#ifdef TEST_NO_SOLVER_PLUGIN_NAME
inline const std::string& testNoSolverPluginPath()
{
    static const std::string s_testNoSolverPluginPath
        = getTestCustomFilepathForPlugin(TEST_NO_SOLVER_PLUGIN_NAME);
    return s_testNoSolverPluginPath;
}
#endif

#ifdef TEST_RESOURCE_FAIL_PLUGIN_NAME
inline const std::string& testResourceFailPluginPath()
{
    static const std::string s_testResourceFailPluginPath
        = getTestCustomFilepathForPlugin(TEST_RESOURCE_FAIL_PLUGIN_NAME);
    return s_testResourceFailPluginPath;
}
#endif

// The hashed-name plugin is consumed only by the frontend engine-filtering
// integration tests, so only targets that define TEST_HASHED_NAME_PLUGIN_NAME get
// this accessor.
#ifdef TEST_HASHED_NAME_PLUGIN_NAME
inline const std::string& testHashedNamePluginPath()
{
    static const std::string s_testHashedNamePluginPath
        = getTestCustomFilepathForPlugin(TEST_HASHED_NAME_PLUGIN_NAME);
    return s_testHashedNamePluginPath;
}
#endif

// The mismatched-name plugin is consumed only by the backend plugin-loading
// integration tests, so the accessor is guarded the same way.
#ifdef TEST_MISMATCHED_NAME_PLUGIN_NAME
inline const std::string& testMismatchedNamePluginPath()
{
    static const std::string s_testMismatchedNamePluginPath
        = getTestCustomFilepathForPlugin(TEST_MISMATCHED_NAME_PLUGIN_NAME);
    return s_testMismatchedNamePluginPath;
}
#endif

inline const std::string& testNoApplicableEnginesAPluginPath()
{
    static const std::string s_testNoApplicableEnginesPluginPath
        = getTestCustomFilepathForPlugin(TEST_NO_APPLICABLE_ENGINES_A_PLUGIN_NAME);
    return s_testNoApplicableEnginesPluginPath;
}

inline const std::string& testNoApplicableEnginesBPluginPath()
{
    static const std::string s_testNoApplicableEnginesPluginPath
        = getTestCustomFilepathForPlugin(TEST_NO_APPLICABLE_ENGINES_B_PLUGIN_NAME);
    return s_testNoApplicableEnginesPluginPath;
}

inline const std::string& testDuplicateIdAPluginPath()
{
    static const std::string s_testDuplicateIdAPluginPath
        = getTestCustomFilepathForPlugin(TEST_DUPLICATE_ID_A_PLUGIN_NAME);
    return s_testDuplicateIdAPluginPath;
}

inline const std::string& testDuplicateIdBPluginPath()
{
    static const std::string s_testDuplicateIdBPluginPath
        = getTestCustomFilepathForPlugin(TEST_DUPLICATE_ID_B_PLUGIN_NAME);
    return s_testDuplicateIdBPluginPath;
}

inline const std::string& testIncompleteApiPluginPath()
{
    static const std::string s_testIncompleteApiPluginPath
        = getTestCustomFilepathForPlugin(TEST_INCOMPLETE_API_PLUGIN_NAME);
    return s_testIncompleteApiPluginPath;
}

inline const std::string& testKnobsPluginPath()
{
    static const std::string s_testKnobsPluginPath
        = getTestCustomFilepathForPlugin(TEST_KNOBS_PLUGIN_NAME);
    return s_testKnobsPluginPath;
}

inline const std::string& testKnobConstraintValidationPluginPath()
{
    static const std::string s_testKnobConstraintValidationPluginPath
        = getTestCustomFilepathForPlugin(TEST_KNOB_CONSTRAINT_VALIDATION_PLUGIN_NAME);
    return s_testKnobConstraintValidationPluginPath;
}

inline const std::string& testIncompatibleVersionPluginPath()
{
    static const std::string s_testIncompatibleVersionPluginPath
        = getTestCustomFilepathForPlugin(TEST_INCOMPATIBLE_VERSION_PLUGIN_NAME);
    return s_testIncompatibleVersionPluginPath;
}

// Override-execute fake-plugin paths.
inline const std::string& testOverrideImplementingPluginPath()
{
    static const std::string s_path
        = getTestCustomFilepathForPlugin(TEST_OVERRIDE_IMPLEMENTING_PLUGIN_NAME);
    return s_path;
}

// Runtime pass-by-value fake reports K_PASS_BY_VALUE_MIN_API_VERSION ("1.2.0").
inline const std::string& testPassByValuePluginPath()
{
    static const std::string s_path
        = getTestCustomFilepathForPlugin(TEST_PASS_BY_VALUE_PLUGIN_NAME);
    return s_path;
}

// Runtime pass-by-value RECORDER fake reports "1.2.0" and records the host scalar
// it resolves from device_buffers at execute, for delivery verification.
#ifdef TEST_PASS_BY_VALUE_RECORDER_PLUGIN_NAME
inline const std::string& testPassByValueRecorderPluginPath()
{
    static const std::string s_path
        = getTestCustomFilepathForPlugin(TEST_PASS_BY_VALUE_RECORDER_PLUGIN_NAME);
    return s_path;
}
#endif

// Cache-callback fakes: the same plugin name built twice (TestCacheCallbacksPlugin.cpp).
#ifdef TEST_CACHE_CALLBACKS_PLUGIN_NAME
inline const std::string& testCacheCallbacksPluginPath()
{
    static const std::string s_path
        = getTestCacheCallbacksFilepathForPlugin(TEST_CACHE_CALLBACKS_PLUGIN_NAME);
    return s_path;
}
#endif

#ifdef TEST_CACHE_CALLBACKS_DUPLICATE_PLUGIN_NAME
inline const std::string& testCacheCallbacksDuplicatePluginPath()
{
    static const std::string s_path
        = getTestCacheCallbacksFilepathForPlugin(TEST_CACHE_CALLBACKS_DUPLICATE_PLUGIN_NAME);
    return s_path;
}
#endif

inline const std::string& testOverrideOmittingPluginPath()
{
    static const std::string s_path
        = getTestCustomFilepathForPlugin(TEST_OVERRIDE_OMITTING_PLUGIN_NAME);
    return s_path;
}

inline const std::string& testVersionLiarPluginPath()
{
    static const std::string s_path = getTestCustomFilepathForPlugin(TEST_VERSION_LIAR_PLUGIN_NAME);
    return s_path;
}

inline const std::string& testSecondOverridePluginPath()
{
    static const std::string s_path
        = getTestCustomFilepathForPlugin(TEST_SECOND_OVERRIDE_PLUGIN_NAME);
    return s_path;
}

inline const std::string& testMalformedVersionPluginPath()
{
    static const std::string s_path
        = getTestCustomFilepathForPlugin(TEST_MALFORMED_VERSION_PLUGIN_NAME);
    return s_path;
}

inline const std::string& testVersionZeroPluginPath()
{
    static const std::string s_path = getTestCustomFilepathForPlugin(TEST_VERSION_ZERO_PLUGIN_NAME);
    return s_path;
}

// Heuristic test plugins. Policy name registered by test_good_heuristic_plugin --
// callers that need a specific policy should set HIPDNN_HEUR_POLICY_ORDER to
// this value via a scoped env guard.
inline const char* testGoodHeuristicPolicyName()
{
    return "TestGoodHeuristicPolicy";
}

inline const std::string& testGoodHeuristicPluginPath()
{
    static const std::string s_testGoodHeuristicPluginPath
        = getTestCustomFilepathForPlugin(TEST_GOOD_HEURISTIC_PLUGIN_NAME);
    return s_testGoodHeuristicPluginPath;
}

// The autotune plugin is consumed only by the frontend autotune integration
// tests. Only targets that define TEST_AUTOTUNE_PLUGIN_NAME (the frontend test
// target) get this accessor; the backend test target deliberately carries no
// autotune-plugin wiring, so the macro is absent there and this is compiled out.
#ifdef TEST_AUTOTUNE_PLUGIN_NAME
inline const std::string& testAutotunePluginPath()
{
    static const std::string s_testAutotunePluginPath
        = getTestCustomFilepathForPlugin(TEST_AUTOTUNE_PLUGIN_NAME);
    return s_testAutotunePluginPath;
}
#endif

// Consumed only by the cuDNN v8 compatibility layer integration tests in the frontend test target.
#ifdef TEST_CUDNN_COMPATIBILITY_V8_PLUGIN_NAME
inline const std::string& testCudnnCompatibilityV8PluginPath()
{
    static const std::string s_testCudnnCompatibilityV8PluginPath
        = getTestCustomFilepathForPlugin(TEST_CUDNN_COMPATIBILITY_V8_PLUGIN_NAME);
    return s_testCudnnCompatibilityV8PluginPath;
}
#endif
} // namespace hipdnn_tests::plugin_constants
