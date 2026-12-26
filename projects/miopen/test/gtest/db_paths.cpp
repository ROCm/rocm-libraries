// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#include <miopen/secure_fs.hpp>

#include <miopen/db_path.hpp>
#include <miopen/db.hpp>
#include <miopen/binary_cache.hpp>
#include <miopen/filesystem.hpp>
#include <miopen/filesystem_checker.hpp>
#include <miopen/logger.hpp>
#include <miopen/tmp_dir.hpp>
#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include "gtest_common.hpp"

#include <algorithm>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <miopen/miopen.h>
#include <windows.h>
#endif

using ::testing::_;
using ::testing::Return;

namespace fs = miopen::fs;

MIOPEN_LIB_ENV_VAR(MIOPEN_USER_DB_PATH)
MIOPEN_LIB_ENV_VAR(MIOPEN_CUSTOM_CACHE_DIR)
MIOPEN_LIB_ENV_VAR(MIOPEN_SYSTEM_DB_PATH)
MIOPEN_LIB_ENV_VAR(MIOPEN_DEBUG_DISABLE_SYSTEM_DB)
MIOPEN_LIB_ENV_VAR(MIOPEN_DEBUG_DISABLE_USER_DB)

// Mock filesystem checker for testing
class MockFilesystemChecker : public miopen::IFilesystemChecker
{
public:
    MOCK_METHOD(bool, IsNetworkedFilesystem, (const fs::path& path), (const, override));
};

// Test fixture for db_path tests with filesystem mocking
class DbPathsFixture : public ::testing::Test
{
protected:
    testing::NiceMock<MockFilesystemChecker> mock_checker;

    void SetUp() override
    {
        // Reset cached paths to allow fresh initialization with new mock/env settings
        miopen::testing::ResetCachedPaths();
        miopen::testing::ResetUserDbPath();

        // Install the mock checker before any path functions are called
        miopen::SetFilesystemChecker(&mock_checker);
    }

    void TearDown() override
    {
        // Restore default checker
        miopen::testing::ResetCachedPaths();
        miopen::testing::ResetUserDbPath();
        miopen::SetFilesystemChecker(nullptr);
    }
};

class CPU_DbPaths_NONE : public DbPathsFixture, public testing::WithParamInterface<int>
{
};

namespace {

#if GTEST_HAS_DEATH_TEST && MIOPEN_ENABLE_SQLITE_KERN_CACHE && defined(MIOPEN_CACHE_DIR) && \
    !MIOPEN_DISABLE_USERDB
struct ExitKernelCache
{
    const miopen::TargetProperties* target = nullptr;
    const std::vector<char>* binary        = nullptr;
};

ExitKernelCache& ExpectedExitKernelCache()
{
    // The payload and target stay on the stack while exit handlers run.
    static ExitKernelCache cache;
    return cache;
}

[[noreturn]] void CheckKernelCacheAtExit()
{
    const auto& expected = ExpectedExitKernelCache();
    try
    {
        if(expected.target != nullptr && expected.binary != nullptr &&
           miopen::LoadBinary(*expected.target, 1, "exit-cache", "") == *expected.binary)
            std::_Exit(EXIT_SUCCESS);
    }
    catch(...)
    {
    }
    std::_Exit(EXIT_FAILURE);
}

class ScopedProcessEnvironment
{
    const char* name;
    std::optional<std::string> previous;

public:
    ScopedProcessEnvironment(const char* name_, const std::string& value) : name{name_}
    {
        if(const auto* old = std::getenv(name))
            previous = old;
#ifdef _WIN32
        const auto status = _putenv_s(name, value.c_str());
#else
        const auto status = setenv(name, value.c_str(), 1);
#endif
        if(status != 0)
            MIOPEN_THROW("Failed to set process environment variable: " + std::string{name});
    }

    ScopedProcessEnvironment(const ScopedProcessEnvironment&)            = delete;
    ScopedProcessEnvironment& operator=(const ScopedProcessEnvironment&) = delete;

    ~ScopedProcessEnvironment()
    {
#ifdef _WIN32
        _putenv_s(name, previous ? previous->c_str() : "");
#else
        if(previous)
            setenv(name, previous->c_str(), 1);
        else
            unsetenv(name);
#endif
    }
};
#endif

class ScopedPathWarningLogging
{
    const bool previous_quiet = miopen::debug::LoggingQuiet;
    ScopedEnvironment<std::string> log_level;

public:
    explicit ScopedPathWarningLogging(bool quiet = false, bool warnings_enabled = true)
        : log_level{
              MIOPEN_LOG_LEVEL,
              std::to_string(static_cast<int>(warnings_enabled ? miopen::LoggingLevel::Warning
                                                               : miopen::LoggingLevel::Error))}
    {
        miopen::debug::LoggingQuiet = quiet;
    }
    ~ScopedPathWarningLogging() { miopen::debug::LoggingQuiet = previous_quiet; }
};

class ScopedStderrCapture
{
    bool active = true;

public:
    ScopedStderrCapture() { testing::internal::CaptureStderr(); }
    ~ScopedStderrCapture()
    {
        if(active)
            testing::internal::GetCapturedStderr();
    }
    std::string Finish()
    {
        auto result = testing::internal::GetCapturedStderr();
        active      = false;
        return result;
    }
};

struct PathWarningCase
{
    bool cache;
    bool network;
    bool override_path;
    const char* name;
    bool quiet            = false;
    bool warnings_enabled = true;
};

} // namespace

class CPU_DbPathWarnings_NONE : public DbPathsFixture,
                                public testing::WithParamInterface<PathWarningCase>
{
protected:
    fs::path GetPath() const
    {
        return GetParam().cache ? miopen::GetCachePath(false) : miopen::GetUserDbPath();
    }

    void ResetPath()
    {
        miopen::testing::ResetCachedPaths();
        miopen::testing::ResetUserDbPath();
    }
};

TEST_P(CPU_DbPathWarnings_NONE, NetworkDiagnosticsAndPathSelection)
{
    const auto& param = GetParam();
    miopen::TmpDir temp{"db_path_warnings"};
    const auto custom_path = temp.path / "override";
    ScopedEnvironment<std::string> cache_env(
        MIOPEN_CUSTOM_CACHE_DIR, param.cache && param.override_path ? custom_path.string() : "");
    ScopedEnvironment<std::string> db_env(
        MIOPEN_USER_DB_PATH, !param.cache && param.override_path ? custom_path.string() : "");
    ScopedEnvironment<bool> enable_user_db{MIOPEN_DEBUG_DISABLE_USER_DB, false};
    ScopedPathWarningLogging logging{param.quiet, param.warnings_enabled};

    // Resolve the normal path independently of the network condition. This also avoids
    // encoding build-specific default directories or cache version suffixes in the test.
    ON_CALL(mock_checker, IsNetworkedFilesystem(_)).WillByDefault(Return(false));
    const auto normal_path = GetPath();
    if(normal_path.empty())
        GTEST_SKIP() << "Requested user cache/database path is disabled in this build";
    if(param.override_path)
    {
        if(param.cache)
            EXPECT_EQ(normal_path.parent_path(), custom_path);
        else
            EXPECT_EQ(normal_path, custom_path);
    }
    ResetPath();
    ON_CALL(mock_checker, IsNetworkedFilesystem(_)).WillByDefault(Return(param.network));

    ScopedStderrCapture initial_capture;
    const auto selected_path = GetPath();
    const auto diagnostic    = initial_capture.Finish();

    if(param.network && param.warnings_enabled)
    {
        EXPECT_THAT(diagnostic, testing::HasSubstr("Warning"));
        EXPECT_THAT(diagnostic, testing::HasSubstr(normal_path.string()));
        EXPECT_THAT(
            diagnostic,
            testing::HasSubstr(param.cache ? "MIOPEN_CUSTOM_CACHE_DIR" : "MIOPEN_USER_DB_PATH"));
    }
    else
    {
        EXPECT_EQ(diagnostic, "");
    }

#if !MIOPEN_BUILD_DEV
    if(param.network && !param.override_path)
    {
        const auto fallback_root = miopen::GetUserScopedTempDir("miopen") /
                                   (param.cache ? ".cache" : ".config") / "miopen";
        const auto expected = param.cache ? fallback_root / normal_path.filename() : fallback_root;
        EXPECT_EQ(selected_path, expected);
        if(param.warnings_enabled)
            EXPECT_THAT(diagnostic, testing::HasSubstr(selected_path.string()));
    }
    else
#endif
    {
        EXPECT_EQ(selected_path, normal_path);
    }

    // A path first resolved during quiet warmup must not lose its warning or
    // repeat it when the normal find resumes.
    miopen::debug::LoggingQuiet = false;
    ScopedStderrCapture repeat_capture;
    EXPECT_EQ(GetPath(), selected_path);
    EXPECT_EQ(repeat_capture.Finish(), "") << "Cached path access must not repeat diagnostics";
}

INSTANTIATE_TEST_SUITE_P(
    Quick,
    CPU_DbPathWarnings_NONE,
    testing::Values(PathWarningCase{false, true, true, "UserDbNetworkOverride"},
                    PathWarningCase{true, true, true, "CacheNetworkOverride"},
                    PathWarningCase{false, false, true, "UserDbLocalOverride"},
                    PathWarningCase{true, false, true, "CacheLocalOverride"},
                    PathWarningCase{false, true, false, "UserDbNetworkDefault"},
                    PathWarningCase{true, true, false, "CacheNetworkDefault"},
                    PathWarningCase{false, true, true, "QuietUserDbNetworkOverride", true},
                    PathWarningCase{true, true, true, "QuietCacheNetworkOverride", true},
                    PathWarningCase{false, true, false, "QuietUserDbNetworkDefault", true},
                    PathWarningCase{true, true, false, "QuietCacheNetworkDefault", true},
                    PathWarningCase{false, false, true, "QuietUserDbLocalOverride", true},
                    PathWarningCase{true, false, true, "QuietCacheLocalOverride", true},
                    PathWarningCase{false, true, true, "SuppressedUserDbNetwork", true, false},
                    PathWarningCase{true, true, true, "SuppressedCacheNetwork", true, false}),
    [](const testing::TestParamInfo<PathWarningCase>& info) { return info.param.name; });

using CPU_CachePathLifetimeDeathTest_NONE = testing::TestWithParam<int>;

TEST_P(CPU_CachePathLifetimeDeathTest_NONE, SQLiteCacheSurvivesLateExitCallback)
{
#if GTEST_HAS_DEATH_TEST && MIOPEN_ENABLE_SQLITE_KERN_CACHE && defined(MIOPEN_CACHE_DIR) && \
    !MIOPEN_DISABLE_USERDB
    constexpr const char* child_directory_env = "MIOPEN_TEST_CACHE_LIFETIME_DIR";
    const auto* inherited_directory           = std::getenv(child_directory_env);
    std::optional<miopen::TmpDir> directory;
    if(inherited_directory == nullptr)
        directory.emplace("sqlite cache lifetime");
    const auto root = directory ? directory->path : fs::path{inherited_directory};

    // Native environment inheritance and Google Test's re-exec avoid shell
    // quoting. The parent owns the directory, whose name deliberately contains spaces.
    ScopedProcessEnvironment directory_env{child_directory_env, root.string()};
    ScopedProcessEnvironment cache_env{"MIOPEN_CUSTOM_CACHE_DIR", (root / "kernel-cache").string()};
    ScopedProcessEnvironment system_env{"MIOPEN_SYSTEM_DB_PATH",
                                        (root / "missing-system-db").string()};
    ScopedProcessEnvironment architecture{"MIOPEN_DEVICE_ARCH", "gfx942"};
    ScopedProcessEnvironment enable_cache{"MIOPEN_DISABLE_CACHE", "0"};
    ScopedProcessEnvironment enable_user_db{"MIOPEN_DEBUG_DISABLE_USER_DB", "0"};
    ScopedProcessEnvironment log_level{"MIOPEN_LOG_LEVEL", "2"};
    ScopedProcessEnvironment log_buffer{"MIOPEN_LOG_BUFFER_SIZE", "0"};

    const auto previous_style = GTEST_FLAG_GET(death_test_style);
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            miopen::TargetProperties target;
            target.Init(nullptr); // The architecture override avoids requiring a GPU.
            const std::vector<char> binary(128, 'k');
            auto& expected  = ExpectedExitKernelCache();
            expected.target = &target;
            expected.binary = &binary;

            // Register before the first SQLite cache access so destructible cached
            // paths would be torn down before this callback loads the saved payload.
            if(std::atexit(CheckKernelCacheAtExit) != 0)
                std::_Exit(EXIT_FAILURE);
            miopen::SaveBinary(binary, target, 1, "exit-cache", "");
            if(miopen::LoadBinary(target, 1, "exit-cache", "") != binary)
                std::_Exit(EXIT_FAILURE);
            std::exit(EXIT_SUCCESS);
        },
        testing::ExitedWithCode(EXIT_SUCCESS),
        "");
    GTEST_FLAG_SET(death_test_style, previous_style);
#else
    GTEST_SKIP() << "Death tests or the SQLite user kernel cache are disabled in this build";
#endif
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_CachePathLifetimeDeathTest_NONE, testing::Values(0));

// ============================================================================
// Additional tests
// ============================================================================

TEST_P(CPU_DbPaths_NONE, ConcurrentColdCacheInitialization)
{
#if !defined(MIOPEN_CACHE_DIR) || MIOPEN_DISABLE_USERDB
    GTEST_SKIP() << "User kernel cache is disabled in this build";
#else
    miopen::TmpDir temp{"concurrent_cache_paths"};
    const auto custom_path = temp.path / "kernel-cache";
    const auto system_path = temp.path / "system-db";
    fs::create_directories(system_path);
    ScopedEnvironment<std::string> cache_env{MIOPEN_CUSTOM_CACHE_DIR, custom_path.string()};
    ScopedEnvironment<std::string> system_env{MIOPEN_SYSTEM_DB_PATH, system_path.string()};
    ScopedPathWarningLogging logging;

    std::mutex mutex;
    std::condition_variable probe_entered;
    int probes = 0;
    ON_CALL(mock_checker, IsNetworkedFilesystem(_)).WillByDefault([&](const fs::path&) {
        std::unique_lock lock{mutex};
        ++probes;
        probe_entered.notify_all();
        // Hold the first filesystem probe while another cold caller tries to
        // initialize the path. Correct single-flight initialization makes the
        // second caller wait, rather than probe and warn a second time.
        probe_entered.wait_for(lock, std::chrono::seconds{1}, [&] { return probes > 1; });
        return true;
    });

    fs::path user_paths[2];
    fs::path system_paths[2];
    std::barrier start{3};
    const auto get_paths = [&](int i) {
        start.arrive_and_wait();
        user_paths[i]   = miopen::GetCachePath(false);
        system_paths[i] = miopen::GetCachePath(true);
    };
    ScopedStderrCapture capture;
    std::thread first{get_paths, 0};
    std::thread second{get_paths, 1};
    start.arrive_and_wait();
    first.join();
    second.join();
    const auto diagnostic = capture.Finish();

    EXPECT_EQ(user_paths[0], user_paths[1]);
    EXPECT_EQ(user_paths[0].parent_path(), custom_path);
    EXPECT_EQ(system_paths[0], system_paths[1]);
    EXPECT_EQ(system_paths[0], MIOPEN_DISABLE_SYSDB ? fs::path{} : system_path);
    EXPECT_THAT(diagnostic, testing::HasSubstr("MIOPEN_CUSTOM_CACHE_DIR"));
    EXPECT_EQ(std::count(diagnostic.begin(), diagnostic.end(), '\n'), 1)
        << "Concurrent cold access must emit exactly one network-cache warning";
#endif
}

TEST_P(CPU_DbPaths_NONE, ConcurrentColdUserDbInitialization)
{
    if(MIOPEN_DISABLE_USERDB)
        GTEST_SKIP() << "User database is disabled in this build";

    miopen::TmpDir temp{"concurrent_user_db"};
    ScopedEnvironment<bool> enable_user_db{MIOPEN_DEBUG_DISABLE_USER_DB, false};
    ScopedEnvironment<std::string> db_env{MIOPEN_USER_DB_PATH, temp.path.string()};
    ScopedPathWarningLogging logging;

    std::mutex mutex;
    std::condition_variable probe_entered;
    int probes = 0;
    ON_CALL(mock_checker, IsNetworkedFilesystem(_)).WillByDefault([&](const fs::path&) {
        std::unique_lock lock{mutex};
        ++probes;
        probe_entered.notify_all();
        // Keep the first probe in flight long enough for the other cold caller to reach it.
        probe_entered.wait_for(lock, std::chrono::seconds{1}, [&] { return probes > 1; });
        return true;
    });

    fs::path paths[2];
    std::barrier start{2};
    ScopedStderrCapture capture;
    std::thread first{[&] {
        start.arrive_and_wait();
        paths[0] = miopen::GetUserDbPath();
    }};
    start.arrive_and_wait();
    paths[1] = miopen::GetUserDbPath();
    first.join();
    const auto diagnostic = capture.Finish();

    EXPECT_EQ(paths[0], temp.path);
    EXPECT_EQ(paths[1], temp.path);
    EXPECT_THAT(diagnostic, testing::HasSubstr("MIOPEN_USER_DB_PATH"));
    EXPECT_EQ(std::count(diagnostic.begin(), diagnostic.end(), '\n'), 1);
}

TEST_P(CPU_DbPaths_NONE, DisabledUserStorageDoesNotProbeOrWarn)
{
    miopen::TmpDir temp{"disabled_user_storage"};
    const auto cache_path = temp.path / "kernel-cache";
    ScopedEnvironment<bool> disable_user_db{MIOPEN_DEBUG_DISABLE_USER_DB, true};
    ScopedEnvironment<std::string> db_env{MIOPEN_USER_DB_PATH, temp.path.string()};
    ScopedEnvironment<std::string> cache_env{MIOPEN_CUSTOM_CACHE_DIR, cache_path.string()};
    ScopedPathWarningLogging logging;
    EXPECT_CALL(mock_checker, IsNetworkedFilesystem(_)).Times(0);

    ScopedStderrCapture capture;
    EXPECT_TRUE(miopen::GetUserDbPath().empty());
#if MIOPEN_ENABLE_SQLITE_KERN_CACHE
    if(!miopen::IsCacheDisabled())
        EXPECT_TRUE(
            miopen::LoadBinary(miopen::TargetProperties{}, 1, "disabled-user-cache", "").empty());
#endif
    EXPECT_EQ(capture.Finish(), "");
    EXPECT_FALSE(fs::exists(cache_path));
}

TEST_P(CPU_DbPaths_NONE, UserAndSystemCachePaths_AreDifferent)
{
    EXPECT_CALL(mock_checker, IsNetworkedFilesystem(_)).WillRepeatedly(Return(false));

    const auto user_cache = miopen::GetCachePath(false);
    const auto sys_cache  = miopen::GetCachePath(true);

    if(!user_cache.empty() && !sys_cache.empty())
    {
        EXPECT_NE(user_cache, sys_cache) << "User and system cache paths should be different";
    }
}

// ============================================================================
// Tests for GetSystemDbPath()
// ============================================================================

TEST_P(CPU_DbPaths_NONE, SystemDbPath_EnvVarSet)
{
    const std::string custom_path = (fs::temp_directory_path() / "custom/system/db").string();
    ScopedEnvironment<std::string> scoped_env(MIOPEN_SYSTEM_DB_PATH, custom_path);

    EXPECT_EQ(miopen::GetSystemDbPath(), fs::path{custom_path})
        << "MIOPEN_SYSTEM_DB_PATH must take precedence over the built-in default";
}

TEST_P(CPU_DbPaths_NONE, SystemDbPath_NoEnvVar_IsAbsolute)
{
    ScopedEnvironment<std::string> unset_system_db(MIOPEN_SYSTEM_DB_PATH, "");

    const auto system_db_path = miopen::GetSystemDbPath();

    // An empty or relative default is resolved against the current working directory, so the
    // system databases would only be found when the process happens to be started from the
    // directory holding them.
    EXPECT_TRUE(system_db_path.is_absolute())
        << "System DB path '" << system_db_path.string()
        << "' must be absolute so database lookup does not depend on the working directory";
}

#ifdef _WIN32
TEST_P(CPU_DbPaths_NONE, SystemDbPath_NoEnvVar_FollowsMIOpenModule)
{
#if MIOPEN_BUILD_DEV
    GTEST_SKIP() << "Development builds read databases from the build tree, not the install layout";
#else
    ScopedEnvironment<std::string> unset_system_db(MIOPEN_SYSTEM_DB_PATH, "");

    // DATABASE_INSTALL_DIR is share/miopen/db on Windows too, under the prefix whose bin/
    // directory holds MIOpen.dll. Resolve that directory independently and compare.
    HMODULE hmod = nullptr;
    ASSERT_NE(GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                     GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                 reinterpret_cast<LPCWSTR>(miopenCreate),
                                 &hmod),
              0)
        << "Unable to locate the module exporting miopenCreate";

    std::wstring module_path(MAX_PATH, L'\0');
    DWORD len = 0;
    while(true)
    {
        len = GetModuleFileNameW(hmod, module_path.data(), static_cast<DWORD>(module_path.size()));
        ASSERT_NE(len, 0u) << "GetModuleFileNameW failed";
        if(len < module_path.size())
            break;
        module_path.resize(module_path.size() * 2);
    }
    module_path.resize(len);
    const auto expected =
        miopen::weakly_canonical(fs::path{module_path}).parent_path().parent_path() / "share" /
        "miopen" / "db";

    EXPECT_EQ(miopen::GetSystemDbPath(), expected)
        << "System DB path should follow MIOpen.dll so an installed MIOpen finds its databases "
           "no matter which directory the application runs from";
#endif
}
#endif

// ============================================================================
// Tests for IsSystemDbDisabled()
// ============================================================================

TEST_P(CPU_DbPaths_NONE, SystemDbDisabled_UnsetEnvVar)
{
    ScopedEnvironment<bool> unset_sysdb(MIOPEN_DEBUG_DISABLE_SYSTEM_DB);

    // The system databases are on by default, unless the build disables them outright.
    EXPECT_EQ(miopen::IsSystemDbDisabled(), static_cast<bool>(MIOPEN_DISABLE_SYSDB));
}

TEST_P(CPU_DbPaths_NONE, SystemDbDisabled_EnvVarSet)
{
    ScopedEnvironment<bool> disable_sysdb(MIOPEN_DEBUG_DISABLE_SYSTEM_DB, true);

    EXPECT_TRUE(miopen::IsSystemDbDisabled());
}

TEST_P(CPU_DbPaths_NONE, SystemDbDisabled_EnvVarCleared)
{
    ScopedEnvironment<bool> enable_sysdb(MIOPEN_DEBUG_DISABLE_SYSTEM_DB, false);

    EXPECT_EQ(miopen::IsSystemDbDisabled(), static_cast<bool>(MIOPEN_DISABLE_SYSDB));
}

TEST_P(CPU_DbPaths_NONE, SystemDbDisabled_DoesNotAffectSystemDbPath)
{
    const auto sys_db_path_before = miopen::GetSystemDbPath();

    ScopedEnvironment<bool> disable_sysdb(MIOPEN_DEBUG_DISABLE_SYSTEM_DB, true);

    // GetSystemDbPath() is also the home of the AI heuristic models, so it must keep
    // resolving. Only the find-db and perf-db lookups are gated on IsSystemDbDisabled().
    EXPECT_EQ(miopen::GetSystemDbPath(), sys_db_path_before);
}

// ============================================================================
// Tests for IsUserDbDisabled()
// ============================================================================

TEST_P(CPU_DbPaths_NONE, UserDbDisabled_UnsetEnvVar)
{
    ScopedEnvironment<bool> unset_userdb(MIOPEN_DEBUG_DISABLE_USER_DB);

    // The user databases are on by default, unless the build disables them outright.
    EXPECT_EQ(miopen::IsUserDbDisabled(), static_cast<bool>(MIOPEN_DISABLE_USERDB));
}

TEST_P(CPU_DbPaths_NONE, UserDbDisabled_EnvVarSet)
{
    ScopedEnvironment<bool> disable_userdb(MIOPEN_DEBUG_DISABLE_USER_DB, true);

    EXPECT_TRUE(miopen::IsUserDbDisabled());
}

TEST_P(CPU_DbPaths_NONE, UserDbDisabled_EnvVarCleared)
{
    ScopedEnvironment<bool> enable_userdb(MIOPEN_DEBUG_DISABLE_USER_DB, false);

    EXPECT_EQ(miopen::IsUserDbDisabled(), static_cast<bool>(MIOPEN_DISABLE_USERDB));
}

TEST_P(CPU_DbPaths_NONE, UserAndSystemDbSwitches_AreIndependent)
{
    {
        ScopedEnvironment<bool> disable_userdb(MIOPEN_DEBUG_DISABLE_USER_DB, true);
        ScopedEnvironment<bool> enable_sysdb(MIOPEN_DEBUG_DISABLE_SYSTEM_DB, false);

        EXPECT_TRUE(miopen::IsUserDbDisabled());
        EXPECT_EQ(miopen::IsSystemDbDisabled(), static_cast<bool>(MIOPEN_DISABLE_SYSDB));
    }
    {
        ScopedEnvironment<bool> enable_userdb(MIOPEN_DEBUG_DISABLE_USER_DB, false);
        ScopedEnvironment<bool> disable_sysdb(MIOPEN_DEBUG_DISABLE_SYSTEM_DB, true);

        EXPECT_EQ(miopen::IsUserDbDisabled(), static_cast<bool>(MIOPEN_DISABLE_USERDB));
        EXPECT_TRUE(miopen::IsSystemDbDisabled());
    }
}

TEST_P(CPU_DbPaths_NONE, UserDbDisabled_SuppressesWrites)
{
    ScopedEnvironment<bool> disable_userdb(MIOPEN_DEBUG_DISABLE_USER_DB, true);

    // With user-db I/O off, a store must report success without creating the file, and a
    // subsequent lookup must miss -- that is what keeps repeated runs reproducible.
    const auto db_file = fs::temp_directory_path() / "miopen_disable_user_db_test.db.txt";
    fs::remove(db_file);

    miopen::PlainTextDb db{miopen::DbKinds::PerfDb, db_file};
    const miopen::DbRecord record{miopen::DbKinds::PerfDb, std::string{"key"}};

    EXPECT_TRUE(db.StoreRecord(record)) << "StoreRecord should report success when I/O is off";
    EXPECT_FALSE(fs::exists(db_file)) << "No user db file should have been created at " << db_file;
    EXPECT_FALSE(db.FindRecord(std::string{"key"}).has_value())
        << "Lookup should miss when user db I/O is disabled";
}

TEST_P(CPU_DbPaths_NONE, UserDbDisabled_LatchedAtConstruction)
{
    if(static_cast<bool>(MIOPEN_DISABLE_USERDB))
        GTEST_SKIP() << "User db file I/O is disabled at build time";

    // Flipping the switch must never take effect part-way through a live database object: the
    // answer is fixed when the object is constructed, so the constructor and every later operation
    // agree. An instance built while the switch was off keeps writing.
    const auto db_file = fs::temp_directory_path() / "miopen_user_db_latch_test.db.txt";
    fs::remove(db_file);

    miopen::PlainTextDb db{miopen::DbKinds::PerfDb, db_file};
    const miopen::DbRecord record{miopen::DbKinds::PerfDb, std::string{"key"}};

    {
        ScopedEnvironment<bool> disable_userdb(MIOPEN_DEBUG_DISABLE_USER_DB, true);

        EXPECT_TRUE(miopen::IsUserDbDisabled());
        EXPECT_TRUE(db.StoreRecord(record));
        EXPECT_TRUE(fs::exists(db_file))
            << "An already constructed db must keep the file I/O it was built with";
    }

    fs::remove(db_file);
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_DbPaths_NONE, testing::Values(0));
