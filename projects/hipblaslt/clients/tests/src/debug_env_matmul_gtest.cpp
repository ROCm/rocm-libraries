// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// HIPBLASLT_CHECK_NUMERICS and HIPBLASLT_LOG_MASK over the smoke matmul cases.
// Each case re-runs this binary on those cases with the variable set, and fails
// when that run fails. It needs a separate process because the logger reads its
// variables once per process. The `pre_checkin` token puts both cases in
// TheRock's standard tier, which gates pull requests. They can't be CTest
// entries of their own: TheRock shards hipBLASLt by CTest entry and by gtest
// shard at once, so a second `standard` entry would drop gtest shards of the
// main one.

#include <gtest/gtest.h>

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <signal.h>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace
{
    constexpr char kSmokeMatmulFilter[] = "*matmul_test.matmul/smoke_*";

    // Each run took under 40 s on an idle gfx90a; the rest is headroom for a loaded runner.
    constexpr int kBaseTimeoutSec = 1200;

    // A slow runner (an emulator) stretches every installed test's CTest timeout
    // by ROCM_TEST_TIMEOUT_MULTIPLIER, a 1 to 4 digit positive integer, and this
    // deadline must stretch with it.
    int timeoutSec()
    {
        const char* mult = std::getenv("ROCM_TEST_TIMEOUT_MULTIPLIER");
        if(mult == nullptr || mult[0] < '1' || mult[0] > '9' || std::strlen(mult) > 4
           || std::strspn(mult, "0123456789") != std::strlen(mult))
            return kBaseTimeoutSec;
        return kBaseTimeoutSec * std::atoi(mult);
    }

    // Sharding and report variables: the child runs every smoke matmul case and
    // must not write its report over the parent's.
    const std::vector<std::string> kGtestVariables = {"GTEST_SHARD_INDEX",
                                                      "GTEST_TOTAL_SHARDS",
                                                      "GTEST_SHARD_STATUS_FILE",
                                                      "GTEST_OUTPUT",
                                                      "GTEST_FILTER",
                                                      "GTEST_LISTENER"};

    bool isAssignmentOf(const char* entry, std::vector<std::string> const& names)
    {
        for(auto const& name : names)
            if(std::strncmp(entry, name.c_str(), name.size()) == 0 && entry[name.size()] == '=')
                return true;
        return false;
    }

    std::string selfExe()
    {
        std::error_code ec;
        auto            path = std::filesystem::read_symlink("/proc/self/exe", ec);
        return ec ? std::string{} : path.string();
    }

    // Runs this binary on the smoke matmul cases. `set` holds "NAME=value" entries,
    // and `unset` names variables the child must not inherit. Returns the exit
    // code, or -1 with `why` filled in.
    int runSmokeMatmul(std::vector<std::string> const& set,
                       std::vector<std::string> const& unset,
                       std::string&                    why)
    {
        std::string exe = selfExe();
        if(exe.empty())
        {
            why = "cannot read /proc/self/exe";
            return -1;
        }

        std::vector<std::string> dropped = kGtestVariables;
        dropped.insert(dropped.end(), unset.begin(), unset.end());
        for(auto const& entry : set)
            dropped.push_back(entry.substr(0, entry.find('=')));

        // Pass lines off: the parent's log already holds the main run.
        std::vector<std::string> owned(set);
        owned.push_back("GTEST_LISTENER=NO_PASS_LINE_IN_LOG");

        std::vector<char*> envp;
        for(char** entry = environ; *entry; ++entry)
            if(!isAssignmentOf(*entry, dropped))
                envp.push_back(*entry);
        for(auto& entry : owned)
            envp.push_back(entry.data());
        envp.push_back(nullptr);

        std::string filterArg = std::string("--gtest_filter=") + kSmokeMatmulFilter;
        char*       argv[]    = {exe.data(), filterArg.data(), nullptr};

        pid_t pid = 0;
        if(posix_spawn(&pid, exe.c_str(), nullptr, nullptr, argv, envp.data()) != 0)
        {
            why = "posix_spawn failed";
            return -1;
        }

        int const  timeout  = timeoutSec();
        auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout);
        int        status   = 0;
        for(;;)
        {
            pid_t const seen = waitpid(pid, &status, WNOHANG);
            if(seen == pid)
                break;
            if(seen < 0 && errno != EINTR)
            {
                why = std::string("waitpid failed: ") + std::strerror(errno);
                return -1;
            }
            if(std::chrono::steady_clock::now() > deadline)
            {
                kill(pid, SIGKILL);
                waitpid(pid, &status, 0);
                why = "still running after " + std::to_string(timeout) + " s";
                return -1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        if(WIFSIGNALED(status))
        {
            why = "killed by signal " + std::to_string(WTERMSIG(status));
            return -1;
        }
        return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }

    // run_coverage_tests.sh runs both modes itself in a coverage build, and the
    // logger there opens no log file.
    bool coverageBuild()
    {
#ifdef CODE_COVERAGE
        return true;
#else
        return false;
#endif
    }

    TEST(DebugEnvMatmul_pre_checkin, CheckNumerics)
    {
        if(coverageBuild())
            GTEST_SKIP() << "run_coverage_tests.sh runs this pass in a coverage build";

        // 2 scans every output and logs only a NaN. The scan controls could
        // narrow the scan to nothing, so the child must not inherit them.
        std::string why;
        int         code = runSmokeMatmul({"HIPBLASLT_CHECK_NUMERICS=2"},
                                          {"HIPBLASLT_CHECK_NUMERICS_SCAN_EVERY",
                                           "HIPBLASLT_CHECK_NUMERICS_SCAN_FROM",
                                           "HIPBLASLT_CHECK_NUMERICS_SCAN_UNTIL",
                                           "HIPBLASLT_CHECK_NUMERICS_STOP_ON_FIRST"},
                                  why);
        EXPECT_EQ(code, 0) << "HIPBLASLT_CHECK_NUMERICS=2 " << kSmokeMatmulFilter << " failed"
                           << (why.empty() ? "" : ": " + why);
    }

    TEST(DebugEnvMatmul_pre_checkin, LogMaskAll)
    {
        if(coverageBuild())
            GTEST_SKIP() << "run_coverage_tests.sh runs this pass in a coverage build";

        std::error_code             ec;
        std::filesystem::path const dir = std::filesystem::temp_directory_path(ec)
                                          / ("hipblaslt-debug-env-" + std::to_string(getpid()));
        ASSERT_FALSE(ec) << ec.message();
        // A log left by an earlier process with this pid would satisfy the check below.
        std::filesystem::remove_all(dir, ec);
        ASSERT_FALSE(ec) << "cannot clear " << dir << ": " << ec.message();
        std::filesystem::create_directories(dir, ec);
        ASSERT_FALSE(ec) << ec.message();
        std::filesystem::path const log = dir / "hipblaslt-log.txt";

        // HIPBLASLT_LOG_LEVEL takes precedence over the mask, so the child must not inherit it.
        std::string why;
        int code = runSmokeMatmul({"HIPBLASLT_LOG_MASK=255", "HIPBLASLT_LOG_FILE=" + log.string()},
                                  {"HIPBLASLT_LOG_LEVEL"},
                                  why);
        EXPECT_EQ(code, 0) << "HIPBLASLT_LOG_MASK=255 " << kSmokeMatmulFilter << " failed"
                           << (why.empty() ? "" : ": " + why);
        auto const logged = std::filesystem::file_size(log, ec);
        EXPECT_TRUE(!ec && logged > 0)
            << "nothing was logged to " << log << (ec ? ": " + ec.message() : "");

        std::filesystem::remove_all(dir, ec);
    }
} // namespace
