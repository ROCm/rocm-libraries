// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Death tests start a new copy of hipblaslt-test from argv[0]. When a user runs
// hipblaslt-test by name, with its directory on PATH, argv[0] has no directory
// in it, and the death tests must still find the binary.

#include "hipblaslt_data.hpp"

#include <gtest/gtest.h>

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace
{
    // Runs only in the copy that smoke_DeathTestsRunWhenStartedByBareName starts,
    // which gets a --data path with "/./" in it. The death test's process exits 1
    // if it fell back to the default data file instead.
    TEST(DeathTestRestart, DISABLED_DeathTestChildStarts)
    {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_EXIT(std::exit(HipBlasLt_TestData::get_filename().find("/./") == std::string::npos),
                    ::testing::ExitedWithCode(0),
                    "");
    }

    TEST(DeathTestRestart, smoke_DeathTestsRunWhenStartedByBareName)
    {
        std::error_code ec;
        const auto      exe = std::filesystem::read_symlink("/proc/self/exe", ec);
        ASSERT_FALSE(ec) << ec.message();

        // The copy registers every data-driven test before it applies the
        // filter, so it needs the data file this process reads. It gets that
        // file under a second spelling, so its death test can tell the --data
        // option apart from the default file.
        if(HipBlasLt_TestData::get_filename() == "/dev/stdin")
            GTEST_SKIP() << "the test data came from standard input, which can't be read again";
        const auto data = std::filesystem::absolute(HipBlasLt_TestData::get_filename(), ec);
        ASSERT_FALSE(ec) << ec.message();
        std::string dataFile = (data.parent_path() / "." / data.filename()).string();

        // No directory holds a file of this name, so the outcome does not depend
        // on the working directory.
        std::string bareName     = "hipblaslt-test-started-by-bare-name";
        std::string dataOption   = "--data";
        std::string alsoDisabled = "--gtest_also_run_disabled_tests";
        std::string filter       = "--gtest_filter=DeathTestRestart.DISABLED_DeathTestChildStarts";
        char*       argv[]       = {bareName.data(),
                                    dataOption.data(),
                                    dataFile.data(),
                                    alsoDisabled.data(),
                                    filter.data(),
                                    nullptr};

        // The GTEST_ variables include CI's sharding, which could assign the
        // child's one test to another shard.
        std::vector<char*> envp;
        for(char** entry = environ; *entry != nullptr; ++entry)
            if(std::strncmp(*entry, "GTEST_", 6) != 0)
                envp.push_back(*entry);
        envp.push_back(nullptr);

        std::string log
            = (std::filesystem::temp_directory_path() / "hipblaslt-death-test-restart-XXXXXX")
                  .string();
        const int logFd = mkostemp(log.data(), O_CLOEXEC);
        ASSERT_GE(logFd, 0) << std::strerror(errno);

        // posix_spawn, not fork, because forking after HIP initialization is unsafe.
        // The copy gets its own process group, so a timeout can also stop the
        // process its death test starts.
        posix_spawn_file_actions_t actions;
        posix_spawnattr_t          attr;
        pid_t                      pid     = 0;
        int                        spawned = posix_spawn_file_actions_init(&actions);
        if(spawned == 0)
        {
            spawned = posix_spawnattr_init(&attr);
            if(spawned == 0)
            {
                spawned = posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
                if(spawned == 0)
                    spawned = posix_spawnattr_setpgroup(&attr, 0);
                if(spawned == 0)
                    spawned = posix_spawn_file_actions_adddup2(&actions, logFd, STDOUT_FILENO);
                if(spawned == 0)
                    spawned = posix_spawn_file_actions_adddup2(&actions, logFd, STDERR_FILENO);
                if(spawned == 0)
                    spawned = posix_spawn(&pid, exe.c_str(), &actions, &attr, argv, envp.data());
                posix_spawnattr_destroy(&attr);
            }
            posix_spawn_file_actions_destroy(&actions);
        }
        close(logFd);
        if(spawned != 0)
            std::filesystem::remove(log, ec);
        ASSERT_EQ(spawned, 0) << std::strerror(spawned);

        int        status   = 0;
        pid_t      waited   = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(5);
        while((waited = waitpid(pid, &status, WNOHANG)) == 0
              && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if(waited == 0)
        {
            kill(-pid, SIGKILL);
            waitpid(pid, &status, 0);
        }

        std::stringstream output;
        output << std::ifstream(log).rdbuf();
        std::filesystem::remove(log, ec);

        ASSERT_EQ(waited, pid) << "the child did not finish in 5 minutes:\n" << output.str();
        EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << output.str();
        EXPECT_NE(output.str().find("[       OK ] DeathTestRestart.DISABLED_DeathTestChildStarts"),
                  std::string::npos)
            << output.str();
    }
} // namespace
