// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Death tests start a new copy of hipblaslt-test from argv[0]. When a user runs
// hipblaslt-test by name, with its directory on PATH, argv[0] has no directory
// in it, and the death tests must still find the binary.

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
    // Runs only in the copy that smoke_DeathTestsRunWhenStartedByBareName starts.
    TEST(DeathTestRestart, DISABLED_DeathTestChildStarts)
    {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_EXIT(std::exit(0), ::testing::ExitedWithCode(0), "");
    }

    TEST(DeathTestRestart, smoke_DeathTestsRunWhenStartedByBareName)
    {
        std::error_code ec;
        const auto      exe = std::filesystem::read_symlink("/proc/self/exe", ec);
        ASSERT_FALSE(ec) << ec.message();

        // No directory holds a file of this name, so the outcome does not depend
        // on the working directory.
        std::string bareName     = "hipblaslt-test-started-by-bare-name";
        std::string alsoDisabled = "--gtest_also_run_disabled_tests";
        std::string filter       = "--gtest_filter=DeathTestRestart.DISABLED_DeathTestChildStarts";
        char*       argv[]       = {bareName.data(), alsoDisabled.data(), filter.data(), nullptr};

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
        posix_spawn_file_actions_t actions;
        pid_t                      pid     = 0;
        int                        spawned = posix_spawn_file_actions_init(&actions);
        if(spawned == 0)
        {
            spawned = posix_spawn_file_actions_adddup2(&actions, logFd, STDOUT_FILENO);
            if(spawned == 0)
                spawned = posix_spawn_file_actions_adddup2(&actions, logFd, STDERR_FILENO);
            if(spawned == 0)
                spawned = posix_spawn(&pid, exe.c_str(), &actions, nullptr, argv, envp.data());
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
            kill(pid, SIGKILL);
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
