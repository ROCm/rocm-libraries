// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>

#include "gtest_supervisor.hpp"

namespace {
bool restarted = false;

bool option(const char* key, const char* value) {
    const char* actual = std::getenv(key);
    return actual && std::strcmp(actual, value) == 0;
}

void gate() {
    // Use stderr for readiness so the driver can stop us before stdout flushes.
    if (option("LOG_BEFORE_GATE", "1")) {
        std::printf("printf before stop\n");
        std::cout << "cout before stop\n";
    }
    std::fprintf(stderr, "GATE %d\n", getpid());
    if (std::getchar() == EOF) std::exit(2);
}

class BetweenTestsGate : public testing::EmptyTestEventListener {
    void OnTestEnd(const testing::TestInfo& test) override {
        if (std::strcmp(test.name(), "Before") != 0) return;
        if (option("GATE_PHASE", "exit-between")) std::exit(23);
        gate();
    }
};

TEST(Work, Before) {
    SUCCEED();
}

TEST(Work, Fail) {
    FAIL() << "intentional test failure";
}

TEST(Work, Gate) {
    if (restarted && std::getenv("RETRY_OUTCOME")) {
        if (option("RETRY_OUTCOME", "crash")) raise(SIGKILL);
        if (option("RETRY_OUTCOME", "fail")) FAIL() << "retry assertion";
        if (option("RETRY_OUTCOME", "skip")) GTEST_SKIP() << "retry skipped";
        return;
    }
    if (option("FAIL_BEFORE_GATE", "1")) {
        std::thread([] {
            ADD_FAILURE() << "first assertion before timeout";
            ADD_FAILURE() << "second assertion before timeout";
        }).join();
    }
    gate();
}

TEST(Work, After) {
    if (option("CHECK_POSITIVE_FILTER", "1")) {
        const auto filter = GTEST_FLAG_GET(filter);
        EXPECT_EQ("Work.*", filter.substr(0, filter.find('-')));
    }
}

TEST(Work, RestartedDeath) {
    // Keep this case in the Work suite so Gate runs before it.
    const auto group = std::to_string(getpgrp());
    ASSERT_EQ(0, setenv("FIXTURE_DEATH_GROUP", group.c_str(), 0));
    EXPECT_EXIT(_exit(getpgrp() == std::atoi(std::getenv("FIXTURE_DEATH_GROUP")) ? 19 : 20),
                testing::ExitedWithCode(19), "");
    unsetenv("FIXTURE_DEATH_GROUP");
}

TEST(Work, Skip) {
    GTEST_SKIP() << "intentional test skip";
}

TEST(Work, Crash) {
    raise(SIGKILL);
}

TEST(Work, ExitZero) {
    std::exit(0);
}

TEST(SupervisorDeathTest, Works) {
    EXPECT_EXIT(_exit(19), testing::ExitedWithCode(19), "");
}

TEST(Work, Relaunch) {
    char executable[] = "/proc/self/exe";
    char filter[] = "--gtest_filter=Nested.CheckParent";
    auto parent = std::to_string(getpid());
    ASSERT_EQ(0, setenv("EXPECTED_PARENT", parent.c_str(), 1));
    char* args[] = {executable, filter, nullptr};
    pid_t pid;
    const int error = posix_spawn(&pid, executable, nullptr, nullptr, args, environ);
    unsetenv("EXPECTED_PARENT");
    ASSERT_EQ(error, 0);
    int status;
    ASSERT_EQ(pid, waitpid(pid, &status, 0));
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(0, WEXITSTATUS(status));
}

TEST(Nested, CheckParent) {
    const char* expected = std::getenv("EXPECTED_PARENT");
    ASSERT_NE(expected, nullptr);
    EXPECT_EQ(std::atoi(expected), getppid());
    EXPECT_TRUE(option("ROCM_GTEST_SUPERVISED", "1"));
}
}  // namespace

extern "C" int __real_kill(pid_t pid, int signal);

extern "C" int __wrap_kill(pid_t pid, int signal) {
    // Deliver SIGTERM at the first timeout kill so it is pending during reaping.
    static bool interrupted = false;
    if (!interrupted && pid < 0 && signal == SIGKILL && option("INTERRUPT_ON_KILL", "1")) {
        interrupted = true;
        raise(SIGTERM);
    }
    return __real_kill(pid, signal);
}

extern "C" ssize_t __real_read(int fd, void* buffer, size_t size);

extern "C" ssize_t __wrap_read(int fd, void* buffer, size_t size) {
    // Force a read boundary immediately before the long filter event's newline.
    static size_t remaining = 8192;
    if (size == 8192 && remaining && option("SPLIT_FILTER_EVENT", "1")) {
        const auto count = __real_read(fd, buffer, std::min(size, remaining));
        if (count > 0) remaining -= count;
        return count;
    }
    return __real_read(fd, buffer, size);
}

int main(int argc, char** argv) {
    rocm::gtest_supervisor::initialize_child(argc, argv);
    rocm::gtest_supervisor::supervise(argc, argv, "FIXTURE_TEST_TIMEOUT", 1);

    if (option("GATE_PHASE", "startup")) gate();
    for (int i = 1; i < argc; ++i) restarted |= std::strncmp(argv[i], "--gtest_flagfile=", 17) == 0;
    testing::InitGoogleTest(&argc, argv);
    if (restarted && option("CHANGE_RESTART_SELECTION", "1")) GTEST_FLAG_SET(filter, "NoMatches.*");
    if (restarted && option("EXIT_BEFORE_RESTART_SELECTION", "1")) GTEST_FLAG_SET(list_tests, true);
    if (option("GATE_PHASE", "between") || option("GATE_PHASE", "exit-between"))
        testing::UnitTest::GetInstance()->listeners().Append(new BetweenTestsGate);
    rocm::gtest_supervisor::add_listener();

    const int status = RUN_ALL_TESTS();
    if (option("GATE_PHASE", "exit")) gate();
    if (option("FAIL_EXIT", "1")) return 23;
    return status;
}
