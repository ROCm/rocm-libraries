// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "gtest_supervisor.hpp"

namespace {
void gate() {
    // The driver either releases this synchronization point or stops the
    // process with SIGSTOP. The fixture has no timeout or hang policy.
    std::printf("GATE %d\n", getpid());
    std::fflush(stdout);
    if (std::getchar() == EOF) std::exit(2);
}

bool option(const char* key, const char* value) {
    const char* actual = std::getenv(key);
    return actual && std::strcmp(actual, value) == 0;
}

class BetweenTestsGate : public testing::EmptyTestEventListener {
    void OnTestEnd(const testing::TestInfo& test) override {
        if (std::strcmp(test.name(), "Before") == 0) gate();
    }
};

TEST(Work, Before) {
    SUCCEED();
}

TEST(Work, Gate) {
    gate();
}

TEST(Work, After) {
    if (option("CHECK_POSITIVE_FILTER", "1")) {
        const auto filter = GTEST_FLAG_GET(filter);
        EXPECT_EQ("Work.*", filter.substr(0, filter.find('-')));
    }
}

TEST(Work, Fail) {
    FAIL() << "intentional test failure";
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

int main(int argc, char** argv) {
    rocm::gtest_supervisor::initialize_child(argc, argv);
    rocm::gtest_supervisor::supervise(argc, argv, "FIXTURE_TEST_TIMEOUT", 5);

    if (option("GATE_PHASE", "startup")) gate();
    bool restarted = false;
    for (int i = 1; i < argc; ++i) restarted |= std::strncmp(argv[i], "--gtest_flagfile=", 17) == 0;
    testing::InitGoogleTest(&argc, argv);
    if (restarted && option("CHANGE_RESTART_SELECTION", "1")) GTEST_FLAG_SET(filter, "NoMatches.*");
    if (option("GATE_PHASE", "between"))
        testing::UnitTest::GetInstance()->listeners().Append(new BetweenTestsGate);
    rocm::gtest_supervisor::add_listener();

    const int status = RUN_ALL_TESTS();
    if (option("GATE_PHASE", "exit")) gate();
    if (option("FAIL_EXIT", "1")) return 23;
    return status;
}
