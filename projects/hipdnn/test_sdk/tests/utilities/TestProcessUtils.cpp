// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/ProcessUtils.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

namespace
{

constexpr const char* PROBE = "HIPDNN_PROCESS_UTILS_SHARD_PROBE";
constexpr const char* CHILD = "HIPDNN_PROCESS_UTILS_CHILD";
constexpr const char* MARKER = "HIPDNN_PROCESS_UTILS_MARKER";

TEST(TestProcessUtilsShardProbe, First)
{
    if(std::getenv(PROBE) == nullptr)
    {
        GTEST_SKIP();
    }
}

TEST(TestProcessUtilsShardProbe, RunsChild)
{
    if(std::getenv(PROBE) == nullptr)
    {
        GTEST_SKIP();
    }

    const auto marker = hipdnn_data_sdk::utilities::getEnv(MARKER);
    const auto child = hipdnn_data_sdk::utilities::getEnv(CHILD);
    if(!child.empty())
    {
        EXPECT_EQ(std::getenv("GTEST_TOTAL_SHARDS"), nullptr);
        EXPECT_EQ(std::getenv("GTEST_SHARD_INDEX"), nullptr);
        EXPECT_EQ(std::getenv("GTEST_SHARD_STATUS_FILE"), nullptr);
        EXPECT_EQ(hipdnn_data_sdk::utilities::getEnv(PROBE), "preserved");
        ASSERT_FALSE(marker.empty());
        std::ofstream output(marker, std::ios::app);
        ASSERT_TRUE(output.is_open());
        output << child << '\n';
        output.close();
        ASSERT_TRUE(output.good());
        if(child == "fail")
        {
            ADD_FAILURE() << "Expected child failure";
        }
        return;
    }

    ASSERT_EQ(hipdnn_data_sdk::utilities::getEnv("GTEST_TOTAL_SHARDS"), "2");
    ASSERT_EQ(hipdnn_data_sdk::utilities::getEnv("GTEST_SHARD_INDEX"), "1");
    const auto statusFile = hipdnn_data_sdk::utilities::getEnv("GTEST_SHARD_STATUS_FILE");
    ASSERT_FALSE(statusFile.empty());
    {
        std::ofstream status(statusFile);
        ASSERT_TRUE(status.is_open());
        status << "parent status";
    }

    {
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter mode(CHILD, "pass");
        EXPECT_EQ(hipdnn_test_sdk::utilities::runCurrentTestInChild(), 0);
    }
    {
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter mode(CHILD, "fail");
        EXPECT_EQ(hipdnn_test_sdk::utilities::runCurrentTestInChild(), 1);
    }

    std::ifstream markerFile(marker);
    const std::string markerContents((std::istreambuf_iterator<char>(markerFile)),
                                     std::istreambuf_iterator<char>());
    EXPECT_EQ(markerContents, "pass\nfail\n");
    std::ifstream status(statusFile);
    const std::string statusContents((std::istreambuf_iterator<char>(status)),
                                     std::istreambuf_iterator<char>());
    EXPECT_EQ(statusContents, "parent status");
    EXPECT_EQ(hipdnn_data_sdk::utilities::getEnv("GTEST_TOTAL_SHARDS"), "2");
    EXPECT_EQ(hipdnn_data_sdk::utilities::getEnv("GTEST_SHARD_INDEX"), "1");
    EXPECT_EQ(hipdnn_data_sdk::utilities::getEnv("GTEST_SHARD_STATUS_FILE"), statusFile);
}

TEST(TestProcessUtils, RunsChildTestsUnderSharding)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("process_utils");
    const auto marker = (scratch.path() / "marker").string();
    const auto status = (scratch.path() / "status").string();
#ifdef _WIN32
    const std::string command = "\"set \"GTEST_TOTAL_SHARDS=2\" && set \"GTEST_SHARD_INDEX=1\" && "
                                "set \"GTEST_SHARD_STATUS_FILE="
                                + status + "\" && set \"" + PROBE + "=preserved\" && set \""
                                + MARKER + "=" + marker + "\" && \""
                                + hipdnn_test_sdk::utilities::currentExecutablePath().string()
                                + "\" --gtest_filter=TestProcessUtilsShardProbe.*\"";
#else
    const std::string command = "GTEST_TOTAL_SHARDS=2 GTEST_SHARD_INDEX=1 GTEST_SHARD_STATUS_FILE='"
                                + status + "' " + PROBE + "=preserved " + MARKER + "='" + marker
                                + "' \""
                                + hipdnn_test_sdk::utilities::currentExecutablePath().string()
                                + "\" --gtest_filter=TestProcessUtilsShardProbe.*";
#endif
    ASSERT_EQ(std::system(command.c_str()), 0);
}

}
