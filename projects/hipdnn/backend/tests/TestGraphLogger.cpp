// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "ScopedBackendWarningCapture.hpp"
#include "descriptors/GraphDescriptor.hpp"
#include "descriptors/GraphTestUtils.hpp"
#include "descriptors/PointwiseOperationDescriptor.hpp"
#include "logging/GraphLogger.hpp"
#include "logging/Logging.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <system_error>
#include <thread>

using namespace hipdnn_backend;

namespace
{

// Enters a directory for the lifetime of the object and returns to the previous working
// directory afterwards.
class ScopedWorkingDirectory
{
public:
    explicit ScopedWorkingDirectory(const std::filesystem::path& directory)
        : _previous(std::filesystem::current_path())
    {
        std::filesystem::current_path(directory);
    }

    ~ScopedWorkingDirectory()
    {
        std::error_code ec;
        std::filesystem::current_path(_previous, ec);
    }

    ScopedWorkingDirectory(const ScopedWorkingDirectory&) = delete;
    ScopedWorkingDirectory& operator=(const ScopedWorkingDirectory&) = delete;
    ScopedWorkingDirectory(ScopedWorkingDirectory&&) = delete;
    ScopedWorkingDirectory& operator=(ScopedWorkingDirectory&&) = delete;

private:
    std::filesystem::path _previous;
};

} // namespace

class TestGraphLogger : public ::testing::Test
{
protected:
    std::filesystem::path _tempDir;
    std::string _tempDirStr;

    std::unique_ptr<hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter> _logGraphDirGuard;

    void SetUp() override
    {
        _logGraphDirGuard
            = std::make_unique<hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter>(
                "HIPDNN_LOG_GRAPH_DIR");

        hipdnn_backend::logging::loggerShutdown();

        // Create a unique temp directory for each test
        _tempDir
            = std::filesystem::temp_directory_path()
              / ("hipdnn_graph_test_"
                 + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + "_"
                 + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(_tempDir);
        _tempDirStr = _tempDir.string();

        testing::internal::CaptureStderr();
    }

    void TearDown() override
    {
        hipdnn_backend::logging::loggerShutdown();

        testing::internal::GetCapturedStderr();

        _logGraphDirGuard.reset();

        if(std::filesystem::exists(_tempDir))
        {
            std::filesystem::remove_all(_tempDir);
        }
    }

    static std::unique_ptr<GraphDescriptor>
        createAndFinalizeGraph(HipdnnBackendDescriptor* operation)
    {
        auto descriptor = std::make_unique<GraphDescriptor>();
        const std::array<HipdnnBackendDescriptor*, 1> ops = {operation};
        descriptor->setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_OPS,
                                 HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                 1,
                                 static_cast<const void*>(ops.data()));

        auto handle = reinterpret_cast<hipdnnHandle_t>(0x12345678);
        descriptor->setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_HANDLE,
                                 HIPDNN_TYPE_HANDLE,
                                 1,
                                 static_cast<const void*>(&handle));
        descriptor->finalize();
        return descriptor;
    }

    static std::unique_ptr<GraphDescriptor> createAndFinalizeGraph(hipdnnDataType_t computeType
                                                                   = HIPDNN_DATA_FLOAT)
    {
        const auto bundle = test_utilities::createDefaultConvOp(computeType);
        return createAndFinalizeGraph(bundle.convOp.get());
    }

    static std::vector<std::filesystem::path> getJsonFilesInDir(const std::filesystem::path& dir)
    {
        std::vector<std::filesystem::path> jsonFiles;
        if(!std::filesystem::exists(dir))
        {
            return jsonFiles;
        }
        for(const auto& entry : std::filesystem::directory_iterator(dir))
        {
            if(entry.path().extension() == ".json")
            {
                jsonFiles.push_back(entry.path());
            }
        }
        return jsonFiles;
    }
};

TEST_F(TestGraphLogger, GraphNotLoggedWhenDisabled)
{
    hipdnn_data_sdk::utilities::unsetEnv("HIPDNN_LOG_GRAPH_DIR");
    hipdnn_backend::logging::loggerShutdown();

    const auto descriptor = createAndFinalizeGraph();

    const auto jsonFiles = getJsonFilesInDir(_tempDir);
    EXPECT_TRUE(jsonFiles.empty());
}

TEST_F(TestGraphLogger, GraphLoggedWhenEnabled)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", _tempDirStr.c_str());
    hipdnn_backend::logging::loggerShutdown();

    const auto descriptor = createAndFinalizeGraph();

    auto jsonFiles = getJsonFilesInDir(_tempDir);
    ASSERT_EQ(jsonFiles.size(), 1u);

    // Verify the file contains valid JSON with expected graph fields
    std::ifstream file(jsonFiles[0]);
    ASSERT_TRUE(file.is_open());
    auto j = nlohmann::json::parse(file);
    EXPECT_TRUE(j.contains("compute_data_type"));
    EXPECT_TRUE(j.contains("nodes"));
    EXPECT_TRUE(j.contains("tensors"));
    EXPECT_TRUE(j.contains("name"));
    ASSERT_TRUE(j.contains("id"));

    // The dump is named after the graph it holds.
    EXPECT_EQ(jsonFiles[0].filename().string(), "graph_" + j["id"].get<std::string>() + ".json");
}

TEST_F(TestGraphLogger, EquivalentGraphsAreLoggedSeparately)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", _tempDirStr.c_str());
    hipdnn_backend::logging::loggerShutdown();

    // Two independently built graphs are two graph objects with two IDs, so each is dumped.
    const auto descriptor1 = createAndFinalizeGraph();
    const auto descriptor2 = createAndFinalizeGraph();

    const auto jsonFiles = getJsonFilesInDir(_tempDir);
    EXPECT_EQ(jsonFiles.size(), 2u);
}

TEST_F(TestGraphLogger, ReLoggingSameFinalizedGraphIsDeduplicated)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", _tempDirStr.c_str());
    hipdnn_backend::logging::loggerShutdown();

    const auto descriptor = createAndFinalizeGraph();
    const auto serialized = descriptor->getSerializedGraph();
    logging::GraphLogger::logGraph(static_cast<const uint8_t*>(serialized.ptr), serialized.size);

    EXPECT_EQ(getJsonFilesInDir(_tempDir).size(), 1u);
}

TEST_F(TestGraphLogger, GraphWithoutIdIsNotLogged)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", _tempDirStr.c_str());
    hipdnn_backend::logging::loggerShutdown();

    // The guard is the missing id, not the route that produced it: a legacy graph carrying no id
    // reaches the logger the same way a graph serialized before finalizing does.
    const auto builder = hipdnn_test_sdk::utilities::createEmptyValidGraph();
    ASSERT_EQ(hipdnn_flatbuffers_sdk::data_objects::GetGraph(builder.GetBufferPointer())->id(),
              nullptr);
    logging::GraphLogger::logGraph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(getJsonFilesInDir(_tempDir).empty());
}

TEST_F(TestGraphLogger, MalformedGraphIsNotLogged)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", _tempDirStr.c_str());
    hipdnn_backend::logging::loggerShutdown();

    const std::array<uint8_t, 8> garbage{};
    logging::GraphLogger::logGraph(garbage.data(), garbage.size());

    EXPECT_TRUE(getJsonFilesInDir(_tempDir).empty());
}

// Port of the exploratory test Issue_C4_04_graph_log_dump_failure_fails_finalize. A graph name
// that is not valid UTF-8 neither fails finalize nor leaves an unreadable dump: the dump is
// valid JSON with the invalid bytes replaced by U+FFFD.
TEST_F(TestGraphLogger, NonUtf8GraphNameStillBuilds)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", _tempDirStr.c_str());
    hipdnn_backend::logging::loggerShutdown();

    const auto bundle = test_utilities::createDefaultConvOp(HIPDNN_DATA_FLOAT);

    GraphDescriptor descriptor;
    const std::array<HipdnnBackendDescriptor*, 1> ops = {bundle.convOp.get()};
    descriptor.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_OPS,
                            HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                            1,
                            static_cast<const void*>(ops.data()));

    auto handle = reinterpret_cast<hipdnnHandle_t>(0x12345678);
    descriptor.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_HANDLE,
                            HIPDNN_TYPE_HANDLE,
                            1,
                            static_cast<const void*>(&handle));

    const std::string name = "bad\xff\xfe"
                             "name";
    descriptor.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_NAME_EXT,
                            HIPDNN_TYPE_CHAR,
                            static_cast<int64_t>(name.size()),
                            name.c_str());

    ASSERT_NO_THROW(descriptor.finalize());

    auto jsonFiles = getJsonFilesInDir(_tempDir);
    ASSERT_EQ(jsonFiles.size(), 1u);

    std::ifstream file(jsonFiles[0]);
    ASSERT_TRUE(file.is_open());
    nlohmann::json j;
    ASSERT_NO_THROW(j = nlohmann::json::parse(file));
    ASSERT_TRUE(j.contains("name"));
    EXPECT_NE(j["name"].get<std::string>().find("\xEF\xBF\xBD"), std::string::npos)
        << "Expected U+FFFD in the dumped name";
}

TEST_F(TestGraphLogger, FinalizeSucceedsWithoutLoggingNonFinitePointwiseValue)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", _tempDirStr.c_str());
    hipdnn_backend::logging::loggerShutdown();

    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const test_utilities::ScopedBackendWarningCapture capture;

    const auto input = test_utilities::createFinalizedTensor(1);
    const auto output = test_utilities::createFinalizedTensor(2);
    auto* const inputPtr = input.get();
    auto* const outputPtr = output.get();
    const auto pointwise = test_utilities::createDescriptor<PointwiseOperationDescriptor>();
    const auto op = pointwise->asDescriptor<PointwiseOperationDescriptor>();
    const auto mode = HIPDNN_POINTWISE_RELU_FWD;
    const auto computeType = HIPDNN_DATA_FLOAT;
    const auto upperClip = std::numeric_limits<float>::infinity();
    op->setAttribute(HIPDNN_ATTR_OPERATION_POINTWISE_IN_0_EXT,
                     HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                     1,
                     static_cast<const void*>(&inputPtr));
    op->setAttribute(HIPDNN_ATTR_OPERATION_POINTWISE_OUT_0_EXT,
                     HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                     1,
                     static_cast<const void*>(&outputPtr));
    op->setAttribute(HIPDNN_ATTR_POINTWISE_MODE, HIPDNN_TYPE_POINTWISE_MODE, 1, &mode);
    op->setAttribute(HIPDNN_ATTR_POINTWISE_MATH_PREC, HIPDNN_TYPE_DATA_TYPE, 1, &computeType);
    op->setAttribute(HIPDNN_ATTR_POINTWISE_RELU_UPPER_CLIP, HIPDNN_TYPE_FLOAT, 1, &upperClip);
    op->finalize();

    const auto descriptor = createAndFinalizeGraph(pointwise.get());

    EXPECT_TRUE(descriptor->isFinalized());
    EXPECT_TRUE(getJsonFilesInDir(_tempDir).empty());
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "non-finite JSON number at $.nodes[0]"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "relu_upper_clip"))
        << recorder.getRecordedLogsAsString();
}

// A graph dump that throws is reported as a warning and does not fail finalize. A relative
// HIPDNN_LOG_GRAPH_DIR is resolved against the working directory, and
// std::filesystem::current_path() throws once that directory has been removed.
TEST_F(TestGraphLogger, FinalizeSucceedsWhenGraphLoggingThrows)
{
    // A process cannot remove its own working directory on Windows.
    SKIP_IF_WINDOWS();

    const auto removedDirectory = _tempDir / "removed_working_directory";
    std::filesystem::create_directories(removedDirectory);

    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", "graphs");
    hipdnn_backend::logging::loggerShutdown();

    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const test_utilities::ScopedBackendWarningCapture capture;

    const ScopedWorkingDirectory workingDirectory(removedDirectory);
    std::filesystem::remove(removedDirectory);

    std::error_code ec;
    static_cast<void>(std::filesystem::current_path(ec));
    ASSERT_TRUE(ec) << "The removed working directory still resolves; the dump would not throw";

    EXPECT_NO_THROW(static_cast<void>(createAndFinalizeGraph()));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "Failed to log graph"))
        << recorder.getRecordedLogsAsString();
}

TEST_F(TestGraphLogger, DifferentGraphsLoggedSeparately)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", _tempDirStr.c_str());
    hipdnn_backend::logging::loggerShutdown();

    // Create first graph with FLOAT compute type
    const auto descriptor1 = createAndFinalizeGraph(HIPDNN_DATA_FLOAT);

    // Create a second graph with HALF compute type (produces different serialized content)
    const auto descriptor2 = createAndFinalizeGraph(HIPDNN_DATA_HALF);

    const auto jsonFiles = getJsonFilesInDir(_tempDir);
    EXPECT_EQ(jsonFiles.size(), 2u);
}

TEST_F(TestGraphLogger, OutputDirectoryUsesEnvVar)
{
    // Create a subdirectory and point HIPDNN_LOG_GRAPH_DIR there
    const auto subDir = _tempDir / "graphs";
    const std::string subDirStr = subDir.string();
    std::filesystem::create_directories(subDir);
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", subDirStr.c_str());
    hipdnn_backend::logging::loggerShutdown();

    const auto descriptor = createAndFinalizeGraph();

    // JSON should be in the specified directory
    const auto jsonFiles = getJsonFilesInDir(subDir);
    EXPECT_EQ(jsonFiles.size(), 1u);

    // And NOT in the temp dir root
    const auto rootJsonFiles = getJsonFilesInDir(_tempDir);
    EXPECT_TRUE(rootJsonFiles.empty());
}

TEST_F(TestGraphLogger, OutputDirectoryCreatedIfMissing)
{
    const auto newDir = _tempDir / "new_subdir" / "graphs";
    const std::string newDirStr = newDir.string();

    ASSERT_FALSE(std::filesystem::exists(newDir));

    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", newDirStr.c_str());
    hipdnn_backend::logging::loggerShutdown();

    const auto descriptor = createAndFinalizeGraph();

    EXPECT_TRUE(std::filesystem::exists(newDir));
    const auto jsonFiles = getJsonFilesInDir(newDir);
    EXPECT_EQ(jsonFiles.size(), 1u);
}

TEST_F(TestGraphLogger, RelativePathResolvedFromCurrentDirectory)
{
    // Use a relative path under the temp dir to avoid polluting the working directory
    const auto relativeSubdir
        = std::string("hipdnn_rel_test_")
          + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());

    // Change the working directory to _tempDir so the relative path resolves inside it
    const auto originalCwd = std::filesystem::current_path();
    std::filesystem::current_path(_tempDir);

    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", relativeSubdir.c_str());
    hipdnn_backend::logging::loggerShutdown();

    const auto descriptor = createAndFinalizeGraph();

    // Restore the original working directory before assertions
    std::filesystem::current_path(originalCwd);

    const auto expectedDir = _tempDir / relativeSubdir;
    EXPECT_TRUE(std::filesystem::exists(expectedDir));
    const auto jsonFiles = getJsonFilesInDir(expectedDir);
    EXPECT_EQ(jsonFiles.size(), 1u);
}

TEST_F(TestGraphLogger, CacheResetOnShutdown)
{
    // Enable graph logging
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_GRAPH_DIR", _tempDirStr.c_str());
    hipdnn_backend::logging::loggerShutdown();

    EXPECT_TRUE(logging::GraphLogger::isEnabled());

    // Shutdown resets the cache
    hipdnn_backend::logging::loggerShutdown();

    // Now unset the env var
    hipdnn_data_sdk::utilities::unsetEnv("HIPDNN_LOG_GRAPH_DIR");

    // After shutdown + env var change, isEnabled should return false
    EXPECT_FALSE(logging::GraphLogger::isEnabled());
}
