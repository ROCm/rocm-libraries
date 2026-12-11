// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "hipdnn_backend.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <random>
#include <string>

/// @file IntegrationCacheMaintenanceApi.cpp
/// @brief The unified cache maintenance calls through the public C API (RFC 0026 §11.2), on
/// directories this test owns. What each call copies is covered by the backend unit tests.
namespace
{

class IntegrationCacheMaintenanceApi : public ::testing::Test
{
protected:
    void SetUp() override
    {
        std::random_device device;
        _root = std::filesystem::temp_directory_path()
                / ("hipdnn_IntegrationCacheMaintenanceApi_" + std::to_string(device())
                   + std::to_string(device()));
        std::filesystem::create_directories(_root / "source");
    }

    void TearDown() override
    {
        std::error_code ignored;
        std::filesystem::remove_all(_root, ignored);
    }

    std::string path(const char* name) const
    {
        return (_root / name).u8string();
    }

    static std::string lastError()
    {
        std::array<char, 1024> message{};
        hipdnnGetLastErrorString(message.data(), message.size());
        return message.data();
    }

    /// A report as a caller fills it in: structSize set before the call.
    static hipdnnCacheReport_ext_t newReport()
    {
        hipdnnCacheReport_ext_t report{};
        report.structSize = sizeof(hipdnnCacheReport_ext_t);
        return report;
    }

private:
    std::filesystem::path _root;
};

TEST_F(IntegrationCacheMaintenanceApi, ExportAndImportRoundTripThroughAPackage)
{
    auto report = newReport();
    const auto package = path("cache.hdnp");
    ASSERT_EQ(hipdnnBackendCacheExport_ext(
                  path("source").c_str(), package.c_str(), "plugins/test/code", &report),
              HIPDNN_STATUS_SUCCESS)
        << lastError();
    EXPECT_EQ(report.added, 0U);
    EXPECT_TRUE(std::filesystem::is_regular_file(package));

    report.added = 99;
    ASSERT_EQ(hipdnnBackendCacheImport_ext(package.c_str(), path("imported").c_str(), &report),
              HIPDNN_STATUS_SUCCESS)
        << lastError();
    EXPECT_EQ(report.added, 0U);
    EXPECT_TRUE(std::filesystem::is_directory(path("imported")));
}

TEST_F(IntegrationCacheMaintenanceApi, ADamagedPackageIsRefusedAndExplained)
{
    const auto package = path("not-a-package.hdnp");
    std::ofstream(package) << "not a package";
    EXPECT_EQ(hipdnnBackendCacheImport_ext(package.c_str(), path("imported").c_str(), nullptr),
              HIPDNN_STATUS_BAD_PARAM);
    EXPECT_NE(lastError().find("package"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(path("imported"))) << "a refused import created it";
}

TEST_F(IntegrationCacheMaintenanceApi, PublishAndMergeBetweenDirectories)
{
    auto report = newReport();
    EXPECT_EQ(hipdnnBackendCachePublish_ext(path("source").c_str(),
                                            path("published").c_str(),
                                            "plugins/test/code;selection",
                                            0,
                                            &report),
              HIPDNN_STATUS_SUCCESS)
        << lastError();
    EXPECT_TRUE(std::filesystem::is_directory(path("published")));

    const auto source = path("source");
    const std::array<const char*, 1> sources{source.c_str()};
    EXPECT_EQ(hipdnnBackendCacheMerge_ext(
                  sources.size(), sources.data(), path("merged").c_str(), "selection", &report),
              HIPDNN_STATUS_SUCCESS)
        << lastError();
}

TEST_F(IntegrationCacheMaintenanceApi, PruneOfAStoreReportsWhatItRemoved)
{
    auto report = newReport();
    report.removedEntries = 99;
    EXPECT_EQ(hipdnnBackendCachePrune_ext(path("source").c_str(), 1024, 10, &report),
              HIPDNN_STATUS_SUCCESS)
        << lastError();
    EXPECT_EQ(report.removedEntries, 0U);
}

TEST_F(IntegrationCacheMaintenanceApi, BadArgumentsAreRefused)
{
    EXPECT_EQ(hipdnnBackendCacheExport_ext(nullptr, nullptr, nullptr, nullptr),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
    EXPECT_EQ(hipdnnBackendCacheImport_ext(nullptr, nullptr, nullptr),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
    EXPECT_EQ(hipdnnBackendCacheMerge_ext(1, nullptr, path("merged").c_str(), "selection", nullptr),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
    EXPECT_EQ(hipdnnBackendCacheMerge_ext(0, nullptr, path("merged").c_str(), "selection", nullptr),
              HIPDNN_STATUS_BAD_PARAM);
    EXPECT_EQ(hipdnnBackendCachePublish_ext(
                  "memcached://cache.example/", path("published").c_str(), "selection", 0, nullptr),
              HIPDNN_STATUS_BAD_PARAM);
    EXPECT_NE(lastError().find("memcached"), std::string::npos);
}

TEST_F(IntegrationCacheMaintenanceApi, AReportTooSmallIsRefusedBeforeTheCallDoesAnything)
{
    const auto source = path("source");
    const std::array<const char*, 1> sources{source.c_str()};
    const auto package = path("cache.hdnp");
    for(const size_t structSize : {size_t{0}, sizeof(hipdnnCacheReport_ext_t) - 1})
    {
        auto report = newReport();
        report.structSize = structSize;
        report.removedEntries = 99;

        EXPECT_EQ(hipdnnBackendCachePublish_ext(
                      source.c_str(), path("published").c_str(), "selection", 0, &report),
                  HIPDNN_STATUS_BAD_PARAM);
        EXPECT_NE(lastError().find("structSize"), std::string::npos) << lastError();
        EXPECT_EQ(hipdnnBackendCacheMerge_ext(
                      sources.size(), sources.data(), path("merged").c_str(), "selection", &report),
                  HIPDNN_STATUS_BAD_PARAM);
        EXPECT_EQ(hipdnnBackendCachePrewarm_ext(source.c_str(), "selection", &report),
                  HIPDNN_STATUS_BAD_PARAM);
        EXPECT_EQ(hipdnnBackendCacheExport_ext(
                      source.c_str(), package.c_str(), "plugins/test/code", &report),
                  HIPDNN_STATUS_BAD_PARAM);
        EXPECT_EQ(hipdnnBackendCacheImport_ext(package.c_str(), path("imported").c_str(), &report),
                  HIPDNN_STATUS_BAD_PARAM);
        EXPECT_NE(lastError().find("structSize"), std::string::npos) << lastError();
        EXPECT_EQ(hipdnnBackendCachePrune_ext(source.c_str(), 1024, 10, &report),
                  HIPDNN_STATUS_BAD_PARAM);

        EXPECT_EQ(report.structSize, structSize) << "the call wrote structSize";
        EXPECT_EQ(report.removedEntries, 99U) << "a refused call wrote the report";
        EXPECT_FALSE(std::filesystem::exists(path("published"))) << "a refused publish ran";
        EXPECT_FALSE(std::filesystem::exists(path("merged"))) << "a refused merge ran";
        EXPECT_FALSE(std::filesystem::exists(package)) << "a refused export ran";
    }
}

TEST_F(IntegrationCacheMaintenanceApi, AFullSizeReportIsFilledAndItsSizeIsLeftAlone)
{
    auto report = newReport();
    report.added = 99;
    report.skipped = 99;
    report.conflicts = 99;
    report.failed = 99;
    report.removedEntries = 99;
    report.removedBytes = 99;
    ASSERT_EQ(hipdnnBackendCachePrune_ext(path("source").c_str(), 1024, 10, &report),
              HIPDNN_STATUS_SUCCESS)
        << lastError();
    EXPECT_EQ(report.structSize, sizeof(hipdnnCacheReport_ext_t));
    EXPECT_EQ(report.added, 0U);
    EXPECT_EQ(report.skipped, 0U);
    EXPECT_EQ(report.conflicts, 0U);
    EXPECT_EQ(report.failed, 0U);
    EXPECT_EQ(report.removedEntries, 0U);
    EXPECT_EQ(report.removedBytes, 0U);
}

TEST_F(IntegrationCacheMaintenanceApi, FieldsANewerCallerAppendedAreNotWritten)
{
    // A caller built against a later header, whose report ends in a field this backend does not
    // know.
    struct NewerReport
    {
        hipdnnCacheReport_ext_t known;
        uint64_t appended;
    };
    NewerReport newer{};
    newer.known.structSize = sizeof(NewerReport);
    newer.known.removedEntries = 99;
    newer.appended = 42;
    ASSERT_EQ(hipdnnBackendCachePrune_ext(path("source").c_str(), 1024, 10, &newer.known),
              HIPDNN_STATUS_SUCCESS)
        << lastError();
    EXPECT_EQ(newer.known.structSize, sizeof(NewerReport));
    EXPECT_EQ(newer.known.removedEntries, 0U);
    EXPECT_EQ(newer.appended, 42U);
}

} // namespace
