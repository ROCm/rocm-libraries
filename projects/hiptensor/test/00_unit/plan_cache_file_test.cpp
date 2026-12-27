/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

// The plan cache file format: hiptensorHandleWritePlanCacheToFile writes a header with the format
// version, the platform, and the device, and hiptensorHandleReadPlanCacheFromFile refuses files
// without the header, of another format version, platform or device, and damaged files, leaving
// the plan cache unchanged. No kernel is launched.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hiptensor/hiptensor.h>

#include "plan_cache_file.hpp"
#include "util.hpp"

namespace
{
    using Lines = std::vector<std::pair<uint64_t, uint64_t>>;

    // A file in the test temp directory, unique to this process and test, removed on
    // destruction. ctest registers this binary once per test category, so several copies can
    // run at the same time and must not share files.
    struct TempFile
    {
        std::string mPath;

        explicit TempFile(char const* tag)
        {
            std::ostringstream name;
            name << ::testing::TempDir() << "hiptensor_"
                 << ::testing::UnitTest::GetInstance()->current_test_info()->name() << "_" << tag
                 << "_" << std::hex << std::random_device{}() << std::random_device{}() << ".bin";
            mPath = name.str();
        }
        ~TempFile()
        {
            std::remove(mPath.c_str());
        }
        TempFile(TempFile const&)            = delete;
        TempFile& operator=(TempFile const&) = delete;

        char const* c_str() const
        {
            return mPath.c_str();
        }
    };

    class PlanCacheFileFormatTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            // Without a plan cache, the read and write functions succeed without doing anything.
            if(hiptensor::checkEnvironmentVariableEnabled("HIPTENSOR_DISABLE_PLAN_CACHE"))
            {
                GTEST_SKIP() << "plan cache disabled by HIPTENSOR_DISABLE_PLAN_CACHE";
            }
            ASSERT_EQ(hiptensorCreate(&mHandle), HIPTENSOR_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            if(mHandle != nullptr)
            {
                hiptensorDestroy(mHandle);
            }
        }

        // The contents of the file the handle writes for its plan cache.
        // Call it through ASSERT_NO_FATAL_FAILURE.
        void writtenFile(hiptensor_test::PlanCacheFile* contents)
        {
            TempFile file("written");
            ASSERT_EQ(hiptensorHandleWritePlanCacheToFile(mHandle, file.c_str()),
                      HIPTENSOR_STATUS_SUCCESS);
            ASSERT_TRUE(hiptensor_test::readPlanCacheFile(file.mPath, *contents))
                << "the written file is not a plan cache file with a header";
        }

        // Loads a plan cache file of this handle's platform and device with `lines` into the
        // plan cache. Call it through ASSERT_NO_FATAL_FAILURE.
        void load(Lines const& lines)
        {
            hiptensor_test::PlanCacheFile contents;
            ASSERT_NO_FATAL_FAILURE(writtenFile(&contents));
            contents.maxCachelines = 8u;
            contents.lines         = lines;

            TempFile file("load");
            ASSERT_TRUE(hiptensor_test::writePlanCacheFile(file.mPath, contents));
            uint32_t numLines = 0;
            ASSERT_EQ(hiptensorHandleReadPlanCacheFromFile(mHandle, file.c_str(), &numLines),
                      HIPTENSOR_STATUS_SUCCESS);
            ASSERT_EQ(numLines, lines.size());
        }

        // Reads `contents` and expects `status`, with the plan cache keeping `loaded`.
        void expectRefused(hiptensor_test::PlanCacheFile const& contents,
                           hiptensorStatus_t                    status,
                           Lines const&                         loaded)
        {
            TempFile file("refused");
            ASSERT_TRUE(hiptensor_test::writePlanCacheFile(file.mPath, contents));
            uint32_t numLines = 12345u;
            EXPECT_EQ(hiptensorHandleReadPlanCacheFromFile(mHandle, file.c_str(), &numLines),
                      status);
            EXPECT_EQ(numLines, 12345u);

            hiptensor_test::PlanCacheFile after;
            ASSERT_NO_FATAL_FAILURE(writtenFile(&after));
            EXPECT_EQ(after.lines, loaded);
            EXPECT_EQ(after.maxCachelines, 8u);
        }

        hiptensorHandle_t mHandle = nullptr;
    };
} // namespace

// The file starts with the magic and the format version, and records the platform and the
// device.
TEST_F(PlanCacheFileFormatTest, WrittenFileHasHeader)
{
    hiptensor_test::PlanCacheFile contents;
    ASSERT_NO_FATAL_FAILURE(writtenFile(&contents));
    EXPECT_EQ(contents.magic, "HTPC");
    EXPECT_EQ(contents.version, 1u);
    EXPECT_FALSE(contents.platform.empty());
    EXPECT_FALSE(contents.deviceArch.empty());
    EXPECT_EQ(contents.deviceArch.find(':'), std::string::npos)
        << "the architecture is recorded without its target features";
    EXPECT_GT(contents.cuCount, 0u);
    EXPECT_EQ(contents.maxCachelines, 128u);
    EXPECT_TRUE(contents.lines.empty());
}

// A file read back gives the same lines, in the same use order.
TEST_F(PlanCacheFileFormatTest, RoundTripKeepsLinesInUseOrder)
{
    Lines const lines = {{0x3333, 3}, {0x1111, 1}, {0x2222, 2}};
    ASSERT_NO_FATAL_FAILURE(load(lines));

    hiptensor_test::PlanCacheFile contents;
    ASSERT_NO_FATAL_FAILURE(writtenFile(&contents));
    EXPECT_EQ(contents.lines, lines);
    EXPECT_EQ(contents.maxCachelines, 8u);
}

// A file in the layout without a header, as written by earlier versions, is not a plan cache
// file: its lines are not loaded.
TEST_F(PlanCacheFileFormatTest, FileWithoutHeaderIsRefused)
{
    TempFile file("headerless");
    {
        // u32 maximum line count, the lines, and their use times.
        uint32_t      maxCachelines = 8;
        uint64_t      size = 1, hashId = 0x1111, uid = 1;
        int64_t       useTime = 1;
        std::ofstream out(file.mPath, std::ios::out | std::ios::binary);
        out.write(reinterpret_cast<char const*>(&maxCachelines), sizeof(maxCachelines));
        out.write(reinterpret_cast<char const*>(&size), sizeof(size));
        out.write(reinterpret_cast<char const*>(&hashId), sizeof(hashId));
        out.write(reinterpret_cast<char const*>(&uid), sizeof(uid));
        out.write(reinterpret_cast<char const*>(&size), sizeof(size));
        out.write(reinterpret_cast<char const*>(&hashId), sizeof(hashId));
        out.write(reinterpret_cast<char const*>(&useTime), sizeof(useTime));
        ASSERT_TRUE(out.good());
    }

    uint32_t numLines = 12345u;
    EXPECT_EQ(hiptensorHandleReadPlanCacheFromFile(mHandle, file.c_str(), &numLines),
              HIPTENSOR_STATUS_INVALID_VALUE);
    EXPECT_EQ(numLines, 12345u);

    hiptensor_test::PlanCacheFile contents;
    ASSERT_NO_FATAL_FAILURE(writtenFile(&contents));
    EXPECT_TRUE(contents.lines.empty());
    EXPECT_EQ(contents.maxCachelines, 128u);
}

// A file of another format version, platform or device is refused.
TEST_F(PlanCacheFileFormatTest, FileOfOtherVersionPlatformOrDeviceIsRefused)
{
    Lines const loaded = {{0x1111, 1}};
    ASSERT_NO_FATAL_FAILURE(load(loaded));

    hiptensor_test::PlanCacheFile written;
    ASSERT_NO_FATAL_FAILURE(writtenFile(&written));
    written.lines = {{0x2222, 2}};

    {
        SCOPED_TRACE("format version");
        auto contents = written;
        contents.version += 1u;
        expectRefused(contents, HIPTENSOR_STATUS_NOT_SUPPORTED, loaded);
    }
    {
        SCOPED_TRACE("platform");
        auto contents = written;
        contents.platform += "-other";
        expectRefused(contents, HIPTENSOR_STATUS_NOT_SUPPORTED, loaded);
    }
    {
        SCOPED_TRACE("device architecture");
        auto contents = written;
        contents.deviceArch += "0";
        expectRefused(contents, HIPTENSOR_STATUS_NOT_SUPPORTED, loaded);
    }
    {
        SCOPED_TRACE("compute unit count");
        auto contents = written;
        contents.cuCount += 1u;
        expectRefused(contents, HIPTENSOR_STATUS_NOT_SUPPORTED, loaded);
    }
}

// A damaged file is refused, and none of its lines are loaded.
TEST_F(PlanCacheFileFormatTest, DamagedFileIsRefused)
{
    Lines const loaded = {{0x1111, 1}};
    ASSERT_NO_FATAL_FAILURE(load(loaded));

    hiptensor_test::PlanCacheFile written;
    ASSERT_NO_FATAL_FAILURE(writtenFile(&written));
    written.lines = {{0x2222, 2}, {0x3333, 3}};

    {
        SCOPED_TRACE("more lines than the cache holds");
        auto contents          = written;
        contents.maxCachelines = 1u;
        expectRefused(contents, HIPTENSOR_STATUS_IO_ERROR, loaded);
    }
    {
        SCOPED_TRACE("the same key twice");
        auto contents  = written;
        contents.lines = {{0x2222, 2}, {0x2222, 3}};
        expectRefused(contents, HIPTENSOR_STATUS_IO_ERROR, loaded);
    }
    {
        SCOPED_TRACE("truncated");
        TempFile file("truncated");
        ASSERT_TRUE(hiptensor_test::writePlanCacheFile(file.mPath, written));
        std::string bytes;
        {
            std::ifstream in(file.mPath, std::ios::in | std::ios::binary);
            bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        {
            // Drop the uid of the last line.
            std::ofstream out(file.mPath, std::ios::out | std::ios::binary | std::ios::trunc);
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size() - 8));
            ASSERT_TRUE(out.good());
        }
        uint32_t numLines = 12345u;
        EXPECT_EQ(hiptensorHandleReadPlanCacheFromFile(mHandle, file.c_str(), &numLines),
                  HIPTENSOR_STATUS_IO_ERROR);
        EXPECT_EQ(numLines, 12345u);

        hiptensor_test::PlanCacheFile after;
        ASSERT_NO_FATAL_FAILURE(writtenFile(&after));
        EXPECT_EQ(after.lines, loaded);
    }
    {
        SCOPED_TRACE("data after the last line");
        TempFile file("trailing");
        ASSERT_TRUE(hiptensor_test::writePlanCacheFile(file.mPath, written));
        {
            // One byte after the last line.
            std::ofstream out(file.mPath, std::ios::out | std::ios::binary | std::ios::app);
            out.write("\x01", 1);
            ASSERT_TRUE(out.good());
        }
        uint32_t numLines = 12345u;
        EXPECT_EQ(hiptensorHandleReadPlanCacheFromFile(mHandle, file.c_str(), &numLines),
                  HIPTENSOR_STATUS_IO_ERROR);
        EXPECT_EQ(numLines, 12345u);

        hiptensor_test::PlanCacheFile after;
        ASSERT_NO_FATAL_FAILURE(writtenFile(&after));
        EXPECT_EQ(after.lines, loaded);
    }
}

// A path that opens but cannot be read, such as a directory, is a read error, not a file without
// the header.
TEST_F(PlanCacheFileFormatTest, UnreadableFileIsRefused)
{
    Lines const loaded = {{0x1111, 1}};
    ASSERT_NO_FATAL_FAILURE(load(loaded));

    uint32_t numLines = 12345u;
    EXPECT_EQ(
        hiptensorHandleReadPlanCacheFromFile(mHandle, ::testing::TempDir().c_str(), &numLines),
        HIPTENSOR_STATUS_IO_ERROR);
    EXPECT_EQ(numLines, 12345u);

    hiptensor_test::PlanCacheFile after;
    ASSERT_NO_FATAL_FAILURE(writtenFile(&after));
    EXPECT_EQ(after.lines, loaded);
    EXPECT_EQ(after.maxCachelines, 8u);
}
