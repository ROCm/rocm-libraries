// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The tensor dump writer: file contents, layout of the paths, names of the files, and what it
// does not write.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include "harness/bundle/OutputDump.hpp"

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_integration_tests::bundle::dumpEngineDir;
using hipdnn_integration_tests::bundle::DumpError;
using hipdnn_integration_tests::bundle::dumpGuard;
using hipdnn_integration_tests::bundle::dumpRelativePath;
using hipdnn_integration_tests::bundle::DumpRole;
using hipdnn_integration_tests::bundle::dumpScalarBytes;
using hipdnn_integration_tests::bundle::dumpScalarToSink;
using hipdnn_integration_tests::bundle::outputDumpRoot;
using hipdnn_integration_tests::bundle::OutputDumpSink;
using hipdnn_integration_tests::bundle::writeDumpTensor;

namespace
{

namespace fs = std::filesystem;

class OutputDump : public ::testing::Test
{
protected:
    void SetUp() override
    {
        _dir = fs::temp_directory_path()
               / (std::string("hipdnn_output_dump_") + std::to_string(std::random_device{}()) + "_"
                  + ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::remove_all(_dir);
        fs::create_directories(_dir);
    }

    void TearDown() override
    {
        fs::remove_all(_dir);
    }

    const fs::path& dir() const
    {
        return _dir;
    }

private:
    fs::path _dir;
};

// Makes `path` the current directory until it goes out of scope.
class ScopedCurrentPath
{
public:
    explicit ScopedCurrentPath(const fs::path& path)
        : _previous(fs::current_path())
    {
        fs::current_path(path);
    }

    ~ScopedCurrentPath()
    {
        fs::current_path(_previous);
    }

    ScopedCurrentPath(const ScopedCurrentPath&) = delete;
    ScopedCurrentPath& operator=(const ScopedCurrentPath&) = delete;

private:
    fs::path _previous;
};

// Sets an environment variable until it goes out of scope, then puts back what it was.
class ScopedEnv
{
public:
    ScopedEnv(const char* name, const char* value)
        : _name(name)
        , _hadValue(std::getenv(name) != nullptr)
        , _saved(hipdnn_data_sdk::utilities::getEnv(name))
    {
        if(value == nullptr)
        {
            hipdnn_data_sdk::utilities::unsetEnv(name);
        }
        else
        {
            hipdnn_data_sdk::utilities::setEnv(name, value);
        }
    }

    ~ScopedEnv()
    {
        if(_hadValue)
        {
            hipdnn_data_sdk::utilities::setEnv(_name, _saved.c_str());
        }
        else
        {
            hipdnn_data_sdk::utilities::unsetEnv(_name);
        }
    }

    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    const char* _name;
    bool _hadValue;
    std::string _saved;
};

std::string readBytes(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

void writeBytes(const fs::path& path, const std::string& bytes)
{
    fs::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

template <class T>
std::string bytesOf(const std::vector<T>& values)
{
    return std::string(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
}

// The elements of `memory` in logical row-major order of a 3-D tensor.
template <class T>
std::vector<T> logicalOrder(const std::vector<T>& memory,
                            const std::vector<int64_t>& dims,
                            const std::vector<int64_t>& strides)
{
    std::vector<T> out;
    for(int64_t a = 0; a < dims[0]; ++a)
    {
        for(int64_t b = 0; b < dims[1]; ++b)
        {
            for(int64_t c = 0; c < dims[2]; ++c)
            {
                out.push_back(
                    memory[static_cast<size_t>(a * strides[0] + b * strides[1] + c * strides[2])]);
            }
        }
    }
    return out;
}

} // namespace

TEST_F(OutputDump, RoundTripLogicalOrder)
{
    const std::vector<int64_t> dims = {2, 3, 4};

    // A permuted fp32 tensor: memory order and logical order differ.
    const std::vector<int64_t> permuted = {12, 1, 3};
    std::vector<float> floats(24);
    for(size_t i = 0; i < floats.size(); ++i)
    {
        floats[i] = static_cast<float>(i) + 0.5f;
    }
    ASSERT_TRUE(writeDumpTensor(
        dir(), "in/Q.bin", DataType::FLOAT, dims, permuted, floats.data(), floats.size()));
    EXPECT_EQ(readBytes(dir() / "in" / "Q.bin"), bytesOf(logicalOrder(floats, dims, permuted)));

    // A bf16 tensor whose rows are padded: one element of padding after each row of 4. Its
    // memory is larger than its 30 elements, so that a wider element width reads inside it.
    const std::vector<int64_t> padded = {16, 5, 1};
    std::vector<uint16_t> halves(64);
    for(size_t i = 0; i < halves.size(); ++i)
    {
        halves[i] = static_cast<uint16_t>(0x3f00 + i);
    }
    ASSERT_TRUE(
        writeDumpTensor(dir(), "ref/dQ.bin", DataType::BFLOAT16, dims, padded, halves.data(), 30));
    const std::string written = readBytes(dir() / "ref" / "dQ.bin");
    EXPECT_EQ(written.size(), size_t{2 * 3 * 4} * 2);
    EXPECT_EQ(written, bytesOf(logicalOrder(halves, dims, padded)));
}

TEST_F(OutputDump, OffByDefaultWritesNothing)
{
    {
        const ScopedEnv unset("HIPDNN_TEST_DUMP_DIR", nullptr);
        EXPECT_TRUE(outputDumpRoot().empty());
    }
    {
        const ScopedEnv empty("HIPDNN_TEST_DUMP_DIR", "");
        EXPECT_TRUE(outputDumpRoot().empty());
    }

    const ScopedCurrentPath inDir(dir());
    const std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f};
    EXPECT_FALSE(writeDumpTensor(
        fs::path(), "in/Q.bin", DataType::FLOAT, {2, 2}, {2, 1}, values.data(), values.size()));
    EXPECT_EQ(std::distance(fs::directory_iterator(dir()), fs::directory_iterator()), 0);
}

TEST_F(OutputDump, NeverOverwritesAnExistingFile)
{
    const std::vector<float> first = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> second = {5.0f, 6.0f, 7.0f, 8.0f};
    ASSERT_TRUE(writeDumpTensor(
        dir(), "ref/dQ.bin", DataType::FLOAT, {2, 2}, {2, 1}, first.data(), first.size()));
    EXPECT_FALSE(writeDumpTensor(
        dir(), "ref/dQ.bin", DataType::FLOAT, {2, 2}, {2, 1}, second.data(), second.size()));
    EXPECT_EQ(readBytes(dir() / "ref" / "dQ.bin"), bytesOf(first));
}

TEST_F(OutputDump, RelativePathsOfTheThreeRoles)
{
    EXPECT_EQ(dumpRelativePath(DumpRole::In, "Q", "").generic_string(), "in/Q.bin");
    EXPECT_EQ(dumpRelativePath(DumpRole::Ref, "dQ", "").generic_string(), "ref/dQ.bin");
    const auto engineDir = dumpEngineDir("hipkernel:flydsl_sdpa_bwd_split");
    EXPECT_EQ(dumpRelativePath(DumpRole::Eng, "dK", engineDir).generic_string(),
              "eng/hipkernel_flydsl_sdpa_bwd_split/dK.bin");
}

TEST_F(OutputDump, StaleTmpFileDoesNotBlockAndNoTmpRemains)
{
    const fs::path target = dir() / "eng" / "ASM_SDPA_ENGINE" / "dV.bin";
    writeBytes(fs::path(target.string() + ".tmp"), std::string(100, 'x'));

    const std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f};
    ASSERT_TRUE(writeDumpTensor(dir(),
                                dumpRelativePath(DumpRole::Eng, "dV", "ASM_SDPA_ENGINE"),
                                DataType::FLOAT,
                                {2, 2},
                                {2, 1},
                                values.data(),
                                values.size()));

    EXPECT_EQ(readBytes(target), bytesOf(values));
    EXPECT_FALSE(fs::exists(fs::path(target.string() + ".tmp")));
}

TEST_F(OutputDump, ARootThatCannotBeCreatedIsADumpError)
{
    writeBytes(dir() / "not-a-directory", "x");
    const std::vector<float> values = {1.0f, 2.0f};
    EXPECT_THROW(writeDumpTensor(dir() / "not-a-directory",
                                 "in/Q.bin",
                                 DataType::FLOAT,
                                 {2},
                                 {1},
                                 values.data(),
                                 values.size()),
                 DumpError);
}

TEST_F(OutputDump, ATempFileThatCannotBeOpenedIsADumpErrorAndNoFinalFileAppears)
{
    fs::create_directories(dir() / "in" / "Q.bin.tmp");
    const std::vector<float> values = {1.0f, 2.0f};
    EXPECT_THROW(writeDumpTensor(dir(), "in/Q.bin", DataType::FLOAT, {2}, {1}, values.data(), 2),
                 DumpError);
    EXPECT_FALSE(fs::exists(dir() / "in" / "Q.bin"));
}

TEST_F(OutputDump, StridesPastTheHostDataAreADumpError)
{
    const std::vector<float> values = {1.0f, 2.0f, 3.0f};
    EXPECT_THROW(writeDumpTensor(dir(), "in/Q.bin", DataType::FLOAT, {2}, {2}, values.data(), 2),
                 DumpError);
    EXPECT_FALSE(fs::exists(dir() / "in" / "Q.bin"));
}

TEST_F(OutputDump, ABakedScalarIsDumpedAsItsValueUnderTheModelId)
{
    const double scale = 0.08838834764831845;
    OutputDumpSink sink;
    sink.root = dir();
    sink.ids.emplace(16, "Scale");
    dumpScalarToSink(sink, 16, "attn_scale", DataType::FLOAT, {1}, scale);

    EXPECT_EQ(readBytes(dir() / "in" / "Scale.bin"),
              bytesOf(std::vector<float>{static_cast<float>(scale)}));
    ASSERT_EQ(sink.tensors.size(), size_t{1});
    EXPECT_EQ(sink.tensors[0].id, "Scale");
    EXPECT_EQ(sink.tensors[0].dtype, "fp32");
    EXPECT_EQ(sink.tensors[0].bytes, size_t{4});
    EXPECT_EQ(dumpScalarBytes(DataType::INT32, 7.0), bytesOf(std::vector<int32_t>{7}));
    EXPECT_THROW(dumpScalarBytes(DataType::HALF, 1.0), DumpError);
    EXPECT_THROW(dumpScalarBytes(DataType::INT64, 1.0), DumpError);
}

TEST_F(OutputDump, EveryFailureOfTheDumpWorkIsADumpError)
{
    EXPECT_THROW(dumpGuard("copy", [] { throw std::runtime_error("device to host copy"); }),
                 DumpError);
    EXPECT_THROW(dumpGuard("copy", [] { throw fs::filesystem_error("no access", {}); }), DumpError);
    EXPECT_THROW(dumpGuard("copy", [] { throw DumpError("already one"); }), DumpError);
    EXPECT_NO_THROW(dumpGuard("copy", [] {}));
    try
    {
        dumpGuard("tensor dQ", [] { throw std::runtime_error("device to host copy"); });
        FAIL();
    }
    catch(const DumpError& e)
    {
        EXPECT_NE(std::string(e.what()).find("tensor dQ"), std::string::npos);
        EXPECT_NE(std::string(e.what()).find("device to host copy"), std::string::npos);
    }
}

TEST_F(OutputDump, ADirectoryInPlaceOfATensorFileIsADumpError)
{
    fs::create_directories(dir() / "in" / "Q.bin");
    const std::vector<float> values = {1.0f, 2.0f};
    EXPECT_THROW(writeDumpTensor(dir(), "in/Q.bin", DataType::FLOAT, {2}, {1}, values.data(), 2),
                 DumpError);
    EXPECT_TRUE(fs::is_directory(dir() / "in" / "Q.bin"));
}

TEST_F(OutputDump, APathThatCannotBeLookedUpIsADumpErrorNotAnAbsentFile)
{
    std::error_code error;
    fs::create_symlink("loop", dir() / "loop", error);
    if(error)
    {
        GTEST_SKIP() << "no symbolic links: " << error.message();
    }
    const std::vector<float> values = {1.0f, 2.0f};
    EXPECT_THROW(writeDumpTensor(dir(), "loop", DataType::FLOAT, {2}, {1}, values.data(), 2),
                 DumpError);
}
