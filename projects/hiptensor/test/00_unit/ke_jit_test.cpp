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

// The KE backend's JIT and kernel cache (HIPTENSOR_ENABLE_KE_JIT): plans with
// HIPTENSOR_JIT_MODE_DEFAULT run elementwise operations on kernels specialized to the problem,
// which match the AOT kernel bit for bit, compile once per process, and are served from the
// kernel cache files and the cache directory in other processes. The parent tests run children
// of this executable (KeJitChild.*), which skip unless their marker variable is set.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "../../library/src/backends/kpack/sha256.hpp"
#include "api_test_helpers.hpp"

namespace
{
    using hiptensor_test::ApiObjects;
    using hiptensor_test::ScopedEnvironmentVariable;

    // The "KE JIT:" log lines of the plans created so far.
    std::mutex               gLogMutex;
    std::vector<std::string> gJitLines;
    // the compiles logged since the program started
    std::atomic<int> gCompiles{0};

    void logCallback(int32_t, char const*, char const* msg)
    {
        std::string const line(msg);
        auto const        at = line.find("KE JIT: ");
        if(at != std::string::npos)
        {
            if(line.compare(at + 8, 8, "compiled") == 0)
            {
                gCompiles++;
            }
            std::scoped_lock lock(gLogMutex);
            gJitLines.push_back(line.substr(at + 8));
        }
    }

    std::vector<std::string> takeJitLines()
    {
        std::scoped_lock lock(gLogMutex);
        auto             lines = std::move(gJitLines);
        gJitLines.clear();
        return lines;
    }

    // How the JIT served a plan: "compiled", "memory", "file", "directory", "declined", or ""
    // (no JIT line).
    std::string howOf(std::vector<std::string> const& lines)
    {
        if(lines.empty())
        {
            return "";
        }
        auto const& l = lines.back();
        return l.substr(0, l.find_first_of(" :"));
    }

    struct KeOnly : ::testing::Environment
    {
        void SetUp() override
        {
            hiptensorLoggerSetCallback(&logCallback);
            hiptensorLoggerSetMask(HIPTENSOR_LOG_LEVEL_HEURISTICS_TRACE);
#ifdef _WIN32
            _putenv_s("HIPTENSOR_BACKEND", "ke");
            _putenv_s("HIPTENSOR_BACKEND_FALLBACK", "0");
#else
            setenv("HIPTENSOR_BACKEND", "ke", 1);
            setenv("HIPTENSOR_BACKEND_FALLBACK", "0", 1);
#endif
        }
    };
    auto const* const gEnvironment = ::testing::AddGlobalTestEnvironment(new KeOnly);

    size_t sizeOf(hiptensorDataType_t t)
    {
        return t == HIPTENSOR_R_64F ? 8 : t == HIPTENSOR_R_32F ? 4 : 2;
    }

    // An elementwise operation: 1 to 3 inputs of `extents` (in their own mode orders) into D.
    struct EwCase
    {
        hiptensorDataType_t               type = HIPTENSOR_R_32F;
        std::vector<int64_t>              extents; // per mode 'a', 'b', ...
        std::vector<std::vector<int32_t>> modes; // inputs, then D
        std::vector<hiptensorOperator_t>  ops; // per input
        hiptensorOperator_t               opAB  = HIPTENSOR_OP_ADD;
        hiptensorOperator_t               opABC = HIPTENSOR_OP_ADD;

        int arity() const
        {
            return static_cast<int>(modes.size()) - 1;
        }
    };

    struct CaseRun
    {
        hiptensorStatus_t    planStatus = HIPTENSOR_STATUS_SUCCESS;
        std::string          how; // how the JIT served the plan
        std::vector<uint8_t> output;
    };

    // Plans `c` with JIT mode `jit` and runs it on inputs made from `seed`; then, with `reps`,
    // times that many more runs (milliseconds per run in `ms`).
    CaseRun runCase(EwCase const&      c,
                    hiptensorJitMode_t jit,
                    uint32_t           seed = 7,
                    int                reps = 0,
                    double*            ms   = nullptr)
    {
        CaseRun    run;
        ApiObjects api;
        auto       extentsOf = [&](std::vector<int32_t> const& m) {
            std::vector<int64_t> e;
            for(auto x : m)
            {
                e.push_back(c.extents[x - 'a']);
            }
            return e;
        };
        int const                                n = c.arity() + 1;
        std::vector<hiptensorTensorDescriptor_t> desc;
        std::vector<size_t>                      bytes;
        for(int i = 0; i < n; i++)
        {
            auto const e = extentsOf(c.modes[i]);
            desc.push_back(api.tensor(e, {}, c.type));
            bytes.push_back(hiptensor_test::elementCount(e) * sizeOf(c.type));
        }
        auto const compute                = c.type == HIPTENSOR_R_64F   ? HIPTENSOR_COMPUTE_DESC_64F
                                            : c.type == HIPTENSOR_R_16F ? HIPTENSOR_COMPUTE_DESC_16F
                                                                        : HIPTENSOR_COMPUTE_DESC_32F;
        hiptensorOperationDescriptor_t op = nullptr;
        if(c.arity() == 1)
        {
            run.planStatus = hiptensorCreatePermutation(api.handle,
                                                        &op,
                                                        desc[0],
                                                        c.modes[0].data(),
                                                        c.ops[0],
                                                        desc[1],
                                                        c.modes[1].data(),
                                                        compute);
        }
        else if(c.arity() == 2)
        {
            run.planStatus = hiptensorCreateElementwiseBinary(api.handle,
                                                              &op,
                                                              desc[0],
                                                              c.modes[0].data(),
                                                              c.ops[0],
                                                              desc[1],
                                                              c.modes[1].data(),
                                                              c.ops[1],
                                                              desc[2],
                                                              c.modes[2].data(),
                                                              c.opAB,
                                                              compute);
        }
        else
        {
            run.planStatus = hiptensorCreateElementwiseTrinary(api.handle,
                                                               &op,
                                                               desc[0],
                                                               c.modes[0].data(),
                                                               c.ops[0],
                                                               desc[1],
                                                               c.modes[1].data(),
                                                               c.ops[1],
                                                               desc[2],
                                                               c.modes[2].data(),
                                                               c.ops[2],
                                                               desc[3],
                                                               c.modes[3].data(),
                                                               c.opAB,
                                                               c.opABC,
                                                               compute);
        }
        api.keep(op);
        if(run.planStatus != HIPTENSOR_STATUS_SUCCESS)
        {
            return run;
        }
        takeJitLines();
        hiptensorPlan_t plan = nullptr;
        run.planStatus       = api.plan(op, plan, 0, jit);
        run.how              = howOf(takeJitLines());
        if(run.planStatus != HIPTENSOR_STATUS_SUCCESS)
        {
            return run;
        }

        std::mt19937                           rng(seed);
        std::uniform_real_distribution<double> dist(0.25, 2.0);
        std::vector<void*>                     dev(n, nullptr);
        for(int i = 0; i < n; i++)
        {
            std::vector<uint8_t> host(bytes[i]);
            for(size_t e = 0; e < bytes[i] / sizeOf(c.type); e++)
            {
                double const v = dist(rng);
                if(c.type == HIPTENSOR_R_64F)
                {
                    std::memcpy(host.data() + 8 * e, &v, 8);
                }
                else if(c.type == HIPTENSOR_R_32F)
                {
                    float const f = static_cast<float>(v);
                    std::memcpy(host.data() + 4 * e, &f, 4);
                }
                else
                {
                    _Float16 const h = static_cast<_Float16>(v);
                    std::memcpy(host.data() + 2 * e, &h, 2);
                }
            }
            CHECK_HIP_ERROR(hipMalloc(&dev[i], bytes[i]));
            CHECK_HIP_ERROR(hipMemcpy(dev[i], host.data(), bytes[i], hipMemcpyHostToDevice));
        }
        double const   s64[3] = {1.25, -0.5, 2.0};
        float const    s32[3] = {1.25f, -0.5f, 2.0f};
        _Float16 const s16[3] = {_Float16(1.25), _Float16(-0.5), _Float16(2.0)};
        auto           scale  = [&](int i) -> void const* {
            return c.type == HIPTENSOR_R_64F   ? static_cast<void const*>(&s64[i])
                              : c.type == HIPTENSOR_R_16F ? static_cast<void const*>(&s16[i])
                                                          : static_cast<void const*>(&s32[i]);
        };
        hiptensorStatus_t status;
        auto              execute = [&]() {
            if(c.arity() == 1)
            {
                return hiptensorPermute(api.handle, plan, scale(0), dev[0], dev[1], nullptr);
            }
            if(c.arity() == 2)
            {
                return hiptensorElementwiseBinaryExecute(
                    api.handle, plan, scale(0), dev[0], scale(1), dev[1], dev[2], nullptr);
            }
            return hiptensorElementwiseTrinaryExecute(api.handle,
                                                      plan,
                                                      scale(0),
                                                      dev[0],
                                                      scale(1),
                                                      dev[1],
                                                      scale(2),
                                                      dev[2],
                                                      dev[3],
                                                      nullptr);
        };
        status = execute();
        EXPECT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
        CHECK_HIP_ERROR(hipDeviceSynchronize());
        if(reps > 0 && ms != nullptr)
        {
            hipEvent_t start, stop;
            CHECK_HIP_ERROR(hipEventCreate(&start));
            CHECK_HIP_ERROR(hipEventCreate(&stop));
            CHECK_HIP_ERROR(hipEventRecord(start, nullptr));
            for(int r = 0; r < reps; r++)
            {
                EXPECT_EQ(execute(), HIPTENSOR_STATUS_SUCCESS);
            }
            CHECK_HIP_ERROR(hipEventRecord(stop, nullptr));
            CHECK_HIP_ERROR(hipEventSynchronize(stop));
            float total = 0;
            CHECK_HIP_ERROR(hipEventElapsedTime(&total, start, stop));
            *ms = total / reps;
            CHECK_HIP_ERROR(hipEventDestroy(start));
            CHECK_HIP_ERROR(hipEventDestroy(stop));
        }
        run.output.resize(bytes[n - 1]);
        CHECK_HIP_ERROR(
            hipMemcpy(run.output.data(), dev[n - 1], bytes[n - 1], hipMemcpyDeviceToHost));
        for(auto* p : dev)
        {
            CHECK_HIP_ERROR(hipFree(p));
        }
        return run;
    }

    // A permutation of `extents` (rank 2 to 6) that moves the fastest mode; dimensions shorter
    // than 16 keep it on the generic kernel, which the JIT specializes.
    EwCase permutation(std::vector<int64_t> extents, hiptensorDataType_t type = HIPTENSOR_R_32F)
    {
        EwCase c;
        c.type    = type;
        c.extents = extents;
        std::vector<int32_t> a, d;
        for(size_t i = 0; i < extents.size(); i++)
        {
            a.push_back('a' + int(i));
        }
        d = a;
        std::rotate(d.begin(), d.begin() + 1, d.end());
        c.modes = {a, d};
        c.ops   = {HIPTENSOR_OP_IDENTITY};
        return c;
    }

    bool jitBuilt()
    {
        // a plan of JIT mode DEFAULT logs a JIT line when the library has the JIT
        auto const r = runCase(permutation({3, 5}), HIPTENSOR_JIT_MODE_DEFAULT);
        return r.planStatus == HIPTENSOR_STATUS_SUCCESS && !r.how.empty();
    }

#define SKIP_WITHOUT_JIT()                                              \
    do                                                                  \
    {                                                                   \
        if(!jitBuilt())                                                 \
        {                                                               \
            GTEST_SKIP() << "the KE JIT is not built or not available"; \
        }                                                               \
    } while(0)

    std::string selfExecutable()
    {
#ifdef _WIN32
        return "";
#else
        char    buf[4096];
        ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        return n > 0 ? std::string(buf, size_t(n)) : std::string();
#endif
    }

    // Runs KeJitChild.<name> in a new process (with the environment set by the caller); its exit
    // status.
    int runChild(std::string const& name)
    {
        std::string const cmd = "\"" + selfExecutable() + "\" --gtest_filter=KeJitChild." + name
                                + " --gtest_also_run_disabled_tests=0";
        return std::system(cmd.c_str());
    }

    std::string tempDirectory()
    {
#ifdef _WIN32
        return "";
#else
        std::string pattern = "/tmp/hiptensor-ke-jit-test-XXXXXX";
        return mkdtemp(pattern.data()) != nullptr ? pattern : std::string();
#endif
    }

    void removeTree(std::string const& dir)
    {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    std::vector<uint8_t> readAll(std::string const& path)
    {
        std::ifstream f(path, std::ios::binary);
        return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
    }

    void writeAll(std::string const& path, std::vector<uint8_t> const& bytes)
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<char const*>(bytes.data()), std::streamsize(bytes.size()));
    }

    // The kernel cache file format (kpack/kernel_cache.cpp): the offsets of its entries' fields.
    struct FileEntry
    {
        size_t begin, compilerAt, codeAt, codeSize, end; // end: the entry's SHA-256
    };

    uint64_t le64(std::vector<uint8_t> const& b, size_t at)
    {
        uint64_t v = 0;
        for(int i = 0; i < 8; i++)
        {
            v |= uint64_t(b[at + i]) << (8 * i);
        }
        return v;
    }

    std::vector<FileEntry> entriesOf(std::vector<uint8_t> const& b)
    {
        size_t at = 8 + 4;
        at += 8 + le64(b, at) + 4; // backend, ABI
        at += 8 + le64(b, at); // ISA
        uint32_t count = b[at] | b[at + 1] << 8 | b[at + 2] << 16 | uint32_t(b[at + 3]) << 24;
        at += 4 + 32;
        std::vector<FileEntry> out;
        for(uint32_t i = 0; i < count; i++)
        {
            FileEntry e{};
            e.begin = at;
            at += 8 + le64(b, at); // spec key
            e.compilerAt = at;
            at += 8 + le64(b, at); // compiler
            at += 8 + le64(b, at); // kernel name
            e.codeSize = le64(b, at);
            e.codeAt   = at + 8;
            at         = e.codeAt + e.codeSize;
            e.end      = at;
            at += 32;
            out.push_back(e);
        }
        return out;
    }

    // Recomputes the SHA-256 of an entry after an edit.
    void rehash(std::vector<uint8_t>& b, FileEntry const& e)
    {
        auto const sha = hiptensor::kpack::digest::sha256Of(b.data() + e.begin, e.end - e.begin);
        std::memcpy(b.data() + e.end, sha.data(), sha.size());
    }

    // Replaces the compiler id of every entry by one of the same length.
    std::vector<uint8_t> withOtherCompiler(std::vector<uint8_t> b)
    {
        for(auto const& e : entriesOf(b))
        {
            b[e.compilerAt + 8] ^= 0x20; // flips the case of its first letter
            rehash(b, e);
        }
        return b;
    }

    // Distinct problems per test, so that no test finds another's kernels in the process cache.
    EwCase uniqueCase(int salt)
    {
        return permutation({3 + salt % 11, 4 + salt / 11, 5});
    }
} // namespace

TEST(KeJit, ModeNoneNeverCompiles)
{
    auto const r = runCase(permutation({6, 7, 5}), HIPTENSOR_JIT_MODE_NONE);
    ASSERT_EQ(r.planStatus, HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(r.how, "");
}

// Permutations of every rank, binary and trinary operations with operators, of each data type:
// the specialized kernel's results are those of the AOT kernel, bit for bit.
TEST(KeJit, DefaultSpecializesExactly)
{
    SKIP_WITHOUT_JIT();
    std::vector<EwCase> cases;
    for(auto type : {HIPTENSOR_R_32F, HIPTENSOR_R_16F, HIPTENSOR_R_64F})
    {
        cases.push_back(permutation({7, 9}, type));
        cases.push_back(permutation({5, 6, 7}, type));
        cases.push_back(permutation({3, 4, 5, 6, 7, 2}, type));
        EwCase b;
        b.type    = type;
        b.extents = {13, 11, 3};
        b.modes   = {{'a', 'b', 'c'}, {'c', 'a', 'b'}, {'b', 'a', 'c'}};
        b.ops     = {HIPTENSOR_OP_RELU, HIPTENSOR_OP_SQRT};
        b.opAB    = HIPTENSOR_OP_MUL;
        cases.push_back(b);
        EwCase t;
        t.type    = type;
        t.extents = {9, 10, 11};
        t.modes   = {{'a', 'b', 'c'}, {'b', 'c', 'a'}, {'c', 'b', 'a'}, {'a', 'c', 'b'}};
        t.ops     = {HIPTENSOR_OP_EXP, HIPTENSOR_OP_IDENTITY, HIPTENSOR_OP_TANH};
        t.opAB    = HIPTENSOR_OP_ADD;
        t.opABC   = HIPTENSOR_OP_MAX;
        cases.push_back(t);
    }
    ApiObjects probe;
    int        checked = 0;
    for(auto const& c : cases)
    {
        if(!probe.supports(c.type))
        {
            continue;
        }
        auto const aot = runCase(c, HIPTENSOR_JIT_MODE_NONE);
        auto const jit = runCase(c, HIPTENSOR_JIT_MODE_DEFAULT);
        ASSERT_EQ(aot.planStatus, HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(jit.planStatus, HIPTENSOR_STATUS_SUCCESS);
        EXPECT_TRUE(jit.how == "compiled" || jit.how == "memory") << jit.how;
        ASSERT_EQ(aot.output.size(), jit.output.size());
        EXPECT_EQ(std::memcmp(aot.output.data(), jit.output.data(), aot.output.size()), 0)
            << "type " << c.type << ", arity " << c.arity();
        checked++;
    }
    EXPECT_GT(checked, 0);
}

TEST(KeJit, SecondPlanHitsTheCache)
{
    SKIP_WITHOUT_JIT();
    auto const c = uniqueCase(1);
    EXPECT_EQ(runCase(c, HIPTENSOR_JIT_MODE_DEFAULT).how, "compiled");
    EXPECT_EQ(runCase(c, HIPTENSOR_JIT_MODE_DEFAULT).how, "memory");
}

TEST(KeJit, ConcurrentPlansCompileOnce)
{
    SKIP_WITHOUT_JIT();
    auto const               c      = uniqueCase(2);
    int const                before = gCompiles;
    std::vector<std::thread> threads;
    std::vector<CaseRun>     runs(8);
    for(size_t i = 0; i < runs.size(); i++)
    {
        threads.emplace_back([&, i] { runs[i] = runCase(c, HIPTENSOR_JIT_MODE_DEFAULT); });
    }
    for(auto& t : threads)
    {
        t.join();
    }
    for(auto const& r : runs)
    {
        ASSERT_EQ(r.planStatus, HIPTENSOR_STATUS_SUCCESS);
        EXPECT_EQ(r.output, runs[0].output);
    }
    // the threads' log lines interleave: count the compiles of all of them
    EXPECT_EQ(gCompiles - before, 1);
}

// ----------------------------------------------------------------------- kernel cache files

TEST(KeJitCacheFile, RoundTripInAFreshProcess)
{
    SKIP_WITHOUT_JIT();
    if(selfExecutable().empty())
    {
        GTEST_SKIP() << "no child processes on this platform";
    }
    auto const dir = tempDirectory();
    ASSERT_FALSE(dir.empty());
    auto const file = dir + "/kernels.htkc";
    EXPECT_EQ(runCase(uniqueCase(3), HIPTENSOR_JIT_MODE_DEFAULT).how, "compiled");
    ApiObjects api;
    ASSERT_EQ(hiptensorWriteKernelCacheToFile(api.handle, file.c_str()), HIPTENSOR_STATUS_SUCCESS);
    {
        ScopedEnvironmentVariable marker("HIPTENSOR_KE_TEST_CACHE_FILE", file.c_str());
        ScopedEnvironmentVariable noCompile("HIPTENSOR_KE_JIT_NO_COMPILE", "1");
        ScopedEnvironmentVariable expect("HIPTENSOR_KE_TEST_EXPECT", "file");
        EXPECT_EQ(runChild("ServesFromTheFile"), 0);
        // an entry of another compiler is kept but not served, unless accepted
        writeAll(file, withOtherCompiler(readAll(file)));
        ScopedEnvironmentVariable expectStale("HIPTENSOR_KE_TEST_EXPECT", "declined");
        EXPECT_EQ(runChild("ServesFromTheFile"), 0);
        ScopedEnvironmentVariable accept("HIPTENSOR_KERNEL_CACHE_ACCEPT_STALE", "1");
        ScopedEnvironmentVariable expectAccepted("HIPTENSOR_KE_TEST_EXPECT", "file");
        EXPECT_EQ(runChild("ServesFromTheFile"), 0);
    }
    removeTree(dir);
}

// Reads the cache file of the parent and plans its problem with compiling turned off.
TEST(KeJitChild, ServesFromTheFile)
{
    auto file   = std::getenv("HIPTENSOR_KE_TEST_CACHE_FILE");
    auto expect = std::getenv("HIPTENSOR_KE_TEST_EXPECT");
    if(file == nullptr || expect == nullptr)
    {
        GTEST_SKIP() << "run by KeJitCacheFile.RoundTripInAFreshProcess";
    }
    ApiObjects api;
    ASSERT_EQ(hiptensorReadKernelCacheFromFile(api.handle, file), HIPTENSOR_STATUS_SUCCESS);
    auto const jit = runCase(uniqueCase(3), HIPTENSOR_JIT_MODE_DEFAULT);
    ASSERT_EQ(jit.planStatus, HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(jit.how, expect);
    auto const aot = runCase(uniqueCase(3), HIPTENSOR_JIT_MODE_NONE);
    EXPECT_EQ(aot.output, jit.output);
}

TEST(KeJitCacheDir, SharedAcrossProcesses)
{
    SKIP_WITHOUT_JIT();
    if(selfExecutable().empty())
    {
        GTEST_SKIP() << "no child processes on this platform";
    }
    auto const dir = tempDirectory();
    ASSERT_FALSE(dir.empty());
    ScopedEnvironmentVariable cacheDir("HIPTENSOR_KERNEL_CACHE_DIR", dir.c_str());
    EXPECT_EQ(runCase(uniqueCase(4), HIPTENSOR_JIT_MODE_DEFAULT).how, "compiled");
    {
        ScopedEnvironmentVariable marker("HIPTENSOR_KE_TEST_CACHE_DIR_CHILD", "1");
        ScopedEnvironmentVariable noCompile("HIPTENSOR_KE_JIT_NO_COMPILE", "1");
        EXPECT_EQ(runChild("ServesFromTheDirectory"), 0);
    }
    removeTree(dir);
}

TEST(KeJitChild, ServesFromTheDirectory)
{
    if(std::getenv("HIPTENSOR_KE_TEST_CACHE_DIR_CHILD") == nullptr)
    {
        GTEST_SKIP() << "run by KeJitCacheDir.SharedAcrossProcesses";
    }
    auto const jit = runCase(uniqueCase(4), HIPTENSOR_JIT_MODE_DEFAULT);
    ASSERT_EQ(jit.planStatus, HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(jit.how, "directory");
}

// Files the reader refuses, and damaged entries it drops.
TEST(KeJitCacheFile, Rejections)
{
    SKIP_WITHOUT_JIT();
    auto const dir = tempDirectory();
    ASSERT_FALSE(dir.empty());
    ApiObjects api;
    auto const file = dir + "/kernels.htkc";
    EXPECT_EQ(hiptensorReadKernelCacheFromFile(api.handle, (dir + "/missing").c_str()),
              HIPTENSOR_STATUS_IO_ERROR);
    writeAll(file, {});
    EXPECT_EQ(hiptensorReadKernelCacheFromFile(api.handle, file.c_str()), HIPTENSOR_STATUS_SUCCESS);
    writeAll(file, {'n', 'o', 't', ' ', 'a', ' ', 'c', 'a', 'c', 'h', 'e'});
    EXPECT_EQ(hiptensorReadKernelCacheFromFile(api.handle, file.c_str()),
              HIPTENSOR_STATUS_IO_ERROR);

    EXPECT_EQ(runCase(uniqueCase(5), HIPTENSOR_JIT_MODE_DEFAULT).how, "compiled");
    ASSERT_EQ(hiptensorWriteKernelCacheToFile(api.handle, file.c_str()), HIPTENSOR_STATUS_SUCCESS);
    auto bytes = readAll(file);
    // a damaged header
    auto broken = bytes;
    broken[9] ^= 1;
    writeAll(file, broken);
    EXPECT_EQ(hiptensorReadKernelCacheFromFile(api.handle, file.c_str()),
              HIPTENSOR_STATUS_IO_ERROR);
    // a damaged entry is dropped, the file is read
    broken             = bytes;
    auto const entries = entriesOf(broken);
    broken[entries.front().codeAt + 100] ^= 1;
    writeAll(file, broken);
    EXPECT_EQ(hiptensorReadKernelCacheFromFile(api.handle, file.c_str()), HIPTENSOR_STATUS_SUCCESS);
#ifndef _WIN32
    // a file others may write is not read
    writeAll(file, bytes);
    chmod(file.c_str(), 0666);
    EXPECT_EQ(hiptensorReadKernelCacheFromFile(api.handle, file.c_str()),
              HIPTENSOR_STATUS_IO_ERROR);
#endif
    removeTree(dir);
}

// Cold compile times of specialized kernels (a report; run explicitly).
TEST(KeJitLatency, DISABLED_Report)
{
    SKIP_WITHOUT_JIT();
    for(int salt = 20; salt < 26; salt++)
    {
        auto const c  = uniqueCase(salt);
        auto const t0 = std::chrono::steady_clock::now();
        auto const r  = runCase(c, HIPTENSOR_JIT_MODE_DEFAULT);
        auto const ms
            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                  .count();
        std::printf(
            "[ LATENCY  ] plan + run of a new permutation: %.0f ms (%s)\n", ms, r.how.c_str());
    }
}

// The tiled kernel (a transpose of dimensions of 16 or more) is not specialized: the plan keeps
// the AOT kernel, and logs why.
TEST(KeJit, TiledLaunchesKeepTheAotKernel)
{
    SKIP_WITHOUT_JIT();
    auto const c   = permutation({64, 48});
    auto const jit = runCase(c, HIPTENSOR_JIT_MODE_DEFAULT);
    ASSERT_EQ(jit.planStatus, HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(jit.how, "declined");
    EXPECT_EQ(jit.output, runCase(c, HIPTENSOR_JIT_MODE_NONE).output);
}

// The time of the specialized kernel against the AOT kernel on large generic permutations (a
// report; run explicitly).
TEST(KeJitLatency, DISABLED_Speedup)
{
    SKIP_WITHOUT_JIT();
    for(auto type : {HIPTENSOR_R_32F, HIPTENSOR_R_16F})
    {
        auto const c   = permutation({12, 13, 14, 15, 64}, type);
        double     aot = 0, jit = 0;
        runCase(c, HIPTENSOR_JIT_MODE_NONE, 7, 50, &aot);
        auto const r = runCase(c, HIPTENSOR_JIT_MODE_DEFAULT, 7, 50, &jit);
        std::printf("[ SPEEDUP  ] permutation of %d elements, type %d: AOT %.3f ms, JIT %.3f ms "
                    "(%s), %.2fx\n",
                    12 * 13 * 14 * 15 * 64,
                    int(type),
                    aot,
                    jit,
                    r.how.c_str(),
                    aot / jit);
    }
}
