// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// hip::SolutionAdapter end to end. Two halves:
//
//  * SolutionAdapterDeviceTest: real code objects, compiled at run time with hiprtc
//    (loaded through dlopen so the test binary gains no link dependency), are
//    loaded from bytes and files, their kernels looked up and launched, and
//    the output read back. Skipped when no GPU or no hiprtc is available.
//
//  * SolutionAdapterFakeModuleTest: the module calls are fakes (as in
//    SolutionAdapterModuleLoad_test.cpp), which reaches the lookup, rotation
//    copy and load-retry branches deterministically without a GPU.

#include <Tensile/Debug.hpp>
#include <Tensile/KernelArguments.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/hip/HipSolutionAdapter.hpp>

#include <gtest/gtest.h>

#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using TensileLite::KernelInvocation;
using TensileLite::hip::EventRecording;
using TensileLite::hip::SolutionAdapter;

namespace
{
    class ScopedEnv
    {
    public:
        ScopedEnv(const char* name, const char* value)
            : m_name(name)
        {
            if(const char* old = std::getenv(name))
                m_old = old;
            ::setenv(name, value, 1);
        }
        ~ScopedEnv()
        {
            if(m_old)
                ::setenv(m_name.c_str(), m_old->c_str(), 1);
            else
                ::unsetenv(m_name.c_str());
        }

    private:
        std::string                m_name;
        std::optional<std::string> m_old;
    };

    // Sets TENSILE_DB / TENSILE_DB2 for the scope and refreshes the Debug
    // singleton, so adapters constructed inside see the bits.
    class ScopedDebugBits
    {
    public:
        ScopedDebugBits(const char* db, const char* db2)
        {
            m_db.emplace("TENSILE_DB", db);
            m_db2.emplace("TENSILE_DB2", db2);
            TensileLite::Debug::Instance().reloadDebugBitsForTest();
        }
        ~ScopedDebugBits()
        {
            m_db.reset();
            m_db2.reset();
            TensileLite::Debug::Instance().reloadDebugBitsForTest();
        }

    private:
        std::optional<ScopedEnv> m_db;
        std::optional<ScopedEnv> m_db2;
    };

    fs::path makeTempDir(std::string const& tag)
    {
        auto dir = fs::temp_directory_path()
                   / ("tensilelite-adaptertest-" + tag + "-" + std::to_string(getpid()) + "-"
                      + ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::create_directories(dir);
        return dir;
    }

    void writeFile(fs::path const& path, std::vector<char> const& bytes)
    {
        std::ofstream out(path, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        ASSERT_TRUE(out.good()) << "cannot write " << path;
    }

    // ------------------------------------------------------------------
    // hiprtc through dlopen
    // ------------------------------------------------------------------

    struct Hiprtc
    {
        using Create = hiprtcResult (*)(
            hiprtcProgram*, const char*, const char*, int, const char**, const char**);
        using Compile  = hiprtcResult (*)(hiprtcProgram, int, const char**);
        using CodeSize = hiprtcResult (*)(hiprtcProgram, size_t*);
        using Code     = hiprtcResult (*)(hiprtcProgram, char*);
        using Destroy  = hiprtcResult (*)(hiprtcProgram*);

        void*    handle   = nullptr;
        Create   create   = nullptr;
        Compile  compile  = nullptr;
        CodeSize codeSize = nullptr;
        Code     code     = nullptr;
        Destroy  destroy  = nullptr;

        bool open()
        {
            for(const char* name : {"libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6"})
            {
                handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
                if(handle)
                    break;
            }
            if(!handle)
                return false;
            create   = reinterpret_cast<Create>(dlsym(handle, "hiprtcCreateProgram"));
            compile  = reinterpret_cast<Compile>(dlsym(handle, "hiprtcCompileProgram"));
            codeSize = reinterpret_cast<CodeSize>(dlsym(handle, "hiprtcGetCodeSize"));
            code     = reinterpret_cast<Code>(dlsym(handle, "hiprtcGetCode"));
            destroy  = reinterpret_cast<Destroy>(dlsym(handle, "hiprtcDestroyProgram"));
            return create && compile && codeSize && code && destroy;
        }

        std::vector<char> build(const char* source, std::string const& arch)
        {
            hiprtcProgram prog = nullptr;
            if(create(&prog, source, "adaptertest.hip", 0, nullptr, nullptr) != HIPRTC_SUCCESS)
                return {};
            std::string archOption = "--gpu-architecture=" + arch;
            const char* options[]  = {archOption.c_str(), "-O1"};
            std::vector<char> bytes;
            if(compile(prog, 2, options) == HIPRTC_SUCCESS)
            {
                size_t size = 0;
                if(codeSize(prog, &size) == HIPRTC_SUCCESS && size > 0)
                {
                    bytes.resize(size);
                    if(code(prog, bytes.data()) != HIPRTC_SUCCESS)
                        bytes.clear();
                }
            }
            destroy(&prog);
            return bytes;
        }
    };

    const char* fillSource = R"(
extern "C" __global__ void test_fill(int* out, int value)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = value + i;
}
)";

    const char* otherSource = R"(
extern "C" __global__ void test_other(int* out, int value)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = value * 2;
}
)";

    constexpr int kThreads = 64;
    constexpr int kGroups  = 2;
    constexpr int kCount   = kThreads * kGroups;

    class SolutionAdapterDeviceTest : public ::testing::Test
    {
    protected:
        static inline bool              s_ready = false;
        static inline std::string       s_skipReason;
        static inline std::string       s_arch;
        static inline std::vector<char> s_fill;
        static inline std::vector<char> s_other;

        static void SetUpTestSuite()
        {
            int count = 0;
            if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
            {
                s_skipReason = "no GPU";
                return;
            }
            hipDeviceProp_t prop;
            if(hipGetDeviceProperties(&prop, 0) != hipSuccess)
            {
                s_skipReason = "cannot query the GPU";
                return;
            }
            std::string full = prop.gcnArchName;
            s_arch           = full.substr(0, full.find(':'));

            Hiprtc rtc;
            if(!rtc.open())
            {
                s_skipReason = "hiprtc is not available";
                return;
            }
            s_fill  = rtc.build(fillSource, full);
            s_other = rtc.build(otherSource, full);
            if(s_fill.empty() || s_other.empty())
            {
                s_skipReason = "hiprtc could not build the test kernels";
                return;
            }
            s_ready = true;
        }

        fs::path   dir;
        int*       deviceOut = nullptr;
        hipStream_t stream   = nullptr;

        void SetUp() override
        {
            if(!s_ready)
                GTEST_SKIP() << s_skipReason;
            dir = makeTempDir("dev");
            ASSERT_EQ(hipMalloc(&deviceOut, kCount * sizeof(int)), hipSuccess);
            ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
        }

        void TearDown() override
        {
            if(stream)
                static_cast<void>(hipStreamDestroy(stream));
            if(deviceOut)
                static_cast<void>(hipFree(deviceOut));
            if(!dir.empty())
            {
                std::error_code ec;
                fs::remove_all(dir, ec);
            }
        }

        KernelInvocation invocation(std::string const& name,
                                    int                value,
                                    std::string const& codeObjectFile = {}) const
        {
            KernelInvocation k;
            k.kernelName     = name;
            k.codeObjectFile = codeObjectFile;
            k.workGroupSize  = {kThreads, 1, 1};
            k.numWorkGroups  = {kGroups, 1, 1};
            k.numWorkItems   = {kCount, 1, 1};
            k.args.append<int*>("out", deviceOut);
            k.args.append<int32_t>("value", value);
            return k;
        }

        void clearOutput()
        {
            ASSERT_EQ(hipMemset(deviceOut, 0xff, kCount * sizeof(int)), hipSuccess);
        }

        std::vector<int> readOutput()
        {
            std::vector<int> host(kCount, 0);
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_EQ(
                hipMemcpy(host.data(), deviceOut, kCount * sizeof(int), hipMemcpyDeviceToHost),
                hipSuccess);
            return host;
        }

        void expectFill(int value)
        {
            auto host = readOutput();
            for(int i = 0; i < kCount; i++)
                ASSERT_EQ(host[i], value + i) << "element " << i;
        }

        void expectOther(int value)
        {
            auto host = readOutput();
            for(int i = 0; i < kCount; i++)
                ASSERT_EQ(host[i], value * 2) << "element " << i;
        }

        std::string writeCodeObject(std::string const& name, std::vector<char> const& bytes)
        {
            writeFile(dir / name, bytes);
            return (dir / name).string();
        }

        static std::vector<uint8_t> asBytes(std::vector<char> const& v)
        {
            return std::vector<uint8_t>(v.begin(), v.end());
        }
    };
}

TEST_F(SolutionAdapterDeviceTest, CodeObjectFilesAreFoundOnDemand)
{
    writeCodeObject("test_fill.co", s_fill);
    // Only the xnack- spelling exists on disk for this one.
    writeCodeObject("test_other-xnack-.co", s_other);

    SolutionAdapter adapter(false);
    adapter.codeObjectDir(dir.string()); // no trailing slash

    EXPECT_FALSE(adapter.FindCodeObject("test_nothing.co"));

    // Launching names the code object; the adapter loads it first.
    clearOutput();
    ASSERT_EQ(adapter.launchKernel(invocation("test_fill", 2, "test_fill.co"),
                                   stream,
                                   nullptr,
                                   nullptr,
                                   /*isKernelLoaded=*/false),
              hipSuccess);
    expectFill(2);
    EXPECT_TRUE(adapter.FindCodeObject("test_fill.co"));

    // The kernel is looked up in its own code object first.
    EXPECT_EQ(adapter.initKernel("test_fill", "test_fill.co"), hipSuccess);

    // Found through the xnack- variant, and recorded under the plain name.
    EXPECT_FALSE(adapter.FindCodeObject("test_other.co"));
    EXPECT_TRUE(adapter.FindCodeObject("test_other.co"));
    EXPECT_EQ(adapter.initKernel("test_other", "test_other.co"), hipSuccess);
    // A kernel missing from the named code object is still found elsewhere.
    EXPECT_EQ(adapter.initKernel("test_fill", "test_other.co"), hipSuccess);
    EXPECT_EQ(adapter.initKernel("test_absent", "test_other.co"), hipErrorNotFound);

    clearOutput();
    ASSERT_EQ(adapter.launchKernel(invocation("test_other", 6, "test_other.co")),
              hipSuccess);
    expectOther(6);
}

TEST_F(SolutionAdapterDeviceTest, DebugAdapterPrintsKernelArguments)
{
    std::string path = writeCodeObject("test_fill.co", s_fill);

    SolutionAdapter adapter(true, "debug");
    ::testing::internal::CaptureStdout();
    ASSERT_EQ(adapter.loadCodeObjectFile(path), hipSuccess);
    std::string loaded = ::testing::internal::GetCapturedStdout();
    EXPECT_NE(loaded.find("loaded code object " + path), std::string::npos) << loaded;

    ::testing::internal::CaptureStdout();
    ASSERT_EQ(adapter.loadCodeObjectBytes(asBytes(s_other)), hipSuccess);
    loaded = ::testing::internal::GetCapturedStdout();
    EXPECT_NE(loaded.find("loaded code object data."), std::string::npos) << loaded;

    ::testing::internal::CaptureStdout();
    ASSERT_EQ(adapter.loadCodeObjectFileExtraCopies(path, 1), hipSuccess);
    loaded = ::testing::internal::GetCapturedStdout();
    EXPECT_NE(loaded.find("[icache-rotate] loaded rotation copy 1/1"), std::string::npos)
        << loaded;

    auto kernel = invocation("test_fill", 4);
    kernel.args.appendPadding(4);
    kernel.args.append<int32_t>("tail", 0x0a0b0c0d);
    clearOutput();
    ::testing::internal::CaptureStdout();
    hipError_t err = adapter.launchKernel(kernel);
    std::string launched = ::testing::internal::GetCapturedStdout();
    ASSERT_EQ(err, hipSuccess);
    expectFill(4);
    EXPECT_NE(launched.find("Kernel test_fill"), std::string::npos) << launched;
    EXPECT_NE(launched.find("] out:"), std::string::npos) << launched;
    EXPECT_NE(launched.find("[8..11] value: 04 00 00 00 (4)"), std::string::npos) << launched;
    EXPECT_NE(launched.find("[12..15] <padding>"), std::string::npos) << launched;
    EXPECT_NE(launched.find("[16..19] tail: 0d 0c 0b 0a"), std::string::npos) << launched;

}

// ---------------------------------------------------------------------------
// Fake module API
// ---------------------------------------------------------------------------

namespace
{
    struct FakeState
    {
        std::map<hipModule_t, std::string> files;
        std::vector<std::unique_ptr<int>>  storage;
        std::vector<std::unique_ptr<int>>  functions;
        bool                               helperFails = false;
        unsigned                           loads       = 0;
        unsigned                           unloads     = 0;
    };

    FakeState* g_fake = nullptr;

    bool contains(std::string const& s, std::string const& part)
    {
        return s.find(part) != std::string::npos;
    }

    hipError_t fakeLoad(hipModule_t* module, const char* path)
    {
        std::string p(path);
        ++g_fake->loads;
        if(contains(p, "nobinary"))
            return hipErrorNoBinaryForGpu;
        if(contains(p, "missing"))
            return hipErrorFileNotFound;
        // Present on disk only under its xnack- spelling.
        if(contains(p, "onlyminus") && !contains(p, "-xnack-"))
            return hipErrorFileNotFound;
        if(g_fake->helperFails && contains(p, "Kernels.so-000-"))
            return hipErrorFileNotFound;
        g_fake->storage.push_back(std::make_unique<int>(0));
        *module                = reinterpret_cast<hipModule_t>(g_fake->storage.back().get());
        g_fake->files[*module] = p;
        return hipSuccess;
    }

    hipError_t fakeUnload(hipModule_t module)
    {
        ++g_fake->unloads;
        EXPECT_EQ(g_fake->files.erase(module), 1u) << "double or unknown unload";
        return hipSuccess;
    }

    hipError_t fakeGetLastError()
    {
        return hipSuccess;
    }

    hipError_t fakeLoadData(hipModule_t*, const void*)
    {
        return hipErrorInvalidImage;
    }

    fs::path identityPath(std::string const& path)
    {
        return fs::path(path);
    }

    // A kernel is found in a module whose file name contains it. Names that
    // start with "bad" fail with a hard error in modules whose file name
    // contains the rest of the name.
    hipError_t fakeGetFunction(hipFunction_t* rv, hipModule_t module, const char* name)
    {
        auto it = g_fake->files.find(module);
        if(it == g_fake->files.end())
            return hipErrorInvalidHandle;
        std::string const& file = fs::path(it->second).filename().string();
        std::string        n(name);
        if(n.rfind("bad", 0) == 0)
        {
            std::string target = n.substr(3);
            return (target.empty() || contains(file, target)) ? hipErrorInvalidValue
                                                              : hipErrorNotFound;
        }
        if(!contains(file, n))
            return hipErrorNotFound;
        g_fake->functions.push_back(std::make_unique<int>(0));
        *rv = reinterpret_cast<hipFunction_t>(g_fake->functions.back().get());
        return hipSuccess;
    }

    class SolutionAdapterFakeModuleTest : public ::testing::Test
    {
    protected:
        FakeState state;

        void SetUp() override
        {
            g_fake = &state;
        }
        void TearDown() override
        {
            EXPECT_TRUE(state.files.empty()) << "the adapter leaked modules";
            g_fake = nullptr;
        }

        static SolutionAdapter::ModuleApi api()
        {
            SolutionAdapter::ModuleApi a;
            a.load         = fakeLoad;
            a.unload       = fakeUnload;
            a.getLastError = fakeGetLastError;
            a.loadData     = fakeLoadData;
            a.resolvePath  = identityPath;
            a.getFunction  = fakeGetFunction;
            return a;
        }
    };
}

TEST_F(SolutionAdapterFakeModuleTest, KernelLookupThroughModulesAndRotationCopies)
{
    SolutionAdapter adapter(api());
    ASSERT_EQ(adapter.loadCodeObjectFile("/co/alpha.co"), hipSuccess);
    ASSERT_EQ(adapter.loadCodeObjectFile("/co/beta.co"), hipSuccess);

    // Own code object first, then every module.
    EXPECT_EQ(adapter.initKernel("alpha", "alpha.co"), hipSuccess);
    EXPECT_EQ(adapter.initKernel("alpha", "alpha.co"), hipSuccess); // cached
    EXPECT_EQ(adapter.initKernel("beta", "alpha.co"), hipSuccess);
    EXPECT_EQ(adapter.initKernel("badalpha", "alpha.co"), hipErrorInvalidValue);
    EXPECT_EQ(adapter.initKernel("badbeta"), hipErrorInvalidValue);
    EXPECT_EQ(adapter.initKernel("gamma", "alpha.co"), hipErrorNotFound);
    EXPECT_EQ(adapter.initKernels({"alpha", "beta"}), hipSuccess);

    // One rotation copy of alpha.co only.
    ASSERT_EQ(adapter.loadCodeObjectFileExtraCopies("/co/alpha.co", 1), hipSuccess);
    EXPECT_EQ(adapter.numRotationModules(), 2);
    EXPECT_NE(adapter.loadCodeObjectFileExtraCopies("/co/nobinary.co", 1), hipSuccess);

    adapter.selectRotationCopy(1);
    EXPECT_EQ(adapter.initKernel("alphacopy"), hipErrorNotFound);
    EXPECT_EQ(adapter.initKernel("alpha"), hipSuccess); // found in the copy
    EXPECT_EQ(adapter.initKernel("alpha"), hipSuccess); // copy cache
    EXPECT_EQ(adapter.initKernel("beta"), hipSuccess);  // cached by copy 0
    EXPECT_EQ(adapter.initKernel("badalpha"), hipErrorInvalidValue);
    EXPECT_EQ(adapter.initKernel("badbeta"), hipErrorInvalidValue); // in the fallback
    EXPECT_EQ(adapter.initKernel("delta"), hipErrorNotFound);

    // An out-of-range copy is clamped to the original modules.
    adapter.selectRotationCopy(7);
    EXPECT_EQ(adapter.initKernel("alpha"), hipSuccess);
    adapter.selectRotationCopy(0);
}

TEST_F(SolutionAdapterFakeModuleTest, FallbackLooksUpUncachedKernelsInOriginalModules)
{
    SolutionAdapter adapter(api());
    ASSERT_EQ(adapter.loadCodeObjectFile("/co/alpha.co"), hipSuccess);
    ASSERT_EQ(adapter.loadCodeObjectFile("/co/beta.co"), hipSuccess);
    ASSERT_EQ(adapter.loadCodeObjectFileExtraCopies("/co/alpha.co", 1), hipSuccess);
    adapter.selectRotationCopy(1);
    // beta was never looked up at copy 0, so the fallback walks m_modules.
    EXPECT_EQ(adapter.initKernel("beta"), hipSuccess);
    adapter.selectRotationCopy(0);
    EXPECT_EQ(adapter.initKernel("beta"), hipSuccess);
}

TEST_F(SolutionAdapterFakeModuleTest, NoBinaryWithoutLazyContextReturnsTheError)
{
    SolutionAdapter adapter(api());
    EXPECT_EQ(adapter.loadCodeObjectFile("/co/nobinary.co"), hipErrorNoBinaryForGpu);
    EXPECT_EQ(adapter.loadCodeObjectFile("/co/missing.co"), hipErrorFileNotFound);
}

TEST_F(SolutionAdapterFakeModuleTest, NoBinaryRetryDropsRotationCopiesAndReportsHelperFailure)
{
    SolutionAdapter adapter(api());
    adapter.setLazyLoadingContext("gfx950:sramecc+:xnack-", "/co");
    ASSERT_EQ(adapter.loadCodeObjectFile("/co/alpha.co"), hipSuccess);
    ASSERT_EQ(adapter.initKernel("alpha"), hipSuccess);
    ASSERT_EQ(adapter.loadCodeObjectFileExtraCopies("/co/alpha.co", 1), hipSuccess);

    state.helperFails = true;
    testing::internal::CaptureStderr();
    hipError_t err = adapter.loadCodeObjectFile("/co/nobinary.co");
    std::string log = testing::internal::GetCapturedStderr();
    EXPECT_EQ(err, hipErrorNoBinaryForGpu);
    EXPECT_NE(log.find("rotation copy set(s)"), std::string::npos) << log;
    EXPECT_NE(log.find("initializeLazyLoading after module clear failed"), std::string::npos)
        << log;

    // Every module, copies included, was unloaded by the retry.
    EXPECT_TRUE(state.files.empty());
    EXPECT_EQ(adapter.numRotationModules(), 1);
    EXPECT_EQ(adapter.initKernel("alpha"), hipErrorNotFound);
}

TEST_F(SolutionAdapterFakeModuleTest, NoBinaryRetryReloadsHelperThenFailsAgain)
{
    SolutionAdapter adapter(api());
    adapter.setLazyLoadingContext("gfx950", "/co/");
    ASSERT_EQ(adapter.loadCodeObjectFile("/co/alpha.co"), hipSuccess);

    testing::internal::CaptureStderr();
    hipError_t err = adapter.loadCodeObjectFile("/co/nobinary.co");
    std::string log = testing::internal::GetCapturedStderr();
    EXPECT_EQ(err, hipErrorNoBinaryForGpu);
    EXPECT_NE(log.find("hipModuleLoad failed: /co/nobinary.co"), std::string::npos) << log;

    // The helper was reloaded by the retry and alpha.co was dropped.
    ASSERT_EQ(state.files.size(), 1u);
    EXPECT_NE(state.files.begin()->second.find("Kernels.so-000-gfx950.hsaco"), std::string::npos);
    EXPECT_EQ(adapter.initKernel("alpha"), hipErrorNotFound);
}

TEST_F(SolutionAdapterFakeModuleTest, HelperRotationCopiesWithDebugOutput)
{
    ScopedDebugBits bits("0x40", "0");
    SolutionAdapter adapter(api());

    ::testing::internal::CaptureStdout();
    ASSERT_EQ(adapter.initializeLazyLoading("gfx950", "/co"), hipSuccess);
    EXPECT_EQ(adapter.loadHelperKernelExtraCopies(), hipSuccess); // no copies yet
    ASSERT_EQ(adapter.loadHelperKernelExtraCopies(2), hipSuccess);
    EXPECT_EQ(adapter.loadHelperKernelExtraCopies(), hipSuccess); // already mirrored
    std::string out = ::testing::internal::GetCapturedStdout();

    EXPECT_NE(out.find("loaded code object /co/Kernels.so-000-gfx950.hsaco"), std::string::npos)
        << out;
    EXPECT_NE(out.find("[icache-rotate] loaded rotation copy 2/2"), std::string::npos) << out;
    EXPECT_NE(out.find("[icache-rotate] loaded 2 extra rotation copies of helper"),
              std::string::npos)
        << out;
    EXPECT_EQ(adapter.numRotationModules(), 3);
}

TEST_F(SolutionAdapterFakeModuleTest, HelperRotationCopyLoadFailureIsReported)
{
    SolutionAdapter adapter(api());
    ASSERT_EQ(adapter.initializeLazyLoading("gfx950", "/co"), hipSuccess);
    state.helperFails = true;
    EXPECT_EQ(adapter.loadHelperKernelExtraCopies(1), hipErrorFileNotFound);
}

// ---------------------------------------------------------------------------
// Launch-path branches that are decided before any kernel is dispatched.
// ---------------------------------------------------------------------------

namespace
{
    KernelInvocation hostOnlyInvocation(std::string const& name)
    {
        KernelInvocation k;
        k.kernelName    = name;
        k.workGroupSize = {64, 1, 1};
        k.numWorkGroups = {2, 1, 1};
        k.numWorkItems  = {128, 1, 1};
        k.args.append<void*>("out", nullptr);
        k.args.append<int32_t>("value", 4);
        return k;
    }
}

TEST_F(SolutionAdapterFakeModuleTest, SkipLaunchKnobReturnsWithoutLookingUpTheKernel)
{
    ScopedDebugBits bits("0", "0x1");
    SolutionAdapter adapter(api());

    ::testing::internal::CaptureStdout();
    // The kernel does not exist; the knob returns before the lookup.
    hipError_t  err = adapter.launchKernel(hostOnlyInvocation("test_absent"));
    std::string out = ::testing::internal::GetCapturedStdout();
    EXPECT_EQ(err, hipSuccess);
    EXPECT_NE(out.find("DEBUG: Skip kernel execution"), std::string::npos) << out;

    std::vector<KernelInvocation> batch
        = {hostOnlyInvocation("test_a"), hostOnlyInvocation("test_b")};
    ::testing::internal::CaptureStdout();
    EXPECT_EQ(adapter.launchKernels(batch), hipSuccess);
    EXPECT_EQ(adapter.launchKernels(batch, nullptr, nullptr, nullptr, false), hipSuccess);
    EXPECT_EQ(adapter.launchKernels(
                  batch, nullptr, nullptr, nullptr, false, EventRecording::BestEffort),
              hipSuccess);
    std::vector<hipEvent_t> none = {nullptr, nullptr};
    EXPECT_EQ(adapter.launchKernels(batch, nullptr, none, none), hipSuccess);
    ::testing::internal::GetCapturedStdout();
}

// Only built with the cluster launch path (see tests/CMakeLists.txt).
#ifdef HIP_HAS_CLUSTER_LAUNCH
TEST_F(SolutionAdapterFakeModuleTest, ClusterLaunchGeometryIsValidated)
{
    SolutionAdapter adapter(api());

    auto zeroY       = hostOnlyInvocation("test_absent");
    zeroY.clusterDim = {2, 0, 1};
    EXPECT_EQ(adapter.launchKernel(zeroY), hipErrorInvalidValue);

    auto uneven          = hostOnlyInvocation("test_absent");
    uneven.clusterDim    = {4, 1, 1};
    uneven.numWorkGroups = {6, 1, 1};
    EXPECT_EQ(adapter.launchKernel(uneven), hipErrorInvalidValue);

    auto huge          = hostOnlyInvocation("test_absent");
    huge.clusterDim    = {2, 1, 1};
    huge.numWorkGroups = {size_t(1) << 33, 1, 1};
    EXPECT_EQ(adapter.launchKernel(huge), hipErrorInvalidValue);

    auto tooManyY          = hostOnlyInvocation("test_absent");
    tooManyY.clusterDim    = {2, 1, 1};
    tooManyY.numWorkGroups = {2, KernelInvocation::MaxClusterGridDimYZ + 1, 1};
    EXPECT_EQ(adapter.launchKernel(tooManyY), hipErrorInvalidValue);

    // A valid cluster geometry reaches the kernel lookup.
    auto valid          = hostOnlyInvocation("test_absent");
    valid.clusterDim    = {2, 1, 1};
    valid.numWorkGroups = {4, 1, 1};
    EXPECT_EQ(adapter.launchKernel(valid), hipErrorNotFound);
}
#endif

TEST_F(SolutionAdapterFakeModuleTest, NoEmbeddedCodeObjectsAreRegistered)
{
    ScopedDebugBits bits("0x40", "0");
    SolutionAdapter adapter(api());
    testing::internal::CaptureStderr();
    adapter.loadEmbeddedCodeObjects();
    adapter.loadEmbeddedCodeObjects("adaptertest-key");
    std::string embedded = testing::internal::GetCapturedStderr();
    EXPECT_NE(embedded.find("Found no embedded code objects."), std::string::npos) << embedded;
    EXPECT_NE(embedded.find("with the key adaptertest-key"), std::string::npos) << embedded;
}

TEST_F(SolutionAdapterFakeModuleTest, EarlyReturnsAndArgumentChecks)
{
    SolutionAdapter adapter(api());
    EXPECT_EQ(adapter.loadHelperKernelExtraCopies(2), hipSuccess); // no helper yet
    EXPECT_EQ(adapter.numRotationModules(), 1);
    EXPECT_EQ(adapter.loadCodeObjectFileExtraCopies("/co/alpha.co", 0), hipSuccess);
    EXPECT_EQ(adapter.loadCodeObjectFileExtraCopies("/co/alpha.co", -1), hipSuccess);
    EXPECT_TRUE(state.files.empty());

    ASSERT_EQ(adapter.initializeLazyLoading("gfx950", "/co"), hipSuccess);
    EXPECT_EQ(adapter.initializeLazyLoading("gfx950", "/co"), hipSuccess); // already loaded
    EXPECT_EQ(state.loads, 1u);

    EXPECT_EQ(adapter.initKernels({"Kernels", "absent"}), hipErrorNotFound);
    EXPECT_EQ(adapter.initKernels({"Kernels"}), hipSuccess);

    std::vector<KernelInvocation> two
        = {hostOnlyInvocation("test_a"), hostOnlyInvocation("test_b")};
    std::vector<hipEvent_t>       one = {nullptr};
    EXPECT_THROW((void)adapter.launchKernels(two, nullptr, one, one), std::runtime_error);
    std::vector<hipEvent_t> pair = {nullptr, nullptr};
    EXPECT_EQ(adapter.launchKernels(two, nullptr, pair, pair), hipErrorNotFound);
}
